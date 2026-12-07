"""The gated chunk backward of fla's delta rule (``chunk_bwd_dqkwg`` with a per-token gate) in torch, registered as an
fla backend for exactly the calls fla refuses to run on its Triton kernel: SM90 under a Triton in [3.4.0, 3.7.1), whose
Hopper codegen corrupts the kernel's ``dk`` and ``dg`` (fla #640). fla's TileLang backend, where it accepts the call,
runs first; anywhere else fla's Triton kernel runs."""

import torch
import triton
import triton.language as tl
from fla.backends import BaseBackend, register
from fla.ops.common import chunk_o as fla_chunk_o
from fla.ops.common.backends.tilelang import CommonTileLangBackend

from halo.kernels.fp32_matmul import bmm_fp32

# Chunks per slice: bounds the fp32 transients (per value head, two [K, V] states and four [BT, K|V] tiles a chunk).
_CHUNKS_PER_SLICE = 64
_STORE_HEADS = (16, 32)
_STORE_WIDTH = 128
_STORE_CHUNK = 64
_STORE_BLOCK = 1024
_PACK_GROUPS = (1, 2)
_STATE_DOT_TILE = 4096
_warmed_store_devices: set[torch.device] = set()
_warmed_state_dot_devices: set[torch.device] = set()


def uses_torch_gated_backward() -> bool:
    """Whether fla refuses its Triton kernel for a gated ``chunk_bwd_dqkwg`` in this process, read off the flags its own
    check reads: fla evaluates them once at import, on device 0."""
    return fla_chunk_o.IS_NVIDIA_HOPPER and fla_chunk_o.TRITON_ABOVE_3_4_0 and not fla_chunk_o.TRITON_ABOVE_3_7_1


@triton.jit(
    do_not_specialize=["count", "sc", "st", "sh", "sd"],
    do_not_specialize_on_alignment=["output", "values", "rows", "valid"],
)
def _store_gradient_kernel(
    output,
    values,
    rows,
    valid,
    count,
    sc,
    st,
    sh,
    sd,
    WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    linear = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    token = linear // (WIDTH * HEADS)
    channel = linear % (WIDTH * HEADS)
    active = tl.load(valid + token, token < count, other=False)
    dest = tl.load(rows + token, active, other=0).to(tl.int64)
    offset = (token // CHUNK) * sc + (token % CHUNK) * st + (channel // WIDTH) * sh + (channel % WIDTH) * sd
    value = tl.load(values + offset, active, other=0)
    tl.store(output + dest * (WIDTH * HEADS) + channel, value, active)


def _store_gradient(output, values, rows, valid) -> None:
    if values.ndim == 3:
        values = values.unsqueeze(-1)
    _store_gradient_kernel[(triton.cdiv(values.numel(), _STORE_BLOCK),)](
        output,
        values,
        rows,
        valid,
        rows.numel(),
        *values.stride(),
        values.shape[-1],
        values.shape[-2],
        _STORE_CHUNK,
        _STORE_BLOCK,
    )


@triton.jit(
    do_not_specialize=["count", "st", "sh", "sd"],
    do_not_specialize_on_alignment=["source", "rows", "valid", "output"],
)
def _pack_gradient_input_kernel(
    source,
    rows,
    valid,
    output,
    count,
    st,
    sh,
    sd,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    GROUP: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    chunk = offset // (HEADS * CHUNK * WIDTH)
    head = (offset // (CHUNK * WIDTH)) % HEADS
    token = (offset // WIDTH) % CHUNK
    index = chunk * CHUNK + token
    active = tl.load(valid + index, offset < count, other=False)
    row = tl.load(rows + index, active, other=0).to(tl.int64)
    source_offset = row * st + (head // GROUP) * sh + (offset % WIDTH) * sd
    value = tl.load(source + source_offset, active, other=0)
    tl.store(output + offset, value, offset < count)


def _pack_gradient_input(source: torch.Tensor, rows: torch.Tensor, valid: torch.Tensor, group: int) -> torch.Tensor:
    """Gather and mask rows in contiguous ``[chunks, value_heads, tokens, width]`` GEMM order."""
    scalar = source.ndim == 2
    if scalar:
        source = source.unsqueeze(-1)
    heads, width = source.shape[1:]
    chunks, tokens = rows.shape
    result = source.new_empty((chunks, heads * group, tokens, width))
    _pack_gradient_input_kernel[(triton.cdiv(result.numel(), _STORE_BLOCK),)](
        source,
        rows,
        valid,
        result,
        result.numel(),
        *source.stride(),
        heads * group,
        width,
        group,
        tokens,
        _STORE_BLOCK,
    )
    return result.squeeze(-1) if scalar else result


@triton.jit(do_not_specialize=["sc", "sh", "sx", "sy", "gc", "gh", "gx", "gy"])
def _state_dot_kernel(
    states,
    gradients,
    partials,
    sc,
    sh,
    sx,
    sy,
    gc,
    gh,
    gx,
    gy,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
    TILES: tl.constexpr,
):
    state = tl.program_id(0)
    tile = tl.program_id(1)
    chunk, head = state // HEADS, state % HEADS
    element = tile * TILE + tl.arange(0, TILE)
    row, column = element // WIDTH, element % WIDTH
    value = tl.load(states + chunk * sc + head * sh + row * sx + column * sy).to(tl.float32)
    tangent = tl.load(gradients + chunk * gc + head * gh + row * gx + column * gy).to(tl.float32)
    tl.store(partials + state * TILES + tile, tl.sum(value * tangent, axis=0))


def _state_inner_product(states: torch.Tensor, gradients: torch.Tensor) -> torch.Tensor:
    chunks, heads, height, width = states.shape
    tiles = height * width // _STATE_DOT_TILE
    partials = torch.empty((chunks, heads, tiles), dtype=torch.float32, device=states.device)
    _state_dot_kernel[(chunks * heads, tiles)](
        states,
        gradients,
        partials,
        *states.stride(),
        *gradients.stride(),
        heads,
        width,
        _STATE_DOT_TILE,
        tiles,
        enable_fp_fusion=False,
    )
    return partials.sum(-1)


@torch.no_grad()
def warm_gated_state_dot(device: torch.device) -> None:
    """Prewarm the FP32 state reduction for Hopper GatedDeltaNet's BF16 states."""
    if device in _warmed_state_dot_devices or device.type != "cuda" or not uses_torch_gated_backward():
        return
    for heads in _STORE_HEADS:
        states = torch.zeros((1, heads, _STORE_WIDTH, _STORE_WIDTH), device=device, dtype=torch.bfloat16)
        _state_inner_product(states, states)
    _warmed_state_dot_devices.add(device)


@torch.no_grad()
def warm_gated_gradient_stores(device: torch.device) -> None:
    """Prepare the fixed BF16 gated-backward layouts on a rank's Hopper device."""
    if device in _warmed_store_devices or device.type != "cuda" or not uses_torch_gated_backward():
        return
    rows = torch.arange(_STORE_CHUNK, device=device, dtype=torch.long).view(1, -1)
    valid = torch.ones_like(rows, dtype=torch.bool)
    for heads in _STORE_HEADS:
        for width, dtype in ((_STORE_WIDTH, torch.bfloat16), (1, torch.float32)):
            values = torch.zeros((1, _STORE_CHUNK, heads, width), device=device, dtype=torch.float32)
            output = torch.empty_like(values, dtype=dtype)
            _store_gradient(output, values, rows, valid)
        for group in _PACK_GROUPS:
            source = torch.zeros((_STORE_CHUNK, heads // group, _STORE_WIDTH), device=device, dtype=torch.bfloat16)
            _pack_gradient_input(source, rows, valid, group)
        for dtype in (torch.bfloat16, torch.float32):
            gate = torch.zeros((_STORE_CHUNK, heads), device=device, dtype=dtype)
            _pack_gradient_input(gate, rows, valid, 1)
    _warmed_store_devices.add(device)


def _chunk_layout(
    batch: int,
    length: int,
    chunk_size: int,
    cu_seqlens: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(token index into the flattened ``[B * T]`` rows, validity), each ``[chunks, BT]``, chunks in fla's state
    order: row-major over (batch, chunk), or ``chunk_indices`` order over the ``cu_seqlens`` segments."""
    offsets = torch.arange(chunk_size, device=device)
    if cu_seqlens is None:
        starts = torch.arange(0, length, chunk_size, device=device)
        rows = torch.arange(batch, device=device)[:, None] * length + starts[None, :]
        ends = (rows - starts[None, :] + length).flatten()
        starts = rows.flatten()
    else:
        if chunk_indices is None:
            lengths = cu_seqlens[1:] - cu_seqlens[:-1]
            counts = (lengths + chunk_size - 1) // chunk_size
            segments = torch.repeat_interleave(torch.arange(len(counts), device=device), counts)
            first = torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
            chunk_indices = torch.stack((segments, torch.arange(len(segments), device=device) - first), dim=1)
        segment, chunk = chunk_indices[:, 0].long(), chunk_indices[:, 1].long()
        starts = cu_seqlens[segment].long() + chunk * chunk_size
        ends = cu_seqlens[segment + 1].long()
    index = starts[:, None] + offsets[None, :]
    valid = index < ends[:, None]
    return index.clamp(max=batch * length - 1), valid


def chunk_bwd_dqkwg_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    h: torch.Tensor,
    dh: torch.Tensor,
    w: torch.Tensor | None = None,
    g: torch.Tensor | None = None,
    g_gamma: torch.Tensor | None = None,
    dv: torch.Tensor | None = None,
    scale: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """fla's gated ``chunk_bwd_kernel_dqkwg`` in torch: returns ``(dq, dk, dw, dg)`` as fla's ``chunk_bwd_dqkwg`` does,
    with the kernel's casts (``h`` to the input dtype in its matmuls, the intra-chunk score gradient to ``k``'s dtype)
    and fp32 accumulation (the input's precision when wider), with autocast off as in the kernel. Raises without ``g``
    or with ``g_gamma``, which the verifier leaves to fla."""
    if g is None or g_gamma is not None:
        raise ValueError("chunk_bwd_dqkwg_torch implements the per-token gate only: g set, g_gamma None")
    batch, length, heads, key_dim = k.shape
    value_heads = v.shape[2]
    group = value_heads // heads
    scale = key_dim**-0.5 if scale is None else scale
    use_device_stores = (
        q.device in _warmed_store_devices
        and q.dtype == k.dtype == torch.bfloat16
        and (w is None or w.dtype == torch.bfloat16)
        and g.dtype in (torch.bfloat16, torch.float32)
        and value_heads in _STORE_HEADS
        and key_dim == _STORE_WIDTH
        and chunk_size == _STORE_CHUNK
    )
    use_tensor_cores = (
        use_device_stores
        and v.dtype == do.dtype == torch.bfloat16
        and (dv is None or dv.dtype == torch.bfloat16)
        and torch.get_float32_matmul_precision() == "highest"
    )
    use_packed_inputs = use_tensor_cores and group in _PACK_GROUPS and v.shape[-1] == _STORE_WIDTH
    index, valid = _chunk_layout(batch, length, chunk_size, cu_seqlens, chunk_indices, q.device)
    states = h.reshape(-1, value_heads, *h.shape[-2:])
    state_grads = dh.reshape(-1, value_heads, *dh.shape[-2:])
    use_state_dot = (
        use_packed_inputs
        and w is not None
        and q.device in _warmed_state_dot_devices
        and states.dtype == state_grads.dtype == torch.bfloat16
        and states.is_contiguous()
        and state_grads.is_contiguous()
        and states.shape == state_grads.shape
        and states.shape[-2:] == (_STORE_WIDTH, _STORE_WIDTH)
    )

    dq = q.new_zeros(batch * length, value_heads, key_dim)
    dk = k.new_zeros(batch * length, value_heads, key_dim)
    dw = None if w is None else w.new_zeros(batch * length, value_heads, key_dim)
    dg = torch.zeros(batch * length, value_heads, dtype=torch.promote_types(g.dtype, torch.float32), device=g.device)
    flat = {
        "q": q.reshape(batch * length, heads, key_dim),
        "k": k.reshape(batch * length, heads, key_dim),
        "v": v.reshape(batch * length, value_heads, -1),
        "do": do.reshape(batch * length, value_heads, -1),
        "g": g.reshape(batch * length, value_heads),
    }
    if dv is not None:
        flat["dv"] = dv.reshape(batch * length, value_heads, -1)

    # fla's backward restores the forward's autocast, which would round every matmul below to its dtype.
    with torch.autocast(q.device.type, enabled=False):
        for start in range(0, index.shape[0], _CHUNKS_PER_SLICE):
            rows, mask = index[start : start + _CHUNKS_PER_SLICE], valid[start : start + _CHUNKS_PER_SLICE]
            result = _chunk_bwd_slice(
                flat,
                states[start : start + _CHUNKS_PER_SLICE],
                state_grads[start : start + _CHUNKS_PER_SLICE],
                rows,
                mask,
                group,
                scale,
                state_v_first,
                torch.promote_types(q.dtype, torch.float32),
                use_tensor_cores=use_tensor_cores,
                use_packed_inputs=use_packed_inputs,
                use_state_dot=use_state_dot,
            )
            if use_device_stores:
                # Valid rows are unique even at packed boundaries. A device mask avoids nonzero and its host read.
                _store_gradient(dq, result["dq"], rows, mask)
                _store_gradient(dk, result["dk"], rows, mask)
                _store_gradient(dg, result["dg"], rows, mask)
                if dw is not None:
                    _store_gradient(dw, result["dw"], rows, mask)
            else:
                targets = rows[mask]
                dq[targets] = result["dq"][mask].to(dq.dtype)
                dk[targets] = result["dk"][mask].to(dk.dtype)
                dg[targets] = result["dg"][mask]
                if dw is not None:
                    dw[targets] = result["dw"][mask].to(dw.dtype)

        dq = dq.view(batch, length, value_heads, key_dim)
        dk = dk.view(batch, length, value_heads, key_dim)
        if group != 1:
            dq = dq.view(batch, length, heads, group, key_dim).sum(3)
            dk = dk.view(batch, length, heads, group, key_dim).sum(3)
    return dq, dk, None if dw is None else dw.view_as(w), dg.view_as(g)


def _batched_tensor_core_fp32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return bmm_fp32(a.flatten(0, 1), b.flatten(0, 1)).unflatten(0, a.shape[:2])


def _chunk_bwd_slice(
    flat,
    states,
    state_grads,
    rows,
    mask,
    group,
    scale,
    state_v_first,
    compute,
    *,
    use_tensor_cores=False,
    use_packed_inputs=False,
    use_state_dot=False,
) -> dict:
    """One slice of chunks, computed ``[chunks, HV, BT, ...]`` in ``compute`` (fp32 or wider) and returned
    ``[chunks, BT, HV, ...]``; rows past a chunk's end are zero."""
    matmul = _batched_tensor_core_fp32 if use_tensor_cores else torch.matmul

    def gather(name: str, repeat: int = 1, cast: torch.dtype | None = None) -> torch.Tensor:
        if use_packed_inputs:
            # Eligibility ensures any requested value cast is already reflected in the source dtype.
            return _pack_gradient_input(flat[name], rows, mask, repeat)
        tiles = flat[name][rows]
        tiles = tiles.masked_fill(~mask.view(*mask.shape, *([1] * (tiles.dim() - 2))), 0)
        if cast is not None:
            tiles = tiles.to(cast)
        tiles = tiles.repeat_interleave(repeat, dim=2).transpose(1, 2)
        return tiles if use_tensor_cores else tiles.to(compute)

    def transposed_state(state: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """``[chunks, HV, V, K]`` rounded to ``dtype``, as the kernel casts a state before each matmul."""
        state = (state if state_v_first else state.transpose(-1, -2)).to(dtype)
        return state if use_tensor_cores else state.to(compute)

    q, k = gather("q", group), gather("k", group)
    v, do, g = gather("v"), gather("do"), gather("g").to(compute)
    value_dtype, k_dtype = flat["v"].dtype, flat["k"].dtype
    last = (mask.sum(1) - 1).view(-1, 1, 1).expand(-1, g.shape[1], 1)
    g_last = g.gather(2, last)

    if use_state_dot:
        state_dot = _state_inner_product(states, state_grads)
    else:
        state_dot = (states.to(compute) * state_grads.to(compute)).sum((-2, -1))
    dg_last = state_dot * torch.exp2(g_last.squeeze(2))
    dq = matmul(do, transposed_state(states, flat["do"].dtype)) * torch.exp2(g)[..., None] * scale
    dk = matmul(v, transposed_state(state_grads, value_dtype)) * torch.exp2(g_last - g)[..., None]
    dg_last = dg_last + (dk * k).sum((-2, -1))

    causal = torch.ones(mask.shape[1], mask.shape[1], dtype=torch.bool, device=mask.device).tril()
    # Validity too: a padding row's zeroed gate against a strongly decayed one overflows exp2.
    scores_mask = causal & mask[:, None, :, None] & mask[:, None, None, :]
    scores = matmul(do, v.transpose(-1, -2))
    scores = torch.where(scores_mask, scores * torch.exp2(g[..., :, None] - g[..., None, :]), 0) * scale
    scores = scores.to(k_dtype)
    if not use_tensor_cores:
        scores = scores.to(compute)
    dq = dq + matmul(scores, k)
    dk = dk + matmul(scores.transpose(-1, -2), q)

    dg = ((dq * q).sum(-1) - (dk * k).sum(-1)).scatter_add(2, last, dg_last[..., None])
    result = {"dq": dq.transpose(1, 2), "dk": dk.transpose(1, 2), "dg": dg.transpose(1, 2)}
    if "dv" in flat:
        dv = gather("dv", cast=value_dtype)
        result["dw"] = -matmul(dv, transposed_state(states, value_dtype)).transpose(1, 2)
    return result


class TorchGatedBackwardBackend(BaseBackend):
    """fla backend for ``chunk_bwd_dqkwg``: the torch implementation, after fla's TileLang backend in priority."""

    backend_type = "halo_torch"
    priority = CommonTileLangBackend.priority + 1

    def chunk_bwd_dqkwg_verifier(self, q, k, v, do, h, dh, w=None, g=None, g_gamma=None, **kwargs):
        """Accepts the gated calls fla refuses, by fla's flags (device 0); a call with ``g_gamma`` too stays fla's."""
        if g is None or g_gamma is not None:
            return False, "the torch backward covers the per-token gate only"
        if not uses_torch_gated_backward():
            return False, "fla runs its Triton kernel on this device and Triton release"
        return True, None

    chunk_bwd_dqkwg = staticmethod(chunk_bwd_dqkwg_torch)


def register_torch_gated_backward() -> None:
    """Idempotent: fla's ``common`` registry keys a backend by its type."""
    register("common")(TorchGatedBackwardBackend)
