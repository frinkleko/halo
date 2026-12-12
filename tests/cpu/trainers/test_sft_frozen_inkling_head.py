"""Check the native head budget and scoped restoration of published model forwards."""

import pytest
import torch

from halo.trainers.sft import _has_inkling_head_hooks, _resolve_native_head_token_limit, _scoped_forward


def test_native_head_reserves_space_for_the_decoder():
    vocab_size = 1024
    token_bytes = vocab_size * torch.float32.itemsize
    assert _resolve_native_head_token_limit(400 * token_bytes, vocab_size) == 50
    assert _resolve_native_head_token_limit(800 * token_bytes - 1, vocab_size) == 99
    assert _resolve_native_head_token_limit(800 * token_bytes, vocab_size) == 100


def test_head_output_and_global_hooks_keep_the_native_path():
    head = torch.nn.Linear(2, 2)
    softcap = torch.nn.Tanh()
    with head.register_forward_pre_hook(lambda module, inputs: None):
        assert not _has_inkling_head_hooks(head, softcap)
        with head.register_forward_hook(lambda module, inputs, output: None):
            assert _has_inkling_head_hooks(head, softcap)
    with torch.nn.modules.module.register_module_forward_hook(lambda module, inputs, output: None):
        assert _has_inkling_head_hooks(head, softcap)


def test_scoped_forward_restores_the_model_after_an_exception():
    module = torch.nn.Identity()
    assert "forward" not in vars(module)
    with pytest.raises(ValueError, match="test exception"), _scoped_forward(module, lambda value: value + 1):
        assert module(0) == 1
        with _scoped_forward(module, lambda value: value + 2):
            assert module(0) == 2
        assert module(0) == 1
        raise ValueError("test exception")
    assert "forward" not in vars(module)
    assert module(0) == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
