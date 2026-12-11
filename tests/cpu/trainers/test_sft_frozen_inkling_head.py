"""Check the native head budget and scoped restoration of published model forwards."""

import pytest
import torch

from halo.trainers.sft import _resolve_native_head_token_limit, _scoped_forward

pytestmark = pytest.mark.cpu


def test_native_head_reserves_space_for_the_decoder():
    vocab_size = 1024
    token_bytes = vocab_size * torch.float32.itemsize
    assert _resolve_native_head_token_limit(400 * token_bytes, vocab_size) == 50
    assert _resolve_native_head_token_limit(800 * token_bytes - 1, vocab_size) == 99
    assert _resolve_native_head_token_limit(800 * token_bytes, vocab_size) == 100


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
