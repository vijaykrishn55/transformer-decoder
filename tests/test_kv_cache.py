import torch
import pytest

from src.kv_cache import KVCache


def test_empty_cache():
    cache = KVCache()

    key, value = cache.get()

    assert key is None
    assert value is None


def test_first_update():
    cache = KVCache()

    key = torch.randn(1, 2, 1, 8)
    value = torch.randn(1, 2, 1, 8)

    cached_key, cached_value = cache.update(
        key,
        value,
    )

    assert cached_key.shape == (1, 2, 1, 8)
    assert cached_value.shape == (1, 2, 1, 8)

    assert torch.allclose(
        cached_key,
        key,
    )

    assert torch.allclose(
        cached_value,
        value,
    )


def test_multiple_updates_append_sequence():
    cache = KVCache()

    key1 = torch.ones(1, 2, 1, 4)
    value1 = torch.ones(1, 2, 1, 4)

    key2 = torch.full(
        (1, 2, 1, 4),
        2.0,
    )

    value2 = torch.full(
        (1, 2, 1, 4),
        2.0,
    )

    cached_key, cached_value = cache.update(
        key1,
        value1,
    )

    cached_key, cached_value = cache.update(
        key2,
        value2,
    )

    assert cached_key.shape == (1, 2, 2, 4)
    assert cached_value.shape == (1, 2, 2, 4)

    assert torch.all(
        cached_key[:, :, 0, :] == 1
    )

    assert torch.all(
        cached_key[:, :, 1, :] == 2
    )


def test_get_returns_current_cache():
    cache = KVCache()

    key = torch.randn(1, 2, 3, 8)
    value = torch.randn(1, 2, 3, 8)

    cache.update(key, value)

    cached_key, cached_value = cache.get()

    assert torch.allclose(
        cached_key,
        key,
    )

    assert torch.allclose(
        cached_value,
        value,
    )


def test_clear():
    cache = KVCache()

    key = torch.randn(1, 2, 3, 8)
    value = torch.randn(1, 2, 3, 8)

    cache.update(key, value)

    cache.clear()

    cached_key, cached_value = cache.get()

    assert cached_key is None
    assert cached_value is None


def test_key_value_shape_mismatch():
    cache = KVCache()

    key = torch.randn(1, 2, 1, 8)
    value = torch.randn(1, 2, 1, 16)

    with pytest.raises(ValueError):
        cache.update(key, value)


def test_invalid_tensor_rank():
    cache = KVCache()

    key = torch.randn(2, 8)
    value = torch.randn(2, 8)

    with pytest.raises(ValueError):
        cache.update(key, value)

def test_cache_preserves_values():
    cache = KVCache()

    key1 = torch.tensor(
        [[[[1.0, 2.0]]]]
    )

    value1 = torch.tensor(
        [[[[3.0, 4.0]]]]
    )

    key2 = torch.tensor(
        [[[[5.0, 6.0]]]]
    )

    value2 = torch.tensor(
        [[[[7.0, 8.0]]]]
    )

    cache.update(key1, value1)
    cache.update(key2, value2)

    assert torch.equal(
        cache.key_cache,
        torch.tensor(
            [[[[1.0, 2.0],
               [5.0, 6.0]]]]
        ),
    )

    assert torch.equal(
        cache.value_cache,
        torch.tensor(
            [[[[3.0, 4.0],
               [7.0, 8.0]]]]
        ),
    )