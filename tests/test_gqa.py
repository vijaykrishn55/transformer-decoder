import torch
import pytest
from src.attention import GroupedQueryAttention
from src.kv_cache import KVCache

def test_output_shape():
    attention = GroupedQueryAttention(
        hidden_dim=32,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=8,
    )

    x = torch.randn(2, 8, 32)

    output = attention(x)

    assert output.shape == x.shape


def test_group_size():
    attention = GroupedQueryAttention(
        hidden_dim=32,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=8,
    )

    assert attention.group_size == 2


def test_projection_dimensions():
    attention = GroupedQueryAttention(
        hidden_dim=32,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=8,
    )

    assert attention.q_proj.out_features == 32
    assert attention.k_proj.out_features == 16
    assert attention.v_proj.out_features == 16
    assert attention.out_proj.out_features == 32


def test_causal_attention_shape():
    attention = GroupedQueryAttention(
        hidden_dim=16,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=4,
    )

    x = torch.randn(1, 5, 16)

    output = attention(x)

    assert output.shape == (1, 5, 16)


def test_invalid_configuration():
    with pytest.raises(ValueError):
        GroupedQueryAttention(
            hidden_dim=30,
            num_query_heads=4,
            num_kv_heads=2,
            head_dim=8,
        )


def test_invalid_gqa_configuration():
    with pytest.raises(ValueError):
        GroupedQueryAttention(
            hidden_dim=32,
            num_query_heads=4,
            num_kv_heads=3,
            head_dim=8,
        )


def test_gradients():
    attention = GroupedQueryAttention(
        hidden_dim=16,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=4,
    )

    x = torch.randn(
        2,
        4,
        16,
        requires_grad=True,
    )

    output = attention(x)

    loss = output.sum()

    loss.backward()

    assert x.grad is not None
    assert attention.q_proj.weight.grad is not None
    assert attention.k_proj.weight.grad is not None
    assert attention.v_proj.weight.grad is not None
    assert attention.out_proj.weight.grad is not None


def test_rope_is_present():
    attention = GroupedQueryAttention(
        hidden_dim=32,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=8,
    )

    assert hasattr(attention, "rope")
    assert attention.rope.head_dim == 8


def test_rope_gqa_forward():
    attention = GroupedQueryAttention(
        hidden_dim=32,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=8,
    )

    x = torch.randn(2, 6, 32)

    output = attention(x)

    assert output.shape == x.shape
    assert torch.isfinite(output).all()

def test_kv_cache_integration():
    attention = GroupedQueryAttention(
        hidden_dim=32,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=8,
    )

    cache = KVCache()

    x1 = torch.randn(1, 1, 32)

    output1 = attention(
        x1,
        cache=cache,
    )

    assert output1.shape == (1, 1, 32)

    assert cache.key_cache is not None
    assert cache.value_cache is not None

    assert cache.key_cache.shape == (1, 2, 1, 8)
    assert cache.value_cache.shape == (1, 2, 1, 8)

def test_kv_cache_grows():
    attention = GroupedQueryAttention(
        hidden_dim=32,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=8,
    )

    cache = KVCache()

    for _ in range(4):
        x = torch.randn(1, 1, 32)

        output = attention(
            x,
            cache=cache,
        )

        assert output.shape == (1, 1, 32)

    assert cache.key_cache.shape == (1, 2, 4, 8)
    assert cache.value_cache.shape == (1, 2, 4, 8)