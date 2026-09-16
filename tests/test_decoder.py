import torch

from src.decoder import TransformerDecoderBlock
from src.kv_cache import KVCache


def create_decoder():
    return TransformerDecoderBlock(
        hidden_dim=32,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=8,
        ffn_dim=64,
    )


def test_output_shape():
    model = create_decoder()

    x = torch.randn(2, 8, 32)

    output = model(x)

    assert output.shape == x.shape


def test_output_is_finite():
    model = create_decoder()

    x = torch.randn(2, 8, 32)

    output = model(x)

    assert torch.isfinite(output).all()


def test_decoder_contains_required_components():
    model = create_decoder()

    assert isinstance(model.norm1, torch.nn.Module)
    assert isinstance(model.attention, torch.nn.Module)
    assert isinstance(model.norm2, torch.nn.Module)
    assert isinstance(model.feed_forward, torch.nn.Module)


def test_gradients():
    model = create_decoder()

    x = torch.randn(
        2,
        4,
        32,
        requires_grad=True,
    )

    output = model(x)

    loss = output.sum()
    loss.backward()

    assert x.grad is not None

    assert model.norm1.weight.grad is not None
    assert model.norm2.weight.grad is not None

    assert model.attention.q_proj.weight.grad is not None
    assert model.attention.k_proj.weight.grad is not None
    assert model.attention.v_proj.weight.grad is not None

    assert model.feed_forward.gate_proj.weight.grad is not None
    assert model.feed_forward.up_proj.weight.grad is not None
    assert model.feed_forward.down_proj.weight.grad is not None


def test_variable_sequence_length():
    model = create_decoder()

    for sequence_length in [1, 2, 4, 8]:

        x = torch.randn(
            1,
            sequence_length,
            32,
        )

        output = model(x)

        assert output.shape == (
            1,
            sequence_length,
            32,
        )


def test_kv_cache_integration():
    model = create_decoder()

    cache = KVCache()

    x = torch.randn(
        1,
        1,
        32,
    )

    output = model(
        x,
        cache=cache,
    )

    assert output.shape == (1, 1, 32)

    assert cache.key_cache is not None
    assert cache.value_cache is not None

    assert cache.key_cache.shape == (
        1,
        2,
        1,
        8,
    )

def test_cached_vs_non_cached_inference():
    torch.manual_seed(42)

    model = create_decoder()
    model.eval()

    # Same input sequence for both approaches
    x = torch.randn(1, 6, 32)

    # ---------------------------------
    # 1. Normal full-sequence inference
    # ---------------------------------
    with torch.no_grad():
        full_output = model(x)

    # ---------------------------------
    # 2. Token-by-token cached inference
    # ---------------------------------
    cache = KVCache()

    cached_outputs = []

    with torch.no_grad():
        for position in range(x.shape[1]):
            token = x[:, position:position + 1, :]

            token_output = model(
                token,
                cache=cache,
            )

            cached_outputs.append(token_output)

    cached_output = torch.cat(
        cached_outputs,
        dim=1,
    )

    # Both approaches should produce
    # numerically equivalent results.
    assert torch.allclose(
        full_output,
        cached_output,
        atol=1e-5,
        rtol=1e-5,
    )