import torch

from src.feed_forward import SwiGLU


def test_output_shape():
    ffn = SwiGLU(
        hidden_dim=32,
        ffn_dim=64,
    )

    x = torch.randn(2, 8, 32)

    output = ffn(x)

    assert output.shape == x.shape


def test_projection_dimensions():
    ffn = SwiGLU(
        hidden_dim=32,
        ffn_dim=64,
    )

    assert ffn.gate_proj.in_features == 32
    assert ffn.gate_proj.out_features == 64

    assert ffn.up_proj.in_features == 32
    assert ffn.up_proj.out_features == 64

    assert ffn.down_proj.in_features == 64
    assert ffn.down_proj.out_features == 32


def test_forward_matches_manual_formula():
    torch.manual_seed(42)

    ffn = SwiGLU(
        hidden_dim=8,
        ffn_dim=16,
    )

    x = torch.randn(2, 4, 8)

    output = ffn(x)

    gate = ffn.gate_proj(x)
    up = ffn.up_proj(x)

    expected = ffn.down_proj(
        torch.nn.functional.silu(gate) * up
    )

    assert torch.allclose(
        output,
        expected,
        atol=1e-6,
    )


def test_gradients():
    ffn = SwiGLU(
        hidden_dim=8,
        ffn_dim=16,
    )

    x = torch.randn(
        2,
        4,
        8,
        requires_grad=True,
    )

    output = ffn(x)

    loss = output.sum()

    loss.backward()

    assert x.grad is not None

    assert ffn.gate_proj.weight.grad is not None
    assert ffn.up_proj.weight.grad is not None
    assert ffn.down_proj.weight.grad is not None


def test_different_sequence_lengths():
    ffn = SwiGLU(
        hidden_dim=16,
        ffn_dim=32,
    )

    for sequence_length in [1, 4, 8, 16]:

        x = torch.randn(
            1,
            sequence_length,
            16,
        )

        output = ffn(x)

        assert output.shape == x.shape

def test_zero_input_produces_zero_output():
    model = SwiGLU(
        hidden_dim=32,
        ffn_dim=64,
    )

    x = torch.zeros(2, 5, 32)

    output = model(x)

    assert torch.allclose(
        output,
        torch.zeros_like(output),
    )