import torch

from src.normalization import RMSNorm


def test_output_shape():
    batch_size = 2
    sequence_length = 16
    hidden_dim = 64

    x = torch.randn(batch_size, sequence_length, hidden_dim)

    norm = RMSNorm(hidden_dim)

    output = norm(x)

    assert output.shape == x.shape


def test_weight_is_learnable():
    norm = RMSNorm(64)

    assert isinstance(norm.weight, torch.nn.Parameter)
    assert norm.weight.shape == (64,)
    assert norm.weight.requires_grad


def test_rms_normalization():
    hidden_dim = 4

    x = torch.tensor(
        [[1.0, 2.0, 3.0, 4.0]]
    )

    norm = RMSNorm(hidden_dim, eps=1e-6)

    output = norm(x)

    rms = torch.sqrt(
        x.pow(2).mean(dim=-1, keepdim=True) + 1e-6
    )

    expected = x / rms

    assert torch.allclose(output, expected, atol=1e-6)


def test_gradients():
    norm = RMSNorm(8)

    x = torch.randn(2, 8, requires_grad=True)

    output = norm(x)

    loss = output.sum()

    loss.backward()

    assert x.grad is not None
    assert norm.weight.grad is not None


def test_custom_epsilon():
    norm = RMSNorm(16, eps=1e-5)

    assert norm.eps == 1e-5