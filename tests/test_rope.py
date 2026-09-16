import torch
import pytest

from src.rope import RotaryEmbedding


def test_output_shapes():
    batch_size = 2
    num_heads = 4
    sequence_length = 16
    head_dim = 32

    q = torch.randn(
        batch_size,
        num_heads,
        sequence_length,
        head_dim,
    )

    k = torch.randn_like(q)

    rope = RotaryEmbedding(head_dim)

    q_rotated, k_rotated = rope(q, k)

    assert q_rotated.shape == q.shape
    assert k_rotated.shape == k.shape


def test_q_and_k_are_rotated():
    torch.manual_seed(42)

    q = torch.randn(1, 2, 8, 16)
    k = torch.randn_like(q)

    rope = RotaryEmbedding(16)

    q_rotated, k_rotated = rope(q, k)

    # Position 0 has zero rotation, so it should remain unchanged.
    assert torch.allclose(
        q_rotated[:, :, 0, :],
        q[:, :, 0, :],
        atol=1e-6,
    )

    assert torch.allclose(
        k_rotated[:, :, 0, :],
        k[:, :, 0, :],
        atol=1e-6,
    )

    # Later positions should generally change.
    assert not torch.allclose(
        q_rotated[:, :, 1, :],
        q[:, :, 1, :],
    )


def test_rope_matches_manual_rotation():
    q = torch.tensor(
        [[
            [
                [1.0, 2.0, 3.0, 4.0],
                [1.0, 2.0, 3.0, 4.0],
            ]
        ]]
    )

    k = q.clone()

    rope = RotaryEmbedding(
        head_dim=4,
        base=10000.0,
    )

    q_rotated, _ = rope(q, k)

    # Position 1.
    inv_freq = 1.0 / (
        10000.0
        ** (
            torch.arange(0, 4, 2, dtype=torch.float32)
            / 4
        )
    )

    angles = inv_freq

    cos = torch.cos(angles)
    sin = torch.sin(angles)

    expected = torch.tensor([
        1.0 * cos[0] - 2.0 * sin[0],
        1.0 * sin[0] + 2.0 * cos[0],
        3.0 * cos[1] - 4.0 * sin[1],
        3.0 * sin[1] + 4.0 * cos[1],
    ])

    assert torch.allclose(
        q_rotated[0, 0, 1],
        expected,
        atol=1e-6,
    )


def test_variable_sequence_lengths():
    rope = RotaryEmbedding(16)

    for sequence_length in [1, 4, 8, 32]:
        q = torch.randn(1, 2, sequence_length, 16)
        k = torch.randn_like(q)

        q_rotated, k_rotated = rope(q, k)

        assert q_rotated.shape == q.shape
        assert k_rotated.shape == k.shape


def test_odd_head_dimension_fails():
    with pytest.raises(ValueError):
        RotaryEmbedding(15)


def test_invalid_qk_shape_fails():
    rope = RotaryEmbedding(16)

    q = torch.randn(1, 2, 8, 16)
    k = torch.randn(1, 2, 8, 32)

    with pytest.raises(ValueError):
        rope(q, k)