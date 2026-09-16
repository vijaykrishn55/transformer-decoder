import torch
import torch.nn as nn


class RotaryEmbedding(nn.Module):
    """
    Rotary Position Embedding (RoPE).

    Applies rotary positional embeddings to Query and Key tensors.

    Expected input shape:
        [batch, heads, sequence_length, head_dim]
    """

    def __init__(
        self,
        head_dim: int,
        base: float = 10000.0,
    ):
        super().__init__()

        if head_dim % 2 != 0:
            raise ValueError("head_dim must be even.")

        self.head_dim = head_dim
        self.base = base

        inv_freq = 1.0 / (
            base
            ** (
                torch.arange(
                    0,
                    head_dim,
                    2,
                    dtype=torch.float32,
                )
                / head_dim
            )
        )

        self.register_buffer(
            "inv_freq",
            inv_freq,
        )

    def _build_cos_sin(
        self,
        sequence_length: int,
        device: torch.device,
        dtype: torch.dtype,
        position_offset: int = 0,
    ):
        positions = torch.arange(
            position_offset,
            position_offset + sequence_length,
            device=device,
            dtype=self.inv_freq.dtype,
        )

        frequencies = torch.outer(
            positions,
            self.inv_freq,
        )

        # Each frequency applies to a pair:
        # [f0, f0, f1, f1, ...]
        frequencies = torch.repeat_interleave(
            frequencies,
            repeats=2,
            dim=-1,
        )

        cos = frequencies.cos()
        sin = frequencies.sin()

        # [T, D] -> [1, 1, T, D]
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)

        return (
            cos.to(dtype=dtype),
            sin.to(dtype=dtype),
        )

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        """
        Rotate each adjacent pair:

        [x0, x1, x2, x3]
            ->
        [-x1, x0, -x3, x2]
        """

        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]

        rotated = torch.stack(
            (-x_odd, x_even),
            dim=-1,
        )

        return rotated.flatten(-2)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        position_offset: int = 0,
    ):
        if q.ndim != 4 or k.ndim != 4:
            raise ValueError(
                "Q and K must have shape [B, H, T, D]."
            )

        if q.shape[0] != k.shape[0]:
            raise ValueError(
                "Q and K must have the same batch size."
            )

        if q.shape[2] != k.shape[2]:
            raise ValueError(
                "Q and K must have the same sequence length."
            )

        if q.shape[3] != k.shape[3]:
            raise ValueError(
                "Q and K must have the same head dimension."
            )

        if q.shape[-1] != self.head_dim:
            raise ValueError(
                f"Expected head_dim={self.head_dim}, "
                f"got {q.shape[-1]}"
            )

        sequence_length = q.shape[-2]

        cos, sin = self._build_cos_sin(
            sequence_length=sequence_length,
            device=q.device,
            dtype=q.dtype,
            position_offset=position_offset,
        )

        q_rotated = (
            q * cos
            + self._rotate_half(q) * sin
        )

        k_rotated = (
            k * cos
            + self._rotate_half(k) * sin
        )

        return q_rotated, k_rotated