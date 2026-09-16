import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """
    Root Mean Square Normalization.

    RMSNorm normalizes the input based on its root mean square
    without subtracting the mean.

    Args:
        hidden_dim: Size of the last dimension of the input.
        eps: Small value added for numerical stability.
    """

    def __init__(self, hidden_dim: int, eps: float = 1e-6):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.eps = eps

        # Learnable scaling parameter.
        # Initialized to 1 so the normalization starts
        # without changing the normalized magnitude.
        self.weight = nn.Parameter(torch.ones(hidden_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute mean of squared values along the last dimension.
        variance = x.pow(2).mean(dim=-1, keepdim=True)

        # Compute inverse RMS for numerical stability.
        inverse_rms = torch.rsqrt(variance + self.eps)

        # Normalize and apply learnable scaling.
        output = x * inverse_rms * self.weight

        return output