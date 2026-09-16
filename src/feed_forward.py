import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    """
    SwiGLU Feed-Forward Network.

    Formula:

        hidden = SiLU(gate_proj(x)) * up_proj(x)
        output = down_proj(hidden)

    Input shape:
        [batch, sequence_length, hidden_dim]

    Output shape:
        [batch, sequence_length, hidden_dim]
    """

    def __init__(
        self,
        hidden_dim: int,
        ffn_dim: int,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.ffn_dim = ffn_dim

        self.gate_proj = nn.Linear(
            hidden_dim,
            ffn_dim,
            bias=False,
        )

        self.up_proj = nn.Linear(
            hidden_dim,
            ffn_dim,
            bias=False,
        )

        self.down_proj = nn.Linear(
            ffn_dim,
            hidden_dim,
            bias=False,
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        gate = self.gate_proj(x)

        up = self.up_proj(x)

        hidden = F.silu(gate) * up

        output = self.down_proj(hidden)

        return output