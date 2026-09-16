import torch
import torch.nn as nn

from src.normalization import RMSNorm
from src.attention import GroupedQueryAttention
from src.feed_forward import SwiGLU
from src.kv_cache import KVCache


class TransformerDecoderBlock(nn.Module):
    """
    Pre-Norm Transformer Decoder Block.

    Architecture:

        x
        │
        ├── RMSNorm → GQA ──┐
        │                   │
        └───────────────────+ → x1
                            │
                            ├── RMSNorm → SwiGLU ──┐
                            │                      │
                            └──────────────────────+ → output

    Input:
        [batch, sequence_length, hidden_dim]

    Output:
        [batch, sequence_length, hidden_dim]
    """

    def __init__(
        self,
        hidden_dim: int,
        num_query_heads: int,
        num_kv_heads: int,
        head_dim: int,
        ffn_dim: int,
    ):
        super().__init__()

        self.norm1 = RMSNorm(hidden_dim)
        self.attention = GroupedQueryAttention(
            hidden_dim=hidden_dim,
            num_query_heads=num_query_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
        )

        self.norm2 = RMSNorm(hidden_dim)
        self.feed_forward = SwiGLU(
            hidden_dim=hidden_dim,
            ffn_dim=ffn_dim,
        )

    def forward(
        self,
        x: torch.Tensor,
        cache: KVCache | None = None,
    ) -> torch.Tensor:

        # Attention sublayer
        normalized_x = self.norm1(x)

        attention_output = self.attention(
            normalized_x,
            cache=cache,
        )

        x = x + attention_output

        # Feed-forward sublayer
        normalized_x = self.norm2(x)

        feed_forward_output = self.feed_forward(
            normalized_x
        )

        x = x + feed_forward_output

        return x