import torch
import torch.nn as nn
from src.rope import RotaryEmbedding
from src.kv_cache import KVCache

class GroupedQueryAttention(nn.Module):
    """
    Grouped Query Attention with Q/K/V projections
    and causal self-attention.

    Input:
        x -> [batch, sequence_length, hidden_dim]

    Output:
        [batch, sequence_length, hidden_dim]
    """

    def __init__(
        self,
        hidden_dim: int,
        num_query_heads: int,
        num_kv_heads: int,
        head_dim: int,
    ):
        super().__init__()

        if hidden_dim != num_query_heads * head_dim:
            raise ValueError(
                "hidden_dim must equal "
                "num_query_heads * head_dim."
            )

        if num_query_heads % num_kv_heads != 0:
            raise ValueError(
                "num_query_heads must be divisible by "
                "num_kv_heads."
            )

        self.hidden_dim = hidden_dim
        self.num_query_heads = num_query_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim

        self.group_size = (
            num_query_heads // num_kv_heads
        )

        self.rope = RotaryEmbedding(
            head_dim=head_dim,
        )

        self.q_proj = nn.Linear(
            hidden_dim,
            num_query_heads * head_dim,
            bias=False,
        )

        self.k_proj = nn.Linear(
            hidden_dim,
            num_kv_heads * head_dim,
            bias=False,
        )

        self.v_proj = nn.Linear(
            hidden_dim,
            num_kv_heads * head_dim,
            bias=False,
        )

        self.out_proj = nn.Linear(
            num_query_heads * head_dim,
            hidden_dim,
            bias=False,
        )

    def _split_heads(
        self,
        x: torch.Tensor,
        num_heads: int,
    ) -> torch.Tensor:
        batch_size, sequence_length, _ = x.shape

        x = x.view(
            batch_size,
            sequence_length,
            num_heads,
            self.head_dim,
        )

        return x.transpose(1, 2)

    def _repeat_kv(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, kv_heads, sequence_length, head_dim = x.shape

        x = x.unsqueeze(2)

        x = x.expand(
            batch_size,
            kv_heads,
            self.group_size,
            sequence_length,
            head_dim,
        )

        return x.reshape(
            batch_size,
            self.num_query_heads,
            sequence_length,
            head_dim,
        )

    def forward(
        self,
        x: torch.Tensor,
        cache: KVCache | None = None,
    ) -> torch.Tensor:

        batch_size, sequence_length, _ = x.shape

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = self._split_heads(
            q,
            self.num_query_heads,
        )

        k = self._split_heads(
            k,
            self.num_kv_heads,
        )

        v = self._split_heads(
            v,
            self.num_kv_heads,
        )
        position_offset = 0

        if cache is not None:
            if cache.key_cache is not None:
                position_offset = cache.key_cache.shape[2]

        q, k = self.rope(
            q,
            k,
            position_offset=position_offset,
        )

        if cache is not None:
            k, v = cache.update(k, v)

        k = self._repeat_kv(k)
        v = self._repeat_kv(v)

        scores = torch.matmul(
            q,
            k.transpose(-2, -1),
        )

        scores = scores / (
            self.head_dim ** 0.5
        )

        query_length = q.shape[-2]
        key_length = k.shape[-2]

        if query_length == key_length:
            causal_mask = torch.triu(
                torch.ones(
                    query_length,
                    key_length,
                    device=x.device,
                    dtype=torch.bool,
                ),
                diagonal=1,
            )
        else:
            query_positions = torch.arange(
                position_offset,
                position_offset + query_length,
                device=x.device,
            )

            key_positions = torch.arange(
                key_length,
                device=x.device,
            )

            causal_mask = (
                key_positions.unsqueeze(0)
                > query_positions.unsqueeze(1)
            )

        scores = scores.masked_fill(
            causal_mask,
            float("-inf"),
        )

        scores = scores.masked_fill(
            causal_mask,
            float("-inf"),
        )

        attention_weights = torch.softmax(
            scores,
            dim=-1,
        )

        output = torch.matmul(
            attention_weights,
            v,
        )

        output = output.transpose(
            1,
            2,
        ).contiguous()

        output = output.view(
            batch_size,
            sequence_length,
            self.hidden_dim,
        )

        return self.out_proj(output)