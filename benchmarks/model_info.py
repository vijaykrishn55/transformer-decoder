import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from src.decoder import TransformerDecoderBlock


def main():
    model = TransformerDecoderBlock(
        hidden_dim=32,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=8,
        ffn_dim=64,
    )

    total_params = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_params = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("=" * 50)
    print("Transformer Decoder Model")
    print("=" * 50)

    print(f"Hidden dimension : {model.attention.hidden_dim}")
    print(f"Query heads      : {model.attention.num_query_heads}")
    print(f"KV heads         : {model.attention.num_kv_heads}")
    print(f"Head dimension   : {model.attention.head_dim}")
    print(f"GQA group size   : {model.attention.group_size}")
    print(f"FFN dimension    : {model.feed_forward.ffn_dim}")

    print()
    print(f"Total parameters     : {total_params:,}")
    print(f"Trainable parameters : {trainable_params:,}")

    print()
    print("Components:")
    print("  ✓ RMSNorm")
    print("  ✓ RoPE")
    print("  ✓ GQA")
    print("  ✓ KV Cache")
    print("  ✓ SwiGLU")
    print("  ✓ Residual connections")


if __name__ == "__main__":
    main()