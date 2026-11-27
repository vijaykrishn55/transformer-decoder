import time


import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch


from src.decoder import TransformerDecoderBlock
from src.kv_cache import KVCache


def create_model():
    model = TransformerDecoderBlock(
        hidden_dim=32,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=8,
        ffn_dim=64,
    )

    model.eval()
    return model


def benchmark_full_sequence(model, x):
    start = time.perf_counter()

    with torch.no_grad():
        output = model(x)

    elapsed = time.perf_counter() - start

    return output, elapsed


def benchmark_cached(model, x):
    cache = KVCache()
    outputs = []

    start = time.perf_counter()

    with torch.no_grad():
        for position in range(x.shape[1]):
            token = x[:, position:position + 1, :]

            output = model(
                token,
                cache=cache,
            )

            outputs.append(output)

    elapsed = time.perf_counter() - start

    return torch.cat(outputs, dim=1), elapsed


def main():
    torch.manual_seed(42)

    model = create_model()

    batch_size = 1
    sequence_length = 32
    hidden_dim = 32

    x = torch.randn(
        batch_size,
        sequence_length,
        hidden_dim,
    )

    full_output, full_time = benchmark_full_sequence(
        model,
        x,
    )

    cached_output, cached_time = benchmark_cached(
        model,
        x,
    )

    difference = torch.max(
        torch.abs(full_output - cached_output)
    ).item()

    print("=" * 50)
    print("Transformer Benchmark")
    print("=" * 50)

    print(f"Sequence length : {sequence_length}")
    print(f"Hidden dimension: {hidden_dim}")

    print()
    print(f"Full inference  : {full_time * 1000:.3f} ms")
    print(f"Cached inference: {cached_time * 1000:.3f} ms")

    print()
    print(f"Maximum output difference: {difference:.8f}")

    print()
    print("Numerical match:",
          torch.allclose(
              full_output,
              cached_output,
              atol=1e-5,
              rtol=1e-5,
          ))


if __name__ == "__main__":
    main()