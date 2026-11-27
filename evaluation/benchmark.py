"""Evaluate the decoder block on WikiText-derived token workloads.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.decoder import TransformerDecoderBlock
from src.kv_cache import KVCache


DEFAULT_DATA = ROOT / "evaluation" / "data" / "wikitext2_test.npz"
DEFAULT_RESULTS = ROOT / "evaluation" / "results"
HIDDEN_DIM = 32
NUM_QUERY_HEADS = 4
NUM_KV_HEADS = 2
HEAD_DIM = 8
FFN_DIM = 64
GPT2_VOCAB_SIZE = 50257


def create_model(seed: int, device: torch.device) -> TransformerDecoderBlock:
    torch.manual_seed(seed)
    model = TransformerDecoderBlock(
        hidden_dim=HIDDEN_DIM,
        num_query_heads=NUM_QUERY_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        ffn_dim=FFN_DIM,
    )
    return model.to(device).eval()


def create_token_embedding(seed: int, device: torch.device) -> nn.Embedding:
    """Create a reproducible, non-pretrained token embedding lookup table."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    embedding = nn.Embedding(GPT2_VOCAB_SIZE, HIDDEN_DIM)
    with torch.no_grad():
        values = torch.randn(
            embedding.weight.shape,
            generator=generator,
            dtype=embedding.weight.dtype,
        ) * 0.02
        embedding.weight.copy_(values)
    embedding.requires_grad_(False)
    return embedding.to(device).eval()


def token_ids_to_hidden(
    token_ids: torch.Tensor,
    embedding: nn.Embedding,
) -> torch.Tensor:
    if token_ids.ndim != 2:
        raise ValueError("token_ids must have shape [batch, sequence_length]")
    if token_ids.numel() and (
        token_ids.min().item() < 0 or token_ids.max().item() >= embedding.num_embeddings
    ):
        raise ValueError("token ID is outside the configured embedding vocabulary")
    return embedding(token_ids.long())


def cached_generation(
    model: TransformerDecoderBlock,
    hidden: torch.Tensor,
    prompt_length: int,
) -> torch.Tensor:
    """Prefill once, then process each subsequent input with the KV cache."""
    if not 1 <= prompt_length < hidden.shape[1]:
        raise ValueError("prompt_length must be between 1 and sequence_length - 1")

    cache = KVCache()
    outputs: list[torch.Tensor] = []
    with torch.inference_mode():
        model(hidden[:, :prompt_length, :], cache=cache)
        for position in range(prompt_length, hidden.shape[1]):
            output = model(
                hidden[:, position : position + 1, :],
                cache=cache,
            )
            outputs.append(output)
    return torch.cat(outputs, dim=1)


def recompute_generation(
    model: TransformerDecoderBlock,
    hidden: torch.Tensor,
    prompt_length: int,
) -> torch.Tensor:
    """Reference path: recompute the entire prefix for every next position."""
    if not 1 <= prompt_length < hidden.shape[1]:
        raise ValueError("prompt_length must be between 1 and sequence_length - 1")

    outputs: list[torch.Tensor] = []
    with torch.inference_mode():
        model(hidden[:, :prompt_length, :])
        for position in range(prompt_length, hidden.shape[1]):
            output = model(hidden[:, : position + 1, :])
            outputs.append(output[:, -1:, :])
    return torch.cat(outputs, dim=1)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure(
    fn: Callable[[], object],
    device: torch.device,
    warmup: int,
    repeats: int,
) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    synchronize(device)

    durations: list[float] = []
    for _ in range(repeats):
        synchronize(device)
        start = time.perf_counter()
        fn()
        synchronize(device)
        durations.append((time.perf_counter() - start) * 1000.0)

    return {
        "median_ms": float(statistics.median(durations)),
        "p90_ms": float(np.percentile(durations, 90)),
        "min_ms": float(min(durations)),
    }


def full_forward(model: TransformerDecoderBlock, hidden: torch.Tensor) -> torch.Tensor:
    with torch.inference_mode():
        return model(hidden)


def peak_cuda_memory(fn: Callable[[], object], device: torch.device) -> int | None:
    if device.type != "cuda":
        return None
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    fn()
    synchronize(device)
    return int(torch.cuda.max_memory_allocated(device))


def estimate_kv_cache_bytes(
    batch_size: int,
    sequence_length: int,
    dtype: torch.dtype = torch.float32,
) -> int:
    """Theoretical K+V tensor storage for this one decoder block."""
    element_size = torch.empty((), dtype=dtype).element_size()
    return (
        2
        * batch_size
        * NUM_KV_HEADS
        * sequence_length
        * HEAD_DIM
        * element_size
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--lengths", type=int, nargs="+", default=[32, 64, 128, 256])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--max-samples", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.data.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {args.data}. Run evaluation/prepare_dataset.py first."
        )
    if args.repeats < 1 or args.warmup < 0 or args.max_samples < 1:
        raise ValueError("repeats/max-samples must be positive and warmup non-negative")
    if args.threads < 1:
        raise ValueError("--threads must be at least 1")
    if any(batch_size > args.max_samples for batch_size in args.batch_sizes):
        raise ValueError("--max-samples must be at least the largest requested batch size")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    torch.set_num_threads(args.threads)

    data = np.load(args.data)
    model = create_model(args.seed, device)
    embedding = create_token_embedding(args.seed, device)
    rows: list[dict[str, object]] = []

    for length in args.lengths:
        key = f"sequences_{length}"
        if key not in data:
            raise KeyError(f"{key} missing from {args.data}; prepare this length first")
        token_sequences = data[key]

        for batch_size in args.batch_sizes:
            if batch_size > len(token_sequences):
                raise ValueError(
                    f"Requested batch size {batch_size}, but only {len(token_sequences)} "
                    f"sequences are available for length {length}."
                )
            token_batch = torch.as_tensor(
                token_sequences[:batch_size],
                dtype=torch.long,
                device=device,
            )
            hidden = token_ids_to_hidden(token_batch, embedding)
            prompt_length = max(1, length // 2)

            with torch.inference_mode():
                full_output = model(hidden)
                cached_output = cached_generation(model, hidden, prompt_length)
                recomputed_output = recompute_generation(model, hidden, prompt_length)

            if not torch.isfinite(full_output).all():
                raise AssertionError(f"Non-finite full-forward output at length={length}")
            if not torch.isfinite(cached_output).all():
                raise AssertionError(f"Non-finite cached output at length={length}")

            max_difference = float(
                (cached_output - recomputed_output).abs().max().item()
            )
            outputs_match = bool(
                torch.allclose(cached_output, recomputed_output, atol=1e-5, rtol=1e-5)
            )
            if not outputs_match:
                raise AssertionError(
                    f"Cached output mismatch at length={length}, batch={batch_size}; "
                    f"max_abs_diff={max_difference}"
                )

            full_timing = measure(
                lambda: full_forward(model, hidden), device, args.warmup, args.repeats
            )
            cached_timing = measure(
                lambda: cached_generation(model, hidden, prompt_length),
                device,
                args.warmup,
                args.repeats,
            )
            recompute_timing = measure(
                lambda: recompute_generation(model, hidden, prompt_length),
                device,
                args.warmup,
                args.repeats,
            )

            full_peak = peak_cuda_memory(lambda: full_forward(model, hidden), device)
            cached_peak = peak_cuda_memory(
                lambda: cached_generation(model, hidden, prompt_length), device
            )

            row: dict[str, object] = {
                "sequence_length": length,
                "batch_size": int(hidden.shape[0]),
                "prompt_length": prompt_length,
                "decode_tokens": length - prompt_length,
                "full_forward_median_ms": full_timing["median_ms"],
                "full_forward_p90_ms": full_timing["p90_ms"],
                "cached_total_median_ms": cached_timing["median_ms"],
                "cached_total_p90_ms": cached_timing["p90_ms"],
                "recompute_total_median_ms": recompute_timing["median_ms"],
                "recompute_total_p90_ms": recompute_timing["p90_ms"],
                "cached_decode_ms_per_token": cached_timing["median_ms"] / (length - prompt_length),
                "recompute_decode_ms_per_token": recompute_timing["median_ms"] / (length - prompt_length),
                "max_abs_output_difference": max_difference,
                "outputs_match": outputs_match,
                "all_outputs_finite": True,
                "theoretical_kv_cache_bytes": estimate_kv_cache_bytes(
                    int(hidden.shape[0]), length
                ),
                "full_forward_peak_cuda_bytes": full_peak,
                "cached_peak_cuda_bytes": cached_peak,
            }
            rows.append(row)
            print(
                f"L={length:>3} B={hidden.shape[0]} | "
                f"full={full_timing['median_ms']:.3f} ms | "
                f"cached-gen={cached_timing['median_ms']:.3f} ms | "
                f"recompute-gen={recompute_timing['median_ms']:.3f} ms | "
                f"max-diff={max_difference:.2e}"
            )

    args.results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.results_dir / "benchmark_results.csv"
    json_path = args.results_dir / "benchmark_results.json"

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    hardware = {
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cpu_threads": torch.get_num_threads(),
    }
    report = {
        "project": "transformer-decoder",
        "evaluation_type": "decoder-block correctness and performance microbenchmark",
        "dataset_file": str(args.data),
        "input_representation": (
            "WikiText-2 test split tokenized with GPT-2 BPE; token IDs mapped to a fixed "
            "seeded random 32-dimensional embedding table. The embedding table is not pretrained."
        ),
        "model": {
            "hidden_dim": HIDDEN_DIM,
            "query_heads": NUM_QUERY_HEADS,
            "kv_heads": NUM_KV_HEADS,
            "head_dim": HEAD_DIM,
            "ffn_dim": FFN_DIM,
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "seed": args.seed,
        },
        "methodology": {
            "warmup_runs": args.warmup,
            "timed_repeats": args.repeats,
            "latency_statistic": "median and p90",
            "generation_comparison": (
                "KV path prefills once and then processes one token at a time; reference path "
                "recomputes the full prefix at each generated position. Both include prefill."
            ),
            "scope_limitations": [
                "This repository contains one decoder block, not a complete language model.",
                "There is no pretrained token embedding, LM head, sampling loop, or trained checkpoint.",
                "This evaluates tensor correctness and runtime, not next-token quality or perplexity.",
                "The random embedding lookup is deterministic workload construction, not semantic embedding evaluation.",
            ],
        },
        "hardware": hardware,
        "results": rows,
    }
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nCSV results:  {csv_path}")
    print(f"JSON results: {json_path}")
    print("PASS: output finiteness and cached-vs-recomputed decode consistency checks passed.")


if __name__ == "__main__":
    main()
