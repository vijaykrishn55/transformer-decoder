"""Download WikiText-2 and prepare reproducible GPT-2-tokenized workloads.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "evaluation" / "data" / "wikitext2_test.npz"
DEFAULT_METADATA = ROOT / "evaluation" / "data" / "wikitext2_test_metadata.json"
DATASET_ID = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"
TOKENIZER_ID = "openai-community/gpt2"


def pack_tokenized_texts(texts: Iterable[str], tokenizer, eos_token_id: int) -> list[int]:
    """Tokenize non-empty corpus rows and separate rows with EOS tokens."""
    token_ids: list[int] = []
    for text in texts:
        if not isinstance(text, str) or not text.strip():
            continue
        row_ids = tokenizer.encode(text, add_special_tokens=False)
        if row_ids:
            token_ids.extend(row_ids)
            token_ids.append(eos_token_id)
    return token_ids


def make_windows(
    token_ids: list[int],
    sequence_length: int,
    sample_count: int,
    seed: int,
) -> np.ndarray:
    """Make non-overlapping fixed-length windows and sample them reproducibly."""
    usable_count = len(token_ids) // sequence_length
    if usable_count == 0:
        raise ValueError(
            f"Not enough tokens ({len(token_ids)}) for sequence length {sequence_length}."
        )

    usable = np.asarray(
        token_ids[: usable_count * sequence_length], dtype=np.int32
    ).reshape(usable_count, sequence_length)

    take = min(sample_count, usable_count)
    rng = np.random.default_rng(seed + sequence_length)
    chosen = np.sort(rng.choice(usable_count, size=take, replace=False))
    return usable[chosen]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument(
        "--lengths", type=int, nargs="+", default=[32, 64, 128, 256]
    )
    parser.add_argument("--samples-per-length", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.samples_per_length < 1:
        raise ValueError("--samples-per-length must be at least 1")
    if any(length < 2 for length in args.lengths):
        raise ValueError("Every sequence length must be at least 2")

    print(f"Loading {DATASET_ID} ({DATASET_CONFIG}), test split...")
    dataset = load_dataset(DATASET_ID, DATASET_CONFIG, split="test")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID, use_fast=True)

    texts = dataset["text"]
    token_ids = pack_tokenized_texts(
        texts,
        tokenizer,
        tokenizer.eos_token_id,
    )

    arrays: dict[str, np.ndarray] = {}
    for length in sorted(set(args.lengths)):
        windows = make_windows(
            token_ids,
            sequence_length=length,
            sample_count=args.samples_per_length,
            seed=args.seed,
        )
        arrays[f"sequences_{length}"] = windows
        print(
            f"length={length:>4} | samples={len(windows):>4} | "
            f"tokens={windows.size:>8,}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.metadata.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)

    metadata = {
        "dataset_id": DATASET_ID,
        "dataset_config": DATASET_CONFIG,
        "split": "test",
        "source_rows": len(texts),
        "non_empty_source_rows": sum(
            isinstance(text, str) and bool(text.strip()) for text in texts
        ),
        "tokenizer": TOKENIZER_ID,
        "token_count_before_windowing": len(token_ids),
        "sequence_lengths": sorted(set(args.lengths)),
        "samples_per_length_requested": args.samples_per_length,
        "seed": args.seed,
        "special_token_handling": (
            "GPT-2 EOS token appended after each non-empty source row. "
            "Rows are then packed into contiguous fixed-length windows."
        ),
        "input_representation_note": (
            "This file contains real-corpus GPT-2 token IDs. The benchmark maps "
            "IDs to a fixed, seeded random 32-dimensional embedding table because "
            "the repository decoder has no pretrained embedding layer. These are "
            "workload inputs, not semantic pretrained embeddings."
        ),
        "license_note": (
            "The Hugging Face dataset card describes a CC BY-SA license. Its page "
            "metadata lists CC-BY-SA-3.0 and GFDL, while the card's licensing "
            "section says CC BY-SA 4.0. Verify the exact applicable terms before "
            "redistributing corpus data. This project downloads the data at runtime."
        ),
    }
    args.metadata.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"\nSaved token sequences: {args.output}")
    print(f"Saved metadata:        {args.metadata}")


if __name__ == "__main__":
    main()
