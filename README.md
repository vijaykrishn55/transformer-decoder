# Modern Transformer Components from Scratch

A small PyTorch implementation of some modern Transformer components, built as part of a hands-on assessment.

## What I implemented

* RMSNorm
* Rotary Position Embeddings (RoPE)
* Grouped Query Attention (GQA)
* KV Cache
* SwiGLU
* Transformer Decoder Block
* Cached and non-cached inference
* BF16 support

The decoder uses a simple Pre-Norm structure:

```text
Input
 ↓
RMSNorm
 ↓
GQA + RoPE
 ↓
Residual
 ↓
RMSNorm
 ↓
SwiGLU
 ↓
Residual
 ↓
Output
```

## Setup

```bash
pip install -r requirements.txt
```

Run the tests:

```bash
python -m pytest -v
```

Current result:

```text
52 passed
```

## Benchmark

Benchmarked on Tesla T4 (CUDA, torch 2.11.0+cu130) with warmup 2 and 10 timed repeats; median reported. Model: hidden size 32, query heads 4, KV heads 2, head dim 8, FFN size 64, 9,280 parameters, seed 42. Sequence lengths 32/64/128/256 and batch sizes 1/2/4 were tested. Each configuration uses `prompt_length = sequence_length / 2` and `decode_tokens = sequence_length / 2`. The cached path prefills once and then processes one token at a time; the recompute path recomputes the full prefix at each generated position. Both include prefill.

| Seq len | Batch | Cached total median (ms) | Recompute total median (ms) | Cached decode (ms/token) | Recompute decode (ms/token) | Max abs diff |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 1 | 17.480 | 16.891 | 1.092 | 1.056 | 1.94e-07 |
| 32 | 2 | 17.893 | 17.827 | 1.118 | 1.114 | 1.94e-07 |
| 32 | 4 | 17.520 | 17.367 | 1.095 | 1.085 | 1.94e-07 |
| 64 | 1 | 35.105 | 34.181 | 1.097 | 1.068 | 1.79e-07 |
| 64 | 2 | 32.838 | 36.131 | 1.026 | 1.129 | 1.79e-07 |
| 64 | 4 | 36.701 | 35.434 | 1.147 | 1.107 | 1.79e-07 |
| 128 | 1 | 67.688 | 66.940 | 1.058 | 1.046 | 1.49e-07 |
| 128 | 2 | 69.448 | 65.927 | 1.085 | 1.030 | 1.64e-07 |
| 128 | 4 | 70.543 | 66.164 | 1.102 | 1.034 | 1.86e-07 |
| 256 | 1 | 128.632 | 130.372 | 1.005 | 1.019 | 1.94e-07 |
| 256 | 2 | 129.186 | 142.451 | 1.009 | 1.113 | 2.24e-07 |
| 256 | 4 | 130.902 | 131.928 | 1.023 | 1.031 | 2.31e-07 |

All outputs matched (`outputs_match = true`) and were finite. Maximum absolute output difference across all configurations was:

```text
2.31e-07
```

So the cached and recompute versions produce effectively the same output across all tested configurations.

## Model

The decoder has **9,280 parameters**.

The implementation was kept small so it could be tested locally on CPU without needing a GPU.

## Project Structure

```text
src/
├── normalization.py
├── rope.py
├── attention.py
├── kv_cache.py
├── feed_forward.py
└── decoder.py

tests/
├── test_rmsnorm.py
├── test_rope.py
├── test_gqa.py
├── test_kv_cache.py
├── test_swiglu.py
├── test_decoder.py
└── test_mixed_precision.py

benchmarks/
├── benchmark.py
└── model_info.py
```

## Notes

The main thing I wanted to verify was that the individual components work correctly and that KV caching gives the same results as normal inference.

There are still things that could be improved, especially the cache implementation and performance for longer sequences.

## Evaluation with a real text corpus

A separate evaluation harness uses the WikiText-2 raw test split tokenized with GPT-2 BPE to create reproducible workload sequences. Since this repository contains a decoder block rather than a complete language model, token IDs are mapped through a fixed seeded random embedding table to the existing 32-dimensional hidden size. This supports workload and runtime validation, not language-quality evaluation.