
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
44 passed
```

## Benchmark

Tested with:

```text
Hidden size: 32
Sequence length: 32
Query heads: 4
KV heads: 2
FFN size: 64
```

|                  |      Time |
| ---------------- | --------: |
| Normal inference | 61.696 ms |
| Cached inference | 35.840 ms |

Maximum difference between the two outputs was:

```text
0.00000024
```

So the cached and normal versions produce effectively the same output for the test.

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
