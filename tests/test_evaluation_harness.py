import torch

from evaluation.benchmark import (
    cached_generation,
    create_model,
    create_token_embedding,
    estimate_kv_cache_bytes,
    recompute_generation,
    token_ids_to_hidden,
)


def test_token_ids_create_expected_hidden_state_shape():
    embedding = create_token_embedding(seed=42, device=torch.device("cpu"))
    token_ids = torch.tensor([[10, 20, 30, 40]])

    hidden = token_ids_to_hidden(token_ids, embedding)

    assert hidden.shape == (1, 4, 32)
    assert torch.isfinite(hidden).all()


def test_cached_generation_matches_full_prefix_recomputation():
    device = torch.device("cpu")
    model = create_model(seed=42, device=device)
    embedding = create_token_embedding(seed=42, device=device)
    token_ids = torch.tensor([[11, 12, 13, 14, 15, 16, 17, 18]])
    hidden = token_ids_to_hidden(token_ids, embedding)

    cached = cached_generation(model, hidden, prompt_length=4)
    recomputed = recompute_generation(model, hidden, prompt_length=4)

    assert cached.shape == (1, 4, 32)
    assert torch.allclose(cached, recomputed, atol=1e-5, rtol=1e-5)


def test_kv_cache_size_estimate():
    # 2 (K and V) * batch 1 * 2 KV heads * 16 tokens * head_dim 8 * 4 bytes.
    assert estimate_kv_cache_bytes(batch_size=1, sequence_length=16) == 2048
