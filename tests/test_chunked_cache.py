import pytest
import torch

from src.decoder import TransformerDecoderBlock
from src.kv_cache import KVCache


@pytest.mark.parametrize(
    "chunks",
    [
        [2, 2, 2],
        [3, 1, 2],
        [4, 2],
        [1, 3, 2],
        [1, 1, 1, 1, 1, 1],
    ],
)
def test_chunked_cached_inference_matches_full_sequence(chunks):
    torch.manual_seed(42)
    model = TransformerDecoderBlock(
        hidden_dim=32,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=8,
        ffn_dim=64,
    ).eval()
    x = torch.randn(1, sum(chunks), 32)

    with torch.inference_mode():
        expected = model(x)
        cache = KVCache()
        outputs = []
        start = 0
        for chunk_size in chunks:
            chunk = x[:, start : start + chunk_size, :]
            outputs.append(model(chunk, cache=cache))
            start += chunk_size
        actual = torch.cat(outputs, dim=1)

    assert torch.allclose(expected, actual, atol=1e-5, rtol=1e-5)
    assert cache.key_cache.shape[2] == x.shape[1]
    assert cache.value_cache.shape[2] == x.shape[1]
