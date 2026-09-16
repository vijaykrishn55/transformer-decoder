import torch

from src.decoder import TransformerDecoderBlock


def test_bfloat16_forward():
    model = TransformerDecoderBlock(
        hidden_dim=32,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=8,
        ffn_dim=64,
    )

    model = model.to(dtype=torch.bfloat16)
    model.eval()

    x = torch.randn(
        1,
        4,
        32,
        dtype=torch.bfloat16,
    )

    with torch.no_grad():
        output = model(x)

    assert output.shape == x.shape
    assert output.dtype == torch.bfloat16
    assert torch.isfinite(output).all()