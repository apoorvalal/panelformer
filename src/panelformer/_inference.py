"""Full-axis inference. Each attention query sees all keys at their original positions."""

import numpy as np
import torch
from torch.nn import functional as F

from ._network import apply_rotary


def _query_chunks(module, x, k, step):
    """Bound math-backend memory by splitting queries only, after RoPE."""
    q = module.split_heads(module.q_proj(x))
    keys = module.split_heads(module.k_proj(x))
    v = module.split_heads(module.v_proj(x))
    cos, sin = module.rope(q.size(2) - k, q.device, q.dtype)
    q = apply_rotary(q, cos, sin, k, module.rotary_dimension)
    keys = apply_rotary(keys, cos, sin, k, module.rotary_dimension)
    out = torch.empty_like(v)
    for i in range(0, x.size(1), step):
        out[:, :, i : i + step].copy_(
            F.scaled_dot_product_attention(
                q[:, :, i : i + step], keys, v, dropout_p=0.0
            )
        )
    return module.out_proj(out.transpose(1, 2).reshape_as(x))


def _attend(module, x, k, query_chunk):
    # XPU and CPU may lack flash attention for head width 48. The fallback
    # also preserves a complete softmax per query. CUDA uses fused SDPA.
    b, n, _ = x.shape
    if query_chunk:
        return _query_chunks(module, x, k, query_chunk)
    cells = b * module.heads * n
    if cells * n <= 24_000_000:
        return module(x, k)
    if x.device.type in ("cuda", "xpu"):
        from torch.nn.attention import SDPBackend, sdpa_kernel

        try:
            with sdpa_kernel(
                [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
            ):
                return module(x, k)
        except RuntimeError as e:
            if not any(
                s in str(e).lower()
                for s in (
                    "no available kernel",
                    "no viable backend",
                    "no suitable kernel",
                    "not supported",
                )
            ):
                raise
    chunk = max(1, min(n, 24_000_000 // cells))
    return _query_chunks(module, x, k, chunk)


def _row_attention(block, x, k, query_chunk):
    z = _attend(block.self_attention_between_features, block.norm1(x), k, query_chunk)
    return x + block.feature_residual_scale * z


def _ffn(block, x):
    z = block.norm3(x)
    z = F.silu(block.ff_gate(z)) * block.ff_value(z)
    return x + block.ffn_residual_scale * block.ff_out(z)


def _staged(model, means, x, idx, tokens, host, query_chunk=0):
    """Chunk complete rows or columns. Never restart RoPE on a submatrix."""
    n, t = x.shape
    enc = model.feature_encoder
    k, h = enc.num_cls, enc.width
    height, width = n + k, t + k
    device = x.device
    home = torch.device("cpu") if host else device
    # Embeddings and residuals stay float32, as in engine.predict.
    hidden = torch.empty((height, width, h), device=home, dtype=torch.float32)
    rows = max(1, tokens // width)
    cols = max(1, tokens // height)
    blocks = model.transformer_blocks
    # The encoder's CLS rows are independent of the observations. Keep a
    # single copy, and perform first row attention before writing the tile.
    for i in range(0, n, rows):
        tile = enc(x[None, i : i + rows])[0]
        start = 0 if i == 0 else i + k
        if i:
            tile = tile[k:]
        result = _row_attention(blocks[0], tile, k, query_chunk)
        hidden[start : start + len(tile)].copy_(result)
        del tile, result
    for j, block in enumerate(blocks):
        # In the last block only columns containing targets require output.
        # All rows (including CLS) still supply keys, values and queries.
        first = 0 if j + 1 < len(blocks) else k + int(np.min(idx % t))
        for c in range(first, width, cols):
            view = hidden[:, c : c + cols]
            z = view.contiguous().to(device)
            qkv = block.norm2(z).transpose(0, 1).contiguous()
            y = _attend(block.self_attention_between_datapoints, qkv, k, query_chunk)
            del qkv
            view.copy_(z + block.datapoint_residual_scale * y.transpose(0, 1))
            del z, y, view
        if j + 1 < len(blocks):
            # Between cross-unit passes, only row-local operations remain.
            for i in range(0, height, rows):
                view = hidden[i : i + rows]
                z = _ffn(block, view.to(device))
                view.copy_(_row_attention(blocks[j + 1], z, k, query_chunk))
                del z, view
    # The final feed-forward network and 5,000-bin decoder are cell-local.
    where = torch.as_tensor((idx // t + k) * width + idx % t + k, device=home)
    flat = hidden.view(-1, h)
    parts = []
    for take in where.split(min(tokens, 4096)):
        z = flat.index_select(0, take).to(device)
        logits = model.decoder(_ffn(blocks[-1], z))
        with torch.autocast(device.type, enabled=False):
            parts.append(torch.softmax(logits.float(), -1) @ means.float())
        del z, logits
    return torch.cat(parts)
