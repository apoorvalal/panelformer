"""Differentiable MatrixFormer block used by engine.py."""
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

def block_forward(block, h, k):
    b, n, t, d = h.shape
    z = block.norm1(h).reshape(b*n, t, d)
    z = block.self_attention_between_features(z, k).reshape(b, n, t, d)
    h = h + block.feature_residual_scale*z
    z = block.norm2(h).transpose(1, 2).reshape(b*t, n, d)
    z = block.self_attention_between_datapoints(z, k).reshape(b, t, n, d).transpose(1, 2)
    h = h + block.datapoint_residual_scale*z
    z = block.norm3(h)
    return h + block.ffn_residual_scale*block.ff_out(F.silu(block.ff_gate(z))*block.ff_value(z))
