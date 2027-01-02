"""Independent test path. These functions never import the student's code or answer files.

The reference path uses real-valued rotations, grouped einsum and a cache.
This path uses complex rotation, PyTorch SDPA with replicated heads and no cache.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .core import Config


def rotate(x, positions, theta=10000.0):
    """Rotate complex pairs stored in two halves, with a double-precision phase."""
    a, b = x.double().chunk(2, -1)
    freq = theta ** (-torch.arange(a.size(-1), dtype=torch.float64) / a.size(-1))
    phase = torch.outer(positions.double(), freq)
    z = torch.complex(a, b) * torch.polar(torch.ones_like(phase), phase)
    return torch.cat([z.real, z.imag], -1).to(x.dtype)


def attention(q, k, v, valid=None):
    """PyTorch reference with an explicit lower-right causal mask, including empty rows."""
    n, s = q.size(-2), k.size(-2)
    allowed = torch.ones(n, s, dtype=torch.bool).tril(diagonal=s - n)
    if valid is not None:
        allowed = allowed & valid[:, None, None, :]
    copies = q.size(1) // k.size(1)
    return F.scaled_dot_product_attention(
        q, k.repeat_interleave(copies, dim=1), v.repeat_interleave(copies, dim=1),
        attn_mask=allowed, dropout_p=0.0,
    )


def full(ids, w, cfg: Config, *, details=False):
    """Entire prefix every time, retaining optional intermediate checkpoints for debugging."""
    b, t = ids.shape
    x = F.embedding(ids, w["model.embed_tokens.weight"])
    states = []
    cache = []
    pos = torch.arange(t)

    def norm(z, name):
        return F.rms_norm(z, (cfg.hidden,), w[name + ".weight"], cfg.eps)

    for i in range(cfg.layers):
        name = f"model.layers.{i}."
        z = norm(x, name + "input_layernorm")

        def project(key):
            a = F.linear(z, w[name + f"self_attn.{key}_proj.weight"])
            return a.unflatten(-1, (-1, cfg.dim)).permute(0, 2, 1, 3)

        q = rotate(project("q"), pos, cfg.theta)
        k = rotate(project("k"), pos, cfg.theta)
        v = project("v")
        cache.append((k, v))
        ctx = attention(q, k, v).transpose(1, 2).contiguous().view(b, t, -1)
        x = x + F.linear(ctx, w[name + "self_attn.o_proj.weight"])
        z = norm(x, name + "post_attention_layernorm")
        gate = F.silu(F.linear(z, w[name + "mlp.gate_proj.weight"]))
        up = F.linear(z, w[name + "mlp.up_proj.weight"])
        x = x + F.linear(gate * up, w[name + "mlp.down_proj.weight"])
        states.append(x)
    logits = F.linear(norm(x, "model.norm"), w["lm_head.weight"])
    return (logits, states, tuple(cache)) if details else logits


def greedy(prompt, w, cfg, count):
    """No cache, one complete forward per decision."""
    ids = list(prompt)
    for _ in range(count):
        logits = full(torch.tensor([ids]), w, cfg)
        ids.append(int(logits[0, -1].argmax()))
    return ids[len(prompt):]
