"""Shared fixtures and wiring. No student implementation is imported by default."""
from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from types import ModuleType

import torch
from torch import Tensor

WEEKS = ("w05", "w06", "w07", "w08")
LayerKV = tuple[Tensor, Tensor]   # [B, Hkv, T, d] each. Key already has RoPE.
Cache = tuple[LayerKV, ...]      # one pair per decoder layer
Weights = dict[str, Tensor]


@dataclass(frozen=True)
class Config:
    vocab: int = 67
    hidden: int = 32
    intermediate: int = 64
    heads: int = 4
    kv_heads: int = 2
    layers: int = 2
    eps: float = 1e-6
    theta: float = 10000.0

    def __post_init__(self):
        sizes = (self.vocab, self.hidden, self.intermediate, self.heads, self.kv_heads, self.layers)
        if any(type(n) is not int or n < 1 for n in sizes):
            raise ValueError("all dimensions must be positive integers")
        if self.hidden % self.heads or self.heads % self.kv_heads or self.dim % 2:
            raise ValueError("require hidden % heads == heads % kv_heads == 0 and an even head dim")
        if self.eps <= 0 or self.theta <= 0:
            raise ValueError("eps and theta must be positive")

    @property
    def dim(self):
        return self.hidden // self.heads


def make_weights(cfg: Config = Config(), seed: int = 2027) -> Weights:
    """Deterministic random CPU weights in HF [out, in] layout, without tying."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    h, f, kv = cfg.hidden, cfg.intermediate, cfg.kv_heads * cfg.dim

    def matrix(rows, cols):
        return torch.randn(rows, cols, generator=gen, dtype=torch.float32) * (0.55 / cols**0.5)

    def scale():
        return 1.0 + 0.1 * torch.randn(h, generator=gen, dtype=torch.float32)

    w = {"model.embed_tokens.weight": matrix(cfg.vocab, h)}
    for i in range(cfg.layers):
        name = f"model.layers.{i}."
        w[name + "input_layernorm.weight"] = scale()
        w[name + "post_attention_layernorm.weight"] = scale()
        for proj, width in [("q", h), ("k", kv), ("v", kv), ("o", h)]:
            w[name + f"self_attn.{proj}_proj.weight"] = matrix(width, h)
        for proj in ("gate", "up"):
            w[name + f"mlp.{proj}_proj.weight"] = matrix(f, h)
        w[name + "mlp.down_proj.weight"] = matrix(h, f)
    w["model.norm.weight"] = scale()
    w["lm_head.weight"] = matrix(cfg.vocab, h)
    return w


@dataclass(frozen=True)
class Stack:
    """Wire the four weeks without mutating any module-level state."""

    basic: ModuleType
    heads: ModuleType
    position: ModuleType
    decoder: ModuleType

    def attention(self, q, k, v, valid=None):
        return self.heads.gqa(q, k, v, valid, softmax=self.basic.masked_softmax)

    def cached(self, q, k, v, past=None, *, theta=10000.0):
        return self.position.cached_attention(q, k, v, past, theta=theta, attention=self.attention)

    def forward(self, ids, weights, cfg, past=None):
        return self.decoder.forward(ids, weights, cfg, past, ops=self)

    def generate(self, prompt, weights, cfg, max_new_tokens, eos_id=None):
        return self.decoder.generate(prompt, weights, cfg, max_new_tokens, eos_id, ops=self)


def stack(student=()) -> Stack:
    """Use exactly the named student weeks. No retry with answers after an error."""
    chosen = {student} if isinstance(student, str) else set(student)
    if not chosen <= set(WEEKS):
        raise ValueError(f"unknown weeks: {chosen - set(WEEKS)}")
    modules = []
    for week in WEEKS:
        name = "exercise" if week in chosen else "answer"
        modules.append(import_module(f"month02.{week}.{name}"))
    return Stack(*modules)
