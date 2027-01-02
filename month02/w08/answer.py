"""W08 参考实现。先检查契约和推导，再与自己的实现比较。
单周验收提供前三周的组件。--chain 改用你写的全部四周组件。
"""
import torch
from torch import Tensor

from month02.core import Cache, Config, LayerKV, Stack, Weights


def block(x: Tensor, w: Weights, cfg: Config, layer: int, past: LayerKV | None, *,
          ops: Stack) -> tuple[Tensor, LayerKV]:
    """输入和输出均为 [B, T, hidden]。实现一个无偏置的 Pre-Norm 解码层。
    权重名在 core.make_weights 中定义。先做归一化、注意力和残差，再做归一化、前馈和残差。
    用 ops.basic 的 linear、rms_norm、swiglu，ops.heads 的 split_heads、merge_heads，
    以及 ops.cached(q, k, v, past, theta=cfg.theta)。只返回本层的新状态。"""
    prefix = f"model.layers.{layer}."
    basic, heads = ops.basic, ops.heads
    normed = basic.rms_norm(x, w[prefix + "input_layernorm.weight"], cfg.eps)

    def project(name, count):
        weight = w[prefix + f"self_attn.{name}_proj.weight"]
        return heads.split_heads(basic.linear(normed, weight), count)

    q = project("q", cfg.heads)
    k = project("k", cfg.kv_heads)
    v = project("v", cfg.kv_heads)
    attended, updated = ops.cached(q, k, v, past, theta=cfg.theta)
    x = x + basic.linear(heads.merge_heads(attended), w[prefix + "self_attn.o_proj.weight"])

    # 这里归一化的对象是第一次残差之后的 x，不能重复使用第一次的 normed。
    normed = basic.rms_norm(x, w[prefix + "post_attention_layernorm.weight"], cfg.eps)
    gate, up, down = [w[prefix + f"mlp.{p}_proj.weight"] for p in ("gate", "up", "down")]
    return x + basic.swiglu(normed, gate, up, down), updated


def forward(ids: Tensor, w: Weights, cfg: Config, past: Cache | None = None, *,
            ops: Stack) -> tuple[Tensor, Cache]:
    """ids 是本次新增的整型 [B,T]。返回所有新增位置的 [B,T,vocab] 分数和逐层缓存元组。
    每层只接收自己的历史。使用 model.embed_tokens.weight、model.norm.weight、lm_head.weight。
    拒绝空输入、历史层数或历史长度不一致，抛 ValueError。输入始终是合法词表 ID。"""
    if ids.ndim != 2 or ids.numel() == 0:
        raise ValueError("expected nonempty [B,T]")
    if past is not None:
        if len(past) != cfg.layers or len({k.shape[-2] for k, _ in past}) != 1:
            raise ValueError("all decoder layers must start at the same position")
    x = w["model.embed_tokens.weight"][ids]
    new_cache = []
    for i in range(cfg.layers):
        previous = None if past is None else past[i]
        x, pair = block(x, w, cfg, i, previous, ops=ops)
        new_cache.append(pair)
    x = ops.basic.rms_norm(x, w["model.norm.weight"], cfg.eps)
    return ops.basic.linear(x, w["lm_head.weight"]), tuple(new_cache)


def generate(prompt: list[int], w: Weights, cfg: Config, max_new_tokens: int,
             eos_id: int | None = None, *, ops: Stack) -> list[int]:
    """仅单请求。调用 ops.forward(ids, w, cfg, past)，首轮输入完整提示，之后只传上个 token。
    只返回新生成的 ID，贪心并列取最小 ID，EOS 计入输出，0 也是合法 EOS。
    上限为零不执行前向，空提示或负上限抛 ValueError。最后一枚输出不再回灌。"""
    if not prompt or max_new_tokens < 0:
        raise ValueError("need a prompt and a nonnegative limit")
    result = []
    cache = None
    ids = torch.tensor([prompt], dtype=torch.long)
    for _ in range(max_new_tokens):
        logits, cache = ops.forward(ids, w, cfg, cache)
        token = int(logits[0, -1].argmax())
        result.append(token)
        if token == eos_id:
            break
        ids = torch.tensor([[token]], dtype=torch.long)
    return result
