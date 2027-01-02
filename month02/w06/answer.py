"""W06 参考实现。先检查契约和推导，再与自己的实现比较。
验收器注入 W05 的 softmax。此处不负责旋转和缓存。
"""
import torch
from torch import Tensor


def split_heads(x: Tensor, heads: int) -> Tensor:
    """[B, T, H*d] 变为 [B, H, T, d]。head 数非正或无法整除时报 ValueError。"""
    b, t, width = x.shape
    if heads < 1 or width % heads:
        raise ValueError("width must be divisible by a positive head count")
    return x.reshape(b, t, heads, width // heads).transpose(1, 2)


def merge_heads(x: Tensor) -> Tensor:
    """[B, H, T, d] 变为 [B, T, H*d]。保留每个 token 内的原始头顺序。"""
    b, h, t, d = x.shape
    # transpose 后不能假定原来的存储步幅仍能用 view 展平。
    return x.transpose(1, 2).reshape(b, t, h * d)


def causal_mask(q_len: int, kv_len: int, device=None) -> Tensor:
    """返回 [Q, S] 布尔掩码。S 为完整键长度，Q 为末尾的新增查询数。
    True 表示可见，当前键也可见。若 0 < Q <= S 不成立，报 ValueError。"""
    if not 0 < q_len <= kv_len:
        raise ValueError("need 0 < Q <= S")
    positions = torch.arange(kv_len - q_len, kv_len, device=device)
    keys = torch.arange(kv_len, device=device)
    return keys[None, :] <= positions[:, None]


def gqa(q: Tensor, k: Tensor, v: Tensor, valid: Tensor | None = None, *, softmax) -> Tensor:
    """q 为 [B, Hq, Q, d]，k、v 为 [B, Hkv, S, d]，输出同 q。
    相邻 Hq/Hkv 个查询头共享一组 K/V。头数不能整除时抛 ValueError。
    valid 可选，形状 [B, S]，仅表示哪些键可见。与因果约束同时生效。
    用传入的 softmax(scores, allowed) 处理全遮行。禁止永久扩展 K/V 缓存。
    可先用 repeat_interleave，进阶版不复制 KV 头。"""
    b, hq, length, d = q.shape
    hk, size = k.shape[1:3]
    if v.shape != k.shape or k.shape[0] != b or k.shape[-1] != d or hk < 1 or hq % hk:
        raise ValueError("incompatible Q, K, V shapes or group count")
    mask = causal_mask(length, size, q.device)[None, None, :, :]
    if valid is not None:
        if valid.shape != (b, size) or valid.dtype != torch.bool:
            raise ValueError("valid must be bool [B, S]")
        mask = mask & valid[:, None, None, :]

    # h 是 KV 头，g 是同组内的查询头。K 和 V 不增加 g 维的物理副本。
    grouped = q.reshape(b, hk, hq // hk, length, d)
    scores = torch.einsum("bhgtd,bhsd->bhgts", grouped, k)
    scores = scores.reshape(b, hq, length, size) * (d ** -0.5)
    prob = softmax(scores, mask).reshape(b, hk, hq // hk, length, size)
    out = torch.einsum("bhgts,bhsd->bhgtd", prob, v)
    return out.reshape(b, hq, length, d)
