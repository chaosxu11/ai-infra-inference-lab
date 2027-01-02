"""W07 参考实现。先检查契约和推导，再与自己的实现比较。
本周所有样本等长，连续追加。拼接缓存用于理解语义，不用于测生产性能。
"""
import torch
from torch import Tensor

from month02.core import LayerKV


def rope(x: Tensor, positions: Tensor, theta: float = 10000.0) -> Tensor:
    """x 为 [B, H, T, d]，positions 为 [T] 的绝对位置。d 必须为偶数。
    采用 Llama 的前半区与后半区配对。频率为 theta^(-2i/d)，i 从 0 开始。
    位置数不匹配或 d 为奇数时报 ValueError，保持输入 dtype。"""
    d = x.shape[-1]
    if d % 2 or positions.shape != (x.shape[-2],) or theta <= 0:
        raise ValueError("even head dim, positive theta and one position per token required")
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    idx = torch.arange(0, d, 2, dtype=dtype, device=x.device)
    inv_freq = theta ** (-idx / d)
    angles = positions.to(device=x.device, dtype=dtype)[:, None] * inv_freq
    cos, sin = angles.cos(), angles.sin()
    a, b = x.to(dtype).chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1).to(x.dtype)


def kv_bytes(batch: int, layers: int, kv_heads: int, length: int, dim: int, itemsize: int) -> int:
    """逻辑 KV 字节数。length 可以为零，其他量为正整数，非法输入抛 ValueError。
    不计 padding、页表、分片、权重或临时张量。"""
    for n in (batch, layers, kv_heads, dim, itemsize):
        if type(n) is not int or n < 1:
            raise ValueError("expected a positive dimension or element byte count")
    if type(length) is not int or length < 0:
        raise ValueError("invalid cached length")
    return 2 * batch * layers * kv_heads * length * dim * itemsize


def cached_attention(q: Tensor, k: Tensor, v: Tensor, past: LayerKV | None = None, *,
                     theta: float = 10000.0, attention) -> tuple[Tensor, LayerKV]:
    """输入均只有本轮 T 个新位置，尚未旋转。q 为 [B,Hq,T,d]，k、v 为 [B,Hkv,T,d]。
    past 是 None 或一对历史张量 (已旋转 K, 原始 V)。长度在倒数第二维。
    调用注入的 attention(q_rotated, all_k, all_v)。返回 (新位置输出, 新的完整缓存对)。
    不得修改旧缓存。历史与新张量的批次、KV 头数、头维不匹配时报 ValueError。"""
    if k.shape != v.shape or q.shape[0] != k.shape[0] or q.shape[-2:] != k.shape[-2:]:
        raise ValueError("inconsistent new rows")
    start = 0
    if past is not None:
        old_k, old_v = past
        if (old_k.shape != old_v.shape or old_k.ndim != 4 or
                old_k.shape[:2] != k.shape[:2] or old_k.shape[-1] != k.shape[-1]):
            raise ValueError("inconsistent cached shapes")
        start = old_k.shape[-2]
    positions = torch.arange(start, start + q.shape[-2], device=q.device)
    rq = rope(q, positions, theta)
    rk = rope(k, positions, theta)
    # 历史 K 已在当时的绝对位置旋转过。V 原样保存。
    if past is not None:
        rk = torch.cat((old_k, rk), dim=-2)
        v = torch.cat((old_v, v), dim=-2)
    return attention(rq, rk, v), (rk, v)
