"""W07 独立验收。只修改本文件中的 TODO。

从仓库根目录运行 python -m month02.grade w07。
优先用基础张量操作实现，避免调用现成的对应算子或参考答案。
本周所有样本等长，连续追加。拼接缓存用于理解语义，不用于测生产性能。
"""
import torch
from torch import Tensor

from month02.core import LayerKV


def rope(x: Tensor, positions: Tensor, theta: float = 10000.0) -> Tensor:
    """x 为 [B, H, T, d]，positions 为 [T] 的绝对位置。d 必须为偶数。
    采用 Llama 的前半区与后半区配对。频率为 theta^(-2i/d)，i 从 0 开始。
    位置数不匹配或 d 为奇数时报 ValueError，保持输入 dtype。"""
    # TODO
    raise NotImplementedError("rope")


def kv_bytes(batch: int, layers: int, kv_heads: int, length: int, dim: int, itemsize: int) -> int:
    """逻辑 KV 字节数。length 可以为零，其他量为正整数，非法输入抛 ValueError。
    不计 padding、页表、分片、权重或临时张量。"""
    # TODO
    raise NotImplementedError("kv_bytes")


def cached_attention(q: Tensor, k: Tensor, v: Tensor, past: LayerKV | None = None, *,
                     theta: float = 10000.0, attention) -> tuple[Tensor, LayerKV]:
    """输入均只有本轮 T 个新位置，尚未旋转。q 为 [B,Hq,T,d]，k、v 为 [B,Hkv,T,d]。
    past 是 None 或一对历史张量 (已旋转 K, 原始 V)。长度在倒数第二维。
    调用注入的 attention(q_rotated, all_k, all_v)。返回 (新位置输出, 新的完整缓存对)。
    不得修改旧缓存。历史与新张量的批次、KV 头数、头维不匹配时报 ValueError。"""
    # TODO
    raise NotImplementedError("cached_attention")
