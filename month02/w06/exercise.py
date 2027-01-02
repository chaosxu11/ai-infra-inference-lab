"""W06 独立验收。只修改本文件中的 TODO。

从仓库根目录运行 python -m month02.grade w06。
优先用基础张量操作实现，避免调用现成的对应算子或参考答案。
验收器注入 W05 的 softmax。此处不负责旋转和缓存。
"""
import torch
from torch import Tensor


def split_heads(x: Tensor, heads: int) -> Tensor:
    """[B, T, H*d] 变为 [B, H, T, d]。head 数非正或无法整除时报 ValueError。"""
    # TODO
    raise NotImplementedError("split_heads")


def merge_heads(x: Tensor) -> Tensor:
    """[B, H, T, d] 变为 [B, T, H*d]。保留每个 token 内的原始头顺序。"""
    # TODO
    raise NotImplementedError("merge_heads")


def causal_mask(q_len: int, kv_len: int, device=None) -> Tensor:
    """返回 [Q, S] 布尔掩码。S 为完整键长度，Q 为末尾的新增查询数。
    True 表示可见，当前键也可见。若 0 < Q <= S 不成立，报 ValueError。"""
    # TODO
    raise NotImplementedError("causal_mask")


def gqa(q: Tensor, k: Tensor, v: Tensor, valid: Tensor | None = None, *, softmax) -> Tensor:
    """q 为 [B, Hq, Q, d]，k、v 为 [B, Hkv, S, d]，输出同 q。
    相邻 Hq/Hkv 个查询头共享一组 K/V。头数不能整除时抛 ValueError。
    valid 可选，形状 [B, S]，仅表示哪些键可见。与因果约束同时生效。
    用传入的 softmax(scores, allowed) 处理全遮行。禁止永久扩展 K/V 缓存。
    可先用 repeat_interleave，进阶版不复制 KV 头。"""
    # TODO
    raise NotImplementedError("gqa")
