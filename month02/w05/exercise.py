"""W05 独立验收。只修改本文件中的 TODO。

从仓库根目录运行 python -m month02.grade w05。
优先用基础张量操作实现，避免调用现成的对应算子或参考答案。
默认实验使用 CPU FP32，输入张量非空且包含有限浮点数。
"""
import torch
from torch import Tensor


def linear(x: Tensor, weight: Tensor) -> Tensor:
    """无偏置线性层。x 为 [..., in]，weight 为 [out, in]，保留全部前导维。
    允许 x 为非连续张量。保持输入精度，不改动输入。"""
    # TODO
    raise NotImplementedError("linear")


def rms_norm(x: Tensor, scale: Tensor, eps: float = 1e-6) -> Tensor:
    """按最后一维计算 RMSNorm，scale 为 [D]，eps 放在平方根内。
    FP16/BF16 先升到 FP32，FP64 不降精度。乘上 scale 后恢复 x 的 dtype。"""
    # TODO
    raise NotImplementedError("rms_norm")


def masked_softmax(scores: Tensor, allowed: Tensor | None = None) -> Tensor:
    """沿最后一维稳定归一化。scores 有限，最后一维非空。
    allowed 是可广播到 scores 的布尔掩码，True 表示可见。全遮行输出全零。
    保持 dtype，禁止原地修改。全遮行反向梯度也应有限且为零。"""
    # TODO
    raise NotImplementedError("masked_softmax")


def swiglu(x: Tensor, gate: Tensor, up: Tensor, down: Tensor) -> Tensor:
    """Llama 的无偏置前馈层。gate、up 为 [F, D]，down 为 [D, F]。
    先用三个线性投影和 SiLU 的定义构造，不调用成品 MLP。"""
    # TODO
    raise NotImplementedError("swiglu")
