"""W05 参考实现。先检查契约和推导，再与自己的实现比较。
默认实验使用 CPU FP32，输入张量非空且包含有限浮点数。
"""
import torch
from torch import Tensor


def linear(x: Tensor, weight: Tensor) -> Tensor:
    """无偏置线性层。x 为 [..., in]，weight 为 [out, in]，保留全部前导维。
    允许 x 为非连续张量。保持输入精度，不改动输入。"""
    # matmul 只收缩最后一维，前面的批次维不用手动展平。
    return x @ weight.transpose(0, 1)


def rms_norm(x: Tensor, scale: Tensor, eps: float = 1e-6) -> Tensor:
    """按最后一维计算 RMSNorm，scale 为 [D]，eps 放在平方根内。
    FP16/BF16 先升到 FP32，FP64 不降精度。乘上 scale 后恢复 x 的 dtype。"""
    work = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    inv = torch.rsqrt(work.square().mean(dim=-1, keepdim=True) + eps)
    return (work * inv * scale.to(work.dtype)).to(x.dtype)


def masked_softmax(scores: Tensor, allowed: Tensor | None = None) -> Tensor:
    """沿最后一维稳定归一化。scores 有限，最后一维非空。
    allowed 是可广播到 scores 的布尔掩码，True 表示可见。全遮行输出全零。
    保持 dtype，禁止原地修改。全遮行反向梯度也应有限且为零。"""
    work = scores.float() if scores.dtype in (torch.float16, torch.bfloat16) else scores
    if allowed is None:
        allowed = torch.ones_like(work, dtype=torch.bool)
    mask = allowed.expand_as(work)
    valid_row = mask.any(dim=-1, keepdim=True)
    visible = work.masked_fill(~mask, -torch.inf)
    # 先修复空行的最大值，再做减法。最后再覆写 NaN 不能保证反向传播安全。
    high = visible.amax(dim=-1, keepdim=True)
    high = torch.where(valid_row, high, torch.zeros_like(high))
    exp = torch.exp(visible - high)
    denom = exp.sum(dim=-1, keepdim=True)
    denom = torch.where(valid_row, denom, torch.ones_like(denom))
    return (exp / denom).to(scores.dtype)


def swiglu(x: Tensor, gate: Tensor, up: Tensor, down: Tensor) -> Tensor:
    """Llama 的无偏置前馈层。gate、up 为 [F, D]，down 为 [D, F]。
    先用三个线性投影和 SiLU 的定义构造，不调用成品 MLP。"""
    g = linear(x, gate)
    u = linear(x, up)
    # 非线性只在 gate 分支上。两个分支逐元素相乘后才降维。
    return linear((g * torch.sigmoid(g)) * u, down)
