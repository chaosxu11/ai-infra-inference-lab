"""Independent checks for W05. Use torch built-ins and mathematical invariants."""
import torch
import torch.nn.functional as F

from month02.grade import close


def cases(ops, seed):
    api = ops.basic
    rng = torch.Generator().manual_seed(seed)

    def rnd(*shape):
        return torch.randn(*shape, generator=rng)

    def layout():
        w = rnd(7, 5)
        x = rnd(2, 5, 3).transpose(1, 2)
        orig = x.clone()
        close(api.linear(x, w), F.linear(x, w))
        close(api.linear(x[0, 0], w), w @ x[0, 0])
        close(x, orig, atol=0, rtol=0)

    def grad():
        x = rnd(3, 4).double().requires_grad_()
        w = rnd(5, 4).double().requires_grad_()
        target = rnd(3, 5).double()
        y = api.linear(x, w)
        dx, dw = torch.autograd.grad(0.5 * (y - target).square().sum(), (x, w))
        diff = F.linear(x, w) - target
        close(dx, diff @ w, atol=1e-9, rtol=1e-9)
        close(dw, diff.T @ x, atol=1e-9, rtol=1e-9)

    def rms():
        x = rnd(2, 3, 7)
        x[0, 0] = 0
        x[0, 1] = 1e-4
        g = rnd(7)
        for eps in (1e-6, 0.1):
            close(api.rms_norm(x, g, eps), F.rms_norm(x, (7,), g, eps))

    def precision():
        for dtype in (torch.float16, torch.bfloat16, torch.float64):
            x = torch.tensor([[500, -600, 0, 75], [0, 0, 0, 0]], dtype=dtype)
            g = torch.tensor([1, 2, 3, -1], dtype=dtype)
            ref = F.rms_norm(x.double(), (4,), g.double(), 1e-6).to(dtype)
            tol = 1e-10 if dtype == torch.float64 else 0.004
            close(api.rms_norm(x, g), ref, atol=tol, rtol=tol)
            z = torch.tensor([[1100.0, 1099.0, -400.0]], dtype=dtype)
            close(api.masked_softmax(z), z.double().softmax(-1).to(dtype), atol=tol, rtol=tol)

    def masking():
        x = rnd(3, 2, 4) * 3
        x[..., 0] = 1200
        orig = x.clone()
        allowed = torch.tensor([[False, True, True, False], [False] * 4])
        p = api.masked_softmax(x, allowed)
        ref = torch.zeros_like(orig)
        ref[:, 0, 1:3] = orig[:, 0, 1:3].double().softmax(-1).float()
        close(p, ref)
        close(x, orig)
        close(api.masked_softmax(x), x.softmax(-1))

    def backward():
        x = rnd(3, 5).double().requires_grad_()
        mask = torch.tensor([[True] * 5, [False] * 5, [True, False, True, False, True]])
        p = api.masked_softmax(x, mask)
        coeffs = torch.arange(5, dtype=x.dtype)
        dx, = torch.autograd.grad((p * coeffs).sum(), (x,))
        ref = torch.zeros_like(x)
        for i in (0, 2):
            ref[i, mask[i]] = x.detach()[i, mask[i]].softmax(-1)
        close(dx, ref * (coeffs - (ref * coeffs).sum(-1, keepdim=True)), atol=1e-9, rtol=1e-9)
        close(dx[1], torch.zeros_like(dx[1]), atol=0, rtol=0)

    def mlp():
        x, gate, up, down = rnd(2, 3, 5), rnd(11, 5), rnd(11, 5), rnd(5, 11)
        ref = F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)
        close(api.swiglu(x, gate, up, down), ref)

    return [
        ("非方阵与非连续输入", layout, "权重是 [out,in]，最后一维参与收缩。"),
        ("线性层的输入与权重梯度", grad, "是否断开了梯度图，或把求和当成了均值？"),
        ("RMSNorm 零行与 eps", rms, "按最后一维求均方，eps 在根号内。"),
        ("低精度累加与 FP64 保留", precision, "先升级精度再平方，输出恢复原 dtype。"),
        ("遮罩广播、极大值和空行", masking, "先排除无效最大值，再归一化。"),
        ("空行反向传播", backward, "全遮行的中间减法和除法都不能制造 NaN。"),
        ("SwiGLU 门控和降维", mlp, "只有 gate 投影经过 SiLU，再与 up 相乘。"),
    ]
