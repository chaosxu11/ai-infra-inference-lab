"""W06 compares grouped attention to an independent SDPA reference."""
import torch
from month02 import oracle
from month02.grade import close, invalid


def cases(ops, seed):
    api = ops.heads
    rng = torch.Generator().manual_seed(seed)

    def rnd(*shape):
        return torch.randn(*shape, generator=rng)

    def layout():
        x = torch.arange(2 * 3 * 24).view(2, 3, 24)[..., ::2]
        y = api.split_heads(x, 3)
        ref = torch.stack(x.chunk(3, -1), dim=1)
        close(y, ref)
        close(api.merge_heads(y), x)
        invalid(api.split_heads, x, 5)
        invalid(api.split_heads, x, 0)

    def offset():
        for n, s in [(1, 8), (4, 4), (3, 8)]:
            close(api.causal_mask(n, s), torch.ones(s, s, dtype=torch.bool).tril()[-n:])
        invalid(api.causal_mask, 5, 4)
        invalid(api.causal_mask, 0, 3)

    def ownership():
        q = torch.zeros(1, 4, 2, 2)
        k = torch.zeros(1, 2, 2, 2)
        v = torch.tensor([[[[1., 0.], [5., 4.]], [[7., 2.], [9., -4.]]]])
        first = [[1., 0.], [3., 2.]]
        second = [[7., 2.], [8., -1.]]
        close(ops.attention(q, k, v), torch.tensor([[first, first, second, second]]))

    def random():
        for h, kv, n, s in [(2, 2, 4, 4), (6, 2, 2, 7), (4, 1, 1, 8), (8, 4, 5, 5)]:
            q, k, v = rnd(2, h, n, 6), rnd(2, kv, s, 6), rnd(2, kv, s, 6)
            close(ops.attention(q, k, v), oracle.attention(q, k, v))
        invalid(ops.attention, rnd(1, 3, 1, 4), rnd(1, 2, 2, 4), rnd(1, 2, 2, 4))

    def future():
        q, k, v = rnd(1, 4, 5, 8), rnd(1, 2, 5, 8), rnd(1, 2, 5, 8)
        old = ops.attention(q, k, v)
        k[..., -1, :] *= -100
        v[..., -1, :] += 500
        new = ops.attention(q, k, v)
        close(new[..., :-1, :], old[..., :-1, :])

    def padding():
        q, k, v = rnd(3, 4, 3, 4), rnd(3, 2, 5, 4), rnd(3, 2, 5, 4)
        mask = torch.tensor([[0, 0, 0, 1, 1], [1, 1, 0, 1, 0], [0] * 5], dtype=torch.bool)
        ref = oracle.attention(q, k, v, mask)
        close(ops.attention(q, k, v, mask), ref)
        # When batch == Q a missing singleton dimension can broadcast silently.
        q, k, v = rnd(2, 4, 2, 4), rnd(2, 2, 2, 4), rnd(2, 2, 2, 4)
        mask = torch.eye(2, dtype=torch.bool)
        close(ops.attention(q, k, v, mask), oracle.attention(q, k, v, mask))

    return [
        ("拆头、合头与通道顺序", layout, "先拆最后一维，再交换时间与头两个轴。"),
        ("非方形因果掩码", offset, "Q 对应完整序列的最后 Q 个位置。"),
        ("手算 GQA 头映射", ownership, "同组的查询头相邻，输出应为 0、0、1、1 两组。"),
        ("MHA、GQA、MQA 与 SDPA 对照", random, "检查分组数、缩放因子、归一化轴和掩码方向。"),
        ("未来位置扰动", future, "检查方向。早期查询不能读取最后一个位置。"),
        ("不同样本的键掩码", padding, "键掩码要同时满足因果性。整行无可见键时输出零。"),
    ]
