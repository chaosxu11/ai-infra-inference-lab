"""W07 checks absolute positions, immutability, layout and logical memory."""
import torch
from month02 import oracle
from month02.grade import close, invalid


def cases(ops, seed):
    api = ops.position
    rng = torch.Generator().manual_seed(seed)

    def rnd(*shape):
        return torch.randn(*shape, generator=rng)

    def phases():
        x = rnd(2, 3, 4, 8)
        positions = torch.tensor([0, 3, 19, 87])
        for theta in (10000.0, 512.0):
            y = api.rope(x, positions, theta)
            close(y, oracle.rotate(x, positions, theta))
            close(y.norm(dim=-1), x.norm(dim=-1))
        # Position 257 would collapse to 256 if angles were built in BF16.
        varied = torch.tensor([0, 31, 256, 257])
        for dtype, tol in [(torch.float16, 2e-3), (torch.bfloat16, 1e-2), (torch.float64, 2e-5)]:
            z = x.to(dtype)
            close(api.rope(z, varied), oracle.rotate(z, varied), atol=tol, rtol=tol)
        invalid(api.rope, x[..., :-1], positions)
        invalid(api.rope, x, positions[:-1])

    def relative():
        q, k = rnd(1, 2, 1, 6), rnd(1, 2, 1, 6)

        def score(m, n):
            return (api.rope(q, torch.tensor([m])) * api.rope(k, torch.tensor([n]))).sum(-1)

        close(score(7, 2), score(29, 24))
        close(score(0, 0), (q * k).sum(-1))

    def size():
        for args, expected in [
            ((1, 2, 2, 8, 8, 4), 2048), ((1, 12, 2, 1025, 64, 2), 6297600),
            ((3, 8, 4, 4096, 128, 2), 201326592), ((2, 1, 1, 0, 2, 2), 0),
        ]:
            got = api.kv_bytes(*args)
            assert type(got) is int and got == expected, f"{args} 得到 {got}，期望 {expected} B"
        invalid(api.kv_bytes, 1, 1, 1, -1, 8, 2)
        invalid(api.kv_bytes, 1, 0, 1, 1, 8, 2)

    def incremental():
        for h, kv, partitions in [(4, 2, [5, 3, 1]), (6, 1, [1] * 7), (2, 2, [3, 1, 4, 2])]:
            total = sum(partitions)
            q, k, v = rnd(2, h, total, 8), rnd(2, kv, total, 8), rnd(2, kv, total, 8)
            pos = torch.arange(total)
            theta = 2048.0
            rk = oracle.rotate(k, pos, theta)
            expected = oracle.attention(oracle.rotate(q, pos, theta), rk, v)
            start, state = 0, None
            for length in partitions:
                end = start + length
                block = (slice(None), slice(None), slice(start, end))
                out, state = ops.cached(q[block], k[block], v[block], state, theta=theta)
                close(out, expected[block])
                close(state[0], rk[:, :, :end])
                close(state[1], v[:, :, :end])
                start = end

    def forks():
        q, k, v = rnd(1, 4, 5, 8), rnd(1, 2, 5, 8), rnd(1, 2, 5, 8)
        _, state = ops.cached(q, k, v)
        saved = tuple(t.clone() for t in state)
        for n in (3, 1):
            new = (rnd(1, 4, n, 8), rnd(1, 2, n, 8), rnd(1, 2, n, 8))
            result, branch = ops.cached(*new, state)
            pos = torch.arange(5, 5 + n)
            expected_k = torch.cat([saved[0], oracle.rotate(new[1], pos)], dim=2)
            expected_v = torch.cat([saved[1], new[2]], dim=2)
            close(branch[0], expected_k)
            close(branch[1], expected_v)
            close(result, oracle.attention(oracle.rotate(new[0], pos), expected_k, expected_v))
            for old, check in zip(state, saved, strict=True):
                close(old, check, atol=0, rtol=0)

    def bad_state():
        q, k = rnd(1, 4, 2, 8), rnd(1, 2, 2, 8)
        bad = rnd(1, 1, 4, 8)
        invalid(ops.cached, q, k, k, (bad, bad))
        invalid(ops.cached, q, k, k, (k, k[..., :1, :]))
        for shape in [(2, 2, 4, 8), (1, 2, 4, 4)]:
            bad = rnd(*shape)
            invalid(ops.cached, q, k, k, (bad, bad))

    return [
        ("半区配对与旋转范数", phases, "先检查相邻配对和前后半区配对是否混用。"),
        ("共同平移不改变内积", relative, "Q 和 K 必须使用相同的频率体系。"),
        ("KV 逻辑字节与空历史", size, "K 与 V 各一份，按 KV 头数计，结果单位是字节。"),
        ("全量与多种分块逐位置一致", incremental, "绝对位置从历史长度开始，不要二次旋转旧 K。"),
        ("共享历史分叉不污染", forks, "追加后返回新缓存，避免原地改动传入的张量。"),
        ("不兼容的历史形状", bad_state, "检查本层的 batch、KV 头数、长度与头维。"),
    ]
