"""W08 checks intermediate states, all logits and the actual inputs to generation."""
from types import SimpleNamespace
import torch

from month02 import oracle
from month02.core import Config, make_weights
from month02.grade import close, invalid


def cases(ops, seed):
    cfg = Config()
    w = make_weights(cfg, seed)
    ids = torch.tensor([[5, 2, 0, 5, 9, 1, 7, 3], [1, 6, 3, 9, 2, 4, 1, 1]])

    def residual():
        _, states, cache = oracle.full(ids, w, cfg, details=True)
        x = w["model.embed_tokens.weight"][ids].clone()
        for layer in range(cfg.layers):
            x, pair = ops.decoder.block(x, w, cfg, layer, None, ops=ops)
            close(x, states[layer])
            for actual, target in zip(pair, cache[layer], strict=True):
                close(actual, target)

    def parity():
        for config in [cfg, Config(43, 24, 38, 6, 2, 3, eps=1e-4, theta=2048.0)]:
            weights = make_weights(config, seed + 1)
            expected, _, complete = oracle.full(ids, weights, config, details=True)
            for parts in ([8], [5, 3], [2, 1, 4, 1], [1] * 8):
                start, state = 0, None
                for length in parts:
                    end = start + length
                    out, state = ops.forward(ids[:, start:end], weights, config, state)
                    close(out, expected[:, start:end])
                    assert isinstance(state, tuple) and len(state) == config.layers
                    for layer, pair in enumerate(state):
                        for got, want in zip(pair, complete[layer], strict=True):
                            close(got, want[:, :, :end])
                    start = end

    def future():
        x = ids.clone()
        first, _ = ops.forward(x, w, cfg)
        x[1, -1] = 15
        second, _ = ops.forward(x, w, cfg)
        close(first[:, :-1], second[:, :-1])
        close(first[0], second[0])

    def validation():
        empty = ids[:, :0]
        invalid(ops.forward, empty, w, cfg)
        _, state = ops.forward(ids, w, cfg)
        invalid(ops.forward, ids[:, :1], w, cfg, state[:1])
        shortened = tuple(t[:, :, :-1] for t in state[0])
        invalid(ops.forward, ids[:, :1], w, cfg, (shortened, *state[1:]))

    def greedy():
        prompt = [1, 0, 3, 6]
        saved = prompt.copy()
        expected = oracle.greedy(prompt, w, cfg, 6)
        out = ops.generate(prompt, w, cfg, 6)
        assert out == expected, f"生成 {out}，期望 {expected}"
        assert saved == prompt, "不能把生成结果写回提示列表"
        assert ops.generate(prompt, w, cfg, 6, expected[0]) == [expected[0]]
        invalid(ops.generate, [], w, cfg, 3)
        invalid(ops.generate, prompt, w, cfg, -1)

    def work():
        # Snapshot inputs at call time. Correct outputs alone cannot detect recomputation.
        calls = []

        def track(ids, weights, cfg, past=None):
            previous = 0 if past is None else past[0][0].size(-2)
            calls.append((ids.tolist(), previous))
            return ops.forward(ids, weights, cfg, past)

        probe = SimpleNamespace(forward=track)
        prompt = [2, 5, 3, 8, 1]
        result = ops.decoder.generate(prompt, w, cfg, 4, None, ops=probe)
        expected = oracle.greedy(prompt, w, cfg, 4)
        assert result == expected, f"输出 {result}，期望 {expected}"
        target = [([prompt], 0)] + [([[token]], len(prompt) + i) for i, token in enumerate(expected[:-1])]
        assert calls == target, f"实际输入与历史长度 {calls}，期望 {target}"
        calls.clear()
        assert ops.decoder.generate(prompt, w, cfg, 0, None, ops=probe) == []
        assert not calls, "输出上限为 0 时不应调用模型"
        assert ops.decoder.generate(prompt, w, cfg, 4, expected[0], ops=probe) == expected[:1]
        assert calls == target[:1], "生成 EOS 后不应再调用模型"

    def eos_zero():
        tied = dict(w)
        tied["lm_head.weight"] = torch.zeros_like(tied["lm_head.weight"])
        assert ops.generate([5], tied, cfg, 5, 0) == [0]
        assert ops.generate([5], tied, cfg, 3, None) == [0, 0, 0]

    return [
        ("逐层残差与各层缓存", residual, "找第一层偏差，确认第二次归一化使用第一次残差相加后的状态。"),
        ("两类模型与四种切分", parity, "检查是否硬编码头数、层数、eps 或位置基数，逐层核对 K 和 V。"),
        ("未来 token 与跨样本隔离", future, "检查掩码方向以及 batch 维的广播。"),
        ("空输入与错层缓存", validation, "所有层进入本轮前的历史长度必须一致。"),
        ("逐步生成对照整段重算", greedy, "取最后一行，只返回新增 token，保留 EOS。"),
        ("实际送入模型的 token", work, "用 ops.forward。只有首轮喂整段，最后一枚输出不再回灌。"),
        ("并列分数与 EOS 为 0", eos_zero, "停止条件不要写成 if eos_id。"),
    ]
