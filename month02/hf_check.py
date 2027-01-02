"""Optional, offline cross-check against a real Transformers Llama with the same weights."""
from __future__ import annotations

import argparse
from importlib.util import find_spec
import os

import torch

from .core import Config, WEEKS, make_weights, stack
from .grade import close
from .oracle import full


@torch.inference_mode()
def compare(seed=2027, *, chain=False):
    """No from_pretrained, tokenizer, network access, checkpoints or special hardware."""
    if not __debug__:
        raise RuntimeError("对照依赖断言，请去掉 Python 的 -O / -OO 选项")
    import transformers
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = Config()
    weights = make_weights(cfg, seed)
    ops = stack(WEEKS if chain else ())
    hf_cfg = LlamaConfig(
        vocab_size=cfg.vocab, hidden_size=cfg.hidden, intermediate_size=cfg.intermediate,
        num_hidden_layers=cfg.layers, num_attention_heads=cfg.heads,
        num_key_value_heads=cfg.kv_heads, head_dim=cfg.dim,
        rms_norm_eps=cfg.eps, rope_theta=cfg.theta, max_position_embeddings=128,
        hidden_act="silu", attention_dropout=0.0, attention_bias=False, mlp_bias=False,
        tie_word_embeddings=False, use_cache=True, attn_implementation="eager",
    )
    with torch.random.fork_rng(devices=[]):
        model = LlamaForCausalLM(hf_cfg).float().eval()
    model.load_state_dict(weights, strict=True)
    gen = torch.Generator().manual_seed(seed + 11)
    cases = [(1,), (5, 3), (2, 1, 4, 1, 1), (8, 4, 3, 1, 1)]
    rows = []
    for parts in cases:
        n = sum(parts)
        ids = torch.randint(cfg.vocab, (2, n), generator=gen)
        target = model(input_ids=ids, use_cache=False).logits
        mine, _ = ops.forward(ids, weights, cfg)
        hf_past, own_past = None, None
        pieces_hf, pieces_own = [], []
        offset = 0
        for length in parts:
            chunk = ids[:, offset:offset + length]
            hf_out = model(input_ids=chunk, past_key_values=hf_past, use_cache=True)
            hf_past = hf_out.past_key_values
            logits, own_past = ops.forward(chunk, weights, cfg, own_past)
            pieces_hf.append(hf_out.logits)
            pieces_own.append(logits)
            offset += length
            assert hf_past.get_seq_length() == offset
            assert len(own_past) == cfg.layers
            for i, (k, v) in enumerate(own_past):
                close(k, hf_past.layers[i].keys)
                close(v, hf_past.layers[i].values)
        paths = {
            "sdpa": full(ids, weights, cfg),
            "lab_full": mine,
            "lab_cache": torch.cat(pieces_own, 1),
            "hf_cache": torch.cat(pieces_hf, 1),
        }
        errors = {}
        agreement = {}
        for name, result in paths.items():
            try:
                close(result, target)
            except AssertionError as exc:
                raise AssertionError(f"{name}, partitions={parts}, {exc}") from exc
            errors[name] = float((result - target).abs().max())
            agreement[name] = int((result.argmax(-1) == target.argmax(-1)).sum())
        rows.append(dict(parts=parts, positions=ids.numel(), logits=target.numel(),
                         max_abs=errors, top1=agreement))
    return dict(transformers=transformers.__version__, torch=torch.__version__, cases=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--chain", action="store_true", help="check your four exercise modules")
    args = parser.parse_args()
    if find_spec("transformers") is None:
        parser.error("此项对照需安装可选依赖。请用当前解释器执行 -m pip install -r month02/requirements-hf.txt")
    os.environ["HF_HUB_OFFLINE"] = "1"
    torch.set_num_threads(1)
    report = compare(args.seed, chain=args.chain)
    print("学习者联调" if args.chain else "参考实现", "· Transformers", report["transformers"])
    for case in report["cases"]:
        print(f"{case['parts']} · 最大绝对偏差 {max(case['max_abs'].values()):.3g} · "
              f"最少 Top-1 一致数 {min(case['top1'].values())}/{case['positions']}")
    print("全部路径通过逐位置 logits、逐层 KV 容差检查。Top-1 一致数单独列出。")


if __name__ == "__main__":
    main()
