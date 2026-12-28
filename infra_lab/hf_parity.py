"""CPU differential test against Transformers. No pretrained assets, Hub or tokenizer."""

from __future__ import annotations

import os
import numpy as np

from .kv import blocks_for, positive
from .model import Decoder


def projection(matrix: np.ndarray, heads: int) -> np.ndarray:
    """Convert [in, head, pair, real/imag] to [head, real/imag, pair, in]."""
    positive(heads)
    if matrix.ndim != 2 or matrix.shape[1] % (2 * heads):
        raise ValueError("expected an even width per head")
    dim = matrix.shape[1] // heads
    return (
        matrix.reshape(len(matrix), heads, dim // 2, 2)
        .transpose(1, 3, 2, 0)
        .reshape(matrix.shape[1], -1)
        .copy()
    )


def _backend():
    # This CLI only uses locally installed libraries and a fresh in-memory config.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    try:
        import torch
        import transformers
        from transformers import LlamaConfig, LlamaForCausalLM
    except ImportError as exc:
        raise RuntimeError(
            "optional CPU lab needs a separate environment with requirements-interop.txt"
        ) from exc
    torch.set_num_threads(1)
    return torch, transformers, LlamaConfig, LlamaForCausalLM


def _make_model(decoder, torch, config_cls, model_cls):
    s = decoder.shape
    cfg = config_cls(
        vocab_size=s.vocab,
        hidden_size=s.width,
        intermediate_size=2 * s.width,
        num_hidden_layers=s.layers,
        num_attention_heads=s.heads,
        num_key_value_heads=s.kv_heads,
        head_dim=s.dim,
        max_position_embeddings=128,
        hidden_act="silu",
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        tie_word_embeddings=False,
        attention_bias=False,
        mlp_bias=False,
        attention_dropout=0.0,
        attn_implementation="eager",
    )
    net = model_cls(cfg).cpu().float().eval()
    weights = {
        "model.embed_tokens.weight": decoder.embed,
        "model.norm.weight": np.ones(s.width, np.float32),
        "lm_head.weight": decoder.lm_head.T,
    }
    for i, w in enumerate(decoder.layers):
        layer = {
            "self_attn.q_proj": projection(w.q, s.heads),
            "self_attn.k_proj": projection(w.k, s.kv_heads),
            "self_attn.v_proj": w.v.T,
            "self_attn.o_proj": w.out.T,
            "mlp.gate_proj": w.gate.T,
            "mlp.up_proj": w.up.T,
            "mlp.down_proj": w.down.T,
            "input_layernorm": np.ones(s.width, np.float32),
            "post_attention_layernorm": np.ones(s.width, np.float32),
        }
        weights.update({f"model.layers.{i}.{k}.weight": v for k, v in layer.items()})
    net.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()}, strict=True)
    return net


def _first_difference(expected, actual):
    if actual.shape != expected.shape:
        raise AssertionError(f"logits shape mismatch {actual.shape} != {expected.shape}")
    bad = np.argwhere(~np.isclose(expected, actual, rtol=1e-5, atol=1e-5))
    return bad[0].tolist() if len(bad) else None


def hf_demo(chunk: int = 3, block: int = 4) -> dict:
    """Reuse exact FP32 model weights, checking every logit before greedy sampling."""
    positive(chunk, block)
    torch, transformers, config_cls, model_cls = _backend()
    decoder = Decoder()
    with torch.inference_mode():
        net = _make_model(decoder, torch, config_cls, model_cls)
        inputs = [
            [0],
            [4, 5, 4, 5, 1, 0, 1, 2],
            [4, 5, 4, 5, 1, 0, 1, 2, 19, 11, 5],
            [63, 0, 63, 0, 63, 2, 5, 31, 4, 5, 0, 1, 2, 3, 5, 9, 9],
        ]
        cases = []
        for ids in inputs:
            x = torch.tensor([ids], dtype=torch.long, device="cpu")
            ref = decoder.forward(ids)
            whole = net(input_ids=x, use_cache=False).logits[0].numpy()
            pool = decoder.pool(blocks_for(len(ids), block), block)
            hf_cache = None
            hf_parts, local_parts, lengths = [], [], []
            with pool.open(len(ids)) as cache:
                for i in range(0, len(ids), chunk):
                    new = x[:, i : i + chunk]
                    out = net(input_ids=new, past_key_values=hf_cache, use_cache=True)
                    hf_cache = out.past_key_values
                    hf_parts.append(out.logits[0].numpy())
                    local_parts.append(decoder.forward(ids[i : i + chunk], cache))
                    lengths.append(int(hf_cache.get_seq_length()))
                    if cache.length != lengths[-1]:
                        raise AssertionError("cache positions disagree")
            pool.audit(drained=True)
            scores = {
                "hf_full": whole,
                "hf_incremental": np.concatenate(hf_parts),
                "lab_paged": np.concatenate(local_parts),
            }
            for name, actual in scores.items():
                mismatch = _first_difference(ref, actual)
                if mismatch is not None:
                    raise AssertionError(f"{name}: first bad [position, vocab] = {mismatch}")
                if not np.array_equal(ref.argmax(axis=1), actual.argmax(axis=1)):
                    raise AssertionError(f"{name}: greedy top-1 differs")
            cases.append(
                {
                    "positions": len(ids),
                    "cache_lengths": lengths,
                    "max_abs": {k: float(np.abs(v - ref).max()) for k, v in scores.items()},
                    "top1_equal": True,
                }
            )

        # Negative control. A transpose alone preserves shape but changes how RoPE
        # pairs the components. Only Q/K are modified, after every positive test.
        for layer, w in zip(net.model.layers, decoder.layers):
            layer.self_attn.q_proj.weight.copy_(torch.from_numpy(w.q.T))
            layer.self_attn.k_proj.weight.copy_(torch.from_numpy(w.k.T))
        wrong = net(input_ids=x, use_cache=False).logits[0].numpy()
        bad = _first_difference(ref, wrong)
        if bad is None or bad[0] == 0:
            raise AssertionError("expected the RoPE negative control to fail after position zero")
        return {
            "evidence": "CPU FP32, random lab weights, no pretrained assets",
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "backend": net.config._attn_implementation,
            "cache": type(hf_cache).__name__,
            "chunk": chunk,
            "block": block,
            "cases": cases,
            "positions_checked": sum(map(len, inputs)),
            "logits_per_path": sum(map(len, inputs)) * decoder.shape.vocab,
            "transpose_only": {
                "positions": len(ids),
                "first_bad_position_vocab": bad,
                "max_abs": float(np.abs(wrong - ref).max()),
            },
        }
