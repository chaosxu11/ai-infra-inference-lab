"""W08 独立验收。只修改本文件中的 TODO。

从仓库根目录运行 python -m month02.grade w08。
优先用基础张量操作实现，避免调用现成的对应算子或参考答案。
单周验收提供前三周的组件。--chain 改用你写的全部四周组件。
"""
import torch
from torch import Tensor

from month02.core import Cache, Config, LayerKV, Stack, Weights


def block(x: Tensor, w: Weights, cfg: Config, layer: int, past: LayerKV | None, *,
          ops: Stack) -> tuple[Tensor, LayerKV]:
    """输入和输出均为 [B, T, hidden]。实现一个无偏置的 Pre-Norm 解码层。
    权重名在 core.make_weights 中定义。先做归一化、注意力和残差，再做归一化、前馈和残差。
    用 ops.basic 的 linear、rms_norm、swiglu，ops.heads 的 split_heads、merge_heads，
    以及 ops.cached(q, k, v, past, theta=cfg.theta)。只返回本层的新状态。"""
    # TODO
    raise NotImplementedError("block")


def forward(ids: Tensor, w: Weights, cfg: Config, past: Cache | None = None, *,
            ops: Stack) -> tuple[Tensor, Cache]:
    """ids 是本次新增的整型 [B,T]。返回所有新增位置的 [B,T,vocab] 分数和逐层缓存元组。
    每层只接收自己的历史。使用 model.embed_tokens.weight、model.norm.weight、lm_head.weight。
    拒绝空输入、历史层数或历史长度不一致，抛 ValueError。输入始终是合法词表 ID。"""
    # TODO
    raise NotImplementedError("forward")


def generate(prompt: list[int], w: Weights, cfg: Config, max_new_tokens: int,
             eos_id: int | None = None, *, ops: Stack) -> list[int]:
    """仅单请求。调用 ops.forward(ids, w, cfg, past)，首轮输入完整提示，之后只传上个 token。
    只返回新生成的 ID，贪心并列取最小 ID，EOS 计入输出，0 也是合法 EOS。
    上限为零不执行前向，空提示或负上限抛 ValueError。最后一枚输出不再回灌。"""
    # TODO
    raise NotImplementedError("generate")
