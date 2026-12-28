"""开源变式。每次只改一项，保存后在根目录运行 python -m practice.oss w07 等。"""

import numpy as np
from infra_lab.split_kv import State


def projection(matrix, heads):
    """W07. FP32 权重 [输入宽, heads*D]，D 为偶数。逐头将相邻实虚对改为前半实、后半虚。
    返回转置后的 [heads*D, 输入宽]，不改变输入。例子 [r0,i0,r1,i1] → [r0,r1,i0,i1]。
    """
    raise NotImplementedError


def can_free(terminal, pending_receives, last_write, completed):
    """W12. 请求已终止、在途接收数为 0、最后写序号不大于已完成的连续序号时返回 True。
    只考虑这三个门槛。所有序号均为非负整数，返回 Python bool。
    """
    raise NotImplementedError


def hit_length(tokens, namespace, entries, block):
    """W13. entries 是 (命名空间, 前缀元组) 的集合。连续整页命中才能跳过，至少重算末 token。
    输入 tokens 为非空元组。返回可跳过的 token 数。遇首个缺失页就停止，不能改动 entries。
    """
    raise NotImplementedError


def merge(a: State, b: State) -> State:
    """W15. 合并两个未归一化状态。high / mass 形状 [T,H,1]，total 为 [T,H,D]。
    空分片为 (-inf,0,0)，两个都空仍返回空。采用自然指数，不能先把局部输出求平均。
    """
    raise NotImplementedError


def interval(output_tokens, first_count, explicit_empty, elapsed_ms):
    """W21. 返回平均解码间隔。elapsed_ms 从首块到结束，总 token 少于 2 返回 None。
    明确的空首块不扣 token。否则扣除首块个数，缺省、非正或不小于总数时按 1 处理。
    """
    raise NotImplementedError
