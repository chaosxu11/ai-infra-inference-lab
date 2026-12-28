"""从你本周的一个函数开始。原样运行会显示 TODO，这是有意保留的练习。"""

import numpy as np  # 可在数值题中使用


def gradient(x, w, target):
    """W05. 损失为 0.5 * sum((x @ w - target)**2)。返回对 w 的梯度矩阵。"""
    raise NotImplementedError


def attention(q, k, v):
    """W06. 单头因果自注意力。三个 [T,D] 数组，返回 [T,D]，允许看自己。"""
    raise NotImplementedError


def step_gqa(q, keys, values):
    """W07. 最后一步。q[H,D]，keys/values[T,K,D] 已含当前位置。相邻 H/K 个头共享。"""
    raise NotImplementedError


def topk(values, k):
    """W08. 返回分数最高的 k 个原始下标，分数相同则小下标在前。"""
    raise NotImplementedError


def admit(needed, available, slots):
    """W10. 等待者的页需求均为正且单条可装下。不能插队，返回本轮可接纳的条数。"""
    raise NotImplementedError


def plan(remaining_prompt, budget, chunk):
    """W11/13. 每个活跃请求尚待预填的长度。0 表示要解码。返回每条本轮消耗的 token 数。
    按原顺序先解码，每条最多 1。再按原顺序预填，每条最多 chunk。不能超总预算。
    """
    raise NotImplementedError


def union_time(spans):
    """W14. 返回一组乱序、可重叠的半开区间并集总长度。端点为整数，允许空区间。"""
    raise NotImplementedError


def tiled(x, tile):
    """W15. 有限 FP32 矩阵的逐行稳定 softmax。每次最多取 tile 列，尾部不得漏算。"""
    raise NotImplementedError


def ranges(rows, cores):
    """W16. 返回各核行号半开区间。余数给编号较小的核，允许空区间。"""
    raise NotImplementedError


def tp(x, w):
    """W18. 模拟二路张量并行。返回 (按列切分后拼接, 按归约维切分后求和)，可不整除。"""
    raise NotImplementedError


def dispatch(experts, placement):
    """W19. token i 发自设备 i%2，由 experts[i] 处理。返回 ([两卡负载], 跨设备 token 数)。"""
    raise NotImplementedError


def decode_frames(chunks):
    """W20. 按行分隔的 UTF-8 JSON 对象流，输入是分段 bytes 列表，返回对象列表。
    若最后一条没有换行终止，抛 ValueError。禁止把一次 read 当作一个事件。
    """
    raise NotImplementedError


def score(samples, window_ms, ttft_ms, tpot_ms):
    """W21. 输入为 Sample 列表。返回 (达标数, 每秒达标数, 窗内已发但未结束数)。
    使用 [0,window_ms)，只统计正确的 ok。单 token 的 TPOT 不适用。
    """
    raise NotImplementedError


def capacity(layers, kv_heads, dim, element_bytes, tokens, block, usable_bytes):
    """W22. 返回 (每 token 字节, 单请求向上取整后的字节, 净预算下的静态请求数)。"""
    raise NotImplementedError


def lru_trace(capacity, operations):
    """W24. 操作为 ('put',key,value) 或 ('get',key)，返回 get 结果列表，未命中填 None。
    命中和更新都会变成最近使用。容量可为 0，目标平均 O(1)。
    """
    raise NotImplementedError


def deadlines(events):
    """W26. 按时序处理 (now, 'add'/'cancel'/'poll', name, deadline)，输出每次 poll 的到期 ID 列表。
    按 (deadline, 添加顺序) 升序，同名 add 替换旧任务，取消无效 ID 忽略。
    poll 取走所有 deadline <= now 的任务。cancel/poll 的 deadline 无意义。
    """
    raise NotImplementedError
