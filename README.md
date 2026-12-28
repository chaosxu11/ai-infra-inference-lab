# AI Infra 推理工程实验室

**26 周，每周 8–12 小时。主攻推理引擎与性能优化，兼顾 C++、异构算子、并行计算和在线服务。** 前 22 周练可迁移的能力，最后 4 周核对工作经历、限时模拟和选择目标岗位。

[打开六个月职业规划](AI%20Infra%20职业成长规划｜六个月进阶版.md)　·　[查看 26 周任务](26周实践手册.md)　·　[开始第一题](起步实验/先读我.md)　·　[阅读本机实测报告](docs/06-实测报告.md)

本地推荐打开 [AI Infra 六个月成长手册.html](AI%20Infra%20六个月成长手册.html)。可调起始日和每周工时，逐周记录独立程度，查看全部六章工程实战，试算 KV 容量和从实测数据重算达标吞吐。无需联网或启动服务。进度保存在浏览器本地，移动文件或更换浏览器前请导出备份。在线代码托管页面通常只会显示 HTML 源码，下载后再打开。

## 今天只做一件事

**第 1 周的前 30 分钟。** 先用纸笔求 `[4,5,2,6,7,8]` 中连续严格大于 3 的最长长度。打开 [起步实验/practice.py](起步实验/practice.py)，只改 `longest_run`。在本项目根目录运行以下命令。

```sh
python 起步实验/lab.py check
```

初始显示 `RETRY 0/8` 是正常的。目标为 `PASS 8/8`。下一次把思路翻成 [C++17](起步实验/practice.hpp)，用 `python cpp_lab.py w01` 检查。先完成自己的版本，再看参考。今天不用读完整仓库。

## 十分钟确认项目能跑

核心实验只需要 Python 3.10+ 和 NumPy。起步实验里的两个 Python 脚本可独立用 Python 3.9+ 标准库运行。随附数据均为合成样例。默认实验不下载模型，不读取工作资料。TCP 检查只临时绑定本机 127.0.0.1，验证结束自动关闭。

```sh
python --version
python -c "import numpy; print(numpy.__version__)"
python -m infra_lab demo
python check.py
```

- 缺少 NumPy 时，先在自己的虚拟环境执行 `python -m pip install -r requirements.txt`。已实测 Python 3.11.7 / NumPy 1.26.4 与 Python 3.12.16 / NumPy 2.3.5。
- `demo` 会输出梯度、INT8、全量与增量误差，以及两组实际 decoder 调度结果。短请求首轮分别为 3 和 1，全部结束轮次分别为 4 和 5。轮次没有固定的毫秒换算。
- `python check.py` 只检查参考程序和保存的实验结果。它会临时启动两个 CPU 进程及一次回环测试。`python check.py --cpp` 额外验证 C++。学员作答结果由独立命令判定。
- 初次本地目录已准备项目内 Zig 0.14.1。压缩包与源码不附带编译器。换环境后可以用已有的 GCC、Clang、MSVC 开发终端，也可用 `python -m pip install --target .toolchain ziglang==0.14.1` 安装到项目目录。脚本支持 `--cxx` 指定编译器路径，无需修改全局 PATH。

## 半年交付路线

| 周次 | 做到什么 | 建议打开 | 月末自测 |
| --- | --- | --- | --- |
| W01–04 | Python → C++ 容器、并发与系统定位 | [工程训练](docs/01-工程训练.md) | 能编译、调试、说明一次等待 |
| W05–08 | 梯度、稳定注意力、GQA、RoPE、量化 | [模型与引擎](docs/02-模型与引擎.md) | 找到第一处数值偏差，解释为何不能只比文本 |
| W09–13 | 页池、前缀共享、连续准入、分块与取消 | [手推调度](起步实验/推理实验.md) 与 [引擎实战](docs/02-模型与引擎.md) | 用自己的预算函数驱动小模型，并验证回收 |
| W14–17 | Roofline、时间线、归约、设备映射与测量 | [算子与性能](docs/03-算子与性能.md) | 交一份有负例和适用范围的配对实验 |
| W18–22 | TP、MoE、流式服务、开环压测与故障恢复 | [并行与服务](docs/04-并行与服务.md) 与 [实测报告](docs/06-实测报告.md) | 用原始请求复算结论，解释哪些用户受损 |
| W23–26 | 选岗、案例、两轮换题模拟与补弱 | [面试与交付](docs/05-面试与交付.md) | 六项逐项评估，两次不同题独立通过，再决定试投 |

每周的“本周交付”计入原有 8 小时。10 小时增加反例与复测，12 小时再做一个变式。项目代码用来节省搭建时间，每个阶段至少独立写出一个核心函数，保留一次失败、一次改正和一次换条件复测。

## 一条真实的实验路径

```text
合成 token → 全量因果参考  ───────────────────→  逐位置和输出对拍
     └──→ 分页在线注意力 ← 页表、引用、增长额度       ↑
                  ↑                                 │
            调度与取消 ← 预算函数 ← 自己的 plan      │
                  ↓                                 │
         有界异步流 → 逐请求时间点 → 统计、分组与复算 ─┘
```

| 操作 | 根目录命令 | 先看哪个结果 |
| --- | --- | --- |
| 数值对拍 | `python -m infra_lab model --chunk 3 --block 4` | 11 个位置，3 页最终全空闲 |
| 实际调度 | `python -m infra_lab engine --chunk 3` | 每轮预算、首个输出、已绑定与预留页 |
| 性能分析 | `python -m infra_lab profile` | 理论下界、区间并集与实际 forward |
| C++ 算子 | `python cpp_lab.py rowmax` | 4 种形状的行最大值和尾部有效范围 |
| 配对基准 | `python -m infra_lab bench --save out/bench.json` | 原始点、中位数、MAD、误差 |
| 双进程 | `python -m infra_lab parallel --late-ms 35` | 相同工作量下，一端晚到如何影响另一端 |
| TCP 流式验证 | `python -m infra_lab wire` | 分包重组、有效 token、唯一终态与页回收 |
| 开环重放 | `python -m infra_lab load --rates 40 160 480 --queues 0 8 --window-ms 1200 --repeats 3 --save out/load.json` | 发送偏差、拒绝、窗末未完成与达标量 |
| 六段计时 | `python -m infra_lab load --rates 160 --repeats 3 --window-ms 1200 --stages --save out/stages.json` | 区分排队、等待执行、预填、发布和消费 |
| 故障恢复 | `python -m infra_lab fault --rate 60 --window-ms 1800` | 注入前、中、后的积压和排空 |
| 离线复算 | `python -m infra_lab.review --bucket long --ttft-ms 160` | 只改阈值，观察同一批长请求 |
| 复核各段 | `python -m infra_lab.review results/stages.json` | 同一批窗内正确完成请求，分段均值相加等于平均 TTFT |

命令写文件时使用新路径，已有数据不会被覆盖。`python -m infra_lab --help` 列出源码定位、合成二进制输入和可选设备探针。原始基线和个人实验分开存放。

## 检查自己的实现

```sh
python cpp_lab.py w01
python cpp_lab.py w02
python -m practice w06
python -m practice w11 --seed 42
python -m practice w13 --seed 307
python cpp_lab.py pool
python cpp_lab.py queue
```

- W01–02 改 `起步实验/practice.py` 和 `起步实验/practice.hpp`。此后的 Python 题都在 [practice/mine.py](practice/mine.py)，进阶 C++ 在 [cpp/practice.hpp](cpp/practice.hpp)。无需改动参考代码。
- `python -m practice all` 查看 17 组练习。未作答项显示 TODO，返回非零退出码。`python -m practice all --reference` 只验收随附答案。每个种子合计 389 个检查用例，部分周次共享题目并增加集成检查。复杂度、独立程度和是否能迁移仍需换题核对。
- `w13` 会把自己的 `plan` 接入实际 decoder。若想设计不同策略，先通过默认契约，再以新策略做 A/B 对照。`cpp_lab.py` 为临时编译，默认检查你的代码。附加 `--reference` 时改用独立答案。

## 证据和边界

小模型实际执行矩阵运算和分页 KV 读写。调度器在一轮中逐请求计算，未实现设备融合批处理。服务压测和阶段计时都是这台 CPU 的本地实验。双进程通过管道交换数据，没有在 HCCL、NCCL 上测带宽。vLLM 和 vLLM-Ascend 使用静态源码定位，没有运行完整框架。设备探针需要已有授权环境。本次没有 GPU 或 NPU 性能结论。

`results/` 留有 18 组主压测、6 组追加计时、单次故障演练、微基准、源码定位和检查数据。`out/`、`private/`、`.toolchain/`、进度备份与编译产物默认被 Git 忽略。个人注记只保留合成样例与披露许可范围内的内容。工作材料留在原授权环境。

**维护手册。** HTML 已预生成，日常学习无需 Node。修改 Markdown 后若要更新本地阅读版，在 Node.js 22+ 环境执行 `npm install --ignore-scripts` 和 `npm run build:reader`。构建器读取主文、26 周手册、工程实战、起步源码与固定基线。请只用自己信任的源文件重新构建。
