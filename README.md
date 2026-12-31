# AI Infra 推理工程实验室

**六个月，26 周，主攻推理引擎与性能优化。** 从会写 Python、C++ 刚起步出发，每周围绕一个有难度的工程问题，同时学语言、引擎源码和底层算子。常规周 12 小时，忙周 8–10 小时。前 22 周练新技术，最后 4 周再整理工作和模拟面试。

**[先看 26 周路线图](26周实践手册.md#map)　·　[直接开始 W01](26周实践手册.md#w01)　·　[完整职业规划](AI%20Infra%20职业成长规划｜六个月进阶版.md)　·　[开源源码导读](docs/07-开源实战.md)**

本地可双击 [AI Infra 六个月成长手册.html](AI%20Infra%20六个月成长手册.html)。路线图支持按技术方向浏览，点击周次查看任务和掌握标准。可以回放请求、试算 KV 容量、切换前缀缓存容量、重算达标吞吐并记录进度。无需联网或启动服务。进度保存在浏览器本地，移动文件或更换浏览器前请先导出。GitHub 通常只显示 HTML 源码。

## 一条贯穿半年的学习路线

**核心问题**　长短请求共用一个推理引擎时，怎样在保证结果正确、资源可回收的前提下，让更多请求在延迟目标内完成？

| 周次 | 引擎与模型 | 算子与系统 | 阶段成果 |
| --- | --- | --- | --- |
| [W01–04](26周实践手册.md#w01) | Nano-vLLM 生成、请求状态、变长打包、采样 | C++17、所有权、队列、KV 地址、稳定 softmax | 能逐轮解释的 C++ 请求回放器 |
| [W05–08](26周实践手册.md#w05) | Transformer、GQA、RoPE、增量生成 | 布局、RMSNorm、GEMM、量化、误差 | 能逐位置验证的小模型 |
| [W09–13](26周实践手册.md#w09) | Nano-vLLM → vLLM V1，连续批处理与前缀缓存 | C++ 页池、抢占、异步释放、反例 | 能接收自己调度策略的运行时 |
| [W14–17](26周实践手册.md#w14) | 图执行、后端选择、分片注意力 | Roofline、在线归约、Ascend C、性能测量 | 接入解码器的归约与性能报告 |
| [W18–22](26周实践手册.md#w18) | TP、MoE、P/D 分离、流式推理 | 通信、背压、达标吞吐、故障恢复 | 有容量依据和回退条件的服务方案 |
| [W23–26](26周实践手册.md#w23) | 长文问答与实时代码补全两轮设计 | 限时 C++、跨层排障、技术答辩 | 两项独立案例和投递判断 |

## 第一周就读 Nano-vLLM

**本周做一个 C++ 请求回放器。** 学习 C++17 类型、函数、引用、容器、结构体和调试，追踪 [generate 与 step](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/llm_engine.py#L43-L90) 到 [postprocess](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/scheduler.py#L75-L92)。能解释哪一轮产生第一个 token、何时会丢弃中间候选，以及请求结束时为什么少算一个位置。

先预测输入 5、输出 3、预填上限 3 的逐轮状态。在 [my_runtime/main.cpp](my_runtime/main.cpp) 写自己的 `replay`。第一条命令查固定源码，第二条编译你的 C++ 并核对 7 组输入，第三条用两层 CPU 解码器显示对照轨迹。初始模板会提示 `RETRY`，详见[首月工程说明](docs/01-工程训练.md)。

```sh
python -m infra_lab.oss show W01
python cpp_lab.py replay
python -m infra_lab journey
```

**以后沿用同一条路径。** 从 W11 起，可以把写在 [practice/mine.py](practice/mine.py) 的 `plan` 和 W15 写在 [practice/oss_mine.py](practice/oss_mine.py) 的 `merge` 接入同一个解码器。以下命令省略 `--mine` 则跑参考实现。最后一条同时检查策略、KV、每个新位置的 logits、生成结果和释放。验证过程中会重算完整前缀，不能用来测速。

```sh
python -m infra_lab journey --mix --prompt 12 --outputs 2 --chunk 3 --mine plan
python -m infra_lab journey --mix --prompt 12 --outputs 2 --parts 5 --mine both
```

已有的[循环、容器和队列热身](起步实验/先读我.md)可以按需跳过。通过这些小题只说明一个局部功能正确。验收时看能否独立改动项目、解释边界并换条件复测。

## 按问题查开源项目

从 [Nano-vLLM](docs/07-开源实战.md) 入手，沿调用链查源码。11 个开源项目共 66 个固定入口。每周按学习问题跳转到相关函数，其他仓库在需要比较时再查。无需全部安装。

| 周次与开源项目 | 先问什么 | 直接看证据 |
| --- | --- | --- |
| W01–04 · Nano-vLLM | 为什么有候选却没追加输出？怎样从变长批次找到每条请求最后一行？ | [生成到采样](docs/07-开源实战.md) 与 [本地对照](infra_lab/journey.py) |
| W07 · Transformers | 同一份权重只转置 Q/K，为什么形状正确、第二个位置却算错？ | [CPU 同权重逐位置对拍](results/hf.json) |
| W09–11 · Nano-vLLM | B 的预填先执行，A 要多等几轮？换一次长度再比较 | [上游调度器与本地 Engine 轨迹](results/nano.json) |
| W12–13 · vLLM、SGLang | 取消后何时安全回收？为何 4 页加到 5 页没有减少计算？ | [自写前缀缓存](infra_lab/prefix.py) 与 [6 档容量对照](results/prefix-sweep.json) |
| W14–17 · Triton、FlashInfer、vLLM-Ascend | 两块局部结果直接平均为何得到 0.5，正确值却约为 0.998？ | [分片实验](results/split-kv.json) 与 [昇腾核验方法](docs/03-算子与性能.md) |
| W18–22 · Gloo、LMCache、AIPerf | 搬运和重算谁更快？流式首块含多个 token 时，平均间隔怎么算？ | [并行与服务](docs/04-并行与服务.md) 与 [开源题目](practice/oss_mine.py) |

**选做题库。** 在 [practice/oss_mine.py](practice/oss_mine.py) 任选 W07、W12、W13、W15、W21，运行 `python -m practice.oss w13` 等对应命令。5 组共 333 个检查。`python -m practice.oss all --reference` 只验证参考实现。原来的 [17 组基础练习](practice/mine.py) 可继续独立使用。

**重跑真实开源代码。** 默认环境只需 NumPy。复跑 `hf` 和 `nano` 需按 [第 7 章的隔离安装步骤](docs/07-开源实战.md) 安装可选依赖，Nano-vLLM 还需要本地固定版本源码。`python -m infra_lab.oss verify all --online` 显式联网读取公开文件，校验 [版本清单](infra_lab/upstream.json)。其余查阅和随附结果均可离线使用。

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
- C++17 可使用系统编译器，源码不附带编译器。换环境后可以用已有的 GCC、Clang、MSVC 开发终端，也可用 `python -m pip install --target .toolchain ziglang==0.14.1` 安装到项目目录。脚本支持 `--cxx` 指定编译器路径，无需修改全局 PATH。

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
| 分块对照 | `python -m infra_lab.review results/chunks.json --bucket short` | W11 缩小分块对短请求的帮助，在 W21 持续到达时还能保留吗？ |
| 故障恢复 | `python -m infra_lab fault --rate 60 --window-ms 1800` | 注入前、中、后的积压和排空 |
| 离线复算 | `python -m infra_lab.review --bucket long --ttft-ms 160` | 只改阈值，观察同一批长请求 |
| 复核各段 | `python -m infra_lab.review results/stages.json` | 同一批窗内正确完成请求，分段均值相加等于平均 TTFT |

**从正确性走到服务测试。** 用 `journey` 验证后，`load` 和 `fault` 都可以沿用 `--mine plan`、`--mine merge` 或 `--mine both`。在 `load` 加 `--chunk 3 6 --repeats 4` 可交替比较两种分块上限。比较归约时固定调度与分块，再换实现，避免同时改两个变量。见[并行与服务](docs/04-并行与服务.md)和[16 个窗口的实测记录](results/chunks.json)。

命令写文件时使用新路径，已有数据不会被覆盖。`python -m infra_lab --help` 列出源码定位、合成二进制输入和可选设备探针。原始基线和个人实验分开存放。

## 检查自己的实现

```sh
python cpp_lab.py replay
python cpp_lab.py w01
python cpp_lab.py w02
python -m practice w06
python -m practice w11 --seed 42
python -m practice w13 --seed 307
python cpp_lab.py pool
python cpp_lab.py queue
```

- `replay` 用小模型逐轮检查你的回放器，固定候选 ID 单独核对。旧编号 W01–02 的热身可改 `起步实验/practice.py` 和 `起步实验/practice.hpp`。后续基础题在 [practice/mine.py](practice/mine.py)，进阶 C++ 在 [cpp/practice.hpp](cpp/practice.hpp)。无需改动参考代码。
- `python -m practice all` 查看 17 组练习。未作答项显示 TODO，返回非零退出码。`python -m practice all --reference` 只验收随附答案。每个种子合计 389 个检查用例，部分周次共享题目并增加集成检查。复杂度、独立程度和是否能迁移仍需换题核对。
- `w13` 会把自己的 `plan` 接入实际 decoder。若想设计不同策略，先通过默认契约，再以新策略做 A/B 对照。`cpp_lab.py` 为临时编译，默认检查你的代码。附加 `--reference` 时改用独立答案。

## 证据和边界

小模型实际执行矩阵运算和分页 KV 读写。调度器在一轮中逐请求计算，未实现设备融合批处理。服务压测和阶段计时都是这台 CPU 的本地实验。双进程通过管道交换数据，没有在 HCCL、NCCL 上测带宽。已用 Transformers 在 CPU 做同权重对拍，另运行 Nano-vLLM 的调度和块管理模块，用合成候选 ID 推进。vLLM、SGLang 和 vLLM-Ascend 等只做源码核对与局部机制实验。没有 GPU 或 NPU 性能结论。

`results/` 留有 [7 组请求轨迹](results/journey.json)、18 组主压测、6 组追加计时、16 组分块对照、单次故障演练、微基准和源码定位。统计口径见[实测报告](docs/06-实测报告.md)。`out/`、`private/`、`.toolchain/`、进度备份与编译产物默认被 Git 忽略。个人注记只保留合成样例与披露许可范围内的内容。工作材料留在原授权环境。

**维护手册。** HTML 已预生成，日常学习无需 Node。修改 Markdown 后若要更新本地阅读版，在 Node.js 22+ 环境执行 `npm install --ignore-scripts` 和 `npm run build:reader`。构建器读取主文、26 周手册、工程实战、起步源码与固定基线。请只用自己信任的源文件重新构建。
