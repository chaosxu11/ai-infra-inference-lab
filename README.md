# AI Infra 六个月学习路线

**方向**　推理引擎研发与性能优化，算子以昇腾 Ascend C 为主。每月集中学一个方向，共 26 周。

**每周 8–12 小时**　先读当周主资料，围绕验收目标动手。能脱离示例完成，再换一种输入或约束说明结果。时间紧时先完成主任务，延伸阅读可跳过。

<a id="roadmap"></a>

## 六个月总览

| 阶段 | 月末独立成果 | 按周跳转 |
| --- | --- | --- |
| 第 1 个月 · C++ 与系统编程 | 可安全关闭的 C++ 线程池 | [W01](#w01)　[W02](#w02)　[W03](#w03)　[W04](#w04) |
| [第 2 个月 · Transformer 与大模型推理原理](month02/README.md) | 支持增量生成的两层小模型 | [W05](#w05)　[W06](#w06)　[W07](#w07)　[W08](#w08) |
| 第 3 个月 · Nano-vLLM 推理引擎 | 单机简化推理引擎 Mini-vLLM | [W09](#w09)　[W10](#w10)　[W11](#w11)　[W12](#w12)　[W13](#w13) |
| 第 4 个月 · vLLM V1 与推理性能优化 | 分块预填对照实验与优化建议 | [W14](#w14)　[W15](#w15)　[W16](#w16)　[W17](#w17) |
| 第 5 个月 · AI 芯片架构与 Ascend C 算子开发 | 行 Softmax 实现、精度与调优记录 | [W18](#w18)　[W19](#w19)　[W20](#w20)　[W21](#w21)　[W22](#w22) |
| 第 6 个月 · 项目梳理与面试准备 | 两个技术案例、两轮模拟和试投判断 | [W23](#w23)　[W24](#w24)　[W25](#w25)　[W26](#w26) |

源码链接尽量定位到固定版本的文件和函数。先看链接指向的片段，能解释数据如何进入和离开这个函数，就回到本周任务。

## 第 1 个月　C++ 与系统编程

**月目标**　从能看懂语法，到能独立写一个小型线程池，解释内存由谁释放、任务由谁执行、线程何时退出。

用 C++17。主教材选 LearnCpp，按主题查章节。开头先熟悉编译和断点，模板元编程、复杂继承和无锁队列可以后学。

<a id="w01"></a>

### W01　C++ 基础语法与调试　·　学会把问题拆成函数

- **学习重点**　掌握类型、整除、分支、循环、函数和作用域。用 string 和 vector 保存输入，区分按值、按引用和按只读引用传参，理解指针可能为空。
- **推荐阅读**　[LearnCpp · 选读第 1、2、4、8 章，查第 12 章引用与指针](https://www.learncpp.com/)　·　[第 16.2 节 · vector](https://www.learncpp.com/cpp-tutorial/introduction-to-stdvector-and-list-constructors/)　｜　延伸阅读 [第 3.7 节 · 断点调试](https://www.learncpp.com/cpp-tutorial/using-an-integrated-debugger-running-and-breakpoints/)
- **本周验收**　写一个整数统计程序，输出最小值、最大值、均值和中位数。能处理空输入、偶数个样本和重复值。用断点定位一次整除或下标错误。

<a id="w02"></a>

### W02　对象生命周期与内存管理　·　写出能自动释放资源的 Buffer

- **学习重点**　构造、析构、作用域、指针失效、深浅拷贝、移动语义和智能指针。理解 RAII 如何在正常返回和异常时释放资源。继承和虚析构先掌握使用条件。
- **推荐阅读**　[微软中文 · 对象生存期与 RAII](https://learn.microsoft.com/zh-cn/cpp/cpp/object-lifetime-and-resource-management-modern-cpp?view=msvc-170)　·　[LearnCpp 22.3 · 移动构造与移动赋值](https://www.learncpp.com/cpp-tutorial/move-constructors-and-move-assignment/)
- **本周验收**　让 Buffer 只允许移动，能安全地把一个已有资源的对象移动赋值给另一个。画出谁持有哪块内存，解释原资源、移出对象、异常退出各怎样处理。

<a id="w03"></a>

### W03　STL 容器与数据结构　·　根据操作和复杂度选容器

- **学习重点**　对比 vector、list、deque、unordered_map 与 priority_queue。理解迭代器失效、模板参数、比较器和 Lambda。用循环队列和 Top-K 练习容量限制与并列规则。
- **推荐阅读**　[力扣 146 · LRU 缓存](https://leetcode.cn/problems/lru-cache/)　·　[Hello 算法 · Top-K 问题](https://github.com/krahets/hello-algo/blob/7d5cd3ef416e3d595e1790ba71c2a2977381a0bf/docs/chapter_heap/top_k.md)
- **本周验收**　独立写出定容量 LRU 缓存。读取和更新平均为 O(1)，容量为 0、更新同一键、读取后改变淘汰顺序都正确。能说明为什么哈希表要保存链表位置。

<a id="w04"></a>

### W04　线程同步与工程构建　·　实现可安全关闭的线程池

- **学习重点**　区分进程与线程、共享内存与线程栈。学习互斥锁、条件变量、谓词等待、原子变量和线程回收。用 CMake 区分调试与优化构建。
- **推荐阅读**　[微软中文 · 条件变量与等待](https://learn.microsoft.com/zh-cn/cpp/standard-library/condition-variable-class?view=msvc-170)　·　[ThreadPool.h · 工作循环与析构](https://github.com/progschj/ThreadPool/blob/9a42ec1329f259a5f4881a291db1dcb8f2ad9040/ThreadPool.h#L31-L98)　｜　延伸阅读 [CMake · 入门部分](https://cmake.org/cmake/help/latest/guide/tutorial/index.html)
- **本周验收**　实现提交任务、等待工作和关闭线程池。约定关闭后拒绝新任务、完成已接收任务。空队列和有积压时都能退出，每个已接收任务只执行一次。能解释为什么唤醒后仍要检查条件。

[返回六个月总览](#roadmap)

## 第 2 个月　Transformer 与大模型推理原理

**月目标**　用 PyTorch 在 CPU 上搭出两层 Llama 风格的小模型，证明逐步推理与全量计算在相同条件下得到一致的结果。

用小尺寸随机权重，固定输入和贪心解码。重点看每层的形状和数值。随机模型生成的文本没有质量评估价值。

**[第二个月课件与运行说明](month02/README.md)**　每周一份可直接阅读和运行的 Jupyter 课件，配套独立练习、自动验收和参考答案。只需 CPU。

<a id="w05"></a>

### W05　张量、线性层与归一化　·　看懂一个模型层在算什么

[课件与实验](month02/w05/lesson.ipynb)　·　[独立练习](month02/w05/exercise.py)

- **学习重点**　理解矩阵乘法、广播、步幅、转置和连续存储。用简单线性层理解梯度，再读 RMSNorm、SwiGLU 与稳定 Softmax，弄清归约轴和累加精度。
- **推荐阅读**　[PyTorch · 张量与操作](https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html)　·　[LlamaRMSNorm · 均方归一化](https://github.com/huggingface/transformers/blob/753d61104116eefc8ffc977327b441ee0c8d599f/src/transformers/models/llama/modeling_llama.py#L53-L69)　｜　延伸阅读 [LlamaMLP · 门控与投影](https://github.com/huggingface/transformers/blob/753d61104116eefc8ffc977327b441ee0c8d599f/src/transformers/models/llama/modeling_llama.py#L143-L157)
- **本周验收**　用基础张量运算写出 Linear、RMSNorm、SwiGLU 和稳定 Softmax，与库函数或独立公式核对。能说出每一步的形状，解释大数取指数为什么溢出、转置后何时需要复制。

<a id="w06"></a>

### W06　因果注意力与 GQA　·　从单头注意力写到分组查询注意力

[课件与实验](month02/w06/lesson.ipynb)　·　[独立练习](month02/w06/exercise.py)

- **学习重点**　看懂 Q、K、V 的投影与拆头，沿缩放点积、因果掩码、Softmax、加权求和与输出投影追踪维度。比较 MHA、MQA 和 GQA 的头数、共享方式与缓存量。
- **推荐阅读**　[图解 Transformer · 先看自注意力图](https://jalammar.github.io/illustrated-transformer/)　·　[LlamaAttention · 看分组与前向](https://github.com/huggingface/transformers/blob/753d61104116eefc8ffc977327b441ee0c8d599f/src/transformers/models/llama/modeling_llama.py#L159-L266)　｜　延伸阅读 [GQA 论文 · 看多种头分组示意图](https://arxiv.org/abs/2305.13245)
- **本周验收**　实现支持 4 个查询头、2 个 KV 头的因果注意力。能说清每个查询头读哪组 K/V。修改最后一个输入，前面位置的输出保持不变。

<a id="w07"></a>

### W07　RoPE 与增量 KV Cache　·　让新 token 正确复用历史信息

[课件与实验](month02/w07/lesson.ipynb)　·　[独立练习](month02/w07/exercise.py)

- **学习重点**　掌握位置旋转如何作用于 Q、K，区分绝对位置、缓存长度和本轮输入长度。理解有历史时因果掩码为何不再是方阵，按层数、KV 头数、头维和精度估算缓存字节数。
- **推荐阅读**　[Hugging Face · 缓存原理与位置](https://huggingface.co/docs/transformers/en/cache_explanation)　·　[Llama · RoPE 配对及旋转](https://github.com/huggingface/transformers/blob/753d61104116eefc8ffc977327b441ee0c8d599f/src/transformers/models/llama/modeling_llama.py#L109-L140)　｜　延伸阅读 [DynamicLayer · 缓存追加](https://github.com/huggingface/transformers/blob/753d61104116eefc8ffc977327b441ee0c8d599f/src/transformers/cache_utils.py#L98-L124)
- **本周验收**　实现带连续缓存的增量注意力。已有 5 个位置，再输入 3 个时，三行分别能看见 6、7、8 个键。对比全量和分块输出，能定位一次位置偏移错误。

<a id="w08"></a>

### W08　完整的自回归模型　·　完成可以生成的小型 Llama

[课件与实验](month02/w08/lesson.ipynb)　·　[独立练习](month02/w08/exercise.py)

- **学习重点**　把词嵌入、两层解码器、残差、最终归一化和词表投影连起来。区分整段预填与单步解码，掌握贪心选择、结束标记和最大输出长度。
- **推荐阅读**　[LlamaDecoderLayer · 残差顺序](https://github.com/huggingface/transformers/blob/753d61104116eefc8ffc977327b441ee0c8d599f/src/transformers/models/llama/modeling_llama.py#L268-L313)　·　[LlamaModel 到 LlamaForCausalLM](https://github.com/huggingface/transformers/blob/753d61104116eefc8ffc977327b441ee0c8d599f/src/transformers/models/llama/modeling_llama.py#L334-L485)
- **本周验收**　同一份权重分别执行全量重算、分块预填和逐步解码。逐位置比较词表分数（logits），说明浮点容差，核对贪心输出。能解释为什么只看最终文本容易漏掉数值错误。

[返回六个月总览](#roadmap)

## 第 3 个月　Nano-vLLM 推理引擎

**月目标**　独立写出简化版推理引擎，让不同长度的请求共享一套计算和分页缓存，并且在结束后正确归还资源。

这五周只读 Nano-vLLM。先用固定候选 token 检查控制流程，W13 再接入上月模型。单机 CPU 足够验证逻辑，CUDA Graph 本月只要求读懂。

<a id="w09"></a>

### W09　请求入口与生成循环　·　解释一条请求何时产生输出

- **学习重点**　顺着 generate、add_request、step 和 postprocess 读。区分提示长度、已计算位置数、已生成数量和调用方收到结果的时刻。
- **推荐阅读**　[llm_engine.py · 生成入口](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/llm_engine.py#L43-L90)　·　[sequence.py · 请求状态](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/sequence.py#L14-L70)
- **本周验收**　写出请求对象和单请求生成循环。提示 5 个 token、输出 3 个、单轮预填上限 3 时，各轮计算 3、2、1、1 个位置。能解释首轮为何没有接纳候选、最后一个输出为什么不再写入 KV。

<a id="w10"></a>

### W10　连续批处理与调度　·　决定每一轮选哪些请求

- **学习重点**　理解等待与运行队列、批次补位、预填优先、单轮预算、抢占和恢复。重点读清固定版本中预填分支提前返回的条件。
- **推荐阅读**　[scheduler.py · 调度、抢占与后处理](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/scheduler.py#L25-L92)
- **本周验收**　写一个多请求调度器。让新请求在长请求解码途中到达，预测每一轮谁被选中。能解释为什么短请求可能更早获得首个输出，整批请求却更晚结束。

<a id="w11"></a>

### W11　分页 KV Cache　·　正确分配、复用和释放物理页

- **学习重点**　区分逻辑块与物理页、页内偏移、空闲表与引用计数。理解完整前缀页怎样共享，可写尾页为什么需要隔离。
- **推荐阅读**　[block_manager.py · 申请到释放](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/block_manager.py#L58-L120)　·　[PagedAttention 论文 · 看分页和共享示意图](https://arxiv.org/abs/2309.06180)
- **本周验收**　实现页分配器。页长为 4 时能算出第 5 个位置的物理槽。两条请求共享首页，释放其中一条后另一条仍能读取。申请失败不破坏已有页表，最终没有在用页泄漏。

<a id="w12"></a>

### W12　模型输入与执行　·　把变长请求整理成算子能读懂的输入

- **学习重点**　读 prepare_prefill 和 prepare_decode，弄清 token、位置、累计长度、槽位映射和块表的用途。再看 CUDA Graph 重放为什么需要固定缓冲区与形状档位。
- **推荐阅读**　[model_runner.py · 预填与解码](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/model_runner.py#L123-L188)　·　[attention.py · KV 写入与读取](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/layers/attention.py#L10-L75)　｜　延伸阅读 [model_runner.py · 执行与图捕获](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/model_runner.py#L195-L257)
- **本周验收**　实现两条序列的打包和还原。新增长度为 3、2 时，能推出从 0 计数的末行下标为 2、4。第一条已缓存 4 个位置时，能解释查询与键的累计长度为什么不同。

<a id="w13"></a>

### W13　Mini-vLLM 联调　·　用自己的调度器驱动真实小模型

- **学习重点**　把请求、调度、分页存储、输入和模型前向接通。先保证每个请求读取正确的历史，再处理交错到达、提前结束与资源回收。
- **推荐阅读**　[LLMEngine.step · 核对调用顺序](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/llm_engine.py#L49-L56)　·　[ModelRunner.run · 核对模型输出](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/model_runner.py#L195-L220)
- **本周验收**　用两条长度不同的请求同时生成，在相同权重和贪心策略下，逐条结果与分别运行一致。改变到达顺序再测。能指出自己的实现与 Nano-vLLM 在批处理或执行后端上的一个差异。

[返回六个月总览](#roadmap)

## 第 4 个月　vLLM V1 与推理性能优化

**月目标**　能沿 vLLM V1 的请求路径定位调度、缓存和通信开销，用一次可复查的对照实验判断优化对哪些请求有效。

每周只追一条调用路径。W17 的测量可以在自己的小引擎上完成，写明实际运行的后端。只有真正运行了 vLLM，才把数据称为 vLLM 实测。

<a id="w14"></a>

### W14　vLLM V1 与分块预填　·　读懂一轮执行中的预算分配

- **学习重点**　从 EngineCore.step 追到 Scheduler.schedule，再看 Executor、Worker 和结果更新。区分请求并发上限、每步 token 预算和 KV 容量，理解长预填如何干扰已运行的解码。
- **推荐阅读**　[vLLM · 架构图与进程职责](https://docs.vllm.ai/en/stable/design/arch_overview/)　·　[EngineCore.step · 执行路径](https://github.com/vllm-project/vllm/blob/1bb2b81397493e7f94f678392d748780b5377398/vllm/v1/engine/core.py#L700-L742)　｜　延伸阅读 [Scheduler.schedule · 预算入口](https://github.com/vllm-project/vllm/blob/1bb2b81397493e7f94f678392d748780b5377398/vllm/v1/core/sched/scheduler.py#L801-L854)
- **本周验收**　画出一轮调度的输入与输出。假设本轮总预算 8，已有 3 条解码各需 1 个位置，能解释在其余资源充足时新预填为何最多使用 5 个。减少可用页数后指出哪项约束先触发。

<a id="w15"></a>

### W15　前缀缓存与淘汰　·　判断哪些 KV 能够安全复用

- **学习重点**　按 get_computed_blocks、allocate_slots、free_blocks 追踪一次命中与释放。比较块哈希和前缀树。区分命中页、活跃页与可淘汰页，考虑模型版本和租户隔离。
- **推荐阅读**　[vLLM · 命中判定](https://github.com/vllm-project/vllm/blob/1bb2b81397493e7f94f678392d748780b5377398/vllm/v1/core/kv_cache_manager.py#L466-L509)　·　[BlockPool · 淘汰与释放](https://github.com/vllm-project/vllm/blob/1bb2b81397493e7f94f678392d748780b5377398/vllm/v1/core/block_pool.py#L793-L869)　｜　延伸阅读 [SGLang · 前缀树匹配](https://github.com/sgl-project/sglang/blob/2b9bb09cff94382bc54706a8a9db4c4589f80730/python/sglang/srt/mem_cache/radix_cache.py#L463-L517)
- **本周验收**　实现一项前缀复用策略。用相同前缀、末尾分叉和不同命名空间验证结果。能解释只保存 KV 时，完全命中仍可能需要重算最后一个位置，以及命中率升高为何未必提速。

<a id="w16"></a>

### W16　并行推理与通信　·　能画出一层模型怎样拆到两张卡

- **学习重点**　重点掌握张量并行的列切、行切与 AllReduce。用输入输出形状区分 AllGather、ReduceScatter 和 AllToAll。能说出 DP、PP、EP 分别拆什么，以及 MoE 热点如何拖慢一轮。
- **推荐阅读**　[How To Scale Your Model · 矩阵切分图](https://jax-ml.github.io/scaling-book/sharding/)　·　[vLLM · 列并行前向](https://github.com/vllm-project/vllm/blob/1bb2b81397493e7f94f678392d748780b5377398/vllm/model_executor/layers/linear.py#L627-L654)　｜　延伸阅读 [vLLM · 行并行前向](https://github.com/vllm-project/vllm/blob/1bb2b81397493e7f94f678392d748780b5377398/vllm/model_executor/layers/linear.py#L1833-L1868)
- **本周验收**　把 4 维输入投影到 8 维，再投影回 4 维。用 CPU 模拟两路切分，结果与单路计算核对。能画出第一层怎样保留分片、第二层为什么需要求和，并算出待通信张量的字节数。

<a id="w17"></a>

### W17　性能测量与调度优化　·　用同一批请求评估一次改动

- **学习重点**　区分首 token 延迟 TTFT、相邻间隔 ITL、平均后续 token 时间 TPOT、P95、吞吐和达标吞吐。单输出请求不计算 TPOT。量化、投机解码、预填解码分离先了解各自针对的瓶颈，本周只实测分块上限。
- **推荐阅读**　[vLLM · calculate_metrics](https://github.com/vllm-project/vllm/blob/1bb2b81397493e7f94f678392d748780b5377398/vllm/benchmarks/serve.py#L673-L762)　·　[vLLM · 调度参数与调优](https://docs.vllm.ai/en/stable/configuration/optimization/)　｜　延伸阅读 [How To Scale Your Model · 推理成本](https://jax-ml.github.io/scaling-book/inference/)
- **本周验收**　固定到达计划、请求长度和并发槽位，只换分块上限。分别报告长短请求的 TTFT、达标数、拒绝数和样本量。用窗内正确且满足延迟目标的完成数除以窗口时长，写明谁受益、谁变慢、何时应回退。

[返回六个月总览](#roadmap)

## 第 5 个月　AI 芯片架构与 Ascend C 算子开发

**月目标**　从简单 Add 走到稳定行 Softmax，掌握分核、分块、数值校验和性能分析，并能解释同一套归约原理怎样用于注意力。

优先使用获准的昇腾环境，编译方式和接口以本机 CANN 与芯片版本为准。无卡时先验证索引、数值和分块，设备编译、流水与提速保留待测。

<a id="w18"></a>

### W18　芯片架构与 Roofline　·　先估计算和搬运各要多少时间

- **学习重点**　以昇腾为主，理解 AI Core、Cube、Vector、全局内存 GM、片上缓冲 UB 与 L1 的用途。对照 GPU 的 SM、warp 和共享内存，避免把两套执行模型逐项等同。
- **推荐阅读**　[昇腾社区 · Ascend C 开发入口](https://www.hiascend.com/ascend-c)　·　[How To Scale Your Model · Roofline](https://jax-ml.github.io/scaling-book/roofline/)　｜　延伸阅读 [CUDA 指南 · 线程组织与内存](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html)
- **本周验收**　画出矩阵乘的数据流。固定权重，比较单行和 128 行输入的浮点运算量、最少访存字节与算术强度。能预测哪种更容易受带宽限制，并说出验证这一判断需要什么数据。

<a id="w19"></a>

### W19　Ascend C 开发流程　·　独立完成一个 Add 算子

- **学习重点**　从 Host 侧的 Tiling 参数读到 Kernel 侧的初始化、搬入、计算和写回。分清核间分工与核内分块，理解队列中的分配、入队、出队、释放和缓冲复用。
- **推荐阅读**　[昇腾官方 Add · 看每块数据怎样移动](https://github.com/Ascend/samples/blob/fc2aea93e48be8f8cee51d0c6c1b13a08155f83a/cplusplus/level1_single_api/4_op_dev/6_ascendc_custom_op/kernel_invocation/Add/add_custom.cpp#L18-L106)　·　[vLLM-Ascend · 看 Host 怎样决定分块](https://github.com/vllm-project/vllm-ascend/blob/fb6073fd9cd71e33ef8ac2581d4d7037139c9647/csrc/scripts/opgen/template/add/op_host/add_example_tiling.cpp#L104-L147)
- **本周验收**　先按匹配版本样例跑通固定长度，再独立实现逐元素加法。换成不能整除块长的输入，列出每个核的有效范围。输出与参照一致，并说明尾部如何避免越界。

<a id="w20"></a>

### W20　向量归约与稳定 Softmax　·　独立实现一个行归约算子

- **学习重点**　先写行最大值，再实现减最大值、指数求和和归一化。理解累加精度、尾块掩码、对齐与临时缓冲区。用 RMSNorm 对照另一种归约方式。
- **推荐阅读**　[Triton · Fused Softmax 的访存与掩码](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)　·　[vLLM-Ascend · RMSNorm 内核的行宽和尾行](https://github.com/vllm-project/vllm-ascend/blob/fb6073fd9cd71e33ef8ac2581d4d7037139c9647/csrc/attention/rms_norm_dynamic_quant/op_kernel/rms_norm_dynamic_quant_normal_kernel.h#L58-L110)
- **本周验收**　输入宽度选 127、128、129 和 1025，覆盖全负、末列最大与极大值。用高精度结果核对每行概率，报告最大误差和行和偏差。能解释求最大值时尾部补零的风险。

<a id="w21"></a>

### W21　FlashAttention 与分片归约　·　理解不保存整张分数矩阵也能算准的原因

- **学习重点**　精读 FlashAttention 第一篇论文的算法 1。跟踪每块的最大值、指数和、加权输出，推导更新最大值时如何重新缩放。比较沿查询分块和沿历史 KV 分片（Split-KV）的差异。
- **推荐阅读**　[FlashAttention 论文 · 第 3 节与算法 1](https://arxiv.org/abs/2205.14135)　·　[Triton · 看注意力内层循环](https://github.com/triton-lang/triton/blob/7b35e54aea340b84b74a02c2cbf010e385bea89e/python/tutorials/06-fused-attention.py#L48-L117)
- **本周验收**　独立写出 CPU 分块注意力参考实现。改变分块大小、分片顺序和尾块长度，验证结果与全量注意力在容差内一致。用两块最大值不同的例子解释局部输出不能直接平均。

<a id="w22"></a>

### W22　算子调优与性能归因　·　完成一次可复查的实机优化

- **学习重点**　回到 W20 的同一个算子。先查精度，再用 msOpProf 看搬运、向量计算、流水等待与片上缓冲占用。用 msProf 区分单个算子、模型整步和端到端延迟。
- **推荐阅读**　[昇腾 msOpProf · 单算子分析入门](https://github.com/Ascend/msopprof/blob/be0986595ff9b43a83de6111301ece0cfe42d56e/docs/zh/quick_start/msopprof_quick_start.md)　·　[昇腾 msProf · 应用性能采集与时间线](https://github.com/Ascend/msprof/blob/master/docs/zh/quick_start/msprof_quick_start.md)
- **本周验收**　在相同设备、输入和精度下，只改变 tile 大小或缓冲数。预热并同步，交替重复测量，保留原始点、中位数和误差。解释一个无收益形状。若没有上卡记录，设备性能一项留待补测。

[返回六个月总览](#roadmap)

## 第 6 个月　项目梳理与面试准备

**月目标**　用两个可核查的技术案例和两次陌生题模拟，判断自己更适合推理引擎研发还是推理性能优化，并明确还缺哪项证据。

从本月开始回看工作资料。个人笔记保留获准公开或已脱敏的信息，区分个人实现、团队成果、学习实验和设计设想。

<a id="w23"></a>

### W23　岗位选择与个人案例　·　筛出两个能经得起追问的技术案例

- **学习重点**　查看 3–5 个实际在招的匹配岗位，整理共性要求。按月报核对时间线，按转正、述职和组会材料查清决策与分工，再用评审、测试和结果核实。
- **优先材料**　优先读当时的实现、评审意见和测试记录。只有个人实验的部分就按个人实验介绍。
- **本周验收**　完成一页简历和两个互补案例。一个讲引擎或系统设计，一个讲性能或排障。各自能在 1 分钟讲出问题和结果，5 分钟画清实现，说明自己的决策、对照条件和局限。

<a id="w24"></a>

### W24　编码与基础模拟　·　检验能否在时间限制下独立交付

- **学习重点**　按目标岗位复习 C++ 所有权、容器、复杂度、线程同步、虚拟内存、TCP 和超时取消。用陌生的区间或队列问题检验编码，用一次阻塞或内存增长问题检验排障。
- **推荐阅读**　[力扣 56 · 合并区间](https://leetcode.cn/problems/merge-intervals/)　·　[力扣 622 · 循环队列](https://leetcode.cn/problems/design-circular-queue/)
- **本周验收**　进行模拟 A。45 分钟完成一道陌生题，运行边界测试并说明复杂度。再用 45 分钟设计长文问答服务。保留需要提示的第一个环节，作为下周补测目标。

<a id="w25"></a>

### W25　系统设计与跨层排障　·　把长上下文服务的关键取舍算清楚

- **学习重点**　补测模拟 A 的最弱项。给定输入输出长度、到达率、设备内存和延迟目标，估算 KV 容量与服务上限。分析长短混合、慢副本、断连和过载，再判断是否拆分预填与解码。
- **推荐阅读**　[Google SRE · 过载保护](https://sre.google/sre-book/handling-overload/)　·　[DistServe · 看拆分收益与传输代价](https://arxiv.org/abs/2401.09670)
- **本周验收**　完成一页系统设计。针对首 token 变慢提出两种可能原因，用一项观测排除其中一种。把设备间带宽减半后，重新算传输下界并修改部署或回退建议。

<a id="w26"></a>

### W26　综合模拟与试投判断　·　验证所学能否迁移到新场景

- **学习重点**　进行模拟 B。把业务换成高取消率的实时代码补全，编码题改为支持截止时间和取消的请求队列。追问缓存何时可安全回收、如何保护交互延迟、如何验证算子提速。
- **优先材料**　用两轮模拟记录和目标岗位要求核对。专项算子岗位还要核对自写内核、实机精度和调优记录。
- **本周验收**　限时独立完成编码和设计，接受两个案例的连续追问。回看编码、引擎、算子、服务、排障和表达六项证据。按实际能力筛选可试投岗位，列出最影响投递的一项待补能力。

[返回六个月总览](#roadmap)
