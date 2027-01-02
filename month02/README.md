# 第二个月　从张量到可增量生成的两层 Llama

**从 [W05 第一课](w05/lesson.ipynb) 开始。** 每周一份 Jupyter 课件，原理、手算、运行实验、故障复现和源码精读放在一起。可以直接在 GitHub 看已保存的图表和结果，动手时在 VS Code 打开整个仓库。

本月只需 Python 和 CPU。使用固定的随机权重，无需模型账号、真实业务数据、GPU 或昇腾设备。目标是验证一次推理的计算和状态变化。模型没经过训练，生成的 ID 不代表文本质量，课上的容量与读写估算也不代表硬件实测速度。

## 四周路线

| 周次与课件 | 独立完成的能力 | 验收框架 | 参考答案 |
| --- | --- | --- | --- |
| [W05　张量与基础算子](w05/lesson.ipynb) | 从步幅判断复制，写 Linear、RMSNorm、稳定 Softmax、SwiGLU | [4 个函数](w05/exercise.py) · [7 组检查](w05/checks.py) | [实现](w05/answer.py) · [解析](solutions.md#w05) |
| [W06　因果注意力与 GQA](w06/lesson.ipynb) | 追踪拆头后的通道，证明早期位置看不到未来，区分键和查询的填充 | [4 个函数](w06/exercise.py) · [6 组检查](w06/checks.py) | [实现](w06/answer.py) · [解析](solutions.md#w06) |
| [W07　RoPE 与 KV Cache](w07/lesson.ipynb) | 让历史 5 加新增 3 的结果与全量对齐，算清缓存与追加开销 | [3 个函数](w07/exercise.py) · [6 组检查](w07/checks.py) | [实现](w07/answer.py) · [解析](solutions.md#w07) |
| [W08　两层解码器与生成](w08/lesson.ipynb) | 独立串起残差、各层缓存、预填、单步解码、EOS，定位第一个数值错误 | [3 个函数](w08/exercise.py) · [7 组检查](w08/checks.py) | [实现](w08/answer.py) · [解析](solutions.md#w08) |

**每周 8–12 小时。** 用 2–3 小时读讲义并手推一组小输入，2–3 小时运行实验并改一个条件，3–4 小时合上示例写练习，1–2 小时换 seed 复验和精读源码。时间紧先做主实验和独立验收。下周可独立启动，无需在同一个内核中保留上周的变量。

## 开始运行

下面命令都在**仓库根目录**执行，也就是能直接看见 `month02` 文件夹的地方。已准备好环境可以跳到第 2 步。

**1　首次安装**　推荐 64 位 Python 3.11。以 Windows PowerShell 为例，先确认 `python --version` 为 3.11。使用独立环境，无需修改 PowerShell 执行策略。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r month02/requirements.txt
```

如果希望同时运行 W08 的 Transformers 对照，选用 [requirements-hf.txt](requirements-hf.txt)，它已经包含[基础依赖](requirements.txt)。已经装过基础依赖也可直接补装。

```powershell
.\.venv\Scripts\python.exe -m pip install -r month02/requirements-hf.txt
```

Linux 或 macOS 用 `python3.11 -m venv .venv`，后续把解释器路径换成 `.venv/bin/python`。Linux 只用 CPU 时，可在安装其余依赖前运行 `.venv/bin/python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu`，以免安装 CUDA 运行库。

**2　打开课件**　在 VS Code 安装 Microsoft 的 Python 和 Jupyter 扩展。打开 [W05](w05/lesson.ipynb)，右上角“选择内核”选择仓库的 `.venv`，点“全部运行”。第一格应显示 PyTorch 版本。完成安装后若内核已在运行，先重启内核。需要手动指定解释器时选 `.venv\Scripts\python.exe`。

**3　开始独立练习**　讲义示例用配套实现，随时可以运行。另开 [W05 练习](w05/exercise.py)，按函数说明替换 `TODO` 与 `raise NotImplementedError(...)`，保存后在课件末尾设置 `CHECK_MY_WORK = True`，只重跑那一格。也可以直接在终端验收。

```powershell
.\.venv\Scripts\python.exe -m month02.grade w05
```

第一次运行空白练习应显示 `TODO`，未全部通过时退出码为 1。`FAIL` 会显示失败用例、偏差坐标或异常信息，追加 `--detail` 查看调用栈。切换周次时把 `w05` 换成 `w06`、`w07`、`w08`。请保留原函数签名和注入参数。每周只需要写自己的 `exercise.py`。

## 如何判断真正通过

| 想检查什么 | 在上述解释器后使用的参数 |
| --- | --- |
| 本周实现，其他周使用配套组件 | `-m month02.grade w06` |
| 仅验证课件提供的答案 | `-m month02.grade all --reference` |
| 四个练习文件分别验收，隔离跨周错误 | `-m month02.grade all` |
| 四周全部用自己的组件串起来，再换一批随机输入 | `-m month02.grade all --chain --seed 31415` |
| 与 Transformers 比较，需可选依赖 | `-m month02.hf_check`，自己的完整实现再加 `--chain` |
| 从全新内核重跑讲义，默认不改文件 | `-m month02.verify`，末尾可加 `w07` 等指定周次 |

**月末完成标准**　用自己的四周组件联调通过 26 组检查。再独立做出一次 5+3 切分与逐 token 对照，报出首个偏差的位置或误差上界，能从调用记录解释 5 个提示位置生成 3 枚新 token 时为什么只处理 7 个输入位置。只运行讲义或通过 `--reference` 不能证明独立练习已完成。

## 如何查实现

- [core.py](core.py) 定义模型配置、21 个权重张量和四周组件的连接方式。默认模型有 22,880 个参数，四个查询头共享两个 KV 头。
- [oracle.py](oracle.py) 用复数旋转、PyTorch SDPA 和全前缀重算建立独立基准。先找最早偏离的层和位置，再看 [答案解析](solutions.md)。
- [hf_check.py](hf_check.py) 在本地构造一个相同配置的 Transformers Llama，严格加载同一份权重。固定四种切分、每批两条序列，每条对照路径共核对 70 个位置、4,690 个词表分数，增量路径另逐层核对 K/V。

**常见问题**　导入 `torch` 失败时，在临时单元运行 `%pip show torch` 核对安装位置和当前内核。导入 `month02` 失败时，确认打开了完整仓库，内核工作目录位于仓库内。访问外部项目源码和论文需要联网，实验和验收在依赖就绪后可以离线运行。

[返回六个月路线](../README.md#roadmap)　·　[下一阶段　Nano-vLLM 推理引擎](../README.md#w09)
