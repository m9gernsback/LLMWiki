# Code World Model (CWM)

> Sources: FAIR CodeGen Team (Meta), 2025-09-29
> Raw: [CWM: An Open-Weights LLM for Research on Code Generation with World Models](../../raw/deep-learning/2025-09-29-cwm-code-world-models.md)
> Updated: 2026-08-12

## Overview

CWM (Code World Model) is a 32-billion-parameter dense decoder-only LLM released by Meta FAIR in September 2025, designed to advance research on **code generation grounded in executable semantics**. Its central thesis is that to write correct code, an LLM must understand not just what code *looks like* (syntax) but what it *does* when executed (semantics). To this end, CWM is mid-trained on large-scale **observation-action trajectories** — Python memory traces (line-by-line local-variable state) and agentic Docker interactions (shell/code-edit ↔ environment-response) — so the model learns a learned transition function over program/environment states. The release includes final weights plus intermediate checkpoints (pre-mid-training, SFT, RL) under a noncommercial research license.

Independent of its world-modeling capabilities, CWM is a strong coding/reasoning model: 65.8% pass@1 on SWE-bench Verified (with test-time scaling), 68.6% on LiveCodeBench-v5, 96.6% on Math-500, 76.0% on AIME 2024, and 94.3% on CruxEval-Output. Quantized, it runs on a single 80 GB H100.

## Motivation: From Syntax to Semantics

Standard pre-training treats code as text — predicting tokens left-to-right, top-to-bottom. The authors argue this is insufficient: a model that masters coding should be able to predict how executing a line changes local variable state, and how a patch to a codebase affects program output. These **code world modeling** capabilities — essentially a learned simulator of program dynamics — are usually absent before post-training. CWM injects them during mid-training so they shape the model's internal representations ahead of RL.

> "To master coding, one must understand not just what code looks like but what it does when executed." — FAIR CodeGen Team, 2025

## Architecture and Training Pipeline

CWM is a **dense decoder-only Transformer** (chosen over sparse alternatives for open-source usability), trained over four stages:

| Stage | Tokens | Context |
|-------|--------|---------|
| General pre-training | 8 T | 8 k |
| Code World Modeling mid-training | 5 T | 131 k |
| SFT (instruction + reasoning) | 100 B | 32 k |
| Joint RL (agentic + reasoning) | 172 B | 131 k |

**Architecture details:**
- 32 B parameters, Grouped-Query Attention (48 query heads, 8 KV heads).
- **Alternating local/global sliding-window attention** in a 3:1 ratio — local SWA at 8,192 tokens, global SWA at 131,072 tokens. This trades a small accuracy loss vs. full attention for large efficiency gains on long context.
- SwiGLU activation, RMSNorm with pre-norm, Rotary Positional Embeddings (RoPE) with θ = 1 M and scale factor 16 from mid-training onward.
- 128 k vocabulary; up to 131 k token context.

**Scaling laws.** Hyper-parameters were fit from compute-optimal scaling-law experiments. The fitted equations diverge from prior work (Bi et al., 2024):
- LR(C) = 19.29 · C⁻⁰·¹⁷⁷
- BS(C) = 30.17 · C⁰·²³¹

## Code World Modeling Data

Two large-scale mid-training datasets teach CWM program/environment dynamics:

### 1. Python Execution Traces (Memory Tracing)
For each executable function or repo CI test, CWM is trained on a trajectory of (observation, action) pairs where:
- **Action** = a Python statement (the source line being executed).
- **Observation** = the state of local variables after that line runs.

By conditioning on the code as context and predicting the state trajectory, CWM directly learns Python's operational semantics. This is the "world model": a transition function `s_{t+1} = f(s_t, a_t)` over the program state.

### 2. ForagerAgent (Agentic SWE Trajectories)
A synthetic data pipeline that "forages" for agentic software-engineering scenarios (implementing missing features, fixing bugs from error messages). Actions are shell-like commands or code edits; observations are environment responses. Unlike prior models that include such data only in small-scale post-training, ForagerAgent data is injected at mid-training scale (5 T tokens) so it shapes representations before post-training.

### Enabling Infrastructure: Executable Repository Images
A prerequisite is running arbitrary GitHub repos at scale and in isolation. Two parallel pipelines build 35 k+ Docker "executable repository images":
- **RepoAgent** — an LLM-backed agent that sets up dev environments, finds tests, and verifies they pass.
- **Activ (Act in virtual)** — repurposes GitHub Actions CI workflows for third-party execution, injecting a pytest fixture to capture the build state, then commits the resulting image.

All repositories overlapping SWE-bench Verified were filtered out.

## Post-Training: SFT and Joint RL

**SFT** (100 B tokens, 50 k steps, LR 1e-5 constant): improves reasoning and instruction-following. Deliberately omits RLHF — CWM is not a general chatbot.

**Joint multi-task RL** (172 B tokens, 131 k context): simultaneously trains on
- agentic software engineering (SWE-bench-style Docker environments),
- competitive programming (coding contests),
- math reasoning.

Key RL design choices:
- **CWM-RL asynchronous architecture**: workers update model weights at any time — between trajectories, between steps, even during token generation — eliminating synchronization overhead. Trajectories may use mixed weights; frequent updates keep generations roughly on-policy.
- **Verifiable rewards** (tests pass/fail, unit-test reproduction) — sparse but checkable.
- RL training teaches emergent agent behaviors: test-running frequency rises from 57% → 74% of trajectories, and gold-patch file recall rises from 58% → 66% over 4 k RL steps.

## Trace Prediction: Executable World Model at Inference

CWM exposes its learned Python world model via dedicated tokens. Given source code with a `# << START_OF_TRACE` marker, CWM emits a structured execution trace:

```
<|frame_sep|><|call_sep|>{locals}<|action_sep|>source line
<|frame_sep|><|line_sep|>{locals}<|action_sep|>source line
<|frame_sep|><|return_sep|><|action_sep|>source<|arg_sep|>value
```

This enables step-by-step **simulation of Python execution** — predicting local-variable state, return values, exceptions, and even program termination — which the authors propose as a substrate for grounded chain-of-thought: reasoning that is anchored to the actual dynamics of the code rather than free-form language.

## Key Results

**SWE-bench Verified (agentic SWE):**
- 53.9% pass@1 (base, no test-time scaling, averaged over 4 runs).
- **65.8% pass@1 with test-time scaling** — generates k candidate patches + 40 novel unit tests in parallel, filters and majority-votes. Best-in-class among open-weight models at similar size; competitive with much larger proprietary models.

**Coding & math:**
| Benchmark | CWM |
|-----------|-----|
| LiveCodeBench-v5 | 68.6% |
| Math-500 | 96.6% |
| AIME 2024 | 76.0% |
| CruxEval-Output | 94.3% |

**Mid-training ablation (8 B, 6 T pre-train + 1 T mid-train):** Adding ForagerAgent data alone improves agentic SWE-bench trajectory NLLs and raises pass@1 from 18.6% → 22.1%. Adding Python tracing dramatically improves CruxEval-Input/Output (44 → 74.5%). Each data source contributes distinct, non-overlapping gains.

## Significance

CWM is the first major open-weights release to systematically argue that **program-execution world models** — a learned transition function over code/agent-environment states — belong in *mid-training*, not just post-training. It provides:

1. A concrete recipe (Python tracing + ForagerAgent + Activ) for injecting executable semantics into LLM representations.
2. A strong open testbed (32 B, intermediate checkpoints released) for research on grounded planning, verification, and RL with verifiable rewards.
3. Early evidence that world-model data yields downstream gains on agentic SWE and code-output prediction.

It is a concrete vindication of [The Bitter Lesson](the-bitter-lesson.md): rather than hand-crafting static analyzers or symbolic interpreters, CWM *learns* program semantics from large-scale execution traces — a general, compute-driven approach to a problem traditionally approached with domain-specific tooling.

## Terminology Note: "World Model" Disambiguation

CWM's "world model" is a learned transition function over **program/agent-environment state** (Python locals, shell responses) — not a video/pixel world model. This is a different sense than in [DreamZero / World Action Models](../robotics-vla/dreamzero-world-action-models.md) and [V-JEPA 2](../robotics-vla/v-jepa-2.md), where the "world" is the visual dynamics of physical scenes. Both senses share the abstract structure `s_{t+1} = f(s_t, a_t)`, but operate over very different state and action spaces.

## See Also

- [The Transformer Architecture](transformer-architecture.md) — CWM is a dense decoder-only Transformer; this article covers the foundational architecture CWM builds on.
- [The Bitter Lesson](the-bitter-lesson.md) — CWM's premise (learn program semantics from large-scale execution traces rather than hand-coding symbolic analyzers) is a domain-specific instance of Sutton's thesis.
- [DreamZero / World Action Models](../robotics-vla/dreamzero-world-action-models.md) — a different notion of "world model" (video-diffusion action model for robotics); useful contrast for disambiguation.
- [V-JEPA 2](../robotics-vla/v-jepa-2.md) — another learned world model in latent video space for robot manipulation; shares the abstract transition-function structure but over visual states.
- [World Models — Understanding the World or Predicting the Future (Tsinghua Survey)](../world-models/world-models.md) — the field-wide taxonomy of "world model" senses; CWM fits the survey's "world model in decision-making" framing, instantiated on program state.

---

# Code World Model (CWM)（中文版）

> 来源：FAIR CodeGen Team (Meta), 2025-09-29
> 原文：[CWM: An Open-Weights LLM for Research on Code Generation with World Models](../../raw/deep-learning/2025-09-29-cwm-code-world-models.md)
> 更新于：2026-07-02

## 概述

CWM（Code World Model，代码世界模型）是 Meta FAIR 于 2025 年 9 月发布的 320 亿参数稠密 decoder-only 大语言模型，旨在推动**以可执行语义为基础的代码生成**研究。其核心论点是：要写出正确的代码，LLM 不仅要理解代码"看起来是什么样"（语法），更要理解代码"执行时做了什么"（语义）。为此，CWM 在中期训练（mid-training）阶段大量学习了**观察-动作轨迹**——Python 内存追踪（逐行的局部变量状态）和与 Docker 环境的智能体交互（shell/代码编辑 ↔ 环境响应），从而学得一个关于程序/环境状态的转移函数。发布包含最终权重及中间检查点（中期训练后、SFT 后、RL 后），以非商业研究许可证发布。

即便不计世界建模能力，CWM 本身也是一个强劲的代码/推理模型：SWE-bench Verified pass@1 65.8%（含测试时扩展）、LiveCodeBench-v5 68.6%、Math-500 96.6%、AIME 2024 76.0%、CruxEval-Output 94.3%。量化后可在单块 80 GB H100 上推理。

## 动机：从语法到语义

标准预训练把代码当作普通文本——从左到右、从上到下地预测 token。作者认为这远远不够：一个真正掌握编程的模型应能预测"执行某一行后局部变量如何变化"，以及"对代码库的某处改动会如何影响程序输出"。这些**代码世界建模**能力——本质上是一个关于程序动力学的学习型模拟器——在后训练之前通常是缺失的。CWM 把它放到中期训练中，使其在后训练之前就塑造模型的内部表示。

> "要掌握编程，人不仅要理解代码长什么样，更要理解代码执行时做了什么。" —— FAIR CodeGen Team, 2025

## 架构与训练流程

CWM 是**稠密 decoder-only Transformer**（为开源可用性选稠密而非稀疏），分四个阶段训练：

| 阶段 | Token 数 | 上下文 |
|------|----------|--------|
| 通用预训练 | 8 T | 8 k |
| 代码世界建模中期训练 | 5 T | 131 k |
| SFT（指令+推理） | 100 B | 32 k |
| 联合 RL（智能体+推理） | 172 B | 131 k |

**架构细节：**
- 32 B 参数，Grouped-Query Attention（48 个 query 头，8 个 KV 头）。
- **局部/全局滑动窗口注意力 3:1 交错**——局部 SWA 8,192 token，全局 SWA 131,072 token。相比全注意力损失少许精度，但在长上下文上效率大幅提升。
- SwiGLU 激活、RMSNorm pre-norm、旋转位置编码 RoPE（θ = 1 M，scale factor 16，从中期训练起）。
- 词表 128 k，上下文最长 131 k token。

**Scaling laws。** 超参数由计算最优 scaling-law 实验拟合，所得公式与 Bi et al. (2024) 不同：
- LR(C) = 19.29 · C⁻⁰·¹⁷⁷
- BS(C) = 30.17 · C⁰·²³¹

## 代码世界建模数据

中期训练使用两类大规模数据集来教授程序/环境动力学：

### 1. Python 执行追踪（内存追踪）
对每个可执行函数或仓库 CI 测试，CWM 在 (观察, 动作) 轨迹上训练：
- **动作** = 一条 Python 语句（正在执行的源码行）。
- **观察** = 该行执行后的局部变量状态。

以代码为上下文、预测状态轨迹，CWM 直接学到 Python 的操作语义。这就是所谓的"世界模型"：关于程序状态的转移函数 `s_{t+1} = f(s_t, a_t)`。

### 2. ForagerAgent（智能体 SWE 轨迹）
一个合成数据管线，"觅食"式地生成智能体软件工程场景（补全缺失功能、根据报错修 bug）。动作是 shell 式命令或代码编辑，观察是环境响应。以往模型只在后训练少量使用此类数据，而 ForagerAgent 在中期训练规模（5 T token）注入，使其在后训练之前就塑造表示。

### 基础设施：可执行仓库镜像
大规模、隔离地运行任意 GitHub 仓库是前提。两条并行管线构建了 35 k+ 个 Docker"可执行仓库镜像"：
- **RepoAgent**——LLM 驱动的智能体，配置开发环境、查找测试并验证通过。
- **Activ（Act in virtual）**——把 GitHub Actions CI 工作流改造为第三方可执行，注入 pytest fixture 捕获构建状态后提交镜像。

所有与 SWE-bench Verified 重叠的仓库均被过滤。

## 后训练：SFT 与联合 RL

**SFT**（100 B token，50 k 步，恒定 LR 1e-5）：提升推理与指令跟随能力。刻意省略 RLHF——CWM 不是通用聊天机器人。

**联合多任务 RL**（172 B token，131 k 上下文）：同时训练
- 智能体软件工程（SWE-bench 风格的 Docker 环境），
- 竞赛编程，
- 数学推理。

关键 RL 设计：
- **CWM-RL 异步架构**：worker 可在任意时刻更新权重——轨迹之间、步骤之间，甚至 token 生成过程中——消除同步开销。轨迹可能使用混合权重，但频繁更新使生成近似 on-policy。
- **可验证奖励**（测试通过/失败、单测复现）——稀疏但可检查。
- RL 训练催生智能体行为：跑测试的比例从 57% 升至 74%；gold-patch 文件召回率从 58% 升至 66%（4 k RL 步内）。

## 轨迹预测：推理时可执行的世界模型

CWM 通过专用 token 暴露其学得的 Python 世界模型。给定带 `# << START_OF_TRACE` 标记的源码，CWM 输出结构化执行轨迹：

```
<|frame_sep|><|call_sep|>{locals}<|action_sep|>source line
<|frame_sep|><|line_sep|>{locals}<|action_sep|>source line
<|frame_sep|><|return_sep|><|action_sep|>source<|arg_sep|>value
```

这支持逐步**模拟 Python 执行**——预测局部变量、返回值、异常乃至程序终止——作者据此提出"扎根的思维链"：推理锚定在代码真实动力学上，而非自由语言。

## 主要结果

**SWE-bench Verified（智能体 SWE）：**
- 53.9% pass@1（基础，无测试时扩展，4 次平均）。
- **65.8% pass@1（含测试时扩展）**——并行生成 k 个候选补丁 + 40 个新单测，过滤后多数投票。同等规模开源权重模型中最佳，可与更大的闭源模型竞争。

**代码与数学：**
| 基准 | CWM |
|------|-----|
| LiveCodeBench-v5 | 68.6% |
| Math-500 | 96.6% |
| AIME 2024 | 76.0% |
| CruxEval-Output | 94.3% |

**中期训练消融（8 B，6 T 预训练 + 1 T 中期训练）：** 仅加 ForagerAgent 数据即可改善智能体 SWE 轨迹 NLL，并把 pass@1 从 18.6% 提至 22.1%。加入 Python 追踪则把 CruxEval-Input/Output 从 44 大幅提升至 74.5%。各数据源贡献互补、几乎不重叠。

## 意义

CWM 是首个系统论证**程序执行世界模型**——关于代码/智能体-环境状态的学习型转移函数——应进入*中期训练*而非仅后训练的重要开源发布。它提供：

1. 一条具体配方（Python 追踪 + ForagerAgent + Activ），把可执行语义注入 LLM 表示。
2. 一个强劲的开源试验台（32 B，发布中间检查点），用于扎根规划、验证与可验证奖励 RL 研究。
3. 早期证据：世界建模数据在智能体 SWE 与代码输出预测上带来下游收益。

它是 [The Bitter Lesson](the-bitter-lesson.md) 的一个具体印证：与其手工构造静态分析器或符号解释器，CWM *从大规模执行轨迹中学习*程序语义——这是一种通用的、算力驱动的方法，处理传统上依赖领域专用工具的问题。

## 术语辨析：两种"世界模型"

CWM 的"世界模型"是关于**程序/智能体-环境状态**（Python 局部变量、shell 响应）的学习型转移函数，并非视频/像素世界模型。这与 [DreamZero / World Action Models](../robotics-vla/dreamzero-world-action-models.md) 和 [V-JEPA 2](../robotics-vla/v-jepa-2.md) 中的"世界"——物理场景的视觉动力学——是不同的含义。两者共享抽象结构 `s_{t+1} = f(s_t, a_t)`，但作用于迥异的状态与动作空间。

## 参见

- [The Transformer Architecture](transformer-architecture.md) —— CWM 是稠密 decoder-only Transformer；此文介绍 CWM 所基于的基础架构。
- [The Bitter Lesson](the-bitter-lesson.md) —— CWM 的前提（从大规模执行轨迹学习程序语义，而非手工编码符号分析器）是 Sutton 论点的一个领域化实例。
- [DreamZero / World Action Models](../robotics-vla/dreamzero-world-action-models.md) —— 另一种"世界模型"概念（机器人视频扩散动作模型），便于对比辨析。
- [V-JEPA 2](../robotics-vla/v-jepa-2.md) —— 另一种在潜视频空间中学习的世界模型，用于机器人操作；共享抽象转移函数结构，但作用于视觉状态。
- [世界模型——理解世界还是预测未来（清华综述）](../world-models/world-models.md) —— "世界模型"各含义的全领域分类框架；CWM 对应综述"决策中的世界模型"框架在程序状态上的实例化。
