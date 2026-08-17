# UniPi (Universal Policy via Text-Guided Video Generation)

> Sources: Du, Yang et al. (MIT, Google DeepMind, UC Berkeley, Georgia Tech, U. Alberta), NeurIPS 2023
> Raw: [Learning Universal Policies via Text-Guided Video Generation](../../raw/robotics-vla/2023-11-20-learning-universal-policies-via-text-guided-video-generation.md)
> Updated: 2026-08-12

*English below; 中文版见文末 ([跳转](#中文版本)).*

## Overview

**UniPi** (2023) reframes sequential decision making as a **text-conditioned video generation** problem. Given a goal described in text and a current image, a video diffusion model synthesizes a sequence of future frames depicting the plan; a small **inverse dynamics model** then extracts the executable actions from those frames. This "policy-as-video" formulation uses **images as a universal observation/action interface** and **text as a universal task interface**, letting one model learn and generalize across environments with otherwise incompatible state/action spaces — and letting it absorb knowledge from internet-scale text-video data.

This is a fundamentally **different paradigm from action-token VLAs** like [RT-2](rt-2.md) and [OpenVLA](openvla.md): instead of fine-tuning a VLM to emit robot actions directly as text tokens, UniPi *generates a video of the task being done* and decodes actions afterward.

## Motivation

Training generalist agents faces two obstacles in the standard **MDP** framing:
1. **Environment diversity** — different environments have distinct state/action spaces (MuJoCo joint control vs. Atari discrete pixels), so there is no universal state interface and knowledge can't transfer.
2. **Reward specification** — designing and transferring reward functions across environments is hard and ad hoc.
3. **Agent-dependent dynamics** — the transition model T(s'|s,a) depends on the specific agent/action space.

Tokenizing everything into a universal sequence (e.g., Gato) doesn't obviously preserve the rich knowledge in pretrained vision/language models. UniPi sidesteps all three issues by replacing the MDP with a new abstraction built around video.

## The UPDP Abstraction

UniPi introduces the **Unified Predictive Decision Process (UPDP)**, an alternative to the MDP:

> A UPDP is a tuple **G = ⟨X, C, H, ρ⟩**, where X is the space of image observations, C is the space of textual task descriptions, H is a finite horizon, and **ρ(·|x₀, c) : X × C → Δ(X^H)** is a conditional video generator producing H-step image trajectories from a first frame x₀ and task description c.

A separate **trajectory-task conditioned policy** π(·|{xₕ}, c) maps a generated image trajectory + task into an action sequence. Key properties vs. the MDP:

- **Images as universal interface** → shared across environments, human-interpretable, reusable.
- **Text as task specifier** → no reward function needed.
- **Planning (ρ) isolated from action selection (π)** → the planner is environment- and agent-agnostic; only the small inverse-dynamics policy is environment-specific.
- **Non-Markovian, image-based** → bypasses reward design, state extraction, and explicit search.

Trade-off: a UPDP **requires video + text training data** (an MDP does not), but this is exactly what enables leveraging massive web-scale text-video corpora.

## Method

### Video diffusion as the planner

ρ(τ|x₀, c) is a **video diffusion model** (built on Imagen Video / Video Diffusion Models) using **classifier-free guidance** with strength ω over the text + first-frame conditioning. Three design choices make a *general* text-to-video model usable as a *planner*:

| Technique | Purpose |
|-----------|---------|
| **First-frame conditioning (trained, not test-time fixed)** | Plan must start exactly at the observed image. Fixing the first frame only at sampling time made later frames drift; explicitly training on first-frame context fixed this. |
| **Trajectory consistency via tiling** | The observed image is **tiled across time** and concatenated channel-wise to every noisy frame during denoising, keeping the environment state consistent (vs. unconstrained text-to-video where scenes drift). Re-purposes a temporal super-resolution architecture. |
| **Hierarchical planning** | Generate a coarse, temporally-sparse video first, then **super-resolve across time** into a detailed plan — avoids the exponential blow-up of long-horizon action search. |

Plans are also **steerable**: a prior h(τ) (e.g., a learned image classifier, or a Dirac delta on a target image) can be composed during sampling to bias the plan at test time. Language is encoded with **T5** (T5-XXL, 4.6B).

### Inverse dynamics → actions

A **small inverse-dynamics model** (a few conv layers → mean-pool → MLP) regresses actions from consecutive generated frames. It is trained **independently** of the planner, on a separate, smaller, possibly suboptimal dataset (e.g., only 20k action-annotated videos). Execution uses **open-loop control** in all experiments (closed-loop / MPC is possible).

## Results

UniPi dramatically outperforms transformer-BC, Trajectory-Transformer, and state-based diffusion (Diffuser) baselines that all share the same T5 language conditioning.

- **Combinatorial generalization** (PDSketch block tasks, continuous joint space): ~**59% seen / 60% novel Place** and **53% seen / 46% novel Relation**, vs. <20% for all baselines. Notably, performance on *novel* language combinations is on par with *seen* — strong combinatorial generalization.
- **Multi-task transfer** (CLIPort suite, train 10 → test 3 tasks): **51.6 / 75.5 / 45.7%** across the three test tasks, vs. ≤22% for baselines.
- **Real-world transfer** (Bridge dataset + internet-scale pretraining): pretraining on non-robot internet video improves FID (17.8→14.5), FVD (288→265), and a surrogate **task-success classifier** (72.6%→77.1%), and enables generalization to novel commands/scenes and robustness to background changes — which the from-scratch model fails at.

**Ablation**: first-frame conditioning is the single biggest factor (13%→52% Place); adding consistency-tiling and temporal hierarchy each add further gains (→59% Place, →53% Relation).

## Limitations

- **Slow generation** — up to a minute per photorealistic video plan (distillation gave a ~16x speed-up in initial experiments).
- **Assumes fully-observed environments** — under partial observability, video diffusion may **hallucinate** unfaithful objects/motions. Integrating semantic world knowledge / LLMs is proposed future work.

## Significance

UniPi is an early, influential demonstration that **generative video models can serve as generalist policies/planners**, decoupling task-agnostic planning (a reusable internet-pretrained video model) from a tiny environment-specific action decoder. It established the **UPDP** framing and the video-as-policy line of work that contrasts sharply with the action-as-text-token VLA lineage (RT-2, OpenVLA) — trading those models' direct, fast action output for an interpretable, internet-pretrainable, environment-agnostic plan in pixel space.

## See Also

- [DreamZero / World Action Models](dreamzero-world-action-models.md) — the modern successor to UniPi's "video-as-policy" idea. DreamZero adopts the *same* video-prediction + inverse-dynamics decomposition, but collapses UniPi's two open-loop models into a single end-to-end autoregressive WAM that runs closed-loop in real time (7Hz) and adds physical-dynamics priors for zero-shot motion generalization.
- [RT-2](rt-2.md) — the action-token VLA paradigm: fine-tunes a VLM to emit robot actions directly as text tokens. UniPi takes the opposite approach (generate a video plan, then decode actions), so the two represent the two major branches of foundation-model robot policies.
- [OpenVLA](openvla.md) — open-source action-token VLA; like RT-2, predicts actions directly rather than via a generated video plan. Both rely on internet-pretrained foundation models for generalization, the theme UniPi shares.
- [The Transformer Architecture](../deep-learning/transformer-architecture.md) — the T5 text encoder and the U-Net attention layers in UniPi's video diffusion model build on the Transformer.
- [The Bitter Lesson](../deep-learning/the-bitter-lesson.md) — UniPi's reliance on internet-scale video pretraining + a general generative model over hand-engineered, reward-specified, environment-specific policies is a direct instance of scaling general methods over domain knowledge.
- [World Models — Understanding the World or Predicting the Future (Tsinghua Survey)](../world-models/world-models.md) — the field-wide survey that places UniPi in the "future prediction" branch: video world models guiding robot action via imagined futures.

---

# 中文版本

# UniPi（基于文本引导视频生成的通用策略）

> 来源：Du、Yang 等人（MIT、Google DeepMind、UC Berkeley、佐治亚理工、阿尔伯塔大学），NeurIPS 2023
> 原始资料：[Learning Universal Policies via Text-Guided Video Generation](../../raw/robotics-vla/2023-11-20-learning-universal-policies-via-text-guided-video-generation.md)

## 概述

**UniPi**（2023）将序列决策问题重新表述为**文本条件视频生成**问题。给定一段文本描述的目标和一张当前图像，视频扩散模型会合成一系列描绘其计划的未来帧；随后一个小型的**逆动力学模型（inverse dynamics model）**从这些帧中提取出可执行的动作。这种"策略即视频（policy-as-video）"的表述将**图像作为通用的观测/动作接口**、将**文本作为通用的任务接口**，使得单个模型能够在状态/动作空间本来互不兼容的多种环境中学习并泛化，同时还能从互联网规模的文本-视频数据中吸收知识。

这与 [RT-2](rt-2.md) 和 [OpenVLA](openvla.md) 这类**动作 token 型 VLA** 是根本不同的范式：UniPi 不是把 VLM 微调为直接以文本 token 形式输出机器人动作，而是**生成一段"任务被完成"的视频**，再从中解码出动作。

## 动机

在标准的 **MDP** 框架下训练通用智能体面临几个障碍：
1. **环境多样性** —— 不同环境拥有不同的状态/动作空间（MuJoCo 的关节控制 vs. Atari 的离散像素），因此不存在统一的状态接口，知识无法迁移。
2. **奖励设计** —— 在不同环境之间设计并迁移奖励函数既困难又缺乏通用性。
3. **依赖智能体的动力学** —— 转移模型 T(s'|s,a) 取决于具体的智能体/动作空间。

将一切 token 化为统一序列（如 Gato）并不能明显保留预训练视觉/语言模型中蕴含的丰富知识。UniPi 通过用一个围绕视频构建的新抽象替换 MDP，绕开了上述三个问题。

## UPDP 抽象

UniPi 提出了 **统一预测决策过程（Unified Predictive Decision Process, UPDP）**，作为 MDP 的替代：

> 一个 UPDP 是一个元组 **G = ⟨X, C, H, ρ⟩**，其中 X 是图像观测空间，C 是文本任务描述空间，H 是有限时域，**ρ(·|x₀, c) : X × C → Δ(X^H)** 是一个条件视频生成器，它根据首帧 x₀ 和任务描述 c 生成 H 步的图像轨迹。

另有一个独立的**轨迹-任务条件策略** π(·|{xₕ}, c)，将生成的图像轨迹 + 任务映射为动作序列。相对于 MDP 的关键特性：

- **图像作为通用接口** → 跨环境共享、人类可解释、可复用。
- **文本作为任务说明** → 无需奖励函数。
- **规划（ρ）与动作选择（π）解耦** → 规划器与环境、智能体无关；只有那个小型逆动力学策略是环境相关的。
- **非马尔可夫、基于图像** → 绕过了奖励设计、状态提取和显式搜索。

权衡：UPDP **需要视频 + 文本训练数据**（MDP 则不需要），但这恰恰使其能够利用海量的网络规模文本-视频语料。

## 方法

### 作为规划器的视频扩散

ρ(τ|x₀, c) 是一个**视频扩散模型**（基于 Imagen Video / Video Diffusion Models），对文本 + 首帧的条件采用强度为 ω 的**无分类器引导（classifier-free guidance）**。三个设计选择使得一个*通用*的文本到视频模型可以被用作*规划器*：

| 技术 | 作用 |
|------|------|
| **首帧条件（训练时引入，而非测试时固定）** | 计划必须精确地从观测到的图像开始。仅在采样时固定首帧会导致后续帧漂移；在训练中显式地以首帧为上下文解决了这一问题。 |
| **通过平铺（tiling）保持轨迹一致性** | 在去噪每一帧时，将观测图像**沿时间轴平铺**并按通道拼接到每个含噪帧上，从而保持环境状态一致（不同于场景会漂移的无约束文本到视频）。复用了时间超分辨率架构。 |
| **分层规划** | 先生成一段粗粒度、时间上稀疏的视频，再**沿时间做超分辨率**细化为详细计划 —— 避免了长时域动作搜索的指数级爆炸。 |

计划还是**可引导的（steerable）**：可在采样时组合一个先验 h(τ)（如一个学习到的图像分类器，或在某个目标图像上的 Dirac delta）来在测试时偏置计划。语言用 **T5**（T5-XXL，4.6B）编码。

### 逆动力学 → 动作

一个**小型逆动力学模型**（几层卷积 → 均值池化 → MLP）从相邻的生成帧回归出动作。它的训练与规划器**相互独立**，使用一个独立的、更小的、甚至可能次优的数据集（例如仅 2 万条有动作标注的视频）。所有实验均采用**开环控制（open-loop control）**（闭环 / MPC 也可行）。

## 实验结果

UniPi 大幅超越了 transformer-BC、轨迹 Transformer（Trajectory Transformer）以及基于状态的扩散模型（Diffuser）等基线 —— 这些基线都使用了相同的 T5 语言条件。

- **组合泛化**（PDSketch 积木任务，连续关节空间）：约 **59%（已见）/ 60%（新颖）Place** 与 **53%（已见）/ 46%（新颖）Relation**，所有基线均 <20%。值得注意的是，在*新颖*语言组合上的表现与*已见*组合相当 —— 体现出很强的组合泛化能力。
- **多任务迁移**（CLIPort 任务集，训练 10 个任务 → 测试 3 个任务）：三个测试任务上分别达到 **51.6 / 75.5 / 45.7%**，而基线 ≤22%。
- **真实世界迁移**（Bridge 数据集 + 互联网规模预训练）：在非机器人互联网视频上预训练改善了 FID（17.8→14.5）、FVD（288→265）以及一个替代性的**任务成功分类器**（72.6%→77.1%），并实现了对新颖指令/场景的泛化以及对背景变化的鲁棒性 —— 而从零训练的模型在这些方面失败。

**消融实验**：首帧条件是最关键的单一因素（Place 13%→52%）；加入一致性平铺与时间分层各自带来进一步提升（→59% Place，→53% Relation）。

## 局限性

- **生成速度慢** —— 生成一段照片级真实的视频计划最多需要约一分钟（蒸馏在初步实验中带来约 16 倍加速）。
- **假设环境完全可观测** —— 在部分可观测情况下，视频扩散可能**幻觉（hallucinate）**出与物理世界不符的物体/运动。整合语义世界知识 / LLM 是其提出的未来工作。

## 意义

UniPi 是一个早期且有影响力的范例，证明了**生成式视频模型可以充当通用策略/规划器**，将与任务无关的规划（一个可复用、经互联网预训练的视频模型）与一个极小的、环境相关的动作解码器解耦。它确立了 **UPDP** 框架以及"视频即策略"这条研究路线，与"动作即文本 token"的 VLA 谱系（RT-2、OpenVLA）形成鲜明对比 —— 用一个可解释、可互联网预训练、与环境无关的像素空间计划，换取了后者那种直接、快速的动作输出。

## 参见

- [DreamZero / World Action Models](dreamzero-world-action-models.md) —— UniPi"视频即策略"思想的现代继任者。DreamZero 采用*相同的*"视频预测 + 逆动力学"分解，但把 UniPi 的两个开环模型合并为单个端到端自回归 WAM，实时闭环运行（7Hz），并加入物理动力学先验以实现零样本运动泛化。
- [RT-2](rt-2.md) —— 动作 token 型 VLA 范式：将 VLM 微调为直接以文本 token 形式输出机器人动作。UniPi 采取相反的思路（先生成视频计划，再解码动作），二者代表了基础模型机器人策略的两大分支。
- [OpenVLA](openvla.md) —— 开源的动作 token 型 VLA；与 RT-2 一样直接预测动作，而非通过生成的视频计划。二者都依赖互联网预训练的基础模型来实现泛化，这一点与 UniPi 相同。
- [The Transformer Architecture](../deep-learning/transformer-architecture.md) —— UniPi 视频扩散模型中的 T5 文本编码器与 U-Net 注意力层都建立在 Transformer 之上。
- [The Bitter Lesson](../deep-learning/the-bitter-lesson.md) —— UniPi 依赖互联网规模视频预训练 + 通用生成模型，而非手工设计、指定奖励、环境相关的策略，这正是"通用方法随算力扩展终将胜过领域知识"的直接体现。
- [世界模型——理解世界还是预测未来（清华综述）](../world-models/world-models.md) —— 全领域综述，将 UniPi 归入"未来预测"分支：以想象未来引导机器人动作的视频世界模型。
