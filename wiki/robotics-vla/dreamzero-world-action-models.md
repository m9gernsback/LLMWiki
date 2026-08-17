# DreamZero / World Action Models (WAMs)

> Sources: Ye, Ge, Jang et al. (NVIDIA), 2026-02-19 (arXiv:2602.15922)
> Raw: [World Action Models are Zero-shot Policies](../../raw/robotics-vla/2026-02-19-world-action-models-are-zero-shot-policies.md)
> Updated: 2026-08-12

*English below; 中文版见文末 ([跳转](#中文版本)).*

## Overview

**DreamZero** (NVIDIA, 2026) is a 14B robot foundation model built on a pretrained image-to-video diffusion backbone (Wan2.1-I2V-14B). The authors name its architecture class a **World Action Model (WAM)**: a model that **jointly predicts future video frames *and* actions** in an aligned manner, using video as a dense representation of how the world evolves. By initializing from a web-scale video diffusion model and learning the joint distribution of video and action, a WAM inherits **physical-dynamics priors** that action-token VLAs (RT-2, OpenVLA) lack — yielding over **2× improvement** in zero-shot generalization to unseen motions and environments, plus highly data-efficient cross-embodiment transfer.

Conceptually, DreamZero unifies the two branches of foundation-model robot policies: it has the **end-to-end gradient flow of VLAs** while embracing the **video-as-plan supervision of [UniPi](unipi.md)** — but instead of UniPi's two separate models (a video planner + an independently trained inverse-dynamics decoder, run open-loop), DreamZero trains **one model end-to-end** and runs **closed-loop** in real time at 7Hz. Its central thesis: *improving robotic capability reduces to improving video generation.*

## Why WAMs: the gap in VLAs

VLAs like [RT-2](rt-2.md) and [OpenVLA](openvla.md) inherit *linguistic/semantic* priors from VLM pretraining and generalize well across **objects and language** ("move the coke can to Taylor Swift"). But VLMs are pretrained on **static image-text data**, so they encode *what* to do, not *how* to execute it with spatial, geometric, and dynamic awareness. VLAs therefore fail on **novel motions/skills** absent from robot training data ("untie the shoelace") and adapt poorly to new environments without collecting large task-/environment-specific action datasets.

A WAM instead builds on a **video diffusion model** pretrained on internet-scale video, which already encodes physical dynamics from *every consecutive frame pair*. Predicting the visual future acts as an **implicit visual planner** that guides action generation, supplying the spatiotemporal "how" that VLAs miss.

> "World" rather than "Video" Action Model is deliberate: video is just one possible world-modeling target — future WAMs might align actions with tactile sensing, force feedback, or learned latent representations.

WAMs are also distinct from **latent-space world models** ([V-JEPA 2](v-jepa-2.md), JEPA, Dreamer): those learn compact latent dynamics `p(s_{t+1}|s_t,a_t)` from scratch and need goal-conditioned planning/search at test time, whereas a WAM generates pixel-space futures jointly with actions and leverages pretrained video representations.

## The joint video–action formulation

DreamZero predicts video `o_{l:l+H}` and actions `a_{l:l+H}` conditioned on language `c`, proprioception `q_l`, and observation history `o_{0:l}`. This factorizes as:

> π₀(o, a | …) = **π₀(o | o_{0:l}, c, q_l)** [autoregressive video prediction] · **π₀(a | o_{0:l+H}, q_l)** [inverse-dynamics model]

Rather than implement these as two separate models (the UniPi-style decomposition), DreamZero trains **a single model end-to-end** with a joint objective, giving deep cross-modal integration and tight video–action alignment. Since the backbone is already optimized on web-scale video prediction, training only needs to (a) adapt video prediction to the robot embodiment and (b) extract actions aligned with the generated video.

## Architecture & training

- **Inputs**: visual context (VAE-encoded), language (text encoder), proprioceptive state (state encoder). Multi-view data is handled by **concatenating views into one frame** — no backbone changes.
- **Backbone**: an **autoregressive DiT** using **flow matching**, with minimal added parameters (state/action encoders, action decoder); text encoder, image encoder, and VAE are frozen.
- **Why autoregressive (video only)**: (1) KV-cache → faster inference; (2) visual history guides the next generation; (3) avoids bidirectional models' fixed-length / FPS-distorting subsampling, preserving **native frame rate** for precise video–action alignment. Autoregression is applied **only to video** to avoid error propagation from closed-loop action prediction.
- **Chunk-wise prediction**: video predicted in chunks of K latent frames matched to the action horizon (enables variable-length training, like LLMs on variable-length token sequences).
- **Training objective**: flow matching with **teacher forcing** (denoise the noisy current chunk conditioned on clean previous chunks). Unlike other WAMs, DreamZero **shares the denoising timestep** between video and action for faster early convergence. Trajectory-level updates with attention masking let the current noisy chunk attend to clean prior context.
- **Setup**: Wan2.1-I2V-14B-480P backbone, 100K steps, global batch 128. ~500 hrs AgiBot G1 teleoperation data (22 environments, 7.2K episodes averaging 4.4 min / 42 subtasks) and DROID for Franka. LoRA was worse than full fine-tuning.

## Closing the reactivity gap: real-time at 7Hz

A naive single-GPU DreamZero takes **~5.7 s per action chunk** (16 denoising steps × a 14B DiT, run sequentially) — infeasible for closed-loop control. The fix is a stack of optimizations totaling a **38× speedup** (5.7s → 150ms):

- **Asynchronous closed-loop execution** — the controller keeps executing the latest action chunk while inference runs concurrently. The constraint shifts from "inference before the robot moves" to "inference before the current chunk expires" (48-step horizon @ 30Hz = 1.6s/chunk, targeting <200ms inference).
- **KV-cache trick unique to WAMs** — after each chunk executes, **ground-truth observations replace generated frames in the KV cache**, eliminating the compounding-error problem of autoregressive video generation.
- **CFG Parallelism** — split the conditional/unconditional CFG passes across two GPUs (−47% per-step latency).
- **DiT Caching** — reuse cached velocities when successive flow-matching velocities are near-collinear (16 → 4 effective steps).
- **Implementation** — torch.compile + CUDA Graphs; NVFP4 quantization on Blackwell (QKV/Softmax in FP8, non-linear in FP16); cuDNN attention; GPU-side scheduler.
- **DreamZero-Flash** (the model-level optimization) — **decouples video and action noise schedules**. At <4 steps, generated video tokens are still noisy, so actions must be denoised to completion while *conditioned on noisy video*. Flash biases video timesteps toward high noise via `t_video = 1 − η, η ∼ Beta(7,1)` (E[t_video] ≈ 0.125) while keeping action timesteps uniform — directly matching the single-step inference regime and cutting steps from 4 → 1 (~350ms → ~150ms). A Savitzky-Golay filter smooths action chunks.

## Key results

- **>2×** improvement in average task progress over SOTA VLAs (GR00T N1.6, π0.5) on environment- and task-generalization benchmarks (default eval is *unseen environment, unseen objects*). On AgiBot seen tasks DreamZero reaches ~62% success vs. single-digit–to-~27% for from-scratch VLA baselines.
- **Generalization retained after post-training** — outperforms SOTA VLAs by ~10% average task progress even after task-specific fine-tuning.
- **Video–action alignment** — predicted actions closely track the generated video, even on totally unseen tasks. Bigger backbone (14B > 5B) → better video → better actions: *policy quality is tied to video-generation quality.*
- **Diverse > repetitive** — heterogeneous, non-repetitive data beats multi-task repetitive data of equal hours; autoregressive models give smoother motion and tighter modality alignment.
- **Cross-embodiment transfer** — video-only data from humans (12 min) or another robot/YAM (20 min) → **>42%** relative improvement on unseen tasks for AgiBot G1.
- **Few-shot embodiment adaptation** — a model pretrained on AgiBot G1 adapts to an entirely new robot (YAM) with only **30 minutes of play data** while retaining zero-shot generalization.

## Significance & limitations

DreamZero is positioned as a state-of-the-art demonstration that **video-prediction priors are the missing ingredient for *motion/skill* generalization** in robot foundation models, complementing the *semantic* generalization VLAs already provide. It reframes robot learning as inverse dynamics on top of a generative video world model, and shows the approach can be made **real-time and closed-loop** — historically the Achilles' heel of video-diffusion policies like UniPi.

Limitations: still **compute-heavy** (7Hz on 2× GB200 vs. >20Hz for VLAs on consumer GPUs); **System-1 only** with short (~6s) visual memory (long-horizon reasoning needs a System-2 planner or longer context); inherits behavior-cloning weaknesses on **sub-millimeter-precision** tasks; scaling laws for WAMs are not yet established.

## See Also

- [V-JEPA 2](v-jepa-2.md) — the latent-space world-model alternative DreamZero explicitly contrasts itself with: V-JEPA 2 predicts in *representation* space and plans via test-time search (CEM/MPC), while DreamZero generates pixel futures *jointly* with actions end-to-end. The two are the leading non-generative vs generative world-model approaches to robot control.
- [UniPi](unipi.md) — the "video-as-policy" predecessor: a video diffusion model plans a video, a *separately trained* inverse-dynamics model decodes actions (open-loop). DreamZero is the modern WAM realization of this idea — one end-to-end model, closed-loop, real-time, autoregressive — and explicitly cites the same video-prediction-then-IDM decomposition.
- [RT-2](rt-2.md) — the action-token VLA paradigm DreamZero is benchmarked against and contrasts with: VLAs inherit *semantic* priors but not *physical-dynamics* priors, so they fail on novel motions where WAMs generalize.
- [OpenVLA](openvla.md) — open-source action-token VLA; like RT-2 it predicts actions directly from a VLM rather than via a predicted video future. DreamZero's >2× generalization gain is measured against this class of model.
- [The Transformer Architecture](../deep-learning/transformer-architecture.md) — DreamZero's autoregressive DiT backbone, KV caching, and chunk-wise (variable-length) training are all built on the Transformer.
- [The Bitter Lesson](../deep-learning/the-bitter-lesson.md) — WAMs are a direct instance: replace hand-curated, repetitive, task-specific demonstrations with a general video model scaled on internet-scale data, and let diverse data + compute drive generalization.
- [Code World Model (CWM)](../deep-learning/cwm-code-world-model.md) — a different sense of "world model": CWM learns a transition function over *program/agent-environment state* (Python locals, shell responses), not pixel futures. Useful disambiguation: both share the `s_{t+1} = f(s_t, a_t)` abstraction but over very different state/action spaces.
- [World Models — Understanding the World or Predicting the Future (Tsinghua Survey)](../world-models/world-models.md) — the field-wide taxonomy: DreamZero sits in the "future prediction via video generation" branch, as the generative counterpart to latent-space models like V-JEPA 2.

---

# 中文版本

# DreamZero / 世界动作模型（World Action Models, WAMs）

> 来源：Ye、Ge、Jang 等人（NVIDIA），2026-02-19（arXiv:2602.15922）
> 原始资料：[World Action Models are Zero-shot Policies](../../raw/robotics-vla/2026-02-19-world-action-models-are-zero-shot-policies.md)

## 概述

**DreamZero**（NVIDIA，2026）是一个建立在预训练图像到视频扩散主干（Wan2.1-I2V-14B）之上的 14B 机器人基础模型。作者将其架构类别命名为**世界动作模型（World Action Model, WAM）**：一种以对齐方式**联合预测未来视频帧*与*动作**的模型，将视频用作"世界如何演化"的稠密表征。通过从网络规模视频扩散模型初始化、并学习视频与动作的联合分布，WAM 继承了动作 token 型 VLA（RT-2、OpenVLA）所缺乏的**物理动力学先验**——在对未见运动与环境的零样本泛化上带来超过 **2 倍**的提升，并实现了高度数据高效的跨本体迁移。

从概念上看，DreamZero 统一了基础模型机器人策略的两大分支：它既拥有 **VLA 的端到端梯度流**，又采纳了 **[UniPi](unipi.md) 的"视频即计划"监督**——但不同于 UniPi 的两个独立模型（一个视频规划器 + 一个独立训练、开环运行的逆动力学解码器），DreamZero **端到端训练单个模型**，并以 7Hz **闭环**实时运行。其核心论点是：*提升机器人能力可归约为提升视频生成质量。*

## 为何需要 WAM：VLA 的缺口

[RT-2](rt-2.md) 和 [OpenVLA](openvla.md) 这类 VLA 从 VLM 预训练中继承*语言/语义*先验，在**物体与语言**层面泛化良好（"把可乐罐移到 Taylor Swift 那里"）。但 VLM 是在**静态图文数据**上预训练的，因此它们编码的是*该做什么*，而非如何带着空间、几何与动力学意识去*执行*。于是 VLA 在机器人训练数据中**缺失的新运动/技能**上失败（"解开鞋带"），并且在不收集大量任务/环境专属动作数据的情况下难以适应新环境。

WAM 转而建立在一个在互联网规模视频上预训练的**视频扩散模型**之上——它已从*每一对连续帧*中编码了物理动力学。预测视觉未来充当了一个**隐式视觉规划器**，引导动作生成，提供了 VLA 所缺失的时空层面的"如何做"。

> 用"World（世界）"而非"Video（视频）"动作模型是刻意为之：视频只是世界建模目标的一种——未来的 WAM 可能将动作与触觉、力反馈或学到的潜在表征对齐。

WAM 也区别于**潜空间世界模型**（[V-JEPA 2](v-jepa-2.md)、JEPA、Dreamer）：后者从零学习紧凑的潜在动力学 `p(s_{t+1}|s_t,a_t)`，并在测试时需要目标条件规划/搜索；而 WAM 在像素空间联合生成未来与动作，并复用预训练的视频表征。

## 视频—动作联合建模

DreamZero 在语言 `c`、本体感受 `q_l` 与观测历史 `o_{0:l}` 的条件下预测视频 `o_{l:l+H}` 与动作 `a_{l:l+H}`，其分解为：

> π₀(o, a | …) = **π₀(o | o_{0:l}, c, q_l)**【自回归视频预测】 · **π₀(a | o_{0:l+H}, q_l)**【逆动力学模型】

DreamZero 不把它们实现为两个独立模型（即 UniPi 式的分解），而是用联合目标**端到端训练单个模型**，从而获得深层的跨模态融合与紧密的视频—动作对齐。由于主干已在网络规模视频预测上优化过，训练只需：(a) 把视频预测适配到机器人本体；(b) 抽取与生成视频对齐的动作。

## 架构与训练

- **输入**：视觉上下文（经 VAE 编码）、语言（文本编码器）、本体感受状态（状态编码器）。多视角数据通过**将各视角拼接为单帧**处理——不改动主干。
- **主干**：使用**流匹配（flow matching）**的**自回归 DiT**，仅新增极少参数（状态/动作编码器、动作解码器）；文本编码器、图像编码器与 VAE 均冻结。
- **为何（仅对视频）采用自回归**：(1) KV 缓存 → 推理更快；(2) 视觉历史可引导下一步生成；(3) 避免双向模型固定长度 / 扭曲 FPS 的下采样，从而保留**原生帧率**以实现精确的视频—动作对齐。自回归**只用于视频**，以避免闭环动作预测带来的误差传播。
- **分块（chunk）预测**：视频按每块 K 个潜在帧预测，与动作时域匹配（支持变长训练，如同 LLM 在变长 token 序列上训练）。
- **训练目标**：带**教师强制（teacher forcing）**的流匹配（在干净的先前块条件下对含噪当前块去噪）。与其他 WAM 不同，DreamZero 在视频与动作之间**共享去噪时间步**，以在训练初期更快收敛。轨迹级更新 + 注意力掩码让当前含噪块能注意到干净的先前上下文。
- **配置**：Wan2.1-I2V-14B-480P 主干，10 万步，全局批量 128。约 500 小时 AgiBot G1 遥操作数据（22 个环境、7.2K 段、平均每段 4.4 分钟 / 42 个子任务），Franka 使用 DROID。LoRA 效果不如全量微调。

## 弥合反应性差距：7Hz 实时

朴素的单 GPU DreamZero 每个动作块需 **~5.7 秒**（16 个去噪步 × 14B DiT，且顺序执行）——无法用于闭环控制。解决方案是一套累计达 **38 倍加速**（5.7s → 150ms）的优化：

- **异步闭环执行**——控制器持续执行最新动作块，同时推理并发进行。约束从"机器人移动前必须完成推理"变为"当前块过期前必须完成推理"（48 步时域 @ 30Hz = 1.6s/块，目标推理 <200ms）。
- **WAM 独有的 KV 缓存技巧**——每块执行后，用**真实观测替换 KV 缓存中的生成帧**，消除自回归视频生成的累积误差问题。
- **CFG 并行**——将无分类器引导的条件/无条件两次前向分摊到两块 GPU（每步延迟 −47%）。
- **DiT 缓存**——当相邻流匹配速度近乎共线时复用缓存速度（有效步数 16 → 4）。
- **实现层面**——torch.compile + CUDA Graphs；Blackwell 上的 NVFP4 量化（QKV/Softmax 用 FP8，非线性算子用 FP16）；cuDNN 注意力；调度器迁移到 GPU。
- **DreamZero-Flash**（模型层面优化）——**解耦视频与动作的噪声调度**。在 <4 步时生成的视频 token 仍含噪，因此动作必须在*以含噪视频为条件*的情况下被完全去噪。Flash 通过 `t_video = 1 − η, η ∼ Beta(7,1)`（E[t_video] ≈ 0.125）将视频时间步偏向高噪声，同时保持动作时间步均匀——直接匹配单步推理场景，把步数从 4 → 1（~350ms → ~150ms）。再用 Savitzky-Golay 滤波平滑动作块。

## 关键结果

- 在环境与任务泛化基准上（默认评测为*未见环境、未见物体*），相比 SOTA VLA（GR00T N1.6、π0.5），平均任务进度提升 **>2 倍**。在 AgiBot 已见任务上 DreamZero 成功率约 62%，而从零训练的 VLA 基线仅个位数至约 27%。
- **后训练后仍保持泛化**——即便经过任务专属微调，平均任务进度仍比 SOTA VLA 高约 10%。
- **视频—动作对齐**——即使在完全未见的任务上，预测动作也与生成视频高度吻合。更大主干（14B > 5B）→ 更好视频 → 更好动作：*策略质量与视频生成质量挂钩。*
- **多样 > 重复**——异构、非重复数据胜过等时长的多任务重复数据；自回归模型带来更平滑的运动与更紧的模态对齐。
- **跨本体迁移**——来自人类（12 分钟）或另一机器人（YAM，20 分钟）的纯视频数据，使 AgiBot G1 在未见任务上相对提升 **>42%**。
- **少样本本体适配**——在 AgiBot G1 上预训练的模型，仅用 **30 分钟把玩（play）数据**即可适配到全新机器人（YAM），同时保留零样本泛化。

## 意义与局限

DreamZero 被定位为一个最先进的范例，证明**视频预测先验正是机器人基础模型实现*运动/技能*泛化所缺的要素**，与 VLA 已具备的*语义*泛化互补。它将机器人学习重构为在生成式视频世界模型之上的逆动力学，并证明该方法可以做到**实时闭环**——这正是 UniPi 等视频扩散策略历来的软肋。

局限：仍然**算力沉重**（2× GB200 上 7Hz，而 VLA 在消费级 GPU 上 >20Hz）；**仅为 System-1**，视觉记忆很短（~6 秒）（长时域推理需要 System-2 规划器或更长上下文）；继承了行为克隆在**亚毫米精度**任务上的弱点；WAM 的扩展律尚未建立。

## 参见

- [V-JEPA 2](v-jepa-2.md) —— DreamZero 明确对比的潜空间世界模型替代方案：V-JEPA 2 在*表征*空间预测，并通过测试时搜索（CEM/MPC）规划；而 DreamZero 端到端地在像素空间*联合*生成未来与动作。二者是机器人控制中非生成式与生成式世界模型的两条主流路线。
- [UniPi](unipi.md) —— "视频即策略"的前身：视频扩散模型规划一段视频，一个*独立训练*的逆动力学模型解码动作（开环）。DreamZero 是这一思想的现代 WAM 实现——单一端到端模型、闭环、实时、自回归——并明确引用了同样的"先视频预测、再 IDM"分解。
- [RT-2](rt-2.md) —— DreamZero 对标并对比的动作 token 型 VLA 范式：VLA 继承*语义*先验却没有*物理动力学*先验，因此在新运动上失败，而 WAM 能泛化。
- [OpenVLA](openvla.md) —— 开源的动作 token 型 VLA；与 RT-2 一样直接从 VLM 预测动作，而非通过预测的视频未来。DreamZero 的 >2 倍泛化增益正是相对这一类模型测得。
- [The Transformer Architecture](../deep-learning/transformer-architecture.md) —— DreamZero 的自回归 DiT 主干、KV 缓存与分块（变长）训练都建立在 Transformer 之上。
- [The Bitter Lesson](../deep-learning/the-bitter-lesson.md) —— WAM 是其直接体现：用一个在互联网规模数据上扩展的通用视频模型，替代人工筛选、重复、任务专属的演示，让多样数据 + 算力驱动泛化。
- [Code World Model (CWM)](../deep-learning/cwm-code-world-model.md) —— 另一种"世界模型"含义：CWM 学习的是关于*程序/智能体-环境状态*（Python 局部变量、shell 响应）的转移函数，而非像素未来。便于辨析：二者共享 `s_{t+1} = f(s_t, a_t)` 抽象，但作用于迥异的状态/动作空间。
- [世界模型——理解世界还是预测未来（清华综述）](../world-models/world-models.md) —— 全领域分类框架：DreamZero 属于"视频生成式未来预测"分支，是 V-JEPA 2 等潜空间模型的生成式对照。
