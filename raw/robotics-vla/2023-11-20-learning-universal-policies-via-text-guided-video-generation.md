# Learning Universal Policies via Text-Guided Video Generation

> Source: https://arxiv.org/abs/2302.00111 (arXiv:2302.00111v3, NeurIPS 2023; project: https://universal-policy.github.io/)
> Collected: 2026-06-29
> Published: 2023-11-20

## Authors

Yilun Du*, Mengjiao Yang*, Bo Dai, Hanjun Dai, Ofir Nachum, Joshua B. Tenenbaum, Dale Schuurmans, Pieter Abbeel.

*Equal contribution (correspondence: yilundu@mit.edu, sherryy@berkeley.edu). Affiliations: MIT, Google DeepMind, UC Berkeley, Georgia Tech, University of Alberta.

## Abstract

A goal of artificial intelligence is to construct an agent that can solve a wide variety of tasks. Recent progress in text-guided image synthesis has yielded models with an impressive ability to generate complex novel images, exhibiting combinatorial generalization across domains. Motivated by this success, we investigate whether such tools can be used to construct more general-purpose agents. Specifically, we cast the sequential decision making problem as a text-conditioned video generation problem, where, given a text-encoded specification of a desired goal, a planner synthesizes a set of future frames depicting its planned actions in the future, after which control actions are extracted from the generated video. By leveraging text as the underlying goal specification, we are able to naturally and combinatorially generalize to novel goals. The proposed policy-as-video formulation can further represent environments with different state and action spaces in a unified space of images, which, for example, enables learning and generalization across a variety of robot manipulation tasks. Finally, by leveraging pretrained language embeddings and widely available videos from the internet, the approach enables knowledge transfer through predicting highly realistic video plans for real robots.

## 1. Introduction (key points)

Building models that solve diverse tasks dominates vision and language (large pretrained models do zero-shot learning of new tasks). A natural next step is agents that complete decision-making tasks across many environments. But training such agents faces **environmental diversity**: different environments have distinct state/action spaces (e.g., MuJoCo joint space + continuous control vs. Atari image space + discrete actions), which hampers knowledge sharing and generalization. Encoding everything with universal tokens (e.g., Gato) is unclear whether it preserves the rich knowledge in pretrained vision/language models. It is also hard to construct reward functions across environments.

The work addresses environment diversity and reward specification by leveraging **video (image sequences) as a universal interface** for action/observation behavior, and **text as a universal interface** for task descriptions. A video generator acts as a planner: conditioned on a current image frame and a text passage describing the current goal, it generates a trajectory as an image sequence; an inverse dynamics model then extracts the underlying actions. The text-conditioned video generator is instantiated using **video diffusion**. The proposed model is named **UniPi**.

Advantages of policy generation via text-conditioned video synthesis:
- **Combinatorial Generalization**: the combinatorial nature of language synthesizes novel combinatorial behaviors (rearrange objects to new unseen geometric relations).
- **Multi-task Learning**: framing action prediction as video prediction enables learning across many language-conditioned tasks and generalizing to new ones at test time without finetuning.
- **Action Planning**: video generation corresponds to a naturally hierarchical planning procedure (sparse temporal plan first, then refined). It is steerable (test-time sampling biased by new constraints) and produces plans in a human-interpretable video space, easing action verification and plan diagnosis.
- **Internet-Scale Knowledge Transfer**: pretraining on large-scale text-video data from the internet provides a vast repository of "demonstrations" aiding policy construction in novel environments (e.g., realistic robot motion videos from language instructions).

## 2. Problem Formulation

### 2.1 Markov Decision Process (limitations)

The MDP is the standard abstraction, but existing RL algorithms typically cannot combinatorially generalize across environments, traceable to:
- **i) No universal state interface** across control environments — separate state spaces would require a complex unified state representation.
- **ii) Explicit requirement of a real-valued reward function** — designing and transferring rewards across environments is unclear.
- **iii) Environment- and agent-dependent dynamics model** — the transition T(s'|s,a) depends on the environment and the agent's action space, which differ across agents/tasks.

### 2.2 Unified Predictive Decision Process (UPDP)

An alternative abstraction. UPDP uses **images as a universal interface** across environments, **text as task specifiers** (avoiding reward design), and a **task-agnostic planning module separated from environment-dependent control**.

Formally, a UPDP is a tuple G = ⟨X, C, H, ρ⟩ where:
- X = observation space of images
- C = space of textual task descriptions
- H ∈ ℕ = finite horizon length
- ρ(·|x₀, c) : X × C → Δ(X^H) = a conditional video generator (conditional distribution over H-step image sequences determined by first frame x₀ and task description c).

Given a UPDP G, a **trajectory-task conditioned policy** π(·|{xₕ}, c) : X^(H+1) × C → Δ(A^H) is a conditional distribution over H-step action sequences. Estimated from an offline dataset D of existing experience (image/action sequences plus task descriptions).

Vs. MDP: a UPDP directly models video-based trajectories and bypasses reward specification beyond text. The video observation space and task descriptions are naturally shared across environments and human-interpretable, so a video-based planner can be reused, transferred and debugged. UPDP isolates video-based planning (ρ) from deferred action selection (π), letting the planner be environment- and agent-agnostic. It bypasses reward design, state extraction, and explicit planning, and allows non-Markovian modeling of an image-based state space. Caveat: learning a UPDP planner **requires video + text data** (whereas MDPs do not), so suitability depends on available training data; large pretrained text-video models help alleviate this.

### 2.3 Diffusion Models for UPDP

Let τ = [x₁, …, x_H] ∈ X^H be a sequence of images. Diffusion models capture the conditional distribution ρ(τ|x₀, c) as a text- and initial-frame-conditioned video generator. (UPDP is also compatible with VAEs, energy-based models, GANs.)

Continuous-time diffusion: forward process q_k(τ_k|τ) = N(·; α_k τ, σ²_k I), reversed by a learned denoiser s(τ_k, k). The conditional denoiser s(τ_k, k|c, x₀) uses **classifier-free guidance**: ŝ(τ_k, k|c, x₀) = (1+ω)·s(τ_k, k|c, x₀) − ω·s(τ_k, k), where ω controls the strength of text + first-frame conditioning.

## 3. Decision Making with Videos (UniPi)

UniPi is a concrete instantiation of the diffusion UPDP, with two components:
1. a **diffusion model for the universal video-based planner** ρ(·|x₀, c), synthesizing videos conditioned on first frame + task description;
2. a **task-specific action generator** π(·|{xₕ}, c) inferring action sequences from generated videos via inverse dynamics.

### 3.1 Universal Video-Based Planner

Planning via video generation departs from typical text-to-video (which generates unconstrained videos). It must (a) generate constrained videos starting at a specified image and (b) track the underlying environment state across frames to allow valid action inference.

- **Conditional Video Synthesis**: rather than fixing the first frame at test time (which deviated significantly in subsequent frames), they **explicitly train a constrained video synthesis model** by providing the first frame as explicit conditioning context during training.
- **Trajectory Consistency through Tiling**: to keep the environment consistent across time, the observed image is provided as additional context when denoising each frame. They **re-purpose a temporal super-resolution video diffusion architecture**, providing the conditioned observation **tiled across time** (concatenated channel-wise with each intermediate noisy frame) as a strong signal to maintain environment state.
- **Hierarchical Planning**: direct long-horizon action generation is intractable (exponential search blow-up). Exploits a natural **temporal hierarchy**: first generate coarse, sparsely-sampled videos ("abstractions"), then refine via **super-resolution across time**. Coarse-to-fine super-resolution improves consistency via frame interpolation.
- **Flexible Behavioral Modulation**: external constraints can modulate the plan via composing a prior h(τ) during generation (a learned image classifier, or a Dirac delta on a particular image to guide a plan toward specific states). Uses the Imagen Video diffusion algorithm with **pretrained T5 language features**.

### 3.2 Task-Specific Action Adaptation

- **Inverse Dynamics**: a small model estimates actions given input images. Its training is **independent from the planner** and can use a separate, smaller, potentially suboptimal simulator-generated dataset.
- **Action Execution**: synthesize H frames given x₀ and c, apply inverse dynamics to predict H actions. Can be executed via closed-loop (MPC, regenerate after each step) or open-loop control. For computational efficiency, **all experiments use open-loop control**.

## 4. Experimental Evaluation

Three evaluation axes: (1) combinatorial generalization across subgoals; (2) learning/generalizing across many tasks; (3) leveraging internet videos to generalize to complex tasks.

### 4.1 Combinatorial Policy Synthesis

Setup: combinatorial robot planning tasks (PDSketch [Mao et al. 2022]). Robot manipulates blocks to satisfy language instructions (e.g., "put a red block right of a cyan block"): pick a white block, color it in a bowl, then place it satisfying the relation. Actions predicted in **continuous robotic joint space** (unlike the original task's pick/place primitives). Instructions split 70% seen / 30% test-only; block/bowl/plate locations fully randomized. Trained on 200k example videos (scripted agent demonstrations).

Baselines: State/Image + Transformer BC, Image + Trajectory Transformer (TT), and Diffuser (state-based diffusion). All condition on T5-encoded language. (Offline RL baselines not applicable — no reward function.)

**Table 1 — Task Completion Accuracy (Combinatorial):**

| Model | Seen Place | Seen Relation | Novel Place | Novel Relation |
|-------|-----------|---------------|-------------|----------------|
| State + Transformer BC | 19.4 ± 3.7 | 8.2 ± 2.0 | 11.9 ± 4.9 | 3.7 ± 2.1 |
| Image + Transformer BC | 9.4 ± 2.2 | 11.9 ± 1.8 | 9.7 ± 4.5 | 7.3 ± 2.6 |
| Image + TT | 17.4 ± 2.9 | 12.8 ± 1.8 | 13.2 ± 4.1 | 9.1 ± 2.5 |
| Diffuser | 9.0 ± 1.2 | 11.2 ± 1.0 | 12.5 ± 2.4 | 9.6 ± 1.7 |
| **UniPi (Ours)** | **59.1 ± 2.5** | **53.2 ± 2.0** | **60.1 ± 3.9** | **46.1 ± 3.0** |

**Table 2 — Ablations (seen Place/Relation):**

| Frame Condition | Frame Consistency | Temporal Hierarchy | Place | Relation |
|-----------------|-------------------|--------------------|-------|----------|
| No | No | No | 13.2 ± 3.2 | 12.4 ± 2.4 |
| Yes | No | No | 52.4 ± 2.9 | 34.7 ± 2.6 |
| Yes | Yes | No | 53.2 ± 3.0 | 39.4 ± 2.8 |
| Yes | Yes | Yes | 59.1 ± 2.5 | 53.2 ± 2.0 |

All components are crucial: frame conditioning + consistency keep videos consistent with the observed image; temporal hierarchy enables more detailed plans.

**Adaptability**: by guiding test-time sampling toward an intermediate image, UniPi can color and move a particular block to a specified geometric relation.

### 4.2 Multi-Environment Transfer

Setup: CLIPort language-guided manipulation suite (Shridhar et al.). Train on 10 separate tasks, evaluate transfer to 3 different test tasks. 200k videos from a scripted oracle. CLIPort itself is not directly comparable (it abstracts actions to pick/place primitives and only infers poses; UniPi uses the robot joint space).

**Table 3 — Task Completion Accuracy (Multitask):**

| Model | Place Bowl | Pack Object | Pack Pair |
|-------|-----------|-------------|-----------|
| State + Transformer BC | 9.8 ± 2.6 | 21.7 ± 3.5 | 1.3 ± 0.9 |
| Image + Transformer BC | 5.3 ± 1.9 | 5.7 ± 2.1 | 7.8 ± 2.6 |
| Image + TT | 4.9 ± 2.1 | 19.8 ± 0.4 | 2.3 ± 1.6 |
| Diffuser | 14.8 ± 2.9 | 15.9 ± 2.7 | 10.5 ± 2.4 |
| **UniPi (Ours)** | **51.6 ± 3.6** | **75.5 ± 3.1** | **45.7 ± 3.7** |

### 4.3 Real World Transfer

Setup: internet-scale pretraining dataset (same data as Imagen Video: 14M video-text pairs, 60M image-text pairs, LAION-400M) + a smaller real-world robotic dataset (**Bridge dataset**, 7.2k video-text pairs using task IDs as texts, 80/20 train/test). Pretrain UniPi, then finetune on Bridge train split.

**Table 4 — Video Generation Quality (Real Environment):**

| Model (24×40) | CLIP Score ↑ | FID ↓ | FVD ↓ | Success ↑ |
|---------------|-------------|-------|-------|-----------|
| No Pretrain | 24.43 ± 0.04 | 17.75 ± 0.56 | 288.02 ± 10.45 | 72.6% |
| Pretrain | 24.54 ± 0.03 | 14.54 ± 0.57 | 264.66 ± 13.64 | 77.1% |

Pretraining on non-robot internet data significantly improves FID/FVD and marginally improves CLIP. Without pretraining, UniPi often synthesizes plans that fail the task (not well reflected by CLIP score → motivates a **surrogate success classifier** that predicts task success from the last generated frame: 72.6% from scratch vs. 77.1% finetuned). **Generalization**: internet-scale pretraining lets UniPi generalize to novel task commands/scenes not in Bridge, and is robust to background changes (black cropping, photo-shopped objects); training on task-specific robot data alone fails to generalize.

## 5. Related Work (positioning)

- **Generative World Models**: world models for model-based RL separate world modeling from planning/policy learning and require strict state-action-reward data (incompatible with YouTube-scale video). VPT can use internet video via an inverse dynamics model but doesn't support model-based planning. UniPi jointly learns the world model + hierarchical planning and leverages non-RL datasets.
- **Diffusion for Decision Making**: closest is Diffuser (Janner et al., unconditional diffusion over state/action trajectories + reward model) and conditional reward-guided diffusion (Ajay et al.). Both learn task-specific policies from scratch; UniPi's text-conditioned video-as-policy leverages internet-scale knowledge for generalist agents. DALL-E-Bot uses image diffusion to generate a goal image; UniPi uses video diffusion to learn policies directly.
- **Generalist Agents**: Gato/Multi-Game DT operate under same state/action spaces or require studious tokenization (which can't directly use pretrained vision/language knowledge). UniPi uses text + images as universal interfaces, preserving pretrained knowledge; diffusion (vs. autoregressive) enables long-term hierarchical planning.
- **Text-Conditioned Policies**: prior work trains language-conditioned control policies in a specific robot's action space, leaving cross-morphology multi-environment learning unsolved. The authors claim this is the **first to propose images as a universal state/action space** enabling transfer across environments, tasks, and even between humans and robots.

## 6. Conclusion & Limitations

Representing policies via text-conditioned video generation enables combinatorial generalization, multi-task learning, and real-world transfer, pointing toward using generative models + internet data for general-purpose decision making.

**Limitations:**
1. **Slow video diffusion** — up to a minute to generate photorealistic videos; can be addressed by distillation (initial experiments: 16x speed-up) and faster samplers.
2. **Mostly fully-observed environments** — in partially observable settings, video diffusion may hallucinate objects/movements unfaithful to the physical world. Integrating semantic world knowledge / LLMs is future work.

## Appendix (selected architecture/training details)

- **Video diffusion**: same base architecture/setup as Video Diffusion Models [Ho et al. 2022], Video U-Net (3 residual blocks, 512 base channels, channel multiplier [1,2,4], attention resolutions [6,12,24], attention head dim 64, conditioning embedding dim 1024), log-SNR noise schedule range [-20,20]. First-frame conditioning: replicate first frame at all future indices, concatenate channel-wise to noisy data (as in Imagen). **Temporal convolutions** (not temporal attention) to mix frames and maintain local temporal consistency. Trained 2M steps, batch size 2048, LR 1e-4, 10k linear warmup, 256 TPU-v4 chips.
- **Language**: T5-XXL (4.6B params) to process prompts.
- **Model sizes (sim manipulation)**: first-frame conditioned model on 10×48×64 videos (skip every 8 frames), 1.7B params; temporal super-resolution to 20×48×64 (skip every 4 frames), 1.7B params. **Real-world**: finetune a cascade of 16×40×24 (1.7B), 32×40×24 (1.7B), 32×80×48 (1.4B), 32×320×192 (1.2B) temporal SR models pretrained on Imagen Video data.
- **Inverse dynamics**: predicts 7-dim controls of the simulated robot arm from an image via MSE. 3×3 conv → 3 residual conv layers → mean-pool over pixels → MLP (128, 7). Adam, grad-norm clip 1, LR 1e-4, 2M steps, 10k warmup. Trained on action annotations from 20k generated videos (combinatorial) / 200k (CLIPort).

---

# 中文版本（译文）

> 说明：以下为上文英文摘录的中文翻译，便于阅读；以英文原文为准。

# 通过文本引导的视频生成学习通用策略

> 来源：https://arxiv.org/abs/2302.00111 （arXiv:2302.00111v3，NeurIPS 2023；项目主页：https://universal-policy.github.io/）
> 收集日期：2026-06-29
> 发表日期：2023-11-20

## 作者

Yilun Du*、Mengjiao Yang*、Bo Dai、Hanjun Dai、Ofir Nachum、Joshua B. Tenenbaum、Dale Schuurmans、Pieter Abbeel。

*同等贡献（通讯：yilundu@mit.edu，sherryy@berkeley.edu）。所属机构：MIT、Google DeepMind、UC Berkeley、佐治亚理工、阿尔伯塔大学。

## 摘要

人工智能的一个目标是构建能够解决多种任务的智能体。近期文本引导图像合成的进展产生了能够生成复杂新颖图像的模型，并展现出跨领域的组合泛化能力。受此成功的启发，我们研究是否可以利用这类工具来构建更通用的智能体。具体而言，我们将序列决策问题表述为文本条件的视频生成问题：给定以文本编码的目标说明，一个规划器合成一组描绘其未来计划动作的未来帧，随后从生成的视频中提取控制动作。通过将文本作为底层的目标说明，我们能够自然地、组合地泛化到新颖目标。所提出的"策略即视频"表述还能将具有不同状态和动作空间的环境统一表示在图像空间中，例如可实现跨多种机器人操作任务的学习与泛化。最后，通过利用预训练的语言嵌入与互联网上广泛可得的视频，该方法可通过为真实机器人预测高度逼真的视频计划来实现知识迁移。

## 1. 引言（要点）

构建能解决多样任务的模型已主导视觉与语言领域（大型预训练模型可对新任务做零样本学习）。一个自然的下一步是构建能够在多种环境中完成决策任务的智能体。但训练此类智能体面临**环境多样性**问题：不同环境拥有不同的状态/动作空间（例如 MuJoCo 的关节空间 + 连续控制 vs. Atari 的图像空间 + 离散动作），这阻碍了知识共享与泛化。用通用 token 编码一切（如 Gato）是否能保留预训练视觉/语言模型中丰富的知识尚不清楚。此外，在不同环境之间构造奖励函数也很困难。

本工作通过将**视频（图像序列）作为动作/观测行为的通用接口**、将**文本作为任务描述的通用接口**，来解决环境多样性与奖励设计问题。视频生成器充当规划器：以当前图像帧和描述当前目标的文本段落为条件，生成作为图像序列的轨迹；随后逆动力学模型提取出底层动作。该文本条件视频生成器用**视频扩散（video diffusion）**实现。所提出的模型命名为 **UniPi**。

通过文本条件视频合成来生成策略的优势：
- **组合泛化**：语言的组合本质可合成新颖的组合行为（将物体重排为新的、未见过的几何关系）。
- **多任务学习**：将动作预测表述为视频预测，使得可以在许多语言条件任务上学习，并在测试时无需微调即可泛化到新任务。
- **动作规划**：视频生成对应于一种天然的分层规划过程（先生成稀疏的时间计划，再细化）。它是可引导的（测试时采样可被新约束偏置），并在人类可解释的视频空间中产生计划，便于动作验证与计划诊断。
- **互联网规模的知识迁移**：在来自互联网的大规模文本-视频数据上预训练，提供了海量"示范"库，有助于在新环境中构建策略（例如根据语言指令生成逼真的机器人运动视频）。

## 2. 问题表述

### 2.1 马尔可夫决策过程（局限）

MDP 是标准抽象，但现有 RL 算法通常无法在不同环境间做组合泛化，原因可归结为：
- **i) 缺乏跨控制环境的通用状态接口** —— 各自独立的状态空间需要一个复杂的统一状态表示。
- **ii) 显式要求实值奖励函数** —— 在不同环境间设计与迁移奖励尚不清晰。
- **iii) 依赖环境与智能体的动力学模型** —— 转移 T(s'|s,a) 取决于环境与智能体的动作空间，而它们因智能体/任务而异。

### 2.2 统一预测决策过程（UPDP）

一种替代性抽象。UPDP 使用**图像作为跨环境的通用接口**、**文本作为任务说明**（避免奖励设计），并将**与任务无关的规划模块从与环境相关的控制中分离**。

形式化地，UPDP 是元组 G = ⟨X, C, H, ρ⟩，其中：
- X = 图像的观测空间
- C = 文本任务描述空间
- H ∈ ℕ = 有限时域长度
- ρ(·|x₀, c) : X × C → Δ(X^H) = 条件视频生成器（由首帧 x₀ 与任务描述 c 决定的、在 H 步图像序列上的条件分布）。

给定一个 UPDP G，**轨迹-任务条件策略** π(·|{xₕ}, c) : X^(H+1) × C → Δ(A^H) 是在 H 步动作序列上的条件分布。它从已有经验的离线数据集 D（图像/动作序列加任务描述）中估计得到。

相对于 MDP：UPDP 直接建模基于视频的轨迹，并绕过了文本之外的奖励设计。视频观测空间与任务描述天然可在环境间共享且人类可解释，因此基于视频的规划器可被复用、迁移与调试。UPDP 将基于视频的规划（ρ）与延后的动作选择（π）分离，使规划器与环境、智能体无关。它绕过了奖励设计、状态提取与显式规划，并允许对基于图像的状态空间进行非马尔可夫建模。注意：学习 UPDP 规划器**需要视频 + 文本数据**（而 MDP 不需要），因此适用性取决于可得的训练数据；大型预训练文本-视频模型有助于缓解这一点。

### 2.3 用于 UPDP 的扩散模型

设 τ = [x₁, …, x_H] ∈ X^H 为图像序列。扩散模型将条件分布 ρ(τ|x₀, c) 刻画为以文本和初始帧为条件的视频生成器。（UPDP 也兼容 VAE、能量模型、GAN。）

连续时间扩散：前向过程 q_k(τ_k|τ) = N(·; α_k τ, σ²_k I)，由学习到的去噪器 s(τ_k, k) 逆转。条件去噪器 s(τ_k, k|c, x₀) 使用**无分类器引导**：ŝ(τ_k, k|c, x₀) = (1+ω)·s(τ_k, k|c, x₀) − ω·s(τ_k, k)，其中 ω 控制文本 + 首帧条件的强度。

## 3. 用视频进行决策（UniPi）

UniPi 是扩散式 UPDP 的具体实例，包含两个组件：
1. **用于通用视频规划器的扩散模型** ρ(·|x₀, c)，以首帧 + 任务描述为条件合成视频；
2. **任务相关的动作生成器** π(·|{xₕ}, c)，通过逆动力学从生成的视频中推断动作序列。

### 3.1 通用视频规划器

通过视频生成进行规划不同于典型的文本到视频（后者生成无约束的视频）。它必须 (a) 生成从指定图像开始的受约束视频，并 (b) 跨帧跟踪底层环境状态以支持有效的动作推断。

- **条件视频合成**：与其在测试时固定首帧（这会导致后续帧明显偏离），他们通过在训练时将首帧作为显式条件上下文提供，来**显式训练一个受约束的视频合成模型**。
- **通过平铺保持轨迹一致性**：为在时间上保持环境一致，在去噪每一帧时将观测图像作为额外上下文提供。他们**复用了一个时间超分辨率视频扩散架构**，将条件观测**沿时间平铺**（与每个中间含噪帧按通道拼接）作为维持环境状态的强信号。
- **分层规划**：直接生成长时域动作不可行（搜索指数级爆炸）。利用一种天然的**时间层级**：先生成粗粒度、稀疏采样的视频（"抽象"），再通过**沿时间的超分辨率**细化。由粗到细的超分辨率通过帧插值提升一致性。
- **灵活的行为调制**：外部约束可在生成时通过组合先验 h(τ) 来调制计划（一个学习到的图像分类器，或在某个特定图像上的 Dirac delta，以将计划引向特定状态）。使用 Imagen Video 扩散算法，并配以**预训练的 T5 语言特征**。

### 3.2 任务相关的动作适配

- **逆动力学**：一个小模型在给定输入图像时估计动作。其训练**与规划器相互独立**，可使用一个独立的、更小的、可能次优的、由模拟器生成的数据集。
- **动作执行**：给定 x₀ 和 c 合成 H 帧，应用逆动力学预测 H 个动作。可通过闭环（MPC，每步后重新生成）或开环控制执行。出于计算效率考虑，**所有实验均使用开环控制**。

## 4. 实验评估

三条评估轴线：(1) 跨子目标的组合泛化；(2) 跨多任务的学习/泛化；(3) 利用互联网视频泛化到复杂任务。

### 4.1 组合式策略合成

设置：组合式机器人规划任务（PDSketch [Mao et al. 2022]）。机器人操作积木以满足语言指令（例如"把红色积木放在青色积木右边"）：拾取一个白色积木，在碗中给它上色，再放置使其满足该关系。动作在**连续机器人关节空间**中预测（不同于原任务的拾取/放置原语）。指令按 70% 已见 / 30% 仅测试拆分；积木/碗/盘子位置完全随机。在 20 万个示例视频（脚本化智能体示范）上训练。

基线：State/Image + Transformer BC、Image + 轨迹 Transformer（TT）、以及 Diffuser（基于状态的扩散）。全部以 T5 编码的语言为条件。（离线 RL 基线不适用 —— 无奖励函数。）

**表 1 —— 任务完成准确率（组合式）：**

| 模型 | 已见 Place | 已见 Relation | 新颖 Place | 新颖 Relation |
|------|-----------|---------------|------------|---------------|
| State + Transformer BC | 19.4 ± 3.7 | 8.2 ± 2.0 | 11.9 ± 4.9 | 3.7 ± 2.1 |
| Image + Transformer BC | 9.4 ± 2.2 | 11.9 ± 1.8 | 9.7 ± 4.5 | 7.3 ± 2.6 |
| Image + TT | 17.4 ± 2.9 | 12.8 ± 1.8 | 13.2 ± 4.1 | 9.1 ± 2.5 |
| Diffuser | 9.0 ± 1.2 | 11.2 ± 1.0 | 12.5 ± 2.4 | 9.6 ± 1.7 |
| **UniPi（本文）** | **59.1 ± 2.5** | **53.2 ± 2.0** | **60.1 ± 3.9** | **46.1 ± 3.0** |

**表 2 —— 消融实验（已见 Place/Relation）：**

| 首帧条件 | 帧一致性 | 时间层级 | Place | Relation |
|----------|----------|----------|-------|----------|
| 否 | 否 | 否 | 13.2 ± 3.2 | 12.4 ± 2.4 |
| 是 | 否 | 否 | 52.4 ± 2.9 | 34.7 ± 2.6 |
| 是 | 是 | 否 | 53.2 ± 3.0 | 39.4 ± 2.8 |
| 是 | 是 | 是 | 59.1 ± 2.5 | 53.2 ± 2.0 |

所有组件都至关重要：首帧条件 + 一致性使视频与观测图像保持一致；时间层级使计划更精细。

**可适配性**：通过将测试时采样引向某个中间图像，UniPi 可以给特定积木上色并将其移动到指定的几何关系。

### 4.2 多环境迁移

设置：CLIPort 语言引导操作任务集（Shridhar 等人）。在 10 个独立任务上训练，评估迁移到 3 个不同的测试任务。20 万个来自脚本化 oracle 的视频。CLIPort 本身不可直接比较（它将动作抽象为拾取/放置原语，仅推断位姿；UniPi 使用机器人关节空间）。

**表 3 —— 任务完成准确率（多任务）：**

| 模型 | Place Bowl | Pack Object | Pack Pair |
|------|-----------|-------------|-----------|
| State + Transformer BC | 9.8 ± 2.6 | 21.7 ± 3.5 | 1.3 ± 0.9 |
| Image + Transformer BC | 5.3 ± 1.9 | 5.7 ± 2.1 | 7.8 ± 2.6 |
| Image + TT | 4.9 ± 2.1 | 19.8 ± 0.4 | 2.3 ± 1.6 |
| Diffuser | 14.8 ± 2.9 | 15.9 ± 2.7 | 10.5 ± 2.4 |
| **UniPi（本文）** | **51.6 ± 3.6** | **75.5 ± 3.1** | **45.7 ± 3.7** |

### 4.3 真实世界迁移

设置：互联网规模预训练数据集（与 Imagen Video 相同的数据：1400 万视频-文本对、6000 万图像-文本对、LAION-400M）+ 一个较小的真实世界机器人数据集（**Bridge 数据集**，7.2k 视频-文本对，用任务 ID 作为文本，80/20 训练/测试划分）。先预训练 UniPi，再在 Bridge 训练集上微调。

**表 4 —— 视频生成质量（真实环境）：**

| 模型（24×40） | CLIP Score ↑ | FID ↓ | FVD ↓ | 成功率 ↑ |
|---------------|-------------|-------|-------|----------|
| 无预训练 | 24.43 ± 0.04 | 17.75 ± 0.56 | 288.02 ± 10.45 | 72.6% |
| 预训练 | 24.54 ± 0.03 | 14.54 ± 0.57 | 264.66 ± 13.64 | 77.1% |

在非机器人互联网数据上预训练显著改善 FID/FVD，并略微改善 CLIP。无预训练时，UniPi 经常合成出无法完成任务的计划（CLIP score 难以反映这一点 → 促使引入一个**替代性的成功分类器**，从最后一帧生成图像预测任务成功：从零训练 72.6% vs. 微调 77.1%）。**泛化**：互联网规模预训练让 UniPi 能泛化到 Bridge 中没有的新颖任务指令/场景，并对背景变化（黑色裁剪、PS 修改的物体）具有鲁棒性；仅用任务相关的机器人数据训练则无法泛化。

## 5. 相关工作（定位）

- **生成式世界模型**：用于基于模型 RL 的世界模型将世界建模与规划/策略学习分离，并要求严格的状态-动作-奖励数据（与 YouTube 规模的视频不兼容）。VPT 可通过逆动力学模型使用互联网视频，但不支持基于模型的规划。UniPi 联合学习世界模型 + 分层规划，并利用非 RL 数据集。
- **用于决策的扩散**：最接近的是 Diffuser（Janner 等人，在状态/动作轨迹上做无条件扩散 + 奖励模型）以及条件式奖励引导扩散（Ajay 等人）。两者都从零学习任务相关的策略；UniPi 的文本条件"视频即策略"利用互联网规模知识构建通用智能体。DALL-E-Bot 使用图像扩散生成一个目标图像；UniPi 使用视频扩散直接学习策略。
- **通用智能体**：Gato / Multi-Game DT 在相同状态/动作空间下运行，或需要刻意的 token 化（无法直接利用预训练的视觉/语言知识）。UniPi 使用文本 + 图像作为通用接口，保留了预训练知识；扩散（相对自回归）实现了长时域分层规划。
- **文本条件策略**：先前工作在特定机器人的动作空间中训练语言条件控制策略，未解决跨形态的多环境学习问题。作者声称这是**首个提出将图像作为通用状态/动作空间**、从而实现跨环境、跨任务、甚至人与机器人之间迁移的工作。

## 6. 结论与局限

通过文本条件视频生成来表示策略，可实现组合泛化、多任务学习与真实世界迁移，指向利用生成模型 + 互联网数据进行通用决策的方向。

**局限：**
1. **视频扩散速度慢** —— 生成照片级真实视频最多需要约一分钟；可通过蒸馏（初步实验：16 倍加速）与更快的采样器来缓解。
2. **大多为完全可观测环境** —— 在部分可观测情形下，视频扩散可能幻觉出与物理世界不符的物体/运动。整合语义世界知识 / LLM 是未来工作。

## 附录（部分架构/训练细节）

- **视频扩散**：与 Video Diffusion Models [Ho et al. 2022] 相同的基础架构/设置，Video U-Net（3 个残差块，512 基础通道，通道倍率 [1,2,4]，注意力分辨率 [6,12,24]，注意力头维度 64，条件嵌入维度 1024），log-SNR 噪声调度范围 [-20,20]。首帧条件：将首帧复制到所有未来索引处，按通道拼接到含噪数据（如 Imagen）。使用**时间卷积**（而非时间注意力）来混合帧并保持局部时间一致性。训练 200 万步，batch size 2048，学习率 1e-4，1 万步线性 warmup，256 块 TPU-v4 芯片。
- **语言**：T5-XXL（4.6B 参数）处理提示。
- **模型规模（仿真操作）**：首帧条件模型在 10×48×64 视频上（每隔 8 帧取一帧），1.7B 参数；时间超分辨率到 20×48×64（每隔 4 帧取一帧），1.7B 参数。**真实世界**：微调一个级联模型 16×40×24（1.7B）、32×40×24（1.7B）、32×80×48（1.4B）、32×320×192（1.2B）时间 SR 模型，这些模型在 Imagen Video 数据上预训练。
- **逆动力学**：通过 MSE 从图像预测仿真机器人手臂的 7 维控制。3×3 卷积 → 3 个残差卷积层 → 在像素上均值池化 → MLP (128, 7)。Adam，梯度范数裁剪 1，学习率 1e-4，200 万步，1 万步 warmup。在来自 2 万个生成视频（组合式）/ 20 万个（CLIPort）的动作标注上训练。
