# World Models — Understanding the World or Predicting the Future (Tsinghua Survey)

> Sources: Ding, Zhang, Shang, Feng et al. (Tsinghua University, BNRist / FIB-Lab), 2024-11-21 (arXiv:2411.14499; v4 revision 2025-12-10)
> Raw: [Understanding World or Predicting Future? A Comprehensive Survey of World Models](../../raw/world-models/2024-11-21-world-models-survey-understanding-or-predicting-future.md)
> Updated: 2026-08-14

*English below; 中文版见文末 ([跳转](#中文版本)).*

## Overview

This is the first comprehensive survey of **world models** (300+ references, maintained at `github.com/tsinghua-fib-lab/World-Model`), written in response to the 2024 debate over whether multimodal LLMs (GPT-4) and video generators (Sora) qualify as world models. Its organizing claim: the definition of a world model is split between two perspectives — **understanding the world** (Ha & Schmidhuber's line: abstract the external world into internal representations) and **predicting the future** (LeCun's line: envision possible future states to guide decisions). The survey therefore sorts the entire field into two primary functions:

1. **Implicit representation of the external world** — learn latent variables / internalize world knowledge to support decision-making (Section 3 of the paper).
2. **Future prediction of the physical world** — generate future states, from video prediction to embodied interactive environments (Section 4).

…plus a tour of four application domains (generative games, embodied intelligence/robotics, urban intelligence/autonomous driving, societal intelligence/social simulacra) and a set of open problems. The shared consensus definition it lands on: a world model must **understand the dynamics of the world and compute the next state (with some guarantee)**, enabling longer-horizon extrapolation and downstream planning.

## Lineage: how the concept evolved

- **1943 — Mental models** (Kenneth Craik, *The Nature of Explanation*): "the mind constructs small-scale models of reality" to predict events. Formalized by Johnson-Laird (1983): reasoning = constructing and manipulating finite internal models that preserve structural relationships.
- **1960s — Frames** (Minsky): structured knowledge representations of the world.
- **Model-based RL**: the world model = the environment's transition dynamics `M` (plus reward `R`) in the MDP tuple `(S, A, M, R, γ)`; early versions tabular or simple parametric functions.
- **2018 — Recurrent World Model** (Ha & Schmidhuber): revived the term with a VAE + RNN latent model the agent can "dream" in; followed by DeepMind's **Dreamer** series.
- **2022 — JEPA** (LeCun's *A Path Towards Autonomous Machine Intelligence*): predict **abstract representations in latent space, not pixels**; paired with the dual-system view — System 1 reacts instinctively without the world model, System 2 simulates futures with it.
- **2023+ — LLMs / video generation / interactive 3D**: LLMs absorb world knowledge from text; Sora-class video generators explicitly simulate future visual evolution; interactive 3D scene generators ([WonderWorld](wonderworld.md), [Matrix-3D](matrix-3d.md), [HunyuanWorld](hunyuanworld-1.md)) build explorable worlds.

## Category 1 — Implicit representation of the external world

### World models in model-based RL

- **Learning the model**: one-step MSE on transitions, or probabilistic ensembles capturing aleatoric uncertainty (Chua et al.); for high-dimensional input, learn latent dynamics — DreamerV3 solves 150+ tasks (incl. Minecraft diamond collection) with fixed hyperparameters via robust normalization/balancing; transformer next-token variants and large multi-task world models (PWM) follow.
- **Planning with the model**: **MPC** (sample/optimize an action sequence over horizon τ, execute first action, replan — e.g. TD-MPC2 plans in the latent space of a learned model) and **MCTS** (AlphaGo/AlphaGo Zero; value-prediction networks extend it to learned models).
- A notable theoretical result (Richens et al.): **any agent that generalizes to multi-step goal-directed tasks must have learned a predictive model of its environment** — the world model can be shown to emerge from the policy itself.

### Language-backbone world models

- **Direct action generation**: LLM/MLLM outputs actions (multi-expert discussion for navigation, omni-graphs of local space, imaginative assistants); web agents augmented with world models that predict action outcomes to avoid irreversible mistakes (WMA), or with parametric World Knowledge Models providing prior-global + dynamic-local knowledge (WKM).
- **Modular usage**: LLM as world-model *component* paired with external planners/verifiers — GPT-4 distilled into PDDL domain descriptions + off-the-shelf planners (Guan et al.); MCTS over a VirtualHome simulator; Dynalang (multimodal world model, act from imagined rollouts); RAFA (reasoning as Bayesian-adaptive MDP planning); WebDreamer and WorldCoder (world model = an editable Python program).

### World knowledge inside LLMs

Three scopes, with consistently found *gaps*:

1. **Global physical world**: LLMs genuinely learn linear representations of space/time ("spatial/temporal neurons" in Llama2 — Gurnee & Tegmark); GeoLLM extracts geospatial knowledge via address prompts. But urban knowledge is **coarse and inaccurate** (CityGPT/CityBench line of work).
2. **Local physical world**: cognitive-map analogues — visual predictive coding builds metric spatial maps from pixels (Gornet & Thomson, Minecraft); yet benchmarks (Thinking in Space, Spatial457, WM-ABench) show **substantial gaps even for simple local environments**.
3. **Human society**: Theory of Mind — GPT-4 passes many ToM tasks but fails at faux-pas detection; scaffolding like COKE (knowledge-graph cognitive chains) and SimToM (two-stage prompting) improves it.

## Category 2 — Future prediction of the physical world

### Video generation as world models

Sora (minute-long, temporally coherent video) is the archetype — and the survey is explicit about its limits: **weak causal reasoning** (passively generates, can't predict how actions change events) and **inconsistent physics** (fluids, forces, light). The capability checklist that separates a *video world model* from a video generator:

- **Long-term prediction** (NUWA-XL, LWM, StreamingT2V; GAIA-1 for driving)
- **Multi-modal integration** (text + image + action: 3D-VLA, Pandora)
- **Interactivity / controllability** (Genie, UniSim, iVideoGPT, Aether's camera-trajectory actions, Yume, NWM)
- **Diverse environments** (WorldDreamer, MUVO)

Base models (OpenSora, CogVideoX, Wan) provide the visual substrate; **Cosmos** targets physical-law adherence via pretraining on real physics video; **Genie 2/3** push action-conditioned interactive generation, Genie 3 in real time.

### Embodied environments

The field is shifting from **static, current** environments to **dynamic, predicted** ones:

- **Indoor**: AI2-THOR → Matterport3D → Habitat → iGibson (lidar) → AVLEN (audio) → GRUtopia (NPCs/social) → LLM-generated arbitrary scenes (ProcTHOR, Holodeck, AnyHome, LEGENT).
- **Outdoor**: MetaUrban (asset-retrieval cities), UrbanWorld (generative urban spaces), MineDOJO (procedural sandbox).
- **Dynamic**: generative first-person simulators — UniSim (action/text/camera-conditioned robot video), Pandora (general free-text actions), AVID (action-conditioned diffusion), Streetscapes (autoregressive urban video). A physics-infusion trend adds constraints: Aether (camera trajectories → RGB-D), TesserAct (normal maps), Roboscape (depth + keypoint dynamics), Deepverse (geometric feedback across timesteps).

## Application domains

- **Game intelligence**: three capability axes — *interactivity* (GameNGen runs neural DOOM at 20fps; Matrix-Game, 17B params, fine-grained keyboard/mouse control), *consistency* (MineWorld's visual-action autoregressive transformer with parallel decoding; WHAM persists user edits), *generalization* (GameFactory's scene-generalizable action control; "generative infinite games").
- **Embodied intelligence**: prediction serves three roles — **data engine** (DreamGen neural trajectories, Roboscape physics-plausible synthetic data, EVAC failure-trajectory augmentation for VLA training), **action guidance from imagined futures** ([UniPi](../robotics-vla/unipi.md), GR-2, VPP, Vidar, and [V-JEPA 2](../robotics-vla/v-jepa-2.md) doing latent-space MPC), and **policy evaluation** (IRASim — world-model rollouts correlate with real evaluations). Sim-to-real: DayDreamer learns locomotion on real robots in hours; SWIM generalizes from human video + <30 min of real interaction.
- **Urban intelligence**: driving maps cleanly onto the taxonomy — perception + prediction = implicit representation (PointNet → BEVFormer → MLLM-based TOKEN/OmniDrive), world simulators = future prediction (GAIA-1, DriveDreamer, Drive-WM with closed-loop planning, Vista; occupancy-space OccWorld/OccSora; lidar-space Copilot4D). Plus autonomous logistics (NWM, AirScape for low-altitude aerial) and urban analytics (CityGPT, AgentMove, GPS-to-Image).
- **Societal intelligence**: LLM-agent **social simulacra** play two roles — explicit world models *mirroring* society (Generative Agents/AI Town, S3 information diffusion, EconAgent macroeconomics, Project Sid, AgentSociety/OASIS/SocioVerse at 10³–10⁶-agent scale) and hosts for agents' *implicit* world models (Agent-Pro's belief formation, GovSim's collective resource cognition).

**Functional split** (Section 5.5): world models act either as **cloud-based environments** (video-generation systems serving as data engine, RL environment, or policy evaluator) or as **edge-side agent brains** (latent-space state compression for on-device planning — V-JEPA 2's MPC — or two-stage video→inverse-dynamics pipelines).

## Open problems (Section 6)

1. **Physical rules & counterfactuals**: evidence that data-driven scaling alone doesn't recover physical law — scaled diffusion video models are perfect in-distribution but break on OOD/combinatorial tests ("case-based, not rule-based" — Kang et al.); Physics-IQ shows realism decoupled from physical understanding. Hybrid "hard+soft" approaches (Genesis's universal physics engine, PhysGen's rigid-body simulator + diffusion refiner, PDE-residual physics-informed diffusion) are the proposed remedy.
2. **Social dimension**: realistic human behavior simulation and scalable (non-human) evaluation of it remain open.
3. **Benchmarks**: no canonical task; emerging suites include WorldSimBench, WorldScore, VBench-2.0 (physics/commonsense as axes), PhysBench, Physics-IQ, T2VPhysBench, EAI, EWMBench, WPE.
4. **Sim-to-real for embodied intelligence**: self-reinforcing loops between generative world models and embodied agents.
5. **Simulation efficiency**: autoregressive generation is the bottleneck; big-small model collaboration, distillation, LLM-request scheduling, and learned surrogates (GNN physics approximators).
6. **Ethics & safety**: training-data privacy (GDPR), adversarial simulation of harmful scenarios, and accountability/watermarking of hyper-realistic generated content.

## Significance for this wiki

This survey supplies the **taxonomy that organizes several existing articles**: V-JEPA 2 is the canonical *implicit-representation, latent-space* world model (the survey cites it as the edge-side-brain exemplar); UniPi and DreamZero are *future-prediction* video world models used for action guidance; CWM is the same `s_{t+1} = f(s_t, a_t)` abstraction instantiated on program state. Its central tension — pixel-generative prediction vs. latent-space representation — is exactly the axis along which [V-JEPA 2 vs. DreamZero](../robotics-vla/dreamzero-world-action-models.md) disagree.

## See Also

- [V-JEPA 2 / V-JEPA 2-AC](../robotics-vla/v-jepa-2.md) — the survey's edge-side exemplar of a latent-space world model (JEPA line, Section 2.1); predicts in representation space and plans via MPC.
- [DreamZero / World Action Models](../robotics-vla/dreamzero-world-action-models.md) — generative counterpoint in the "future prediction" category; jointly generates video + action.
- [UniPi](../robotics-vla/unipi.md) — text-guided video generation as policy; cited in the survey's embodied-intelligence section as action guidance via imagined futures.
- [Code World Model (CWM)](../deep-learning/cwm-code-world-model.md) — world model over program/agent-environment state rather than visual state; the survey's "world model in decision-making" framing applied to code.
- [RT-2](../robotics-vla/rt-2.md) / [OpenVLA](../robotics-vla/openvla.md) — action-token VLAs; the survey's embodied section contextualizes the video-world-model alternative (GR-2, V-JEPA 2, DreamGen) to this paradigm.
- [WorldPlay](worldplay.md) — Tencent Hunyuan's real-time interactive world model (24 FPS @ 720p with long-term geometric consistency); a concrete 2025–26 answer to the survey's simulation-efficiency open problem and its game-intelligence interactivity/consistency axes.
- [WonderWorld](wonderworld.md) — the survey's representative "interactive 3D environment" work (ref [304]): explicit single-image 3D scene generation with layered Gaussian surfels.
- [Matrix-3D](matrix-3d.md) — panoramic video diffusion + 3DGS reconstruction for omnidirectional explorable worlds (survey ref [298]).
- [HunyuanWorld 1.0](hunyuanworld-1.md) — semantically layered 3D mesh worlds from panoramic proxies (survey ref [248]).
- [Voyager](voyager.md) — the hybrid middle ground: video diffusion anchored by an explicit, growing 3D point-cloud cache.

---

# 中文版本

# 世界模型——理解世界还是预测未来（清华综述）

> 来源：Ding、Zhang、Shang、Feng 等人（清华大学 BNRist / FIB-Lab），2024-11-21（arXiv:2411.14499；本文 PDF 为 v4 修订版，2025-12-10）
> 原始资料：[Understanding World or Predicting Future? A Comprehensive Survey of World Models](../../raw/world-models/2024-11-21-world-models-survey-understanding-or-predicting-future.md)

## 概述

这是**世界模型**领域的第一篇系统性综述（300+ 篇参考文献，配套维护 `github.com/tsinghua-fib-lab/World-Model`），写作背景是 2024 年围绕多模态大模型（GPT-4）与视频生成模型（Sora）是否算世界模型的争论。其组织主线是：世界模型的定义分裂为两种视角——**理解世界**（Ha & Schmidhuber 一脉：将外部世界抽象为内部表征）与**预测未来**（LeCun 一脉：设想可能的未来状态以指导决策）。综述据此把整个领域归为两大功能：

1. **外部世界的隐式表征**——学习潜变量 / 内化世界知识以支撑决策（论文第 3 节）。
2. **物理世界的未来预测**——生成未来状态，从视频预测到具身交互环境（第 4 节）。

外加四个应用域（生成式游戏、具身智能/机器人、城市智能/自动驾驶、社会智能/社会模拟）与若干开放问题。综述最终落到共识定义：世界模型必须**理解世界的动态并（以某种保证）计算下一状态**，从而支持更长时域的外推与下游规划。

## 概念谱系

- **1943 心智模型**（Craik）："心智构建现实的小尺度模型"以预测事件；Johnson-Laird（1983）形式化：推理 = 构建并操纵保持结构关系的有限内部模型。
- **1960 年代框架系统**（Minsky）：结构化的世界知识表征。
- **基于模型的强化学习（MBRL）**：世界模型 = MDP 五元组 `(S, A, M, R, γ)` 中的转移动力学 `M`（及奖励 `R`）。
- **2018 循环世界模型**（Ha & Schmidhuber）：VAE + RNN 潜模型让智能体"做梦"，复兴了该术语；随后是 DeepMind 的 **Dreamer** 系列。
- **2022 JEPA**（LeCun）：在**潜空间预测抽象表征而非像素**；配合双系统观点——系统 1 不经世界模型直觉反应，系统 2 用世界模型模拟未来。
- **2023+**：LLM 从文本吸收世界知识；Sora 类视频生成显式模拟未来视觉演化；交互式 3D 场景生成（[WonderWorld](wonderworld.md)、[Matrix-3D](matrix-3d.md)、[HunyuanWorld](hunyuanworld-1.md)）构建可探索世界。

## 类别一——外部世界的隐式表征

### 基于模型强化学习中的世界模型

- **模型学习**：单步转移的 MSE，或建模偶然不确定性的概率集成（Chua 等）；高维输入下学习潜动力学——DreamerV3 以固定超参解决 150+ 任务（含 Minecraft 挖钻石）；Transformer 下一 token 变体与大型多任务世界模型（PWM）相继出现。
- **用模型规划**：**MPC**（在时域 τ 上采样/优化动作序列，执行首动作后重规划——TD-MPC2 在所学模型的潜空间中规划）与 **MCTS**（AlphaGo 系列；值预测网络将其扩展到学到的模型上）。
- 一个重要理论结果（Richens 等）：**任何能泛化到多步目标导向任务的智能体必然已学到环境的预测模型**——世界模型可从策略本身涌现。

### 语言骨干的世界模型

- **直接动作生成**：LLM/MLLM 直接输出动作（多专家讨论导航、局部空间全图、想象助手）；为网页智能体加入预测动作后果的世界模型以避免不可逆错误（WMA），或提供先验全局 + 动态局部知识的参数化世界知识模型（WKM）。
- **模块化使用**：LLM 作为世界模型*组件*配合外部规划器/验证器——GPT-4 蒸馏出 PDDL 领域描述 + 现成规划器（Guan 等）；VirtualHome 模拟器上的 MCTS；Dynalang（多模态世界模型，从想象 rollout 中学动作）；RAFA（推理即贝叶斯自适应 MDP 规划）；WebDreamer 与 WorldCoder（世界模型 = 可编辑的 Python 程序）。

### LLM 中的世界知识

三个范围，且均被发现存在明显*缺口*：

1. **全球物理世界**：LLM 确实学到时空的线性表征（Llama2 中的"空间/时间神经元"——Gurnee & Tegmark）；GeoLLM 用地址文本提示提取地理空间知识。但城市知识**粗糙且不准**（CityGPT/CityBench 系列）。
2. **局部物理世界**：认知地图类比——视觉预测编码从像素构建度量空间地图（Gornet & Thomson，Minecraft）；但基准（Thinking in Space、Spatial457、WM-ABench）显示**即使简单局部环境也有巨大差距**。
3. **人类社会**：心智理论（ToM）——GPT-4 通过多数 ToM 任务但识别失言（faux pas）失败；COKE（知识图谱认知链）与 SimToM（两阶段提示）等脚手架有所改进。

## 类别二——物理世界的未来预测

### 视频生成作为世界模型

Sora（分钟级、时序连贯视频）是原型——综述明确指出其局限：**因果推理弱**（被动生成，无法预测动作如何改变事件）与**物理不一致**（流体、受力、光照）。区分*视频世界模型*与普通视频生成模型的能力清单：

- **长程预测**（NUWA-XL、LWM、StreamingT2V；驾驶领域的 GAIA-1）
- **多模态融合**（文本 + 图像 + 动作：3D-VLA、Pandora）
- **交互性/可控性**（Genie、UniSim、iVideoGPT、Aether 的相机轨迹动作、Yume、NWM）
- **多样环境**（WorldDreamer、MUVO）

基座模型（OpenSora、CogVideoX、Wan）提供视觉底座；**Cosmos** 通过在真实物理视频上预训练追求物理规律遵循；**Genie 2/3** 推进动作条件交互生成，Genie 3 可实时交互。

### 具身环境

领域正从**静态、当下**的环境转向**动态、预测性**的环境：

- **室内**：AI2-THOR → Matterport3D → Habitat → iGibson（激光雷达）→ AVLEN（音频）→ GRUtopia（NPC 社交）→ LLM 生成任意场景（ProcTHOR、Holodeck、AnyHome、LEGENT）。
- **室外**：MetaUrban（资产检索式城市）、UrbanWorld（生成式城市空间）、MineDOJO（程序化沙盒）。
- **动态**：生成式第一人称模拟器——UniSim（动作/文本/相机条件的机器人视频）、Pandora（通用自由文本动作）、AVID（动作条件扩散）、Streetscapes（自回归城市视频）。物理注入趋势增加约束：Aether（相机轨迹 → RGB-D）、TesserAct（法线图）、Roboscape（深度 + 关键点动力学）、Deepverse（跨时间步几何反馈）。

## 应用域

- **游戏智能**：三条能力轴——*交互性*（GameNGen 以 20fps 运行神经版 DOOM；Matrix-Game，170 亿参数，精细键鼠控制）、*一致性*（MineWorld 的视觉-动作自回归 Transformer + 并行解码；WHAM 保持用户修改）、*泛化*（GameFactory 的场景泛化动作控制；"生成式无限游戏"）。
- **具身智能**：预测承担三种角色——**数据引擎**（DreamGen 神经轨迹、Roboscape 物理合理的合成数据、EVAC 失败轨迹增广，用于 VLA 训练）、**以想象未来引导动作**（[UniPi](../robotics-vla/unipi.md)、GR-2、VPP、Vidar，以及做潜空间 MPC 的 [V-JEPA 2](../robotics-vla/v-jepa-2.md)）、**策略评估**（IRASim——世界模型内的评估与真实评估高度相关）。sim-to-real：DayDreamer 让机器人在真实世界数小时内学会运动；SWIM 从人类视频 + <30 分钟真实交互泛化。
- **城市智能**：自动驾驶与该分类法干净对应——感知 + 预测 = 隐式表征（PointNet → BEVFormer → 基于 MLLM 的 TOKEN/OmniDrive），世界模拟器 = 未来预测（GAIA-1、DriveDreamer、带闭环规划的 Drive-WM、Vista；占据栅格空间的 OccWorld/OccSora；激光雷达空间的 Copilot4D）。另有自动物流（NWM、面向低空飞行器的 AirScape）与城市分析（CityGPT、AgentMove、GPS-to-Image）。
- **社会智能**：LLM 智能体**社会模拟**扮演两种角色——*镜像*社会的显式世界模型（Generative Agents/AI Town、S3 信息扩散、EconAgent 宏观经济、Project Sid、千到百万智能体规模的 AgentSociety/OASIS/SocioVerse），以及智能体*隐式*世界模型的宿主（Agent-Pro 的信念形成、GovSim 的集体资源认知）。

**功能二分**（第 5.5 节）：世界模型或作为**云端环境**（视频生成系统充当数据引擎、RL 环境或策略评估器），或作为**端侧智能体大脑**（潜空间状态压缩用于端上规划——V-JEPA 2 的 MPC——或视频→逆动力学两阶段管线）。

## 开放问题（第 6 节）

1. **物理规律与反事实**：证据表明纯数据驱动扩展无法恢复物理规律——扩展后的扩散视频模型分布内完美但在 OOD/组合测试上崩溃（"基于案例而非基于规则"——Kang 等）；Physics-IQ 显示真实感与物理理解解耦。"硬+软"混合方案（Genesis 通用物理引擎、PhysGen 刚体模拟器 + 扩散精修、PDE 残差的物理信息扩散）是提出的补救路径。
2. **社会维度**：逼真人类行为模拟及其可扩展（非人工）评估仍开放。
3. **基准**：无公认任务；新兴套件包括 WorldSimBench、WorldScore、VBench-2.0（物理/常识为独立维度）、PhysBench、Physics-IQ、T2VPhysBench、EAI、EWMBench、WPE。
4. **具身智能的 sim-to-real**：生成式世界模型与具身智能体之间的自增强闭环。
5. **模拟效率**：自回归生成是瓶颈；大小模型协作、蒸馏、LLM 请求调度、学习型代理模型（GNN 物理近似）。
6. **伦理与安全**：训练数据隐私（GDPR）、对抗性模拟有害场景、超写实生成内容的问责/水印。

## 对本知识库的意义

本综述提供了**组织多篇现有文章的分类框架**：V-JEPA 2 是*隐式表征、潜空间*世界模型的范例（综述将其引为端侧大脑代表）；UniPi 与 DreamZero 是用于动作引导的*未来预测*视频世界模型；CWM 是把同样的 `s_{t+1} = f(s_t, a_t)` 抽象实例化到程序状态上。其核心张力——像素级生成式预测 vs. 潜空间表征——正是 [V-JEPA 2 与 DreamZero](../robotics-vla/dreamzero-world-action-models.md) 分歧所在的轴。

## 参见

- [V-JEPA 2 / V-JEPA 2-AC](../robotics-vla/v-jepa-2.md) —— 综述引为端侧 exemplar 的潜空间世界模型（JEPA 一脉，第 2.1 节）；在表征空间预测、以 MPC 规划。
- [DreamZero / 世界动作模型](../robotics-vla/dreamzero-world-action-models.md) —— "未来预测"类别中的生成式对照；联合生成视频 + 动作。
- [UniPi](../robotics-vla/unipi.md) —— 文本引导视频生成即策略；综述具身智能章节引其为以想象未来引导动作的代表。
- [Code World Model (CWM)](../deep-learning/cwm-code-world-model.md) —— 关于程序/智能体-环境状态而非视觉状态的世界模型；综述"决策中的世界模型"框架在代码领域的应用。
- [RT-2](../robotics-vla/rt-2.md) / [OpenVLA](../robotics-vla/openvla.md) —— 动作 token 型 VLA；综述具身章节将视频世界模型路线（GR-2、V-JEPA 2、DreamGen）定位为该范式的替代。
- [WorldPlay](worldplay.md) —— 腾讯混元的实时交互式世界模型（720p 24 FPS + 长期几何一致性）；是对综述模拟效率开放问题及游戏智能交互性/一致性轴的 2025–26 年具体回应。
- [WonderWorld](wonderworld.md) —— 综述"交互式 3D 环境"代表工作（ref [304]）：基于分层 Gaussian surfels 的单图显式 3D 场景生成。
- [Matrix-3D](matrix-3d.md) —— 全景视频扩散 + 3DGS 重建的全向可探索世界生成（综述 ref [298]）。
- [HunyuanWorld 1.0](hunyuanworld-1.md) —— 以全景图为世界代理、语义分层 3D mesh 的世界生成（综述 ref [248]）。
- [Voyager](voyager.md) —— 混合中间路线：视频扩散 + 显式增长的 3D 点云缓存锚定一致性。
