# V-JEPA 2 / V-JEPA 2-AC (Self-Supervised Video World Models)

> Sources: Assran, Bardes, Fan, Garrido et al. (FAIR at Meta; Mila), 2025-06-11 (arXiv:2506.09985)
> Raw: [V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning](../../raw/robotics-vla/2025-06-11-v-jepa-2-self-supervised-video-world-models.md)
> Updated: 2026-08-12

*English below; 中文版见文末 ([跳转](#中文版本)).*

## Overview

**V-JEPA 2** (FAIR at Meta, 2025) is a self-supervised video **world model** trained to predict in a *learned representation space* rather than in pixels. It is the video instantiation of LeCun's **Joint-Embedding Predictive Architecture (JEPA)**. The work has two stages: (1) **V-JEPA 2** — action-free pretraining on >1M hours of internet video, yielding SOTA video *understanding* and *prediction*; and (2) **V-JEPA 2-AC** — a small action-conditioned predictor post-trained on <62 hours of *unlabeled* robot video, enabling **zero-shot planning** for real Franka-arm manipulation via model-predictive control, with **no task-specific training, no reward, and no data from the deployment labs**.

Its central bet: a world model should be learned **largely by observation**, and should predict the *predictable* structure of a scene (where an object will go) while **ignoring unpredictable pixel detail** (every blade of grass). This is what separates JEPA from generative video world models — and what makes planning with it ~15× faster (see [UniPi](unipi.md) and the Cosmos comparison below).

## The JEPA idea: predict in representation space, not pixels

The pretraining objective is **mask-denoising in representation space**. A video is patchified into tubelets (2×16×16); some patches are dropped. An encoder `Eθ` encodes the visible patches, a predictor `Pϕ` fills in the masked ones, and the prediction is regressed against the output of an **EMA "teacher" encoder** with an L1 loss and stop-gradient:

> minimize ‖Pϕ(Δy, Eθ(x)) − sg(Eθ(y))‖₁ — loss applied only to masked patches.

Because targets are *embeddings* (not pixels), the model is free to discard high-entropy detail that pixel-reconstruction objectives waste capacity on. This is the key conceptual contrast with generative world models like Cosmos and the video planner in [UniPi](unipi.md), which make pixel-level predictions and therefore emphasize visual fidelity over plan quality.

### Four scaling ingredients

Scaling the original V-JEPA recipe gives a cumulative **+4.0 pts** average accuracy (over a ViT-L/16 baseline, across 6 image/video classification tasks → **88.2%**):
1. **Data**: 2M → 22M videos (VideoMix22M).
2. **Model**: encoder 300M → >1B params (ViT-L → ViT-g).
3. **Longer training**: warmup-constant-decay LR schedule, 90K → 252K iterations.
4. **Higher resolution**: progressive spatial (256→384) and temporal (16→64 frame) scaling during the decay phase.

Architecturally, encoder and predictor are ViTs using **3D-RoPE** (rotary position embedding split across temporal/height/width), which stabilizes training at the largest scale. This is a direct heir of [the Transformer architecture](../deep-learning/transformer-architecture.md); the scaling story is a textbook instance of [the Bitter Lesson](../deep-learning/the-bitter-lesson.md) (general SSL objective + compute + internet-scale data beats task-specific models).

## V-JEPA 2-AC: adding actions for control

After pretraining, the **encoder is frozen** and only a new **action-conditioned predictor** is trained on ~62h of unlabeled Droid video (7-DoF Franka + gripper). "Unlabeled" means no reward, no task label, no success flag — just raw video plus the 7D end-effector state (position, orientation, gripper). Actions are the frame-to-frame *change* in end-effector state.

- **Predictor**: ~300M-param transformer (24 layers, 16 heads, 1024 hidden), with a **block-causal attention** pattern — each patch at time *t* attends to actions, end-effector states, and patches from the current and prior timesteps. It autoregressively predicts the *representation* of the next frame.
- **Training losses**: teacher-forcing L1 (next-frame rep) **+ a 2-step rollout loss** to curb autoregressive error accumulation.

## Planning: energy minimization via MPC

Control is **planning**, not a learned feed-forward policy. Given a goal *image*, encode current and goal frames; optimize an action sequence over a horizon by minimizing a **goal-conditioned energy** — the L1 distance between the world model's *imagined* future representation and the goal representation:

> E(â₁:T) = ‖P(â₁:T; sₖ, zₖ) − z_g‖₁

Optimization uses the **Cross-Entropy Method** (sample actions from Gaussians, keep top-k, refit, iterate). Only the first action is executed, then re-plan (receding horizon). The learned energy landscape is smooth and locally convex near the true action, which makes this tractable.

## Key results

- **Understanding**: 77.3 top-1 on Something-Something v2 (fine-grained motion).
- **Prediction**: 39.7 recall-at-5 on Epic-Kitchens-100 action anticipation — SOTA, **+44% relative** over prior best.
- **Video QA**: aligning the (language-free) encoder with an 8B LLM gives SOTA at the 8B scale (PerceptionTest 84.0, TempCompass 76.9, etc.) — notable because conventional wisdom held that a video encoder pretrained *without* language couldn't be aligned post-hoc.
- **Zero-shot manipulation** (Franka in 2 unseen labs, monocular RGB, avg of 10 trials/lab): V-JEPA 2-AC is best across all skills, e.g. Grasp-Cup **65%** vs Octo's 15%, Pick-&-Place-Cup **80%** vs 15%, Pick-&-Place-Box **65%** vs 10%. Reach is saturated at 100% for both.
- **Planning speed vs Cosmos** (a latent-diffusion video-gen world model, same CEM planner, single RTX 4090): Cosmos needs **4 min/action** (a full pick-&-place > 1 hour); V-JEPA 2-AC needs **16 sec/action** with higher success — concrete evidence that latent-space prediction makes planning practical where pixel generation does not.

## Significance & limitations

V-JEPA 2 is the flagship demonstration that **latent-space (non-generative) world models** can do real zero-shot robot planning, positioning JEPA as a third paradigm distinct from action-token VLAs ([RT-2](rt-2.md), [OpenVLA](openvla.md)) and generative video policies ([UniPi](unipi.md), [DreamZero](dreamzero-world-action-models.md)). VLAs inherit *semantic* priors but plan nothing at test time; generative world models predict pixels and are expensive to plan with; V-JEPA 2-AC plans cheaply in representation space.

Limitations: **image-goal** specification (not language); **camera-position sensitivity** (no calibration, must infer the action axis from monocular RGB, hand-tuned in practice); and **short-horizon** planning only (autoregressive rollout error accumulates and the action search space grows exponentially with horizon).

## See Also

- [DreamZero / World Action Models](dreamzero-world-action-models.md) — the *generative* counterpoint: explicitly contrasts itself with "latent-space world models (JEPA, V-JEPA 2, Dreamer)," arguing they need goal-conditioned planning/search at test time (exactly the CEM/MPC loop here) whereas a WAM generates pixel futures *jointly* with actions end-to-end. V-JEPA 2 is the data point DreamZero positions against.
- [UniPi](unipi.md) — generative video-as-policy that plans in pixel space; V-JEPA 2's latent prediction is the efficiency argument against this class (16s vs 4min planning).
- [RT-2](rt-2.md) / [OpenVLA](openvla.md) — action-token VLAs trained by behavior cloning; V-JEPA 2-AC beats the Octo BC baseline and plans rather than emitting actions directly.
- [The Transformer Architecture](../deep-learning/transformer-architecture.md) — ViT encoder/predictor, 3D-RoPE, block-causal attention.
- [The Bitter Lesson](../deep-learning/the-bitter-lesson.md) — scaling a general SSL objective on internet-scale video beats task-specific anticipation/understanding models.
- [Code World Model (CWM)](../deep-learning/cwm-code-world-model.md) — a different sense of "world model": CWM learns a transition function over *program/agent-environment state* (Python locals, shell responses), not latent video. Shared `s_{t+1} = f(s_t, a_t)` abstraction, very different state/action spaces.
- [World Models — Understanding the World or Predicting the Future (Tsinghua Survey)](../world-models/world-models.md) — the field-wide taxonomy; V-JEPA 2 is the survey's exemplar of the *implicit-representation* branch (JEPA line) and of world models as edge-side agent brains planning via MPC.

---

# 中文版本

# V-JEPA 2 / V-JEPA 2-AC（自监督视频世界模型）

> 来源：Assran、Bardes、Fan、Garrido 等人（FAIR at Meta；Mila），2025-06-11（arXiv:2506.09985）
> 原始资料：[V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning](../../raw/robotics-vla/2025-06-11-v-jepa-2-self-supervised-video-world-models.md)

## 概述

**V-JEPA 2**（FAIR at Meta，2025）是一个自监督视频**世界模型**，它在*学习到的表征空间*而非像素空间中进行预测。它是 LeCun 的**联合嵌入预测架构（JEPA）**在视频上的实例。工作分两阶段：(1) **V-JEPA 2**——在 >100 万小时互联网视频上进行无动作（action-free）预训练，获得 SOTA 的视频*理解*与*预测*能力；(2) **V-JEPA 2-AC**——在 <62 小时*无标注*机器人视频上后训练一个小型动作条件预测器，借助模型预测控制（MPC）实现真实 Franka 机械臂操作的**零样本规划**，且**无需任务专属训练、无奖励、不使用部署实验室的任何数据**。

其核心赌注是：世界模型应**主要通过观察**习得，并应预测场景中*可预测*的结构（物体将移动到哪里），同时**忽略不可预测的像素细节**（草地上每一片叶子）。这正是 JEPA 区别于生成式视频世界模型之处——也是用它规划比生成式方法快约 15 倍的原因（见 [UniPi](unipi.md) 与下文 Cosmos 对比）。

## JEPA 的核心：在表征空间而非像素空间预测

预训练目标是**表征空间中的掩码去噪**。视频被切成 tubelet（2×16×16）并随机丢弃部分 patch；编码器 `Eθ` 编码可见 patch，预测器 `Pϕ` 补全被掩码部分，并用 L1 损失 + 停止梯度对齐一个 **EMA"教师"编码器**的输出：

> minimize ‖Pϕ(Δy, Eθ(x)) − sg(Eθ(y))‖₁ —— 损失仅作用于被掩码的 patch。

由于目标是*嵌入*而非像素，模型可以丢弃像素重建目标会浪费容量去拟合的高熵细节。这是与 Cosmos 及 [UniPi](unipi.md) 中视频规划器等生成式世界模型的关键概念差异——后者做像素级预测，因而强调视觉保真度而非规划质量。

### 四个扩展要素

扩展原始 V-JEPA 配方带来累计 **+4.0 分**平均精度（相对 ViT-L/16 基线，跨 6 个图像/视频分类任务 → **88.2%**）：
1. **数据**：200 万 → 2200 万视频（VideoMix22M）。
2. **模型**：编码器 3 亿 → 超 10 亿参数（ViT-L → ViT-g）。
3. **更长训练**：warmup-constant-decay 学习率调度，9 万 → 25.2 万次迭代。
4. **更高分辨率**：在衰减阶段渐进提升空间（256→384）与时间（16→64 帧）分辨率。

架构上，编码器与预测器均为 ViT，使用 **3D-RoPE**（旋转位置编码按时间/高/宽三段拆分），在最大规模下稳定训练。这是 [Transformer 架构](../deep-learning/transformer-architecture.md) 的直接继承；其扩展故事是 [苦涩的教训](../deep-learning/the-bitter-lesson.md) 的教科书式体现（通用 SSL 目标 + 算力 + 互联网规模数据胜过任务专属模型）。

## V-JEPA 2-AC：加入动作以实现控制

预训练后**冻结编码器**，仅在约 62 小时无标注 Droid 视频（7-DoF Franka + 夹爪）上训练一个新的**动作条件预测器**。"无标注"指没有奖励、任务标签或成功标志——只有原始视频加 7 维末端执行器状态（位置、姿态、夹爪）。动作即相邻帧之间末端执行器状态的*变化量*。

- **预测器**：约 3 亿参数 Transformer（24 层、16 头、1024 隐藏维），采用**块因果（block-causal）注意力**——时刻 *t* 的每个 patch 可注意到当前及之前时刻的动作、末端状态与 patch。它自回归地预测下一帧的*表征*。
- **训练损失**：教师强制 L1（预测下一帧表征）**+ 两步 rollout 损失**，以抑制自回归误差累积。

## 规划：经由 MPC 的能量最小化

控制即**规划**，而非学习一个前馈策略。给定目标*图像*，编码当前帧与目标帧；通过最小化**目标条件能量**——世界模型*想象*的未来表征与目标表征之间的 L1 距离——在一个时域上优化动作序列：

> E(â₁:T) = ‖P(â₁:T; sₖ, zₖ) − z_g‖₁

优化使用**交叉熵方法（CEM）**（从高斯采样动作，保留 top-k，重新拟合，迭代）。只执行第一个动作，然后重新规划（滚动时域）。学到的能量曲面在真实动作附近平滑且局部凸，使该过程可行。

## 关键结果

- **理解**：Something-Something v2 上 77.3 top-1（细粒度运动）。
- **预测**：Epic-Kitchens-100 动作预判 39.7 recall-at-5——SOTA，相对此前最佳 **+44%**。
- **视频问答**：将（无语言的）编码器与 8B LLM 对齐，在 8B 规模达到 SOTA（PerceptionTest 84.0、TempCompass 76.9 等）——值得注意，因为传统观点认为无语言监督预训练的视频编码器无法事后对齐。
- **零样本操作**（2 个未见实验室的 Franka，单目 RGB，每实验室 10 次试验取平均）：V-JEPA 2-AC 在所有技能上最优，例如抓杯 **65%** vs Octo 的 15%、拾放杯 **80%** vs 15%、拾放盒 **65%** vs 10%。Reach 两者均为 100%。
- **规划速度对比 Cosmos**（一个潜在扩散视频生成世界模型，同样的 CEM 规划器，单张 RTX 4090）：Cosmos 需 **4 分钟/动作**（一次完整拾放 >1 小时）；V-JEPA 2-AC 仅需 **16 秒/动作**且成功率更高——这是潜空间预测使规划切实可行、而像素生成不可行的有力证据。

## 意义与局限

V-JEPA 2 是**潜空间（非生成式）世界模型**能进行真实零样本机器人规划的旗舰演示，将 JEPA 定位为区别于动作 token 型 VLA（[RT-2](rt-2.md)、[OpenVLA](openvla.md)）和生成式视频策略（[UniPi](unipi.md)、[DreamZero](dreamzero-world-action-models.md)）的第三种范式。VLA 继承*语义*先验但在测试时不做规划；生成式世界模型预测像素、规划昂贵；V-JEPA 2-AC 在表征空间中廉价规划。

局限：以**图像目标**指定任务（非语言）；**相机位置敏感**（无标定，须从单目 RGB 推断动作坐标轴，实践中需手动调位）；以及仅支持**短时域**规划（自回归 rollout 误差累积，且动作搜索空间随时域指数增长）。

## 参见

- [DreamZero / 世界动作模型](dreamzero-world-action-models.md) —— *生成式*对照：它明确把自己与"潜空间世界模型（JEPA、V-JEPA 2、Dreamer）"对比，论点是后者在测试时需要目标条件规划/搜索（正是这里的 CEM/MPC 循环），而 WAM 端到端地在像素空间*联合*生成未来与动作。V-JEPA 2 正是 DreamZero 对标的对象。
- [UniPi](unipi.md) —— 生成式"视频即策略"，在像素空间规划；V-JEPA 2 的潜空间预测正是针对这一类的效率论据（16 秒 vs 4 分钟）。
- [RT-2](rt-2.md) / [OpenVLA](openvla.md) —— 行为克隆训练的动作 token 型 VLA；V-JEPA 2-AC 击败 Octo 行为克隆基线，且通过规划而非直接输出动作。
- [Transformer 架构](../deep-learning/transformer-architecture.md) —— ViT 编码器/预测器、3D-RoPE、块因果注意力。
- [苦涩的教训](../deep-learning/the-bitter-lesson.md) —— 在互联网规模视频上扩展通用 SSL 目标，胜过任务专属的预判/理解模型。
- [Code World Model (CWM)](../deep-learning/cwm-code-world-model.md) —— 另一种"世界模型"含义：CWM 学习的是关于*程序/智能体-环境状态*（Python 局部变量、shell 响应）的转移函数，而非潜视频。共享 `s_{t+1} = f(s_t, a_t)` 抽象，但状态/动作空间迥异。
- [世界模型——理解世界还是预测未来（清华综述）](../world-models/world-models.md) —— 全领域分类框架；V-JEPA 2 是综述中*隐式表征*分支（JEPA 一脉）与"端侧智能体大脑"（MPC 规划）的代表。
