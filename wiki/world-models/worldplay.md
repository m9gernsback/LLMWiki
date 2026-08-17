# WorldPlay — Real-Time Interactive World Modeling with Long-Term Geometric Consistency

> Sources: Sun, Zhang, Wang et al. (HKUST; Beihang University; Tencent Hunyuan), 2025-12 (arXiv:2512.14614; v2 2026-06-09, ICML 2026)
> Raw: [WorldPlay: Towards Long-Term Geometric Consistency for Real-Time Interactive World Modeling](../../raw/world-models/2025-12-worldplay-real-time-interactive-world-modeling.md)
> Updated: 2026-08-14

*English below; 中文版见文末 ([跳转](#中文版本)).*

## Overview

**WorldPlay** (Tencent Hunyuan + HKUST, ICML 2026) is a streaming video-diffusion **interactive world model** that resolves the field's central trade-off: **speed vs. memory**. Prior real-time models (Oasis, Matrix-Game 2.0) distill for speed but have no memory — scenes change when you revisit them. Prior consistent models (explicit 3D caches like VMem/Gen3C, implicit FOV-retrieval like WorldMem) keep consistency but can't run in real time. WorldPlay does both: **24 FPS at 720p** (on 8×H800) with **long-term geometric consistency** under streaming keyboard/mouse control, generalizing across real, stylized, first- and third-person scenes, and supporting downstream 3D reconstruction and text-triggered world events.

The task is formulated as **next-chunk prediction**: given a single image or text prompt describing a world, the model autoregressively generates chunks of 16 frames (4 VAE latents) conditioned on the user's action stream. Three ingredients make it work — a dual action representation, a reconstituted context memory, and a new distillation method (context forcing).

## 1. Dual Action Representation — control + location caching

Existing interactive models choose one of two action signals, each with a flaw:

- **Discrete keys** (W, A, S, D) give robust, scale-adaptive control across scenes of very different sizes, but are too ambiguous to retrieve the *exact* past locations needed by spatial memory.
- **Continuous camera poses** (R, T) give precise spatial locations for memory retrieval, but training on poses alone is unstable because scene scale varies wildly in the data.

WorldPlay uses **both**: discrete keys are encoded with PE + a zero-initialized MLP and merged into the timestep embedding that modulates the DiT blocks; continuous poses are injected into causal self-attention via **PRoPE** (projective relative positional encoding from camera intrinsics/extrinsics — a second attention term `Attn1 + zero_init(Attn2)`), which generalizes better than raymaps. The two representations are inter-convertible (threshold relative motions → keys; look up per-key relative motion → poses), so the model gets robust control *and* an accurate spatial cache for memory.

## 2. Reconstituted Context Memory — long-term consistency

Naively attending to all past frames is intractable and redundant. For each new chunk, WorldPlay **rebuilds** a compact context:

- **Temporal memory**: the 3 most recent chunks, for short-term motion smoothness.
- **Spatial memory**: 1 chunk sampled from non-adjacent history by a geometric relevance score combining **FOV overlap and camera distance** — this is what prevents geometric drift when revisiting.
- **First chunk as attention sink**, which further stabilizes long rollouts.

The subtle killer is **long-range decay in RoPE**: with absolute temporal indices, the relative distance between the current chunk and a long-past memory frame grows unboundedly, eventually exceeding RoPE's trained interpolation range (extrapolation artifacts) and weakening the memory's influence. **Temporal reframing** fixes this by discarding absolute indices and re-assigning positional encodings so every retrieved memory frame sits at a *fixed small relative distance* from the current chunk — geometrically important but temporally distant frames are "pulled close in time." Ablation: reframed RoPE lifts long-term PSNR 14.03 → 16.27 and roughly halves rotation/translation error.

## 3. Context Forcing — distillation that preserves memory

Real-time speed needs few-step generation, but standard video-diffusion distillation (CausVid, Self-Forcing) assumes a **memory-less bidirectional teacher** — fundamentally mismatched with a memory-aware autoregressive student: the conditional distributions `p(x|C)` diverge when contexts differ, and distribution matching fails.

Context Forcing aligns the two:

- **Student**: causal AR model, self-rolls-out 4 chunks, each conditioned on its reconstituted memory.
- **Teacher**: a bidirectional diffusion model **augmented with memory**, whose context is exactly the student's rollout context with the generated chunks masked out — same memory, same conditioning.
- Distillation uses a DMD-style distribution-matching loss (reverse-KL gradient approximated by the teacher/student score difference), with **progressive rollout length** to cover long horizons. Historical context chunks are sampled from **real videos** (self-rolled history gives inaccurate score estimates and artifacts).

Ablations show each design is load-bearing: misaligned teacher context → collapsed outputs; memory-less teacher → lost long-term consistency; self-rollout history → artifacts. The distilled student runs **4 denoising steps** (vs 100 NFE) yet nearly matches the 100-NFE teacher (PSNR 18.94 vs 19.31 long-term) and beats the undistilled AR model — distillation also suppresses error accumulation.

## Systems: hitting 24 FPS

A stack of inference optimizations takes the model from 2.8 to 24 FPS (8.57×): mixed sequence + attention parallelism partitioning chunk tokens across GPUs for DiT and VAE; streaming deployment on NVIDIA Triton with **progressive VAE decoding** (frames stream out in small batches, minimizing time-to-first-frame); SageAttention + float/matmul quantization; and KV caching across chunks. Because the context memory is rebuilt to a fixed size per chunk, per-chunk latency stays **constant** as the video grows.

## Data and training

- **Dataset**: 320K curated clips — Sekai real-world dynamics (40K), DL3DV real 3D scenes (60K, re-rendered along custom **revisit trajectories** with Difix3D+ repair), UE synthetic scenes (50K), and AAA game recordings (170K, 53%). VLM captions; ViPE-estimated camera poses; a Peak-to-Median-Ratio filter (threshold 5.0) removes clips with pose collapse.
- **Three-stage training**: (1) action control — bidirectional action model 30K iters, then block-causal AR conversion + 30K iters (lr 1e-5, bs 64, 61 frames); (2) memory training for both models on up to 637 frames, with light noise (≤0.2) on memory context for robust conditioning; (3) context forcing distillation, 2K iters (student lr 1e-6, teacher 2e-7).

## Results

- **Short-term (61 frames)**: best overall — PSNR 21.92 / SSIM 0.702 / LPIPS 0.247, with the lowest pose error among real-time methods.
- **Long-term (≥250 frames, revisit trajectories)**: PSNR 18.94 vs 15.37 (Gen3C, best prior) — memory-free real-time models collapse to ~9.6–10. **MEt3R 3D-consistency** 0.133 vs 0.187 (Gen3C) and 0.367 (Matrix-Game 2.0).
- Generalizes to stylized worlds and third-person agent control; applications include **3D reconstruction** from generated videos (feed-forward point clouds, thanks to geometric consistency) and **promptable events** (text triggers dynamic world changes mid-stream).

**Limitations**: ~30-second generations (minutes/hours remain open); error accumulation mitigated but not fundamentally solved; action space is navigation-only (no multi-agent or rich physics); FOV-based retrieval can fail under heavy occlusion.

## Significance for this wiki

WorldPlay is the strongest current data point on the "interactivity + consistency" axis of the [Tsinghua survey](world-models.md)'s *future-prediction* branch — a concrete answer to the survey's **simulation efficiency** open problem (its context forcing is exactly the "distilling big models" strategy the survey lists) and to its call for physically/geometrically grounded generation. It also sits opposite the survey's implicit-representation branch: where [V-JEPA 2](../robotics-vla/v-jepa-2.md) gets planning efficiency by *abandoning* pixel generation, WorldPlay shows pixel-generative models can still be made real-time — through memory-aware distillation rather than latent-space prediction.

## See Also

- [World Models — Understanding the World or Predicting the Future (Tsinghua Survey)](world-models.md) — the taxonomy: WorldPlay is a "future prediction" video world model targeting the game-intelligence axes (interactivity, consistency, generalization) and the survey's simulation-efficiency open problem.
- [V-JEPA 2 / V-JEPA 2-AC](../robotics-vla/v-jepa-2.md) — the opposite solution to the same speed problem: plan in latent space instead of generating pixels. WorldPlay instead makes pixel generation itself real-time via context-forcing distillation.
- [DreamZero / World Action Models](../robotics-vla/dreamzero-world-action-models.md) — another streaming video world model with action output; DreamZero targets robot control (WAM), WorldPlay targets user-controlled scene exploration with revisit consistency.
- [UniPi](../robotics-vla/unipi.md) — the earlier "video-as-policy" generative line; WorldPlay's chunk-wise autoregressive diffusion + distillation is the engineering answer to that line's speed problem.
- [Voyager](voyager.md) — same lab's prior hybrid: video diffusion anchored by an explicit 3D point-cloud cache; WorldPlay replaces the explicit cache with implicit reconstituted memory to reach real time.
- [HunyuanWorld 1.0](hunyuanworld-1.md) — same lab's fully explicit world generator (panoramic proxy → layered meshes); an offline asset pipeline, not real-time.
- [WonderWorld](wonderworld.md) / [Matrix-3D](matrix-3d.md) — the explicit-3D scene generation line; WorldPlay's related work argues these are limited by reconstruction/depth quality, motivating its implicit memory instead.

---

# 中文版本

# WorldPlay——具有长期几何一致性的实时交互式世界模型

> 来源：Sun、Zhang、Wang 等人（香港科技大学；北京航空航天大学；腾讯混元），2025-12（arXiv:2512.14614；本 PDF 为 v2，2026-06-09，ICML 2026）
> 原始资料：[WorldPlay: Towards Long-Term Geometric Consistency for Real-Time Interactive World Modeling](../../raw/world-models/2025-12-worldplay-real-time-interactive-world-modeling.md)

## 概述

**WorldPlay**（腾讯混元 + 港科大，ICML 2026）是一个流式视频扩散**交互式世界模型**，解决了该领域的核心矛盾：**速度 vs. 记忆**。此前的实时模型（Oasis、Matrix-Game 2.0）靠蒸馏提速但没有记忆——重访旧地时场景会变化；此前的一致性模型（VMem/Gen3C 等显式 3D 缓存、WorldMem 等隐式 FOV 检索）保持一致性却无法实时运行。WorldPlay 两者兼得：在 8×H800 上实现 **720p、24 FPS** 的流式键鼠交互，并保持**长期几何一致性**，泛化到真实、风格化、第一/第三人称场景，还支持 3D 重建与文本触发的世界事件。

任务被建模为**下一块（next-chunk）预测**：给定描述世界的单张图像或文本提示，模型自回归地生成 16 帧一块（4 个 VAE 潜变量）的视频，以用户动作流为条件。三个关键设计：双重动作表征、重构式上下文记忆、以及新的蒸馏方法（上下文强制）。

## 1. 双重动作表征——控制 + 位置缓存

已有交互模型在两种动作信号中二选一，各有缺陷：

- **离散按键**（W、A、S、D）：跨尺度场景下控制鲁棒、自适应，但对于空间记忆所需的*精确*历史位置检索太过模糊。
- **连续相机位姿**（R, T）：提供精确空间位置、利于记忆检索，但训练数据中场景尺度差异巨大，纯位姿训练不稳定。

WorldPlay **两者并用**：离散按键经 PE + 零初始化 MLP 编码后并入调制 DiT 块的时间步嵌入；连续位姿通过 **PRoPE**（由相机内外参导出的投影相对位置编码——第二个注意力项 `Attn1 + zero_init(Attn2)`）注入因果自注意力，比 raymap 泛化更好。两种表征可双向转换（相对运动阈值化 → 按键；查表每键相对运动 → 位姿），因此模型既有鲁棒控制，又有供记忆使用的精确空间缓存。

## 2. 重构式上下文记忆——长期一致性

朴素地注意全部历史帧既不可行也冗余。每生成新块，WorldPlay **动态重构**一个紧凑上下文：

- **时间记忆**：最近 3 个块，保证短期运动平滑。
- **空间记忆**：按几何相关性得分（**FOV 重叠 + 相机距离**）从非相邻历史中采样 1 个块——这是重访时防止几何漂移的关键。
- **首块作为 attention sink**，进一步稳定长 rollout。

微妙的杀手是 **RoPE 的长程衰减**：使用绝对时间索引时，当前块与久远记忆帧的相对距离无界增长，最终超出 RoPE 训练过的插值范围（外推伪影），并削弱记忆的影响。**时间重定框（temporal reframing）** 丢弃绝对索引，重新分配位置编码，使每个检索到的记忆帧与当前块保持*固定的小相对距离*——几何上重要但时间上久远的帧被"拉近到近期"。消融显示：重定框 RoPE 将长期 PSNR 从 14.03 提升到 16.27，旋转/平移误差约减半。

## 3. 上下文强制（Context Forcing）——保留记忆的蒸馏

实时需要少步生成，但标准视频扩散蒸馏（CausVid、Self-Forcing）假设**无记忆的双向教师**——这与有记忆的自回归学生根本错配：上下文不同则条件分布 `p(x|C)` 发散，分布匹配失败。

上下文强制对齐二者：

- **学生**：因果 AR 模型，自 rollout 4 个块，每块以其重构记忆为条件。
- **教师**：**加入记忆的双向**扩散模型，其上下文恰好是学生 rollout 上下文中遮蔽掉生成块后的部分——记忆相同、条件相同。
- 蒸馏采用 DMD 式分布匹配损失（用教师/学生分数差近似反向 KL 梯度），并**渐进增加 rollout 长度**以覆盖长时域。历史上下文块采样自**真实视频**（自 rollout 历史会导致分数估计不准并产生伪影）。

消融表明每个设计都不可或缺：教师上下文错配 → 输出崩溃；无记忆教师 → 长期一致性丧失；自 rollout 历史 → 伪影。蒸馏后的学生仅需 **4 步去噪**（对比 100 NFE），却几乎追平 100 NFE 教师（长期 PSNR 18.94 vs 19.31），且优于未蒸馏 AR 模型——蒸馏同时抑制了误差累积。

## 系统工程：达到 24 FPS

一系列推理优化将模型从 2.8 FPS 提升到 24 FPS（8.57×）：DiT 与 VAE 的序列 + 注意力混合并行（将每块 token 切分到多卡）；基于 NVIDIA Triton 的流式部署与**渐进式 VAE 解码**（小批量逐帧流出，最小化首帧延迟）；SageAttention + 浮点/矩阵乘量化；跨块 KV 缓存。由于上下文记忆每块重构为固定大小，每块延迟**不随视频长度增长**。

## 数据与训练

- **数据集**：32 万条精选片段——Sekai 真实世界动态（4 万）、DL3DV 真实 3D 场景（6 万，沿定制**重访轨迹**重渲染并用 Difix3D+ 修复）、UE 合成场景（5 万）、3A 游戏录制（17 万，占 53%）。VLM 生成文本标注；ViPE 估计相机位姿；用峰中比（PMR，阈值 5.0）过滤位姿崩塌的片段。
- **三阶段训练**：(1) 动作控制——双向动作模型 3 万迭代，再转为块因果 AR + 3 万迭代（lr 1e-5，bs 64，61 帧）；(2) 记忆训练——两个模型在最长 637 帧上训练，记忆上下文加轻噪（≤0.2）以实现鲁棒条件化；(3) 上下文强制蒸馏 2 千迭代（学生 lr 1e-6，教师 2e-7）。

## 结果

- **短期（61 帧）**：全面最优——PSNR 21.92 / SSIM 0.702 / LPIPS 0.247，位姿误差在实时方法中最低。
- **长期（≥250 帧，重访轨迹）**：PSNR 18.94，对比 Gen3C（此前最佳）15.37——无记忆的实时模型崩塌至约 9.6–10。**MEt3R 3D 一致性** 0.133，对比 Gen3C 0.187、Matrix-Game 2.0 0.367。
- 泛化到风格化世界与第三人称智能体控制；应用包括由生成视频做**3D 重建**（前馈点云，得益于几何一致性）与**可提示事件**（流式过程中用文本触发世界动态变化）。

**局限**：生成约 30 秒（分钟/小时级仍开放）；误差累积仅被缓解而未根本解决；动作空间仅限导航（无多智能体与复杂物理）；FOV 检索在严重遮挡下可能失效。

## 对本知识库的意义

WorldPlay 是[清华综述](world-models.md)*未来预测*分支"交互性 + 一致性"轴上目前最强的数据点——它具体回应了综述的**模拟效率**开放问题（上下文强制正是综述列举的"蒸馏大模型"策略）及其对物理/几何接地生成的呼吁。它也与综述的隐式表征分支形成对照：[V-JEPA 2](../robotics-vla/v-jepa-2.md) 通过*放弃*像素生成换取规划效率，而 WorldPlay 表明像素生成模型同样可以做到实时——靠记忆感知蒸馏，而非潜空间预测。

## 参见

- [世界模型——理解世界还是预测未来（清华综述）](world-models.md) —— 分类框架：WorldPlay 是"未来预测"类视频世界模型，对应游戏智能三轴（交互性、一致性、泛化）与综述的模拟效率开放问题。
- [V-JEPA 2 / V-JEPA 2-AC](../robotics-vla/v-jepa-2.md) —— 同一速度问题的相反解法：在潜空间规划而非生成像素。WorldPlay 则通过上下文强制蒸馏让像素生成本身实时化。
- [DreamZero / 世界动作模型](../robotics-vla/dreamzero-world-action-models.md) —— 另一个带动作输出的流式视频世界模型；DreamZero 面向机器人控制（WAM），WorldPlay 面向用户控制的场景探索与重访一致性。
- [UniPi](../robotics-vla/unipi.md) —— 更早的"视频即策略"生成路线；WorldPlay 的块级自回归扩散 + 蒸馏正是对那一路线速度问题的工程回答。
- [Voyager](voyager.md) —— 同门前作（混合路线）：视频扩散 + 显式 3D 点云缓存；WorldPlay 用隐式重构记忆取代显式缓存以实现实时。
- [HunyuanWorld 1.0](hunyuanworld-1.md) —— 同门的完全显式世界生成器（全景代理 → 分层 mesh）；离线资产管线，非实时。
- [WonderWorld](wonderworld.md) / [Matrix-3D](matrix-3d.md) —— 显式 3D 场景生成路线；WorldPlay 的 related work 指出这类方法受重建/深度质量限制，由此论证其隐式记忆的动机。
