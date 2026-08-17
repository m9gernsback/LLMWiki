# Voyager — Long-Range, World-Consistent Video Diffusion for Explorable 3D Scene Generation

> Sources: Huang, Zheng, Wang, Liu et al. (HIT; Southeast University; Tencent Hunyuan), 2025-06-04 (arXiv:2506.04225; ACM TOG / SIGGRAPH Asia 2025)
> Raw: [Voyager: Long-Range and World-Consistent Video Diffusion for Explorable 3D Scene Generation](../../raw/world-models/2025-06-04-voyager-world-consistent-video-diffusion-3d-scenes.md)
> Updated: 2026-08-14

*English below; 中文版见文末 ([跳转](#中文版本)).*

## Overview

**Voyager** (Tencent Hunyuan + HIT + Southeast University, SIGGRAPH Asia 2025) is a video diffusion framework that turns a **single image plus a user-drawn camera trajectory** into a long-range, 3D-consistent RGB-D video — and, because depth comes out aligned with RGB, into a directly reconstructable 3D scene with no SfM/MVS post-processing. Its answer to the consistency problem is **hybrid**: generation stays in the video-diffusion regime (built on HunyuanVideo's dual-to-single-stream DiT), but consistency is anchored by an **explicit, growing 3D point-cloud cache** — the *world cache* — that accumulates everything generated so far and is re-rendered as partial RGB-D conditions for each new view.

The paper targets three failure modes of prior camera-controllable generation: (1) long-range spatial drift without explicit 3D grounding; (2) **visual hallucination from partial-RGB conditioning** — warped point-cloud images contain incorrect occlusions that poison training; (3) the need for post-hoc 3D reconstruction, which is slow and adds geometric artifacts. Three components address them: world-consistent RGB-D diffusion, a world cache with point culling plus smooth autoregressive sampling, and a scalable data engine that auto-labels arbitrary videos with camera poses and *metric* depth. Voyager claims to be the first video model to jointly generate RGB and depth sequences under given camera trajectories.

## 1. Geometry-injected conditioning — partial depth, not just partial RGB

Point-cloud-conditioned methods (ViewCrafter, See3D, FlexWorld, Gen3C) warp the input view into each target camera and feed the partial RGB image as the condition. Voyager's key observation is that a partial RGB image **cannot faithfully represent occlusion** — blank regions conflate "not observed" with "occluded," producing hallucinated supervision. The fix: render **partial depth maps alongside partial RGB** from the point cloud. Depth maps express occlusion exactly, giving the model a correct spatial prior for which pixels are visible, at what distance, and which must be imagined.

Notably, the camera trajectory never enters the network as raw poses (unlike SEVA's implicit camera conditioning); poses are used only to *render* the RGB-D conditions, so viewpoint control is mediated entirely by geometry.

## 2. World-consistent RGB-D video diffusion

- **Depth-fused generation.** Rather than using depth only as an input condition, Voyager generates RGB and depth **jointly**: each frame's RGB image and depth map are stacked along the height axis with a placeholder row Φ between them (helping the model separate the two modalities), and the same stacking is applied to the partial condition maps and masks. Full attention inside the DiT then lets appearance and geometry interact at pixel level, so hallucinated content is geometrically coherent by construction. The stacked video is VAE-encoded and channel-concatenated with the noisy latent; masks are max-pool downsampled.
- **Context-based control enhancement.** Input-level concatenation alone enforces geometry weakly. Following VideoPainter-style context control, Voyager replicates the first double-stream and first single-stream DiT block as **Control blocks**; their outputs pass through zero-initialized linear layers and are added into every subsequent block. Because early features carry the most conditioning context, injecting them throughout the stack tightens pixel-level alignment between generated frames and the geometric conditions.

## 3. Long-range exploration: world cache + smooth sampling

Diffusion models generate only short clips (49 frames per pass here), so long-range exploration is **autoregressive over clips** — but conditioning on a few previous frames loses scene history. Voyager instead makes the **point cloud the memory**:

- **World caching with point culling.** Every generated RGB-D frame is unprojected and merged into a persistent cache. Naively this grows to millions of points, so new points are admitted selectively: points falling in regions *invisible* from the current camera are always added; in visible regions, a new point replaces the cache entry only if the existing point's surface normal makes an angle **greater than 90°** with the current view direction (i.e., the old point cannot actually be seen from here). This cuts stored points by **~40%** and suppresses noise accumulation from multi-frame aggregation.
- **Smooth video sampling.** Independently generated clips are each spatially consistent but differ in color/exposure, so they can't be concatenated directly. Voyager (1) splits the target trajectory into segments overlapping by half a segment, initializing the overlap region of each new segment with the previous segment's generated latents, and (2) averages consecutive segments in the overlap, injects light noise, and runs a final denoising pass to blend the seam.

Because the cache re-renders conditions for any viewpoint, the system is closed-loop: generation expands the cache, and the cache conditions further generation — supporting arbitrary trajectories, revisits, and "infinite" world expansion while preserving the original layout.

## 4. Scalable data engine — poses and metric depth for arbitrary videos

Training needs videos with aligned camera poses and consistent-scale depth, which existing datasets lack. Voyager's pipeline:

1. **VGGT** estimates camera poses and a first depth per frame (pose-aligned but not accurate enough).
2. **MoGE** provides sharper monocular depth; the two depths are aligned by least-squares on disparity (scale + bias, masked to non-sky regions).
3. **Metric3D** estimates the scene's metric depth range, and all depths are rescaled into it via a quantile-ratio rule (0.8 vs 0.2 quantiles), with camera translations rescaled to match — giving uniform metric scale across data sources.

Result: **>100,000 clips** — RealEstate (74,766 clips), DL3DV (3,000 curated videos segmented into ~18,000 clips), and 1,500 Unreal Engine scenes rendered into 10,000+ samples with ground-truth metric depth. Training is three-stage: RGB-only on all data; RGB-D (dropping DL3DV, whose fast motion hurts depth training); then frozen DiT + Control blocks on UE data only. Aspect ratio is randomized over {1, 1.25, 1.5, 1.75}.

## Results

- **Novel view synthesis** (RealEstate10K, 150 test clips): PSNR **18.751** / SSIM 0.715 / LPIPS 0.277 — best over FlexWorld (18.278), See3D (18.189), ViewCrafter (16.512), SEVA (16.648).
- **3DGS reconstruction**: with Voyager's own depth initializing the point cloud, PSNR **18.035** / SSIM 0.714 / LPIPS 0.381 — beating all baselines even after they get VGGT post-hoc reconstruction (best baseline: FlexWorld 17.623 / 0.659 / 0.425). Generated depth beats post-hoc VGGT depth for reconstruction.
- **WorldScore benchmark** (2,000 static world-generation examples): highest average **77.62** (WonderWorld 72.69; Gen-3 60.71), with the top subjective-quality score (71.09) and camera control 85.95 — despite Voyager's metric-depth conditioning producing *larger* camera motions than competitors, a harder setting.
- **Ablations** (WorldScore): RGB-only → RGB-D → full model lifts camera control 74.98 → 85.04 → 85.95 and 3D consistency 68.86 → 78.58 → 81.56, confirming both depth fusion and control blocks are load-bearing. Point culling with the normal check matches storing all points visually at ~40% less storage.
- **Applications**: long multi-clip video with differing trajectories; image-to-3D that beats native 3D generators (Trellis, Rodin v1.5, Hunyuan-3D v2.5) on multi-object spatial relations; depth-consistent style transfer (swap the reference image, keep the depth condition); free video depth estimation.

**Limitations**: the paper has no explicit limitations section, but the design implies several — generation is offline and clip-by-clip (49 frames per pass), not real-time or interactive; consistency rests on *estimated* metric depth, so depth errors propagate into the cache; training data skews to indoor real-estate and UE scenes; and the cache stores geometry only — appearance relighting/dynamics are not modeled. These are exactly the gaps the lab's later work ([WorldPlay](worldplay.md)) attacks with implicit memory and distillation.

## Significance for this wiki

Voyager is the **middle point on the memory-explicitness axis** among Tencent Hunyuan's three world models in this wiki: [HunyuanWorld 1.0](hunyuanworld-1.md) / [Matrix-3D](matrix-3d.md) generate a fully explicit panoramic mesh up front; [WorldPlay](worldplay.md) discards explicit geometry entirely for implicit attention memory + distillation to reach real time. Voyager sits between — a pure video diffusion model whose consistency is outsourced to an explicit, self-growing point-cloud cache. It demonstrates that a *generated* world representation can double as its own memory structure: the output (RGB-D) and the memory (point cloud) are the same object. Its partial-depth-vs-partial-RGB analysis is also a crisp, transferable lesson for any geometry-conditioned generation: RGB warps hallucinate occlusion; depth warps don't. In the [Tsinghua survey](world-models.md)'s taxonomy it belongs to video-generation world models with explicit geometric grounding — and its data engine (VGGT + MoGE + Metric3D) is a reusable recipe for bootstrapping metric-3D supervision from raw video.

## See Also

- [WorldPlay](worldplay.md) — same lab's later real-time model that replaces the explicit cache with implicit memory + distillation.
- [HunyuanWorld 1.0](hunyuanworld-1.md) — same lab's fully explicit panoramic mesh world generation.
- [Matrix-3D](matrix-3d.md) — panoramic explicit 3D world generation; Voyager's cache is the per-frame-grown counterpart.
- [WonderWorld](wonderworld.md) — earlier single-image explicit scene generation; a WorldScore baseline Voyager outperforms by ~5 points on average.
- [World Models — Understanding the World or Predicting the Future (Tsinghua Survey)](world-models.md) — field taxonomy.

---

# 中文版本

# Voyager——面向可探索 3D 场景生成的长程、世界一致性视频扩散模型

> 来源：Huang、Zheng、Wang、Liu 等人（哈尔滨工业大学；东南大学；腾讯混元），2025-06-04（arXiv:2506.04225；ACM TOG / SIGGRAPH Asia 2025）
> 原始资料：[Voyager: Long-Range and World-Consistent Video Diffusion for Explorable 3D Scene Generation](../../raw/world-models/2025-06-04-voyager-world-consistent-video-diffusion-3d-scenes.md)

## 概述

**Voyager**（腾讯混元 + 哈工大 + 东南大学，SIGGRAPH Asia 2025）是一个视频扩散框架，将**单张图像加一条用户自定义相机轨迹**变成长程、3D 一致的 RGB-D 视频——由于深度与 RGB 对齐输出，结果可**直接用于 3D 重建**，无需 SfM/MVS 后处理。它对一致性问题的回答是**混合式**的：生成仍走视频扩散路线（基于 HunyuanVideo 的双流到单流 DiT），但一致性由一个**显式、可增长的 3D 点云缓存**——即**世界缓存（world cache）**——锚定：缓存累积迄今生成的全部内容，并为每个新视角重渲染出部分 RGB-D 条件。

论文针对此前相机可控生成的三大失效模式：(1) 缺乏显式 3D 接地导致的长程空间漂移；(2) **部分 RGB 条件带来的视觉幻觉**——点云warp出的图像包含错误遮挡，污染训练监督；(3) 需要后验 3D 重建，耗时且引入几何伪影。三个组件分别应对：世界一致的 RGB-D 扩散、带点剔除的世界缓存与平滑自回归采样、以及为任意视频自动标注相机位姿与*米制*深度的可扩展数据引擎。Voyager 声称是首个在给定相机轨迹下联合生成 RGB 与深度序列的视频模型。

## 1. 几何注入条件——部分深度，而非仅部分 RGB

点云条件方法（ViewCrafter、See3D、FlexWorld、Gen3C）将输入视角warp到每个目标相机，以部分 RGB 图像为条件。Voyager 的关键观察是：部分 RGB 图像**无法忠实表达遮挡**——空白区域混淆了"未观测"与"被遮挡"，产生幻觉监督。解决办法：从点云同时渲染**部分深度图与部分 RGB**。深度图能精确表达遮挡，为模型提供正确空间先验：哪些像素可见、距离多远、哪些必须凭空想象。

值得注意的是，相机轨迹从不以原始位姿形式进入网络（不同于 SEVA 的隐式相机条件）；位姿仅用于*渲染* RGB-D 条件，视角控制完全由几何中介。

## 2. 世界一致的 RGB-D 视频扩散

- **深度融合生成**。Voyager 不仅把深度作为输入条件，而是**联合生成** RGB 与深度：每帧的 RGB 图与深度图沿高度轴堆叠，中间加占位行 Φ（帮助模型区分两种模态），条件图与掩码做同样堆叠。DiT 内部的全注意力使外观与几何在像素级交互，从而幻觉内容在构造上就几何连贯。堆叠后的视频经 VAE 编码并与噪声潜变量通道拼接；掩码经最大池化下采样。
- **基于上下文的控制增强**。仅在输入层拼接对几何约束较弱。借鉴 VideoPainter 式上下文控制，Voyager 复制双流与单流模块的第一个 DiT 块作为 **Control 块**；其输出经零初始化线性层后加回后续每个块。由于早期特征携带最多条件上下文，贯穿整个网络的注入强化了生成帧与几何条件间的像素级对齐。

## 3. 长程探索：世界缓存 + 平滑采样

扩散模型单次只能生成短片段（此处每轮 49 帧），因此长程探索采用**片段级自回归**——但仅以前几帧为条件会丢失场景历史。Voyager 让**点云充当记忆**：

- **世界缓存与点剔除**。每个生成的 RGB-D 帧被反投影并合并进持久缓存。点数朴素增长会达数百万，因此新点选择性入库：落在当前相机*不可见*区域的点总是加入；在可见区域，仅当已有点的法向与当前视线夹角**大于 90°**（即旧点从此视角实际不可见）时才更新。该策略减少约 **40%** 存储点数，并抑制多帧聚合的噪声累积。
- **平滑视频采样**。独立生成的片段各自空间一致但颜色/曝光有差异，无法直接拼接。Voyager (1) 将目标轨迹切分为重叠半个片段的分段，每段重叠区以前一段生成的潜变量初始化；(2) 对相邻片段重叠区取平均，注入轻噪，再做最后一轮去噪以融合接缝。

缓存可为任意视角重渲染条件，系统因此闭环：生成扩展缓存，缓存条件化后续生成——支持任意轨迹、重访与"无限"世界扩展，同时保持原始空间布局。

## 4. 可扩展数据引擎——为任意视频标注位姿与米制深度

训练需要位姿对齐、尺度一致深度的视频，现有数据集缺乏此类标注。Voyager 的流水线：

1. **VGGT** 估计每帧相机位姿与初始深度（与位姿对齐但不够准）。
2. **MoGE** 提供更精确的单目深度；二者在视差空间做最小二乘对齐（尺度 + 偏置，掩掉天空区域）。
3. **Metric3D** 估计场景的米制深度范围，用分位数比（0.8 与 0.2 分位）将所有深度映射到该范围，相机平移同步缩放——实现跨数据源的米制尺度统一。

最终得到 **10 万+ 片段**：RealEstate（74,766 段）、DL3DV（筛选 3,000 条视频切成约 18,000 段）、以及 1,500 个 UE 场景渲染的 1 万+ 带真值米制深度样本。训练分三阶段：第一阶段全数据仅训 RGB；第二阶段引入 RGB-D（剔除相机运动过快、不利深度训练的 DL3DV）；第三阶段冻结 DiT，仅用 UE 数据训练 Control 块。宽高比在 {1, 1.25, 1.5, 1.75} 中随机采样。

## 结果

- **新视角合成**（RealEstate10K，150 条测试片段）：PSNR **18.751** / SSIM 0.715 / LPIPS 0.277——优于 FlexWorld（18.278）、See3D（18.189）、ViewCrafter（16.512）、SEVA（16.648）。
- **3DGS 重建**：用 Voyager 自身深度初始化点云，PSNR **18.035** / SSIM 0.714 / LPIPS 0.381——即使基线经 VGGT 后验重建仍全面领先（最佳基线 FlexWorld 17.623 / 0.659 / 0.425）。生成的深度比后验 VGGT 深度更适合重建。
- **WorldScore 基准**（2,000 条静态世界生成样本）：平均分 **77.62** 居首（WonderWorld 72.69；Gen-3 60.71），主观质量最高（71.09），相机控制 85.95——且 Voyager 因米制深度条件产生的相机运动幅度更大、任务更难。
- **消融**（WorldScore）：RGB-only → RGB-D → 完整模型，相机控制 74.98 → 85.04 → 85.95，3D 一致性 68.86 → 78.58 → 81.56，证实深度融合与 Control 块均不可或缺。带法向检查的点剔除在视觉上与存全部点相当，但省约 40% 存储。
- **应用**：多片段不同轨迹的长视频；image-to-3D 在多物体空间关系上胜过原生 3D 生成器（Trellis、Rodin v1.5、Hunyuan-3D v2.5）；深度一致的风格迁移（替换参考图、保留深度条件）；免费的视频深度估计。

**局限**：论文未设专门局限章节，但从设计可推见——生成为离线逐片段（每轮 49 帧），非实时非交互；一致性依赖*估计的*米制深度，深度误差会传入缓存；训练数据偏室内房产与 UE 场景；缓存只存几何——不建模重打光与动态。这些正是同实验室后续工作（[WorldPlay](worldplay.md)）用隐式记忆与蒸馏攻克的缺口。

## 对本知识库的意义

Voyager 是腾讯混元在本知识库三个世界模型中**记忆显式化轴上的中点**：[HunyuanWorld 1.0](hunyuanworld-1.md) / [Matrix-3D](matrix-3d.md) 一次性生成完全显式的全景网格；[WorldPlay](worldplay.md) 为达实时彻底放弃显式几何，转向隐式注意力记忆 + 蒸馏。Voyager 居中——纯视频扩散模型，把一致性外包给一个显式、自增长的点云缓存。它证明了*生成出的*世界表征可以同时充当自身的记忆结构：输出（RGB-D）与记忆（点云）是同一对象。其"部分深度 vs 部分 RGB"分析对任何几何条件生成都是可迁移的经验：RGB warp 会在遮挡处产生幻觉，深度 warp 不会。按[清华综述](world-models.md)的分类，它属于带显式几何接地的视频生成世界模型；其数据引擎（VGGT + MoGE + Metric3D）也是从原始视频自举米制 3D 监督的可复用范式。

## 参见

- [WorldPlay](worldplay.md) —— 同实验室后续的实时模型，用隐式记忆 + 蒸馏取代显式缓存。
- [HunyuanWorld 1.0](hunyuanworld-1.md) —— 同实验室完全显式的全景网格世界生成。
- [Matrix-3D](matrix-3d.md) —— 全景显式 3D 世界生成；Voyager 的缓存是其逐帧生长的对应物。
- [WonderWorld](wonderworld.md) —— 更早的单图显式场景生成；WorldScore 上被 Voyager 以约 5 分平均分超越的基线。
- [世界模型——理解世界还是预测未来（清华综述）](world-models.md) —— 领域分类框架。
