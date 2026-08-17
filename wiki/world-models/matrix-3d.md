# Matrix-3D — Omnidirectional Explorable 3D World Generation

> Sources: Yang, Ge, Li, Chen et al. (Skywork AI; Nanyang Technological University), 2025-08-11 (arXiv:2508.08086)
> Raw: [Matrix-3D: Omnidirectional Explorable 3D World Generation](../../raw/world-models/2025-08-11-matrix-3d-omnidirectional-3d-world-generation.md)
> Updated: 2026-08-14

*English below; 中文版见文末 ([跳转](#中文版本)).*

## Overview

**Matrix-3D** (Skywork AI + NTU, Aug 2025) generates an **omnidirectional explorable 3D world** from a single image or a text prompt. It is an **explicit-3D** world generation pipeline: generate a wide-coverage video first, then lift it into a real 3D representation (3D Gaussian Splatting) that can be rendered from anywhere. The key representational choice is the **panorama**: where prior video-to-3D methods (ViewCrafter, Cat3d) operate on perspective images covering only a narrow field of view — so the resulting scene breaks down into boundary artifacts when you turn around — Matrix-3D works on 360°×180° panoramas, enabling wide-coverage reconstruction and exploration in any direction.

The pipeline has three stages: (1) a LoRA-based image diffusion step turns text or a perspective image into a panorama (depth from MoGe); (2) a **trajectory-guided panoramic video diffusion model** — Wan 2.1 I2V-14B conditioned on scene *mesh* renders — generates a panorama video that precisely follows a user-defined camera trajectory; (3) the video is lifted to 3D by one of **two reconstruction routes**: an optimization-based 3DGS pipeline (high quality) or a feed-forward **large panorama reconstruction model** (fast). Training is enabled by **Matrix-Pano**, a new synthetic dataset of 116K panoramic video sequences with poses and depth.

## 1. Trajectory-guided panoramic video generation

The video model must produce a panorama video whose camera exactly follows a given trajectory, so conditioning is everything:

- **Mesh renders, not point clouds.** Prior camera-controlled generators (ViewCrafter, TrajectoryCrafter) condition on *point cloud* renders, which exhibit Moiré patterns and wrong occlusion ordering between foreground and background. Matrix-3D instead builds a **scene mesh** from the initial panorama + depth: depth values are projected to world coordinates as vertices, connected by pixel-space adjacency, and colored from the image. Pixels with a sharp depth jump among their 1-ring neighbors (occlusion boundaries) are marked **invisible and colored pure black**, so the mesh honestly represents "unknown behind this edge."
- Rendering this mesh along the trajectory yields RGB renders plus **binary masks** (a pixel is valid only if all vertices of its face are visible). The renders are encoded by the video model's 3D causal VAE, the masks downsampled to latent resolution, and both are **channel-concatenated with the noisy latent** into the DiT. The input panorama (CLIP image embedding fused with the text embedding) is injected via cross-attention for global semantics.
- Training is **LoRA-only** on a frozen Wan2.1-I2V-14B backbone; two models are trained at 480×960 and 720×1440, on 81-frame clips (6000 iterations, lr 1e-4, batch 21, on 200K clips cropped from Matrix-Pano).

Ablation (5K-sample subset, 480p): swapping point-cloud guidance for mesh guidance improves every metric — PSNR 23.4 → 23.8, FVD 260 → 242, rotation error 0.0410 → 0.0359, translation error 0.0375 → 0.0344.

## 2. Lifting the panorama video to 3D — two routes

**Optimization-based (quality route).** Take every 5th frame as a keyframe, estimate per-keyframe panoramic depth with MoGe, align the depth maps by least squares, and use the fused point cloud to **initialize 3DGS** (initialization turns out to be decisive for 3DGS quality). Each panorama keyframe is cropped into **12 perspective images**, super-resolved with StableSR, and optimized with the standard 3DGS pipeline under an L1 photometric loss.

**Feed-forward (speed route) — the large panorama reconstruction model (PanoramaLRM).** Inspired by Wonderland, a Transformer predicts 3D Gaussian attributes **directly from the generated video latents** (not decoded pixels — latents are perceptually equivalent and far cheaper than image tokens). Video latents and spherical Plücker pose embeddings are patchified to equal-length token sequences, channel-concatenated, and passed through Transformer blocks; a **DPT head** plus a 3D deconvolution (for temporal upsampling) outputs a 12-channel Gaussian attribute volume (RGB 3, scale 3, rotation quaternion 4, opacity 1, depth 1). Two training details matter:

- **Supervision is perspective, not panoramic.** Rendering full panoramas with a perspective 3DGS rasterizer produces sparsity artifacts, so each panorama is split into 12 perspective patches (512×512, random FoV 60–120°) and one is sampled per step; the reference set mixes context, interpolated, and extrapolated views (32 views per iteration) to avoid overfitting observed cameras.
- **Two-stage training.** Video latents carry appearance but no geometry, so depth-from-latent is the hard part. Stage 1 trains depth (absolute, not inverse, to emphasize near geometry) plus an RGB harmonic loss; stage 2 **freezes the depth parameters** and trains the remaining Gaussian attributes with MSE + LPIPS. Joint single-stage training fails to converge, and unfreezing depth in stage 2 progressively destroys it — the ablation shows both failure modes.

## 3. Matrix-Pano dataset

Existing panorama video datasets (WEB360, PanoWan/360-1M) ship video-text pairs but **no camera poses and no depth**, which blocks trajectory-conditioned generation and 3D reconstruction research. Matrix-Pano fills this gap as the first large-scale synthetic panorama dataset with full geometric annotation:

- **116,759 static panoramic video sequences** at 1024×2048, rendered in **Unreal Engine 5** from 504 high-quality indoor/outdoor scenes with varied weather and lighting.
- **Trajectory sampling**: detect walkable surfaces, Delaunay-triangulate them, pick two random vertices, run Dijkstra shortest path, then Laplacian smoothing; keep only paths longer than 18 m. A bounding-box collision check discards intersecting trajectories.
- **Filtering**: Video-LLaMA3 scores detail/semantics/motion richness automatically; humans review first frames; Video-LLaMA3 also produces the text annotations.
- The appendix details a custom MRQ-based UE5 rendering pipeline: synchronized six-direction capture per frame, all screen-space post-processing (local exposure, vignette, bloom) disabled, exposure locked at 10.5, Lumen tuned for cross-view consistency — the unglamorous engineering that makes panorama GT seam-free.

## 4. Results

**Panoramic video generation** (vs. 360DVD, Imagine360, GenEx) — a wide margin:

| Model | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FID ↓ | FVD ↓ |
|---|---|---|---|---|---|
| GenEx (best baseline) | 16.1 | 0.600 | 0.380 | 42.2 | 1110 |
| Matrix-3D 480p | 23.7 | 0.722 | 0.0776 | 15.4 | 234 |
| Matrix-3D 720p | 23.9 | 0.747 | 0.0907 | 11.3 | 140 |

**Camera-guided generation** (cropped to 90° FoV perspective, vs. ViewCrafter and TrajectoryCrafter, all depth-initialized identically): Matrix-3D 720p reaches PSNR 24.3 / SSIM 0.777 / FVD 165 with the best pose accuracy (Rerr 0.0306, Terr 0.0297 vs. TrajectoryCrafter's 0.0338/0.0488).

**3D world reconstruction** (vs. ODGS, panoramic 3DGS optimization):

| Method | PSNR ↑ | LPIPS ↓ | SSIM ↑ | Time (s) ↓ |
|---|---|---|---|---|
| ODGS | 22.04 | 0.444 | 0.673 | 745 |
| Matrix-3D feed-forward | 22.30 | 0.389 | 0.647 | **10** |
| Matrix-3D optimization | **27.62** | **0.294** | **0.816** | 571 |

The feed-forward model matches ODGS quality in 10 s instead of 745 s (~75× faster); the optimization route buys +5.3 dB PSNR over the feed-forward route at ~1.6× ODGS's runtime. A qualitative comparison against WorldLabs shows Matrix-3D scenes stay intact over significantly longer navigable distances, and generated worlds support **endless exploration**: finish one trajectory, look around, pick a new direction, and generate the next segment.

**Limitations** (from the paper): slow end-to-end inference — one scene takes tens of minutes, inherited from the video diffusion backbone; Matrix-Pano has occasional depth discontinuities in semi-transparent/perforated regions (trees, fences); and depth-from-video-latent estimation remains intrinsically hard because the video VAE encodes appearance only. Generated scenes cover only *seen* content — hallucinating genuinely unseen regions, editable worlds, and dynamic scenes are listed as future work.

## Significance for this wiki

Matrix-3D is the clearest example of the **explicit-3D branch** of world generation in the [Tsinghua survey](world-models.md)'s taxonomy: instead of an implicit video world model that re-generates frames on the fly (the [WorldPlay](worldplay.md) approach), it amortizes generation once into a durable [3D Gaussian Splatting](../real-time-rendering/3d-gaussian-splatting.md) asset — geometric consistency is then *free*, because the world literally exists, but you lose WorldPlay's open-endedness (text-triggered events, infinite streaming) and pay tens of minutes up front. Its conditioning trick — render an honest partial geometry (mesh with black invisible faces) and let video diffusion inpaint the unknown — is the same contract as HunyuanWorld's panorama-mesh pipeline and Voyager's point-cloud conditioning, and its mesh-vs-point-cloud ablation is the cleanest evidence that *render quality of the conditioning geometry* is a first-order term in this whole family. Matrix-Pano also addresses the survey's data-bottleneck theme: panorama video with poses + depth simply did not exist at scale before.

## See Also

- [WorldPlay](worldplay.md) — the implicit counterpart: a real-time video world model with memory instead of a baked 3D asset. Matrix-3D buys perfect consistency and free camera moves; WorldPlay buys speed and open-ended streaming.
- [HunyuanWorld 1.0](hunyuanworld-1.md) — sibling explicit method that also bets on panoramas, but lifts them through layered panoramic meshes rather than a panorama-video-to-3DGS pipeline.
- [Voyager](voyager.md) — video diffusion with a point-cloud geometry cache; Matrix-3D's mesh-render ablation is a direct critique of Voyager-style point-cloud conditioning.
- [WonderWorld](wonderworld.md) — earlier single-image interactive 3D scene generation (Fast Gaussian Surfels); Matrix-3D trades its interactivity for omnidirectional coverage and reconstruction quality.
- [World Models — Understanding the World or Predicting the Future (Tsinghua Survey)](world-models.md) — the taxonomy; Matrix-3D sits on the explicit-representation, generate-then-reconstruct side.
- [3D Gaussian Splatting for Real-Time Radiance Field Rendering](../real-time-rendering/3d-gaussian-splatting.md) — the explicit representation both of Matrix-3D's reconstruction routes output.

---

# 中文版本

# Matrix-3D——全向可探索 3D 世界生成

> 来源：Yang、Ge、Li、Chen 等人（Skywork AI；南洋理工大学），2025-08-11（arXiv:2508.08086）
> 原始资料：[Matrix-3D: Omnidirectional Explorable 3D World Generation](../../raw/world-models/2025-08-11-matrix-3d-omnidirectional-3d-world-generation.md)

## 概述

**Matrix-3D**（Skywork AI + 南洋理工大学，2025 年 8 月）从单张图像或文本提示生成**全向可探索的 3D 世界**。它是一条**显式 3D**世界生成流水线：先生成大范围覆盖的视频，再将其提升为真正的 3D 表示（3D 高斯泼溅，3DGS），可从任意位置、任意方向渲染。核心的表征选择是**全景图**：以往的"视频到 3D"方法（ViewCrafter、Cat3d）在透视图像上操作，视场有限——生成的场景一旦转身就会露出明显的边界伪影；Matrix-3D 则在 360°×180° 全景上工作，实现大范围重建与全向探索。

流水线分三个阶段：(1) 基于 LoRA 的图像扩散将文本或透视图像转为全景图（深度由 MoGe 估计）；(2) **轨迹引导的全景视频扩散模型**——以场景*网格*渲染为条件的 Wan 2.1 I2V-14B——生成精确跟随用户指定相机轨迹的全景视频；(3) 通过**两条重建路线**之一将视频提升为 3D：基于优化的 3DGS 流水线（高质量）或前馈式**大全景重建模型**（高速度）。训练依托于新构建的 **Matrix-Pano** 数据集：11.6 万条带位姿与深度标注的合成全景视频序列。

## 1. 轨迹引导的全景视频生成

视频模型必须生成相机精确跟随给定轨迹的全景视频，因此条件信号至关重要：

- **用网格渲染，而非点云。** 以往的相机可控生成方法（ViewCrafter、TrajectoryCrafter）以*点云*渲染为条件，存在莫尔条纹与前景/背景遮挡关系错误的问题。Matrix-3D 改为从初始全景图 + 深度构建**场景网格**：深度值投影到世界坐标作为顶点，按像素邻接关系连面，颜色取自图像。在 1 环邻域内深度剧变的像素（遮挡边界）被标记为**不可见并涂成纯黑**，使网格诚实地表示"此边缘之后未知"。
- 沿轨迹渲染该网格得到 RGB 渲染序列与**二值掩码**（仅当某像素所在面的所有顶点均可见时才有效）。渲染经视频模型的 3D 因果 VAE 编码，掩码下采样至潜空间分辨率，二者与带噪潜变量**逐通道拼接**后送入 DiT。输入全景图（CLIP 图像嵌入与文本嵌入融合）经交叉注意力注入，提供全局语义。
- 训练仅更新 **LoRA**，冻结 Wan2.1-I2V-14B 主干；分别训练 480×960 与 720×1440 两个模型，使用 81 帧片段（6000 次迭代，lr 1e-4，batch 21，数据为从 Matrix-Pano 裁剪的 20 万条片段）。

消融（480p、5K 样本子集）：将点云引导换成网格引导后所有指标均改善——PSNR 23.4 → 23.8，FVD 260 → 242，旋转误差 0.0410 → 0.0359，平移误差 0.0375 → 0.0344。

## 2. 将全景视频提升为 3D——两条路线

**基于优化（质量路线）。** 每 5 帧取一个关键帧，用 MoGe 估计各关键帧全景深度，最小二乘配准对齐深度图，以融合点云**初始化 3DGS**（初始化对 3DGS 质量影响极大）。每个全景关键帧裁剪为 **12 张透视图像**，经 StableSR 超分后送入标准 3DGS 优化流水线，使用 L1 光度损失。

**前馈式（速度路线）——大全景重建模型（PanoramaLRM）。** 受 Wonderland 启发，用 Transformer **直接从生成的视频潜变量**预测 3D 高斯属性（而非解码后的像素——潜变量在感知上与图像等价，且远比图像 token 便宜）。视频潜变量与球面 Plücker 位姿嵌入分别 patchify 为等长 token 序列，逐通道拼接后经过 Transformer 块；**DPT 头**加 3D 反卷积（时间维上采样）输出 12 通道高斯属性体（RGB 3、尺度 3、旋转四元数 4、不透明度 1、深度 1）。两个训练细节很关键：

- **监督在透视域而非全景域。** 用透视 3DGS 光栅化器直接渲染整幅全景会产生稀疏伪影，因此每幅全景被拆成 12 个透视补丁（512×512，随机 FoV 60–120°），每步随机采一个；参考集混合上下文帧、插值视角与外推视角（每次迭代 32 个视角），避免对观测相机过拟合。
- **两阶段训练。** 视频潜变量只携带外观、不含几何，因此从潜变量估计深度是难点。第一阶段训练深度（用绝对深度而非逆深度，强调近处几何）加 RGB 谐波损失；第二阶段**冻结深度参数**，用 MSE + LPIPS 训练其余高斯属性。单阶段联合训练无法稳定收敛，第二阶段解冻深度则深度逐渐退化——消融展示了这两种失败模式。

## 3. Matrix-Pano 数据集

现有全景视频数据集（WEB360、PanoWan/360-1M）只有视频-文本对，**没有相机位姿和深度**，阻碍了轨迹条件生成与 3D 重建研究。Matrix-Pano 是首个带完整几何标注的大规模合成全景数据集：

- **116,759 条静态全景视频序列**，分辨率 1024×2048，在 **Unreal Engine 5** 中基于 504 个高质量室内外场景渲染，涵盖多种天气与光照。
- **轨迹采样**：检测可行走表面，Delaunay 三角化，随机取两个顶点，跑 Dijkstra 最短路，再做拉普拉斯平滑；只保留超过 18 米的路径。用包围盒碰撞检测剔除穿模轨迹。
- **过滤**：Video-LLaMA3 自动评估细节/语义/运动丰富度；人工审核首帧；Video-LLaMA3 同时生成文本标注。
- 附录详细介绍了基于 MRQ 的定制 UE5 渲染管线：每帧六方向同步采集、禁用所有屏幕空间后处理（局部曝光、暗角、泛光）、曝光锁定在 10.5、为跨视角一致性调优 Lumen——正是这些不起眼的工程保证全景真值无缝。

## 4. 结果

**全景视频生成**（对比 360DVD、Imagine360、GenEx）——优势巨大：

| 模型 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FID ↓ | FVD ↓ |
|---|---|---|---|---|---|
| GenEx（最强基线） | 16.1 | 0.600 | 0.380 | 42.2 | 1110 |
| Matrix-3D 480p | 23.7 | 0.722 | 0.0776 | 15.4 | 234 |
| Matrix-3D 720p | 23.9 | 0.747 | 0.0907 | 11.3 | 140 |

**相机引导生成**（裁剪为 90° FoV 透视视频，对比 ViewCrafter 与 TrajectoryCrafter，三者用相同深度初始化）：Matrix-3D 720p 达到 PSNR 24.3 / SSIM 0.777 / FVD 165，位姿精度最优（Rerr 0.0306、Terr 0.0297，对比 TrajectoryCrafter 的 0.0338/0.0488）。

**3D 世界重建**（对比全景 3DGS 优化方法 ODGS）：

| 方法 | PSNR ↑ | LPIPS ↓ | SSIM ↑ | 耗时 (s) ↓ |
|---|---|---|---|---|
| ODGS | 22.04 | 0.444 | 0.673 | 745 |
| Matrix-3D 前馈式 | 22.30 | 0.389 | 0.647 | **10** |
| Matrix-3D 优化式 | **27.62** | **0.294** | **0.816** | 571 |

前馈模型 10 秒即达到 ODGS 的质量（ODGS 需 745 秒，约 75× 加速）；优化路线以约 1.6× ODGS 的耗时换来比前馈路线高 5.3 dB 的 PSNR。与 WorldLabs 的定性对比显示 Matrix-3D 场景在显著更长的可导航距离内保持完整；生成的世界支持**无尽探索**：走完一段轨迹后环顾四周、换个方向，即可生成下一段场景。

**局限**（论文自述）：端到端推理慢——单场景需数十分钟，源自视频扩散主干；Matrix-Pano 在半透明/镂空区域（树、栅栏）偶有深度不连续；从视频潜变量估计深度本质上困难，因为视频 VAE 只编码外观。生成场景仅覆盖*已见*内容——真正未见区域的幻觉生成、可编辑世界与动态场景被列为未来工作。

## 对本知识库的意义

Matrix-3D 是[清华综述](world-models.md)分类中**显式 3D 分支**世界生成最清晰的范例：不同于在生成时即时重渲染帧的隐式视频世界模型（[WorldPlay](worldplay.md) 路线），它把生成一次性摊销为持久的 [3D 高斯泼溅](../real-time-rendering/3d-gaussian-splatting.md)资产——几何一致性因而是*免费*的，因为世界真实存在；但代价是失去 WorldPlay 的开放性（文本触发事件、无限流式生成），并需预先付出数十分钟。其条件化技巧——渲染一份诚实的残缺几何（带黑色不可见面的网格），让视频扩散来补全未知——与 HunyuanWorld 的全景-网格流水线和 Voyager 的点云条件化是同一份契约，而其网格 vs. 点云消融是"条件几何的渲染质量是整个方法族的一阶项"这一论断最干净的证据。Matrix-Pano 也回应了综述的数据瓶颈主题：带位姿 + 深度的全景视频数据此前根本不存在于大规模。

## 参见

- [WorldPlay](worldplay.md) —— 隐式对照：用记忆维持一致性的实时视频世界模型，而非烘焙 3D 资产。Matrix-3D 换来完美一致性与自由相机，WorldPlay 换来速度与开放式流式生成。
- [HunyuanWorld 1.0](hunyuanworld-1.md) —— 同样押注全景图的显式方法兄弟，但经由分层全景网格提升为 3D，而非"全景视频 → 3DGS"流水线。
- [Voyager](voyager.md) —— 视频扩散 + 点云几何缓存；Matrix-3D 的网格渲染消融正是对 Voyager 式点云条件化的直接批评。
- [WonderWorld](wonderworld.md) —— 更早的单图交互式 3D 场景生成（快速高斯面元）；Matrix-3D 以其交互性换来全向覆盖与重建质量。
- [世界模型——理解世界还是预测未来（清华综述）](world-models.md) —— 分类框架；Matrix-3D 位于显式表征、"先生成再重建"一侧。
- [3D 高斯泼溅实时辐射场渲染](../real-time-rendering/3d-gaussian-splatting.md) —— Matrix-3D 两条重建路线共同输出的显式表示。
