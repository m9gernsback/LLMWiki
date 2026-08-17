# NeRF — Neural Radiance Fields for View Synthesis

> Sources: Mildenhall, Srinivasan, Tancik, Barron, Ramamoorthi, Ng (UC Berkeley / Google / UCSD), 2020-03 (ECCV 2020)
> Raw: [../../raw/real-time-rendering/2020-03-nerf-neural-radiance-fields.md](../../raw/real-time-rendering/2020-03-nerf-neural-radiance-fields.md)
> Updated: 2026-07-22

## Overview

NeRF (Mildenhall et al., ECCV 2020) synthesizes photorealistic novel views of a scene by fitting a single MLP that maps a **5D coordinate** — 3D position `(x,y,z)` + 2D viewing direction `(θ,φ)` — to a color `c` and a volume density `σ`. To render a pixel it casts a ray, queries the MLP at points along it, and composites them with classic **differentiable volume rendering**. Because the whole image-formation is differentiable, the only supervision needed is a set of posed images and an L2 pixel loss. Two tricks make it work: **positional encoding** (Fourier features that defeat the MLP's spectral bias toward low frequencies) and **hierarchical sampling** (a coarse network's density guides where a fine network samples). NeRF beat all prior view-synthesis methods on synthetic and real datasets, storing an entire scene in ~5 MB of weights — but it is slow: ~1–2 days to train and ~30 s to render a frame. It is the origin point of the "neural radiance field" line, and the **implicit-field** route in the [mesh-reconstruction-from-images taxonomy](mesh-reconstruction-from-images-overview.md): NeRF learns a density field, and a mesh (if wanted) is extracted afterward by Marching Cubes on a density isosurface — which is exactly the noisy-surface problem [NeuS](neus-neural-implicit-surfaces.md) later fixes.

## The representation

The scene is a continuous function `F_Θ: (x, d) → (c, σ)`:
- **x** = 3D position, **d** = viewing direction (unit vector), **c** = RGB, **σ** = volume density.
- **Multiview consistency is baked into the architecture:** σ depends *only* on position, while color may depend on position *and* direction. So every viewpoint agrees on whether a point is occupied (geometry is consistent), yet appearance can vary with angle to capture specular / non-Lambertian effects. Fig. 4 shows removing view-dependence kills specular highlights.

**MLP:** an 8-layer × 256-wide ReLU trunk (with a skip connection re-injecting the encoded position at layer 5, à la DeepSDF) outputs σ and a 256-d feature; that feature is concatenated with the encoded direction and passed through one 128-wide layer to a sigmoid RGB. Density before direction, color after — that ordering is what enforces consistency.

## Positional encoding: beating spectral bias

MLPs are biased toward **low-frequency** functions, so a raw-coordinate NeRF renders blurry. NeRF composes the network with a fixed, non-learned Fourier mapping `F_Θ = F'_Θ ∘ γ`:

    γ(p) = ( sin(2⁰πp), cos(2⁰πp), …, sin(2^{L−1}πp), cos(2^{L−1}πp) )

applied per coordinate. **L = 10 for position** (chosen so 2^L≈1024 exceeds the highest image frequency) and **L = 4 for direction**. This was the single largest ablation gain: **28.77 → 31.01 dB PSNR**. (This same idea — lifting inputs into a high-frequency basis — recurs everywhere in neural fields.)

## Volume rendering

The expected color of a ray `r(t) = o + t·d` is

    C(r) = ∫ T(t) σ(r(t)) c(r(t),d) dt,   T(t) = exp(−∫ σ ds),

where **T(t)** is accumulated transmittance — the probability the ray reaches `t` unobstructed. Discretized with **stratified sampling** (one uniform sample per bin, so the network sees continuous positions and doesn't overfit a fixed grid):

    Ĉ(r) = Σ_i T_i · α_i · c_i,   α_i = 1 − exp(−σ_i δ_i),   T_i = exp(−Σ_{j<i} σ_j δ_j).

This is exactly **alpha compositing** with `α_i` derived from density, and it is trivially differentiable — the reason NeRF trains from images alone.

## Hierarchical sampling

Uniformly sampling a ray wastes the network on empty/occluded space. NeRF runs **two** networks:
1. **Coarse:** N_c=64 stratified samples. Its compositing weights `w_i = T_i·α_i`, normalized, form a piecewise-constant PDF along the ray.
2. **Fine:** N_f=128 extra samples drawn from that PDF (inverse-transform sampling), then the fine network evaluates all 64+128 points.

The coarse density thus acts as a learned importance sampler, concentrating capacity on visible surfaces.

## Training and cost

Loss is L2 on **both** coarse and fine renders (so the coarse weights stay meaningful for guiding the fine pass):

    L = Σ_r [ ‖Ĉ_c(r) − C(r)‖² + ‖Ĉ_f(r) − C(r)‖² ].

Posed images (real scenes: COLMAP poses, NDC parameterization), 4096 rays/batch, Adam 5e-4→5e-5, 100k–300k iters, ~1–2 days on one V100. Weights ≈ **5 MB** (≈3000× smaller than LLFF's 15 GB/scene) — but rendering needs ~256 queries/ray, ~30 s/frame.

## Results

PSNR↑ / SSIM↑ / LPIPS↓, beating SRN, Neural Volumes, and LLFF everywhere:

| Dataset | Best baseline | NeRF |
|---|---|---|
| Diffuse Synthetic 360° | LLFF 34.38 | **40.15** / 0.991 / 0.023 |
| Realistic Synthetic 360° | NV 26.05 | **31.01** / 0.947 / 0.081 |
| Real Forward-Facing | LLFF 24.13 | **26.50** / 0.811 / 0.250 |

The gap is largest on complex geometry and non-Lambertian materials.

## Limitations

- **Slow:** ~256 queries/ray → ~30 s/frame, nowhere near real-time (the problem [3DGS](3d-gaussian-splatting.md) solves).
- **Opaque:** scene lives in MLP weights; hard to inspect or debug vs. a voxel grid or mesh.
- **Training:** 1–2 days/scene.
- Needs good angular coverage of input views.

## See Also

- [3D Gaussian Splatting for Real-Time Radiance Field Rendering](3d-gaussian-splatting.md) — the explicit, real-time answer to NeRF: same posed-image + photometric-loss setup and the same volume-rendering compositing math, but an explicit Gaussian point cloud + tile rasterizer instead of a queried MLP, trading NeRF's compactness for 100×+ speed.
- [NeuS — Learning Neural Implicit Surfaces by Volume Rendering](neus-neural-implicit-surfaces.md) — fixes NeRF's noisy extracted geometry by replacing the density field with an SDF and deriving an unbiased density-from-SDF, so the zero level-set is a clean surface.
- [Mesh Reconstruction from Images — Four Representation Routes](mesh-reconstruction-from-images-overview.md) — situates NeRF as the implicit radiance-field route among explicit-mesh (nvdiffrast/Large Steps), implicit-SDF (DeepSDF), and Gaussian (3DGS) approaches.
- [nvdiffrast — Modular Primitives for High-Performance Differentiable Rendering](nvdiffrast-modular-differentiable-rendering.md) — the rasterization-based differentiable renderer; contrast NeRF's volume rendering (soft, ray-marched, GI-free but occlusion-soft) with nvdiffrast's hardware-pipeline rasterization.
- [DeepSDF — Learning Continuous SDFs for Shape Representation](../deep-learning/deep-sdf.md) — NeRF borrows its skip-connection MLP design; DeepSDF is the implicit-shape counterpart that NeuS marries to NeRF's volume rendering.

---

# 中文版本

# NeRF —— 用于视图合成的神经辐射场

> 来源：Mildenhall、Srinivasan、Tancik、Barron、Ramamoorthi、Ng（UC Berkeley / Google / UCSD），2020-03（ECCV 2020）
> 原始资料：[../../raw/real-time-rendering/2020-03-nerf-neural-radiance-fields.md](../../raw/real-time-rendering/2020-03-nerf-neural-radiance-fields.md)

## 概述

NeRF（Mildenhall 等，ECCV 2020）通过拟合一个 MLP 来合成场景的逼真新视图，该 MLP 把一个 **5D 坐标**——3D 位置 `(x,y,z)` + 2D 观察方向 `(θ,φ)`——映射到颜色 `c` 与体密度 `σ`。渲染一个像素时，它投出一条射线，在射线上采样点处查询 MLP，再用经典的**可微体渲染**把它们合成。由于整个成像过程可微，唯一需要的监督就是一组带位姿的图像加一个 L2 像素损失。两个关键技巧使其奏效：**位置编码**（用傅里叶特征击败 MLP 偏好低频的谱偏置）和**分层采样**（用粗网络的密度引导细网络的采样位置）。NeRF 在合成与真实数据集上全面超越以往的视图合成方法，把整个场景存进约 5 MB 的权重里——但它慢：训练约 1–2 天、渲染一帧约 30 秒。它是"神经辐射场"这条脉络的起点，也是[图像 Mesh 重建分类](mesh-reconstruction-from-images-overview.md)中的**隐式场**路线：NeRF 学的是密度场，若要网格则事后在密度等值面上跑 Marching Cubes——而这正是 [NeuS](neus-neural-implicit-surfaces.md) 后来修复的"表面噪声"问题。

## 表示

场景是连续函数 `F_Θ: (x, d) → (c, σ)`：
- **x** = 3D 位置，**d** = 观察方向（单位向量），**c** = RGB，**σ** = 体密度。
- **多视角一致性被写进架构里：** σ *只*依赖位置，而颜色可依赖位置*和*方向。于是每个视角对某点是否被占据的判断一致（几何一致），而外观又能随角度变化以刻画高光/非朗伯效果。图 4 显示去掉视角依赖会丢失镜面高光。

**MLP：** 8 层 × 256 宽的 ReLU 主干（在第 5 层用跳连重新注入编码后的位置，效仿 DeepSDF）输出 σ 和一个 256 维特征；该特征与编码后的方向拼接，经一层 128 宽后接 sigmoid 输出 RGB。密度在方向之前、颜色在方向之后——正是这个次序保证了一致性。

## 位置编码：击败谱偏置

MLP 偏好**低频**函数，所以直接喂原始坐标的 NeRF 渲染会很糊。NeRF 用一个固定、非学习的傅里叶映射复合网络 `F_Θ = F'_Θ ∘ γ`：

    γ(p) = ( sin(2⁰πp), cos(2⁰πp), …, sin(2^{L−1}πp), cos(2^{L−1}πp) )

逐坐标施加。**位置 L = 10**（选它使 2^L≈1024 超过图像最高频率），**方向 L = 4**。这是消融中最大的单项收益：**PSNR 28.77 → 31.01 dB**。（把输入抬升到高频基这一思路，在神经场里无处不在。）

## 体渲染

射线 `r(t) = o + t·d` 的期望颜色为

    C(r) = ∫ T(t) σ(r(t)) c(r(t),d) dt,   T(t) = exp(−∫ σ ds),

其中 **T(t)** 是累积透射率——射线无遮挡到达 `t` 的概率。用**分层采样**离散化（每个 bin 均匀采一个样，使网络看到连续位置、不至于过拟合固定网格）：

    Ĉ(r) = Σ_i T_i · α_i · c_i,   α_i = 1 − exp(−σ_i δ_i),   T_i = exp(−Σ_{j<i} σ_j δ_j)。

这正是以密度导出的 `α_i` 做的**alpha 合成**，且平凡可微——这正是 NeRF 仅凭图像即可训练的原因。

## 分层采样

沿射线均匀采样会把网络浪费在空/被遮挡的空间上。NeRF 跑**两个**网络：
1. **粗网络：** N_c=64 个分层样本。其合成权重 `w_i = T_i·α_i` 归一化后，构成沿射线的分段常数 PDF。
2. **细网络：** 从该 PDF 再抽 N_f=128 个样本（逆变换采样），细网络在全部 64+128 个点上求值。

粗密度因此充当学习到的重要性采样器，把容量集中到可见表面。

## 训练与开销

损失是对**粗、细两者**的 L2（以保持粗权重对引导细采样有意义）：

    L = Σ_r [ ‖Ĉ_c(r) − C(r)‖² + ‖Ĉ_f(r) − C(r)‖² ]。

带位姿图像（真实场景：COLMAP 位姿、NDC 参数化），4096 射线/批，Adam 5e-4→5e-5，100k–300k 迭代，单块 V100 约 1–2 天。权重约 **5 MB**（比 LLFF 的 15 GB/场景小约 3000×）——但渲染每条射线约 256 次查询、每帧约 30 秒。

## 结果

PSNR↑ / SSIM↑ / LPIPS↓，全面超越 SRN、Neural Volumes、LLFF：

| 数据集 | 最佳基线 | NeRF |
|---|---|---|
| Diffuse Synthetic 360° | LLFF 34.38 | **40.15** / 0.991 / 0.023 |
| Realistic Synthetic 360° | NV 26.05 | **31.01** / 0.947 / 0.081 |
| Real Forward-Facing | LLFF 24.13 | **26.50** / 0.811 / 0.250 |

在复杂几何与非朗伯材质上差距最大。

## 局限

- **慢：** 每条射线约 256 次查询 → 每帧约 30 秒，远非实时（[3DGS](3d-gaussian-splatting.md) 解决的正是这个）。
- **不透明：** 场景存在 MLP 权重里；相比体素网格或网格难以检查/调试。
- **训练：** 每场景 1–2 天。
- 需要输入视角有良好的角度覆盖。

## 参见

- [3D Gaussian Splatting（实时辐射场渲染）](3d-gaussian-splatting.md) —— NeRF 的显式、实时答案：相同的带位姿图像 + 光度损失设置、相同的体渲染合成数学，但用显式高斯点云 + 分块光栅化器取代被查询的 MLP，以 NeRF 的紧凑性换取 100×+ 的速度。
- [NeuS —— 通过体渲染学习神经隐式表面](neus-neural-implicit-surfaces.md) —— 用 SDF 取代密度场并推导无偏的"SDF→密度"，使零等值面成为干净表面，从而修复 NeRF 提取几何的噪声问题。
- [基于图像的 Mesh 重建 —— 四条表示路线](mesh-reconstruction-from-images-overview.md) —— 把 NeRF 定位为隐式辐射场路线，与显式网格（nvdiffrast/Large Steps）、隐式 SDF（DeepSDF）、高斯（3DGS）并列。
- [nvdiffrast：面向高性能可微渲染的模块化基元](nvdiffrast-modular-differentiable-rendering.md) —— 基于光栅化的可微渲染器；对比 NeRF 的体渲染（软、射线步进、无 GI 但遮挡是软的）与 nvdiffrast 的硬件管线光栅化。
- [DeepSDF — 学习用于形状表示的连续 SDF](../deep-learning/deep-sdf.md) —— NeRF 借用了其跳连 MLP 设计；DeepSDF 是隐式形状对应物，NeuS 把它与 NeRF 的体渲染结合。
