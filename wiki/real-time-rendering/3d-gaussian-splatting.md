# 3D Gaussian Splatting for Real-Time Radiance Field Rendering

> Sources: Kerbl, Kopanas, Leimkühler, Drettakis (Inria / Université Côte d'Azur / MPI für Informatik), 2023-08 (ACM TOG 42(4), SIGGRAPH 2023)
> Raw: [../../raw/real-time-rendering/2023-08-3d-gaussian-splatting.md](../../raw/real-time-rendering/2023-08-3d-gaussian-splatting.md)
> Updated: 2026-07-22

## Overview

3D Gaussian Splatting (Kerbl et al., SIGGRAPH 2023) delivers the quality of a radiance field at **real-time (≥30 fps, in practice 130–200 fps) 1080p rendering** with **minutes** of training — closing the two gaps that made [NeRF](nerf-neural-radiance-fields.md) impractical. Instead of an MLP queried hundreds of times per ray, it represents the scene **explicitly** as a few million **anisotropic 3D Gaussians** (position, covariance, opacity, spherical-harmonic color), initialized from an SfM point cloud and rendered by a **tile-based differentiable rasterizer** that sorts Gaussians by depth per tile and alpha-blends them front-to-back — no neural network at render time. Optimization interleaves gradient descent with **adaptive density control** (cloning/splitting Gaussians where the image is under/over-reconstructed, pruning transparent ones). It matches or beats Mip-NeRF360 in quality while rendering ~1000× faster. In the [mesh-reconstruction-from-images taxonomy](mesh-reconstruction-from-images-overview.md) it is the **explicit-Gaussian** route: fast and high-quality for view synthesis, but a *point cloud, not a mesh* — extracting geometry needs a separate surfel/TSDF post-process, which is why it explicitly lists "no mesh" as a limitation.

## The representation

A scene is an unstructured set of 3D Gaussians, each `G(x) = exp(−½ xᵀ Σ⁻¹ x)` centered at mean **μ**, with:
- a full **3D covariance Σ** (anisotropic — the Gaussian is an oriented ellipsoid),
- an **opacity α**,
- **spherical-harmonic** coefficients for view-dependent color.

**Keeping Σ valid under optimization** is the key modeling trick. A covariance must stay positive semi-definite, which gradient descent won't respect if you optimize Σ's 6 entries directly. So they factor it like an ellipsoid's configuration:

    Σ = R S Sᵀ Rᵀ

with **R** a rotation (unit quaternion) and **S** a diagonal scale. Optimize q and s independently; Σ is PSD by construction. Gradients are derived analytically (not autodiff) for speed.

**Color** uses SH up to degree 3 (16 coeffs/channel), introduced **progressively** — diffuse term first, one band added every 1000 iters — to avoid garbage view-dependent color where angular coverage is thin.

## Differentiable splatting

A 3D Gaussian projects to a **2D Gaussian** in image space via EWA splatting (Zwicker et al. 2001): with view transform `W` and Jacobian `J` of the affine-approximated projection,

    Σ' = J W Σ Wᵀ Jᵀ   (upper-left 2×2 block).

The **tile-based rasterizer** is what makes it fast:
1. Split the screen into **16×16 tiles**.
2. Cull Gaussians against the frustum (99% confidence) and each tile.
3. Instantiate each Gaussian once per overlapped tile, give it a **64-bit key = (tile ID | view-space depth)**, and do **one global GPU radix sort** — so sorting is per-tile, never per-pixel.
4. Per tile, a thread block loads sorted Gaussians into shared memory and **α-blends front-to-back**: `C = Σ c_i α_i ∏_{j<i}(1−α_j)`, stopping when opacity saturates.

This is the *same compositing equation as NeRF's volume rendering*, but the ordering comes from an explicit depth sort rather than ray-marching a field, and there is **no MLP** — hence the speed. The backward pass traverses back-to-front and recovers intermediate opacities by dividing out each α (no unbounded per-pixel storage; unlike Pulsar, every Gaussian gets gradients).

## Adaptive density control

Initialize from the **COLMAP SfM** sparse points, one isotropic Gaussian each (scale = mean distance to 3 nearest neighbors). Every 100 iters, look at the **view-space position gradient** `∇_p L`; where it's large:
- **Clone** (under-reconstruction, small Gaussians): duplicate and shift along the gradient — adds coverage.
- **Split** (over-reconstruction, large Gaussians): replace with two, scale ÷1.6, positions sampled from the original — adds detail.

Prune Gaussians with `α < ε_α` or excessive extent. Every 3000 iters **reset all opacities to ~0** so the optimizer re-grows only what's needed, culling near-camera "floaters." This is how the Gaussian count adapts (grows and shrinks) to scene complexity during training.

## Optimization and cost

Loss `L = (1−λ)L₁ + λ·L_D-SSIM`, λ=0.2. SGD; opacity via sigmoid, scale via exp; warm-up at 4× downsampled resolution. Converges to **1–5 M Gaussians**, **35–51 min on an A6000**.

## Results

Real scenes (Mip-NeRF360 / Tanks&Temples / Deep Blending), Ours-30K:
- **Real-time:** 134–197 fps @ 1080p vs Mip-NeRF360's 0.06–0.14 fps (~1000×).
- **Quality:** PSNR 27.21 ≈ Mip-NeRF360 27.69 on Mip-NeRF360; *beats* it on Tanks&Temples (23.14 vs 22.22) and Deep Blending (29.41 vs 29.40).
- **Training:** 26–42 min vs Mip-NeRF360's **48 h**; on par with InstantNGP (5–8 min) for the 7K variant.
- **Cost — memory:** 270–734 MB models (far larger than NeRF's ~5 MB / InstantNGP's ~13–48 MB).

## Limitations

- **Memory-heavy:** >20 GB peak training (unoptimized), hundreds of MB at render.
- **Artifacts:** coarse anisotropic blobs in poorly-observed regions; **popping** from large Gaussians + simple visibility (guard-band rejection, sudden blend-order switches); elongated/splotchy shapes; no regularization.
- Very large (urban) scenes may need a lower position learning rate.
- **No mesh:** produces a point cloud, not geometry — mesh extraction (surfelize + Poisson, or TSDF fusion) is a separate post-process, and later work (SuGaR, 2DGS, Gaussian Opacity Fields) exists specifically to fix this.

## See Also

- [NeRF — Neural Radiance Fields for View Synthesis](nerf-neural-radiance-fields.md) — the implicit-MLP predecessor 3DGS accelerates; same volume-compositing math and posed-image supervision, opposite representation choice (queried field vs explicit point cloud) with opposite speed/memory trade-offs.
- [NeuS — Learning Neural Implicit Surfaces by Volume Rendering](neus-neural-implicit-surfaces.md) — the SDF route to *clean geometry*; contrast with 3DGS, which optimizes for image quality/speed and leaves clean mesh extraction to follow-up work.
- [Mesh Reconstruction from Images — Four Representation Routes](mesh-reconstruction-from-images-overview.md) — positions 3DGS as the explicit-Gaussian route and details the surfel/TSDF post-processes for turning Gaussians into a mesh.
- [Neural Rendering in UE5](neural-rendering-ue5.md) — the production side: the 3DGS-to-Nanite pipeline that ingests Gaussian captures into a real-time game engine.
- [nvdiffrast — Modular Primitives for High-Performance Differentiable Rendering](nvdiffrast-modular-differentiable-rendering.md) — the other real-time differentiable renderer; both exploit GPU rasterization, but nvdiffrast rasterizes triangle meshes with hardware and 3DGS software-splats sorted Gaussians.

---

# 中文版本

# 3D Gaussian Splatting（实时辐射场渲染）

> 来源：Kerbl、Kopanas、Leimkühler、Drettakis（Inria / 蔚蓝海岸大学 / MPI 信息学研究所），2023-08（ACM TOG 42(4)，SIGGRAPH 2023）
> 原始资料：[../../raw/real-time-rendering/2023-08-3d-gaussian-splatting.md](../../raw/real-time-rendering/2023-08-3d-gaussian-splatting.md)

## 概述

3D Gaussian Splatting（Kerbl 等，SIGGRAPH 2023）以**分钟级**训练实现了辐射场的质量，同时做到 **1080p 实时渲染（≥30 fps，实际 130–200 fps）**——弥合了让 [NeRF](nerf-neural-radiance-fields.md) 不实用的两大缺口。它不再用每条射线查询数百次的 MLP，而是把场景**显式**表示为数百万个**各向异性 3D 高斯**（位置、协方差、不透明度、球谐颜色），从 SfM 点云初始化，并由**分块可微光栅化器**渲染——按分块对高斯做深度排序、从前到后 alpha 混合，渲染时**无神经网络**。优化过程把梯度下降与**自适应密度控制**交替进行（在图像欠/过重建处克隆/分裂高斯、剪除透明高斯）。它在质量上匹敌甚至超过 Mip-NeRF360，而渲染快约 1000×。在[图像 Mesh 重建分类](mesh-reconstruction-from-images-overview.md)中它是**显式高斯**路线：视图合成又快又好，但是*点云而非网格*——提取几何需要单独的 surfel/TSDF 后处理，这正是它把"无网格"明确列为局限的原因。

## 表示

场景是一组无结构的 3D 高斯，每个 `G(x) = exp(−½ xᵀ Σ⁻¹ x)`，中心为均值 **μ**，带有：
- 完整的 **3D 协方差 Σ**（各向异性——高斯是一个定向椭球），
- **不透明度 α**，
- 用于视角相关颜色的**球谐**系数。

**在优化中保持 Σ 有效**是关键建模技巧。协方差必须保持半正定，而直接优化 Σ 的 6 个元素梯度下降不会遵守这一点。于是他们像描述椭球姿态那样分解它：

    Σ = R S Sᵀ Rᵀ

其中 **R** 是旋转（单位四元数）、**S** 是对角缩放。独立优化 q 和 s；Σ 由构造保证半正定。梯度**解析**推导（非 autodiff）以求速度。

**颜色**用至多 3 阶 SH（每通道 16 系数），**渐进**引入——先漫反射项，每 1000 次迭代加一个 band——以避免在角度覆盖稀疏处产生垃圾视角相关颜色。

## 可微 splatting

3D 高斯经 EWA splatting（Zwicker 等 2001）投影为图像空间中的 **2D 高斯**：给定视变换 `W` 与仿射近似投影的雅可比 `J`，

    Σ' = J W Σ Wᵀ Jᵀ   （取左上 2×2 块）。

使其快的是**分块光栅化器**：
1. 把屏幕切成 **16×16 分块**。
2. 对视锥（99% 置信）和每个分块剔除高斯。
3. 每个高斯在其覆盖的每个分块中实例化一次，赋予 **64 位键 = (分块 ID | 视空间深度)**，做**一次全局 GPU 基数排序**——因此排序是按分块、绝不逐像素。
4. 每个分块由一个线程块把已排序高斯载入共享内存，**从前到后 α 混合**：`C = Σ c_i α_i ∏_{j<i}(1−α_j)`，不透明度饱和即停止。

这与 *NeRF 体渲染的合成方程相同*，但次序来自显式深度排序而非对场做射线步进，且**无 MLP**——故而快。反向过程从后到前遍历，通过除掉每个 α 来恢复中间不透明度（无无界逐像素存储；不同于 Pulsar，每个高斯都得到梯度）。

## 自适应密度控制

从 **COLMAP SfM** 稀疏点初始化，每点一个各向同性高斯（尺度 = 到 3 个最近邻的平均距离）。每 100 次迭代查看**视空间位置梯度** `∇_p L`；在其较大处：
- **克隆**（欠重建、小高斯）：复制并沿梯度平移——增加覆盖。
- **分裂**（过重建、大高斯）：替换为两个，尺度 ÷1.6，位置从原高斯采样——增加细节。

剪除 `α < ε_α` 或范围过大的高斯。每 3000 次迭代**把所有不透明度重置为 ~0**，让优化器只重新长出所需部分，剔除相机附近的"漂浮物"。这就是高斯数量在训练中随场景复杂度自适应（增减）的方式。

## 优化与开销

损失 `L = (1−λ)L₁ + λ·L_D-SSIM`，λ=0.2。SGD；不透明度经 sigmoid、尺度经 exp；在 4× 下采样分辨率上预热。收敛到 **1–5 M 高斯**，**A6000 上 35–51 分钟**。

## 结果

真实场景（Mip-NeRF360 / Tanks&Temples / Deep Blending），Ours-30K：
- **实时：** 1080p 下 134–197 fps，对比 Mip-NeRF360 的 0.06–0.14 fps（约 1000×）。
- **质量：** 在 Mip-NeRF360 上 PSNR 27.21 ≈ Mip-NeRF360 27.69；在 Tanks&Temples（23.14 vs 22.22）与 Deep Blending（29.41 vs 29.40）上*超过*它。
- **训练：** 26–42 分钟 vs Mip-NeRF360 的 **48 小时**；7K 变体与 InstantNGP（5–8 分钟）相当。
- **代价——内存：** 模型 270–734 MB（远大于 NeRF 的 ~5 MB / InstantNGP 的 ~13–48 MB）。

## 局限

- **内存重：** 训练峰值 >20 GB（未优化），渲染时数百 MB。
- **伪影：** 观测不足区域出现粗糙各向异性斑块；大高斯 + 简单可见性导致**popping**（guard-band 剔除、混合次序突变）；拉长/斑驳形状；无正则化。
- 超大（城市）场景可能需要更低的位置学习率。
- **无网格：** 产出点云而非几何——网格提取（surfelize + 泊松，或 TSDF 融合）是单独的后处理，后续工作（SuGaR、2DGS、Gaussian Opacity Fields）正是为修复这一点而生。

## 参见

- [NeRF —— 用于视图合成的神经辐射场](nerf-neural-radiance-fields.md) —— 3DGS 加速的隐式 MLP 前身；相同的体合成数学与带位姿图像监督，相反的表示选择（被查询的场 vs 显式点云）与相反的速度/内存取舍。
- [NeuS —— 通过体渲染学习神经隐式表面](neus-neural-implicit-surfaces.md) —— 通往*干净几何*的 SDF 路线；对比 3DGS——后者为图像质量/速度而优化，把干净网格提取留给后续工作。
- [基于图像的 Mesh 重建 —— 四条表示路线](mesh-reconstruction-from-images-overview.md) —— 把 3DGS 定位为显式高斯路线，并详述把高斯变成网格的 surfel/TSDF 后处理。
- [Neural Rendering in UE5](neural-rendering-ue5.md) —— 生产侧：把高斯采集导入实时游戏引擎的 3DGS-to-Nanite 管线。
- [nvdiffrast：面向高性能可微渲染的模块化基元](nvdiffrast-modular-differentiable-rendering.md) —— 另一个实时可微渲染器；两者都利用 GPU 光栅化，但 nvdiffrast 用硬件光栅化三角网格，3DGS 用软件 splat 已排序的高斯。
