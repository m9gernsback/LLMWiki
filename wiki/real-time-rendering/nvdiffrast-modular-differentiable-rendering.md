# nvdiffrast — Modular Primitives for High-Performance Differentiable Rendering

> Sources: Laine, Hellsten, Karras, Seol, Lehtinen, Aila (NVIDIA / Aalto), 2020-12
> Raw: [../../raw/real-time-rendering/2020-12-modular-primitives-differentiable-rendering.md](../../raw/real-time-rendering/2020-12-modular-primitives-differentiable-rendering.md)
> Updated: 2026-07-22 (added Large Steps + NeRF/NeuS/3DGS cross-references)

## Overview

nvdiffrast (Laine et al., ACM TOG 2020) is a differentiable renderer that, instead of inventing a new soft/probabilistic image-formation model, **differentiates the standard hardware graphics pipeline** by decomposing it into four modular, backprop-capable primitives — rasterization, attribute interpolation, texture filtering, and antialiasing. Each primitive is a PyTorch/TensorFlow op with a fixed tensor I/O interface; shading lives entirely in the host AD framework via deferred shading. By leveraging the OpenGL hardware rasterizer (with OpenGL/CUDA interop so data never leaves the GPU), it renders complex, high-resolution, occluded scenes 1–3+ orders of magnitude faster than prior differentiable rasterizers (SoftRas, PyTorch3D) while producing correct, occlusion-consistent gradients. Its guiding premise: a primitive that has no effect on the image (off-screen or occluded) must receive a **zero gradient** — unlike the "soft" approaches that leak gradients through blurred/transparent surfaces.

## The design philosophy: differentiate the real pipeline

Prior high-performance differentiable renderers modify image formation to make coverage a continuous function of vertex positions:

- **Soft Rasterizer (SoftRas)** rasterizes each triangle as a probabilistic blur cloud — opaque surfaces become transparent at edges, giving an *incorrect image* and requiring parameter tuning to trade image correctness against gradient quality.
- **DIB-R** point-samples color and outputs a blurred alpha channel; visibility gradients need reference alpha masks, are affected by all triangles regardless of occlusion, and vanish for silhouettes in front of other geometry (fails with a skybox behind the mesh → not general-purpose).
- **Neural Mesh Rendering (NMR)** hallucinates image-based edge gradients in the backward pass that are *inconsistent with the forward image*.

Monte-Carlo path-tracing renderers (Li et al. 2018; Mitsuba 2) give physically correct gradients including global illumination, but rendering costs seconds-to-minutes — far too slow for a loop run millions of times.

nvdiffrast's stance: keep the exact hardware image-formation principles (so gradients are consistent with the forward image and occlusion is respected), and add correct visibility gradients only via a separate analytic antialiasing stage. It accepts the same practical premise as Mitsuba 2's reparameterization — handling the common, simple visibility cases is sufficient — but delivers it at real-time speeds. The one capability it deliberately omits is **GI**: shading is local (no interreflections/shadows unless the user models them).

### Design goals and choices

Goals: **G1 Efficiency** (high-res, complex, occluded scenes), **G2 Minimalism** (integrate with AD frameworks without duplicating features), **G3 Freedom** (arbitrary user shading and geometry parameterization), **G4 Quality** (proper texture filtering).

Key choices: **C1** four modular primitives; **C2** positions/textures are tensors; **C3** operate in **clip space** (the user does world/view/projection transforms — but not perspective division — in the AD framework, mirroring the geometry/pixel split of real graphics APIs); **C4** **deferred shading** (compute per-pixel surface factors into an image-space grid, then shade with plain dense tensor ops outside the renderer); **C5** image-space antialiasing; **C6** triangle meshes (to exploit the hardware rasterizer).

## The four primitives

All primitives use barycentric coordinates as the common base domain, which couples interpolation, texturing, and gradient flow. Forward passes are gathers; backward passes are **scatter-adds** into the input tensors, keyed by triangle ID — trivially parallel CUDA kernels. All support minibatching.

### 1. Rasterization
Consumes clip-space homogeneous vertex positions $(x_c, y_c, z_c, w_c)$. Runs through **OpenGL** (EGL for headless clusters), so rasterization is exact — no precision visibility leaks, proper frustum clipping. Forward output per sample: $(\text{ID}, u, v, z_c/w_c)$ plus a secondary buffer of the 2×2 barycentric-vs-screen Jacobian $J_{uv}$ (for texture footprints). NDC depth feeds antialiasing only and carries no gradient. Backward: analytically maps $\partial L/\partial\{u,v\}$ to $\partial L/\partial\{x_c,y_c,z_c,w_c\}$, scatter-added to vertices by triangle ID.

### 2. Interpolation
$A = u A_{i0} + v A_{i1} + (1-u-v) A_{i2}$, with optional screen-space derivatives $J_A$ for texture LOD. A notable flexibility win: **the attribute index buffer can differ from the rasterization index buffer** — matching modeler conventions (e.g. Maya) where positions and UVs are separately indexed. Bundling interpolation into rasterization would forbid this.

### 3. Texture filtering
Trilinear **MIP-mapped** fetches; fractional LOD chosen from the major-axis length of the screen-space footprint (conservative → grazing angles blur rather than alias). Mechanically identical to interpolation (four texels replace three vertices; sub-texel coords replace barycentrics). Gradients flow to texture coordinates, their screen-space derivatives, **and** the texture contents. The multiscale backward pass flattens the MIP gradient pyramid to the finest level exactly like **collapsing a Laplacian pyramid**. This is essentially the only prior differentiable renderer besides Li et al. [2018] to support filtered texture sampling — and §4.2 shows mipmapping is essential when reference images span large scale variation (**32.9 dB vs 25.6 dB** PSNR); without it, gradients pull texels toward large-area averages and wash out contrast.

### 4. Analytic antialiasing (the source of visibility gradients)
Point-sampled visibility can't produce vertex-position gradients; antialiasing converts discontinuities into smooth, differentiable changes and *must run after shading* (hence a separate stage). The method is a differentiable variant of DEAA/GPAA: detect neighboring pixel pairs with mismatched triangle IDs, fetch the nearer triangle (by NDC depth), test whether a **silhouette edge** crosses between the pixel centers, and blend colors with a weight linear in the crossing location (0 at midpoint, 50% at pixel center). A "silhouette" here includes edges with another surface behind them (unlike DIB-R, which only handles silhouettes against the background). The backward pass reuses stored forward-pass analysis to scatter-add pixel gradients to vertex positions. Coverage is exact only for axis-aligned long edges (≤1/8-pixel error for diagonals); heavily tessellated silhouettes may miss some gradients, which slows but rarely blocks optimization.

## Why it is fast: deferred shading + hardware rasterizer

Because shading is deferred to dense tensor ops and rasterization uses the hardware rasterizer with hierarchical depth tests, cost is **mostly insensitive to occluded/out-of-view geometry**. In a controlled test (128-triangle mesh repeated up to 1024×, stacked in depth vs adjacent, 1024×1024), nvdiffrast's runtime is unaffected by depth complexity, whereas PyTorch3D scales with total geometry area whether visible or not (its software rasterizer resolves visibility too late to save work), and SoftRas scales linearly with triangle count regardless. On 14 ShapeNet meshes (TITAN V, forward + gradients): at the largest case (308k triangles, 4096²) nvdiffrast runs 15.6 ms vs SoftRas 72.3 s (**×4621**) and PyTorch3D 5.57 s (**×356**); speedups shrink to single digits / ~13× at tiny meshes and 256² resolution, and grow with resolution and triangle count.

## Validation highlights

- **Tiny-triangle visibility gradients (§4.1):** inferring a unit cube's vertex positions + colors converges even at **4×4 resolution** (avg triangle ≈0.54 px) — the antialiasing gradients carry enough signal for finely tessellated meshes; 2×2 fails. Higher resolution converges faster, underscoring that raw rendering speed matters. ~25% of 4×4 runs collapse into self-intersecting meshes (an initialization sensitivity also noted for Mitsuba 2).
- **BRDF + indirect texturing (§4.3):** environment-map reflections + Phong highlight solved with just **18 lines of Python** shading — impossible in prior rasterization-based differentiable renderers without editing their internals. (Limitation: local shading can't model interreflections; use path tracing if needed.)
- **Pose optimization (§4.4):** on SoftRas's hard cube-pose landscape, plain **noise-based regularization** (no soft rendering) beats SoftRas (48.62° vs 63.57°); a two-phase gradient-free-then-Adam scheme reaches 22.49°, and symmetry-aware noise reaches 2.61° — arguing the soft image model is unnecessary, the *optimizer* is what matters.

## Application: markerless facial performance capture (§5)

A near-trivial inverse-rendering formulation: learn one global texture (single-channel 10240×2048 atlas) plus per-frame deformations of a fixed-topology base mesh (16.5k vertices → 32.9k triangles) so that renders from 9 known DI4D-rig cameras match the footage under image-space $L_2$ loss, at full 3008×4112 resolution. Notable modeling tricks:

- **Overparameterized linear geometry basis:** vertex deltas are $M_3 M_2 M_1 w_i$ from a one-hot frame index — a "three-layer linear net" that, though no more expressive than one matrix, accelerates optimization the way overparameterization helps deep nets [Arora et al. 2018]. Multi-sequence runs add a learned per-sequence rigid transform $R_j$.
- **Mesh Laplacian regularization** $L_\delta$ penalizes local curvature change vs the base mesh (keeps tessellation intact).
- **High-pass filtering** both rendered and reference images ($x' = x - 0.3\,\text{blur}(x)$) attenuates low-frequency shading/shadow effects — enabling a crude Lambertian + uniform-lighting assumption to still recover correct geometry.

A run is 100k iterations, ~40 ms/iter, 60–70 min on one V100. It captures fine nose/ear motion more faithfully than the commercial DI4D optical-flow reconstruction (no per-vertex motion constraints were imposed), with residual differences attributable to reference defocus blur absent in the renders. Mouth/eyes/hair are deliberately out of scope (holes covered to prevent visibility leaks).

## See Also

- [Large Steps in Inverse Rendering of Geometry](large-steps-inverse-rendering.md) — builds directly on nvdiffrast: it takes nvdiffrast's correct gradients and fixes the *optimization* side, preconditioning by (I+λL)⁻¹ so sparse silhouette gradients don't tangle the mesh. Notably it argues *against* the Laplacian-regularizer approach nvdiffrast uses in its facial-capture app.
- [Neural Rendering in UE5](neural-rendering-ue5.md) — the production-engine counterpart to learned/inverse rendering (3DGS, NeRF, DLSS); nvdiffrast sits upstream as the *training-time* differentiable-rendering primitive that fits geometry/texture to images.
- [Dual Contouring of Hermite Data](dual-contouring-hermite-data.md) — another surface-representation-from-signed-data technique in this topic; DC extracts an explicit mesh from a signed field, whereas nvdiffrast optimizes an explicit triangle mesh directly through image loss.
- [DeepSDF — Learning Continuous SDFs for Shape Representation](../deep-learning/deep-sdf.md) — the implicit-representation approach to shape inference; nvdiffrast is the explicit-mesh, analysis-by-synthesis alternative for recovering geometry from images.
- [NeRF](nerf-neural-radiance-fields.md) / [NeuS](neus-neural-implicit-surfaces.md) / [3D Gaussian Splatting](3d-gaussian-splatting.md) — the volume-rendering and point-splatting families of differentiable rendering; contrast their soft/volumetric image formation with nvdiffrast's exact hardware-rasterization pipeline. See [Mesh Reconstruction from Images](mesh-reconstruction-from-images-overview.md) for how all these routes compare.
- [SURFS UP — Learning Fluid Simulation for Novel Surfaces](../physics-simulation/surfsup-fluid-simulation-novel-surfaces.md) — also does differentiable inverse *shape* design, but backpropagates through an SDF-conditioned GNN simulator rather than through a rendering pipeline.

---

# 中文版本

# nvdiffrast：面向高性能可微渲染的模块化基元

> 来源：Laine、Hellsten、Karras、Seol、Lehtinen、Aila（NVIDIA / 阿尔托大学），2020-12
> 原始资料：[../../raw/real-time-rendering/2020-12-modular-primitives-differentiable-rendering.md](../../raw/real-time-rendering/2020-12-modular-primitives-differentiable-rendering.md)

## 概述

nvdiffrast（Laine 等，ACM TOG 2020）是一个可微渲染器。它不去发明新的「软」/概率式成像模型，而是**直接对标准硬件图形管线求微分**——将管线拆解为四个模块化、可反向传播的基元：光栅化、属性插值、纹理过滤、抗锯齿。每个基元都是一个 PyTorch/TensorFlow 算子，具有固定的张量输入/输出接口；着色则通过延迟着色完全交给宿主 AD 框架完成。借助 OpenGL 硬件光栅化器（配合 OpenGL/CUDA 互操作，使数据始终不离开 GPU），它在渲染复杂、高分辨率、含遮挡的场景时，比以往的可微光栅化器（SoftRas、PyTorch3D）快 1～3 个数量级以上，同时给出正确的、与遮挡一致的梯度。其核心前提是：一个对图像没有影响的基元（在屏幕外或被遮挡）必须收到**零梯度**——这与那些通过模糊/透明表面泄漏梯度的「软」方法形成鲜明对比。

## 设计哲学：对真实管线求微分

此前的高性能可微渲染器都会修改成像方式，以使覆盖率成为顶点位置的连续函数：

- **Soft Rasterizer（SoftRas）** 把每个三角形光栅化成一团带可调模糊半径的概率云，再按启发式规则合成——不透明表面在边缘变得透明，从而给出*错误的图像*，并且需要调参来在图像正确性与梯度质量之间权衡。
- **DIB-R** 对颜色进行点采样，并输出一个按可调模糊半径外扩的 alpha 通道；其可见性梯度只有在参考图像也提供 alpha 掩膜时才可用，且不论遮挡都受所有三角形影响，对处于其他几何体前方的轮廓会失去梯度（若网格后面放一个天空盒就会失败 → 无法算作通用方法）。
- **Neural Mesh Rendering（NMR）** 用点采样、无抗锯齿地生成图像，在反向传播中根据几何在三角形边缘*臆造*基于图像的梯度，因此梯度与前向图像*不一致*。

蒙特卡洛路径追踪渲染器（Li 等 2018；Mitsuba 2）能给出物理正确、包含全局光照的梯度，但渲染耗时为秒到分钟级——对一个要运行数百万次的循环而言太慢。

nvdiffrast 的立场是：完整保留硬件成像原理（使梯度与前向图像一致、遵守遮挡关系），仅通过一个独立的解析抗锯齿阶段补上正确的可见性梯度。它接受与 Mitsuba 2 重参数化相同的实用前提——处理常见的简单可见性情形即已足够——但以实时速度实现。它有意舍弃的唯一能力是**全局光照（GI）**：着色是局部的（除非用户自行建模，否则没有相互反射/阴影）。

### 设计目标与选择

目标：**G1 高效**（高分辨率、复杂、含遮挡的场景）、**G2 极简**（与 AD 框架集成而不重复造轮子）、**G3 自由**（支持任意用户着色与几何参数化）、**G4 质量**（正确的纹理过滤）。

关键选择：**C1** 四个模块化基元；**C2** 位置/纹理即张量；**C3** 在**裁剪空间**中运作（用户在 AD 框架内完成 world/view/projection 变换——但不做透视除法——呼应真实图形 API 的几何/像素处理分离）；**C4** **延迟着色**（先把逐像素的表面因子计算到一个图像空间网格中，再用框架外的普通稠密张量算子着色）；**C5** 图像空间抗锯齿；**C6** 三角网格（以充分利用硬件光栅化器）。

## 四个基元

所有基元都以重心坐标作为公共基础域，这将插值、纹理与梯度流耦合在一起。前向过程是 gather；反向过程是按三角形 ID 索引、**散射累加（scatter-add）**回输入张量——都是可轻易并行化的 CUDA 核。所有基元均支持 minibatch。

### 1. 光栅化
接收裁剪空间齐次顶点位置 $(x_c, y_c, z_c, w_c)$。通过 **OpenGL** 运行（在无头集群上用 EGL），因此光栅化是精确的——没有精度导致的可见性泄漏、有正确的视锥裁剪。前向输出每个采样点为 $(\text{ID}, u, v, z_c/w_c)$，外加一个 2×2 的「重心坐标关于屏幕坐标」的雅可比缓冲 $J_{uv}$（用于纹理足迹）。NDC 深度仅供抗锯齿使用、不携带梯度。反向过程解析地把 $\partial L/\partial\{u,v\}$ 映射到 $\partial L/\partial\{x_c,y_c,z_c,w_c\}$，并按三角形 ID 散射累加到顶点上。

### 2. 插值
$A = u A_{i0} + v A_{i1} + (1-u-v) A_{i2}$，并可选地计算屏幕空间导数 $J_A$ 供纹理 LOD 使用。一个值得注意的灵活性优势：**属性索引缓冲可以不同于光栅化索引缓冲**——契合建模软件（如 Maya）中位置与 UV 分别索引的约定。若把插值与光栅化捆绑在一起就无法做到这一点。

### 3. 纹理过滤
三线性 **MIP-map** 采样；分数级 LOD 依据纹理坐标屏幕空间足迹的长轴长度选取（保守——掠射角会模糊而非产生锯齿）。机制上与插值完全相同（四个纹素取代三个顶点；子纹素坐标取代重心坐标）。梯度会流向纹理坐标、它们的屏幕空间导数，**以及**纹理内容本身。多尺度的反向过程把 MIP 梯度金字塔展平回最细层，方式恰如**塌缩一个拉普拉斯金字塔**。除 Li 等 [2018] 外，这基本上是唯一支持过滤式纹理采样的可微渲染器——§4.2 表明当参考图像跨越较大尺度变化时，mipmap 至关重要（**32.9 dB vs 25.6 dB** PSNR）；没有它，梯度会把纹素拉向大面积平均值、抹掉对比度细节。

### 4. 解析抗锯齿（可见性梯度的来源）
点采样的可见性无法产生顶点位置的梯度；抗锯齿把不连续转化为平滑、可微的变化，且*必须在着色之后运行*（因此是独立阶段）。该方法是 DEAA/GPAA 的可微变体：找出三角形 ID 不匹配的相邻像素对，取较近的三角形（按 NDC 深度），检测是否有一条**轮廓边**穿过两个像素中心之间，并用一个随交叉位置线性变化的权重混合颜色（中点处为 0，像素中心处为 50%）。这里的「轮廓」也包括其背后另有一个表面的边（不同于 DIB-R 只处理与背景相接的轮廓）。反向过程复用前向阶段存下的分析结果，把像素梯度散射累加到顶点位置。覆盖率仅对轴对齐的长边精确（对角线长边误差 ≤1/8 像素）；高度细分的轮廓可能漏掉一些梯度，这会减慢但很少会阻断优化。

## 为什么快：延迟着色 + 硬件光栅化器

由于着色被延迟到稠密张量算子、光栅化使用带分层深度测试的硬件光栅化器，其开销**基本上对被遮挡/视野外的几何不敏感**。在一个受控测试中（128 个三角形的网格重复至多 1024 次，沿深度堆叠 vs 平面相邻，1024×1024），nvdiffrast 的运行时间不受深度复杂度影响，而 PyTorch3D 无论可见与否都随几何总面积增长（其软件光栅化器解析可见性太晚，被遮挡也省不下工作），SoftRas 则无论布局都随三角形数线性增长。在 14 个 ShapeNet 网格上（TITAN V，前向 + 梯度）：在最大规模的情形（308k 三角形，4096²）下，nvdiffrast 为 15.6 ms，而 SoftRas 为 72.3 s（**×4621**）、PyTorch3D 为 5.57 s（**×356**）；在小网格、256² 分辨率下，加速比缩小到个位数 / 约 13×，并随分辨率与三角形数增大而增长。

## 验证要点

- **微小三角形的可见性梯度（§4.1）：** 推断一个单位立方体的顶点位置 + 颜色，即使在 **4×4 分辨率**（平均三角形约 0.54 像素）下也能收敛——抗锯齿梯度为精细细分网格携带了足够的信号；2×2 会失败。更高分辨率收敛更快，凸显出原始渲染速度的重要性。约 25% 的 4×4 运行会坍缩为自相交网格（对 Mitsuba 2 也观察到的初始化敏感性）。
- **间接纹理 + BRDF 优化（§4.3）：** 环境贴图反射 + Phong 高光，仅用 **18 行 Python** 着色代码求解——这在以往基于光栅化的可微渲染器中，不改内部实现是做不到的。（局限：局部着色无法建模相互反射；如需则要用路径追踪。）
- **姿态优化（§4.4）：** 在 SoftRas 那个多局部极小值的立方体姿态难题上，单纯的**基于噪声的正则化**（不用软渲染）就胜过 SoftRas（48.62° vs 63.57°）；两阶段（先无梯度贪心搜索再 Adam）达 22.49°，对称性感知噪声达 2.61°——说明软成像模型并非必要，真正关键的是*优化器*。

## 应用：无标记面部表演捕捉（§5）

一个近乎平凡的逆向渲染表述：学习一张全局纹理（单通道 10240×2048 图集）加上一个固定拓扑基网格（16.5k 顶点 → 32.9k 三角形）的逐帧形变，使得从 9 台已知 DI4D 采集设备相机渲染出的结果，在图像空间 $L_2$ 损失下匹配拍摄素材，分辨率为完整的 3008×4112。几个值得注意的建模技巧：

- **过参数化的线性几何基：** 顶点增量由 one-hot 帧索引经 $M_3 M_2 M_1 w_i$ 得到——一个「三层线性网络」，虽然表达能力不超过单个矩阵，却能像过参数化加速深度网络那样加速优化 [Arora 等 2018]。多序列的运行还会额外学习一个逐序列的刚体变换 $R_j$。
- **网格拉普拉斯正则化** $L_\delta$ 惩罚相对基网格的局部曲率变化（保持网格细分完整）。
- **高通滤波** 对渲染图与参考图都做 $x' = x - 0.3\,\text{blur}(x)$，衰减低频着色/阴影效应——使得即便采用粗糙的朗伯 + 均匀光照假设，仍能恢复出正确的几何。

一次运行为 100k 次迭代，约 40 ms/次，在单块 V100 上耗时 60～70 分钟。它对鼻子/耳朵的精细运动捕捉比商用 DI4D 光流重建更忠实（未施加任何逐顶点运动约束），残余差异可归因于参考图中存在、而渲染中缺失的散焦模糊。嘴、眼、头发被有意排除在外（用三角形封住孔洞以防可见性泄漏）。

## 参见

- [几何逆向渲染中的大步长（Large Steps）](large-steps-inverse-rendering.md) —— 直接构建于 nvdiffrast 之上：它接过 nvdiffrast 的正确梯度，修复*优化*一侧，用 (I+λL)⁻¹ 做预条件，使稀疏轮廓梯度不至于把网格缠结。值得注意的是，它*反对* nvdiffrast 面部捕捉应用中所用的拉普拉斯正则化做法。
- [Neural Rendering in UE5](neural-rendering-ue5.md) —— 学习式/逆向渲染在生产引擎中的对应物（3DGS、NeRF、DLSS）；nvdiffrast 处于其上游，作为把几何/纹理拟合到图像的*训练期*可微渲染基元。
- [Dual Contouring of Hermite Data](dual-contouring-hermite-data.md) —— 本主题中另一种从有符号数据重建表面的技术；对偶轮廓从有符号场中提取显式网格，而 nvdiffrast 则直接通过图像损失优化显式三角网格。
- [DeepSDF — Learning Continuous SDFs for Shape Representation](../deep-learning/deep-sdf.md) —— 形状推断的隐式表示路线；nvdiffrast 是从图像恢复几何的显式网格、分析-合成（analysis-by-synthesis）替代方案。
- [NeRF](nerf-neural-radiance-fields.md) / [NeuS](neus-neural-implicit-surfaces.md) / [3D Gaussian Splatting](3d-gaussian-splatting.md) —— 可微渲染的体渲染与点 splatting 家族；对比它们软/体积式的成像与 nvdiffrast 精确的硬件光栅化管线。各路线的比较见[基于图像的 Mesh 重建](mesh-reconstruction-from-images-overview.md)。
- [SURFS UP — Learning Fluid Simulation for Novel Surfaces](../physics-simulation/surfsup-fluid-simulation-novel-surfaces.md) —— 同样做可微逆向*形状*设计，但通过一个以 SDF 为条件的 GNN 模拟器反向传播，而非通过渲染管线。
