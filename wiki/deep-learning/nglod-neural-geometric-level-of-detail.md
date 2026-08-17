# NGLOD — Neural Geometric Level of Detail for Real-Time Rendering of Implicit 3D Shapes

> Sources: Takikawa, Litalien, Yin, Kreis, Loop, Nowrouzezahrai, Jacobson, McGuire, Fidler (NVIDIA / University of Toronto / McGill University / Vector Institute), 2021-06-22
> Raw: [Neural Geometric LOD raw extract](../../raw/deep-learning/2021-06-22-neural-geometric-level-of-detail.md)
> Updated: 2026-07-15 (added See Also cross-reference to BPT native mesh generation)

*English below; 中文版见文末 ([跳转](#中文版本)).*

## Overview

NGLOD (Takikawa et al., CVPR 2021) is a neural signed distance function (SDF) representation that, for the first time, renders high-fidelity implicit 3D surfaces in real time. Where prior neural SDFs like [DeepSDF](deep-sdf.md) encoded an entire shape in a single latent vector fed into a large MLP, NGLOD replaces that monolithic network with a **sparse voxel octree (SVO) of learnable corner features** decoded by a tiny (single hidden layer, `h=128`, ReLU) MLP. Each octree level defines a discrete level of detail (LOD); summing trilinearly-interpolated features across all active levels yields the SDF query. Continuous LOD is achieved by linearly blending the predicted distances at adjacent discrete LODs — a trick that only works for SDFs, not for density, occupancy, meshes, or point clouds. A tailored sparse sphere-tracing algorithm with parallel breadth-first octree traversal reaches real-time, reporting >100× speed-up over DeepSDF and >500× over NeRF in comparable settings, while producing state-of-the-art reconstruction quality.

## Problem Motivation

Neural SDFs such as DeepSDF represent surfaces as the zero level-set of a large MLP. Direct rendering uses **sphere tracing** — a root-finding iteration that can require hundreds of SDF evaluations per pixel. When each evaluation is a forward pass through a large MLP (millions of FLOPs), the cost per pixel explodes to hundreds of millions of operations, making real-time rendering impractical. Smaller networks speed up each step but lose reconstruction quality and generality (e.g., Neural Implicits [8] overfits one shape per compact MLP). Fixed-capacity networks also cannot scale to geometry more complex than their capacity.

NGLOD's design goal is to (a) keep the MLP tiny, (b) recover capacity by moving the representational burden into a spatial data structure (the SVO), and (c) inherit classic LOD machinery (adaptive resolution, smooth blending) from non-neural SDF methods like Adaptively Sampled Distance Fields.

## Representation: Sparse Voxel Octree of Features

Instead of one latent vector `z` per shape, NGLOD stores a collection `Z` of learnable feature vectors distributed across an SVO spanning `B = [-1, 1]³`. Each voxel `V` holds **eight corner features** `z_V^(j)` (one per corner), shared with neighbouring voxels that touch the same corner. Voxels are allocated only if they intersect the surface, making the SVO sparse.

Each octree level `L` defines a discrete LOD. A separate small MLP `f_{θ_L}` with LOD-specific parameters `θ_L` decodes the feature at level `L`. The maximum tree depth `L_max` bounds the finest representable detail.

### SDF query at a given LOD

To evaluate the SDF at point `x` at LOD `L`:

1. Traverse the SVO up to level `L` to find voxels `V_{1:L}` containing `x`.
2. For each level `ℓ ∈ {1, …, L}`, trilinearly interpolate the eight corner features of voxel `V_ℓ` at `x`, giving `ψ(x; ℓ, Z)`.
3. Sum across levels: `z(x; L, Z) = Σ_{ℓ=1}^{L} ψ(x; ℓ, Z)`.
4. Concatenate `x` with `z(x; L, Z)` and pass to the level-`L` decoder:

```
d̂_L = f_{θ_L}([x, z(x; L, Z)])          (Eq. 2)
```

Summing interpolated features across LODs (rather than using only the finest level) lets gradients propagate from fine to coarse levels during joint training, improving coarse-level quality.

### Why this is fast

The shape feature now encodes a **small surface segment** rather than the whole shape, so the MLP can be tiny (1 hidden layer, dim 128, ReLU). The expensive part becomes the SVO traversal + trilinear interpolation, which is a cheap memory lookup compared to a large MLP forward pass. The feature dimension is `m = 32`; corner features are initialized from `N(0, 0.01²)`.

### Continuous LOD blending

Octree levels are discrete, but smooth transitions between them are obtained by linearly interpolating the predicted distances of two adjacent discrete LODs:

```
d̂_{L̃} = (1 − α) · d̂_{L*} + α · d̂_{L*+1}          (Eq. 3)
```

where `L* = ⌊L̃⌋` and `α = L̃ − ⌊L̃⌋`. The authors note this blending is **well-defined only for SDFs**: density, occupancy, meshes, and point clouds either lack the metric structure or the topology to blend cleanly between LODs. This is one reason sphere-traceable SDFs are favoured over volumetric representations in this work.

## Training

All LODs are trained jointly by summing per-level L2 losses:

```
J(θ, Z) = E_{x,d} [ Σ_{L=1}^{L_max} ‖ f_{θ_L}([x, z(x; L, Z)]) − d ‖² ]          (Eq. 4)
```

Both the decoder parameters `θ_{1:L_max}` and the corner features `Z` are optimized by stochastic gradient descent. Points `x` are drawn with importance sampling from a mixture of three distributions:

- Uniform samples in the bounding volume `B`.
- Surface samples (on the true surface).
- Perturbed surface samples (near-surface band).

This mirrors the sample-density strategy of DeepSDF (which samples more densely near the surface) but extends it to a mixture formulation.

## Interactive Rendering: Sparse Sphere Tracing

### The empty-space problem

Sphere tracing normally assumes the SDF is defined everywhere on `R³`. An SVO SDF is only defined on voxels that intersect the surface — empty space has no feature to query. Constant-step ray marching is an alternative but offers no convergence guarantee (a step can overshoot the surface).

### Ray–SVO intersection

At the start of each frame, every ray is intersected against the SVO once. For each level `ℓ`, the algorithm produces `V_ℓ(r)`: a depth-ordered list of voxels that the ray `r` passes through. Each entry stores the ray index, voxel position, parent voxel, and **pointers** (not values) to the eight corner features — pointers save memory vs. duplicating feature vectors across entries. Pointers are precomputed once at initialization by walking all voxels and indexing into a flattened feature array.

### Adaptive ray stepping

Per sphere-trace iteration `k`:

1. Ray–AABB intersect against voxels in the target LOD `L` to find the first hit voxel `V*_L`.
2. If `x_k ∉ V*_L`: advance `x` to the ray–AABB intersection point (skip empty space).
3. If `x_k ∈ V*_L`: recursively fetch parent voxels `V*_ℓ` for `ℓ ∈ {1, …, L−1}` (parents always exist by construction), sum the trilinearly interpolated corner features across levels, and feed `[x_k, z(x_k; L, Z)]` to `f_{θ_L}` to obtain a conservative step `d̂_L`.
4. Step: `x_{k+1} ← x_k + d̂_L · d`.
5. If `x_{k+1}` leaves the voxel set, skip to the next voxel in `V_L(r)`; discard the ray if none remains.
6. Repeat until all rays miss or the stopping criterion is met.

This adaptive stepping is what enables voxel sparsity — the renderer never queries empty space — and is the main source of the reported speed-ups.

### Parallel breadth-first octree traversal (Algorithm 1)

The ray–SVO intersection itself is implemented as an iterative, parallel, breadth-first traversal over octree levels, using CUB parallel scan kernels [30]:

```
RAYTRACE_OCTREE(L, R):
  N(0) ← {(i, root)} for each ray i            # ray-voxel proposal pairs
  for ℓ = 0 to L:
    D ← DECIDE(R, N(ℓ), ℓ)                     # D_j = 1 if ray hits voxel j
    S ← EXCLUSIVE_SUM(D)                       # prefix scan
    if ℓ == L:
      N(ℓ) ← COMPACTIFY(N(ℓ), D, S)           # remove non-hits
    else:
      N(ℓ+1) ← SUBDIVIDE(N(ℓ), D, S)           # spawn children
```

At each level, `DECIDE` returns a boolean per ray-voxel pair, `EXCLUSIVE_SUM` is a parallel prefix scan, and either `SUBDIVIDE` (recurse one level deeper by spawning child voxels of intersected parents) or `COMPACTIFY` (at the target LOD, drop the misses) is applied. By inspecting which octant the ray origin falls into inside a voxel, child voxels can be ordered so that the final `N(L)` list is **depth-sorted by distance to the ray origin** — important for correct sphere tracing.

### LOD selection

The continuous LOD `L̃` is chosen by a simple depth heuristic: `L̃` transitions linearly with user-defined distance-to-object thresholds. The authors note that more principled LOD-selection methods (e.g., cone tracing [2]) exist but leave the choice to the user.

## Experiments

### Reconstruction quality

Benchmarked against DeepSDF, FFN (Fourier Feature Networks [43]), SIREN [41], and Neural Implicits (NI [8]) on ShapeNet150, Thingi32, and TurboSquid16 with both 3D metrics (Chamfer-L1 × 10³, gIoU) and image-space metrics (iIoU, Normal-L2).

Key findings:

- From **LOD 3 onward**, NGLOD beats all baselines on every dataset and metric despite lower storage and far fewer inference parameters.
- NGLOD's inference cost is **fixed at 4 737 parameters per query**, regardless of resolution: 99% fewer than FFN and 37% fewer than Neural Implicits, with better quality.
- Storage at LOD 5 (1 356 KB) is comparable to FFN (2 059 KB) and SIREN (1 033 KB); LOD 1–4 are smaller because the 90 KB decoder cost is amortized across the (now tiny) feature volume.
- On difficult analytic SDFs from Shadertoy — **Oldcar** (highly non-metric, Eikonal-violating, discontinuous) and **Mandelbulb** (recursive fractal, infinite resolution) — only NGLOD captures the high-frequency detail; FFN and SIREN fail entirely, likely because they can only fit smooth distance fields.

### Convergence

On Thingi32, NGLOD trained for 30 epochs matches or beats DeepSDF and FFN trained for 100 epochs (roughly 45% the training time). Pretraining the surface extractor on the Stanford Lucy statue and then fine-tuning features on a new shape helps lower LODs but the gain is small. The architecture converges quickly.

### Rendering performance

Frametimes on the TurboSquid V Mech scene, comparing a naive PyTorch sphere tracer (denoted `N`, dense feature grid) and the optimized sparse CUDA renderer (denoted `S`) at LOD 6:

| Resolution | # Visible Pixels | DeepSDF | FFN | SIREN | NI | Ours (N) / LOD 4 | Ours (N) / LOD 6 | Ours (S) / LOD 4 | Ours (S) / LOD 6 |
|---|---|---|---|---|---|---|---|---|---|
| 640×480 | 94 624 | 1 693 ms | 1 058 ms | 595 ms | 342 ms | 164 ms | 315 ms | 28 ms | 30 ms |
| 1280×720 | 213 937 | 4 901 ms | 2 760 ms | 1 335 ms | 407 ms | 263 ms | 459 ms | 50 ms | 51 ms |
| 1920×1080 | 481 828 | 10 843 ms | 5 702 ms | 2 946 ms | 701 ms | 473 ms | 784 ms | 93 ms | 91 ms |

Comparing baselines against Ours (Sparse) at LOD 6:

- **DeepSDF**: 57×–119× slower.
- **FFN**: 35×–62× slower.
- **SIREN**: 20×–32× slower.
- **NI**: 11×–8× slower.

Even the naive PyTorch renderer (no sparsity) beats all baselines. The sparse renderer's frametimes scale almost linearly with visible pixel count, while the baselines explode quadratically.

An important observation: the optimized renderer's frametime barely drops at lower LODs, while the naive renderer's does. The bottleneck of the sparse renderer is **not** the ray-octree traversal (which depends on voxel count) but the MLP inference and miscellaneous memory I/O. The authors suggest caching the small decoder to minimize data movement as future work — lower LODs still benefit from reduced memory and storage.

### Generalization from a single shape

The surface extractor trained on the Stanford Lucy statue can be **frozen** and only the sparse features retrained on new shapes (Thingi32). This "Ours (general)" configuration matches or beats per-shape overfit DeepSDF and FFN at high LODs, and even approaches the per-shape overfit NGLOD. Practical implication: a single decoder can be preloaded and multi-resolution voxel features streamed in per object, avoiding the per-object weight loading that plagues Neural Implicits and SIREN.

### Geometry simplification vs. mesh decimation

Compared against classic edge-collapse mesh decimation [14] in libigl at matched memory budgets on the Lion statue (Thingi32):

- At high budgets, mesh decimation wins slightly (Chamfer-L1, iIoU).
- **As the budget shrinks, NGLOD's relative advantage on perceptual quality grows**, especially on image-space normal-L2 error — the SDF represents smooth surfaces cheaply, while the mesh suffers from discretization artefacts.
- NGLOD can also smoothly blend between LODs by construction, which meshes cannot do without extra machinery.

## Limitations and Future Work

- **Sample dependence** — the representation depends heavily on the point samples used during training, making it difficult to scale to extremely large scenes or very thin, volume-less geometry.
- **No easy animation/deformation** — traditional skinning and deformation methods do not directly apply to an SVO of features.
- **Renderer bottleneck** — MLP inference and memory I/O dominate the optimized renderer; further gains likely require caching the small decoder.
- The authors position NGLOD as a building block for scene reconstruction from images, robotics path planning, and interactive content creation.

## Significance

NGLOD is a milestone in the neural-implicit line of work: it was the **first representation of its kind to render and query neural SDFs in real time**. Its central architectural insight — replacing a large MLP with a small decoder operating on spatially-organized learnable features — anticipates the broader industry shift from "the network *is* the field" (DeepSDF) to "the network *decodes* a structured feature grid" (instant-NGP, Plenoxels, Voxel-SDF, etc.). The continuous-LOD blending that works specifically for SDFs is a distinguishing capability vs. density-based volumetric neural renderers like NeRF, and the sparse sphere-tracing renderer prefigures the ray-tracing-friendly nature of explicit-voxel hybrid representations that followed. By making neural SDFs practical for interactive graphics, NGLOD opened the door to neural geometry in real applications rather than offline reconstruction.

## See Also

- [DeepSDF — Learning Continuous SDFs for Shape Representation](deep-sdf.md) — the direct predecessor NGLOD benchmarks against; NGLOD's feature volume replaces DeepSDF's single latent code, and its tiny decoder replaces DeepSDF's large MLP, addressing the sphere-tracing cost that DeepSDF left as an open problem
- [tempoGAN — Physics-Based GANs for Fluid Super-Resolution](tempogan-fluid-super-resolution.md) — another continuous-field neural representation, but for 4D fluid super-resolution rather than 3D shape surfaces
- [The Bitter Lesson](the-bitter-lesson.md) — NGLOD's small-decoder-plus-structured-features design is an instance of moving away from hand-engineered fixed-capacity networks toward representations that scale with compute and memory
- [Dual Contouring of Hermite Data](../real-time-rendering/dual-contouring-hermite-data.md) — Classical octree + SDF contouring algorithm (Ju et al., SIGGRAPH 2002) that shares NGLOD's structural choices: adaptive octree over the surface, sparse leaves, and LOD-style resolution. Dual Contouring uses QEF minimizers + a "minimal edges" polygonization rule instead of a neural decoder, producing explicit meshes rather than implicit fields.
- [BPT — Scaling Native Mesh Generation via Compressive Tokenization](bpt-mesh-generation.md) — the explicit "native mesh generation" counterpart to NGLOD's implicit octree-SDF: BPT's auto-regressive Transformer emits artist-topology triangle meshes directly, avoiding the field-then-contour pipeline while pursuing the same goal of high-detail, usable 3D geometry.

---

# 中文版本

# NGLOD —— 面向隐式 3D 形状实时渲染的神经几何细节层次

> 来源：Takikawa、Litalien、Yin、Kreis、Loop、Nowrouzezahrai、Jacobson、McGuire、Fidler（NVIDIA / 多伦多大学 / 麦吉尔大学 / Vector Institute），2021-06-22
> 原始材料：[Neural Geometric LOD 原文摘录](../../raw/deep-learning/2021-06-22-neural-geometric-level-of-detail.md)

## 概述

NGLOD（Takikawa 等，CVPR 2021）是一种神经符号距离函数（SDF）表示，**首次**实现了高保真隐式 3D 曲面的实时渲染。此前的神经 SDF（如 [DeepSDF](deep-sdf.md)）把整个形状编码为一个潜向量喂给一个大 MLP；NGLOD 则把这一整块网络替换成**稀疏体素八叉树（SVO）上的可学习角点特征**，再由一个极小的 MLP（单隐层、`h=128`、ReLU）解码。八叉树的每一层定义一个离散的细节层次（LOD）；将所有活动层的三线性插值特征相加即得到 SDF 查询值。连续 LOD 通过对相邻离散 LOD 的预测距离做线性混合实现——这一技巧**仅对 SDF 成立**，对密度、占据场、网格或点云都无效。配套的稀疏球体追踪算法以并行广度优先的八叉树遍历达到实时，报告在可比设置下相对 DeepSDF 加速 >100×、相对 NeRF 加速 >500×，同时保持 SOTA 重建质量。

## 问题动机

DeepSDF 这类神经 SDF 把曲面表示为一个大 MLP 的零等值面。直接渲染采用**球体追踪（sphere tracing）**——一种根求解迭代，单个像素可能需要数百次 SDF 求值。当每次求值都是大 MLP 的一次前向（数百万 FLOPs）时，单像素成本爆炸到数亿次运算，无法实时。用更小的网络能加速每一步，但会牺牲重建质量与泛化能力（如 Neural Implicits [8] 用紧凑 MLP 为单个形状过拟合）。固定容量的网络也无法表达超出其容量的复杂几何。

NGLOD 的设计目标是：(a) 让 MLP 极小；(b) 把表征负担从网络转移到空间数据结构（SVO）中；(c) 从非神经 SDF 方法（如 Adaptively Sampled Distance Fields）继承经典的 LOD 机制（自适应分辨率、平滑过渡）。

## 表示：特征的稀疏体素八叉树

NGLOD 不再用单个潜向量 `z` 表示形状，而是在覆盖 `B = [-1, 1]³` 的 SVO 中存一组可学习特征向量 `Z`。每个体素 `V` 持有**八个角点特征** `z_V^(j)`（每角一个），与共享该角的相邻体素共享。仅当体素与曲面相交时才分配体素，使 SVO 保持稀疏。

每一层八叉树 `L` 定义一个离散 LOD，对应一个独立的小 MLP `f_{θ_L}`（参数 `θ_L` 随层而异）。最大树深 `L_max` 限定可表达的最细细节。

### 给定 LOD 的 SDF 查询

在点 `x` 处、LOD `L` 下求 SDF：

1. 遍历 SVO 到第 `L` 层，找到包含 `x` 的体素 `V_{1:L}`。
2. 对每一层 `ℓ ∈ {1, …, L}`，在 `x` 处对体素 `V_ℓ` 的八个角点特征做三线性插值，得到 `ψ(x; ℓ, Z)`。
3. 跨层求和：`z(x; L, Z) = Σ_{ℓ=1}^{L} ψ(x; ℓ, Z)`。
4. 将 `x` 与 `z(x; L, Z)` 拼接，送入第 `L` 层解码器：

```
d̂_L = f_{θ_L}([x, z(x; L, Z)])          (式 2)
```

跨 LOD 求和（而非只用最细层）让梯度在联合训练时从细层回传到粗层，改善粗层质量。

### 为什么快

形状特征现在编码的只是一小段曲面，而非整个形状，所以 MLP 可以极小（1 个隐层、维 128、ReLU）。开销大的部分变成 SVO 遍历 + 三线性插值——相比大 MLP 前向，只是廉价的内存查询。特征维度 `m = 32`，角点特征按 `N(0, 0.01²)` 初始化。

### 连续 LOD 混合

八叉树层级是离散的，但通过对相邻离散 LOD 的预测距离做线性插值，可得到平滑过渡：

```
d̂_{L̃} = (1 − α) · d̂_{L*} + α · d̂_{L*+1}          (式 3)
```

其中 `L* = ⌊L̃⌋`，`α = L̃ − ⌊L̃⌋`。作者特别指出该混合**仅对 SDF 良定义**：密度、占据场、网格、点云要么缺少度量结构、要么拓扑上无法干净地在 LOD 之间混合。这是本文偏好可球体追踪的 SDF 而非体积表示的原因之一。

## 训练

所有 LOD 联合训练，将各层 L2 损失相加：

```
J(θ, Z) = E_{x,d} [ Σ_{L=1}^{L_max} ‖ f_{θ_L}([x, z(x; L, Z)]) − d ‖² ]          (式 4)
```

解码器参数 `θ_{1:L_max}` 与角点特征 `Z` 都用随机梯度下降优化。点 `x` 用重要性采样从三种分布的混合中抽取：

- 在包围盒 `B` 中的均匀采样；
- 曲面上的采样；
- 曲面附近的扰动采样。

这与 DeepSDF（更密地采样曲面附近）的策略一致，但被推广为混合分布形式。

## 交互式渲染：稀疏球体追踪

### 空体问题

球体追踪通常假设 SDF 定义于整个 `R³`。但 SVO SDF 仅在与曲面相交的体素上有定义——空体中没有特征可查。常步长 ray marching 是一种替代，但无法保证收敛（步长可能跨过曲面）。

### 射线-SVO 求交

每帧开始时，每条射线对 SVO 做一次求交。对每层 `ℓ`，算法生成 `V_ℓ(r)`：射线 `r` 穿过的体素的、按深度排序的列表。每条目存射线索引、体素位置、父体素，以及指向八个角点特征的**指针**（不是值）——相比在各条目中复制特征向量，指针节省内存。指针在初始化时一次性预计算：遍历所有体素，将其角点映射到扁平化特征数组的索引。

### 自适应步进

每次球体追踪迭代 `k`：

1. 对目标 LOD `L` 的体素做 ray-AABB 求交，得到首个命中体素 `V*_L`。
2. 若 `x_k ∉ V*_L`：把 `x` 前进到 ray-AABB 交点（跳过空体）。
3. 若 `x_k ∈ V*_L`：递归地取回所有粗层 `ℓ ∈ {1, …, L−1}` 对应的父体素 `V*_ℓ`（父体素按构造一定存在），对每层做三线性插值后跨层求和，把 `[x_k, z(x_k; L, Z)]` 送入 `f_{θ_L}`，得到保守步长 `d̂_L`。
4. 步进：`x_{k+1} ← x_k + d̂_L · d`。
5. 若 `x_{k+1}` 离开体素集合，跳到 `V_L(r)` 中的下一个体素；若无更多体素则丢弃该射线。
6. 重复直到所有射线未命中，或满足停止准则。

这种自适应步进是体素稀疏性得以生效的关键——渲染器从不在空体中查询——也是报告加速的主要来源。

### 并行广度优先八叉树遍历（Algorithm 1）

ray-SVO 求交本身用迭代式、并行、广度优先的层级遍历实现，依赖 CUB 的并行 scan 核 [30]：

```
RAYTRACE_OCTREE(L, R):
  N(0) ← {(i, root)} 对每条射线 i           # 射线-体素候选对
  for ℓ = 0 to L:
    D ← DECIDE(R, N(ℓ), ℓ)                 # D_j = 1 表示射线命中体素 j
    S ← EXCLUSIVE_SUM(D)                   # 前缀和
    if ℓ == L:
      N(ℓ) ← COMPACTIFY(N(ℓ), D, S)        # 去掉未命中
    else:
      N(ℓ+1) ← SUBDIVIDE(N(ℓ), D, S)       # 派生子体素
```

在每一层，`DECIDE` 对每个射线-体素对返回一个布尔值，`EXCLUSIVE_SUM` 是并行前缀和，然后根据是否到达目标 LOD 应用 `SUBDIVIDE`（对命中体素派生子体素、向下一层）或 `COMPACTIFY`（在目标 LOD 上丢弃未命中）。通过分析射线起点在体素内的八分体，可以为子体素排序，使最终的 `N(L)` 列表**按到射线起点距离排序**——这对正确的球体追踪至关重要。

### LOD 选择

连续 LOD `L̃` 由一个简单的深度启发式选择：`L̃` 根据用户定义的"到物体距离"阈值线性变化。作者指出更原则化的方法（如 cone tracing [2]）存在，但把选择留给用户。

## 实验

### 重建质量

在 ShapeNet150、Thingi32、TurboSquid16 上与 DeepSDF、FFN（Fourier Feature Networks [43]）、SIREN [41]、Neural Implicits（NI [8]）对比，同时用 3D 指标（Chamfer-L1 × 10³、gIoU）和图像空间指标（iIoU、Normal-L2）。

主要发现：

- 从 **LOD 3** 起，NGLOD 在所有数据集和指标上击败全部基线，且存储与推理参数更少。
- NGLOD 的推理参数固定为 **4 737 个**，与分辨率无关：比 FFN 少 99%、比 Neural Implicits 少 37%，且质量更好。
- LOD 5 的存储（1 356 KB）与 FFN（2 059 KB）、SIREN（1 033 KB）相当；LOD 1–4 更小，因为 90 KB 的解码器开销被（已经很小的）特征体均摊。
- 在 Shadertoy 上的困难解析 SDF——**Oldcar**（高度非度量、违反 Eikonal、不连续）和 **Mandelbulb**（递归分形、无限分辨率）——只有 NGLOD 能捕捉高频细节；FFN 与 SIREN 完全失败，可能因为它们只能拟合光滑距离场。

### 收敛速度

在 Thingi32 上，NGLOD 训练 30 epoch 即可追平或击败训练 100 epoch 的 DeepSDF 与 FFN（约 45% 训练时间）。先在 Stanford Lucy 雕像上预训练曲面提取器、再在新形状上只微调特征，对低 LOD 有帮助但增益有限。架构收敛很快。

### 渲染性能

TurboSquid V Mech 场景的帧时间，对比朴素 PyTorch 球体追踪器（记 `N`，稠密特征网格）与优化的稀疏 CUDA 渲染器（记 `S`），LOD 6：

| 分辨率 | 可见像素数 | DeepSDF | FFN | SIREN | NI | Ours (N) / LOD 4 | Ours (N) / LOD 6 | Ours (S) / LOD 4 | Ours (S) / LOD 6 |
|---|---|---|---|---|---|---|---|---|---|
| 640×480 | 94 624 | 1 693 ms | 1 058 ms | 595 ms | 342 ms | 164 ms | 315 ms | 28 ms | 30 ms |
| 1280×720 | 213 937 | 4 901 ms | 2 760 ms | 1 335 ms | 407 ms | 263 ms | 459 ms | 50 ms | 51 ms |
| 1920×1080 | 481 828 | 10 843 ms | 5 702 ms | 2 946 ms | 701 ms | 473 ms | 784 ms | 93 ms | 91 ms |

将基线与 Ours (Sparse) / LOD 6 对比：

- **DeepSDF**：慢 57×–119×。
- **FFN**：慢 35×–62×。
- **SIREN**：慢 20×–32×。
- **NI**：慢 8×–11×。

即便是朴素的 PyTorch 渲染器（不带稀疏性）也击败所有基线。稀疏渲染器的帧时间几乎随可见像素数线性增长，而基线呈二次爆炸。

一个重要观察：优化渲染器在更低 LOD 时帧时间几乎不下降，而朴素渲染器则会。稀疏渲染器的瓶颈**不是** ray-octree 遍历（它取决于体素数），而是 MLP 推理与杂项内存 I/O。作者建议把小解码器缓存起来以减少数据搬运——低 LOD 仍能从更低的内存与存储中获益。

### 单形状泛化

在 Stanford Lucy 雕像上训练的曲面提取器可以**冻结**，仅在新形状（Thingi32）上重新训练稀疏特征。这个 "Ours (general)" 配置在高 LOD 上追平或击败逐形状过拟合的 DeepSDF 与 FFN，甚至接近逐形状过拟合的 NGLOD。实际意义：单个解码器可预加载，逐物体的多分辨率体素特征按需流式加载，避免 Neural Implicits 与 SIREN 那种逐物体加载权重的开销。

### 几何简化 vs. 网格抽稀

在 Lion 雕像（Thingi32）上、按相同内存预算与 libigl 中经典的边折叠网格抽稀 [14] 对比：

- 在高预算下，网格抽稀略胜（Chamfer-L1、iIoU）。
- **预算越紧，NGLOD 在感知质量上的相对优势越大**，尤其在图像空间 Normal-L2 误差上——SDF 廉价地表示光滑曲面，而网格在低面数下出现离散化伪影。
- NGLOD 还能按构造在 LOD 间平滑混合，这是网格难以做到的。

## 局限性与未来工作

- **依赖采样**——表示严重依赖训练时的点采样，难以扩展到极大场景或极薄的、无体积的几何。
- **难以动画/变形**——传统蒙皮与变形方法不能直接用于特征 SVO。
- **渲染器瓶颈**——优化渲染器由 MLP 推理与内存 I/O 主导；进一步收益可能需要缓存小解码器。
- 作者把 NGLOD 定位为图像重建、机器人路径规划、交互式内容创作等下游任务的构建块。

## 意义

NGLOD 是神经隐式表示线上的里程碑：**首个能实时渲染与查询的神经 SDF 表示**。其核心架构洞见——用一个小解码器处理空间结构化的可学习特征，取代大 MLP——预示了业界从"网络即场"（DeepSDF）到"网络解码结构化特征网格"（instant-NGP、Plenoxels、Voxel-SDF 等）的更广迁移。仅对 SDF 成立的连续 LOD 混合是与 NeRF 这类基于密度的体积神经渲染器的区分能力，而稀疏球体追踪渲染器预示了后续基于显式体素的混合表示对光线追踪友好的特性。NGLOD 让神经 SDF 在交互式图形学中变得可用，把神经几何从离线重建推进到实际应用。

## 参见

- [DeepSDF —— 学习连续 SDF 的形状表示](deep-sdf.md) —— NGLOD 直接对标的前身；NGLOD 的特征体取代了 DeepSDF 的单个潜码，小解码器取代了 DeepSDF 的大 MLP，解决了 DeepSDF 遗留的球体追踪开销问题。
- [tempoGAN —— 基于物理 GAN 的流体超分辨率](tempogan-fluid-super-resolution.md) —— 另一种连续场神经表示，但用于 4D 流体超分辨率而非 3D 形状曲面。
- [The Bitter Lesson](the-bitter-lesson.md) —— NGLOD "小解码器 + 结构化特征"的设计，是从手工设计固定容量网络转向随算力与内存扩展的表示的一个实例。
- [Dual Contouring of Hermite Data](../real-time-rendering/dual-contouring-hermite-data.md) —— 经典的八叉树 + SDF 等值面抽取算法（Ju 等，SIGGRAPH 2002），与 NGLOD 共享结构性选择：曲面上自适应八叉树、稀疏叶节点、LOD 式分辨率。Dual Contouring 用 QEF 最小化 + "最小边"多边形化规则代替神经解码器，产出显式网格而非隐式场。
