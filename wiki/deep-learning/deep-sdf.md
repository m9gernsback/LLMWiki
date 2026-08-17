# DeepSDF — Learning Continuous Signed Distance Functions for Shape Representation

> Sources: Park, Florence, Straub, Newcombe, Lovegrove (U. Washington / MIT / Facebook Reality Labs), 2019-01-16
> Raw: [DeepSDF raw extract](../../raw/deep-learning/2019-01-16-deep-sdf.md)
> Updated: 2026-07-21 (added See Also cross-reference to nvdiffrast differentiable rendering)

*English below; 中文版见文末 ([跳转](#中文版本)).*

## Overview

DeepSDF (Park et al., CVPR 2019) is a learned, continuous **Signed Distance Function (SDF)** representation of an entire class of 3D shapes. Instead of discretizing a shape into voxels, point clouds, or a fixed-topology mesh, a feed-forward MLP `fθ(z, x)` regresses the signed distance from a query point `x` to the surface, conditioned on a latent shape code `z`. The surface itself is the **zero level-set** of the learned function, recoverable via Marching Cubes or raycasting. The paper's two central contributions are (1) formulating 3D shape modeling as a continuous implicit surface regressed by a neural network, and (2) training it with an **auto-decoder** — an encoder-less formulation in which per-shape latent codes are jointly optimized with the decoder weights via backpropagation. At 7.4 MB per shape class (vs. 16.8 MB for a single uncompressed 512³ voxel grid), DeepSDF set a state-of-the-art trade-off across fidelity, model size, and capability for shape interpolation and completion.

## Problem Motivation

Existing 3D representations all hit limits when fed into deep networks:

- **Voxels** — Cubic memory growth caps dense grids at ~128³ and even octree variants at ~512³, far below visually compelling fidelity. Surface normals are blocky.
- **Point clouds** — Lightweight and sensor-native, but carry no topology information and cannot produce watertight surfaces.
- **Template meshes** — Provide fixed correspondences but only model shapes with the same mesh topology. 2D-plane parameterization methods (AtlasNet) are limited to topological spheres and leave surface patches unstitched.

DeepSDF sidesteps all of these by never discretizing the field at all: the network *is* the field, and a continuous surface is recovered by querying it. As a universal function approximator, an MLP can in principle represent arbitrary-precision continuous shape functions; in practice, precision is bounded by sample density and network capacity.

## Modeling SDFs with Neural Networks

A signed distance function maps a 3D point to a signed scalar — magnitude is distance to the closest surface, sign is inside (negative) / outside (positive):

> SDF(x) = s : x ∈ R³, s ∈ R

The shape's boundary is the iso-surface `SDF(·) = 0`. This representation is naturally a **learned binary classifier** whose decision boundary is the surface itself.

### Single-shape DeepSDF

For one target shape, prepare samples `X = {(x, s) : SDF(x) = s}` and train network `fθ` so that `fθ(x) ≈ SDF(x)`. Training minimizes a **clamped L1** loss:

> L(fθ(x), s) = | clamp(fθ(x), δ) − clamp(s, δ) |

where `clamp(x, δ) := min(δ, max(−δ, x))`. The clamp `δ` controls the metric-SDF band around the surface: large `δ` → safe step sizes for ray-tracing; small `δ` → concentrate network capacity on near-surface detail. Network: 8 fully-connected layers, 512-wide, ReLU, tanh output, dropout, weight-norm (batch-norm was unstable). Analytical normals are available via `∂fθ(x)/∂x` back-propagation — a significant advantage over voxel methods whose normals come from a finite difference stencil.

### Coded-shape DeepSDF (latent conditioning)

To represent an entire class of shapes with one network, a latent vector `z` is concatenated with `x` at the input and again at the 4th layer:

> fθ(zi, x) ≈ SDFi(x)

The surface for code `z` is the zero level-set of `fθ(z, ·)`. Shapes interpolate smoothly in `z`-space (see Fig. 1 of the paper — raycast renderings of latent-space interpolation between two shapes).

## Auto-decoder Formulation

The key methodological novelty is dropping the encoder entirely. Where an auto-encoder trains an encoder `E` to produce a bottleneck code and discards `E` at inference time, the auto-decoder skips `E` from the start: each training shape is paired with a randomly-initialized latent code, and the codes are optimized alongside decoder weights `θ` via standard backpropagation.

### Probabilistic view

Assuming a zero-mean spherical-Gaussian prior `p(zi) = N(0, σ²I)` on shape codes and a likelihood `pθ(sj | zi; xj) = exp(−L(fθ(zi, xj), sj))`, training maximizes the joint log-posterior over all shapes:

> arg min_{θ, {zi}} Σ_i [ Σ_j L(fθ(zi, xj), sj) + (1/σ²) ||zi||² ]

The Gaussian-prior regularization term `||zi||²` is essential for a compact, generalizable shape manifold. Codes are initialized from `N(0, 0.01²)` and optimized with Adam. (The authors note the stochasticity of a VAE optimization did not yield good results for this problem, despite the shared Gaussian prior.)

### Inference (MAP)

At test time, with `θ` frozen, the shape code for a new observation is estimated by MAP:

> ẑ = arg min_z Σ_(xj,sj)∈X L(fθ(z, xj), sj) + (1/σ²) ||z||²

Crucially, because the gradient w.r.t. `z` decomposes per-sample, **the observation set `X` can be of arbitrary size and distribution**. This is what enables shape completion from partial inputs (e.g., a single depth map) without any architectural change — the auto-encoder framework by contrast requires training data that matches the partial-input distribution.

## Data Preparation

For each ShapeNet mesh: normalize to a unit sphere, sample 500K spatial points (denser near the surface), and compute SDF values by finding the closest surface sample `Ps`. Because human-authored meshes are frequently non-watertight with internal structures, surface points `Ps` are collected from a ring of virtual cameras with normals oriented toward each camera; meshes with too many double-sided triangles are discarded.

## Results

Benchmarked against OGN (octree voxel, 256³), AtlasNet (parametric mesh, 1- and 25-patch), and 3D-EPN (voxel SDF, 32³) on ShapeNet. Representation capabilities compared:

| Method | Type | Discretization | Complex topologies | Closed surfaces | Oriented normals | Size (GB) | Eval (s) | Tasks |
|---|---|---|---|---|---|---|---|---|
| 3D-EPN | Voxel SDF | 32³ voxels | ✓ | ✓ | ✓ | 0.42 | – | C |
| OGN | Octree | 256³ voxels | ✓ | ✓ | – | 0.54 | 0.32 | K |
| AtlasNet-Sph. | Param. mesh | 1 patch | – | ✓ | – | 0.015 | 0.01 | K, U |
| AtlasNet-25 | Param. mesh | 25 patches | – | ✓ | – | 0.172 | 0.32 | K, U |
| **DeepSDF** | Continuous SDF | none | ✓ | ✓ | ✓ | **0.0074** | 9.72 | K, U, C |

Tasks: (K) known shapes, (U) unknown shapes (auto-encoding), (C) shape completion. DeepSDF is the only method that handles all three and is ~2× smaller than the next-smallest (AtlasNet-Sph.).

**Known shapes (cars, Chamfer Distance ×10³ / EMD)**: DeepSDF 0.084 mean CD vs. OGN 0.167 and AtlasNet-25 0.157 — roughly halving the error. EMD differences are smaller because 500 sample points under-sample the surface.

**Unknown shapes (test-set auto-encoding)**: DeepSDF beats AtlasNet across chair/plane/table/lamp/sofa, with the largest gap on hole-bearing classes (chairs, sofas) where AtlasNet's topological-sphere limitation causes failure.

**Shape completion from single-view depth**: solve Eq. 10 directly on depth-derived SDF samples. Each depth pixel produces two SDF samples (one in front of and one behind the measured surface at offset `η`). No architectural modification is needed — the same decoder trained on full shapes handles the partial observation at inference time.

## Limitations and Future Directions

- **Inference latency for completion** — point-wise forward SDF queries are cheap, but auto-decoding (MAP optimization over `z`) is slow. The authors suggest replacing Adam with Gauss-Newton or similar second-order methods using the analytic derivatives.
- **Canonical pose assumption** — DeepSDF requires input shapes in the canonical frame; in-the-wild completion needs explicit optimization over an `SE(3)` transformation space, further increasing inference time.
- **Single-shape-class scope** — the model represents one class of shapes per network. Extending to the full space-of-possible-scenes, including dynamics and textures in a single embedding, is left as an open challenge.

## Significance

DeepSDF helped establish **neural implicit representations** as a mainstream paradigm in 3D vision — replacing discrete grids with continuous, MLP-parameterized fields. The auto-decoder formulation (jointly optimizing per-sample latent codes with the decoder, then performing test-time MAP inference) became a recurring pattern in subsequent neural-implicit work, and the latent-conditioned SDF idea seeded a line of follow-ups including DeepSDF's own extensions and the broader family of coordinate-MLP scene representations. The 7.4 MB / class result demonstrated that continuous neural representations could be both higher-fidelity and **orders of magnitude more compact** than the voxel/octree methods they aimed to replace.

## See Also

- [NGLOD — Neural Geometric Level of Detail for Real-Time Rendering of Implicit 3D Shapes](nglod-neural-geometric-level-of-detail.md) — the direct successor (Takikawa et al., CVPR 2021) that makes DeepSDF-style neural SDFs real-time-renderable by replacing the single latent vector with a sparse-voxel-octree feature volume decoded by a tiny MLP, achieving >100× speed-up over DeepSDF in sphere-traced rendering
- [tempoGAN — Physics-Based GANs for Fluid Super-Resolution](tempogan-fluid-super-resolution.md) — another continuous-field neural representation, but applied to 4D fluid super-resolution rather than 3D shape surfaces
- [The Bitter Lesson](the-bitter-lesson.md) — DeepSDF is an instance of the pattern Sutton describes: a general method (MLP function approximation + learned latent codes) that scales with computation, rather than hand-engineered 3D data structures (voxels, octrees, template meshes)
- [Dual Contouring of Hermite Data](../real-time-rendering/dual-contouring-hermite-data.md) — Classical (non-neural) counterpart for extracting surfaces from signed fields: Ju et al. (SIGGRAPH 2002) use QEF minimizers on octrees to recover sharp features that Marching Cubes cannot, motivating the zero level-set extraction step DeepSDF replaces with raycasting.
- [BPT — Scaling Native Mesh Generation via Compressive Tokenization](bpt-mesh-generation.md) — the "native mesh generation" alternative to DeepSDF's implicit approach: rather than learning a continuous SDF that must be meshed by post-conversion (Marching Cubes → dense, over-smoothed geometry), BPT generates artist-topology triangle meshes directly with an auto-regressive Transformer.
- [nvdiffrast — Modular Primitives for High-Performance Differentiable Rendering](../real-time-rendering/nvdiffrast-modular-differentiable-rendering.md) — the explicit-mesh, analysis-by-synthesis route to recovering geometry from images: where DeepSDF fits an implicit latent-conditioned SDF, nvdiffrast differentiates the hardware rasterizer to optimize explicit triangle meshes + textures against image-space loss.

---

# 中文版本

# DeepSDF：学习连续符号距离函数以表示形状

> 来源：Park、Florence、Straub、Newcombe、Lovegrove（华盛顿大学 / MIT / Facebook Reality Labs），2019-01-16
> 原始资料：[DeepSDF raw extract](../../raw/deep-learning/2019-01-16-deep-sdf.md)

## 概述

DeepSDF（Park 等，CVPR 2019）是一种学习得到的、连续的**符号距离函数（Signed Distance Function, SDF）** 表示，能够刻画一整类 3D 形状。它不将形状离散化为体素、点云或固定拓扑的网格，而是用一个前馈 MLP `fθ(z, x)` 在给定潜在形状编码 `z` 的条件下，对查询点 `x` 到表面的有符号距离进行回归。表面本身就是所学函数的**零等值面（zero level-set）**，可通过 Marching Cubes 或光线投射恢复出来。论文的两点核心贡献是：（1）将 3D 形状建模形式化为由神经网络回归的连续隐式表面；（2）用**自解码器（auto-decoder）** 进行训练——一种无编码器的形式，逐形状的潜在编码与解码器权重通过反向传播联合优化。以每类形状 7.4 MB 的体量（相比之下单个未压缩的 512³ 体素网格就要 16.8 MB），DeepSDF 在保真度、模型大小与形状插补/补全能力之间取得了当时的最优权衡。

## 问题动机

既有的 3D 表示方法在喂给深度网络时都各自撞墙：

- **体素（Voxels）** —— 内存按立方量级增长，致密网格被限制在 ~128³，即便是八叉树变体也只能到 ~512³，远达不到视觉上令人信服的保真度，表面法线还呈块状。
- **点云（Point clouds）** —— 轻量且与传感器原生数据吻合，但不携带拓扑信息，无法生成水密（watertight）表面。
- **模板网格（Template meshes）** —— 提供固定的对应关系，但只能建模具有相同网格拓扑的形状。基于 2D 平面参数化的方法（AtlasNet）被限制在拓扑球面上，且生成的表面片未被缝合。

DeepSDF 通过完全不离散化场来绕开所有限制：网络*本身就是*场，通过对它进行查询即可恢复连续表面。作为通用函数逼近器，MLP 原则上能以任意精度表示连续形状函数；实践中精度受限于样本密度和网络容量。

## 用神经网络建模 SDF

符号距离函数将一个 3D 点映射为一个有符号标量——幅值是到最近表面的距离，符号表示在内部（负）还是外部（正）：

> SDF(x) = s : x ∈ R³, s ∈ R

形状的边界即等值面 `SDF(·) = 0`。这种表示天然就是一个**学得的二分类器**，其决策边界就是形状表面本身。

### 单形状 DeepSDF

针对一个目标形状，准备样本 `X = {(x, s) : SDF(x) = s}`，训练网络 `fθ` 使 `fθ(x) ≈ SDF(x)`。训练最小化**截断 L1** 损失：

> L(fθ(x), s) = | clamp(fθ(x), δ) − clamp(s, δ) |

其中 `clamp(x, δ) := min(δ, max(−δ, x))`。截断参数 `δ` 控制表面周围保持度量 SDF 的带状范围：大 `δ` → 光线追踪的步长安全、收敛快；小 `δ` → 把网络容量集中在表面附近的细节上。网络结构：8 层全连接、宽度 512、ReLU、tanh 输出、dropout、weight-norm（batch-norm 训练不稳定）。法线可通过对 `∂fθ(x)/∂x` 反向传播解析求得——这是相对体素方法的一大优势，后者法线只能来自有限差分模板。

### 编码形状的 DeepSDF（潜在条件）

要让一个网络表示一整类形状，将潜在向量 `z` 与 `x` 在输入层以及第 4 层各拼接一次：

> fθ(zi, x) ≈ SDFi(x)

对应编码 `z` 的表面即 `fθ(z, ·)` 的零等值面。形状在 `z` 空间中可平滑插值（见论文图 1——两个形状之间在潜在空间插值的光线投射渲染）。

## 自解码器形式化

方法论上的关键创新是完全抛弃编码器。自编码器训练一个编码器 `E` 产生瓶颈编码，推理时丢弃 `E`；自解码器则从一开始就跳过 `E`：每个训练形状配一个随机初始化的潜在编码，这些编码与解码器权重 `θ` 一并通过标准反向传播优化。

### 概率视角

假设形状编码服从零均值球面高斯先验 `p(zi) = N(0, σ²I)`，似然为 `pθ(sj | zi; xj) = exp(−L(fθ(zi, xj), sj))`，训练即最大化所有形状的联合对数后验：

> arg min_{θ, {zi}} Σ_i [ Σ_j L(fθ(zi, xj), sj) + (1/σ²) ||zi||² ]

高斯先验的正则项 `||zi||²` 对获得紧凑、可泛化的形状流形至关重要。编码从 `N(0, 0.01²)` 初始化，用 Adam 优化。（作者指出，尽管 VAE 与本方法共享高斯先验，VAE 优化的随机性在该问题上未能产生良好结果。）

### 推理（MAP）

测试阶段固定 `θ` 后，新观测对应的形状编码由 MAP 估计：

> ẑ = arg min_z Σ_(xj,sj)∈X L(fθ(z, xj), sj) + (1/σ²) ||z||²

关键在于，由于损失对 `z` 的梯度可逐样本分解，**观测集 `X` 的大小和分布可以是任意的**。这正是无需任何架构改动即可从部分输入（如单张深度图）完成形状补全的根源——相比之下，自编码器框架要求训练数据与部分输入分布相匹配。

## 数据准备

对每个 ShapeNet 网格：归一化到单位球，采样 50 万个空间点（在表面附近更密），通过寻找最近表面样本 `Ps` 计算 SDF 值。由于人工设计的网格常非水密且含多余内部结构，表面点 `Ps` 由环绕物体的若干虚拟相机采集、法线朝向各自相机；双面三角形过多的网格被剔除。

## 实验结果

在 ShapeNet 上与 OGN（八叉树体素，256³）、AtlasNet（参数化网格，1 片与 25 片）、3D-EPN（体素 SDF，32³）做对比。表示能力对照如下：

| 方法 | 类型 | 离散化 | 复杂拓扑 | 闭合表面 | 定向法线 | 大小 (GB) | 推理时间 (s) | 任务 |
|---|---|---|---|---|---|---|---|---|
| 3D-EPN | 体素 SDF | 32³ 体素 | ✓ | ✓ | ✓ | 0.42 | – | C |
| OGN | 八叉树 | 256³ 体素 | ✓ | ✓ | – | 0.54 | 0.32 | K |
| AtlasNet-Sph. | 参数化网格 | 1 片 | – | ✓ | – | 0.015 | 0.01 | K, U |
| AtlasNet-25 | 参数化网格 | 25 片 | – | ✓ | – | 0.172 | 0.32 | K, U |
| **DeepSDF** | 连续 SDF | 无 | ✓ | ✓ | ✓ | **0.0074** | 9.72 | K, U, C |

任务：(K) 已知形状，(U) 未知形状（自编码），(C) 形状补全。DeepSDF 是唯一能同时处理三项的方法，且比次小的方法（AtlasNet-Sph.）还小约 2 倍。

**已知形状（汽车，Chamfer Distance ×10³ / EMD）**：DeepSDF 平均 CD 0.084，而 OGN 为 0.167、AtlasNet-25 为 0.157——误差大致减半。EMD 差异较小，因为 500 个采样点对表面欠采样。

**未知形状（测试集自编码）**：DeepSDF 在椅子/飞机/桌子/台灯/沙发各类上均胜过 AtlasNet，在含孔洞的类别（椅子、沙发）上优势最大——AtlasNet 受限于拓扑球面假设而失败。

**从单视角深度图做形状补全**：直接在由深度图导出的 SDF 样本上求解式 (10)。每个深度像素产生两个 SDF 样本（分别在测量表面前方和后方偏移 `η` 处）。无需任何架构改动——在完整形状上训练的同一个解码器在推理时即可处理部分观测。

## 局限与未来方向

- **补全的推理延迟** —— 逐点前向 SDF 查询很廉价，但自解码（对 `z` 的 MAP 优化）很慢。作者建议用 Gauss-Newton 等利用解析导数的二阶方法替代 Adam。
- **规范姿态假设** —— DeepSDF 要求输入形状处于规范坐标系；野外补全需要对 `SE(3)` 变换空间显式优化，进一步增加推理时间。
- **单形状类范围** —— 一个网络只表示一类形状。将完整"可能的场景空间"（含动力学与纹理）纳入单一嵌入仍是开放挑战。

## 意义

DeepSDF 推动确立了**神经隐式表示（neural implicit representations）** 作为 3D 视觉的主流范式——用连续的、MLP 参数化的场替代离散网格。自解码器形式化（将逐样本潜在编码与解码器联合优化，再在测试时做 MAP 推理）成为后续神经隐式工作的反复出现的模式；潜在条件化 SDF 的思想也孕育了一批后续工作，包括 DeepSDF 自身的扩展以及更广泛的坐标 MLP 场景表示家族。7.4 MB/类 的结果证明：连续神经表示既能更高保真，又比它所要替代的体素/八叉树方法**紧凑数个数量级**。

## 参见

- [NGLOD —— 隐式 3D 形状的神经几何细节层次实时渲染](nglod-neural-geometric-level-of-detail.md) —— 直接后继工作（Takikawa 等，CVPR 2021）：以稀疏体素八叉树特征体替代单个潜在向量、由小型 MLP 解码，让 DeepSDF 式的神经 SDF 变得可实时渲染，在球追踪渲染上比 DeepSDF 加速 >100 倍。
- [tempoGAN —— 基于物理的流体超分辨 GAN](tempogan-fluid-super-resolution.md) —— 另一种连续场的神经表示，但用于 4D 流体超分辨，而非 3D 形状表面。
- [The Bitter Lesson（苦涩的教训）](the-bitter-lesson.md) —— DeepSDF 是 Sutton 所述模式的又一例证：用通用方法（MLP 函数逼近 + 学习到的潜在编码）随计算扩展，而非手工设计的 3D 数据结构（体素、八叉树、模板网格）。
- [Dual Contouring of Hermite Data（Hermite 数据的对偶轮廓线）](../real-time-rendering/dual-contouring-hermite-data.md) —— 从符号场提取表面的经典（非神经）对照工作：Ju 等（SIGGRAPH 2002）在八叉树上用 QEF 最小化恢复 Marching Cubes 无法保留的尖锐特征，对应 DeepSDF 用光线投射替代的零等值面提取步骤。
