# Mesh Reconstruction from Images — Four Representation Routes

> Sources: [nvdiffrast — Modular Primitives for High-Performance Differentiable Rendering](nvdiffrast-modular-differentiable-rendering.md); [Large Steps in Inverse Rendering of Geometry](large-steps-inverse-rendering.md); [DeepSDF — Learning Continuous SDFs for Shape Representation](../deep-learning/deep-sdf.md); [NeRF — Neural Radiance Fields for View Synthesis](nerf-neural-radiance-fields.md); [NeuS — Learning Neural Implicit Surfaces by Volume Rendering](neus-neural-implicit-surfaces.md); [3D Gaussian Splatting for Real-Time Radiance Field Rendering](3d-gaussian-splatting.md); [Neural Rendering in UE5](neural-rendering-ue5.md); [Dual Contouring of Hermite Data](dual-contouring-hermite-data.md); [SURFS UP — Learning Fluid Simulation for Novel Surfaces](../physics-simulation/surfsup-fluid-simulation-novel-surfaces.md)
> Archived: 2026-07-22 (source articles for NeRF, NeuS, 3DGS added 2026-07-22)

## Overview

Recovering a 3D mesh from images ("shape-from-image" / analysis-by-synthesis) is done four different ways depending on the **underlying shape representation**: explicit mesh, implicit SDF, implicit radiance field (NeRF), or explicit Gaussian point cloud (3DGS). Only the explicit-mesh route (nvdiffrast + Large Steps) *directly* optimizes a mesh — its output is engineering-ready geometry with clean topology. The other three learn a field or a point cloud from images and extract a mesh as a **post-process** (Marching Cubes on an isosurface, or surfel/TSDF surface reconstruction), typically yielding bloated or non-manifold meshes that need cleanup. The central trade-off is **topology**: explicit-mesh methods fix topology up front via a hand-chosen seed mesh, while the field-based methods (SDF/NeRF) let topology emerge automatically from an isosurface. This page synthesizes the four routes and how each turns pixels into polygons.

> This is a point-in-time archive of a conversational synthesis. The NeRF, NeuS, and 3DGS claims are now backed by dedicated wiki articles — see [NeRF](nerf-neural-radiance-fields.md), [NeuS](neus-neural-implicit-surfaces.md), and [3D Gaussian Splatting](3d-gaussian-splatting.md) for the detailed, source-cited treatments.

## Route 1 — Explicit mesh: nvdiffrast + Large Steps

The only route where **the optimization variable *is* the mesh**, so "reconstructing a mesh" is literally the training loop.

- **[nvdiffrast](nvdiffrast-modular-differentiable-rendering.md)** supplies correct, fast, occlusion-consistent gradients by differentiating the standard hardware graphics pipeline. It renders a candidate mesh, compares to reference images, and backpropagates pixel error to vertex positions/textures.
- **[Large Steps](large-steps-inverse-rendering.md)** fixes the *optimization* half: sparse, huge silhouette gradients otherwise tangle the mesh (inversions, self-intersections). It preconditions the rendering gradient by `(I+λL)⁻¹` — a cheap implicit heat-diffusion step that spreads concentrated gradients globally in one step, *without adding a term to the objective*.

**How topology is determined:** it is **not** inferred from images — it is fixed by the initial (seed) mesh and never changes during optimization. The seed is hand-picked to match the target's topological type:

| Target | Seed mesh | Rationale |
|--------|-----------|-----------|
| Bob | torus | genus-1 target |
| T-Shirt | sphere with 4 holes cut | 4 openings (neck, 2 sleeves, hem) |
| Planck | sphere with 1 hole | 1 opening |
| Bunny / Nefertiti / Suzanne | icosphere | closed, simply-connected |
| Dragon | icosphere → periodic remeshing | starts coarse, refines |

The vertex budget n is also chosen up front (it caps recoverable detail). Because `(I+λL)⁻¹` only moves vertices along a fixed connectivity (combinatorial Laplacian depends only on topology), the number and location of holes stay fixed. Per the Large Steps conclusion, the method **cannot punch holes or meld overlapping geometry** — topology change is out of scope.

**Output quality:** best of the four — native, clean, UV-able, LOD-able mesh. This is why mesh-first differentiable rendering has not been displaced for game/animation pipelines.

## Route 2 — Implicit SDF: DeepSDF

**[DeepSDF](../deep-learning/deep-sdf.md)** is a *shape representation*, not an image-inversion method by itself. It encodes a whole shape class in a latent-conditioned MLP `f_θ(x, z) → signed distance`; the surface is the **zero level-set**, extracted via Marching Cubes. Its auto-decoder training (encoder-less; jointly optimize latent codes `{z_i}` + weights θ, MAP-infer z at test time) gives a differentiable, continuous shape space where z is "the coordinate of a shape."

**How it does image reconstruction (extension work, not the original paper):** wrap the representation in a renderer and drive z with an image loss:

    image I_ref → optimize z so that render(MarchingCubes(f_θ(·, z))) ≈ I_ref → extract mesh

Two variants:
- **Auto-decoder + differentiable rendering** — treat z as the optimization variable, backprop image loss to z (same analysis-by-synthesis loop as Route 1, but over a ~256-D latent instead of O(n) vertices). Topology emerges from the level-set. Weakness: gradient flow through Marching Cubes needs a differentiable isosurface trick (e.g. DMTet).
- **Learned encoder** — train a CNN `E: image → z` (OccNet/IM-Net-style) so inference is a single forward pass, no optimization loop.

**How topology is determined:** automatically, from the SDF zero level-set — can produce holes/splits without a hand-authored seed. This is precisely the limitation of Route 1 that SDFs sidestep. Weakness: representable shapes are bounded by MLP capacity and the training distribution (it can't represent a shape class it never saw).

## Route 3 — Implicit radiance field: NeRF

(Full detail: [NeRF](nerf-neural-radiance-fields.md), [NeuS](neus-neural-implicit-surfaces.md).) NeRF learns an MLP `f_θ(x, d) → (σ, c)` (density + view-dependent color) by **volume rendering**: cast a ray per pixel (camera poses from COLMAP), sample points, query σ/c, α-composite along the ray, and match the pixel color with an L2 loss. Crucially, **training involves no mesh and no explicit surface** — the representation is entirely implicit in the MLP weights, topology fully implicit.

**How to get a mesh (a separate post-process):**
1. Sample the density field σ on a 3D grid.
2. Marching Cubes at an empirical isovalue τ (~10–50).
3. Triangulate.

**Problems:** meshes are bloated (hundreds of thousands to millions of triangles at fixed voxel resolution), poor quality, need decimation; no UVs, no topology guarantees. Improvements swap density for an SDF field so the surface is well-defined and extraction is cleaner ([**NeuS**](neus-neural-implicit-surfaces.md) / VolSDF), and use hash grids for fast field queries (**Instant-NGP**).

## Route 4 — Explicit Gaussians: 3D Gaussian Splatting (3DGS)

(Full detail: [3D Gaussian Splatting](3d-gaussian-splatting.md).) 3DGS represents the scene as ~1M anisotropic 3D Gaussians (center μ, covariance Σ, opacity α, spherical-harmonic view-dependent color). It is **explicit but not a mesh — a point cloud**. Training initializes from an SfM point cloud, renders each Gaussian via differentiable **splatting** (project to 2D, α-blend), and backpropagates image loss to the Gaussian parameters, with adaptive density control (split/prune Gaussians) so the count varies during training. Fast to train and render (no MLP, no ray sampling). As covered in [Neural Rendering in UE5](neural-rendering-ue5.md), the production 3DGS-to-Nanite pipeline turns these into engine-ready meshes.

**How to get a mesh (post-process):**
- **Surfels → mesh:** treat each Gaussian as a surface element (center + normal from the smallest-eigenvalue covariance direction), then stitch via Poisson Surface Reconstruction / Delaunay, then decimate/remesh.
- **TSDF fusion:** render depth maps from the trained 3DGS, fuse multi-view depth into a TSDF volume (KinectFusion-style), Marching Cubes.

**Problems:** anisotropic Gaussians (stretched to fake view-dependent effects) confuse surfelization; millions of Gaussians → huge meshes; no topology guarantee (non-manifold, self-intersections possible). Newer work regularizes toward surface Gaussians (SuGaR) or replaces splatting with differentiable mesh extraction (Gaussian Opacity Fields).

## Comparison

| Dimension | nvdiffrast + Large Steps | DeepSDF | NeRF | 3DGS |
|-----------|--------------------------|---------|------|------|
| Representation | explicit mesh vertices | implicit MLP(z,x)→SDF | implicit MLP(x,d)→(σ,c) | explicit Gaussian point cloud |
| Training target | image loss | shape SDF supervision | image loss (volume render) | image loss (splatting) |
| Mesh acquisition | **is the mesh** (direct) | Marching Cubes on SDF zero-set | Marching Cubes on σ isosurface | surfelize + reconstruct / TSDF fusion |
| Topology source | seed mesh (fixed) | zero level-set (automatic) | isosurface (automatic) | inferred in post-process |
| Topology mutable? | no | yes | yes | (post-process dependent) |
| Optimization dim | O(n) vertices | O(256) latent | MLP weights | Gaussian params (~1M) |
| Render speed | fast (hardware raster) | slow (MC first) | slow (ray sampling) | fast (splatting) |
| Mesh quality | best (native) | medium (MC) | poor (bloated) | poor (point stitching) |

## Key insights

- **Three of the four are "representation + differentiable rendering" combos** (nvdiffrast/DeepSDF/NeRF); they differ only in the representation (mesh / SDF / radiance field). **3DGS is the outlier** — its representation is a directly renderable point cloud, so training is fast but the mesh is an afterthought.
- **"Building a mesh from images" is direct only in Route 1.** For the other three, training yields a field or point cloud, and the mesh is extracted afterward.
- **The topology decision is the fork in the road.** Explicit-mesh = you author topology and get clean output but no topology change. Field-based (SDF/NeRF) = topology is free but the mesh is a lossy extraction.
- **Convergence trend:** hybrids combine strengths — DMTet/FlexiCubes (implicit SDF + differentiable Marching Cubes, fed to nvdiffrast for rendering) get topology mutability *plus* clean differentiable mesh output; SuGaR/GOF push 3DGS toward extractable surfaces. See also the related fluid-shape inverse-design line in [SURFS UP](../physics-simulation/surfsup-fluid-simulation-novel-surfaces.md) (differentiable through an SDF-conditioned simulator) and the classic signed-field-to-mesh extraction in [Dual Contouring](dual-contouring-hermite-data.md).

## See Also

- [Large Steps in Inverse Rendering of Geometry](large-steps-inverse-rendering.md)
- [nvdiffrast — Modular Primitives for High-Performance Differentiable Rendering](nvdiffrast-modular-differentiable-rendering.md)
- [DeepSDF — Learning Continuous SDFs for Shape Representation](../deep-learning/deep-sdf.md)
- [Neural Rendering in UE5](neural-rendering-ue5.md)
- [Dual Contouring of Hermite Data](dual-contouring-hermite-data.md)
- [SURFS UP — Learning Fluid Simulation for Novel Surfaces](../physics-simulation/surfsup-fluid-simulation-novel-surfaces.md)

---

# 中文版本

# 基于图像的 Mesh 重建 —— 四条表示路线

> 来源：[nvdiffrast：面向高性能可微渲染的模块化基元](nvdiffrast-modular-differentiable-rendering.md)；[几何逆向渲染中的大步长（Large Steps）](large-steps-inverse-rendering.md)；[DeepSDF — 学习用于形状表示的连续 SDF](../deep-learning/deep-sdf.md)；[Neural Rendering in UE5](neural-rendering-ue5.md)；[Dual Contouring of Hermite Data](dual-contouring-hermite-data.md)；[SURFS UP — 面向新表面的流体模拟学习](../physics-simulation/surfsup-fluid-simulation-novel-surfaces.md)
> 归档日期：2026-07-22

## 概述

从图像恢复 3D 网格（shape-from-image / 分析-合成）有四种做法，取决于**底层形状表示**：显式网格、隐式 SDF、隐式辐射场（NeRF）、显式高斯点云（3DGS）。只有显式网格路线（nvdiffrast + Large Steps）*直接*优化网格——其输出是工程可用、拓扑干净的几何。另外三条从图像学到一个场或点云，网格是**后处理**抽取的（在等值面上跑 Marching Cubes，或做 surfel/TSDF 表面重建），通常得到臃肿或非流形的网格，需要清理。核心权衡是**拓扑**：显式网格方法用人工挑选的种子网格预先固定拓扑，而基于场的方法（SDF/NeRF）让拓扑从等值面自动浮现。本页综合这四条路线，以及各自如何把像素变成多边形。

> 这是一次对话综合的时间点归档。NeRF、NeuS、3DGS 的论断现已有专门的 wiki 文章支撑——详见 [NeRF](nerf-neural-radiance-fields.md)、[NeuS](neus-neural-implicit-surfaces.md)、[3D Gaussian Splatting](3d-gaussian-splatting.md)（带来源引用的详细论述）。

## 路线一 —— 显式网格：nvdiffrast + Large Steps

唯一一条**优化变量本身*就是*网格**的路线，因此"重建网格"字面上就是训练循环。

- **[nvdiffrast](nvdiffrast-modular-differentiable-rendering.md)** 通过对标准硬件图形管线求微分，提供正确、快速、与遮挡一致的梯度。它渲染候选网格、与参考图像对比、把像素误差反传到顶点位置/纹理。
- **[Large Steps](large-steps-inverse-rendering.md)** 修复*优化*一侧：稀疏而巨大的轮廓梯度否则会把网格缠结（翻面、自相交）。它用 `(I+λL)⁻¹` 对渲染梯度做预条件——一次廉价的隐式热扩散步，把集中的梯度一步扩散到全局，*却不给目标函数添加任何项*。

**拓扑如何确定：** 它**不是**从图像推断的——由初始（种子）网格固定，优化中永不改变。种子按目标的拓扑类型人工挑选：

| 目标 | 种子网格 | 理由 |
|------|----------|------|
| Bob | 环面 | genus-1 目标 |
| T-Shirt | 挖 4 个洞的球面 | 4 个开口（领口、双袖、下摆） |
| Planck | 挖 1 个洞的球面 | 1 个开口 |
| Bunny / Nefertiti / Suzanne | icosphere | 闭合、单连通 |
| Dragon | icosphere → 周期性重网格化 | 从粗到细 |

顶点预算 n 也预先选定（它限制可恢复的细节）。由于 `(I+λL)⁻¹` 只沿固定连通性移动顶点（组合拉普拉斯只依赖拓扑），洞的数量与位置保持不变。据 Large Steps 结论，该方法**无法打洞或合并重叠几何**——拓扑改变不在其能力范围内。

**输出质量：** 四者中最佳——原生、干净、可 UV、可 LOD。这正是 mesh-first 可微渲染至今未被替代的原因。

## 路线二 —— 隐式 SDF：DeepSDF

**[DeepSDF](../deep-learning/deep-sdf.md)** 本身是一种*形状表示*，不是图像反演方法。它把一整类形状编码进一个 latent 条件化的 MLP `f_θ(x, z) → 有符号距离`；表面是**零等值面**，经 Marching Cubes 提取。其 auto-decoder 训练（无 encoder；联合优化 latent 码 `{z_i}` 与权重 θ，测试时 MAP 推断 z）给出一个可微、连续的形状空间，其中 z 是"某个形状的坐标"。

**它如何做图像重建（扩展工作，非原论文）：** 把表示包进一个渲染器，用图像损失驱动 z：

    图像 I_ref → 优化 z 使 render(MarchingCubes(f_θ(·, z))) ≈ I_ref → 提取网格

两种变体：
- **Auto-decoder + 可微渲染** —— 把 z 当优化变量，把图像损失反传到 z（与路线一相同的分析-合成循环，但优化的是 ~256 维 latent 而非 O(n) 顶点）。拓扑从等值面浮现。弱点：穿过 Marching Cubes 的梯度流需要可微等值面技巧（如 DMTet）。
- **学习式 encoder** —— 训练一个 CNN `E: 图像 → z`（OccNet/IM-Net 风格），推理时单次前向、无优化循环。

**拓扑如何确定：** 自动，来自 SDF 零等值面——无需人工种子即可产生洞/分裂。这正是 SDF 绕开路线一局限之处。弱点：可表示的形状受 MLP 容量与训练分布约束（无法表示没见过的形状类）。

## 路线三 —— 隐式辐射场：NeRF

（详见 [NeRF](nerf-neural-radiance-fields.md)、[NeuS](neus-neural-implicit-surfaces.md)。）NeRF 通过**体渲染**学习一个 MLP `f_θ(x, d) → (σ, c)`（密度 + 视角相关颜色）：每像素投一条射线（相机位姿由 COLMAP 算），采样点、查询 σ/c、沿射线 α 合成、与像素颜色算 L2 损失并反传到 θ。关键是**训练不涉及网格、也无显式表面**——表示完全隐含在 MLP 权重里，拓扑完全隐式。

**如何拿到网格（独立后处理）：**
1. 在 3D 网格上采样密度场 σ。
2. 在经验等值 τ（约 10–50）处跑 Marching Cubes。
3. 三角化。

**问题：** 网格臃肿（固定体素分辨率下几十万到几百万三角形）、质量差、需 decimation；无 UV、无拓扑保证。改进方案把密度换成 SDF 场使表面明确、提取更干净（**NeuS / VolSDF**），并用哈希网格加速场查询（**Instant-NGP**）。

## 路线四 —— 显式高斯：3D Gaussian Splatting（3DGS）

（详见 [3D Gaussian Splatting](3d-gaussian-splatting.md)。）

3DGS 用约 1M 个各向异性 3D 高斯表示场景（中心 μ、协方差 Σ、不透明度 α、球谐视角相关颜色）。它**显式但不是网格——是点云**。训练从 SfM 点云初始化，用可微 **splatting** 渲染每个高斯（投影到 2D、α 混合），把图像损失反传到高斯参数，并做自适应密度控制（分裂/删除高斯）使数量在训练中变化。训练与渲染都快（无 MLP、无射线采样）。如 [Neural Rendering in UE5](neural-rendering-ue5.md) 所述，生产级 3DGS-to-Nanite 管线把它们转成引擎可用的网格。

**如何拿到网格（后处理）：**
- **Surfel → 网格：** 把每个高斯当表面元素（中心 + 由协方差最小特征值方向得到的法向），再用泊松表面重建 / Delaunay 缝合，然后 decimate/remesh。
- **TSDF 融合：** 从训好的 3DGS 渲染深度图，把多视角深度融合成 TSDF 体（KinectFusion 风格），再 Marching Cubes。

**问题：** 各向异性高斯（被拉成长条以模拟视角相关效果）会干扰 surfelize；数百万高斯 → 网格巨大；无拓扑保证（可能非流形、自相交）。较新工作把高斯正则化为表面高斯（SuGaR），或用可微网格提取替代 splatting（Gaussian Opacity Fields）。

## 对比

| 维度 | nvdiffrast + Large Steps | DeepSDF | NeRF | 3DGS |
|------|--------------------------|---------|------|------|
| 表示 | 显式网格顶点 | 隐式 MLP(z,x)→SDF | 隐式 MLP(x,d)→(σ,c) | 显式高斯点云 |
| 训练目标 | 图像损失 | 形状 SDF 监督 | 图像损失（体渲染） | 图像损失（splatting） |
| 网格获取 | **本身即网格**（直接） | 在 SDF 零等值面跑 MC | 在 σ 等值面跑 MC | surfelize + 重建 / TSDF 融合 |
| 拓扑来源 | 种子网格（固定） | 零等值面（自动） | 等值面（自动） | 后处理推断 |
| 拓扑可变？ | 否 | 是 | 是 | （取决于后处理） |
| 优化维度 | O(n) 顶点 | O(256) latent | MLP 权重 | 高斯参数（~1M） |
| 渲染速度 | 快（硬件光栅化） | 慢（要先 MC） | 慢（射线采样） | 快（splatting） |
| 网格质量 | 最佳（原生） | 中（MC 提取） | 差（臃肿） | 差（点云拼接） |

## 关键洞察

- **四者中有三者是"表示 + 可微渲染"的组合**（nvdiffrast/DeepSDF/NeRF），区别仅在表示（网格 / SDF / 辐射场）。**3DGS 是异类**——其表示就是可直接渲染的点云，因此训练快，但网格是事后补出来的。
- **"从图像建网格"只有路线一是直接的。** 另外三个训练得到场或点云，网格是事后抽取。
- **拓扑决策是分岔口。** 显式网格 = 你自己定拓扑、输出干净但不能改拓扑。基于场（SDF/NeRF）= 拓扑免费但网格是有损提取。
- **融合趋势：** 混合方案结合各自优势——DMTet/FlexiCubes（隐式 SDF + 可微 Marching Cubes，接 nvdiffrast 渲染）在获得拓扑可变性的*同时*得到干净的可微网格输出；SuGaR/GOF 把 3DGS 推向可提取表面。另见 [SURFS UP](../physics-simulation/surfsup-fluid-simulation-novel-surfaces.md) 中相关的流体形状逆向设计路线（通过以 SDF 为条件的模拟器可微）以及 [Dual Contouring](dual-contouring-hermite-data.md) 中经典的有符号场到网格的提取。

## 参见

- [几何逆向渲染中的大步长（Large Steps）](large-steps-inverse-rendering.md)
- [nvdiffrast：面向高性能可微渲染的模块化基元](nvdiffrast-modular-differentiable-rendering.md)
- [DeepSDF — 学习用于形状表示的连续 SDF](../deep-learning/deep-sdf.md)
- [Neural Rendering in UE5](neural-rendering-ue5.md)
- [Dual Contouring of Hermite Data](dual-contouring-hermite-data.md)
- [SURFS UP — 面向新表面的流体模拟学习](../physics-simulation/surfsup-fluid-simulation-novel-surfaces.md)
