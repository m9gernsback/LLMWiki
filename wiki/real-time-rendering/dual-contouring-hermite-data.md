# Dual Contouring of Hermite Data

> Sources: Ju, Losasso, Schaefer, Warren (Rice University), 2002
> Raw: [Dual Contouring of Hermite Data](../../raw/real-time-rendering/2002-07-dual-contouring-of-hermite-data.md)
> Updated: 2026-07-04 (added Chinese version)

*English below; 中文版见文末 ([跳转](#对偶等值线构建中文版本)).*

## Overview

Ju et al. (SIGGRAPH 2002) introduced **Dual Contouring**, a method for contouring a signed 3D grid whose edges are tagged with **Hermite data** — exact intersection points *and* their surface normals. The algorithm generates one vertex per sign-changing cube (positioned at the minimizer of a Quadratic Error Function, QEF) and one quad per sign-changing edge (connecting the four cube minimizers that share that edge). Compared to its predecessors, Dual Contouring's key advantages are:

1. **Sharp features for free** — Unlike Extended Marching Cubes (EMC), it never explicitly tests for features; every contour vertex is QEF-positioned, so sharp vertices and edges emerge naturally from the normals.
2. **Crack-free adaptive octrees** — A "minimal edges" rule produces closed polygonal meshes on *any* simplified octree, with no restricted-octree constraints and no crack patching.
3. **Topology preservation** — A simple three-check sign test on the 3×3×3 sub-grid guarantees that collapsing an interior octree node does not change the contour's topology (or, in the multi-material case, the topology of textured regions).

The paper was born from a Rice University game-engine rewrite: implicit modeling on uniform 64³ grids lacked sharp edges and wasted polygons on flat regions. The authors added octrees (inspired by Adaptively Sampled Distance Fields), Hermite data at edges (inspired by EMC), and QEF-based simplification (inspired by Lindstrom 2000), then contributed the dual contouring rule, a numerically stable QEF representation via QR decomposition, the minimal-edges polygonization, and the topology-safety test.

## Prior Art: Cube-Based vs. Dual Methods

Two families of contouring algorithms for signed grids existed before this work:

- **Cube-based (Marching Cubes and variants)** — generates polygon(s) *inside* each sign-changing cube, with vertices constrained to lie on the cube's edges at the intersection points. Simple, but cannot reproduce sharp features (vertices are locked to edges) and tends to produce many tiny polygons tiling flat regions.
- **Dual (SurfaceNets, Gibson 1998)** — generates *one vertex per cube* (free to move inside the cube) and connects vertices across sign-changing edges into quads. Produces better aspect ratios, but uses an ad-hoc vertex positioning rule (no Hermite data).
- **Hybrid (Extended Marching Cubes, Kobbelt et al. 2001)** — detects feature cubes by examining normal cones, places a QEF-minimizing vertex there, and builds a triangle fan to the cube's edges. Requires explicit feature detection and special-case processing.

Dual Contouring takes EMC's QEF vertex rule and applies it to *every* vertex (via SurfaceNets's connectivity rule), eliminating the feature/no-feature branch entirely.

## The Dual Contouring Algorithm

Given a signed grid (or octree) with edges tagged by intersection points pᵢ and unit normals nᵢ:

1. **Per cube** — For each cube that exhibits a sign change, generate one vertex positioned at the minimizer of the QEF:
   > E[x] = Σᵢ (nᵢ · (x − pᵢ))²

2. **Per edge** — For each edge that exhibits a sign change, generate a quad connecting the minimizing vertices of the four cubes containing the edge.

That is the entire uniform-grid algorithm. The QEF minimizer is the point that best satisfies all the normal equations simultaneously — i.e., the point that lies on all the tangent planes defined by the (pᵢ, nᵢ) pairs. Where multiple materials meet inside a cube, the minimizer sits at or near their intersection, allowing crisp edges (e.g., embossed characters) to be reproduced.

## Numerically Stable QEFs via QR Decomposition

The standard representation of E[x] expands it as `xᵀ AᵀA x − 2 xᵀ Aᵀb + bᵀb` and stores the 10 floats (AᵀA, Aᵀb, bᵀb). This is numerically unstable: for a 256³ grid, bᵀb can be on the order of 10⁶, and since floats have ~6 decimal digits of precision, evaluating E[x] on a flat region (where it should be zero) yields an error on the order of 1.

The paper's alternative uses the **QR decomposition** of the augmented matrix (A | b):

> Q (A | b) = ( Â | b̂ ; 0 | r )

where Â is upper triangular 3×3, b̂ is a 3-vector, and r is a scalar. Because Q is orthogonal, E[x] = (Âx − b̂)ᵀ (Âx − b̂) + r². With this representation, b̂ entries are on the order of 10⁻³ in flat regions, so the computed E[x] is on the order of 10⁻⁶ — restoring float precision without doubling memory.

The minimizer x̂ is found by solving Â x̂ = b̂ via back-substitution; if Â is near-singular (normals nearly coplanar), the SVD pseudo-inverse is used with singular values below 0.1 truncated, and x̂ is pulled toward the centroid of the pᵢ.

**Concrete impact**: simplifying the temple model to an error of 0.014 produced 78K polygons with the standard representation and 36K polygons with the QR representation — purely from improved numerical stability.

## Adaptive Dual Contouring on Octrees

The uniform-grid algorithm wastes space on homogeneous cubes. The adaptive variant replaces the grid with a signed octree (inspired by Adaptively Sampled Distance Fields, Frisken et al. 2000):

1. **Build** — Top-down partition (for implicit/polygonal models) or bottom-up collapse of homogeneous regions (for existing uniform grids).
2. **Simplify** — Compute a QEF per heterogeneous leaf; form interior-node QEFs by summing children (via the QR merge-and-rotate rule); collapse interior nodes whose QEF residual is below tolerance.
3. **Polygonize** — Apply the dual contouring rule restricted to **minimal edges**.

### The Minimal Edges Rule (Crack-Free Polygonization)

Prior octree contouring methods either restricted the octree (neighbors differ by at most one level) and performed crack repair, or enumerated edges and special-cased crack-prone configurations. Dual Contouring's rule is simpler:

> For each **minimal edge** (a leaf-cube edge that does not properly contain any edge of a neighboring leaf) that exhibits a sign change, generate a polygon connecting the minimizing vertices of cubes that contain the edge.

This always produces a closed mesh because every edge in the dual contour is generated by pairs of face-adjacent leaf cubes, and the minimal edges tiling their common face always exhibit an *even* number of sign changes (the face boundary is a closed curve). In transitional areas (one coarse cube face-adjacent to four fine cubes), minimal edges are shared by three cubes and produce triangles, giving smooth quad-to-triangle-to-quad transitions without cracks.

### Recursive Enumeration

Instead of enumerating edges and walking the octree to find neighbors, the authors use a mutually recursive traversal: `cellProc[q]` spawns calls to `faceProc` (12 face-adjacent child pairs) and `edgeProc` (6 edge-adjacent child quartets); `faceProc` spawns 4 `faceProc` + 4 `edgeProc`; `edgeProc` spawns 2 `edgeProc`. Recursion terminates at minimal edges where all participants are leaves. Running time is linear in the octree size.

## Topology-Preserving Simplification

QEF-based simplification can change the contour's topology (merging distinct components, fusing parts of an embossed character). To prevent this, the paper gives a three-check test for whether an interior octree node (whose eight children are leaves) can be safely collapsed:

1. **Coarse manifold check** — The dual contour of the coarse cube (2×2×2 sign grid) must be a manifold.
2. **Fine manifold check** — The dual contour of each fine cube (each of the 8 leaves) must be a manifold.
3. **Sub-face equivalence** — On each coarse edge, face, and the cube interior, the middle sign of the fine 3×3×3 grid must agree with at least one of the corresponding coarse corners.

The manifold check (Gerstner and Pajarola 2000) repeatedly collapses same-sign cube edges to a single vertex; the contour is a manifold iff the result is a single edge. This is pre-computable into a 2⁸-entry lookup table. The sub-face equivalence check is a sequence of sign comparisons on the 3×3×3 grid.

### Multi-Material Extension

For textured contours (multiple material indices instead of ± signs), the contour is inherently non-manifold in the two-material sense, but each material's *boundary* can still be manifold — a condition the authors call **quasi-manifold**. The safety test generalizes by replacing the manifold check with a quasi-manifold check: collapse same-index edges; the contour is a quasi-manifold iff the resulting edge graph is a simplex (point, segment, triangle, or tetrahedron). This is pre-computable into a 4⁸-entry table. (If a cube has ≥5 distinct indices, its edge graph cannot collapse to a simplex.) The sign-comparison sub-face checks are unchanged.

## Results

Performance on a consumer PC with a GeForce 3, after simplification to an error tolerance of 0.01 (all grids have unit spacing):

| model        | grid    | # quads  | simplify + polygonize (ms) | space (MB) |
|--------------|---------|----------|---------------------------|------------|
| part         | 64³     | 2,578    | 44                        | 1.3        |
| Chinese cube | 128³    | 1,646    | 636                       | 32         |
| temple       | 256³    | 39,201   | 3,586                     | 156        |
| david        | 512³    | 143,533  | 2,948                     | 91         |

Real-time CSG operations (spheres of radius 6) took approximately 30 ms. The David model (512³, from the Michelangelo Project scan) demonstrates the method scaling to scanned data.

## Significance

Dual Contouring became a foundational algorithm for interactive implicit modeling — it combined sharp-feature preservation (previously requiring explicit feature detection in EMC) with the simplicity and better aspect ratios of dual methods. Its octree formulation enabled real-time CSG on consumer hardware and directly motivated later work on destructible geometry in games and on Adaptive Distance Fields. The QR-based QEF representation and the topology-safety test are independent contributions that apply to any QEF-driven simplification pipeline.

## See Also

- [DeepSDF — Learning Continuous SDFs for Shape Representation](../deep-learning/deep-sdf.md) — Modern neural analogue: a learned continuous SDF whose zero level-set is extracted via Marching Cubes / raycasting. Dual Contouring is a classical non-neural alternative for extracting the surface from any signed field (including an SDF).
- [NGLOD — Neural Geometric Level of Detail](../deep-learning/nglod-neural-geometric-level-of-detail.md) — Neural SDF rendering with octree LOD; combines octree sparsity (as in this paper) with tiny MLP decoders for real-time sphere tracing.
- [GPU Distance-Mesh Voronoi Diagrams](gpu-distance-mesh-voronoi-diagrams.md) — Another classical graphics algorithm (SIGGRAPH 1999) that uses the Z-buffer as a parallel distance-comparison engine; contemporaneous GPU-driven geometry processing from the same era.

---

# 对偶等值线构建（中文版本）

> 来源：Ju, Losasso, Schaefer, Warren (Rice University), 2002
> 原文：[Dual Contouring of Hermite Data](../../raw/real-time-rendering/2002-07-dual-contouring-of-hermite-data.md)
> 更新于：2026-07-04

## 概述

Ju 等人（SIGGRAPH 2002）提出了**对偶等值线构建（Dual Contouring）**，一种对带符号 3D 网格进行等值线构建的方法，其中网格的边上带有**Hermite 数据**——精确的交点*以及*它们的表面法线。该算法为每个发生符号变化的立方体生成一个顶点（放置在二次误差函数 QEF 的极小点处），并为每条发生符号变化的边生成一个四边形（连接共享该边的四个立方体的极小点顶点）。与前代方法相比，对偶等值线构建的核心优势在于：

1. **天然保留尖锐特征**——不同于扩展移动立方体（EMC），它从不显式检测特征；每个等值线顶点都由 QEF 定位，因此尖锐的顶点和边会自然地从法线中浮现。
2. **自适应八叉树无裂纹**——"最小边"规则在*任意*简化八叉树上都能生成闭合的多边形网格，无需受限八叉树约束，也无需裂纹修补。
3. **拓扑保持**——在 3×3×3 子网格上的一个简单三步符号测试，保证折叠内部八叉树节点时不会改变等值线的拓扑（在多材质情况下，也不会改变带纹理区域的拓扑）。

本文源于 Rice University 的一次游戏引擎重写：基于均匀 64³ 网格的隐式建模缺乏尖锐边缘，并在平坦区域浪费多边形。作者引入了八叉树（受 Adaptively Sampled Distance Fields 启发）、边上的 Hermite 数据（受 EMC 启发）以及基于 QEF 的简化（受 Lindstrom 2000 启发），随后贡献了对偶等值线构建规则、基于 QR 分解的数值稳定 QEF 表示、最小边多边形化规则以及拓扑安全测试。

## 前代工作：基于立方体 vs. 对偶方法

在此工作之前，针对带符号网格的等值线构建算法分为两大家族：

- **基于立方体（移动立方体 Marching Cubes 及其变体）**——在每个发生符号变化的立方体*内部*生成多边形，顶点被约束在立方体的边上的交点处。简单，但无法复现尖锐特征（顶点被锁定在边上），并且倾向于在平坦区域产生大量铺面的小多边形。
- **对偶方法（SurfaceNets, Gibson 1998）**——为每个立方体生成*一个顶点*（可在立方体内部自由移动），并在发生符号变化的边之间将顶点连接成四边形。长宽比更好，但使用了临时性的顶点定位规则（没有 Hermite 数据）。
- **混合方法（扩展移动立方体 EMC，Kobbelt 等人 2001）**——通过检查法线锥检测特征立方体，在那里放置一个 QEF 极小点顶点，并向立方体的边构建三角扇。需要显式特征检测和特殊处理。

对偶等值线构建采用 EMC 的 QEF 顶点规则，并将其应用于*每个*顶点（通过 SurfaceNets 的连接规则），完全消除了"特征/非特征"分支。

## 对偶等值线构建算法

给定一个带符号的网格（或八叉树），边上标注有交点 pᵢ 和单位法线 nᵢ：

1. **逐立方体**——对每个发生符号变化的立方体，生成一个顶点，位于 QEF 的极小点处：
   > E[x] = Σᵢ (nᵢ · (x − pᵢ))²

2. **逐边**——对每条发生符号变化的边，生成一个四边形，连接包含该边的四个立方体的极小点顶点。

这就是整个均匀网格算法。QEF 极小点是同时最好地满足所有法线方程的点——即位于由 (pᵢ, nᵢ) 对定义的所有切平面上的点。当多种材质在一个立方体内相遇时，极小点位于或接近它们的交点，从而可以复现清晰的边缘（如浮雕字符）。

## 通过 QR 分解实现数值稳定的 QEF

E[x] 的标准表示将其展开为 `xᵀ AᵀA x − 2 xᵀ Aᵀb + bᵀb`，并存储这 10 个浮点数（AᵀA、Aᵀb、bᵀb）。这在数值上不稳定：对于 256³ 网格，bᵀb 可能达到 10⁶ 量级，而浮点数只有约 6 位十进制精度，在平坦区域（此处 E[x] 应为零）求值 E[x] 会产生约 1 的误差。

本文的替代方案使用增广矩阵 (A | b) 的 **QR 分解**：

> Q (A | b) = ( Â | b̂ ; 0 | r )

其中 Â 是 3×3 上三角矩阵，b̂ 是长度为 3 的列向量，r 是标量。由于 Q 正交，E[x] = (Âx − b̂)ᵀ (Âx − b̂) + r²。在该表示下，平坦区域中 b̂ 的项在 10⁻³ 量级，因此计算得到的 E[x] 在 10⁻⁶ 量级——在不加倍内存的前提下恢复了浮点精度。

极小点 x̂ 通过回代求解 Â x̂ = b̂ 得到；若 Â 接近奇异（法线近似共面），则使用 SVD 伪逆，截断小于 0.1 的奇异值，并将 x̂ 拉向 pᵢ 的质心。

**具体影响**：将神庙模型简化到误差 0.014 时，标准表示产生 78K 多边形，而 QR 表示产生 36K 多边形——完全来自数值稳定性的提升。

## 自适应八叉树上的对偶等值线构建

均匀网格算法在立方体同质的部分浪费空间。自适应变体将网格替换为带符号的八叉树（受 Adaptively Sampled Distance Fields 启发，Frisken 等人 2000）：

1. **构建**——自顶向下划分（用于隐式/多边形模型）或自底向上合并同质区域（用于已有的均匀网格）。
2. **简化**——为每个异质叶节点计算 QEF；通过对子树的 QEF 求和（通过 QR 合并并旋转规则）形成内部节点的 QEF；将 QEF 残差小于容差的内部节点折叠为叶节点。
3. **多边形化**——将局限于**最小边**的对偶等值线构建规则应用于简化后的八叉树。

### 最小边规则（无裂纹多边形化）

以往的八叉树等值线方法要么限制八叉树（相邻叶节点层级差不超过一级）并执行裂纹修复，要么枚举边并对易产生裂纹的配置进行特殊处理。对偶等值线构建的规则更简单：

> 对每条发生符号变化的**最小边**（即其所在叶立方体的边不能完整包含任何相邻叶立方体的边），生成一个多边形，连接包含该边的立方体的极小点顶点。

该规则总是产生闭合网格，因为对偶等值线中的每条边都由一对面相邻的叶立方体生成，而铺在它们公共面上的最小边总是出现*偶数*次符号变化（该面的边界是一条闭合曲线）。在过渡区域（一个粗立方体与四个细立方体面相邻），最小边被三个立方体共享并产生三角形，从而在无裂纹的情况下实现四边形到三角形再到四边形的平滑过渡。

### 递归枚举

作者没有枚举边并遍历八叉树来寻找邻居，而是使用了相互递归的遍历：`cellProc[q]` 派生对 `faceProc`（12 对面相邻的子节点）和 `edgeProc`（6 组边相邻的四元子节点）的调用；`faceProc` 派生 4 个 `faceProc` + 4 个 `edgeProc`；`edgeProc` 派生 2 个 `edgeProc`。当所有参与者都是叶节点时，递归终止于最小边。运行时间与八叉树大小成线性关系。

## 保持拓扑的简化

基于 QEF 的简化会改变等值线的拓扑（合并不同的连通分量、融合浮雕字符的不同部分）。为防止此类情况，本文给出了一个三步测试，判断内部八叉树节点（其八个孩子都是叶节点）是否可以安全地折叠：

1. **粗立方体流形检查**——粗立方体（2×2×2 符号网格）的对偶等值线必须是流形。
2. **细立方体流形检查**——每个细立方体（8 个叶节点中的每一个）的对偶等值线必须是流形。
3. **子面等价性**——在每条粗边、每个粗面以及立方体内部，细 3×3×3 网格的中间符号必须与对应粗角中的至少一个一致。

流形检查（Gerstner 与 Pajarola 2000）反复将同符号的立方体边折叠为单个顶点；等值线是流形当且仅当结果为一条单边。这可以预计算为一张 2⁸ 项的查找表。子面等价性检查是 3×3×3 网格上的一系列符号比较。

### 多材质扩展

对于带纹理的等值线（多个材质索引而非 ± 符号），等值线在双材质意义上天然非流形，但每种材质的*边界*仍可以是流形——作者称之为**拟流形（quasi-manifold）**。安全测试通过将流形检查替换为拟流形检查进行推广：折叠同索引的边；当且仅当所得边图是单纯形（点、线段、三角形或四面体）时，等值线是拟流形。这可以预计算为 4⁸ 项的查找表。（如果一个立方体有 ≥5 个不同索引，其边图无法折叠为单纯形。）基于符号比较的子面检查保持不变。

## 结果

在配备 GeForce 3 的消费级 PC 上，简化至误差容差 0.01 后的性能（所有网格为单位间距）：

| 模型         | 网格    | 四边形数 | 简化 + 多边形化 (ms) | 空间 (MB) |
|--------------|---------|----------|----------------------|-----------|
| part         | 64³     | 2,578    | 44                   | 1.3       |
| Chinese cube | 128³    | 1,646    | 636                  | 32        |
| temple       | 256³    | 39,201   | 3,586                | 156       |
| david        | 512³    | 143,533  | 2,948                | 91        |

实时的 CSG 操作（半径为 6 的球体）耗时约 30 毫秒。David 模型（512³，来自 Michelangelo Project 的扫描数据）展示了该方法对扫描数据的扩展能力。

## 意义

对偶等值线构建成为交互式隐式建模的基础算法——它将尖锐特征保持（此前在 EMC 中需要显式特征检测）与对偶方法的简洁性和更优长宽比结合起来。其八叉树形式在消费级硬件上实现了实时 CSG，并直接启发了后续在游戏可破坏几何以及 Adaptively Sampled Distance Fields 方面的工作。基于 QR 的 QEF 表示与拓扑安全测试是独立的贡献，适用于任何基于 QEF 的简化流水线。

## 另见

- [DeepSDF — 学习连续 SDF 进行形状表示](../deep-learning/deep-sdf.md)——现代神经对应物：学习得到的连续 SDF，其零等值面通过移动立方体 / 光线追踪提取。对偶等值线构建是从任意带符号场（包括 SDF）中提取表面的经典非神经替代方案。
- [NGLOD — 用于隐式 3D 形状实时渲染的神经几何细节层次](../deep-learning/nglod-neural-geometric-level-of-detail.md)——带八叉树 LOD 的神经 SDF 渲染；将八叉树稀疏性（如本文）与微小的 MLP 解码器相结合，用于实时球体追踪。
- [GPU 距离网格 Voronoi 图](gpu-distance-mesh-voronoi-diagrams.md)——另一篇经典图形学算法（SIGGRAPH 1999），将 Z 缓冲用作并行距离比较引擎；同期同代的 GPU 驱动几何处理。
