# Large Steps in Inverse Rendering of Geometry

> Sources: Nicolet, Jacobson, Jakob (EPFL / University of Toronto), 2021-12 (ACM TOG 40, 6, Article 248)
> Raw: [../../raw/real-time-rendering/2021-12-large-steps-inverse-rendering-geometry.md](../../raw/real-time-rendering/2021-12-large-steps-inverse-rendering-geometry.md)
> Updated: 2026-07-22

## Overview

"Large Steps" (Nicolet et al., SIGGRAPH Asia 2021) attacks the *optimization* half of mesh-based inverse rendering, not the rendering half. Given a differentiable renderer (they use [nvdiffrast](nvdiffrast-modular-differentiable-rendering.md)), fitting a mesh to reference images by gradient descent is fragile: **silhouette gradients** are sparse and huge, so a single large step turns the mesh inside-out, self-intersects, or wastes the vertex budget on distortion — and because geometric distortion is invisible in renderings (and inverted, unobserved geometry produces *no* gradient at all), these failures are irrecoverable. The standard fix, adding a Laplacian smoothness penalty, trades one problem for others: the solution must now compromise between matching the image and being smooth, it needs a hand-tuned weight λ, and first-order descent on a Laplacian energy is Jacobi-like — information crawls one 1-ring per step, so convergence is glacial.

Their fix is a one-line change to the update rule: **precondition the rendering gradient by (I + λL)⁻¹** (a convex mix of identity and mesh Laplacian). This single sparse solve per iteration diffuses the concentrated silhouette gradients across the *whole* mesh in one step (like an implicit heat-diffusion timestep, echoing Baraff & Witkin's "Large Steps in Cloth Simulation"), biasing steps toward smooth motions **without adding any term to the objective**. So the final mesh need not be smooth — only the *path* taken there is. The result: larger, safer steps; far less sensitivity to λ; better reconstructions at equal wall-clock time; and negligible extra cost (the solve is dwarfed by the render + adjoint passes). The method is domain-agnostic — anything with a Laplacian and sparse/noisy gradients (textures, volumes, SDFs) benefits.

## The problem: two kinds of gradient

Differentiating a renderer R w.r.t. vertex positions x yields two very different signals:

- **Shading gradients** — from surface-normal changes. Small, smooth, roughly uniform across vertices. Well-behaved.
- **Silhouette gradients** — from occlusion boundaries moving across pixels. **Sparse** (only ~O(√n) silhouette vertices per view) and **huge** in magnitude.

Naïve descent chases the silhouette gradients first. In their 1D toy model (segments on [−1,+1] fitting a target on [−½,+½]), the first step over-shoots the outermost vertices *past* the interior, the next step grabs the next pair, and the mesh tangles into inverted elements before shading gradients ever get a say. Shrinking η only delays the tangling. This is the core pathology: **a non-convex objective where the dominant gradients are sparse and unregulated.**

## Why plain Laplacian regularization disappoints

Adding `(λ/2)·tr(xᵀLx)` to the loss (Eq. 10) gives the update `x ← x − η(∂Φ/∂x + λLx)` (Eq. 11). Two failure modes:

- **Large λ** → the update is a forward-Euler step of mean-curvature flow, unstable even at mild step sizes.
- **Small λ** → `Lx` is a purely *local* action (Laplacian = adjacency connectivity), so a per-vertex "blip" only reaches immediate neighbors. Diffusing information across the mesh needs O(√n) iterations — the same slow, local Jacobi/Gauss-Seidel behavior.

Empirically (Fig. 6), regularized descent first breaks mesh uniformity resolving the silhouette, then the smoothness term tries to "catch up" but can't repair uniformity without disturbing the silhouette again; the run stalls in a **λ-dependent stalemate**, and over-strong λ collapses the shape to a point. There is no single global λ when the target has both smooth and detailed regions.

## Why not just use Newton's method

In geometry processing, Laplacian energies are usually minimized with **second-order** methods, where a single Newton step (Eq. 12) diffuses globally and lands near the optimum immediately — the toy 1D example is solved in one iteration. But the true Hessian of the rendering term (Eq. 13) is a disaster: expensive, delicate, often unavailable in AD frameworks, and *dense* if R has global illumination/transparency/differentiable lighting — O(n²) storage, O(n³) solve per iteration. Intractable.

**Key insight:** the useful role of `(∂²Φ/∂x² + λL)⁻¹` is simply to *diffuse* the sparse gradient over the domain. You can get that diffusion cheaply — without the real Hessian.

## The method: preconditioned / reparameterized descent

Replace the Hessian with the identity, keeping only the Laplacian's diffusion structure:

    x ← x − η (I + λL)⁻ᵖ ∂Φ/∂x        (Eq. 14)

`I + λL` is sparse and SPD, so the solve is cheap. Two equivalent readings:

1. **Sobolev / inverse-Laplacian preconditioning** — a quasi-Newton step (Eq. 15) using I instead of the real Hessian, *and* crucially dropping the `+λLx` regularization term from the gradient. Keeping that term would just accelerate convergence to a *regularized* (compromised) solution; dropping it means the objective is left untouched — you get the stabilizing diffusion **without** biasing the final answer.

2. **Diffusion reparameterization** — introduce latent coordinates u with `x = (I + λL)⁻¹ u` (Eq. 17), a single implicit-Euler heat-diffusion step where λ is the diffusion "time." Optimizing u by plain gradient descent (chain rule through ∂x/∂u = (I+λL)⁻¹) yields the p = 2 version of Eq. 14 (Eq. 20). These u resemble the differential coordinates of Lipman/Sorkine; the limit λ→∞ corresponds to x = L⁻¹u.

The two views coincide but the reparameterized one enables cleaner momentum handling. Practically, they use the **combinatorial Laplacian** (weights = 1) over the cotangent Laplacian: it depends only on topology, so the expensive Cholesky factorization can be **reused across iterations** (only remeshing forces a refactor), and it promotes regular tessellations. They observed no singularities or quality difference vs. cotangent.

**Contrast with regularization:** the objective is never modified, so the method is far less sensitive to λ and the step size η can be much larger without tangling. Instead of trading image-fit against smoothness, it starts maximally smooth (an icosphere) and *gradually introduces detail only where the images demand it*.

## UniformAdam: momentum without breaking smoothness

Momentum is applied to the latent u (which linearly drives positions via Eq. 17). Standard Adam's **component-wise** second-moment preconditioning takes aggressive per-coordinate steps that disturb the smoothness the method is trying to preserve. Their fix, **UniformAdam** (Eq. 23), replaces the per-component denominator with a single **∞-norm of the second moment** `√‖m₂‖_∞` — a uniform, smoothness-preserving adaptation (distinct from AdaMax, which takes the ∞-norm over *time*). In the six-optimizer comparison (Fig. 4), vanilla GD is blurry, momentum helps, component-wise Adam disturbs smoothness, and UniformAdam on the u-parameterization gives the best, most uniform results.

## Remeshing, numerics, cost

- **Remeshing** (Botsch–Kobbelt isotropic, target edge = ½ current average) composes naturally, since both it and the combinatorial Laplacian favor regular tessellations. Applied periodically at hand-picked steps (step size ×0.8 each time), it lets the reconstruction start coarse and refine — e.g. recovering the Stanford dragon from an icosahedron, or the Cranium from a ~10K icosphere then remeshed ~3.5× denser (Figs. 3, 5).
- **Numerics:** the sparse SPD system is solved either by conjugate gradient (trivial to implement, no precompute, but per-iteration slower) or a **sparse Cholesky** direct solve (CHOLMOD, simplicial + NESDIS ordering), which was orders of magnitude faster. Factorization cost ≈ a few optimization steps and is amortized. Forward/back-substitution runs on-GPU via cuSPARSE `csrsm2_solve`; **single-precision is performance-critical** (double is ~16× slower on the GPUs used).
- **Cost:** the preconditioning solve is negligible next to the primal + adjoint render passes (Fig. 11).

## Generality and limits

Because it only needs a Laplacian and struggling (sparse or noisy) gradients, the method also accelerates **Monte-Carlo texture reconstruction**: fitting a 1024² texture rendered by Mitsuba 2 at ~1/13 resolution, where each render observes only a random subset of texels and injects heavy variance. The preconditioner attenuates fine-scale noise *before it reaches the texture*, converging faster and cleaner than naïve/regularized Adam. The authors note applicability to displacement/normal maps, participating-media volumes, temporal data, and SDFs.

Limits (from the conclusion): distortion and self-intersections can still occur; the method **cannot change topology** (no punching holes, no melding overlapping geometry — the arch in Fig. 5 is extruded, not merged); λ = ∞ over-damps high frequencies and loses detail. It's a large step toward, not a solution to, unconditionally robust geometry optimization.

## See Also

- [nvdiffrast — Modular Primitives for High-Performance Differentiable Rendering](nvdiffrast-modular-differentiable-rendering.md) — the differentiable rasterizer this paper is built on. nvdiffrast supplies *correct, fast* gradients (the rendering half); Large Steps fixes what happens *after* — how to safely descend on those gradients (the optimization half). Note both use a mesh Laplacian, but oppositely: nvdiffrast's facial-capture app adds a Laplacian *regularizer* to the objective, exactly the compromise Large Steps argues against.
- [DeepSDF — Learning Continuous SDFs for Shape Representation](../deep-learning/deep-sdf.md) — the implicit-representation alternative to explicit-mesh inverse rendering; Large Steps explicitly lists SDFs among the domains its preconditioner could accelerate.
- [Dual Contouring of Hermite Data](dual-contouring-hermite-data.md) — extracts an explicit mesh from a signed field; Large Steps instead deforms an existing explicit mesh through image loss, sharing the concern of preserving mesh quality/tessellation.
- [SURFS UP — Learning Fluid Simulation for Novel Surfaces](../physics-simulation/surfsup-fluid-simulation-novel-surfaces.md) — another differentiable inverse *shape* optimization, backpropagating through an SDF-conditioned GNN simulator rather than a renderer.

---

# 中文版本

# 几何逆向渲染中的大步长（Large Steps in Inverse Rendering of Geometry）

> 来源：Nicolet、Jacobson、Jakob（EPFL / 多伦多大学），2021-12（ACM TOG 40, 6, Article 248）
> 原始资料：[../../raw/real-time-rendering/2021-12-large-steps-inverse-rendering-geometry.md](../../raw/real-time-rendering/2021-12-large-steps-inverse-rendering-geometry.md)

## 概述

《Large Steps》（Nicolet 等，SIGGRAPH Asia 2021）针对的是基于网格的逆向渲染中**优化**这一环节，而非渲染本身。给定一个可微渲染器（论文使用 [nvdiffrast](nvdiffrast-modular-differentiable-rendering.md)），用梯度下降把网格拟合到参考图像是很脆弱的：**轮廓梯度**既稀疏又巨大，单次大步长就会把网格翻面、产生自相交，或把顶点预算浪费在扭曲上——而由于几何扭曲在渲染图中不可见（且翻转、未被观测到的几何**根本不产生梯度**），这些失败是不可恢复的。常规修补手段——加一个拉普拉斯平滑惩罚项——只是拆东墙补西墙：解现在必须在「匹配图像」与「保持平滑」之间折中，需要手工调权重 λ，而且对拉普拉斯能量做一阶下降类似于 Jacobi 迭代——信息每步只能爬过一个 1-环邻域，收敛极慢。

他们的解法是对更新规则做一处改动：**用 (I + λL)⁻¹ 对渲染梯度做预条件**（单位阵与网格拉普拉斯的凸组合）。每次迭代这一次稀疏求解，就把集中的轮廓梯度一步扩散到*整个*网格上（如同一次隐式热扩散时间步，呼应 Baraff & Witkin 的《Large Steps in Cloth Simulation》），从而把步长偏向平滑运动，**却不给目标函数添加任何项**。因此最终网格无需平滑——只有到达它的*路径*才是平滑的。结果是：步长更大更安全；对 λ 的敏感度大幅降低；在同等墙钟时间下重建质量更好；且额外开销可忽略（求解相比渲染 + 伴随过程微不足道）。该方法与领域无关——任何有拉普拉斯算子、且梯度稀疏/含噪的问题（纹理、体积、SDF）都能受益。

## 问题：两类梯度

对渲染器 R 关于顶点位置 x 求微分会得到两种截然不同的信号：

- **着色梯度** —— 来自表面法线变化。小、平滑、在顶点上分布大致均匀。表现良好。
- **轮廓梯度** —— 来自遮挡边界在像素上移动。**稀疏**（每个视角只有约 O(√n) 个轮廓顶点）且幅度**巨大**。

朴素下降会先去追轮廓梯度。在其 1D 玩具模型中（[−1,+1] 上的线段拟合 [−½,+½] 的目标），第一步把最外侧顶点*越过*内部过冲，下一步抓住下一对顶点，网格还没等着色梯度发挥作用就已缠结成翻转的单元。缩小 η 只能延后缠结。这就是核心病理：**主导梯度稀疏且不受约束的非凸目标。**

## 为什么单纯的拉普拉斯正则化令人失望

在损失中加入 `(λ/2)·tr(xᵀLx)`（式 10）得到更新 `x ← x − η(∂Φ/∂x + λLx)`（式 11）。两种失败模式：

- **λ 大** → 更新变成平均曲率流的前向欧拉步，即便步长温和也不稳定。
- **λ 小** → `Lx` 是纯**局部**作用（拉普拉斯 = 邻接连通性），单个顶点的「脉冲」只能传到直接邻居。要把信息扩散到全网格需要 O(√n) 次迭代——即那种缓慢、局部的 Jacobi/Gauss-Seidel 行为。

实验上（图 6），正则化下降会先在解析轮廓时破坏网格均匀性，随后平滑项试图「追赶」，却无法在不重新扰动轮廓的情况下修复均匀性；运行陷入**依赖 λ 的僵局**，过强的 λ 会把形状坍缩成一点。当目标既有平滑区又有细节区时，不存在单一的全局 λ。

## 为什么不直接用牛顿法

在几何处理中，拉普拉斯能量通常用**二阶**方法最小化，单次牛顿步（式 12）能全局扩散并近乎一步到达最优——玩具 1D 例子一次迭代即解决。但渲染项真正的 Hessian（式 13）是灾难：昂贵、精细难算、在 AD 框架中常常无法获得，且当 R 含全局光照/透明/可微光照时是*稠密*的——每次迭代 O(n²) 存储、O(n³) 求解。不可行。

**关键洞察：** `(∂²Φ/∂x² + λL)⁻¹` 真正有用的作用只是把稀疏梯度*扩散*到整个域上。这种扩散可以廉价地获得——无需真正的 Hessian。

## 方法：预条件 / 重参数化下降

用单位阵替换 Hessian，只保留拉普拉斯的扩散结构：

    x ← x − η (I + λL)⁻ᵖ ∂Φ/∂x        （式 14）

`I + λL` 稀疏且 SPD，求解廉价。两种等价解读：

1. **Sobolev / 逆拉普拉斯预条件** —— 用 I 代替真实 Hessian 的拟牛顿步（式 15），并关键性地从梯度中丢掉 `+λLx` 正则项。保留该项只会加速收敛到一个*被正则化过*（被折中过）的解；丢掉它意味着目标函数原封不动——你获得稳定化的扩散，**却不**偏移最终答案。

2. **扩散重参数化** —— 引入隐变量 u，令 `x = (I + λL)⁻¹ u`（式 17），即一次隐式欧拉热扩散步，其中 λ 是扩散「时间」。对 u 做普通梯度下降（经 ∂x/∂u = (I+λL)⁻¹ 的链式法则）得到式 14 的 p = 2 版本（式 20）。这些 u 类似 Lipman/Sorkine 的微分坐标；λ→∞ 的极限对应 x = L⁻¹u。

两种视角一致，但重参数化视角能更干净地处理动量。实践中他们用**组合拉普拉斯**（权重全为 1）而非余切拉普拉斯：它只依赖拓扑，因此昂贵的 Cholesky 分解可以**跨迭代复用**（只有重网格化才强制重新分解），且促进规则的三角剖分。他们未观察到与余切拉普拉斯相比出现奇异性或质量差异。

**与正则化的对比：** 目标函数从不被修改，因此该方法对 λ 敏感度低得多，步长 η 可以大得多而不缠结。它不是在图像拟合与平滑之间权衡，而是从最大平滑（一个 icosphere）出发，*仅在图像要求处逐步引入细节*。

## UniformAdam：在不破坏平滑的前提下引入动量

动量施加于隐变量 u（它经式 17 线性驱动位置）。标准 Adam 的**逐分量**二阶矩预条件会做出激进的逐坐标步，破坏该方法极力保持的平滑性。他们的修正 **UniformAdam**（式 23）把逐分量分母替换为二阶矩的单一 **∞-范数** `√‖m₂‖_∞`——一种均匀、保平滑的自适应（区别于对*时间*取 ∞-范数的 AdaMax）。在六种优化器对比中（图 4），朴素 GD 模糊，动量有改善，逐分量 Adam 破坏平滑，而在 u 参数化上的 UniformAdam 给出最佳、最均匀的结果。

## 重网格化、数值与开销

- **重网格化**（Botsch–Kobbelt 各向同性，目标边长 = 当前平均边长的 ½）能自然组合，因为它与组合拉普拉斯都偏好规则三角剖分。在手选的步上周期性施加（每次步长 ×0.8），使重建能从粗开始再细化——例如从一个二十面体恢复斯坦福龙，或从 ~10K 的 icosphere 恢复 Cranium 再加密 ~3.5×（图 3、5）。
- **数值：** 稀疏 SPD 系统用共轭梯度（实现极简、无需预计算，但每次迭代更慢）或**稀疏 Cholesky** 直接求解（CHOLMOD，simplicial + NESDIS 排序）求解，后者快数个数量级。分解开销 ≈ 若干个优化步且可摊销。前/后向替换经 cuSPARSE `csrsm2_solve` 在 GPU 上运行；**单精度对性能至关重要**（在所用 GPU 上双精度约慢 16×）。
- **开销：** 预条件求解相比原始 + 伴随渲染过程可忽略（图 11）。

## 通用性与局限

由于只需一个拉普拉斯算子和「难缠的」（稀疏或含噪）梯度，该方法也能加速**蒙特卡洛纹理重建**：用 Mitsuba 2 以约 1/13 分辨率渲染来拟合一张 1024² 纹理，每次渲染只观测到随机的一部分纹素并注入大量方差。预条件器在噪声*到达纹理之前*就将其细尺度部分衰减，收敛比朴素/正则化 Adam 更快更干净。作者指出该方法可推广到位移/法线贴图、参与介质体积、时序数据以及 SDF。

局限（见结论）：仍可能出现扭曲与自相交；该方法**无法改变拓扑**（不能打孔、不能合并重叠几何——图 5 中的拱是挤出而非合并出来的）；λ = ∞ 会过度衰减高频而丢失细节。它是迈向无条件鲁棒几何优化的一大步，而非终极解法。

## 参见

- [nvdiffrast：面向高性能可微渲染的模块化基元](nvdiffrast-modular-differentiable-rendering.md) —— 本文所构建于其上的可微光栅化器。nvdiffrast 提供*正确、快速*的梯度（渲染的一半）；Large Steps 修复的是*之后*的问题——如何在这些梯度上安全下降（优化的一半）。注意两者都使用网格拉普拉斯，但方向相反：nvdiffrast 的面部捕捉应用把拉普拉斯作为*正则项*加到目标里，而这正是 Large Steps 所反对的折中。
- [DeepSDF — 学习用于形状表示的连续 SDF](../deep-learning/deep-sdf.md) —— 显式网格逆向渲染的隐式表示替代方案；Large Steps 明确把 SDF 列为其预条件器可加速的领域之一。
- [Dual Contouring of Hermite Data](dual-contouring-hermite-data.md) —— 从有符号场中提取显式网格；Large Steps 则通过图像损失来形变一个已有的显式网格，两者都关注保持网格质量/三角剖分。
- [SURFS UP — 面向新表面的流体模拟学习](../physics-simulation/surfsup-fluid-simulation-novel-surfaces.md) —— 另一种可微逆向*形状*优化，通过以 SDF 为条件的 GNN 模拟器反向传播，而非通过渲染器。
