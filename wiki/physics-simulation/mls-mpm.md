# MLS-MPM — Moving Least Squares MPM with Displacement Discontinuity and Rigid Body Coupling

> Sources: Hu et al., 2018-08 (ACM TOG / SIGGRAPH 2018)
> Raw: [A Moving Least Squares Material Point Method with Displacement Discontinuity and Two-Way Rigid Body Coupling](../../raw/physics-simulation/2018-08-mls-mpm-displacement-discontinuity-rigid-coupling.md)

*English below; 中文版见文末 ([跳转](#中文版本)).*

## Overview

Hu et al. (MIT + Tsinghua + USTC + UCLA + UPenn, SIGGRAPH 2018) introduce the **Moving Least Squares Material Point Method (MLS-MPM)**, a reformulation of MPM that (1) derives APIC/PolyPIC transfers as a Galerkin-style MLS discretization of the momentum equation, (2) replaces the gradient-of-shape-function force computation with a closed-form affine-particle expression that gives an effortless ~2× speed-up with simpler code, and (3) introduces **Compatible Particle-In-Cell (CPIC)** with a Colored Distance Field (CDF) representation that enables three previously-impossible MPM effects: world-space material cutting, infinitely thin open boundaries, and natural two-way rigid-body coupling. MLS-MPM with CPIC is easy to retrofit into any APIC/PolyPIC-based MPM solver and underpins the open-source Taichi system.

## Why traditional MPM cannot cut or couple rigid bodies

MPM particle kernels are nonconforming to boundaries: a particle exchanges data with every grid node in its B-spline support across a thin wall, so the velocity field gets smoothed across the boundary. Three naive fixes all fail (paper's Fig. 2):

- **Collide against a thin level set** — fails because the wall is under-resolved at grid `Δx`.
- **Plastic softening** (standard for material failure) — produces excessive debris particles.
- **Particle deletion** — either fails or causes visible volume loss.

The root cause is a single shared velocity field. MPM (unlike mesh-based FEM with VNA/XFEM) has no way to express *discontinuous* velocities across an internal interface.

## MLS-MPM: a weak-form derivation

The paper shows MPM can be treated as a modified **element-free Galerkin (EFG)** method where the Cartesian grid is merely a helper structure that accelerates MLS interpolation. Given nodal samples `ui = u(xi)`, MLS approximates `u(z) ≈ P^T(z−x) c(x)` where `P` is a polynomial basis and `c(x)` is the weighted-least-squares fit

> c(x) = M⁻¹(x) b(x),  M(x) = Σ_i ξ_i(x) P(x_i−x) P^T(x_i−x)

yielding the EFG/RKPM shape function `Φ_i(z) = ξ_i(x) P^T(z−x) M⁻¹(x) P(x_i−x)`. With a complete degree-`m` basis, MLS is `m`-order consistent and reproduces every polynomial in `P`.

### The unifying observation

APIC [Jiang et al. 2015] and PolyPIC [Fu et al. 2017] are **exactly** MLS reconstruction of velocity on B-spline-weighted grid samples. The affine matrix `C_p` stored per particle *is* the MLS coefficient `c_v(x_p)` for a linear polynomial basis. This means the grid↔particle transfers in modern MPM are already MLS in disguise.

### MLS-MPM stress term (the key contribution)

In the weak form (Eq. 7), traditional MPM discretizes the stress integral using B-spline shape functions `N_i`, producing a nodal force that needs `∇N_i(x_p)`:

> f^MPM_i = −Σ_p V^n_p σ_p ∇N_i(x^n_p)

MLS-MPM instead picks the *test* function from the MLS space. With a **linear** polynomial basis and `ξ = N` (B-spline weighting), the test function derivative collapses to

> q_{α,β} = M⁻¹_p N_i(x_p) (x_{i,β} − x_{p,β})

so the force becomes

> f^MLS_i = −Σ_p V^n_p M⁻¹_p σ_p N_i(x_p) (x_i − x_p)  **(Eq. 16/18)**

No shape-function gradient is needed. The deformation-gradient update simplifies symmetrically: `F^{n+1}_p = (I + Δt C^{n+1}_p) F^n_p`, reusing the APIC affine matrix `C_p` — no `∇N_i` for `∂v/∂x` either.

### Algorithm (MLS-MPM per timestep)

1. **P2G** — APIC or PolyPIC transfer of mass and momentum.
2. **Grid momentum update** — symplectic Euler with Eq. 18 force, or backward Euler with Eq. 19 Hessian action (implicit MLS-MPM is naturally supported).
3. **G2P** — APIC/PolyPIC transfer back, producing `v^{n+1}_p` and `C^{n+1}_p`.
4. **F update** — `F^{n+1}_p = (I + Δt C^{n+1}_p) F^n_p` (reuses `C` from step 3).
5. **Plasticity projection** (if any).
6. **Advect** particles.

Only steps 2 and 4 differ from traditional MPM. Both are *simpler* than their MPM counterparts because they reuse APIC quantities and avoid kernel gradients.

## CPIC: Compatible Particle-In-Cell

CPIC adds displacement discontinuity and thin-boundary handling on top of MLS-MPM. The key idea: **a particle only exchanges data with grid nodes whose "color" is compatible with its own.**

### Colored Distance Field (CDF)

SDFs can't represent intersecting open boundaries (e.g. two thin plates cutting through each other). The paper extends SDFs to a **Colored Distance Field**: at each grid node store (a) an unsigned distance `d_i` to the nearest rigid surface, and (b) a *color* = `{affinity A^r_i, tag T^r_i}` for each rigid body `r`. Affinity is 1 if the node is within the kernel of any rigid particle on surface `r`; tag is `sign` of the signed distance to the closest rigid particle on `r`. CDF is stored compactly as 64 bits/node (32-bit float distance + 32-bit packed color).

The grid CDF is reconstructed at particles via MLS (Eq. 4): the particle inherits affinity from its kernel nodes, computes a distance-weighted sign for its tag, and recovers `d_p` and normal `n_p = ∇d_p / |∇d_p|`. Color **persists** across timesteps until the particle leaves the kernel — this prevents tag-flipping when a particle briefly penetrates due to advection error, and triggers a weak penalty force `f^P_p = −k_h d_p n_p` when `d_p < 0`.

### Compatibility condition

Node `i` and particle `p` are **compatible** iff for every surface `r` shared between them, `T^r_i = T^r_p`. Near a thin cut, a particle on side "+" stops transferring to nodes on side "−", producing a true velocity discontinuity. No ray-mesh intersection queries are needed (unlike EFG visibility or Pauly's transparency method).

### CPIC transfers

- **P2G:** particle transfers mass and momentum only to compatible nodes `i^+_p`. The momentum that *would* have gone to incompatible nodes `j ∈ i^−_p` is projected via the boundary operator `Proj(v, n, B, μ)` (sticky / slip / separate with Coulomb friction) and applied as an impulse to the closest rigid body at `x_j`.
- **G2P:** velocities on incompatible nodes are ghost-filled by constant extrapolation `v_j = v^n_p`, preventing singularity of the affine moment matrix `D_p`. The collided particle velocity is `ṽ_p = Proj_r(v^n_p, n_p, x_j) + Δt c n_p` with a non-zero `c` when a push-out is needed.

### Rigid-body coupling is now free

Because CPIC already routes "blocked" momentum as impulses to the closest rigid body, two-way rigid-MPM coupling falls out naturally. Rigid-rigid collisions and articulation are handled by an external solver first (§5.1), then CPIC transfers apply impulses to update `v_r, ω_r` over the MPM step, then rigid bodies are advected. The result handles thin intersecting shells (water wheels, sand wheels) and validates against real-world 3D-printed robot locomotion on sand (Fig. 16).

## Performance

The paper decomposes the speedup into two independent layers:

**Algorithmic (MLS-MPM itself).** Eliminating `∇N_i(x_p)` halves the FLOPs per particle. P2G fuses the affine-momentum scatter and force scatter into one matrix-vector product `N_i(x_p) Q_p (x_i − x_p)`, where `Q_p = Δt V^0_p M⁻¹_p (∂Ψ/∂F) F^T + m_p C_p` (Eq. 29) — one MatVec instead of two separate gather/scatter passes. This gives a clean 2× win in explicit integration regardless of low-level engineering.

**Engineering (SPGrid + blocked + 8-colored P2G).** SPGrid [Setaluri et al. 2014] for the background grid; eight-coloring enables lock-free multi-threaded P2G (particles of the same color can't write to the same node). Authors report their optimized traditional MPM already beats the reference [Tampubolon et al. 2017] by ~1.8×.

**Combined (8M-particle benchmark, i7-7700K):**

| Op (1 thread) | Reference | MLS-MPM (optimized) | Speedup |
|---|---|---|---|
| P2G | 4760 ms | 1283 ms | 3.71× |
| G2P | 8255 ms | 589 ms  | 14.01× |

FPU utilization (Intel VTune) confirms: 1.93× (P2G) and 7.38× (G2P) over reference. G2P benefits disproportionately because it is dominated by `∇N_i` evaluation in traditional MPM — exactly what MLS-MPM removes.

**Implicit integration** also benefits, but less, because only the explicit-time-step unification of affine momentum + force applies; the Krylov Hessian action (Eq. 19) still saves the kernel gradient but doesn't get the fusion.

CPIC overhead is small: the banana-cutting example runs at 140.5 s/frame with cutting vs. 131.9 s/frame without — only ~6% overhead, since CPIC is only active in the narrow band near rigid surfaces.

## Implementation

- Implemented in **Taichi** [Hu 2018] (the paper introduces it; the system has since become a widely used differentiable-physics DSL).
- MLS-MPM is a drop-in modification of the P2G/G2P/F-update in any APIC/PolyPIC MPM solver.
- CPIC adds the CDF splat (§5.2), particle-color reconstruction (§5.3), and the compatibility-filtered transfers (§5.4, §5.5).
- Material models used: fixed corotated hyperelasticity (elastic), St. Venant-Kirchhoff + von Mises (plastic), StVK + Drucker-Prager (granular), weakly compressible water [Tampubolon et al. 2017].

## Demonstrated results

- Cutting: progressive armadillo dissection, bunny split by two intersecting thin plates, banana, goat cheese with wavy knife (peeling behavior).
- Thin boundaries: sweeping and stirring sand, sand wheel, water wheel.
- Two-way rigid coupling: goo + rigid blocks of varying density, buoyant rigid blocks in water, sand + paddles, sand inflow + wheel.
- Robotics: simulated and real-world (3D-printed from [Li et al. 2013]) legged robot locomotion on granular media — simulation matches real footage.
- Energy dissipation on oscillating-cube and colliding-balls benchmarks is nearly identical between MLS-MPM and traditional MPM.

## Limitations and future directions

- CPIC resolves thin boundaries only at grid `Δx` scale; sub-grid features (sharp corners, narrow gaps) still need cut-cell techniques [Azevedo et al. 2016].
- Compatibility is a binary, grid-aligned decision; a smoother sub-grid transition is open.
- Sharp cutting surfaces are hard to reconstruct from particles — embedded meshes [Wojtan et al. 2009] could help.
- Fully implicit *strong* rigid-MPM coupling (not just one-way impulse) is not formulated here.
- MLS-MPM opens the door to higher-order MPM (free choice of polynomial space), reduced cell-crossing error with multilinear kernels, spatial adaptivity without hanging-node complications, and unstructured/non-manifold grids.

## See Also

- [Material Point Method for Snow Simulation](material-point-method-snow.md) — Stomakhin et al. 2013, the first MPM paper in graphics and the foundation MLS-MPM builds on. MLS-MPM is a drop-in replacement for the P2G/G2P/F-update in this solver and inherits the same constitutive model (fixed corotated + multiplicative plasticity) and semi-implicit integration scheme.
- [Neural Animation & Physics](../real-time-rendering/neural-animation-physics-ue5.md) — learning-based cloth/muscle/destruction physics; MLS-MPM is the offline high-fidelity counterpart to these real-time neural physics approaches.

---

# 中文版本

# MLS-MPM — 带位移不连续与刚体双向耦合的移动最小二乘物质点方法

> 来源：Hu 等人，2018-08（ACM TOG / SIGGRAPH 2018）
> 原始资料：[A Moving Least Squares Material Point Method with Displacement Discontinuity and Two-Way Rigid Body Coupling](../../raw/physics-simulation/2018-08-mls-mpm-displacement-discontinuity-rigid-coupling.md)

## 概述

Hu 等人（MIT + 清华 + 中科大 + UCLA + 宾大，SIGGRAPH 2018）提出了**移动最小二乘物质点方法（Moving Least Squares Material Point Method, MLS-MPM）**。这是对 MPM 的一次重新表述：（1）将 APIC/PolyPIC 传输推导为动量方程的 Galerkin 型 MLS 离散；（2）用闭式的仿射粒子表达式替代"求形状函数梯度"的力计算，几乎不费力地带来约 2× 加速，且代码更简单；（3）引入**兼容粒子网格法（Compatible Particle-In-Cell, CPIC）**与彩色距离场（Colored Distance Field, CDF）表示，使 MPM 首次能够模拟三种此前不可能的效应：世界空间材料切割、无限薄开放边界、以及自然的刚体双向耦合。MLS-MPM + CPIC 易于移植到任何基于 APIC/PolyPIC 的 MPM 求解器中，并支撑了开源的 Taichi 系统。

## 为什么传统 MPM 无法切割或耦合刚体

MPM 的粒子核与边界不协调：粒子会与薄壁另一侧 B-spline 核覆盖范围内的*所有*网格节点交换数据，导致速度场被跨边界平滑掉。三种朴素的修法都失败（论文 Fig. 2）：

- **与薄 level set 碰撞**——失败，因为在网格 `Δx` 分辨率下壁面欠离散。
- **塑性软化**（材料失效的常规做法）——产生过多碎屑粒子。
- **粒子删除**——要么无效，要么造成明显的体积损失。

根本原因是单一共享速度场。MPM（不像带 VNA/XFEM 的基于网格的 FEM）无法表达内部界面上的*不连续*速度。

## MLS-MPM：弱形式的推导

论文表明，MPM 可被视为一种修改过的**无网格 Galerkin（element-free Galerkin, EFG）**方法，其中笛卡尔网格只是加速 MLS 插值的辅助结构。给定节点采样 `ui = u(xi)`，MLS 用 `u(z) ≈ P^T(z−x) c(x)` 近似 `u`，其中 `P` 是多项式基，`c(x)` 是加权最小二乘拟合

> c(x) = M⁻¹(x) b(x),  M(x) = Σ_i ξ_i(x) P(x_i−x) P^T(x_i−x)

得到 EFG/RKPM 形状函数 `Φ_i(z) = ξ_i(x) P^T(z−x) M⁻¹(x) P(x_i−x)`。用完整 `m` 次基时，MLS 具有 `m` 阶一致性，能精确再现 `P` 中的所有多项式。

### 统一性观察

APIC [Jiang et al. 2015] 和 PolyPIC [Fu et al. 2017] **正是**在 B-spline 加权的网格采样上对速度做 MLS 重构。每个粒子存储的仿射矩阵 `C_p` *就是*线性多项式基下的 MLS 系数 `c_v(x_p)`。这意味着现代 MPM 的网格↔粒子传输本来就是 MLS——只是过去没有被这样表述。

### MLS-MPM 应力项（核心贡献）

在弱形式（Eq. 7）中，传统 MPM 用 B-spline 形状函数 `N_i` 离散应力积分，得到的节点力需要 `∇N_i(x_p)`：

> f^MPM_i = −Σ_p V^n_p σ_p ∇N_i(x^n_p)

MLS-MPM 改为从 MLS 空间中选取*测试*函数。用**线性**多项式基和 `ξ = N`（B-spline 加权）时，测试函数的导数坍缩为

> q_{α,β} = M⁻¹_p N_i(x_p) (x_{i,β} − x_{p,β})

故力变为

> f^MLS_i = −Σ_p V^n_p M⁻¹_p σ_p N_i(x_p) (x_i − x_p)  **(Eq. 16/18)**

不再需要形状函数的梯度。变形梯度的更新对称地简化为：`F^{n+1}_p = (I + Δt C^{n+1}_p) F^n_p`，复用 APIC 的仿射矩阵 `C_p`——`∂v/∂x` 也不需要 `∇N_i` 了。

### 算法（MLS-MPM 每个时间步）

1. **P2G**——用 APIC 或 PolyPIC 将质量和动量从粒子传到网格。
2. **网格动量更新**——辛 Euler（用 Eq. 18 的力）或后向 Euler（用 Eq. 19 的 Hessian 作用，隐式 MLS-MPM 自然支持）。
3. **G2P**——用 APIC/PolyPIC 将速度和仿射/多项式系数传回粒子，得到 `v^{n+1}_p` 与 `C^{n+1}_p`。
4. **F 更新**——`F^{n+1}_p = (I + Δt C^{n+1}_p) F^n_p`（复用步骤 3 的 `C`）。
5. **塑性投影**（若有）。
6. **粒子平流**——用新速度更新粒子位置。

只有步骤 2 与步骤 4 与传统 MPM 不同。两者都比 MPM 对应部分*更简单*，因为它们复用了 APIC 的量并避免了核函数梯度。

## CPIC：兼容粒子网格法

CPIC 在 MLS-MPM 之上添加位移不连续与薄边界处理。核心思想：**粒子只与其"颜色"相兼容的网格节点交换数据。**

### 彩色距离场（CDF）

SDF 无法表示相交的开放边界（例如两块相互穿插的薄板）。论文将 SDF 扩展为**彩色距离场**：在每个网格节点存储（a）到最近刚体表面的无符号距离 `d_i`，以及（b）每个刚体 `r` 的*颜色* = `{亲和度 A^r_i, 标签 T^r_i}`。若节点落在表面 `r` 上任何刚性粒子的核范围内，则亲和度为 1；标签取到 `r` 上最近刚性粒子的有符号距离的 `sign`。CDF 紧凑存储为每节点 64 位（32 位浮点距离 + 32 位打包颜色）。

网格 CDF 通过 MLS（Eq. 4）在粒子处重构：粒子从其核覆盖的节点继承亲和度，对标签做距离加权符号平均得到 `T^r_p`，并用 MLS 重构出粒子距离 `d_p` 与法线 `n_p = ∇d_p / |∇d_p|`。颜色在多个时间步间**持续**保留，直到粒子离开核范围——这防止了粒子因平流误差短暂穿透时标签翻转，并在 `d_p < 0` 时触发弱惩罚力 `f^P_p = −k_h d_p n_p`。

### 兼容性条件

节点 `i` 与粒子 `p` **兼容**当且仅当：对它们之间共有的每个表面 `r`，`T^r_i = T^r_p`。在薄切口附近，"+"侧的粒子不再向 "−" 侧的节点传输，从而产生真正的速度不连续。无需任何射线-网格相交查询（不同于 EFG 的可见性法或 Pauly 的透明法）。

### CPIC 传输

- **P2G**：粒子只向兼容节点 `i^+_p` 传输质量和动量。本应传到不兼容节点 `j ∈ i^−_p` 的动量通过边界算子 `Proj(v, n, B, μ)`（粘滞 / 滑移 / 分离，含库仑摩擦）投影，并作为冲量施加于 `x_j` 处最近的刚体。
- **G2P**：不兼容节点上的速度用常数外推 `v_j = v^n_p` 做 ghost 填充，避免仿射矩矩阵 `D_p` 奇异。碰撞后的粒子速度为 `ṽ_p = Proj_r(v^n_p, n_p, x_j) + Δt c n_p`，当需要把粒子推离边界时 `c` 非零。

### 刚体耦合现在"免费"

由于 CPIC 已经把"被阻挡"的动量作为冲量路由到最近刚体，刚体-MPM 的双向耦合自然落地。刚体-刚体碰撞与铰接先由外部求解器处理（§5.1），随后 CPIC 传输在 MPM 步内施加冲量更新 `v_r, ω_r`，最后刚体平流。该方法可处理薄相交壳（水轮、沙轮），并对照真实世界 3D 打印机器人在沙地上的行走（Fig. 16）得到验证。

## 性能

论文把加速分解为两个独立的层次：

**算法层面（MLS-MPM 本身）。** 消除 `∇N_i(x_p)` 使每个粒子的 FLOPs 减半。P2G 把仿射动量散布与力散布融合为一个矩阵-向量积 `N_i(x_p) Q_p (x_i − x_p)`，其中 `Q_p = Δt V^0_p M⁻¹_p (∂Ψ/∂F) F^T + m_p C_p`（Eq. 29）——一次 MatVec 替代两次独立的 gather/scatter。这给出了显式积分下干净的 2× 收益，与底层工程无关。

**工程层面（SPGrid + blocked + 8-colored P2G）。** 用 SPGrid [Setaluri et al. 2014] 存储背景网格；八色染色使无锁多线程 P2G 成为可能（同色粒子不会写同一节点）。作者报告他们优化后的传统 MPM 已经比参考实现 [Tampubolon et al. 2017] 快约 1.8×。

**合计（800 万粒子基准，i7-7700K）：**

| 操作（单线程） | 参考实现 | MLS-MPM（优化后） | 加速比 |
|---|---|---|---|
| P2G | 4760 ms | 1283 ms | 3.71× |
| G2P | 8255 ms | 589 ms  | 14.01× |

FPU 利用率（Intel VTune）证实：相对参考实现，P2G 1.93×、G2P 7.38×。G2P 受益格外显著，因为传统 MPM 中 G2P 的开销主要由 `∇N_i` 求值主导——这恰是 MLS-MPM 删除的部分。

**隐式积分**也受益，但幅度较小，因为只有显式时间步的"仿射动量 + 力"融合适用；Krylov 的 Hessian 作用（Eq. 19）仍能省下核函数梯度，但拿不到那次融合。

CPIC 开销很小：香蕉切割示例开启切割时 140.5 秒/帧，关闭时 131.9 秒/帧——仅约 6% 开销，因为 CPIC 只在刚体表面附近的窄带内激活。

## 实现

- 用 **Taichi** [Hu 2018] 实现（论文首次引入了它；该系统后来成为一个被广泛使用的可微物理 DSL）。
- MLS-MPM 是对任何 APIC/PolyPIC MPM 求解器中 P2G/G2P/F 更新的直接替换式修改。
- CPIC 增加了 CDF splat（§5.2）、粒子颜色重构（§5.3）和按兼容性过滤的传输（§5.4、§5.5）。
- 使用的材料模型：固定共旋转超弹性（弹性）、St. Venant-Kirchhoff + von Mises（塑性）、StVK + Drucker-Prager（颗粒）、弱可压水 [Tampubolon et al. 2017]。

## 演示结果

- 切割：渐进解剖 armadillo、两块相交薄板切开兔子、香蕉、用波浪刀切山羊奶酪（出现剥落行为）。
- 薄边界：扫沙、搅沙、沙轮、水轮。
- 双向刚体耦合：不同密度的刚体块掉入胶状物、刚体块在水中的浮力、沙与桨、沙流入与轮。
- 机器人：模拟与真实世界（按 [Li et al. 2013] 3D 打印）腿式机器人在颗粒介质上的行走——模拟与真实画面吻合。
- 在振荡立方体与碰撞球基准上的能量耗散曲线，MLS-MPM 与传统 MPM 几乎一致。

## 局限与未来方向

- CPIC 仅在网格 `Δx` 尺度上处理薄边界；亚网格特征（尖角、窄缝）仍需 cut-cell 技术 [Azevedo et al. 2016]。
- 兼容性是二值、网格对齐的判定；更平滑的亚网格过渡仍是开放问题。
- 从粒子重构尖锐切割面困难——嵌入网格 [Wojtan et al. 2009] 可能有所帮助。
- 完全隐式的*强*刚体-MPM 耦合（不止单向冲量）本文未给出，留作未来工作。
- MLS-MPM 为高阶 MPM（自由选择多项式空间）、降低多线性核的 cell-crossing 误差、无需悬挂节点复杂度的空间自适应、以及非结构化/非流形网格上的应用打开了大门。
