# Material Point Method for Snow Simulation

> Sources: Stomakhin et al., 2013-07 (ACM TOG / SIGGRAPH 2013)
> Raw: [A Material Point Method for Snow Simulation](../../raw/physics-simulation/2013-07-material-point-method-snow-simulation.md)
> Updated: 2026-07-04 (added Chinese version)

*English below; 中文版见文末 ([跳转](#中文版本)).*

## Overview

Stomakhin et al. (UCLA + Walt Disney Animation Studios, SIGGRAPH 2013) introduced the **Material Point Method (MPM)** to computer graphics and paired it with a user-controllable elasto-plastic snow constitutive model. The work was the first MPM paper in graphics and powered the snow effects in Disney's *Frozen*. The core insight is that snow is hard to simulate because it continuously transitions between solid-like and fluid-like behavior in the same scene, so the solver must simultaneously handle a continuum of material properties rather than discretely coupling a solid and a fluid. MPM's hybrid Eulerian/Lagrangian structure handles this elegantly: particles carry mass and deformation state (Lagrangian, non-diffusive), while a Cartesian background grid acts as a scratch pad that automatically resolves self-collision, fracture, and topology change.

## The Material Point Method (MPM)

MPM [Sulsky et al. 1995] is a hybrid Eulerian–Lagrangian continuum method. Particles (Lagrangian) store mass, momentum, and the deformation gradient `F`. A regular Cartesian grid (Eulerian) is used only as a temporary scratch pad each step — it is reset, not deformed persistently. Interpolation between particles and grid nodes uses cubic B-spline weighting functions `w_ip = N^h_i(x_p)`.

### Algorithm (per timestep)

1. **Rasterize** particle mass and momentum to grid nodes. Velocity uses normalized weights (so momentum is conserved) — `v^n_i = Σ_p v^n_p m_p w^n_ip / m^n_i`.
2. **Compute particle volumes** (first timestep only): density `ρ^0_p = Σ_i m^0_i w^0_ip / h³`, then `V^0_p = m_p / ρ^0_p`.
3. **Compute grid forces** from the constitutive model (eq. 6).
4. **Compute tentative velocities** `v⋆_i` (eq. 10).
5. **Grid-based body collisions** on `v⋆_i`.
6. **Solve the semi-implicit linear system** (eq. 9) for `v^{n+1}_i`. For explicit integration, skip and use `v⋆_i`.
7. **Update the deformation gradient**: `F^{n+1}_p = (I + Δt ∇v^{n+1}_p) F^n_p`. The elastic/plastic split is then adjusted (see below).
8. **Update particle velocities** as a PIC/FLIP blend: `v^{n+1}_p = (1−α) v^{PIC}_p + α v^{FLIP}_p`, with α = 0.95 typical.
9. **Particle-based body collisions**.
10. **Update positions**: `x^{n+1}_p = x^n_p + Δt v^{n+1}_p`.

### Why MPM beats pure Eulerian / pure Lagrangian

Pure Eulerian solvers diffuse mass; pure Lagrangian meshes tangle on fracture and self-collision. MPM keeps the Lagrangian particle state non-diffusive (mass, `F`) while using the background grid to make self-collision and topological change automatic — there is no persistent mesh connectivity to maintain. MPM is essentially a generalization of PIC/FLIP (designed for fluids) to computational solids; the same grid-as-scratch-pad principle applies, but MPM allows general compressible constitutive models instead of an incompressibility constraint.

## Snow constitutive model

Snow is compressible (unlike sand) and shifts phase with temperature, humidity, density, and age. The authors borrow from the engineering literature (Meschke et al. 1996; Drucker–Prager plasticity) but simplify for visual control.

### Multiplicative decomposition

The deformation gradient is split: `F = F_E F_P` (elastic × plastic). The elasto-plastic energy density is:

> Ψ(F_E, F_P) = μ(F_P)·‖F_E − R_E‖²_F + λ(F_P)/2 · (J_E − 1)²

The elastic part is the **fixed corotated** energy density [Stomakhin et al. 2012], and the Lamé parameters are functions of the *plastic* deformation:

> μ(F_P) = μ_0 · e^{ξ(1 − J_P)},  λ(F_P) = λ_0 · e^{ξ(1 − J_P)}

where `J_P = det F_P` and ξ is the plastic hardening coefficient. This coupling is the key to snow behavior: **compression makes the material stiffer** (packing), **stretch makes it weaker** (fracture).

### Principal-stretch yield (not principal-stress)

Instead of a stress-based yield surface, the authors clamp the **singular values** of `F_E` to `[1 − θ_c, 1 + θ_s]`, where θ_c is critical compression and θ_s is critical stretch. This trades physical accuracy for intuitive user control — larger thresholds = chunky snow, smaller = powdery.

### Deformation gradient update (Section 7)

1. Tentatively assign all of the step's deformation to elastic: `F̂^{E,n+1}_p = (I + Δt ∇v^{n+1}_p) F^{E,n}_p`.
2. SVD: `F̂^{E,n+1}_p = U_p Σ̂_p V^T_p`.
3. Clamp singular values: `Σ_p = clamp(Σ̂_p, [1 − θ_c, 1 + θ_s])`.
4. Recompose: `F^{E,n+1}_p = U_p Σ_p V^T_p`, and push the residual into plastic: `F^{P,n+1}_p = V_p Σ^{-1}_p U^T_p F^{n+1}_p`.

### Parameter intuition

| Parameter | Effect |
|-----------|--------|
| θ_c, θ_s | When the material starts breaking. Larger = chunky; smaller = powdery. |
| ξ (hardening) | How fast it breaks once plastic. Larger = brittle; smaller = ductile. |
| Dry/powdery | Smaller θ_c, θ_s. |
| Wet/chunky | Larger θ_c, θ_s. |
| Icy | Higher ξ and Young's modulus. |
| Muddy | Lower ξ and Young's modulus. |

Default parameters: θ_c = 2.5e-2, θ_s = 7.5e-3, ξ = 10, ρ_0 = 400 kg/m³, E_0 = 1.4e5 Pa, ν = 0.2.

## Semi-implicit integration

Forces are derived as the gradient of the elastic potential `Φ(x̂)` with respect to grid-node positions `x̂_i = x_i + Δt v_i` (the grid is never actually deformed — only the *velocity* is implicit). Linearizing around `x̂(0)` gives a mass-symmetric system:

> Σ_j ( I δ_ij + β Δt² m^{-1}_i · ∂²Φ^n/∂x̂_i∂x̂_j ) v^{n+1}_j = v⋆_i

`β` selects explicit (0), trapezoidal (1/2), or backward Euler (1). Solved with conjugate residual; only 10–30 iterations needed with no preconditioning, independent of grid resolution or particle count.

**Time-step gain**: explicit required Δt ≈ 10⁻⁵; semi-implicit allowed Δt ≈ 0.5 × 10⁻³ (≈50× larger). This directly answers Zhu & Bridson's prior criticism that "MPM is too slow."

## Collisions

Collisions are processed twice per step (grid velocities after the force update, and particle velocities before the position update). Collision bodies are level sets, so detection is `φ ≤ 0`. Standard Coulomb friction in the body's reference frame; a special **sticky collision** mode sets `v'_rel = 0` unconditionally to let snow cling to vertical or overhanging surfaces (Coulomb friction alone cannot do this because gravity makes the normal relative velocity zero or positive). Both rigid and deforming (interpolated keyframed) level sets are supported.

## Rendering

The particle density field is rasterized to the simulation grid and rendered with a **volumetric path tracer** using a Henyey–Greenstein phase function (g = 0.5, forward-scattering, σ_t = 724 m⁻¹, σ_s/σ_t = [0.9, 0.95, 1.0]) approximating Mie scattering in ice crystals. The variable particle density gives visual variation between loose and packed snow that a surface or pure point method cannot.

## Results

- 4–10 particles per grid cell produced plausible results.
- No particle reseeding was needed.
- Grid operations were optimized to iterate only over nodes overlapping particle interpolation radii — compute stays proportional to particle count.
- Spatially varying per-particle constitutive parameters were used for art-directed effects (e.g., stiffer top layer on the walking-character shot to mimic overnight crust; harder/noisy outer shells on snowballs for chunky fracture).
- Demonstrated scenes: snowball smash/double-smash/drop, rolling snowball gathering snow onto a snowman, snowplow spray, character walking through snow, character digging with an ice ax, castle destruction, SIGGRAPH logo fracture.

## Limitations and extensions

- Hand-tuned parameters; calibration to measured snow models is open.
- No air interaction (important for powder snow and avalanches).
- Render-time aliasing; future work could use anisotropic kernels [Yu and Turk 2010].
- Adaptive sparse grids would save memory on uninfluenced nodes (no compute savings, since those nodes are already skipped).
- The same framework extends to sand and general fracture.

## See Also

- [MLS-MPM — Moving Least Squares MPM with Displacement Discontinuity and Rigid Body Coupling](mls-mpm.md) — Hu et al. 2018 reformulates MPM as a Galerkin MLS discretization (deriving APIC/PolyPIC), eliminates ∇N evaluations for a 2× speed-up, and adds CPIC for material cutting and two-way rigid coupling. A drop-in upgrade for the P2G/G2P/F-update in this solver; inherits the same fixed-corotated + multiplicative-plasticity constitutive model and semi-implicit scheme.
- [tempoGAN — Physics-Based GANs for Fluid Super-Resolution](../deep-learning/tempogan-fluid-super-resolution.md) — neural super-resolution of fluid simulation fields; a different angle on physics-based graphics.
- [Multi-Pass GAN — Divide-and-Conquer for Large-Factor Volumetric Super-Resolution](../deep-learning/multipass-gan-fluid-super-resolution.md) — successor to tempoGAN for high-factor up-sampling of physics fields.
- [Neural Animation & Physics](../real-time-rendering/neural-animation-physics-ue5.md) — learning-based cloth/muscle/destruction physics, the real-time rendering counterpart to offline MPM-style simulation.

---

# 中文版本

## 概述

Stomakhin 等人（UCLA + 华特迪士尼动画工作室，SIGGRAPH 2013）将**物质点法（Material Point Method, MPM）**引入计算机图形学，并配以一个用户可调控的弹塑性雪体本构模型。这是图形学领域的第一篇 MPM 论文，驱动了迪士尼《冰雪奇缘》（*Frozen*）中的雪效果。其核心洞见在于：雪之所以难以仿真，是因为在同一场景中它会在类固态与类液态行为之间持续转换，因此求解器必须同时处理一段连续的材料属性区间，而不是把固体和流体离散地耦合起来。MPM 的混合 Euler/Lagrange 结构恰好优雅地应对这一点：粒子携带质量与变形状态（Lagrangian，无数值扩散），而一张笛卡尔背景网格充当"草稿本"，自动处理自碰撞、断裂与拓扑变化。

## 物质点法（MPM）

MPM [Sulsky et al. 1995] 是一种混合 Eulerian–Lagrangian 连续介质方法。粒子（Lagrangian）存储质量、动量与变形梯度 `F`。一张规则的笛卡尔网格（Eulerian）每步仅作为临时草稿本——它会被重置，不会持久变形。粒子与网格节点之间的插值使用三次 B 样条权重函数 `w_ip = N^h_i(x_p)`。

### 算法流程（每个时间步）

1. **栅格化**粒子质量与动量到网格节点。速度使用归一化权重（以保证动量守恒）——`v^n_i = Σ_p v^n_p m_p w^n_ip / m^n_i`。
2. **计算粒子体积**（仅首个时间步）：密度 `ρ^0_p = Σ_i m^0_i w^0_ip / h³`，再得 `V^0_p = m_p / ρ^0_p`。
3. 由本构模型**计算网格力**（式 6）。
4. 计算**试探速度** `v⋆_i`（式 10）。
5. 在 `v⋆_i` 上施加**网格上的物体碰撞**。
6. **求解半隐式线性系统**（式 9）得到 `v^{n+1}_i`。显式积分则跳过此步，直接用 `v⋆_i`。
7. **更新变形梯度**：`F^{n+1}_p = (I + Δt ∇v^{n+1}_p) F^n_p`。随后调整弹性/塑性分解（见下文）。
8. **更新粒子速度**为 PIC/FLIP 混合：`v^{n+1}_p = (1−α) v^{PIC}_p + α v^{FLIP}_p`，典型取 α = 0.95。
9. **粒子上的物体碰撞**。
10. **更新位置**：`x^{n+1}_p = x^n_p + Δt v^{n+1}_p`。

### 为什么 MPM 优于纯 Euler / 纯 Lagrange

纯 Eulerian 求解器会扩散质量；纯 Lagrangian 网格在断裂与自碰撞时会缠结。MPM 既保持了 Lagrangian 粒子状态的无扩散性（质量、`F`），又利用背景网格使自碰撞与拓扑变化自动完成——无需维护持久的网格连接关系。MPM 本质上是把 PIC/FLIP（为流体设计）向计算固体方向推广；同样的"网格作草稿本"原则成立，但 MPM 允许一般的可压缩本构模型，而非不可压约束。

## 雪的本构模型

雪是可压缩的（与沙不同），且其相态随温度、湿度、密度、年龄剧烈变化。作者借鉴工程文献（Meschke et al. 1996；Drucker–Prager 塑性），但为了视觉可控性做了简化。

### 乘法分解

变形梯度被拆分为：`F = F_E F_P`（弹性 × 塑性）。弹塑性能量密度为：

> Ψ(F_E, F_P) = μ(F_P)·‖F_E − R_E‖²_F + λ(F_P)/2 · (J_E − 1)²

弹性部分采用**固定共旋（fixed corotated）**能量密度 [Stomakhin et al. 2012]，而 Lamé 参数是*塑性*变形的函数：

> μ(F_P) = μ_0 · e^{ξ(1 − J_P)}， λ(F_P) = λ_0 · e^{ξ(1 − J_P)}

其中 `J_P = det F_P`，ξ 为塑性硬化系数。这一耦合正是雪行为的关键：**压缩使材料变硬**（堆积），**拉伸使其变弱**（断裂）。

### 基于主伸长的屈服（而非主应力）

作者不再使用基于应力的屈服面，而是将 `F_E` 的**奇异值**钳制在 `[1 − θ_c, 1 + θ_s]` 区间，其中 θ_c 为临界压缩、θ_s 为临界拉伸。这以物理精度换取直观的用户控制——阈值越大 = 块状雪，越小 = 粉状雪。

### 变形梯度更新（第 7 节）

1. 暂时把本步全部变形归于弹性：`F̂^{E,n+1}_p = (I + Δt ∇v^{n+1}_p) F^{E,n}_p`。
2. SVD：`F̂^{E,n+1}_p = U_p Σ̂_p V^T_p`。
3. 钳制奇异值：`Σ_p = clamp(Σ̂_p, [1 − θ_c, 1 + θ_s])`。
4. 重组：`F^{E,n+1}_p = U_p Σ_p V^T_p`，并把残余推入塑性：`F^{P,n+1}_p = V_p Σ^{-1}_p U^T_p F^{n+1}_p`。

### 参数直觉

| 参数 | 效果 |
|------|------|
| θ_c, θ_s | 材料开始断裂的时机。越大 = 块状；越小 = 粉状。 |
| ξ（硬化） | 一旦进入塑性后断裂的快慢。越大 = 脆；越小 = 韧。 |
| 干/粉状雪 | θ_c, θ_s 更小。 |
| 湿/块状雪 | θ_c, θ_s 更大。 |
| 冰状雪 | 更高的 ξ 与杨氏模量。 |
| 泥状雪 | 更低的 ξ 与杨氏模量。 |

默认参数：θ_c = 2.5e-2，θ_s = 7.5e-3，ξ = 10，ρ_0 = 400 kg/m³，E_0 = 1.4e5 Pa，ν = 0.2。

## 半隐式积分

力被推导为弹性能 `Φ(x̂)` 对网格节点位置 `x̂_i = x_i + Δt v_i` 的梯度（网格实际并不变形——只有*速度*是隐式的）。在 `x̂(0)` 附近线性化得到一个质量对称系统：

> Σ_j ( I δ_ij + β Δt² m^{-1}_i · ∂²Φ^n/∂x̂_i∂x̂_j ) v^{n+1}_j = v⋆_i

`β` 选择显式（0）、梯形（1/2）或后退 Euler（1）。用共轭残差法求解；无需预条件，只需 10–30 次迭代，且与网格分辨率、粒子数无关。

**时间步收益**：显式需要 Δt ≈ 10⁻⁵；半隐式允许 Δt ≈ 0.5 × 10⁻³（约 50 倍）。这直接回应了 Zhu & Bridson 早先"MPM 太慢"的批评。

## 碰撞

碰撞每步处理两次（力更新后的网格速度，以及位置更新前的粒子速度）。碰撞体以水平集表示，检测即 `φ ≤ 0`。在物体参考系内使用标准 Coulomb 摩擦；另设一种**粘性碰撞**模式，无条件令 `v'_rel = 0`，使雪能粘附在竖直或下悬表面（Coulomb 摩擦无法做到，因为重力使法向相对速度为零或正）。同时支持刚性与形变（关键帧插值）水平集。

## 渲染

粒子密度场被栅格化到仿真网格，由**体积路径追踪器**结合 Henyey–Greenstein 相位函数（g = 0.5，前向散射，σ_t = 724 m⁻¹，σ_s/σ_t = [0.9, 0.95, 1.0]，近似冰晶的 Mie 散射）渲染。可变的粒子密度在疏松与压实的雪之间给出视觉差异，这是表面方法或纯点方法做不到的。

## 结果

- 每个网格单元 4–10 个粒子即可得到可信结果。
- 无需粒子重播种。
- 网格操作被优化为只遍历与粒子插值半径重叠的节点——计算量与粒子数成正比。
- 使用逐粒子的空间变化本构参数实现艺术化效果（如行走角色镜头中更硬的顶层以模拟夜间结壳；雪球外层更硬并带噪声以呈块状断裂）。
- 演示场景：雪球砸墙/对撞/落下、滚动雪球滚成雪人、雪铲喷溅、角色踏雪行走、角色用冰镐掘雪、城堡摧毁、SIGGRAPH logo 断裂。

## 局限性与扩展

- 参数多为手工调校；与实测雪模型的标定仍是开放问题。
- 未与空气交互（对粉雪与雪崩很重要）。
- 渲染时存在混叠；未来可用各向异性核 [Yu and Turk 2010]。
- 自适应稀疏网格可省下未被影响节点的内存（计算无收益，因为这些节点本就被跳过）。
- 同一框架可推广至沙与一般断裂。

## 参见

- [MLS-MPM —— 带位移不连续与刚体耦合的移动最小二乘 MPM](mls-mpm.md) —— Hu 等 2018 把 MPM 重写为 Galerkin MLS 离散（导出 APIC/PolyPIC），消除 ∇N 求值实现 2× 加速，并加入 CPIC 实现材料切割与双向刚体耦合。本求解器中 P2G/G2P/F-更新的直接升级；继承同样的固定共旋 + 乘法塑性本构与半隐式格式。
- [tempoGAN —— 基于物理的流体超分 GAN](../deep-learning/tempogan-fluid-super-resolution.md) —— 流体仿真场的神经超分；与基于物理的图形学不同的视角。
- [Multi-Pass GAN —— 大倍率体积超分的分治法](../deep-learning/multipass-gan-fluid-super-resolution.md) —— tempoGAN 的后续，面向高倍上采样。
- [UE5 神经动画与物理](../real-time-rendering/neural-animation-physics-ue5.md) —— 基于学习的布料/肌肉/破坏物理，MPM 类离线仿真的实时渲染对应物。
