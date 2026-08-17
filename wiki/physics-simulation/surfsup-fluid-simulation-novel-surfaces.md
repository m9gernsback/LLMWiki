# SURFS UP — Learning Fluid Simulation for Novel Surfaces

> Sources: Mani, Chandratreya et al., 2023-09-08 (arXiv:2304.06197v2)
> Raw: [SURFS UP: Learning Fluid Simulation for Novel Surfaces](../../raw/physics-simulation/2023-09-surfsup-learning-fluid-simulation-novel-surfaces.md)

*English below; 中文版见文末 ([跳转](#中文版本)).*

## Overview

Mani, Chandratreya et al. (Columbia + Toronto + Vector Institute, 2023) introduce **SURFS UP** (Surface implicit sUbstitution for particles), a learned fluid simulator that replaces explicit surface representations (point clouds / meshes) with **signed distance functions (SDFs)**. Within an encode-process-decode graph network simulator (GNS), each fluid particle's node embedding is augmented with `F(pᵢ)` and `∇F(pᵢ)` at encode time — no surface particles enter the graph. Because SDFs provide smooth, informative *local* geometric features (distance and orientation to the closest surface point), the model generalizes zero-shot from five primitive shapes (sphere/box/cylinder/cone/torus) to complex real-world objects and scenes represented by neural SDFs, while keeping fluid-particle graph sizes constant and small. The model is differentiable through the SDF, allowing gradient-based inverse shape design (parameter optimization, and latent-space optimization via DeepSDF).

## Why particle-discretized surfaces fail

Standard GNS [Sanchez-Gonzalez et al. 2020] handles solids by sampling surface points and adding them to the graph as a different particle type. This has three failure modes the paper identifies empirically:

- **Resolution-dependent leakage.** For complex surfaces (corals, room interiors, mountain topography) 2000 surface particles are far too few; fluid penetrates solid boundaries and "falls through the floor."
- **Cost scales with surface complexity, not capacity.** A 5× increase in surface particles (2K → 10K) ~doubles max graph size (edges) yet still leaves an order of magnitude more penetration than SURFS UP.
- **Discretization artifacts.** Particle clouds are a non-smooth, noisy representation of local geometry; motion near the surface is non-smooth.

The paper's argument is not just that SDFs are *more compact* than particles, but that they carry **rich local geometric information** (signed distance + gradient pointing at the closest surface point) that particle clouds lack.

## The SDF-as-feature insight

A signed distance function `F : ℝ³ → ℝ` for a watertight surface has the zero level-set `{x | F(x) = 0}` as the surface. Two properties make it ideal for fluid-surface interaction:

- `F(p)` is the **signed distance** from particle `p` to the closest surface point `p′`.
- `∇F(p)` is the **unit vector** `(p − p′) / ‖p − p′‖` pointing outward (the SDF decreases most quickly along this line).

So `F` and `∇F` together give *distance and orientation* of a particle relative to its nearest surface point — exactly the local quantities that govern collision response. Because `F` is continuous and (for analytic SDFs) `C∞`, these features are smooth; by contrast, a particle-based representation produces discontinuous/discrete features.

Higher-order derivatives are also informative: the Hessian `∇²F` at the surface is the shape operator (principal curvatures κ₁, κ₂). The authors note they use **only `F` and `∇F`** as features, leaving curvature as future work — a deliberate "effective theory" treating the local region as a single closest surface point.

## Architecture

Standard encode-process-decode GNS with two modifications:

**Encoder change.** For each fluid particle `pᵢ`, the initial node embedding becomes

> `v′ᵢ⁽⁰⁾ = [ vᵢ⁽⁰⁾, F(pᵢ), ∇F(pᵢ) ]`

No surface particles are added to the graph. The surface is encoded *implicitly* via per-particle SDF features.

**Loss change.** Near-surface particles are up-weighted during training (Eq. 1):

> `L = Σ_{F(pᵢ) > α} ‖aᵢ − âᵢ‖² + Σ_{F(pᵢ) ≤ α} λ ‖aᵢ − âᵢ‖²`

with `α` set to the GNS connectivity radius and `λ = 5`. The SDF lets this weighting be implemented as a trivial threshold on `F(pᵢ)` — a natural side benefit of the implicit representation.

**Processor & decoder** are standard GNS: 10 message-passing steps, MLP edge/node update functions, decode to per-particle accelerations, then Euler integration to next positions.

**SDF choice is swappable.** For primitives the authors use analytic SDFs (`F(p) = ‖p‖ − r` for a sphere, etc.). For complex real-world shapes they train a **SIREN** network [Sitzmann et al. 2020] per object, and for design tasks a **variational DeepSDF** [Park et al. 2019] over ShapeNet categories. Crucially, the *same trained simulator* handles all three — analytic and neural SDFs are interchangeable at inference time because the simulator only consumes `F(p)` and `∇F(p)`.

## Why this generalizes OOD

The key claim: **fluid-surface interaction is a local phenomenon**, depending only on the local region of surface around the closest point. Five primitive shapes (sphere, box, cylinder, cone, torus) already span a meaningful diversity of *local* geometry — curvature, holes, sloped faces, corners. A model that learns to map local-SDF-features → acceleration therefore generalizes to surfaces of entirely novel *global* geometry, as long as the local patches look similar.

This is empirically validated: a model trained only on primitives handles complex scenes (corals with fine tentacle structure, room interiors with furniture, a 40×27×6 m mountain landscape) **zero-shot**, using SIREN-fitted neural SDFs for those scenes. The simulator's *capacity* scales with the SDF network's capacity, not with the number of surface particles.

## Datasets

Ground-truth simulator: **SPlisHSPlasH** [Bender & Koschier 2015], a 3D SPH solver. Each rollout = 800 steps (Δt = 0.005) = 4000 SPH sub-steps.

- **PrimShapes** (training): 1000 sims of water falling onto one of 5 primitives in a 1×1×2 m box, with randomized shape orientation/position.
- **Prim-OOD** (60): same shapes, OOD parameters (e.g. wider, shorter cylinder).
- **Prim-Unions** (40): all pairwise unions of primitives via `min(F₁, F₂)`.
- **Funnels** (12): analytical difference (inverted cone carved out of cylinder).
- **Complex-Scenes** (7): real-world shapes (coral, lion, room, etc.) represented as SIREN-fitted neural SDFs; objects scaled 2× relative to primitive scenes.

## Results (vs GNS baseline with 2000 surface particles)

| Test set | Chamfer (Ours / GNS) | Chamfer Surface (Ours / GNS) | # Inside (Ours / GNS) | Inside Mean SDF (Ours / GNS) |
|---|---|---|---|---|
| Primitives (ID) | 0.030 / 0.029 | 4.7 / 5.5 | 0 / 2000 | ≈0 / -2.5e-5 |
| Primitives-OOD | 0.032 / 0.034 | 11.0 / 18.4 | **324 / 33006** | -1.6e-6 / -6e-4 |
| Primitives-Unions | 0.038 / 0.035 | 24.6 / 26.3 | **10000 / 63000** | -4.5e-5 / -1e-3 |
| Funnels | 0.036 / 0.052 | 10.0 / 13.7 | **2 / 7204** | ≈0 / -1e-3 |
| Complex-Scenes | 0.064 / 0.266 | 50.5 / 276.2 | **40513 / 257722** | -1.1e-3 / -0.026 |

Headline numbers: on Complex-Scenes, SURFS UP achieves ~6× lower Chamfer distance, ~5× lower near-surface Chamfer, and ~6× fewer penetrating particles than GNS. The "Inside Mean SDF" column is the strongest signal: for SURFS UP it's near zero (penetrating particles barely cross the boundary before being projected back out), while GNS particles drift deep into the surface interior.

### Scaling comparison

On a Primitives-Unions scene with GNS at 2000 → 5000 surface particles: surface penetration drops, but GNS at 5000 still has ~25× more penetration than SURFS UP, while max graph edges nearly double. On the room scene, SURFS UP outperforms a 10K-particle GNS baseline (125.4 vs 195.0 Chamfer Surface). The cost-performance tradeoff of particle-discretized surfaces is fundamentally broken; SURFS UP's cost is independent of surface complexity.

### Large-scale scene

Puncak Jaya mountains, 40×27×6 m (6840 m³, 68,600 fluid particles). SURFS UP with the same SIREN network size from smaller scenes correctly handles slopes, confluences, and valleys. GNS would require O(1M) surface particles for this scene.

## Inverse design via differentiable SDFs

Two design tasks differentiated through the simulator:

- **Parametrized design** (analytic funnel SDF, parameters `r₁` capture radius / `r₂` filter radius): "bowl" reward (contain fluid, push `r₂ → 0`) and "funnel" reward (concentrate fluid onto a 2D Gaussian on the ground). Both converge from sub-optimal initializations to the intended optima over 50–75 rollout steps × gradient updates.
- **Latent-space design** (variational DeepSDF on ShapeNet chairs): optimize latent `z` to maximize the "bowl reward" — discovers a chair that retains chair semantics yet holds falling water.

This works because SURFS UP is differentiable *through the SDF* — analytic or neural — and gradients remain useful across hundreds of message-passing steps and dense fluid-surface interactions.

## Limitations

- The SDF must be **watertight** (zero-level set defines the surface); non-watertight meshes break the assumption.
- Neural SDFs (SIREN, DeepSDF) are imperfect: they don't satisfy `‖∇f‖ = 1` exactly, yet the model still works — suggesting some implicit robustness, but the boundary between "imperfect but usable" and "broken" is not characterized.
- Only `F` and `∇F` are used as features; curvature (Hessian eigenvalues) is left for future work.
- Generalization to complex scenes, while impressive, still shows *some* surface penetration (40K particles on Complex-Scenes — orders of magnitude better than GNS but not zero).

## Implementation

- GNS with 10 message-passing steps, Adam optimizer, 2M training steps.
- Ground-truth: SPlisHSPlasH (SPH-based, Δt = 0.005 per extracted step, 4000 SPH sub-steps per recorded step).
- Complex shapes: SIREN [Sitzmann et al. 2020] trained per object; for design tasks, variational DeepSDF [Park et al. 2019] over ShapeNet categories.
- Baseline: GNS [Sanchez-Gonzalez et al. 2020] with surfaces meshed via Marching Cubes and sampled into 2000 particles.

## See Also

- [MLS-MPM](mls-mpm.md) — Hu et al. 2018, the continuum-mechanics counterpart to learned fluid simulators; uses a Colored Distance Field (an SDF extension) for thin-boundary handling and rigid coupling. SURFS UP is the learned-simulator analog: where MLS-MPM's CDF resolves boundaries at the solver level, SURFS UP lets a GNN learn boundary behavior implicitly from SDF features.
- [Material Point Method for Snow Simulation](material-point-method-snow.md) — Stomakhin et al. 2013, foundational hybrid Lagrangian/Eulerian fluid simulator that learned methods like GNS and SURFS UP aim to approximate and accelerate.
- [DeepSDF — Learning Continuous SDFs for Shape Representation](../deep-learning/deep-sdf.md) — Park et al. CVPR 2019; SURFS UP reuses DeepSDF (variational, ShapeNet-trained) directly for the latent-space chair design task, demonstrating that an SDF generative model plugs in as a drop-in surface representation for a learned physics simulator.
- [tempoGAN — Physics-Based GANs for Fluid Super-Resolution](../deep-learning/tempogan-fluid-super-resolution.md) — Xie et al. 2018, another learning-based approach to fluid simulation, but for super-resolution of low-res simulator output rather than replacement of the simulator itself.

---

# 中文版本

> 来源：Mani, Chandratreya 等，2023-09-08（arXiv:2304.06197v2）
> 原始材料：[SURFS UP: Learning Fluid Simulation for Novel Surfaces](../../raw/physics-simulation/2023-09-surfsup-learning-fluid-simulation-novel-surfaces.md)

## 概述

Mani、Chandratreya 等（哥伦比亚大学 + 多伦多大学 + Vector Institute，2023）提出 **SURFS UP**（Surface implicit sUbstitution for particles，表面隐式替换粒子），一种学习型流体模拟器，用**有符号距离函数（SDF）**取代显式表面表示（点云/网格）。在 encode-process-decode 图网络模拟器（GNS）框架中，每个流体粒子的节点嵌入在编码阶段就被附加 `F(pᵢ)` 和 `∇F(pᵢ)`——图中不再加入任何表面粒子。由于 SDF 提供平滑且信息丰富的*局部*几何特征（到最近表面点的距离与方向），该模型能从五种基本形状（球/盒/柱/锥/环）零样本泛化到由神经 SDF 表示的复杂真实物体与场景，同时保持流体粒子图规模恒定且小。模型通过 SDF 可微，支持基于梯度的逆向形状设计（参数优化，以及通过 DeepSDF 的潜空间优化）。

## 为什么粒子离散化的表面会失败

标准 GNS [Sanchez-Gonzalez 等 2020] 通过采样表面点并将其作为不同粒子类型加入图来处理固体。论文实验性地指出其三种失败模式：

- **依赖分辨率的泄漏。** 对于复杂表面（珊瑚、房间内部、山地地形），2000 个表面粒子远远不够；流体会穿透固体边界、"穿过地板"。
- **开销随表面复杂度而非容量增长。** 表面粒子增加 5 倍（2K → 10K）使最大图规模（边数）近乎翻倍，但穿透仍比 SURFS UP 高一个数量级。
- **离散化伪影。** 粒子云是局部几何的非平滑、带噪表示；表面附近运动不平滑。

论文的论点不仅是 SDF 比粒子*更紧凑*，而是它携带了粒子云所缺乏的**丰富局部几何信息**（指向最近表面点的有符号距离 + 梯度）。

## SDF 作为特征的洞察

有符号距离函数 `F : ℝ³ → ℝ` 对水密表面而言，零等值面 `{x | F(x) = 0}` 即为表面。两个性质使其非常适合流体-表面交互：

- `F(p)` 是粒子 `p` 到最近表面点 `p′` 的**有符号距离**。
- `∇F(p)` 是指向外侧的**单位向量** `(p − p′) / ‖p − p′‖`（SDF 沿此线下降最快）。

因此 `F` 与 `∇F` 一起给出粒子相对最近表面点的*距离与方向*——正是支配碰撞响应的局部量。由于 `F` 连续（对解析 SDF 为 `C∞`），这些特征平滑；相比之下粒子表示产生不连续/离散特征。

高阶导数也有信息：表面处的 Hessian `∇²F` 是形状算子（主曲率 κ₁、κ₂）。作者强调只用 **`F` 和 `∇F`** 作为特征，曲率留作未来工作——这是一种刻意的"有效理论"，将局部区域视为单一最近表面点。

## 架构

标准 encode-process-decode GNS，做两处修改：

**编码器改动。** 对每个流体粒子 `pᵢ`，初始节点嵌入变为

> `v′ᵢ⁽⁰⁾ = [ vᵢ⁽⁰⁾, F(pᵢ), ∇F(pᵢ) ]`

图中不加入任何表面粒子。表面通过逐粒子 SDF 特征*隐式*编码。

**损失改动。** 训练时对靠近表面的粒子加权（公式 1）：

> `L = Σ_{F(pᵢ) > α} ‖aᵢ − âᵢ‖² + Σ_{F(pᵢ) ≤ α} λ ‖aᵢ − âᵢ‖²`

其中 `α` 设为 GNS 连接半径，`λ = 5`。SDF 使该加权可通过简单对 `F(pᵢ)` 阈值化实现——这是隐式表示的自然附带收益。

**处理器与解码器**为标准 GNS：10 个消息传递步、MLP 边/节点更新函数、解码为逐粒子加速度，再欧拉积分到下一位置。

**SDF 选择可替换。** 对基本形状用解析 SDF（球 `F(p) = ‖p‖ − r` 等）。对复杂真实形状，他们为每个物体训练一个 **SIREN** 网络 [Sitzmann 等 2020]，设计任务则用 ShapeNet 类别上的**变分 DeepSDF** [Park 等 2019]。关键的是，*同一个训练好的模拟器*能处理三者——解析 SDF 与神经 SDF 在推理时互换，因为模拟器只消费 `F(p)` 和 `∇F(p)`。

## 为何能 OOD 泛化

关键论点：**流体-表面交互是局部现象**，只依赖最近点周围表面的局部区域。五种基本形状（球、盒、柱、锥、环）已经跨越了有意义的*局部*几何多样性——曲率、孔洞、斜面、角。学习从局部 SDF 特征映射到加速度的模型因此能泛化到*全局*几何完全新颖的表面，只要局部块看起来相似。

这得到实验验证：仅在基本形状上训练的模型能**零样本**处理复杂场景（带细密触手的珊瑚、带家具的房间内部、40×27×6 m 山地景观），使用为这些场景拟合的 SIREN 神经 SDF。模拟器的*容量*随 SDF 网络容量扩展，而非随表面粒子数。

## 数据集

真值模拟器：**SPlisHSPlasH** [Bender & Koschier 2015]，一个 3D SPH 求解器。每条 rollout = 800 步（Δt = 0.005）= 4000 个 SPH 子步。

- **PrimShapes**（训练）：1000 次仿真，水块从 1×1×2 m 盒中直接落到 5 种基本形状之一上，形状方向/位置随机化。
- **Prim-OOD**（60）：相同形状但参数 OOD（如更宽更矮的柱）。
- **Prim-Unions**（40）：通过 `min(F₁, F₂)` 实现的所有两两并集。
- **Funnels**（12）：解析差集（柱中挖去倒锥）。
- **Complex-Scenes**（7）：真实世界形状（珊瑚、狮子、房间等），表示为 SIREN 拟合的神经 SDF；物体相对基本场景放大 2 倍。

## 结果（对比 2000 表面粒子的 GNS 基线）

| 测试集 | Chamfer (本文 / GNS) | 表面 Chamfer (本文 / GNS) | 内部粒子数 (本文 / GNS) | 内部均值 SDF (本文 / GNS) |
|---|---|---|---|---|
| Primitives (ID) | 0.030 / 0.029 | 4.7 / 5.5 | 0 / 2000 | ≈0 / -2.5e-5 |
| Primitives-OOD | 0.032 / 0.034 | 11.0 / 18.4 | **324 / 33006** | -1.6e-6 / -6e-4 |
| Primitives-Unions | 0.038 / 0.035 | 24.6 / 26.3 | **10000 / 63000** | -4.5e-5 / -1e-3 |
| Funnels | 0.036 / 0.052 | 10.0 / 13.7 | **2 / 7204** | ≈0 / -1e-3 |
| Complex-Scenes | 0.064 / 0.266 | 50.5 / 276.2 | **40513 / 257722** | -1.1e-3 / -0.026 |

关键数字：在 Complex-Scenes 上，SURFS UP 的 Chamfer 距离约为 GNS 的 1/6，表面附近 Chamfer 约为 1/5，穿透粒子数约为 1/6。"内部均值 SDF"列是最强信号：对 SURFS UP 接近零（穿透粒子几乎不越过边界就被投影回外），而 GNS 粒子漂入表面内部深处。

### 扩展性对比

在 Primitives-Unions 场景上将 GNS 表面粒子从 2000 增到 5000：表面穿透下降，但 GNS 在 5000 粒子时穿透仍约比 SURFS UP 高 25 倍，同时最大图边数近乎翻倍。在房间场景上，SURFS UP 优于 10K 粒子 GNS 基线（125.4 vs 195.0 表面 Chamfer）。粒子离散化表面的开销-性能权衡根本被打破；SURFS UP 的开销与表面复杂度无关。

### 大规模场景

Puncak Jaya 山脉，40×27×6 m（6840 m³，68600 个流体粒子）。SURFS UP 使用与较小场景相同的 SIREN 网络规模，正确处理了坡、汇流、山间谷地。GNS 在此场景下需要 O(1M) 表面粒子。

## 通过可微 SDF 进行逆向设计

两个通过模拟器求导的设计任务：

- **参数化设计**（解析漏斗 SDF，参数 `r₁` 捕获半径 / `r₂` 过滤半径）："碗"奖励（容纳流体，推 `r₂ → 0`）和"漏斗"奖励（将流体集中到地面的 2D 高斯上）。两者均从次优初始化在 50–75 rollout 步 × 梯度更新内收敛到预期最优。
- **潜空间设计**（ShapeNet 椅子上的变分 DeepSDF）：优化潜变量 `z` 以最大化"碗奖励"——发现一把既保持椅子语义又能容纳落水的椅子。

这之所以可行，是因为 SURFS UP *通过 SDF* 可微——无论解析还是神经——且梯度在数百个消息传递步与密集流体-表面交互下依然有用。

## 局限

- SDF 必须**水密**（零等值面定义表面）；非水密网格破坏假设。
- 神经 SDF（SIREN、DeepSDF）并不完美：它们不严格满足 `‖∇f‖ = 1`，但模型仍能工作——这暗示某种隐式鲁棒性，但"不完美但可用"与"损坏"的边界未被刻画。
- 只用 `F` 和 `∇F` 作为特征；曲率（Hessian 特征值）留作未来工作。
- 向复杂场景的泛化虽令人印象深刻，但仍*有*一些表面穿透（Complex-Scenes 上 40K 粒子——比 GNS 好几个数量级但非零）。

## 实现

- GNS 含 10 个消息传递步、Adam 优化器、2M 训练步。
- 真值：SPlisHSPlasH（基于 SPH，Δt = 0.005 每提取步，每记录步 4000 个 SPH 子步）。
- 复杂形状：SIREN [Sitzmann 等 2020] 每物体训练；设计任务用 ShapeNet 类别上的变分 DeepSDF [Park 等 2019]。
- 基线：GNS [Sanchez-Gonzalez 等 2020]，表面通过 Marching Cubes 网格化并采样为 2000 个粒子。

## 参见

- [MLS-MPM](mls-mpm.md) — Hu 等 2018，学习型流体模拟器的连续介质力学对应物；使用有色距离场（SDF 的扩展）处理薄边界与刚体耦合。SURFS UP 是学习型模拟器的类比：MLS-MPM 的 CDF 在求解器层面解决边界，SURFS UP 让 GNN 从 SDF 特征隐式学习边界行为。
- [Material Point Method for Snow Simulation](material-point-method-snow.md) — Stomakhin 等 2013，基础的混合拉格朗日/欧拉流体模拟器，GNS 与 SURFS UP 等学习方法旨在逼近并加速之。
- [DeepSDF — Learning Continuous SDFs for Shape Representation](../deep-learning/deep-sdf.md) — Park 等 CVPR 2019；SURFS UP 直接复用 DeepSDF（变分、ShapeNet 训练）完成潜空间椅子设计任务，证明 SDF 生成模型可作为学习型物理模拟器的即插即用表面表示。
- [tempoGAN — Physics-Based GANs for Fluid Super-Resolution](../deep-learning/tempogan-fluid-super-resolution.md) — Xie 等 2018，另一种基于学习的流体仿真方法，但用于低分辨率模拟器输出的超分，而非替换模拟器本身。
