# Multi-Pass GAN — Divide-and-Conquer for Large-Factor Volumetric Super-Resolution

> Sources: Werhahn, Xie, Chu, Thuerey (TU Munich), 2019-07
> Raw: [Multi-Pass GAN raw extract](../../raw/deep-learning/2019-07-multipass-gan-fluid-super-resolution.md)
> Updated: 2026-07-03 (added Chinese version)

*English below; 中文版见文末 ([跳转](#中文版本)).*

## Overview

Multi-Pass GAN (Werhahn et al., Proc. ACM Comput. Graph. Interact. Tech. 2019) is a direct successor to tempoGAN from the same TUM group that tackles a problem tempoGAN could not: **up-sampling 3D fluid volumes by ×8 per dimension** (a 512× increase in degrees of freedom), where tempoGAN was capped at ×4. The central idea is a **divide-and-conquer decomposition** of the 3D generative task into two 2D sub-problems: a first generator G1 up-scales XY-slices, and a second generator G2 refines YZ-slices. Because each network only ever processes 2D slices, the number of trainable weights stays manageable and adversarial training remains stable even at ×8 — a regime that is otherwise "prohibitively difficult" for 3D GANs. The paper also combines this multi-pass structure with **curriculum learning + progressive growing** (à la ProSR / Karras et al.) to reach the ×8 factor, and shows the pipeline benefits from switching to a **Wasserstein GAN + gradient penalty** loss for the progressive-growing stages.

## The Problem: Why Large 3D Up-Sampling Is Hard

tempoGAN demonstrated that a single conditional GAN with a temporal discriminator can super-resolve 3D fluid density from a single low-resolution frame. But three structural problems make large up-scaling factors (×8+) infeasible with that single-network approach:

1. **Weight explosion** — a single 3D convolutional generator with enough capacity to synthesize ×8 detail has so many weights that adversarial training becomes unstable.
2. **GPU memory** — tempoGAN builds up to ~128 latent feature maps per volumetric degree of freedom, which fills GPU memory and forces aggressive tiling for any non-trivial output size.
3. **Small mini-batches** — large 3D volumes yield small per-step batches, which makes discriminator gradients noisy and unreliable.

The multi-pass design attacks all three by reducing every network's effective dimensionality from 3D to 2D.

## The Multi-Pass Decomposition

The key observation is that **motion information from two orthogonal slice directions is sufficient to reconstruct full 3D motion**. The pipeline (Fig. 2 in the paper) is:

1. **Z-interpolation**: the LR volume (a, b, c) is linearly up-sampled along Z to (a, b, 4c). This ensures no spatial dimension is biased — all three are processed symmetrically downstream.
2. **Pass 1 (G1, XY-slices)**: split the interpolated volume along Z into 4c slices of size (a, b); G1 (a 2D network) up-scales each to (4a, 4b). Output: an HR volume, but only spatially coherent in the XY-plane — it exhibits stripe-like artifacts in XZ and YZ.
3. **Pass 2 (G2, YZ-slices)**: split the G1 output along X into 4a slices of size (4b, 4c); G2 refines these (without further resolution change). G2 supplies the motion information that G1 could not see, removing the stripes and recovering Z-axis coherence.

A third network G3 (refining XZ-slices) was tried and found **redundant** — it produces minimal changes once G1 and G2 have run, matching the theoretical argument that two orthogonal directions already capture full 3D motion. The final architecture uses only G1 and G2.

## Two Variants: 4× Multi-Pass tempoGAN and 8× Progressive

The paper develops the method in two stages:

### 4× Multi-Pass tempoGAN

Each generator (G1, G2) is paired with its own spatial discriminator (D1s, D2s) and temporal discriminator (D1t, D2t), reusing tempoGAN's advection-aligned 3-frame temporal discriminator. The loss matches tempoGAN's structure (Eq. 2–3): generator minimizes both discriminator outputs + a discriminator feature-space L2 loss + an L1 term. Advection alignment is applied per-plane: G1's temporal discriminator warps frames in the XY-plane; G2's warps in the YZ-plane.

At the same target resolution, multi-pass tempoGAN matches tempoGAN's visual quality while solving a much simpler training problem.

### 8× Progressive Multi-Pass GAN

To reach ×8, the authors layer on **curriculum learning** (start with ×2 targets, double every 120k iterations) and **progressive growing** (smoothly fade in new up-sampling layers via an α-blended residual, à la ProSR/Karras). Progressive growing is applied to G1,8× and its discriminators; G2,8× is trained at full target resolution throughout (its task is pure refinement, so staged growing doesn't help).

A critical change at this stage: **the loss is switched from tempoGAN-style to WGAN-GP** (Wasserstein with gradient penalty, Eq. 4). The paper demonstrates this empirically — with the tempoGAN loss or the LSGAN loss, the spatial discriminator's loss collapses (it "wins" too easily, especially right after new layers are faded in), yielding useless gradients for the generator. The WGAN-GP loss stays stable through the blending transitions and recovers quickly. This matches the Arjovsky & Bottou diagnosis of GAN training pathologies.

The architecture also adopts: residual outputs (generators output a residual added to a bi-cubic up-sampled LR density, à la VDSR/ProSR), pixel-wise normalization (replacing batch norm), equalized learning rate, and 5×5 kernels in G2 for a larger receptive field (16 LR cells vs. 7 in G1).

## Data and Augmentation

- 20 smoke simulations × 120 frames each, generated with mantaflow (MacCormack advection + MIC-preconditioned CG solver).
- LR input 64³; HR references 256³ for the 4× model, 512³ for the 8× model. Intermediate resolutions (128³, 256³) are generated for the curriculum stages.
- 3–12 randomized density/velocity inflow regions per simulation; randomized buoyancy in (0, 3·10⁻⁴, 0).
- Slices with average density < 0.005 are discarded.
- Augmentation: scaling + 90° rotations (Xie et al. 2018). **No arbitrary rotations** — buoyancy breaks full rotational invariance down to rotations about the gravity axis. Velocity fields are transformed alongside density.
- Shift invariance is trained by extracting tiles at randomized offsets before augmentation.

Fig. 11 in the paper shows data augmentation is non-negotiable: without it, outputs are visibly worse.

## Results

- **Colliding plumes** (50³ → 400³): smooth streaks sharpened into detailed coherent turbulence.
- **Obstacle interaction** (100³ → 800³, >500M cells per timestep): trained only on obstacle-free buoyant smoke, yet generalizes to thin filaments around complex geometry.
- **4× vs 8× at the same target resolution**: the 8× model (applied to a 32³ input) produces sharper, more pronounced detail than the 4× model on a 64³ input — larger up-scaling factors force the network to synthesize more high-frequency content, and the result is visibly better, not just equal.
- **Inference timing**: 4× network on a 64³ → 256³ frame ≈ 10.14 s. 8× network on 64³: G1 ≈ 7.58 s + G2 ≈ 52.07 s. Tiling rarely needed (handles full slices up to ~256³).
- **vs CPU fluid solvers** (Table 1, avg over 100 frames, includes CFL-mandated smaller timesteps for the solvers):

| Resolution | Regular solver | Multi-grid solver | Multi-pass GAN |
|------------|----------------|-------------------|----------------|
| 256³       | 116.90 s       | 41.90 s           | 10.14 s        |
| 512³       | 1376.54 s      | 463.81 s          | 59.65 s        |

Multi-pass GAN is **~4–23× faster** than the multi-grid solver and ~11–23× faster than the regular solver. The gap widens at higher resolutions because the GAN scales linearly in cell count, whereas CG-based pressure projection scales super-linearly and also slows as the smoke volume grows over the course of a simulation.

## Training Cost

- **4× multi-pass**: ~3 days (G1) + ~2 days (G2) on a single GTX 1080 Ti. Roughly **2× faster** than tempoGAN's reported 3D training, and using one GPU instead of two.
- **8× progressive**: ~8 days (G1,8×) + ~5 days (G2,8×). The authors note this scale is "not feasible with previous work," so there is no direct comparison.

## Limitations

- **Multiple passes** over the full HR volume are required (two, in this case). In practice this is a net speed-up because each pass operates on 2D slices with small feature spaces, avoiding the per-voxel ~128-feature burden that forces tiling in tempoGAN.
- **8× sampling artifacts**: in rare cases the 8× network reinforces staircase-like steps from the LR input (Fig. 17), likely due to the difficulty of inferring a 512× larger output. Not observed in the 4× model; the authors expect more varied training data would help.
- **Velocity range sensitivity**: if the input simulation's velocities exceed the range the network was trained on, artifacts appear. The workaround is to rescale velocities by the training/output timestep ratio (Δt_t / Δt_o).
- **Single-phase buoyant smoke only**: obstacle interactions generalize surprisingly well despite no obstacle training data, but other flow regimes are untested.

## Significance

Multi-Pass GAN makes two contributions that generalize beyond fluid super-resolution:

1. **The divide-and-conquer decomposition is a recipe for training high-dimensional generative models.** Any 3D (or higher) generative task whose target function can be reconstructed from a small number of orthogonal 2D slice-directions can borrow this pattern: train several small 2D networks instead of one intractable 3D network. This is a practical answer to the general principle that adversarial training difficulty scales badly with network width — reduce the width by reducing the dimensionality each network sees.
2. **WGAN-GP is necessary, not optional, when layer blending is involved.** The paper's empirical comparison of tempoGAN, LSGAN, and WGAN-GP losses during progressive-growing layer fade-in is a clean demonstration: the non-Wasserstein losses collapse and yield useless gradients precisely when the curriculum shifts, while WGAN-GP recovers. This is a concrete instance of the Arjovsky & Bottou theory, and a useful data point for anyone combining progressive growing with adversarial training.

As the first method to reach ×8 volumetric up-sampling for fluid flows, it also redefines the practical envelope of neural fluid super-resolution: 100³ → 800³ (500M+ cells) is no longer out of reach.

## See Also

- [tempoGAN — Physics-Based GANs for Fluid Super-Resolution](tempogan-fluid-super-resolution.md) — the direct predecessor from the same group. Multi-Pass GAN reuses tempoGAN's temporal discriminator and velocity-conditioned generator, and explicitly benchmarks against it. tempoGAN is capped at ×4 with a single 3D network; multi-pass GAN breaks the ×8 barrier by decomposition.

---

# 中文版本

# Multi-Pass GAN —— 用于大倍率体素超分辨的分治式生成对抗网络

> 来源：Werhahn, Xie, Chu, Thuerey（慕尼黑工业大学），2019-07
> 原始资料：[Multi-Pass GAN raw extract](../../raw/deep-learning/2019-07-multipass-gan-fluid-super-resolution.md)

## 概述

Multi-Pass GAN（Werhahn 等人，Proc. ACM Comput. Graph. Interact. Tech. 2019）是 tempoGAN 的直接后续工作，出自同一个 TUM 课题组，瞄准 tempoGAN 无法解决的问题：**将 3D 流体体积沿每个空间维度上采样 ×8**（自由度增加 512 倍），而 tempoGAN 的上限是 ×4。其核心思想是**分治式分解**——把 3D 生成任务拆成两个 2D 子问题：第一个生成器 G1 上采样 XY 切片，第二个生成器 G2 精修 YZ 切片。由于每个网络只处理 2D 切片，可训练权重数量保持可控，对抗训练即便在 ×8 倍率下依然稳定——而该倍率对 3D GAN 而言本是"难以企及"的。论文还将这种多通路结构与**课程学习（curriculum learning）+ 渐进式增长（progressive growing）**（沿用 ProSR / Karras 等人的思路）结合以达到 ×8 倍率，并表明在渐进式增长阶段切换到 **Wasserstein GAN + 梯度惩罚（WGAN-GP）** 损失对训练稳定性至关重要。

## 问题：为什么大倍率 3D 上采样如此困难

tempoGAN 已经证明：一个带时间判别器的条件 GAN 能从单帧低分辨率数据超分辨 3D 流体密度。但单个网络路线在面对更大上采样倍率（×8 以上）时存在三个结构性障碍：

1. **权重爆炸** —— 单个 3D 卷积生成器若要具备合成 ×8 细节的能力，权重数量会多到对抗训练无法稳定。
2. **显存压力** —— tempoGAN 每个体素自由度需要保留多达约 128 个特征图，这会撑爆 GPU 显存，使得任何非平凡的输出尺寸都不得不分块（tiling）。
3. **小 batch** —— 3D 体积大导致每步 batch 很小，判别器梯度噪声大、不可靠。

多通路设计通过把每个网络的有效维度从 3D 降到 2D，同时缓解这三个问题。

## 多通路分解

关键观察是：**来自两个正交切片方向的运动信息足以重建完整 3D 运动**。流程（论文 Fig. 2）如下：

1. **Z 轴插值**：将 LR 体积 (a, b, c) 沿 Z 轴线性上采样到 (a, b, 4c)。这一步保证空间维度无偏——下游对三个维度对称处理。
2. **第一通路（G1，XY 切片）**：把插值后的体积沿 Z 轴切成 4c 张 (a, b) 切片；G1（一个 2D 网络）将每张切片上采样到 (4a, 4b)。输出是一个 HR 体积，但只在 XY 平面内有空间相干性——在 XZ、YZ 平面内会出现条纹状伪影。
3. **第二通路（G2，YZ 切片）**：把 G1 的输出沿 X 轴切成 4a 张 (4b, 4c) 切片；G2 在不改变分辨率的情况下精修这些切片。G2 补充了 G1 看不到的运动信息，消除条纹并恢复 Z 轴方向的相干性。

论文还尝试了第三个网络 G3（精修 XZ 切片），发现它是**冗余的** —— 一旦 G1 和 G2 跑完，G3 带来的变化微乎其微，这与"两个正交方向即可捕获完整 3D 运动"的理论一致。最终结构只用 G1 和 G2。

## 两个变体：4× 多通路 tempoGAN 与 8× 渐进式

论文分两个阶段展开方法：

### 4× 多通路 tempoGAN

每个生成器（G1、G2）都配有自己的空间判别器（D1s、D2s）和时间判别器（D1t、D2t），沿用 tempoGAN 的平流对齐 3 帧时间判别器。损失函数结构与 tempoGAN 一致（公式 2–3）：生成器最小化两个判别器输出之和 + 判别器特征空间 L2 损失 + L1 项。平流对齐按平面分别施加：G1 的时间判别器在 XY 平面内做 warp，G2 的时间判别器在 YZ 平面内做 warp。

在同一目标分辨率下，多通路 tempoGAN 的视觉质量与 tempoGAN 相当，但所求解的训练问题简单得多。

### 8× 渐进式 Multi-Pass GAN

为达到 ×8，作者叠加了 **课程学习**（从 ×2 目标开始，每 12 万次迭代倍增一次）和 **渐进式增长**（通过 α 残差平滑地融入新的上采样层，沿用 ProSR/Karras 的做法）。渐进式增长施加在 G1,8× 及其判别器上；G2,8× 始终在目标分辨率上训练（它的任务是纯精修，分阶段增长并无帮助）。

这一阶段的关键改动：**损失从 tempoGAN 风格切换为 WGAN-GP**（带梯度惩罚的 Wasserstein GAN，公式 4）。论文给出了实证——使用 tempoGAN 损失或 LSGAN 损失时，空间判别器的损失会崩塌（判别器"赢"得太轻松，尤其在每次融入新层之后），导致生成器收到的梯度毫无用处；而 WGAN-GP 损失在融入过渡期间保持稳定、并快速恢复。这与 Arjovsky 和 Bottou 对 GAN 训练病态的理论诊断一致。

架构上还做了若干调整：残差式输出（生成器输出一个残差，叠加到双三次上采样的 LR 密度上，沿用 VDSR/ProSR）；以逐像素归一化取代批归一化；采用均衡学习率；G2 使用 5×5 卷积核以获得更大感受野（16 个 LR cell，而 G1 是 7 个）。

## 数据与增强

- 20 套烟雾仿真 × 每套 120 帧，由 mantaflow 生成（MacCormack 平流 + MIC 预条件 CG 求解器）。
- LR 输入 64³；HR 参考：4× 模型为 256³，8× 模型为 512³。课程阶段还生成中间分辨率（128³、256³）。
- 每套仿真随机初始化 3–12 个密度/速度入流区域；浮力随机在 (0, 3·10⁻⁴, 0) 范围内。
- 平均密度 < 0.005 的切片被丢弃。
- 增强：缩放 + 90° 旋转（Xie 等人 2018）。**不做任意角度旋转** —— 浮力把完整的旋转不变性降为只对重力轴的旋转不变。密度场变换时速度场同步变换。
- 平移不变性通过在增强前以随机偏移抽取切片来训练。

论文 Fig. 11 表明数据增强是必需品：缺少它，输出会肉眼可见地变差。

## 结果

- **多股碰撞烟羽**（50³ → 400³）：平滑的烟缕被锐化为细节丰富、相干的湍流结构。
- **与障碍物交互**（100³ → 800³，每帧 >5 亿 cell）：尽管训练数据完全不含障碍物，网络仍能泛化到复杂几何周围细烟丝的生成。
- **4× 与 8× 在同一目标分辨率下比较**：8× 模型（输入 32³）产生的细节比 4× 模型（输入 64³）更锐利、更显著——更大的上采样倍率迫使网络合成更多高频内容，结果确实更好，而不仅仅是持平。
- **推理时间**：4× 网络处理 64³ → 256³ 一帧 ≈ 10.14 s；8× 网络处理 64³：G1 ≈ 7.58 s + G2 ≈ 52.07 s。极少需要分块（可处理 ~256³ 的整张切片）。
- **与 CPU 流体求解器对比**（表 1，100 帧平均，求解器按 CFL 条件采用了更小时间步）：

| 分辨率 | 常规求解器 | 多重网格求解器 | Multi-Pass GAN |
|--------|-----------|---------------|----------------|
| 256³   | 116.90 s  | 41.90 s       | 10.14 s        |
| 512³   | 1376.54 s | 463.81 s      | 59.65 s        |

Multi-Pass GAN 比多重网格求解器快约 **4–23 倍**，比常规求解器快约 11–23 倍。分辨率越高差距越大：GAN 的代价与 cell 数线性相关，而基于 CG 的压力投影是超线性增长，且烟羽体积在仿真中后期会变大、拖慢常规求解器。

## 训练成本

- **4× 多通路**：G1 约 3 天 + G2 约 2 天，单卡 GTX 1080 Ti。比 tempoGAN 报告的 3D 训练快约 **2 倍**，且只用一块 GPU 而非两块。
- **8× 渐进式**：G1,8× 约 8 天 + G2,8× 约 5 天。作者指出这一规模"前人方法无法企及"，故无直接对比。

## 局限性

- **需要多次通路**扫描完整 HR 体积（本工作中是两次）。实际上这是净提速：每次通路只处理 2D 切片、特征空间很小，避免了 tempoGAN 那种每体素 ~128 特征图的开销——后者在非平凡尺寸下就不得不分块。
- **8× 采样伪影**：在少数情形下，8× 网络会放大 LR 输入中的阶梯状 step（论文 Fig. 17），很可能源于推断 512 倍更大输出的难度。4× 模型未观察到；作者预期更丰富多变的训练数据可缓解。
- **速度范围敏感**：若输入仿真的速度超出网络训练时见过的范围，会出现伪影。变通做法是按训练/输出时间步之比（Δt_t / Δt_o）重缩放速度。
- **仅限单相浮力烟羽**：尽管障碍物交互的泛化出乎意料地好（训练数据完全不含障碍物），其他流动形态尚未验证。

## 意义

Multi-Pass GAN 的两项贡献超越了流体超分辨本身：

1. **分治式分解是训练高维生成模型的一条通用路径。** 任何 3D（或更高维）生成任务，只要其目标函数可由少数几个正交 2D 切片方向重建，就能借鉴这一模式：训练若干小 2D 网络，而非一个无法驾驭的 3D 网络。它针对"对抗训练难度随网络宽度急剧恶化"这一普遍原理给出了实操答案——通过降低每个网络所见的维度来降低宽度。
2. **在层融入阶段，WGAN-GP 是必需品而非可选项。** 论文对 tempoGAN、LSGAN、WGAN-GP 三种损失在渐进式增长层融入过程中的对比是一份干净的实证：非 Wasserstein 损失恰好在课程切换时崩塌、给出无用梯度，而 WGAN-GP 能恢复。这是 Arjovsky 与 Bottou 理论的一个具体例证，对任何将渐进式增长与对抗训练结合的工作都有参考价值。

作为首个达到 ×8 流体体积上采样的方法，它也重新划定了神经流体超分辨的实用边界：100³ → 800³（5 亿+ cell）不再是禁区。

## 参见

- [tempoGAN —— 用于流体超分辨的物理 GAN](tempogan-fluid-super-resolution.md) —— 同一 TUM 课题组的前作。Multi-Pass GAN 复用了 tempoGAN 的时间判别器与速度条件生成器，并明确以之为对标基线。tempoGAN 受限于单 3D 网络、倍率封顶 ×4；多通路 GAN 通过分解突破 ×8 屏障。
- [Material Point Method for Snow Simulation](../physics-simulation/material-point-method-snow.md) — Stomakhin et al. (SIGGRAPH 2013): a hybrid Eulerian/Lagrangian continuum solver producing the kind of volumetric physics fields these GANs later learned to super-resolve.
