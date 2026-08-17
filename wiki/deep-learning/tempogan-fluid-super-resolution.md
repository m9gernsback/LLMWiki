# tempoGAN — Physics-Based GANs for Fluid Super-Resolution

> Sources: Xie, Franz, Chu, Thuerey (TU Munich), 2018-08
> Raw: [tempoGAN raw extract](../../raw/deep-learning/2018-08-12-tempogan-fluid-super-resolution.md)

## Overview

tempoGAN (Xie et al., ACM TOG 2018) is a conditional generative adversarial network that performs super-resolution on 3D fluid simulation data — inferring a high-resolution density field from a single low-resolution frame. Its central contribution is a **temporal discriminator** that, in addition to the usual spatial discriminator, forces the generator's per-frame outputs to evolve coherently over time. This makes it the first GAN to synthesize four-dimensional (3D space + time) physics fields. The paper also demonstrates that feeding auxiliary physical quantities (velocity, vorticity) to the generator substantially improves quality, and introduces a physics-aware data augmentation scheme that lets networks with millions of weights train on only a few hundred simulation samples without overfitting.

## Problem Motivation

Turbulent fluid detail is expensive to resolve with discretized Navier-Stokes solvers — capturing fine turbulent structure on human space/time scales quickly becomes computationally infeasible. Prior up-sampling methods (e.g., wavelet turbulence [Kim et al. 2008]) are procedural and only loosely physics-inspired, and crucially require advecting the high-resolution density field across the whole sequence. tempoGAN instead performs an **instantaneous, physically-based interpolation** from a single low-resolution snapshot, with no tracked Lagrangian quantities and no modification of the base solver.

The super-resolution task is inherently **multi-modal**: a single coarse input admits infinitely many valid high-resolution solutions, as long as the output matches the correlated spatial and temporal distributions of the reference. This is precisely why an adversarial (distribution-matching) loss is a better fit than a pixel-wise L2 loss, which would average over the solution space and yield blurry results.

## Adversarial Loss Design

tempoGAN trains three coupled networks: a generator G, a conditional spatial discriminator Ds(x, ·), and an unconditional temporal discriminator Dt. The full loss is:

```
LDt(Dt, G) = − Em[log Dt(ỸA)]                 − En[log(1 − Dt(G̃A(X̃)))]
LDs(Ds, G) = − Em[log Ds(x, y)]                − En[log(1 − Ds(x, G(x)))]
LG(Ds, Dt, G) = − En[log Ds(x, G(x))]
              − En[log Dt(G̃A(X̃))]
              + En,j λj_f ‖Fj(G(x)) − Fj(y)‖²_2
              + λL1 En ‖G(x) − y‖1
```

Three ideas distinguish this from a standard conditional GAN:

### 1. Temporal Discriminator with Advection Alignment

Dt receives **three consecutive frames** as a set, not a single image. The key trick is that the neighboring frames are first **advected** into alignment with the center frame using the coarse velocity field vx before being judged:

- Real set: `ỸA = {A(yt−1, vt−1_x), yt, A(yt+1, −vt+1_x)}`
- Generated set: `G̃A(X̃) = {A(G(xt−1), vt−1_x), G(xt), A(G(xt+1), −vt+1_x)}`

Dt is **unconditional** (it never sees x) — it judges purely whether the three-frame sequence looks like real flow evolution. The advection step is implemented as a differentiable "advection layer" so that gradients from Dt flow back through the warp into G on all three frames simultaneously.

Empirically this advection alignment matters: a non-aligned variant `LD′t` (Eq. 7) improves over an L2 temporal loss but converges slower and reaches lower quality than the full advected `LDt`. The alignment reduces the burden on Dt of having to learn the warp itself.

A naive L2 temporal loss `L2,t = ‖G(xt) − A(G(xt−1), vt−1_x)‖²` (Eq. 5) is explicitly shown to be weak — it is trivially minimized by **driving G(x) towards zero**, producing dark outputs with reduced density.

### 2. Discriminator Feature-Space Loss (with a sign flip)

Instead of the common VGG-feature loss (no suitable pre-trained net exists for 3D flow), tempoGAN constrains the generator using **activations of its own discriminator**:

`Lf = En,j λj_f ‖Fj(G(x)) − Fj(y)‖²_2`

The surprising finding: **negative λf often works better than positive**. The authors' explanation is that, because the conditional GAN is already heavily constrained by x, a negative feature loss pushes G toward outputs that *differ* in feature space from the average reference while remaining indistinguishable in the final output — yielding finer, more realistic detail.

### 3. Two Cooperating Discriminators

The spatial and temporal discriminators target different failure modes: Ds alone produces detailed-but-flickering outputs; Dt alone produces smooth-but-blurry outputs. Together they squeeze the generator toward the intersection of "detailed" and "temporally coherent". Training curves confirm this — adding Dt *lowers* the Ds loss, because the generator can no longer cheat with flickering detail.

## Architecture and Training

- **Generator**: fully convolutional (so it applies to arbitrary input sizes); residual-block variant chosen over U-net for slightly sharper results; nearest-neighbor interpolation (not deconvolution) for the first two up-sampling layers, per [Odena et al. 2016].
- **Discriminators**: four conv layers with leaky ReLU (0.2) + one fully connected output; architecture is described as not very sensitive.
- **Data**: ~20 randomized smoke simulations × 120 frames each; inputs down-sampled by ×4; samples with mean density < 0.02 discarded; 80/20 train/test split.
- **Optimizer**: ADAM (β=0.5), lr 2e-4 decaying to 1/20 in the second half; ~10k iterations typical; no dropout or weight decay needed.
- **Hardware/framework**: GTX 1080 Ti (11 GB), TensorFlow + mantaflow.

### Physics-Aware Data Augmentation

Critical for training networks with millions of weights on only a few hundred samples. Spatial transforms `x̃(p) = x(Ap)` with affine A (translation, uniform scaling in [0.85, 1.15], reflection, rotation in [±90°]) — but **no shearing or non-uniform scaling**, as these violate the NS momentum equation. Three component types are handled differently:

| Type | Example | Transform |
|------|---------|-----------|
| passive | density ρ | direct resample |
| directional | velocity v | `ṽ(p) = A₃₃ v(Ap)` (rotate/flip the vector) |
| derived | vorticity ω | recompute from augmented velocity (mixed derivatives invalidate naive transform) |

Augmentation also enforces **Galilean invariance** by sampling different inertial frames on the fly, rather than by collecting more data.

## Input Fields: Auxiliary Physics Helps

Feeding velocity (and to a lesser extent vorticity) to the generator in addition to density is shown to be crucial — not redundant:

| Generator input | Result after 40k iterations |
|-----------------|------------------------------|
| ρ only | grid artifacts, lacks structure, fails to converge cleanly |
| ρ + v | sharp, detailed, converges earlier |
| ρ + v + ω | marginally better than ρ+v (subtle) |

Only the generator receives v/ω; the discriminators always see only ρ. The authors argue this means smaller, **physics-aware** networks beat larger density-only ones — an important practical lesson that auxiliary physical signals reduce model size and training time. The entangled ρ–v relationship also provides an art-direction knob (see below).

## Art Direction via Entangled Inputs

Because G learns a tight coupling between velocity and detail, modifying the conditional velocity field at inference yields controllable outputs:

- **Scale v by 2** → more detail.
- **Zero out v** → suppresses small-scale detail entirely (the network has learned that turbulence lives in high-velocity regions).
- **Procedural modifications to v** → stylized density features.

Noise fields (à la Mirza & Osindero) are ignored by the trained network; only the physically-correlated velocity channel provides a meaningful steering signal. The feature-loss weight λf offers a second, global (non-spatial) fine-tuning knob.

## Results

- **3D plume**: 64³ → 256³, with detail at least on par with the 256³ reference.
- **Generalization**: a model trained only on down-sampled data applies cleanly to regular (non-down-sampled) simulation inputs, and to scenes with obstacles (e.g., 256×180×180 → 1024×720×720).
- **Recursive application**: applying the network to its own output yields a plausible 8× upsampling, though it tends to amplify features from the first pass.
- **Wavelet turbulence target**: tempoGAN can learn to mimic wavelet-turbulence outputs from a single frame (vs. the original algorithm which requires full high-res temporal advection), though this target is harder — needs 2× the training data.

## Performance

- **Training**: 2D ≈ 14 h on 1 GPU; 3D ≈ 9 days on 2 GPUs. Model quality is largely settled in the first quarter of training; the rest is fine-tuning.
- **Inference**: 136³ output tile from 34³ input ≈ 2.2 s; a full 256³ volume from 64³ ≈ 17.9 s. Tiling uses 3-cell overlap (receptive field is 16 cells across 8 conv layers). For the Fig. 10 example, full-res simulation would take ~31.5 min/frame vs. ~3.9 min for tempoGAN inference.
- **Cost scales linearly** with cell count; fully independent per frame; no tracking information needed — well suited to on-the-fly up-sampling before rendering, with the high-res volume discarded afterward.

## Limitations

- Fixed ×4 up-sampling factor is baked into the network (initial up-sampling layers could be stripped for other factors, but this is unexplored).
- Can be slower than simply advecting a high-res grid for a single step, though that wouldn't add new dynamics and requires a sequential solve over the whole sequence.
- Only buoyant smoke clouds were trained on; obstacle interactions work but larger/other interaction types are untested.
- 9-day 3D training is a one-time cost but makes fine-tuning painful.
- Feature-loss weights are data-dependent (different settings for simulation vs. wavelet-turbulence data).

## Significance

tempoGAN is a landmark for **physics-based deep learning**: it shows that adversarial losses can be shaped to respect physical structure (here, transport phenomena and Galilean invariance), that learned discriminators beat hand-crafted temporal losses, and that feeding auxiliary physical fields to a generator is more efficient than scaling up network capacity. The temporal discriminator pattern — a second adversary judging *sequences* rather than *frames* — generalizes beyond fluids to any setting where per-frame outputs must be temporally coherent.

## See Also

- [The Transformer Architecture](transformer-architecture.md) — another foundational deep-learning architecture; tempoGAN predates and does not use attention, but both illustrate how architectural choices (here, the dual-discriminator GAN) are driven by the structure of the target problem.
- [Multi-Pass GAN — Divide-and-Conquer for Large-Factor Volumetric Super-Resolution](multipass-gan-fluid-super-resolution.md) — the direct successor from the same TUM group (Werhahn et al., 2019). Extends tempoGAN's temporal discriminator + velocity-conditioned generator with a two-pass XY/YZ slice decomposition that reaches ×8 volumetric up-sampling where tempoGAN was capped at ×4, and swaps in WGAN-GP for stable progressive growing.
- [Material Point Method for Snow Simulation](../physics-simulation/material-point-method-snow.md) — Stomakhin et al. (SIGGRAPH 2013), the foundational hybrid Eulerian/Lagrangian solver that produces the kind of physics fields tempoGAN later learned to super-resolve.

---

# tempoGAN — 基于物理的 GAN 用于流体超分辨率（中文版）

> Sources: Xie, Franz, Chu, Thuerey（慕尼黑工业大学），2018-08
> Raw: [tempoGAN 原文摘录](../../raw/deep-learning/2018-08-12-tempogan-fluid-super-resolution.md)

## 概述

tempoGAN（Xie 等，ACM TOG 2018）是一种条件生成对抗网络，用于对 3D 流体模拟数据进行超分辨率——从单帧低分辨率数据推断出高分辨率密度场。其核心贡献是引入了一个**时间判别器（temporal discriminator）**，在常规的空间判别器之外，强制生成器的逐帧输出在时间上连贯演化。这使其成为首个合成四维（3D 空间 + 时间）物理场的 GAN。论文还表明，向生成器输入辅助物理量（速度、涡度）能显著提升质量，并提出了一种物理感知的数据增强方案，使具有数百万权重的网络仅在几百个仿真样本上训练而不过拟合。

## 问题动机

湍流细节用离散化 Navier-Stokes 求解器来解析代价极高——在人类尺度的空间/时间上捕捉精细湍流结构很快就会变得计算不可行。此前的上采样方法（如小波湍流 [Kim et al. 2008]）是过程式的，仅松散地受物理启发，而且关键的是需要对高分辨率密度场进行整个序列的平流（advection）。tempoGAN 相反执行一种**瞬时的、基于物理的插值**，从单个低分辨率快照出发，无需跟踪任何拉格朗日量，也不修改基础求解器。

超分辨率任务本质上是**多模态的**：单个粗分辨率输入对应无穷多个有效的高分辨率解，只要输出匹配参考数据的关联空间与时间分布即可。这正是为什么对抗（分布匹配）损失比逐像素 L2 损失更合适——后者会在解空间上取平均，产生模糊结果。

## 对抗损失设计

tempoGAN 训练三个耦合网络：生成器 G、条件空间判别器 Ds(x, ·)、以及无条件时间判别器 Dt。完整损失如下：

```
LDt(Dt, G) = − Em[log Dt(ỸA)]                 − En[log(1 − Dt(G̃A(X̃)))]
LDs(Ds, G) = − Em[log Ds(x, y)]                − En[log(1 − Ds(x, G(x)))]
LG(Ds, Dt, G) = − En[log Ds(x, G(x))]
              − En[log Dt(G̃A(X̃))]
              + En,j λj_f ‖Fj(G(x)) − Fj(y)‖²_2
              + λL1 En ‖G(x) − y‖1
```

与标准条件 GAN 相比，本文有三个不同之处：

### 1. 带平流对齐的时间判别器

Dt 接收**连续三帧**作为一组，而非单张图像。关键技巧在于：相邻帧在被判别之前，会先使用粗速度场 vx **平流（advect）** 到与中心帧对齐的位置：

- 真实集：`ỸA = {A(yt−1, vt−1_x), yt, A(yt+1, −vt+1_x)}`
- 生成集：`G̃A(X̃) = {A(G(xt−1), vt−1_x), G(xt), A(G(xt+1), −vt+1_x)}`

Dt 是**无条件的**（它从不看到 x）——它仅判断三帧序列看起来是否像真实的流动演化。平流步骤被实现为一个可微的"平流层"，使 Dt 的梯度能通过 warp 反向传播到 G 的三帧上。

经验上这个平流对齐很重要：不对齐的变体 `LD′t`（式 7）比 L2 时间损失好，但收敛更慢且质量低于完整的带平流 `LDt`。对齐减轻了 Dt 自学 warp 的负担。

朴素的 L2 时间损失 `L2,t = ‖G(xt) − A(G(xt−1), vt−1_x)‖²`（式 5）被明确证明是弱的——它可以通过**把 G(x) 推向零**来轻易最小化，产生密度降低的暗淡输出。

### 2. 判别器特征空间损失（带符号翻转）

由于 3D 流体没有合适的预训练网络（如 VGG 不可用），tempoGAN 改用**自身判别器的激活**来约束生成器：

`Lf = En,j λj_f ‖Fj(G(x)) − Fj(y)‖²_2`

令人惊讶的发现：**负的 λf 往往比正的效果更好**。作者的解释是：由于条件 GAN 已被 x 强约束，负特征损失推动 G 朝向在特征空间上与平均参考*不同*、但在最终输出上仍不可区分的结果——从而产生更精细、更真实的细节。

### 3. 两个合作的判别器

空间与时间判别器针对不同的失败模式：单独的 Ds 产生细节丰富但闪烁的输出；单独的 Dt 产生平滑但模糊的输出。两者共同把生成器挤向"细节丰富"与"时间连贯"的交集。训练曲线证实了这一点——加入 Dt *降低*了 Ds 的损失，因为生成器再也不能靠闪烁的细节取巧。

## 架构与训练

- **生成器**：全卷积（可应用于任意输入尺寸）；选择基于残差块的变体而非 U-net，因结果略锐利；按 [Odena et al. 2016]，前两层上采样使用最近邻插值（而非反卷积）。
- **判别器**：四个卷积层 + leaky ReLU（0.2）+ 一个全连接输出；架构敏感性不高。
- **数据**：约 20 个随机化烟雾仿真 × 每个含 120 帧；输入下采样 ×4；平均密度低于 0.02 的样本被丢弃；80/20 训练/测试划分。
- **优化器**：ADAM（β=0.5），学习率 2e-4，在下半段衰减到 1/20；典型约 10k 次迭代；无需 dropout 或权重衰减。
- **硬件/框架**：GTX 1080 Ti（11 GB）、TensorFlow + mantaflow。

### 物理感知的数据增强

对于在仅几百个样本上训练数百万权重网络至关重要。空间变换 `x̃(p) = x(Ap)`，A 为仿射矩阵（平移、[0.85, 1.15] 区间内的统一缩放、反射、[±90°] 旋转）——但**不做剪切或非统一缩放**，因为它们违反 NS 动量方程。三类分量处理方式不同：

| 类型 | 示例 | 变换方式 |
|------|---------|-----------|
| 被动型（passive） | 密度 ρ | 直接重采样 |
| 方向型（directional） | 速度 v | `ṽ(p) = A₃₃ v(Ap)`（旋转/翻转矢量） |
| 派生型（derived） | 涡度 ω | 从增强后的速度重新计算（混合导数使朴素变换失效） |

增强还在飞行中通过采样不同惯性系来强制**伽利略不变性**，而非靠收集更多数据。

## 输入场：辅助物理量有帮助

向生成器输入速度（及较小程度上的涡度）被证明是关键的——并非冗余：

| 生成器输入 | 40k 次迭代后结果 |
|-----------------|------------------------------|
| 仅 ρ | 网格伪影、缺乏结构、无法干净收敛 |
| ρ + v | 锐利、细节丰富、更早收敛 |
| ρ + v + ω | 比 ρ+v 略好（细微） |

只有生成器接收 v/ω；判别器始终只看 ρ。作者论证这意味着更小的、**物理感知的**网络胜过更大的仅密度网络——这是一个重要的实践教训：辅助物理信号减少了模型规模和训练时间。ρ–v 的纠缠关系也提供了一个艺术指导旋钮（见下文）。

## 通过纠缠输入进行艺术指导

由于 G 学到了速度与细节之间的紧密耦合，在推理时修改条件速度场可产生可控输出：

- **v 缩放 2 倍** → 更多细节。
- **v 置零** → 完全抑制小尺度细节（网络学到了湍流存在于高速度区域）。
- **对 v 做过程式修改** → 风格化的密度特征。

噪声场（à la Mirza & Osindero）会被训练好的网络忽略；只有物理相关的速度通道提供有意义的转向信号。特征损失权重 λf 提供第二个、全局（非空间）的微调旋钮。

## 结果

- **3D 烟羽**：64³ → 256³，细节至少与 256³ 参考相当。
- **泛化能力**：仅在降采样数据上训练的模型能干净地应用到常规（非降采样）仿真输入上，以及带障碍物的场景（如 256×180×180 → 1024×720×720）。
- **递归应用**：将网络应用于自身输出可产生合理的 8× 上采样，但倾向于放大第一遍产生的特征。
- **小波湍流目标**：tempoGAN 能从单帧学习模仿小波湍流输出（原算法需完整的高分辨率时间平流），但该目标更难——需要 2 倍训练数据。

## 性能

- **训练**：2D 约 14 小时（1 GPU）；3D 约 9 天（2 GPU）。模型质量在训练的前四分之一已基本定型，其余为微调。
- **推理**：从 34³ 输入生成 136³ 输出块约 2.2 秒；从 64³ 生成完整 256³ 体数据约 17.9 秒。分块使用 3 单元重叠（8 卷积层中感受野为 16 单元）。对图 10 的例子，全分辨率仿真约 31.5 分钟/帧，而 tempoGAN 推理约 3.9 分钟。
- **代价随单元数线性增长**；逐帧完全独立；无需跟踪信息——非常适合在渲染前即时上采样，之后丢弃高分辨率体数据。

## 局限性

- 固定的 ×4 上采样因子被写入网络（初始上采样层可剥离以适配其他因子，但未探索）。
- 对单步而言可能比直接平流高分辨率网格更慢，但后者不会增加新动力学且需要对整个序列进行顺序求解。
- 仅训练了浮力烟雾云；障碍物交互可用但更大/其他交互类型未测试。
- 9 天的 3D 训练是一次性代价，但使微调痛苦。
- 特征损失权重与数据相关（仿真数据与小波湍流数据使用不同设置）。

## 意义

tempoGAN 是**基于物理的深度学习**的一个里程碑：它表明对抗损失可以被塑形以尊重物理结构（此处为输运现象和伽利略不变性），学习到的判别器胜过手工设计的时间损失，且向生成器输入辅助物理场比扩大网络容量更高效。时间判别器模式——一个判断*序列*而非*帧*的第二个对手——可推广到任何需要逐帧输出在时间上连贯的场景。

## 参见

- [Transformer 架构](transformer-architecture.md) — 另一个基础深度学习架构；tempoGAN 早于并未使用注意力，但两者都说明架构选择（此处为双判别器 GAN）如何由目标问题的结构驱动。
- [多遍 GAN — 分治法用于大倍率体超分辨率](multipass-gan-fluid-super-resolution.md) — 同一 TUM 团队的直接后续工作（Werhahn 等，2019）。用 XY/YZ 切片分解的两遍方案扩展了 tempoGAN 的时间判别器 + 速度条件生成器，在 tempoGAN 被限制为 ×4 的地方达到 ×8 体上采样，并用 WGAN-GP 替换以实现稳定的渐进式增长。
- [雪仿真的物质点方法](../physics-simulation/material-point-method-snow.md) — Stomakhin 等（SIGGRAPH 2013），混合欧拉/拉格朗日求解器的基础，tempoGAN 后来学习超分辨率的正是此类物理场。
