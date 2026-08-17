# NeuS — Learning Neural Implicit Surfaces by Volume Rendering

> Sources: Wang, Liu, Liu, Theobalt, Komura, Wang (HKU / MPI für Informatik / Texas A&M), 2021-06 (NeurIPS 2021)
> Raw: [../../raw/real-time-rendering/2021-06-neus-neural-implicit-surfaces.md](../../raw/real-time-rendering/2021-06-neus-neural-implicit-surfaces.md)
> Updated: 2026-07-22

## Overview

NeuS (Wang et al., NeurIPS 2021) is the bridge between [NeRF](nerf-neural-radiance-fields.md)'s robust volume rendering and clean surface geometry. NeRF learns a **density field**; thresholding it for a mesh gives noisy, biased surfaces because density carries no surface constraint. Prior surface-rendering methods (IDR/DVR) give clean surfaces but need object masks and get stuck on occlusions and thin structures. NeuS represents geometry as a **signed distance function** `f(x)` — the surface is the zero level-set — and renders it with volume rendering, so it inherits NeRF's optimization robustness *and* produces a clean, Marching-Cubes-extractable mesh, **without masks**. The core contribution is a principled way to turn an SDF into a density for volume rendering such that the resulting weight along a ray is **unbiased** (peaks exactly at the surface) and **occlusion-aware** — the naive conversion is biased, placing the surface slightly off. In the [mesh-reconstruction taxonomy](mesh-reconstruction-from-images-overview.md), NeuS is exactly the "NeuS/VolSDF" improvement noted for the implicit-field route: it makes NeRF-style capture yield reconstruction-grade geometry.

## The problem it fixes

- **NeRF:** volume rendering over a density σ(x) is robust to complex geometry, but the extracted isosurface is noisy — density has no notion of "surface."
- **IDR / DVR (surface rendering):** clean SDF surfaces, but require foreground masks, and their single-surface ray assumption makes them fail on self-occlusion and thin parts.

NeuS wants both: SDF geometry (clean, meaningful zero level-set) rendered by *volume* rendering (robust, mask-free). The obstacle is how to define the rendering density from the SDF.

## S-density: from SDF to a rendering weight

Map the SDF through a logistic function. Let `Φ_s(x) = (1+e^{−sx})⁻¹` (a sigmoid); its derivative is the **S-density**

    φ_s(x) = Φ'_s(x) = s·e^{−sx} / (1+e^{−sx})².

φ_s is a bump centered at the surface (`f=0`) with standard deviation `1/s`. **s is trainable and grows during training**, so the bump sharpens onto the surface as the geometry converges — a built-in coarse-to-fine schedule.

## Why the naive conversion is biased, and NeuS's fix

The obvious thing — set density `σ(t)=φ_s(f(p(t)))` and use NeRF's transmittance — is occlusion-aware but **biased**: the ray weight `w(t)=T(t)σ(t)` peaks *before* the ray reaches `f=0`, so the recovered surface is systematically offset. This is the paper's central diagnosis.

NeuS instead derives an **opaque density** `ρ(t)` so that `w(t)=T(t)ρ(t)` is unbiased to first order. For a locally planar surface the correctly normalized weight is `w(t)=|cos θ|·φ_s(f(p(t)))` (θ = angle between view ray and surface normal); combining with `T(t)ρ(t) = −dT/dt` gives

    ρ(t) = −(dΦ_s/dt)(f(p(t))) / Φ_s(f(p(t))),   clipped to max(·,0) for multiple surfaces.

**Theorem 1 (first-order unbiasedness):** under a local planar approximation, `w(t)` attains its maximum exactly where `f(p(t))=0`. The discretized opacity is elegantly just a normalized difference of sigmoids:

    α_i = max( (Φ_s(f(p(t_i))) − Φ_s(f(p(t_{i+1})))) / Φ_s(f(p(t_i))), 0 ),

then composited exactly like NeRF: `Ĉ = Σ_i T_i α_i c_i`, `T_i = ∏_{j<i}(1−α_j)`. The ablation confirms both properties matter: naive weight → Chamfer 1.49, unbiased-but-not-occlusion-aware → 4.45 (worse!), full model → 0.59.

## Architecture and training

- **SDF MLP:** 8×256, Softplus, skip at layer 4, positional encoding on position. **Color MLP:** 4×256, fed position, view direction, the **SDF normal** `n=∇f` (autodiff), and the SDF feature.
- **Loss** `L = L_color + λ·L_reg + β·L_mask`:
  - `L_color`: L1 on rendered vs GT pixels.
  - `L_reg` (**Eikonal**): `mean((‖∇f‖−1)²)` — forces `f` to be a *true* SDF. Ablation: without it the Chamfer is similar but the SDF error (MAE) blows up from 0.93 to ~44–89, i.e. the level-set is fine but the field is meaningless — Eikonal + geometric init are what make it a valid distance function.
  - `L_mask`: optional BCE on accumulated opacity when masks are available.
- **Single network** (unlike NeRF's coarse+fine). Adam, lr warmup→5e-4→cosine 2.5e-5, 300k iters, ~14–16 h on one RTX 2080Ti, 512 rays/batch. Mask-free scenes add a NeRF++ background.
- **Mesh** = Marching Cubes on the zero level-set of the learned SDF.

## Results

On DTU (Chamfer distance ↓), NeuS reconstructs high-fidelity surfaces **without masks**, with a mean around **0.84**, better than NeRF (~1.02) and competitive with UNISURF (~0.84), and markedly better on complex/occluded/thin geometry (e.g. Scan 24: 0.81 vs NeRF 1.32). Also evaluated on BlendedMVS. The qualitative wins are on thin structures and abrupt depth changes where IDR/NeRF fail.

## Limitations

- **Textureless regions** degrade (rendering ambiguity without texture cues).
- **Single global sharpness** `1/s` for the whole scene; spatially-varying variance left as future work.
- ~14–16 h/scene compute.
- Mask-free setting needs a separate NeRF++ background model.

## See Also

- [NeRF — Neural Radiance Fields for View Synthesis](nerf-neural-radiance-fields.md) — the volume-rendering framework NeuS adopts; NeuS keeps NeRF's compositing but swaps the density field for an unbiased density-from-SDF so the surface is clean.
- [3D Gaussian Splatting for Real-Time Radiance Field Rendering](3d-gaussian-splatting.md) — the speed-optimized radiance-field sibling; where 3DGS leaves clean-mesh extraction to post-processing, NeuS bakes clean geometry into the representation itself.
- [DeepSDF — Learning Continuous SDFs for Shape Representation](../deep-learning/deep-sdf.md) — the SDF representation NeuS renders; DeepSDF learns SDFs from 3D supervision, NeuS learns them from images via volume rendering + the Eikonal constraint.
- [Mesh Reconstruction from Images — Four Representation Routes](mesh-reconstruction-from-images-overview.md) — NeuS is the "clean-surface fix" for the implicit-field route (NeuS/VolSDF) in this taxonomy.
- [nvdiffrast — Modular Primitives for High-Performance Differentiable Rendering](nvdiffrast-modular-differentiable-rendering.md) & [Large Steps in Inverse Rendering of Geometry](large-steps-inverse-rendering.md) — the explicit-mesh alternative for image-to-geometry; NeuS gets topology for free from the level-set, whereas the mesh route fixes topology via a seed mesh.

---

# 中文版本

# NeuS —— 通过体渲染学习神经隐式表面

> 来源：Wang、Liu、Liu、Theobalt、Komura、Wang（港大 / MPI 信息学研究所 / 德州农工），2021-06（NeurIPS 2021）
> 原始资料：[../../raw/real-time-rendering/2021-06-neus-neural-implicit-surfaces.md](../../raw/real-time-rendering/2021-06-neus-neural-implicit-surfaces.md)

## 概述

NeuS（Wang 等，NeurIPS 2021）是连接 [NeRF](nerf-neural-radiance-fields.md) 鲁棒体渲染与干净表面几何之间的桥梁。NeRF 学的是**密度场**；对其阈值化提网格会得到噪声、有偏的表面，因为密度不含表面约束。此前的表面渲染方法（IDR/DVR）能给出干净表面，但需要物体掩膜，且在遮挡与薄结构上会卡住。NeuS 把几何表示为**有符号距离函数** `f(x)`——表面即零等值面——并用体渲染来渲染它，于是既继承 NeRF 的优化鲁棒性，又能产出干净、可 Marching Cubes 提取的网格，*且无需掩膜*。核心贡献是把 SDF 转成体渲染密度的一种有原则的方式，使沿射线的权重**无偏**（恰好在表面处取峰）且**遮挡感知**——朴素转换是有偏的，会把表面放偏一点。在[Mesh 重建分类](mesh-reconstruction-from-images-overview.md)中，NeuS 正是隐式场路线所提到的"NeuS/VolSDF"改进：它让 NeRF 式采集产出重建级几何。

## 它修复的问题

- **NeRF：** 对密度 σ(x) 做体渲染对复杂几何鲁棒，但提取的等值面有噪声——密度没有"表面"概念。
- **IDR / DVR（表面渲染）：** 干净的 SDF 表面，但需要前景掩膜，且其单表面射线假设导致在自遮挡与薄部件上失败。

NeuS 想两者兼得：SDF 几何（干净、有意义的零等值面）由*体*渲染（鲁棒、免掩膜）来渲染。障碍在于如何由 SDF 定义渲染密度。

## S-density：从 SDF 到渲染权重

把 SDF 过一个 logistic 函数。令 `Φ_s(x) = (1+e^{−sx})⁻¹`（sigmoid）；其导数是 **S-density**

    φ_s(x) = Φ'_s(x) = s·e^{−sx} / (1+e^{−sx})²。

φ_s 是一个中心在表面（`f=0`）、标准差为 `1/s` 的凸包。**s 可训练且在训练中增大**，因此随几何收敛，凸包逐渐收窄到表面上——内建的由粗到细调度。

## 为什么朴素转换有偏，以及 NeuS 的修复

最直接的做法——令密度 `σ(t)=φ_s(f(p(t)))` 并用 NeRF 的透射率——是遮挡感知但**有偏**：射线权重 `w(t)=T(t)σ(t)` 在射线到达 `f=0` *之前*就取峰，故恢复的表面系统性偏移。这是本文的核心诊断。

NeuS 转而推导一个**不透明密度** `ρ(t)`，使 `w(t)=T(t)ρ(t)` 一阶无偏。对局部平面表面，正确归一化的权重是 `w(t)=|cos θ|·φ_s(f(p(t)))`（θ = 视线与表面法线夹角）；结合 `T(t)ρ(t) = −dT/dt` 得

    ρ(t) = −(dΦ_s/dt)(f(p(t))) / Φ_s(f(p(t))),   多表面时截断为 max(·,0)。

**定理 1（一阶无偏）：** 在局部平面近似下，`w(t)` 恰在 `f(p(t))=0` 处取最大值。离散不透明度优雅地就是归一化的 sigmoid 之差：

    α_i = max( (Φ_s(f(p(t_i))) − Φ_s(f(p(t_{i+1})))) / Φ_s(f(p(t_i))), 0 ),

再像 NeRF 一样合成：`Ĉ = Σ_i T_i α_i c_i`，`T_i = ∏_{j<i}(1−α_j)`。消融确认两个性质都重要：朴素权重 → Chamfer 1.49，无偏但非遮挡感知 → 4.45（更差！），完整模型 → 0.59。

## 架构与训练

- **SDF MLP：** 8×256，Softplus，第 4 层跳连，位置上做位置编码。**颜色 MLP：** 4×256，输入位置、视角方向、**SDF 法线** `n=∇f`（autodiff）与 SDF 特征。
- **损失** `L = L_color + λ·L_reg + β·L_mask`：
  - `L_color`：渲染与 GT 像素的 L1。
  - `L_reg`（**Eikonal**）：`mean((‖∇f‖−1)²)`——迫使 `f` 成为*真正的* SDF。消融：去掉它 Chamfer 相近但 SDF 误差（MAE）从 0.93 暴涨到约 44–89，即等值面尚可但场本身无意义——Eikonal + 几何初始化才使它成为有效的距离函数。
  - `L_mask`：有掩膜时对累积不透明度做可选 BCE。
- **单网络**（不同于 NeRF 的粗+细）。Adam，lr 预热→5e-4→cosine 2.5e-5，300k 迭代，单块 RTX 2080Ti 约 14–16 小时，512 射线/批。免掩膜场景加一个 NeRF++ 背景。
- **网格** = 在学到的 SDF 零等值面上做 Marching Cubes。

## 结果

在 DTU 上（Chamfer 距离 ↓），NeuS **无需掩膜**即可重建高保真表面，均值约 **0.84**，优于 NeRF（约 1.02），与 UNISURF（约 0.84）相当，并在复杂/遮挡/薄几何上明显更好（如 Scan 24：0.81 vs NeRF 1.32）。也在 BlendedMVS 上评测。定性优势体现在 IDR/NeRF 失败的薄结构与陡峭深度变化处。

## 局限

- **无纹理区域**退化（无纹理线索时的渲染歧义）。
- 整个场景**单一全局锐度** `1/s`；空间变化方差留作未来工作。
- 每场景约 14–16 小时计算。
- 免掩膜设置需要单独的 NeRF++ 背景模型。

## 参见

- [NeRF —— 用于视图合成的神经辐射场](nerf-neural-radiance-fields.md) —— NeuS 采用的体渲染框架；NeuS 保留 NeRF 的合成，但把密度场换成无偏的"SDF→密度"，使表面干净。
- [3D Gaussian Splatting（实时辐射场渲染）](3d-gaussian-splatting.md) —— 面向速度优化的辐射场同类；3DGS 把干净网格提取留给后处理，而 NeuS 把干净几何直接烘进表示本身。
- [DeepSDF — 学习用于形状表示的连续 SDF](../deep-learning/deep-sdf.md) —— NeuS 所渲染的 SDF 表示；DeepSDF 从 3D 监督学 SDF，NeuS 则通过体渲染 + Eikonal 约束从图像学 SDF。
- [基于图像的 Mesh 重建 —— 四条表示路线](mesh-reconstruction-from-images-overview.md) —— NeuS 是本分类中隐式场路线的"干净表面修复"（NeuS/VolSDF）。
- [nvdiffrast](nvdiffrast-modular-differentiable-rendering.md) 与 [几何逆向渲染中的大步长（Large Steps）](large-steps-inverse-rendering.md) —— 图像到几何的显式网格替代方案；NeuS 从等值面免费获得拓扑，而网格路线通过种子网格固定拓扑。
