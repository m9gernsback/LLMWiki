# GI from Local Radiance Transfer

> Sources: 橙子 (Orange), 2023
> Raw: [GI from Local Radiance Transfer — A Fully Dynamic Real-Time GI Suitable for Mobile at 0.5ms](../../raw/real-time-rendering/2023-08-29-gi-local-radiance-transfer-mobile.md)
> Updated: 2026-05-15

## Overview

Local Radiance Transfer is a real-time Global Illumination algorithm designed for mobile GPUs, achieving fully dynamic GI in 0.5ms on a Snapdragon 835. It belongs to the transfer-based school of GI algorithms (alongside LPV), but overcomes LPV's limitations by introducing Local Transfer Matrices encoded in spherical harmonics. The core innovation is that the entire pipeline — from scene representation to light propagation — uses only cache-friendly neighbor access with zero ray tracing, making it uniquely suited to bandwidth-constrained mobile hardware.

## Motivation: Why Mobile GI Is Hard

Mobile GPUs have competitive raw compute (Adreno 740 at 3.68 TFLOPS exceeds PS4's 1.84 TFLOPS) but are severely bandwidth-limited. High bandwidth causes thermal throttling, preventing sustained clock speeds. This makes tracing-based GI algorithms (Lumen, Surfel GI, SDF DDGI, VXGI) impractical on mobile due to their random memory access patterns. Precomputed methods (PRT, lightmaps) avoid the bandwidth problem but require baking and cannot handle fully dynamic scenes.

The key design constraint: **avoid all random/scattered memory access. Only use neighbor-access patterns.**

## The Two Components of GI Quality

The author argues GI contributes two visually distinct effects, and both are essential:

1. **Occlusion** (especially sky-light occlusion) — makes the scene feel grounded and solid. Without it, images look flat.
2. **Color Bleeding** (bounce light) — adds indirect color and warmth. Without it, images look gloomy.

Many mobile GI approaches sacrifice occlusion for performance, producing only bounce. The author contends this is counterproductive — occlusion costs roughly 1/3 of bounce computation but contributes more to perceived quality.

## Algorithm Architecture

### Local Transfer Matrices

The core data structure. For each probe in a 3D grid, a Local Transfer Matrix encodes how light bounces and is occluded within a small local sphere (~1m radius). Represented using 2nd-order spherical harmonics (SH2 = float4), the matrix captures:

- **SH_BaseColor** — diffuse color of the local region
- **SH_LocalVisibility** — local occlusion information

Critical property: the matrix is **non-zero only near geometry** and zero in empty space. This enables:
- Construction from only 26 adjacent voxel neighbors — no tracing
- Extreme cache locality in both construction and transfer
- Massive compression due to sparsity
- Fully real-time CPU construction (no baking)

This distinguishes it from PRT, where probes are globally dependent (slow baking, static scenes).

### Global Visibility Transfer

Local visibility is propagated to global visibility through iterative Bloom-like convolution on the probe grid. Each frame, each probe reads only its 26 neighbors' visibility (SH) and updates its own. Over time, local occlusion spreads across the scene, producing physically plausible global sky-light occlusion.

- No tracing — only neighbor reads
- Directional (SH-encoded, not scalar AO)
- Arbitrarily subdivisible across frames for performance budgeting

### Global Radiance Transfer

Light propagation follows the same Bloom-like pattern. Each probe gathers incoming light from neighbors, masks it with local visibility via SH Triple Product, and applies the Local Transfer Matrix for local reflection:

```
foreach probe {
    InComingLight = inject direct/mesh/local lights
    for(neighbor in 26 directions)
        InComingLight += Trpd(neighborSH, -neighborViSH)
    InComingLight = Trpd(InComingLight, probeViSH)
    probeSH = InComingLight * LocalTransferMatrix
}
```

The full 26-neighbor gather is split across 3 frames using tetrahedral patterns (4 neighbors/frame) with dithering, dramatically reducing per-frame cost.

### Infinite Bounces via Neumann Series

Local infinite bounces are computed analytically from the transfer matrix T:

> InfBoundT = (I - T)^(-1) - I

This collapses the infinite series T + T² + T³ + ... into a single matrix inversion, giving infinite local bounces in one matrix multiply.

### Emissive GI

The transfer matrix formulation naturally handles emissive surfaces: setting diffuse reflectance > 1 makes the local space emit energy, requiring no special-case code.

## Scene Management (CPU Side)

### Grid and Trunks

The scene is spatially divided into a grid of "Trunks." Each Trunk contains:
- A GI Primitive list (objects within its bounds)
- Adjacent Trunk pointers for fast neighbor lookup
- A dirty-flag cache (invalidated when primitives change)

Each Trunk holds 8×8×8 probes on mobile.

### GI Primitive Data Types

Three per-object representations, any one sufficient for GI:

| Type | Description | Notes |
|------|-------------|-------|
| **Color SDF** | Per-object local SDF + coarse voxelized color | ~8KB/object; also used in SDF DDGI |
| **Height Field** | Terrain height map + low-res base color | For landscape geometry |
| **Precomputed Local Transfer Matrix** | Offline-built higher-precision version | Uses tracing offline (tiny range); linearly composable at runtime |

### Probe Construction

Each probe queries its 26 neighbors and the Trunk's GI Primitive list. For Color SDF / Height Field data, this is a fast voxelization step. For precomputed matrices, it's a direct lookup. All access is positional (known coordinates into known data structures) — no tracing.

## Screen Space Gather

A low-resolution screen-space pass (25% of render resolution) samples the 3D probe volume. RGB stores bounce light; alpha stores sky-light occlusion. The basepass simply reads this buffer, minimizing volume texture bandwidth.

## Spherical Harmonics Practical Notes

The author provides practical SH guidance:
- Think of SH as a compressed cubemap
- SH coefficient 0 ≈ total energy; remaining coefficients encode directional distribution
- **Addition**: component-wise add
- **Multiplication** (Triple Product): `dot(A,B)` for coeff 0; cross terms scaled by 0.28209479
- **Integration**: `SH[0] × 2√π`
- **Rotation** of transfer matrices via Wigner D-matrices: B' = D^T(R) · B · D(R). Clean for SH2; much harder for SH3.

## Performance and Limitations

| Platform | Cost |
|----------|------|
| Snapdragon 835 (mobile) | 0.5ms |
| GTX 1060 (PC) | ~0.06ms |

**Strengths**: fully dynamic (no baking), infinite bounces, complete GI (occlusion + bounce), zero tracing, cache-friendly throughout.

**Limitations**: light leaking at spatial boundaries (mitigated by local/global visibility but not eliminated); low-frequency diffuse GI (acceptable, supplementable with SSGI for high-frequency detail); spatial resolution tied to probe grid density.

## Cellular Automata Connection

The algorithm is fundamentally a cellular automaton — each probe's state depends only on its neighbors. Early prototypes exhibited wave interference patterns, connecting to physical wave propagation. The author credits Stephen Wolfram's "A New Kind of Science" as conceptual inspiration.

---

# 局部辐射传输全局光照（中文版）

> 来源：橙子 (Orange), 2023
> 原文：[GI from Local Radiance Transfer — A Fully Dynamic Real-Time GI Suitable for Mobile at 0.5ms](../../raw/real-time-rendering/2023-08-29-gi-local-radiance-transfer-mobile.md)
> 更新于：2026-05-15

## 概述

局部辐射传输（Local Radiance Transfer）是一种为移动端 GPU 设计的实时全局光照（GI）算法，可在骁龙 835 上以 0.5ms 实现完全动态的 GI。它属于基于传输（transfer-based）的 GI 算法流派（与 LPV 同源），但通过引入以球谐函数编码的**局部传输矩阵（Local Transfer Matrices）**，克服了 LPV 的局限。其核心创新在于：整条管线——从场景表示到光照传播——全部仅使用对缓存友好的邻居访问，零光线追踪，因此尤其适合带宽受限的移动硬件。

## 动机：移动端 GI 为何困难

移动端 GPU 拥有可观的原始算力（Adreno 740 的 3.68 TFLOPS 超过 PS4 的 1.84 TFLOPS），但带宽严重受限。高带宽会引发热降频，导致无法维持高时钟频率。这使得基于追踪的 GI 算法（Lumen、Surfel GI、SDF DDGI、VXGI）因其随机内存访问模式而在移动端难以实用。预计算方法（PRT、光照贴图）虽避开了带宽问题，但需要烘焙且无法处理完全动态的场景。

关键设计约束：**避免一切随机/散乱内存访问，只使用邻居访问模式。**

## GI 质量的两个组成部分

作者认为 GI 贡献了两种视觉上截然不同的效果，二者缺一不可：

1. **遮蔽（Occlusion）**（尤其是天光遮蔽）——使场景有扎实的落地感。缺失时画面会显得平。
2. **颜色渗透（Color Bleeding）**（反弹光）——增添间接色彩与暖意。缺失时画面会显得阴沉。

许多移动端 GI 方案为性能牺牲了遮蔽，只保留反弹。作者认为这是适得其反的——遮蔽的计算成本约为反弹的 1/3，但对感知质量的贡献更大。

## 算法架构

### 局部传输矩阵（Local Transfer Matrices）

核心数据结构。对 3D 网格中的每个探针（probe），一个局部传输矩阵编码了光照在一个小型局部球体（约 1m 半径）内如何反弹与遮蔽。使用二阶球谐函数（SH2 = float4）表示，该矩阵刻画了：

- **SH_BaseColor** —— 局部区域的漫反射颜色
- **SH_LocalVisibility** —— 局部遮蔽信息

关键特性：该矩阵**仅在几何体附近非零**，在空旷空间中为零。这带来了：
- 仅由 26 个相邻体素邻居即可构建——无需追踪
- 构建与传输过程中极佳的缓存局部性
- 因稀疏性带来的大幅压缩
- 完全实时的 CPU 构建（无需烘焙）

这一点将其与 PRT 区分开来——在 PRT 中探针之间是全局依赖的（烘焙慢、场景静态）。

### 全局可见性传输（Global Visibility Transfer）

局部可见性通过在探针网格上进行迭代式的、类似 Bloom 的卷积，传播为全局可见性。每帧每个探针只读取其 26 个邻居的可见性（SH）并更新自身。随时间推移，局部遮蔽在场景中扩散开来，产生物理上合理的全局天光遮蔽。

- 无追踪——仅邻居读取
- 有方向性（SH 编码，而非标量 AO）
- 可按帧任意细分，以进行性能预算分配

### 全局辐射传输（Global Radiance Transfer）

光照传播遵循同样的类 Bloom 模式。每个探针从邻居收集入射光，通过 SH 三重积（Triple Product）以局部可见性进行遮罩，再应用局部传输矩阵进行局部反射：

```
foreach probe {
    InComingLight = inject direct/mesh/local lights
    for(neighbor in 26 directions)
        InComingLight += Trpd(neighborSH, -neighborViSH)
    InComingLight = Trpd(InComingLight, probeViSH)
    probeSH = InComingLight * LocalTransferMatrix
}
```

完整的 26 邻居收集使用四面体模式（每帧 4 个邻居）配合抖动（dithering），被拆分到 3 帧中执行，从而大幅降低每帧成本。

### 通过 Neumann 级数实现无限次反弹

局部无限次反弹由传输矩阵 T 解析地计算：

> InfBoundT = (I - T)^(-1) - I

这将无限级数 T + T² + T³ + … 折叠为一次矩阵求逆，仅用一次矩阵乘法即可获得无限次局部反弹。

### 自发光 GI（Emissive GI）

传输矩阵的表述天然支持自发光表面：将漫反射率设为大于 1，即可让局部空间发射能量，无需任何特殊处理代码。

## 场景管理（CPU 侧）

### 网格与 Trunk

场景在空间上被划分为由 "Trunk" 组成的网格。每个 Trunk 包含：
- 一个 GI 图元（Primitive）列表（位于其边界内的对象）
- 指向相邻 Trunk 的指针，用于快速邻居查找
- 一个脏标记缓存（当图元变化时失效）

在移动端每个 Trunk 持有 8×8×8 个探针。

### GI 图元数据类型

三种逐对象表示，任意一种都足以支撑 GI：

| 类型 | 描述 | 备注 |
|------|------|------|
| **Color SDF** | 逐对象的局部 SDF + 粗体素化颜色 | 约 8KB/对象；也用于 SDF DDGI |
| **Height Field（高度场）** | 地形高度图 + 低分辨率基础色 | 用于地貌几何 |
| **预计算局部传输矩阵** | 离线构建的更高精度版本 | 离线使用追踪（范围极小）；运行时可线性组合 |

### 探针构建

每个探针查询其 26 个邻居以及 Trunk 的 GI 图元列表。对于 Color SDF / 高度场数据，这是一个快速的体素化步骤；对于预计算矩阵，则是一次直接查找。所有访问都是基于位置的（已知坐标索引进已知数据结构）——无追踪。

## 屏幕空间收集（Screen Space Gather）

一个低分辨率的屏幕空间 pass（渲染分辨率的 25%）对 3D 探针体积进行采样。RGB 存储反弹光，alpha 存储天光遮蔽。basepass 只需读取该 buffer，从而最小化体积纹理带宽。

## 球谐函数实践要点

作者给出了实用的 SH 指南：
- 把 SH 看作压缩后的 cubemap
- SH 系数 0 ≈ 总能量；其余系数编码方向分布
- **加法**：逐分量相加
- **乘法**（三重积）：系数 0 用 `dot(A,B)`；交叉项乘以 0.28209479
- **积分**：`SH[0] × 2√π`
- **传输矩阵的旋转** 通过 Wigner D 矩阵：B' = D^T(R) · B · D(R)。对 SH2 很干净；对 SH3 要难得多。

## 性能与局限

| 平台 | 成本 |
|------|------|
| 骁龙 835（移动端） | 0.5ms |
| GTX 1060（PC） | ~0.06ms |

**优势**：完全动态（无烘焙）、无限次反弹、完整 GI（遮蔽 + 反弹）、零追踪、全程缓存友好。

**局限**：空间边界处的漏光（由局部/全局可见性缓解但未消除）；低频漫反射 GI（可接受，可用 SSGI 补充高频细节）；空间分辨率受探针网格密度限制。

## 与元胞自动机的联系

该算法本质上是一个元胞自动机（cellular automaton）——每个探针的状态仅依赖于其邻居。早期原型表现出波的干涉图样，与物理上的波传播相联系。作者将 Stephen Wolfram 的《一种新科学》（A New Kind of Science）列为概念灵感来源。
