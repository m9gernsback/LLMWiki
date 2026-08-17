# GI from Local Radiance Transfer — A Fully Dynamic Real-Time GI Suitable for Mobile at 0.5ms

> Source: https://zhuanlan.zhihu.com/p/653044045
> Collected: 2026-05-15
> Published: 2023-08-29

## Author

橙子 (Orange) — Zhihu username "橙子Romances broccoli"

## Summary

This article presents a novel real-time Global Illumination (GI) algorithm designed for mobile platforms, achieving fully dynamic, fully real-time GI in 0.5ms on a Qualcomm Snapdragon 835. The algorithm is called "GI from Local Radiance Transfer" and is inspired by cellular automata and light propagation volumes (LPV). It avoids all ray tracing/casting operations, relying instead on cache-friendly neighbor-access patterns and Bloom-like convolution operations for light transport. The core idea is constructing "Local Transfer Matrices" that encode local bounce and visibility information using spherical harmonics (SH), then propagating this information globally through iterative neighbor-to-neighbor transfers on a 3D probe grid.

## 1. Mobile Platform Limitations

Mobile GPUs have impressive raw compute but are severely bandwidth-constrained. The following table illustrates the compute capabilities:

| Hardware Platform | FP32 Compute |
|---|---|
| Adreno 640 (Snapdragon 845) | 900 GFLOPS |
| A12 (iPhone XR) | 586 GFLOPS |
| Adreno 740 (Snapdragon 8 Gen 2) | 3.68 TFLOPS |
| PS4 | 1.84 TFLOPS |
| Nintendo Switch | 0.4 TFLOPS |

Both the Snapdragon 845 and A12 are relatively old mobile chipsets, yet both exceed the Switch in raw compute. The Switch, however, has had numerous AAA console ports (Crysis 2, Crysis 3, Dying Light, etc.) with deferred rendering pipelines whose visual quality far surpasses most mobile games. Current mobile SoCs like the 8 Gen 2 and A16 far exceed PS4's compute. Yet mobile platforms lack high-quality games — the bottleneck is not compute, it is bandwidth.

Mobile TBDR (Tile-Based Deferred Rendering) is used to save power, but sacrifices performance. This is why texture sampling is perceived as expensive on mobile — most of the time, we're bottlenecked on bandwidth. High bandwidth causes severe thermal throttling, so mobile platforms often cannot sustain high clock frequencies, meaning raw performance cannot be fully realized.

Key insight: **Algorithms with random/scattered memory access patterns are fundamentally hostile to mobile platforms. This is the most important constraint.**

## 2. Three Schools of GI Algorithms

### 2.1 Precomputation-Based
Examples: PRT and variants, The Division's GI and variants, lightmaps, Local Radiance Probes. Characteristics: low runtime cost but static or partially dynamic. These require massive bake times (often half a day), occupy package storage, and scenes/lights generally cannot move. More classical approaches include lightmaps; more recent ones include Local Radiance Probes. The author is not opposed to baking per se, but opposes the massive, enormous amount of baking required.

### 2.2 Tracing-Based
Examples: Lumen, Surfel GI, SDF DDGI, VXGI, SVOGI. Any algorithm involving Trace operations should be classified here, because their memory access is random. Random memory access is extremely unfriendly to mobile platforms. (The author notes this statement is valid only until ~2025; after that, hardware improvements may allow trace-based algorithms to work on mobile.)

### 2.3 Transfer-Based
Examples: LPV (Light Propagation Volumes). The nearly forgotten category. LPV's biggest problem is its RSM (Reflective Shadow Map), which limits it to single-bounce only and cannot handle occlusion — resulting in flat, ghostly-looking images. In UE4, the default GI was LPV. Rumor had it that SVOGI was too expensive, so only LPV remained. Its visual quality was considered too bland to be worthwhile.

## 3. What GI Actually Contributes to Visual Quality

GI's two essential components:
1. **Occlusion** (especially sky light occlusion) — "grounds" the image, makes it feel solid and real
2. **Color Bleeding** (bounce light) — adds warmth and indirect color

The author argues that occlusion is more important than bounce for visual quality, and many mobile GI algorithms neglect it. The author provides visual comparisons:
- **GI off:** Scene looks flat with no depth
- **GI bounce-only** (e.g., LPV or VPL algorithms): Image still looks flat, "page-game quality." Many mobile algorithms that cannot afford occlusion produce this result.
- **GI occlusion-only** (e.g., simple sky-light ray tracing): Image looks gloomy and dark, reminiscent of older console games
- **GI full** (both components): Truly elevated visual quality — the image feels grounded yet warm

Occlusion computation costs roughly 1/3 of bounce computation. Only complete GI with both components truly contributes to visual quality.

## 4. Algorithm Design: Local Radiance Transfer

### 4.1 Design Principles
- No tracing (no ray casting) anywhere in the pipeline — from start to finish
- No precomputation/baking
- Transfer-based: propagate radiance and visibility through neighbor access
- Cache-friendly: only access adjacent neighbors (26-connected in 3D)
- This is why the algorithm is named "Local Radiance Transfer" (局部辐射传输), not "Local Irradiance Transfer" — irradiance would be too blurry; mobile is already constrained, no need to transfer lower-precision data.

### 4.2 Minecraft and Light Propagation

Before introducing the main algorithm, the author discusses an often-overlooked algorithm: light propagation, as used in Minecraft. Minecraft's light propagation creates fake occlusion that is physically incorrect but extremely fast. Even on very low-end phones, Minecraft can compute large areas of sky-light occlusion using this approach. The algorithm is essentially grid-based energy decay, which can be represented as nested convolution operations. See: https://bugs.mojang.com/browse/MC-13821

### 4.3 Cellular Automata Inspiration

The author draws a strong connection to cellular automata — a kernel that keeps convolving. Cellular automata can do many interesting things, including fluid simulation (described in Stephen Wolfram's "A New Kind of Science"). The author provides a ShaderToy demo: https://www.shadertoy.com/view/XdVBWG

The algorithm is fundamentally a cellular automaton GI ("胞胞机GI"). Because of this cellular automaton nature, early prototypes showed wave-like behavior including interference patterns and light waves — demonstrating the algorithm's connection to physical wave propagation.

### 4.4 Local Space and Local Transfer Operator

Define a "local space" — a small spherical region (~1m radius) around each probe. Within this space, approximate the complex GI interactions as operations on a simplified sphere. Represent the local space using spherical harmonics:
- SH_BaseColor (diffuse color of the local region)
- SH_LocalVisibility (local occlusion)

The GI iteration function for a local space:
- L_0 = first bounce from incoming light L_env through the local transfer matrix
- L_i = i-th bounce, computed iteratively
- L_localGI = sum of all bounces

Where B is the SH Basis operator for direction j, Trpd(SH_a, SH_b) is the Triple Product of SH_a and SH_b, DFT(theta) computes the diffuse transfer coefficient for direction theta, and f_r(j, theta) is the BRDF function. Since Trpd(SH_a, SH_b) is constant for a fixed probe, it can be precomputed.

Even without global GI, just the local GI from a single probe already provides good bounce-light effects in corners and wall junctions.

For higher quality, one could ray-trace within the small local space (a tiny local PRT). Since the range is very small (sub-object scale), per-object precomputation or even coarse real-time computation is feasible.

### 4.5 Local Transfer Matrix — Global Perspective

The Local Transfer Matrix has a critical property: **it is non-zero only near objects and zero everywhere else.** This means:
- Construction only requires examining the immediate 26-neighbor voxels — no tracing needed
- Perfectly cache-friendly memory access
- Massive compression potential due to sparsity
- Can be constructed in real-time on CPU (all demonstrated probes were built in real-time on CPU)

This is distinct from PRT because PRT probes are globally dependent (slow to bake, static scenes). PRT has two critical flaws: probe baking is extremely slow (global dependencies), and the scene cannot change (because probes are global). Here, everything is purely local — the information density is low enough that all data can be computed in real-time, and scenes can change freely.

SDF's Global SDF construction is also very slow on mobile due to its global nature. Local SDF still requires trace operations, making memory access unfriendly. SDF usage inherently needs Trace, so access patterns remain unfriendly.

With only these cheap local information, we can only get a VPL-like Local GI — not a beautiful global GI. The following sections describe how to transform this local GI into a physically correct global GI.

### 4.6 Global Visibility Transfer

Local visibility is propagated to global visibility through iterative convolution on the probe grid. Each frame, each probe considers only its 26 adjacent neighbors' visibility and updates its own — essentially computing a Bloom operation. This can be infinitely subdivided across frames for performance budgeting.

Over time, visibility propagates from distant locations to other distant locations, transforming local visibility into global visibility. This operation has a critical advantage: it requires no tracing whatsoever — only neighbor adjacency access — and the visibility is directional (stored as SH, not scalar).

The author visualizes the results by displaying only SH coefficient 0 (which has a direct scaling relationship with AO). Pure black areas represent object interiors, but the occlusion information is propagated outward from objects with directional information preserved.

### 4.7 Global Radiance Transfer

Similar to visibility transfer — essentially a Bloom operation on the 3D probe grid, but with some tricks to accelerate computation. Each probe accesses its surrounding 26 neighbors to gather their light information, using it as incoming illumination for its own local space.

**Optimization — Splitting across frames:**

In 2D, probe transfer can be split into two frames using checkerboard patterns.

In 3D, the transfer pattern becomes more complex with 3 groups. Testing showed that running only the edge group produces nearly identical GI results to running all 3 groups, especially with dithering. Therefore, in practice only one group is run, split across 3 frames like 3 tetrahedron vertices — sampling only 4 adjacent probes per frame. This dramatically reduces per-frame cost.

**Light injection** handles three categories: directional lights (global, no range), local analytic lights (point/spot), and mesh lights (area lights). The pseudocode for the transfer kernel:

```
// This flow can be independently optimized
// e.g., Mesh Light and Local Light injection can both be optimized
foreach probe
{
    SHVector InComingLight;
    if(probe not in Shadow)
    {
        InComingLight += DirectionalLightSH;
    }
    if(probe in MeshLight)
    {
        InComingLight += MeshLightSH;
    }
    if(probe in LocalLight)
    {
        InComingLight += LocalLightSH;
    }

    // Gather 26 Direction SH Incoming Light
    for(otherProbe in Direction26)
    {
        InComingLight += Trpd(otherProbeSH, -otherProbeViSH);
    }

    // Apply local visibility
    InComingLight = Trpd(InComingLight, probeViSH);

    // Do local reflection
    probeSH = InComingLight * LocalTransferMatrix;
}
```

The algorithm is remarkably simple. Over time it converges to infinite bounces. The Trpd (SH Triple Product) intuitively acts as a mask operation.

**Note on sky light:** Sky light occlusion is computed separately from the main radiance transfer. Testing showed that sky light direction information degrades significantly over long-distance transfer (SH2 has limited directional preservation). Therefore only the indirect lighting portion of sky light participates in transfer; sky light occlusion is handled independently.

### 4.8 Infinite Bounces via Neumann Series

For the local reflection matrix T, infinite bounces can be computed analytically:

```
// Local Reflection as infinite series, where T is Local Reflection PRT Matrix:
// InfBoundT = T + TT + TTT + TTTT + TTTTT ... T^n
// By Neumann's Law, for matrix A:
// I + A + AA + AAA + ... + A^n = (I - A)^(-1)
// Therefore:
// InfBoundT = (I - T)^(-1) - I
// With this matrix, we can do infinite local bounces in just one matrix multiply!
```

Using the Neumann series to compute the limit is optional — you can also use the raw matrix directly. It only has a minor effect on convergence speed.

### 4.9 Screen Space Gather

A low-resolution screen-space pass (25% of render resolution) reduces the basepass's volume texture access cost. RGB channels store bounce light; alpha channel stores sky-light occlusion. The basepass simply samples this buffer.

This is different from Lumen's Screen Space Gather — it's only used to reduce basepass volume texture bandwidth.

### 4.10 Emissive via Local Transfer Matrix

The Local Transfer Matrix formulation naturally handles emissive surfaces. Since diffuse reflectance < 1 means absorption, = 1 means full reflection, and > 1 means energy emission. When constructing the Local Transfer Matrix with diffuse > 1, the matrix naturally emits energy — no special-case code needed. The Local Ref matrix itself becomes "glowing" when > 1, visually showing energy release.

## 5. CPU-Side Scene Management

### 5.1 Grid Structure (Trunks)
The GI scene is managed on CPU using a grid of "Trunks." Each Trunk contains:
- A list of GI Primitives within its bounds
- Pointers to adjacent Trunks (for fast neighbor lookup)
- A cache (dirty flag triggers recomputation when primitives change)

When adding or deleting GI Primitives, a coarse-grained partition quickly assigns an object to its corresponding Trunk(s) and marks the Trunk dirty. A GI Primitive may span multiple Trunks if it has a large bounding box.

### 5.2 GI Primitive Data Types
Three types of per-object GI data (a GI Primitive only needs one of these):

**Color SDF:** Composed of two parts — a per-object Local SDF and a coarse voxelized color volume. Storage is typically ~8KB per object. Also commonly used in SDF DDGI algorithms.

**Height Field Data:** For terrain — includes height map data and very low-resolution base color data.

**Precomputed Local Transfer Matrix:** Algorithm-specific per-object GI data. Same content as the runtime Local Transfer Matrix, but with higher precision because it can be constructed offline. Higher precision includes finer local occlusion and bounce information, surface normal details, and more complex occlusion/transfer relationships within the object space. Can use tracing during offline construction (the range is tiny). Due to the linear properties of the Local Transfer Matrix, precomputed matrices can be directly composited into the global-space Local Transfer Matrix at runtime.

### 5.3 Probe Construction
Each Trunk contains 8×8×8 probes on mobile. Each probe's position is fully known, and its GI Primitive list comes from the Trunk. Each probe queries its 26 neighbors to construct its Local Transfer Matrix.

For Color SDF and Height Field data: transform coordinates to the GI Primitive's local space, directly access the data — essentially a fast voxelization. Then use the 26-neighbor information to build the Local Transfer Matrix.

For Precomputed Local Transfer Matrix: only need the current position's data — if multiple overlap, simply add them together. For Local Visibility, apply Triple Product.

All access is positional (known coordinates into known data structures) — no tracing whatsoever.

### 5.4 Local Transfer Matrix Construction Code (2024.4 update)

The actual code for computing the local one-bounce reflection matrix:

```cpp
// Input: ColorToFill is the voxel/SDF/local space color at a sample point
float ColorToFillR;
float ColorToFillG;
float ColorToFillB;

// SampleBasis: direction from center of local space to the ColorToFill point
// GetSH2PIDivDFT: SH basis function for the given direction
FSHVector2& BASH = SampleBasis;
FVector4 DA = GetSH2PIDivDFT(-SampleDir);
FVector4 DABA_x = DA * BASH.V[0];
FVector4 DABA_y = DA * BASH.V[1];
FVector4 DABA_z = DA * BASH.V[2];
FVector4 DABA_w = DA * BASH.V[3];

// TransferToWriteOut: the Local Transfer Matrix with RGB components
// For higher-level usage, RGB can be replaced with Luminance + Color
// (luminance takes one 4x4 matrix, color only takes 3 8-bit floats)
TransferToWriteOut.R.Factor0 += DABA_x * ColorToFillR;
TransferToWriteOut.R.Factor1 += DABA_y * ColorToFillR;
TransferToWriteOut.R.Factor2 += DABA_z * ColorToFillR;
TransferToWriteOut.R.Factor3 += DABA_w * ColorToFillR;

TransferToWriteOut.G.Factor0 += DABA_x * ColorToFillG;
TransferToWriteOut.G.Factor1 += DABA_y * ColorToFillG;
TransferToWriteOut.G.Factor2 += DABA_z * ColorToFillG;
TransferToWriteOut.G.Factor3 += DABA_w * ColorToFillG;

TransferToWriteOut.B.Factor0 += DABA_x * ColorToFillB;
TransferToWriteOut.B.Factor1 += DABA_y * ColorToFillB;
TransferToWriteOut.B.Factor2 += DABA_z * ColorToFillB;
TransferToWriteOut.B.Factor3 += DABA_w * ColorToFillB;

// Importance sampling normalization
// WeightSum is the number of sample points (1 for single sample, 26 for all neighbors)
// Factor = pi/4 / WeightSum
float Factor = IL_PI4 / WeightSum;
OutProbe.LocalVisibilitySH = OutProbe.LocalVisibilitySH * Factor;

// Apply normalization to all transfer matrix components
TransferToWriteOut.R.Factor0 *= Factor;
TransferToWriteOut.R.Factor1 *= Factor;
TransferToWriteOut.R.Factor2 *= Factor;
TransferToWriteOut.R.Factor3 *= Factor;
TransferToWriteOut.G.Factor0 *= Factor;
TransferToWriteOut.G.Factor1 *= Factor;
TransferToWriteOut.G.Factor2 *= Factor;
TransferToWriteOut.G.Factor3 *= Factor;
TransferToWriteOut.B.Factor0 *= Factor;
TransferToWriteOut.B.Factor1 *= Factor;
TransferToWriteOut.B.Factor2 *= Factor;
TransferToWriteOut.B.Factor3 *= Factor;
```

## 6. Spherical Harmonics Practical Guide

The author provides practical intuitive explanations:
- Think of SH as a compressed cubemap
- 1st order SH: float (1 coefficient)
- 2nd order SH: float4 (4 coefficients)
- 3rd order SH: float9 (9 coefficients)

SH coefficient 0 represents total energy (sum of all values on the sphere). For a visibility SH, coeff 0 indicates fully invisible vs. fully visible vs. somewhere in between. Remaining 3 coefficients encode directional distribution — e.g., more occluded on the right, more visible on the left.

**SH Operations:**

SH has addition and multiplication, but no division. (In discrete mathematics terms, the available operators form something like a group or ring.)

**Addition:** Direct component-wise addition. `xyzw + xyzw = xyzw`. This adds two cubemaps together.

**Multiplication (Triple Product):**

```hlsl
half4 SHTripleProduct(half4 InSHA, half4 InSHB)
{
    half4 RetSH;
    RetSH.x = dot(InSHA, InSHB);
    RetSH.yzw = InSHA.xxx * InSHB.yzw + InSHB.xxx * InSHA.yzw;
    return RetSH * 0.28209479f;
}
```

Derived from a quantum mechanics library. Just one dot product plus two MAD operations.

**Integration** (sum all values on the sphere):
`SH[0] * 2 * sqrt(PI)`

## 7. Rotating Local Transfer Matrices (2024.9.1 update)

Rotating the Local Transfer Matrix uses Wigner D-matrices:

B' = D^T(R) · B · D(R)

Where:
- B is the original 4×4 Local Transfer Matrix
- B' is the rotated matrix
- D(R) is the rotation operator (block diagonal matrix for SH order lmax=1, with 4 total coefficients)
- D^T(R) is the transpose, equivalent to D(R^(-1)) since rotation operators are orthogonal

Intuition: "To rotate the output light of a local space, first inverse-rotate the space (multiply by D^T) to receive input from the correct direction, then apply the transfer matrix, then forward-rotate the output (multiply by D). Since the rotation matrix's transpose equals its inverse (orthogonal property), we get: transpose first, then transfer, then rotation."

This works cleanly for SH2 due to its orthogonal properties. SH3 rotation would be significantly more complex.

## 8. Performance and Limitations

| Platform | Cost |
|----------|------|
| Snapdragon 835 (mobile) | 0.5ms |
| GTX 1060 (PC) | ~0.06ms |

**Strengths:** Fully dynamic (no baking), infinite bounces, complete GI (occlusion + bounce), zero tracing from start to finish — this is the core reason the algorithm is so fast. Cache-friendly throughout.

**Limitations:**
- **Light leaking:** Due to fixed spatial division of the transfer algorithm, light leaking occurs at boundaries. However, it is slightly better than SDF DDGI or other probe-based GI because of the native Local Visibility data and fairly complete Global Visibility data. Specific handling depends on practical needs.
- **Low-frequency diffuse:** The GI resolution is tied to probe grid density, similar to the resolution of a Bloom texture. Diffuse GI is generally considered low-frequency, so slight blurring may be acceptable. However, corners and edges do have higher-frequency diffuse components. Two solutions: (1) increase grid density — on PC with a 1060, the algorithm is only ~0.06ms, and on console platforms, doubling density yields very fine indirect shadows; (2) blend with SSGI for high-frequency detail.
- **Spatial resolution** tied to probe grid density.

## 9. Cellular Automata Connection

The algorithm is fundamentally a cellular automaton — each probe's state depends only on its neighbors. Early prototypes exhibited wave interference patterns, connecting to physical wave propagation. The author credits Stephen Wolfram's "A New Kind of Science" as conceptual inspiration and self-identifies as the "Grand Master of the Cellular Automaton Church" (胞胞机教大教主).

## 10. Post-Publication Updates

**2023.12.21:** Added real-time GI Specular Reflection support to the system.

**2024.3.25:** A German developer on YouTube independently arrived at the same algorithm concept.

**2024.4.xx:** Added the Local Transfer Matrix construction pseudocode (Section 5.4 above) and the infinite bounce derivation via Neumann series.

**2024.9.1:** Added the Local Transfer Matrix rotation method using Wigner D-matrices (Section 7 above).

---

# 局部辐射传输全局光照 —— 一种适合移动端、0.5ms 的完全动态实时 GI（中文版）

> 来源：https://zhuanlan.zhihu.com/p/653044045
> 收集于：2026-05-15
> 发布于：2023-08-29

## 作者

橙子 (Orange) —— 知乎用户「橙子Romances broccoli」

## 摘要

本文提出了一种为移动平台设计的全新实时全局光照（GI）算法，可在高通骁龙 835 上以 0.5ms 实现完全动态、完全实时的 GI。该算法名为「GI from Local Radiance Transfer」（局部辐射传输全局光照），灵感来自元胞自动机与光照传播体积（LPV）。它避免了所有光线追踪/投射操作，转而依赖对缓存友好的邻居访问模式与类 Bloom 的卷积运算来完成光照传输。其核心思想是：构建「局部传输矩阵」（Local Transfer Matrices），用球谐函数（SH）编码局部的反弹与可见性信息，然后通过在 3D 探针网格上逐邻居迭代传递，将这些信息全局地传播开来。

## 1. 移动平台的限制

移动端 GPU 拥有可观的原始算力，但带宽严重受限。下表展示了各平台的计算能力：

| 硬件平台 | FP32 算力 |
|---|---|
| Adreno 640（骁龙 845） | 900 GFLOPS |
| A12（iPhone XR） | 586 GFLOPS |
| Adreno 740（骁龙 8 Gen 2） | 3.68 TFLOPS |
| PS4 | 1.84 TFLOPS |
| 任天堂 Switch | 0.4 TFLOPS |

骁龙 845 与 A12 都是较老的移动芯片，但二者的原始算力都超过了 Switch。然而 Switch 却移植了大量 3A 主机大作（孤岛危机 2、孤岛危机 3、消逝的光芒等），这些游戏采用延迟渲染管线，画质远超大多数手游。如今的移动 SoC（如 8 Gen 2 和 A16）算力远超 PS4，但移动平台依然缺乏高质量游戏——瓶颈不在算力，而在带宽。

移动端的 TBDR（基于瓦片的延迟渲染）是为省电而采用的，但牺牲了性能。这正是为什么移动端的纹理采样被认为很昂贵——大多数时候，我们瓶颈都卡在带宽上。高带宽会引发严重的热降频，因此移动平台常常无法维持高时钟频率，意味着原始性能无法被充分释放。

关键洞察：**具有随机/散乱内存访问模式的算法从根本上与移动平台为敌。这是最重要的约束。**

## 2. GI 算法的三大流派

### 2.1 基于预计算
代表：PRT 及其变体、《全境封锁》的 GI 及其变体、光照贴图、Local Radiance Probes。特点：运行时成本低，但场景静态或部分动态。它们需要海量的烘焙时间（常达半天），占用安装包存储，且场景/光源一般不能移动。更经典的方案如光照贴图；更新的如 Local Radiance Probes。作者并不反对烘焙本身，而是反对所需的海量、巨量烘焙。

### 2.2 基于追踪
代表：Lumen、Surfel GI、SDF DDGI、VXGI、SVOGI。任何涉及 Trace 操作的算法都应归入此类，因为它们的内存访问是随机的。随机内存访问对移动平台极不友好。（作者注：此论断仅在约 2025 年前成立；此后硬件进步可能让基于追踪的算法在移动端可行。）

### 2.3 基于传输
代表：LPV（光照传播体积）。几乎被遗忘的类别。LPV 最大的问题是它的 RSM（反射阴影图），这限制了它只能单次反弹且无法处理遮蔽——导致画面平淡、像幽灵一样。在 UE4 中，默认 GI 就是 LPV。传闻 SVOGI 太昂贵，所以只剩下 LPV。其画质被认为太平淡，不值得使用。

## 3. GI 究竟为画质贡献了什么

GI 的两个核心组成部分：
1. **遮蔽（Occlusion）**（尤其是天光遮蔽）——「锚定」画面，让它显得扎实、真实
2. **颜色渗透（Color Bleeding）**（反弹光）——增添暖意与间接色彩

作者认为，对画质而言遮蔽比反弹更重要，而许多移动端 GI 算法忽视了它。作者给出了视觉对比：
- **关闭 GI：** 场景平淡、毫无层次
- **仅反弹 GI**（如 LPV 或 VPL 算法）：画面依旧平淡，「页游画质」。许多负担不起遮蔽的移动算法就是这种结果。
- **仅遮蔽 GI**（如简单的天光光线追踪）：画面阴沉昏暗，让人想起老主机游戏
- **完整 GI**（两者兼具）：画质真正得到提升——画面既扎实又温暖

遮蔽的计算成本约为反弹的 1/3。只有同时具备两个组成部分的完整 GI 才能真正为画质做出贡献。

## 4. 算法设计：局部辐射传输

### 4.1 设计原则
- 管线中任何地方都无追踪（无光线投射）——从头到尾
- 无预计算/烘焙
- 基于传输：通过邻居访问传播辐射与可见性
- 缓存友好：只访问相邻邻居（3D 中 26 连通）
- 这正是该算法被命名为「Local Radiance Transfer」（局部辐射传输）而非「Local Irradiance Transfer」的原因——irradiance（辐照度）会太模糊；移动端本已受限，无需传输精度更低的数据。

### 4.2 Minecraft 与光照传播

在介绍主算法之前，作者讨论了一个常被忽视的算法：光照传播，正如 Minecraft 中所用。Minecraft 的光照传播制造了物理上不正确但极快的假遮蔽。即便在非常低端的手机上，Minecraft 也能用这种方式计算大面积的天光遮蔽。该算法本质上是基于网格的能量衰减，可表示为嵌套的卷积操作。参见：https://bugs.mojang.com/browse/MC-13821

### 4.3 元胞自动机的启发

作者将其与元胞自动机强烈关联起来——一个不断卷积的核（kernel）。元胞自动机能做很多有趣的事，包括流体模拟（在 Stephen Wolfram 的《一种新科学》中有描述）。作者给出了一个 ShaderToy 演示：https://www.shadertoy.com/view/XdVBWG

该算法本质上是一个元胞自动机 GI（「胞胞机GI」）。正因这种元胞自动机的特性，早期原型表现出波状行为，包括干涉图样与光波——展示了该算法与物理波传播的联系。

### 4.4 局部空间与局部传输算子

定义一个「局部空间」——每个探针周围的小球形区域（约 1m 半径）。在此空间内，将复杂的 GI 交互近似为对一个简化球体的操作。用球谐函数表示局部空间：
- SH_BaseColor（局部区域的漫反射颜色）
- SH_LocalVisibility（局部遮蔽）

局部空间的 GI 迭代函数：
- L_0 = 入射光 L_env 经局部传输矩阵的第一次反弹
- L_i = 第 i 次反弹，迭代计算
- L_localGI = 所有反弹之和

其中 B 是方向 j 的 SH 基算子，Trpd(SH_a, SH_b) 是 SH_a 与 SH_b 的三重积，DFT(theta) 计算方向 theta 的漫反射传输系数，f_r(j, theta) 是 BRDF 函数。由于对固定探针而言 Trpd(SH_a, SH_b) 是常量，可被预计算。

即便没有全局 GI，仅靠单个探针的局部 GI 已经能在墙角与墙体交界处提供不错的反弹光效果。

为了更高质量，可以在小型局部空间内进行光线追踪（一个微型的局部 PRT）。由于范围非常小（亚物体尺度），逐物体预计算甚至粗糙的实时计算都是可行的。

### 4.5 局部传输矩阵 —— 全局视角

局部传输矩阵有一个关键性质：**它仅在物体附近非零，其余处处为零。** 这意味着：
- 构建仅需检查紧邻的 26 个邻居体素——无需追踪
- 完美的缓存友好内存访问
- 因稀疏性带来巨大压缩潜力
- 可在 CPU 上实时构建（所有演示的探针都是在 CPU 上实时构建的）

这与 PRT 不同，因为 PRT 探针是全局依赖的（烘焙慢、场景静态）。PRT 有两个致命缺陷：探针烘焙极慢（全局依赖），以及场景不能变化（因为探针是全局的）。而这里一切都纯局部——信息密度低到所有数据都能实时计算，场景也能自由变化。

SDF 的 Global SDF 构建在移动端也因其全局性而非常慢。Local SDF 仍需 trace 操作，使内存访问不友好。SDF 的使用天然需要 Trace，所以访问模式始终不友好。

仅凭这些廉价的局部信息，我们只能得到类似 VPL 的局部 GI——而非漂亮的全局 GI。接下来的章节描述如何将这种局部 GI 转化为物理正确的全局 GI。

### 4.6 全局可见性传输

局部可见性通过在探针网格上迭代卷积传播为全局可见性。每帧每个探针只考虑其 26 个相邻邻居的可见性并更新自身——本质上是在计算一次 Bloom 操作。它可被无限地拆分到多帧中，用于性能预算分配。

随时间推移，可见性从远处传播到另一处远处，将局部可见性转化为全局可见性。这一操作有个关键优势：完全无需追踪——只需邻居邻接访问——而且可见性是有方向的（以 SH 存储，而非标量）。

作者通过只显示 SH 系数 0（它与 AO 有直接的缩放关系）来可视化结果。纯黑区域代表物体内部，但遮蔽信息从物体向外传播，并保留了方向信息。

### 4.7 全局辐射传输

与可见性传输类似——本质上是在 3D 探针网格上的一次 Bloom 操作，但用了一些技巧来加速计算。每个探针访问其周围 26 个邻居以收集它们的光照信息，将其作为自身局部空间的入射光照。

**优化 —— 跨帧拆分：**

在 2D 中，探针传输可用棋盘格模式拆分为两帧。

在 3D 中，传输模式变得更复杂，分为 3 组。测试表明，只运行边缘组所产生的 GI 结果与运行全部 3 组几乎相同，尤其配合抖动（dithering）。因此实践中只运行一组，像四面体的 3 个顶点一样拆分到 3 帧中——每帧只采样 4 个相邻探针。这大幅降低了每帧成本。

**光照注入** 处理三类：方向光（全局、无范围）、局部解析光（点光/聚光）、以及网格光（面光源）。传输核的伪代码：

```
// 此流程可被独立优化
// 例如 Mesh Light 与 Local Light 的注入都可被优化
foreach probe
{
    SHVector InComingLight;
    if(probe not in Shadow)
    {
        InComingLight += DirectionalLightSH;
    }
    if(probe in MeshLight)
    {
        InComingLight += MeshLightSH;
    }
    if(probe in LocalLight)
    {
        InComingLight += LocalLightSH;
    }

    // 收集 26 个方向的 SH 入射光
    for(otherProbe in Direction26)
    {
        InComingLight += Trpd(otherProbeSH, -otherProbeViSH);
    }

    // 应用局部可见性
    InComingLight = Trpd(InComingLight, probeViSH);

    // 进行局部反射
    probeSH = InComingLight * LocalTransferMatrix;
}
```

算法异常简单。随时间推移它会收敛到无限次反弹。Trpd（SH 三重积）直观上扮演一个遮罩（mask）操作。

**关于天光：** 天光遮蔽与主辐射传输分开计算。测试表明，天光方向信息在长距离传输中会显著退化（SH2 的方向保留能力有限）。因此只有天光的间接光照部分参与传输；天光遮蔽则被独立处理。

### 4.8 通过 Neumann 级数实现无限次反弹

对局部反射矩阵 T，无限次反弹可解析地计算：

```
// 局部反射作为无限级数，其中 T 为局部反射 PRT 矩阵：
// InfBoundT = T + TT + TTT + TTTT + TTTTT ... T^n
// 由 Neumann 定律，对矩阵 A：
// I + A + AA + AAA + ... + A^n = (I - A)^(-1)
// 因此：
// InfBoundT = (I - T)^(-1) - I
// 有了这个矩阵，我们只需一次矩阵乘法就能完成无限次局部反弹！
```

用 Neumann 级数计算极限是可选的——也可以直接使用原始矩阵，它只对收敛速度有微小影响。

### 4.9 屏幕空间收集

一个低分辨率的屏幕空间 pass（渲染分辨率的 25%）降低了 basepass 的体积纹理访问成本。RGB 通道存储反弹光；alpha 通道存储天光遮蔽。basepass 只需采样这个 buffer。

这与 Lumen 的 Screen Space Gather 不同——它只用于降低 basepass 的体积纹理带宽。

### 4.10 通过局部传输矩阵实现自发光

局部传输矩阵的表述天然支持自发光表面。因为漫反射率 < 1 表示吸收，= 1 表示完全反射，> 1 表示能量发射。当以 diffuse > 1 构建局部传输矩阵时，矩阵自然会发射能量——无需任何特殊处理代码。当 > 1 时，Local Ref 矩阵本身会「发光」，在视觉上展现能量释放。

## 5. CPU 侧场景管理

### 5.1 网格结构（Trunks）
GI 场景在 CPU 上用「Trunk」网格管理。每个 Trunk 包含：
- 其边界内的 GI 图元（Primitive）列表
- 指向相邻 Trunk 的指针（用于快速邻居查找）
- 一个缓存（脏标记在图元变化时触发重算）

当添加或删除 GI 图元时，一个粗粒度的划分会快速将对象分配到对应的 Trunk，并将该 Trunk 标记为脏。若某个 GI 图元包围盒较大，可能跨越多个 Trunk。

### 5.2 GI 图元数据类型
三种逐物体的 GI 数据（一个 GI 图元只需其中一种）：

**Color SDF：** 由两部分组成——逐物体的 Local SDF 与一个粗体素化的颜色体积。存储通常约 8KB/物体。也常用于 SDF DDGI 算法。

**Height Field 数据（高度场）：** 用于地形——包含高度图数据与极低分辨率的基础色数据。

**预计算局部传输矩阵：** 算法专用的逐物体 GI 数据。内容与运行时的局部传输矩阵相同，但精度更高，因为可以离线构建。更高精度包括更精细的局部遮蔽与反弹信息、表面法线细节，以及物体空间内更复杂的遮蔽/传输关系。离线构建时可用追踪（范围极小）。由于局部传输矩阵的线性性质，预计算矩阵可在运行时直接合成到全局空间的局部传输矩阵中。

### 5.3 探针构建
在移动端每个 Trunk 包含 8×8×8 个探针。每个探针的位置完全已知，其 GI 图元列表来自 Trunk。每个探针查询其 26 个邻居以构建自身的局部传输矩阵。

对于 Color SDF 与高度场数据：将坐标变换到 GI 图元的局部空间，直接访问数据——本质上是一次快速体素化。然后用 26 邻居信息构建局部传输矩阵。

对于预计算局部传输矩阵：只需当前位置的数据——若多个重叠，直接相加即可。对于 Local Visibility，则应用三重积。

所有访问都是基于位置的（已知坐标索引进已知数据结构）——完全无追踪。

### 5.4 局部传输矩阵构建代码（2024.4 更新）

计算局部单次反弹反射矩阵的实际代码：

```cpp
// 输入：ColorToFill 是采样点处的体素/SDF/局部空间颜色
float ColorToFillR;
float ColorToFillG;
float ColorToFillB;

// SampleBasis：从局部空间中心指向 ColorToFill 点的方向
// GetSH2PIDivDFT：给定方向的 SH 基函数
FSHVector2& BASH = SampleBasis;
FVector4 DA = GetSH2PIDivDFT(-SampleDir);
FVector4 DABA_x = DA * BASH.V[0];
FVector4 DABA_y = DA * BASH.V[1];
FVector4 DABA_z = DA * BASH.V[2];
FVector4 DABA_w = DA * BASH.V[3];

// TransferToWriteOut：带 RGB 分量的局部传输矩阵
// 更高级的用法中，RGB 可替换为亮度（Luminance）+ 颜色
//（亮度占一个 4x4 矩阵，颜色只占 3 个 8 位浮点数）
TransferToWriteOut.R.Factor0 += DABA_x * ColorToFillR;
TransferToWriteOut.R.Factor1 += DABA_y * ColorToFillR;
TransferToWriteOut.R.Factor2 += DABA_z * ColorToFillR;
TransferToWriteOut.R.Factor3 += DABA_w * ColorToFillR;

TransferToWriteOut.G.Factor0 += DABA_x * ColorToFillG;
TransferToWriteOut.G.Factor1 += DABA_y * ColorToFillG;
TransferToWriteOut.G.Factor2 += DABA_z * ColorToFillG;
TransferToWriteOut.G.Factor3 += DABA_w * ColorToFillG;

TransferToWriteOut.B.Factor0 += DABA_x * ColorToFillB;
TransferToWriteOut.B.Factor1 += DABA_y * ColorToFillB;
TransferToWriteOut.B.Factor2 += DABA_z * ColorToFillB;
TransferToWriteOut.B.Factor3 += DABA_w * ColorToFillB;

// 重要性采样归一化
// WeightSum 是采样点数量（单次采样为 1，全部邻居为 26）
// Factor = pi/4 / WeightSum
float Factor = IL_PI4 / WeightSum;
OutProbe.LocalVisibilitySH = OutProbe.LocalVisibilitySH * Factor;

// 对所有传输矩阵分量应用归一化
TransferToWriteOut.R.Factor0 *= Factor;
TransferToWriteOut.R.Factor1 *= Factor;
TransferToWriteOut.R.Factor2 *= Factor;
TransferToWriteOut.R.Factor3 *= Factor;
TransferToWriteOut.G.Factor0 *= Factor;
TransferToWriteOut.G.Factor1 *= Factor;
TransferToWriteOut.G.Factor2 *= Factor;
TransferToWriteOut.G.Factor3 *= Factor;
TransferToWriteOut.B.Factor0 *= Factor;
TransferToWriteOut.B.Factor1 *= Factor;
TransferToWriteOut.B.Factor2 *= Factor;
TransferToWriteOut.B.Factor3 *= Factor;
```

## 6. 球谐函数实践指南

作者给出了实用的直观解释：
- 把 SH 看作压缩后的 cubemap
- 一阶 SH：float（1 个系数）
- 二阶 SH：float4（4 个系数）
- 三阶 SH：float9（9 个系数）

SH 系数 0 代表总能量（球面上所有值之和）。对一个可见性 SH，系数 0 指示完全不可见 vs. 完全可见 vs. 介于两者之间。其余 3 个系数编码方向分布——例如右侧遮蔽更多、左侧更可见。

**SH 运算：**

SH 有加法和乘法，但没有除法。（用离散数学的术语说，可用的算子构成类似群或环的结构。）

**加法：** 直接逐分量相加。`xyzw + xyzw = xyzw`。这相当于把两个 cubemap 相加。

**乘法（三重积）：**

```hlsl
half4 SHTripleProduct(half4 InSHA, half4 InSHB)
{
    half4 RetSH;
    RetSH.x = dot(InSHA, InSHB);
    RetSH.yzw = InSHA.xxx * InSHB.yzw + InSHB.xxx * InSHA.yzw;
    return RetSH * 0.28209479f;
}
```

源自一个量子力学库。只需一次点积加两次 MAD 操作。

**积分**（球面上所有值求和）：
`SH[0] * 2 * sqrt(PI)`

## 7. 旋转局部传输矩阵（2024.9.1 更新）

旋转局部传输矩阵使用 Wigner D 矩阵：

B' = D^T(R) · B · D(R)

其中：
- B 是原始的 4×4 局部传输矩阵
- B' 是旋转后的矩阵
- D(R) 是旋转算子（对 SH 阶数 lmax=1 为分块对角矩阵，共 4 个系数）
- D^T(R) 是其转置，由于旋转算子正交，它等价于 D(R^(-1))

直观理解：「要旋转一个局部空间的输出光，先反向旋转该空间（乘以 D^T）以从正确方向接收输入，再应用传输矩阵，最后正向旋转输出（乘以 D）。由于旋转矩阵的转置等于其逆（正交性质），我们得到：先转置，再传输，再旋转。」

由于 SH2 的正交性质，这对 SH2 很干净。SH3 的旋转则要复杂得多。

## 8. 性能与局限

| 平台 | 成本 |
|----------|------|
| 骁龙 835（移动端） | 0.5ms |
| GTX 1060（PC） | ~0.06ms |

**优势：** 完全动态（无烘焙）、无限次反弹、完整 GI（遮蔽 + 反弹）、从头到尾零追踪——这是算法如此快的核心原因。全程缓存友好。

**局限：**
- **漏光：** 由于传输算法固定的空间划分，边界处会发生漏光。不过它比 SDF DDGI 或其他基于探针的 GI 稍好，因为有原生的 Local Visibility 数据与相当完整的 Global Visibility 数据。具体处理取决于实际需求。
- **低频漫反射：** GI 分辨率与探针网格密度绑定，类似 Bloom 纹理的分辨率。漫反射 GI 通常被认为是低频的，所以轻微模糊或许可以接受。但墙角与边缘确实存在更高频的漫反射成分。两种解决方案：(1) 提高网格密度——在配 1060 的 PC 上，算法仅约 0.06ms，在主机平台上密度翻倍能产生非常细腻的间接阴影；(2) 与 SSGI 混合以获得高频细节。
- **空间分辨率** 与探针网格密度绑定。

## 9. 与元胞自动机的联系

该算法本质上是一个元胞自动机——每个探针的状态仅依赖于其邻居。早期原型表现出波的干涉图样，与物理波传播相联系。作者将 Stephen Wolfram 的《一种新科学》（A New Kind of Science）列为概念灵感来源，并自称为「胞胞机教大教主」。

## 10. 发布后更新

**2023.12.21：** 为系统添加了实时 GI 高光反射（Specular Reflection）支持。

**2024.3.25：** 一位 YouTube 上的德国开发者独立得出了相同的算法概念。

**2024.4.xx：** 添加了局部传输矩阵构建伪代码（上文 5.4 节）与通过 Neumann 级数推导的无限次反弹。

**2024.9.1：** 添加了使用 Wigner D 矩阵的局部传输矩阵旋转方法（上文第 7 节）。
