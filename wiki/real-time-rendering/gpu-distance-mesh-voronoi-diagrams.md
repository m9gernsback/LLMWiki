# GPU Distance-Mesh Voronoi Diagrams

> Sources: Hoff, Culver, Keyser, Lin, Manocha (UNC Chapel Hill), 1999
> Raw: [Fast Computation of Generalized Voronoi Diagrams Using Graphics Hardware](../../raw/real-time-rendering/fast-computation-generalized-voronoi-diagrams-graphics-hardware.md)

## Overview

Hoff et al. (SIGGRAPH 1999) introduced a general-purpose algorithm for computing **discrete approximations of generalized Voronoi diagrams** in 2D and 3D using polygon rasterization hardware (OpenGL + Z-buffer). The key idea: for each input primitive (point, line, polygon, curve, surface), render a polygonal **distance mesh** — a piecewise-linear approximation of the graph d = dist((x,y), A) — into the depth buffer. Each primitive is tagged with a unique color ID. The Z-buffer's depth test automatically selects, per pixel, the nearest primitive; the framebuffer then holds the discrete Voronoi diagram and the Z-buffer holds the distance field. The approach is general (any primitive whose distance function can be meshed), bounded-error (all error sources enumerated and controllable to a user-specified ε), and fast enough for real-time motion planning through dynamic scenes of ~100K triangles on late-1990s PC hardware.

## Motivation

Generalized Voronoi diagrams (primitives = lines, polygons, polyhedra, curves) have boundaries composed of high-degree algebraic curves/surfaces. No efficient, numerically robust exact algorithm existed — and prior approximate methods (octree subdivision, tetrahedral cells, point-sampling of primitives) were slow and memory-hungry on large models and could not handle dynamic environments. The authors exploit the observation (briefly hinted at in the OpenGL 1.1 Programming Guide's "Dirichlet Domains" sidenote) that Z-buffered rasterization hardware is effectively a massive parallel distance-comparison engine.

## Core Algorithm

1. **Discretize space** into a uniform grid of rectangular cells (each pixel = one cell, sampled at its center).
2. **For each primitive A**, build a polygonal distance mesh approximating d = dist((x,y), A) over the region of interest.
3. **Render each mesh** in a unique color, projected along the d-axis. The Z-buffer depth test keeps, per pixel, the smallest d and the corresponding color.
4. After all primitives are rendered, the **framebuffer = closest-primitive ID per cell** (the discrete Voronoi diagram); the **Z-buffer = distance to the closest primitive**.

The "iterate over primitives, not cells" ordering is what makes this GPU-friendly — each primitive's mesh is rendered as a draw call, and the hardware handles the per-pixel min reduction in parallel.

## Distance Meshes per Primitive Type

### 2D Primitives

| Primitive    | Exact distance shape      | Mesh |
|--------------|---------------------------|------|
| Point        | Right circular cone       | Triangle fan from apex; angle α = 2·arccos(1 − ε/R) bounds error to ε. A 1024×1024 grid needs only ~85 triangles. |
| Line segment | "Tent" (2 quads) + endpoint cones | Tent is exact; only endpoint cones contribute error. |
| Curve        | Polyline of cones + tents | Tessellate curve to linear segments (bounded-error [Filip87]); each segment exact, joints/vertices meshed as cones. |
| Polygon      | Cones + tents per feature | Per-feature diagram (each edge + vertex its own color) — yields the medial axis directly. |

### 3D Primitives (computed slice-by-slice, z = z₀)

Each slice is a 2D problem. The distance function's shape depends on the primitive's relationship to the slice:

| Primitive    | Distance shape (in slice) |
|--------------|----------------------------|
| Polygon      | Plane (linear, exact — single polygon, zero meshing error) |
| Line segment | Elliptical cone (apex = line∩slice; eccentricity from line/slice angle) |
| Point        | One sheet of a 2-sheeted hyperboloid of revolution |

For the non-linear cases (line segment, point), the mesh is built by **radial lines + concentric contours**, with vertex spacing chosen so the maximum interpolation error equals ε. Because the 1D contour shape depends only on the perpendicular distance q from the primitive to the slice, the authors **precompute a lookup table** of optimally-spaced tessellations over a family of q values.

**Table example:** for a 1000³ voxel grid, bounding box M=√2, meshing error budget ε=1/2000 (half to meshing, half to q-discretization), the table has M/ε ≈ 2800 rows (~280 KB storage), precomputed in 20 min with Mathematica, and reusable for any model with the same M/ε ratio.

## Weighted and Farthest-Site Variants

- **Additive weights:** translate the distance mesh along d.
- **Multiplicative weights:** scale the mesh along d (equivalent to changing cone/tent angle in 2D; note this also scales the meshing error).
- **Farthest-site:** reflect the distance mesh about the d=0 plane and renormalize so d decreases away from the primitive (apex = farthest point). Works in both 2D and 3D.

## Voronoi Boundaries and Neighbors

Two methods extract boundaries from the discrete diagram:

- **Brute force:** scan adjacent pixel pairs; differing colors mark a boundary point. 4 edge orientations in 2D, 13 in 3D.
- **Continuation (output-sensitive):** start from a seed boundary point on the bounding-box edge (guaranteed to exist for convex sites), then recursively visit the 8 (2D) / 26 (3D) neighbors of any boundary pixel, registering new boundaries. Correct when the Voronoi diagram is connected — always true for collections of convex primitives; may miss isolated components for curved sites.

Voronoi neighbor-pairs (which primitives' regions are adjacent) fall out of boundary extraction, but require a search structure to deduplicate. Section 6 of the paper presents an alternative neighbor-finding approach with better error control.

## Error Analysis

All error sources are enumerated and bounded:

**Distance error** (additive, total ≤ sum):
- Meshing error — controlled by construction (bounded to ε).
- Tessellation error — from approximating curved primitives by linear segments (bounded via [Filip87]).
- Hardware precision error — fixed-precision rasterization arithmetic; usually negligible vs. meshing error.

**Combinatorial error** (qualitative — wrong color/neighbor):
- Caused by distance error (can flip visibility at near-equidistant pixels).
- **Resolution error** — grid too coarse: can miss an entire Voronoi region if no cell center lands in it, or spuriously connect/disconnect regions. Fixed by **adaptive zoom** on regions or boundary pixels.
- **Z-buffer precision error** — 24/32-bit Z-buffer exceeds float32's 23-bit mantissa, so usually minor; software-simulable at a performance cost.

**Bound:** for a pixel P reported as closest to primitive A with depth D, while the true closest is B:
  dist(P, A) ≤ dist(P, B) + 2ε

So even misclassified pixels are within 2ε of the true minimum distance — a useful guarantee for approximate-applications.

## Applications

### Fast Motion Planning (static and dynamic)
The Voronoi distance field is a natural potential field: clearance from obstacles is read directly from the Z-buffer, and paths can be planned along the medial axis (maximizing clearance) or via gradient descent toward a goal. Because the diagram recomputes in real time, the approach handles moving obstacles. The paper demonstrates a piano-mover planning through a complex dynamic scene at interactive rates.

### Improving Continuous (Exact) Voronoi Computation
The discrete diagram cheaply identifies Voronoi neighbor-pairs; an exact continuous algorithm then only needs to compute bisectors between those pairs — drastic pruning of the O(k²) pair space.

### Other Uses
Per-feature diagrams yield medial axes; mosaic/visualization effects (Plate 1: real-time 10K-point mosaic); 3D diagrams of polygonal models via slice stacking.

## Significance

This paper established the **distance-mesh + Z-buffer** paradigm for GPU geometric computation — repurposing the graphics pipeline as a parallel distance-field solver. The generality principle (any meshable distance function), the rigorous error analysis with user-controllable ε, and the real-time performance on 1999 hardware made it a reference approach for GPU-based proximity queries. The motion-planning application anticipates later GPU-based potential-field and clearance-field methods in robotics and games.

## See Also

- [GI from Local Radiance Transfer](gi-local-radiance-transfer.md) — another framebuffer/neighbor-access GI algorithm, but for light transport rather than proximity.

---

# GPU 距离网格 Voronoi 图（中文版）

> 来源：Hoff, Culver, Keyser, Lin, Manocha（北卡罗来纳大学教堂山分校），1999
> 原始资料：[Fast Computation of Generalized Voronoi Diagrams Using Graphics Hardware](../../raw/real-time-rendering/fast-computation-generalized-voronoi-diagrams-graphics-hardware.md)

## 概述

Hoff 等人（SIGGRAPH 1999）提出了一种通用算法，利用多边形光栅化硬件（OpenGL + Z-buffer）在 2D 和 3D 中计算**广义 Voronoi 图的离散近似**。核心思想：为每个输入图元（点、线段、多边形、曲线、曲面）渲染一个多边形**距离网格**——即 d = dist((x,y), A) 图形的分段线性近似——写入深度缓冲区。每个图元分配唯一的颜色 ID。Z-buffer 的深度测试会自动为每个像素选出最近的图元；最终帧缓冲区保存离散 Voronoi 图，Z-buffer 保存距离场。该方法具有通用性（任何距离函数可被网格化的图元均可处理）、误差有界（所有误差来源均可枚举并可控至用户指定的 ε）、且速度足以在 1990 年代后期的 PC 硬件上对约 10 万三角形的动态场景进行实时运动规划。

## 研究动机

广义 Voronoi 图（图元为线段、多边形、多面体、曲线）的边界由高次代数曲线/曲面构成。此前不存在高效且数值稳健的精确算法——已有的近似方法（八叉树细分、四面体单元、图元点采样）在大模型上速度慢、内存消耗大，且无法处理动态环境。作者利用了 OpenGL 1.1 编程指南中 "Dirichlet Domains" 脚注中暗示的观察：带 Z-buffer 的光栅化硬件本质上就是一台大规模并行距离比较引擎。

## 核心算法

1. **离散化空间**为均匀的矩形单元网格（每个像素 = 一个单元，在其中心采样）。
2. **对每个图元 A**，构造一个多边形距离网格来近似兴趣区域上的 d = dist((x,y), A)。
3. **渲染每个网格**，使用唯一颜色，沿 d 轴投影。Z-buffer 深度测试逐像素保留最小的 d 及对应颜色。
4. 所有图元渲染完毕后，**帧缓冲区 = 每个单元的最近图元 ID**（即离散 Voronoi 图）；**Z-buffer = 到最近图元的距离**。

"按图元而非按单元迭代"的顺序正是其 GPU 友好性的关键——每个图元的网格作为一次绘制调用，硬件并行完成逐像素的最小值归约。

## 按图元类型的距离网格

### 2D 图元

| 图元     | 精确距离形状       | 网格 |
|----------|--------------------|------|
| 点       | 正圆锥             | 从顶点出发的三角形扇；角度 α = 2·arccos(1 − ε/R) 将误差限制在 ε。1024×1024 网格仅需约 85 个三角形。 |
| 线段     | "帐篷"（2 个四边形）+ 端点圆锥 | 帐篷部分精确；只有端点圆锥产生误差。 |
| 曲线     | 圆锥 + 帐篷组成的折线 | 将曲线细分为线性段（有界误差 [Filip87]）；每段精确，接头/顶点按圆锥网格化。 |
| 多边形   | 每个特征的圆锥 + 帐篷 | 逐特征图（每条边 + 每个顶点单独着色）——可直接得到中轴。 |

### 3D 图元（逐切片计算，z = z₀）

每个切片是一个 2D 问题。距离函数的形状取决于图元与切片的关系：

| 图元     | 距离形状（切片内） |
|----------|--------------------|
| 多边形   | 平面（线性，精确——单一多边形，零网格化误差） |
| 线段     | 椭圆锥（顶点 = 线段与切片交点；偏心率由线段与切片夹角决定） |
| 点       | 双叶旋转双曲面的一片 |

对于非线性情形（线段、点），网格由**径向线 + 同心轮廓**构建，顶点间距选取使最大插值误差等于 ε。由于一维轮廓形状仅取决于图元到切片的垂直距离 q，作者**预计算一张查找表**，存储一族 q 值下最优间距的细分。

**查找示例：**对于 1000³ 体素网格，包围盒 M=√2，网格化误差预算 ε=1/2000（一半给网格化，一半给 q 离散化），该表有 M/ε ≈ 2800 行（约 280 KB 存储），用 Mathematica 预计算 20 分钟，对任何 M/ε 比值相同的模型可复用。

## 加权与最远点变体

- **加性权重：**沿 d 轴平移距离网格。
- **乘性权重：**沿 d 轴缩放网格（2D 中等价于改变圆锥/帐篷角度；注意这也会缩放网格化误差）。
- **最远点图：**将距离网格关于 d=0 平面反射并重新归一化，使 d 随远离图元而递减（顶点 = 最远点）。2D 和 3D 均适用。

## Voronoi 边界与邻居

两种方法从离散图中提取边界：

- **暴力法：**扫描相邻像素对；颜色不同即标记为边界点。2D 有 4 种边方向，3D 有 13 种。
- **延续法（输出敏感）：**从包围盒边上的一个种子边界点出发（凸图元集保证存在），递归访问任一边界像素的 8（2D）/26（3D）邻域，登记新边界。当 Voronoi 图连通时正确——对凸图元集合恒成立；对曲线图元可能遗漏孤立连通分量。

Voronoi 邻居对（哪些图元的区域相邻）在边界提取过程中自然产生，但需要搜索结构去重。论文第 6 节给出了一种误差控制更好的替代邻居查找方法。

## 误差分析

所有误差来源均被枚举并有界：

**距离误差**（可加，总和 ≤ 各项之和）：
- 网格化误差——构造时即受控（限制为 ε）。
- 细分误差——用线性段近似曲线图元产生（经 [Filip87] 有界）。
- 硬件精度误差——定精度光栅化运算；相对网格化误差通常可忽略。

**组合误差**（定性——颜色/邻居错误）：
- 由距离误差引起（在近等距像素处可能翻转可见性）。
- **分辨率误差**——网格过粗：若没有任何单元中心落在某 Voronoi 区域内，会整片漏掉；或错误地连接/断开区域。通过对兴趣区域或边界像素**自适应缩放**修复。
- **Z-buffer 精度误差**——24/32 位 Z-buffer 超过 float32 的 23 位尾数，故通常影响较小；可用软件模拟更高精度，但性能代价显著。

**界：**对某像素 P 报告最近图元为 A、深度为 D，而真实最近为 B：
  dist(P, A) ≤ dist(P, B) + 2ε

因此即便像素被误分类，其报告距离也距真实最小值不超过 2ε——这对近似应用是有用的保证。

## 应用

### 快速运动规划（静态与动态）
Voronoi 距离场是天然势场：到障碍物的间隙直接从 Z-buffer 读出，路径可沿中轴（最大化间隙）规划，或通过向目标的梯度下降规划。由于图可实时重算，该方法可处理运动障碍物。论文演示了在复杂动态场景中以交互速率进行钢琴搬运规划。

### 改进连续（精确）Voronoi 计算
离散图能廉价地识别 Voronoi 邻居对；精确连续算法随后只需在这些对之间计算平分线——大幅剪枝 O(k²) 的对空间。

### 其他用途
逐特征图可得中轴；马赛克/可视化效果（图版 1：实时 1 万点马赛克）；通过切片堆叠得到多边形模型的 3D 图。

## 意义

本文确立了 GPU 几何计算的**距离网格 + Z-buffer** 范式——将图形管线重新定位为并行距离场求解器。通用性原则（任何可网格化的距离函数）、严格的误差分析（ε 用户可控）、以及 1999 年硬件上的实时性能，使其成为 GPU 近邻查询的参考方法。运动规划应用预示了后来机器人与游戏中基于 GPU 的势场和间隙场方法。

