# BPT — Scaling Native Mesh Generation via Compressive Tokenization

> Sources: Weng, Zhao, Lei, Yang, et al. (SCUT / ShanghaiTech / HKU / Tencent Hunyuan), 2024-11-11
> Raw: [BPT raw extract](../../raw/deep-learning/2024-11-11-bpt-scaling-mesh-generation-compressive-tokenization.md)
> Updated: 2026-07-15 (appended Chinese version)

## Overview

BPT (Blocked and Patchified Tokenization) is a mesh representation that lets auto-regressive Transformers generate **artist-style triangle meshes directly** — emitting vertices and faces as a token sequence, the way a human modeler builds topology — rather than producing a neural field that must be post-converted. Its key contribution is a tokenization that compresses the raw mesh sequence by **~75%** (compression ratio 0.26, the best among mesh tokenizers), which is what unlocks training on meshes exceeding **8k faces**. The central empirical claim is a scaling result: as the maximum face count of training meshes rises (1600 → 8000), generation quality and robustness improve monotonically, so the compact representation is the enabler for high-poly data. Built on BPT, the authors train a ~500M-param foundation model that generates product-ready meshes conditioned on point clouds or images, achieving SoTA Hausdorff/Chamfer distance over MeshAnything(V2).

## Why Tokenization Is the Bottleneck

To model a mesh with an auto-regressive Transformer, the mesh must first become a 1D token sequence. A triangle mesh M = (f₁,…,fₙ) is a list of faces, each face three vertices, each vertex a 3D coordinate quantized to 7 bits (resolution 128). Vertices are sorted z-y-x; faces ordered by lowest vertex.

The naive encoding is enormously redundant, in two ways:
1. **Coordinate cost** — a raw scalar index over a 128³ grid needs a vocabulary of 128³, which is infeasible for a Transformer softmax.
2. **Vertex repetition** — each vertex is re-emitted once for every face it touches (≈6 on average), so the sequence is far longer than the geometry warrants.

Sequence length is the hard constraint: it caps how many faces fit in the context window, and long sequences force the model to learn long-range dependencies. Prior tokenizers chipped at this — MeshGPT/PivotMesh reach 0.67, MeshAnythingV2 (AMT) and EdgeRunner ~0.46–0.47 — but all still leave meshes too long to train on high-poly data.

## The Two Compression Mechanisms

BPT attacks both redundancies, roughly halving the sequence twice.

**1. Block-wise indexing (vertex level, ~50%).** Partition each axis into B segments of length O (so B·O = 128). A vertex becomes a *(block index, offset index)* pair: the block index locates a coarse cell (∈ [0, B³−1]), the offset locates the vertex within it (∈ [0, O³−1]). This keeps both vocabularies affordable. Because vertices are z-y-x sorted, consecutive vertices usually share a block, so runs of identical block indexes are merged — a vertex then costs at most two tokens, often effectively one. Ablation: (|B|,|O|) = (8,16) is the sweet spot; smaller blocks compress more but blow up the offset vocabulary and hurt generation.

**2. Patchified aggregation (face level, another ~50%).** Instead of re-listing a vertex per face, aggregate all faces sharing a high-degree vertex into a non-overlapping **patch**, analogous to image-patch tokenization. The algorithm greedily picks, among unvisited faces, the vertex touching the most unvisited faces as the **patch center** v_c, emits its fan of faces as P_c = (v_c, v₁, …, vₙ), marks them visited, and repeats. The center's occurrences collapse from ~6 to 1; other vertices drop from #connected-faces to #connected-patches. Patch boundaries are marked *without* a special terminator token — instead a **dual-block-index** scheme uses one block-index vocabulary for center vertices and another for common vertices (offsets shared), so the start of a patch is self-signalling.

The combined result is the 0.26 compression ratio in the paper's Table 1.

## Why It Also Helps Learning: Locality

Compression is not the only payoff. Because a patch is a spatially local fan of faces, adjacent tokens correspond to nearby geometry. The paper quantifies this with **AVD@t** (average distance between a vertex and its previous t vertices) and shows BPT has the lowest AVD across context lengths. High locality means the Transformer rarely needs long-range dependencies, which the authors argue is *why* BPT-based models produce fewer incomplete meshes than Adjacent Mesh Tokenization (AMT). So the representation buys both shorter sequences and an easier learning problem.

## The Scaling Claim

The paper's thesis is that a compact representation is valuable primarily because it *unlocks better data*. Training the same architecture with increasing maximum face counts (1600, 3200, 4800, 8000) yields monotonically better Hausdorff distance between input point clouds and generated meshes. Low-poly-only training (the regime prior methods were stuck in) simply cannot express intricate detail. A related ablation shows the "cheap" alternative — training on truncated sequences with sliding-window attention — actually *hurts* robustness and produces more incomplete meshes, so honest full-sequence high-poly training (which BPT makes affordable) is the right lever.

## The Generative Model

A standard auto-regressive Transformer (24 layers, hidden 1024, ~500M params) models the BPT sequence, with cross-attention injecting the condition c and maximizing ∏ p(pᵢ | p₁:ᵢ₋₁, c). Two conditioning modalities:

- **Point-cloud → mesh** — a Michelangelo-style pre-trained point-cloud encoder provides the condition (50k points sampled per mesh, 4096 randomly used per step); a linear projection + layer-norm stabilizes injection.
- **Image → mesh** — a DiT diffusion model (conditioned on DINO image features) generates the point-cloud latent, which is then fed into the point-cloud-conditioned generator. So image conditioning is bootstrapped on top of the point-cloud model rather than trained directly.

Trained on ~1.5M meshes (ShapeNetV2, 3D-FUTURE, Objaverse, Objaverse-XL, licensed data; filtered by tokenized length against a 9600 context window), then fine-tuned on 0.3M high-quality meshes. Results: HD/CD of 0.166 / 0.094 vs MeshAnythingV2's 0.265 / 0.114 and MeshAnything's 0.301 / 0.136 — SoTA on both, with qualitatively cleaner topology and more faithful image following than EdgeRunner.

## Positioning vs Neural-Field 3D Generation

BPT sits on the "native mesh generation" side of 3D generation, distinct from the neural-representation lineage (SDF grids, neural fields, LRMs, multi-view/SDS diffusion). Neural-field methods generate an implicit representation that must be meshed by post-processing (e.g., Marching Cubes), which tends to yield dense, over-smoothed geometry without artist-quality topology. BPT instead generates the mesh connectivity directly, targeting product-ready assets. Its direct lineage is PolyGen/MeshGPT → MeshXL/MeshAnything/PivotMesh, with MeshAnythingV2 (AMT) and EdgeRunner as concurrent tokenization competitors it outperforms on compression.

## Limitations

The 500M-param model is acknowledged as small; further scaling is future work. The authors also flag exploring architectures beyond a vanilla AR Transformer to better exploit meshes' inductive bias.

## See Also

- [The Transformer Architecture](transformer-architecture.md) — the auto-regressive backbone BPT tokens are fed into; BPT's whole design goal (short sequences, locality) is about making mesh generation tractable for this architecture.
- [DeepSDF — Learning Continuous SDFs for Shape Representation](deep-sdf.md) — the neural-field alternative to native mesh generation; represents shapes implicitly and requires post-conversion to a mesh, the exact pipeline BPT positions against.
- [NGLOD — Neural Geometric Level of Detail](nglod-neural-geometric-level-of-detail.md) — another neural-implicit 3D shape representation (octree-of-features SDF); contrasts with BPT's explicit, artist-topology mesh output.

---

# 中文版本

# BPT：用压缩式标记化扩展原生网格生成

> 来源：Weng、Zhao、Lei、Yang 等（华南理工大学 / 上海科技大学 / 香港大学 / 腾讯混元），2024-11-11
> 原始资料：[BPT raw extract](../../raw/deep-learning/2024-11-11-bpt-scaling-mesh-generation-compressive-tokenization.md)

## 概述

BPT（Blocked and Patchified Tokenization，分块与拼片式标记化）是一种网格表示方法，让自回归 Transformer 能够**直接生成美术风格的三角网格**——像人类建模师搭建拓扑那样，以标记序列的形式逐个吐出顶点与面片——而不是先生成一个还需后处理转换的神经场。它的核心贡献是一种标记化方法，将原始网格序列压缩约 **75%**（压缩比 0.26，是所有网格标记化方法中最优的），正是这一点解锁了在**超过 8k 面片**的网格上进行训练的能力。论文的核心经验性论断是一条扩展规律：随着训练网格的最大面片数上升（1600 → 8000），生成质量与鲁棒性单调提升，因此这种紧凑的表示正是高面数（high-poly）数据得以利用的使能因素。在 BPT 的基础上，作者训练了一个约 500M 参数的基础模型，可在点云或图像条件下生成可直接用于产品的网格，在 Hausdorff / Chamfer 距离上超越 MeshAnything(V2)，达到当时的最优水平。

## 为什么标记化是瓶颈

要用自回归 Transformer 建模网格，首先必须把网格变成一维标记序列。三角网格 M = (f₁,…,fₙ) 是一系列面片，每个面片有三个顶点，每个顶点是一个量化到 7 比特（分辨率 128）的 3D 坐标。顶点按 z-y-x 排序，面片按其最低顶点排序。

朴素的编码方式存在两方面的巨大冗余：
1. **坐标开销** —— 在 128³ 网格上使用原始标量索引需要 128³ 大小的词表，这对 Transformer 的 softmax 是不可行的。
2. **顶点重复** —— 每个顶点会被它所连接的每个面片各吐出一次（平均约 6 次），使序列远远长于几何本身所需。

序列长度是硬约束：它决定了上下文窗口能容纳多少面片，而长序列还迫使模型去学习长程依赖。此前的标记化方法在这方面有所改进——MeshGPT/PivotMesh 达到 0.67，MeshAnythingV2（AMT）与 EdgeRunner 约为 0.46–0.47——但都仍使网格序列过长，无法在高面数数据上训练。

## 两种压缩机制

BPT 同时攻击这两类冗余，大致把序列长度砍掉两个「一半」。

**1. 分块索引（顶点层面，约 50%）。** 将每个坐标轴划分为 B 段，每段长度为 O（因此 B·O = 128）。一个顶点被表示为一个 *(块索引, 偏移索引)* 对：块索引定位到一个粗粒度单元（∈ [0, B³−1]），偏移索引在该单元内定位顶点（∈ [0, O³−1]）。这使两个词表都保持在可承受范围内。由于顶点按 z-y-x 排序，相邻顶点通常落在同一个块中，于是相同块索引的连续段被合并——这样一个顶点最多只需两个标记，很多时候实际只需一个。消融实验：(|B|,|O|) = (8,16) 是最佳平衡点；块更小则压缩更多，但偏移词表会爆炸并损害生成质量。

**2. 拼片式聚合（面片层面，再约 50%）。** 与其为每个面片重复列出顶点，不如把共享某个高连接度顶点的所有面片聚合成一个不重叠的**拼片（patch）**，类比于图像的分块标记化。算法贪心地在未访问的面片中挑选连接了最多未访问面片的顶点作为**拼片中心** v_c，将其面片扇（fan）吐出为 P_c = (v_c, v₁, …, vₙ)，标记为已访问，然后重复。中心顶点的出现次数从约 6 次坍缩为 1 次；其他顶点则从「连接面片数」降为「连接拼片数」。拼片边界的标记*无需*特殊终止符——而是采用**双块索引（dual-block-index）** 方案：一套块索引词表用于中心顶点，另一套用于普通顶点（偏移词表共享），因此拼片的起始是自带信号的。

两者结合即得到论文表 1 中 0.26 的压缩比。

## 它为何也有助于学习：局部性

压缩并非唯一收益。由于一个拼片是空间上局部的面片扇，相邻的标记对应着邻近的几何。论文用 **AVD@t**（某顶点与其前 t 个顶点之间的平均距离）来量化这一点，并表明在各种上下文长度下 BPT 都具有最低的 AVD。高局部性意味着 Transformer 很少需要长程依赖，作者认为这正是基于 BPT 的模型比基于相邻网格标记化（Adjacent Mesh Tokenization, AMT）的模型产生更少残缺网格的*原因*。因此这种表示同时带来了更短的序列和更容易的学习问题。

## 扩展性论断

论文的主旨是：紧凑表示之所以有价值，主要在于它*解锁了更优质的数据*。用同一架构在逐渐增大的最大面片数（1600、3200、4800、8000）下训练，得到的输入点云与生成网格之间的 Hausdorff 距离单调下降。仅用低面数训练（此前方法被困住的状态）根本无法表达精细细节。一项相关消融实验表明，那种「省事」的替代方案——在截断序列上训练并用滑动窗口注意力推理——反而*损害*鲁棒性并产生更多残缺网格，因此老老实实地做全序列高面数训练（BPT 使之变得可负担）才是正确的着力点。

## 生成模型

一个标准的自回归 Transformer（24 层，隐藏维度 1024，约 500M 参数）建模 BPT 序列，通过交叉注意力注入条件 c，最大化 ∏ p(pᵢ | p₁:ᵢ₋₁, c)。两种条件模态：

- **点云 → 网格** —— 采用一个 Michelangelo 风格的预训练点云编码器提供条件（每个网格采样 5 万点，每步随机使用 4096 点）；在交叉注意力前加入线性投影 + LayerNorm 以稳定条件注入。
- **图像 → 网格** —— 用一个 DiT 扩散模型（以 DINO 图像特征为条件）生成点云隐变量，再送入点云条件生成器。因此图像条件是在点云模型之上「自举（bootstrapped）」出来的，而非直接训练。

在约 150 万网格上训练（ShapeNetV2、3D-FUTURE、Objaverse、Objaverse-XL 以及授权数据；按标记化长度相对 9600 的上下文窗口进行过滤），随后在 30 万高质量网格上微调。结果：HD/CD 为 0.166 / 0.094，对比 MeshAnythingV2 的 0.265 / 0.114 与 MeshAnything 的 0.301 / 0.136——两项指标均为最优，且在定性上拓扑更干净、比 EdgeRunner 更忠实地贴合输入图像。

## 与神经场 3D 生成的定位对比

BPT 处于 3D 生成中「原生网格生成」的一侧，区别于神经表示这一谱系（SDF 网格、神经场、大重建模型 LRM、多视图 / SDS 扩散）。神经场方法生成的是隐式表示，必须经后处理（如 Marching Cubes）网格化，往往产生致密、过度平滑、缺乏美术级拓扑的几何。BPT 则直接生成网格的连接关系，面向可直接用于产品的资产。它的直接谱系是 PolyGen/MeshGPT → MeshXL/MeshAnything/PivotMesh，而 MeshAnythingV2（AMT）与 EdgeRunner 是同期的标记化竞争者，BPT 在压缩率上优于它们。

## 局限性

作者承认 500M 参数的模型仍然偏小；进一步的扩展是未来工作。他们还指出可以探索超越普通自回归 Transformer 的架构，以更好地利用网格的归纳偏置。

## 另请参阅

- [The Transformer Architecture](transformer-architecture.md) —— BPT 标记所馈入的自回归骨干网络；BPT 的整个设计目标（短序列、局部性）就是为了让网格生成对这一架构变得可处理。
- [DeepSDF — Learning Continuous SDFs for Shape Representation](deep-sdf.md) —— 原生网格生成的神经场替代方案；以隐式方式表示形状，需要后处理转换为网格，正是 BPT 所对标的那条流水线。
- [NGLOD — Neural Geometric Level of Detail](nglod-neural-geometric-level-of-detail.md) —— 另一种神经隐式 3D 形状表示（八叉树特征 SDF）；与 BPT 显式的、具备美术级拓扑的网格输出形成对比。
