# Scaling Mesh Generation via Compressive Tokenization

> Source: arXiv:2411.07025v1 [cs.GR] — https://arxiv.org/abs/2411.07025 (project: https://whaohan.github.io/bpt)
> Collected: 2026-07-15
> Published: 2024-11-11

Authors: Haohan Weng, Zibo Zhao, Biwen Lei, Xianghui Yang, Jian Liu, Zeqiang Lai, Zhuo Chen, Yuhong Liu, Jie Jiang, Chunchao Guo, Tong Zhang, Shenghua Gao, C. L. Philip Chen (South China University of Technology, ShanghaiTech, University of Hong Kong, Tencent Hunyuan).

## Abstract

We propose a compressive yet effective mesh representation, Blocked and Patchified Tokenization (BPT), facilitating the generation of meshes exceeding 8k faces. BPT compresses mesh sequences by employing block-wise indexing and patch aggregation, reducing their length by approximately 75% compared to the original sequences. This compression milestone unlocks the potential to utilize mesh data with significantly more faces, thereby enhancing detail richness and improving generation robustness. Empowered with the BPT, we have built a foundation mesh generative model training on scaled mesh data to support flexible control for point clouds and images. Our model demonstrates the capability to generate meshes with intricate details and accurate topology, achieving SoTA performance on mesh generation and reaching the level for direct product usage.

## 1. Introduction

Meshes are the cornerstone of 3D geometric representation (video games, cinema, simulation), but hand-crafting meshes with functional topology is labor-intensive. Recent work automates mesh sculpting via auto-regressive Transformers that directly generate vertices and faces like a human artist, giving promising results on low-poly meshes.

The foundation of modeling meshes with auto-regressive transformers is **mesh tokenization** — converting a mesh into a 1D sequence.
- **PolyGen, MeshXL** — tokenize by converting vertex coordinates to sorted quantized triplets; learn the sequence with joint or separate auto-regressive transformers.
- **MeshGPT** (and variants) — use an auto-encoder to convert meshes into latent sequences.
- **MeshAnythingV2, EdgeRunner** — improved tokenizations that compress vanilla sequences further.

All of these still produce relatively long sequences, limiting the ability to learn from high-poly meshes. To scale up, a more compressive representation is needed.

We propose **Blocked and Patchified Tokenization (BPT)**:
- Converts Cartesian coordinates to **block-wise indexes** — first attempt to compress mesh tokens at the *vertex level*.
- Selects the vertex connected to the most faces (highest vertex degree) as a **patch center**; faces around it are aggregated as patches — compressing at the *face level*.
- Reduces vanilla sequence length by ~75%, the SoTA compression ratio.

Empowered by BPT, the mesh generative model can use millions of detailed meshes, improving performance and robustness. Demonstrated on conditional mesh generation from point clouds and images, enabling even non-professionals to produce product-ready meshes.

**Contributions:**
- Introduce BPT, a compressive yet effective tokenization with a SoTA ~75% compression ratio.
- Investigate scaling mesh data across diverse face configurations — more faces improves generation performance and robustness.
- Build a mesh foundation model supporting conditional generation from images and point clouds, producing product-ready 3D assets.

## 2. Scaling Data with Compressive Tokenization

- **Extend the training data scope.** Existing mesh generative models are trained predominantly on low-poly meshes (≤ ~4k faces), limiting detail. BPT accommodates meshes exceeding 8k faces, unlocking vast high-quality data.
- **Boosted performance and robustness.** Training the same model on meshes with increasing maximum faces (measured by Hausdorff distance between input point cloud and generated mesh) shows a positive correlation: more faces → better performance and robustness.

## 3. Blocked and Patchified Tokenization (BPT)

Two components: block-wise indexing + patch aggregation. Achieves ~75% compression while preserving mesh topology.

### 3.1 Preliminary

A triangle mesh M = (f₁,…,fₙ) is a composition of faces fᵢ = (vᵢ₁,vᵢ₂,vᵢ₃), each vertex vᵢ = (xᵢ,yᵢ,zᵢ) discretized with 7-bit uniform quantization (resolution r = 128). Vertices are sorted z-y-x low→high; faces ordered by their lowest vertices.

### 3.2 Block-wise Indexing

- **Naive indexing** maps a 3D coordinate to a scalar index Iᵢ ∈ [0, r³−1]. With r=128 that's an unaffordable vocabulary of r³ for a Transformer.
- **Indexing in each block** — partition each axis into B segments of length O. For vertex vᵢ:
  - bᵢ = (xᵢ÷O)·B² + (yᵢ÷O)·B + zᵢ÷O   (block index ∈ [0, B³−1])
  - oᵢ = (xᵢ%O)·O² + (yᵢ%O)·O + zᵢ%O   (offset index ∈ [0, O³−1])
- **Block index compression** — because coords are z-y-x sorted, consecutive vertices frequently fall in the same block; adjacent identical block indexes are merged: (bᵢ,oᵢ,bᵢ,oᵢ₊₁,…) → (bᵢ,oᵢ,oᵢ₊₁,…). A vertex needs at most two tokens. Compression so far ~50%.

### 3.3 Patchified Aggregation

In vanilla representation each vertex appears once per connected face — much redundancy. Aggregate faces connected to the same vertex into a non-overlapping **patch** (analogous to image patch tokenization).

- **Next Patch Prediction** — initialize all faces unvisited; pick the first unvisited face, designate the vertex connected to the most unvisited faces as the patch center v_c. All faces touching v_c form patch P_c = (v_c, v₁, v₂, …, vₙ). Mark visited, repeat by sort order until all faces visited. Center-vertex occurrences drop from ~6 (average) to 1; other vertices drop from #connected-faces to #connected-patches.
- **Separate patches with dual-block indexes** — instead of a special terminator token (which lengthens the sequence), use two block-index vocabularies: one for the center vertex, one for common vertices (offset vocabulary shared). A patch is P_c = (b′_c, o_c, b₁, o₁, …, bₙ, oₙ). Patch aggregation yields another ~50% reduction, and adjacent-face clustering increases spatial locality, easing generation.

### 3.4 Properties of BPT

- **Compactness** — vertex level: ≤ 2 tokens per vertex; face level: patch aggregation removes repeated shared vertices. SoTA compression ratio (Table 1: BPT 0.26 vs EdgeRunner 0.47, MeshAnythingv2 0.46, MeshGPT/PivotMesh 0.67, MeshXL/MeshAnything 1.00). Free training + inference efficiency.
- **Locality** — patches guarantee local structure, avoiding long-range dependency. Measured by Average Vertex Distance to previous t vertices (AVD@t); BPT achieves the lowest AVD across context lengths t, fundamentally reducing incomplete-mesh artifacts seen with Adjacent Mesh Tokenization (AMT).

## 4. Mesh Generation based on BPT

Standard auto-regressive Transformer (params θ) models the token sequence; cross-attention injects condition c, maximizing L(θ) = ∏ p(pᵢ | p₁:ᵢ₋₁, c; θ).

- **Point-cloud → Mesh** — pre-trained point-cloud encoder (Michelangelo-like, larger params); linear projection + layer-norm before cross-attention for stable conditioning. Sample 50k points from the mesh, randomly select 4096 per iteration as the condition.
- **Image → Mesh** — align image latent to point-cloud latent via a DiT diffusion model (Michelangelo-style); conditioned on image features from a pre-trained DINO encoder. Generated point-cloud feature is fed into the trained point-cloud conditional generator.

## 5. Experiments

- **Datasets** — mixture of ShapeNetV2, 3D-FUTURE, Objaverse, Objaverse-XL, plus licensed internal data. Manually filter poor-topology objects (no decimation); filter meshes by tokenized length vs the transformer's 9600 context window. Train on ~1.5M meshes, then fine-tune on 0.3M high-quality meshes.
- **Baselines** — MeshAnything, MeshAnythingV2 (AMT tokenization), EdgeRunner (qualitative only; no public code).
- **Metrics** — Chamfer Distance (CD) and Hausdorff Distance (HD), lower is better, on 1024-dim point clouds sampled from meshes.
- **Implementation** — 24-layer AR Transformer, hidden size 1024, trained on 4× (8×L40) machines ~7 days, batch size 2/GPU, sampling temperature 0.7, flash attention, bf16 mixed precision, AdamW (β₁=0.9, β₂=0.99, lr 1e-4).

### 5.2 Point-cloud → Mesh

Quantitative (Table 2, HD / CD): MeshAnything 0.301 / 0.136; MeshAnythingV2 0.265 / 0.114; **Ours 0.166 / 0.094** — SoTA on both. Baselines trained only on ≤800 / ≤1600 face meshes struggle with detail and produce incomplete meshes; BPT uses many more faces + locality.

### 5.3 Image → Mesh

Compared against EdgeRunner's public gallery (same input images). BPT-trained model produces meshes with more detail that faithfully follow the input image.

### 5.4 Ablation Studies

- **Block/offset size** (fixed |B|·|O|=128): (4,32) HD 0.209; **(8,16) HD 0.166 (best)**; (16,8) HD 0.256. Smaller blocks → higher compression but larger offset vocabulary becomes unaffordable.
- **Truncated training** — training on truncated sequences + sliding-window attention (context 4k, 8k) *reduces* robustness and produces more incomplete meshes. Full sequences are better.
- **Face matters** — maximum faces 1600 / 3200 / 4800 / 8000: performance and robustness improve monotonically with more faces. Scaling mesh data by face count is crucial.

## 6. Related Works

- **3D generation with neural representation** — SDF grids, neural fields; per-shape SDS optimization with 2D diffusion priors; multi-view diffusion (mitigates Janus problem); Large Reconstruction Models (LRM) train Transformers on large data for generic neural 3D representation. These require non-trivial post-conversion (e.g., Marching Cubes) that produces dense, over-smoothed meshes.
- **Native mesh generation** — surface patches, deformed ellipsoids, mesh graphs, BSP; PolyGen / PolyDiff / MeshGPT (limited by single-category datasets like ShapeNet); MeshXL / MeshAnything / PivotMesh (generic, large-scale). This work, with concurrent MeshAnythingV2 / EdgeRunner, optimizes the mesh representation itself for scalability and robustness.

## 7. Conclusion

BPT reduces mesh sequence length by ~75%, unlocking training on meshes over 8k faces and enabling a foundation mesh generative model conditioned on point clouds and images.

**Limitations / future work** — current model (500M params) is still small; more scaling experiments planned. Explore other sequence-modeling architectures to better exploit the inductive bias of meshes.
