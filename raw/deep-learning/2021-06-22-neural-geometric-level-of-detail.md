# Neural Geometric Level of Detail: Real-time Rendering with Implicit 3D Shapes

> Source: Takikawa, Litalien, Yin, Kreis, Loop, Nowrouzezahrai, Jacobson, McGuire, Fidler (NVIDIA / University of Toronto / McGill University / Vector Institute), CVPR 2021 — https://nv-tlabs.github.io/nglod
> Collected: 2026-07-04
> Published: 2021-06-22

## Abstract

Neural signed distance functions (SDFs) are emerging as an effective representation for 3D shapes. State-of-the-art methods typically encode the SDF with a large, fixed-size neural network to approximate complex shapes with implicit surfaces. Rendering with these large networks is, however, computationally expensive since it requires many forward passes through the network for every pixel, making these representations impractical for real-time graphics.

We introduce an efficient neural representation that, for the first time, enables real-time rendering of high-fidelity neural SDFs, while achieving state-of-the-art geometry reconstruction quality. We represent implicit surfaces using an octree-based feature volume which adaptively fits shapes with multiple discrete levels of detail (LODs), and enables continuous LOD with SDF interpolation. We further develop an efficient algorithm to directly render our novel neural SDF representation in real-time by querying only the necessary LODs with sparse octree traversal. We show that our representation is 2–3 orders of magnitude more efficient in terms of rendering speed compared to previous works. Furthermore, it produces state-of-the-art reconstruction quality for complex shapes under both 3D geometric and 2D image-space metrics.

## 1. Introduction

Advanced geometric modeling and rendering techniques in computer graphics use 3D shapes with complex details, arbitrary topology, and quality, usually leveraging polygon meshes. However, it is non-trivial to adapt those representations to learning-based approaches since they lack differentiability, and thus cannot easily be used in computer vision applications such as learned image-based 3D reconstruction. Recently, neural approximations of signed distance functions (neural SDFs) have emerged as an attractive choice to scale up computer vision and graphics applications. Prior works [36, 31, 6, 8] have shown that neural networks can encode accurate 3D geometry without restrictions on topology or resolution by learning the SDF, which defines a surface by its zero level-set. These works commonly use a large, fixed-size multi-layer perceptron (MLP) as the learned distance function.

Directly rendering and probing neural SDFs typically relies on sphere tracing [17], a root-finding algorithm that can require hundreds of SDF evaluations per pixel to converge. As a single forward pass through a large MLP-based SDF can require millions of operations, neural SDFs quickly become impractical for real-time graphics applications as the cost of computing a single pixel inflates to hundreds of millions of operations. Works such as Davies et al. [8] circumvent this issue by using a small neural network to overfit single shapes, but this comes at the cost of generality and reconstruction quality. Previous approaches also use fixed-size neural networks, making them unable to express geometry with complexity exceeding the capacity of the network.

In this paper, we present a novel representation for neural SDFs that can adaptively scale to different levels of detail (LODs) and reconstruct highly detailed geometry. Our method can smoothly interpolate between different scales of geometry (see Figure 1) and can be rendered in real-time with a reasonable memory footprint. Similar to Davies et al. [8], we also use a small MLP to make sphere tracing practical, but without sacrificing quality or generality.

We take inspiration from classic surface extraction mechanisms [26, 12] which use quadrature and spatial data structures storing distance values to finely discretize the Euclidean space such that simple, linear basis functions can reconstruct the geometry. In such works, the resolution or tree depth determines the geometric level of detail (LOD) and different LODs can be blended with interpolation. However, they usually require high tree depths to recreate a solution with satisfying quality.

In contrast, we discretize the space by using a sparse voxel octree (SVO) and we store learned feature vectors instead of signed distance values. These vectors can be decoded into scalar distances using a shallow MLP, allowing us to truncate the tree depth while inheriting the advantages of classic approaches (e.g., LOD). We additionally develop a ray traversal algorithm tailored to our architecture, which allows us to render geometry close to 100× faster than DeepSDF [36]. Although direct comparisons with neural volumetric rendering methods are not possible, we report frametimes over 500× faster than NeRF [32] and 50× faster than NSVF [24] in similar experimental settings.

In summary, our contributions are as follows:

- We introduce the first real-time rendering approach for complex geometry with neural SDFs.
- We propose a neural SDF representation that can efficiently capture multiple LODs, and reconstruct 3D geometry with state-of-the-art quality (see Figure 2).
- We show that our architecture can represent 3D shapes in a compressed format with higher visual fidelity than traditional methods, and generalizes across different geometries even from a single learned example.

Due to the real-time nature of our approach, we envision this as a modular building block for many downstream applications, such as scene reconstruction from images, robotics navigation, and shape analysis.

## 2. Related Work

Our work is most related to prior research on mesh simplification for level of detail, 3D neural shape representations, and implicit neural rendering.

**Level of Detail.** Level of Detail (LOD) [27] in computer graphics refers to 3D shapes that are filtered to limit feature variations, usually to approximately twice the pixel size in image space. This mitigates flickering caused by aliasing, and accelerates rendering by reducing model complexity. While signal processing techniques can filter textures [46], geometry filtering is representation-specific and challenging. One approach is mesh decimation, where a mesh is simplified to a budgeted number of faces, vertices, or edges. Classic methods [14, 18] greedily remove mesh elements with the smallest impact on geometric accuracy. More recent methods optimize for perceptual metrics [23, 22, 7] or focus on topology [29]. Meshes suffer from discretization errors under low memory constraints and have difficulty blending between LODs. In contrast, SDFs can represent smooth surfaces with less memory and smoothly blend between LODs to reduce aliasing. Past works [40, 44] have also shown impressive performance on compressing grid SDFs. Our neural SDFs inherit these properties.

**Neural Implicit Surfaces.** Implicit surface-based methods encode geometry in latent vectors or neural network weights, which parameterize surfaces through level-sets. Seminal works [36, 31, 6] learn these iso-surfaces by encoding the shapes into latent vectors using an auto-decoder—a large MLP which outputs a scalar value conditional on the latent vector and position. Another concurrent line of work [43, 41] uses periodic functions resulting in large improvements in reconstruction quality. Davies et al. [8] proposes to overfit neural networks to single shapes, allowing a compact MLP to represent the geometry. Works like Curriculum DeepSDF [10] encode geometry in a progressively growing network, but discard intermediate representations. BSP-Net and CvxNet [5, 9] learn implicit geometry with space-partitioning trees. PIFu [38, 39] learns features on a dense 2D grid with depth as an additional input parameter, while other works learn these on sparse regular [15, 3, 20] or deformed [13] 3D grids. PatchNets [45] learn surface patches, defined by a point cloud of features. Most of these works rely on an iso-surface extraction algorithm like Marching Cubes [26] to create a dense surface mesh to render the object. In contrast, in this paper we present a method that directly renders the shape at interactive rates.

**Neural Rendering for Implicit Surfaces.** Many works focus on rendering neural implicit representations. SRN [42] renders implicit surfaces by directly predicting depth. Niemeyer et al. [34] proposes a differentiable renderer for implicit surfaces using ray marching. DIST [25] and SDFDiff [21] present differentiable renderers for SDFs using sphere tracing. These differentiable renderers are agnostic to the ray-tracing algorithm; they only require the differentiability with respect to the ray-surface intersection. As such, we can leverage the same techniques proposed in these works to make our renderer also differentiable. NeRF [32] learns geometry as density fields and uses ray marching to visualize them. IDR [47] attaches an MLP-based shading function to a neural SDF, disentangling geometry and shading. NSVF [24] is similar to our work in the sense that it also encodes feature representations with a sparse octree. In contrast to NSVF, our work enables level of detail and uses sphere tracing, which allows us to separate out the geometry from shading and therefore optimize ray tracing, something not possible in a volumetric rendering framework. As mentioned previously, our renderer is two orders of magnitude faster compared to numbers reported in NSVF [24].

## 3. Method

Our goal is to design a representation which reconstructs detailed geometry and enables continuous level of detail, all whilst being able to render at interactive rates. Figure 3 shows a visual overview of our method. Section 3.1 provides a background on neural SDFs and its limitations. We then present our method which encodes the neural SDF in a sparse voxel octree in Section 3.2 and provide training details in Section 3.3. Our rendering algorithm tailored to our representation is described in Section 3.4.

### 3.1. Neural Signed Distance Functions (SDFs)

SDFs are functions `f: R³ → R` where `d = f(x)` is the shortest signed distance from a point `x` to a surface `S = ∂M` of a volume `M ⊂ R³`, where the sign indicates whether `x` is inside or outside of `M`. As such, `S` is implicitly represented as the zero level-set of `f`:

```
S = { x ∈ R³ | f(x) = 0 }.   (1)
```

A neural SDF encodes the SDF as the parameters `θ` of a neural network `fθ`. Retrieving the signed distance for a point `x ∈ R³` amounts to computing `fθ(x) = d̂`. The parameters `θ` are optimized with the loss `J(θ) = E_{x,d}[L(fθ(x), d)]`, where `d` is the ground-truth signed distance and `L` is some distance metric such as L2-distance. An optional input "shape" feature vector `z ∈ R^m` can be used to condition the network to fit different shapes with a fixed `θ`.

To render neural SDFs directly, ray-tracing can be done with a root-finding algorithm such as sphere tracing [17]. This algorithm can perform up to a hundred distance queries per ray, making standard neural SDFs prohibitively expensive if the network is large and the distance query is too slow. Using small networks can speed up this iterative rendering process, but the reconstructed shape may be inaccurate. Moreover, fixed-size networks are unable to fit highly complex shapes and cannot adapt to simple or far-away objects where visual details are unnecessary.

In the next section, we describe a framework that addresses these issues by encoding the SDF using a sparse voxel octree, allowing the representation to adapt to different levels of detail and to use shallow neural networks to encode geometry whilst maintaining geometric accuracy.

### 3.2. Neural Geometric Levels of Detail

**Framework.** Similar to standard neural SDFs, we represent SDFs using parameters of a neural network and an additional learned input feature which encodes the shape. Instead of encoding shapes using a single feature vector `z` as in DeepSDF [36], we use a feature volume which contains a collection of feature vectors, which we denote by `Z`.

We store `Z` in a sparse voxel octree (SVO) spanning the bounding volume `B = [-1, 1]³`. Each voxel `V` in the SVO holds a learnable feature vector `z_V^(j) ∈ Z` at each of its eight corners (indexed by `j`), which are shared if neighbour voxels exist. Voxels are allocated only if the voxel `V` contains a surface, making the SVO sparse.

Each level `L ∈ N` of the SVO defines a LOD for the geometry. As the tree depth `L` in the SVO increases, the surface is represented with finer discretization, allowing reconstruction quality to scale with memory usage. We denote the maximum tree depth as `L_max`. We additionally employ small MLP neural networks `f_{θ_{1:L_max}}`, denoted as decoders, with parameters `θ_{1:L_max} = {θ_1, …, θ_{L_max}}` for each LOD.

To compute an SDF for a query point `x ∈ R³` at the desired LOD `L`, we traverse the tree up to level `L` to find all voxels `V_{1:L} = {V_1, …, V_L}` containing `x`. For each level `ℓ ∈ {1, …, L}`, we compute a per-voxel shape vector `ψ(x; ℓ, Z)` by trilinearly interpolating the corner features of the voxels at `x`. We sum the features across the levels to get `z(x; L, Z) = Σ_{ℓ=1}^{L} ψ(x; ℓ, Z)`, and pass them into the MLP with LOD-specific parameters `θ_L`. Concretely, we compute the SDF as:

```
d̂_L = f_{θ_L}([x, z(x; L, Z)]),   (2)
```

where `[·, ·]` denotes concatenation. This summation across LODs allows meaningful gradients to propagate across LODs, helping especially coarser LODs.

Since our shape vectors `z_V^(j)` now only represent small surface segments instead of entire shapes, we can move the computational complexity out of the neural network `fθ` and into the feature vector query `ψ: R³ → R^m`, which amounts to a SVO traversal and a trilinear interpolation of the voxel features. This key design decision allows us to use very small MLPs, enabling significant speed-ups without sacrificing reconstruction quality.

**Level Blending.** Although the levels of the octree are discrete, we are able to smoothly interpolate between them. To obtain a desired continuous LOD `L̃ ≥ 1`, we blend between different discrete octree LODs `L` by linearly interpolating the corresponding predicted distances:

```
d̂_{L̃} = (1 − α) d̂_{L*} + α d̂_{L*+1},   (3)
```

where `L* = ⌊L̃⌋` and `α = L̃ − ⌊L̃⌋` is the fractional part, allowing us to smoothly transition between LODs (see Figure 1). This simple blending scheme only works for SDFs, and does not work well for density or occupancy and is ill-defined for meshes and point clouds. We discuss how we set the continuous LOD `L̃` at render-time in Section 3.4.

### 3.3. Training

We ensure that each discrete level `L` of the SVO represents valid geometry by jointly training each LOD. We do so by computing individual losses at each level and summing them across levels:

```
J(θ, Z) = E_{x,d} [ Σ_{L=1}^{L_max} ‖ f_{θ_L}([x, z(x; L, Z)]) − d ‖² ].   (4)
```

We then stochastically optimize the loss function with respect to both `θ_{1:L_max}` and `Z`. The expectation is estimated with importance sampling for the points `x ∈ B`. We use samples from a mixture of three distributions: uniform samples in `B`, surface samples, and perturbed surface samples. We detail these sampling algorithms and specific training hyperparameters in the supplementary materials.

### 3.4. Interactive Rendering

**Sphere Tracing.** We use sphere tracing [17] to render our representation directly. Rendering an SVO-based SDF using sphere tracing, however, raises some technical implications that need to be addressed. Typical SDFs are defined on all of `R³`. In contrast, our SVO SDFs are defined only for voxels `V` which intersect the surface geometry. Therefore, proper handling of distance queries made in empty space is required. One option is to use a constant step size, i.e. ray marching, but there is no guarantee the trace will converge because the step can overshoot.

Instead, at the beginning of the frame we first perform a ray-SVO intersection (details below) to retrieve every voxel `V` at each resolution `ℓ` that intersects with the ray. Formally, if `r(t) = x_0 + t·d, t > 0` is a ray with origin `x_0 ∈ R³` and direction `d ∈ R³`, we let `V_ℓ(r)` denote the depth-ordered set of intersected voxels by `r` at level `ℓ`.

Each voxel in `V_ℓ(r)` contains the intersected ray index, voxel position, parent voxel, and pointers to the eight corner feature vectors `z_V^(j)`. We retrieve pointers instead of feature vectors to save memory. The feature vectors are stored in a flattened array, and the pointers are precalculated in an initialization step by iterating over all voxels and finding corresponding indices to the features in each corner.

**Adaptive Ray Stepping.** For a given ray in a sphere trace iteration `k`, we perform a ray-AABB intersection [28] against the voxels in the target LOD level `L` to retrieve the first voxel `V*_L ∈ V_L(r)` that hits. If `x_k ∉ V*_L`, we advance `x` to the ray-AABB intersection point. If `x_k ∈ V*_L`, we query our feature volume. We recursively retrieve all parent voxels `V*_ℓ` corresponding to the coarser levels `ℓ ∈ {1, …, L−1}`, resulting in a collection of voxels `V*_{1:L}`. We then sum the trilinearly interpolated features at each node. Note the parent nodes always exist by construction. The MLP `f_{θ_L}` then produces a conservative distance `d̂_L` to move in direction `d`, and we take a standard sphere tracing step: `x_{k+1} ← x_k + d̂_L · d`. If `x_{k+1}` is now in empty space, we skip to the next voxel in `V_L(r)` along the ray and discard the ray `r` if none exists. If `x_{k+1}` is inside a voxel, we perform a sphere trace step. This repeats until all rays miss or if a stopping criterion is reached to recover a hit point `x* ∈ S`. The process is illustrated in Figure 4. This adaptive stepping enables voxel sparsity by never having to query in empty space, allowing a minimal storage for our representation. We detail the stopping criterion in the supplementary material.

**Sparse Ray-Octree Intersection.** We now describe our novel ray-octree intersection algorithm that makes use of a breadth-first traversal strategy and parallel scan kernels [30] to achieve high performance on modern graphics hardware. Algorithm 1 provides pseudocode of our algorithm. We provide subroutine details in the supplemental material.

```
Algorithm 1 Iterative, parallel, breadth-first octree traversal
1: procedure RAYTRACE_OCTREE(L, R)
2:   N(0)_i ← {i, 0}, i = 0, …, |R|−1
3:   for ℓ = 0 to L do
4:     D ← DECIDE(R, N(ℓ), ℓ)
5:     S ← EXCLUSIVE_SUM(D)
6:     if ℓ = L then
7:       N(ℓ) ← COMPACTIFY(N(ℓ), D, S)
8:     else
9:       N(ℓ+1) ← SUBDIVIDE(N(ℓ), D, S)
```

This algorithm first generates a set of rays `R` (indexed by `i`) and stores them in an array `N(0)` of ray-voxel pairs, which are proposals for ray-voxel intersections. We initialize each `N(0)_i ∈ N(0)` with the root node, the octree's top-level voxel (line 2). Next, we iterate over the octree levels `ℓ` (line 3). In each iteration, we determine the ray-voxel pairs that result in intersections in `DECIDE`, which returns a list of decisions `D` with `D_j = 1` if the ray intersects the voxel and `D_j = 0` otherwise (line 4). Then, we use `EXCLUSIVE_SUM` to compute the exclusive sum `S` of list `D`, which we feed into the next two subroutines (line 5). If we have not yet reached our desired LOD level `L`, we use `SUBDIVIDE` to populate the next list `N(ℓ+1)` with child voxels of those `N(ℓ)_j` that the ray intersects and continue the iteration (line 9). Otherwise, we use `COMPACTIFY` to remove all `N(ℓ)_j` that do not result in an intersection (line 7). The result is a compact, depth-ordered list of ray-voxel intersections for each level of the octree. Note that by analyzing the octant of space that the ray origin falls into inside the voxel, we can order the child voxels so that the list of ray-voxel pairs `N(L)` will be ordered by distance to the ray origin.

**LOD Selection.** We choose the LOD `L̃` for rendering with a depth heuristic, where `L̃` transitions linearly with user-defined thresholds based on distance to object. More principled approaches exist [2], but we leave the details up to the user to choose an algorithm that best suits their needs.

## 4. Experiments

We perform several experiments to showcase the effectiveness of our architecture. We first fit our model to 3D mesh models from datasets including ShapeNet [4], Thingi10K [48], and select models from TurboSquid, and evaluate them based on both 3D geometry-based metrics as well as rendered image-space metrics. We also demonstrate that our model is able to fit complex analytic signed distance functions with unique properties from Shadertoy. We additionally show results on real-time rendering, generalization to multiple shapes, and geometry simplification.

The MLP used in our experiments has only a single hidden layer with dimension `h = 128` with a ReLU activation in the intermediate layer, thereby being significantly smaller and faster to run than the networks used in the baselines we compare against, as shown in our experiments. We use a SVO feature dimension of `m = 32`. We initialize voxel features `z ∈ Z` using a Gaussian prior with `σ = 0.01`.

### 4.1. Reconstructing 3D Datasets

We fit our architecture on several different 3D datasets, to evaluate the quality of the reconstructed surfaces. We compare against baselines including DeepSDF [36], Fourier Feature Networks [43], SIREN [41], and Neural Implicits (NI) [8]. These architectures show state-of-the-art performance on overfitting to 3D shapes and also have source code available. We reimplement these baselines to the best of our ability using their source code as references, and provide details in the supplemental material.

**Mesh Datasets.** Table 1 shows overall results across ShapeNet, Thingi10K, and TurboSquid. We sample 150, 32, and 16 shapes respectively from each dataset, and overfit to each shape using 100, 100 and 600 epochs respectively. For ShapeNet150, we use 50 shapes each from the car, airplane and chair categories. For Thingi32, we use 32 shapes tagged as scans. ShapeNet150 and Thingi32 are evaluated using Chamfer-L1 distance (multiplied by 10³) and intersection over union over the uniformly sampled points (gIoU). TurboSquid has much more interesting surface features, so we use both the 3D geometry-based metrics as well as image-space metrics based on 32 multi-view rendered images. Specifically, we calculate intersection over union for the segmentation mask (iIoU) and image-space normal alignment using L2-distance on the mask intersection. The shape complexity roughly increases over the datasets. We train 5 LODs for ShapeNet150 and Thingi32, and 6 LODs for TurboSquid. For dataset preparation, we follow DualSDF [16] and normalize the mesh, remove internal triangles, and sign the distances with ray stabbing [35].

Storage (KB) corresponds to the sum of the decoder size and the representation, assuming 32-bit precision. For our architecture, the decoder parameters consist of 90 KB of the storage impact, so the effective storage size is smaller for lower LODs since the decoder is able to generalize to multiple shapes. The # Inference Params. are the number of parameters required for the distance query, which roughly correlates to the number of flops required for inference.

Across all datasets and metrics, we achieve state-of-the-art results. Notably, our representation shows better results starting at the third LOD, where we have minimal storage impact. We also note our inference costs are fixed at 4 737 floats across all resolutions, requiring 99% less inference parameters compared to FFN [43] and 37% less than Neural Implicits [8], while showing better reconstruction quality (see Figure 5 for a qualitative evaluation).

**Special Case Analytic SDFs.** We also evaluate reconstruction on two particularly difficult analytic SDFs collected from Shadertoy. The Oldcar model is a highly non-metric SDF, which does not satisfy the Eikonal equation `|∇f| = 1` and contains discontinuities. This is a critical case to handle, because non-metric SDFs are often exploited for special effects and easier modeling of SDFs. The Mandelbulb is a recursive fractal with infinite resolution. Both SDFs are defined by mathematical expressions, which we extract and sample distance values from. We train these analytic shapes for 100 epochs against 5 × 10⁶ samples per epoch.

Only our architecture can capture the high-frequency details of these complex examples to reasonable accuracy. Notably, both FFN [43] and SIREN [41] seem to fail entirely; this is likely because both can only fit smooth distance fields and are unable to handle discontinuities and recursive structures. See Figure 6 for a qualitative comparison.

**Convergence.** We perform experiments to evaluate training convergence speeds of our architecture. Table 2 shows reconstruction results on Thingi32 on our model fully trained for 100 epochs, trained for 30 epochs, and trained for 30 epochs from pretrained weights on the Stanford Lucy statue (Figure 1). We find that our architecture converges quickly and achieves better reconstruction even with roughly 45% the training time of DeepSDF [36] and FFN [43], which are trained for the full 100 epochs. Finetuning from pretrained weights helps with lower LODs, but the difference is small. Our representation swiftly converges to good solutions.

### 4.2. Rendering Performance

We also evaluate the inference performance of our architecture, both with and without our rendering algorithm. We first evaluate the performance using a naive Python-based sphere tracing algorithm in PyTorch [37], with the same implementation across all baselines for fair comparison. For the Python version of our representation, we store the features on a dense voxel grid, since a naive sphere tracer cannot handle sparsity. For the optimized implementation, we show the performance of our representation using a renderer implemented using libtorch [37], CUB [30], and CUDA.

Table 3 shows frametimes on the TurboSquid V Mech scene with a variety of different resolutions. Here, we measure frametime as the CUDA time for the sphere trace and normal computation. The # Visible Pixels column shows the number of pixels occupied in the image by the model. We see that both our naive PyTorch renderer and sparse-optimized CUDA renderer perform better than the baselines. In particular, the sparse frametimes are more than 100× faster than DeepSDF while achieving better visual quality with less parameters. We also notice that our frametimes decrease significantly as LOD decreases for our naive renderer but less so for our optimized renderer. This is because the bottleneck of the rendering is not in the ray-octree intersect—which is dependent on the number of voxels—but rather in the MLP inference and miscellaneous memory I/O. We believe there is still significant room for improvement by caching the small MLP decoder to minimize data movement. Nonetheless, the lower LODs still benefit from lower memory consumption and storage.

### 4.3. Generalization

We now show that our surface extraction mechanism can generalize to multiple shapes, even from being trained on a single shape. This is important because loading distinct weights per object as in [8, 41] incurs large amounts of memory movement, which is expensive. With a general surface extraction mechanism, the weights can be pre-loaded and multi-resolution voxels can be streamed-in on demand.

Table 4 shows results on Thingi32. DeepSDF [36], FFN [43] and Ours (overfit) are all overfit per shape. Ours (general) first overfits the architecture on the Stanford Lucy model, fixes the surface extraction network weights, and trains only the sparse features. We see that our representation fares better, even against large networks that are overfitting to each specific shape examples. At the lowest LOD, the surface extractor struggles to reconstruct good surfaces, as expected; the features become increasingly high-level and complex for lower LODs.

### 4.4. Geometry Simplification

In this last experiment, we evaluate how our low LODs perform against classic mesh decimation algorithms, in particular edge collapse [14] in libigl [19]. We compare against mesh decimation instead of mesh compression algorithms [1] because our model can also benefit from compression and mesh decoding incurs additional runtime cost. We first evaluate our memory impact, which `M = (m + 1) · |V_{1:L_max}|` bytes where `m + 1` is the feature dimension along with the Z-order curve [33] for indexing, and `|V_{1:L_max}|` is the octree size. We then calculate the face budget as `F = M/3` since the connectivity can be arbitrary. As such, we choose a conservative budget to benefit the mesh representation.

Figure 7 shows results on the Lion statue from Thingi32. We see that as the memory budget decreases, the relative advantage on the perceptual quality of our method increases, as evidenced by the image-based normal error. The SDF can represent smooth features easily, whereas the mesh suffers from discretization errors as the face budget decreases. Our representation can also smoothly blend between LODs by construction, something difficult to do with meshes.

## 5. Limitations and Future Work

In conclusion, we introduced Neural Geometric LOD, a representation for implicit 3D shapes that achieves state-of-the-art geometry reconstruction quality while allowing real-time rendering with acceptable memory footprint. Our model combines a small surface extraction neural network with a sparse-octree data structure that encodes the geometry and naturally enables LOD. Together with a tailored sphere tracing algorithm, this results in a method that is both computationally performant and highly expressive.

Our approach heavily depends on the point samples used during training. Therefore, scaling our representation to extremely large scenes or very thin, volume-less geometry is difficult. Furthermore, we are not able to easily animate or deform our geometry using traditional methods. We identify these challenges as promising directions for future research. Nonetheless, we believe our model represents a major step forward in neural implicit function-based geometry, being, to the best of our knowledge, the first representation of this kind that can be rendered and queried in real-time. We hope that it will serve as an important component for many downstream applications, such as scene reconstruction, ultra-precise robotics path planning, interactive content creation, and more.

## Acknowledgements

We thank Jean-Francois Lafleche, Peter Shirley, Kevin Xie, Jonathan Granskog, Alex Evans, and Alex Bie for interesting discussions throughout the project. We also thank Jacob Munkberg, Peter Shirley, Alexander Majercik, David Luebke, Jonah Philion, and Jun Gao for help with paper review.

## References

[1] Pierre Alliez and Craig Gotsman. Recent advances in compression of 3D meshes. In *Advances in Multiresolution for Geometric Modelling*, pages 3–26. Springer, 2005.

[2] John Amanatides. Ray tracing with cones. *ACM SIGGRAPH Computer Graphics*, 18(3):129–135, 1984.

[3] Rohan Chabra, Jan Eric Lenssen, Eddy Ilg, Tanner Schmidt, Julian Straub, Steven Lovegrove, and Richard Newcombe. Deep local shapes: Learning local SDF priors for detailed 3D reconstruction. *Eur. Conf. Comput. Vis.*, 2020.

[4] Angel X. Chang, Thomas Funkhouser, Leonidas Guibas, Pat Hanrahan, Qixing Huang, Zimo Li, Silvio Savarese, Manolis Savva, Shuran Song, Hao Su, et al. ShapeNet: An information-rich 3D model repository. *arXiv preprint arXiv:1512.03012*, 2015.

[5] Zhiqin Chen, Andrea Tagliasacchi, and Hao Zhang. BSP-Net: Generating compact meshes via binary space partitioning. In *IEEE Conf. Comput. Vis. Pattern Recog.*, 2020.

[6] Zhiqin Chen and Hao Zhang. Learning implicit fields for generative shape modeling. In *IEEE Conf. Comput. Vis. Pattern Recog.*, June 2019.

[7] Massimiliano Corsini, Mohamed-Chaker Larabi, Guillaume Lavoué, Oldřich Petřík, Libor Váša, and Kai Wang. Perceptual metrics for static and dynamic triangle meshes. In *Computer Graphics Forum*, volume 32, pages 101–125, 2013.

[8] Thomas Davies, Derek Nowrouzezahrai, and Alec Jacobson. On the effectiveness of weight-encoded neural implicit 3D shapes. *arXiv preprint arXiv:2009.09808*, 2020.

[9] Boyang Deng, Kyle Genova, Soroosh Yazdani, Sofien Bouaziz, Geoffrey Hinton, and Andrea Tagliasacchi. CvxNet: Learnable convex decomposition. In *IEEE Conf. Comput. Vis. Pattern Recog.*, June 2020.

[10] Yueqi Duan, Haidong Zhu, He Wang, Li Yi, Ram Nevatia, and Leonidas J. Guibas. Curriculum DeepSDF. *Eur. Conf. Comput. Vis.*, 2020.

[11] Alex Evans. Fast approximations for global illumination on dynamic scenes. In *ACM SIGGRAPH 2006 Courses*, SIGGRAPH '06, page 153–171, 2006.

[12] Sarah F. Frisken, Ronald N. Perry, Alyn P. Rockwood, and Thouis R. Jones. Adaptively sampled distance fields: A general representation of shape for computer graphics. In *Proceedings of the 27th annual Conference on Computer Graphics and Interactive Techniques*, pages 249–254, 2000.

[13] Jun Gao, Wenzheng Chen, Tommy Xiang, Alec Jacobson, Morgan McGuire, and Sanja Fidler. Learning deformable tetrahedral meshes for 3D reconstruction. In *Adv. Neural Inform. Process. Syst.*, 2020.

[14] Michael Garland and Paul S. Heckbert. Surface simplification using quadric error metrics. In *Proceedings of the 24th Annual Conference on Computer Graphics and Interactive Techniques*, SIGGRAPH '97, page 209–216, 1997.

[15] Kyle Genova, Forrester Cole, Avneesh Sud, Aaron Sarna, and Thomas Funkhouser. Local deep implicit functions for 3D shape. In *IEEE Conf. Comput. Vis. Pattern Recog.*, June 2020.

[16] Zekun Hao, Hadar Averbuch-Elor, Noah Snavely, and Serge Belongie. DualSDF: Semantic shape manipulation using a two-level representation. *IEEE Conf. Comput. Vis. Pattern Recog.*, 2020.

[17] John C. Hart. Sphere tracing: A geometric method for the antialiased ray tracing of implicit surfaces. *The Visual Computer*, 12(10):527–545, 1996.

[18] Hugues Hoppe. Progressive meshes. In *Proceedings of the 23rd Annual Conference on Computer Graphics and Interactive Techniques*, SIGGRAPH '96, page 99–108, 1996.

[19] Alec Jacobson, Daniele Panozzo, et al. libigl: A simple C++ geometry processing library, 2018. https://libigl.github.io.

[20] Chiyu Jiang, Avneesh Sud, Ameesh Makadia, Jingwei Huang, Matthias Niessner, and Thomas Funkhouser. Local implicit grid representations for 3D scenes. In *IEEE Conf. Comput. Vis. Pattern Recog.*, June 2020.

[21] Yue Jiang, Dantong Ji, Zhizhong Han, and Matthias Zwicker. SDFDiff: Differentiable rendering of signed distance fields for 3D shape optimization. In *IEEE Conf. Comput. Vis. Pattern Recog.*, 2020.

[22] Micheál Larkin and Carol O'Sullivan. Perception of simplification artifacts for animated characters. In *Proceedings of the ACM SIGGRAPH Symposium on Applied Perception in Graphics and Visualization*, pages 93–100, 2011.

[23] Peter Lindstrom and Greg Turk. Image-driven simplification. *ACM Trans. Graph.*, 19(3):204–241, July 2000.

[24] Lingjie Liu, Jiatao Gu, Kyaw Zaw Lin, Tat-Seng Chua, and Christian Theobalt. Neural sparse voxel fields. *Adv. Neural Inform. Process. Syst.*, 2020.

[25] Shaohui Liu, Yinda Zhang, Songyou Peng, Boxin Shi, Marc Pollefeys, and Zhaopeng Cui. DIST: Rendering deep implicit signed distance function with differentiable sphere tracing. In *IEEE Conf. Comput. Vis. Pattern Recog.*, 2020.

[26] William E. Lorensen and Harvey E. Cline. Marching cubes: A high resolution 3D surface construction algorithm. In *Proceedings of the 14th Annual Conference on Computer Graphics and Interactive Techniques*, SIGGRAPH '87, page 163–169, 1987.

[27] David Luebke, Martin Reddy, Jonathan D. Cohen, Amitabh Varshney, Benjamin Watson, and Robert Huebner. *Level of Detail for 3D Graphics*. Morgan Kaufmann Publishers Inc., 2002.

[28] Alexander Majercik, Cyril Crassin, Peter Shirley, and Morgan McGuire. A ray-box intersection algorithm and efficient dynamic voxel rendering. *Journal of Computer Graphics Techniques (JCGT)*, 7(3):66–81, September 2018.

[29] Ravish Mehra, Qingnan Zhou, Jeremy Long, Alla Sheffer, Amy Gooch, and Niloy J. Mitra. Abstraction of man-made shapes. *ACM Trans. Graph.*, 28(5):1–10, Dec. 2009.

[30] Duane Merrill. CUB: a library of warp-wide, block-wide, and device-wide GPU parallel primitives, 2017.

[31] Lars Mescheder, Michael Oechsle, Michael Niemeyer, Sebastian Nowozin, and Andreas Geiger. Occupancy networks: Learning 3D reconstruction in function space. In *IEEE Conf. Comput. Vis. Pattern Recog.*, June 2019.

[32] Ben Mildenhall, Pratul P. Srinivasan, Matthew Tancik, Jonathan T. Barron, Ravi Ramamoorthi, and Ren Ng. NeRF: Representing scenes as neural radiance fields for view synthesis. In *Eur. Conf. Comput. Vis.*, 2020.

[33] Guy M. Morton. A computer oriented geodetic data base and a new technique in file sequencing. Technical Report, 1966.

[34] Michael Niemeyer, Lars Mescheder, Michael Oechsle, and Andreas Geiger. Differentiable volumetric rendering: Learning implicit 3D representations without 3D supervision. In *IEEE Conf. Comput. Vis. Pattern Recog.*, 2020.

[35] Fakir S. Nooruddin and Greg Turk. Simplification and repair of polygonal models using volumetric techniques. *IEEE Transactions on Visualization and Computer Graphics*, 9(2):191–205, Apr. 2003.

[36] Jeong Joon Park, Peter Florence, Julian Straub, Richard Newcombe, and Steven Lovegrove. DeepSDF: Learning continuous signed distance functions for shape representation. In *IEEE Conf. Comput. Vis. Pattern Recog.*, June 2019.

[37] Adam Paszke, Sam Gross, Francisco Massa, Adam Lerer, James Bradbury, Gregory Chanan, Trevor Killeen, Zeming Lin, Natalia Gimelshein, Luca Antiga, et al. PyTorch: An imperative style, high-performance deep learning library. In *Adv. Neural Inform. Process. Syst.*, pages 8026–8037, 2019.

[38] Shunsuke Saito, Zeng Huang, Ryota Natsume, Shigeo Morishima, Angjoo Kanazawa, and Hao Li. PIFu: Pixel-aligned implicit function for high-resolution clothed human digitization. In *Int. Conf. Comput. Vis.*, pages 2304–2314, 2019.

[39] Shunsuke Saito, Tomas Simon, Jason Saragih, and Hanbyul Joo. PIFuHD: Multi-level pixel-aligned implicit function for high-resolution 3D human digitization. In *IEEE Conf. Comput. Vis. Pattern Recog.*, pages 84–93, 2020.

[40] Saurabh Singh, Danhang "Danny" Tang, Phil Chou, Christian Haene, Mingsong Dou, Sean Fanello, Jonathan Taylor, Onur Gonen Guleryuz, Yinda Zhang, Shahram Izadi, Andrea Tagliasacchi, Sofien Bouaziz, and Cem Keskin. Deep implicit volume compression. In *CVPR*, 2020.

[41] Vincent Sitzmann, Julien N. P. Martel, Alexander W. Bergman, David B. Lindell, and Gordon Wetzstein. Implicit neural representations with periodic activation functions. In *Adv. Neural Inform. Process. Syst.*, 2020.

[42] Vincent Sitzmann, Michael Zollhöfer, and Gordon Wetzstein. Scene representation networks: Continuous 3d-structure-aware neural scene representations. In *Adv. Neural Inform. Process. Syst.*, 2019.

[43] Matthew Tancik, Pratul P. Srinivasan, Ben Mildenhall, Sara Fridovich-Keil, Nithin Raghavan, Utkarsh Singhal, Ravi Ramamoorthi, Jonathan T. Barron, and Ren Ng. Fourier features let networks learn high frequency functions in low dimensional domains. *Adv. Neural Inform. Process. Syst.*, 2020.

[44] Danhang Tang, Mingsong Dou, Peter Lincoln, Philip Davidson, Kaiwen Guo, Jonathan Taylor, Sean Fanello, Cem Keskin, Adarsh Kowdle, Sofien Bouaziz, Shahram Izadi, and Andrea Tagliasacchi. Real-time compression and streaming of 4d performances. In *ACM Trans. of Graph*, 2018.

[45] Edgar Tretschk, Ayush Tewari, Vladislav Golyanik, Michael Zollhöfer, Carsten Stoll, and Christian Theobalt. PatchNets: Patch-based generalizable deep implicit 3D shape representations. *Eur. Conf. Comput. Vis.*, 2020.

[46] Lance Williams. Pyramidal parametrics. In *Proceedings of the 10th Annual Conference on Computer Graphics and Interactive Techniques*, pages 1–11, 1983.

[47] Lior Yariv, Yoni Kasten, Dror Moran, Meirav Galun, Matan Atzmon, Ronen Basri, and Yaron Lipman. Multiview neural surface reconstruction with implicit lighting and material. *Adv. Neural Inform. Process. Syst.*, 2020.

[48] Qingnan Zhou and Alec Jacobson. Thingi10K: A dataset of 10,000 3D-printing models. *arXiv preprint arXiv:1605.04797*, 2016.
