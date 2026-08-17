# Modular Primitives for High-Performance Differentiable Rendering

> Source: PDF in raw/real-time-rendering/ (arXiv:2011.03277v1 [cs.GR]; ACM Trans. Graph. 39, 6, Article 194)
> Collected: 2026-07-21
> Published: 2020-12

Authors: Samuli Laine, Janne Hellsten, Tero Karras, Yeongho Seol (NVIDIA); Jaakko Lehtinen (NVIDIA and Aalto University); Timo Aila (NVIDIA)

Code: https://github.com/NVlabs/nvdiffrast

## Abstract

We present a modular differentiable renderer design that yields performance superior to previous methods by leveraging existing, highly optimized hardware graphics pipelines. Our design supports all crucial operations in a modern graphics pipeline: rasterizing large numbers of triangles, attribute interpolation, filtered texture lookups, as well as user-programmable shading and geometry processing, all in high resolutions. Our modular primitives allow custom, high-performance graphics pipelines to be built directly within automatic differentiation frameworks such as PyTorch or TensorFlow. As a motivating application, we formulate facial performance capture as an inverse rendering problem and show that it can be solved efficiently using our tools. Our results indicate that this simple and straightforward approach achieves excellent geometric correspondence between rendered results and reference imagery.

Additional Key Words and Phrases: Differentiable rendering, rasterization, motion capture.

## 1 Introduction

Differentiable rendering is a fundamental building block in machine learning of 3D geometry. Typically training data is available only as images, and finding a corresponding 3D representation requires analysis by synthesis, i.e., rendering candidate images, computing the loss based on training and candidate images, and propagating the errors back to 3D positions and other scene attributes. Many classical computer graphics and vision problems including the estimation of reflectance, geometry, lighting, and camera parameters can be cast into this inverse rendering framework [Patow and Pueyo 2003].

Much of modern machine learning makes use of first order (gradient-based) optimization techniques implemented using backpropagation. However, the majority of effort in creating efficient primitive operations has focused on operating on densely-sampled data stored in multidimensional regular grids. These kinds of operations alone are not sufficient for 3D rendering because the mapping from a scene representation to pixel values is highly irregular and dynamic. As such, specialized differentiable rendering algorithms have emerged for solving two problems:

(1) Forward pass: Given the factors that affect the shape and appearance of a 3D scene, render a 2D image; and
(2) Backward pass: Given the gradient of a loss function defined on the output image pixels, compute the gradient of the loss with respect to the input shape and appearance factors.

This interface is universally used by autodifferentiation frameworks such as PyTorch and TensorFlow, and it allows 3D rendering to be used as a building block in a complex model that is trained by modern stochastic first order optimization techniques.

Most previous research is targeted towards a specific use case (e.g., pose or shape estimation), and is typically only evaluated on downstream tasks as part of a larger machine learning system [Chen et al. 2019; Kato et al. 2018; Liu et al. 2019]. These specific use cases and data sets allow optimizations and design choices that do not scale to other uses. For example, low geometric complexity may make it acceptable to not parallelize over triangles, but this quickly backfires on a larger scene; single objects viewed in a vacuum may enable one to disregard the effects of mutual occlusion between triangles when computing gradients, but this approximation is untenable in a scene with non-trivial depth complexity.

Another parallel line of research studies differentiable physically-based light transport simulation that models complex effects such as area light sources and indirect illumination [Li et al. 2018; Loubet et al. 2019; Nimier-David et al. 2019]. Built on Monte Carlo sampling, these methods seek the best attainable image quality and accuracy at the cost of longer rendering times.

We build on the rich literature on real-time graphics systems, and seek to formulate and implement a differentiable rendering system that makes use of these pipelines to maximal extent, without sacrificing their desirable properties such as correct outputs, a high degree of user control through programmable shading and geometry processing, massive parallelization in all operations, and the ability to render high-resolution images of scenes consisting of millions of geometric primitives.

Concretely, we describe a differentiable rendering system based on deferred shading [Deering et al. 1988], and identify four primitive operations for which we provide custom, high-performance implementations: rasterization, attribute interpolation, texture filtering, and antialiasing. Our modular primitives enable rendering high-resolution images of complex scenes, using arbitrary user-specified shading, directly inside automatic differentiation (AD) frameworks such as TensorFlow or PyTorch.

As a motivating example, we cast facial performance capture as an inverse rendering problem and show that it can be efficiently solved using direct photometric optimization of shape and surface texture in megapixel resolutions.

## 2 Related Work

Table 1 compares characteristics of selected differentiable rendering systems (OpenDR [2014], NMR [2018], SoftRas [2019], DIB-R [2019], Li et al. [2018], Mitsuba 2 [2019], and ours) across: Performance (suitability to intensive optimization such as deep learning), Scalability (performance w.r.t. surface tessellation and image resolution), Flexibility (support for arbitrary shading), Antialiasing, Occlusion (geometrically obscured surfaces guaranteed not to affect the image), Gradients (correctness w.r.t. rendered image), Noise-free (no random sampling), No tuning (lack of tunable parameters), and GI (global illumination). Our method achieves all except GI.

**Image-quality-focused (Monte Carlo).** Li et al. [2018] introduce differentiable, physically-based rendering using Monte Carlo ray tracing with proper visibility gradients — but light transport is integrated using random sampling, leading to noise. Mitsuba 2 [Loubet et al. 2019; Nimier-David et al. 2019] is a versatile rendering framework. The primary problem in using these renderers in an intensive optimization loop is their lack of performance — rendering times in sufficiently high resolutions should be measured in milliseconds, instead of seconds or minutes needed for recursive light transport simulation.

**Performance-focused (rasterization).** Primarily targeted at shape or pose inference [Chen et al. 2019; de La Gorce et al. 2011; Liu et al. 2019; Loper and Black 2014], these render and shade 3D meshes using local shading only, with strong emphasis on obtaining useful visibility gradients.

- **Soft Rasterizer (SoftRas) [Liu et al. 2019]** rasterizes each triangle as a probabilistic cloud with a configurable blur radius; these clouds are combined heuristically. This blur makes coverage a continuous function of vertex positions (necessary for visibility gradients) but also makes opaque surfaces transparent around edges, leading to an incorrect image. Optimization requires tuning parameters to balance image correctness and gradient quality.
- **DIB-R [Chen et al. 2019]** renders colors without antialiasing and outputs an additional alpha channel extended by a configurable blur radius. The alpha channel approximates visibility gradients only if an alpha mask is available for reference images too. These gradients are affected by all triangles regardless of occlusion. Because color channels are point sampled, no visibility gradients are obtained for silhouettes in front of other geometry — insufficient for e.g. hand poses, and would fail with a skybox behind the mesh, so it cannot be considered general-purpose.
- **Neural Mesh Rendering (NMR) [Kato et al. 2018]** produces the image using point sampling and no antialiasing, and in the backward pass hallucinates image-based gradients on triangle edges based on the geometry. The gradients are thus not consistent with the rendered image.

In contrast, our aim is to differentiate the standard hardware graphics pipeline without altering its image formation principles. This places special emphasis on occlusion by opaque surfaces: a 3D primitive that has no effect on the image (off-screen or occluded) should, by our premise, receive a zero gradient.

The reparameterization technique of Loubet et al. [2019] used in Mitsuba 2 produces correct visibility gradients only when occluders and occludees can be inferred from four samples; a bandwidth parameter can be adjusted to reduce errors at the cost of noise. Our approach to visibility gradients is founded on the same premise that handling the most common, simple cases is sufficient. OpenDR [Loper and Black 2014] approximates all gradients based on the final image and knowledge of which triangle was rendered into each pixel; this produces incorrect gradients for effects such as highlights (all shading is assumed "glued" onto surfaces), and is equivalent to finite differences rather than analytic gradients.

## 3 Differentiable Rendering Primitives

Rendering can be broken into the form where the final color $I_i$ of the pixel at screen coordinates $(x_i, y_i)$ is:

$$I_i = \text{filter}_{x,y}\{\text{shade}(M(P(x,y)), \text{lights})\}(x_i, y_i)$$

Here $P(x,y)$ denotes the world point visible at continuous screen coordinates $(x,y)$ after projection, and $M(P)$ denotes all spatially-varying factors (texture maps, normal vectors, etc.). The 2D antialiasing filter, crucial for both image quality and differentiability, is applied to the shading results and sampled at the pixel center.

Differentiable rendering means computing the gradients $\partial L(I)/\partial\{\theta_G, \theta_M, \theta_C, \theta_L\}$ of a scalar function $L(I)$ of the rendered image w.r.t. the scene parameters (geometry $\theta_G$, surface factors $\theta_M$, camera $\theta_C$, lights $\theta_L$). This requires only the ability to multiply by the Jacobian transpose ("backpropagation"), not to compute the full Jacobian.

Two main factors make this challenging: the mapping $P(x,y)$ is (1) dynamic — affected by scene geometry and projection — and (2) discontinuous due to occlusion boundaries.

### 3.1 Design Goals

- **G1 Efficiency.** Support rendering, in high resolution, of 3D scenes complex in geometric detail, occlusion, and appearance.
- **G2 Minimalism.** Easy integration with AD frameworks (PyTorch, TensorFlow) without duplication of features.
- **G3 Freedom.** Support arbitrary user-specified shading and arbitrary geometry parameterizations, without committing to Phong or blendshapes.
- **G4 Quality.** Support texture filtering required by complex appearance models, making no assumptions about texture contents. Important for optimization dynamics.

### 3.2 System Design

Design choices:

- **C1 Modularity.** Four modular primitive operations, each exposed as a backpropagation-capable operation with a fixed I/O interface to the host AD framework.
- **C2 Positions and Textures are Tensors.** Input geometry and texture maps are tensors from the host AD system.
- **C3 Operate in Clip Space.** The user performs world/view/homogeneous perspective transformations (but not perspective division) using the host AD system, following the geometry/pixel-processing separation of all major graphics APIs.
- **C4 Deferred Shading** [Deering et al. 1988]. First compute per-pixel $M(P(x,y))$ terms into an image-space regular grid, then shade. Shading runs on a regular grid, so it can be implemented entirely outside the rendering primitives using dense tensor ops in the host AD library (per G2, G3).
- **C5 Image-space Antialiasing.** Approximate the antialiasing filter inputs by the deferred-shading output grid. Shading is assumed constant w.r.t. coverage effects at silhouette boundaries, but not w.r.t. other appearance effects.
- **C6 Triangles.** Focus on triangle meshes to utilize the hardware rasterization subsystem maximally.

The four primitive operations:

- **Rasterization** — implements the dynamic mapping between world and discrete pixel coordinates. Leveraging the hardware rasterizer, stores per-pixel barycentric coordinates and triangle IDs in the forward pass. Barycentrics as base coordinate system allows coupling shading and interpolation, and combining texture gradients with geometry gradients in the backward pass.
- **Interpolation** — expands per-vertex data (vertex attributes) to pixel space using the barycentrics, managing this mapping in both directions.
- **Texture filtering** — takes interpolated texture coordinates and their screen-space derivatives (for MIP-mapping) plus texture tensors; performs trilinear MIP-mapping with gradients propagated through both texture coordinates and the (MIP-mapped) texture contents.
- **Antialiasing** — performed on the deferred-shading output, taking barycentrics, triangle IDs, and vertex positions/indices.

### 3.3 Rasterization

Consumes triangles with vertex positions as clip-space homogeneous coordinates $(x_c, y_c, z_c, w_c)$; the user computes clip-space positions (a few 4×4 matrix multiplications). The backward pass computes $\partial L/\partial\{x_c, y_c, z_c, w_c\}$, leaving higher-level parameterizations to the host AD library.

**Forward pass.** Outputs a 2D sample grid, each position storing a tuple $(\text{ID}, u, v, z_c/w_c)$: ID identifies the covering triangle, $(u,v)$ are barycentrics, $z/w$ is NDC depth. A special ID is reserved for blank pixels. NDC depth is used only by antialiasing and does not propagate gradients. A secondary output is the 2×2 Jacobian of barycentrics w.r.t. screen coordinates $J_{uv} = \partial\{u,v\}/\partial\{x,y\}$ per pixel, used for texture-lookup footprints.

Rasterization is performed through **OpenGL**, leveraging the hardware graphics pipeline (with EGL for displayless rendering on compute clusters). This ensures accuracy, no visibility leaks due to precision, and proper view frustum clipping. Output values are computed in an OpenGL fragment shader. To bridge with PyTorch/TensorFlow CUDA tensors, the driver's OpenGL/CUDA interoperability API is used — minimizing copies, using the same physical memory when possible, never leaving GPU memory.

**Backward pass.** Receives $\partial L/\partial\{u,v\}$ per pixel, computes $\partial L/\partial\{x_c, y_c, z_c, w_c\}$ per vertex. The perspective mapping between barycentrics and clip-space positions is differentiated analytically. Implemented as a dense operation over output pixels, using scatter-add to accumulate gradients from pixels to vertices based on triangle IDs — trivially parallelizable in a CUDA kernel.

### 3.4 Interpolation

Computes weighted sums of vertex attributes, weighted by barycentrics: $A = u A_{i0} + v A_{i1} + (1-u-v) A_{i2}$. A key flexibility point: **one can supply a different index buffer for attribute interpolation than for rasterization** — convenient when a modeler (e.g. Autodesk Maya) associates each vertex with a position and a texture coordinate from separately indexed arrays. Bundling attribute interpolation with rasterization would prevent this.

The interpolator also computes screen-space derivatives $J_A = \partial A/\partial\{x,y\}$ of tagged attributes (for texture footprints) via $\partial A/\partial\{x,y\} = [\partial\{u,v\}/\partial\{x,y\}][\partial A/\partial\{u,v\}]$.

**Backward pass.** Gradients w.r.t. the attribute tensor via scatter-add applying $\partial A/\partial\{A_{i0},i1,i2\} = \{u, v, 1-u-v\}$. Gradients w.r.t. input barycentrics: $\partial L/\partial u = (A_{i0}-A_{i2})^T (\partial L/\partial A)$, $\partial L/\partial v = (A_{i1}-A_{i2})^T (\partial L/\partial A)$.

### 3.5 Texture Mapping

Trilinear MIP-mapped texture fetches. A fractional MIP level (LOD) is picked based on the screen-space derivatives of the texture coordinates, choosing the level based on the texture-space length of the major axis of the sample footprint — conservative, so grazing angles blur rather than alias. Then trilinear interpolation from the eight texels on two adjacent MIP levels.

Once MIP levels are picked, forward/backward passes closely resemble attribute interpolation: the four closest texels replace the three vertices, and two sub-texel coordinates replace the barycentrics. Forward = gather; backward = scatter-add. Gradients are computed for texture coordinate attributes, their screen-space derivatives, AND the texture contents.

MIP-mapping differs from attribute interpolation by its multiscale nature: gradients accumulate on various MIP levels. Since all MIP levels are built from the finest-level texture in the forward pass, the backward pass finishes by transposing the construction — flattening the gradient pyramid to the finest level, precisely like collapsing a Laplacian pyramid (start at coarsest level, recursively up-sample and add gradients from the next level).

To the best of the authors' knowledge, no previous differentiable renderer except Li et al. [2018] has supported differentiable, filtered texture sampling. Using the hardware texture unit in the forward pass would be possible, but its implementation (numerical precision, anisotropic footprint freedom, specific memory layouts) can't be certain to match the CUDA backward pass.

### 3.6 Analytic Antialiasing for Visibility Gradients

Point-sampled visibility causes aliasing at discontinuities and cannot produce visibility-related gradients for vertex positions. Antialiasing converts discontinuities to smooth changes from which gradients can be computed [Li et al. 2018]. Antialiasing can only be performed after shading, hence a separate stage rather than bundled into rasterization.

The method is a variant of distance-to-edge antialiasing (DEAA) [Malan 2010] and geometric post-process antialiasing (GPAA) [Persson 2011], differing in how visibility discontinuities are detected and attributed to vertex positions for gradients.

**Forward pass.** Detect potential discontinuities by finding neighboring horizontal/vertical pixel pairs with mismatching triangle IDs. For each, fetch the triangle closer to camera (from NDC depth), and check whether any of its edges are silhouettes and pass between pixel centers. (An edge is a silhouette if it has only one connecting triangle, or connects two triangles on the same side after projection — this includes silhouettes with another surface behind them, unlike DIB-R which only considers silhouettes against the background.) If a silhouette edge crosses the segment between pixel centers, a blend weight is computed (linear function of crossing location — zero at midpoint, 50% at pixel center) and pixel colors are adjusted to reflect approximate coverage using an axis-aligned slab. This antialiasing is differentiable because resulting pixel colors are continuous functions of the vertex positions $p, q$.

Approximations: coverage is exact only for perfectly vertical/horizontal long edges (a diagonal long edge passing exactly between pixel centers has error 1/8 pixel). Also, if a surface is tessellated enough, triangles with silhouette edges may not get rasterized, so some silhouette edges are missed and no visibility gradient is obtained there — this can slow optimization but rarely prevents it.

**Backward pass.** Results of the forward-pass discontinuity analysis are stored, so gradient computation is easy: for each antialiased pixel pair, determine how both vertex positions influence the blending coefficient and transfer incoming pixel gradients to vertex positions via scatter-add.

### 3.7 Discussion

The design does as little as possible apart from managing the complex, dynamic pixel↔vertex/texture mappings, leaving the field open for novel geometry/texture/lighting parameterizations. The modular design allows units to be chained many times in a single pipeline. Deferred shading also enables, e.g., texture-space shading instead of pixel-domain shading.

## 4 Analysis

### 4.1 Visibility Gradients

Synthetic test: infer vertex positions and colors of a unit cube, initialized by perturbing true positions in $[-\frac12, \frac12]^3$ with random RGB colors. Adam ($\beta_1=0.9, \beta_2=0.999$), 5000 iterations, image-space $L_2$ loss, learning rate ramped $10^{-2} \to 10^{-4}$. Two coloring modes: continuous (8 shared corner colors) and discontinuous (24 colors, more difficult).

Surprisingly, optimization succeeds even at **4×4 resolution**, where the average rendered triangle is ~0.54 pixels — the antialiasing-based visibility gradients offer enough information even for tiny triangles. Higher resolution converges faster (highlighting that high-resolution rendering performance is crucial). At 2×2 resolution optimization fails. About 25% of runs at 4×4 produced irrecoverable self-intersecting meshes (excluded), concurring with Mitsuba 2's observation that some components require careful initialization. No regularizers were used because the gradients were intended to be based on image-space loss only.

### 4.2 Texture Filtering

Learn a 512×512-face cube-map texture on a unit sphere from reference images rendered at 4096×4096 then downsampled to 512×512 (well band-limited). The sphere is placed at random distance $[1.5, 50]$ from camera, replicating highly variable pixel-to-texel ratios (like street view / in-the-wild photos). Adam, 20 000 iterations.

With mipmapped filtering, the learned texture converges much closer to reference (**32.9 dB vs 25.6 dB**). Without mipmapping, faraway pixels sample whichever full-res texel lands under the center; gradients pull texels toward the large-area average, attenuating high-contrast detail.

### 4.3 Indirect Texturing, BRDF Optimization

A pipeline computing reflections via environment mapping [Greene 1986] plus a Phong BRDF [Phong 1975] highlight. Solves the environment map contents and Phong parameters from reflections off a known object. Per-pixel reflection vectors are interpolated attributes; the cube-map face and 2D texture coordinates (plus screen-space derivatives) are computed per pixel for a trilinear fetch — important because curved-surface reflections introduce highly variable footprint sizes. The shading computation is **18 lines of Python** using standard TensorFlow ops — impossible in previous rasterization-based differentiable renderers without modifying their internals.

**Limitations:** Local shading models cannot model global phenomena (interreflections); path tracing would be needed. But there's no inherent limit on local shading complexity (microfacet, Gaussian mixture BRDFs possible).

### 4.4 Pose Optimization

Reproduces the SoftRas cube-pose task (difficult optimization landscape with many local minima). Instead of manipulating the rendering model (SoftRas turns surfaces transparent/blurred), the authors add noise to unknown parameters (pose as quaternion, mixed with a random quaternion via spherical interpolation):
- Basic noise-based regularization (10k iterations, noise 1 → 0.003): **48.62°** avg error, beating SoftRas's best 63.57° — noise-based regularization is at least as effective as transparency and blur.
- Two-phase (gradient-free greedy search then Adam): 22.49°.
- Symmetry-aware noise (random symmetry-preserving rotations): **2.61°**.

### 4.5 Performance

14 ShapeNet meshes rendered (forward + gradients) vs official Soft Rasterizer and PyTorch3D [Ravi et al. 2020], on a single NVIDIA TITAN V (12 GB). SoftRas slows quickly (tests each triangle for every pixel), losing by several orders of magnitude. PyTorch3D fares better (coarse-to-fine rasterization) but is still >1 order of magnitude slower, growing with resolution and triangle count.

Example (308170 triangles, 4096×4096): Our method 15.64 ms vs SoftRas 72277 ms (×4621) vs PyTorch3D 5567 ms (×356). At 256×256 with small meshes, speedups are more modest (single-digit vs SoftRas, ~13× vs PyTorch3D).

**Occluded vs visible geometry.** Deferred shading makes our method mostly oblivious to occluded/out-of-view geometry (except at rasterization, which uses the hardware rasterizer with hierarchical depth tests). A synthetic test (8×8 grid, 128 triangles, repeated 1/64/256/1024×, either stacked in depth or adjacent, at 1024×1024) shows PyTorch3D scales with total geometry area (occluded or not), while our method is unaffected by depth complexity. SoftRas scales linearly with geometric complexity regardless of setup.

## 5 Application: Facial Performance Capture

Markerless facial performance capture — inferring time-varying facial geometry from multiple camera streams — cast as inverse rendering. Test material: three performances ("Neutral" 89 frames, "Disgust" 123 frames, "Anger" 207 frames) captured in a DI4D PRO rig at 29.97 fps, 9 synchronized cameras (3 color, 6 monochrome; colors converted to monochrome), 3008×4112 px, known intrinsics/extrinsics. The goal is not to surpass commercial state of the art but to show how far a near-trivial inverse-rendering formulation reaches; only skin areas are targeted (not mouth, eyes, hair).

### 5.1 Solution via Inverse Rendering

Find a global texture + per-frame mesh so that renders from known cameras match reference footage under image-space $L_2$ loss. Geometry is learned as per-frame deformation of a fixed-topology base mesh (16 521 vertices, 16 472 faces → 32 916 triangles). Texture: single-channel 10240×2048 atlas (5:1 aspect), initialized to zero; texture coordinates fixed. Skin is assumed Lambertian, lighting uniform (neither valid, but geometry can still be reconstructed if it produces the best images). Both rendered and reference images are high-pass filtered to attenuate low-frequency shadowing effects (e.g. under the nose) and make optimization resilient to illumination/shading changes from head orientation.

### 5.2 Parameterization and Regularization

Vertex positions are decomposed into a matrix product (like a three-layer linear "neural network" mapping a one-hot frame index to per-vertex deltas) — this overparameterization accelerates optimization even without nonlinearities [Arora et al. 2018]. For frame $i$: $V_i = V_\text{base} + M_3 M_2 M_1 w_i$, where $w_i$ is a one-hot vector, $M_1, M_2$ are $m\times m$ (init identity), $M_3$ is $3n\times m$ (init zero). $M_3$ is a learned basis for mesh deltas; $M_1, M_2$ map frame index to this basis.

A **mesh Laplacian regularization** term penalizes local curvature changes vs the base mesh: $L_\delta = \frac1n \sum_j \|\delta_j - \delta_j^\text{base}\|^2$, where $\delta_j$ is the uniformly-weighted differential (vertex minus average of one-ring neighbors). Global per-camera brightness/contrast adjustments account for color-vs-monochrome camera differences. No temporal regularization is used, yet the solution is temporally stable.

### 5.3 Optimization

Random frame + camera indices per iteration, rendered at full reference resolution 3008×4112 (limiting minibatch to one). Primary config: Adam, 100 000 iterations, base LR $10^{-3}$ decayed to $10^{-4}$ in the last 25%. High-pass filter: $x' = x - 0.3\cdot\text{blur}(x)$ (blur downsamples 32× then upsamples via approximate Gaussian). Loss: $L = \|x'-y'\|_2^2 + 3 L_\delta$. A run takes 60–70 min on a single NVIDIA Tesla V100, ~40 ms per iteration.

An additional test resolved all three sequences in one run (419 frames). Because the actor is positioned differently per sequence, a $3\times 4$ rigid transform $R_j$ per sequence is learned and applied before deltas: $V_i = R_j V_\text{base} + M_3 M_2 M_1 w_i$. Texture initialized from the "Neutral" solution, $M_2$ limited to 100×100, 800 000 iterations. A single texture for all sequences makes the surface↔texture mapping automatically consistent across sequences.

### 5.4 Results

The method captures a surprising amount of fine-grained nose motion accurately. Compared to a DI4D reconstruction, DI4D's optical-flow-based method shows markedly less deformation and doesn't align properly with the camera images. Silhouettes are located correctly; differences are only due to defocus blur in reference images lacking in the renderings. No constraints were placed on which vertices move, so even ear motion (which DI4D did not attempt) was captured. Mouth/eye/hair holes are covered with triangles to avoid visibility leaks and end up only somewhat believably textured.
