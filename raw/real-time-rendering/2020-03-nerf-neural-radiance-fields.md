# NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis

> Source: PDF in raw/real-time-rendering/ (arXiv:2003.08934v2 [cs.CV]; ECCV 2020)
> Collected: 2026-07-22
> Published: 2020-03

Authors: Ben Mildenhall (UC Berkeley), Pratul P. Srinivasan (UC Berkeley), Matthew Tancik (UC Berkeley), Jonathan T. Barron (Google Research), Ravi Ramamoorthi (UC San Diego), Ren Ng (UC Berkeley)

## Abstract

We present a method that achieves state-of-the-art results for synthesizing novel views of complex scenes by optimizing an underlying continuous volumetric scene function using a sparse set of input views. Our algorithm represents a scene using a fully-connected (non-convolutional) deep network, whose input is a single continuous 5D coordinate (spatial location (x, y, z) and viewing direction (θ, φ)) and whose output is the volume density and view-dependent emitted radiance at that spatial location. We synthesize views by querying 5D coordinates along camera rays and use classic volume rendering techniques to project the output colors and densities into an image. Because volume rendering is naturally differentiable, the only input required to optimize our representation is a set of images with known camera poses. We describe how to effectively optimize neural radiance fields to render photorealistic novel views of scenes with complicated geometry and appearance, and demonstrate results that outperform prior work on neural rendering and view synthesis.

Keywords: scene representation, view synthesis, image-based rendering, volume rendering, 3D deep learning

## Representation

The scene is a continuous function F_Θ: (x, d) → (c, σ), where x = (x, y, z) is a spatial location, d is a viewing direction (unit vector, equivalently (θ, φ)), c = (r, g, b) is emitted color, and σ is volume density.

Multiview consistency is enforced architecturally: σ depends only on position x, while color c depends on both x and direction d. This guarantees a geometrically consistent density from every viewpoint while permitting view-dependent (specular, non-Lambertian) appearance.

MLP architecture:
- Density branch: 8 fully-connected layers, 256 channels, ReLU; input γ(x) concatenated back at the 5th layer (skip connection, following DeepSDF). Outputs σ (via ReLU) and a 256-d feature vector.
- Color branch: the 256-d feature is concatenated with γ(d), passed through 1 layer of 128 channels, output RGB via sigmoid.

## Positional encoding

Deep networks are biased toward low-frequency functions (spectral bias). To represent high-frequency detail, inputs are mapped by a fixed encoding before the MLP: F_Θ = F'_Θ ∘ γ, with

    γ(p) = ( sin(2⁰πp), cos(2⁰πp), …, sin(2^{L−1}πp), cos(2^{L−1}πp) ).

Applied per-coordinate. L = 10 for position x (60 dims for x,y,z), L = 4 for direction d (24 dims). L=10 chosen so 2^L ≈ 1024 exceeds the max image frequency. Ablation: PSNR 28.77 → 31.01 dB when added (largest single gain).

## Volume rendering

Expected color of ray r(t) = o + t d over [t_n, t_f]:

    C(r) = ∫_{t_n}^{t_f} T(t) σ(r(t)) c(r(t), d) dt,   T(t) = exp(−∫_{t_n}^{t} σ(r(s)) ds).

T(t) is accumulated transmittance (probability the ray reaches t without terminating). Discrete quadrature with stratified sampling (one uniform sample per bin):

    Ĉ(r) = Σ_{i=1}^N T_i (1 − exp(−σ_i δ_i)) c_i,   T_i = exp(−Σ_{j<i} σ_j δ_j),   δ_i = t_{i+1} − t_i.

α_i = 1 − exp(−σ_i δ_i) reduces to standard alpha compositing. Trivially differentiable w.r.t. network parameters.

## Hierarchical volume sampling

Two networks (coarse + fine). Coarse: N_c stratified samples; its alpha-compositing weights w_i = T_i(1 − exp(−σ_iδ_i)), normalized ŵ_i = w_i/Σ_j w_j, form a piecewise-constant PDF along the ray. Fine: N_f additional samples drawn from this PDF (inverse transform sampling), then evaluate the fine network on all N_c+N_f samples. Concentrates samples on visible content. N_c = 64, N_f = 128.

## Training

Loss (L2 on both coarse and fine):

    L = Σ_{r∈R} [ ‖Ĉ_c(r) − C(r)‖² + ‖Ĉ_f(r) − C(r)‖² ].

Input: posed images (real scenes use COLMAP for poses; NDC for forward-facing). Batch 4096 rays. Adam, lr 5e-4 → 5e-5. 100k–300k iterations, ~1–2 days on a single V100. TensorFlow. ~256 network queries/ray at test, ~30 s/frame. Network weights ~5 MB (≈3000× smaller than LLFF's 15 GB/scene).

## Results

Metrics PSNR↑, SSIM↑, LPIPS↓. Datasets: Diffuse Synthetic 360° (DeepVoxels), Realistic Synthetic 360° (own, Blender-Cycles, 8 objects), Real Forward-Facing (8 cellphone scenes).

| Dataset | Best baseline | NeRF |
|---|---|---|
| Diffuse Synthetic 360° | LLFF 34.38 | 40.15 PSNR / 0.991 SSIM / 0.023 LPIPS |
| Realistic Synthetic 360° | NV 26.05 / LLFF 24.88 | 31.01 / 0.947 / 0.081 |
| Real Forward-Facing | LLFF 24.13 | 26.50 / 0.811 / 0.250 |

Baselines: SRN (Scene Representation Networks), NV (Neural Volumes), LLFF (Local Light Field Fusion / MPI).

## Limitations

- Rendering efficiency: ~256 queries/ray, ~30 s/frame — far from real-time.
- Interpretability: scene is encoded in opaque MLP weights; hard to analyze failure modes vs. voxel/mesh representations.
- Training time: 1–2 days/scene on a V100.
- Depends on adequate angular coverage of input views.
