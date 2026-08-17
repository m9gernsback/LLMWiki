# 3D Gaussian Splatting for Real-Time Radiance Field Rendering

> Source: PDF in raw/real-time-rendering/ (arXiv:2308.04079v1 [cs.GR]; ACM TOG 42(4), SIGGRAPH 2023; https://doi.org/10.1145/3592433)
> Collected: 2026-07-22
> Published: 2023-08

Authors: Bernhard Kerbl (Inria, Université Côte d'Azur), Georgios Kopanas (Inria, Université Côte d'Azur), Thomas Leimkühler (MPI für Informatik), George Drettakis (Inria, Université Côte d'Azur)

## Abstract

Radiance Field methods have recently revolutionized novel-view synthesis of scenes captured with multiple photos or videos. However, achieving high visual quality still requires neural networks that are costly to train and render, while recent faster methods inevitably trade off speed for quality. For unbounded and complete scenes (rather than isolated objects) and 1080p resolution rendering, no current method can achieve real-time display rates. We introduce three key elements that allow us to achieve state-of-the-art visual quality while maintaining competitive training times and importantly allow high-quality real-time (≥ 30 fps) novel-view synthesis at 1080p resolution. First, starting from sparse points produced during camera calibration, we represent the scene with 3D Gaussians that preserve desirable properties of continuous volumetric radiance fields for scene optimization while avoiding unnecessary computation in empty space; second, we perform interleaved optimization/density control of the 3D Gaussians, notably optimizing anisotropic covariance to achieve an accurate representation of the scene; third, we develop a fast visibility-aware rendering algorithm that supports anisotropic splatting and both accelerates training and allows real-time rendering. We demonstrate state-of-the-art visual quality and real-time rendering on several established datasets.

## Representation

Each Gaussian: G(x) = exp(−½ xᵀ Σ⁻¹ x), positioned at mean μ ∈ ℝ³, with a full 3×3 covariance Σ, opacity α ∈ [0,1), and spherical-harmonic color coefficients.

Covariance is kept positive semi-definite under optimization by parameterizing Σ = R S Sᵀ Rᵀ, where R is a rotation (unit quaternion q) and S a diagonal scale (vector s). Gradients derived analytically (Appendix A) to avoid autodiff overhead.

View-dependent color: spherical harmonics up to degree 3 (16 coefficients per channel), introduced progressively — zero-order (diffuse) first, adding one band every 1000 iterations to avoid bad color estimates under limited angular coverage.

## Differentiable rasterization (splatting)

3D → 2D projection (EWA splatting, Zwicker et al. 2001): with view transform W and Jacobian J of the affine approximation of the projective transform,

    Σ' = J W Σ Wᵀ Jᵀ   (take the upper-left 2×2 block).

Tile-based rasterizer:
1. Split screen into 16×16 tiles.
2. Cull Gaussians against frustum (99% confidence) and each tile; guard band rejects extremes.
3. Instantiate each Gaussian once per overlapped tile; assign a 64-bit key (tile ID | view-space depth); one global GPU radix sort (CUB) orders instances by depth within each tile.
4. Per tile, one thread block loads Gaussians into shared memory and blends front-to-back:
   C = Σ_{i∈N} c_i α_i ∏_{j<i}(1 − α_j); stop when opacity saturates.

Fast because: only per-tile (not per-pixel) sorting, no MLP at render time, tile parallelism. Backward pass traverses back-to-front, recovering intermediate opacities by dividing the accumulated opacity by each α (no unbounded gradient storage; unlike Pulsar, no cap on # Gaussians receiving gradients).

## Adaptive density control

Initialize from the SfM (COLMAP) sparse point cloud; each point → isotropic Gaussian scaled to the mean distance of its 3 nearest neighbors. Every 100 iterations (after warm-up), densify where view-space position gradient ∇_p L is large:
- Clone (under-reconstruction, small Gaussians ‖S‖ ≤ τ_S): copy and shift along the gradient.
- Split (over-reconstruction, large Gaussians): replace by two, scale ÷ φ=1.6, positions sampled from the original.
Prune Gaussians with α < ε_α or excessive world/screen extent. Every 3000 iters reset opacity to ~0 so the optimizer re-enables only needed Gaussians (removes floaters). Gradient threshold τ_pos = 0.0002.

## Optimization

Loss: L = (1 − λ) L₁ + λ L_D-SSIM, λ = 0.2. SGD; opacity via sigmoid, scale via exp. Warm-up at 4× downsampled resolution (upsample after 250, 500 iters). Typically 1–5 M Gaussians after convergence; training 35–51 min on an NVIDIA A6000.

## Results

Datasets: Mip-NeRF360 (9 unbounded real scenes), Tanks & Temples (2), Deep Blending (2), synthetic Blender (8). Metrics PSNR↑/SSIM↑/LPIPS↓, FPS, memory.

Headline (Ours-30K vs baselines, real scenes):
- Real-time: 134–197 FPS at 1080p (vs Mip-NeRF360 0.06–0.14 FPS).
- Quality: Ours-30K PSNR 27.21 (Mip-NeRF360 dataset) ≈ Mip-NeRF360 27.69, and exceeds it on Tanks&Temples (23.14 vs 22.22) and Deep Blending (29.41 vs 29.40).
- Training: 26–42 min (Ours-30K) / 4–7 min (Ours-7K) vs Mip-NeRF360 48 h; InstantNGP 5–8 min.
- Memory: 270–734 MB (much larger than NeRF-based; a cost).
- Synthetic Blender: avg PSNR 33.32, 180–300 FPS.

## Limitations

- High memory: >20 GB peak during (unoptimized) training; hundreds of MB at render.
- Artifacts in poorly-observed regions (coarse anisotropic Gaussians).
- Popping artifacts from large Gaussians + simple visibility (guard-band rejection, sudden blend-order switches); no regularization.
- Elongated/splotchy anisotropic artifacts in some cases.
- Very large scenes may need reduced position learning rate.
- Does not directly produce a mesh — limits mesh-based workflows.
