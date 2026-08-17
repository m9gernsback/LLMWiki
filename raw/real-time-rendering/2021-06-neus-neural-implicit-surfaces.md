# NeuS: Learning Neural Implicit Surfaces by Volume Rendering for Multi-view Reconstruction

> Source: PDF in raw/real-time-rendering/ (arXiv:2106.10689v3 [cs.CV]; NeurIPS 2021)
> Collected: 2026-07-22
> Published: 2021-06

Authors: Peng Wang (HKU), Lingjie Liu (MPI for Informatics), Yuan Liu (HKU), Christian Theobalt (MPI for Informatics), Taku Komura (HKU), Wenping Wang (Texas A&M / HKU)

## Abstract

We present a novel neural surface reconstruction method, called NeuS, for reconstructing objects and scenes with high fidelity from 2D image inputs. Existing neural surface reconstruction approaches, such as DVR and IDR, require foreground mask as supervision, easily get trapped in local minima, and therefore struggle with the reconstruction of objects with severe self-occlusion or thin structures. Meanwhile, recent neural methods for novel view synthesis, such as NeRF and its variants, use volume rendering to produce a neural scene representation with robustness of optimization, even for highly complex objects. However, extracting high-quality surfaces from this learned implicit representation is difficult because there are not sufficient surface constraints in the representation. In NeuS, we propose to represent a surface as the zero-level set of a signed distance function (SDF) and develop a new volume rendering method to train a neural SDF representation. We observe that the conventional volume rendering method causes inherent geometric errors (i.e. bias) for surface reconstruction, and therefore propose a new formulation that is free of bias in the first order of approximation, thus leading to more accurate surface reconstruction even without the mask supervision. Experiments on the DTU dataset and the BlendedMVS dataset show that NeuS outperforms the state-of-the-arts in high-quality surface reconstruction, especially for objects and scenes with complex structures and self-occlusion.

## Problem: NeRF density → noisy surface

NeRF learns a volume density field σ(x); thresholding it to extract a surface gives noisy, biased geometry because the density has no explicit surface constraint. Surface-rendering methods (IDR/DVR) give clean surfaces but need masks and get stuck in local minima on occlusions/thin structures. NeuS represents geometry as an SDF f(x) with surface S = {x | f(x) = 0}, rendered by volume rendering — combining SDF's geometric clarity with volume rendering's robustness.

## S-density and the unbiased weight

The SDF is turned into a density for rendering via the logistic density (S-density):

    Φ_s(x) = (1 + e^{−sx})⁻¹  (sigmoid),   φ_s(x) = Φ'_s(x) = s e^{−sx} / (1 + e^{−sx})².

Std. dev. is 1/s; s is trainable and grows as training converges (distribution sharpens onto the surface).

Naive scheme σ(t) = φ_s(f(p(t))) with standard T(t) is occlusion-aware but **biased**: the weight w(t)=T(t)σ(t) peaks *before* the zero-crossing. NeuS instead derives an opaque density ρ(t) so that w(t)=T(t)ρ(t) is both occlusion-aware and **unbiased to first order**. For a single plane the normalized weight is w(t) = |cos θ| φ_s(f(p(t))) (θ = angle between view dir and normal); using T(t)ρ(t) = −dT/dt:

    ρ(t) = −(dΦ_s/dt)(f(p(t))) / Φ_s(f(p(t))),   clipped to max(·, 0) for multiple surfaces.

Theorem 1 (first-order unbiasedness): under a local planar approximation, w(t) attains its maximum exactly at the zero level-set. Discrete opacity:

    α_i = max( (Φ_s(f(p(t_i))) − Φ_s(f(p(t_{i+1})))) / Φ_s(f(p(t_i))), 0 ),
    Ĉ = Σ_i T_i α_i c_i,   T_i = ∏_{j<i}(1 − α_j).

## Architecture

SDF MLP: 8 layers × 256, Softplus (β=100), skip at layer 4, positional encoding (6 freqs) on position. Color MLP: 4 layers × 256, inputs = position, view dir, normal n = ∇f(p), and the 256-d SDF feature; PE (4 freqs) on view dir; weight normalization. Normals via autodiff.

## Training

Loss: L = L_color + λ L_reg + β L_mask.
- L_color: L1 between rendered and GT pixel color.
- L_reg (Eikonal): (1/nm) Σ (‖∇f‖ − 1)² — enforces a proper SDF.
- L_mask (optional): BCE between GT mask and accumulated opacity Ô = Σ_i T_i α_i.

Adam, lr warmup 0→5e-4 over 5k then cosine to 2.5e-5; 300k iters; ~14 h (w/ mask) / 16 h (w/o mask) on one RTX 2080Ti; 512 rays/batch; 64 uniform + 4×16 importance samples. Single network (unlike NeRF's two). Datasets: DTU (15 scenes), BlendedMVS (7 scenes), 2 custom thin-structure scenes. Mesh extracted by Marching Cubes on the zero level-set. Background (mask-free setting) modeled with NeRF++.

## Results (Chamfer distance ↓ on DTU)

- w/o mask: NeuS mean 0.84, NeRF 1.02, UNISURF 0.84 (NeuS best/competitive; excels on complex geometry, e.g. Scan 24 0.81 vs NeRF 1.32).
- w/ mask: IDR 0.90, NeRF 0.77, NeuS 1.36 (per-scene varies).
- Ablation of weight function: naive 1.49; unbiased-but-not-occlusion-aware 4.45; full model 0.59. Eikonal + geometric init essential for a valid SDF (MAE 0.93 vs 44–89 without).

## Limitations

- Degrades on textureless regions (rendering ambiguity without texture cues).
- Single global scale 1/s for all locations (spatially-varying variance left as future work).
- ~14–16 h/scene compute cost.
- Mask-free setting needs a separate NeRF++ background model.
