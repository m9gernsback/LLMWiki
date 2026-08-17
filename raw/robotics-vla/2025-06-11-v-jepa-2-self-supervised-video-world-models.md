---
title: "V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning"
source: https://arxiv.org/abs/2506.09985
collected: 2026-06-30
published: 2025-06-11
authors: Assran, Bardes, Fan, Garrido, ... LeCun, Rabbat, Ballas (FAIR at Meta; Mila)
---

# V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning

> arXiv:2506.09985v1 [cs.AI], 11 Jun 2025 (paper date June 13, 2025). FAIR at Meta + Mila.
> Code: https://github.com/facebookresearch/vjepa2 — Blog: https://ai.meta.com/blog/v-jepa-2-world-model-benchmarks
> Original PDF preserved at `V-JEPA2_SelfSupervisedVideoModelsEnableUnderstandingPredictionAndPlanning.pdf` (in `raw/` root).

## Abstract (verbatim)

A major challenge for modern AI is to learn to understand the world and learn to act largely by observation (LeCun, 2022). This paper explores a self-supervised approach that combines internet-scale video data with a small amount of interaction data (robot trajectories), to develop models capable of understanding, predicting, and planning in the physical world. We first pre-train an action-free joint-embedding-predictive architecture, V-JEPA 2, on a video and image dataset comprising over 1 million hours of internet video. V-JEPA 2 achieves strong performance on motion understanding (77.3 top-1 accuracy on Something-Something v2) and state-of-the-art performance on human action anticipation (39.7 recall-at-5 on Epic-Kitchens-100) surpassing previous task-specific models. Additionally, after aligning V-JEPA 2 with a large language model, we demonstrate state-of-the-art performance on multiple video question-answering tasks at the 8 billion parameter scale (e.g., 84.0 on PerceptionTest, 76.9 on TempCompass). Finally, we show how self-supervised learning can be applied to robotic planning tasks by post-training a latent action-conditioned world model, V-JEPA 2-AC, using less than 62 hours of unlabeled robot videos from the Droid dataset. We deploy V-JEPA 2-AC zero-shot on Franka arms in two different labs and enable picking and placing of objects using planning with image goals. Notably, this is achieved without collecting any data from the robots in these environments, and without any task-specific training or reward.

## Core thesis

Learn a **world model** largely by **observation** using a Joint-Embedding Predictive Architecture (JEPA): predict masked video in a *learned representation space* (not pixels), so the model captures predictable structure (object trajectories) while ignoring unpredictable pixel detail (every blade of grass). Then post-train a small **action-conditioned** predictor on a tiny amount of robot interaction data to enable **zero-shot planning** via model-predictive control.

Two stages:
1. **V-JEPA 2** — action-free pretraining on internet-scale video (>1M hours).
2. **V-JEPA 2-AC** — action-conditioned post-training on <62h of unlabeled Droid robot video.

## Stage 1: V-JEPA 2 pretraining

- **Objective**: mask-denoising in representation space. Encoder Eθ extracts video reps; predictor Pϕ predicts reps of masked patches. Loss: `‖Pϕ(Δy, Eθ(x)) − sg(Eθ(y))‖₁` (L1, stop-gradient, EMA teacher encoder to prevent collapse). Loss only on masked patches.
- **Architecture**: encoder and predictor are ViTs. Patchify into tubelets of size 2×16×16 (T×H×W), multiblock masking. Uses **3D-RoPE** (feature dim split into temporal/height/width thirds) instead of absolute sincos embeddings — stabilizes training of the largest models.
- **Four key scaling ingredients** (cumulative +4.0 pts avg accuracy over ViT-L/16 baseline across 6 classification tasks → 88.2%):
  1. **Data scaling**: 2M → 22M videos (VideoMix22M / VM22M). (+1.0)
  2. **Model scaling**: encoder 300M → >1B params (ViT-L → ViT-g). (+1.5)
  3. **Longer training**: warmup-constant-decay LR schedule, 90K → 252K iterations. (+0.8)
  4. **Higher resolution**: progressive spatial (256→384) and temporal (16→64 frames) scaling, applied during the decay phase. (remainder)
- **VM22M dataset**: SSv2 (168K), Kinetics (733K), HowTo100M (1.1M), YT-Temporal-1B (19M, retrieval-curated to drop cartoon/clipart), ImageNet (1M images). Source-specific sampling weights.

## Stage 2: V-JEPA 2-AC (action-conditioned world model)

- **Goal**: latent world model for closed-loop model-predictive control of an embodied agent.
- **Data**: ~62h of *unlabeled* video from raw Droid (7-DoF Franka Emika Panda + 2-finger gripper, 3–4s clips). "Unlabeled" = no reward, no task label, no success/failure flag — only raw video + 7D end-effector state (3 position, 3 orientation as Euler angles, 1 gripper). 23k trajectories (successes and failures).
- **Inputs**: 4s clips at 256×256, 4 fps → 16 frames. Actions ak = change in end-effector state between adjacent frames (7D).
- **Encoder is FROZEN** (ViT-g, feature maps 16×16×1408); only the predictor is trained.
- **Predictor**: ~300M-param transformer, 24 layers, 16 heads, 1024 hidden, GELU. Action/state/feature tokens get separate learnable affine maps. **Block-causal attention**: each patch at time t attends to actions, end-effector states, and patches from the current and previous timesteps. 3D-RoPE on patches; temporal-only RoPE on action/pose tokens.
- **Losses**: teacher-forcing L1 (predict next-frame rep, T=15) + **rollout loss** (autoregressive 2-step rollout, T=2, differentiates through one recurrent step) to reduce error accumulation. Total = teacher-forcing + rollout.

## Planning (inference): energy minimization via MPC

- Given a goal image, encode current frame zk and goal zg. Optimize action sequence over horizon T by minimizing the **goal-conditioned energy** `E(â₁:T) = ‖P(â₁:T; sk, zk) − zg‖₁` (L1 distance between imagined future rep and goal rep).
- Optimized with the **Cross-Entropy Method (CEM)**: sample actions from Gaussians (zero mean, unit var), keep top-k trajectories, update mean/var, iterate; return mean. Execute only the first action, then re-plan (receding-horizon control).
- Energy landscape is smooth and locally convex near the ground-truth action, which aids planning.

## Results

**Understanding** (frozen encoder + attentive probe):
- Something-Something v2: **77.3** top-1 (fine-grained motion).
- Epic-Kitchens-100 action anticipation: **39.7** recall-at-5 — SOTA, **+44% relative** over prior best.

**Video QA** (V-JEPA 2 encoder aligned with an 8B LLM — SOTA at 8B scale; notable that a *language-free* pretrained video encoder can be aligned post-hoc):
- PerceptionTest 84.0, TempCompass 76.9, MVP 44.5, TemporalBench 36.7, TOMATO 40.3.

**Zero-shot robot manipulation** (Franka arms in 2 labs, neither in Droid; uncalibrated monocular RGB; success out of 10 trials, avg of both labs). V-JEPA 2-AC vs Octo (VLA + behavior cloning baseline):

| Task | V-JEPA 2-AC | Octo |
|------|-------------|------|
| Reach | 100% | 100% |
| Grasp Cup | 65% | 15% |
| Grasp Box | 25% | 0% |
| Reach w/ Obj. Cup | 75% | 15% |
| Reach w/ Obj. Box | 75% | 70% |
| Pick-&-Place Cup | 80% | 15% |
| Pick-&-Place Box | 65% | 10% |

V-JEPA 2-AC is highest across all skills.

**Planning speed vs Cosmos** (action-conditioned latent-diffusion video-gen world model, also via CEM): Cosmos needs **4 min/action** (80 samples, 10 iters, horizon 1) — a full pick-&-place takes >1 hour. V-JEPA 2-AC needs only **16 sec/action** (800 samples) with higher success across all skills. Planning runs on a single RTX 4090.

## Limitations

- **Camera-position sensitivity**: no explicit calibration, so the model must implicitly infer the action coordinate axis from monocular RGB; ill-defined when the robot base isn't visible. Camera placement was hand-tuned.
- **Long-horizon planning**: (1) autoregressive rollout error accumulation; (2) action-trajectory search space grows exponentially with horizon.
- Goal specification is by **image** (sub-goals for pick-&-place), not language.

## Relation to other approaches

- **vs generative video world models (Cosmos, UniPi)**: JEPA predicts in latent space, ignoring unpredictable pixel detail; far cheaper to plan with (16s vs 4min per action). Generative models emphasize pixel faithfulness/visual quality over planning capability.
- **vs action-token VLAs (RT-2, OpenVLA, Octo)**: those map a VLM directly to action tokens via behavior cloning; V-JEPA 2-AC instead learns an action-conditioned *predictive* world model and plans against it at test time. Beats the Octo BC baseline substantially.
- LeCun's JEPA program: world model that learns by observation, predicting in representation space.
