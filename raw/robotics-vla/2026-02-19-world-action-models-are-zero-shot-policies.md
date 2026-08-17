# World Action Models are Zero-shot Policies

> Source: https://arxiv.org/abs/2602.15922 (project: https://dreamzero0.github.io; code: https://github.com/dreamzero0/dreamzero)
> Collected: 2026-06-29
> Published: 2026-02-19 (arXiv:2602.15922v1 [cs.RO], 17 Feb 2026)

## Authors

Seonghyeon Ye†, Yunhao Ge*, Kaiyuan Zheng*, Shenyuan Gao*, Sihyun Yu*, George Kurian*, Suneel Indupuru*, You Liang Tan*, Chuning Zhu, Jiannan Xiang, Ayaan Malik, Kyungmin Lee, William Liang, Nadun Ranawaka, Jiasheng Gu, Yinzhen Xu, Guanzhi Wang, Fengyuan Hu, Avnish Narayan, Johan Bjorck, Jing Wang, Gwanghyun Kim, Dantong Niu, Ruijie Zheng, Yuqi Xie, Jimmy Wu, Qi Wang, Ryan Julian, Danfei Xu, Yilun Du, Yevgen Chebotar, Scott Reed, Jan Kautz, Yuke Zhu†, Linxi "Jim" Fan†, Joel Jang†.

NVIDIA. †Project Leads. *Core Contributors.

## Abstract

State-of-the-art Vision-Language-Action (VLA) models excel at semantic generalization but struggle to generalize to unseen physical motions in novel environments. We introduce DreamZero, a World Action Model (WAM) built upon a pretrained video diffusion backbone. Unlike VLAs, WAMs learn physical dynamics by predicting future world states and actions, using video as a dense representation of how the world evolves. By jointly modeling video and action, DreamZero learns diverse skills effectively from heterogeneous robot data without relying on repetitive demonstrations. This results in over 2× improvement in generalization to new tasks and environments compared to state-of-the-art VLAs in real-robot experiments. Crucially, through model and system optimizations, we enable a 14B autoregressive video diffusion model to perform real-time closed-loop control at 7Hz. Finally, we demonstrate two forms of cross-embodiment transfer: video-only demonstrations from other robots or humans yield a relative improvement of over 42% on unseen task performance with just 10–20 minutes of data. More surprisingly, DreamZero enables few-shot embodiment adaptation, transferring to a new embodiment with only 30 minutes of play data while retaining zero-shot generalization.

## 1. Introduction (key points)

Recent robotic foundation models, termed Vision-Language-Action models (VLAs), extend pretrained VLMs to predict motor actions. VLAs successfully inherit linguistic priors to generalize across diverse language instructions (e.g., manipulating diverse objects), but their generalization to novel environments and, more critically, to new motions or skills remains limited. For example, a VLA can execute "move coke can to Taylor Swift" by leveraging web knowledge to identify the target and connecting it to a learned move skill, but fails at "untie the shoelace" if that skill is absent from the robot training data. VLM priors encode *what* to do semantically, but lack representations of *how* actions should be executed with precise spatial awareness aligned with geometry, dynamics, and motor control.

This paper presents **DreamZero**, a 14B robot foundation model built on a pretrained image-to-video diffusion backbone (Wan2.1-I2V-14B). The architecture is termed a **World Action Model (WAM)** — a foundation model designed to predict both actions and visual future states in an aligned manner. Initialized from web-scale video diffusion models, WAMs leverage rich spatiotemporal priors to jointly generate future frames and actions conditioned on language instructions and observations. This shifts action learning from dense state–action imitation to **inverse dynamics** — aligning motor commands with predicted visual futures.

This enables: (1) effective learning from heterogeneous trajectories collected during the execution of useful behaviors, rather than relying solely on carefully repeated demonstrations; (2) zero-shot generalization to new tasks in new environments; and (3) efficient cross-embodiment transfer.

Three core advancements distinguish DreamZero from prior work (including other WAMs):
- **New generalization** beyond traditional VLAs and previous WAMs — across environments, tasks, and embodiments. More than **2× improvement** in average task progress vs. SOTA pretrained VLAs on environment and task generalization benchmarks. Environment generalization is retained even after task-specific post-training, outperforming SOTA VLAs by 10% on average task progress.
- **Generalist policies learned from diverse, heterogeneous data**, breaking from the conventional wisdom that generalist policies require multiple repeated demonstrations per task.
- **Cross-embodiment transfer**: video-only demonstrations from another robot (YAM) or humans yield a relative improvement of over **42%** on unseen-task performance for the target robot (AgiBot G1) with just 10–20 minutes of data. More surprisingly, **few-shot embodiment adaptation**: a model pretrained on AgiBot G1 adapts to an entirely new robot (YAM) with only **30 minutes of play data**, retaining zero-shot generalization.

DreamZero is a 14B autoregressive diffusion transformer trained with a teacher-forcing chunk-wise video denoising objective. Larger pretrained video diffusion models produce higher-quality video predictions, which directly translates to superior downstream action execution — indicating policy performance is fundamentally tied to video generation quality. Diverse data distribution is essential for generalization, outperforming multi-task repetitive data of the same total hours. Autoregressive architectures lead to smoother robot motions and higher modality alignment between predicted videos and executed actions.

To address computational overhead, a suite of optimizations spans three categories: (1) algorithmic improvements (decoupled video/action denoising schedules — DreamZero-Flash); (2) system-level parallelism and caching; and (3) low-level optimizations (quantization, CUDA kernel tuning). Collectively these achieve a **38× inference speedup** without degrading performance, enabling action chunks at ~**7Hz** for smooth, real-time control.

### Main contributions

- Introduce **DreamZero**, a 14B WAM that jointly predicts video and actions, enabling effective learning from diverse, non-repetitive robot data.
- Over **2× improvement** in zero-shot generalization to unseen verbs and motions vs. SOTA VLAs, while retaining generalization across objects and environments.
- Model and system optimizations achieving **38× inference speedup**, enabling real-time closed-loop control at **7Hz**.
- **Cross-embodiment transfer**: video-only data from humans (12 min) or other robots (20 min) yields >42% relative improvement on unseen tasks; few-shot embodiment adaptation (AgiBot G1 → YAM with only 30 min of play data).
- Open-source model weights, inference code, and code to run public real-world (RoboArena) and simulation benchmarks (PolaRiS and Genie Sim 3.0).

## 2. Related Work (key points)

**VLAs.** End-to-end Vision-Language-Action models combine language-conditioned semantics and low-level robot actions in one model, usually initialized from web-scale VLMs. But VLM pretraining uses static image-text data, limiting the ability to inherit spatiotemporal priors needed to transfer to new physical skills. Generalization in VLAs has mostly been demonstrated at the object/semantic level; generalization to completely new skills and environments remains limited and is usually achieved by collecting human teleoperation data across hundreds of environments, or by covering a large library of language-conditioned motion primitives (fundamentally constrained by the impracticality of capturing all possible physical interactions).

**Video model-based robot policies.** Prior work uses video generation to synthesize robot trajectories and extract actions at test time via inverse-dynamics models, optical flow, or trajectory prediction; others generate human videos and train policies with point-tracking objectives.

**Joint Video and Action Generation.** Another line couples video and action generation for end-to-end learning, improving multi-task performance, sample efficiency, and generalization. Earlier work learns joint world modeling + action prediction from scratch or from VLAs; more recent work leverages pretrained video diffusion models to inherit visual dynamics priors. The authors call these collectively **World Action Models (WAMs)** — "World" rather than "Video" Action Models to reflect that video is just one possible world-modeling objective (future WAMs may align actions with tactile sensing, force feedback, or learned latent representations).

**Why WAMs.** WAMs built on video diffusion backbones inherit rich spatiotemporal priors from web-scale data — combining the seamless gradient flow of end-to-end VLAs with dense world-modeling supervision for planning. Unlike latent world models (JEPA, Dreamer) that learn dynamics from scratch in compact latent spaces, WAMs leverage pretrained video representations that already encode physical dynamics. Central is learning the **joint distribution of video and action**, with video prediction serving as an implicit visual planner that guides action generation. This means improving robotic capabilities reduces to improving video generation, and enables three capabilities that elude current VLAs: zero-shot generalization to novel tasks, effective learning from heterogeneous data, and efficient cross-embodiment transfer from videos.

## 3. DreamZero — Method

### Three challenges of turning a video diffusion model into a WAM

1. **Video-action alignment** — jointly predicting video and actions requires tight coupling between visual futures and motor commands; naively combining separate heads causes misalignment.
2. **Architectural design** — bidirectional vs. autoregressive, with implications for modality alignment, error accumulation, and inference efficiency.
3. **Real-time inference** — iterative denoising across high-dimensional latents is prohibitively slow for closed-loop control.

### Three design choices

1. A **single end-to-end model** that jointly denoises video and action with a shared objective.
2. An **autoregressive architecture** exploiting the closed-loop setting: after each action chunk executes, predicted frames are replaced with ground-truth observations in the KV cache, eliminating compounding errors while enabling efficient KV-cached inference and preserving native frame rates for precise modality alignment.
3. A suite of system-, implementation-, and model-level optimizations achieving **38× inference speedup** (real-time control at 7Hz).

### Problem formulation

DreamZero jointly predicts video o_{l:l+H} and actions a_{l:l+H} conditioned on language instruction c, proprioceptive state q_l, and visual observation history o_{0:l}. The joint prediction decomposes into (1) autoregressive video prediction and (2) action prediction from an inverse-dynamics model (IDM):

> π₀(o_{l:l+H}, a_{l:l+H} | o_{0:l}, c, q_l) = π₀(o_{l:l+H} | o_{0:l}, c, q_l) [video prediction] · π₀(a_{l:l+H} | o_{0:l+H}, q_l) [IDM]

Instead of two separate models, DreamZero trains a **single model end-to-end** with the joint objective for deep cross-modal integration. Since the pretrained video model is already optimized on web-scale video prediction, DreamZero only needs to additionally learn to predict robot-embodiment videos and extract corresponding actions.

### Model architecture

Inputs: visual context (encoded via a VAE), language instructions (text encoder), and proprioceptive state (state encoder), processed by an **autoregressive DiT backbone using flow matching**, jointly predicting future video frames and actions via separate decoders. To retain video-model generalization, minimal extra parameters are added (state encoders, action encoders, decoders). Multi-view robot data is handled by **concatenating all views into a single frame** rather than changing the backbone.

Autoregressive generation advantages: (1) faster inference via KV-cache; (2) the policy can leverage visual observation history as guidance; (3) avoids modality alignment challenges of bidirectional models (which require fixed-length sequences/subsampling that distort native FPS). Autoregression is introduced **only for the video modality** to avoid error propagation from closed-loop action prediction. Video frames are predicted chunk-wise, each chunk having a fixed number of latent frames K matched to the action horizon (enables training on variable-length videos, like LLM training on variable-length token sequences).

### Training objective

Flow-matching, like recent video diffusion models and VLAs. Unlike recent WAMs, DreamZero **shares the denoising timestep between video and action** for faster early convergence. **Teacher forcing**: the model denoises the noisy current chunk conditioned on the clean previous chunks. For chunk index k with denoising timestep t_k ∈ [0,1], noisy video/action latents are linear interpolations between clean vectors and Gaussian noise; all frames in a chunk share the same timestep while different chunks get independent timesteps. The model u_θ predicts joint velocity for both modalities via a flow-matching objective with trajectory-level updates and attention masking so the current noisy chunk attends to clean context of previous chunks.

### Inference

DreamZero jointly denoises video and action chunks with KV caching. The closed-loop setting allows **ground-truth observations to replace generated frames in the KV cache** after each action execution, eliminating the compounding-error problem inherent to autoregressive video generation — a key advantage unique to WAMs. As a stateful policy, it can leverage visual history (short-horizon, ~6 seconds) for memory-requiring tasks.

## 3.2 Real-time Execution

### The reactivity gap

Reactive policies must respond within tens of milliseconds. A naive single-GPU DreamZero needs ~**5.7 seconds per action chunk** due to (1) iterative denoising across 16 diffusion steps, (2) the 14B DiT backbone, and (3) sequential execution blocking robot motion.

### Asynchronous closed-loop execution

Decouples inference from action execution: the motion controller continuously executes the most recent action chunk while inference runs concurrently on the latest observation. This changes the constraint from "inference must complete before the robot moves" to "inference must complete before the current action chunk expires." Policies deployed at action horizon 48 at 30Hz control (1.6 s/chunk) for bimanual robots; target inference latency below ~200ms.

### System-level optimizations

- **CFG Parallelism** — distribute the two classifier-free-guidance forward passes (conditional + unconditional) across two GPUs, reducing per-step latency by 47%.
- **DiT Caching** — exploit directional consistency of velocity predictions in flow matching; when cosine similarity between successive velocities exceeds a threshold, reuse cached velocities, reducing effective DiT steps from 16 to 4 with minimal quality loss.

### Implementation-level optimizations

- **Torch Compile + CUDA Graphs** — eliminate CPU overhead and fuse operators.
- **Post-Training Quantization** — on Blackwell, quantize weights/activations to NVFP4 while keeping sensitive ops (QKV, Softmax) in FP8 and non-linear ops in FP16.
- **Kernel & Scheduler Enhancements** — cuDNN backend for attention; migrate scheduler ops to GPU to eliminate CPU-GPU sync stalls.

### Model-level: DreamZero-Flash

The number of diffusion steps remains the primary latency bottleneck, but naively reducing steps degrades action quality because residual visual noise propagates into action predictions. DreamZero-Flash **decouples video and action noise schedules during training**. Key insight: at inference, actions should denoise to final values while conditioned on a still-noisy video representation (with <4 steps, generated video tokens remain inaccurate). Standard DreamZero samples a shared timestep t_k ∼ U(0,1) for both modalities, creating a train-test mismatch. Flash biases video timesteps toward high-noise states via t_video_k = 1 − η, η ∼ Beta(α,β) with α>β (e.g., Beta(7,1) → E[t_video] = 0.125), while action timesteps stay uniform. This trains the model to predict clean actions from noisy visual context, matching few-/single-step inference. Reduces diffusion steps from four to one, cutting inference from ~350ms to ~150ms with minimal performance loss. Flash is applied as the final training stage. **Action Chunk Smoothing**: upsample chunks to 2× resolution, apply a Savitzky-Golay filter, downsample back.

### Cumulative speedups (Table 1)

System + implementation optimizations yield ~9× speedup on H100 and ~16× on GB200; adding DreamZero-Flash achieves **38× on GB200**, reducing latency from 5.7s to 150ms. Except for DiT caching and quantization, all system/implementation optimizations are mathematically equivalent to baseline with no measurable degradation.

| Optimization | H100 | GB200 |
|---|---|---|
| Baseline | 1× | 1.1× |
| + CFG Parallelism | 1.9× | 1.8× |
| + DiT Caching | 5.5× | 5.4× |
| + Torch Compile + CUDA Graphs | 8.9× | 10.9× |
| + Kernel & Scheduler Opts. | 9.6× | 14.8× |
| + Quantization (NVFP4) | — | 16.6× |
| + DreamZero-Flash | — | 38× |

## 4. Experimental Setup

Validated on two embodiments: **AgiBot G1** mobile bimanual manipulator and **Franka** single-arm robot (pretrained separately per embodiment; multi-embodiment training left for future work). Cross-embodiment experiments use the **YAM** robot and human egocentric data.

Baselines: two SOTA VLAs — **GR00T N1.6** and **π0.5** — each evaluated with two initializations: (1) from-scratch (pretrained VLM weights, no prior robot data, for apple-to-apple comparison) and (2) from-pretrained (official checkpoints pretrained on thousands of hours of cross-embodiment robot data). Both trained on identical data as DreamZero: ~500 hours of teleoperation data for AgiBot G1, and DROID for Franka. Compute budget matched (total batch size and gradient steps).

### Pretraining data & training

- **AgiBot G1**: ~500 hours teleoperation data across **22 unique environments** (homes, restaurants, supermarkets, coffee shops, offices), prioritizing task diversity and real-world utility over repetition. **7,193 episodes**, each averaging ~**4.4 minutes** and ~**42 subtasks** (significantly longer-horizon than typical manipulation datasets).
- **Franka**: validated on **DROID** (one of the most heterogeneous public robotic datasets) for reproducibility; checkpoint + inference code open-sourced to run DROID-sim evals in PolaRiS.
- **Backbone**: Wan2.1-I2V-14B-480P. Trained 100K steps, global batch size 128 (both AgiBot and DROID). Updates all DiT blocks + state/action encoders + action decoder; freezes text encoder, image encoder, VAE. Filters idle actions; uses relative joint positions as default action representation. (LoRA was tried but gave suboptimal results.) Ablations also initialize from Wan2.1-I2V-5B-480P to study model size (5B vs. 14B).

### Evaluation protocol

Models evaluated **out of the box** after pretraining. Default setting is **unseen environments, unseen objects** — pretraining/post-training data collected in a different geographic location from evaluation sites, so every benchmark tests OOD generalization. Two categories: **seen** and **unseen** tasks. Task granularity = combination of required motion + object type (e.g., folding a black shirt of different size is "seen" vs. training on red shirt; folding socks is "unseen" because the motion differs).

- **AgiBot**: seen = 10 tasks (PnP-Easy, PnP-Hard, Contact-Rich Manipulation), 8 rollouts/task across 4 robots (80 rollouts/checkpoint). Unseen = 10 tasks absent from training (ironing, painting, pulling carts, cube stacking, removing a hat, untying shoe laces), 8 rollouts/task (80 total).
- **DROID**: 20 seen + 20 unseen tasks (verbs absent from DROID), 2 rollouts/task (80 rollouts across 40 tasks). Compared against publicly released π0.5-DROID and an internally trained GR00T N1.6-DROID. Each rollout scored 0–1.0 on partial task completion.

### Post-training

Evaluate whether WAMs improve fine-tuning on task-specific data (AgiBot). Three downstream tasks: **Shirt folding** (33 hrs, 5 sequential stages), **Fruit packing** (12 hrs, pack 10 fruits into a bag), **Table bussing** (40 hrs, clear 5 trash + 5 dishware items). Post-train 50K steps per task (all params except text/image encoders and VAE). Measure average task progress across 10 rollouts/task; apply image overlay to initial scene to reduce variance.

## 5. Experimental Results (key points)

- **Main results**: On AgiBot seen tasks (PnP-Easy / PnP-Hard / Contact-Rich), DreamZero achieves much higher task progress / success rate (e.g., averages around 62% task progress / 62% success rate) than VLA baselines, which score in the single digits to ~27% on the harder categories from scratch.
- Over **2× improvement** in average task progress on environment and task generalization vs. SOTA VLAs; environment generalization retained after task-specific post-training (outperforming SOTA VLAs by ~10% on average task progress).
- **Joint video-action prediction**: predicted actions closely align with generated video, even on totally unseen tasks.
- Larger video backbone (14B > 5B) → higher-quality video predictions → superior action execution.
- Diverse, non-repetitive data outperforms multi-task repetitive data of equal total hours.
- Autoregressive architectures → smoother robot motions and higher modality alignment.
- **DreamZero-Flash** maintains performance with far fewer denoising steps (down to 1).
- **Cross-embodiment**: video-only data from humans (12 min) or other robots (20 min) → >42% relative improvement on unseen tasks; few-shot adaptation AgiBot G1 → YAM with only 30 min of play data while retaining zero-shot generalization.

## 6. Discussion and Future Work (key points)

- **Scaling laws of WAMs** — larger video backbones + diverse data boost performance, but scaling laws for WAMs (model size, dataset size, compute) remain to be established. Expected to differ from VLAs, with a more direct scaling law for actions.
- **Learning from in-the-wild human data** — experiments so far constrained to small in-lab data (12 min); large-scale egocentric human video could yield stronger transfer than current VLAs.
- **Faster inference** — runs at 7Hz on 2 GB200s, vs. VLAs at >20Hz on consumer GPUs; smaller video backbones with strong generalization could enable real-time System-1 use on edge devices.
- **Long-horizon reasoning** — currently a System-1 model with short-horizon (~6s) visual memory; robust long-horizon execution needs a System-2 planner or extended context windows.
- **High-precision tasks** — inherits behavior-cloning limitations on sub-centimeter precision (key insertion, fine assembly); diverse-breadth pretraining may underrepresent dense demonstrations, though recent work suggests WAMs may hold an advantage for millimeter-tolerance tasks.
- **Embodiment design for WAMs** — higher-DOF robots need more play data for an accurate implicit IDM; human-like embodiments (humanoids with dexterous hands) may transfer more efficiently by leveraging both video-pretraining motion priors and web-scale human egocentric video.

## Appendix A — Comparison with Alternative World Models (key points)

**Latent-space world models** (JEPA, V-JEPA 2, Dreamer series) predict future states in abstract latent spaces (efficient, discard unpredictable details). V-JEPA 2 achieves zero-shot manipulation planning after post-training on 62 hours of robot data. However, these model dynamics as p(s_{t+1} | s_t, a_t) and thus require goal-conditioned planning or search at test time, whereas WAMs directly generate trajectories in pixel space jointly with actions.

---

# 中文版本

# 世界动作模型是零样本策略（World Action Models are Zero-shot Policies）

> 来源：https://arxiv.org/abs/2602.15922（项目主页：https://dreamzero0.github.io；代码：https://github.com/dreamzero0/dreamzero）
> 收集日期：2026-06-29
> 发表日期：2026-02-19（arXiv:2602.15922v1 [cs.RO]，2026 年 2 月 17 日）

## 作者

Seonghyeon Ye†、Yunhao Ge*、Kaiyuan Zheng*、Shenyuan Gao*、Sihyun Yu*、George Kurian*、Suneel Indupuru*、You Liang Tan*、Chuning Zhu、Jiannan Xiang、Ayaan Malik、Kyungmin Lee、William Liang、Nadun Ranawaka、Jiasheng Gu、Yinzhen Xu、Guanzhi Wang、Fengyuan Hu、Avnish Narayan、Johan Bjorck、Jing Wang、Gwanghyun Kim、Dantong Niu、Ruijie Zheng、Yuqi Xie、Jimmy Wu、Qi Wang、Ryan Julian、Danfei Xu、Yilun Du、Yevgen Chebotar、Scott Reed、Jan Kautz、Yuke Zhu†、Linxi "Jim" Fan†、Joel Jang†。

NVIDIA。†项目负责人。*核心贡献者。

## 摘要

最先进的视觉-语言-动作（Vision-Language-Action, VLA）模型擅长语义泛化，但难以泛化到新环境中未见过的物理运动。我们提出 **DreamZero**，一个建立在预训练视频扩散主干之上的**世界动作模型（World Action Model, WAM）**。不同于 VLA，WAM 通过预测未来世界状态与动作来学习物理动力学，将视频用作"世界如何演化"的稠密表征。通过联合建模视频与动作，DreamZero 能够从异构机器人数据中高效学习多样技能，而无需依赖重复的演示。在真实机器人实验中，相比最先进的 VLA，这带来了对新任务和新环境泛化能力**超过 2 倍**的提升。关键在于，通过模型与系统层面的优化，我们使一个 14B 的自回归视频扩散模型能以 **7Hz** 进行实时闭环控制。最后，我们展示了两种跨本体迁移形式：来自其他机器人或人类的纯视频演示，仅用 10–20 分钟的数据即在未见任务上带来超过 **42%** 的相对提升。更令人惊讶的是，DreamZero 实现了少样本本体适配——仅用 **30 分钟把玩（play）数据**即可迁移到一个全新本体，同时保留零样本泛化能力。

## 1. 引言（要点）

近期的机器人基础模型——即视觉-语言-动作模型（VLA）——将预训练的 VLM 扩展为预测电机动作。VLA 成功地继承了语言先验，从而在多样的语言指令上泛化（例如操纵各种物体），但它们对新环境、尤其是对新运动或新技能的泛化仍然有限。例如，VLA 可以通过利用网络知识识别目标位置、再连接到从机器人数据中学到的"移动"技能，来执行"把可乐罐移到 Taylor Swift 那里"；但如果训练数据中没有"解开鞋带"这一技能，它就会失败。VLM 先验在语义层面编码了*该做什么*，却缺乏对动作*应如何执行*的表征——缺乏与几何、动力学、电机控制对齐的精确空间感知。

本文提出 **DreamZero**，一个建立在预训练图像到视频扩散主干（Wan2.1-I2V-14B）之上的 14B 机器人基础模型。该架构被称为**世界动作模型（WAM）**——一种以对齐方式同时预测动作与视觉未来状态的基础模型。WAM 从网络规模视频扩散模型初始化，利用丰富的时空先验，在语言指令与观测条件下联合生成未来帧与动作。这把动作学习从稠密的状态—动作模仿转变为**逆动力学（inverse dynamics）**——将电机指令与预测的视觉未来对齐。

这带来了：(1) 从异构轨迹（在真实场景中执行有用行为时采集的数据）中高效学习，而非仅依赖精心重复的演示；(2) 对新环境中新任务的零样本泛化；(3) 高效的跨本体迁移。

三项核心进展使 DreamZero 区别于先前工作（包括其他 WAM）：
- **超越传统 VLA 和先前 WAM 的新泛化能力**——跨环境、跨任务、跨本体。在环境与任务泛化基准上，平均任务进度相比 SOTA 预训练 VLA 提升 **2 倍以上**。即便经过任务专属后训练，环境泛化能力仍然保留，平均任务进度比 SOTA VLA 高 10%。
- **从多样的异构数据中学习通用策略**，打破了"通用策略需要每个任务多次重复演示"的传统观念。
- **跨本体迁移**：来自另一机器人（YAM）或人类的纯视频演示，仅用 10–20 分钟数据即在目标机器人（AgiBot G1）的未见任务表现上带来超过 **42%** 的相对提升。更令人惊讶的是**少样本本体适配**：在 AgiBot G1 上预训练的模型，仅用 **30 分钟把玩数据**即可适配到一个全新机器人（YAM），并保留零样本泛化。

DreamZero 是一个 14B 自回归扩散 Transformer，采用教师强制（teacher-forcing）的分块视频去噪目标训练。更大的预训练视频扩散模型能产生更高质量的视频预测，这直接转化为更优的下游动作执行——表明策略性能从根本上与视频生成质量挂钩。多样的数据分布对泛化至关重要，在相同总时长下胜过多任务重复数据。自回归架构带来更平滑的机器人运动，以及预测视频与执行动作之间更高的模态对齐。

为解决计算开销，一套优化跨越三个类别：(1) 算法改进（解耦的视频/动作去噪调度——DreamZero-Flash）；(2) 系统级并行与缓存；(3) 底层优化（量化、CUDA 核调优）。这些技术合计实现 **38 倍推理加速**且不损失性能，使动作块能以约 **7Hz** 生成，实现平滑的实时控制。

### 主要贡献

- 提出 **DreamZero**，一个联合预测视频与动作的 14B WAM，可从多样、非重复的机器人数据中高效学习。
- 相比 SOTA VLA，对未见动词与运动的零样本泛化提升 **2 倍以上**，同时保留对物体与环境的泛化。
- 模型与系统优化实现 **38 倍推理加速**，支持 **7Hz** 实时闭环控制。
- **跨本体迁移**：来自人类（12 分钟）或其他机器人（20 分钟）的纯视频数据在未见任务上带来 >42% 相对提升；少样本本体适配（AgiBot G1 → YAM，仅用 30 分钟把玩数据）。
- 开源模型权重、推理代码，以及运行公开真实世界基准（RoboArena）与仿真基准（PolaRiS 和 Genie Sim 3.0）的代码。

## 2. 相关工作（要点）

**VLA。** 端到端的视觉-语言-动作模型在单个模型中结合语言条件语义与底层机器人动作，通常从网络规模 VLM 初始化。但 VLM 预训练使用静态图文数据，限制了其继承迁移到新物理技能所需的时空先验的能力。VLA 的泛化大多在物体/语义层面得到验证；对全新技能与环境的泛化仍然有限，通常需要在数百个环境中采集人类遥操作数据，或覆盖大量语言条件运动基元（这从根本上受限于无法穷尽所有可能的物理交互与运动）。

**基于视频模型的机器人策略。** 先前工作用视频生成来合成机器人轨迹，并在测试时通过逆动力学模型、光流或轨迹预测抽取动作；另一些则生成人类视频，用点追踪目标训练策略。

**联合视频与动作生成。** 另一条路线将视频与动作生成耦合，进行端到端学习，提升多任务性能、样本效率与对新场景/物体的泛化。早期工作从零或从 VLA 学习联合世界建模 + 动作预测；更近期的工作利用预训练视频扩散模型继承视觉动力学先验。作者将这些统称为**世界动作模型（WAM）**——用"World（世界）"而非"Video（视频）"动作模型，是为了体现视频只是一种可能的世界建模目标（未来的 WAM 可能将动作与触觉、力反馈或学到的潜在表征对齐）。

**为何选择 WAM。** 建立在视频扩散主干上的 WAM 从网络规模数据中继承丰富的时空先验——兼具端到端 VLA 的无缝梯度流与用于规划的稠密世界建模监督。不同于从零在紧凑潜空间学习动力学的潜空间世界模型（JEPA、Dreamer），WAM 复用已编码物理动力学的预训练视频表征。核心是学习**视频与动作的联合分布**，其中视频预测充当引导动作生成的隐式视觉规划器。这意味着提升机器人能力可归约为提升视频生成，并带来 VLA 难以企及的三项能力：对新任务的零样本泛化、从异构数据高效学习、从视频高效跨本体迁移。

## 3. DreamZero —— 方法

### 把视频扩散模型变成 WAM 的三个挑战

1. **视频—动作对齐** —— 联合预测视频与动作需要视觉未来与电机指令之间的紧密耦合；简单地拼接独立的预测头会导致错位。
2. **架构设计** —— 双向 vs. 自回归，涉及模态对齐、误差累积与推理效率。
3. **实时推理** —— 在高维潜空间上迭代去噪过于缓慢，难以用于闭环控制。

### 三个设计选择

1. 一个用共享目标联合对视频与动作去噪的**单一端到端模型**。
2. 利用闭环设置的**自回归架构**：每个动作块执行后，用真实观测替换 KV 缓存中的预测帧，消除累积误差，同时支持高效的 KV 缓存推理，并保留原生帧率以实现精确的模态对齐。
3. 一套系统、实现与模型层面的优化，实现 **38 倍推理加速**（7Hz 实时控制）。

### 问题表述

DreamZero 在语言指令 c、本体感受状态 q_l 与视觉观测历史 o_{0:l} 的条件下，联合预测视频 o_{l:l+H} 与动作 a_{l:l+H}。该联合预测分解为 (1) 自回归视频预测与 (2) 来自逆动力学模型（IDM）的动作预测：

> π₀(o_{l:l+H}, a_{l:l+H} | o_{0:l}, c, q_l) = π₀(o_{l:l+H} | o_{0:l}, c, q_l)【视频预测】 · π₀(a_{l:l+H} | o_{0:l+H}, q_l)【IDM】

DreamZero 不用两个独立模型，而是用联合目标**端到端训练单个模型**，以获得深层的跨模态融合。由于预训练视频模型已在网络规模视频预测上优化，DreamZero 只需额外学习预测机器人本体视频并抽取对应动作。

### 模型架构

输入：视觉上下文（经 VAE 编码）、语言指令（文本编码器）、本体感受状态（状态编码器），由一个**使用流匹配的自回归 DiT 主干**处理，通过独立解码器联合预测未来视频帧与动作。为保留视频模型的泛化能力，仅添加极少额外参数（状态编码器、动作编码器、解码器）。多视角机器人数据通过**将所有视角拼接为单帧**来处理，而非改动主干。

自回归生成的优势：(1) 借助 KV 缓存实现更快推理；(2) 策略可利用视觉观测历史作为引导；(3) 避免双向模型的模态对齐难题（双向模型需固定长度序列/下采样，会扭曲原生 FPS）。自回归**仅用于视频模态**，以避免闭环动作预测带来的误差传播。视频帧按块预测，每块含固定数量的潜在帧 K，与动作时域匹配（支持变长视频训练，如同 LLM 在变长 token 序列上训练）。

### 训练目标

与近期视频扩散模型和 VLA 一样，采用流匹配。与近期 WAM 不同，DreamZero **在视频与动作之间共享去噪时间步**，以在训练初期更快收敛。**教师强制**：模型在干净的先前块条件下对含噪的当前块去噪。对于块索引 k 与去噪时间步 t_k ∈ [0,1]，含噪的视频/动作潜变量是干净向量与高斯噪声之间的线性插值；同一块内所有帧共享同一时间步，不同块则分配独立时间步。模型 u_θ 通过流匹配目标预测两种模态的联合速度，采用轨迹级更新与注意力掩码，使当前含噪块能注意到先前块的干净上下文。

### 推理

DreamZero 借助 KV 缓存联合对视频与动作块去噪。闭环设置允许每次动作执行后用**真实观测替换 KV 缓存中的生成帧**，消除自回归视频生成固有的累积误差问题——这是 WAM 独有的关键优势。作为一个有状态策略，它可利用视觉历史（短时域，约 6 秒）完成需要记忆的任务。

## 3.2 DreamZero 的实时执行

### 反应性差距

反应式策略必须在数十毫秒内响应。朴素的单 GPU DreamZero 每个动作块需约 **5.7 秒**，原因有三：(1) 跨 16 个扩散步的迭代去噪，(2) 14B DiT 主干的计算成本，(3) 顺序执行阻塞机器人运动。

### 异步闭环执行

将推理与动作执行解耦：运动控制器持续执行最新动作块，同时推理在最新观测上并发进行。这把约束从"机器人移动前必须完成推理"变为"当前动作块过期前必须完成推理"。在双臂机器人上，策略以 48 步动作时域、30Hz 控制频率（1.6 秒/块）部署；目标推理延迟低于约 200ms。

### 系统级优化

- **CFG 并行** —— 将无分类器引导的两次前向（条件 + 无条件）分摊到两块 GPU，每步延迟降低 47%。
- **DiT 缓存** —— 利用流匹配中速度预测的方向一致性；当相邻速度的余弦相似度超过阈值时复用缓存速度，将有效 DiT 步数从 16 降到 4，对动作预测质量损失极小。

### 实现级优化

- **Torch Compile + CUDA Graphs** —— 消除 CPU 开销并融合算子。
- **后训练量化** —— 在 Blackwell 上，将权重/激活量化为 NVFP4，同时将敏感算子（QKV、Softmax）保留为 FP8、非线性算子保留为 FP16。
- **核与调度器增强** —— 注意力使用 cuDNN 后端；将调度器操作迁移到 GPU，消除 CPU-GPU 同步停顿。

### 模型级：DreamZero-Flash

扩散步数仍是主要延迟瓶颈，但简单地减少步数会降低动作质量，因为残留的视觉噪声会传播到动作预测中。DreamZero-Flash **在训练时解耦视频与动作的噪声调度**。关键洞见：在推理时，动作应被去噪到最终值，同时以仍含噪的视频表征为条件（在 <4 步时，生成的视频 token 仍不准确）。标准 DreamZero 对两种模态采样共享时间步 t_k ∼ U(0,1)，造成训练-测试不匹配。Flash 通过 t_video_k = 1 − η（η ∼ Beta(α,β)，α>β，例如 Beta(7,1) → E[t_video] = 0.125）将视频时间步偏向高噪声，同时保持动作时间步均匀。这训练模型从含噪视觉上下文预测干净动作，匹配少步/单步推理。将扩散步数从四步减到一步，把推理从约 350ms 降到约 150ms，性能损失极小。Flash 作为最终训练阶段应用。**动作块平滑**：将块上采样到 2× 分辨率，应用 Savitzky-Golay 滤波，再下采样回原分辨率。

### 累计加速（表 1）

系统 + 实现优化在 H100 上带来约 9× 加速、在 GB200 上约 16×；加上 DreamZero-Flash 在 GB200 上达到 **38×**，将延迟从 5.7s 降到 150ms。除 DiT 缓存与量化外，所有系统/实现级优化在数学上与基线等价，无可测量的性能退化。

| 优化 | H100 | GB200 |
|---|---|---|
| 基线 | 1× | 1.1× |
| + CFG 并行 | 1.9× | 1.8× |
| + DiT 缓存 | 5.5× | 5.4× |
| + Torch Compile + CUDA Graphs | 8.9× | 10.9× |
| + 核与调度器优化 | 9.6× | 14.8× |
| + 量化（NVFP4） | — | 16.6× |
| + DreamZero-Flash | — | 38× |

## 4. 实验设置

在两种本体上验证：**AgiBot G1** 移动双臂机械手与 **Franka** 单臂机器人（每种本体分别预训练；多本体训练留待未来工作）。跨本体实验使用 **YAM** 机器人与人类第一人称（egocentric）数据。

基线：两个 SOTA VLA —— **GR00T N1.6** 与 **π0.5** —— 每个都用两种初始化评测：(1) 从零（仅用预训练 VLM 权重、无先前机器人数据，以便与 DreamZero 做对等比较）；(2) 从预训练（使用在数千小时跨本体机器人数据上预训练的官方检查点）。两者都在与 DreamZero 相同的数据上训练：AgiBot G1 约 500 小时遥操作数据，Franka 用 DROID。计算预算对齐（总批量与梯度步数匹配）。

### 预训练数据与训练

- **AgiBot G1**：约 500 小时遥操作数据，覆盖 **22 个独特环境**（家庭、餐厅、超市、咖啡店、办公室），优先考虑任务多样性与真实世界实用性而非重复。共 **7,193 段**，每段平均约 **4.4 分钟**、约 **42 个子任务**（远比典型操作数据集更长时域）。
- **Franka**：在 **DROID**（最异构的公开机器人数据集之一）上验证，以保证可复现性；开源检查点 + 推理代码，可在 PolaRiS 中运行 DROID-sim 评测。
- **主干**：Wan2.1-I2V-14B-480P。训练 10 万步，全局批量 128（AgiBot 与 DROID 均如此）。更新所有 DiT 块 + 状态/动作编码器 + 动作解码器；冻结文本编码器、图像编码器、VAE。过滤空闲动作；默认动作表示使用相对关节位置。（曾尝试 LoRA 但效果次优。）消融实验还从 Wan2.1-I2V-5B-480P 初始化以研究模型规模（5B vs. 14B）。

### 评测协议

模型在预训练后**开箱即用**评测。默认设置为**未见环境、未见物体**——预训练/后训练数据在与评测地点不同的地理位置采集，因此每个基准本质上都测试 OOD 泛化。两个类别：**已见**与**未见**任务。任务粒度 = 所需运动 + 物体类型的组合（例如，训练折红色衬衫、评测折不同尺寸的黑色衬衫属于"已见"；折袜子属于"未见"，因为所需运动不同）。

- **AgiBot**：已见 = 10 个任务（PnP-Easy、PnP-Hard、接触密集型操作），每任务 8 次 rollout，跨 4 台机器人（每检查点 80 次 rollout）。未见 = 10 个训练中不存在的任务（熨烫、绘画、拉车、堆方块、从模特头上取帽子、解鞋带），每任务 8 次 rollout（共 80 次）。
- **DROID**：20 个已见 + 20 个未见任务（DROID 中不存在的动词），每任务 2 次 rollout（40 个任务共 80 次 rollout）。与公开发布的 π0.5-DROID 及内部训练的 GR00T N1.6-DROID 比较。每次 rollout 按部分任务完成度打分 0–1.0。

### 后训练

评估 WAM 是否能在任务专属数据上改善微调（使用 AgiBot）。三个下游任务：**衬衫折叠**（33 小时，5 个连续阶段）、**水果打包**（12 小时，把 10 个水果装进袋子）、**清理餐桌**（40 小时，清走 5 件垃圾 + 5 件餐具）。每任务后训练 5 万步（更新除文本/图像编码器与 VAE 外的所有参数）。在每任务 10 次 rollout 上测量平均任务进度；对初始场景应用图像叠加以降低方差。

## 5. 实验结果（要点）

- **主要结果**：在 AgiBot 已见任务上（PnP-Easy / PnP-Hard / 接触密集型），DreamZero 取得远高于 VLA 基线的任务进度/成功率（例如平均约 62% 任务进度 / 62% 成功率），而从零训练的 VLA 在较难类别上仅个位数到约 27%。
- 在环境与任务泛化上，平均任务进度相比 SOTA VLA 提升 **2 倍以上**；即便经过任务专属后训练，环境泛化仍然保留（平均任务进度比 SOTA VLA 高约 10%）。
- **联合视频-动作预测**：即使在完全未见的任务上，预测动作也与生成视频高度吻合。
- 更大的视频主干（14B > 5B）→ 更高质量的视频预测 → 更优的动作执行。
- 多样、非重复数据胜过等总时长的多任务重复数据。
- 自回归架构 → 更平滑的机器人运动与更高的模态对齐。
- **DreamZero-Flash** 在去噪步数大幅减少（低至 1 步）时仍保持性能。
- **跨本体**：来自人类（12 分钟）或其他机器人（20 分钟）的纯视频数据 → 在未见任务上 >42% 相对提升；少样本适配 AgiBot G1 → YAM，仅用 30 分钟把玩数据并保留零样本泛化。

## 6. 讨论与未来工作（要点）

- **WAM 的扩展律** —— 更大的视频主干 + 多样数据能提升性能，但 WAM 的扩展律（模型规模、数据规模、计算量）仍待确立。预期与 VLA 不同，对动作有更直接的扩展律。
- **从野外人类数据学习** —— 目前实验局限于小规模实验室数据（12 分钟）；大规模第一人称人类视频可能带来比当前 VLA 更强的迁移。
- **更快推理** —— 在 2 块 GB200 上以 7Hz 运行，而 VLA 在消费级 GPU 上 >20Hz；若更小的视频主干也具备强泛化，WAM 有望作为实时 System-1 模型用于轻量边缘设备。
- **长时域推理** —— 当前是带短时域（约 6 秒）视觉记忆的 System-1 模型；稳健的长时域执行需要 System-2 规划器或更长的上下文窗口。
- **高精度任务** —— 在亚厘米精度任务（如插钥匙、精细装配）上继承了行为克隆的局限；多样性优先的预训练可能低估了这些高精度操作所需的稠密演示，不过近期工作表明 WAM 在毫米级容差任务上或许具备优势。
- **面向 WAM 的本体设计** —— 更高自由度（DOF）的机器人需要更多把玩数据来学习准确的隐式 IDM；类人本体（具备灵巧操作能力的人形机器人）可能迁移更高效，因为它们能同时利用视频预训练的运动先验与网络规模的人类第一人称视频。

## 附录 A —— 与其他世界模型架构的比较（要点）

**潜空间世界模型**（JEPA、V-JEPA 2、Dreamer 系列）在抽象潜空间中预测未来状态（高效、可丢弃不可预测的细节）。V-JEPA 2 在 62 小时机器人数据上后训练后实现了零样本操作规划。然而，这些模型把动力学建模为 p(s_{t+1} | s_t, a_t)，因此在测试时需要目标条件规划或搜索；而 WAM 直接在像素空间联合生成轨迹与动作。
