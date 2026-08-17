---
title: "WorldPlay: Towards Long-Term Geometric Consistency for Real-Time Interactive World Modeling"
source: https://arxiv.org/abs/2512.14614
collected: 2026-08-12
published: 2025-12
authors: Sun, Zhang, Wang, Wu, Wang, Wang, Wang, Zhang, Wang, Guo (HKUST; Beihang University; Tencent Hunyuan)
---

# WorldPlay: Towards Long-Term Geometric Consistency for Real-Time Interactive World Modeling

> arXiv:2512.14614v2 [cs.CV], v1 Dec 2025; this PDF is v2 (9 Jun 2026). ICML 2026 (PMLR 306).
> Project page / demo: https://3d-models.hunyuan.tencent.com/world/ and https://3d.hunyuan.tencent.com/sceneTo3D
> Original PDF preserved at `WorldPlay_TowardsLongTermGeometricConsistencyForRealTimeInteractiveWorldModeling.pdf` (same directory).
> Text below extracted from the PDF with pypdf; page headers removed, content otherwise verbatim.

WorldPlay: Towards Long-Term Geometric Consistency for Real-Time
Interactive World Modeling
Wenqiang Sun * 1 3 Haiyu Zhang * 2 3 Haoyuan Wang * 3 Junta Wu 3 Zehan Wang 3 Zhenwei Wang 3
Yunhong Wang2 Jun Zhang 1 Tengfei Wang3 Chunchao Guo 3
b) Stylized World 
W D A Sc) Third-Person
d) 3D Reconstruction
PointCloud
W W W We) PromptableEvent
SmokeSpread
W W S Sa) Real World 
Figure 1.WorldPlay is a real-time, interactive world model that achieves long-term geometric consistency.It responds to user
navigation commands in a streaming fashion, while maintaining scenes remain coherent when revisiting(shown in red boxes). Our model
shows remarkable generalization across diverse scenes, including(a)real world,(b)stylized world, and(c)third-person agent control.
Furthermore, it supports(d)3D scene generation via reconstruction and(e)dynamic world events triggered by text-based manipulation.
Abstract
This paper presents WorldPlay, a streaming
video diffusion model that enables real-time,
interactive world modeling with long-term
geometric consistency, resolving the trade-off
between speed and memory that limits current
*Equal contribution 1Hong Kong University of Science
and Technology 2Beihang University 3Tencent Hunyuan. Cor-
respondence to: Jun Zhang <eejzhang@ust.hk>, Tengfei
Wang <tengfeiwang12@gmail.com>, Chuncaho Guo <chun-
chaoguo@gmail.com>.
Proceedings of the 43 rd International Conference on Machine
Learning, Seoul, South Korea. PMLR 306, 2026. Copyright 2026
by the author(s).
methods. WorldPlay draws power from three
key ingredients. 1) We use a Dual Action
Representation to enable robust action control
in response to the user’s keyboard and mouse
inputs. 2) To enforce long-term consistency, our
Reconstituted Context Memory dynamically
rebuilds context from past frames and uses tem-
poral reframing to keep geometrically important
but long-past frames accessible, effectively allevi-
ating memory attenuation. 3) We also propose
Context Forcing, a novel distillation method
designed for memory-aware model. Aligning
memory context between the teacher and student
preserves the student’s capacity to use long-range
information, enabling real-time speeds while
1
arXiv:2512.14614v2  [cs.CV]  9 Jun 2026
preventing error drift. Taken together, WorldPlay
generates long-horizon streaming 720p video at
24 FPS with superior consistency, comparing
favorably with existing techniques and showing
strong generalization across diverse scenes.
Project page and online demo can be found:
https://3d-models.hunyuan.tencent.com/world/
and https://3d.hunyuan.tencent.com/sceneTo3D.
1. Introduction
World models are driving a pivotal shift in computational
intelligence, moving beyond language-centric tasks towards
visual and spatial reasoning. By simulating dynamic 3D
environments, these models empower agents to perceive
and interact with complex surroundings, opening up new
possibilities for embodied robotics and game development.
At the forefront of world modeling is real-time interactive
video generation, which aims at autoregressively predict-
ing future video frames (orchunks) to deliver instant visual
feedback in response to every user’s keyboard command.
Despite significant progress, a fundamental challenge per-
sists:how to simultaneously achieve real-time generation
(speed) and long-term geometric consistency (memory)in
interactive world modeling. One class of methods (Decart,
2024; Parker-Holder et al., 2024; He et al., 2025b) prioritizes
speed with distillation but neglects memory, resulting in in-
consistency where scenes change upon revisit. The other
class preserves consistency with explicit (Li et al., 2025b;
Ren et al., 2025) or implicit (Xiao et al., 2026; Yu et al.,
2025b; Chen et al., 2025) memory, but complex memory
makes distillation non-trivial (Sec. 3.4). As summarized in
Table 1, the simultaneous achievement of both low latency
and high consistency remains an open problem.
To tackle this challenge, we developWorldPlay, areal-time
and long-term consistent world model for general scenes.
We consider this problem as a next chunk (16 frames) pre-
diction task for generating streaming videos conditioned on
actions from users. Building upon autoregressive diffusion
models, WorldPlay draws power from the model’s three key
ingredients below.
The first isDual Action Representationfor control over
agent and camera movement. Previous works (Decart, 2024;
Parker-Holder et al., 2024; He et al., 2025b) typically rely
on discrete keyboard inputs (e.g., W, A, S, D) as action
signals, which afford plausible, scale-adaptive movement
but suffer from ambiguity for memory retrieval that requires
revisiting exact locations. Conversely, continuous camera
poses (R, T) provide spatial locations but cause training
instability due to scene scale variance in training data. To
combine the best of both worlds, we convert action signals
into continuous camera poses and discrete keys, achieving
robust control and accurate location caching.
The second key design isReconstituted Context Memory
for maintaining long-term geometric consistency. We ac-
tively reconstitute the memory through a two-stage process,
moving beyond simple retrieval (Yu et al., 2025b; Xiao et al.,
2026). It first dynamically rebuilds a context set by query-
ing past frames based on spatial and temporal proximity.
To overcome the long-range decay (the fading influence of
distant tokens in Transformers (Su et al., 2024)), we pro-
posetemporal reframingto rewrite positional embeddings
of these retrieved frames. This operation effectively “pulls”
geometrically important but long-past memories closer in
time, forcing the model to treat them as recent. This pro-
cess keeps the influence of relevant long-range information
preserved, enabling robust free extrapolation with strong
geometric consistency.
The final key ingredient isContext Forcing, a novel distil-
lation method designed for memory-aware models to enable
real-time generation. Existing distillation methods (Chen
et al., 2024a; Huang et al., 2025c; Yin et al., 2024a) fail
to keep long-term memory as there is a fundamental distri-
bution mismatch: training a memory-aware autoregressive
student to mimic a memory-less bidirectional teacher. Even
when augmenting teacher with memory, mismatched mem-
ory context will cause distribution diverge. We solve this
by aligning the memory context for teacher and student
during distillation. This alignment facilitates effective distri-
bution matching, enabling real-time speed without eroding
the memory while alleviating error accumulation over long
sequences.
Taken together, WorldPlay achieves real-time, interactive
video generation at 24 FPS (720p) while maintaining long-
term geometric consistency under streaming user control.
The model is built on a large-scale, curated dataset of 320K
real and synthetic videos with a custom rendering and pro-
cessing platform. As shown in Fig. 1, WorldPlay shows
superior generation quality and remarkable generalization
across diverse scenes including first- and third-person real
and stylized worlds, and supports applications ranging from
3D reconstruction and promptable events.
2. Related Work
Video Generation.Diffusion models (Ho et al., 2020; Lip-
man et al., 2023; Song et al., 2021) have emerged as the state-
of-the-art approach in video generative modeling. (Chen
et al., 2024b; Guo et al., 2024; Yang et al., 2024) adopt
the latent diffusion model (LDM) (Rombach et al., 2022)
to learn video distribution in the latent space, achieving
efficient video generation. Recently, autoregressive video
generation models (Chen et al., 2024a; Henschel et al., 2025;
Kim et al., 2024) theoretically enable one to generate unlim-
2
Table 1.Comparison with recent interactive world models. WorldPlay distinguishes itself as a general-domain model that simultaneously
achieves long-horizon video generation, flexible action control, real-time interactivity, and long-term geometric consistency. ’Con.’ and
’Dis.’ represent continue and discrete action, respectively.
Yume(Mao
et al., 2025b)
Matrix-Game
2.0(He et al., 2025b)
GameGenX(Che
et al., 2025)
GameCraft(Li
et al., 2025a)
WorldMem(Xiao
et al., 2026)
VMem(Li et al.,
2025b) WorldPlay
Resolution 544p 360p 720p 720p 360p 576p 720p
Action Space Text Dis. Dis. Con. Dis. Con. Con. + Dis.
Real-time ✔ ✔ ✗ ✗ ✗ ✗ ✔
Long-term
Consistency ✗ ✗ ✗ ✗ ✔ ✔ ✔
Long-Horizon ✗ ✔ ✔ ✔ ✗ ✗ ✔
Domain General General General General Minecraft Static Scene General
ited length videos, laying the foundation for world models.
With the advancement of powerful architectures (Peebles
& Xie, 2023) and sophisticated data pipelines, (Deepmind,
2025; Wan et al., 2025; Kuaishou, 2024; Minimax, 2024;
Gao et al., 2025; Kong et al., 2024a), which are trained on
web-scale datasets, have demonstrated emergent zero-shot
capabilities to perceive, model, and manipulate the visual
world (Wiedemer et al., 2025), making it feasible to simulate
the physical world.
Interactive and Consistent World Models.World mod-
els aim to predict future states based on current and past
states. Studies such as (Alonso et al., 2024; Bar et al., 2025;
Valevski et al., 2025; Yu et al., 2025c; Sun et al., 2025b;
He et al., 2025a; Wang et al., 2024b; Miyato et al., 2024;
Kong et al., 2024b; Li et al., 2025c; Bahmani et al., 2025;
Sun et al., 2025a; Mao et al., 2025b;a; Xiang et al., 2025;
Tang et al., 2025) adopt discrete, continuous action signals
or text instructions to enable agents to navigate and interact
with virtual environments. (Yesiltepe et al., 2026) proposes
a training-free framework for instruction-controllable video
generation. Subsequent works that aim to achieve geometric
consistency can be categorized into two types: explicit 3D
reconstruction and implicit conditioning. (Li et al., 2025b;
Yu et al., 2025a; Ren et al., 2025; Cao et al., 2025; Yu et al.,
2025; YU et al., 2025; Liu et al., 2026a) ensure spatial
consistency by explicitly reconstructing 3D representations
and rendering condition frames from these representations.
However, they heavily rely on reconstruction quality, mak-
ing it challenging to maintain long-term consistency. Recent
work (HunyuanWorld, 2025) constructs 3D world models
explicitly, without relying on video generation models. Al-
though achieving promising 3D generation results, they can
not be performed in real-time. In contrast, (Xiao et al., 2026;
Yu et al., 2025b) achieve implicit conditioning by leveraging
field-of-view (FOV) to retrieve relevant context from histor-
ical frames. Concurrent work (Hong et al., 2025) achieves
interactive generation with fixed-length consistency through
context compression (Zhang et al., 2025c). However, devel-
oping a real-time world model with long-horizon geometric
consistency remains unsolved.
Distillation.For video diffusion models, existing ap-
proaches typically employ distillation (Salimans & Ho,
2022; Geng et al., 2025; Frans et al., 2025; Li et al., 2026;
Zhang et al., 2025a) to achieve few-step inference, achieving
faster generation. (Sauer et al., 2024a;b; Kang et al., 2024;
Lin et al., 2025a; 2024; 2025b) adopt adversarial training
strategies to enable few-step inference, however, they often
suffer from training instability and mode collapse. (Yin
et al., 2024b;a; Lu et al., 2025; Shin et al., 2026) utilize Vari-
ational Score Distillation (Wang et al., 2023) to achieve out-
standing few-step generation performance in various tasks.
In addition, CausVid (Yin et al., 2025) proposes distilling
a causal student model from a bidirectional teacher diffu-
sion model to achieve real-time autoregressive generation.
Furthermore, Self-Forcing (Huang et al., 2025c) mitigates
exposure bias by refining the rollout strategy of CausVid.
Our method proposes context forcing to preserve both the
interactivity and geometric consistency while achieving real-
time generation.
3. Method
Our goal is to construct a geometry-consistent and real-
time interactive world model Nθ(xt|Ot−1, At−1, at, c)pa-
rameterized by θ, which can generate next chunk xt (a
chunk is a few frames) based on past observations Ot−1 =
{xt−1, ..., x0}, action sequences At−1 ={a t−1, ..., a0},
and current action at. Here, c is a text prompt or image
that describes the world. For simplicity of notation, we
omit A, a, cin following sections. We first introduce the
relevant preliminaries in Sec. 3.1. In Sec. 3.2, we discuss
the action representation for control. Sec. 3.3 describes our
reconstituted context memory to ensure long-term geomet-
ric consistency, followed by Sec. 3.4 covering our context
forcing, which mitigates exposure bias and enables few-step
generation while maintaining long-term consistency. Fi-
nally, Sec. 3.5 details additional optimizations for real-time
streaming generation. The pipeline is shown in Fig. 2.
3.1. Preliminaries
Full-sequence Video Diffusion Model.Current video diffu-
sion models (Kong et al., 2024a; Wan et al., 2025) typically
3
Figure 2.Method overview.Given a single image or text prompt to describe a world,WorldPlayperforms a next chunk (16 video
frames) prediction task to generate future videos conditioned on action from users. For the generation of each chunk, we dynamically
reconstitute context memory from past chunks to enforce long-term temporal and geometric consistency.
Figure 3.Detailed architecture of our autoregressive diffusion
transformer. The discrete key is incorporated with time embed-
ding, while the continuous camera pose is injected into causal
self-attention through PRoPE (Li et al., 2025c).
consist of a causal 3D V AE (Kingma & Welling, 2013) and a
Diffusion Transformer (DiT) (Peebles & Xie, 2023), where
each DiT block is composed of 3D self-attention, cross-
attention, and feedforward network (FFN). The diffusion
timestep is processed by positional embedding (PE) and a
Multi-Layer Perceptron (MLP) to modulate the DiT blocks.
The model is trained using flow matching (Lipman et al.,
2023). Specifically, given a video latent z0 encoded by the
3D V AE, a random noise z1 ∼ N(0, I), and a diffusion
timestep k∈[0,1] , an intermediate latent zk is obtained
through linear interpolation. The model is trained to predict
the velocityv k =z 0 −z 1,
LFM(θ) =Ek,z0,z1

Nθ(zk, k)−vk

2
.(1)
Chunk-wise Autoregressive Generation.However, the
full-sequence video diffusion model is a non-causal ar-
chitecture, which limits its ability for infinite-length inter-
active generation. Inspired by Diffusion Forcing (Chen
et al., 2024a), we finetune it into a chunk-wise autore-
gressive video generation model. Specifically, for video
latent z0 ∈R C×T×H×W , we divide it into T
4 chunks
{zi
0 ∈R C×4×H×W |i= 0, ...,T
4 −1} , and thus each chunk
(4 latents) can be decoded into 16 frames. During training,
we add different noise levelsk i for each chunk and modify
the full-sequence self-attention to block causal attention.
The training loss is similar to Eq. 1.
3.2. Dual Action Representation for Control
Existing methods use keyboard and mouse inputs as action
signals and inject the action control via MLP (Decart, 2024;
Xiao et al., 2026) or attention blocks (He et al., 2025b;
Yu et al., 2025b). This enables the model to learn physi-
cally plausible movements across scenes with diverse scales
(e.g.very large and small scenes). However, they struggle
to provide precise previous locations for spatial memory
retrieval. In contrast, camera poses (rotation matrix and
translation vector) provide accurate spatial locations that
facilitate precise control and memory retrieval, but training
only with camera poses faces challenges in training stability
due to the scale variance in the training data. To address this,
we propose a dual action representation that combines the
best of both worlds as shown in Fig. 3. This design not only
caches spatial locations for our memory module in Sec. 3.3,
but also enables robust and precise control. Specifically, we
employ PE and a zero-initialized MLP to encode discrete
keys and incorporate it into the timestep embedding, which
is then used to modulate the DiT blocks. For continuous
camera pose, we leverage relative positional encoding,i.e.,
PRoPE (Li et al., 2025c), which offers greater generaliz-
ability than commonly used raymaps, to inject complete
4
(a)Full context
 (b)Absolute indices
 (c)Relative indices
Figure 4.Memory mechanism comparisons. The red and blue
blocks represent the memory and current chunk, respectively. The
number in each block represents the temporal index in RoPE. For
simplicity of illustration, each chunk only contains one frame.
camera frustums into self-attention blocks. The original
self-attention computation is as follows,
Attn1 =Attn(R ⊤ ⊙Q, R−1 ⊙K, V),(2)
where R represents the 3D rotary PE (RoPE) (Su et al.,
2024) for video latents. To encode frustum relationships
between cameras, we utilize an additional attention,
Attn2 =Dproj ⊙Attn((D proj )⊤ ⊙Q,
(Dproj )−1 ⊙K,(D proj )−1 ⊙V),
(3)
here, Dproj =
K0
01

T cw is derived from the camera’s
intrinsic K and extrinsic parameters T cw, as described in
(Li et al., 2025c). The result of each self-attention block is
Attn1 +zero init(Attn2).
3.3. Reconstituted Context Memory for Consistency
Maintaining long-term geometric consistency requires re-
calling past frames, ensuring content remains unchanged
when revisiting to a previous location. However, naively
using all past frames as context (Fig. 4a) is computationally
intractable and redundant for long sequences. To address
this, we rebuild a memory context Ct from past chunks
Ot−1 for each new chunk xt. Our approach advances be-
yond prior work (Xiao et al., 2026; Yu et al., 2025b; Chen
et al., 2025) by combining both short-term temporal cues
and long-range spatial references: 1) A temporal memory
(C T
t ) comprises L most recent chunks {xt−L, ..., xt−1} to
ensure short-term motion smoothness. 2) A spatial memory
(C S
t ) samples from non-adjacent past frames to prevent geo-
metric drift over long sequences, where C S
t ⊆O t−1 −C T
t .
This sampling is guided by geometric relevance scores that
incorporate both FOV overlap and camera distance.
Once memory context is rebuilt, the challenge shifts to
applying them to enforce consistency. Effectively using
retrieved context requires overcoming a fundamental flaw
in positional encodings. With standard RoPE (Fig.4b), the
distance between the current chunk and past memory grows
Figure 5.Context forcingis a novel distillation method that
employs memory-augmented self-rollout and memory-augmented
bidirectional video diffusion to preserve long-term consistency,
enable real-time interaction, and mitigate error accumulation.
unbounded over time. This growing relative distance can
eventually exceed the trained interpolation range in RoPE,
causing extrapolation artifacts (Su et al., 2024). More crit-
ically, the growing perceived distance to these long-past
spatial memory would weaken their influence on the current
prediction. To resolve this, we propose Temporal Refram-
ing (Fig.4c). We discard the absolute temporal indices, and
dynamically re-assign new positional encodings to all con-
text frames, establishing a fixed, small relative distance to
the current, irrespective of their actual temporal gap. This
operation effectively “pulls” important past frames closer in
time, ensuring their sustained influence and enabling robust
extrapolation for long-term consistency.
3.4. Context Forcing
Autoregressive models often suffer from error accumulation
during long video generation, leading to degraded visual
quality over time (Huang et al., 2025c; Yin et al., 2025).
Moreover, the multi-step denoising of diffusion models is
too slow for real-time interaction. Recent methods (Huang
et al., 2025c; Yang et al., 2026; Liu et al., 2026b; Cui et al.,
2026a) address these challenges by distilling a powerful bidi-
rectional teacher diffusion model into a fast, few-step autore-
gressive student. These techniques force the student’s out-
put distribution pθ(x0:t) to align with the teacher’s, thereby
improving generation quality by employing a distribution
matching loss (Yin et al., 2024a):
∇θLDM D=E k(∇θKL(pθ(x0:t)||pdata(x0:t))),(4)
where the gradient of the reverse KL can be approximated
by the score difference derived from teacher model.
However, these methods are incompatible with memory-
aware models due to a critical distribution mismatch. Stan-
dard teacher diffusion models are trained on short clips and
are inherently memory-less. Even if a teacher is augmented
with memory, its bidirectional nature inevitably differs from
the student’s causal, autoregressive process. This means that
without a meticulously designed memory context to mitigate
this gap, the difference in memory context will make their
conditional distributions p(x|C) misaligned, which in turn
causes distribution matching to fail.
5
Table 2.Quantitative comparisons.We compare against both methods without memory,i.e., CameraCtrl (He et al., 2025a), SEV A (Zhou
et al., 2025), ViewCrafter (Yu et al., 2025), Matrix-Game-2.0 (He et al., 2025b), and GameCraft (Li et al., 2025a), and methods with
memory,i.e., Gen3C (Ren et al., 2025), VMem (Li et al., 2025b). Our method achieves superior results, particularly in long-term settings,
which more clearly demonstrate the long-term consistency.
Short-term(61frames)Long-term(≥250frames)
Real-time PSNR↑SSIM↑LPIPS↓R dist ↓T dist ↓ PSNR↑SSIM↑LPIPS↓R dist ↓T dist ↓
CameraCtrl (He et al., 2025a)✗17.93 0.569 0.298 0.037 0.341 10.09 0.241 0.549 0.733 1.117
SEV A (Zhou et al., 2025)✗19.84 0.598 0.313 0.047 0.223 10.51 0.301 0.517 0.721 1.893
ViewCrafter (Yu et al., 2025)✗19.91 0.617 0.327 0.029 0.543 9.32 0.277 0.661 1.573 3.051
Gen3C (Ren et al., 2025)✗21.68 0.635 0.2780.0240.477 15.37 0.431 0.483 0.357 0.979
VMem (Wang et al., 2024b)✗19.97 0.587 0.316 0.048 0.219 12.77 0.335 0.542 0.748 1.547
Matrix-Game-2.0 (He et al., 2025b)✔17.26 0.505 0.383 0.287 0.843 9.57 0.205 0.631 2.125 2.742
GameCraft (Li et al., 2025a)✗21.05 0.639 0.341 0.151 0.617 10.09 0.287 0.614 2.497 3.291
Ours (w/o Context Forcing)✗21.27 0.669 0.261 0.033 0.157 16.27 0.425 0.495 0.611 0.991
Ours (full)✔21.92 0.702 0.2470.0310.121 18.94 0.585 0.371 0.332 0.797
We thus propose context forcing as shown in Fig. 5, which al-
leviates the memory context misalignment between teacher
and student for distillation. For the student model, we
self-rollout 4 chunks conditioned on the memory con-
text pθ(xj:j+3 |x0:j−1) =
j+3Q
i=j
pθ(xi|Ci). To construct our
teacher model Vβ, we augment a standard bidirectional dif-
fusion model with memory, and structure its context by
maskingx j:j+3 from student’s memory context,
pdata(xj:j+3 |x0:j−1) =pβ(xj:j+3 |Cj:j+3 −x j:j+3 ),(5)
where Cj:j+3 denotes all context memory chunks corre-
sponding to student’s self-rollout xj:j+3 . By aligning the
memory context with the student model, we enforce the
distributions represented by the teacher to be as close as pos-
sible to the student model, which enables more effectively
distribution matching. Moreover, this avoids training Vβ on
long videos and redundant context, facilitating the learning
of long-term visual distribution. Additionally, we intro-
duce a progressive distillation strategy that incrementally
increases the number of self-rollout latents. This facilitates
distillation across varying sequence lengths, thereby enhanc-
ing long-horizon video generation. Through context forcing,
we preserve long-term consistency in real-time generation
with 4-denoising steps, and mitigate error accumulation.
3.5. Streaming Generation with Real-Time Latency
We augment context forcing with a suite of optimizations
to minimize latency, unlocking an interactive streaming
experience at 24 FPS and 720p resolution on 8×H800 GPUs.
Mixed Parallelism Method for DiT and V AE.Unlike the
conventional parallelism method that replicates the entire
model or adapting sequence parallelism on the temporal
dimension, our parallelism method combines sequence par-
allelism (Li et al., 2023) and attention parallelism, which
partitions the tokens of each chunk across devices. This de-
sign ensures that the computational workload is distributed
evenly, substantially reducing per-chunk inference time
while maintaining generation quality.
Streaming Deployment and Progressive Decoding.To
minimize time-to-first-frame and enable seamless interac-
tion, we adopt a streaming deployment architecture using
NVIDIA Triton Inference Framework and implement a pro-
gressive V AE decoding strategy that decodes and streams
frames in smaller batches, allowing users to observe gen-
erated content while subsequent frames are still being pro-
cessed. This streaming pipeline ensures smooth, low-latency
interaction even under varying computational loads.
Quantization and Efficient Attention.Furthermore, we
employ a comprehensive suite of quantization strategies.
Specifically, we adopt Sage Attention (Zhang et al., 2025b),
float quantization, and matrix multiplication quantization to
improve the inference performance. Additionally, we use
KV-cache mechanisms for attention modules to eliminate
redundant computations during autoregressive generation.
4. Experiments
Implementation Details.WorldPlay is trained on a com-
prehensive dataset comprising approximately 320K high-
quality video samples derived from both real-world footage
and synthetic environments. Details regarding the dataset
processing pipeline and the training/inference are provided
in Appendix B and Appendix A, respectively.
Evaluation Protocol.Our test set comprises 600 cases
sourced from DL3DV , game videos, and AI-generated im-
ages spanning a range of styles. For the short-term setting,
we utilize the camera trajectories from the test videos as
the input pose. The generated frames are directly com-
pared against the ground truth to assess visual quality and
action precision. For the long-term setting, we test the long-
horizon generation ability and long-term consistency using
various custom cycle camera trajectories designed to enforce
revisiting. Each model generates frames along a customize
trajectory and then returns along the same path, metrics are
evaluated on the return path by comparing the generated
6
W
W
A
A
D
D
D D
 S S
 S
S
Ours
GameCraft
D S
Ours
Gen3C
Ours
GameCraft
D D D A A A
D D D A A A
W W D D D D
W W D D D D
Ours
Matrix-Game 2.0
W S
W S
Ours
Matrix-Game 2.0
W
SA D
W
SA D
W
SA D
W
SA D
W
SA D
Figure 6.Qualitative comparisons with existing methods.WorldPlay achieves the state-of-the-art long-term consistency (shown in red
boxes) and visual quality across diverse scenes, including both first- and third-person real and stylized worlds.
frame to the corresponding frame generated during the ini-
tial pass. We employ LPIPS, PSNR, and SSIM to measure
visual quality and Rdist and Tdist to quantify action precision.
Specifically, we use the ground truth poses as the input for
each model to generate videos. Then, we utilize ViPE to
estimate the camera pose of the generated videos. Following
the previous works (He et al., 2025a; Yu et al., 2025), we
compute the relative poses of the ground truth and gener-
ated camera poses by setting the extrinsic matrix of first
frame as an identity matrix and normalize the translation
scale using the furthest frame. The rotation distance Rdis
is calculated by comparing the predicted rotation matrices
Rgen and ground truth rotation matricesR gt:
Rdis = arccos
 
tr(RgenR⊤
gt )−1
2
!
,(6)
where tr(·) denotes the trace of the matrix. The translation
distance Tdis is computed between the predicted tgen and
ground truth translation vectorst gt:
Tdis =∥t gt −t gen∥2
2.(7)
Baselines.We conduct comprehensive comparisons against
various baselines, which mainly fall into two categories: 1)
Action-controlled diffusion models without memory: Cam-
eraCtrl (He et al., 2025a), SEV A (Zhou et al., 2025),
ViewCrafter (Yu et al., 2025), Matrix-Game 2.0 (He et al.,
2025b) and GameCraft (Li et al., 2025a); 2)Action-
controlled diffusion models with memory: Gen3C (Ren et al.,
2025) and VMem (Li et al., 2025b). More evaluation results
can be found in Appendix.
4.1. Main Result
Quantitative Results.As shown in Table 2, in the short-
term regime, our approach achieves superior visual fi-
delity and maintains competitive control accuracy. Al-
though methods leveraging explicit 3D representations
(i.e.ViewCrafter (Yu et al., 2025), Gen3C (Ren et al., 2025))
realize more accurate rotation, they suffer from issues such
7
Table 3.Quantitative Comparison of 3D Structural Consistency
using MEt3R (Asim et al., 2025).
Method MEt3R Score (↓)
Gen3C (Ren et al., 2025) 0.187
Matrix-Game-2.0 (He et al., 2025b) 0.367
GameCraft (Li et al., 2025a) 0.305
Ours (full) 0.133
Table 4.Quantitative evaluation of inference acceleration
strategies.”P” and ”Q” denote Parallelism and Quantization,
respectively.
DiT P&Q V AE P&Q Streaming Decoding FPS Improvement
2.80 —
✓ 3.801.35×
✓ ✓ 16.05.71×
✓ ✓ ✓ 24.08.57×
as the inaccurate depth estimation and inconsistent scale
when performing translations. For more challenging long-
term scenarios, where action accuracy generally degrades,
our method remains more stable and achieves the best perfor-
mance. Regarding long-term geometric consistency, Matrix-
Game-2.0 (He et al., 2025b) and GameCraft (Li et al., 2025a)
exhibit poor performance due to the lack of memory mecha-
nism. Although VMem (Li et al., 2025b) and Gen3C (Ren
et al., 2025) employ explicit 3D cache to maintain consis-
tency, they are constrained by depth accuracy and alignment,
making it difficult to achieve robust long-term consistency.
Benefiting from Reconstituted Context Memory, we achieve
improved long-term consistency. Moreover, through context
forcing, we further prevent error accumulation, resulting
in better visual quality and action accuracy. To rigorously
evaluate the long-horizon 3D structural consistency of our
model, we incorporate a more advanced metric, MEt3R
(Asim et al., 2025), which explicitly models the multi-view
correspondence by leveraging pre-trained 3D geometric pri-
ors (e.g., DUSt3R (Wang et al., 2024a)). We evaluate the
generated long-horizon videos by pairing frames from the
initial trajectory with the corresponding frames in the revis-
iting trajectory, which are then fed into the MEt3R model to
quantify their 3D structural alignment. As shown in Table. 3,
it clearly demonstrates the superiority of our approach in
maintaining precise 3D consistency.
To further validate the efficiency of our optimization strate-
gies proposed in Sec. 3.5, we conduct experiments on in-
ference speed as detailed in Table 4, demonstrating that
the tailored parallelization and quantization applied to DiT
and V AE significantly boost the inference throughput of
our model. Crucially, WorldPlay concurrently achieves the
requisite real-time interactivity for immersive simulation.
Qualitative Results.We provide qualitative comparisons
with baselines in Fig. 6. The explicit 3D cache used in
Gen3C (Ren et al., 2025) is highly sensitive to the quality
of intermediate output and limited by the accuracy of depth
Table 5.Ablation for action representation.
Action PSNR↑SSIM↑LPIPS↓R dist ↓T dist ↓
Discrete 21.47 0.661 0.248 0.103 0.615
Continuous 21.93 0.665 0.231 0.038 0.287
Full 22.09 0.687 0.219 0.028 0.113
Table 6.Ablation for positional encoding design in memory.
The results are evaluated on the long-term test data.
PSNR↑SSIM↑LPIPS↓R dist ↓T dist ↓
RoPE 14.03 0.358 0.534 0.805 1.341
Reframed RoPE 16.27 0.425 0.495 0.611 0.991
estimation. Conversely, our reconstituted context memory
guarantees long-term consistency with more robust implicit
prior, achieving superior generalizability. Matrix-Game-
2.0 (He et al., 2025b) and GameCraft (Li et al., 2025a)
fail to support free exploration due to the lack of memory.
Furthermore, they do not generalize well to third-person
scenarios, making it difficult to control agents and limit-
ing their applicability. In contrast, WorldPlay successfully
extends its efficacy to these scenarios and maintains high
visual fidelity and long-term geometric consistency.
4.2. Ablation
Action Representation.Table 5 validates the effectiveness
of the proposed dual-action representation. When using
only discrete keys as action signals, the model struggles to
achieve fine-grained control, such as the distance of move-
ment or the degree of rotation, resulting in poor performance
on Rdist and Tdist metrics. Using continuous camera poses
yields better results but converges more difficult due to scale
variance. By employing the dual-action representation, we
achieve the best overall control performance.
RoPE Design.Table. 6 presents the quantitative results
of different RoPE designs within the memory mechanism
as detailed in Sec. 3.3, showing that reframed rope outper-
forms naive counterparts, especially on visual metrics. As
illustrated in the upper part of Fig. 7, RoPE is more prone to
error accumulation. It also increases the distance between
memory and predicted chunk due to absolute temporal in-
dices, resulting in weaker geometric consistency, as shown
in the lower part of Fig. 7.
Context Forcing.To verify the importance of memory
alignment, we train the teacher model following (Yu et al.,
2025b), where the memory is selected at latent level rather
than at chunk level. Although this may reduce the number
of memory context in the teacher model, it also introduce
misaligned context between the teacher and student model,
leading to collapsed results as shown in Fig. 8a. Moreover,
utilizing a memory-less bidirectional model as the teacher in-
duces a distribution mismatch, which hinders long-horizon
video generation and significantly compromises long-term
consistency, as illustrated in Fig. 8b. Additionally, for the
8
a) RoPE
b) Reframed RoPE (Ours)
W
W
D
D
Error Accumulation
A
A
A colossal stone Buddha statue 
dominates the center of the image, 
nestled between towering, mist-
shrouded cliffs. A burning incense 
burner sits in the foreground on a 
snow-covered ground.
Geometric Inconsistencya) RoPE
b) Reframed RoPE (Ours)
W
W
A
A
S
S
Figure 7.RoPE design comparisons. Upper:Our reframed
RoPE avoids exceeding the the positional range in standard RoPE,
alleviating error accumulation.Bottom:By maintaining a small
relative distance to long-range spatial memory, it achieves better
long-term consistency.
a) Misaligned Context
c) Self-rollout Context
d) Ours
W S
 S
W S S
W S S
W S S
b) Memory-less Teacher
Figure 8.Ablation for context forcing. a)When the teacher
and student have misaligned context, it leads to distillation failure,
resulting in collapsed outputs.b)Leveraging memory-less teacher
introduces a distribution mismatching.c)Self-rollout historical
context can introduce artifacts. Zoom in for details.
past chunks x0:j−1, we attempt to self-rollout historical
chunks as context following (Yang et al., 2026). However,
this may cause the bidirectional diffusion model to pro-
vide inaccurate score estimation, as it is trained using clean
chunks as memory. Consequently, this discrepancy intro-
duces artifacts as illustrated in Fig. 8c. We obtain historical
chunks by sampling from real videos, which yields superior
results as shown in Fig. 8d.
4.3. Application
3D Reconstruction.Benefiting from the long-term geomet-
ric consistency, we can integrate a feed-forward 3D recon-
struction model (Liu et al., 2025) to produce high-quality
point clouds from the generated videos, as presented in Fig.
1 (d) and Fig. 9.
Promptable Event.Beyond navigation control, WorldPlay
supports text-based interaction to trigger dynamic world
events (i.e., environmental transitions and object appear-
ances). As shown in Fig. 10 and Fig. 1 (e), users can prompt
Point Cloud
S S
S
A W
W
Figure 9.3D reconstruction results.We first utilize our model to
autoregressively generate videos. The videos are then processed
by a 3D reconstruction model to produce the final point clouds.
Balloon Appears
A wide open meadow stretches to 
the horizon, covered with colourful
wildflowers swaying gently in the 
wind. The scene feels bright and calm 
under the midday sun.
Rainbow Arches
W W W W
W W W W
Figure 10.Promptable event.Our method supports text-based
manipulation during streaming.
at any time to responsively alter the ongoing stream.
5. Conclusion
WorldPlay is a powerful world model with real-time inter-
action and long-term geometric consistency. It empowers
users to customize unique worlds from a single image or
text prompt. While focused on navigation control, its ar-
chitecture has shown potential for richer interaction like
dynamic, text-triggered events. By providing a systematic
framework for control, memory, and distillation, World-
Play marks a critical step toward creating consistent and
interactive virtual worlds.
Limitations.While WorldPlay demonstrates strong perfor-
mance, several avenues remain open for exploration and
improvement. First, our model can generawting videos of
approximately 30 seconds, efficiently scaling this frame-
work to longer durations, such as minutes or hours (Cui
et al., 2026a;b), remains a significant challenge. Second,
although distillation is utilized to mitigate error accumula-
tion, fundamentally averting this phenomenon during the
training of autoregressive diffusion models remains a criti-
cal open challenge. Moreover, expanding the action types
to a broader set with multi-agent interaction and complex
physical dynamics is another promising direction. Finally,
retrieval mechanisms based on the FOV may fail to accu-
rately identify memory context when faced with significant
occlusions (Yu et al., 2025b).
9
Acknowledgement
This work was supported by the Hong Kong Research
Grants Council under the Areas of Excellence scheme grant
AoE/E-601/22-R and NSFC/RGC Collaborative Research
Scheme grant CRS HKUST603/22.
Impact Statement
This paper presents work whose goal is to advance the field
of Machine Learning. There are many potential societal
consequences of our work, none which we feel must be
specifically highlighted here.
References
Alonso, E., Jelley, A., Micheli, V ., Kanervisto, A., Storkey,
A. J., Pearce, T., and Fleuret, F. Diffusion for world
modeling: Visual details matter in Atari. InAdvances in
Neural Information Processing Systems, volume 37, pp.
58757–58791, 2024. 3
Asim, M., Wewer, C., Wimmer, T., Schiele, B., and Lenssen,
J. E. MEt3R: Measuring multi-view consistency in gen-
erated images. InCVPR, pp. 6034–6044, 2025. 8
Bahmani, S., Skorokhodov, I., Qian, G., Siarohin, A., Mena-
pace, W., Tagliasacchi, A., Lindell, D. B., and Tulyakov,
S. AC3D: Analyzing and improving 3D camera control in
video diffusion transformers. InCVPR, pp. 22875–22889,
2025. 3
Bar, A., Zhou, G., Tran, D., Darrell, T., and LeCun, Y .
Navigation world models. InCVPR, pp. 15791–15801,
2025. 3
Cao, C., Zhou, J., Li, S., Liang, J., Yu, C., Wang, F., Xue,
X., and Fu, Y . Uni3C: Unifying precisely 3D-enhanced
camera and human motion controls for video generation.
InACM SIGGRAPH Asia, 2025. 3
Che, H., He, X., Liu, Q., Jin, C., and Chen, H. GameGen-X:
Interactive open-world game video generation. InICLR,
2025. 3
Chen, B., Mart ´ı Mons ´o, D., Du, Y ., Simchowitz, M.,
Tedrake, R., and Sitzmann, V . Diffusion Forcing: Next-
token prediction meets full-sequence diffusion. InAd-
vances in Neural Information Processing Systems, vol-
ume 37, pp. 24081–24125, 2024a. 2, 4
Chen, H., Zhang, Y ., Cun, X., Xia, M., Wang, X., Weng, C.,
and Shan, Y . VideoCrafter2: Overcoming data limitations
for high-quality video diffusion models. InCVPR, pp.
7310–7320, 2024b. 2
Chen, T., Hu, X., Ding, Z., and Jin, C. Learning world
models for interactive video generation. InAdvances in
Neural Information Processing Systems, volume 38, pp.
154456–154483, 2025. 2, 5
Cui, J., Wu, J., Li, M., Yang, T., Li, X., Wang, R., Bai,
A., Ban, Y ., and Hsieh, C.-J. Self-Forcing++: Towards
minute-scale high-quality video generation. InICLR,
2026a. 5, 9
Cui, J., Wu, J., Li, M., Yang, T., Li, X., Wang, R.,
Bai, A., Ban, Y ., and Hsieh, C.-J. LoL: Longer than
longer, scaling video generation to hour.arXiv preprint
arXiv:2601.16914, 2026b. 9
Decart, E. Oasis: A universe in a transformer. https:
//oasis-model.github.io/, 2024. 2, 4
Deepmind, G. Veo3 video model, 2025. https://deep
mind.google/models/veo/. 3
Duan, H., Yu, H.-X., Chen, S., Fei-Fei, L., and Wu, J. World-
Score: A unified evaluation benchmark for world genera-
tion. InICCV, pp. 27713–27724, 2025. 22
Frans, K., Hafner, D., Levine, S., and Abbeel, P. One step
diffusion via shortcut models. InICLR, 2025. 3
Gao, Y ., Guo, H., Hoang, T., Huang, W., Jiang, L., Kong, F.,
Li, H., Li, J., Li, L., Li, X., et al. Seedance 1.0: Exploring
the boundaries of video generation models.arXiv preprint
arXiv:2506.09113, 2025. 3
Geng, Z., Deng, M., Bai, X., Kolter, Z., and He, K. Mean
flows for one-step generative modeling. InAdvances in
Neural Information Processing Systems, volume 38, pp.
75460–75482, 2025. 3
Guo, Y ., Yang, C., Rao, A., Liang, Z., Wang, Y ., Qiao, Y .,
Agrawala, M., Lin, D., and Dai, B. AnimateDiff: Animate
your personalized text-to-image diffusion models without
specific tuning. InICLR, 2024. 2
He, H., Xu, Y ., Guo, Y ., Wetzstein, G., Dai, B., Li, H.,
and Yang, C. CameraCtrl: Enabling camera control for
text-to-video generation. InICLR, 2025a. 3, 6, 7
He, X., Peng, C., Liu, Z., Wang, B., Zhang, Y ., Cui, Q.,
Kang, F., Jiang, B., An, M., Ren, Y ., et al. Matrix-Game
2.0: An open-source, real-time, and streaming interactive
world model.arXiv preprint arXiv:2508.13009, 2025b.
2, 3, 4, 6, 7, 8
Henschel, R., Khachatryan, L., Poghosyan, H., Hayrapetyan,
D., Tadevosyan, V ., Wang, Z., Navasardyan, S., and Shi,
H. StreamingT2V: Consistent, dynamic, and extendable
long video generation from text. InCVPR, pp. 2568–
2577, 2025. 2
10
Ho, J., Jain, A., and Abbeel, P. Denoising diffusion prob-
abilistic models. InAdvances in Neural Information
Processing Systems, volume 33, pp. 6840–6851, 2020. 2
Hong, Y ., Mei, Y ., Ge, C., Xu, Y ., Zhou, Y ., Bi, S., Hold-
Geoffroy, Y ., Roberts, M., Fisher, M., Shechtman, E.,
et al. RELIC: Interactive video world model with long-
horizon memory.arXiv preprint arXiv:2512.04040, 2025.
3
Huang, J., Zhou, Q., Rabeti, H., Korovko, A., Ling, H.,
Ren, X., Shen, T., Gao, J., Slepichev, D., Lin, C.-H., et al.
VIPE: Video pose engine for 3D geometric perception.
arXiv preprint arXiv:2508.10934, 2025a. 16
Huang, T., Zheng, W., Wang, T., Liu, Y ., Wang, Z., Wu, J.,
Jiang, J., Li, H., Lau, R., Zuo, W., et al. V oyager: Long-
range and world-consistent video diffusion for explorable
3D scene generation.ACM TOG, 44(6):1–15, 2025b. 22
Huang, X., Li, Z., He, G., Zhou, M., and Shechtman, E.
Self Forcing: Bridging the train-test gap in autoregressive
video diffusion. InAdvances in Neural Information Pro-
cessing Systems, volume 38, pp. 167283–167308, 2025c.
2, 3, 5, 15
Huang, Z., He, Y ., Yu, J., Zhang, F., Si, C., Jiang, Y ., Zhang,
Y ., Wu, T., Jin, Q., Chanpaisit, N., et al. VBench: Com-
prehensive benchmark suite for video generative models.
InCVPR, pp. 21807–21818, 2024. 22
HunyuanWorld, T. HunyuanWorld 1.0: Generating immer-
sive, explorable, and interactive 3D worlds from words
or pixels.arXiv preprint arXiv:2507.21809, 2025. 3
Kang, M., Zhang, R., Barnes, C., Paris, S., Kwak, S., Park,
J., Shechtman, E., Zhu, J.-Y ., and Park, T. Distilling
diffusion models into conditional gans. InECCV, pp.
428–447. Springer, 2024. 3
Kim, J., Kang, J., Choi, J., and Han, B. FIFO-Diffusion:
Generating infinite videos from text without training. In
Advances in Neural Information Processing Systems, vol-
ume 37, pp. 89834–89868, 2024. 2
Kingma, D. P. and Welling, M. Auto-encoding variational
bayes.arXiv preprint arXiv:1312.6114, 2013. 4
Kong, W., Tian, Q., Zhang, Z., Min, R., Dai, Z., Zhou, J.,
Xiong, J., Li, X., Wu, B., Zhang, J., et al. HunyuanVideo:
A systematic framework for large video generative mod-
els.arXiv preprint arXiv:2412.03603, 2024a. 3, 15
Kong, X., Liu, S., Lyu, X., Taher, M., Qi, X., and Davison,
A. J. EscherNet: A generative model for scalable view
synthesis. InCVPR, pp. 9503–9513, 2024b. 3
Kuaishou. Kling video model, 2024. https://klinga
i.com/global/. 3
Li, J., Tang, J., Xu, Z., Wu, L., Zhou, Y ., Shao, S., Yu, T.,
Cao, Z., and Lu, Q. Hunyuan-GameCraft: High-dynamic
interactive game video generation with hybrid history
condition.arXiv preprint arXiv:2506.17201, 2025a. 3, 6,
7, 8
Li, R., Torr, P., Vedaldi, A., and Jakab, T. VMem: Consistent
interactive video scene generation with surfel-indexed
view memory. InICCV, 2025b. 2, 3, 6, 7, 8
Li, R., Yi, B., Liu, J., Gao, H., Ma, Y ., and Kanazawa, A.
Cameras as relative positional encoding. InAdvances in
Neural Information Processing Systems, volume 38, pp.
15984–16009, 2025c. 3, 4, 5
Li, S., Xue, F., Baranwal, C., Li, Y ., and You, Y . Se-
quence parallelism: Long sequence training from sys-
tem perspective. In Rogers, A., Boyd-Graber, J., and
Okazaki, N. (eds.),Proceedings of the 61st Annual Meet-
ing of the Association for Computational Linguistics (V ol-
ume 1: Long Papers), pp. 2391–2404, Toronto, Canada,
July 2023. Association for Computational Linguistics.
doi: 10.18653/v1/2023.acl-long.134. URL https:
//aclanthology.org/2023.acl-long.134/ .
6
Li, X., Wang, T., Gu, Z., Zhang, S., Guo, C., and Cao, L.
FlashWorld: High-quality 3D scene generation within
seconds. InICLR, 2026. 3
Li, Z., Li, C., Mao, X., Lin, S., Li, M., Zhao, S., Xu, Z., Li,
X., Feng, Y ., Sun, J., et al. Sekai: A video dataset towards
world exploration. InAdvances in Neural Information
Processing Systems, volume 38, 2025d. 16
Lin, S., Wang, A., and Yang, X. SDXL-Lightning: Pro-
gressive adversarial diffusion distillation.arXiv preprint
arXiv:2402.13929, 2024. 3
Lin, S., Xia, X., Ren, Y ., Yang, C., Xiao, X., and Jiang,
L. Diffusion adversarial post-training for one-step video
generation. InICML, 2025a. 3
Lin, S., Yang, C., He, H., Jiang, J., Ren, Y ., Xia, X., Zhao,
Y ., Xiao, X., and Jiang, L. Autoregressive adversarial
post-training for real-time interactive video generation.
InAdvances in Neural Information Processing Systems,
volume 38, pp. 41061–41086, 2025b. 3
Ling, L., Sheng, Y ., Tu, Z., Zhao, W., Xin, C., Wan, K., Yu,
L., Guo, Q., Yu, Z., Lu, Y ., et al. DL3DV-10K: A large-
scale scene dataset for deep learning-based 3D vision. In
CVPR, pp. 22160–22169, 2024. 16
Lipman, Y ., Chen, R. T., Ben-Hamu, H., Nickel, M., and
Le, M. Flow matching for generative modeling. InICLR,
2023. 2, 4
11
Liu, F., Sun, W., Wang, H., Wang, Y ., Sun, H., Ye, J.,
Zhang, J., and Duan, Y . ReconX: Reconstruct any scene
from sparse views with video diffusion model.IEEE
Transactions on Image Processing, 2026a. 3
Liu, K., Hu, W., Xu, J., Shan, Y ., and Lu, S. Rolling Forcing:
Autoregressive long video diffusion in real time. InICLR,
2026b. 5, 15
Liu, Y ., Min, Z., Wang, Z., Wu, J., Wang, T., Yuan, Y .,
Luo, Y ., and Guo, C. WorldMirror: Universal 3D world
reconstruction with any-prior prompting.arXiv preprint
arXiv:2510.10726, 2025. 9
Lu, Y ., Ren, Y ., Xia, X., Lin, S., Wang, X., Xiao, X., Ma,
A. J., Xie, X., and Lai, J.-H. Adversarial distribution
matching for diffusion distillation towards efficient image
and video synthesis. InICCV, pp. 16818–16829, 2025. 3
Mao, X., Li, Z., Li, C., Xu, X., Ying, K., He, T., Pang, J.,
Qiao, Y ., and Zhang, K. YUME-1.5: A text-controlled
interactive world generation model.arXiv preprint
arXiv:2512.22096, 2025a. 3
Mao, X., Lin, S., Li, Z., Li, C., Peng, W., He, T., Pang,
J., Chi, M., Qiao, Y ., and Zhang, K. YUME: An
interactive world generation model.arXiv preprint
arXiv:2507.17744, 2025b. 3
Minimax. Hailuo video model, 2024. https://hailuo
ai.video. 3
Miyato, T., Jaeger, B., Welling, M., and Geiger, A. GTA:
A geometry-aware attention mechanism for multi-view
transformers. InICLR, 2024. 3
Parker-Holder, J., Ball, P., Bruce, J., Dasagi, V ., Holsheimer,
K., Kaplanis, C., Moufarek, A., Scully, G., et al. Genie
2: A large-scale foundation world model. 2024. URL
https://deepmind.google/discover/blo
g/genie-2-a-large-scale-foundation-w
orld-model/. 2
Peebles, W. and Xie, S. Scalable diffusion models with
transformers. InICCV, pp. 4195–4205, 2023. 3, 4
Redmon, J., Divvala, S., Girshick, R., and Farhadi, A. You
only look once: Unified, real-time object detection. In
CVPR, pp. 779–788, 2016. 16
Ren, X., Shen, T., Huang, J., Ling, H., Lu, Y ., Nimier-
David, M., M¨uller, T., Keller, A., Fidler, S., and Gao, J.
Gen3C: 3D-informed world-consistent video generation
with precise camera control. InCVPR, pp. 6121–6132,
2025. 2, 3, 6, 7, 8
Rombach, R., Blattmann, A., Lorenz, D., Esser, P., and
Ommer, B. High-resolution image synthesis with latent
diffusion models. InCVPR, pp. 10684–10695, 2022. 2
Runway. Introducing GEN-3 alpha: A new frontier for
video gneration. 2024. URL https://runwayml
.com/research/introducing-gen-3-alpha .
22
Salimans, T. and Ho, J. Progressive distillation for fast
sampling of diffusion models. InICLR, 2022. 3
Sauer, A., Boesel, F., Dockhorn, T., Blattmann, A., Esser, P.,
and Rombach, R. Fast high-resolution image synthesis
with latent adversarial diffusion distillation. InACM
SIGGRAPH Asia, pp. 1–11, 2024a. 3
Sauer, A., Lorenz, D., Blattmann, A., and Rombach, R.
Adversarial diffusion distillation. InECCV, pp. 87–103.
Springer, 2024b. 3
Shin, J., Li, Z., Zhang, R., Zhu, J.-Y ., Park, J., Shechtman,
E., and Huang, X. MotionStream: Real-time video gen-
eration with interactive motion controls. InICLR, 2026.
3
Song, Y ., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Er-
mon, S., and Poole, B. Score-based generative modeling
through stochastic differential equations. InICLR, 2021.
2
Su, J., Ahmed, M., Lu, Y ., Pan, S., Bo, W., and Liu, Y .
RoFormer: Enhanced transformer with rotary position
embedding.Neurocomputing, 568, 2024. 2, 5
Sun, W., Chen, S., Liu, F., Chen, Z., Duan, Y ., Zhang, J.,
and Wang, Y . DimensionX: Create any 3D and 4D scenes
from a single image with controllable video diffusion. In
ICCV, 2025a. 3
Sun, W., Wei, F., Zhao, J., Chen, X., Chen, Z., Zhang, H.,
Zhang, J., and Lu, Y . From virtual games to real-world
play.arXiv preprint arXiv:2506.18901, 2025b. 3
Tang, J., Liu, J., Li, J., Wu, L., Yang, H., Zhao, P., Gong,
S., Yuan, X., Shao, S., and Lu, Q. Hunyuan-GameCraft-
2: Instruction-following interactive game world model.
arXiv preprint arXiv:2511.23429, 2025. 3
Valevski, D., Leviathan, Y ., Arar, M., and Fruchter, S. Dif-
fusion models are real-time game engines. InICLR, 2025.
3
Wan, T., Wang, A., Ai, B., Wen, B., Mao, C., Xie, C.-W.,
Chen, D., Yu, F., Zhao, H., Yang, J., et al. Wan: Open
and advanced large-scale video generative models.arXiv
preprint arXiv:2503.20314, 2025. 3, 15
Wang, S., Leroy, V ., Cabon, Y ., Chidlovskii, B., and Revaud,
J. DUSt3R: Geometric 3D vision made easy. InCVPR,
pp. 20697–20709, 2024a. 8
12
Wang, Z., Lu, C., Wang, Y ., Bao, F., Li, C., Su, H., and Zhu,
J. ProlificDreamer: High-fidelity and diverse text-to-3D
generation with variational score distillation. InAdvances
in Neural Information Processing Systems, volume 36,
pp. 8406–8441, 2023. 3
Wang, Z., Yuan, Z., Wang, X., Li, Y ., Chen, T., Xia, M., Luo,
P., and Shan, Y . MotionCtrl: A unified and flexible motion
controller for video generation. InACM SIGGRAPH, pp.
1–11, 2024b. 3, 6
Wiedemer, T., Li, Y ., Vicol, P., Gu, S. S., Matarese, N., Swer-
sky, K., Kim, B., Jaini, P., and Geirhos, R. Video mod-
els are zero-shot learners and reasoners.arXiv preprint
arXiv:2509.20328, 2025. 3
Wu, J. Z., Zhang, Y ., Turki, H., Ren, X., Gao, J., Shou,
M. Z., Fidler, S., Gojcic, Z., and Ling, H. Difix3D+:
Improving 3D reconstructions with single-step diffusion
models. InCVPR, pp. 26024–26035, 2025. 16
Xiang, J., Gu, Y ., Liu, Z., Feng, Z., Gao, Q., Hu, Y ., Huang,
B., Liu, G., Yang, Y ., Zhou, K., et al. PAN: A world
model for general, interactable, and long-horizon world
simulation.arXiv preprint arXiv:2511.09057, 2025. 3
Xiao, G., Tian, Y ., Chen, B., Han, S., and Lewis, M. Effi-
cient streaming language models with attention sinks. In
ICLR, 2024. 15
Xiao, Z., Lan, Y ., Zhou, Y ., Ouyang, W., Yang, S., Zeng,
Y ., and Pan, X. WorldMem: Long-term consistent world
simulation with memory. InAdvances in Neural Informa-
tion Processing Systems, volume 38, pp. 49632–49652,
2026. 2, 3, 4, 5
Xu, J., Zou, X., Huang, K., Chen, Y ., Liu, B., Cheng, M.,
Shi, X., and Huang, J. EasyAnimate: A high-performance
long video generation method based on transformer ar-
chitecture. InACM MM, 2025. 22
Yang, S., Huang, W., Chu, R., Xiao, Y ., Zhao, Y ., Wang,
X., Li, M., Xie, E., Chen, Y ., Lu, Y ., et al. LongLive:
Real-time interactive long video generation. InICLR,
2026. 5, 9, 15, 22
Yang, Z., Teng, J., Zheng, W., Ding, M., Huang, S., Xu,
J., Yang, Y ., Hong, W., Zhang, X., Feng, G., et al.
CogVideoX: Text-to-video diffusion models with an ex-
pert transformer. InICLR, 2024. 2, 22
Yesiltepe, H., Meral, T. H. S., Akan, A. K., Oktay, K., and
Yanardag, P. Infinity-RoPE: Action-controllable infinite
video generation emerges from autoregressive self-rollout.
InCVPR, 2026. 3
Yin, T., Gharbi, M., Park, T., Zhang, R., Shechtman, E., Du-
rand, F., and Freeman, B. Improved distribution match-
ing distillation for fast image synthesis. InAdvances in
Neural Information Processing Systems, volume 37, pp.
47455–47487, 2024a. 2, 3, 5
Yin, T., Gharbi, M., Zhang, R., Shechtman, E., Durand, F.,
Freeman, W. T., and Park, T. One-step diffusion with
distribution matching distillation. InCVPR, pp. 6613–
6623, 2024b. 3
Yin, T., Zhang, Q., Zhang, R., Freeman, W. T., Durand, F.,
Shechtman, E., and Huang, X. From slow bidirectional
to fast autoregressive video diffusion models. InCVPR,
pp. 22963–22974, 2025. 3, 5
Yu, H.-X., Duan, H., Hur, J., Sargent, K., Rubinstein, M.,
Freeman, W. T., Cole, F., Sun, D., Snavely, N., Wu, J.,
et al. WonderJourney: Going from anywhere to every-
where. InCVPR, pp. 6658–6667, 2024. 22
Yu, H.-X., Duan, H., Herrmann, C., Freeman, W. T., and
Wu, J. WonderWorld: Interactive 3D scene generation
from a single image. InCVPR, pp. 5916–5926, 2025a. 3,
22
Yu, J., Bai, J., Qin, Y ., Liu, Q., Wang, X., Wan, P., Zhang,
D., and Liu, X. Context as Memory: Scene-consistent
interactive long video generation with memory retrieval.
InACM SIGGRAPH Asia, 2025b. 2, 3, 4, 5, 8, 9
Yu, J., Qin, Y ., Wang, X., Wan, P., Zhang, D., and Liu,
X. GameFactory: Creating new games with generative
interactive videos. InICCV, 2025c. 3
YU, M., Hu, W., Xing, J., and Shan, Y . TrajectoryCrafter:
Redirecting camera trajectory for monocular videos via
diffusion models. InICCV, 2025. 3
Yu, W., Xing, J., Yuan, L., Hu, W., Li, X., Huang, Z., Gao,
X., Wong, T.-T., Shan, Y ., and Tian, Y . ViewCrafter:
Taming video diffusion models for high-fidelity novel
view synthesis.IEEE Transactions on Pattern Analysis
and Machine Intelligence, 2025. 3, 6, 7
Zhang, H., Chen, X., Wang, Y ., Liu, X., Wang, Y ., and
Qiao, Y . AccVideo: Accelerating video diffusion model
with synthetic dataset.arXiv preprint arXiv:2503.19462,
2025a. 3
Zhang, J., Wei, J., Zhang, P., Zhu, J., and Chen, J. SageAt-
tention: Accurate 8-bit attention for plug-and-play infer-
ence acceleration. InICLR, 2025b. 6
Zhang, L., Cai, S., Li, M., Wetzstein, G., and Agrawala,
M. Frame context packing and drift prevention in next-
frame-prediction video diffusion models. InAdvances in
Neural Information Processing Systems, volume 38, pp.
30546–30566, 2025c. 3
13
Zhou, J., Gao, H., V oleti, V ., Vasishta, A., Yao, C.-H., Boss,
M., Torr, P., Rupprecht, C., and Jampani, V . Stable Virtual
Camera: Generative view synthesis with diffusion models.
InICCV, pp. 12405–12414, 2025. 6, 7
Zhou, Y ., Wang, Q., Cai, Y ., and Yang, H. Allegro: Open the
black box of commercial-level video generation model.
arXiv preprint arXiv:2410.15458, 2024. 22
14
A. Training and Inference Details
We adopt the pretrained DiT-based video diffusion models (Wan et al., 2025; Kong et al., 2024a) as the backbone. For
the chunk-wise autoregressive diffusion transformer, we group 4 latents into a chunk. For the memory context, we set
the temporal memory length to 3 chunks and the spatial memory length to 1 chunk. Moreover, inspired by (Yang et al.,
2026; Liu et al., 2026b; Xiao et al., 2024), we observe that preserving the first chunk as attention sink enhances long-term
consistency and further mitigates error accumulation. For the bidirectional teacher model Vβ, we also adopt the dual-action
representation and construct the memory context as described in Sec. 3.4. The training consists of three stages.
Stage One: Action Control.In the first stage, we focus on injecting action control into the pretrained model. We employ
the dual action representation to the pretrained model and train the bidirectional action model for 30K iterations. Then, we
replace the 3D self-attention with block causal attention and train for an additional 30K iterations as our AR action model.
We find that this enables the AR action model to converge more easily. In this stage, the model is trained on 61 frames (4
chunks) using the Adam optimizer with a learning rate of1e−5and a batch size of 64.
Stage Two: Memory.In the second stage, we train the bidirectional action model and the AR action model with context
memory as described in Sec.3.3 and Sec.3.4, respectively. For the bidirectional action model, the generation sequence
consists of 4 chunks xj:j+3 (16 latents, 61 frames). We utilize Cj:j+3 −x j:j+3 as a variable-length memory context for
the teacher. Following the Flow Matching framework, we apply noise from [0,1] to xj:j+3 , while the memory context
Cj:j+3 −x j:j+3 undergoes uniform noise sampling from [0,0.2] to enable robust conditioning. Crucially, the training
loss are computed strictly on the generation sequence. In stage two, both the bidirectional and AR models are trained on
sequences of up to 160 latents (637 frames). Other settings remain the same as in the first stage.
Stage Three: Context Forcing.In the final stage, we use the bidirectional model as the teacher and the AR model as
the student for distillation. To stabilize the distillation process, we employ a progressive training strategy that gradually
increases the maximum length of the generated latents. For the student model, the learning rate is set to 1e−6 , while for
the bidirectional model, which is used to compute the fake score, the learning rate is set to 2e−7 . The models are trained
for 2K iteration with a batch size of 64. All other hyperparameters follow (Huang et al., 2025c). For the details of context
forcing, see Algorithm 1.
Finally, our AR model can produce multiple chunks in a streaming fashion with KV cache as shown in Algorithm 2. When
the user provides only camera poses, we first compute the relative translations and rotations between consecutive poses, and
then apply a thresholding mechanism to identify and convert them into discrete actions. Conversely, when only discrete
actions are available, we use the predefined relative translations and rotations associated with each action to convert them
into camera poses.
Algorithm 1Context Forcing Training
Require:Number of denoising timestepsdand chunksn= 4
Require:DatasetD(encoded by 3D V AE)
Require:AR diffusion modelN θ
Require:Bidirectional diffusion modelV f ake
β andV real
1:loop
2: Progressively increase maximum chunk lengthm
3: Sample chunk lengthj∼Uniform(0,1, . . . , m)
4: Sample contextx 0:j−1 ∼D
5:fori=j, . . . , j+n−1do
6: Initializex init
i ∼ N(0, I)
7: Reconstitute context memoryC i ⊆ {x0, . . . , xi−1}
8: Samples∼Uniform(1,2, . . . , d)
9: Self-rollout xi using Nθ with Ci and s denoising steps
10:end for
11: Align context memoryC tea ←C j:j+n−1 −x j:j+n−1
12: Sample diffusion timestepk∼[0,1]
13:ˆx j:j+n−1 ←AddNoise(x j:j+n−1 , k)
14: Fake scoreS f ake←V f ake
β (ˆxj:j+n−1 , Ctea, k)
15: Real scoreS f ake←V real(ˆxj:j+n−1 , Ctea, k)
16: Updateθvia distribution matching loss
17: Updateβvia flow matching loss (Huang et al., 2025c)
18:end loop
Algorithm 2Inference with KV Cache
Require:Number of inference chunksn c
Require:Denoise timesteps{k 1, . . . , kd}
Require:Number of inference chunksn c
Require: AR diffusion model Nθ (returns KV embeddings via
N KV
θ )
1: Initialize model outputX θ ←[]
2: Initialize KV cacheKV←[]
3:fori= 0, . . . , nc −1do
4: Initializex i ∼ N(0, I)
5: Reconstitute context memoryC i ⊆ {x0, . . . , xi−1}
6:fors=d, . . . ,1do
7:ifs=dandi >1then
8: ResetKV←N KV
θ (Ci,0)
9:end if
10: Denoisex i ←N θ(xi,KV, ks)
11:end for
12: Add outputX θ.append(xi)
13:end for
14:returnX θ
15
Table 7.Data organization.The table details the four categories of data, their sources, the availability of action annotations (discrete and
continuous), the number of clips, and their corresponding ratio in the final dataset.
Category Data Source Annotation (discrete, continuous) # Clips Ratios
Real-World Dynamics Sekai (Li et al., 2025d) (✗,✗) 40K 12.5%
Real-World 3D Scene DL3DV (Ling et al., 2024) (✔,✔) 60K 18.75%
Synthetic 3D Scene UE Rendering (✗,✔) 50K 15.625%
Simulation Dynamics Game Video Recordings (✔,✗) 170K 53.125%
Figure 11.Camera trajectories included in our collected dataset.
B. Dataset
Table 7 provides a comprehensive breakdown of our dataset. We deliberately curate a diverse and high-quality collection,
encompassing data from the simulation engine and real world, as well as static and dynamic environments, to guarantee the
strong generalization of our model.
For Real-World Dynamics, we employ the Sekai dataset (Li et al., 2025d). However, the original videos often suffer from
scene clutter and high dynamics. To address these issues, we implement a rigorous filtering pipeline. Specifically, we apply
a state-of-the-art object detection model (YOLO (Redmon et al., 2016)) to identify the presence of crowds and vehicles.
By setting an empirical threshold, we filter out clips with high densities of moving objects, thereby ensuring annotation
accuracy and stable training.
Regarding the Real-World 3D Scene data (DL3DV (Ling et al., 2024)), the original videos lack diversity in camera
movement speed and trajectory complexity. To overcome this, we implement a sophisticated processing workflow: 3D
Scene Reconstruction → Customized Trajectory Rendering → Visual Quality Filtering → Video Repair Post-processing
(using Difix3D+ (Wu et al., 2025)). This procedure yields additional 60K high-quality real video clips featuring balanced
movement speed. During the customized trajectory rendering stage, we deliberately design diverse revisit trajectories
to facilitate the learning of long-term geometric consistency. The discrete actions and continuous camera poses in these
rendered data are highly accurate, which helps the model learn well-structured action patterns.
For Synthetic 3D Scene (UE Rendering) data, we collect hundreds of UE scenes and obtain 50K video clips by rendering
complex, customized trajectories. For Simulation Dynamics (Game Video Recordings), we establish a dedicated game
recording platform and invite players to record 170K video clips from 1st/3rd-person AAA games.
We segment the original long videos into 30 to 40 seconds clips and employ a vision-language model to produce descriptive
text annotations for every clip. Subsequently, we leverage VIPE (Huang et al., 2025a) to generate high-quality camera
poses for clips without camera annotations. However, given the long duration and high scene diversity of our dataset, we
observe that pose estimation could be inaccurate,i.e., pose collapse. Therefore, we filter out videos whose adjacent frames
exhibit erratic camera positions or rotation angles. Specifically, we utilize the Peak-to-Median Ratio (PMR, the ratio of the
maximum inter-frame motion to the median) of inter-frame motions as a detection metric. We subsample the predicted
poses every four frames and compute the relative transformations to approximate the camera’s instantaneous velocity. By
evaluating the PMR, we can robustly identify impulsive pose jumps. Clips exhibiting a PMR above a conservative threshold
(set to 5.0 in our experiments) are classified as unacceptable and are discarded. Finally, for clips lacking discrete action
annotations, we derive them from the continuous camera poses: we project the rotation and translation components onto the
x, y, zaxes and apply a threshold to map these continuous values into corresponding discrete action states.
16
Table 8.Left: comparison of Models under Context Forcing.The results are evaluated on the long-term test data. Student (AR) denotes
the AR model before distillation, Teacher (bidirectional) refers to the memory-augmented bidirectional video diffusion model, and Final
(distilled) represents the AR model after distillation. NFE denotes the number of function evaluations.Right: ablation for memory size.
Spa. and Tem. denote the number of chunks in spatial memory and temporal memory, respectively.
NFE PSNR↑SSIM↑LPIPS↓R dist ↓T dist ↓
Student (AR) 100 16.27 0.425 0.495 0.611 0.991
Teacher (Bidirectional)100 19.31 0.5990.3830.209 0.717
Final (Distilled) 4 18.94 0.5850.3710.332 0.797
Spa. Tem. PSNR↑SSIM↑LPIPS↓R dist ↓T dist ↓
3 1 16.410.418 0.502 0.634 1.054
1 3 16.270.425 0.495 0.611 0.991
Fig. 11 illustrates the camera trajectories. Our dataset contains complex and diverse trajectories, including a large number of
revisit trajectories, which enables our model to learn precise action control and long-term geometric consistency.
C. Additional Experimental Results
C.1. More Qualitative Results
Fig. 12 illustrates the results of WorldPlay under various actions and virtual environments. As shown in the first three rows,
we can interact with complex composite actions,e.g., various combinations of movements. Moreover, WorldPlay can follow
intricate trajectories, such as complex rotations and alternating sequences of rotations and movements as demonstrated in
the middle six rows. This enhanced control capability is enabled by our dual action representation, which allows for more
precise and reliable action guidance. Furthermore, WorldPlay exhibits strong generalization, enabling it to control different
types of agents,e.g., human or animals, to roam within the scenes as shown in the last two rows in Fig. 12 and the last two
cases in Fig. 13. For more intuitive perspectives, please refer to the supplementary videos.
C.2. Long Video Generation
Dynamic Degree
Color
T emporal Flickering
Spatial Relationship
Subject Consistency
Overall Consistency
T emporal Style
Appearance StyleSceneBackground Consistency
Motion Smoothness
Human Action
Multiple Objects
Object Class
Imaging Quality
Aesthetic Quality
20
40
60
80
VBench metrics and comparison with previous state-of-the-art methods. Ours
Gen3C
ViewCrafter
GameCraft
Matrix-Game-2.0
Figure 15.VBench evaluation.
Fig. 14 presents long video generation results from World-
Play, we maintain long-term consistency,e.g., frame 1 and
frame 252 in the top two examples, and preserve high vi-
sual quality throughout the entire sequence. Moreover,
our context memory ensures that the generation time for
each chunk remains constant and does not increase as the
video length grows, enabling real-time interactivity and
enhancing the user’s immersive experience. Furthermore,
the first three rows of Fig. 13 illustrate the generated
results spanning 637 frames.
C.3. Comparison of Models under Context Forcing
We provide a comprehensive comparison of different mod-
els under context forcing in Table 8 and Fig. 16. The
teacher model exhibits better control capability and visual
quality due to the bidirectional nature, which provides
reliable guidance during distillation. However, this limits its real-time interactivity. Through context forcing, we mitigate
error accumulation while maintaining and even surpassing long-term consistency of the student model, yielding improved
overall performance. In addition, context forcing reduces the student model’s inference steps, enabling real-time interaction.
C.4. Ablation for Memory Size
Table 8 evaluates the effect of different memory sizes. Using a larger spatial memory size leads to slightly better PSNR
metric, while a larger temporal memory size better preserves the pretrained model’s temporal continuity, resulting in better
overall performance. Moreover, a larger spatial memory size may significantly increase the teacher model’s memory size,
as the spatial memory of adjacent chunks may completely differ, while their temporal memory overlaps. This not only
increases the difficulty of training the teacher model but also poses challenges for distillation.
17
W
SA D
 W D W D S A S A
W D
W A W A S D S D S D
W
SA D
W D W D W A W A W A
W
SA D
W
SA D
A D
W
SA D
W
SA D
 W S
W WW W W
W
SA D
W
SA D
W W W
W
SA D
W W W
W
SA D
W W W
W
SA D D D
Figure 12.More qualitative results.
18
W
SA D
W
SA D
W
SA D
W
SA D
W
SA D
 W W AA
D D D S S
W W AA
D D S S S
Figure 13.More visualization results.
19
Frame 1 Frame 14 Frame 28 Frame 42 Frame 56 Frame 70 Frame 84
Frame 98 Frame 112 Frame 126 Frame 140 Frame 154 Frame 168 Frame 182
Frame 196 Frame 210 Frame 224 Frame 238 Frame 252 Frame 266 Frame 280
Frame 294 Frame 308 Frame 322 Frame 336 Frame 350 Frame 364 Frame 378
Frame 1 Frame 14 Frame 28 Frame 42 Frame 56 Frame 70 Frame 84
Frame 98 Frame 112 Frame 126 Frame 140 Frame 154 Frame 168 Frame 182
Frame 196 Frame 210 Frame 224 Frame 238 Frame 252 Frame 266 Frame 280
Frame 294 Frame 308 Frame 322 Frame 336 Frame 350 Frame 364 Frame 378
W W W W W W
W W W W W
W W W W
W W W
W
 W
Frame 1 Frame 14 Frame 28 Frame 42 Frame 56 Frame 70 Frame 84
Frame 98 Frame 112 Frame 126 Frame 140 Frame 154 Frame 168 Frame 182
Frame 196 Frame 210 Frame 224 Frame 238 Frame 252 Frame 266 Frame 280
Frame 294 Frame 308 Frame 322 Frame 336 Frame 350 Frame 364 Frame 378
Figure 14.Long video generation.
20
a) Student (AR)
b) Teacher (Bidirectional)
c) Final (Distilled)
Figure 16.Visualization of different models under context forcing.
Video Continuation
Sky Darkens Flame Erupts
S S S S S
Promptable Event
Traveler Walks Dog Roams
W W W WW
Figure 17.Visualization of promptable event and video continuation.
21
Table 9.Quantitative comparison on theWorldScore. Bold and underline presents the 1st,Boldindicates the 2nd, and underline means
the 3rd.
Method WorldScore
Average
Camera
Control
Object
Control
Content
Alignment
3D
Consistency
Photometric
Consistency
Style
Consistency
Subjective
Quality
WonderJourney (Yu et al., 2024) 63.75 84.60 37.10 35.54 80.60 79.03 62.82 66.56
WonderWorld (Yu et al., 2025a) 72.69 92.98 51.7671.25 86.87 85.56 70.57 49.81
EasyAnimate (Xu et al., 2025) 52.85 26.72 54.50 50.76 67.29 47.35 73.05 50.31
Allegro (Zhou et al., 2024) 55.31 24.84 57.47 51.48 70.50 69.89 65.60 47.41
Gen-3 (Runway, 2024) 60.71 29.47 62.92 50.49 68.31 87.09 62.82 63.85
CogVideoX-I2V (Yang et al., 2024) 62.15 38.27 40.07 36.73 86.21 88.1283.22 62.44
V oyager (Huang et al., 2025b) 77.62 85.95 66.92 68.92 81.56 85.9984.89 71.09
Ours 79.74 88.76 69.05 66.51 86.43 89.07 85.17 73.16
C.5. Evaluation on VBench
We evaluate our model on VBench (Huang et al., 2024) across diverse metrics. For each baseline, we provide the same
image and action to generate long-horizon videos. The results presented in Fig. 15 demonstrate the superior performance of
WorldPlay. Notably, our method achieves outstanding results in key aspects such as consistency, motion smoothness, and
scene generalizability.
C.6. Evaluation on WorldScore
We conduct a comprehensive evaluation using the WorldScore (Duan et al., 2025) benchmark, which consists of 2,000
diverse test cases encompassing various styles and scenarios for the static setting. Each case requires generating content
based on an input image, a text prompt, and a specific camera trajectory. To assess the effectiveness of our model, we
compare it against several state-of-the-art 3D and video generation baselines. Following the evaluation protocol established
by V oyager (Huang et al., 2025b), we focus on metrics that reflect controllability and generation quality across novel views.
As demonstrated in Table 9, our method achieves the highest average score among all compared models, highlighting our
model’s superior performance in both precise controllability and high-fidelity generation quality.
D. User Study
We conduct a comprehensive user study across multiple dimensions, including visual quality, control accuracy, and long-term
consistency. In our setup, users are presented with two videos, generated from the same initial image and action inputs,
and asked to select their preference based on the specified criteria. To ensure the robustness of our evaluation, we select
300 cases from diverse benchmarks such as VBench (Huang et al., 2024) and WorldScore (Duan et al., 2025), and 300
customized trajectories. The final results are then evaluated by a panel of 30 assessors. As shown in Fig. 18, compared
to other baselines, our distilled model achieves superior generation quality across all aforementioned evaluation metrics,
clearly demonstrating our model’s capability for both real-time interaction and long-term consistency.
E. Additional Applications
E.1. Promptable Event
0 20 40 60 80 100
Preference Rate (%)
Ours
Ours
Ours
Ours
Ours
T eacher 
 (Bidirectional)
Gen3C
ViewCrafter
Matrix-Game-2.0
GameCraft
48.1% 51.9%
72.9% 27.1%
92.1% 7.9%
78.4% 21.6%
88.5% 11.5%
Preference Study Results
Figure 18.Human evaluation.
Due to the autoregressive nature of WorldPlay, we can
modify the text prompt at any time to control the sub-
sequent generated content. Specifically, inspired by
LongLive (Yang et al., 2026), we employ a KV-recache
technique to refresh the cached key–value states when-
ever the text prompt is modified. This effectively erases
residual information from the previous prompt while pre-
serving the motion and visual cues necessary to main-
tain temporal continuity. As shown in the upper part of
Fig. 17, we can change the weather and trigger a fire erup-
tion, or introduce new objects and characters. Through
promptable event, we can generate various complex and
22
uncommon scenarios, which can benefit agent learning by enabling agents to handle these unexpected situations.
E.2. Video Continuation
As shown at the bottom of Fig. 17, WorldPlay can generate follow-up content that remains highly consistent with a given
initial video clip in terms of motion, appearance, and lighting. This enables stable video continuation, effectively extending
the original video while preserving spatial-temporal consistency and content coherence, which opens up new possibilities in
creative video generation and virtual environment construction.
23
