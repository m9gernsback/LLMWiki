---
title: "Voyager: Long-Range and World-Consistent Video Diffusion for Explorable 3D Scene Generation"
source: https://arxiv.org/abs/2506.04225
collected: 2026-08-14
published: 2025-06-04
authors: Huang, Zheng, Wang, Liu, Wang, Wu, Jiang, Li, Zuo, Guo (HIT; Southeast University; Tencent Hunyuan)
---

# Voyager: Long-Range and World-Consistent Video Diffusion for Explorable 3D Scene Generation

> arXiv:2506.04225, v1 (4 Jun 2025). ACM TOG (SIGGRAPH Asia Journal) 2025.
> Original PDF preserved at `Voyager_LongRangeWorldConsistentVideoDiffusionForExplorable3DSceneGeneration.pdf` (same directory).
> Text below extracted from the PDF with pypdf; page-break markers removed, content otherwise verbatim.

arXiv:2506.04225v1  [cs.CV]  4 Jun 2025
Voyager: Long-Range and World-Consistent Video Diffusion for
Explorable 3D Scene Generation
TIANYU HUANG∗, Harbin Institute of Technology, China
WANGGUANDONG ZHENG∗, Southeast University, China
TENGFEI WANG†, Tencent Hunyuan, China
YUHAO LIU, City University of Hong Kong, China
ZHENWEI WANG, City University of Hong Kong, China
JUNTA WU, Tencent Hunyuan, China
JIE JIANG, Tencent Hunyuan, China
HUI LI, Harbin Institute of Technology, China
RYNSON W.H. LAU, City University of Hong Kong, China
WANGMENG ZUO†, Harbin Institute of Technology, China
CHUNCHAO GUO, Tencent Hunyuan, China
World ExplorationWorld Reconstruction
0
 15
 30
 45
 60
0
 15
 30
 45
 60
Generated RGB
Generated DepthGenerated Point Cloud
60
45
30
15
Input Generated Video
Camera Control
30
15
 45
 60
30
15
 45
 60
60
45
30
15
Fig. 1. Voyager is a world-consistent video generation and reconstruction framework. Up: Voyager can generate 3D-consistent scene videos for world
exploration following custom camera trajectories. Bottom: Voyager jointly generates aligned depth and RGB video for effective and direct 3D reconstruction.
Real-world applications like video gaming and virtual reality often demand
the ability to model 3D scenes that users can explore along custom camera
trajectories. While significant progress has been made in generating 3D ob-
jects from text or images, creating long-range, 3D-consistent, explorable 3D
∗Both authors contributed equally to this research.
†∗ Corresponding author.
scenes remains a complex and challenging problem. In this work, we present
Voyager, a novel video diffusion framework that generates world-consistent
3D point-cloud sequences from a single image with user-defined camera path.
Unlike existing approaches, Voyager achieves end-to-end scene generation
and reconstruction with inherent consistency across frames, eliminating
the need for 3D reconstruction pipelines ( e.g., structure-from-motion or
2 • Tianyu Huang, Wangguandong Zheng, Tengfei Wang, Yuhao Liu et al.
multi-view stereo). Our method integrates three key components: 1) World-
Consistent Video Diffusion: A unified architecture that jointly generates
aligned RGB and depth video sequences, conditioned on existing world ob-
servation to ensure global coherence 2) Long-Range World Exploration:
An efficient world cache with point culling and an auto-regressive inference
with smooth video sampling for iterative scene extension with context-aware
consistency, and 3) Scalable Data Engine: A video reconstruction pipeline
that automates camera pose estimation and metric depth prediction for ar-
bitrary videos, enabling large-scale, diverse training data curation without
manual 3D annotations. Collectively, these designs result in a clear improve-
ment over existing methods in visual quality and geometric accuracy, with
versatile applications. See more at https://voyager-world.github.io.
1 Introduction
The creation of high-fidelity, explorable 3D scenes that users can
navigate seamlessly, powers broad applications ranging from video
gaming and film production to robotic simulation. Yet, traditional
workflows for constructing such 3D worlds remain bottlenecked by
manual effort, requiring painstaking layout design, asset curation,
and scene composition. While recent data-driven methods [Liu
et al. 2024; Meng et al. 2024; Xiang et al. 2024; Xie et al. 2024; Zhao
et al. 2025] have shown promise in generating objects or simple
scenes, their ability to scale to complex scenes is limited by the
scarcity of high-quality 3D scene data. This gap highlights the need
for frameworks that enable scalable generation of user-navigable
virtual worlds with 3D consistency.
Recently, a growing number of works [Chen et al . 2025; Gao*
et al. 2024; He et al . 2024; Ma et al . 2025; Ren et al . 2025; Wang
et al. 2024b; Yu et al. 2024b; Zhou et al. 2025] have explored the use
of novel view synthesis (NVS) and video generation as alternative
paradigms for world modeling. These methods, while demonstrating
impressive capabilities in generating visually appealing and seman-
tically rich content, still face several challenges. 1) Long-Range
Spatial Inconsistency. Due to the absence of explicit 3D structural
grounding, they often struggle to maintain spatial consistency and
coherent viewpoint transitions during the generation process, espe-
cially when generating videos with long-range camera trajectories.
2) Visual Hallucination. While several works [Chen et al. 2025;
Ren et al. 2025] have attempted to leverage 3D conditions to enhance
geometric consistency, they typically rely on partial RGB images
as guidance, i.e., novel-view images rendered from point clouds
reconstructed with input views. However, such representation may
introduce significant visual hallucinations in complex scenes, such
as the incorrect occlusions in Figure. 2, which may introduce inaccu-
rate supervision during training. 3) Post-hoc 3D Reconstruction.
While these approaches can synthesize visually satisfying content,
post-hoc 3D reconstructions are still required to obtain usable 3D
content. This process is time-consuming and inevitably introduces
geometric artifacts [Weber et al. 2024], making it inadequate for
real-world applications.
To address these challenges, we introduce Voyager, a framework
designed to synthesize long-range, world-consistent RGB-D(epth)
videos from a single image and user-specified camera trajectories. At
the core of Voyager is a novel world-consistent video diffusion
that utilizes an expandable world caching mechanism to ensure
spatial consistency and avoids visual hallucination. Starting from an
RGB-OnlyRGB-D
Input View OutputNovel View 1Novel View 2
RGBDepth
Fig. 2. Partial RGB images and partial depth maps rendered from point
clouds at different frames. In scenarios involving complex occlusion rela-
tionships, partial RGB images often exhibit significant visual artifacts. In
contrast, partial depth maps can accurately represent occlusions.
image, we construct an initial world cache by unprojecting it into 3D
space with a depth map. This 3D cache is then projected into target
camera views to obtain partial RGB-D observations, which guides
the diffusion model to maintain coherence with the accumulated
world state. Crucially, the generated frames are fed back to update
and expand the world cache, creating a closed-loop system that
supports arbitrary camera trajectories while maintaining geometric
coherence.
Unlike methods [Chen et al. 2025; Ma et al. 2025; Ren et al. 2025;
Yu et al. 2024b] relying only on RGB conditioning, Voyager explicitly
leverages depth information as a spatial prior, enabling more ac-
curate 3D consistency during video generation. By simultaneously
generating aligned RGB and depth sequences, our framework sup-
ports direct 3D scene reconstruction without requiring additional
3D reconstruction steps like structure-from-motion.
Despite promising performance, diffusion models struggle to gen-
erate long videos in a single pass. To enable long-range world
exploration, we propose world caching scheme and smooth video
sampling for auto-regressive scene extension. Our world cache ac-
cumulates and maintains point clouds from all previously gener-
ated frames, expanding as video sequences grow. To optimize com-
putational efficiency, we design a point culling method to detect
and remove redundant points with real-time rendering, minimizing
memory overhead. Leveraging cached point clouds as a proxy, we
develop a smooth sampling strategy that auto-regressively extends
video length while ensuring smooth transitions between clips.
Training such a model requires large-scale videos with accurate
camera poses and depth, but existing datasets often lack these an-
notations. To address this, we introduce a data engine for scalable
video reconstruction that automatically estimates camera poses
and metric depth for arbitrary scene videos. With metric depth es-
timation, our data engine ensures consistent depth scales across
diverse sources, enabling high-quality training data generation. Us-
ing this pipeline, we compile a dataset of over 100,000 video clips,
combining real-world captures and synthetic Unreal Engine renders.
Extensive experiments demonstrate the effectiveness of Voyager
in scene video generation and 3D world reconstruction. Benefiting
from joint depth modeling, our results in Figure 1 exhibit more
coherent geometry, which not only enable direct 3D reconstruction
but also support infinite world expansion while preserving the orig-
inal spatial layout. Additionally, we explore applications such as 3D
generation, video transfer, and depth estimation, further showcasing
the potential of Voyager in advancing spatial intelligence.
Our contributions can be summarized as:
Voyager: Long-Range and World-Consistent Video Diffusion for Explorable 3D Scene Generation • 3
• We introduce Voyager, a world-consistent video diffusion
model for scene generation. To the best of our knowledge,
Voyager is the first video model that jointly generates RGB
and depth sequences with given camera trajectories.
• We propose an efficient world caching scheme and auto-
regressive video sampling approach, extending Voyager to
world reconstruction and infinite world exploration.
• We propose a scalable video data engine for camera and
metric depth estimation, with over 100,000 training pairs
prepared for the video diffusion model.
2 Related Work
2.1 Camera-Controllable View Generation
Existing camera-controllable generation models can be categorized
into three types: novel view synthesis [Hong et al. 2023; Kerbl et al.
2023; Mildenhall et al . 2021; Wu et al. 2024] produces new view-
points through multi-view reconstruction. These methods rely on
dense viewpoints and struggle to handle single-view inputs. The
second method [Guo et al. 2023; He et al. 2024; Liu et al. 2023; Wang
et al. 2024b; Zhou et al . 2025] implicitly incorporates camera pa-
rameters into the model, training it to generate images from the
corresponding viewpoints, but often suffers from viewpoint incon-
sistency. The third method [Chen et al. 2025; Ma et al. 2025; Ren et al.
2025; Seo et al. 2024] leverages point clouds obtained by warping
the input view as conditions for novel view generation, significantly
improving spatial consistency. However, the warped images still
contain artifacts that negatively affect model training. In this work,
we introduce warping depth as an additional conditioning input
and generate both RGB and depth content.
2.2 Long-Range Video Generation
Current video models are limited in their ability to generate long
videos in a single pass. To extend video length, existing research
explores training-free methods [Lu et al. 2024; Wang et al. 2023],
hierarchical strategies [He et al . 2022; Yin et al . 2023], and auto-
regressive frameworks [Henschel et al. 2024; Yin et al. 2024]. How-
ever, the first two approaches cannot scale to infinitely long videos,
while the auto-regressive strategy relies on memory caches that
struggle to retain information from distant past frames. To address
this limitation, we propose world cache with point culling in this
work that efficiently preserves spatial information and enables the
generation of arbitrarily long videos with smooth video sampling
in an auto-regressive inference.
3 Preliminaries of Video Diffusion Models
Diffusion models learn to denoise a data distribution𝑝(𝑥) through
an iterative process, in which a forward diffusion process gradually
adds noise to the data x0∼𝑝(x0), and a reverse process learns to
recover x0 from the noisy data x𝑡 .
In the context of video generation, diffusion models are extended
to learn temporal dynamics by incorporating 3D convolutional ar-
chitectures [Tran et al. 2015; Yu et al. 2023b] and attention mecha-
nisms [Brooks et al. 2024; Zhang et al. 2023]. To reduce the compu-
tation cost, latent diffusion [Blattmann et al. 2023; Rombach et al.
2022] is widely used to compress the video to a low-dimensional
latent space.
In this work, our video model is based on Hunyuan-Video [Kong
et al. 2024]. Formally, given an input text prompt𝑦 and a ground-
truth video sequence[𝐼0,...,𝐼 𝑇−1] ∈R𝑇×3×𝐻×𝑊 , the model first
extracts the video latentz0 with shape(𝑇
𝑐𝑡+ 1)×𝐶×𝐻
𝑐𝑠×𝑊
𝑐𝑠 by a 3D-
VAE, where𝑐𝑡 and𝑐𝑠 denote the compression rate for the temporal
and spatial axis. To train a denoising model𝜃, noisy latent z𝑡 is then
fed to a full-attention DiT [Li et al. 2024; Peebles and Xie 2022] model,
which follows the strategy of "Dual-stream to Single-stream" hybrid
model [Labs 2024]. Patched video and text latents are processed
independently in dual-stream Transformer blocks𝑓𝑖
𝐷, while in the
second phase, these latents are concatenated in single-stream blocks
𝑓𝑖
𝑆 . To further support image-conditioned video generation, the
latent feature of the input image is concatenated to z𝑡 channel-wise.
The training objective is to predict the velocity u𝑡 = 𝑑z𝑡/𝑑𝑡 by
minimizing the mean squared error between the estimated velocity
ˆu𝑡 and the ground-truth u𝑡 . Finally, the latent z0 is recovered by the
first-order Euler ordinary differential equation (ODE) solver, and
the video𝑣 is reconstructed by the 3D-VAE decoder.
4 Methodology: Voyager
Given an image𝐼0∈ R3×𝐻×𝑊 , our goal is to create an explorable
world based on a user-defined camera trajectory. However, there
is a gap between video generation and 3D world modeling, which
mainly stems from three aspects: (1) the inconsistency of long-range
video extension, (2) the hallucination of visual conditions for video
generation, and (3) the incapability of reconstructing the world
from video outputs. To address these issues, we propose Voyager,
a world-consistent video generation framework that can directly
produce rgb-depth frames with corresponding camera parameters
for long-range world exploration. In this section, we first introduce
a geometry-injected frame condition to compensate for perceptual
hallucination under visual conditions. (Sec. 4.1). With this input
condition, we propose a depth-fused video diffusion model to en-
sure spatial consistency and context-based blocks to enhance its
viewpoint control (Sec. 4.2). For 3D world reconstruction and long-
range exploration, we propose world caching with point culling and
smooth video sampling in the auto-regressive inference (Sec. 4.3).
We further propose a scalable video data engine to prepare camera
and metric depth for the training of the above model (Sec. 4.4).
4.1 Geometry-Injected Frame Condition
For the control of video viewpoint, camera parameter [Bai et al .
2025; Zhou et al. 2025] is a straightforward condition, but this im-
plicit condition is nontrivial to the training of video models. Recent
works [Chen et al. 2025; Ma et al. 2025; Ren et al. 2025] attempt to
reconstruct the point cloud 𝑝∈ R𝑁×6 from videos as an explicit
control, where𝑁 is the number of points and each point is repre-
sented by 6D coordinates(𝑥,𝑦,𝑧,𝑟,𝑔,𝑏 ). The warped RGB condition
ˆ𝐼𝑣 for a novel view𝑣 can then be rendered according to the camera,
which is a partial image with blank regions.
Nonetheless, such a partial RGB image is insufficient to ensure
spatial consistency, e.g., complex occlusion relationships in a scene
may lead to visual hallucinations. To enforce spatially consistent
4 • Tianyu Huang, Wangguandong Zheng, Tengfei Wang, Yuhao Liu et al.
“A mountain lake reflecting the peaks and a rustic cabin on stilts.”
UserInputCamera
Image
Text
Encoder
Decoder
×𝑁!
×𝑁"
DiT
🔥 Double-Stream𝑓!"
Single-Stream 𝑓#"
ControlBlock 𝑓"!
ControlBlock 𝑓"#
depth estimation
Geometry-Injected
 WorldCache
Fig. 3. Overview of Voyager: Given the input image and camera trajectories, we first render partial RGB images and depth maps for each viewpoint as the
condition for video generation. Our world-consistent video diffusion model is trained to generate RGB-D frames simultaneously, thus supporting the direct
reconstruction of the 3D world. The projected points are store in our world cache efficiently, which can be rendered as condition for the next round generation.
control during training, we introduce an additional geometric condi-
tion partial depth map, which is aligned with the partial RGB image.
Specifically, we first estimate the depth map𝐷𝑘 and corresponding
camera parameters𝑐𝑘 for each frame𝐼𝑘 of the video. Since only the
first frame is visible in video inference, we create a point cloud𝑝0
by projecting𝐷0 with𝑐0. For the 𝑘-th frame, its partial image ˆ𝐼𝑘
and partial depth ˆ𝐷𝑘 are acquired by masking the invisible region
with the rendering mask𝑀𝑘 = render(𝑝0,𝑐𝑘).
4.2 World-Consistent Video Diffusion
Conditioned with partial RGB and depth maps, our intention is
to generate plausible content for the invisible regions, ensuring
consistency with the spatial information provided by the partial
conditions.
For this purpose, the common practice [Labs 2024; Ren et al .
2025] is to concatenate the condition latents zrgb and zdepth with
original noisy latents z𝑡 along the channel axis and project the
concatenated latents back to the Transformer dimension via the
patch-embedding layer 𝑓emb: z′
𝑡,0 = 𝑓emb(concat(z𝑡, zrgb, zdepth)).
Then, the projected latents z′
𝑡,0 are fed to double-stream and single-
stream blocks sequentially, which is formulated as,
z′
𝑡,𝑖, z′
𝑦,𝑖 = 𝑓𝑖
𝐷(z′
𝑡,𝑖−1, z′
𝑦,𝑖−1,𝑡),𝑖 = 1,...,𝑁 𝐷, (1)
z′′
𝑡,𝑖 = 𝑓𝑖
𝑆(z′′
𝑡,𝑖−1,𝑡),𝑖 = 1,...,𝑁 𝑆, (2)
where z′𝑦 is the text latents.𝑁𝐷 and𝑁𝑆 denote the block number of
each stream. z′′
𝑡,0 is initialized as the concatenation of z′
𝑡,𝑁 and z′
𝑦,𝑁 .
Although the video model can best preserve the pre-trained pa-
rameters in this way, the spatial conditions is only used in channel-
wise. The missing parts in our partial maps can range from small
cracks to large blank areas, depending on the extent of the viewpoint
change. This trivial solution struggles to handle variable situations.
Depth-Fused Video Generation. Instead of relying solely on par-
tial depth as the input condition for completing the missing regions
in the RGB frames, we propose to simultaneously generate both com-
plete RGB and depth frames. As a result, the video model can take
advantage of DiT’s full-attention structure, allowing for the interac-
tion of visual and geometric information at the pixel level. To this
end, we concatenate the rgb and depth images along theheight axis
asI𝑘 =[𝐼𝑘, Φ,𝐷𝑘]ℎ, as well as condition maps ˆI𝑘 =[ ˆ𝐼𝑘, Φ, ˆ𝐷𝑘]ℎ
and masks 𝑀𝑘 = [𝑀𝑘, Φ,𝑀𝑘]ℎ. Here, we add a placeholder row
Φ between the rgb and depth images to help the model separate
these two types of content. The new video latents are presented
as z′
𝑡,0 = 𝑓emb(concat(z𝑡, ˆz0,𝑚)), where ˆz0 is the latent of[ ˆI𝑘]𝑇−1
𝑘=0
and𝑚 is the down-sampled map of[𝑀𝑘]𝑇−1
𝑘=0 via max-pooling. Ac-
cordingly, z′
𝑡,0 is fed to the diffusion model similar to Eq. 1-2. The
diffusion model is thus trained to generate rgb-depth video frames.
Context-Based Control Enhancement. The above concatenation
mechanism incorporates conditional information only at the input
of the DiT model, leading to weak enforcement of the geometric
conditions and resulting in misalignment between generated frames
and input conditions.
To enhance the geometric-following capabilities, following [Bian
et al. 2025], we further inject the diffusion model with lightweight
modules. Concretely, we replicate the first block from the double-
stream and single-stream modules as the Control blocks ˆ𝑓𝐷 and ˆ𝑓𝑆.
Given the input video latent z′
𝑡,0, we have the following operations
for each Transformer block𝑖:
z𝐷 = ˆ𝑓𝐷(z′
𝑡,0), z𝑆 = ˆ𝑓𝑆(z𝐷), (3)
z′
𝑡,𝑖 = z′
𝑡,𝑖+𝑙𝐷(z𝐷), z′′
𝑡,𝑖 = z′′
𝑡,𝑖+𝑙𝑆(z𝑆), (4)
where𝑙𝐷 and𝑙𝑆 are zero-initialized linear layers. Early-stage latent
features preserve more contextual information, so that the integra-
tion into each block can strengthen pixel-level controllability.
4.3 Long-Range World Exploration
For long-range or even infinite video generation, auto-regressive is a
natural choice. This paradigm recursively generates future frames or
clips based on previously generated content, maintaining temporal
continuity over time. However, due to the limited memory capac-
ity of video diffusion models, auto-regressive methods are often
restricted to conditioning on only a few preceding frames or clips.
Voyager: Long-Range and World-Consistent Video Diffusion for Explorable 3D Scene Generation • 5
Table 1. Quantitative comparison of novel view synthesis on RealEstate10K.
Method PSNR ↑ SSIM↑ LPIPS↓
SEVA 16.648 0.613 0.349
ViewCrafter 16.512 0.636 0.332
See3D 18.189 0.694 0.290
FlexWorld 18.278 0.693 0.281
Voyager 18.751 0.715 0.277
This limited context leads to inevitable information loss, making
it fundamentally infeasible to retain and propagate the full scene
history. In contrast to previous auto-regressive methods, Voyager
exploits point-cloud conditions for generation, which is a scalable
representation to store the whole history information. To enable
infinite generation, we propose world caching with point culling to
efficiently store spatial information and adopt smooth video sam-
pling to ensure the consistency of consecutive clips.
World Caching with Point Culling. With input camera parame-
ters and corresponding RGB-D video frames, point clouds can be
projected to 3D space as ˆ𝑝∈ R(𝑇×𝐻×𝑊)× 3, where𝑇 is the number
of total frames. As the video continues to extend, the number of
points can easily grow to millions, posing significant challenges
in terms of memory and computational efficiency. To address that,
we propose to maintain a world cache, which eliminates redundant
points while preserving essential geometric information. Specifi-
cally, we incrementally add new points to the cache on a per-frame
basis: given the accumulated point cloud ˆ𝑝 from previous frames, we
render a visibility mask𝑀 = render( ˆ𝑝,𝑐𝑖) from the current camera
view𝑐𝑖. Points in the invisible regions are added to ˆ𝑝 first. For the
visible regions, if the angle between the surface normal of existing
points and the current view direction exceeds 90 degrees, the new
point is also updated into the cache, because these existing points
cannot be seen at the current viewpoint. This strategy reduces the
number of stored points by approximately 40% and avoids noise
accumulation caused by multi-frame aggregation.
Smooth Video Sampling. Conditioned on the above world cache,
our video model can access the complete spatial information from
previous frames. However, although each independently generated
video clip is spatially consistent, there can still be color discrepan-
cies, making them unsuitable for direct concatenation. We adopt two
strategies to ensure smoother transitions between adjacent clips. (1)
We first divide the input video into overlapping segments, where
the length of the overlapping region is half of one segment. For each
segment, the overlapping region is initialized with the generated
results from the previous segment, serving as the noise initializa-
tion for the current segment’s overlap region. (2) After completing
inference for the consecutive two segments, we apply averaging
across the overlapping regions and introduce a light-level noise
injection to the merged segments. A final round of denoising is then
performed to refine transitions. In this way, we ensure the efficient
generation of multiple clips while maintaining visual consistency
across consecutive video frames.
4.4 Scalable Video Data Engine
Training such a video model demands large-scale video frames with
corresponding camera parameters and depth maps. We carefully
Table 2. Quantitative comparison of Gaussian Splattig reconstruction on
RealEstate10K. Baselines require additional reconstruction step [Wang et al.
2025], while Voyager performs better with our generated depth.
Method Post Rec. PSNR ↑ SSIM↑ LPIPS↓
SEVA VGGT 15.581 0.602 0.452
ViewCrafter VGGT 16.161 0.628 0.440
See3D VGGT 16.764 0.633 0.440
FlexWorld VGGT 17.623 0.659 0.425
Voyager VGGT 17.742 0.712 0.404
Voyager - 18.035 0.714 0.381
curate over 100,000 video clips from both real-captured videos and
3D renderings, and propose a scalable video data engine to automat-
ically annotate required 3D information for arbitrary scene videos.
Data Curation. We selected two open-source real-world datasets,
i.e., RealEstate [Zhou et al. 2018] and DL3DV [Ling et al. 2024] for
the training. RealEstate contains 74,766 video clips related to real
estate scenes, primarily featuring indoor home scenes, along with
some outdoor environments. DL3DV provides 10K real-scene videos,
but most of them suffer from rapid or shaky camera movements. We
curate 3,000 high-quality videos from this dataset and segment them
into approximately 18,000 video clips. Additionally, to increase the
diversity of generation content, we collected 1,500 Unreal Engine
scene models and rendered over 10,000 video samples to augment
the dataset. In the end, we collected over 100,000 video clips from
these datasets.
Data Annotation. Accurate camera parameters and depth are cru-
cial for model training, but RealEstate and DL3DV do not provide
such ground-truth data. Existing methods [Chen et al . 2025; Ren
et al. 2025; Schwarz et al. 2025] adopt dense stereo models [Teed
and Deng 2021] to prepare training pairs, struggling to produce
geometrically consistent depth. We propose a more robust data pro-
cessing engine. Specifically, we first use VGGT [Wang et al. 2025]
to estimate camera parameters and depth for all video frames. The
depth estimated by VGGT is not accurate enough, but it is aligned
with camera poses. To further improve the depth estimation, we
then employ MoGE [Wang et al. 2024a] as a robust depth estimator
and align the two depth maps with least squares optimization.
Finally, since our UE data provides metric depth values, we need
to align all the estimated depth to a standard scale. We estimate the
metric depth range of the scene using Metric3D [Hu et al. 2024] and
map the previous depths into this range. This way, we can automat-
ically annotate camera and depth for videos from any source.
5 Experiments
5.1 Video Generation
We evaluate the video generation quality of Voyager by comparing
four open-source camera-controllable video generation methods
on image-to-video generation, including SEVA [Zhou et al. 2025],
ViewCrafter [Yu et al . 2024b], See3D [Ma et al . 2025], and Flex-
World [Chen et al. 2025]. Among these methods, ViewCrafter, See3D,
and FlexWorld control the viewpoints with point cloud conditions,
which are similar to our method. SEVA directly takes camera pa-
rameters as input conditions.
Dataset and Metrics. We randomly select 150 video clips from the
test set of RealEstate [Zhou et al. 2018] as our test dataset. Since the
6 • Tianyu Huang, Wangguandong Zheng, Tengfei Wang, Yuhao Liu et al.
InputOursFlexWorldSEV ASee3DViewCrafterGT
Fig. 4. Qualitative results on video generation. Compared to the baselines, our model can generate a more reasonable unseen region and meanwhile preserve
the content in the input view.
video clips do not provide ground-truth cameras, we estimate the
camera parameters and depth maps with the same pipeline in our
data engine. To evaluate the visual quality of generated videos, we
adopt PSNR, SSIM, and LPIPS to measure the similarity between
the generated frames and the ground truth.
Results. We report the quantitative results on Table 1. Our method
outperforms all the baselines, demonstrating the high generation
quality of our video model. The qualitative comparison in Figure 4
also showcases our capability of generating photorealistic videos.
Especially in the last case of Figure 4, only our method can preserve
the details of products in the input image. However, other methods
are prone to generating artifacts, e.g., in the first example of Fig-
ure 4, these methods fail to provide reasonable predictions when
the camera movement is too large.
5.2 Scene Generation
To evaluate the quality of scene generation, we further compare
the quality of scene reconstruction with generated videos based on
Sec. 5.1. Since the compared baselines only produce RGB frames, we
first exploit VGGT [Wang et al. 2025] to estimate camera parameters
and initialize the point clouds for the generated videos of these
methods. Thanks to the capability of generating RGB-D content,
our results can be directly used in 3DGS reconstruction.
In Table 2, our reconstruction results with VGGT post-hoc outper-
form the compared baselines, indicating that our generated videos
are more consistent in aspect of geometry. The results are even
better when initializing point clouds with our own depth output,
which demonstrates the effectiveness of our depth generation for
scene reconstruction. The qualitative results in Figure 3 illustrate
the same conclusion. Particularly in the last case, our method retains
most details of the chandelier, while baseline methods even fail to
reconstruct a basic shape.
5.3 World Generation
Besides the in-domain comparison on RealEstate, we test Voyager
on WorldScore [Duan et al. 2025] static benchmark on world gener-
ation. WorldScore consists of 2,000 static test examples that span
diverse worlds, e.g., indoor and outdoor, photorealistic and styl-
ized. In each example, an input image and a camera trajectory are
provided. The metrics evaluate the controllability and quality of
generation, and an average score is presented to show the overall
performance. We compare six top methods in the existing bench-
mark, including two 3D methods WonderJourney [Yu et al. 2023a]
and WonderWorld [Yu et al. 2024a], and four video methods EasyAn-
imate [Xu et al. 2024], Allegro [Zhou et al. 2024], Gen-3 [Runway
2024], and CogVideoX [Yang et al. 2024].
The scores are reported in Table 3. Voyager achieves the highest
score on this benchmark. The score shows that our method has a
competitive performance on camera control and spatial consistency,
compared with 3D-based methods. Our subjective quality is the
highest among all methods, further demonstrating the visual qual-
ity of our generated videos. Notably, since our video condition is
constructed with metric depth, the camera movement in our results
are larger than other methods, which is much harder to generate.
5.4 Ablation Studies
To verify the effectiveness of our proposed designs, we conduct
ablation studies on our world-consistent video diffusion and long-
range world exploration.
World-Consistent Video DiffusionWe evaluate our video models
trained in the three stages separately on Worldscore benchmark,
i.e., (a) model trained only on RGB conditions, (b) model trained on
RGB-D conditions, and (c) model attached with additional control
blocks. As shown in Table 4, fusing depth conditions in training can
significantly enhance the capability of camera control. The control
blocks can further improve the spatial consistency of generated
results. We also provide qualitative results in Figure 7. The RGB-only
model may generate inconsistent content when the camera moves
to an unseen region. The results of RGB-D model is more consistent
with the input image, but it could still produce some minor artifacts.
Our final model generates the most reasonable results.
Long-range video generation. We evaluate the quality of point
culling and smooth sampling in Figure 8. For point culling, storing all
points introduces noise, while storing points in the invisible region is
insufficient. Results with additional normal check have comparable
Voyager: Long-Range and World-Consistent Video Diffusion for Explorable 3D Scene Generation • 7
InputOursFlexWorldSEV ASee3DViewCrafterGT
Fig. 5. Qualitative results on Gaussian Splatting reconstruction. Our results present much more details than the compared baselines.
Table 3. Quantitative comparison on WorldScore Benchmark. Bold and underline indicates the 1st, Bold indicates the 2nd, underline indicates the 3rd.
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
WonderJourney 63.75 84.6 37.1 35.54 80.6 79.03 62.82 66.56
WonderWorld 72.69 92.98 51.76 71.25 86.87 85.56 70.57 49.81
EasyAnimate 52.85 26.72 54.5 50.76 67.29 47.35 73.05 50.31
Allegro 55.31 24.84 57.47 51.48 70.5 69.89 65.6 47.41
Gen-3 60.71 29.47 62.92 50.49 68.31 87.09 62.82 63.85
CogVideoX-I2V 62.15 38.27 40.07 36.73 86.21 88.12 83.22 62.44
Voyager 77.62 85.95 66.92 68.92 81.56 85.99 84.89 71.09
Table 4. Ablation study on Worldscore.
Metric Camera
Control
Content
Alignment
3D
Consistency
Ours (RGB-only) 74.98 48.92 68.86
Ours (RGB-D) 85.04 65.72 78.58
Ours (full) 85.95 68.92 81.56
visual performance with storing all points, but save almost 40%
storage. For smooth sampling, the video clip without sampling may
exhibit inconsistencies compared to the first clip. Smooth sampling
ensures a seamless transition between two consecutive segments.
6 Application
Benefiting from our depth-fused video generation, Voyager supports
various 3D-related applications.
Long Video Generation. As explained in Sec. 4.3, our method
allows long-range video generation with efficient world caching
and smooth video sampling. In Figure 6(a), we provide an example
consisting of three video clips, with totally different camera trajec-
tories among clips. The results present camera controllability and
spatial consistency of the generated video, demonstrating that our
method is capable of long-range world exploration.
Image-to-3D Generation. Native 3D generative models can hardly
handle the generation of multiple objects. In Figure 6(b), we use three
state-of-the-art 3D generation methods Trellis [Xiang et al. 2024],
Rodin v1.5 [RodinAI 2025], and Hunyuan-3D v2.5 [Hunyuan3D
2025] to generate a simple combination where a car leans against a
tent. Rodin failed to generate the tent, while Trellis produced a tent
with missing parts. Hunyuan successfully generated two complete
objects, but the spatial relationship was inaccurate, with the tent
being too far from the car. Our method not only generates the correct
content, but also produces more realistic visual effects. The tent is
even visible through the car window in the side view.
Depth-Consistent Video Transfer. Generating a spatially consis-
tent video with a different style typically requires training a stylized
video model. However, to achieve the desired effect with our model,
we only need to replace the reference image while retaining the
original depth condition. As shown in Figure 6(c), we can change
the original video to American-style or to the night.
Video Depth Estimation. Our video model is naturally capable
of estimating video depth. In Figure 6(d), our predicted depth can
preserve the details on the architectures.
7 Conclusion
In this paper, we present Voyager, a world-consistent video gener-
ation framework for long-range world exploration. The proposed
RGB-D video diffusion model can produce spatially consistent video
sequences that align with the input camera trajectories, allowing
direct 3D scene reconstruction. This supports auto-regressive and
consistent world expansion. Experiments demonstrate high visual
fidelity and strong spatial coherence in both generated videos and
point clouds.
8 • Tianyu Huang, Wangguandong Zheng, Tengfei Wang, Yuhao Liu et al.
15
 30
 45
 60
15
 30
 45
 60
Changetonighttime
Changetoan American-style village
Input Output
RGBInput
DepthOutput
15
 30
 45
 60
15
 30
 45
 60
5
5
TrellisRodin v1.5Hunyuan-3D v2.5Ours
“A Tesla Model 3 next to a yellow tent”(b)
(c)
(d)
(a)
Input
Clip-1 Clip-2 Clip-3
Fig. 6. Applications: (a) Long-range video generation. (b) Image-to-3D generation. (c) World-consistent video style transfer. (d) Monocular video depth
estimation.
GTInputRGB-onlyRGB-DOurs(a)(b)(c)(d)
Fig. 7. Qualitative results on ablation study. We compare the video models
in our three training stages. Our final model achieves the highest quality.
(a) all points(b) invisible points(c) + normal check
(a)video clip 1(b)w/osampling(c)w/ sampling
Point CullingSmooth Sampling
num.: 194,253num.: 132,715num.: 302,992
Fig. 8. Qualitative results on ablation study. We compare the video models
in our three training stages. Our final model achieves the highest quality.
References
Jianhong Bai, Menghan Xia, Xiao Fu, Xintao Wang, Lianrui Mu, Jinwen Cao, Zuozhu
Liu, Haoji Hu, Xiang Bai, Pengfei Wan, and Di Zhang. 2025. ReCamMaster: Camera-
Controlled Generative Rendering from A Single Video. arXiv:2503.11647 [cs.CV]
https://arxiv.org/abs/2503.11647
Yuxuan Bian, Zhaoyang Zhang, Xuan Ju, Mingdeng Cao, Liangbin Xie, Ying Shan,
and Qiang Xu. 2025. VideoPainter: Any-length Video Inpainting and Editing with
Plug-and-Play Context Control. arXiv preprint arXiv:2503.05639 (2025).
Voyager: Long-Range and World-Consistent Video Diffusion for Explorable 3D Scene Generation • 9
Andreas Blattmann, Robin Rombach, Huan Ling, Tim Dockhorn, Seung Wook Kim,
Sanja Fidler, and Karsten Kreis. 2023. Align your latents: High-resolution video
synthesis with latent diffusion models. In Proceedings of the IEEE/CVF conference on
computer vision and pattern recognition . 22563–22575.
Tim Brooks, Bill Peebles, Connor Holmes, Will DePue, Yufei Guo, Li Jing, David Schnurr,
Joe Taylor, Troy Luhman, Eric Luhman, et al. 2024. Video generation models as
world simulators. OpenAI Blog 1 (2024), 8.
Luxi Chen, Zihan Zhou, Min Zhao, Yikai Wang, Ge Zhang, Wenhao Huang, Hao Sun,
Ji-Rong Wen, and Chongxuan Li. 2025. FlexWorld: Progressively Expanding 3D
Scenes for Flexiable-View Synthesis. arXiv:2503.13265 [cs.CV] https://arxiv.org/
abs/2503.13265
Haoyi Duan, Hong-Xing Yu, Sirui Chen, Li Fei-Fei, and Jiajun Wu. 2025. WorldScore: A
Unified Evaluation Benchmark for World Generation.arXiv preprint arXiv:2504.00983
(2025).
Ruiqi Gao*, Aleksander Holynski*, Philipp Henzler, Arthur Brussee, Ricardo Martin-
Brualla, Pratul P. Srinivasan, Jonathan T. Barron, and Ben Poole*. 2024. CAT3D:
Create Anything in 3D with Multi-View Diffusion Models. Advances in Neural
Information Processing Systems (2024).
Yuwei Guo, Ceyuan Yang, Anyi Rao, Zhengyang Liang, Yaohui Wang, Yu Qiao, Maneesh
Agrawala, Dahua Lin, and Bo Dai. 2023. Animatediff: Animate your personalized text-
to-image diffusion models without specific tuning. arXiv preprint arXiv:2307.04725
(2023).
Hao He, Yinghao Xu, Yuwei Guo, Gordon Wetzstein, Bo Dai, Hongsheng Li, and Ceyuan
Yang. 2024. CameraCtrl: Enabling Camera Control for Text-to-Video Generation.
arXiv preprint arXiv:2404.02101 (2024).
Yingqing He, Tianyu Yang, Yong Zhang, Ying Shan, and Qifeng Chen. 2022. Latent
video diffusion models for high-fidelity long video generation. arXiv preprint
arXiv:2211.13221 (2022).
Roberto Henschel, Levon Khachatryan, Hayk Poghosyan, Daniil Hayrapetyan, Vahram
Tadevosyan, Zhangyang Wang, Shant Navasardyan, and Humphrey Shi. 2024.
Streamingt2v: Consistent, dynamic, and extendable long video generation from text.
arXiv preprint arXiv:2403.14773 (2024).
Yicong Hong, Kai Zhang, Jiuxiang Gu, Sai Bi, Yang Zhou, Difan Liu, Feng Liu, Kalyan
Sunkavalli, Trung Bui, and Hao Tan. 2023. Lrm: Large reconstruction model for
single image to 3d. arXiv preprint arXiv:2311.04400 (2023).
Mu Hu, Wei Yin, Chi Zhang, Zhipeng Cai, Xiaoxiao Long, Hao Chen, Kaixuan Wang,
Gang Yu, Chunhua Shen, and Shaojie Shen. 2024. Metric3d v2: A versatile monoc-
ular geometric foundation model for zero-shot metric depth and surface normal
estimation. IEEE Transactions on Pattern Analysis and Machine Intelligence (2024).
Hunyuan3D. 2025. Hunyuan-3D. (2025). https://3d-models.hunyuan.tencent.com
Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler, and George Drettakis. 2023.
3d gaussian splatting for real-time radiance field rendering. ACM Trans. Graph. 42,
4 (2023), 139–1.
Weijie Kong, Qi Tian, Zijian Zhang, Rox Min, Zuozhuo Dai, Jin Zhou, Jiangfeng Xiong,
Xin Li, Bo Wu, Jianwei Zhang, et al. 2024. Hunyuanvideo: A systematic framework
for large video generative models. arXiv preprint arXiv:2412.03603 (2024).
Black Forest Labs. 2024. FLUX. https://github.com/black-forest-labs/flux.
Zhimin Li, Jianwei Zhang, Qin Lin, Jiangfeng Xiong, Yanxin Long, Xinchi Deng, Ying-
fang Zhang, Xingchao Liu, Minbin Huang, Zedong Xiao, et al. 2024. Hunyuan-dit:
A powerful multi-resolution diffusion transformer with fine-grained chinese under-
standing. arXiv preprint arXiv:2405.08748 (2024).
Lu Ling, Yichen Sheng, Zhi Tu, Wentian Zhao, Cheng Xin, Kun Wan, Lantao Yu, Qianyu
Guo, Zixun Yu, Yawen Lu, et al. 2024. Dl3dv-10k: A large-scale scene dataset for deep
learning-based 3d vision. In Proceedings of the IEEE/CVF Conference on Computer
Vision and Pattern Recognition . 22160–22169.
Ruoshi Liu, Rundi Wu, Basile Van Hoorick, Pavel Tokmakov, Sergey Zakharov,
and Carl Vondrick. 2023. Zero-1-to-3: Zero-shot One Image to 3D Object.
arXiv:2303.11328 [cs.CV]
Yang Liu, Chuanchen Luo, Lue Fan, Naiyan Wang, Junran Peng, and Zhaoxiang Zhang.
2024. Citygaussian: Real-time high-quality large-scale scene rendering with gaus-
sians. In European Conference on Computer Vision . Springer, 265–282.
Yu Lu, Yuanzhi Liang, Linchao Zhu, and Yi Yang. 2024. Freelong: Training-free
long video generation with spectralblend temporal attention. arXiv preprint
arXiv:2407.19918 (2024).
Baorui Ma, Huachen Gao, Haoge Deng, Zhengxiong Luo, Tiejun Huang, Lulu Tang,
and Xinlong Wang. 2025. You See it, You Got it: Learning 3D Creation on Pose-Free
Videos at Scale. In IEEE/CVF conference on computer vision and pattern recognition .
Quan Meng, Lei Li, Matthias Nießner, and Angela Dai. 2024. Lt3sd: Latent trees for 3d
scene diffusion. arXiv preprint arXiv:2409.08215 (2024).
Ben Mildenhall, Pratul P Srinivasan, Matthew Tancik, Jonathan T Barron, Ravi Ra-
mamoorthi, and Ren Ng. 2021. Nerf: Representing scenes as neural radiance fields
for view synthesis. Commun. ACM 65, 1 (2021), 99–106.
William Peebles and Saining Xie. 2022. Scalable Diffusion Models with Transformers.
arXiv preprint arXiv:2212.09748 (2022).
Xuanchi Ren, Tianchang Shen, Jiahui Huang, Huan Ling, Yifan Lu, Merlin Nimier-
David, Thomas Müller, Alexander Keller, Sanja Fidler, and Jun Gao. 2025. GEN3C:
3D-Informed World-Consistent Video Generation with Precise Camera Control. In
Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition .
RodinAI. 2025. Rodin. (2025). https://hyper3d.ai
Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, and Björn Ommer.
2022. High-resolution image synthesis with latent diffusion models. In Proceedings
of the IEEE/CVF conference on computer vision and pattern recognition . 10684–10695.
Runway. 2024. Introducing gen-3 alpha: A new frontier for video gneration. (2024).
https://runwayml.com/research/introducing-gen-3-alpha
Katja Schwarz, Denys Rozumnyi, Samuel Rota Bulò, Lorenzo Porzi, and Peter
Kontschieder. 2025. A Recipe for Generating 3D Worlds From a Single Image.
arXiv preprint arXiv:2503.16611 (2025).
Junyoung Seo, Kazumi Fukuda, Takashi Shibuya, Takuya Narihira, Naoki Murata,
Shoukang Hu, Chieh-Hsin Lai, Seungryong Kim, and Yuki Mitsufuji. 2024. GenWarp:
Single Image to Novel Views with Semantic-Preserving Generative Warping. arXiv
preprint arXiv:2405.17251 (2024).
Zachary Teed and Jia Deng. 2021. Droid-slam: Deep visual slam for monocular, stereo,
and rgb-d cameras. Advances in neural information processing systems 34 (2021),
16558–16569.
Du Tran, Lubomir Bourdev, Rob Fergus, Lorenzo Torresani, and Manohar Paluri. 2015.
Learning spatiotemporal features with 3d convolutional networks. In Proceedings of
the IEEE international conference on computer vision . 4489–4497.
Fu-Yun Wang, Wenshuo Chen, Guanglu Song, Han-Jia Ye, Yu Liu, and Hongsheng Li.
2023. Gen-l-video: Multi-text to long video generation via temporal co-denoising.
arXiv preprint arXiv:2305.18264 (2023).
Jianyuan Wang, Minghao Chen, Nikita Karaev, Andrea Vedaldi, Christian Rupprecht,
and David Novotny. 2025. Vggt: Visual geometry grounded transformer. arXiv
preprint arXiv:2503.11651 (2025).
Ruicheng Wang, Sicheng Xu, Cassie Dai, Jianfeng Xiang, Yu Deng, Xin Tong, and
Jiaolong Yang. 2024a. Moge: Unlocking accurate monocular geometry estima-
tion for open-domain images with optimal training supervision. arXiv preprint
arXiv:2410.19115 (2024).
Zhouxia Wang, Ziyang Yuan, Xintao Wang, Yaowei Li, Tianshui Chen, Menghan Xia,
Ping Luo, and Ying Shan. 2024b. Motionctrl: A unified and flexible motion controller
for video generation. In ACM SIGGRAPH 2024 Conference Papers . 1–11.
Ethan Weber, Riley Peterlinz, Rohan Mathur, Frederik Warburg, Alexei A Efros, and
Angjoo Kanazawa. 2024. Toon3D: Seeing Cartoons from a New Perspective. arXiv
preprint arXiv:2405.10320 (2024).
Rundi Wu, Ben Mildenhall, Philipp Henzler, Keunhong Park, Ruiqi Gao, Daniel Wat-
son, Pratul P Srinivasan, Dor Verbin, Jonathan T Barron, Ben Poole, et al . 2024.
Reconfusion: 3d reconstruction with diffusion priors. In Proceedings of the IEEE/CVF
conference on computer vision and pattern recognition . 21551–21561.
Jianfeng Xiang, Zelong Lv, Sicheng Xu, Yu Deng, Ruicheng Wang, Bowen Zhang, Dong
Chen, Xin Tong, and Jiaolong Yang. 2024. Structured 3d latents for scalable and
versatile 3d generation. arXiv preprint arXiv:2412.01506 (2024).
Haozhe Xie, Zhaoxi Chen, Fangzhou Hong, and Ziwei Liu. 2024. Citydreamer: Compo-
sitional generative model of unbounded 3d cities. In Proceedings of the IEEE/CVF
conference on computer vision and pattern recognition . 9666–9675.
Jiaqi Xu, Xinyi Zou, Kunzhe Huang, Yunkuo Chen, Bo Liu, MengLi Cheng, Xing Shi,
and Jun Huang. 2024. Easyanimate: A high-performance long video generation
method based on transformer architecture. arXiv preprint arXiv:2405.18991 (2024).
Zhuoyi Yang, Jiayan Teng, Wendi Zheng, Ming Ding, Shiyu Huang, Jiazheng Xu, Yuan-
ming Yang, Wenyi Hong, Xiaohan Zhang, Guanyu Feng, et al. 2024. CogVideoX:
Text-to-Video Diffusion Models with An Expert Transformer. arXiv preprint
arXiv:2408.06072 (2024).
Shengming Yin, Chenfei Wu, Huan Yang, Jianfeng Wang, Xiaodong Wang, Minheng Ni,
Zhengyuan Yang, Linjie Li, Shuguang Liu, Fan Yang, et al. 2023. Nuwa-xl: Diffusion
over diffusion for extremely long video generation. arXiv preprint arXiv:2303.12346
(2023).
Tianwei Yin, Qiang Zhang, Richard Zhang, William T Freeman, Fredo Durand, Eli
Shechtman, and Xun Huang. 2024. From slow bidirectional to fast causal video
generators. arXiv preprint arXiv:2412.07772 (2024).
Hong-Xing Yu, Haoyi Duan, Charles Herrmann, William T. Freeman, and Jiajun
Wu. 2024a. WonderWorld: Interactive 3D Scene Generation from a Single Image.
arXiv:2406.09394 (2024).
Hong-Xing Yu, Haoyi Duan, Junhwa Hur, Kyle Sargent, Michael Rubinstein, William T
Freeman, Forrester Cole, Deqing Sun, Noah Snavely, Jiajun Wu, and Charles Her-
rmann. 2023a. WonderJourney: Going from Anywhere to Everywhere.arXiv preprint
arXiv:2312.03884 (2023).
Lijun Yu, José Lezama, Nitesh B Gundavarapu, Luca Versari, Kihyuk Sohn, David
Minnen, Yong Cheng, Vighnesh Birodkar, Agrim Gupta, Xiuye Gu, et al . 2023b.
Language Model Beats Diffusion–Tokenizer is Key to Visual Generation. arXiv
preprint arXiv:2310.05737 (2023).
Wangbo Yu, Jinbo Xing, Li Yuan, Wenbo Hu, Xiaoyu Li, Zhipeng Huang, Xiangjun
Gao, Tien-Tsin Wong, Ying Shan, and Yonghong Tian. 2024b. ViewCrafter: Taming
Video Diffusion Models for High-fidelity Novel View Synthesis. arXiv preprint
arXiv:2409.02048 (2024).
10 • Tianyu Huang, Wangguandong Zheng, Tengfei Wang, Yuhao Liu et al.
Zhimeng Zhang, Zhipeng Hu, Wenjin Deng, Changjie Fan, Tangjie Lv, and Yu Ding.
2023. Dinet: Deformation inpainting network for realistic face visually dubbing on
high resolution video. In Proceedings of the AAAI conference on artificial intelligence ,
Vol. 37. 3543–3551.
Zibo Zhao, Zeqiang Lai, Qingxiang Lin, Yunfei Zhao, Haolin Liu, Shuhui Yang, Yifei
Feng, Mingxin Yang, Sheng Zhang, Xianghui Yang, et al . 2025. Hunyuan3d 2.0:
Scaling diffusion models for high resolution textured 3d assets generation. arXiv
preprint arXiv:2501.12202 (2025).
Jensen (Jinghao) Zhou, Hang Gao, Vikram Voleti, Aaryaman Vasishta, Chun-Han Yao,
Mark Boss, Philip Torr, Christian Rupprecht, and Varun Jampani. 2025. Stable
Virtual Camera: Generative View Synthesis with Diffusion Models. arXiv preprint
arXiv:2503.14489 (2025).
Tinghui Zhou, Richard Tucker, John Flynn, Graham Fyffe, and Noah Snavely. 2018.
Stereo magnification: Learning view synthesis using multiplane images. arXiv
preprint arXiv:1805.09817 (2018).
Yuan Zhou, Qiuyue Wang, Yuxuan Cai, and Huan Yang. 2024. Allegro: Open the Black
Box of Commercial-Level Video Generation Model. arXiv preprint arXiv:2410.15458
(2024).
Voyager: Long-Range and World-Consistent Video Diffusion for Explorable 3D Scene Generation • 11
In this supplement, we will introduce more details of training
implementation (Sec. A), our video diffusion model (Sec. B), and
our video data engine (Sec. C). Finally, we provide more generation
results in Sec. D.
A Implementation Details
Our training basically follows the image-to-video model of HunYuan-
Video [Kong et al. 2024]. We divide the training into three stages:
the first stage only trains the RGB video model; in the second stage,
depth is introduced into the training; and in the third stage, the
DiT parameters are frozen and ControlNet blocks are incorporated
for training. We use all three datasets in the first training stage.
However, DL3DV is removed in the second stage due to its fast
camera motion, which makes it unsuitable for depth training. In the
third stage, we train solely on the UE dataset with its ground-truth
depth. During training, we randomly select a width-height ratio
from[1, 1.25, 1.5, 1.75] to support the generation of videos with mul-
tiple aspect ratios. The number of generation frames for a single
pass is 49.
“A mountain lake reflecting the peaks and a rustic cabin on stilts.”
Noisy latentImagelatentCondlatentMask
×𝑁!
×𝑁"
ControlBlock 𝑓"!
ControlBlock 𝑓""
Double-Stream𝑓!#
Single-Stream 𝑓"#
Stage-1Stage-2Stage-3
Fig. 9. Details of world-consistent diffusion model.
B World-Consistent Video Diffusion
We provide the details of our video diffusion model in Figure 9. The
input of the diffusion model includes noisy latents z𝑡 , input image
latents z𝑟
0, condition latents ˆz0, and down-sampled mask𝑚. To align
the temporal dimension, we pad z𝑟
0 with zero latents. In the first
stage of training, only the RGB-related latents are concatenated
in the channel dimension and are then fed to the diffusion model.
In the second stage, we inject depth-related latents into the input.
We fine-tune the parameters of the original diffusion structure in
the first two stages, two additional Transformer blocks are trained
in the final stage. The aggregated features in these two blocks are
added back on a pixel-wise basis.
C Scalable Video Data Engine
Accurate camera parameters and depth are crucial for model training.
As shown in Fig. 10, we propose a more robust data processing
pipeline. Compared to Flexworld [Chen et al. 2025], since our depth
estimation method is more consistent and accurate than the depth
rendered by 3DGS, our warped images are more precise, as shown
in Fig. 11.
Specifically, we first use VGGT [Wang et al . 2025] to estimate
camera parameters and depth for all video frames. The depth esti-
mated by VGGT is not accurate enough, but it is aligned with camera
VGGT
Camera params
Depth estimate
MoGE
Metric3DMetricdepth
Relativedepth
least squares
quantile scale
Fig. 10. Overview of our scalable video data engine.
InputOurs3DGS
Fig. 11. Training warp images compare.
poses. To further improve the depth estimation, we then employ
MoGE [Wang et al. 2024a] as a robust depth estimator. Specifically,
we first convert the depth into disparity, and then use a least squares-
based optimization strategy to minimize the disparity difference
between the depth frames generated by VGGT and those generated
by MoGE. The optimization is represented as:
min
𝑠𝑐𝑎𝑙𝑒,𝑏𝑖𝑎𝑠

M·
 𝑠𝑐𝑎𝑙𝑒
𝑑𝑀𝑜𝐺𝐸
+𝑏𝑖𝑎𝑠− 1
𝑑𝑉𝐺𝐺𝑇


2
, (5)
where𝑠𝑐𝑎𝑙𝑒 and𝑏𝑖𝑎𝑠 represent the scale and shift factors respec-
tively. The mask M represents the valid non-sky regions.
Finally, to ensure scale uniformity across datasets, we estimate
the metric depth range using Metric3D [Hu et al. 2024] and map the
estimated depths into this range.
𝑠metric = 𝑞(0.8, dMetric3D)− 𝑞(0.2, dMetric3D)
𝑞(0.8, dMoGE)− 𝑞(0.2, dMoGE) (6)
𝑑metric =𝑠metric·𝑑𝑀𝑜𝐺𝐸 (7)
𝐶𝑚𝑒𝑡𝑟𝑖𝑐
𝑐𝑎𝑚 =
 𝑅 𝑠 metric·𝑇
0 1

(8)
where𝑞(𝑝, x) represents the𝑝-th quantile of vector x, while𝑑𝑚𝑒𝑡𝑟𝑖𝑐
and𝐶𝑚𝑒𝑡𝑟𝑖𝑐𝑐𝑎𝑚 denote the final metric depth and camera extrinsics,
respectively.
12 • Tianyu Huang, Wangguandong Zheng, Tengfei Wang, Yuhao Liu et al.
InputOursVGGT
Fig. 12. Comparison of initialization point clouds of ours and VGGT.
D More Results
We provide visualization results for the initialization of 3D recon-
struction in Figure 12. Our point cloud results are much better than
VGGT, demonstrating that our depth estimation is more accurate
than VGGT.
We also provide more generation results in Figure 13 and Fig-
ure 14.
Voyager: Long-Range and World-Consistent Video Diffusion for Explorable 3D Scene Generation • 13
5
5
Input Generated VideoCamera Control
Fig. 13. More Results.
14 • Tianyu Huang, Wangguandong Zheng, Tengfei Wang, Yuhao Liu et al.
5
5
Input Generated VideoCamera Control
Fig. 14. More Visualization Results.
