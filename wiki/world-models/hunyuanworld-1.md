# HunyuanWorld 1.0 — Immersive, Explorable, Interactive 3D Worlds from Words or Pixels

> Sources: Tencent Hunyuan team, 2025-07 (arXiv:2507.21809; v2 2025-08-13)
> Raw: [HunyuanWorld 1.0: Generating Immersive, Explorable, and Interactive 3D Worlds from Words or Pixels](../../raw/world-models/2025-07-hunyuanworld-1-0-immersive-explorable-interactive-3d-worlds.md)
> Updated: 2026-08-14

*English below; 中文版见文末 ([跳转](#中文版本)).*

## Overview

**HunyuanWorld 1.0** (Tencent Hunyuan, Jul 2025) is a framework that generates **explorable, interactive 3D worlds as layered meshes** from a text prompt or a single image. It is deliberately positioned against both existing paradigms: video-based world generation (diverse, but 2D-frame representations drift over long ranges, render expensively frame-by-frame, and don't plug into CG pipelines) and 3D-based generation (consistent and renderable, but starved of scene-level training data, memory-inefficient, and usually monolithic — objects can't be separated for interaction). The answer is a hybrid: use 2D generative diversity to create a **panoramic world proxy**, then lift it into a **semantically layered 3D mesh representation** with explicitly separated objects.

Three flagship features: (1) **360° immersion** via panoramas as world proxies; (2) **mesh export** compatible with standard graphics pipelines (Unity, Unreal, physics engines); (3) **disentangled object representations** so users can translate/rotate/rescale individual objects. Unlike [WorldPlay](worldplay.md), this is **not a real-time interactive simulator** — it is a world/asset *generator*: you generate once, then explore the exported scene in a conventional renderer.

## Pipeline: panorama → layers → layered 3D mesh

The framework is a staged generative pipeline:

1. **Panoramic world proxy generation** — a diffusion model (Panorama-DiT) generates an equirectangular (ERP) panorama from text or from an input image.
2. **Agentic world layering** — a VLM-driven process decomposes the panorama into a sky layer, a background (terrain) layer, and one or more foreground object layers.
3. **Layer-wise 3D reconstruction** — per-layer aligned panoramic depth maps are estimated, then each layer is warped into a mesh, yielding a hierarchical 3D world with proper occlusion ordering.
4. **Long-range extension** — the sibling [Voyager](voyager.md) video model extends the world beyond the initial viewpoint using a world-consistent video diffusion + point-cloud cache.

## 1. Panorama as world proxy (Panorama-DiT)

Panoramas capture the full 360° of a scene in a single ERP image, making them a compact proxy that unifies text-to-world and image-to-world generation.

- **Text condition**: user prompts (Chinese prompts are translated first) are enhanced by an LLM to match the caption style of the training data.
- **Image condition**: the input pinhole image is unprojected into ERP space using intrinsics from a pretrained 3D reconstruction model (MoGE or UniK3D), then encoded by a VAE and concatenated with the noisy latent. An auxiliary **scene-aware prompt** helps: a VLM identifies salient objects in the input as *negative* prompts (preventing the model from duplicating, e.g., the input statue elsewhere in the panorama), then writes a hierarchical foreground→background, style→atmosphere description of the full 360° scene.
- **Boundary artifacts**: two panorama-specific fixes — *elevation-aware augmentation* (random vertical circular shifts of training panoramas) and *circular denoising* (circular padding with progressive blending during inference) — keep the left/right ERP seam continuous.

The **data curation pipeline** combines purchased, open-source, and UE-rendered panoramas with automated quality filters (watermark, aesthetics, clarity, resolution, distortion) plus expert annotation for geometric artifacts, seams, and content anomalies. Captions come from a three-stage pipeline (re-captioning → LLM distillation into varied-length captions → human verification) because vanilla VLMs produce overly simple or hallucinated panorama captions.

## 2. Agentic world layering

A panorama alone supports only rotation, not free translation — occluded regions are unknown. Inspired by how CG artists build scenes (skybox + terrain mesh + object assets), HunyuanWorld decomposes the panorama into **semantic layers** via a VLM-agent workflow:

- **Instance recognition**: the VLM identifies salient, unobscured foreground objects (using its world knowledge across indoor/outdoor/game-style scenes) and groups them into sub-layers by semantic and spatial relations — e.g., nearby vehicles vs. distant buildings.
- **Layer decomposition**: object detectors (Grounding DINO) can't handle ERP panoramas directly because objects fragment across the left/right boundary; the fix is **circular padding** before detection, then remapping boxes back, segmentation with ZIM, and area-based NMS to merge fragments split by the seam.
- **Layer completion**: layers are produced by an autoregressive remove-and-inpaint loop — each recognized object is removed and the hole inpainted, peeling the panorama down to background and sky. The completion models are Panorama-DiT fine-tuned on curated object-removal triples (mask, with-object, without-object), with a separate sky model trained on sky HDRIs. Final output: RGBA images for one or two foreground layers, one background, one sky.

## 3. Layer-wise 3D reconstruction

Each layer gets a depth map, and depths are **aligned across layers**: a base depth model (MoGE/UniK3D) runs on the original panorama; foreground depths come from this base map; deeper layers are predicted separately and then aligned to the base by minimizing depth disagreement in overlap regions. The sky is pinned to a constant depth just beyond the scene maximum.

Reconstruction then proceeds hierarchically via **sheet warping** (WorldSheet-style grid meshes):

- **Foreground objects**: either (a) *direct projection* — warp each object to a mesh from its depth and mask, with polar-region smoothing and boundary anti-aliasing — or (b) *3D generation* — extract each instance and run image-to-3D (Hunyuan3D) to obtain complete 3D assets, then auto-place them into the scene.
- **Background**: adaptive depth compression handles outliers before sheet-warping the terrain mesh.
- **Sky**: warped mesh at far constant depth, or an **HDRI environment map** for realistic VR sky rendering.

An alternative **layered 3D Gaussian Splatting** output is also supported (optimized from the same depths, with circular padding for seam consistency). The result keeps correct occlusion and depth ordering, so VR exploration has proper parallax.

## 4. Long-range extension and systems

The reconstructed world only covers what's visible (plus inpainted occluders) from the origin. For exploration far beyond it, HunyuanWorld integrates **Voyager**: a world-consistent video diffusion model that synthesizes RGB-D frames along user camera trajectories, guided by an ever-growing **point-cloud world cache** projected into each target view; generated frames feed back into the cache (with point culling for memory), and smooth auto-regressive sampling stitches clips into long coherent sequences.

Systems work targets practical deployment:

- **Mesh compression**: an offline pipeline (decimation + texture baking + XAtlas UV parameterization) achieves **80% size reduction**; for web deployment, **Draco** compression reaches **90%** with WebAssembly-native decoding.
- **Inference acceleration**: TensorRT engine conversion of the DiT models, selective caching (cached inference on non-critical denoising steps, full compute on quality-critical ones), and multi-GPU parallel execution of the positive/negative CFG branches.

## Results

All comparisons use no-reference quality metrics (BRISQUE, NIQE, Q-Align) plus CLIP-T/CLIP-I alignment, evaluated on rendered views (90° FOV, 960×960).

- **Image-to-panorama** (vs Diffusion360, MVDiffusion): best on all metrics — BRISQUE 45.2, NIQE 5.8, Q-Align 4.3, CLIP-I 85.1 (next best CLIP-I: 80.8).
- **Text-to-panorama** (vs Diffusion360, MVDiffusion, PanFusion, LayerPano3D): BRISQUE 40.8, NIQE 5.8, Q-Align 4.4, CLIP-T 24.3 (next best CLIP-T: 21.5).
- **Image-to-world** (vs WonderJourney, DimensionX): BRISQUE 36.2, NIQE 4.6, Q-Align 3.9, CLIP-I 84.5 — best across the board.
- **Text-to-world** (vs Director3D, LayerPano3D): BRISQUE 34.6, NIQE 4.3, Q-Align 4.2, CLIP-T 24.0 — best overall, though LayerPano3D is close on BRISQUE (35.3).

**Applications**: VR (seamless 360° environments for Apple Vision Pro / Meta Quest), physical simulation (exported meshes drive collision, rigid-body, and fluid sims), game development (standard mesh formats drop into Unity/Unreal), and object interaction (per-object translation, rotation, rescaling).

## Significance for this wiki

HunyuanWorld 1.0 is the clearest industrial-scale statement of the **explicit-3D branch** of world generation in the [Tsinghua survey](world-models.md)'s taxonomy — the interactive-3D-environment paradigm, as opposed to video-prediction world models. Its bet is that the right representation is neither pixels nor latents but a **CG-native asset**: layered meshes that game engines, physics simulators, and VR headsets already understand. The panorama-as-proxy trick neatly sidesteps the 3D-scene data scarcity that throttles direct 3D generation, and the agentic VLM layering shows foundation models being used as *decomposition oracles* rather than generators. Within Tencent Hunyuan's own world-model program it forms a stack with [Voyager](voyager.md) (long-range video extension, reused here as a component) and [WorldPlay](worldplay.md) (real-time implicit video model) — HunyuanWorld 1.0 sits at the "generate the asset" end, WorldPlay at the "simulate interactively in real time" end.

## See Also

- [WorldPlay](worldplay.md) — same lab's real-time implicit video world model (contrast): WorldPlay simulates interactively at 24 FPS but never materializes an asset; HunyuanWorld generates an exportable mesh world but is not real-time interactive.
- [Voyager](voyager.md) — same lab's video-diffusion + 3D point-cloud cache approach; HunyuanWorld reuses Voyager wholesale as its long-range world-extension module.
- [Matrix-3D](matrix-3d.md) — panoramic explicit 3D world generation; the closest sibling in representation choice (panorama proxy → geometry).
- [WonderWorld](wonderworld.md) — earlier single-image interactive 3D scene generation; shares the layered/scene-decomposition spirit at smaller scale.
- [World Models — Understanding the World or Predicting the Future (Tsinghua Survey)](world-models.md) — field taxonomy; the survey cites HunyuanWorld under the interactive-3D-environment paradigm.

---

# 中文版本

# HunyuanWorld 1.0——从文字或图像生成沉浸、可探索、可交互的 3D 世界

> 来源：腾讯混元团队，2025-07（arXiv:2507.21809；本 PDF 为 v2，2025-08-13）
> 原始资料：[HunyuanWorld 1.0: Generating Immersive, Explorable, and Interactive 3D Worlds from Words or Pixels](../../raw/world-models/2025-07-hunyuanworld-1-0-immersive-explorable-interactive-3d-worlds.md)

## 概述

**HunyuanWorld 1.0**（腾讯混元，2025 年 7 月）是一个从文本提示或单张图像生成**可探索、可交互的分层网格 3D 世界**的框架。它明确地同时对标两条已有路线：基于视频的世界生成（多样性好，但 2D 帧表示在长序列上漂移、逐帧渲染代价高、无法接入图形管线），以及基于 3D 的生成（一致性、可渲染，但场景级训练数据稀缺、表示内存低效、且通常生成不可拆分的整体场景，无法做物体交互）。其答案是混合式：先用 2D 生成模型的多样性造出**全景世界代理**，再将其提升为物体显式分离的**语义分层 3D 网格表示**。

三大特性：(1) 以全景图为世界代理的 **360° 沉浸体验**；(2) 可**导出网格**、兼容标准图形管线（Unity、Unreal、物理引擎）；(3) **解耦的物体表示**，用户可对单个物体做平移/旋转/缩放。与 [WorldPlay](worldplay.md) 不同，它**不是实时交互模拟器**——它是世界/资产*生成器*：一次生成，然后在传统渲染器中探索导出的场景。

## 管线：全景图 → 分层 → 分层 3D 网格

框架是一个分阶段的生成管线：

1. **全景世界代理生成**——扩散模型（Panorama-DiT）从文本或输入图像生成等距柱状投影（ERP）全景图。
2. **智能体式世界分层**——由 VLM 驱动的流程将全景图分解为天空层、背景（地形）层和一到多个前景物体层。
3. **逐层 3D 重建**——估计逐层对齐的全景深度图，然后将每层弯曲为网格，得到遮挡次序正确的层级化 3D 世界。
4. **长程扩展**——同门 [Voyager](voyager.md) 视频模型通过世界一致的视频扩散 + 点云缓存，将世界扩展到初始视点之外。

## 1. 全景图作为世界代理（Panorama-DiT）

全景图把场景的完整 360° 信息压缩进一张 ERP 图像，是统一文本到世界与图像到世界生成的紧凑代理。

- **文本条件**：用户提示（中文提示先翻译）由 LLM 增强细节，以匹配训练数据的标注风格。
- **图像条件**：输入的针孔图像利用预训练 3D 重建模型（MoGE 或 UniK3D）估计的相机内参反投影到 ERP 空间，经 VAE 编码后与加噪潜变量拼接。辅助的**场景感知提示**进一步帮忙：VLM 先识别输入中的显著物体作为*负向*提示（防止模型在全景图其他位置复制该物体，例如重复生成雕像），再按前景→背景、风格→氛围的层次写出完整 360° 场景描述。
- **边界伪影**：两项全景特有修正——*仰角感知增强*（训练时对全景图做随机垂直循环平移）与*循环去噪*（推理时循环填充加渐进混合）——保持 ERP 左右接缝的连续性。

**数据策展管线**结合采购、开源与 UE 渲染的全景图，经过自动质量过滤（水印、美学分、清晰度、分辨率、畸变）加专家人工标注（几何伪影、接缝、内容异常）。标注文本来自三阶段管线（重标注 → LLM 蒸馏为多种长度的文本 → 人工校验），因为普通 VLM 对全景图的标注要么过于简略、要么产生幻觉。

## 2. 智能体式世界分层

仅有全景图只支持旋转视角，不支持自由平移——被遮挡区域信息未知。借鉴 CG 美术师搭建场景的方式（天空盒 + 地形网格 + 物体资产），HunyuanWorld 通过 VLM 智能体工作流将全景图分解为**语义层**：

- **实例识别**：VLM 利用其世界知识（覆盖室内/室外/游戏风格场景）识别显著且无遮挡的前景物体，并按语义与空间关系划分子层——例如把近处车辆与远处建筑分到不同层。
- **层分解**：目标检测器（Grounding DINO）无法直接处理 ERP 全景图，因为物体会在左右边界处被切碎；解决办法是检测前先做**循环填充**，再把检测框映射回原图，随后用 ZIM 做分割，并用基于面积的 NMS 合并被接缝切开的碎片。
- **层补全**：各层通过自回归的"移除-修复"循环产生——逐个移除已识别物体并对空洞做修复，直到剥出背景层与天空层。补全模型由 Panorama-DiT 在策划的物体移除三元组（掩码、含物体图、去物体图）上微调得到，天空层另有在天空 HDRI 数据上训练的专用模型。最终输出：一到两个前景层、一个背景层、一个天空层的 RGBA 图像。

## 3. 逐层 3D 重建

每层各得一张深度图，并做**跨层深度对齐**：基础深度模型（MoGE/UniK3D）先跑在原始全景图上；前景层深度直接取自该基础深度图；更深的层单独预测后，通过最小化重叠区域的深度差异对齐到基础图。天空层固定为略大于场景最大深度的常数深度。

随后按层次通过**薄片弯曲**（WorldSheet 式网格）重建：

- **前景物体**：两种路径——(a) *直接投影*，按深度与掩码把物体弯曲成网格，并做极区平滑与边界抗锯齿；(b) *3D 生成*，按实例掩码取出物体后用图生 3D 模型（Hunyuan3D）生成完整 3D 资产，再由自动摆放算法放入场景。
- **背景层**：先做自适应深度压缩处理离群值，再弯曲为地形网格。
- **天空层**：以远端常数深度弯曲成网格，或使用 **HDRI 环境贴图**以获得更真实的 VR 天空渲染。

另支持**分层 3D 高斯泼溅（3DGS）**作为替代输出（基于相同深度优化，循环填充保证接缝一致）。最终世界保持正确的遮挡与深度次序，VR 探索时有正确的视差效果。

## 4. 长程扩展与系统工程

重建的世界只覆盖原点可见（加修复补全）的内容。要探索更远区域，HunyuanWorld 集成了 **Voyager**：一个世界一致的视频扩散模型，沿用户相机轨迹合成 RGB-D 帧，由不断增长的**点云世界缓存**投影到目标视角提供引导；生成的帧又回流扩充缓存（配合点云剔除控制内存），平滑自回归采样把多个片段拼成长序列。

系统工程面向实际部署：

- **网格压缩**：离线路线（网格简化 + 纹理烘焙 + XAtlas UV 参数化）实现 **80% 体积缩减**；Web 部署采用 **Draco** 压缩达 **90%**，且原生支持 WebAssembly 解码。
- **推理加速**：DiT 模型转为 TensorRT 引擎；选择性缓存（非关键去噪步用缓存推理、关键步全量计算）；多 GPU 并行分别计算 CFG 的正负提示分支并同步聚合。

## 结果

所有对比采用无参考质量指标（BRISQUE、NIQE、Q-Align）加 CLIP-T/CLIP-I 对齐度，在渲染视图上评估（90° FOV，960×960）。

- **图生全景**（对比 Diffusion360、MVDiffusion）：全指标最优——BRISQUE 45.2、NIQE 5.8、Q-Align 4.3、CLIP-I 85.1（次优 CLIP-I 为 80.8）。
- **文生全景**（对比 Diffusion360、MVDiffusion、PanFusion、LayerPano3D）：BRISQUE 40.8、NIQE 5.8、Q-Align 4.4、CLIP-T 24.3（次优 CLIP-T 为 21.5）。
- **图生世界**（对比 WonderJourney、DimensionX）：BRISQUE 36.2、NIQE 4.6、Q-Align 3.9、CLIP-I 84.5——全面最优。
- **文生世界**（对比 Director3D、LayerPano3D）：BRISQUE 34.6、NIQE 4.3、Q-Align 4.2、CLIP-T 24.0——总体最优，但 LayerPano3D 在 BRISQUE 上接近（35.3）。

**应用**：VR（面向 Apple Vision Pro / Meta Quest 的无缝 360° 环境）、物理仿真（导出网格驱动碰撞、刚体与流体模拟）、游戏开发（标准网格格式直接导入 Unity/Unreal）、物体交互（逐物体平移、旋转、缩放）。

## 对本知识库的意义

HunyuanWorld 1.0 是[清华综述](world-models.md)分类体系中**显式 3D 分支**最清晰的工业级范本——即可交互 3D 环境范式，与视频预测类世界模型相对。它的赌注是：正确的表示既非像素也非潜变量，而是 **CG 原生资产**——游戏引擎、物理模拟器与 VR 头显天然理解的分层网格。"全景图作代理"的技巧巧妙绕过了制约直接 3D 生成的场景数据稀缺问题；智能体式 VLM 分层则展示了基础模型被用作*分解预言机*而非生成器的用法。在腾讯混元自己的世界模型版图中，它与 [Voyager](voyager.md)（长程视频扩展，在此被复用为组件）和 [WorldPlay](worldplay.md)（实时隐式视频模型）构成一套体系——HunyuanWorld 1.0 位于"生成资产"一端，WorldPlay 位于"实时交互模拟"一端。

## 参见

- [WorldPlay](worldplay.md) —— 同实验室的实时隐式视频世界模型（对照）：WorldPlay 以 24 FPS 交互模拟但不产出资产；HunyuanWorld 生成可导出的网格世界但不支持实时交互。
- [Voyager](voyager.md) —— 同实验室的视频扩散 + 3D 点云缓存方案；HunyuanWorld 将 Voyager 整体复用为其长程世界扩展模块。
- [Matrix-3D](matrix-3d.md) —— 全景式显式 3D 世界生成；在表示选择上最接近的兄弟工作（全景代理 → 几何）。
- [WonderWorld](wonderworld.md) —— 更早的单图交互式 3D 场景生成；在更小尺度上共享分层/场景分解的思路。
- [世界模型——理解世界还是预测未来（清华综述）](world-models.md) —— 领域分类框架；综述将 HunyuanWorld 归入可交互 3D 环境范式。
