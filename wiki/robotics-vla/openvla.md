# OpenVLA

> Sources: Kim et al. (Stanford, UC Berkeley, TRI, Google DeepMind, Physical Intelligence, MIT), 2024
> Raw: [OpenVLA: An Open-Source Vision-Language-Action Model](../../raw/robotics-vla/2024-06-13-openvla-open-source-vision-language-action-model.md)
> Updated: 2026-06-29 (added Chinese version)

*English below; 中文版见文末 ([跳转](#中文版本)).*

## Overview

OpenVLA (2024) is a **7B-parameter, fully open-source Vision-Language-Action model** that establishes a new state of the art for generalist robot manipulation. It builds on the VLA paradigm introduced by [RT-2](rt-2.md) — representing robot actions as text tokens fine-tuned into a VLM — but addresses RT-2's two biggest adoption barriers: it is fully open (data, code, weights), and it pioneers **parameter-efficient fine-tuning (LoRA) and quantization** for VLAs, making them adaptable and servable on commodity hardware. Despite 7x fewer parameters, it outperforms the 55B RT-2-X by 16.5% absolute success rate.

## Motivation

VLAs like RT-2 set a new standard for generalist robot policies, but adoption was blocked by two issues:
1. **Closed models** — limited visibility into architecture, training procedure, and data mixture.
2. **No efficient fine-tuning recipe** — prior work didn't show how to adapt VLAs to new robots/tasks, especially on consumer GPUs.

OpenVLA argues robotics needs open, fine-tunable generalist VLAs analogous to the open-source LLM ecosystem.

## Architecture

OpenVLA fine-tunes the **Prismatic-7B** VLM:

| Component | Detail |
|-----------|--------|
| Vision encoder | **Fused SigLIP + DINOv2** (600M params); patches pass through both, features concatenated channel-wise. DINOv2 adds spatial-reasoning ability valuable for control. |
| Projector | 2-layer MLP mapping visual features into the LLM embedding space |
| Language backbone | **Llama 2 (7B)** |

The fused two-encoder design (vs. the more common CLIP- or SigLIP-only encoders) is a key differentiator and a major source of OpenVLA's edge over backbones like LLaVA.

## Method

### Actions as Text Tokens (refined from RT-2)

- Each action dimension is discretized into **256 bins**.
- **Improvement over RT-2**: bin width uniformly divides the **1st–99th quantile** of training actions (rather than min-max), discarding outliers that would otherwise coarsen the discretization.
- The Llama tokenizer reserves only 100 special tokens — too few — so the **256 least-used tokens** are overwritten as action tokens (following RT-2).
- Standard next-token prediction; cross-entropy loss on action tokens only.

### Training Data

Curated from **Open X-Embodiment** (70+ datasets, 2M+ trajectories) down to **970k trajectories**:
- Restricted to manipulation datasets with ≥1 third-person camera and single-arm end-effector control (coherent I/O space).
- Balanced embodiment/task/scene mix using Octo's mixture weights.

### Key Design Findings

- **Backbone**: Prismatic > LLaVA (~+10%) > IDEFICS-1, due to fused SigLIP-DINOv2 spatial reasoning.
- **Resolution**: 224×224 = 384×384 in performance, but 224 is 3x cheaper — chosen.
- **Vision encoder must be fine-tuned** (not frozen) — opposite of typical VLM practice — to capture fine-grained spatial detail for precise control.
- **Many epochs needed**: 27 epochs (vs. 1–2 for typical VLM training); train until action-token accuracy >95%.
- LR fixed at 2e-5, no warmup.

### Infrastructure

Trained on **64 A100s for 14 days** (~21,500 A100-hours), batch size 2048. Inference uses 15 GB in bfloat16.

## Results

### Generalist manipulation (out-of-the-box)
Beats 55B **RT-2-X by +16.5% absolute** success across 29 tasks on WidowX and Google Robot embodiments — with **7x fewer parameters**.

### Fine-tuning to new robots (Franka, 5/15 Hz)
Only method achieving **≥50% success across all tested tasks**; beats from-scratch **Diffusion Policy by +20.4%** on language-grounding tasks. Diffusion Policy remains better on narrow, highly dexterous single-instruction tasks (smoother trajectories via action chunking).

### Parameter-efficient fine-tuning (a key contribution)

| Strategy | Success | Train params | VRAM (bs 16) |
|----------|---------|--------------|--------------|
| Full FT | 69.7% | 7,188M | 163 GB |
| Frozen vision | 47.0% | 6,760M | 156 GB |
| Sandwich | 62.1% | 914M | 64 GB |
| **LoRA (r=32)** | **68.2%** | **97.6M (1.4%)** | **59.7 GB** |

**LoRA matches full fine-tuning** while training only 1.4% of parameters — a new task in **10–15h on a single A100** (8x compute reduction). Rank has negligible effect; default r=32.

### Quantization

| Precision | Success | VRAM |
|-----------|---------|------|
| bfloat16 | 71.3% | 16.8 GB |
| int8 | 58.1% | 10.2 GB |
| **int4** | **71.9%** | **7.0 GB** |

**4-bit matches bfloat16** at <half the memory and runs at 3Hz on an A5000. 8-bit hurt success (slower inference changed control dynamics).

## Limitations

- Single-image observations only (no multi-image, proprioception, or history).
- Inference throughput too low for high-frequency control (e.g., 50Hz ALOHA, bi-manual dexterous tasks).
- Reliability <90% on tested tasks.
- Open design questions: effect of base VLM size, value of web-data co-training, etc.

## Significance

OpenVLA democratized the VLA paradigm: an open model that *beats* the much larger closed RT-2-X, plus the practical recipe (LoRA + 4-bit quantization) to fine-tune and serve VLAs on accessible hardware — turning VLAs from a closed research artifact into a reusable foundation.

## See Also

- [RT-2: Vision-Language-Action Models](rt-2.md) — the closed predecessor that introduced the VLA paradigm; OpenVLA reproduces and improves its recipe (e.g., quantile-based action discretization) and outperforms RT-2-X with far fewer parameters.
- [UniPi](unipi.md) — the contrasting "video-as-policy" paradigm: generates a video plan via diffusion and decodes actions afterward, rather than emitting action tokens directly as OpenVLA does.
- [DreamZero / World Action Models](dreamzero-world-action-models.md) — a 2026 WAM representing the video-prediction alternative to action-token VLAs like OpenVLA; it reports >2× generalization to unseen motions/environments over this class of model by inheriting physical-dynamics priors from a video diffusion backbone.
- [The Transformer Architecture](../deep-learning/transformer-architecture.md) — the Llama 2 backbone and the action-as-token formulation both rest on the Transformer.
- [The Bitter Lesson](../deep-learning/the-bitter-lesson.md) — reusing general web-pretrained foundation models for robotics over hand-engineered, robot-specific design.

---

# 中文版本

# OpenVLA

> 来源：Kim 等人（斯坦福大学、UC Berkeley、丰田研究院 TRI、Google DeepMind、Physical Intelligence、MIT），2024
> 原始资料：[OpenVLA: An Open-Source Vision-Language-Action Model](../../raw/robotics-vla/2024-06-13-openvla-open-source-vision-language-action-model.md)

## 概述

OpenVLA（2024）是一个 **70 亿参数、完全开源的视觉-语言-动作模型**，为通用机器人操作树立了新的最先进水平（SOTA）。它建立在 [RT-2](rt-2.md) 提出的 VLA 范式之上——将机器人动作表示为微调进 VLM 的文本 token——但解决了 RT-2 在落地推广上的两大障碍：它完全开源（数据、代码、权重），并率先为 VLA 引入了**参数高效微调（LoRA）与量化**，使其能在消费级硬件上适配与部署。尽管参数量少 7 倍，它仍以 16.5% 的绝对成功率优势超越了 55B 的 RT-2-X。

## 动机

像 RT-2 这样的 VLA 为通用机器人策略树立了新标杆，但其推广受阻于两个问题：
1. **封闭模型** —— 对架构、训练流程和数据配比的可见性有限。
2. **缺乏高效微调配方** —— 以往工作没有展示如何将 VLA 适配到新机器人/新任务，尤其是在消费级 GPU 上。

OpenVLA 主张：机器人领域需要开放、可微调的通用 VLA，类似于开源 LLM 生态。

## 架构

OpenVLA 微调了 **Prismatic-7B** VLM：

| 组件 | 细节 |
|------|------|
| 视觉编码器 | **融合 SigLIP + DINOv2**（6 亿参数）；图像块分别通过两者，特征按通道拼接。DINOv2 增加了对控制有价值的空间推理能力。 |
| 投影器 | 2 层 MLP，将视觉特征映射到 LLM 的嵌入空间 |
| 语言主干 | **Llama 2（7B）** |

这种融合双编码器的设计（相比更常见的仅 CLIP 或仅 SigLIP 编码器）是关键的区别所在，也是 OpenVLA 相对 LLaVA 等主干优势的主要来源。

## 方法

### 动作即文本 token（在 RT-2 基础上改进）

- 每个动作维度被离散化为 **256 个桶**。
- **相对 RT-2 的改进**：桶宽均匀划分训练动作的**第 1 到第 99 百分位区间**（而非最小-最大值），从而剔除会使离散化变粗的离群值。
- Llama 分词器只保留 100 个特殊 token——太少了——因此将使用频率最低的 **256 个 token** 覆写为动作 token（沿用 RT-2 做法）。
- 标准的下一个 token 预测；仅在动作 token 上计算交叉熵损失。

### 训练数据

从 **Open X-Embodiment（OpenX）**（70+ 数据集、200 万+ 轨迹）筛选至 **97 万条轨迹**：
- 限定为带有至少 1 个第三人称相机、采用单臂末端执行器控制的操作类数据集（保证输入/输出空间一致）。
- 使用 Octo 的混合权重来平衡具身/任务/场景的配比。

### 关键设计发现

- **主干**：Prismatic > LLaVA（约 +10%）> IDEFICS-1，得益于融合 SigLIP-DINOv2 的空间推理能力。
- **分辨率**：224×224 与 384×384 性能相同，但 224 便宜 3 倍——故选用。
- **视觉编码器必须微调**（而非冻结）——与典型 VLM 实践相反——以捕捉精确控制所需的细粒度空间细节。
- **需要更多轮次（epoch）**：27 轮（典型 VLM 训练只需 1–2 轮）；训练至动作 token 准确率 >95%。
- 学习率固定为 2e-5，不做 warmup。

### 基础设施

在 **64 张 A100 上训练 14 天**（约 21,500 A100 小时），批大小 2048。推理时 bfloat16 下占用 15 GB。

## 实验结果

### 通用操作（开箱即用）
在 WidowX 和 Google Robot 两种具身上的 29 个任务中，以 **绝对成功率高出 55B 的 RT-2-X 16.5%** ——且参数量少 **7 倍**。

### 微调到新机器人（Franka，5/15 Hz）
是唯一在所有测试任务上都达到 **≥50% 成功率** 的方法；在语言落地（language-grounding）任务上比从零训练的 **Diffusion Policy 高出 20.4%**。在狭窄、高灵巧度的单指令任务上，Diffusion Policy 仍更优（凭借动作分块带来更平滑的轨迹）。

### 参数高效微调（一项关键贡献）

| 策略 | 成功率 | 训练参数 | 显存（批大小 16） |
|------|--------|----------|------------------|
| 全量微调 | 69.7% | 7,188M | 163 GB |
| 冻结视觉 | 47.0% | 6,760M | 156 GB |
| 三明治式 | 62.1% | 914M | 64 GB |
| **LoRA (r=32)** | **68.2%** | **97.6M (1.4%)** | **59.7 GB** |

**LoRA 在仅训练 1.4% 参数的情况下即可匹敌全量微调**——在**单张 A100 上 10–15 小时**完成一个新任务（计算量减少 8 倍）。秩（rank）的影响可忽略；默认 r=32。

### 量化

| 精度 | Bridge 成功率 | 显存 |
|------|--------------|------|
| bfloat16 | 71.3% | 16.8 GB |
| int8 | 58.1% | 10.2 GB |
| **int4** | **71.9%** | **7.0 GB** |

**4-bit 匹敌 bfloat16**，显存不到一半，在 A5000 上以 3Hz 运行。8-bit 损害了成功率（推理变慢改变了控制动力学）。

## 局限性

- 仅支持单图像观测（不支持多图像、本体感受或历史）。
- 推理吞吐过低，无法支持高频控制（如 50Hz 的 ALOHA、双臂灵巧操作任务）。
- 在测试任务上可靠性 <90%。
- 仍有开放的设计问题：基础 VLM 规模的影响、网络数据协同训练的价值等。

## 意义

OpenVLA 让 VLA 范式民主化：一个*超越*了更大的封闭模型 RT-2-X 的开放模型，外加在可负担硬件上微调与部署 VLA 的实用配方（LoRA + 4-bit 量化）——把 VLA 从封闭的研究产物转变为可复用的基础。

## 参见

- [RT-2: Vision-Language-Action Models](rt-2.md) —— 引入 VLA 范式的封闭前身；OpenVLA 复现并改进了其配方（如基于分位数的动作离散化），并以远更少的参数超越了 RT-2-X。
- [UniPi](unipi.md) —— 与之对照的"视频即策略"范式：通过扩散生成一段视频计划再事后解码动作，而非像 OpenVLA 那样直接输出动作 token。
- [DreamZero / World Action Models](dreamzero-world-action-models.md) —— 一个 2026 年的 WAM，是 OpenVLA 这类动作 token 型 VLA 的"视频预测"替代方案；通过从视频扩散主干继承物理动力学先验，它在未见运动/环境上的泛化相比这类模型提升 >2 倍。
- [The Transformer Architecture](../deep-learning/transformer-architecture.md) —— Llama 2 主干与"动作即 token"的表述都建立在 Transformer 之上。
- [The Bitter Lesson](../deep-learning/the-bitter-lesson.md) —— 为机器人复用通用的、网络预训练的基础模型，而非手工设计机器人专用结构。
