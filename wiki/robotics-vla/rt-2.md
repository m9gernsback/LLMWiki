# RT-2: Vision-Language-Action Models

> Sources: Brohan et al. (Google DeepMind), 2023
> Raw: [RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control](../../raw/robotics-vla/2023-07-28-rt-2-vla-web-knowledge-robotic-control.md)
> Updated: 2026-06-29 (added Chinese version)

*English below; 中文版见文末 ([跳转](#中文版本)).*

## Overview

RT-2 (2023, Google DeepMind) is the work that coined the term **Vision-Language-Action (VLA) model**. Its core idea is strikingly simple: take a large vision-language model (VLM) pretrained on Internet-scale data, and fine-tune it to output robot actions by **expressing actions as text tokens** — the exact same way the model already emits language tokens. A single end-to-end model then both answers visual questions and drives a robot, transferring the VLM's web-scale generalization and semantic reasoning into low-level robotic control.

## The Problem

Web-scale VLMs have rich semantic, reasoning, and visual-interpretation abilities that would be invaluable for generalist robots, but two gaps stand in the way:
- Robot interaction data is orders of magnitude smaller than the web data used to train VLMs, and won't catch up soon.
- VLMs reason about semantics and text; robots need *grounded low-level actions* (e.g., Cartesian end-effector commands).

Prior approaches used LLMs/VLMs only for high-level planning — a state machine parsing commands into primitives, executed by separate low-level controllers that gained no web knowledge during training. RT-2 instead asks whether the pretrained VLM can be wired **directly** into low-level control.

## Method

### Actions as Text Tokens

RT-2 reuses the action discretization from RT-1:
- Action space: 6-DoF end-effector positional + rotational displacement, gripper extension, and a discrete episode-termination command.
- Each continuous dimension is uniformly discretized into **256 bins**, giving an 8-integer action vector.
- The vector is serialized into a space-separated string, e.g., `"1 128 91 241 5 101 127"`, and treated identically to language tokens.

Inputs follow a VQA template: `"Q: what action should the robot take to [task instruction]? A:"`.

### Mapping Bins to Tokens (two VLM backbones)

RT-2 instantiates two VLAs from existing VLMs:
- **RT-2-PaLI-X** (built from 5B and 55B PaLI-X): integers up to 1000 already have unique tokens, so action bins map directly to integer tokens.
- **RT-2-PaLM-E** (built from 12B PaLM-E): no convenient integer tokens, so the 256 least-frequently-used tokens are overwritten as the action vocabulary — a form of *symbol tuning*.

### Co-Fine-Tuning

The key training-recipe insight: instead of fine-tuning on robot data alone, **co-fine-tune robot trajectories together with the original web vision-language data** (VQA, captioning, etc.). Exposure to both abstract web concepts and low-level actions during fine-tuning yields markedly more generalizable policies. Robot/web ratios are balanced by up-weighting the robot dataset.

### Output Constraint

For robot-action prompts, decoding is constrained to sample only valid action tokens; for standard vision-language prompts, the full natural-language vocabulary remains available.

### Real-Time Inference

At up to 55B parameters, RT-2 is (by the authors' account) the largest model ever used for direct closed-loop control by over an order of magnitude. It is served from a multi-TPU cloud service queried over the network: the 55B RT-2-PaLI-X runs at **1–3 Hz**, the 5B version at **~5 Hz**.

## Results

Evaluated over ~6,000 trajectories on a 7-DoF mobile manipulator; robot data from RT-1 (13 robots, 17 months, office kitchen).

- **Generalization** to novel objects, backgrounds, and environments: ~2x over the next baselines (RT-1, MOO), ~6x over others. The gains come from transferring visual/semantic concepts out of web-scale pretraining.
- **Emergent capabilities** (symbol understanding, rudimentary reasoning, human recognition): best RT-2-PaLI-X achieves >3x the success rate of the next-best baseline; ~3x better than RT-1 on novel instructions, with no extra robot demonstrations. Examples: placing an object on a specific number/icon, picking the smallest/largest object or the one closest to another.
- **Chain-of-thought reasoning**: a CoT-fine-tuned variant performs multi-stage semantic reasoning, generating a plan *and* an action (e.g., choosing a rock as an improvised hammer, an energy drink for a tired person).

## Limitations

- RT-2 does **not** learn new physical motions — its motor skills stay within the robot-data distribution; it only learns to *deploy* those skills in new ways.
- High compute cost; real-time inference is a bottleneck for high-frequency control (quantization/distillation suggested).
- Depends on a small set of available large VLMs; closed fine-tuning APIs limit who can build VLAs.

## Significance

RT-2 established the VLA paradigm — fold robot actions into a VLM's token vocabulary and let web-scale pretraining transfer into control. It is the direct predecessor to open-source efforts that reproduce and democratize the approach.

## See Also

- [OpenVLA](openvla.md) — an open-source VLA that reproduces and improves on the RT-2 recipe, outperforming the 55B RT-2-X with 7x fewer parameters.
- [UniPi](unipi.md) — the contrasting "video-as-policy" paradigm: instead of emitting actions as text tokens like RT-2, it generates a video plan via diffusion and decodes actions with an inverse-dynamics model.
- [DreamZero / World Action Models](dreamzero-world-action-models.md) — a 2026 WAM that benchmarks directly against RT-2-class VLAs and pinpoints their weakness: VLAs inherit *semantic* priors from VLM pretraining but lack *physical-dynamics* priors, so they fail on novel motions (e.g. "untie the shoelace") where a video-prediction WAM generalizes (>2× task progress).
- [The Transformer Architecture](../deep-learning/transformer-architecture.md) — the shared backbone enabling action tokens to be modeled exactly like language tokens.
- [The Bitter Lesson](../deep-learning/the-bitter-lesson.md) — RT-2 is a vivid instance: a general, web-scale-pretrained model transferring into robotics, rather than hand-engineered robot-specific structure.

---

# 中文版本

# RT-2：视觉-语言-动作模型

> 来源：Brohan 等人（Google DeepMind），2023
> 原始资料：[RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control](../../raw/robotics-vla/2023-07-28-rt-2-vla-web-knowledge-robotic-control.md)

## 概述

RT-2（2023，Google DeepMind）是首次提出 **视觉-语言-动作（Vision-Language-Action, VLA）模型** 这一术语的工作。其核心思想极其简洁：取一个在互联网规模数据上预训练的大型视觉-语言模型（VLM），通过**将动作表示为文本 token**——与模型本来输出语言 token 的方式完全一致——将其微调为输出机器人动作。于是单个端到端模型既能回答视觉问题，又能驱动机器人，把 VLM 在网络规模上习得的泛化能力与语义推理能力迁移到底层机器人控制中。

## 问题

网络规模的 VLM 拥有丰富的语义、推理和视觉理解能力，这些能力对通用机器人极有价值，但有两道鸿沟横亘其间：
- 机器人交互数据比训练 VLM 所用的网络数据小好几个数量级，且短期内无法追平。
- VLM 推理的是语义与文本；而机器人需要的是*具身的底层动作*（例如笛卡尔末端执行器指令）。

以往的方法只把 LLM/VLM 用于高层规划——充当一个状态机，将指令解析为基本动作（primitive），再由独立的底层控制器执行，而这些控制器在训练时并未获得任何网络知识。RT-2 则追问：能否将预训练 VLM **直接**接入底层控制？

## 方法

### 动作即文本 token

RT-2 复用了 RT-1 的动作离散化方案：
- 动作空间：末端执行器的 6 自由度位置 + 旋转位移、夹爪开合程度，以及一个离散的回合终止指令。
- 每个连续维度被均匀离散化为 **256 个桶（bin）**，得到一个 8 维整数动作向量。
- 该向量被序列化为以空格分隔的字符串，例如 `"1 128 91 241 5 101 127"`，并与语言 token 完全同等对待。

输入遵循 VQA 模板：`"Q: what action should the robot take to [task instruction]? A:"`。

### 桶到 token 的映射（两个 VLM 主干）

RT-2 基于现有 VLM 实例化了两个 VLA：
- **RT-2-PaLI-X**（由 5B 和 55B 的 PaLI-X 构建）：1000 以内的整数本就各有独立 token，因此动作桶可直接映射到整数 token。
- **RT-2-PaLM-E**（由 12B 的 PaLM-E 构建）：没有便利的整数 token，于是将使用频率最低的 256 个 token 覆写为动作词表——这是一种*符号微调（symbol tuning）*。

### 协同微调（Co-Fine-Tuning）

训练配方的关键洞见：不在机器人数据上单独微调，而是**将机器人轨迹与原始的网络视觉-语言数据（VQA、图像描述等）一起协同微调**。微调时同时接触抽象的网络概念与底层动作，能产生明显更具泛化性的策略。机器人/网络数据的比例通过上调机器人数据集的采样权重来平衡。

### 输出约束

对于机器人动作提示，解码被约束为只采样合法的动作 token；对于标准的视觉-语言提示，完整的自然语言词表仍然可用。

### 实时推理

RT-2 最大达 55B 参数，据作者称是有史以来用于直接闭环控制的最大模型，超出以往一个数量级以上。它部署在多 TPU 云服务上、通过网络查询：55B 的 RT-2-PaLI-X 运行在 **1–3 Hz**，5B 版本约 **5 Hz**。

## 实验结果

在一台 7 自由度移动机械臂上、约 6,000 条轨迹上评估；机器人数据来自 RT-1（13 台机器人、17 个月、办公室厨房环境）。

- **泛化**到新物体、新背景与新环境：约为次优基线（RT-1、MOO）的 2 倍，约为其他基线的 6 倍。增益来自从网络规模预训练中迁移视觉/语义概念。
- **涌现能力**（符号理解、初步推理、人物识别）：最佳的 RT-2-PaLI-X 取得次优基线 3 倍以上的成功率；在新颖指令上比 RT-1 强约 3 倍，且无需额外的机器人示范。示例：将物体放到指定的数字/图标上、拿起最小/最大的物体或离另一物体最近的物体。
- **思维链（chain-of-thought）推理**：一个经 CoT 微调的变体能进行多阶段语义推理，同时生成一个计划*和*一个动作（例如选一块石头作临时锤子、为疲惫的人选一罐能量饮料）。

## 局限性

- RT-2 **不会**学到新的物理动作——其运动技能仍局限于机器人数据的分布之内；它只是学会以新的方式*调用*这些技能。
- 计算成本高；实时推理在高频控制场景中是瓶颈（建议采用量化/蒸馏）。
- 依赖少数几个可用的大型 VLM；封闭的微调 API 限制了能够构建 VLA 的群体。

## 意义

RT-2 确立了 VLA 范式——将机器人动作纳入 VLM 的 token 词表，让网络规模预训练迁移到控制中。它是后续那些复现并普及该方法的开源工作的直接前身。

## 参见

- [OpenVLA](openvla.md) —— 一个开源 VLA，复现并改进了 RT-2 的配方，以 7 倍更少的参数超越了 55B 的 RT-2-X。
- [UniPi](unipi.md) —— 与之对照的"视频即策略"范式：不像 RT-2 那样以文本 token 形式输出动作，而是通过扩散模型生成一段视频计划，再用逆动力学模型解码出动作。
- [DreamZero / World Action Models](dreamzero-world-action-models.md) —— 一个 2026 年的 WAM，直接对标 RT-2 这类 VLA 并指出其弱点：VLA 从 VLM 预训练中继承*语义*先验，却缺乏*物理动力学*先验，因此在新运动（如"解开鞋带"）上失败，而视频预测型 WAM 能够泛化（任务进度 >2 倍）。
- [The Transformer Architecture](../deep-learning/transformer-architecture.md) —— 共享的主干网络，使动作 token 能够与语言 token 以完全相同的方式建模。
- [The Bitter Lesson](../deep-learning/the-bitter-lesson.md) —— RT-2 是一个生动的例证：用一个通用的、网络规模预训练的模型迁移到机器人领域，而非手工设计机器人专用结构。
