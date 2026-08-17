# OpenVLA: An Open-Source Vision-Language-Action Model

> Source: https://arxiv.org/abs/2406.09246 (project: https://openvla.github.io)
> Collected: 2026-06-29
> Published: 2024-06-13

*English below; 中文版见文末 ([跳转](#中文版本)).*

## Authors

Moo Jin Kim*, Karl Pertsch*, Siddharth Karamcheti*, Ted Xiao, Ashwin Balakrishna, Suraj Nair, Rafael Rafailov, Ethan Foster, Grace Lam, Pannag Sanketi, Quan Vuong, Thomas Kollar, Benjamin Burchfiel, Russ Tedrake, Dorsa Sadigh, Sergey Levine, Percy Liang, Chelsea Finn.

*Equal contribution. Affiliations: Stanford University, UC Berkeley, Toyota Research Institute, Google DeepMind, Physical Intelligence, MIT.

## Abstract

Large policies pretrained on a combination of Internet-scale vision-language data and diverse robot demonstrations have the potential to change how we teach robots new skills: rather than training new behaviors from scratch, we can fine-tune such vision-language-action (VLA) models to obtain robust, generalizable policies for visuomotor control. Yet, widespread adoption of VLAs for robotics has been challenging as 1) existing VLAs are largely closed and inaccessible to the public, and 2) prior work fails to explore methods for efficiently fine-tuning VLAs for new tasks, a key component for adoption. Addressing these challenges, we introduce OpenVLA, a 7B-parameter open-source VLA trained on a diverse collection of 970k real-world robot demonstrations. OpenVLA builds on a Llama 2 language model combined with a visual encoder that fuses pretrained features from DINOv2 and SigLIP. As a product of the added data diversity and new model components, OpenVLA demonstrates strong results for generalist manipulation, outperforming closed models such as RT-2-X (55B) by 16.5% in absolute task success rate across 29 tasks and multiple robot embodiments, with 7x fewer parameters. We further show that we can effectively fine-tune OpenVLA for new settings, with especially strong generalization results in multi-task environments involving multiple objects and strong language grounding abilities, and outperform expressive from-scratch imitation learning methods such as Diffusion Policy by 20.4%. We also explore compute efficiency; as a separate contribution, we show that OpenVLA can be fine-tuned on consumer GPUs via modern low-rank adaptation methods and served efficiently via quantization without a hit to downstream success rate. Finally, we release model checkpoints, fine-tuning notebooks, and our PyTorch codebase with built-in support for training VLAs at scale on Open X-Embodiment datasets.

## 1. Introduction (key points)

Learned manipulation policies generalize poorly beyond their training data. Foundation models (CLIP, SigLIP, Llama 2) generalize well thanks to Internet-scale pretraining. VLAs directly fine-tune VLMs to produce robot actions; RT-2 demonstrated strong robustness and generalization, setting a new standard. But existing VLAs are (1) **closed** — limited visibility into architecture, training, and data, and (2) lack **best practices for efficient fine-tuning/deployment**, especially on commodity hardware. OpenVLA addresses both: a fully open 7B VLA establishing a new SOTA for generalist manipulation, plus the first study of parameter-efficient fine-tuning and quantization for VLAs.

## 3. The OpenVLA Model

### 3.1 VLM Backbone — Prismatic-7B

OpenVLA builds on the **Prismatic-7B** VLM:
- 600M-parameter **two-part visual encoder**: input patches pass separately through **SigLIP** and **DINOv2**, and the feature vectors are concatenated channel-wise. Adding DINOv2 features improves spatial reasoning (helpful for control).
- A 2-layer MLP **projector** mapping visual features into the language embedding space.
- A 7B-parameter **Llama 2** language backbone.

### 3.2 Training Procedure

Action prediction is cast as a vision-language task: an input image + natural-language instruction maps to a string of predicted robot actions.
- Each action dimension is discretized into **256 bins**; bin width uniformly divides the interval between the **1st and 99th quantile** of training actions (using quantiles rather than min-max ignores outliers that would coarsen granularity — an improvement over RT-2).
- The Llama tokenizer reserves only 100 special tokens (too few), so the **256 least-used tokens** in the vocabulary are overwritten as action tokens (following RT-2's approach).
- Trained with next-token prediction, cross-entropy loss on **predicted action tokens only**.

### 3.3 Training Data

Built from the **Open X-Embodiment (OpenX)** dataset (70+ robot datasets, 2M+ trajectories). Curated for (1) a coherent input/output space — restricted to manipulation datasets with ≥1 third-person camera and single-arm end-effector control; and (2) a balanced mix of embodiments/tasks/scenes — using Octo's data-mixture weights. Final training set: **970k trajectories**. DROID was added at 10% weight but dropped for the final third of training (action-token accuracy stayed low).

### 3.4 Key Design Decisions

- **VLM backbone**: Prismatic outperformed LLaVA (by ~10%) and IDEFICS-1, attributed to the fused SigLIP-DINOv2 spatial reasoning, plus a modular codebase.
- **Image resolution**: 224×224 and 384×384 performed identically, but 384 took 3x longer — so 224×224 was used.
- **Fine-tuning the vision encoder**: unlike standard VLM training (where freezing helps), **fine-tuning the vision encoder was crucial** for VLA performance (better fine-grained spatial detail).
- **Training epochs**: VLAs need far more passes than typical 1–2 VLM epochs; performance rose until train action-token accuracy passed 95%. Final run: **27 epochs**.
- **Learning rate**: fixed 2e-5, no warmup.

### 3.5 Infrastructure

Trained on **64 A100 GPUs for 14 days** (~21,500 A100-hours), batch size 2048. Inference: 15 GB GPU memory in bfloat16.

## 5. Results

- **Out-of-the-box generalist manipulation**: OpenVLA outperforms the 55B RT-2-X by **16.5% absolute** success across 29 tasks (WidowX, Google Robot) — with **7x fewer parameters**. (OpenVLA used 970k trajectories vs. 350k for RT-2-X, with more careful data cleaning.)
- **Fine-tuning to new setups** (Franka arms, 5Hz & 15Hz): OpenVLA is the only method achieving ≥50% success across all tested tasks; outperforms from-scratch Diffusion Policy by 20.4% on language-grounding tasks. Diffusion Policy still wins on narrow, highly dexterous single-instruction tasks (smoother trajectories).
- **Parameter-efficient fine-tuning**: **LoRA (rank 32)** matches full fine-tuning (68.2% vs. 69.7%) while training only **1.4%** of parameters — fine-tune a new task in 10–15h on a **single A100** (8x compute reduction). LoRA rank had negligible effect.
- **Quantization**: **4-bit** inference matches bfloat16 success (71.9% vs. 71.3%) at <half the memory (7.0 GB vs. 16.8 GB) and runs at 3Hz on an A5000. 8-bit slowed inference (overhead) and hurt success due to changed control dynamics.

## 6. Discussion and Limitations

- Only supports **single-image** observations (no multi-image, proprioception, or history yet).
- Inference throughput too low for high-frequency control (e.g., 50Hz ALOHA, bi-manual dexterous tasks); action chunking / speculative decoding suggested.
- Reliability still <90% on tested tasks.
- Many VLA design questions remain underexplored (effect of base VLM size, value of co-training on web data, etc.).

OpenVLA is released fully open: checkpoints, fine-tuning notebooks, and a PyTorch codebase with built-in OpenX training support and HuggingFace integration.

---

# 中文版本

# OpenVLA：一个开源的视觉-语言-动作模型

> 来源：https://arxiv.org/abs/2406.09246（项目主页：https://openvla.github.io）
> 收集日期：2026-06-29
> 发表日期：2024-06-13

## 作者

Moo Jin Kim*、Karl Pertsch*、Siddharth Karamcheti*、Ted Xiao、Ashwin Balakrishna、Suraj Nair、Rafael Rafailov、Ethan Foster、Grace Lam、Pannag Sanketi、Quan Vuong、Thomas Kollar、Benjamin Burchfiel、Russ Tedrake、Dorsa Sadigh、Sergey Levine、Percy Liang、Chelsea Finn。

*共同贡献。所属机构：斯坦福大学、UC Berkeley、丰田研究院（TRI）、Google DeepMind、Physical Intelligence、MIT。

## 摘要

在互联网规模视觉-语言数据与多样化机器人示范的组合上预训练的大型策略，有潜力改变我们教机器人新技能的方式：与其从零训练新行为，不如微调这类视觉-语言-动作（VLA）模型，以获得鲁棒、可泛化的视觉运动控制策略。然而，VLA 在机器人领域的广泛采用一直面临挑战，因为 1）现有 VLA 大多封闭、公众难以获取，2）以往工作未能探索为新任务高效微调 VLA 的方法，而这是落地采用的关键一环。针对这些挑战，我们推出 OpenVLA：一个 70 亿参数的开源 VLA，在多样化的 97 万条真实世界机器人示范上训练。OpenVLA 建立在一个 Llama 2 语言模型之上，并结合了一个融合 DINOv2 与 SigLIP 预训练特征的视觉编码器。得益于增加的数据多样性与新的模型组件，OpenVLA 在通用操作上表现强劲，在 29 个任务、多种机器人具身上以绝对任务成功率高出 RT-2-X（55B）等封闭模型 16.5%，而参数量少 7 倍。我们进一步表明可以有效地为新场景微调 OpenVLA，在涉及多物体、需要强语言落地能力的多任务环境中泛化结果尤其出色，并以 20.4% 的优势超越了 Diffusion Policy 等富有表现力的从零模仿学习方法。我们还探讨了计算效率；作为一项独立贡献，我们表明 OpenVLA 可通过现代低秩适配方法在消费级 GPU 上微调，并通过量化高效部署而不损害下游成功率。最后，我们开源了模型检查点、微调 notebook，以及内置支持在 Open X-Embodiment 数据集上大规模训练 VLA 的 PyTorch 代码库。

## 1. 引言（要点）

学习到的操作策略在训练数据之外泛化很差。基础模型（CLIP、SigLIP、Llama 2）凭借互联网规模预训练泛化良好。VLA 直接微调 VLM 来产生机器人动作；RT-2 展示了强大的鲁棒性与泛化，树立了新标准。但现有 VLA：1）**封闭**——对架构、训练与数据的可见性有限，2）缺乏**高效微调/部署的最佳实践**，尤其是在消费级硬件上。OpenVLA 同时解决两者：一个完全开放的 7B VLA，为通用操作树立新的 SOTA，并首次研究了面向 VLA 的参数高效微调与量化。

## 3. OpenVLA 模型

### 3.1 VLM 主干——Prismatic-7B

OpenVLA 建立在 **Prismatic-7B** VLM 之上：
- 6 亿参数的**双路视觉编码器**：输入图像块分别通过 **SigLIP** 与 **DINOv2**，特征向量按通道拼接。加入 DINOv2 特征改善了空间推理（对控制有帮助）。
- 一个 2 层 MLP **投影器**，将视觉特征映射到语言嵌入空间。
- 一个 70 亿参数的 **Llama 2** 语言主干。

### 3.2 训练流程

动作预测被表述为一个视觉-语言任务：输入图像 + 自然语言指令映射为一串预测的机器人动作。
- 每个动作维度被离散化为 **256 个桶**；桶宽均匀划分训练动作的**第 1 到第 99 百分位**区间（用分位数而非最小-最大值可剔除会使粒度变粗的离群值——相对 RT-2 的一项改进）。
- Llama 分词器只保留 100 个特殊 token（太少），因此将词表中使用频率最低的 **256 个 token** 覆写为动作 token（沿用 RT-2 的做法）。
- 以下一个 token 预测训练，仅在**预测的动作 token** 上计算交叉熵损失。

### 3.3 训练数据

基于 **Open X-Embodiment（OpenX）** 数据集（70+ 机器人数据集、200 万+ 轨迹）构建。经过筛选以保证（1）一致的输入/输出空间——限定为带至少 1 个第三人称相机、单臂末端执行器控制的操作类数据集；以及（2）具身/任务/场景的均衡混合——使用 Octo 的数据混合权重。最终训练集：**97 万条轨迹**。DROID 曾以 10% 权重加入，但在训练的最后三分之一被移除（动作 token 准确率始终偏低）。

### 3.4 关键设计决策

- **VLM 主干**：Prismatic 优于 LLaVA（约 +10%）与 IDEFICS-1，归因于融合 SigLIP-DINOv2 的空间推理，以及模块化代码库。
- **图像分辨率**：224×224 与 384×384 性能相同，但 384 慢 3 倍——故采用 224×224。
- **微调视觉编码器**：与标准 VLM 训练（冻结更好）不同，**微调视觉编码器对 VLA 性能至关重要**（更好的细粒度空间细节）。
- **训练轮次**：VLA 需要远多于典型 1–2 轮的迭代；性能持续上升直到训练动作 token 准确率超过 95%。最终运行：**27 轮**。
- **学习率**：固定 2e-5，不做 warmup。

### 3.5 基础设施

在 **64 张 A100 上训练 14 天**（约 21,500 A100 小时），批大小 2048。推理：bfloat16 下占用 15 GB GPU 显存。

## 5. 实验结果

- **开箱即用的通用操作**：OpenVLA 在 29 个任务（WidowX、Google Robot）上以 **16.5% 的绝对成功率** 优势超越 55B 的 RT-2-X——且参数量少 **7 倍**。（OpenVLA 用了 97 万条轨迹，而 RT-2-X 为 35 万条，且数据清洗更细致。）
- **微调到新场景**（Franka 机械臂，5Hz 与 15Hz）：OpenVLA 是唯一在所有测试任务上达到 ≥50% 成功率的方法；在语言落地任务上以 20.4% 的优势超越从零训练的 Diffusion Policy。在狭窄、高灵巧度的单指令任务上，Diffusion Policy 仍胜出（轨迹更平滑）。
- **参数高效微调**：**LoRA（秩 32）** 匹敌全量微调（68.2% vs. 69.7%），却只训练 **1.4%** 的参数——在**单张 A100** 上 10–15 小时完成一个新任务（计算量减少 8 倍）。LoRA 秩的影响可忽略。
- **量化**：**4-bit** 推理匹敌 bfloat16 成功率（71.9% vs. 71.3%），显存不到一半（7.0 GB vs. 16.8 GB），在 A5000 上以 3Hz 运行。8-bit 因开销而拖慢推理，并因控制动力学改变而损害成功率。

## 6. 讨论与局限性

- 仅支持**单图像**观测（尚不支持多图像、本体感受或历史）。
- 推理吞吐过低，无法支持高频控制（如 50Hz 的 ALOHA、双臂灵巧任务）；建议采用动作分块 / 推测解码。
- 在测试任务上可靠性仍 <90%。
- 许多 VLA 设计问题仍待探索（基础 VLM 规模的影响、在网络数据上协同训练的价值等）。

OpenVLA 完全开源发布：检查点、微调 notebook，以及一个内置 OpenX 训练支持并集成 HuggingFace 的 PyTorch 代码库。
