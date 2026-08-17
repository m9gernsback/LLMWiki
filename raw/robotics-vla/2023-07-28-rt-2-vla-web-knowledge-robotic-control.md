# RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control

> Source: https://arxiv.org/abs/2307.15818 (project: https://robotics-transformer2.github.io)
> Collected: 2026-06-29
> Published: 2023-07-28

*English below; 中文版见文末 ([跳转](#中文版本)).*

## Authors

Anthony Brohan, Noah Brown, Justice Carbajal, Yevgen Chebotar, Xi Chen, Krzysztof Choromanski, Tianli Ding, Danny Driess, Avinava Dubey, Chelsea Finn, Pete Florence, Chuyuan Fu, Montse Gonzalez Arenas, Keerthana Gopalakrishnan, Kehang Han, Karol Hausman, Alexander Herzog, Jasmine Hsu, Brian Ichter, Alex Irpan, Nikhil Joshi, Ryan Julian, Dmitry Kalashnikov, Yuheng Kuang, Isabel Leal, Lisa Lee, Tsang-Wei Edward Lee, Sergey Levine, Yao Lu, Henryk Michalewski, Igor Mordatch, Karl Pertsch, Kanishka Rao, Krista Reymann, Michael Ryoo, Grecia Salazar, Pannag Sanketi, Pierre Sermanet, Jaspiar Singh, Anikait Singh, Radu Soricut, Huong Tran, Vincent Vanhoucke, Quan Vuong, Ayzaan Wahid, Stefan Welker, Paul Wohlhart, Jialin Wu, Fei Xia, Ted Xiao, Peng Xu, Sichun Xu, Tianhe Yu, and Brianna Zitkovich.

Google DeepMind. Authors listed in alphabetical order.

## Abstract

We study how vision-language models trained on Internet-scale data can be incorporated directly into end-to-end robotic control to boost generalization and enable emergent semantic reasoning. Our goal is to enable a single end-to-end trained model to both learn to map robot observations to actions and enjoy the benefits of large-scale pretraining on language and vision-language data from the web. To this end, we propose to co-fine-tune state-of-the-art vision-language models on both robotic trajectory data and Internet-scale vision-language tasks, such as visual question answering. In contrast to other approaches, we propose a simple, general recipe to achieve this goal: in order to fit both natural language responses and robotic actions into the same format, we express the actions as text tokens and incorporate them directly into the training set of the model in the same way as natural language tokens. We refer to such category of models as vision-language-action models (VLA) and instantiate an example of such a model, which we call RT-2. Our extensive evaluation (6k evaluation trials) shows that our approach leads to performant robotic policies and enables RT-2 to obtain a range of emergent capabilities from Internet-scale training. This includes significantly improved generalization to novel objects, the ability to interpret commands not present in the robot training data (such as placing an object onto a particular number or icon), and the ability to perform rudimentary reasoning in response to user commands (such as picking up the smallest or largest object, or the one closest to another object). We further show that incorporating chain of thought reasoning allows RT-2 to perform multi-stage semantic reasoning, for example figuring out which object to pick up for use as an improvised hammer (a rock), or which type of drink is best suited for someone who is tired (an energy drink).

## 1. Introduction (key points)

High-capacity models pretrained on broad web-scale datasets provide a powerful platform for many downstream tasks. Such semantic reasoning, problem solving, and visual interpretation capabilities would be useful for generalist robots, but it is unclear how robots should acquire them. The most capable language and vision-language models are trained on billions of web tokens/images — an amount unlikely to be matched with robot data soon. Directly applying such models to robotics is difficult: they reason about semantics and text, whereas robots require grounded low-level actions (e.g., Cartesian end-effector commands). Prior work integrating LLMs/VLMs into robotics generally addresses only "higher level" planning, acting as a state machine that parses commands into primitives executed by separate low-level controllers that do not themselves benefit from Internet-scale knowledge during training.

The paper asks: **can large pretrained vision-language models be integrated directly into low-level robotic control to boost generalization and enable emergent semantic reasoning?** The approach: directly train VLMs designed for open-vocabulary VQA and visual dialogue to output low-level robot actions, alongside solving other Internet-scale vision-language tasks.

## 3. Vision-Language-Action Models

### 3.1 Pre-Trained Vision-Language Models

Two existing VLMs are adapted to act as VLA models: **PaLI-X** and **PaLM-E**. Their VLA versions are referred to as **RT-2-PaLI-X** and **RT-2-PaLM-E**, ranging from billions to tens of billions of parameters.

### 3.2 Robot-Action Fine-tuning

Actions are represented as tokens in the model's output, treated the same way as language tokens. The action encoding follows the discretization of RT-1 (Brohan et al., 2022): the action space is 6-DoF positional and rotational displacement of the end-effector, plus gripper extension level and a discrete episode-termination command. Continuous dimensions are discretized uniformly into 256 bins. A robot action is thus represented as 8 integer numbers, converted into a single string by concatenating action tokens with spaces:

> "terminate Δpos_x Δpos_y Δpos_z Δrot_x Δrot_y Δrot_z gripper_extension"

e.g., "1 128 91 241 5 101 127".

- **PaLI-X**: integers up to 1000 each have a unique token, so action bins map directly to integer tokens.
- **PaLM-E**: lacks this; the 256 least-frequently-used tokens are overwritten to represent the action vocabulary (a form of *symbol tuning*).

Inputs use a standard VQA format: "Q: what action should the robot take to [task instruction]? A:".

**Co-Fine-Tuning.** A key recipe detail: co-fine-tune robotics data *with* the original web data, rather than naïve fine-tuning on robot data only. This leads to more generalizable policies. Robot/web data ratios are balanced by increasing the sampling weight on the robot dataset.

**Output Constraint.** During decoding for robot-action tasks, the output vocabulary is constrained to sample only valid action tokens; the model can still output full natural language on standard vision-language tasks.

### 3.3 Real-Time Inference

The largest model (55B params) is, to the authors' knowledge, the largest ever used for direct closed-loop robotic control by over an order of magnitude. Models are deployed in a multi-TPU cloud service queried over the network. The 55B RT-2-PaLI-X runs at 1–3 Hz; the 5B version at ~5 Hz.

## 4. Experiments

Models evaluated: RT-2-PaLI-X (5B and 55B) and RT-2-PaLM-E (12B). ~6,000 evaluation trajectories on a 7-DoF mobile manipulator. Robot demonstration data from RT-1 (Brohan et al., 2022): collected with 13 robots over 17 months in an office kitchen.

- **Generalization** (unseen objects, backgrounds, environments): RT-2 roughly doubles (~2x) generalization performance over the next baselines (RT-1, MOO) and ~6x over others. The strength of VLAs lies in transferring generalizable visual and semantic concepts from Internet-scale pretraining.
- **Emergent capabilities** (symbol understanding, reasoning, human recognition): best RT-2-PaLI-X achieves more than 3x average success rate over the next-best baseline. ~3x better than RT-1 on novel instructions without additional robotic demonstrations.
- **Chain-of-thought reasoning**: a fine-tuned variant performs multi-stage semantic reasoning (e.g., picking a rock as an improvised hammer; an energy drink for someone tired), generating both a plan and an action.

## 5. Limitations

1. RT-2 does **not** acquire new physical motions; its physical skills remain limited to the distribution seen in robot data — it learns to deploy those skills in new ways. Likely due to insufficient skill diversity in the dataset.
2. High computation cost; real-time inference may become a bottleneck for high-frequency control. Quantization and distillation are suggested directions.
3. Few generally available VLMs exist for building RT-2; the authors hope for more open-sourced models and fine-tuning APIs.

## 6. Conclusions

VLA models can be trained by combining VLM pretraining with robotic data. RT-2-PaLM-E and RT-2-PaLI-X are co-fine-tuned with robotic trajectory data to output robot actions represented as text tokens, yielding performant policies and significantly better generalization plus emergent capabilities inherited from web-scale pretraining. This simple, general approach positions robot learning to improve directly with advances in vision-language models.

---

# 中文版本

# RT-2：视觉-语言-动作模型将网络知识迁移到机器人控制

> 来源：https://arxiv.org/abs/2307.15818（项目主页：https://robotics-transformer2.github.io）
> 收集日期：2026-06-29
> 发表日期：2023-07-28

## 作者

Anthony Brohan、Noah Brown、Justice Carbajal、Yevgen Chebotar、Xi Chen、Krzysztof Choromanski、Tianli Ding、Danny Driess、Avinava Dubey、Chelsea Finn、Pete Florence、Chuyuan Fu、Montse Gonzalez Arenas、Keerthana Gopalakrishnan、Kehang Han、Karol Hausman、Alexander Herzog、Jasmine Hsu、Brian Ichter、Alex Irpan、Nikhil Joshi、Ryan Julian、Dmitry Kalashnikov、Yuheng Kuang、Isabel Leal、Lisa Lee、Tsang-Wei Edward Lee、Sergey Levine、Yao Lu、Henryk Michalewski、Igor Mordatch、Karl Pertsch、Kanishka Rao、Krista Reymann、Michael Ryoo、Grecia Salazar、Pannag Sanketi、Pierre Sermanet、Jaspiar Singh、Anikait Singh、Radu Soricut、Huong Tran、Vincent Vanhoucke、Quan Vuong、Ayzaan Wahid、Stefan Welker、Paul Wohlhart、Jialin Wu、Fei Xia、Ted Xiao、Peng Xu、Sichun Xu、Tianhe Yu、Brianna Zitkovich。

Google DeepMind。作者按字母顺序排列。

## 摘要

我们研究如何将在互联网规模数据上训练的视觉-语言模型直接融入端到端的机器人控制，以提升泛化能力并激发涌现的语义推理。我们的目标是让单个端到端训练的模型既能学会将机器人观测映射为动作，又能享受到在网络语言与视觉-语言数据上大规模预训练的益处。为此，我们提出在机器人轨迹数据和互联网规模的视觉-语言任务（如视觉问答）上**协同微调（co-fine-tune）**最先进的视觉-语言模型。与其他方法不同，我们提出一个简单、通用的实现配方：为了将自然语言回复与机器人动作纳入同一格式，我们把动作表示为文本 token，并以与自然语言 token 完全相同的方式直接纳入模型的训练集。我们将这一类模型称为视觉-语言-动作模型（VLA），并实例化了一个这样的模型，称为 RT-2。我们的大量评估（6,000 次评估试验）表明，该方法能产生高性能的机器人策略，并使 RT-2 从互联网规模训练中获得一系列涌现能力。这包括显著提升对新物体的泛化、解读机器人训练数据中不存在的指令的能力（如将物体放到某个特定数字或图标上），以及对用户指令执行初步推理的能力（如拿起最小或最大的物体，或离另一物体最近的物体）。我们进一步表明，引入思维链推理可使 RT-2 执行多阶段语义推理，例如想清楚该拿起哪个物体充当临时锤子（一块石头），或哪种饮料最适合疲惫的人（一罐能量饮料）。

## 1. 引言（要点）

在广泛的网络规模数据集上预训练的高容量模型，为众多下游任务提供了强大平台。这类语义推理、问题求解和视觉理解能力对通用机器人很有用，但机器人应如何获得这些能力尚不清楚。最强的语言与视觉-语言模型是在数十亿网络 token/图像上训练的——这一数据量短期内难以用机器人数据匹敌。直接将这类模型应用于机器人也很困难：它们推理的是语义与文本，而机器人需要具身的底层动作（如笛卡尔末端执行器指令）。以往将 LLM/VLM 融入机器人的工作通常只处理"高层"规划，充当一个状态机，将指令解析为基本动作，再由独立的底层控制器执行，而这些控制器在训练时并未从互联网规模知识中获益。

本文追问：**能否将大型预训练视觉-语言模型直接融入底层机器人控制，以提升泛化并激发涌现的语义推理？** 方法是：直接训练那些为开放词表 VQA 与视觉对话而设计的 VLM 去输出底层机器人动作，同时仍求解其他互联网规模的视觉-语言任务。

## 3. 视觉-语言-动作模型

### 3.1 预训练的视觉-语言模型

两个现有 VLM 被改造为 VLA 模型：**PaLI-X** 与 **PaLM-E**。它们的 VLA 版本分别称为 **RT-2-PaLI-X** 与 **RT-2-PaLM-E**，参数规模从数十亿到数百亿不等。

### 3.2 机器人动作微调

动作被表示为模型输出中的 token，与语言 token 同等对待。动作编码遵循 RT-1（Brohan 等人，2022）的离散化方案：动作空间为末端执行器的 6 自由度位置与旋转位移，加上夹爪开合程度和一个离散的回合终止指令。连续维度被均匀离散化为 256 个桶。于是机器人动作被表示为 8 个整数，通过用空格连接动作 token 转换为单个字符串：

> "terminate Δpos_x Δpos_y Δpos_z Δrot_x Δrot_y Δrot_z gripper_extension"

例如 "1 128 91 241 5 101 127"。

- **PaLI-X**：1000 以内的整数各有唯一 token，因此动作桶直接映射到整数 token。
- **PaLM-E**：缺乏这一点；将使用频率最低的 256 个 token 覆写以表示动作词表（一种*符号微调*）。

输入采用标准 VQA 格式："Q: what action should the robot take to [task instruction]? A:"。

**协同微调（Co-Fine-Tuning）。** 一个关键的配方细节：将机器人数据与原始网络数据*一起*协同微调，而非仅在机器人数据上朴素微调。这会带来更具泛化性的策略。机器人/网络数据的比例通过提高机器人数据集的采样权重来平衡。

**输出约束。** 在机器人动作任务的解码过程中，输出词表被约束为只采样合法的动作 token；而在标准视觉-语言任务上，模型仍可输出完整的自然语言。

### 3.3 实时推理

最大的模型（55B 参数）据作者所知是有史以来用于直接闭环机器人控制的最大模型，超出以往一个数量级以上。模型部署在多 TPU 云服务上、通过网络查询。55B 的 RT-2-PaLI-X 运行在 1–3 Hz；5B 版本约 5 Hz。

## 4. 实验

评估的模型：RT-2-PaLI-X（5B 与 55B）与 RT-2-PaLM-E（12B）。在一台 7 自由度移动机械臂上约 6,000 条评估轨迹。机器人示范数据来自 RT-1（Brohan 等人，2022）：用 13 台机器人在办公室厨房环境中历时 17 个月采集。

- **泛化**（未见过的物体、背景、环境）：RT-2 的泛化性能约为次优基线（RT-1、MOO）的 2 倍，约为其他基线的 6 倍。VLA 的优势在于从互联网规模预训练中迁移可泛化的视觉与语义概念。
- **涌现能力**（符号理解、推理、人物识别）：最佳的 RT-2-PaLI-X 取得次优基线 3 倍以上的平均成功率。在新颖指令上比 RT-1 强约 3 倍，且无需额外的机器人示范。
- **思维链推理**：一个微调变体可执行多阶段语义推理（如选一块石头作临时锤子；为疲惫的人选一罐能量饮料），同时生成计划与动作。

## 5. 局限性

1. RT-2 **不会**获得新的物理动作；其物理技能仍局限于机器人数据中所见的分布——它只是学会以新的方式调用这些技能。很可能源于数据集中技能多样性不足。
2. 计算成本高；实时推理在高频控制中可能成为瓶颈。建议采用量化与蒸馏方向。
3. 用于构建 RT-2 的、普遍可用的 VLM 很少；作者期望出现更多开源模型与微调 API。

## 6. 结论

VLA 模型可通过将 VLM 预训练与机器人数据结合来训练。RT-2-PaLM-E 与 RT-2-PaLI-X 以机器人轨迹数据协同微调，输出以文本 token 表示的机器人动作，产生高性能策略，以及从网络规模预训练继承而来的显著更优的泛化与涌现能力。这一简单、通用的方法使机器人学习得以随视觉-语言模型的进步而直接受益。
