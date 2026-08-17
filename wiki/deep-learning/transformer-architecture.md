# The Transformer Architecture

> Sources: Vaswani et al., 2017
> Raw: [Attention Is All You Need](../../raw/deep-learning/2017-06-12-attention-is-all-you-need.md)
> Updated: 2026-05-14

## Overview

The Transformer is a sequence transduction architecture introduced in 2017 that relies entirely on attention mechanisms, dispensing with recurrence and convolutions. It uses stacked self-attention and point-wise feed-forward layers in an encoder-decoder structure. The design enables significantly more parallelization than recurrent models and achieves state-of-the-art results on machine translation while training in a fraction of the time. It has since become the foundational architecture for virtually all large language models.

## Motivation

Recurrent models process sequences step-by-step, generating hidden state h_t as a function of h_{t-1} and the input at position t. This sequential dependency prevents parallelization within training examples and becomes a bottleneck at longer sequence lengths. Convolutional approaches (ByteNet, ConvS2S) compute in parallel but require O(n) or O(log n) operations to relate distant positions. The Transformer reduces this to O(1) operations via self-attention, at the cost of reduced effective resolution from averaging attention-weighted positions — an effect counteracted by Multi-Head Attention.

## Architecture

The model follows an encoder-decoder structure, with both components built from stacks of N = 6 identical layers.

### Encoder

Each encoder layer contains two sub-layers:
1. **Multi-head self-attention** mechanism
2. **Position-wise feed-forward network**

Each sub-layer is wrapped with a residual connection and layer normalization: LayerNorm(x + Sublayer(x)). All sub-layers and embedding layers produce outputs of dimension d_model = 512.

### Decoder

Each decoder layer has three sub-layers:
1. **Masked multi-head self-attention** — prevents positions from attending to subsequent positions, preserving the auto-regressive property by masking out illegal connections (setting them to -∞ before softmax)
2. **Encoder-decoder attention** — queries come from the previous decoder layer; keys and values come from the encoder output, allowing every decoder position to attend over the full input sequence
3. **Position-wise feed-forward network**

Residual connections and layer normalization are applied around each sub-layer, identical to the encoder.

## Attention Mechanisms

### Scaled Dot-Product Attention

The core attention computation maps queries (Q), keys (K), and values (V) to an output:

> Attention(Q, K, V) = softmax(QK^T / √d_k) V

The scaling factor 1/√d_k prevents dot products from growing large in magnitude for large d_k, which would push the softmax into regions with extremely small gradients. This is preferred over additive attention because dot-product attention can leverage highly optimized matrix multiplication.

### Multi-Head Attention

Rather than performing a single attention function, queries, keys, and values are linearly projected h times with different learned projections, attention is computed in parallel on each, and results are concatenated and projected:

> MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O
> where head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)

The paper uses h = 8 heads with d_k = d_v = d_model / h = 64, keeping total computational cost similar to single-head full-dimensional attention while allowing the model to jointly attend to information from different representation subspaces.

Three applications in the Transformer:
- **Encoder self-attention** — all Q, K, V from the previous encoder layer; each position attends to all positions
- **Decoder masked self-attention** — each position attends to all positions up to and including itself
- **Encoder-decoder attention** — Q from decoder, K and V from encoder output

## Position-wise Feed-Forward Networks

Applied to each position separately and identically — two linear transformations with ReLU:

> FFN(x) = max(0, xW_1 + b_1)W_2 + b_2

Input/output dimension is d_model = 512; inner layer dimension is d_ff = 2048.

## Positional Encoding

Since the model has no recurrence or convolution, positional information is injected by adding sinusoidal encodings to input embeddings:

> PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
> PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

The wavelengths form a geometric progression from 2π to 10000·2π. This allows the model to learn to attend by relative positions, since PE(pos+k) can be represented as a linear function of PE(pos). Learned positional embeddings yielded nearly identical results, but sinusoidal encodings were chosen for potential extrapolation to longer sequences.

## Embeddings and Weight Sharing

Learned embeddings convert input/output tokens to vectors of dimension d_model. The same weight matrix is shared between the input embedding layer, the output embedding layer, and the pre-softmax linear transformation. Embedding weights are multiplied by √d_model.

## Training

### Data
- **English-German:** WMT 2014, ~4.5M sentence pairs, byte-pair encoding, shared vocabulary of ~37K tokens
- **English-French:** WMT 2014, 36M sentences, 32K word-piece vocabulary

### Hardware and Schedule
- Base model: 8 NVIDIA P100 GPUs, ~0.4s/step, 100K steps (12 hours)
- Big model: 8 NVIDIA P100 GPUs, ~1.0s/step, 300K steps (3.5 days)

### Optimizer
Adam with β1 = 0.9, β2 = 0.98, ε = 10^-9. Learning rate schedule with linear warmup over 4,000 steps followed by inverse square root decay:

> lrate = d_model^(-0.5) · min(step_num^(-0.5), step_num · warmup_steps^(-1.5))

### Regularization
- **Residual dropout** (P_drop = 0.1): applied to each sub-layer output before residual addition, and to the sum of embeddings and positional encodings
- **Label smoothing** (ε_ls = 0.1): hurts perplexity but improves accuracy and BLEU

## Model Configurations

| Parameter | Base | Big |
|-----------|------|-----|
| d_model | 512 | 1024 |
| d_ff | 2048 | 4096 |
| h (heads) | 8 | 16 |
| d_k = d_v | 64 | 64 |
| N (layers) | 6 | 6 |
| P_drop | 0.1 | 0.3 |
| Parameters | 65M | 213M |

## Results

### Machine Translation
- **English-to-German (WMT 2014):** 28.4 BLEU — surpasses all prior models including ensembles by over 2.0 BLEU
- **English-to-French (WMT 2014):** 41.0 BLEU (single model SOTA), at less than 1/4 the training cost of the previous best

### Ablation Findings
- Both too few and too many attention heads hurt quality; single-head attention is 0.9 BLEU worse
- Reducing attention key size d_k hurts quality, suggesting dot product compatibility benefits from higher dimensions
- Bigger models perform better; dropout is critical to prevent overfitting
- Learned vs. sinusoidal positional encodings yield nearly identical results

### English Constituency Parsing
The Transformer generalizes well beyond translation. Even with limited training data (~40K sentences from WSJ), a 4-layer model with d_model = 1024 achieves results competitive with domain-specific architectures like RNN Grammar.

## See Also

- [PagedAttention and vLLM](../llm-serving/pagedattention-and-vllm.md)
- [The Bitter Lesson](the-bitter-lesson.md) — the Transformer exemplifies its thesis: a general, compute-scalable method outperforming architectures with more built-in inductive bias
- [RT-2](../robotics-vla/rt-2.md), [OpenVLA](../robotics-vla/openvla.md) — Vision-Language-Action models that fold robot actions into the Transformer's token vocabulary, modeling them exactly like language

---

# Transformer 架构（中文版）

> 来源：Vaswani et al., 2017
> 原文：[Attention Is All You Need](../../raw/deep-learning/2017-06-12-attention-is-all-you-need.md)
> 更新日期：2026-05-14

## 概述

Transformer 是 2017 年提出的一种序列转换架构，完全依赖注意力机制，摒弃了循环和卷积结构。它在编码器-解码器框架中堆叠自注意力层和逐位置前馈层。该设计相比循环模型实现了显著更高的并行化，在机器翻译任务上达到了当时的最优水平，且训练时间仅为以往模型的一小部分。此后，它成为几乎所有大语言模型的基础架构。

## 动机

循环模型逐步处理序列，将隐藏状态 h_t 表示为 h_{t-1} 和位置 t 输入的函数。这种顺序依赖关系阻碍了训练样本内部的并行化，并在序列较长时成为瓶颈。卷积方法（ByteNet、ConvS2S）可以并行计算，但关联远距离位置需要 O(n) 或 O(log n) 次操作。Transformer 通过自注意力将其降低到 O(1) 次操作，代价是注意力加权平均带来的有效分辨率下降——这一影响通过多头注意力得到弥补。

## 架构

模型采用编码器-解码器结构，两个组件均由 N = 6 个相同层堆叠而成。

### 编码器

每个编码器层包含两个子层：
1. **多头自注意力**机制
2. **逐位置前馈网络**

每个子层都包裹有残差连接和层归一化：LayerNorm(x + Sublayer(x))。所有子层和嵌入层的输出维度均为 d_model = 512。

### 解码器

每个解码器层有三个子层：
1. **带掩码的多头自注意力**——防止某个位置关注其后续位置，通过将非法连接屏蔽（在 softmax 之前置为 -∞）来保持自回归特性
2. **编码器-解码器注意力**——查询来自前一个解码器层；键和值来自编码器输出，使每个解码器位置都能关注整个输入序列
3. **逐位置前馈网络**

每个子层周围都应用残差连接和层归一化，与编码器相同。

## 注意力机制

### 缩放点积注意力

核心注意力计算将查询（Q）、键（K）、值（V）映射为输出：

> Attention(Q, K, V) = softmax(QK^T / √d_k) V

缩放因子 1/√d_k 防止点积在 d_k 较大时数值过大，否则会将 softmax 推入梯度极小的区域。相比加性注意力，这种方式更受青睐，因为点积注意力可以利用高度优化的矩阵乘法。

### 多头注意力

不执行单一注意力函数，而是将查询、键、值用不同的学习投影并行投影 h 次，在每个上并行计算注意力，然后将结果拼接并投影：

> MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O
> 其中 head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)

论文使用 h = 8 个头，d_k = d_v = d_model / h = 64，在保持总计算成本与单头全维度注意力相近的同时，让模型能够联合关注来自不同表示子空间的信息。

Transformer 中的三种应用：
- **编码器自注意力**——所有 Q、K、V 来自前一个编码器层；每个位置关注所有位置
- **解码器带掩码自注意力**——每个位置关注包括自身在内的所有前序位置
- **编码器-解码器注意力**——Q 来自解码器，K 和 V 来自编码器输出

## 逐位置前馈网络

对每个位置分别且相同地应用——两个带 ReLU 的线性变换：

> FFN(x) = max(0, xW_1 + b_1)W_2 + b_2

输入/输出维度为 d_model = 512；内层维度为 d_ff = 2048。

## 位置编码

由于模型没有循环或卷积结构，位置信息通过将正弦位置编码加到输入嵌入中来注入：

> PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
> PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

波长从 2π 到 10000·2π 构成等比数列。这使模型能够学会按相对位置进行关注，因为 PE(pos+k) 可以表示为 PE(pos) 的线性函数。学习式位置嵌入产生的结果几乎相同，但选择正弦编码是为了能够外推到更长的序列。

## 嵌入与权重共享

学习式嵌入将输入/输出 token 转换为维度为 d_model 的向量。同一权重矩阵在输入嵌入层、输出嵌入层和 softmax 前的线性变换之间共享。嵌入权重乘以 √d_model。

## 训练

### 数据
- **英语-德语：** WMT 2014，约 450 万句对，字节对编码，共享词表约 37K token
- **英语-法语：** WMT 2014，3600 万句，32K 词片词表

### 硬件与计划
- 基础模型：8 块 NVIDIA P100 GPU，约 0.4 秒/步，10 万步（12 小时）
- 大模型：8 块 NVIDIA P100 GPU，约 1.0 秒/步，30 万步（3.5 天）

### 优化器
Adam，β1 = 0.9，β2 = 0.98，ε = 10^-9。学习率计划在 4000 步内线性预热，随后按逆平方根衰减：

> lrate = d_model^(-0.5) · min(step_num^(-0.5), step_num · warmup_steps^(-1.5))

### 正则化
- **残差 dropout**（P_drop = 0.1）：应用于每个子层输出在残差相加之前，以及嵌入与位置编码之和
- **标签平滑**（ε_ls = 0.1）：损害困惑度，但提升准确率和 BLEU

## 模型配置

| 参数 | 基础 | 大 |
|-----------|------|-----|
| d_model | 512 | 1024 |
| d_ff | 2048 | 4096 |
| h（头数） | 8 | 16 |
| d_k = d_v | 64 | 64 |
| N（层数） | 6 | 6 |
| P_drop | 0.1 | 0.3 |
| 参数量 | 65M | 213M |

## 结果

### 机器翻译
- **英译德（WMT 2014）：** 28.4 BLEU——超越所有先前模型（含集成模型）2.0 BLEU 以上
- **英译法（WMT 2014）：** 41.0 BLEU（单模型 SOTA），训练成本不到先前最佳的 1/4

### 消融发现
- 注意力头过少和过多都会损害质量；单头注意力差 0.9 BLEU
- 减小注意力键的维度 d_k 会损害质量，表明点积兼容性受益于更高维度
- 更大的模型表现更好；dropout 对防止过拟合至关重要
- 学习式与正弦式位置编码产生的结果几乎相同

### 英语成分句法分析
Transformer 在翻译之外也有良好的泛化能力。即使训练数据有限（来自 WSJ 的约 4 万句），一个 d_model = 1024 的 4 层模型也能取得与 RNN Grammar 等领域专用架构相当的结果。

## 参见

- [PagedAttention 与 vLLM](../llm-serving/pagedattention-and-vllm.md)
- [苦涩的教训](the-bitter-lesson.md)——Transformer 印证了其论点：一种通用的、可随算力扩展的方法胜过内置更多归纳偏置的架构
- [RT-2](../robotics-vla/rt-2.md)、[OpenVLA](../robotics-vla/openvla.md)——视觉-语言-动作模型，将机器人动作纳入 Transformer 的 token 词表，像处理语言一样建模
