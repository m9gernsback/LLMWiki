# The Bitter Lesson

> Sources: Rich Sutton, 2019
> Raw: [The Bitter Lesson](../../raw/deep-learning/2019-03-13-the-bitter-lesson.md)
> Updated: 2026-06-26

## Overview

"The Bitter Lesson" is a short, influential 2019 essay by Rich Sutton arguing that, across 70 years of AI research, **general methods that leverage computation ultimately win — by a large margin — over methods that build in human domain knowledge.** The "bitterness" is that this success repeatedly comes at the expense of human-centric approaches that researchers find more intellectually and personally satisfying.

## Core Thesis

The driving force is the generalization of Moore's law: exponentially falling cost per unit of computation. Most research implicitly assumes a *fixed* compute budget — under which encoding human knowledge is one of the few levers for improvement. But over a horizon slightly longer than a single research project, vastly more computation inevitably becomes available, and methods that can simply absorb that compute pull ahead.

The two approaches (human knowledge vs. leveraging computation) are not inherently opposed, but in practice they conflict:
- Time spent engineering domain knowledge is time not spent on general, compute-scalable methods.
- Researchers form psychological commitments to one approach.
- Building in human knowledge tends to complicate methods in ways that make them *worse* at exploiting general computation.

## The Two Scalable Meta-Methods

Sutton identifies exactly two classes of technique that scale arbitrarily with available computation:

- **Search** — bringing massive computation to bear at decision/inference time.
- **Learning** — bringing massive computation to bear by training on large data (e.g., learning a value function via self-play).

These are the levers worth betting on, because they keep improving as compute grows without bound.

## The Historical Pattern

The essay recounts the same arc playing out across domains. In each, human-knowledge methods led early, then were decisively overtaken once search/learning was applied at scale:

| Domain | Human-knowledge approach | Approach that won |
|--------|--------------------------|-------------------|
| Computer chess | Hand-encoded chess structure | Massive deep search (defeated Kasparov, 1997) |
| Computer Go | Human knowledge / game-specific features | Search + self-play learning (~20 years later) |
| Speech recognition | Phonemes, vocal-tract models, word knowledge | Statistical HMMs, then deep learning on huge datasets (from 1970s DARPA competition onward) |
| Computer vision | Edges, generalized cylinders, SIFT features | Convolutional neural networks + invariances |

Sutton distills the recurring observation into four steps:
1. Researchers build knowledge into their agents.
2. This always helps in the short term and is personally satisfying.
3. In the long run it plateaus and even *inhibits* further progress.
4. Breakthroughs eventually arrive from the opposing approach: scaling computation via search and learning.

## Two Takeaways

1. **The power of general-purpose methods** — methods that keep scaling with computation even when compute becomes very great. Search and learning are the prime examples.

2. **The contents of minds are irredeemably complex** — we should stop trying to build in simple human-conceived structure (space, objects, agents, symmetries). Such complexity is part of the arbitrary external world and is endless. Instead we should build in only the **meta-methods that can discover and capture that complexity themselves.** The goal: *AI agents that can discover like we can, not agents that merely contain what we have discovered.* Building in our discoveries only obscures how the discovery process itself could be automated.

## Significance

The essay has become a canonical reference point in the scaling-vs-inductive-bias debate that underlies modern deep learning. It provides the conceptual through-line connecting AlphaGo, large-scale statistical NLP, and the scaling-driven success of architectures like the Transformer.

## See Also

- [The Transformer Architecture](transformer-architecture.md) — a concrete vindication of the bitter lesson: a relatively general, compute-hungry architecture that discarded recurrence/convolution-specific inductive bias and scaled to dominate sequence modeling and LLMs.
- [RT-2](../robotics-vla/rt-2.md), [OpenVLA](../robotics-vla/openvla.md) — robotics' version of the lesson: reusing general web-pretrained vision-language models for control instead of hand-engineering robot-specific structure.

---

# 苦涩的教训（中文版）

> 来源：Rich Sutton, 2019
> 原文：[The Bitter Lesson](../../raw/deep-learning/2019-03-13-the-bitter-lesson.md)
> 更新于：2026-06-26

## 概述

《苦涩的教训》（The Bitter Lesson）是 Rich Sutton 于 2019 年发表的一篇短小却极具影响力的文章。它的核心论点是：纵观 AI 研究 70 年的历史，**利用算力的通用方法最终总会大幅胜出，超越那些把人类领域知识内嵌进系统的方法。** 之所以"苦涩"，是因为这种胜利往往一次又一次地牺牲掉了那些在研究者看来更有智识满足感、更令人欣慰的"以人为中心"的方法。

## 核心论点

背后的驱动力是摩尔定律的广义形式：单位算力的成本呈指数级下降。大多数研究都隐含地假设算力预算是*固定*的——在这个前提下，编码人类知识几乎是为数不多的改进手段之一。但只要把时间跨度拉长到略超过一个研究项目的周期，海量算力就必然会变得唾手可得，而那些能够直接吸收这些算力的方法就会脱颖而出。

这两条路线（人类知识 vs. 利用算力）本质上并不对立，但在实践中却常常冲突：
- 花在工程化领域知识上的时间，就是没有花在通用、可随算力扩展的方法上的时间。
- 研究者会对某一条路线形成心理上的执着。
- 内嵌人类知识往往会使方法变得复杂，反而让它们*更难*利用通用算力。

## 两种可扩展的元方法

Sutton 指出，恰好有两类技术能够随可用算力任意扩展：

- **搜索（Search）**——在决策/推理时投入海量算力。
- **学习（Learning）**——通过在大规模数据上训练投入海量算力（例如通过自我对弈学习价值函数）。

这两者才是值得押注的杠杆，因为随着算力无止境地增长，它们会持续变强。

## 历史规律

文章回顾了同一幕剧情在多个领域反复上演。在每个领域里，人类知识方法早期领先，但一旦搜索/学习被大规模应用，就会被决定性地反超：

| 领域 | 人类知识方法 | 最终胜出的方法 |
|--------|--------------------------|-------------------|
| 计算机国际象棋 | 手工编码的棋类结构 | 大规模深度搜索（1997 年击败卡斯帕罗夫） |
| 计算机围棋 | 人类知识 / 游戏专用特征 | 搜索 + 自我对弈学习（约 20 年后） |
| 语音识别 | 音素、声道模型、词汇知识 | 统计 HMM，随后是在海量数据上的深度学习（自 1970 年代 DARPA 竞赛起） |
| 计算机视觉 | 边缘、广义柱体、SIFT 特征 | 卷积神经网络 + 不变性 |

Sutton 把这一反复出现的现象提炼为四步：
1. 研究者把知识内嵌进他们的智能体。
2. 这在短期内总是有帮助，并带来个人成就感。
3. 长期来看它会进入平台期，甚至*阻碍*进一步的进展。
4. 突破最终来自对立的路线：通过搜索与学习扩展算力。

## 两点结论

1. **通用方法的力量**——那些即便在算力变得极其庞大时仍能持续随之扩展的方法。搜索与学习正是典范。

2. **心智的内容是不可救药地复杂的**——我们应当停止尝试内嵌由人类构想出的简单结构（空间、物体、智能体、对称性）。这种复杂性是任意外部世界的一部分，永无尽头。相反，我们只应内嵌那些**能够自行发现并捕捉这种复杂性的元方法。** 目标是：*打造能像我们一样去发现的 AI，而非仅仅装载我们已发现内容的 AI。* 内嵌我们的发现只会掩盖发现过程本身如何被自动化。

## 意义

这篇文章已成为"扩展（scaling）vs. 归纳偏置（inductive bias）"这一争论的标志性参照点，而这一争论正是现代深度学习的底层主线。它提供了一条贯穿 AlphaGo、大规模统计 NLP，以及以 Transformer 为代表的架构因扩展而成功的概念脉络。

## 参见

- [The Transformer Architecture](transformer-architecture.md) —— 苦涩教训的一个具体印证：一种相对通用、算力饥渴的架构，抛弃了循环/卷积特有的归纳偏置，并通过扩展主导了序列建模与 LLM。
- [RT-2](../robotics-vla/rt-2.md)、[OpenVLA](../robotics-vla/openvla.md) —— 机器人领域的版本：复用通用的网络预训练视觉-语言模型来做控制，而非手工设计机器人专用结构。
