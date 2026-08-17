# PagedAttention and vLLM

> Sources: Kwon et al., 2023
> Raw: [Efficient Memory Management for Large Language Model Serving with PagedAttention](../../raw/llm-serving/2023-09-12-pagedattention-vllm.md)
> Updated: 2026-05-14

## Overview

PagedAttention is an attention algorithm that applies operating system virtual memory and paging concepts to the management of KV caches during LLM inference. Built on top of it, vLLM is a serving engine that achieves near-zero memory waste and flexible KV cache sharing across requests. Together they deliver 2–4× throughput improvements over prior systems like FasterTransformer and Orca, with the greatest gains on longer sequences, larger models, and complex decoding algorithms such as beam search.

## The KV Cache Memory Problem

Transformer-based LLMs generate tokens autoregressively. Each step attends to all previous tokens' key and value vectors, which are cached to avoid recomputation. For a model with L layers, h attention heads, and head dimension d, each token adds 2 × L × h × d elements to the KV cache. At scale, this is enormous: a single 13B-parameter sequence of 2048 tokens occupies ~800 MB; a 175B model sequence takes ~3.2 GB.

Existing serving systems allocate contiguous memory for each request's KV cache. Since output length is unknown in advance, this creates three types of waste:

- **Reserved waste** — memory reserved for future tokens that may never be generated
- **Internal fragmentation** — over-allocation within fixed-size chunks
- **External fragmentation** — unusable gaps between allocated chunks

Measurements on existing systems show only 20–38% of KV cache memory is actually used for storing tokens. The rest is wasted, directly limiting batch size and throughput.

## PagedAttention Algorithm

Inspired by virtual memory paging, PagedAttention divides the KV cache into fixed-size **blocks** (analogous to OS pages), typically storing 16 tokens each. A sequence's cache is a series of **logical blocks** mapped to **physical blocks** through a **block table** (analogous to a page table).

Key properties:
- Blocks need not be physically contiguous — eliminates external fragmentation
- New blocks are allocated only when needed (on-demand, as tokens are generated)
- Only the last block of a sequence can be partially filled — total waste bounded to under 4%
- The modified attention kernel takes block tables as input and gathers K/V vectors from non-contiguous blocks with minimal overhead

## vLLM System Architecture

### Centralized Scheduler + Distributed Workers

- **CPU scheduler** — manages block tables, decides which sequences to process, handles preemption
- **GPU workers** — execute the model using the PagedAttention kernel
- Block allocator maintains a free-block pool with O(1) allocation/deallocation and reference counting for shared blocks

### KV Cache Sharing via Copy-on-Write

PagedAttention enables memory sharing through copy-on-write semantics:

- **Parallel sampling** — multiple outputs from one prompt share the prompt's KV cache blocks; new blocks allocated only when sequences diverge. Achieves 6.1–6.3× memory savings.
- **Beam search** — candidate beams share prefix blocks; pruned beams free their unique blocks; surviving beams that modify shared blocks trigger copy-on-write. Reduces memory usage by up to 55%.
- **Shared prefix** — different requests with the same system prompt or few-shot examples automatically share KV cache for common prefixes.

### Scheduling and Preemption

vLLM uses first-come-first-served scheduling with iteration-level decisions (inherited from Orca's approach). When memory runs low:
1. Existing sequences are prioritized over new arrivals
2. Most recently arrived sequences are preempted first
3. Two preemption strategies: **swapping** (blocks moved to CPU memory) or **recomputation** (blocks discarded and recomputed later)
4. Preemption operates at block granularity, enabling partial preemption

### Distributed Execution

For models too large for one GPU, vLLM supports Megatron-LM-style tensor parallelism. The KV cache is partitioned across GPUs (each stores a subset of attention heads). The centralized scheduler broadcasts block tables to all workers.

## Two Phases of LLM Inference

- **Prefill phase** — processes the entire prompt in parallel, computing the initial KV cache. Compute-bound.
- **Decode phase** — generates tokens one at a time, each step reading the full KV cache. Memory-bandwidth-bound, making memory efficiency the critical bottleneck.

## Evaluation Results

Evaluated on OPT (13B, 66B, 175B) and LLaMA (13B), compared against FasterTransformer and Orca.

| Workload | Model | Throughput vs. FasterTransformer | Throughput vs. Orca |
|----------|-------|--------------------------------|---------------------|
| ShareGPT (conversational) | OPT-13B | 2× | 2.2× |
| ShareGPT (long sequences) | OPT-175B | 2.3× | 3.5× |
| Alpaca (short, instruction) | Various | 1.5–2× | 1.5–2× |

Improvements are more pronounced with longer sequences (more fragmentation in baselines) and complex decoding (more sharing opportunities).

### Ablation Highlights

- **Block size of 16 tokens** offers the optimal trade-off between metadata overhead and internal fragmentation
- **Swapping** outperforms recomputation for most workloads (given sufficient CPU memory)
- Each sharing optimization (parallel sampling, beam search, shared prefix) provides independent gains; combined they are multiplicative

## See Also

- [The Transformer Architecture](../deep-learning/transformer-architecture.md)

---

# PagedAttention 与 vLLM（中文版）

> 来源：Kwon et al., 2023
> 原始论文：[Efficient Memory Management for Large Language Model Serving with PagedAttention](../../raw/llm-serving/2023-09-12-pagedattention-vllm.md)
> 更新于：2026-05-14

## 概述

PagedAttention 是一种注意力算法，它将操作系统的虚拟内存与分页（paging）概念应用于 LLM 推理过程中 KV 缓存的管理。基于该算法构建的 vLLM 是一个服务引擎，能够实现近乎零的内存浪费，并支持请求之间灵活的 KV 缓存共享。两者结合后，相较于 FasterTransformer、Orca 等此前的系统可带来 2–4 倍的吞吐量提升，在更长的序列、更大的模型以及诸如束搜索（beam search）等复杂解码算法上收益最为显著。

## KV 缓存的内存问题

基于 Transformer 的 LLM 以自回归方式生成 token。每一步都需要关注（attend）之前所有 token 的键（key）与值（value）向量，这些向量会被缓存以避免重复计算。对于一个具有 L 层、h 个注意力头、头维度为 d 的模型，每个 token 会向 KV 缓存中新增 2 × L × h × d 个元素。在大规模场景下，这一开销极为庞大：一个 130 亿参数模型、长度为 2048 token 的序列约占用 800 MB；而 1750 亿参数模型的序列则需约 3.2 GB。

现有服务系统会为每个请求的 KV 缓存分配连续内存。由于输出长度事先未知，这会造成三类浪费：

- **预留浪费（Reserved waste）**——为未来可能永远不会生成的 token 预留的内存
- **内部碎片（Internal fragmentation）**——固定大小块内的过度分配
- **外部碎片（External fragmentation）**——已分配块之间无法使用的空隙

对现有系统的测量表明，实际用于存储 token 的 KV 缓存内存仅占 20–38%，其余均被浪费，从而直接限制了批量大小（batch size）与吞吐量。

## PagedAttention 算法

受虚拟内存分页的启发，PagedAttention 将 KV 缓存划分为固定大小的**块（block）**（类比于操作系统的页），通常每块存储 16 个 token。一个序列的缓存由一系列**逻辑块（logical block）**组成，并通过**块表（block table）**（类比于页表）映射到**物理块（physical block）**。

关键特性：
- 块在物理上无需连续——消除了外部碎片
- 仅在需要时才分配新块（按需分配，随 token 生成动态进行）
- 只有序列的最后一个块可能部分填充——总浪费被限制在 4% 以内
- 经过修改的注意力内核以块表作为输入，从非连续的块中收集 K/V 向量，开销极小

## vLLM 系统架构

### 集中式调度器 + 分布式工作节点

- **CPU 调度器**——管理块表、决定处理哪些序列、处理抢占（preemption）
- **GPU 工作节点**——使用 PagedAttention 内核执行模型
- 块分配器维护一个空闲块池，支持 O(1) 的分配/释放，并对共享块进行引用计数

### 通过写时复制（Copy-on-Write）实现 KV 缓存共享

PagedAttention 通过写时复制语义实现内存共享：

- **并行采样（Parallel sampling）**——同一提示词产生的多个输出共享该提示词的 KV 缓存块；仅在序列分叉时才分配新块。可实现 6.1–6.3 倍的内存节省。
- **束搜索（Beam search）**——候选束共享前缀块；被剪枝的束释放其独有的块；存活并修改共享块的束会触发写时复制。最多可减少 55% 的内存占用。
- **共享前缀（Shared prefix）**——具有相同系统提示词或少样本示例的不同请求会自动共享公共前缀的 KV 缓存。

### 调度与抢占

vLLM 采用先到先服务（FCFS）调度，并以迭代级别做出决策（继承自 Orca 的方法）。当内存不足时：
1. 已有序列的优先级高于新到达的请求
2. 最近到达的序列最先被抢占
3. 两种抢占策略：**交换（swapping）**（将块移至 CPU 内存）或**重计算（recomputation）**（丢弃块并在之后重新计算）
4. 抢占以块为粒度进行，从而支持部分抢占

### 分布式执行

对于单个 GPU 无法容纳的模型，vLLM 支持 Megatron-LM 风格的张量并行（tensor parallelism）。KV 缓存被划分到多个 GPU 上（每个 GPU 存储注意力头的一个子集）。集中式调度器将块表广播给所有工作节点。

## LLM 推理的两个阶段

- **预填充阶段（Prefill phase）**——并行处理整个提示词，计算初始 KV 缓存。受计算限制（compute-bound）。
- **解码阶段（Decode phase）**——逐个生成 token，每一步都需读取完整的 KV 缓存。受内存带宽限制（memory-bandwidth-bound），因此内存效率成为关键瓶颈。

## 评估结果

在 OPT（13B、66B、175B）与 LLaMA（13B）上进行评估，并与 FasterTransformer 和 Orca 进行对比。

| 工作负载 | 模型 | 相对 FasterTransformer 的吞吐量 | 相对 Orca 的吞吐量 |
|----------|-------|--------------------------------|---------------------|
| ShareGPT（对话式） | OPT-13B | 2× | 2.2× |
| ShareGPT（长序列） | OPT-175B | 2.3× | 3.5× |
| Alpaca（短、指令式） | 多种 | 1.5–2× | 1.5–2× |

序列越长（基线系统碎片越多）、解码越复杂（共享机会越多），提升越明显。

### 消融实验要点

- **16 token 的块大小**在元数据开销与内部碎片之间提供了最佳折中
- 在大多数工作负载下，**交换（swapping）**优于重计算（前提是有足够的 CPU 内存）
- 每项共享优化（并行采样、束搜索、共享前缀）都能带来独立的收益；组合使用时收益是叠加（乘性）的

## 参见

- [Transformer 架构](../deep-learning/transformer-architecture.md)
