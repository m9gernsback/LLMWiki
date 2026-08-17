# Efficient Memory Management for Large Language Model Serving with PagedAttention

> Source: https://arxiv.org/abs/2309.06180
> Collected: 2026-05-15
> Published: 2023-09-12

## Authors

Woosuk Kwon¹˒* Zhuohan Li¹˒* Siyuan Zhuang¹ Ying Sheng¹˒² Lianmin Zheng¹ Cody Hao Yu³ Joseph E. Gonzalez¹ Hao Zhang⁴ Ion Stoica¹

¹UC Berkeley, ²Stanford University, ³Independent Researcher, ⁴UC San Diego
*Equal contribution.

Published at SOSP '23, October 23–26, 2023, Koblenz, Germany.
Source code: https://github.com/vllm-project/vllm

## Abstract

High throughput serving of large language models (LLMs) requires batching sufficiently many requests at a time. However, existing systems struggle because the key-value cache (KV cache) memory for each request is huge and grows and shrinks dynamically. When managed inefficiently, this memory can be significantly wasted by fragmentation and redundant duplication, limiting the batch size. To address this problem, we propose PagedAttention, an attention algorithm inspired by the classical virtual memory and paging techniques in operating systems. On top of it, we build vLLM, an LLM serving system that achieves (1) near-zero waste in KV cache memory and (2) flexible sharing of KV cache within and across requests to further reduce memory usage. Our evaluations show that vLLM improves the throughput of popular LLMs by 2-4× with the same level of latency compared to the state-of-the-art systems, such as FasterTransformer and Orca. The improvement is more pronounced with longer sequences, larger models, and more complex decoding algorithms.

## 1. Introduction

The emergence of large language models (LLMs) like GPT and PaLM have enabled new applications such as programming assistants and universal chatbots that are starting to profoundly impact work and daily routines. Many cloud companies are racing to provide these applications as hosted services. However, running these applications is very expensive, requiring a large number of hardware accelerators such as GPUs. According to recent estimates, processing an LLM request can be 10× more expensive than a traditional keyword query. Given these high costs, increasing the throughput—and hence reducing the cost per request—of LLM serving systems is becoming more important.

At the core of LLMs lies an autoregressive Transformer model. This model generates tokens one at a time, based on the input prompt and the previous sequence of output tokens it has generated so far. This sequential generation process makes the workload memory-bound, underutilizing the computation power of GPUs and limiting the serving throughput.

**Memory layout for a 13B LLM on NVIDIA A100 40GB (Figure 1):**
- Parameters: ~26 GB (65% of GPU memory), static during serving
- KV cache: >30%, dynamically (de)allocated per request
- Activations: small amount, ephemeral tensors during evaluation

**GPU memory trends:** From NVIDIA A100 to H100, FLOPS increases by more than 2×, but GPU memory stays at 80GB maximum. The memory will become an increasingly significant bottleneck.

### Contributions

- Identify the challenges in memory allocation in serving LLMs and quantify their impact on serving performance
- Propose PagedAttention, an attention algorithm that operates on KV cache stored in non-contiguous paged memory, inspired by virtual memory and paging in OS
- Design and implement vLLM, a distributed LLM serving engine built on top of PagedAttention
- Evaluate vLLM on various scenarios and demonstrate that it substantially outperforms FasterTransformer and Orca

## 2. Background

### 2.1 Transformer-Based Large Language Models

The task of language modeling is to model the probability of a list of tokens (x₁, ..., xₙ). Using autoregressive decomposition:

P(x) = P(x₁) · P(x₂|x₁) · · · P(xₙ|x₁, ..., xₙ₋₁)       (Eq. 1)

For an input hidden state sequence (x₁, ..., xₙ) ∈ Rⁿˣᵈ, a self-attention layer first applies linear transformations on each position i:

qᵢ = Wq·xᵢ,  kᵢ = Wk·xᵢ,  vᵢ = Wv·xᵢ       (Eq. 2)

Then computes the attention score aᵢⱼ and output oᵢ:

aᵢⱼ = exp(qᵢᵀkⱼ/√d) / Σₜ₌₁ⁱ exp(qᵢᵀkₜ/√d),  oᵢ = Σⱼ₌₁ⁱ aᵢⱼvⱼ       (Eq. 3)

All other components in the Transformer model — embedding layer, feed-forward layer, layer normalization, residual connection, output logit computation, and the query/key/value transformation — are all applied independently position-wise in a form of yᵢ = f(xᵢ).

### 2.2 LLM Service and Autoregressive Generation

Once trained, LLMs are deployed as conditional generation services (e.g., completion API or chatbot). A request provides input prompt tokens (x₁, ..., xₙ), and the service generates output tokens (xₙ₊₁, ..., xₙ₊ₜ). The concatenation of prompt and output is called a sequence.

Due to the autoregressive decomposition, the LLM can only sample and generate new tokens one by one, and each new token depends on all previous tokens — specifically their key and value vectors. These are cached (KV cache) for generating future tokens. The KV cache of one token depends on all its previous tokens, so the same token at different positions has different KV cache.

**Prompt phase:** Takes the whole user prompt as input, computes the probability of the first new token and generates the key/value vectors for all prompt positions. Can be parallelized using matrix-matrix multiplication. Efficiently uses GPU parallelism.

**Autoregressive generation phase:** Generates remaining tokens sequentially. At iteration t, takes one token as input and computes the next token probability using cached key/value vectors. Uses matrix-vector multiplication, which is less efficient. Severely underutilizes GPU computation and becomes memory-bound, responsible for most of the latency of a single request.

### 2.3 Batching Techniques for LLMs

Compute utilization can be improved by batching multiple requests (sharing model weights amortizes movement overhead). Two challenges: requests arrive at different times, and have vastly different input/output lengths.

Fine-grained batching mechanisms — cellular batching and iteration-level scheduling (Orca) — operate at the iteration level. After each iteration, completed requests removed, new ones added. A new request waits only for a single iteration, not the entire batch. Special GPU kernels eliminate the need to pad inputs and outputs. These mechanisms significantly increase throughput.

## 3. Memory Challenges in LLM Serving

**Large KV cache:** For the 13B parameter OPT model, the KV cache of a single token demands 800 KB of space, calculated as:
- 2 (key and value vectors) × 5120 (hidden state size) × 40 (number of layers) × 2 (bytes per FP16) = 800 KB

Since OPT can generate sequences up to 2048 tokens, the memory required for one request can be as much as 1.6 GB. Even if all available GPU memory was allocated to KV cache, only a few tens of requests could be accommodated.

**Complex decoding algorithms:** Parallel sampling: KV cache of the prompt part (12% of total KV cache in experiments) can be shared. Beam search: different beams can share larger portions (up to 55% memory saving). The sharing pattern evolves as decoding advances.

**Scheduling for unknown lengths:** Input and output lengths vary. The system must accommodate wide ranges and make scheduling decisions (deleting/swapping KV cache) when memory is exhausted.

### 3.1 Memory Management in Existing Systems

Existing systems store KV cache as contiguous tensors, pre-allocating chunks based on maximum possible sequence length. Figure 3 illustrates: Request A with 2048 max length, Request B with 512 max length. Three sources of waste:
- **Reserved:** slots for future tokens that may never be generated
- **Internal fragmentation:** over-provisioning for potential maximum lengths
- **External fragmentation:** memory gaps from the allocator (e.g., buddy allocator)

**Figure 2 — Average memory waste percentages:**

| System | Token States | Reservation | Internal Frag. | External Frag. |
|---|---|---|---|---|
| Orca (Max) | 20.4% | 13.3% | 57.3% | 8.9% |
| Orca (Pow2) | 26.8% | 17.9% | 13.6% | 41.6% |
| Orca (Oracle) | 38.2% | 25.2% | 36.6% | — |
| vLLM | 96.3% | — | — | — |

Only 20.4%–38.2% of the KV cache memory is used to store actual token states in existing systems. Compaction is impractical due to the massive KV cache size. Even with compaction, pre-allocated chunks prevent memory sharing.

## 4. Method

### 4.1 PagedAttention

PagedAttention is inspired by the classic idea of paging in operating systems. It allows storing continuous keys and values in non-contiguous memory space. PagedAttention partitions the KV cache of each sequence into KV blocks. Each block contains the key and value vectors for a fixed number of tokens (the KV block size B).

**Implementation note:** Each token has a set of key and value vectors across layers and attention heads. These can be managed together in a single block, or separately per head/layer. The two designs have no performance difference; the paper chose separate blocks for easy implementation.

The block-wise attention computation:

Kⱼ = (k₍ⱼ₋₁₎B₊₁, ..., kⱼB) and Vⱼ = (v₍ⱼ₋₁₎B₊₁, ..., vⱼB)

Aᵢⱼ = exp(qᵢᵀKⱼ/√d) / Σₜ₌₁^⌈i/B⌉ exp(qᵢᵀKₜ1/√d),  oᵢ = Σⱼ₌₁^⌈i/B⌉ VⱼAᵢⱼᵀ       (Eq. 4)

where Aᵢⱼ = (aᵢ,₍ⱼ₋₁₎B₊₁, ..., aᵢ,ⱼB) is the row vector of attention scores on the j-th KV block.

The PagedAttention kernel identifies and fetches different KV blocks separately: for each query token, it multiplies the query vector with key vectors in each block to compute attention scores, then multiplies with value vectors to derive the final output.

### 4.2 KV Cache Manager

Analogous to virtual memory in operating systems. OS partitions memory into fixed-sized pages and maps logical to physical pages; contiguous logical pages can correspond to non-contiguous physical memory.

vLLM organizes KV cache as fixed-size KV blocks (like pages). A request's KV cache is represented as a series of logical KV blocks, filled from left to right. A **block engine** allocates a contiguous chunk of GPU DRAM and divides it into physical KV blocks (also done on CPU RAM for swapping). The **KV block manager** maintains **block tables** — the mapping between logical and physical KV blocks. Each block table entry records the corresponding physical block number and the number of filled positions.

### 4.3 Decoding with PagedAttention and vLLM

Walkthrough example (Figure 6) for a single sequence with 7-token prompt "Four score and seven years ago our":

**Step 1:** vLLM reserves only necessary KV blocks for prompt. 7 tokens → 2 logical blocks mapped to physical blocks 7 and 1. First 4 tokens in logical block 0 (physical 7), next 3 in logical block 1 (physical 1). 1 slot remaining. Prefill generates KV cache and first output token "fathers."

**Step 2:** First autoregressive step. vLLM generates new token using PagedAttention on physical blocks 7 and 1. One slot remains in last logical block → newly generated KV cache stored there. Block table #filled updated (3 → 4).

**Step 3:** Second step. Last logical block full → vLLM allocates new logical block, maps to physical block 3, stores mapping in block table.

**Globally:** Each decoding iteration, vLLM selects candidate sequences for batching, allocates physical blocks for new logical blocks, concatenates all input tokens (full prompts for prefill, latest tokens for decode), feeds into the LLM. PagedAttention accesses previous KV cache via block tables and saves new KV cache to physical blocks.

Storing multiple tokens per block (block size > 1) enables the PagedAttention kernel to process KV cache across more positions in parallel, increasing hardware utilization and reducing latency. But larger blocks increase internal fragmentation.

vLLM limits all memory waste for a request to within one block (since blocks are filled left-to-right and new physical blocks only allocated when previous ones are full). This allows more requests to fit in memory for batching.

### 4.4 Application to Other Decoding Scenarios

**Parallel sampling:** Multiple output sequences from one prompt share KV cache blocks for the prompt. In Figure 8, logical blocks 0 and 1 of both samples A1 and A2 map to same physical blocks 7 and 1. Reference counts for both physical blocks = 2. Copy-on-write mechanism: when sample A1 needs to write to its last logical block (physical block 1, ref count > 1), vLLM allocates new physical block 3, copies from block 1, decreases ref count to 1. When A2 writes to physical block 1, ref count already 1 — writes directly.

**Beam search:** Example with beam width k=4 (Figure 9). All candidates share first block 0 (prompt). Candidate 3 diverges from others at block 2. Candidates 0-2 share first 3 blocks, diverge at block 4. After selection: candidates 0 and 3 pruned, their unique blocks freed (blocks 2, 4, 5, 8). New blocks 9-12 allocated. Final sharing: all share 0, 1, 3; candidates 0 and 1 share 6; candidates 2 and 3 share 7. Previous systems require frequent KV cache copies across beam candidates; vLLM's block sharing reduces this to copy-on-write for one block.

**Shared prefix:** vLLM reserves physical blocks for predefined shared prefixes by the LLM service provider, analogous to how OS handles shared libraries across processes. User prompts with the shared prefix map their logical blocks to cached physical blocks (last block marked copy-on-write). Prompt computation only runs on the user's task input.

**Mixed decoding:** vLLM conceals complex memory sharing via a common mapping layer that translates logical blocks to physical blocks. The LLM and its execution kernel only see a list of physical block IDs for each sequence — no need to handle sharing patterns. This broadens batching opportunities for requests with different decoding preferences.

### 4.5 Scheduling and Preemption

FCFS (first-come-first-served) scheduling policy. When preemption needed, earliest arrived requests served first, latest preempted first.

**All-or-nothing eviction policy:** Since all blocks of a sequence are accessed together, either evict all or none of a sequence's blocks. Multiple sequences within one request (e.g., beam candidates) are gang-scheduled — always preempted or rescheduled together due to potential memory sharing.

Two recovery techniques:

**Swapping:** Copy evicted blocks to CPU memory. vLLM includes a CPU block allocator. When GPU physical blocks exhausted, selects sequences to evict and transfers to CPU. Stops accepting new requests until preempted sequences complete. When a request completes, freed blocks allow preempted sequences to resume. The number of blocks swapped to CPU RAM never exceeds total physical blocks in GPU RAM, so CPU swap space is bounded by GPU KV cache allocation.

**Recomputation:** Simply recompute KV cache when preempted sequences are rescheduled. Recomputation latency can be significantly lower than original, because tokens generated during decoding can be concatenated with the original prompt as a new prompt — their KV cache at all positions generated in one prompt phase iteration.

### 4.6 Distributed Execution

vLLM supports Megatron-LM style tensor model parallelism with SPMD (Single Program Multiple Data) execution. Linear layers partitioned for block-wise matrix multiplication, GPUs synchronize with all-reduce. The attention operator is split on the attention head dimension — each SPMD process handles a subset of attention heads.

Single KV cache manager in centralized scheduler. Different GPU workers share the manager and logical-to-physical block mapping. Each worker stores only a portion of KV cache for its corresponding attention heads.

Each step: (1) Scheduler prepares input token IDs + block tables per request. (2) Broadcasts control message to GPU workers. (3) Workers execute model, read KV cache via block tables. (4) Workers synchronize with all-reduce (no scheduler coordination). (5) Workers send sampled tokens back to scheduler.

## 5. Implementation

vLLM is an end-to-end serving system with a FastAPI frontend extending the OpenAI API interface, allowing users to customize sampling parameters (max sequence length, beam width). Written in 8.5K lines of Python and 2K lines of C++/CUDA. Control components (scheduler, block manager) in Python; custom CUDA kernels for key operations like PagedAttention. Supports GPT, OPT, and LLaMA models using PyTorch and Transformers library. Uses NCCL for tensor communication across distributed GPU workers.

### 5.1 Kernel-level Optimization

**(1) Fused reshape and block write:** In every Transformer layer, new KV cache is split into blocks, reshaped to a memory layout optimized for block read, then saved at positions specified by the block table. All fused into a single kernel to minimize kernel launch overheads.

**(2) Fused block read and attention:** Adapted the FasterTransformer attention kernel to read KV cache according to the block table and perform attention operations on the fly. A GPU warp is assigned per block to ensure coalesced memory access. Added support for variable sequence lengths within a request batch.

**(3) Fused block copy:** Copy-on-write may operate on discontinuous blocks, leading to numerous small data movements with cudaMemcpyAsync. Implemented a kernel that batches all copy operations for different blocks into a single kernel launch.

### 5.2 Supporting Various Decoding Algorithms

Three key methods: **fork** (create new sequence from existing), **append** (add new token to sequence), **free** (delete sequence). Parallel sampling: fork from input, append each iteration, free on stopping condition. Same strategy for beam search and prefix sharing. Future decoding algorithms can be supported by combining these methods.

## 6. Evaluation

### 6.1 Experimental Setup

#### Table 1: Model Sizes and Server Configurations

| | 13B | 66B | 175B |
|---|---|---|---|
| GPUs | 1 × A100 | 4 × A100 | 8 × A100-80GB |
| Total GPU memory | 40 GB | 160 GB | 640 GB |
| Parameter size | 26 GB | 132 GB | 346 GB |
| Memory for KV cache | 12 GB | 21 GB | 264 GB |
| Max # KV cache slots | 15.7K | 9.7K | 60.1K |

**Workloads:** Synthesized from ShareGPT and Alpaca datasets.
- ShareGPT: mean input 161.31 tokens, mean output 337.99 tokens (conversations with ChatGPT)
- Alpaca: mean input 19.31 tokens, mean output 58.45 tokens (instruction dataset from GPT-3.5)
- ShareGPT has 8.4× longer inputs and 5.8× longer outputs on average
- Request arrival times generated with Poisson distribution at various rates

**Baselines:**
- FasterTransformer (NVIDIA): highly optimized for latency, no own scheduler. Custom scheduler with dynamic batching, max batch size B per GPU memory.
- Orca: state-of-the-art LLM serving (reimplemented). Three variants based on output space reservation:
  - Orca (Oracle): knows exact output lengths (infeasible upper bound)
  - Orca (Pow2): over-reserves by at most 2× (e.g., 25 tokens → reserves 32)
  - Orca (Max): always reserves max sequence length (2048 tokens)

**Metric:** Normalized latency = mean(end-to-end latency / output length). Measured over 1-hour traces (15-minute for OPT-175B due to cost).

### 6.2 Basic Sampling

**ShareGPT results:**
- vLLM sustains 1.7×–2.7× higher request rates vs. Orca (Oracle) and 2.7×–8× vs. Orca (Max), while maintaining similar latencies
- OPT-13B: vLLM processes 2.2× more requests simultaneously than Orca (Oracle), 4.3× more than Orca (Max)
- Compared to FasterTransformer: vLLM sustains up to 22× higher request rates

**Average batch sizes (OPT-13B):**

| System | ShareGPT (2 req/s) | Alpaca (30 req/s) |
|---|---|---|
| Orca (Max) | 7.00 | 7.00 |
| Orca (Pow2) | 9.81 | 43.24 |
| Orca (Oracle) | 13.62 | 72.75 |
| vLLM | 30.42 | 132.44 |

**Alpaca results:** Similar trend. Exception: OPT-175B on Alpaca — vLLM's advantage over Orca (Oracle) and Orca (Pow2) is less pronounced because the large KV cache space plus short sequences means Orca baselines can also batch many requests despite inefficiencies. Performance becomes compute-bound rather than memory-bound.

### 6.3 Parallel Sampling and Beam Search

With larger number of parallel sequences, vLLM brings more improvement. Beam search allows more sharing, so vLLM demonstrates even greater benefits. Improvement of vLLM over Orca (Oracle) on OPT-13B Alpaca: 1.3× in basic sampling → 2.3× in beam search with width 6.

**Memory saving from sharing (OPT-13B):**

| Method | Alpaca | ShareGPT |
|---|---|---|
| Parallel sampling (2-6 outputs) | 6.1%–9.8% | 16.2%–30.5% |
| Beam search (width 2-6) | 37.6%–55.2% | 44.3%–66.3% |

### 6.4 Shared Prefix

Evaluated with LLaMA-13B on WMT16 English-to-German translation:
- 1-shot prefix (80 tokens): vLLM achieves 1.67× higher throughput than Orca (Oracle)
- 5-shot prefix (341 tokens): vLLM achieves 3.58× higher throughput than Orca (Oracle)

### 6.5 Chatbot

Synthesized from ShareGPT dataset with OPT-13B. Prompt cut to last 1024 tokens, max generation 1024 tokens. KV cache not stored between conversation rounds (would occupy space for other requests).

vLLM sustains 2× higher request rates compared to all three Orca baselines. Since ShareGPT contains many long conversations, most prompts reach 1024 tokens. Due to the buddy allocation algorithm, all Orca baselines reserve 1024 tokens for outputs regardless of prediction method — so all three behave similarly.

## 7. Ablation Studies

### 7.1 Kernel Microbenchmark

PagedAttention leads to 20–26% higher attention kernel latency compared to FasterTransformer's highly-optimized implementation, due to block table access, extra branches, and variable sequence lengths. "The overhead is small as it only affects the attention operator but not the other operators in the model, such as Linear." Despite the overhead, PagedAttention makes vLLM significantly outperform FasterTransformer in end-to-end performance.

### 7.2 Impact of Block Size

Block size affects performance significantly:
- Too small: vLLM may not fully utilize GPU parallelism for reading/processing KV cache
- Too large: internal fragmentation increases, sharing probability decreases

ShareGPT: block sizes 16 to 128 lead to best performance. Alpaca: block sizes 16 and 32 work well; larger sizes significantly degrade performance since sequences become shorter than block sizes. **Default block size = 16** — large enough to efficiently use GPU, small enough to avoid significant fragmentation in most workloads.

### 7.3 Comparing Recomputation and Swapping

Swapping incurs excessive overhead with small block sizes — many small data transfers between CPU and GPU limit effective PCIe bandwidth. Recomputation overhead remains constant across block sizes (doesn't use KV blocks). Recomputation is more efficient for small blocks, swapping for large blocks. Recomputation overhead is never higher than 20% of swapping's latency. For medium block sizes (16-64), comparable end-to-end performance.

## 8. Discussion

**Applicability of virtual memory technique:** Effective for LLM serving because the workload requires dynamic memory allocation (unknown output length) and performance is bound by GPU memory capacity. Does not generally hold for every GPU workload: DNN training has static tensor shapes (memory allocation optimized ahead of time); non-LLM DNN serving is compute-bound (increased memory efficiency may not help and indirection overhead could degrade performance).

**LLM-specific augmentations:** vLLM re-interprets virtual memory by leveraging application-specific semantics:
- All-or-nothing swap-out policy (processing requires all token states in GPU memory)
- Recomputation recovery method (not feasible in OS)
- Fused GPU kernels to mitigate memory indirection overhead

## 9. Related Work

**General model serving systems:** Clipper, TensorFlow Serving, Nexus, InferLine, Clockwork, DVABatch, REEF, Shepherd, AlpaServe. These fail to take into account the auto-regressive property and token state of LLM inference.

**Specialized Transformer serving:** GPU kernel optimizations, advanced batching mechanisms, model parallelism, parameter sharing.

**Comparison to Orca:** Complementary techniques. Orca increases GPU utilization via scheduling and interleaving; vLLM increases memory utilization so more request working sets fit into memory. "The fine-grained scheduling and interleaving of the requests like in Orca makes memory management more challenging, making the techniques proposed in vLLM even more crucial."

**Memory optimizations:** Swapping and recomputation used in training. FlexGen: offline LLM inference with limited GPU memory (not online serving). OLLA: tensor lifetime and location optimization (not block-level management or online serving). FlashAttention: peak memory reduction and I/O cost reduction for attention computation during training. vLLM introduces block-level memory management in the context of online serving.

## 10. Conclusion

This paper proposes PagedAttention, a new attention algorithm that allows attention keys and values to be stored in non-contiguous paged memory, and presents vLLM, a high-throughput LLM serving system with efficient memory management enabled by PagedAttention. Inspired by operating systems, it demonstrates how established techniques — virtual memory and copy-on-write — can be adapted to efficiently manage KV cache and handle various decoding algorithms in LLM serving. Experiments show that vLLM achieves 2-4× throughput improvements over the state-of-the-art systems.
