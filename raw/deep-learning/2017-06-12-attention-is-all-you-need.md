# Attention Is All You Need

> Source: https://arxiv.org/abs/1706.03762
> Collected: 2026-05-15
> Published: 2017-06-12

## Authors

Ashish Vaswani* (Google Brain), Noam Shazeer* (Google Brain), Niki Parmar* (Google Research), Jakob Uszkoreit* (Google Research), Llion Jones* (Google Research), Aidan N. Gomez*† (University of Toronto), Łukasz Kaiser* (Google Brain), Illia Polosukhin*‡

*Equal contribution. Listing order is random.
†Work performed while at Google Brain. ‡Work performed while at Google Research.

Published at 31st Conference on Neural Information Processing Systems (NIPS 2017), Long Beach, CA, USA.

### Author Contributions

Jakob proposed replacing RNNs with self-attention and started the effort to evaluate this idea. Ashish, with Illia, designed and implemented the first Transformer models and has been crucially involved in every aspect of this work. Noam proposed scaled dot-product attention, multi-head attention and the parameter-free position representation and became the other person involved in nearly every detail. Niki designed, implemented, tuned and evaluated countless model variants in the original codebase and tensor2tensor. Llion also experimented with novel model variants, was responsible for the initial codebase, and efficient inference and visualizations. Lukasz and Aidan spent countless long days designing various parts of and implementing tensor2tensor, replacing the earlier codebase, greatly improving results and massively accelerating research.

## Abstract

The dominant sequence transduction models are based on complex recurrent or convolutional neural networks that include an encoder and a decoder. The best performing models also connect the encoder and decoder through an attention mechanism. We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely. Experiments on two machine translation tasks show these models to be superior in quality while being more parallelizable and requiring significantly less time to train. Our model achieves 28.4 BLEU on the WMT 2014 English-to-German translation task, improving over the existing best results, including ensembles, by over 2 BLEU. On the WMT 2014 English-to-French translation task, our model establishes a new single-model state-of-the-art BLEU score of 41.8 after training for 3.5 days on eight GPUs, a small fraction of the training costs of the best models from the literature. We show that the Transformer generalizes well to other tasks by applying it successfully to English constituency parsing both with large and limited training data.

## 1. Introduction

Recurrent neural networks, long short-term memory [Hochreiter & Schmidhuber, 1997] and gated recurrent [Chung et al., 2014] neural networks in particular, have been firmly established as state of the art approaches in sequence modeling and transduction problems such as language modeling and machine translation. Numerous efforts have since continued to push the boundaries of recurrent language models and encoder-decoder architectures.

Recurrent models typically factor computation along the symbol positions of the input and output sequences. Aligning the positions to steps in computation time, they generate a sequence of hidden states h_t, as a function of the previous hidden state h_{t-1} and the input for position t. This inherently sequential nature precludes parallelization within training examples, which becomes critical at longer sequence lengths, as memory constraints limit batching across examples. Recent work has achieved significant improvements in computational efficiency through factorization tricks and conditional computation, while also improving model performance in case of the latter. The fundamental constraint of sequential computation, however, remains.

Attention mechanisms have become an integral part of compelling sequence modeling and transduction models in various tasks, allowing modeling of dependencies without regard to their distance in the input or output sequences. In all but a few cases, however, such attention mechanisms are used in conjunction with a recurrent network.

In this work we propose the Transformer, a model architecture eschewing recurrence and instead relying entirely on an attention mechanism to draw global dependencies between input and output. The Transformer allows for significantly more parallelization and can reach a new state of the art in translation quality after being trained for as little as twelve hours on eight P100 GPUs.

## 2. Background

The goal of reducing sequential computation also forms the foundation of the Extended Neural GPU, ByteNet [Kalchbrenner et al., 2017] and ConvS2S [Gehring et al., 2017], all of which use convolutional neural networks as basic building block, computing hidden representations in parallel for all input and output positions. In these models, the number of operations required to relate signals from two arbitrary input or output positions grows in the distance between positions, linearly for ConvS2S and logarithmically for ByteNet. This makes it more difficult to learn dependencies between distant positions. In the Transformer this is reduced to a constant number of operations, albeit at the cost of reduced effective resolution due to averaging attention-weighted positions, an effect counteracted with Multi-Head Attention as described in section 3.2.

Self-attention, sometimes called intra-attention, is an attention mechanism relating different positions of a single sequence in order to compute a representation of the sequence. Self-attention has been used successfully in a variety of tasks including reading comprehension, abstractive summarization, textual entailment and learning task-independent sentence representations.

End-to-end memory networks are based on a recurrent attention mechanism instead of sequence-aligned recurrence and have been shown to perform well on simple-language question answering and language modeling tasks.

To the best of our knowledge, however, the Transformer is the first transduction model relying entirely on self-attention to compute representations of its input and output without using sequence-aligned RNNs or convolution.

## 3. Model Architecture

Most competitive neural sequence transduction models have an encoder-decoder structure. The encoder maps an input sequence of symbol representations (x₁, ..., xₙ) to a sequence of continuous representations z = (z₁, ..., zₙ). Given z, the decoder then generates an output sequence (y₁, ..., yₘ) of symbols one element at a time. At each step the model is auto-regressive, consuming the previously generated symbols as additional input when generating the next.

The Transformer follows this overall architecture using stacked self-attention and point-wise, fully connected layers for both the encoder and decoder.

### 3.1 Encoder and Decoder Stacks

**Encoder:** The encoder is composed of a stack of N = 6 identical layers. Each layer has two sub-layers. The first is a multi-head self-attention mechanism, and the second is a simple, position-wise fully connected feed-forward network. A residual connection is employed around each of the two sub-layers, followed by layer normalization. That is, the output of each sub-layer is LayerNorm(x + Sublayer(x)), where Sublayer(x) is the function implemented by the sub-layer itself. To facilitate these residual connections, all sub-layers in the model, as well as the embedding layers, produce outputs of dimension d_model = 512.

**Decoder:** The decoder is also composed of a stack of N = 6 identical layers. In addition to the two sub-layers in each encoder layer, the decoder inserts a third sub-layer, which performs multi-head attention over the output of the encoder stack. Similar to the encoder, residual connections are employed around each of the sub-layers, followed by layer normalization. The self-attention sub-layer in the decoder stack is modified to prevent positions from attending to subsequent positions. This masking, combined with the fact that the output embeddings are offset by one position, ensures that the predictions for position i can depend only on the known outputs at positions less than i.

### 3.2 Attention

An attention function can be described as mapping a query and a set of key-value pairs to an output, where the query, keys, values, and output are all vectors. The output is computed as a weighted sum of the values, where the weight assigned to each value is computed by a compatibility function of the query with the corresponding key.

#### 3.2.1 Scaled Dot-Product Attention

The input consists of queries and keys of dimension d_k, and values of dimension d_v. The dot products of the query with all keys are computed, divided by √d_k, and a softmax function is applied to obtain the weights on the values.

In practice, the attention function is computed on a set of queries simultaneously, packed together into a matrix Q. The keys and values are also packed into matrices K and V:

Attention(Q, K, V) = softmax(QK^T / √d_k) V       (Eq. 1)

The two most commonly used attention functions are additive attention [Bahdanau et al., 2014] and dot-product (multiplicative) attention. Dot-product attention is identical to the algorithm described here, except for the scaling factor of 1/√d_k. Additive attention computes the compatibility function using a feed-forward network with a single hidden layer. While the two are similar in theoretical complexity, dot-product attention is much faster and more space-efficient in practice, since it can be implemented using highly optimized matrix multiplication code.

While for small values of d_k the two mechanisms perform similarly, additive attention outperforms dot product attention without scaling for larger values of d_k. The authors suspect that for large values of d_k, the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients. To counteract this effect, the dot products are scaled by 1/√d_k.

**Footnote on why dot products grow large:** Assume that the components of q and k are independent random variables with mean 0 and variance 1. Then their dot product q · k = Σᵢ₌₁ᵈᵏ qᵢkᵢ has mean 0 and variance d_k.

#### 3.2.2 Multi-Head Attention

Instead of performing a single attention function with d_model-dimensional keys, values and queries, it is beneficial to linearly project the queries, keys and values h times with different, learned linear projections to d_k, d_k and d_v dimensions, respectively. On each of these projected versions of queries, keys and values, the attention function is performed in parallel, yielding d_v-dimensional output values. These are concatenated and once again projected, resulting in the final values.

Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions. With a single attention head, averaging inhibits this.

MultiHead(Q, K, V) = Concat(head₁, ..., headₕ) W^O
where headᵢ = Attention(Q Wᵢ^Q, K Wᵢ^K, V Wᵢ^V)

Where the projection parameter matrices are:
- Wᵢ^Q ∈ R^(d_model × d_k)
- Wᵢ^K ∈ R^(d_model × d_k)
- Wᵢ^V ∈ R^(d_model × d_v)
- W^O ∈ R^(h·d_v × d_model)

The paper employs h = 8 parallel attention heads. For each head, d_k = d_v = d_model / h = 64. Due to the reduced dimension of each head, the total computational cost is similar to that of single-head attention with full dimensionality.

#### 3.2.3 Applications of Attention in the Model

Multi-head attention is used in three ways in the Transformer:
1. **Encoder-decoder attention:** The queries come from the previous decoder layer, and the memory keys and values come from the output of the encoder. This allows every position in the decoder to attend over all positions in the input sequence. This mimics the typical encoder-decoder attention mechanisms in sequence-to-sequence models.
2. **Encoder self-attention:** All of the keys, values and queries come from the same place — the output of the previous layer in the encoder. Each position in the encoder can attend to all positions in the previous layer of the encoder.
3. **Decoder masked self-attention:** Self-attention layers in the decoder allow each position in the decoder to attend to all positions in the decoder up to and including that position. Leftward information flow is prevented to preserve the auto-regressive property by masking out (setting to −∞) all values in the input of the softmax which correspond to illegal connections.

### 3.3 Position-wise Feed-Forward Networks

Each of the layers in the encoder and decoder contains a fully connected feed-forward network, which is applied to each position separately and identically. This consists of two linear transformations with a ReLU activation in between.

FFN(x) = max(0, xW₁ + b₁)W₂ + b₂       (Eq. 2)

While the linear transformations are the same across different positions, they use different parameters from layer to layer. Another way of describing this is as two convolutions with kernel size 1. The dimensionality of input and output is d_model = 512, and the inner-layer has dimensionality d_ff = 2048.

### 3.4 Embeddings and Softmax

Learned embeddings are used to convert the input tokens and output tokens to vectors of dimension d_model. The usual learned linear transformation and softmax function are used to convert the decoder output to predicted next-token probabilities. The same weight matrix is shared between the two embedding layers and the pre-softmax linear transformation, similar to [Press & Wolf, 2016]. In the embedding layers, those weights are multiplied by √d_model.

### 3.5 Positional Encoding

Since the model contains no recurrence and no convolution, in order for the model to make use of the order of the sequence, some information about the relative or absolute position of the tokens in the sequence must be injected. Positional encodings are added to the input embeddings at the bottoms of the encoder and decoder stacks. The positional encodings have the same dimension d_model as the embeddings, so that the two can be summed.

The paper uses sine and cosine functions of different frequencies:

PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

where pos is the position and i is the dimension. Each dimension of the positional encoding corresponds to a sinusoid. The wavelengths form a geometric progression from 2π to 10000 · 2π. This function was chosen because it was hypothesized to allow the model to easily learn to attend by relative positions, since for any fixed offset k, PE(pos+k) can be represented as a linear function of PE(pos).

The authors also experimented with using learned positional embeddings, finding nearly identical results (see Table 3 row E). The sinusoidal version was chosen because it may allow the model to extrapolate to sequence lengths longer than the ones encountered during training.

## 4. Why Self-Attention

Three desiderata motivate the use of self-attention:
1. Total computational complexity per layer
2. Amount of computation that can be parallelized (measured by minimum number of sequential operations required)
3. Path length between long-range dependencies in the network — the shorter the paths between any combination of positions in the input and output sequences, the easier it is to learn long-range dependencies

### Table 1: Layer Type Complexity Comparison

| Layer Type | Complexity per Layer | Sequential Operations | Maximum Path Length |
|---|---|---|---|
| Self-Attention | O(n² · d) | O(1) | O(1) |
| Recurrent | O(n · d²) | O(n) | O(n) |
| Convolutional | O(k · n · d²) | O(1) | O(log_k(n)) |
| Self-Attention (restricted) | O(r · n · d) | O(1) | O(n/r) |

Where n is the sequence length, d is the representation dimension, k is the kernel size of convolutions, and r is the size of the neighborhood in restricted self-attention.

A self-attention layer connects all positions with a constant number of sequentially executed operations, whereas a recurrent layer requires O(n) sequential operations. In terms of computational complexity, self-attention layers are faster than recurrent layers when the sequence length n is smaller than the representation dimensionality d, which is most often the case with sentence representations used by state-of-the-art models in machine translations, such as word-piece and byte-pair representations.

To improve computational performance for tasks involving very long sequences, self-attention could be restricted to considering only a neighborhood of size r in the input sequence centered around the respective output position. This would increase the maximum path length to O(n/r).

A single convolutional layer with kernel width k < n does not connect all pairs of input and output positions. Doing so requires a stack of O(n/k) convolutional layers in the case of contiguous kernels, or O(log_k(n)) in the case of dilated convolutions. Separable convolutions decrease the complexity considerably, to O(k · n · d + n · d²). Even with k = n, the complexity of a separable convolution is equal to the combination of a self-attention layer and a point-wise feed-forward layer, the approach taken in the Transformer.

As side benefit, self-attention could yield more interpretable models. Individual attention heads clearly learn to perform different tasks, and many appear to exhibit behavior related to the syntactic and semantic structure of the sentences.

## 5. Training

### 5.1 Training Data and Batching

Trained on the standard WMT 2014 English-German dataset consisting of about 4.5 million sentence pairs. Sentences were encoded using byte-pair encoding, which has a shared source-target vocabulary of about 37000 tokens. For English-French, used the significantly larger WMT 2014 English-French dataset consisting of 36M sentences and split tokens into a 32000 word-piece vocabulary. Sentence pairs were batched together by approximate sequence length. Each training batch contained a set of sentence pairs containing approximately 25000 source tokens and 25000 target tokens.

### 5.2 Hardware and Schedule

Trained on one machine with 8 NVIDIA P100 GPUs. For base models using the hyperparameters described throughout the paper, each training step took about 0.4 seconds. Trained the base models for a total of 100,000 steps or 12 hours. For the big models, step time was 1.0 seconds. The big models were trained for 300,000 steps (3.5 days).

### 5.3 Optimizer

Adam optimizer with β₁ = 0.9, β₂ = 0.98 and ε = 10⁻⁹. Learning rate varied over the course of training:

lrate = d_model^(-0.5) · min(step_num^(-0.5), step_num · warmup_steps^(-1.5))       (Eq. 3)

This corresponds to increasing the learning rate linearly for the first warmup_steps training steps, and decreasing it thereafter proportionally to the inverse square root of the step number. warmup_steps = 4000.

### 5.4 Regularization

Three types of regularization employed during training:

**Residual Dropout:** Dropout applied to the output of each sub-layer, before it is added to the sub-layer input and normalized. In addition, dropout applied to the sums of the embeddings and the positional encodings in both the encoder and decoder stacks. For the base model, rate P_drop = 0.1.

**Label Smoothing:** Label smoothing of value ε_ls = 0.1 during training. This hurts perplexity, as the model learns to be more unsure, but improves accuracy and BLEU score.

## 6. Results

### 6.1 Machine Translation

#### Table 2: Machine Translation Results (newstest2014)

| Model | EN-DE BLEU | EN-FR BLEU | EN-DE FLOPs | EN-FR FLOPs |
|---|---|---|---|---|
| ByteNet | 23.75 | — | — | — |
| Deep-Att + PosUnk | — | 39.2 | — | 1.0 · 10²⁰ |
| GNMT + RL | 24.6 | 39.92 | 2.3 · 10¹⁹ | 1.4 · 10²⁰ |
| ConvS2S | 25.16 | 40.46 | 9.6 · 10¹⁸ | 1.5 · 10²⁰ |
| MoE | 26.03 | 40.56 | 2.0 · 10¹⁹ | 1.2 · 10²⁰ |
| Deep-Att + PosUnk Ensemble | — | 40.4 | — | 8.0 · 10²⁰ |
| GNMT + RL Ensemble | 26.30 | 41.16 | 1.8 · 10²⁰ | 1.1 · 10²¹ |
| ConvS2S Ensemble | 26.36 | 41.29 | 7.7 · 10¹⁹ | 1.2 · 10²¹ |
| **Transformer (base)** | **27.3** | **38.1** | **3.3 · 10¹⁸** | — |
| **Transformer (big)** | **28.4** | **41.8** | **2.3 · 10¹⁹** | — |

On the WMT 2014 English-to-German translation task, the big transformer model outperforms the best previously reported models (including ensembles) by more than 2.0 BLEU, establishing a new state-of-the-art BLEU score of 28.4. Training took 3.5 days on 8 P100 GPUs. Even the base model surpasses all previously published models and ensembles, at a fraction of the training cost of any of the competitive models.

On the WMT 2014 English-to-French translation task, the big model achieves a BLEU score of 41.0, outperforming all of the previously published single models, at less than 1/4 the training cost of the previous state-of-the-art model. The Transformer (big) model trained for English-to-French used dropout rate P_drop = 0.1, instead of 0.3.

**Inference details:**
- Base models: averaged last 5 checkpoints, written at 10-minute intervals
- Big models: averaged last 20 checkpoints
- Beam search with beam size 4 and length penalty α = 0.6
- Maximum output length: input length + 50, with early termination
- Training cost estimation used GPU FLOPS values: 2.8 (K80), 3.7 (K40), 6.0 (M40), 9.5 (P100) TFLOPS

### 6.2 Model Variations

Variations measured on English-to-German translation development set (newstest2013). Used beam search but no checkpoint averaging. Perplexities are per-wordpiece (byte-pair encoding) and should not be compared to per-word perplexities.

#### Table 3: Model Variations

| Variant | N | d_model | d_ff | h | d_k | d_v | P_drop | ε_ls | Steps | PPL (dev) | BLEU (dev) | Params (M) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 6 | 512 | 2048 | 8 | 64 | 64 | 0.1 | 0.1 | 100K | 4.92 | 25.8 | 65 |
| (A) h=1 | | | | 1 | 512 | 512 | | | | 5.29 | 24.9 | |
| (A) h=4 | | | | 4 | 128 | 128 | | | | 5.00 | 25.5 | |
| (A) h=16 | | | | 16 | 32 | 32 | | | | 4.91 | 25.8 | |
| (A) h=32 | | | | 32 | 16 | 16 | | | | 5.01 | 25.4 | |
| (B) d_k=16 | | | | | 16 | | | | | 5.16 | 25.1 | 58 |
| (B) d_k=32 | | | | | 32 | | | | | 5.01 | 25.4 | 60 |
| (C) N=2 | 2 | | | | | | | | | 6.11 | 23.7 | 36 |
| (C) N=4 | 4 | | | | | | | | | 5.19 | 25.3 | 50 |
| (C) N=8 | 8 | | | | | | | | | 4.88 | 25.5 | 80 |
| (C) d_model=256 | | 256 | | | 32 | 32 | | | | 5.75 | 24.5 | 28 |
| (C) d_model=1024 | | 1024 | | | 128 | 128 | | | | 4.66 | 26.0 | 168 |
| (C) d_ff=1024 | | | 1024 | | | | | | | 5.12 | 25.4 | 53 |
| (C) d_ff=4096 | | | 4096 | | | | | | | 4.75 | 26.2 | 90 |
| (D) P_drop=0.0 | | | | | | | 0.0 | | | 5.77 | 24.6 | |
| (D) P_drop=0.2 | | | | | | | 0.2 | | | 4.95 | 25.5 | |
| (D) ε_ls=0.0 | | | | | | | | 0.0 | | 4.67 | 25.3 | |
| (D) ε_ls=0.2 | | | | | | | | 0.2 | | 5.47 | 25.7 | |
| (E) positional embedding | | | | | | | | | | 4.92 | 25.7 | |
| **big** | **6** | **1024** | **4096** | **16** | — | — | **0.3** | — | **300K** | **4.33** | **26.4** | **213** |

Key findings:
- **(A)** Varying the number of attention heads (keeping computation constant): single-head attention is 0.9 BLEU worse than the best setting. Quality also drops off with too many heads.
- **(B)** Reducing the attention key size d_k hurts model quality, suggesting that determining compatibility is not easy and a more sophisticated compatibility function than dot product may be beneficial.
- **(C)** Bigger models are better.
- **(D)** Dropout is very helpful in avoiding over-fitting.
- **(E)** Replacing sinusoidal positional encoding with learned positional embeddings yields nearly identical results to the base model.

### 6.3 English Constituency Parsing

To evaluate if the Transformer can generalize to other tasks. This task presents specific challenges: the output is subject to strong structural constraints and is significantly longer than the input. RNN sequence-to-sequence models have not been able to attain state-of-the-art results in small-data regimes.

Trained a 4-layer transformer with d_model = 1024 on the Wall Street Journal (WSJ) portion of the Penn Treebank, about 40K training sentences. Also trained in a semi-supervised setting, using the larger high-confidence and BerkleyParser corpora from with approximately 17M sentences. Vocabulary of 16K tokens for the WSJ only setting and 32K tokens for the semi-supervised setting. Beam size 21 and α = 0.3. Maximum output length: input length + 300.

#### Table 4: English Constituency Parsing Results (WSJ Section 23 F1)

| Parser | Training | F1 |
|---|---|---|
| Vinyals & Kaiser et al. (2014) | WSJ only, discriminative | 88.3 |
| Petrov et al. (2006) | WSJ only, discriminative | 90.4 |
| Zhu et al. (2013) | WSJ only, discriminative | 90.4 |
| Dyer et al. (2016) | WSJ only, discriminative | 91.7 |
| **Transformer (4 layers)** | **WSJ only, discriminative** | **91.3** |
| Zhu et al. (2013) | semi-supervised | 91.3 |
| Huang & Harper (2009) | semi-supervised | 91.3 |
| McClosky et al. (2006) | semi-supervised | 92.1 |
| Vinyals & Kaiser et al. (2014) | semi-supervised | 92.1 |
| **Transformer (4 layers)** | **semi-supervised** | **92.7** |
| Luong et al. (2015) | multi-task | 93.0 |
| Dyer et al. (2016) | generative | 93.3 |

Despite the lack of task-specific tuning, the model performs surprisingly well, yielding better results than all previously reported models with the exception of the Recurrent Neural Network Grammar [Dyer et al., 2016]. The Transformer outperforms the BerkeleyParser even when training only on the WSJ training set of 40K sentences.

## 7. Conclusion

The Transformer is the first sequence transduction model based entirely on attention, replacing the recurrent layers most commonly used in encoder-decoder architectures with multi-headed self-attention.

For translation tasks, the Transformer can be trained significantly faster than architectures based on recurrent or convolutional layers. On both WMT 2014 English-to-German and WMT 2014 English-to-French translation tasks, a new state of the art was achieved. In the former task the best model outperforms even all previously reported ensembles.

The authors plan to apply the Transformer to other tasks, extend it to problems involving input and output modalities other than text, and investigate local, restricted attention mechanisms to efficiently handle large inputs and outputs such as images, audio and video. Making generation less sequential is another research goal.

Code available at: https://github.com/tensorflow/tensor2tensor

## Appendix: Attention Visualizations

**Figure 3:** An example of the attention mechanism following long-distance dependencies in the encoder self-attention in layer 5 of 6. Many of the attention heads attend to a distant dependency of the verb "making," completing the phrase "making...more difficult." Attentions shown only for the word "making." Different colors represent different heads.

**Figure 4:** Two attention heads, also in layer 5 of 6, apparently involved in anaphora resolution. The word "its" attends very sharply to "The Law," resolving the possessive pronoun reference. Isolated attentions shown from just the word "its" for attention heads 5 and 6.

**Figure 5:** Many of the attention heads exhibit behaviour that seems related to the structure of the sentence. Two examples from two different heads from the encoder self-attention at layer 5 of 6. The heads clearly learned to perform different tasks.

---

# Attention Is All You Need（中文版）

> 来源：https://arxiv.org/abs/1706.03762
> 收录日期：2026-05-15
> 发表日期：2017-06-12

## 作者

Ashish Vaswani*（Google Brain）、Noam Shazeer*（Google Brain）、Niki Parmar*（Google Research）、Jakob Uszkoreit*（Google Research）、Llion Jones*（Google Research）、Aidan N. Gomez*†（多伦多大学）、Łukasz Kaiser*（Google Brain）、Illia Polosukhin*‡

*同等贡献。署名顺序随机。
†工作在 Google Brain 期间完成。‡工作在 Google Research 期间完成。

发表于第 31 届神经信息处理系统大会（NIPS 2017），美国加州长滩。

### 作者贡献

Jakob 提出用自注意力替代 RNN，并发起了评估这一想法的工作。Ashish 与 Illia 一起设计并实现了第一批 Transformer 模型，深度参与了本工作的每个环节。Noam 提出了缩放点积注意力、多头注意力和无参数位置表示，并成为另一位几乎参与每个细节的人。Niki 在原始代码库和 tensor2tensor 中设计、实现、调优并评估了无数模型变体。Llion 也试验了新颖的模型变体，负责初始代码库、高效推理与可视化。Lukasz 和 Aidan 花费了无数漫长的日子设计 tensor2tensor 的各个部分并加以实现，替换了早期代码库，大幅改善了结果并极大加速了研究。

## 摘要

主流的序列转换模型基于复杂的循环或卷积神经网络，包含编码器和解码器。表现最佳的模型还通过注意力机制连接编码器和解码器。我们提出一种新的简单网络架构——Transformer，它完全基于注意力机制，彻底摒弃了循环和卷积。在两项机器翻译任务上的实验表明，这些模型在质量上更优，同时更易并行化，所需训练时间也显著更少。我们的模型在 WMT 2014 英译德任务上达到 28.4 BLEU，比包括集成模型在内的现有最佳结果提升超过 2 BLEU。在 WMT 2014 英译法任务上，我们的模型在 8 块 GPU 上训练 3.5 天后，建立了 41.8 的单模型最优 BLEU 成绩，仅为文献中最佳模型训练成本的一小部分。我们通过将 Transformer 成功应用于英语成分句法分析（在大数据和有限数据条件下均如此），证明它能很好地泛化到其他任务。

## 1. 引言

循环神经网络，尤其是长短期记忆网络 [Hochreiter & Schmidhuber, 1997] 和门控循环 [Chung et al., 2014] 神经网络，已被牢固确立为序列建模与转换问题（如语言建模和机器翻译）的最优方法。此后，大量工作持续推动循环语言模型和编码器-解码器架构的边界。

循环模型通常沿输入和输出序列的符号位置进行计算分解。将位置对齐到计算时间步，它们生成一系列隐藏状态 h_t，作为前一隐藏状态 h_{t-1} 和位置 t 输入的函数。这种固有的顺序特性阻碍了训练样本内部的并行化，在序列较长时尤为关键，因为内存限制约束了跨样本的批处理。近期工作通过分解技巧和条件计算在计算效率上取得了显著改进，后者还提升了模型性能。然而，顺序计算的根本约束依然存在。

注意力机制已成为各类任务中引人注目的序列建模与转换模型不可或缺的组成部分，允许建模依赖关系而不受其在输入或输出序列中距离的影响。然而，除少数情况外，此类注意力机制都是与循环网络结合使用的。

在本工作中，我们提出 Transformer，一种摒弃循环、完全依赖注意力机制来刻画输入与输出之间全局依赖关系的模型架构。Transformer 允许显著更高的并行化，在 8 块 P100 GPU 上仅训练十二小时即可达到翻译质量的新最优水平。

## 2. 背景

减少顺序计算的目标也是 Extended Neural GPU、ByteNet [Kalchbrenner et al., 2017] 和 ConvS2S [Gehring et al., 2017] 的基础，它们都以卷积神经网络作为基本构建模块，为所有输入和输出位置并行计算隐藏表示。在这些模型中，关联两个任意输入或输出位置信号所需的操作数随位置间距离增长——ConvS2S 为线性，ByteNet 为对数。这使得学习远距离位置之间的依赖关系更加困难。在 Transformer 中，这被降低到常数次操作，尽管代价是注意力加权平均导致的有效分辨率下降——这一影响通过 3.2 节所述的多头注意力得到弥补。

自注意力（有时称为内部注意力）是一种关联单个序列中不同位置以计算该序列表示的注意力机制。自注意力已成功用于多种任务，包括阅读理解、抽象摘要、文本蕴含和学习与任务无关的句子表示。

端到端记忆网络基于循环注意力机制而非序列对齐的循环，已被证明在简单语言问答和语言建模任务上表现良好。

然而据我们所知，Transformer 是第一个完全依赖自注意力来计算其输入和输出表示、而不使用序列对齐的 RNN 或卷积的转换模型。

## 3. 模型架构

大多数具有竞争力的神经序列转换模型都具有编码器-解码器结构。编码器将符号表示的输入序列 (x₁, ..., xₙ) 映射为连续表示序列 z = (z₁, ..., zₙ)。给定 z，解码器随后逐个元素地生成符号输出序列 (y₁, ..., yₘ)。每一步模型都是自回归的，在生成下一个符号时将先前生成的符号作为附加输入。

Transformer 遵循这一整体架构，对编码器和解码器均使用堆叠的自注意力以及逐点全连接层。

### 3.1 编码器与解码器堆栈

**编码器：** 编码器由 N = 6 个相同层堆叠而成。每层有两个子层。第一个是多头自注意力机制，第二个是简单的逐位置全连接前馈网络。在两个子层周围各采用残差连接，随后进行层归一化。即每个子层的输出为 LayerNorm(x + Sublayer(x))，其中 Sublayer(x) 是子层自身实现的函数。为便于这些残差连接，模型中所有子层及嵌入层的输出维度均为 d_model = 512。

**解码器：** 解码器同样由 N = 6 个相同层堆叠而成。除每个编码器层的两个子层外，解码器插入第三个子层，对编码器堆栈的输出执行多头注意力。与编码器类似，每个子层周围采用残差连接，随后进行层归一化。解码器堆栈中的自注意力子层经过修改，以防止位置关注其后续位置。这种掩码加上输出嵌入偏移一个位置的事实，确保位置 i 的预测只能依赖于位置小于 i 的已知输出。

### 3.2 注意力

注意力函数可描述为将一个查询和一组键值对映射为输出，其中查询、键、值和输出都是向量。输出计算为值的加权和，分配给每个值的权重由查询与对应键的兼容性函数计算得出。

#### 3.2.1 缩放点积注意力

输入由维度为 d_k 的查询和键以及维度为 d_v 的值组成。计算查询与所有键的点积，除以 √d_k，并应用 softmax 函数以获得值上的权重。

实际中，注意力函数同时在一组查询上计算，这些查询打包成矩阵 Q。键和值也打包成矩阵 K 和 V：

Attention(Q, K, V) = softmax(QK^T / √d_k) V       （式 1）

两种最常用的注意力函数是加性注意力 [Bahdanau et al., 2014] 和点积（乘性）注意力。点积注意力与此处描述的算法相同，只是多了 1/√d_k 的缩放因子。加性注意力使用带单隐藏层的前馈网络计算兼容性函数。虽然二者理论复杂度相似，但点积注意力在实践中快得多且空间效率更高，因为它可以用高度优化的矩阵乘法代码实现。

对于较小的 d_k 值，两种机制表现相近，但对于较大的 d_k 值，未经缩放的加性注意力优于点积注意力。作者推测，对于较大的 d_k 值，点积数值会变大，将 softmax 函数推入梯度极小的区域。为抵消这一效应，点积被缩放 1/√d_k。

**关于点积为何变大的脚注：** 假设 q 和 k 的各分量是均值为 0、方差为 1 的独立随机变量。那么它们的点积 q · k = Σᵢ₌₁ᵈᵏ qᵢkᵢ 的均值为 0，方差为 d_k。

#### 3.2.2 多头注意力

与其用 d_model 维的键、值和查询执行单一注意力函数，不如将查询、键和值用不同的学习线性投影分别线性投影 h 次到 d_k、d_k 和 d_v 维度，这样更有益。在每个投影后的查询、键和值版本上并行执行注意力函数，产生 d_v 维输出值。将这些拼接并再次投影，得到最终值。

多头注意力使模型能够在不同位置联合关注来自不同表示子空间的信息。使用单个注意力头时，平均会抑制这一点。

MultiHead(Q, K, V) = Concat(head₁, ..., headₕ) W^O
其中 headᵢ = Attention(Q Wᵢ^Q, K Wᵢ^K, V Wᵢ^V)

其中投影参数矩阵为：
- Wᵢ^Q ∈ R^(d_model × d_k)
- Wᵢ^K ∈ R^(d_model × d_k)
- Wᵢ^V ∈ R^(d_model × d_v)
- W^O ∈ R^(h·d_v × d_model)

论文采用 h = 8 个并行注意力头。对每个头，d_k = d_v = d_model / h = 64。由于每个头的维度减小，总计算成本与全维度的单头注意力相近。

#### 3.2.3 注意力在模型中的应用

多头注意力在 Transformer 中以三种方式使用：
1. **编码器-解码器注意力：** 查询来自前一个解码器层，记忆键和值来自编码器输出。这使解码器中的每个位置都能关注输入序列中的所有位置。这模仿了序列到序列模型中典型的编码器-解码器注意力机制。
2. **编码器自注意力：** 所有键、值和查询都来自同一处——编码器前一层的输出。编码器中的每个位置都能关注编码器前一层的所有位置。
3. **解码器带掩码自注意力：** 解码器中的自注意力层允许每个位置关注解码器中直到并包括该位置的所有位置。通过屏蔽（置为 −∞）softmax 输入中对应非法连接的所有值，防止向左的信息流动，以保持自回归特性。

### 3.3 逐位置前馈网络

编码器和解码器中的每一层都包含一个全连接前馈网络，对每个位置分别且相同地应用。它由两个线性变换组成，中间有一个 ReLU 激活。

FFN(x) = max(0, xW₁ + b₁)W₂ + b₂       （式 2）

虽然线性变换在不同位置上相同，但它们逐层使用不同参数。另一种描述方式是将其视为两个核大小为 1 的卷积。输入和输出的维度为 d_model = 512，内层维度为 d_ff = 2048。

### 3.4 嵌入与 Softmax

使用学习式嵌入将输入 token 和输出 token 转换为维度为 d_model 的向量。使用通常的学习式线性变换和 softmax 函数将解码器输出转换为预测的下一 token 概率。两个嵌入层和 softmax 前的线性变换之间共享同一权重矩阵，类似于 [Press & Wolf, 2016]。在嵌入层中，这些权重乘以 √d_model。

### 3.5 位置编码

由于模型不含循环也不含卷积，为使模型能够利用序列的顺序，必须注入一些关于 token 在序列中相对或绝对位置的信息。位置编码被加到编码器和解码器堆栈底部的输入嵌入上。位置编码与嵌入具有相同的维度 d_model，因此二者可以相加。

论文使用不同频率的正弦和余弦函数：

PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

其中 pos 是位置，i 是维度。位置编码的每个维度对应一个正弦波。波长从 2π 到 10000 · 2π 构成等比数列。选择此函数是因为假设它能让模型轻松学会按相对位置关注，因为对任意固定偏移 k，PE(pos+k) 可表示为 PE(pos) 的线性函数。

作者还试验了使用学习式位置嵌入，发现结果几乎相同（见表 3 行 E）。选择正弦版本是因为它可能让模型外推到比训练时遇到的更长的序列长度。

## 4. 为何使用自注意力

使用自注意力的三个考量：
1. 每层的总计算复杂度
2. 可并行化的计算量（以所需的最小顺序操作数衡量）
3. 网络中长程依赖之间的路径长度——输入与输出序列中任意位置组合之间的路径越短，学习长程依赖就越容易

### 表 1：层类型复杂度比较

| 层类型 | 每层复杂度 | 顺序操作 | 最大路径长度 |
|---|---|---|---|
| 自注意力 | O(n² · d) | O(1) | O(1) |
| 循环 | O(n · d²) | O(n) | O(n) |
| 卷积 | O(k · n · d²) | O(1) | O(log_k(n)) |
| 自注意力（受限） | O(r · n · d) | O(1) | O(n/r) |

其中 n 是序列长度，d 是表示维度，k 是卷积的核大小，r 是受限自注意力中邻域的大小。

自注意力层以常数次顺序执行的操作连接所有位置，而循环层需要 O(n) 次顺序操作。在计算复杂度方面，当序列长度 n 小于表示维度 d 时（这在机器翻译中最先进模型使用的句子表示——如词片和字节对表示——中最为常见），自注意力层比循环层更快。

为提升涉及很长序列任务的计算性能，可将自注意力限制为仅考虑输入序列中以相应输出位置为中心、大小为 r 的邻域。这会将最大路径长度增加到 O(n/r)。

核宽 k < n 的单个卷积层并不连接所有输入和输出位置对。要做到这一点，连续核情况下需要 O(n/k) 个卷积层堆栈，扩张卷积情况下需要 O(log_k(n)) 个。可分离卷积大幅降低复杂度，至 O(k · n · d + n · d²)。即使 k = n，可分离卷积的复杂度也等于自注意力层加逐点前馈层的组合，这正是 Transformer 所采用的方法。

作为附带好处，自注意力可能产生更可解释的模型。各个注意力头明显学会执行不同任务，许多头似乎表现出与句子句法和语义结构相关的行为。

## 5. 训练

### 5.1 训练数据与批处理

在标准 WMT 2014 英德数据集上训练，该数据集包含约 450 万句对。句子使用字节对编码，共享源-目标词表约 37000 个 token。对于英法，使用大得多的 WMT 2014 英法数据集，包含 3600 万句，token 切分为 32000 词片词表。句对按近似序列长度批处理在一起。每个训练批次包含一组句对，约含 25000 个源 token 和 25000 个目标 token。

### 5.2 硬件与计划

在一台配备 8 块 NVIDIA P100 GPU 的机器上训练。对于使用论文中所述超参数的基础模型，每个训练步约 0.4 秒。基础模型共训练 10 万步即 12 小时。对于大模型，步时为 1.0 秒。大模型训练 30 万步（3.5 天）。

### 5.3 优化器

Adam 优化器，β₁ = 0.9，β₂ = 0.98，ε = 10⁻⁹。学习率在训练过程中变化：

lrate = d_model^(-0.5) · min(step_num^(-0.5), step_num · warmup_steps^(-1.5))       （式 3）

这对应于在前 warmup_steps 个训练步内线性增加学习率，此后按步数的逆平方根成比例减小。warmup_steps = 4000。

### 5.4 正则化

训练中采用三类正则化：

**残差 Dropout：** 对每个子层的输出应用 dropout，在其加到子层输入并归一化之前。此外，对编码器和解码器堆栈中嵌入与位置编码之和应用 dropout。基础模型的比率 P_drop = 0.1。

**标签平滑：** 训练中采用值为 ε_ls = 0.1 的标签平滑。这会损害困惑度，因为模型学得更不确定，但提升了准确率和 BLEU 分数。

## 6. 结果

### 6.1 机器翻译

#### 表 2：机器翻译结果（newstest2014）

| 模型 | EN-DE BLEU | EN-FR BLEU | EN-DE FLOPs | EN-FR FLOPs |
|---|---|---|---|---|
| ByteNet | 23.75 | — | — | — |
| Deep-Att + PosUnk | — | 39.2 | — | 1.0 · 10²⁰ |
| GNMT + RL | 24.6 | 39.92 | 2.3 · 10¹⁹ | 1.4 · 10²⁰ |
| ConvS2S | 25.16 | 40.46 | 9.6 · 10¹⁸ | 1.5 · 10²⁰ |
| MoE | 26.03 | 40.56 | 2.0 · 10¹⁹ | 1.2 · 10²⁰ |
| Deep-Att + PosUnk 集成 | — | 40.4 | — | 8.0 · 10²⁰ |
| GNMT + RL 集成 | 26.30 | 41.16 | 1.8 · 10²⁰ | 1.1 · 10²¹ |
| ConvS2S 集成 | 26.36 | 41.29 | 7.7 · 10¹⁹ | 1.2 · 10²¹ |
| **Transformer（基础）** | **27.3** | **38.1** | **3.3 · 10¹⁸** | — |
| **Transformer（大）** | **28.4** | **41.8** | **2.3 · 10¹⁹** | — |

在 WMT 2014 英译德任务上，大型 Transformer 模型比此前报告的最佳模型（包括集成模型）高出 2.0 BLEU 以上，建立了 28.4 的新最优 BLEU 成绩。训练在 8 块 P100 GPU 上耗时 3.5 天。即便是基础模型也超越了此前发布的所有模型和集成模型，且训练成本仅为任何具竞争力模型的一小部分。

在 WMT 2014 英译法任务上，大模型达到 41.0 的 BLEU 分数，超越所有此前发布的单模型，训练成本不到此前最优模型的 1/4。用于英译法训练的 Transformer（大）模型使用 dropout 比率 P_drop = 0.1，而非 0.3。

**推理细节：**
- 基础模型：对最后 5 个检查点取平均，每 10 分钟写入一次
- 大模型：对最后 20 个检查点取平均
- 束搜索，束大小 4，长度惩罚 α = 0.6
- 最大输出长度：输入长度 + 50，提前终止
- 训练成本估算使用的 GPU FLOPS 值：2.8（K80）、3.7（K40）、6.0（M40）、9.5（P100）TFLOPS

### 6.2 模型变体

在英译德翻译开发集（newstest2013）上测量变体。使用束搜索但不做检查点平均。困惑度按词片（字节对编码）计算，不应与按词的困惑度比较。

#### 表 3：模型变体

| 变体 | N | d_model | d_ff | h | d_k | d_v | P_drop | ε_ls | 步数 | PPL（dev） | BLEU（dev） | 参数量（M） |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 6 | 512 | 2048 | 8 | 64 | 64 | 0.1 | 0.1 | 100K | 4.92 | 25.8 | 65 |
| (A) h=1 | | | | 1 | 512 | 512 | | | | 5.29 | 24.9 | |
| (A) h=4 | | | | 4 | 128 | 128 | | | | 5.00 | 25.5 | |
| (A) h=16 | | | | 16 | 32 | 32 | | | | 4.91 | 25.8 | |
| (A) h=32 | | | | 32 | 16 | 16 | | | | 5.01 | 25.4 | |
| (B) d_k=16 | | | | | 16 | | | | | 5.16 | 25.1 | 58 |
| (B) d_k=32 | | | | | 32 | | | | | 5.01 | 25.4 | 60 |
| (C) N=2 | 2 | | | | | | | | | 6.11 | 23.7 | 36 |
| (C) N=4 | 4 | | | | | | | | | 5.19 | 25.3 | 50 |
| (C) N=8 | 8 | | | | | | | | | 4.88 | 25.5 | 80 |
| (C) d_model=256 | | 256 | | | 32 | 32 | | | | 5.75 | 24.5 | 28 |
| (C) d_model=1024 | | 1024 | | | 128 | 128 | | | | 4.66 | 26.0 | 168 |
| (C) d_ff=1024 | | | 1024 | | | | | | | 5.12 | 25.4 | 53 |
| (C) d_ff=4096 | | | 4096 | | | | | | | 4.75 | 26.2 | 90 |
| (D) P_drop=0.0 | | | | | | | 0.0 | | | 5.77 | 24.6 | |
| (D) P_drop=0.2 | | | | | | | 0.2 | | | 4.95 | 25.5 | |
| (D) ε_ls=0.0 | | | | | | | | 0.0 | | 4.67 | 25.3 | |
| (D) ε_ls=0.2 | | | | | | | | 0.2 | | 5.47 | 25.7 | |
| (E) 位置嵌入 | | | | | | | | | | 4.92 | 25.7 | |
| **big** | **6** | **1024** | **4096** | **16** | — | — | **0.3** | — | **300K** | **4.33** | **26.4** | **213** |

关键发现：
- **(A)** 改变注意力头数（保持计算量不变）：单头注意力比最佳设置差 0.9 BLEU。头数过多质量也会下降。
- **(B)** 减小注意力键大小 d_k 会损害模型质量，表明确定兼容性并不容易，比点积更复杂的兼容性函数可能有益。
- **(C)** 更大的模型更好。
- **(D)** Dropout 对避免过拟合非常有帮助。
- **(E)** 用学习式位置嵌入替换正弦位置编码，结果与基础模型几乎相同。

### 6.3 英语成分句法分析

用于评估 Transformer 能否泛化到其他任务。该任务存在特定挑战：输出受强结构约束，且明显长于输入。RNN 序列到序列模型在小数据情形下一直无法达到最优结果。

在 Penn Treebank 的华尔街日报（WSJ）部分（约 4 万训练句）上训练了一个 d_model = 1024 的 4 层 Transformer。还在半监督设置下训练，使用更大的高置信度和 BerkeleyParser 语料库，约含 1700 万句。仅 WSJ 设置词表 16K token，半监督设置词表 32K token。束大小 21，α = 0.3。最大输出长度：输入长度 + 300。

#### 表 4：英语成分句法分析结果（WSJ 第 23 节 F1）

| 解析器 | 训练 | F1 |
|---|---|---|
| Vinyals & Kaiser et al. (2014) | 仅 WSJ，判别式 | 88.3 |
| Petrov et al. (2006) | 仅 WSJ，判别式 | 90.4 |
| Zhu et al. (2013) | 仅 WSJ，判别式 | 90.4 |
| Dyer et al. (2016) | 仅 WSJ，判别式 | 91.7 |
| **Transformer（4 层）** | **仅 WSJ，判别式** | **91.3** |
| Zhu et al. (2013) | 半监督 | 91.3 |
| Huang & Harper (2009) | 半监督 | 91.3 |
| McClosky et al. (2006) | 半监督 | 92.1 |
| Vinyals & Kaiser et al. (2014) | 半监督 | 92.1 |
| **Transformer（4 层）** | **半监督** | **92.7** |
| Luong et al. (2015) | 多任务 | 93.0 |
| Dyer et al. (2016) | 生成式 | 93.3 |

尽管缺乏针对任务的调优，模型表现出人意料地好，取得了优于此前所有报告模型的结果，唯一例外是循环神经网络文法 [Dyer et al., 2016]。即使仅在 4 万句的 WSJ 训练集上训练，Transformer 也优于 BerkeleyParser。

## 7. 结论

Transformer 是第一个完全基于注意力的序列转换模型，用多头自注意力替代了编码器-解码器架构中最常用的循环层。

对于翻译任务，Transformer 的训练速度可显著快于基于循环或卷积层的架构。在 WMT 2014 英译德和英译法两项翻译任务上，均达到了新的最优水平。在前一任务中，最佳模型甚至超越了此前报告的所有集成模型。

作者计划将 Transformer 应用于其他任务，将其扩展到文本以外的输入输出模态，并研究局部受限的注意力机制，以高效处理图像、音频和视频等大型输入和输出。使生成过程更少顺序化是另一个研究目标。

代码地址：https://github.com/tensorflow/tensor2tensor

## 附录：注意力可视化

**图 3：** 第 5/6 层编码器自注意力中注意力机制跟踪长距离依赖的一个例子。许多注意力头关注动词 "making" 的一个远距离依赖，补全短语 "making...more difficult"。仅展示 "making" 一词的注意力。不同颜色代表不同的头。

**图 4：** 同样在第 5/6 层的两个注意力头，显然参与了指代消解。"its" 一词非常清晰地关注 "The Law"，解决了物主代词的指代。仅展示注意力头 5 和 6 中来自 "its" 一词的孤立注意力。

**图 5：** 许多注意力头表现出似乎与句子结构相关的行为。来自第 5/6 层编码器自注意力中两个不同头的两个例子。这些头明显学会了执行不同任务。
