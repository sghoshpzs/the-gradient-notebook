---
title: "Efficient Attention: KV Cache, MQA, GQA & FlashAttention"
status: deep
description: "Make long-context attention practical: KV cache, sliding-window attention, multi-query and grouped-query attention, and FlashAttention, with measurements."
---

Self-attention costs time and memory that grow with the **square** of the sequence length, and at generation time a model must keep the keys and values of every past token. This post follows the tricks that made long-context LLMs practical, in the order they were developed, and measures each one on [our small GPT](gpt.md):

- the **KV cache**: never recompute the past during generation, and how big that cache gets;
- **sliding-window attention**: cache only the last \(w\) tokens;
- **multi-query** and **grouped-query attention**: share keys and values across heads, and convert an existing model by **uptraining**;
- **FlashAttention**: exact attention that is fast because it respects the GPU memory hierarchy, built on the **online softmax**.

!!! abstract "Syllabus"
    **Large Language Models, Unit 3:** advanced attention mechanisms: KV cache, sliding window attention, MQA, GQA, FlashAttention (Lecture 10). **Generative AI Applications, Module 1:** training and serving LLMs efficiently.

    **Prerequisites:** [Self-Attention](../transformers/self-attention.md), [Multi-Head Attention & Positional Encoding](../transformers/multihead-positional.md), [GPT: Causal LM Pre-training](gpt.md) (the causal mask, generation), [Decoding Strategies](decoding-strategies.md).

!!! info "The experiments on this page"
    All on 4 CPU cores with our text8 GPT (4 layers, \(d = 256\), 4 heads of size 64, 128-token context, held-out loss 4.696 nats per token): generation speed with and without a KV cache; held-out loss when the attention window is cut; converting the model to GQA and MQA by mean-pooling key/value heads, then uptraining for 300 steps; and a NumPy FlashAttention checked against exact attention.

## Why do we need efficient attention?

Self-attention compares every token with every other token. For a sequence of \(N\) tokens and model width \(d\), one attention layer does

\[
\underbrace{QK^\top}_{N \times d \,\cdot\, d \times N:\; N^2 d \text{ mult-adds}} \;\rightarrow\; \underbrace{\operatorname{softmax}}_{N^2} \;\rightarrow\; \underbrace{PV}_{N \times N \,\cdot\, N \times d:\; N^2 d}
\]

so time is \(O(N^2 d)\) and the score matrix needs \(O(N^2)\) memory per head. The space is often written as \(O(3Nd + N^2)\): \(Q\), \(K\), \(V\) plus the \(N\times N\) matrix. Three different costs grow from this:

| Where it hurts | What grows | Fix in this post |
|---|---|---|
| **generation**: each new token recomputes attention over the whole prefix | repeated work, \(O(N^2 d)\) per token without caching | **KV cache** (§1) |
| **memory at inference**: the cache itself grows with length, layers, heads and batch | \(2 \cdot L \cdot h \cdot d_h \cdot N\) numbers per sequence | **sliding window** (§2), **MQA** (§3), **GQA** (§4) |
| **training and long prompts**: the \(N\times N\) matrix is written to and read from slow GPU memory several times | memory traffic, not arithmetic | **FlashAttention** (§5) |

!!! note "Two kinds of efficiency"
    KV cache, MQA, GQA and FlashAttention are **exact or near-exact**: they compute (almost) the same attention faster or with less memory. Sliding window changes **what** is computed: each token sees only its last \(w\) neighbours. Sparse and linear-attention variants (Longformer, BigBird, Performer) belong to the second kind and are listed at the end.

## How the ideas evolved

```mermaid
flowchart TD
    A["Full causal attention<br/>O(N²d) per sequence"] -- "generation recomputes<br/>the whole prefix every step" --> B["KV cache<br/>store K, V of past tokens"]
    B -- "cache grows with length N" --> C["Sliding-window attention<br/>keep only the last w tokens"]
    B -- "cache grows with the number of heads h" --> D["Multi-query attention (2019)<br/>one K, V head shared by all queries"]
    D -- "quality drops, training can be unstable" --> E["Grouped-query attention (2023)<br/>g K, V heads; uptrain from MHA"]
    E -- "the N×N matrix still crosses<br/>slow GPU memory many times" --> F["FlashAttention (2022)<br/>fused, tiled kernel + online softmax"]
    style F fill:#3c5ac8
    F["<span style='color:#fff'>FlashAttention (2022)<br/>fused, tiled kernel + online softmax</span>"]
```

## 1. KV cache

!!! question "Why needed?"
    A decoder generates one token at a time. Without a cache, step \(t\) runs the model on all \(t\) tokens again, although the keys and values of the first \(t-1\) tokens have not changed.

Take the example *"I love machine learning"*. In **training**, all four rows of the causal score matrix are computed at once, and each row predicts a different next token:

| Row | Query sees | Predicts |
|---|---|---|
| 1 | I | love |
| 2 | I love | machine |
| 3 | I love machine | learning |
| 4 | I love machine learning | the next token |

In **inference**, after the prompt only the **last row** is needed: the new token's query against all keys. Rows 1–3 were already used at earlier steps. And because the mask is causal, the keys and values of old tokens never change when new tokens arrive. So we keep them:

```mermaid
flowchart TD
    X["new token x_t"] --> P["project: q_t, k_t, v_t"]
    P --> A["append k_t, v_t to the cache<br/>K = [k_1 … k_t], V = [v_1 … v_t]"]
    A --> S["scores q_t Kᵀ / √d_h  (1 × t)"]
    S --> O["softmax, then × V  →  output (1 × d_h)"]
```

Per new token and per layer, the work drops from \(O(t^2 d)\) (recompute everything) to \(O(t\,d)\) (one row). The price is memory:

\[
\text{KV cache} = 2 \times L \times h_{kv} \times d_h \times N \times b \times \text{bytes per number},
\]

where the 2 counts keys and values, \(L\) = number of layers, \(h_{kv}\) = number of key/value heads, \(d_h\) = head size, \(N\) = tokens in the sequence and \(b\) = batch size.

!!! example "How big is the cache?"
    In 16-bit numbers (2 bytes), per token:

    | Model | \(L\) | \(h_{kv}\) | \(d_h\) | per token | for 4,096 tokens |
    |---|---|---|---|---|---|
    | Llama-2-7B (MHA) | 32 | 32 | 128 | \(2\cdot32\cdot32\cdot128\cdot2 = 524{,}288\) B = 0.5 MB | 2.0 GB |
    | Llama-2-70B (GQA, 8 KV heads) | 80 | 8 | 128 | 0.31 MB | 1.25 GB |
    | the same 70B with full MHA (64 heads) | 80 | 64 | 128 | 2.5 MB | 10 GB |
    | Mistral-7B (GQA, 8 KV heads) | 32 | 8 | 128 | 0.125 MB | 0.5 GB |

    A batch of 32 such sequences on Llama-2-7B needs 64 GB of cache alone, more than the 13.5 GB of weights. At serving time, the cache, not the weights, limits batch size and context length. That is why §2–§4 all shrink it.

!!! example "Measured: generation with and without a cache"
    We generated 1,000 tokens greedily with a model of our GPT's shape (4 layers, \(d = 256\), 4 heads; context extended to 1,024; random weights, since speed does not depend on them) on 4 CPU cores, once re-running the whole prefix at every step and once with a KV cache:

    <figure markdown="span">
      ![Time per generated token against position, with and without a KV cache](img/kv-cache-latency.svg){ width="680" }
      <figcaption>Without a cache, the time per token grows linearly with the prefix (the whole prefix is recomputed); with a cache it stays almost flat.</figcaption>
    </figure>

    | position of the new token | 10 | 100 | 500 | 1,000 |
    |---|---|---|---|---|
    | no cache (ms per token) | 2.2 | 4.1 | 18.7 | 34.6 |
    | KV cache (ms per token) | 0.8 | 0.9 | 1.4 | 1.2 |

    Total: **19.5 s vs 1.1 s**, 17× faster. The logits of the two methods agree to \(1.4\times10^{-6}\) (checked on 300 positions), so the cache is exact. The cached time still grows slowly, because the new query is compared with \(t\) cached keys; at this small size the fixed cost of the feed-forward layers dominates. The cache for 1,000 tokens is \(2 \times 4 \times 4 \times 64 \times 1{,}000 = 2.05\)M numbers (8.2 MB in fp32).

<figure markdown="span" class="slide-fig">
  ![Attention for the newest token without and with a KV cache](img/slides/l10-kv-cache.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> One decoding step with and without a KV cache: only the new token's query, key and value are computed. <span class="slide-src">LLM Lecture 10, slide 8 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

!!! failure "Drawback"
    Time per token is now linear in \(t\), but **memory** grows linearly with sequence length, layers, heads and batch. Long contexts and large batches run out of GPU memory.

!!! success "What came next"
    Limit **how many tokens** are cached (sliding window), or **how many heads** are cached (MQA, GQA).

## 2. Sliding-window attention

!!! question "Why needed?"
    Most of a token's attention goes to nearby tokens. If each token attends only to the last \(w\) tokens, both the compute and the cache stop growing with \(N\).

Each query \(i\) attends to keys \(j\) with \(i - w < j \le i\): a band of width \(w\) along the diagonal of the causal mask (Longformer, Beltagy et al. 2020; Mistral-7B uses \(w = 4{,}096\)).

| | Full causal | Sliding window \(w\) |
|---|---|---|
| time per layer | \(O(N^2 d)\) | \(O(N w d)\) |
| KV cache | \(2Nd\) numbers per layer | \(2wd\): a **rolling buffer**, old entries overwritten |
| what one token sees | all \(N\) previous tokens | \(w\) tokens directly, about \(L \cdot w\) through \(L\) stacked layers |

The last row is the key: layer 1 mixes positions \(i-w+1 \dots i\); layer 2 sees layer-1 outputs that each already mixed \(w\) tokens, so information can travel up to \(2w\) back, and after \(L\) layers up to \(L w\). Mistral's 32 layers × 4,096 give a theoretical reach of about 131k tokens with a 4,096-entry cache. (In practice the signal gets weaker with each hop.)

!!! example "Worked mask, w = 3, N = 5"
    Row \(i\) attends to the ✓ positions:

    | query \ key | 1 | 2 | 3 | 4 | 5 |
    |---|---|---|---|---|---|
    | 1 | ✓ | | | | |
    | 2 | ✓ | ✓ | | | |
    | 3 | ✓ | ✓ | ✓ | | |
    | 4 | | ✓ | ✓ | ✓ | |
    | 5 | | | ✓ | ✓ | ✓ |

    The rolling cache holds 3 entries; when token 4 arrives, token 1's key and value are overwritten.

!!! example "Measured: shrinking the window of a model trained with full attention"
    We took our trained GPT (128-token context, full causal attention) and, **without retraining**, limited every layer to a window of the last \(w\) tokens. Held-out loss (nats per token, 200 sequences of 128 tokens):

    | window \(w\) | 4 | 8 | 16 | 32 | 64 | 128 (full) |
    |---|---|---|---|---|---|---|
    | loss | 5.513 | 5.122 | 4.890 | 4.761 | 4.707 | 4.696 |

    With \(w = 32\) the loss rises only 0.065 nats (1.4%), and \(w = 64\) is within 0.011 of full attention: most of what the model uses is local. But \(w = 4\) costs 0.82 nats: the distant context does carry information. (Models like Mistral are **trained** with the window, so they learn to pass information through the layers; ours was not, so this is a lower bound on what a window can do.)

<figure markdown="span" class="slide-fig">
  ![Full n squared attention vs sliding-window attention masks](img/slides/l10-sliding-window.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Full attention vs a sliding window along the diagonal. <span class="slide-src">LLM Lecture 10, slide 9 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

!!! failure "Drawback"
    Information outside the window reaches a token only indirectly, through several layers, and fades. Tasks that need an exact fact from far back (retrieving a name from page 1) suffer. Models usually mix windowed layers with some global ones, or use full attention when memory allows.

!!! success "What came next"
    Keep full attention but make each cached token cheaper: share keys and values across heads.

## 3. Multi-query attention (MQA)

!!! question "Why needed?"
    In multi-head attention (MHA), each of the \(h\) heads has its own \(K\) and \(V\), so the cache stores \(h\) copies per layer. During generation the GPU spends most of its time **loading** this cache from memory, not computing with it.

Shazeer (2019) keeps \(h\) query heads but **one** key head and **one** value head shared by all of them:

\[
\text{head}_i = \operatorname{softmax}\!\left(\frac{Q W_i^{Q} \,(K W^{K})^\top}{\sqrt{d_h}}\right) V W^{V}, \qquad i = 1,\dots,h,
\]

where only \(W_i^Q\) depends on the head \(i\); \(W^K\) and \(W^V\) (each \(d \times d_h\)) are shared.

| | MHA | MQA |
|---|---|---|
| query heads | \(h\) | \(h\) |
| key/value heads | \(h\) | 1 |
| K, V projection parameters per layer | \(2 d^2\) | \(2 d\, d_h = 2d^2/h\) |
| KV cache | \(2 L h d_h N\) | \(2 L d_h N\): **\(h\) times smaller** |

<figure markdown="span" class="slide-fig">
  ![Multi-head vs multi-query attention](img/slides/l10-mqa.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Multi-query attention keeps one key and one value head, shrinking the KV cache by a factor of h. <span class="slide-src">LLM Lecture 10, slide 13 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

!!! failure "Drawback"
    There are two costs: a **decline in quality** (all heads must share one notion of "what to retrieve") and **training instability**. And a model trained with MHA cannot simply be switched to MQA.

!!! success "What came next"
    A middle ground between \(h\) KV heads and 1, and a cheap way to convert existing MHA checkpoints: **grouped-query attention** with **uptraining**.

## 4. Grouped-query attention (GQA) and uptraining

!!! question "Why needed?"
    MQA saves the most memory but loses quality; MHA keeps quality but has the largest cache. GQA (Ainslie et al., 2023) interpolates.

The \(h\) query heads are split into \(g\) groups; the heads in a group share one key head and one value head. \(g = h\) is MHA, \(g = 1\) is MQA. Llama-2-70B uses \(h = 64\) query heads and \(g = 8\) KV heads: an 8× smaller cache.

<figure markdown="span">
  ![Query heads sharing key and value heads in MHA, GQA-2 and MQA](img/mha-gqa-mqa.svg){ width="680" }
  <figcaption>Four query heads with 4, 2 or 1 key/value heads. The KV cache stores only the top row, so GQA-2 halves it and MQA divides it by 4.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Multi-head, grouped-query and multi-query attention](img/slides/l10-gqa.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Multi-head, grouped-query and multi-query attention side by side. <span class="slide-src">LLM Lecture 10, slide 17 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

**Uptraining.** Instead of training a GQA model from scratch, take a trained MHA checkpoint and

1. build each group's key projection as the **mean** of the key projections of the heads in that group (same for values): \(W^K_{\text{group}} = \frac{1}{h/g}\sum_{i \in \text{group}} W^K_i\);
2. continue pre-training for a small fraction \(\alpha\) of the original steps.

Ainslie et al. found mean-pooling better than keeping one head or random initialisation, and \(\alpha = 5\%\) enough for GQA-8 to come close to the MHA-XXL (T5) quality while running almost as fast as MQA. Their T5-XXL numbers:

| Model | inference time per sample (s) | average score |
|---|---|---|
| MHA-Large | 0.37 | 46.0 |
| MHA-XXL | 1.51 | 47.2 |
| MQA-XXL | 0.24 | 46.6 |
| GQA-8-XXL | 0.28 | 47.1 |

!!! example "Measured: uptraining our GPT to GQA and MQA"
    We converted our trained GPT (4 heads) by mean-pooling its key and value projections into 2 groups (GQA-2) or 1 (MQA), then continued pre-training each model for 300 steps (5% of the original 6,000, the \(\alpha\) the paper recommends) at a small learning rate. For a fair comparison the MHA model was trained the same extra 300 steps.

    <figure markdown="span">
      ![Held-out loss during uptraining for MHA, GQA-2 and MQA](img/gqa-uptraining.svg){ width="680" }
      <figcaption>Mean-pooling alone hurts (step 0), and most of the loss is recovered within 100 steps. With fewer KV heads, more quality is lost.</figcaption>
    </figure>

    | | KV heads | K, V parameters (4 layers) | cache per token | loss after pooling | after 300 steps |
    |---|---|---|---|---|---|
    | MHA | 4 | 526,336 | 2,048 numbers | 4.696 | 4.706 |
    | GQA-2 | 2 | 263,168 | 1,024 | 5.309 | 4.767 |
    | MQA | 1 | 131,584 | 512 | 5.694 | 4.884 |

    The pattern matches Ainslie et al.: GQA keeps most of the quality (+0.06 nats over MHA) at half the cache, while MQA loses more (+0.18 nats) for a 4× smaller cache. (The MHA loss rises slightly from 4.696 because restarting the learning-rate schedule disturbs a model that had already converged; it is the right baseline for the other two.)

<figure markdown="span" class="slide-fig">
  ![Uptraining: mean-pooling key heads, and performance vs uptraining proportion](img/slides/l10-uptraining.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Uptraining converts MHA to MQA by mean-pooling the key and value projections, then training briefly (results from Ainslie et al., 2023). <span class="slide-src">LLM Lecture 10, slide 15 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

!!! failure "Drawback"
    MQA and GQA shrink the cache but not the **computation**: every query head still computes an \(N \times N\) score matrix, so the computational load hardly drops. And some quality loss remains.

!!! success "What came next"
    Make the computation itself fast by changing **how** attention uses GPU memory: FlashAttention.

## 5. FlashAttention

!!! question "Why needed?"
    On a GPU, attention is limited by **memory traffic**, not arithmetic. Standard attention writes the \(N \times N\) matrix to slow memory and reads it back for each step (scale, mask, softmax, dropout, matmul).

### The GPU memory hierarchy

| Memory | Size (A100) | Bandwidth |
|---|---|---|
| on-chip SRAM | 20 MB (192 KB per streaming multiprocessor × 108) | about 19 TB/s |
| HBM (the "GPU memory") | 40–80 GB | 1.5–2.0 TB/s |
| CPU DRAM | > 1 TB | 12.8 GB/s |

SRAM is about 10× faster than HBM but about 2,000× smaller. Every operation in the standard implementation does *read from HBM → compute → write to HBM*:

1. read \(Q, K\) → compute \(S = QK^\top\) → write \(S\) (\(N \times N\)),
2. read \(S\) → mask → write \(S'\),
3. read \(S'\) → softmax → write \(P\),
4. read \(P, V\) → compute \(O = PV\) → write \(O\).

<figure markdown="span" class="slide-fig">
  ![GPU memory pyramid: SRAM, HBM, DRAM](img/slides/l10-gpu-memory.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> The GPU memory hierarchy: small fast SRAM, larger HBM, and CPU DRAM. <span class="slide-src">LLM Lecture 10, slide 20 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

### Idea 1: a fused kernel

Do all four steps in one GPU kernel, keeping the intermediate values in SRAM: read \(Q, K, V\) once, write \(O\) once. The \(N \times N\) matrices never touch HBM. The paper's bar chart (GPT-2 attention) shows the PyTorch matmul, dropout, softmax and mask steps taking about 15 ms in total against about 2 ms for the fused kernel.

### Idea 2: tiling

The whole \(N \times N\) matrix does not fit in SRAM for long sequences. So split \(Q\) into row blocks of size \(B_r\) and \(K, V\) into blocks of size \(B_c\), sized to fit SRAM. For each query block, loop over the key/value blocks, and accumulate the output.

<figure markdown="span" class="slide-fig">
  ![FlashAttention tiling: outer loop over K,V blocks, inner loop over Q blocks](img/slides/l10-flash-tiling.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> FlashAttention's tiling: blocks of K, V and Q are copied to SRAM, computed there, and written back. <span class="slide-src">LLM Lecture 10, slide 24 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

### Idea 3: the online softmax

The obstacle: softmax needs the **whole row** for its denominator \(\sum_j e^{s_j}\), but a tile only sees a few columns. The fix keeps three running numbers per query row: the running maximum \(m\), the running denominator \(\ell\) and the running (unnormalised) output \(o\). When a new block of scores \(s\) arrives:

\[
m' = \max(m, \max_j s_j), \qquad
\ell' = e^{m - m'}\,\ell + \sum_j e^{s_j - m'}, \qquad
o' = e^{m - m'}\, o + \sum_j e^{s_j - m'}\, v_j,
\]

and at the end \(O = o / \ell\). The factor \(e^{m - m'}\) rescales what was summed before when a larger score appears; subtracting the max keeps every exponential \(\le 1\), so nothing overflows.

!!! example "A small example, one key at a time"
    \(q = [1]\), \(K = [1, 2, 3]\), \(V = [2, 4, 8]\) (so \(d = 1\) and \(\sqrt{d} = 1\)). The exact answer is

    \[
    O = \frac{2e^1 + 4e^2 + 8e^3}{e^1 + e^2 + e^3} = \frac{5.437 + 29.556 + 160.684}{2.718 + 7.389 + 20.086} = \frac{195.677}{30.193} = 6.4809.
    \]

    Process one key at a time with the running statistics:

    | step | score \(s\) | running max \(m\) | rescale \(e^{m_{\text{old}} - m}\) | \(\ell\) | \(o\) | \(o/\ell\) so far |
    |---|---|---|---|---|---|---|
    | key 1 | 1 | 1 | — | \(e^{0} = 1\) | \(1 \times 2 = 2\) | 2.0000 |
    | key 2 | 2 | 2 | \(e^{-1} = 0.3679\) | \(0.3679 + 1 = 1.3679\) | \(0.3679 \times 2 + 4 = 4.7358\) | 3.4621 |
    | key 3 | 3 | 3 | \(e^{-1} = 0.3679\) | \(0.3679 \times 1.3679 + 1 = 1.5032\) | \(0.3679 \times 4.7358 + 8 = 9.7422\) | **6.4809** |

    The final \(o/\ell = 9.7422/1.5032 = 6.4809\), the exact value, although no step ever saw all three scores together. (Our NumPy run of this example prints the same numbers to 15 digits.) A simpler version keeps \(D\) and \(N\) without the max: \(D = e^1 \to e^1 + e^2 \to e^1+e^2+e^3\), which is the same quantity scaled by \(e^{m}\).

??? note "Why the rescaling is exact (proof by induction)"
    Claim: after processing keys \(1..t\), \(m_t = \max_{j\le t} s_j\), \(\ell_t = \sum_{j \le t} e^{s_j - m_t}\) and \(o_t = \sum_{j\le t} e^{s_j - m_t} v_j\).

    True for \(t = 0\) with \(m_0 = -\infty\), \(\ell_0 = 0\), \(o_0 = 0\). Suppose it holds for \(t\). Then

    \[
    e^{m_t - m_{t+1}} \ell_t + e^{s_{t+1} - m_{t+1}} = \sum_{j \le t} e^{s_j - m_t + m_t - m_{t+1}} + e^{s_{t+1} - m_{t+1}} = \sum_{j \le t+1} e^{s_j - m_{t+1}} = \ell_{t+1},
    \]

    and the same algebra with \(v_j\) gives \(o_{t+1}\). At the end, \(o_N / \ell_N = \sum_j e^{s_j - m}v_j / \sum_j e^{s_j - m} = \operatorname{softmax}(s)\,V\), because the common factor \(e^{-m}\) cancels. A block of keys at once is the same argument with a sum over the block.

### Cost

| | Standard attention | FlashAttention |
|---|---|---|
| arithmetic (FLOPs) | \(O(N^2 d)\) | \(O(N^2 d)\), plus a little recomputation in the backward pass |
| extra memory | \(O(N^2)\) for \(S\) and \(P\) | \(O(N)\): only \(m\) and \(\ell\) per row |
| HBM reads/writes | \(\Theta(Nd + N^2)\) | \(\Theta(N^2 d^2 / M)\), \(M\) = SRAM size |

For typical \(d = 64\)–128 and \(M \approx 100\) KB, \(d^2/M\) is much less than 1, so FlashAttention moves many times fewer bytes. Reported results (Dao et al., 2022): BERT-large training 15% faster than the MLPerf 1.1 record (17.4 vs 20.0 minutes), GPT-2 3× faster, and longer contexts (up to 64k) that previously ran out of memory.

!!! note "Common mistakes"
    - FlashAttention **time** is sometimes given as \(O(N \cdot d)\). The arithmetic is still \(O(N^2 d)\): every query is compared with every key. What becomes linear is the **extra memory**, \(O(N)\) (or \(O(Nd)\) counting \(Q, K, V, O\) themselves). FlashAttention is faster because it moves fewer bytes, not because it does less arithmetic.
    - Simplified "summary statistics" versions keep a running denominator \(D\) without the running **maximum**. That is correct algebra, but in floating point \(e^{s}\) overflows for scores above about 88 (fp32) or 11 (fp16). The real algorithm also tracks \(m\), as above.

!!! example "FlashAttention in NumPy"
    We implemented the tiled forward pass (code below) and compared it with ordinary softmax attention on random \(Q, K, V\) with \(d = 64\):

    | \(N\) | max \(\lvert O_{\text{flash}} - O_{\text{exact}} \rvert\) | floats moved, standard | floats moved, tiled (\(B = 64\)) |
    |---|---|---|---|
    | 256 | \(6.1\times10^{-16}\) | 0.46M | 0.16M |
    | 1,024 | \(2.9\times10^{-16}\) | 6.55M | 2.23M |
    | 4,096 | \(1.5\times10^{-16}\) | 101.7M | 34.1M |

    The result is exact to floating-point round-off. "Floats moved" counts reads and writes to the slow memory: for standard attention \(3Nd\) to read \(Q, K, V\), \(6N^2\) to write and read the score matrix in three passes (scores, masked scores, probabilities) and \(Nd\) for the output; for the tiled version, \(Q\) and \(O\) once and \(K, V\) once per query block. Bigger tiles move less, as long as a tile fits in SRAM:

    | tile size \(B\) (\(N = 4{,}096\), \(d = 64\)) | floats moved | vs standard | SRAM per tile (fp16) |
    |---|---|---|---|
    | 64 | 34.1M | 3.0× less | 41 KB |
    | 128 | 17.3M | 5.9× less | 98 KB |
    | 256 | 8.9M | 11.4× less | 262 KB (too big for one A100 SM: 192 KB) |

    This is the \(\Theta(N^2 d^2/M)\) behaviour: the larger the SRAM \(M\), the larger the tile and the fewer passes over \(K\) and \(V\). (NumPy on a CPU cannot show the wall-clock gain; that needs the fused GPU kernel.)

!!! failure "Drawback"
    So, is the problem finally solved? Not quite. FlashAttention is a hand-written **GPU kernel**. It needs fast shared memory and tensor cores, was first written for NVIDIA (Ampere, Volta...) in CUDA and must be rewritten for AMD (ROCm) or Intel (SYCL), and any **new attention variant** needs a new fused kernel. It also leaves the \(O(N^2)\) arithmetic: very long contexts are still expensive.

!!! success "What came next"
    FlashAttention-2 (2023) re-partitions work across GPU threads for about 2× more speed; FlashAttention-3 (2024) uses Hopper GPU features. At serving time, **PagedAttention** (vLLM) stores the KV cache in fixed-size pages like virtual memory, and **speculative decoding** generates several tokens per large-model step; both belong to efficient inference. To reduce the quadratic arithmetic itself, sparse attention (Longformer, BigBird) and linear attention (Performer, and state-space models like Mamba) change the attention function.

## Code

=== "From scratch"

    ```python
    import numpy as np
    rng = np.random.default_rng(0)

    def softmax(s):
        e = np.exp(s - s.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)

    # ---- 1. KV cache: decoding one token at a time gives the same output as full causal attention
    d, h, g, N = 64, 8, 2, 10                       # h query heads, g key/value groups (GQA)
    dh = d // h
    Wq = rng.normal(0, d**-0.5, (d, d)); Wk = rng.normal(0, d**-0.5, (d, g * dh)); Wv = rng.normal(0, d**-0.5, (d, g * dh))
    X = rng.normal(size=(N, d))

    def attend(q, K, V):                            # q: (h, dh); K, V: (t, g, dh)
        K = np.repeat(K, h // g, axis=1); V = np.repeat(V, h // g, axis=1)   # each group serves h/g heads
        s = np.einsum("hd,thd->ht", q, K) / np.sqrt(dh)
        return np.einsum("ht,thd->hd", softmax(s), V).reshape(-1)

    full = np.stack([attend((X[t] @ Wq).reshape(h, dh),
                            (X[:t + 1] @ Wk).reshape(-1, g, dh), (X[:t + 1] @ Wv).reshape(-1, g, dh))
                     for t in range(N)])

    K_cache, V_cache, out = [], [], []
    for t in range(N):                               # generation: project only the NEW token
        K_cache.append((X[t] @ Wk).reshape(g, dh)); V_cache.append((X[t] @ Wv).reshape(g, dh))
        out.append(attend((X[t] @ Wq).reshape(h, dh), np.array(K_cache), np.array(V_cache)))
    print("cached == full:", np.allclose(full, np.array(out)))              # True
    print("cache numbers per token per layer: MHA %d, GQA-%d %d, MQA %d" % (2 * h * dh, g, 2 * g * dh, 2 * dh))
    # MHA 128, GQA-2 32, MQA 16

    # ---- 2. Sliding-window mask
    def window_mask(N, w):
        i = np.arange(N); return (i[None, :] <= i[:, None]) & (i[:, None] - i[None, :] < w)
    print(window_mask(5, 3).astype(int))

    # ---- 3. FlashAttention forward: tiles + online softmax, never forms the N x N matrix
    def flash_attention(Q, K, V, Br=64, Bc=64):
        N, d = Q.shape; O = np.zeros_like(Q)
        for i in range(0, N, Br):
            q = Q[i:i + Br]; m = np.full(len(q), -np.inf); l = np.zeros(len(q)); o = np.zeros_like(q)
            for j in range(0, N, Bc):
                s = q @ K[j:j + Bc].T / np.sqrt(d)
                m_new = np.maximum(m, s.max(1)); p = np.exp(s - m_new[:, None]); c = np.exp(m - m_new)
                l = c * l + p.sum(1); o = c[:, None] * o + p @ V[j:j + Bc]; m = m_new
            O[i:i + Br] = o / l[:, None]
        return O

    Q, K, V = [rng.normal(size=(1024, 64)) for _ in range(3)]
    exact = softmax(Q @ K.T / 8) @ V
    print("max |flash - exact| = %.1e" % np.abs(flash_attention(Q, K, V) - exact).max())   # ~3e-16
    ```

=== "Hugging Face"

    ```python
    import time, torch
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)

    def tiny_llama(kv_heads):                      # 8 query heads; 8 = MHA, 2 = GQA, 1 = MQA
        cfg = LlamaConfig(vocab_size=8000, hidden_size=256, intermediate_size=688, num_hidden_layers=4,
                          num_attention_heads=8, num_key_value_heads=kv_heads, max_position_embeddings=1024)
        return LlamaForCausalLM(cfg).eval()

    prompt = torch.randint(0, 8000, (1, 16))
    for kv in [8, 2, 1]:
        m = tiny_llama(kv)
        with torch.no_grad():
            out = m(prompt, use_cache=True)
        k0 = out.cache.layers[0].keys      # (batch, kv_heads, tokens, head_dim)
        print("kv_heads=%d  layer-0 key cache %s  K/V params per layer %d" %
              (kv, tuple(k0.shape), sum(p.numel() for p in m.model.layers[0].self_attn.k_proj.parameters()) * 2))
    # kv_heads=8  layer-0 key cache (1, 8, 16, 32)  K/V params per layer 131072
    # kv_heads=2  layer-0 key cache (1, 2, 16, 32)  K/V params per layer 32768
    # kv_heads=1  layer-0 key cache (1, 1, 16, 32)  K/V params per layer 16384

    m = tiny_llama(8)
    for cache in [False, True]:                     # greedy generation of 300 tokens
        t0 = time.perf_counter()
        with torch.no_grad():
            y = m.generate(prompt, max_new_tokens=300, do_sample=False, use_cache=cache, min_new_tokens=300)
        print("use_cache=%s: %.1f s" % (cache, time.perf_counter() - t0))
    ```

=== "PyTorch"

    ```python
    import torch, torch.nn as nn, torch.nn.functional as F

    class GQASelfAttention(nn.Module):
        """h query heads, g key/value heads (g = h: MHA, g = 1: MQA), optional sliding window, KV cache."""
        def __init__(self, d, h, g, window=None):
            super().__init__()
            self.h, self.g, self.dh, self.window = h, g, d // h, window
            self.q = nn.Linear(d, d); self.kv = nn.Linear(d, 2 * g * self.dh); self.o = nn.Linear(d, d)

        def forward(self, x, cache=None):
            B, T, _ = x.shape
            q = self.q(x).view(B, T, self.h, self.dh).transpose(1, 2)
            k, v = self.kv(x).view(B, T, 2, self.g, self.dh).permute(2, 0, 3, 1, 4)
            if cache is not None:                                  # append the new keys/values
                if "k" in cache: k = torch.cat([cache["k"], k], 2); v = torch.cat([cache["v"], v], 2)
                if self.window: k, v = k[:, :, -self.window:], v[:, :, -self.window:]   # rolling buffer
                cache["k"], cache["v"] = k, v
            S = k.shape[2]                                         # number of keys visible
            qi = torch.arange(S - T, S)[:, None]; kj = torch.arange(S)[None, :]
            mask = kj <= qi if cache is None or self.window is None else torch.ones(T, S, dtype=torch.bool)
            if cache is None and self.window: mask &= qi - kj < self.window
            # enable_gqa lets each group of h/g query heads share one K, V head;
            # on a GPU, SDPA dispatches this to a FlashAttention kernel
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
            return self.o(y.transpose(1, 2).reshape(B, T, -1))

    torch.manual_seed(0)
    for g in [8, 2, 1]:
        att = GQASelfAttention(256, 8, g, window=None)
        x = torch.randn(1, 20, 256)
        full = att(x)                                              # all 20 positions at once
        cache = {}; steps = torch.cat([att(x[:, t:t + 1], cache) for t in range(20)], 1)
        print("g=%d  cached == full: %s  cache %s" % (g, torch.allclose(full, steps, atol=1e-5), tuple(cache["k"].shape)))
    # g=8  cached == full: True  cache (1, 8, 20, 32)
    # g=2  cached == full: True  cache (1, 2, 20, 32)
    # g=1  cached == full: True  cache (1, 1, 20, 32)

    att = GQASelfAttention(256, 8, 2, window=4); x = torch.randn(1, 20, 256)
    full = att(x); cache = {}; steps = torch.cat([att(x[:, t:t + 1], cache) for t in range(20)], 1)
    print("window=4: cached == full: %s  cache %s" % (torch.allclose(full, steps, atol=1e-5), tuple(cache["k"].shape)))
    # window=4: cached == full: True  cache (1, 2, 4, 32)
    ```

=== "TensorFlow"

    ```python
    import numpy as np, keras

    x = np.random.default_rng(0).normal(size=(2, 16, 256)).astype("float32")
    i = np.arange(16)
    causal = (i[None, :] <= i[:, None])[None]                       # (1, T, T) boolean mask
    window = causal & ((i[:, None] - i[None, :]) < 4)[None]         # sliding window w = 4

    for kv in [8, 2, 1]:                                            # 8 query heads; MHA / GQA / MQA
        layer = keras.layers.GroupQueryAttention(head_dim=32, num_query_heads=8, num_key_value_heads=kv)
        y = layer(x, x, attention_mask=np.repeat(causal, 2, 0))
        kv_params = sum(int(np.prod(w.shape)) for w in layer.weights if "key" in w.path or "value" in w.path)
        print("kv_heads=%d  output %s  K/V parameters %d" % (kv, tuple(y.shape), kv_params))
    # kv_heads=8  output (2, 16, 256)  K/V parameters 131584
    # kv_heads=2  output (2, 16, 256)  K/V parameters 32896
    # kv_heads=1  output (2, 16, 256)  K/V parameters 16448

    y = layer(x, x, attention_mask=np.repeat(window, 2, 0))        # same layer, windowed
    print("windowed output", tuple(y.shape))
    ```

## Exam-style questions

??? question "Q1. Give the time and memory of one causal attention head for N tokens of size d. Evaluate for N = 4,096, d = 4,096 in fp16."
    \(QK^\top\): \(N^2 d\) multiply-adds; softmax \(O(N^2)\); \(PV\): \(N^2 d\). Time \(O(N^2 d)\). Memory: \(Q, K, V\) are \(3Nd\) numbers and the score matrix \(N^2\): \(O(3Nd + N^2)\).

    With \(N = d = 4{,}096\): \(N^2 d = 6.87\times10^{10}\) multiply-adds per matmul, about \(2.7\times10^{11}\) FLOPs for both (2 FLOPs each). Memory: \(3Nd = 50.3\)M numbers and \(N^2 = 16.8\)M numbers, so \(67.1\)M × 2 bytes = 134 MB for one head of one layer, of which the \(N\times N\) matrix is 33.6 MB.

??? question "Q2. Why do we cache K and V but not Q? Does a KV cache work for encoder (bidirectional) models?"
    At step \(t\) only the new token's query \(q_t\) is used: old queries produced old outputs that are already done. Keys and values of all earlier tokens are needed again at every step, and in a **causal** model they never change, because token \(j\) only ever attended to tokens \(\le j\).

    In a bidirectional encoder, adding a token changes the attention of **every** earlier token in every layer, so all keys and values above layer 1 change: no cache is possible. (Is the cache only for causal models? Yes.) In an encoder–decoder, the decoder's self-attention is cached as usual, and the cross-attention keys and values are computed **once** from the encoder output and reused at every step.

??? question "Q3. Llama-2-7B has L = 32 layers, 32 heads of size 128. How much KV cache does a batch of 8 sequences of 4,096 tokens need in fp16?"
    Per token: \(2 \times 32 \times 32 \times 128 \times 2 \text{ bytes} = 524{,}288\) B = 0.5 MB. Tokens: \(8 \times 4{,}096 = 32{,}768\). Cache: \(32{,}768 \times 0.5\) MB = 16 GB, more than the 13.5 GB of fp16 weights. With GQA-8 (8 KV heads instead of 32) it would be 4 GB.

??? question "Q4. Mistral-7B uses a sliding window of 4,096 and 32 layers. What is its KV cache per sequence, and how far back can information travel?"
    The rolling buffer keeps at most \(w = 4{,}096\) positions per layer, whatever the sequence length: with GQA-8 and \(d_h = 128\), \(2 \times 32 \times 8 \times 128 \times 2 \times 4{,}096\) bytes = 0.5 GB, fixed. Each layer looks back \(w\) positions, and stacking \(L\) layers lets information hop back up to \(L \times w = 32 \times 4{,}096 = 131{,}072\) tokens, though it weakens with every hop.

??? question "Q5. A model has d = 8,192 and h = 64 heads. Compare MHA, GQA-8 and MQA: K/V projection parameters per layer and cache size relative to MHA."
    \(d_h = 8{,}192/64 = 128\).

    | | KV heads | K + V parameters per layer | cache vs MHA |
    |---|---|---|---|
    | MHA | 64 | \(2 \times 8{,}192 \times 8{,}192 = 134.2\)M | 1 |
    | GQA-8 | 8 | \(2 \times 8{,}192 \times 1{,}024 = 16.8\)M | 1/8 |
    | MQA | 1 | \(2 \times 8{,}192 \times 128 = 2.1\)M | 1/64 |

    The query and output projections (\(2d^2\)) are unchanged, so total model size drops only a little; the big saving is the cache.

??? question "Q6. Explain uptraining. Four heads have key projection rows (for one input feature) 0.2, 0.6, −0.4, 0.0. What are the GQA-2 and MQA rows?"
    Uptraining converts a trained MHA checkpoint: mean-pool the key (and value) projections of the heads in each group, then continue pre-training for a small fraction (about 5%) of the original steps so the model adapts to sharing.

    GQA-2 (groups {1, 2} and {3, 4}): \((0.2 + 0.6)/2 = 0.4\) and \((-0.4 + 0.0)/2 = -0.2\). MQA: \((0.2 + 0.6 - 0.4 + 0.0)/4 = 0.1\). On our GPT, mean-pooling alone raised the loss (see §4); a few hundred uptraining steps recovered most of it.

??? question "Q7. Scores s = (2, 0, 3), values v = (1, 5, 2). Run the online softmax with blocks {s₁, s₂} then {s₃} and check against the exact answer."
    **Block 1:** \(m = 2\); \(p = (e^{0}, e^{-2}) = (1, 0.1353)\); \(\ell = 1.1353\); \(o = 1\cdot1 + 0.1353\cdot5 = 1.6767\). (Partial answer \(o/\ell = 1.4768\).)

    **Block 2:** \(m' = \max(2, 3) = 3\); rescale \(c = e^{2-3} = 0.3679\); \(p_3 = e^{0} = 1\).
    \(\ell' = 0.3679 \times 1.1353 + 1 = 1.4177\); \(o' = 0.3679 \times 1.6767 + 1 \times 2 = 2.6168\).

    \(O = 2.6168 / 1.4177 = 1.8459\).

    **Exact:** softmax\((2, 0, 3) = (0.2595, 0.0351, 0.7054)\); \(0.2595 + 5(0.0351) + 2(0.7054) = 1.8459\). Equal.

??? question "Q8. FlashAttention does the same O(N²d) arithmetic. Why is it 2–4× faster?"
    Standard attention is **memory-bound**: softmax, masking and dropout do very little arithmetic per byte, yet each reads and writes an \(N\times N\) matrix from HBM (about 1.5–2 TB/s). FlashAttention fuses all steps into one kernel, keeps tiles in SRAM (about 19 TB/s) and never writes the \(N\times N\) matrix, cutting HBM traffic from \(\Theta(Nd + N^2)\) to \(\Theta(N^2d^2/M)\). In the backward pass it recomputes attention tiles from \(Q, K, V\) instead of storing \(P\): more FLOPs, but fewer bytes moved, and still faster.

??? question "Q9. Why must the online softmax track the running maximum? Give a numeric case where it matters."
    Without it, we sum raw \(e^{s_j}\). In fp16 the largest number is 65,504 \(= e^{11.09}\), so any score above about 11 overflows to infinity (in fp32 the limit is about 88.7). Attention logits of 12–20 are common in trained models. Subtracting the running max keeps every exponential in \((0, 1]\), and the rescale factor \(e^{m - m'}\) corrects earlier sums when the max increases. The result is exactly the same softmax.

??? question "Q10. Summarise which method reduces what."
    | Method | Exact? | Reduces | Does not reduce |
    |---|---|---|---|
    | KV cache | yes | recomputation during generation | cache memory (it **is** the memory) |
    | sliding window | no, changes the model | compute to \(O(Nwd)\), cache to \(O(w)\) | quality loss on long-range facts |
    | MQA | no (shared K, V) | cache and loading time by \(h\) | the \(N^2\) compute |
    | GQA | no (between MHA and MQA) | cache by \(h/g\) | the \(N^2\) compute |
    | FlashAttention | yes | HBM traffic, extra memory to \(O(N)\) | the \(O(N^2 d)\) FLOPs |

## Further learning

<a class="video-card" href="https://www.youtube.com/watch?v=nH30ZshilMM">
  <img src="https://img.youtube.com/vi/nH30ZshilMM/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LLMs | Advanced Attention Mechanisms-I | Lec 8.1</span>
    <span class="video-card__meta">LCS2 IIT Delhi · YouTube</span>
    <span class="video-card__text">The first half of the lecture behind the slides: the cost of attention, the KV cache, sliding windows, MQA and GQA.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=wKeVkVMCS6U">
  <img src="https://img.youtube.com/vi/wKeVkVMCS6U/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LLMs | Advanced Attention Mechanisms-II | Lec 8.2</span>
    <span class="video-card__meta">LCS2 IIT Delhi · YouTube</span>
    <span class="video-card__text">The GPU memory hierarchy, fused kernels, tiling and the online softmax of FlashAttention. This post adds the measurements on our small GPT.</span>
  </span>
</a>

## References

1. Course slides: *Large Language Models, Lecture 10: Advanced Attention Mechanisms* (K. Ghosh), adapted from LCS2, IIT Delhi, ELL881/AIL821.
2. N. Shazeer (2019). *Fast Transformer Decoding: One Write-Head is All You Need.* arXiv:1911.02150 (MQA).
3. J. Ainslie et al. (2023). *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints.* EMNLP.
4. I. Beltagy, M. E. Peters, A. Cohan (2020). *Longformer: The Long-Document Transformer.* arXiv:2004.05150.
5. A. Q. Jiang et al. (2023). *Mistral 7B.* arXiv:2310.06825 (sliding window, rolling buffer cache).
6. T. Dao, D. Y. Fu, S. Ermon, A. Rudra, C. Ré (2022). *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.* NeurIPS.
7. T. Dao (2024). *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning.* ICLR.
8. M. Milakov, N. Gimelshein (2018). *Online normalizer calculation for softmax.* arXiv:1805.02867.
9. H. Touvron et al. (2023). *Llama 2: Open Foundation and Fine-Tuned Chat Models.* arXiv:2307.09288 (GQA in the 70B model).
10. W. Kwon et al. (2023). *Efficient Memory Management for Large Language Model Serving with PagedAttention.* SOSP.
11. D. Jurafsky & J. H. Martin, *Speech and Language Processing* (3rd ed. draft), Ch. 9 "The Transformer" (KV cache).
