---
title: "Efficient LLM Inference: PagedAttention, Speculative Decoding & Batching"
status: deep
description: "What makes LLM serving fast: KV-cache memory, PagedAttention, speculative decoding, Medusa, lookahead decoding and continuous batching, explained in order."
---

A trained LLM is expensive to **use**: every generated token needs a full forward pass, and a serving system must answer thousands of users at once. This post follows the ideas that made LLM serving fast and cheap, one by one, and measures what can be measured on a CPU with [our small GPT](../pretrained-lms/gpt.md):

- why decoding is **memory-bound** and what the KV cache costs;
- **PagedAttention** (vLLM): store the KV cache in pages, like an operating system;
- **Flash-Decoding**: parallelise one long query over the keys;
- **speculative decoding**, **Medusa** and **lookahead decoding**: several tokens per large-model step, with no loss of quality;
- **continuous batching**: let requests join and leave the batch at every step.

!!! abstract "Syllabus"
    **Large Language Models, Unit 5:** efficient LLM decoding: PagedAttention, speculative decoding, Medusa, lookahead decoding, continuous batching (Lecture 16). **Generative AI Applications, Module 1:** serving LLMs.

    **Prerequisites:** [GPT: Causal LM Pre-training](../pretrained-lms/gpt.md), [Decoding Strategies](../pretrained-lms/decoding-strategies.md) (sampling, temperature), [Efficient Attention](../pretrained-lms/efficient-attention.md) (KV cache, FlashAttention, online softmax).

!!! info "The experiments on this page"
    All on 4 CPU cores. **Target:** our text8 GPT (4 layers, \(d = 256\), 5.3M parameters, held-out loss 4.696). **Drafts:** two smaller GPTs from the [scaling-law runs](../pretrained-lms/scaling-moe.md) (\(d = 64\) and \(d = 128\)) that share its tokenizer. We measure speculative sampling (acceptance rate, tokens per target pass, time), train two Medusa heads on the frozen target, and simulate PagedAttention memory use and continuous batching with realistic request lengths.

## Why do we need efficient inference?

| Training | Inference |
|---|---|
| one forward pass computes all output probabilities in parallel (teacher forcing) | **one forward pass per generated token**, strictly in order |
| cost amortised over a fixed dataset | paid again for every user, every token |

Inference is sequential, memory-bound and slow. Are there redundant computations in each iteration? There are, and the [KV cache](../pretrained-lms/efficient-attention.md#1-kv-cache) removes them. This post covers what comes after that:

- **memory**: the KV cache wastes most of its allocated space; **PagedAttention** (vLLM) fixes that;
- **long sequences**: **Flash-Decoding** parallelises attention over the keys;
- **the sequential bottleneck**: **speculative decoding**, **Medusa** and **lookahead decoding** produce several tokens per large-model step;
- **serving many users**: **continuous batching**.

## How the ideas evolved

```mermaid
flowchart TD
    A["Autoregressive decoding<br/>+ KV cache"] -- "KV memory is pre-allocated<br/>and mostly wasted" --> P["PagedAttention / vLLM (2023)<br/>KV cache in fixed-size blocks"]
    A -- "one long sequence uses few GPU cores" --> FD["Flash-Decoding (2023)<br/>split the keys, combine with log-sum-exp"]
    A -- "one large-model pass per token" --> S["Speculative decoding (2023)<br/>a small draft guesses, the big model verifies"]
    S -- "needs a separate draft model" --> M["Medusa (2024)<br/>extra heads guess future tokens"]
    S -- "needs training" --> L["Lookahead / prompt-lookup decoding<br/>guess n-grams, no training"]
    P --> C["Continuous batching<br/>add and remove requests every step"]
    style S fill:#3c5ac8
    S["<span style='color:#fff'>Speculative decoding (2023)<br/>a small draft guesses, the big model verifies</span>"]
```

## 1. The two stages of inference

!!! question "Why needed?"
    The two stages of generation stress the hardware differently, so they need different optimisations.

| Stage | What happens | Bottleneck |
|---|---|---|
| **prefill** | the whole prompt is encoded in **one** forward pass; keys and values of every prompt token go into the KV cache | compute: large matrix multiplications, highly parallel, high latency |
| **decode** | one token per forward pass, reading all weights and the whole cache each time | memory bandwidth: little computation per byte loaded |

During decoding, a 13B model in fp16 reads 26 GB of weights to produce **one** token per sequence. Doing that for many sequences at once (batching) reuses each weight load, so throughput is limited by how many sequences' KV caches fit in memory.

<figure markdown="span" class="slide-fig">
  ![Prefill phase and decoding phase sharing the KV cache](img/slides/l16-prefill-decode.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Prefill processes the whole prompt in parallel; decoding then adds one token per iteration, reusing the KV cache. <span class="slide-src">LLM Lecture 16, slide 73 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

## 2. KV-cache memory and PagedAttention

### How big is the cache?

\[
\text{KV cache} = 2 \times \text{precision} \times N_{\text{layers}} \times d_{\text{model}} \times \text{seqlen} \times \text{batch},
\]

where the 2 counts K and V and precision is bytes per number.

!!! example "OPT-13B"
    \(2 \times 2 \text{ bytes (fp16)} \times 40 \text{ layers} \times 5{,}120 \times 2{,}048 \text{ tokens} \times 10 = 16.8 \times 10^{9}\) bytes \(\approx\) **15.6 GiB** for a batch of 10 full-length sequences: 0.8 MB per token. On a 40 GB A100, the weights take 26 GB (65%), leaving about 12 GB (30%) for the cache.

<figure markdown="span" class="slide-fig">
  ![KV cache memory for OPT-13B](img/slides/l16-kv-size.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> KV-cache size for OPT-13B with a batch of 10 sequences of 2,048 tokens. <span class="slide-src">LLM Lecture 16, slide 77 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

### Why most of it was wasted

Before vLLM, serving systems **pre-allocated** a contiguous chunk for the maximum length of each request (prompt A *"The cat sat"* with max 2,048 tokens reserves 2,048 slots even if it stops after 20). Three kinds of waste follow:

| Waste | Cause |
|---|---|
| **reserved** | slots for future tokens not yet generated |
| **internal fragmentation** | slots never used because the request ended early |
| **external fragmentation** | gaps between allocations, too small for a new request |

Kwon et al. (2023) measured that existing systems used only **20.4–38.2%** of KV-cache memory for actual tokens, limiting batch size to about 8 on OPT-13B (0.8 requests per second).

<figure markdown="span" class="slide-fig">
  ![Reserved slots, internal and external fragmentation in a contiguous KV cache](img/slides/l16-fragmentation.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Contiguous pre-allocation wastes memory three ways: reserved slots, internal and external fragmentation. <span class="slide-src">LLM Lecture 16, slide 85 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

### PagedAttention

Borrow **virtual memory paging** from operating systems:

- Split each sequence's cache into **KV blocks** of a fixed number of tokens (e.g. 16).
- A sequence's **logical** blocks (contiguous, in order) map through a **block table** to **physical** blocks anywhere in GPU memory, allocated **on demand** as tokens are generated.
- The attention kernel reads keys and values block by block through the table.
- **Sharing:** in parallel sampling (several completions of one prompt) or beam search, the prompt's physical blocks are shared with a reference count, and copied only when a sequence writes to a shared block (**copy-on-write**).

Waste is now only the unfilled part of each sequence's **last** block (fewer than 16 tokens), no external fragmentation, and on average under **4%** of the cache. Memory utilisation improves 3–5×, batch size on the OPT-13B example rises from about 8 to about 38, and throughput from 0.8 to about 3.2 requests per second; vLLM reported up to 24× higher throughput than Hugging Face Transformers and 3.5× more than Text Generation Inference (TGI).

!!! example "Simulated: pre-allocation vs paging"
    We drew 1,000 request lengths from a log-normal distribution (median 230 tokens, mean 317, capped at 2,048) and compared the KV slots reserved by the two schemes:

    | Scheme | slots reserved | slots used | utilisation |
    |---|---|---|---|
    | reserve the maximum, 2,048 per request | 2,048,000 | 316,953 | **15.5%** |
    | blocks of 16 tokens, allocated on demand | 324,592 | 316,953 | **97.6%** |

    Paging wastes on average 7.6 tokens per request (half a block). The same GPU memory holds about 6× more requests.

<figure markdown="span" class="slide-fig">
  ![OS paging vs vLLM KV block management](img/slides/l16-vllm-paging.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> vLLM borrows paging from operating systems: requests map to KV blocks like processes map to pages. <span class="slide-src">LLM Lecture 16, slide 88 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Logical KV blocks, block tables and physical KV blocks for two prompts](img/slides/l16-block-tables.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Two requests' logical KV blocks mapped through block tables to scattered physical blocks. <span class="slide-src">LLM Lecture 16, slide 109 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

## 3. Flash-Decoding

!!! question "Why needed?"
    FlashAttention parallelises over the batch and over **query** blocks. In decoding there is one query per sequence; with a small batch and a very long context, most GPU cores sit idle while one core walks through all the keys.

Flash-Decoding (Dao et al., 2023) also splits the **keys and values** into chunks, computes attention of the query against each chunk in parallel (with FlashAttention), and keeps one extra number per chunk: the **log-sum-exp** of its scores. A final reduction rescales each chunk's output by its share of the total softmax mass, exactly like the online softmax ([FlashAttention](../pretrained-lms/efficient-attention.md#5-flashattention)). On CodeLlama-34B it kept decoding speed nearly flat up to 64k-token prompts and was up to 8× faster than earlier kernels for very long sequences.

<figure markdown="span" class="slide-fig">
  ![Flash-Decoding splits keys and values into chunks processed in parallel](img/slides/l16-flash-decoding.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Flash-Decoding splits the keys and values into chunks, attends to each in parallel, then rescales and combines. <span class="slide-src">LLM Lecture 16, slide 131 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

## 4. Speculative decoding

!!! question "Why needed?"
    Each large-model step is memory-bound: verifying several tokens in one forward pass costs about the same as generating one. If someone could **guess** the next few tokens, the big model could check them all at once.

Many tokens are easy (*"A group of flamingos is called a* **flamboyance**" is hard, but *"is called"* → *"a"* is easy). In a HumanEval example, only a few tokens needed the big model; a small model gets the rest right.

**Guess and verify.** Prompt *"The cat sat"*. A small **draft** model guesses *"on the chair \</s\>"*; the **target** model scores all guesses in one pass, accepts *"on"*, rejects *"the chair \</s\>"*, and puts its own choice (*"a"*) in place of the first rejected token. The new prompt is *"The cat sat on a"*; repeat.

<figure markdown="span" class="slide-fig">
  ![Speculative decoding guess and verify](img/slides/l16-guess-verify.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Guess and verify: accepted tokens are kept; the first rejected one is replaced by the target model's token. <span class="slide-src">LLM Lecture 16, slide 137 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

### Speculative sampling (Leviathan et al., 2023; Chen et al., 2023)

With draft model \(M_p\) and target \(M_q\) prefix \(pf\) and \(K\) guesses:

1. The draft generates \(x_1, \dots, x_K\) one by one: \(x_i \sim p_i(x) = M_p(pf, x_1, \dots, x_{i-1})\).
2. The target computes \(q_1, \dots, q_{K+1}\) for all \(K+1\) positions **in one forward pass**.
3. For \(i = 1, \dots, K\): if \(q_i(x_i) \ge p_i(x_i)\), accept; otherwise accept with probability \(q_i(x_i)/p_i(x_i)\).
4. At the first rejection, sample a replacement from the **residual** distribution \(\operatorname{norm}\big(\max(0,\, q_i - p_i)\big)\) and stop. If all \(K\) are accepted, sample one bonus token from \(q_{K+1}\).

This **rejection sampling** guarantees that every output token is distributed **exactly** as if sampled from the target alone: no quality is lost, only time saved.

??? note "Why the output distribution is exactly q"
    For a token \(x\): \(P(\text{output} = x) = P(\text{draft proposes } x, \text{accepted}) + P(\text{rejected}) \cdot r(x)\).

    The first term is \(p(x) \min\big(1, q(x)/p(x)\big) = \min(p(x), q(x))\). The total rejection probability is \(1 - \sum_x \min(p(x), q(x)) = \sum_x \max(0, q(x) - p(x))\), and \(r(x) = \max(0, q(x) - p(x)) / \sum_{x'} \max(0, q(x')-p(x'))\). So the second term is \(\max(0, q(x) - p(x))\). The sum is \(\min(p, q) + \max(0, q - p) = q(x)\).

!!! example "A rejection-sampling table"
    | Token | dogs | love | chasing | after | cars |
    |---|---|---|---|---|---|
    | draft \(p(x)\) | 0.8 | 0.7 | 0.9 | 0.8 | 0.7 |
    | target \(q(x)\) | 0.9 | 0.8 | 0.8 | 0.3 | 0.8 |
    | accept probability \(\min(1, q/p)\) | 1 | 1 | 0.889 | 0.375 | — |

    *dogs* and *love* are accepted for sure (\(q \ge p\)). *chasing* is accepted with probability \(0.8/0.9 = 0.889\); *after* only with \(0.3/0.8 = 0.375\). If *after* is rejected, a replacement is drawn from the residual, and *cars* is discarded even though the target likes it, because it was conditioned on the rejected *after*.

**Expected speed-up.** If each guess is accepted independently with probability \(\alpha\), one target pass yields on average \(\frac{1 - \alpha^{K+1}}{1 - \alpha}\) tokens. With \(\alpha = 0.8\), \(K = 4\): \((1 - 0.8^5)/0.2 = 3.36\) tokens per target pass. The wall-clock gain is smaller, because the draft costs time too.

Reported results (Chen et al. 2023, Chinchilla 70B target with a 4B draft, \(K = 4\)): XSum 1.92× faster with nucleus sampling and 2.01× with greedy decoding, HumanEval 2.46×, with the same benchmark scores.

!!! example "Speculative sampling on our GPT (run for this post)"
    **Target:** our text8 GPT (\(d = 256\), 4 layers). **Drafts:** the \(d = 64\) and \(d = 128\) GPTs from the [scaling experiment](../pretrained-lms/scaling-moe.md) (same tokenizer). 20 held-out prompts of 32 tokens, 64 new tokens each (1,280 tokens), temperature 1, exact rejection sampling as above. No KV cache in any run, so every forward pass re-reads the whole context.

    | Method | target passes | tokens per target pass | acceptance rate \(\alpha\) | theory \(\frac{1-\alpha^{K+1}}{1-\alpha}\) | wall time |
    |---|---|---|---|---|---|
    | plain sampling from the target | 1,280 | 1.00 | — | — | **8.1 s** |
    | draft \(d = 64\), \(K = 2\) | 694 | 1.84 | 0.554 | 1.86 | 10.5 s |
    | draft \(d = 64\), \(K = 4\) | 635 | 2.02 | 0.534 | 2.05 | 12.9 s |
    | draft \(d = 64\), \(K = 6\) | 611 | 2.09 | 0.537 | 2.13 | 16.6 s |
    | draft \(d = 128\), \(K = 2\) | 666 | 1.92 | 0.598 | 1.96 | 11.2 s |
    | draft \(d = 128\), \(K = 4\) | 595 | 2.15 | 0.573 | 2.20 | 14.3 s |
    | draft \(d = 128\), \(K = 6\) | 573 | 2.23 | 0.572 | 2.29 | 19.5 s |

    - **The guarantee holds and the target does less work.** Target passes fell by up to 55% (1,280 → 573), matching the formula's prediction within 3%. The better draft (\(d = 128\)) is accepted more often (0.57–0.60 vs 0.53–0.55). The average target log-loss of the generated text was 4.98 for plain sampling and 5.04–5.17 with speculation; with 1,280 tokens the standard error is about 0.08, so these are consistent with the same distribution.
    - **But it was slower in wall time.** Generating 1,280 tokens with each draft alone took 2.9 s (\(d = 64\)) and 4.9 s (\(d = 128\)): the drafts cost 36% and 60% of the target, far from the "almost free" drafts the method needs. On a CPU, a small target is also not memory-bound, so verifying \(K + 1\) tokens costs more than generating one. Speculative decoding pays off when the target is large and memory-bound on a GPU and the draft is 10–50× cheaper (Chen et al.: a 4B draft for a 70B target).

<figure markdown="span">
  ![Speculative decoding: target passes and wall time vs K](img/spec-decoding.svg){ width="680" }
  <figcaption>Left: speculative sampling roughly halves the number of big-model passes. Right: on a CPU, where a small model is not much cheaper than the big one, the extra draft work makes generation slower. The method pays off only when the target is memory-bound and much bigger than the draft.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Wall time for K = 0, 3, 7](img/slides/l16-walltime.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Wall time with K = 0, 3 and 7 draft tokens per target call (Leviathan et al., 2023). <span class="slide-src">LLM Lecture 16, slide 149 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Draft and target probabilities with accept or reject marks](img/slides/l16-rejection.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Speculative sampling: accept x_i when q ≥ p, otherwise accept with probability q/p. <span class="slide-src">LLM Lecture 16, slide 147 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

## 5. Medusa: guessing with extra heads

!!! question "Why needed?"
    A separate draft model must be trained, share the tokenizer, and be served alongside the target. Can the target model guess its own future tokens?

Medusa (Cai et al., 2024) adds \(k\) extra **heads** to the frozen model: head \(k\) predicts the token \(k+1\) positions ahead from the same last hidden state. Each head is one feed-forward layer with a residual connection, followed by the original LM head; the backbone stays frozen (or is tuned with PEFT), so the heads are trained cheaply on the original corpus. On Vicuna-7B, head 1 (the token after next) reaches about 60% top-1 and 80% top-5 accuracy.

- **Candidates.** Take the top-\(s_k\) tokens from each head and form their Cartesian product: with top-4 from each of 3 heads, \(4^3 = 64\) continuations (more if the original head's choices are included).
- **Tree attention.** Process all candidates in **one** forward pass, with an attention mask that lets each candidate token see only its own ancestors in the tree; prune the tree to the most likely paths.
- **Acceptance (typical acceptance).** Instead of exact rejection sampling, accept a candidate token if the original model gives it probability above \(\min\big(\epsilon, \delta \exp(-H(p_{\text{original}}))\big)\), a hard threshold and an entropy-dependent one; always accept the first token greedily, and keep the longest accepted prefix.

Speed-ups of about 2.2–2.8× on Vicuna 7B–33B (other reports: about 1.9–2× more tokens per second).

!!! example "Experiment: Medusa heads on our small GPT"
    We froze the shared text8 GPT (d = 256, 4 layers) and trained **two Medusa heads** (one residual SiLU layer each, initialised to zero so they start as copies of the normal head) for 600 steps of 32 × 128 tokens with AdamW (lr \(10^{-3}\)). Accuracy on 100 held-out windows of validation text (12,700 positions for the normal head):

    | Head | Predicts | Top-1 accuracy | Top-5 accuracy |
    |---|---|---|---|
    | Original LM head | token \(t+1\) | 24.7% | 42.6% |
    | Medusa head 1 | token \(t+2\) | 7.9% | 18.9% |
    | Medusa head 2 | token \(t+3\) | 5.6% | 15.9% |

    **Reading.** Guessing further ahead from the same hidden state is much harder: head 1 is about 3× worse than the original head, and head 2 worse still. With top-1 candidates only, a step would gain on average less than \(0.08 + 0.08 \times 0.06 \approx 0.08\) extra tokens, so almost no speed-up. Taking the top-5 of each head into a tree raises the chance that *some* branch is right to about 19%, which is why Medusa relies on tree attention. The paper's heads reach about 60% top-1 because Vicuna-7B's hidden state carries far more about the future than a 4-layer model trained on raw Wikipedia text, and because chat answers are more predictable than text8. Small models make poor Medusa hosts.

<figure markdown="span" class="slide-fig">
  ![Medusa heads on top of the original model](img/slides/l16-medusa.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Medusa: extra LM heads guess the next few tokens, and their candidates are checked in one pass with tree attention. <span class="slide-src">LLM Lecture 16, slide 153 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Tree attention mask for Medusa candidates](img/slides/l16-tree-attention.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> The tree-attention mask lets each candidate attend only to its own prefix. <span class="slide-src">LLM Lecture 16, slide 155 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

## 6. Lookahead and prompt-lookup decoding

<span class="def">**Lookahead decoding** (Fu et al., 2023) needs no extra heads or model: inspired by Jacobi iteration for solving equations, it starts from a random guess of the next tokens, refines all positions in parallel, keeps a pool of n-grams that the model itself produced, and verifies candidate n-grams with tree attention, all in the same forward pass.</span>

<span class="def">**Prompt-lookup decoding** (PLD) is simpler still: in summarisation or context-grounded QA the output copies long spans of the input, so candidate continuations are found by matching the last few generated tokens against the **prompt**.</span> It gives about 2.4× speed-ups on CNN/DM summarisation and HAGRID context-QA.

## 7. Continuous batching

!!! question "Why needed?"
    With **static** batching, a batch of requests starts together and the GPU waits until the **longest** one finishes; finished slots sit idle and new requests queue.

<span class="def">**Continuous (in-flight) batching** (Orca, Yu et al., 2022) schedules at the level of **iterations**: after every decoding step, finished sequences leave the batch and waiting requests join it.</span> Combined with PagedAttention (memory is allocated per block, so a new request needs no large contiguous region), the GPU stays busy. vLLM, TGI and TensorRT-LLM all use it.

!!! example "Simulated: static vs continuous batching"
    512 requests with output lengths drawn from a log-normal distribution (mean 122 tokens, longest 1,024), 16 slots on the GPU:

    | Scheduler | decoding steps to finish all | slot utilisation |
    |---|---|---|
    | static batches of 16 | 14,419 | 27.1% |
    | continuous batching | 4,436 | 88.1% |

    3.25× fewer steps for the same work: in a static batch, one long answer holds 15 finished slots hostage.

<figure markdown="span">
  ![Memory and slot utilisation: paging and continuous batching](img/paging-batching.svg){ width="680" }
  <figcaption>Both simulations on one chart. Paging fills 97.6% of reserved KV memory instead of 15.5%; continuous batching keeps 88% of batch slots busy instead of 27%. Together they are why vLLM-style servers handle several times more requests per GPU.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Traditional vs continuous batching](img/slides/l16-continuous-batching.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Static batching waits for the longest request; continuous batching fills free slots with new requests. <span class="slide-src">LLM Lecture 16, slide 167 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

!!! failure "Drawback"
    These methods make inference cheaper and faster, but not **smarter**: the model still only knows what was in its training data, frozen at a cutoff date, and it can still state wrong facts fluently.

!!! success "What came next"
    Change what the model knows without retraining it: model editing and retrieval-augmented generation.

## Code

=== "From scratch"

    ```python
    import numpy as np
    rng = np.random.default_rng(0)

    def speculative_step(p_draft, q_target, x):
        """One verification of a drafted token x: accept with min(1, q/p), else resample from (q - p)+."""
        if rng.random() < min(1.0, q_target[x] / p_draft[x]): return x, True
        r = np.maximum(q_target - p_draft, 0); return rng.choice(len(r), p=r / r.sum()), False

    # Check that the output follows the TARGET distribution exactly, although tokens are proposed by the draft
    q = np.array([0.50, 0.30, 0.15, 0.05])          # target
    p = np.array([0.25, 0.25, 0.25, 0.25])          # (poor) draft
    out, acc = [], 0
    for _ in range(200_000):
        x = rng.choice(4, p=p); y, a = speculative_step(p, q, x); out.append(y); acc += a
    print("output frequencies", (np.bincount(out) / len(out)).round(3), "target", q)
    print("acceptance rate %.3f  (theory: sum min(p,q) = %.3f)" % (acc / len(out), np.minimum(p, q).sum()))
    # output frequencies [0.501 0.3   0.149 0.05 ] target [0.5  0.3  0.15 0.05]
    # acceptance rate 0.701  (theory: sum min(p,q) = 0.700)

    # Expected tokens per target forward pass with K drafted tokens and acceptance rate alpha
    for alpha in [0.6, 0.8, 0.9]:
        print("alpha=%.1f:" % alpha, [round((1 - alpha ** (K + 1)) / (1 - alpha), 2) for K in (1, 2, 4, 8)])
    # alpha=0.6: [1.6, 1.96, 2.31, 2.47]   alpha=0.8: [1.8, 2.44, 3.36, 4.33]   alpha=0.9: [1.9, 2.71, 4.1, 6.13]
    ```

=== "Hugging Face"

    ```python
    # Assisted (speculative) generation in Hugging Face transformers with two tiny local GPT-2s
    import time, torch
    from transformers import GPT2Config, GPT2LMHeadModel
    torch.manual_seed(0)
    def gpt(d, L): return GPT2LMHeadModel(GPT2Config(vocab_size=8000, n_positions=512, n_embd=d, n_layer=L, n_head=4,
                                                     bos_token_id=0, eos_token_id=0)).eval()
    target, draft = gpt(512, 8), gpt(128, 2)
    draft.load_state_dict({k: v for k, v in draft.state_dict().items()})        # (untrained: real drafts are distilled)
    prompt = torch.randint(1, 8000, (1, 16))
    with torch.no_grad():
        t0 = time.perf_counter(); a = target.generate(prompt, max_new_tokens=100, min_new_tokens=100, do_sample=False); t1 = time.perf_counter()
        b = target.generate(prompt, max_new_tokens=100, min_new_tokens=100, do_sample=False, assistant_model=draft); t2 = time.perf_counter()
    print("same greedy output:", torch.equal(a, b), "| plain %.2f s, assisted %.2f s" % (t1 - t0, t2 - t1))
    # Greedy assisted decoding is exact: the target only keeps draft tokens that it would have chosen itself.
    # With an UNTRAINED draft almost nothing is accepted, so it is slower; the gain needs a draft that agrees often.
    ```

=== "PyTorch"

    ```python
    # Speculative sampling in PyTorch with two small character LMs (a big "target" and a tiny "draft")
    import torch, torch.nn as nn, torch.nn.functional as F
    torch.manual_seed(0)
    text = ("the cat sat on the mat and the dog sat on the log . " * 200)
    chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}; V = len(chars)
    data = torch.tensor([stoi[c] for c in text])

    class LM(nn.Module):                                   # GRU language model: logits for every position
        def __init__(s, d): super().__init__(); s.e = nn.Embedding(V, d); s.g = nn.GRU(d, d, batch_first=True); s.o = nn.Linear(d, V)
        def forward(s, x): return s.o(s.g(s.e(x))[0])
    def train(m, steps):
        opt = torch.optim.Adam(m.parameters(), 3e-3)
        for _ in range(steps):
            i = torch.randint(len(data) - 65, (32,)); x = torch.stack([data[j:j + 65] for j in i])
            loss = F.cross_entropy(m(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten()); opt.zero_grad(); loss.backward(); opt.step()
        return m.eval()
    target, draft = train(LM(128), 300), train(LM(16), 100)

    @torch.no_grad()
    def speculative(seq, n, K=4):
        seq, calls, acc, prop = list(seq), 0, 0, 0
        while len(seq) < n:
            d = list(seq); qs = []
            for _ in range(K):                             # 1) draft proposes K tokens one by one (cheap)
                q = F.softmax(draft(torch.tensor([d]))[0, -1], -1); qs.append(q); d.append(int(torch.multinomial(q, 1)))
            P = F.softmax(target(torch.tensor([d]))[0], -1); calls += 1     # 2) ONE target pass scores all of them
            L = len(seq)
            for i in range(K):                             # 3) accept token with prob min(1, p/q), else resample (p-q)+
                t, p, q = d[L + i], P[L + i - 1], qs[i]; prop += 1
                if torch.rand(1) < (p[t] / q[t]).clamp(max=1): acc += 1; continue
                r = (p - q).clamp(min=0); seq = d[:L + i] + [int(torch.multinomial(r / r.sum(), 1))]; break
            else: seq = d + [int(torch.multinomial(P[-1], 1))]               # all accepted: bonus token
        return seq, calls, acc / prop

    start = [stoi[c] for c in "the "]
    out, calls, rate = speculative(start, 204)
    print("".join(chars[i] for i in out[:60]))
    print("tokens generated %d with %d target passes (%.2f per pass), acceptance %.2f" % (len(out) - 4, calls, (len(out) - 4) / calls, rate))
    # the dog sat on the log . the cat sat on the mat and the dog
    # tokens generated 201 with 81 target passes (2.48 per pass), acceptance 0.62
    ```

=== "TensorFlow"

    ```python
    # Continuous batching vs static batching, simulated in TensorFlow (counting decode steps and slot use)
    import numpy as np, tensorflow as tf
    rng = np.random.default_rng(0)
    lengths = tf.constant(np.minimum(rng.geometric(1 / 120, 512), 1024), tf.int32)   # output lengths of 512 requests
    B = 16                                                                            # batch slots on the GPU

    # Static batching: a batch of 16 runs until its LONGEST request ends
    static_steps = tf.reduce_sum(tf.reduce_max(tf.reshape(lengths, (-1, B)), axis=1))
    # Continuous batching: a finished request's slot is refilled at the next step
    free_at = tf.Variable(tf.zeros(B, tf.int32))
    for L in tf.unstack(lengths):
        s = tf.argmin(free_at); free_at[s].assign(free_at[s] + L)       # give the request to the earliest-free slot
    cont_steps = tf.reduce_max(free_at)
    useful = tf.reduce_sum(lengths)
    for name, steps in [("static", static_steps), ("continuous", cont_steps)]:
        print("%-10s %6d decode steps, slot utilisation %.1f%%" % (name, int(steps), 100 * float(useful) / (B * float(steps))))
    # static      13616 decode steps, slot utilisation 30.7%
    # continuous   4378 decode steps, slot utilisation 95.4%
    ```

All four tabs were run on CPU. The Hugging Face tab uses two tiny randomly initialised GPT-2s, so it only checks that assisted generation returns the same greedy output; an untrained draft is accepted rarely and makes generation slower. Our measured speed-ups with trained drafts are in §4.

## Exam-style questions

??? question "Q1. Why is the decode stage memory-bound but the prefill stage compute-bound? Use a 13B fp16 model and a batch of 1."
    **Prefill** processes all \(n\) prompt tokens in one pass: each weight loaded from memory is used in \(n\) multiply-adds, so the arithmetic per byte grows with \(n\) and the GPU's compute units are the limit.

    **Decode** produces one token per sequence per pass: all 26 GB of weights (13B × 2 bytes) are read to do about \(2 \times 13\text{B} = 26\) GFLOPs, i.e. about **1 FLOP per byte**. An A100 can do about 312 TFLOP/s but read only about 2 TB/s (≈ 150 FLOPs per byte), so it waits on memory: 26 GB / 2 TB/s ≈ 13 ms per token whatever the compute. Batching \(B\) sequences reuses each weight load \(B\) times, which is why throughput rises with batch size until the KV cache fills memory.

??? question "Q2. Compute the KV cache of OPT-13B (40 layers, d = 5,120, fp16) per token and for 10 sequences of 2,048 tokens. How many such sequences fit in 12 GB?"
    Per token: \(2 \times 2 \times 40 \times 5{,}120 = 819{,}200\) bytes ≈ 0.8 MB. For \(10 \times 2{,}048 = 20{,}480\) tokens: \(16.8 \times 10^9\) bytes ≈ 15.6 GiB. 12 GB / (0.8192 MB × 2,048) = 12 × 10⁹ / 1.68 × 10⁹ ≈ **7** full-length sequences: this is why pre-allocating the maximum length limited the batch to about 8.

??? question "Q3. A request generates 37 tokens. How many KV slots are wasted with (a) pre-allocation of 2,048, (b) blocks of 16?"
    (a) \(2{,}048 - 37 = 2{,}011\) slots wasted (98.2%). (b) \(\lceil 37/16 \rceil = 3\) blocks = 48 slots, so \(48 - 37 = 11\) wasted (22.9% for this short request, at most 15 slots for any request). Over our 1,000 simulated requests, paging wasted 7.6 slots per request on average: utilisation 97.6% vs 15.5%.

??? question "Q4. Explain copy-on-write in PagedAttention with parallel sampling of 3 completions of a 100-token prompt (block size 16)."
    The prompt occupies \(\lceil 100/16 \rceil = 7\) blocks (6 full, 1 with 4 tokens). All 3 sequences' block tables point to the **same** 7 physical blocks, each with reference count 3: 7 blocks instead of 21. When sequence 1 writes its first new token into the shared, partly filled 7th block, vLLM sees count > 1, **copies** that block to a new physical block for sequence 1 and decrements the count. The 6 full blocks stay shared for the whole generation, saving \(2 \times 6 = 12\) blocks.

??? question "Q5. Prove that speculative sampling outputs tokens with exactly the target distribution q. Then verify for p = (0.25, 0.25, 0.25, 0.25), q = (0.5, 0.3, 0.15, 0.05)."
    \(P(x) = p(x)\min(1, q(x)/p(x)) + (1 - \beta)\, r(x)\), with acceptance \(\beta = \sum_x \min(p, q)\) and \(r = \max(0, q - p)/(1 - \beta)\). The first term is \(\min(p, q)\), the second \(\max(0, q - p)\); their sum is \(q(x)\).

    Numbers: \(\min(p, q) = (0.25, 0.25, 0.15, 0.05)\), so \(\beta = 0.70\). Residual \(\max(0, q-p) = (0.25, 0.05, 0, 0)\), normalised \((0.833, 0.167, 0, 0)\). Token 1: \(0.25 + 0.30 \times 0.833 = 0.50\) ✓; token 2: \(0.25 + 0.30 \times 0.167 = 0.30\) ✓; tokens 3, 4: 0.15, 0.05 ✓. Our simulation of 200,000 draws gave frequencies (0.501, 0.300, 0.149, 0.050) and acceptance 0.701.

??? question "Q6. With acceptance rate α = 0.7 and K = 4 guesses, how many tokens does one target pass produce on average? If one draft step costs c = 0.1 target passes, what is the speed-up?"
    Tokens per target pass: \((1 - 0.7^5)/(1 - 0.7) = (1 - 0.168)/0.3 = 2.77\). Cost per iteration: \(1 + Kc = 1 + 0.4 = 1.4\) target-pass equivalents. Speed-up \(= 2.77 / 1.4 = 1.98\times\). With \(K = 8\): \((1 - 0.7^9)/0.3 = 3.20\) tokens for \(1.8\) units: \(1.78\times\), worse: larger \(K\) only pays when \(\alpha\) is high or the draft is very cheap.

??? question "Q7. In the rejection-sampling table (dogs 0.8/0.9, love 0.7/0.8, chasing 0.9/0.8, after 0.8/0.3, cars 0.7/0.8 as draft/target), what is the probability that all five drafted tokens are accepted? That at least the first three are?"
    Acceptance probabilities \(\min(1, q/p)\): 1, 1, 0.889, 0.375, 1 (\(0.8/0.7 > 1\)). All five: \(1 \times 1 \times 0.889 \times 0.375 \times 1 = 0.333\). First three: \(0.889\). So the expected number of accepted tokens before the first rejection is \(1 + 1 + 0.889 + 0.889 \times 0.375 + 0.333 = 3.56\) out of 5.

??? question "Q8. How do Medusa and speculative decoding differ? Why does Medusa need tree attention?"
    | | Speculative decoding | Medusa |
    |---|---|---|
    | guesser | separate small draft model (same tokenizer) | \(k\) extra heads on the target's last hidden state |
    | guessing cost | \(K\) sequential draft passes | free: heads run in the same pass |
    | acceptance | exact rejection sampling (output = target distribution) | typical acceptance (approximate) or greedy |
    | training | draft must be trained / distilled | only the heads (backbone frozen) |

    Each head gives several candidates (top-\(s_k\)), so the guesses form a **tree** of continuations. Tree attention verifies all paths in one forward pass with a mask that lets each token attend only to its own ancestors, instead of one pass per path.

??? question "Q9. 4 requests with output lengths 10, 10, 10, 100 arrive together; the GPU holds 2 at a time. Count decoding steps for static and continuous batching."
    Static, batches (10, 10) and (10, 100): \(\max = 10\), then \(\max = 100\): 110 steps; slot-steps used \(130\) of \(2 \times 110 = 220\) (59%). Continuous: slots start with 10 and 10; at step 10 both free, take 10 and 100; at step 20 one slot frees, nothing left; the 100-token request ends at step 110. Also 110 steps here, because one long request dominates. If the order is (100, 10, 10, 10): static (100, 10), (10, 10) = 110 steps; continuous: slot A runs 100, slot B runs 10 + 10 + 10 = 30, finished at step **100**. Continuous batching helps most when many short requests can fill the gaps beside long ones, as in our 512-request simulation (14,419 → 4,436 steps).

## Further learning

<a class="video-card" href="https://www.youtube.com/watch?v=Ry8Bv2otZV0">
  <img src="https://img.youtube.com/vi/Ry8Bv2otZV0/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LLMs | Efficient LLM Decoding-I | Lec 15.1</span>
    <span class="video-card__meta">LCS2 IIT Delhi · YouTube</span>
    <span class="video-card__text">Prefill vs decode, the KV cache, its memory waste and PagedAttention. This post adds the paging and batching simulations.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=JVUWCv_vMFU">
  <img src="https://img.youtube.com/vi/JVUWCv_vMFU/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LLMs | Efficient LLM Decoding-II | Lec 15.2</span>
    <span class="video-card__meta">LCS2 IIT Delhi · YouTube</span>
    <span class="video-card__text">Speculative decoding, Medusa and lookahead decoding. This post measures speculative sampling and Medusa heads on our small GPT.</span>
  </span>
</a>

## References

1. Course slides: *Large Language Models, Lecture 16: Efficient LLM Decoding* (K. Ghosh), adapted from LCS2, IIT Delhi, ELL881/AIL821.
2. W. Kwon et al. (2023). *Efficient Memory Management for Large Language Model Serving with PagedAttention.* SOSP (vLLM).
3. T. Dao, D. Haziza, F. Massa, G. Sizov (2023). *Flash-Decoding for long-context inference.* PyTorch / Stanford CRFM blog.
4. Y. Leviathan, M. Kalman, Y. Matias (2023). *Fast Inference from Transformers via Speculative Decoding.* ICML.
5. C. Chen et al. (2023). *Accelerating Large Language Model Decoding with Speculative Sampling.* arXiv:2302.01318.
6. T. Cai et al. (2024). *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads.* ICML.
7. Y. Fu, P. Bailis, I. Stoica, H. Zhang (2024). *Break the Sequential Dependency of LLM Inference Using Lookahead Decoding.* ICML.
8. A. Saxena (2023). *Prompt Lookup Decoding.* GitHub: apoorvumang/prompt-lookup-decoding.
9. G.-I. Yu et al. (2022). *Orca: A Distributed Serving System for Transformer-Based Generative Models.* OSDI (iteration-level scheduling).
10. Hugging Face Transformers documentation: *Assisted decoding* (`generate(..., assistant_model=...)`).
