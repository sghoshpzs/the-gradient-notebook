---
title: "Model Compression: Quantization, Pruning & Distillation"
status: deep
description: "How to shrink an LLM: quantization to INT8 and below, pruning and knowledge distillation, with the maths and the loss each one costs on a small GPT."
---

A model that is cheaper to store and run reaches more users. This post follows the three lossy ways to shrink an LLM, from the simplest to the most involved, and applies each to our text8 GPT, measuring the held-out loss it costs:

- **quantization**: number formats, absmax and zero-point INT8, post-training quantization, the **outlier** problem and LLM.int8(), and **QLoRA**'s NF4 with double quantization;
- **pruning**: magnitude pruning vs **Wanda**, unstructured vs 2:4 structured sparsity;
- **distillation**: word-level knowledge distillation and sequence-level KD, with a student half the width of our GPT.

!!! abstract "Syllabus"
    **Large Language Models, Unit 4:** quantization, pruning and distillation (Lecture 15). **Generative AI Applications, Module 1:** fine-tuning LLMs for domains with 4-bit quantization (QLoRA).

    **Prerequisites:** [GPT: Causal LM Pre-training](../pretrained-lms/gpt.md) (the model and its loss), [PEFT](peft.md) (LoRA, used by QLoRA), [Scaling Laws & MoE](../pretrained-lms/scaling-moe.md) (why models are big).

!!! info "The experiments on this page"
    **Model:** our text8 GPT (4 layers, \(d = 256\), 5.24M parameters, held-out loss 4.696 nats per token in FP32). Every compressed version is scored on the same 200 held-out windows of 128 tokens. **Quantization:** weights of all linear layers round-tripped through INT8, INT4 and INT3 with absmax or zero-point scales, per tensor, per row, in blocks of 64, and NF4. **Pruning:** magnitude vs Wanda at 30%, 50%, 70% and 2:4. **Distillation:** a \(d = 128\) student trained for 2,000 steps on hard next tokens vs on the teacher's softened distribution (\(\tau = 2\)). All on 4 CPU cores.

## Why do we need model compression?

Larger models are better (see [Scaling Laws](../pretrained-lms/scaling-moe.md)), but a larger model means more **GPU memory**, more **latency**, higher **inference cost** and more energy. Why is *gpt-4o-mini* so much cheaper than *gpt-4o* (about 15–30× per token in API prices at the time)? The answer is cost-effective deployment:

| Route | Idea | Lossy? |
|---|---|---|
| **quantization** | keep the model, store and compute with fewer bits per number | yes, slightly |
| **pruning** | remove weights (or whole heads/neurons) that matter least | yes |
| **distillation** | train a smaller **student** to imitate a bigger **teacher** | yes |
| efficient engineering | KV cache, FlashAttention, batching ([Efficient Attention](../pretrained-lms/efficient-attention.md)) | no |

This post covers the three lossy routes and measures each on [our text8 GPT](../pretrained-lms/gpt.md).

## How the ideas evolved

```mermaid
flowchart TD
    A["Big fp32/fp16 model"] -- "16 bits per number<br/>is more than needed" --> Q["Quantization<br/>INT8 absmax / zero-point (PTQ)"]
    Q -- "outlier features above 6.7B<br/>break 8-bit quantization" --> I["LLM.int8() (2022)<br/>outlier columns in 16-bit"]
    I -- "fine-tuning still needs<br/>a 16-bit base model" --> QL["QLoRA (2023)<br/>NF4 + double quantization + LoRA"]
    A -- "many weights are near zero" --> P["Magnitude pruning (2015)"]
    P -- "ignores how large the inputs are" --> W["Wanda (2023)<br/>|weight| × ‖activation‖"]
    A -- "a small model trained on hard labels<br/>learns less per example" --> D["Distillation (2015)<br/>learn the teacher's soft distribution"]
    style QL fill:#3c5ac8
    QL["<span style='color:#fff'>QLoRA (2023)<br/>NF4 + double quantization + LoRA</span>"]
```

## Part 1 — Quantization { .part }

### 1. Number formats

!!! question "Why needed?"
    LLMs have billions of weights, and inference creates activations of the same order. Every number we store and move costs memory and bandwidth. How few bits can represent them well enough?

| Format | Sign | Exponent | Mantissa | Range | Bytes |
|---|---|---|---|---|---|
| FP32 | 1 | 8 | 23 | \(\pm 3.4\times10^{38}\) | 4 |
| FP16 | 1 | 5 | 10 | \(\pm 65{,}504\) | 2 |
| BF16 | 1 | 8 | 7 | like FP32, less precise | 2 |
| INT8 | 1 | — | 7 | −127 … 127 (−128 … 127) | 1 |
| INT4 / NF4 | — | — | — | 16 levels | 0.5 |

A 7B model is 28 GB in FP32, 14 GB in FP16, 7 GB in INT8 and 3.5 GB in 4-bit.

<figure markdown="span" class="slide-fig">
  ![FP32, FP16 and INT8 bit layouts](img/slides/l15-number-formats.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Bit layouts of FP32, FP16 and INT8. <span class="slide-src">LLM Lecture 15, slide 49 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

### 2. Absmax and zero-point quantization

<span class="def">**Absmax (symmetric) quantization** maps \([-\max|x|, \max|x|]\) onto \([-127, 127]\)</span>:

\[
s = \frac{2^{b-1} - 1}{\max |X|}, \qquad X_q = \operatorname{round}(s \cdot X), \qquad \hat{X} = \frac{X_q}{s},
\]

where \(b\) is the number of bits, \(s\) the scale factor, \(X_q\) the stored integers and \(\hat{X}\) the dequantized approximation.

!!! example "A worked example, INT8"
    Values \([5.47, 3.08, -7.59, 0, -1.95, -4.57, 10.8]\); \(\max|X| = 10.8\), so \(s = 127/10.8 = 11.76\).

    | \(x\) | 5.47 | 3.08 | −7.59 | 0 | −1.95 | −4.57 | 10.8 |
    |---|---|---|---|---|---|---|---|
    | \(11.76\,x\) | 64.3 | 36.2 | −89.3 | 0 | −22.9 | −53.7 | 127 |
    | \(X_q\) | 64 | 36 | −89 | 0 | −23 | −54 | 127 |
    | \(\hat{x} = X_q / 11.76\) | 5.44 | 3.06 | −7.57 | 0 | −1.96 | −4.59 | 10.8 |
    | error | −0.03 | −0.02 | 0.02 | 0 | −0.01 | −0.02 | 0 |

    The largest error is \(\le 1/(2s) = 0.043\), half a quantization step.

<span class="def">**Zero-point (asymmetric) quantization** maps \([\min X, \max X]\) onto \([0, 2^b - 1]\) with a shift \(z\), so skewed ranges (e.g. after ReLU, all positive) do not waste half the levels</span>:

\[
s = \frac{2^b - 1}{\max X - \min X}, \qquad z = \operatorname{round}(-s \cdot \min X), \qquad X_q = \operatorname{clamp}\big(\operatorname{round}(s X) + z,\; 0,\; 2^b - 1\big).
\]

**Granularity.** One scale for a whole matrix (**per-tensor**) is ruined by a single large value. One scale per row (**per-channel**, or "vector-wise") or per block of 64 values adapts to local ranges, at the cost of storing more scales.

<figure markdown="span" class="slide-fig">
  ![Absmax quantization of FP32 to INT8](img/slides/l15-absmax.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Absmax quantization: scale by 127 / max|x| and round. <span class="slide-src">LLM Lecture 15, slide 50 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

### 3. Post-training quantization (PTQ)

PTQ quantizes a trained model **without retraining**. Weights are constants, so their scales are computed once. Activations depend on the input, so their scales come from a **calibration set** of typical inputs (or are computed on the fly). Hardware rewards this: an H100 does 1,979 TFLOPS in FP16/BF16 tensor cores but 3,958 TOPS in INT8, twice as many.

**Vector-wise INT8 matmul**: quantize each row of \(X\) with its own constant \(c_x\) and each column of \(W\) with \(c_w\), multiply in INT8 (accumulating in INT32), then rescale:

\[
X W \approx \frac{(X_{i8} W_{i8}) \odot (c_x \otimes c_w)}{127 \cdot 127},
\]

where \(c_x \otimes c_w\) is the outer product of the scale vectors and \(\odot\) element-wise multiplication.

!!! example "Experiment: round-to-nearest quantization of our GPT"
    We quantize **every** weight matrix of our text8 GPT (5.24M parameters: the 4 blocks' linear layers and the tied embedding/output matrix), dequantize back to floats ("fake quantization", which gives exactly the rounding error of a real INT kernel), and measure loss on 25,600 held-out BPE tokens (200 windows × 128). Perplexity \(= e^{\text{loss}}\).

    | Scheme | INT8 | INT4 | INT3 |
    |---|---|---|---|
    | FP32 baseline | 109.5 | 109.5 | 109.5 |
    | absmax, one scale for the whole tensor | 109.9 | 696.4 | 11,453 |
    | absmax, one scale per row | 109.6 | 118.2 | 166.3 |
    | zero-point, per row | 109.6 | 115.4 | 140.4 |

    - **8 bits is free.** Every scheme stays within 0.4% of FP32, at a quarter of the memory (21.0 MB → 5.2 MB plus scales).
    - **Granularity matters more than the formula.** At 4 bits, one scale per tensor makes perplexity 6.4× worse: a single large weight stretches the scale and the rest round to a handful of levels. One scale per row (256 numbers each) brings the damage down to +8%.
    - **Zero-point helps at low bits.** Rows are not symmetric around 0, and the extra offset wins back 3 points at INT4 and 26 at INT3.

<figure markdown="span">
  ![Perplexity after quantization at 8, 4 and 3 bits](img/quant-bits.svg){ width="680" }
  <figcaption>Validation perplexity (log scale) of our GPT after quantizing all weights. Per-tensor scales collapse at 4 bits; per-row scales keep INT4 within 8% of FP32.</figcaption>
</figure>

### 4. LLM.int8(): the outlier problem

!!! question "Why needed?"
    Dettmers et al. (2022) found that 8-bit quantization works up to about 2.7B parameters, then collapses at around 6.7B. Why?

At that scale, **systematic outlier features** emerge: a few hidden dimensions take values up to 20× larger than the rest, in most layers and most tokens. Absmax then spends the whole \([-127, 127]\) range on the outlier, and all normal values round to 0 or ±1: everything quantizes to 0 except the outlier at 127.

<span class="def">**LLM.int8()** splits the matmul by feature dimension: columns of \(X\) containing any value above a threshold (6.0) are multiplied in **16-bit**, everything else in vector-wise **INT8**; the two results are added.</span> Outlier dimensions are about 0.1% of all, so almost all compute stays 8-bit, and the 16-bit accuracy is kept at every scale.

!!! example "Experiment: one outlier feature ruins vector-wise INT8"
    We took the first feed-forward layer of our GPT (\(256 \to 1{,}024\)), fed it 512 random input vectors, and multiplied **feature 7 by 40** to imitate an emergent outlier dimension. Relative error \(\|\hat{Y} - Y\| / \|Y\|\) of the output:

    | Input | Method | Relative error |
    |---|---|---|
    | no outlier | vector-wise INT8 | 0.99% |
    | with outlier | vector-wise INT8 | **3.71%** |
    | with outlier | LLM.int8(): columns above 6.0 kept in full precision | **0.39%** |

    The outlier inflates every row's scale, so the error almost quadruples. Moving that one column (0.4% of the features) to full precision cuts the error below even the no-outlier case, because the largest values are now exact.

<figure markdown="span" class="slide-fig">
  ![An outlier squashing all other values to zero](img/slides/l15-outlier.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> One outlier stretches the range, and every normal value rounds to zero. <span class="slide-src">LLM Lecture 15, slide 57 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![LLM.int8 mixed-precision decomposition](img/slides/l15-llm-int8.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> LLM.int8(): outlier columns go through FP16, the rest through INT8. <span class="slide-src">LLM Lecture 15, slide 58 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

### 5. QLoRA: fine-tuning on a 4-bit base model

!!! question "Why needed?"
    Fine-tuning a 65B model, even with LoRA, needs more than 780 GB with 16-bit full fine-tuning and about 130 GB just to hold the 16-bit base for LoRA. QLoRA (Dettmers et al., 2023) brings it under 48 GB, one GPU, without losing quality.

Four ideas:

1. **4-bit NormalFloat (NF4).** Pre-trained weights are roughly normally distributed. Instead of 16 **equally spaced** levels (INT4), use 16 levels at the **quantiles** of a normal distribution, so each level is used equally often ("equally-sized buckets"). Weights are scaled per block of 64 by their absmax, then rounded to the nearest NF4 level.
2. **Double quantization.** Each block of 64 weights has one FP32 scale: \(32/64 = 0.5\) extra bits per weight. Quantize those scales to 8 bits in blocks of 256: \(8/64 + 32/(64 \cdot 256) = 0.127\) bits per weight, saving about 0.37 bits per parameter (3 GB on a 65B model).
3. **Paged optimizers.** Optimizer states move automatically between GPU and CPU memory (NVIDIA unified memory) to survive memory spikes from long sequences.
4. **LoRA** adapters in BF16 on every linear layer; gradients flow through the frozen 4-bit weights, which are dequantized to BF16 on the fly:

\[
Y^{\text{BF16}} = X^{\text{BF16}}\, \operatorname{doubleDequant}\big(c_1^{\text{FP32}}, c_2^{k\text{-bit}}, W^{\text{NF4}}\big) + X^{\text{BF16}} L_1^{\text{BF16}} L_2^{\text{BF16}},
\]

where \(c_2\) are the quantized block scales, \(c_1\) the scales of those scales, and \(L_1 L_2\) the LoRA matrices.

Result (from the paper, mean 5-shot MMLU, LLaMA fine-tuned on Alpaca and FLAN v2): BF16 53.0, Float4 52.2, **NF4 + double quantization 53.1**. 4-bit NF4 loses nothing against 16-bit, while plain 4-bit floats lose almost a point.

!!! example "Experiment: NF4 vs INT4 on our GPT"
    Same model and test set as above, all weights at 4 bits with one absmax scale per **block of 64** weights (as in QLoRA):

    | 4-bit scheme | Perplexity | vs FP32 (109.5) |
    |---|---|---|
    | INT4, one scale per row (256 weights) | 118.2 | +8.0% |
    | INT4, zero-point per row | 115.4 | +5.4% |
    | INT4, blocks of 64 | 114.8 | +4.8% |
    | **NF4, blocks of 64** | **113.0** | **+3.2%** |

    Smaller blocks help a little; putting the 16 levels at normal quantiles helps more. NF4 cuts the INT4 damage by a third at the same 4 bits (plus 0.5 bits per weight for FP32 block scales, which double quantization would cut to 0.127). We did not train QLoRA itself: the `bitsandbytes` kernels need a GPU.

<figure markdown="span" class="slide-fig">
  ![NF4: equal-sized buckets under a normal distribution](img/slides/l15-nf4.webp){ width="560" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> NF4 puts the 16 levels at quantiles of a normal distribution, so each bucket holds equally many weights. <span class="slide-src">LLM Lecture 15, slide 61 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

## Part 2 — Pruning { .part }

### 6. Magnitude pruning

!!! question "Why needed?"
    Many weights are close to zero and contribute little. Remove them.

Han et al. (2015) and See et al. (2016): set the weights with the smallest \(|W_{ij}|\) to zero. See et al. pruned 40% of a translation model's weights with negligible loss, and with a **retraining** phase after pruning, 80%.

**Unstructured vs structured.** Removing individual weights gives sparse matrices that save time only with hardware or kernels that support sparsity. **Structured** pruning removes whole rows, attention heads, neurons or layers, giving a genuinely smaller dense model (e.g. CoFi, Xia et al. 2022, learns masks over heads, FFN dimensions and layers of BERT). In between, NVIDIA A100 tensor cores accelerate **2:4 sparsity**: in every block of 4 consecutive weights, 2 are zero, storing the 2 values plus 2-bit indices.

<figure markdown="span" class="slide-fig">
  ![Unstructured vs structured pruning](img/slides/l15-pruning-types.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Unstructured pruning removes single weights; structured pruning removes whole neurons. <span class="slide-src">LLM Lecture 15, slide 69 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

### 7. Wanda: pruning by weights and activations

!!! question "Why needed?"
    A small weight multiplied by a very large input (an outlier feature!) can matter more than a large weight with a tiny input. Magnitude alone misses that.

Wanda (Sun et al., 2023) scores each weight by its magnitude times the norm of its input feature over a small calibration set, and prunes **per output row**:

\[
S_{ij} = |W_{ij}| \cdot \|X_j\|_2,
\]

where \(X_j\) collects the \(j\)-th input feature over all calibration tokens. No retraining, no weight update: one forward pass for the norms, then a sort.

!!! example "A worked example: magnitude vs Wanda"
    \(W = \begin{bmatrix} 4 & 0 & 1 & -1 \\ 3 & -2 & -1 & -3 \\ -3 & 1 & 0 & 2 \end{bmatrix}\), input norms \(\|X\| = (1, 2, 8, 3)\). Keep the 2 most important weights in each row (50%).

    Magnitude scores are \(|W|\); Wanda multiplies column \(j\) by \(\|X_j\|\):

    | row | Wanda scores \(\lvert W_{ij}\rvert \cdot \lVert X_j \rVert\) | kept by magnitude | kept by Wanda |
    |---|---|---|---|
    | 1 | 4, 0, 8, 3 | 4 and one of ±1 (tie) | **1** (score 8) and **4** (score 4) |
    | 2 | 3, 4, 8, 9 | 3 and −3 | **−1** (score 8) and **−3** (score 9) |
    | 3 | 3, 2, 0, 6 | −3 and 2 | **−3** (score 3) and **2** (score 6) |

    Row 2 shows the difference: magnitude keeps the weight 3 on a weak input (score 3) and drops −1 on the strongest input (score 8).

!!! example "Experiment: magnitude vs Wanda on our GPT"
    One-shot pruning of every linear layer in the 4 blocks (per output row, no retraining). Wanda's input norms come from 32 calibration windows of 128 training tokens. Perplexity on the same 25,600 held-out tokens (FP32: 109.5):

    | Sparsity | Magnitude | Wanda |
    |---|---|---|
    | 30% | **112.0** | 115.2 |
    | 50% | **125.8** | 161.0 |
    | 70% | **247.5** | 638.5 |
    | 2:4 (50%, hardware pattern) | **153.3** | 198.4 |

    **A surprise: Wanda lost at every sparsity.** This is the opposite of the paper, where at 50% on LLaMA-7B Wanda reaches 7.26 perplexity against 17.29 for magnitude. A likely reason is that Wanda's advantage comes from the huge outlier features of large LLMs. In our model, the largest input-feature norm of a layer is only 1.7–5.3× its median (we measured all 16 layers), so the activation factor mostly adds noise to the ranking. We have not proved this explanation; it is our best guess.

    Other readings: 30% sparsity is nearly free (+2%); 2:4 is worse than unstructured 50% (153 vs 126), the price of a pattern that sparse tensor cores can speed up.

<figure markdown="span">
  ![Perplexity vs sparsity, magnitude and Wanda](img/prune-sparsity.svg){ width="680" }
  <figcaption>Perplexity after one-shot pruning. Both criteria are fine up to 30% and break past 50%; on this small model magnitude beats Wanda. Squares: the 2:4 semi-structured pattern at 50%.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Magnitude pruning vs Wanda on a small weight matrix](img/slides/l15-wanda.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Magnitude pruning vs Wanda (|W|·‖X‖), compared per output row. <span class="slide-src">LLM Lecture 15, slide 72 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

## Part 3 — Distillation { .part }

### 8. Knowledge distillation

!!! question "Why needed?"
    Pruning and quantization keep the architecture. Distillation trains a genuinely **smaller** model, of any architecture, to imitate the big one.

Hinton et al. (2015): the teacher's output distribution carries more information than the gold label. For a gold label \([0, 0, 1, 0, 0]\), the teacher might predict \([0.10, 0.20, 0.50, 0.15, 0.05]\): it says which wrong answers are *almost* right ("dark knowledge"). Train the student on both:

\[
\mathcal{L}_{\text{NLL}}(\theta) = -\sum_{k=1}^{|V|} \mathbb{1}\{y = k\} \log p(y = k \mid x; \theta), \qquad
\mathcal{L}_{\text{KD}}(\theta; \theta_T) = -\sum_{k=1}^{|V|} q(y = k \mid x; \theta_T) \log p(y = k \mid x; \theta),
\]

where \(q\) is the teacher's distribution (often softened with a temperature \(\tau > 1\), and the loss multiplied by \(\tau^2\)), and the student minimises a weighted sum. Pros: no restriction on the student's structure; the biggest potential gain in speed. Cons: needs training data, and it is expensive to run the teacher to get soft labels.

**Sequence-level distillation** (Kim & Rush, 2016). For sequence models, word-level KD matches the teacher's distribution at every position. Sequence-level KD instead approximates the teacher's distribution over **whole sequences** by its single best output (beam search), \(\hat{y}\), and trains the student on it with ordinary cross-entropy: \(\mathcal{L}_{\text{SEQ-KD}} \approx -\log p(\hat{y} \mid s)\). Generating data with a big model and fine-tuning a small one on it, as in [Self-Instruct and Alpaca](instruction-tuning.md), is sequence-level distillation.

!!! example "Experiment: distilling our GPT into a smaller one"
    **Teacher:** our text8 GPT (\(d = 256\), 4 layers, 5.24M parameters). **Student:** the same shape at \(d = 128\) (1.83M parameters, 35% of the teacher). Two students with identical seeds, data order and schedule (2,000 steps of 32 × 128 tokens, AdamW, cosine learning rate from \(3 \times 10^{-3}\)):

    - **plain:** cross-entropy on the next token;
    - **distilled:** \(0.5\,\mathcal{L}_{\text{NLL}} + 0.5\,\tau^2\,\mathrm{KL}(q_\tau \,\|\, p_\tau)\) with temperature \(\tau = 2\), where \(q_\tau\) is the teacher's softened distribution.

    | Model | Parameters | Validation loss | Perplexity |
    |---|---|---|---|
    | teacher | 5.24M | 4.696 | 109.5 |
    | student, plain | 1.83M | 5.396 | 220.5 |
    | student, distilled | 1.83M | **5.163** | **174.7** |

    - Distillation closes **one third** of the gap to the teacher: \((5.396 - 5.163) / (5.396 - 4.696) = 0.233 / 0.700 = 33\%\).
    - It also learns faster: the distilled student passes the plain student's **final** perplexity (220.5) at about step 1,000, half the steps.
    - The cost: every step also runs the teacher. On our CPU the distilled run took 2,676 s against 978 s (part of that gap is because other jobs were running at the same time).
    - The student is still far from the teacher (175 vs 110). Distillation helps a small model use its capacity better; it cannot give it the capacity it lacks.

<figure markdown="span">
  ![Validation perplexity of plain and distilled students](img/distill-curves.svg){ width="680" }
  <figcaption>Validation perplexity during training. The teacher's soft targets help at every step, and the distilled student ends 21% lower in perplexity than the one trained on hard labels.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Teacher-student distillation with soft targets](img/slides/l15-distillation.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Knowledge distillation: the student learns from the teacher's soft predictions as well as the gold label. <span class="slide-src">LLM Lecture 15, slide 77 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

!!! failure "Drawback"
    All three routes trade accuracy for size, and the trade is uneven: 8-bit is nearly free, 4-bit needs care (NF4, blocks), 3-bit and 70% sparsity break small models. Distillation needs a full training run. And compression does not touch the other inference cost: **decoding is sequential**, one forward pass per token.

!!! success "What came next"
    Speed up generation itself: PagedAttention, continuous batching and speculative decoding, in [Efficient LLM Inference](../llm-frontiers/efficient-inference.md).

## Code

=== "From scratch"

    ```python
    import numpy as np

    def absmax_quant(x, bits=8):
        s = (2 ** (bits - 1) - 1) / np.abs(x).max()
        q = np.round(s * x).astype(np.int8 if bits == 8 else np.int32); return q, s
    def zeropoint_quant(x, bits=8):
        s = (2 ** bits - 1) / (x.max() - x.min()); z = np.round(-s * x.min())
        q = np.clip(np.round(s * x) + z, 0, 2 ** bits - 1); return q, s, z

    x = np.array([5.47, 3.08, -7.59, 0, -1.95, -4.57, 10.8])        # the worked example
    q, s = absmax_quant(x)
    print("scale %.2f  int8" % s, q, " dequantized", (q / s).round(2))
    # scale 11.76  int8 [ 64  36 -89   0 -23 -54 127]  dequantized [ 5.44  3.06 -7.57  0.   -1.96 -4.59 10.8 ]
    q, s, z = zeropoint_quant(x)
    print("zero-point: scale %.2f zero %d" % (s, z), q.astype(int), " dequantized", ((q - z) / s).round(2))
    # zero-point: scale 13.87 zero 105 [181 148   0 105  78  42 255]  dequantized [ 5.48  3.1  -7.57  0.  -1.95 -4.54 10.82]

    # An outlier ruins per-tensor absmax: every normal value rounds to almost nothing
    w = np.random.default_rng(0).normal(0, 1, 1000); w[0] = 60
    q, s = absmax_quant(w)
    print("with outlier: %d distinct int8 levels used, mean error %.3f" % (len(np.unique(q)), np.abs(q / s - w).mean()))
    # with outlier: 16 distinct int8 levels used, mean error 0.119   (of 255 available)

    # Magnitude vs Wanda on the worked example's matrix (keep 2 per row)
    W = np.array([[4, 0, 1, -1], [3, -2, -1, -3], [-3, 1, 0, 2]], float); Xn = np.array([1, 2, 8, 3], float)
    for name, S in [("magnitude", np.abs(W)), ("wanda", np.abs(W) * Xn)]:
        keep = np.argsort(-S, 1, kind="stable")[:, :2]; P = np.zeros_like(W); np.put_along_axis(P, keep, np.take_along_axis(W, keep, 1), 1)
        print(name, P.astype(int).tolist())
    # magnitude [[4, 0, 1, 0], [3, 0, 0, -3], [-3, 0, 0, 2]]
    # wanda     [[4, 0, 1, 0], [0, 0, -1, -3], [-3, 0, 0, 2]]   (row 2 keeps -1, which sees the big input)
    ```

=== "Hugging Face (bitsandbytes)"

    ```python
    # NOT RUN here: bitsandbytes 4-bit/8-bit loading needs a CUDA GPU (and the model download needs Hugging Face access).
    # This is the standard QLoRA setup (Dettmers et al., 2023) with transformers + peft.
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    bnb = BitsAndBytesConfig(load_in_4bit=True,
                             bnb_4bit_quant_type="nf4",            # 4-bit NormalFloat
                             bnb_4bit_use_double_quant=True,       # quantize the block scales too
                             bnb_4bit_compute_dtype=torch.bfloat16) # dequantize to BF16 for the matmuls
    model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf", quantization_config=bnb, device_map="auto")
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                             "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()          # about 40M trainable of 6.7B (0.6%)
    print(model.get_memory_footprint() / 2**30, "GiB")   # about 4 GiB instead of 13.5 GiB in fp16

    # 8-bit inference with LLM.int8() (outlier columns kept in fp16):
    # AutoModelForCausalLM.from_pretrained(name, quantization_config=BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=6.0))
    ```

=== "PyTorch"

    ```python
    import sys, copy, torch, torch.nn as nn, torch.nn.utils.prune as prune
    sys.path.insert(0, "/tmp/exp/gpt"); from model import GPT          # our text8 GPT
    m = GPT(8000, 256, 4, 4); m.load_state_dict(torch.load("/tmp/exp/gpt/main_final.pt")); m.eval()
    import numpy as np, torch.nn.functional as F
    ids = torch.from_numpy(np.load("/tmp/data/ids.npy")[-50000:].astype(np.int64))    # held-out text8 tokens
    x, y = ids[:128 * 32].view(32, 128), ids[1:128 * 32 + 1].view(32, 128)
    loss = lambda model: F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()

    # 1. dynamic INT8 quantization of every nn.Linear (weights int8, activations quantized on the fly)
    q = torch.ao.quantization.quantize_dynamic(copy.deepcopy(m), {nn.Linear}, dtype=torch.qint8)
    with torch.no_grad(): print("held-out loss fp32 %.3f, int8 dynamic %.3f" % (loss(m), loss(q)))   # 4.846 vs 4.854 (one 4,096-token batch)

    # 2. unstructured magnitude pruning, 50% of each Linear (L1 = smallest |w|)
    p = copy.deepcopy(m)
    for mod in p.modules():
        if isinstance(mod, nn.Linear) and mod.weight is not p.tok.weight:
            prune.l1_unstructured(mod, "weight", amount=0.5); prune.remove(mod, "weight")
    lin = [mod.weight for mod in p.modules() if isinstance(mod, nn.Linear) and mod.weight is not p.tok.weight]
    print("sparsity of Linear weights: %.3f" % (sum((w == 0).sum().item() for w in lin) / sum(w.numel() for w in lin)))   # 0.500
    with torch.no_grad(): print("held-out loss after 50%% magnitude pruning %.3f" % loss(p))     # 4.973
    ```

=== "TensorFlow"

    ```python
    import numpy as np, tensorflow as tf
    rng = np.random.default_rng(0)
    W = tf.constant(rng.normal(0, 0.02, (256, 256)).astype("float32"))
    x = tf.constant(rng.normal(size=(512, 256)).astype("float32"))

    def fake_quant(w, bits):                     # quantize + dequantize, per output column (absmax-style range)
        m = tf.reduce_max(tf.abs(w), axis=0)
        return tf.quantization.fake_quant_with_min_max_vars_per_channel(w, -m, m, num_bits=bits, narrow_range=True)

    exact = x @ W
    for bits in [8, 4]:
        err = tf.norm(x @ fake_quant(W, bits) - exact) / tf.norm(exact)
        print("int%d per-channel: relative output error %.4f" % (bits, float(err)))   # int8 0.0070, int4 0.1274

    for sparsity in [0.5, 0.7]:                   # magnitude pruning with a threshold on |w|
        thr = np.quantile(np.abs(W.numpy()), sparsity)
        Wp = tf.where(tf.abs(W) > thr, W, tf.zeros_like(W))
        print("prune %d%%: relative output error %.4f" % (100 * sparsity, float(tf.norm(x @ Wp - exact) / tf.norm(exact))))   # 50%: 0.2679, 70%: 0.4658 (random weights, no retraining)
    ```

The from-scratch, PyTorch and TensorFlow tabs were run on CPU. The **bitsandbytes tab was not run**: 4-bit loading needs a CUDA GPU, which this sandbox does not have; it follows the Hugging Face documentation.

## Exam-style questions

??? question "Q1. Quantize x = (0.9, −2.4, 1.6, 0.1) to INT8 with absmax, then dequantize. What is the largest error, and the bound?"
    \(\max|x| = 2.4\), \(s = 127/2.4 = 52.92\). \(sx = (47.6, -127, 84.7, 5.3)\) → \(X_q = (48, -127, 85, 5)\). \(\hat x = X_q/s = (0.907, -2.4, 1.606, 0.094)\). Errors \((0.007, 0, 0.006, -0.006)\): largest 0.007, within the bound \(1/(2s) = 0.0094\).

??? question "Q2. Quantize x = (0.0, 0.5, 1.0, 3.0) to 4 bits with absmax and with zero-point. Which is better and why?"
    **Absmax** (levels −7…7): \(s = 7/3 = 2.333\); \(sx = (0, 1.17, 2.33, 7)\) → \((0, 1, 2, 7)\) → \(\hat x = (0, 0.43, 0.86, 3.0)\); errors up to 0.14. **Zero-point** (levels 0…15): \(s = 15/3 = 5\), \(z = 0\); \(sx = (0, 2.5, 5, 15)\) → \((0, 2, 5, 15)\) (round half to even: 2) → \(\hat x = (0, 0.4, 1.0, 3.0)\); errors up to 0.1. Zero-point wins: all values are non-negative, so absmax wastes the 7 negative levels; zero-point uses all 16 levels on \([0, 3]\) and halves the step size (0.2 vs 0.43).

??? question "Q3. One row of activations is (0.3, −0.2, 25.0, 0.1). Explain what per-tensor INT8 absmax does to the small values, and how LLM.int8() fixes it."
    \(s = 127/25 = 5.08\). \(0.3 \cdot 5.08 = 1.52 \to 2\), so \(\hat x = 0.39\) (30% error); \(-0.2 \to -1 \to -0.197\); \(0.1 \to 0.51 \to 1 \to 0.197\) (97% error). Every small value lands on one of a few levels: their information is mostly destroyed. LLM.int8() detects the outlier dimension (25.0 > threshold 6), multiplies that column of \(X\) (and row of \(W\)) in FP16, and quantizes the rest with their own small scale (\(127/0.3 = 423\)), where 0.1 becomes \(42 \to 0.0993\).

??? question "Q4. Memory of a 7B model in FP16, INT8, NF4 with FP32 block scales (block 64), and NF4 with double quantization."
    FP16: 14 GB. INT8: 7 GB (plus small per-row scales). NF4: \(7\text{B} \times 4.5/8\) bits = 3.94 GB (4 bits + 32/64 = 0.5 bits for scales). Double quantization: \(7\text{B} \times 4.127/8 = 3.61\) GB, saving about 0.33 GB.

??? question "Q5. Why are NF4 levels placed at normal quantiles? What does that achieve?"
    Pre-trained weights in a block are roughly \(\mathcal{N}(0, \sigma^2)\). After absmax normalisation to \([-1, 1]\), placing the 16 levels at quantiles of the normal means each level is used by about the same number of weights (information-theoretically optimal for that distribution). Uniform INT4 puts levels evenly, so most weights (near 0) share a few levels while the outer levels are rarely used. NF4 also has an exact zero.

??? question "Q6. Apply 2:4 structured sparsity to the row (0.4, −0.1, 0.05, −0.9, 0.3, 0.2, −0.6, 0.01) by magnitude. What is the speed-up on hardware that supports it?"
    In each group of 4 keep the 2 largest \(|w|\): group 1 (0.4, −0.1, 0.05, −0.9) → keep 0.4 and −0.9; group 2 (0.3, 0.2, −0.6, 0.01) → keep 0.3 and −0.6. Result (0.4, 0, 0, −0.9, 0.3, 0, −0.6, 0). 50% sparsity; NVIDIA Ampere sparse tensor cores run such matmuls up to 2× faster in theory (about 1.3–1.6× end to end), while unstructured 50% sparsity gives no speed-up on standard dense kernels.

??? question "Q7. With the worked Wanda example, prune row 2 of W, (3, −2, −1, −3), with input norms (1, 2, 8, 3) to 50% by magnitude and by Wanda. Which keeps more of the output's energy?"
    Magnitude keeps 3 and −3 (drops −2, −1). Wanda scores \((3, 4, 8, 9)\) keep −1 and −3. Contribution sizes \(|W_{ij}|\,\|X_j\|\): kept by magnitude \(3 + 9 = 12\) of total \(3 + 4 + 8 + 9 = 24\) (50%); kept by Wanda \(8 + 9 = 17\) (71%). Wanda keeps the weights that actually move the output.

??? question "Q8. A teacher gives q = (0.6, 0.3, 0.1) and the gold label is class 1. Compute the student's NLL loss and KD loss if the student predicts p = (0.5, 0.4, 0.1). Why is KD more informative?"
    NLL \(= -\log 0.5 = 0.693\). KD (cross-entropy with q) \(= -(0.6 \log 0.5 + 0.3 \log 0.4 + 0.1 \log 0.1) = 0.6(0.693) + 0.3(0.916) + 0.1(2.303) = 0.416 + 0.275 + 0.230 = 0.921\). NLL only says "class 1"; KD also tells the student that class 2 is a plausible confusion and class 3 is not, so each example carries more bits, which helps a small student most when data or steps are limited.

??? question "Q9. Compare quantization, pruning and distillation on retraining needed, hardware support and typical savings."
    | | Retraining | Hardware/kernels | Typical saving |
    |---|---|---|---|
    | PTQ quantization | none (calibration only) | INT8 widely; 4-bit needs special kernels | 2–4× memory, speed if memory-bound |
    | Pruning | none (Wanda) or some (magnitude + retrain) | unstructured: little; 2:4 on Ampere+; structured: any | 1.3–2× at 50% |
    | Distillation | full training of the student | any (a normal smaller model) | any size, e.g. DistilBERT 40% smaller, 60% faster |

## Further learning

<a class="video-card" href="https://www.youtube.com/watch?v=FKhjxjjupLA">
  <img src="https://img.youtube.com/vi/FKhjxjjupLA/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LLMs | Quantization, Pruning &amp; Distillation | Lec 14.2</span>
    <span class="video-card__meta">LCS2 IIT Delhi · YouTube</span>
    <span class="video-card__text">The lecture behind the slides: number formats, absmax and zero-point, LLM.int8(), QLoRA, magnitude and Wanda pruning, and distillation. This post measures each on our small GPT.</span>
  </span>
</a>

## References

1. Course slides: *Large Language Models, Lecture 15: Quantization, Pruning & Distillation* (K. Ghosh), adapted from LCS2, IIT Delhi, ELL881/AIL821.
2. T. Dettmers, M. Lewis, Y. Belkada, L. Zettlemoyer (2022). *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale.* NeurIPS.
3. T. Dettmers, A. Pagnoni, A. Holtzman, L. Zettlemoyer (2023). *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS.
4. S. Han, J. Pool, J. Tran, W. Dally (2015). *Learning both Weights and Connections for Efficient Neural Networks.* NeurIPS.
5. A. See, M.-T. Luong, C. D. Manning (2016). *Compression of Neural Machine Translation Models via Pruning.* CoNLL.
6. M. Sun, Z. Liu, A. Bair, J. Z. Kolter (2024). *A Simple and Effective Pruning Approach for Large Language Models.* ICLR (Wanda).
7. E. Frantar, D. Alistarh (2023). *SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot.* ICML.
8. A. Mishra et al. (2021). *Accelerating Sparse Deep Neural Networks.* arXiv:2104.08378 (2:4 sparsity on Ampere).
9. G. Hinton, O. Vinyals, J. Dean (2015). *Distilling the Knowledge in a Neural Network.* arXiv:1503.02531.
10. Y. Kim, A. M. Rush (2016). *Sequence-Level Knowledge Distillation.* EMNLP.
11. V. Sanh, L. Debut, J. Chaumond, T. Wolf (2019). *DistilBERT, a distilled version of BERT.* arXiv:1910.01108.
12. M. Nagel et al. (2021). *A White Paper on Neural Network Quantization.* arXiv:2106.08295.
13. Hugging Face documentation: *bitsandbytes* integration (`BitsAndBytesConfig`, `load_in_4bit`, `bnb_4bit_quant_type="nf4"`).
