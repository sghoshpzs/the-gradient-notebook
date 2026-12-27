---
title: "Transformer Architecture: Encoder & Decoder"
status: deep
description: "The Transformer architecture explained: encoder and decoder blocks, residual connections, layer normalization, masked attention and cross-attention."
---

The **Transformer** (Vaswani et al., 2017) is the first sequence-to-sequence model built from attention alone. It combines [self-attention](self-attention.md), [multi-head attention and positional encoding](multihead-positional.md) and the [encoder–decoder](../sequence/seq2seq.md) plan with a few new parts. This post is in two parts:

- **Part 1, the encoder:** input embeddings, residual connections, layer normalisation and the position-wise feed-forward network.
- **Part 2, the decoder:** masked self-attention, cross-attention, the final linear + softmax layer, and how the whole model is trained and run.

Every claim we could test, we tested on a Transformer written from scratch and trained for this post.

!!! abstract "Syllabus"
    **LLMs, Unit 1:** Encoder–decoder; encoder stack; batch & layer normalisation; teacher forcing; masked attention. **Deep Learning:** Transformers.

    **Prerequisites:** [Self-Attention](self-attention.md), [Multi-Head Attention & Positional Encoding](multihead-positional.md), [Seq2Seq](../sequence/seq2seq.md) (teacher forcing, autoregressive decoding), [Attention](../sequence/attention.md) (cross-attention is Bahdanau/Luong attention), mean and standard deviation, softmax and cross-entropy, backpropagation.

!!! info "The experiments on this page"
    - **Model:** our from-scratch Transformer (the PyTorch tab in [Code](#code)), post-LN as in the paper, \(d_{\text{model}} = 64\), 4 heads, \(d_{ff} = 256\), dropout 0.1, trained with Adam (\(\beta_2 = 0.98\)), 500 warm-up steps and cosine decay, on 4 CPU cores.
    - **Task:** date normalisation, *"thursday, march 12, 1998"* or *"12.3.1998"* (six formats) → *"1998-03-12"*, character level. 20,000 training dates from 1950–2029, 1,000 different test dates, greedy decoding.
    - **Runs:** a 2+2-layer model (8,000 steps, 238k parameters) for the attention plots and inference trace; two 6+6-layer models with and without residual connections (4,000 steps each, 705k parameters).
    - The batch-norm/layer-norm comparison uses a synthetic padded batch, and the feed-forward and output-layer examples use small hand-picked matrices; all their numbers are computed by code.

## Where we left off

| Have | Still missing |
|---|---|
| Self-attention: contextual vectors, all words in parallel | non-linearity (attention mixes linearly) |
| Multi-head attention, positional encoding | a way to stack many layers and still train |
| Attention between two sequences (Bahdanau, Luong) | a decoder that trains in parallel without seeing the future |

## How the ideas evolved

```mermaid
flowchart TD
    A["Self-attention<br/>+ multi-head + PE"] -- "deep stacks don't train" --> B["+ residual connections<br/>+ layer norm"]
    B -- "linear mixing only" --> C["+ position-wise FFN<br/>= encoder block"]
    C -- "decoder would see future words" --> D["+ masked self-attention"]
    D -- "decoder can't see the source" --> E["+ cross-attention<br/>+ linear & softmax<br/>= Transformer, 2017"]
    E -- "one model per task, trained from scratch" --> F["Pre-training: BERT, GPT, T5"]
```

## The big picture

The Transformer is an **encoder** stack and a **decoder** stack of \(N = 6\) blocks each (same architecture, **separate parameters**). The encoder turns the source sentence into one contextual vector per token; the decoder generates the target one token at a time while reading those vectors.

<figure markdown="span">
  ![Transformer architecture](img/transformer-architecture.svg){ width="700" }
  <figcaption>The Transformer, redrawn after Figure 1 of Vaswani et al. (2017). Encoder (left): multi-head self-attention and a feed-forward network, each wrapped by a residual connection (green) that skips the sublayer and is added back in "Add & Norm". Decoder (right): masked self-attention, cross-attention and a feed-forward network, each with its own residual. The encoder's final output (purple) supplies the keys K and values V of the cross-attention in every decoder layer; the queries Q come from the decoder. Both stacks repeat N = 6 times.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Transformer architecture from Vaswani et al.](img/slides/c62-architecture.webp){ width="380" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> The Transformer as drawn in the paper (Vaswani et al., 2017). <span class="slide-src">LCS2 Lecture 6.2, slide 3 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

| Hyper-parameter | Base model | Big model |
|---|---|---|
| layers \(N\) (encoder and decoder each) | 6 | 6 |
| \(d_{\text{model}}\) | 512 | 1024 |
| heads \(h\), head size \(d_k\) | 8, 64 | 16, 64 |
| feed-forward size \(d_{ff}\) | 2048 | 4096 |
| dropout | 0.1 | 0.3 |
| parameters | 65M | 213M |

!!! note "A common mistake"
    The large Transformer is sometimes said to have 12 layers. In the paper both models have \(N = 6\) encoder and 6 decoder layers; the big model is **wider**, not deeper. The 12 and 24 layers belong to BERT-base and BERT-large.

## Part 1 — The encoder { .part }

Each encoder block has two sub-layers, self-attention and a feed-forward network, each wrapped in a residual connection and layer normalisation ("Add & Norm").

### 1. Input: embeddings and positional encoding

Each source token's 512-d embedding is multiplied by \(\sqrt{d_{\text{model}}}\) and added to its **positional encoding** ([previous post](multihead-positional.md)), **once**, below the first block. For *"How are you"* this gives a 3 × 512 matrix \(X\), which goes into [multi-head self-attention](multihead-positional.md). Stacking 6 attention layers raises two problems, fixed in sections 2–4: signal and gradient fade with depth, and attention alone is only a weighted average.

### 2. Residual connections

!!! question "Why needed?"
    A deep stack must still pass useful signal forward and gradient backward.

<span class="def">A **residual connection** adds a sub-layer's input to its output, \(\mathbf{x} + F(\mathbf{x})\), so the sub-layer only has to learn a correction to its input</span>. The idea comes from ResNets (He et al., 2016). It helps in two ways:

- **Gradient flow:** \(\partial(\mathbf{x} + F(\mathbf{x}))/\partial\mathbf{x} = I + \partial F/\partial\mathbf{x}\), so the gradient always has a direct path (the \(I\)) to earlier layers.
- **Preserving the input:** if a sub-layer learns something unhelpful, the original features still pass through.

A widely shared story from the Kaggle community: a user implemented the Transformer from the paper, left out the residual connections, and got poor results however the other settings were tuned, until the residuals were added back. The paper uses them but never explains why they matter so much, which is why the story spread. The experiment below reproduces it.
{ .aside }

We trained the same 6+6-layer model with and without them:

<figure markdown="span">
  ![Training with and without residual connections](img/residual-ablation.svg){ width="600" }
  <figcaption>Two 6+6-layer Transformers, identical except for the residual connections (705k parameters each, 4,000 steps). With them the loss falls to 0.0003; without them it stalls at 1.5.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Traditional feedforward vs residual block](img/slides/c62-residual.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> A residual connection adds a layer's input to its output. <span class="slide-src">LCS2 Lecture 6.2, slide 41 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

| 6+6 layers, date task | exact match | per-character | final training loss |
|---|---|---|---|
| with residual connections | **100.0%** | **100.0%** | 0.0003 |
| without | 0.0% | 19.8% | 1.50 |

??? note "Why the model without residuals fails (measured at initialisation)"
    It outputs one repeated digit (*"21 march 1958"* → *"88888888888"*). Two causes:

    - **Token vectors collapse.** The average cosine similarity between different tokens' vectors rises slowly from 0.39 to 0.57 over the six encoder layers with residuals. Without them it is 0.975 after layer 1 and **1.000** from layer 2 on: every token has the same vector ("rank collapse", Dong et al., 2021).
    - **Gradients vanish.** The gradient reaching \(W_Q\) of encoder layers 3–6 was about \(10^{-7}\)–\(10^{-9}\) without residuals, against about 0.015 with them.

!!! failure "Drawback"
    Adding \(\mathbf{x} + F(\mathbf{x})\) at every sub-layer makes the values grow and drift as layers stack up.

!!! success "What came next"
    Normalise after each addition: the "Norm" in "Add & Norm".

### 3. Layer normalisation

!!! question "Why needed?"
    Inputs to each layer that keep changing scale make training slow and unstable. Rescaling hidden values to mean 0 and standard deviation 1 keeps them in a stable range and gives gradients consistent sizes across layers.

**Batch normalisation**, the usual choice for images, computes each feature's mean and standard deviation **across the examples of the batch**. That breaks on text: sentences are **padded with zeros** to the longest one, so the statistics come mostly from padding. We built such a batch (31 sentences of 5–30 tokens, one of 100, 8 features with true mean 2 and standard deviation 1):

<figure markdown="span">
  ![Batch norm vs layer norm on a padded batch](img/batchnorm-vs-layernorm.svg){ width="760" }
  <figcaption>Left: 79% of the batch is padding (white). Middle: batch norm, with statistics polluted by the padding (mean estimated as 0.42 instead of 2.0), leaves the real tokens with mean 1.68 instead of 0. Right: layer norm normalises each token over its own features, so the real tokens get mean 0.00 and standard deviation 1.00 exactly.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Layer normalization across features](img/slides/c62-layernorm.webp){ width="560" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Layer norm: statistics per sample, across the features. <span class="slide-src">LCS2 Lecture 6.2, slide 51 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Batch normalization across the mini-batch](img/slides/c62-batchnorm.webp){ width="560" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Batch norm: statistics per feature, across the mini-batch. <span class="slide-src">LCS2 Lecture 6.2, slide 47 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

Batch norm also needs large batches, behaves differently at training and inference, and makes one sentence's output depend on the rest of the batch: scaling the other 31 sentences changed sentence 1's normalised values by up to 4.2 (layer norm: exactly 0).

<span class="def">**Layer normalisation** (Ba et al., 2016) computes the mean and standard deviation **over the features of each token**, independently of every other token and sentence</span>:

\[
\mu = \frac{1}{d}\sum_{k=1}^{d} x_k, \qquad \sigma^2 = \frac{1}{d}\sum_{k=1}^{d}(x_k - \mu)^2,
\]

\[
\operatorname{LN}(\mathbf{x})_k = \gamma_k\,\frac{x_k - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta_k .
\]

Here \(d\) is the number of features (512), \(\epsilon\) a tiny constant against division by 0, and \(\gamma, \beta\) are a learned scale and shift, one per feature.

!!! example "Layer norm by hand"
    A token with features (1, 3, 5, 7): \(\mu = 4\), \(\sigma = \sqrt{(9+1+1+9)/4} = \sqrt5 = 2.236\). Normalised: (−1.34, −0.45, 0.45, 1.34). With \(\gamma = 1, \beta = 0\) that is the output.

??? note "More on normalisation: covariate shift, post-LN vs pre-LN"
    **Covariate shift.** Many texts say batch norm works by reducing *internal covariate shift* (a layer's input distribution drifting as earlier layers update). That was its original motivation (Ioffe & Szegedy, 2015), but Santurkar et al. (2018) showed it helps mainly by smoothing the loss landscape.

    **Post-LN vs pre-LN.** The paper applies layer norm **after** the residual addition, \(\operatorname{LN}(\mathbf{x} + F(\mathbf{x}))\) ("post-LN"), as this post does. Most later models (GPT-2 onward) use **pre-LN**, \(\mathbf{x} + F(\operatorname{LN}(\mathbf{x}))\), which keeps an un-normalised path from input to output and trains deep stacks more stably, often without warm-up (Xiong et al., 2020).

### 4. The position-wise feed-forward network

!!! question "Why needed?"
    Self-attention outputs weighted averages of value vectors; for fixed weights it is **linear** in its inputs (derivation in the [self-attention post](self-attention.md)). The model also needs non-linear processing of what each token has gathered.

<span class="def">The **position-wise feed-forward network (FFN)** is a two-layer MLP applied to every token's vector **separately**, with the **same** weights at every position</span>:

\[
\operatorname{FFN}(\mathbf{z}) = \max(0,\ \mathbf{z}W_1 + \mathbf{b}_1)\,W_2 + \mathbf{b}_2 ,
\]

with \(W_1\) of size 512 × 2048 and \(W_2\) of size 2048 × 512 in the base model.

"Position-wise" means only that it runs **at each position on its own**. Attention is where tokens exchange information; the FFN is where each token processes it.

!!! note "Common confusion: the FFN is not positional encoding"
    The names are similar, but the two have nothing in common:

    | | Positional encoding | Position-wise FFN |
    |---|---|---|
    | What it is | a fixed vector per position | a small neural network |
    | Where | added once, below the first block | inside every block, after attention |
    | Learned? | no (sine/cosine) | yes: \(W_1, \mathbf{b}_1, W_2, \mathbf{b}_2\) |
    | Job | tell the model **where** each token is | transform **what** each token has gathered, non-linearly |
    | Depends on position? | yes, that is its whole point | no: the same weights at every position |

<figure markdown="span">
  ![Positional encoding versus the position-wise FFN](img/ffn-vs-pe.svg){ width="700" }
  <figcaption>A: positional encoding is added to the embeddings once, at the bottom of the stack. B: the FFN sits inside every block. The same network (dashed box, one set of weights) is applied to each token's vector separately. Right: inside one FFN, the vector is projected up to 2048 units, passed through ReLU (grey units are switched off), and projected back to 512.</figcaption>
</figure>

!!! example "The FFN by hand (d = 2, d_ff = 4)"
    \(W_1 = \begin{bmatrix}1 & -1 & 0.5 & 2\\ 0.5 & 1 & -1 & -1\end{bmatrix}\), \(W_2 = \begin{bmatrix}0.5 & -1\\ 1 & 0.5\\ 2 & 1\\ -1 & 1\end{bmatrix}\), biases 0.

    | Token | \(\mathbf{z}\) | \(\mathbf{z}W_1\) (up to 4) | ReLU | \(\cdot W_2\) (back to 2) |
    |---|---|---|---|---|
    | 1 | (1, 2) | (2, 1, −1.5, 0) | (2, 1, 0, 0) | (2·0.5 + 1·1, 2·(−1) + 1·0.5) = **(2, −1.5)** |
    | 2 | (−1, 1) | (−0.5, 2, −1.5, −3) | (0, 2, 0, 0) | (2·1, 2·0.5) = **(2, 1)** |

    Both tokens use the same \(W_1, W_2\), and neither sees the other. ReLU switches off different hidden units for each token, which is what makes the map non-linear.

Shapes for 3 tokens: 3 × 512 → 3 × 2048 → 3 × 512. Parameters: \(512\cdot2048 + 2048 + 2048\cdot512 + 512 = 2{,}099{,}712\) per layer, twice the attention sub-layer's 1,050,624, so about **two thirds** of an encoder layer. Geva et al. (2021) found FFN layers act like **key–value memories**: rows of \(W_1\) detect textual patterns, and rows of \(W_2\) push the output towards related next words.

<figure markdown="span" class="slide-fig">
  ![Position-wise feed-forward network between self-attention layers](img/slides/c61-ffn.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> The position-wise FFN adds a nonlinearity after each self-attention layer. <span class="slide-src">LCS2 Lecture 6.1, slide 53 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

### 5. The full encoder block

Putting sections 1–4 together for *"How are you"*:

<figure markdown="span">
  ![Shapes through one encoder block](img/encoder-shapes.svg){ width="720" }
  <figcaption><i>How are you</i> through one encoder block: 3 tokens, each a 512-d vector. Only the FFN changes the width, and only inside the sub-layer: 512 → 2048 → 512.</figcaption>
</figure>

\[
\begin{aligned}
Z &= \operatorname{LN}\big(X + \operatorname{MultiHead}(X, X, X)\big)\\
\text{output} &= \operatorname{LN}\big(Z + \operatorname{FFN}(Z)\big)
\end{aligned}
\]

The shape stays 3 × 512, so blocks stack. Block 6's output is the **memory** the decoder reads.

!!! example "Counting the encoder (base model)"
    Per layer: attention 1,050,624 + FFN 2,099,712 + two layer norms 2,048 = 3,152,384. Six layers: **18.9M**. A decoder layer adds a second attention and a third layer norm: 4,204,032 per layer, **25.2M** for six. Encoder plus decoder: 44.1M; with one shared 37,000-token embedding table (18.9M, also used as the output layer), **63.1M**, close to the paper's 65M (`nn.Transformer` confirms the 44.1M in the [Code](#code)).

## Part 2 — The decoder { .part }

Decoder blocks reuse everything from Part 1 and add a **mask** on self-attention and a **cross-attention** sub-layer that reads the encoder's memory. A **linear + softmax** layer on top turns vectors into word probabilities.

### 6. Decoder input: shifted right

In training the decoder is fed the **true** target ([teacher forcing](../sequence/seq2seq.md)), **shifted right** by a start token, so position \(t\) sees the words before \(t\) and predicts word \(t\).

| Position | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| decoder input | `<s>` | hum | dost | hain |
| must predict | hum | dost | hain | `<end>` |

Embedding × \(\sqrt{d_{\text{model}}}\) plus positional encoding gives a 4 × 512 input, exactly as in the encoder.

### 7. Masked self-attention

!!! question "Why needed?"
    **The decoder is autoregressive at inference and parallel at training.** In training all target words are known, so all positions run at once, but unmasked self-attention would let position 1 (`<s>`) see *hum*, the word it must predict. The model would copy from the future: great training loss, useless at inference. The mask hides the future and keeps training parallel.

<span class="def">**Masked (causal) self-attention** is self-attention in which position \(i\) may attend only to positions \(j \le i\)</span>. Write the allowed pairs as a matrix, rows = query position \(i\), columns = key position \(j\): it is **lower triangular** (ones on and below the diagonal). For 4 tokens:

\[
\text{allowed} = \begin{bmatrix}1&0&0&0\\1&1&0&0\\1&1&1&0\\1&1&1&1\end{bmatrix}
\quad
M = \begin{bmatrix}0&-\infty&-\infty&-\infty\\0&0&-\infty&-\infty\\0&0&0&-\infty\\0&0&0&0\end{bmatrix}.
\]

The mask \(M\) is **added** to the scores before the softmax:

\[
\operatorname{MaskedAttention}(Q,K,V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V .
\]

Since \(e^{-\infty} = 0\), every weight above the diagonal becomes 0, each row still sums to 1, and the **attention-weight matrix is itself lower triangular**.

??? example "Masking by hand on `<s>` *hum dost hain*"
    Scores \(S = QK^\top/\sqrt{d_k}\), then \(S + M\), then the row-wise softmax \(A\):

    \[
    S = \begin{bmatrix}2.4&-3.1&0.5&-0.7\\-0.5&-0.3&-2.4&-0.3\\-1.0&4.0&0.3&-0.4\\-0.3&-0.8&-1.3&-0.5\end{bmatrix}
    \]

    \[
    S{+}M = \begin{bmatrix}2.4&-\infty&-\infty&-\infty\\-0.5&-0.3&-\infty&-\infty\\-1.0&4.0&0.3&-\infty\\-0.3&-0.8&-1.3&-0.5\end{bmatrix}
    \]

    \[
    A = \begin{bmatrix}1&0&0&0\\0.45&0.55&0&0\\0.01&0.97&0.02&0\\0.36&0.22&0.13&0.29\end{bmatrix}
    \]

    Row 2 (*hum*): \(e^{-0.5}/(e^{-0.5}+e^{-0.3}) = 0.607/(0.607+0.741) = 0.45\), and 0.55. Row 1 sees only itself (weight 1); row 4 sees all four.

<figure markdown="span">
  ![The causal mask](img/causal-mask.svg){ width="760" }
  <figcaption>Masking on "&lt;s&gt; hum dost hain": scores, the mask M, and the weights (the box above works the numbers by hand). Everything above the diagonal (red) is 0 after the softmax, leaving a lower-triangular weight matrix.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Masked attention: setting future scores to minus infinity](img/slides/c61-masked.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Masked attention: scores for future positions are set to −∞ before the softmax. <span class="slide-src">LCS2 Lecture 6.1, slide 58 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

Check: changing the **last** target token by +10 changed the first three decoder outputs by exactly **0.0** (NumPy tab).

!!! note "Two common mistakes"
    \(QK^\top\) is sometimes called "element-wise" and the mask "multiplied" by \(-\infty\). \(QK^\top\) is a **matrix** product, and the mask is **added** (or scores overwritten with \(-\infty\), as `masked_fill` does); multiplying would turn negative scores into \(+\infty\).

!!! failure "Drawback"
    The decoder now models the target sentence well, but it never looks at the source sentence.

!!! success "What came next"
    Cross-attention, the second sub-layer of each decoder block.

### 8. Cross-attention

!!! question "Why needed?"
    The decoder has to read the source sentence to translate it.

<span class="def">**Cross-attention** is multi-head attention whose **queries come from the decoder** and whose **keys and values come from the encoder's output**</span>:

\[
\operatorname{CrossAttention} = \operatorname{softmax}\!\left(\frac{(Y W_Q)(H_{\text{enc}} W_K)^\top}{\sqrt{d_k}}\right) H_{\text{enc}} W_V ,
\]

where \(Y\) is the decoder's vectors after masked self-attention and \(H_{\text{enc}}\) the encoder's memory.

| | Self-attention | Cross-attention |
|---|---|---|
| Inputs | one sequence | two sequences |
| Q from | that sequence | the **target** (decoder) |
| K, V from | that sequence | the **source** (encoder output) |
| Score matrix | \(n\times n\) | \(T_{\text{target}}\times n_{\text{source}}\) |
| Output | one vector per input token | one vector per **target** token |

It is [Bahdanau/Luong attention](../sequence/attention.md) with learned projections (the paper's **encoder–decoder attention**). No causal mask is needed: all source tokens are available. **Every** decoder layer reads the **final** encoder output.

<figure markdown="span">
  ![Cross-attention and masked self-attention in the trained model](img/trained-attention.svg){ width="760" }
  <figcaption>The trained 2+2-layer date model on "12.3.1998" (last decoder layer, heads averaged). Each row is a decoder step. Left: cross-attention reads the year digits, then "3" for the month, then "1", "2" for the day, matching the reordering. Right: the decoder's masked self-attention never looks above the diagonal.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Cross-attention in the Transformer decoder](img/slides/c62-cross.webp){ width="560" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Cross-attention connects the decoder to the encoder's final hidden states. <span class="slide-src">LCS2 Lecture 6.2, slide 61 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

### 9. The decoder block

\[
\begin{aligned}
Y_1 &= \operatorname{LN}\big(Y + \operatorname{MaskedMHA}(Y)\big)\\
Y_2 &= \operatorname{LN}\big(Y_1 + \operatorname{MHA}(Y_1, H_{\text{enc}}, H_{\text{enc}})\big)\\
\text{output} &= \operatorname{LN}\big(Y_2 + \operatorname{FFN}(Y_2)\big)
\end{aligned}
\]

Every sub-layer keeps the shape \(T \times 512\), and the block repeats 6 times.

### 10. The output layer: linear and softmax

!!! question "Why needed?"
    The decoder ends with one 512-d vector per position, but we need a probability for every word in the target vocabulary.

<span class="def">The **output layer** is a linear map from \(d_{\text{model}}\) to the vocabulary size \(V\), followed by a softmax, applied at every position</span>:

\[
\mathbf{z}_t = \mathbf{h}_t W_{\text{out}} + \mathbf{b},
\]

\[
P(y_t = w \mid y_{<t}, x) = \operatorname{softmax}(\mathbf{z}_t)_w = \frac{e^{z_{t,w}}}{\sum_{w'=1}^{V} e^{z_{t,w'}}} ,
\]

where \(\mathbf{h}_t\) is the last decoder block's vector at position \(t\), \(W_{\text{out}}\) is \(512 \times V\), and \(\mathbf{z}_t\) are the **logits**. Each column of \(W_{\text{out}}\) is a vector for one word, so a logit measures how well \(\mathbf{h}_t\) matches that word.

<figure markdown="span">
  ![Final linear layer and softmax](img/output-layer.svg){ width="700" }
  <figcaption>A: the 4 × 512 decoder output becomes 4 × V logits and then 4 rows of probabilities; each row predicts the next word. B: row 1 for a toy 6-word vocabulary. The softmax turns the logits into probabilities that sum to 1, and "hum" gets 0.652.</figcaption>
</figure>

!!! example "Linear + softmax by hand (d = 4, V = 6)"
    \(\mathbf{h}_1 = (1.0,\ 1.5,\ -0.5,\ 0.5)\) at position 1 (input `<s>`), and the column of \(W_{\text{out}}\) for *hum* is (1.0, 0.8, −0.4, 0.5), so \(z_{\text{hum}} = 1.0 + 1.2 + 0.2 + 0.25 = 2.65\).

    | word | `<end>` | hum | dost | hain | aap | kaise | total |
    |---|---|---|---|---|---|---|---|
    | logit \(z\) | −0.45 | 2.65 | 0.00 | 0.35 | 1.40 | −0.85 | |
    | \(e^{z}\) | 0.638 | 14.154 | 1.000 | 1.419 | 4.055 | 0.427 | 21.693 |
    | \(p = e^z / 21.693\) | 0.029 | **0.652** | 0.046 | 0.065 | 0.187 | 0.020 | 1.000 |

    The correct next word is *hum*, so this position's loss is \(-\ln 0.652 = 0.427\).

| | Training | Inference |
|---|---|---|
| Rows used | all \(T\) positions at once | only the **last** position |
| What we do with \(p\) | cross-entropy with the true next word, summed over positions | pick the next word (greedy argmax, or beam search) |

In the base model \(V = 37{,}000\), so \(W_{\text{out}}\) has 18.9M weights. The paper **ties** it to the embedding table (the same matrix, transposed), and scales the embeddings by \(\sqrt{d_{\text{model}}}\) on the way in.

### 11. Training the whole model

One example, *"We are friends"* → *"hum dost hain"*, in one parallel pass:

| Step | Operation | Shape |
|---|---|---|
| 1 | encoder: embed + PE, 6 encoder blocks | memory 3 × 512 |
| 2 | decoder input shifted right: `<s>` *hum dost hain* | 4 tokens |
| 3 | embed + PE, 6 decoder blocks (masked self-attn, cross-attn, FFN) | 4 × 512 |
| 4 | linear + softmax | 4 × \(V\) probabilities |
| 5 | loss: cross-entropy against *hum dost hain* `<end>` at all 4 positions | one number |

The gradient flows end to end, through cross-attention into the encoder and down to the embeddings.

??? note "How the paper trained it"
    | Setting | Value |
    |---|---|
    | Data | WMT'14 English–German (4.5M sentence pairs, 37k shared BPE tokens); English–French (36M pairs, 32k word-pieces) |
    | Batches | about 25,000 source and 25,000 target tokens each |
    | Optimiser | Adam, \(\beta_1 = 0.9\), \(\beta_2 = 0.98\), \(\epsilon = 10^{-9}\) |
    | Learning rate | \(d_{\text{model}}^{-0.5}\cdot\min(\text{step}^{-0.5},\ \text{step}\cdot\text{warmup}^{-1.5})\), warm-up 4,000 steps |
    | Regularisation | dropout 0.1 on every sub-layer output and on embeddings + PE; label smoothing 0.1 |
    | Hardware | 8 NVIDIA P100 GPUs: base 100k steps (12 hours), big 300k steps (3.5 days) |
    | Decoding | beam search, beam 4, length penalty \(\alpha = 0.6\) |
    | Result | En→De: **27.3** BLEU (base), **28.4** (big), beating all previous models including ensembles; En→Fr: **41.8** (big), at a fraction of the training cost |

    The learning rate rises linearly for 4,000 steps, then decays as \(1/\sqrt{\text{step}}\). Warm-up matters for post-LN Transformers, whose early updates are otherwise unstable (Xiong et al., 2020).

### 12. Inference, step by step

At test time the target is unknown, so the decoder runs once per output token:

1. Run the **encoder once** and keep its memory (3 vectors).
2. **Step 1:** decoder input `<s>` → 6 decoder blocks → linear + softmax on the last (only) position → *hum*.
3. **Step 2:** input `<s>` *hum*. Everything runs again for 2 positions (cross-attention is now 2 × 3); only the **last** position goes to the output layer → *dost*.
4. **Step 3:** `<s>` *hum dost* → *hain*. **Step 4:** → `<end>`: stop.

The mask is still applied, so each position computes what it did in training.

??? example "Our trained date model decoding *12.3.1998* greedily (11 decoder passes)"
    | Step | Decoder input | Output | P(output) | Runner-up |
    |---|---|---|---|---|
    | 1 | `<s>` | 1 | 0.999997 | 9 (9×10⁻⁷) |
    | 2 | `<s>`1 | 9 | 0.999999 | 1 |
    | 3 | `<s>`19 | 9 | 0.999998 | 8 |
    | 4 | `<s>`199 | 8 | 0.999998 | 7 |
    | 5 | `<s>`1998 | – | 1.000000 | 8 |
    | 6–7 | `<s>`1998-, `<s>`1998-0 | 0, 3 | 0.999999, 1.000000 | |
    | 8 | `<s>`1998-03 | – | 1.000000 | |
    | 9–10 | `<s>`1998-03-, `<s>`1998-03-1 | 1, 2 | 0.999995, 0.999997 | |
    | 11 | `<s>`1998-03-12 | `<end>` | 1.000000 | |

??? note "An optimisation: the KV cache"
    Because of the mask, the keys and values of earlier positions never change. Real implementations **cache** each layer's keys and values and, at step \(t\), compute only the new token's query, key and value. This removes the repeated work over earlier positions, and is why LLM inference memory grows with the context length. Recomputing everything, as above, gives the same outputs.

## Limitations, and what came next

<figure markdown="span" class="slide-fig">
  ![Transformer architecture with the role of each component](img/slides/c62-summary.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> What each part of the Transformer adds. <span class="slide-src">LCS2 Lecture 6.2, slide 63 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

!!! failure "Where the original Transformer falls short"
    - **Quadratic cost:** attention over \(n\) tokens costs \(O(n^2)\) time and memory, so the context length is limited.
    - **Fixed maximum length** with learned absolute positions, and weak length extrapolation with sinusoids (fixed later by relative encodings and RoPE; see the [previous post](multihead-positional.md)).
    - **Data and compute hungry**, and hard to interpret.
    - **Still one model per task:** the 2017 Transformer is trained from scratch for each translation direction.

!!! success "What came next: pre-training"
    The parallel Transformer made it practical to pre-train on huge unlabelled corpora and fine-tune on small labelled ones:

    - **ELMo** (Peters et al., 2018), a non-Transformer bridge: a bidirectional LSTM language model whose hidden states serve as **contextual** word embeddings.
    - **Encoder-only** models ([BERT](../pretrained-lms/bert.md), RoBERTa): just the encoder, pre-trained by **masked language modelling** (hide 15% of tokens and predict them).
    - **Decoder-only** models ([the GPT family](../pretrained-lms/gpt.md)): just the masked decoder, no cross-attention, trained to predict the next token.
    - **Encoder–decoder** models (T5, BART): the full architecture of this post, pre-trained with denoising objectives.

## Code

All tabs were run for this post (NumPy 2.5, PyTorch 2.15, TensorFlow 2.22, CPU). The from-scratch PyTorch Transformer is the exact model used for every experiment above.

=== "From scratch (NumPy)"

    ```python
    import numpy as np
    rng = np.random.default_rng(0)

    def softmax(S):
        E = np.exp(S - S.max(-1, keepdims=True)); return E / E.sum(-1, keepdims=True)

    def layer_norm(x, gamma, beta, eps=1e-5):          # normalise each token over its features
        mu, var = x.mean(-1, keepdims=True), x.var(-1, keepdims=True)
        return gamma * (x - mu) / np.sqrt(var + eps) + beta

    def attention(Q, K, V, mask=None):
        S = Q @ K.T / np.sqrt(Q.shape[-1])
        if mask is not None: S = S + mask             # 0 where allowed, -inf where forbidden
        return softmax(S) @ V

    def mha(xq, xkv, W, h, mask=None):                # W = (Wq, Wk, Wv, Wo)
        Q, K, V = xq @ W[0], xkv @ W[1], xkv @ W[2]; dk = Q.shape[1] // h
        heads = [attention(Q[:, j*dk:(j+1)*dk], K[:, j*dk:(j+1)*dk], V[:, j*dk:(j+1)*dk], mask) for j in range(h)]
        return np.concatenate(heads, 1) @ W[3]

    def ffn(x, W1, b1, W2, b2):
        return np.maximum(0, x @ W1 + b1) @ W2 + b2   # 512 -> 2048 (ReLU) -> 512 in the paper

    d, h, dff = 16, 4, 64
    P = lambda *s: rng.normal(0, s[0] ** -0.5, s)
    enc_W, dec_self_W, dec_cross_W = ([P(d, d) for _ in range(4)] for _ in range(3))
    F1 = (P(d, dff), np.zeros(dff), P(dff, d), np.zeros(d)); F2 = (P(d, dff), np.zeros(dff), P(dff, d), np.zeros(d))
    g, b = np.ones(d), np.zeros(d)

    src = rng.normal(size=(3, d))                     # "we are friends" (embedding + PE already added)
    tgt = rng.normal(size=(4, d))                     # "<s> hum dost hain"

    # ---- encoder layer (post-LN, as in the paper) ----
    x = layer_norm(src + mha(src, src, enc_W, h), g, b)
    memory = layer_norm(x + ffn(x, *F1), g, b)

    # ---- decoder layer ----
    T = tgt.shape[0]
    causal = np.triu(np.full((T, T), -np.inf), k=1)   # -inf above the diagonal
    y = layer_norm(tgt + mha(tgt, tgt, dec_self_W, h, causal), g, b)   # masked self-attention
    y = layer_norm(y + mha(y, memory, dec_cross_W, h), g, b)           # cross-attention
    y = layer_norm(y + ffn(y, *F2), g, b)
    print(memory.shape, y.shape)                      # (3, 16) (4, 16)

    # masking check: changing a FUTURE target token must not change earlier outputs
    tgt2 = tgt.copy(); tgt2[3] += 10
    y2 = layer_norm(tgt2 + mha(tgt2, tgt2, dec_self_W, h, causal), g, b)
    y2 = layer_norm(y2 + mha(y2, memory, dec_cross_W, h), g, b); y2 = layer_norm(y2 + ffn(y2, *F2), g, b)
    print(np.abs(y2[:3] - y[:3]).max(), np.abs(y2[3] - y[3]).max() > 0)   # 0.0 True
    ```

=== "PyTorch (from scratch, used for the experiments)"

    ```python
    import math, torch, torch.nn as nn

    class MHA(nn.Module):
        def __init__(s, d, h):
            super().__init__(); s.h, s.dk = h, d // h
            s.Wq, s.Wk, s.Wv, s.Wo = (nn.Linear(d, d) for _ in range(4))
        def forward(s, xq, xkv, mask=None):          # mask: True = may attend
            B, Tq, d = xq.shape; Tk = xkv.size(1)
            q = s.Wq(xq).view(B, Tq, s.h, s.dk).transpose(1, 2)    # (B, h, Tq, dk)
            k = s.Wk(xkv).view(B, Tk, s.h, s.dk).transpose(1, 2)
            v = s.Wv(xkv).view(B, Tk, s.h, s.dk).transpose(1, 2)
            sc = q @ k.transpose(-2, -1) / math.sqrt(s.dk)
            if mask is not None: sc = sc.masked_fill(~mask, float("-inf"))
            return s.Wo((sc.softmax(-1) @ v).transpose(1, 2).reshape(B, Tq, d))

    def sinusoid(n, d):
        pos = torch.arange(n).unsqueeze(1); w = torch.exp(-math.log(10000.0) * torch.arange(0, d, 2) / d)
        P = torch.zeros(n, d); P[:, 0::2] = torch.sin(pos * w); P[:, 1::2] = torch.cos(pos * w); return P

    class EncLayer(nn.Module):
        def __init__(s, d, h, ff, res=True, drop=0.1):
            super().__init__(); s.att = MHA(d, h)
            s.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Linear(ff, d))
            s.n1, s.n2, s.dp, s.res = nn.LayerNorm(d), nn.LayerNorm(d), nn.Dropout(drop), res
        def forward(s, x, m):
            x = s.n1((x if s.res else 0) + s.dp(s.att(x, x, m)))   # res=False: the ablation
            return s.n2((x if s.res else 0) + s.dp(s.ff(x)))

    class DecLayer(nn.Module):
        def __init__(s, d, h, ff, res=True, drop=0.1):
            super().__init__(); s.self_att, s.cross = MHA(d, h), MHA(d, h)
            s.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Linear(ff, d))
            s.n1, s.n2, s.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
            s.dp, s.res = nn.Dropout(drop), res
        def forward(s, y, mem, causal, src_m):
            r = lambda t: t if s.res else 0
            y = s.n1(r(y) + s.dp(s.self_att(y, y, causal)))      # masked self-attention
            y = s.n2(r(y) + s.dp(s.cross(y, mem, src_m)))        # Q from decoder, K,V from encoder
            return s.n3(r(y) + s.dp(s.ff(y)))

    class Transformer(nn.Module):
        def __init__(s, Vs, Vt, d=64, h=4, ff=256, N=2, pe=True, res=True, maxlen=128, drop=0.1):
            super().__init__(); s.d, s.pe = d, pe
            s.se, s.te = nn.Embedding(Vs, d), nn.Embedding(Vt, d)
            for e in (s.se, s.te): nn.init.normal_(e.weight, 0, d ** -0.5)   # match the sqrt(d) scaling
            s.register_buffer("P", sinusoid(maxlen, d))
            s.enc = nn.ModuleList(EncLayer(d, h, ff, res, drop) for _ in range(N))
            s.dec = nn.ModuleList(DecLayer(d, h, ff, res, drop) for _ in range(N))
            s.out, s.dp = nn.Linear(d, Vt), nn.Dropout(drop)
        def embed(s, emb, x):
            e = emb(x) * math.sqrt(s.d)
            return s.dp(e + s.P[: x.size(1)] if s.pe else e)
        def encode(s, x):
            m = (x != 0)[:, None, None, :]; h = s.embed(s.se, x)      # 0 = padding
            for L in s.enc: h = L(h, m)
            return h, m
        def decode(s, y, mem, src_m):
            T = y.size(1); causal = torch.tril(torch.ones(T, T, dtype=torch.bool))[None, None]
            h = s.embed(s.te, y)
            for L in s.dec: h = L(h, mem, causal, src_m)
            return s.out(h)
        def forward(s, x, y_in):                                     # training: teacher forcing
            mem, m = s.encode(x); return s.decode(y_in, mem, m)
        @torch.no_grad()
        def greedy(s, x, maxlen, sos=1):                             # inference: one token per step
            mem, m = s.encode(x); y = torch.full((x.size(0), 1), sos, dtype=torch.long)
            for _ in range(maxlen):
                nxt = s.decode(y, mem, m)[:, -1].argmax(-1, keepdim=True); y = torch.cat([y, nxt], 1)
            return y[:, 1:]
    ```

=== "PyTorch (library)"

    ```python
    import torch, torch.nn as nn
    # The base model of the paper with PyTorch's built-in nn.Transformer
    model = nn.Transformer(d_model=512, nhead=8, num_encoder_layers=6, num_decoder_layers=6,
                           dim_feedforward=2048, dropout=0.1, batch_first=True)
    emb = nn.Embedding(37000, 512)             # one shared 37k BPE vocabulary (en-de), tied to the output layer
    n_core = sum(p.numel() for p in model.parameters())
    print(f"encoder + decoder: {n_core/1e6:.1f}M, + shared embedding: {(n_core + emb.weight.numel())/1e6:.1f}M")
    # encoder + decoder: 44.1M, + shared embedding: 63.1M

    src, tgt = torch.randint(0, 37000, (2, 7)), torch.randint(0, 37000, (2, 5))
    mask = nn.Transformer.generate_square_subsequent_mask(5)   # 0 on/below the diagonal, -inf above
    out = model(emb(src), emb(tgt), tgt_mask=mask)
    logits = out @ emb.weight.T                                # weight tying
    print(logits.shape)                                        # torch.Size([2, 5, 37000])
    ```

=== "TensorFlow / Keras"

    ```python
    import tensorflow as tf
    L = tf.keras.layers

    class EncoderLayer(L.Layer):
        def __init__(self, d, h, dff, drop=0.1):
            super().__init__()
            self.att = L.MultiHeadAttention(h, d // h)
            self.ffn = tf.keras.Sequential([L.Dense(dff, activation="relu"), L.Dense(d)])
            self.n1, self.n2, self.dp = L.LayerNormalization(), L.LayerNormalization(), L.Dropout(drop)
        def call(self, x, training=False):
            x = self.n1(x + self.dp(self.att(x, x), training=training))        # add & norm
            return self.n2(x + self.dp(self.ffn(x), training=training))

    class DecoderLayer(L.Layer):
        def __init__(self, d, h, dff, drop=0.1):
            super().__init__()
            self.self_att, self.cross = L.MultiHeadAttention(h, d // h), L.MultiHeadAttention(h, d // h)
            self.ffn = tf.keras.Sequential([L.Dense(dff, activation="relu"), L.Dense(d)])
            self.n = [L.LayerNormalization() for _ in range(3)]; self.dp = L.Dropout(drop)
        def call(self, y, memory, training=False):
            y = self.n[0](y + self.dp(self.self_att(y, y, use_causal_mask=True), training=training))  # masked
            y = self.n[1](y + self.dp(self.cross(y, memory), training=training))  # Q from y, K/V from encoder
            return self.n[2](y + self.dp(self.ffn(y), training=training))

    enc, dec = EncoderLayer(512, 8, 2048), DecoderLayer(512, 8, 2048)
    src, tgt = tf.random.normal((2, 7, 512)), tf.random.normal((2, 5, 512))
    memory = enc(src); out = dec(tgt, memory)
    print(memory.shape, out.shape)          # (2, 7, 512) (2, 5, 512)

    # causal check: changing the last target token leaves the first 4 outputs unchanged
    tgt2 = tf.concat([tgt[:, :4], tgt[:, 4:] + 10.0], axis=1)
    print(float(tf.reduce_max(tf.abs(dec(tgt2, memory)[:, :4] - out[:, :4]))))   # 0.0
    ```

## Exam-style questions

??? question "Q1. Draw (or list) one encoder block and one decoder block of the Transformer, with every sub-layer in order."
    Encoder block: multi-head self-attention → add & norm → position-wise FFN → add & norm. Decoder block: masked multi-head self-attention → add & norm → cross-attention (Q from the decoder, K and V from the final encoder output) → add & norm → FFN → add & norm. Both are repeated \(N = 6\) times with separate parameters; the decoder ends with a linear layer and softmax over the target vocabulary.

??? question "Q2. Why does the Transformer use layer normalisation rather than batch normalisation?"
    Batch norm computes statistics per feature across the batch. With variable-length sentences padded with zeros, those statistics are dominated by padding (79% of our batch was padding; batch norm left real tokens with mean 1.68 instead of 0). Batch norm also needs large batches, behaves differently at training and inference, and makes one sentence's output depend on others in the batch. Layer norm normalises each token over its own features, so padding affects only itself, batch size does not matter, and training and inference compute the same thing.

??? question "Q3. At one decoder position the logits over a 3-word vocabulary are (2.0, 1.0, 0.1) and the correct next word is the second one. Compute the probabilities and the loss at this position."
    \(e^{2.0} = 7.389\), \(e^{1.0} = 2.718\), \(e^{0.1} = 1.105\); total 11.212. Probabilities: 7.389/11.212 = 0.659, 2.718/11.212 = 0.242, 1.105/11.212 = 0.099. Loss \(= -\ln 0.242 = 1.417\). (Had the first word been correct, the loss would be \(-\ln 0.659 = 0.417\).) At inference only the last position's logits are used; at training this loss is computed at every position and summed.

??? question "Q4. Give two reasons for residual connections, and describe what happens without them in a 6-layer Transformer."
    (1) An identity path for the gradient (\(I + \partial F/\partial x\)), so deep stacks train; (2) the input features survive even if a sub-layer is unhelpful. Without them, our 6+6-layer model reached 0% exact match (loss stuck at 1.5) while the same model with them reached 100%. At initialisation the token vectors became identical after two layers (cosine similarity 1.000, rank collapse) and the gradients reaching layers 3–6 were about \(10^{-8}\).

??? question "Q5. What is the position-wise feed-forward network, and how is it different from positional encoding? Give its shapes and parameter count in the base model."
    The FFN is a two-layer MLP, \(\max(0, zW_1 + b_1)W_2 + b_2\), applied inside every encoder and decoder block to each token's vector separately with the same weights; it adds the non-linear, per-token processing that attention (a weighted average) lacks. Positional encoding is unrelated: a fixed sine/cosine vector per position, added once to the embeddings below the first block, with no learned weights, to tell the model where each token is. FFN shapes: \(W_1\) 512 × 2048, ReLU, \(W_2\) 2048 × 512. Parameters: \(512\cdot2048 + 2048 + 2048\cdot512 + 512 = 2{,}099{,}712\) per layer, about two thirds of an encoder layer.

??? question "Q6. Explain: 'the decoder is autoregressive at inference and non-autoregressive at training.' What problem does this create and how is it solved?"
    At inference each token depends on previously generated tokens, so generation is sequential. At training, teacher forcing supplies all true target tokens at once, so all positions can be computed in parallel. Problem: unmasked self-attention would let position \(i\) see future tokens (data leakage), giving great training loss and useless inference. Solution: add a causal mask (\(-\infty\) above the diagonal) to the scores before the softmax, so every future weight is exactly 0.

??? question "Q7. Write the causal mask for a 4-token target and the resulting weights for scores row 2 = (−0.5, −0.3, −2.4, −0.3)."
    \(M\) = rows (0, −∞, −∞, −∞), (0, 0, −∞, −∞), (0, 0, 0, −∞), (0, 0, 0, 0). Row 2 after masking: (−0.5, −0.3, −∞, −∞); softmax: \(e^{-0.5}/(e^{-0.5}+e^{-0.3}) = 0.45\) and 0.55, then 0, 0. (These are the numbers in our mask figure.)

??? question "Q8. In cross-attention, where do Q, K and V come from? What is the shape of the score matrix for a 7-token source and a 5-token target? Why is no mask needed?"
    Q from the decoder (output of its masked self-attention sub-layer); K and V from the final encoder output. Scores: 5 × 7 (target × source). No causal mask is needed because decoder positions attend only to source tokens, which are all known; a padding mask on the source is still used.

??? question "Q9. Describe inference for 'We are friends' → 'hum dost hain'. What is recomputed at each step, and what optimisation avoids the recomputation?"
    The encoder runs once. Step 1: decoder input `<start>` → full decoder stack → linear + softmax → *hum*. Step 2: input `<start> hum`, recompute both positions, take only the last position's output → *dost*. Step 3 → *hain*; step 4 → `<end>`. Each step recomputes all earlier positions. A KV cache stores each layer's keys and values for earlier positions (they never change because of the mask), so each new step computes only the new token.

??? question "Q10. Estimate the parameters of the base Transformer (d = 512, h = 8, d_ff = 2048, N = 6, shared 37k vocabulary)."
    Encoder layer: attention \(4(512^2 + 512) = 1{,}050{,}624\) + FFN 2,099,712 + 2 layer norms 2,048 = 3,152,384; × 6 = 18.9M. Decoder layer: 2 attentions + FFN + 3 layer norms = 4,204,032; × 6 = 25.2M. Shared embedding (also the output layer): \(37{,}000\times512 = 18.9\)M. Total about 63M (paper: 65M).

## Further learning

<a class="video-card" href="https://www.youtube.com/watch?v=qti0QPdaelg">
  <img src="https://img.youtube.com/vi/qti0QPdaelg/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">Layer Normalization in Transformers | Layer Norm Vs Batch Norm</span>
    <span class="video-card__meta">CampusX · YouTube · Hindi</span>
    <span class="video-card__text">Why normalise, a batch-norm recap with a worked batch, and the padded-sentence example that shows why batch norm fails on sequences and layer norm does not.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=Vs87qcdm8l0">
  <img src="https://img.youtube.com/vi/Vs87qcdm8l0/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">Transformer Architecture | Part 1 Encoder Architecture | CampusX</span>
    <span class="video-card__meta">CampusX · YouTube · Hindi</span>
    <span class="video-card__text">The encoder walked through on "How are you" with every shape, then three interview questions: why residual connections, why the feed-forward layer, why six blocks.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=m6onaKFzF94">
  <img src="https://img.youtube.com/vi/m6onaKFzF94/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">Masked Self Attention | Masked Multi-head Attention in Transformer | Transformer Decoder</span>
    <span class="video-card__meta">CampusX · YouTube · Hindi</span>
    <span class="video-card__text">Autoregressive at inference, non-autoregressive at training: teacher forcing, the data-leakage problem, and the causal mask that solves it.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=smOnJtCevoU">
  <img src="https://img.youtube.com/vi/smOnJtCevoU/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">Cross Attention in Transformers | 100 Days Of Deep Learning | CampusX</span>
    <span class="video-card__meta">CampusX · YouTube · Hindi</span>
    <span class="video-card__text">How cross-attention differs from self-attention in its inputs, processing and output, its link to Bahdanau and Luong attention, and its uses beyond translation.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=DI2_hrAulYo">
  <img src="https://img.youtube.com/vi/DI2_hrAulYo/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">Transformer Decoder Architecture | Deep Learning | CampusX</span>
    <span class="video-card__meta">CampusX · YouTube · Hindi</span>
    <span class="video-card__text">The decoder during training on "We are friends" → "hum dost hain": shift right, masked attention, cross-attention, the FFN shapes and the output layer over the Hindi vocabulary.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=FtsMOzlwxws">
  <img src="https://img.youtube.com/vi/FtsMOzlwxws/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">Transformer Inference | How Inference is done in Transformer? | Deep Learning | CampusX</span>
    <span class="video-card__meta">CampusX · YouTube · Hindi</span>
    <span class="video-card__text">The last video of the series: inference one token at a time, what is recomputed at each step, and why only the last position is sent to the output layer.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=QxFI3T_tvNw">
  <img src="https://img.youtube.com/vi/QxFI3T_tvNw/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LLMs | Pre-training Strategies | Lec 7</span>
    <span class="video-card__meta">LCS2, IIT Delhi (Prof. Tanmoy Chakraborty) · YouTube</span>
    <span class="video-card__text">From pre-trained word vectors to pre-trained models: ELMo, the three Transformer families, and BERT's masked language modelling, next-sentence prediction and fine-tuning for question answering.</span>
  </span>
</a>

## References

1. Vaswani et al. (2017). *Attention Is All You Need.* NeurIPS. <https://arxiv.org/abs/1706.03762>
2. He, Zhang, Ren & Sun (2016). *Deep Residual Learning for Image Recognition.* CVPR. <https://arxiv.org/abs/1512.03385>
3. Ba, Kiros & Hinton (2016). *Layer Normalization.* <https://arxiv.org/abs/1607.06450>
4. Ioffe & Szegedy (2015). *Batch Normalization.* ICML. <https://arxiv.org/abs/1502.03167>
5. Santurkar, Tsipras, Ilyas & Madry (2018). *How Does Batch Normalization Help Optimization?* NeurIPS. <https://arxiv.org/abs/1805.11604>
6. Xiong et al. (2020). *On Layer Normalization in the Transformer Architecture.* ICML. <https://arxiv.org/abs/2002.04745>
7. Dong, Cordonnier & Loukas (2021). *Attention is Not All You Need: Pure Attention Loses Rank Doubly Exponentially with Depth.* ICML. <https://arxiv.org/abs/2103.03404>
8. Geva, Schuster, Berant & Levy (2021). *Transformer Feed-Forward Layers Are Key-Value Memories.* EMNLP. <https://arxiv.org/abs/2012.14913>
9. Peters et al. (2018). *Deep Contextualized Word Representations* (ELMo). NAACL. <https://arxiv.org/abs/1802.05365>
10. Devlin, Chang, Lee & Toutanova (2019). *BERT.* NAACL. <https://arxiv.org/abs/1810.04805>
11. Rush, A. (2018). *The Annotated Transformer.* <https://nlp.seas.harvard.edu/annotated-transformer/>
12. Alammar, J. (2018). *The Illustrated Transformer.* <https://jalammar.github.io/illustrated-transformer/>
