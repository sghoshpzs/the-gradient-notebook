---
title: "Transformer Architecture: Encoder & Decoder"
status: deep
---

We now have all the parts: [self-attention](self-attention.md) to build contextual vectors, [multi-head attention and positional encoding](multihead-positional.md) to see several relations and word order, and the [encoder–decoder](../sequence/seq2seq.md) with [attention](../sequence/attention.md) as the overall plan. The **Transformer** (Vaswani et al., 2017) puts them together with four more ingredients: **residual connections**, **layer normalisation**, a **position-wise feed-forward network**, and, in the decoder, **masked self-attention** and **cross-attention**.

This post follows the CampusX lectures: the ingredients first, then the encoder, the decoder in training, and the decoder at inference, each walked through on a small sentence with every shape. The LCS2 lectures add the "why" behind several design choices and what came after (BERT, GPT). Every claim we could test, we tested on a Transformer written from scratch and trained for this post.

!!! abstract "Syllabus"
    **LLMs, Unit 1:** Encoder–decoder; encoder stack; batch & layer normalisation; teacher forcing; masked attention. **Deep Learning:** Transformers.

    **Prerequisites:** [Self-Attention](self-attention.md), [Multi-Head Attention & Positional Encoding](multihead-positional.md), [Seq2Seq](../sequence/seq2seq.md) (teacher forcing, autoregressive decoding), [Attention](../sequence/attention.md) (cross-attention is Bahdanau/Luong attention), mean and standard deviation, backpropagation.

!!! info "The experiments on this page"
    - **Model:** our from-scratch Transformer (the PyTorch tab in [Code](#code)), post-LN as in the paper, \(d_{\text{model}} = 64\), 4 heads, \(d_{ff} = 256\), dropout 0.1, trained with Adam (\(\beta_2 = 0.98\)), 500 warm-up steps and cosine decay, on 4 CPU cores.
    - **Task:** date normalisation, *"thursday, march 12, 1998"* or *"12.3.1998"* (six formats) → *"1998-03-12"*, character level. 20,000 training dates from 1950–2029, 1,000 different test dates, greedy decoding.
    - **Runs:** a 2+2-layer model (8,000 steps, 238k parameters) for the attention plots and inference trace; two 6+6-layer models with and without residual connections (4,000 steps each, 705k parameters).
    - The batch-norm/layer-norm comparison uses a synthetic padded batch; its numbers are exact.

## Where we left off

| Have | Still missing |
|---|---|
| Self-attention: contextual vectors, all words in parallel | non-linearity (attention mixes linearly) |
| Multi-head attention, positional encoding | a way to stack many layers and still train |
| Attention between two sequences (Bahdanau, Luong) | a decoder that trains in parallel without seeing the future |

## How the ideas evolved

```mermaid
flowchart LR
    A["Self-attention<br/>+ multi-head + PE"] -- "linear mixing only" --> B["+ position-wise FFN"]
    B -- "deep stacks don't train" --> C["+ residual connections<br/>+ layer norm"]
    C -- "decoder would see future words" --> D["+ masked self-attention"]
    D -- "decoder can't see the source" --> E["+ cross-attention<br/>= Transformer, 2017"]
    E -- "one model per task, trained from scratch" --> F["Pre-training: BERT, GPT, T5"]
```

## 1. The big picture

CampusX starts from the simplest possible view and adds detail in three steps:

1. The Transformer is a box with an **encoder** box and a **decoder** box inside.
2. The encoder is a stack of **6 identical blocks**, and so is the decoder.
3. "Identical" means the same **architecture**; each block has its **own parameters** (like six phones of the same model with different apps installed).

<figure markdown="span">
  ![Transformer architecture](img/transformer-architecture.svg){ width="700" }
  <figcaption>The Transformer. Each encoder block: self-attention and a feed-forward network, each followed by "add & norm". Each decoder block: masked self-attention, cross-attention (queries from the decoder, keys and values from the encoder's final output) and a feed-forward network. Green: residual connections.</figcaption>
</figure>

| Hyper-parameter | Base model | Big model |
|---|---|---|
| layers \(N\) (encoder and decoder each) | 6 | 6 |
| \(d_{\text{model}}\) | 512 | 1024 |
| heads \(h\), head size \(d_k\) | 8, 64 | 16, 64 |
| feed-forward size \(d_{ff}\) | 2048 | 4096 |
| dropout | 0.1 | 0.3 |
| parameters | 65M | 213M |

!!! note "Correction to the LCS2 lecture"
    The lecture says the large Transformer has 12 layers. In the paper both the base and the big model have \(N = 6\) encoder and 6 decoder layers; the big model is **wider**, not deeper. The 12- and 24-layer numbers belong to BERT-base and BERT-large.

Why 6? CampusX: language is complex, and depth gives representational power; 6 was found best empirically for translation, and other applications use other depths.

## 2. Residual connections

!!! question "Why needed?"
    A deep stack of attention and feed-forward layers must still pass useful signal forward and gradient backward.

Each sub-layer \(F\) (attention or feed-forward) is wrapped as \(\mathbf{x} + F(\mathbf{x})\): its input is **added back** to its output. The idea comes from ResNets (He et al., 2016). The paper does not explain it; CampusX gives two reasons, which our experiment supports:

- **Gradient flow:** \(\partial(\mathbf{x} + F(\mathbf{x}))/\partial\mathbf{x} = I + \partial F/\partial\mathbf{x}\), so the gradient always has a direct path (the \(I\)) to earlier layers.
- **Preserving the input:** if a sub-layer learns something unhelpful, the original features still pass through.

CampusX also tells of a Kaggle user who implemented the Transformer without residual connections and got poor results until they were added. We ran that experiment:

<figure markdown="span">
  ![Training with and without residual connections](img/residual-ablation.svg){ width="600" }
  <figcaption>Two 6+6-layer Transformers, identical except for the residual connections (705k parameters each, 4,000 steps). With them the loss falls to 0.0003; without them it stalls at 1.5.</figcaption>
</figure>

| 6+6 layers, date task | exact match | per-character | final training loss |
|---|---|---|---|
| with residual connections | **100.0%** | **100.0%** | 0.0003 |
| without | 0.0% | 19.8% | 1.50 |

The model without residuals learned almost nothing: it outputs one repeated digit (*"21 march 1958"* → *"88888888888"*). Looking inside at initialisation shows why:

- **Token vectors collapse.** We measured the average cosine similarity between the vectors of different tokens after each encoder layer. With residual connections it rises slowly from 0.39 to 0.57 over the six layers. Without them it is 0.975 after layer 1 and **1.000** from layer 2 on: every token has the same vector, so attention has nothing to tell apart. (This is the "rank collapse" of pure attention described by Dong et al., 2021.)
- **Gradients vanish.** The gradient reaching \(W_Q\) of encoder layers 3–6 was about \(10^{-7}\)–\(10^{-9}\) without residuals, versus about 0.015 with them.

!!! failure "Drawback"
    Adding \(\mathbf{x} + F(\mathbf{x})\) at every sub-layer makes the values grow and drift as layers stack up.

!!! success "What came next"
    Normalise after each addition.

## 3. Layer normalisation

!!! question "Why needed?"
    Attention and feed-forward outputs are unbounded, and residual additions make them larger. Inputs to each layer that keep changing scale make training slow and unstable.

### Why normalise at all

Normalisation (standardisation) rescales values to mean 0 and standard deviation 1: \(\hat{x} = (x - \mu)/\sigma\). LCS2's example: a loan model with *age* (18–25) and *tuition fee* (20k–50k) as features; without rescaling, the fee dominates every weighted sum. In deep networks we normalise not only inputs but **hidden activations**, with benefits that both lecture series list:

- **stable training:** no extreme values, fewer exploding gradients;
- **faster convergence:** gradients have consistent sizes across layers;
- a small regularising effect (for batch norm).

Both lectures also cite reducing **internal covariate shift** (the distribution of a layer's inputs drifting as earlier layers update). That was the original motivation of batch norm (Ioffe & Szegedy, 2015), but Santurkar et al. (2018) showed that batch norm helps mainly by smoothing the loss landscape rather than by reducing covariate shift, so treat that explanation with care.

### Batch norm, and why it fails on padded sequences

**Batch normalisation** computes, for each feature (each hidden unit), the mean and standard deviation **across the examples of the batch**, then rescales and applies a learned scale \(\gamma\) and shift \(\beta\):

\[
\hat{z}_{b,k} = \frac{z_{b,k} - \mu_k}{\sigma_k}, \qquad \mu_k = \frac{1}{B}\sum_{b} z_{b,k}, \qquad y_{b,k} = \gamma_k\hat{z}_{b,k} + \beta_k .
\]

That works for images and tables. For text, sentences in a batch have different lengths and are **padded with zeros** to the longest one. CampusX's example: in a batch of 32 sentences where one has 100 words and the rest about 30, roughly 70% of the slots are padding. Batch statistics are then computed mostly from zeros. We built exactly such a batch (31 sentences of 5–30 tokens, one of 100, 8 features with true mean 2 and standard deviation 1):

<figure markdown="span">
  ![Batch norm vs layer norm on a padded batch](img/batchnorm-vs-layernorm.svg){ width="760" }
  <figcaption>Left: 79% of the batch is padding (white). Middle: batch norm, with statistics polluted by the padding (mean estimated as 0.42 instead of 2.0), leaves the real tokens with mean 1.68 instead of 0. Right: layer norm normalises each token over its own features, so the real tokens get mean 0.00 and standard deviation 1.00 exactly.</figcaption>
</figure>

LCS2 adds two more problems: batch statistics are noisy for **small batches**, and batch norm behaves **differently at training and inference** (it switches to running averages). We also checked that batch norm makes one sentence's output depend on the **rest of the batch**: scaling the other 31 sentences changed sentence 1's normalised values by up to 4.2, while layer norm changed them by exactly 0.

### Layer norm

**Layer normalisation** (Ba et al., 2016) computes the mean and standard deviation **over the features of each token**, independently of every other token and sentence:

\[
\mu = \frac{1}{d}\sum_{k=1}^{d} x_k, \qquad \sigma^2 = \frac{1}{d}\sum_{k=1}^{d}(x_k - \mu)^2, \qquad \operatorname{LN}(\mathbf{x})_k = \gamma_k\,\frac{x_k - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta_k .
\]

\(\gamma\) and \(\beta\) are learned, one per feature (512 each in the base model). A padding token only affects itself, and the same computation runs at training and inference.

!!! example "Layer norm by hand (LCS2)"
    A token with features (1, 3, 5, 7): \(\mu = 4\), \(\sigma = \sqrt{(9+1+1+9)/4} = \sqrt5 = 2.236\). Normalised: (−1.34, −0.45, 0.45, 1.34). With \(\gamma = 1, \beta = 0\) that is the output.

??? note "Post-LN (the paper) vs pre-LN (most modern models)"
    The paper applies layer norm **after** the residual addition: \(\operatorname{LN}(\mathbf{x} + F(\mathbf{x}))\) ("post-LN"), which is what both lectures and this post show. Most later models (GPT-2 onward) use **pre-LN**, \(\mathbf{x} + F(\operatorname{LN}(\mathbf{x}))\), which keeps an un-normalised residual path from input to output and trains deep stacks more stably, often without learning-rate warm-up (Xiong et al., 2020).

## 4. The position-wise feed-forward network

!!! question "Why needed?"
    Self-attention mixes value vectors with weights that sum to 1; for fixed weights it is **linear** in its inputs (LCS2's derivation is in the [self-attention post](self-attention.md)). A model also needs non-linear processing.

After attention, every token's vector goes through the same two-layer network, **separately** (hence "position-wise"):

\[
\operatorname{FFN}(\mathbf{x}) = \max(0,\ \mathbf{x}W_1 + \mathbf{b}_1)\,W_2 + \mathbf{b}_2, \qquad W_1: 512\times2048,\quad W_2: 2048\times512 .
\]

For a 3-token sentence, the batch of vectors (3 × 512) becomes 3 × 2048 after \(W_1\) and ReLU, and 3 × 512 after \(W_2\): the shape is unchanged, but the vectors have been transformed non-linearly. It has \(512\cdot2048 + 2048 + 2048\cdot512 + 512 = 2{,}099{,}712\) parameters per layer, twice as many as the attention sub-layer (1,050,624). So about **two thirds** of each encoder layer's parameters are in the FFN.

What does it do? LCS2's picture: attention is **message passing** (fetching information from other tokens, like reading from memory); the FFN is the **processing unit**. It first projects **up** (512 → 2048) and then back down; LCS2 notes that going down first and then up would lose information. Geva et al. (2021), cited by CampusX, found that FFN layers act like **key–value memories**: rows of \(W_1\) respond to textual patterns, and the matching rows of \(W_2\) push the output towards particular next words. This remains active research.

## 5. The encoder, step by step

CampusX walks *"How are you"* through one encoder block (a batch of one sentence):

| Step | Operation | Shape |
|---|---|---|
| 1 | tokenise (word level): *how, are, you* | 3 tokens |
| 2 | embedding lookup | 3 × 512 |
| 3 | + positional encoding → \(\mathbf{x}_1, \mathbf{x}_2, \mathbf{x}_3\) | 3 × 512 |
| 4 | multi-head self-attention → \(\mathbf{z}_1, \mathbf{z}_2, \mathbf{z}_3\) | 3 × 512 |
| 5 | add & norm: \(\operatorname{LN}(\mathbf{x}_i + \mathbf{z}_i)\) | 3 × 512 |
| 6 | feed-forward (512 → 2048 → 512) | 3 × 512 |
| 7 | add & norm → input of the next block | 3 × 512 |

Steps 4–7 repeat six times with different weights. The shape never changes, which is what makes stacking (and residual additions) possible. The output of block 6, one contextual vector per source token, is the **memory** the decoder will read.

!!! example "Counting the encoder (base model)"
    Per layer: attention 1,050,624 + FFN 2,099,712 + two layer norms 2,048 = 3,152,384. Six layers: **18.9M**. The decoder layer adds a second attention and a third layer norm: 4,204,032 per layer, **25.2M** for six. Encoder plus decoder: 44.1M; with one shared 37,000-token embedding table (18.9M, also used as the output layer), **63.1M**, close to the paper's 65M (PyTorch's `nn.Transformer` confirms the 44.1M in the [Code](#code)).

## 6. Masked self-attention

!!! question "Why needed?"
    CampusX's key sentence: **the Transformer decoder is autoregressive at inference time and non-autoregressive at training time.** Masking is what makes the second half possible.

### Autoregressive at inference

*Autoregressive* (a term from time series: tomorrow's stock price is predicted from today's and yesterday's) means each output is generated from the outputs before it. At inference the decoder must work this way, because the next word is not known until it is produced.

### Parallel at training, thanks to teacher forcing

With [teacher forcing](../sequence/seq2seq.md), the decoder's inputs during training are the **true** target words, all known in advance. CampusX's example: target *"aap kaise hain"*. An LSTM decoder still has to run one step per word; CampusX points out that for a 300-word target that is 301 sequential steps per example, times 100k examples. A Transformer decoder could process all positions at once, as the encoder does.

### The catch: data leakage

If the decoder's self-attention ran unmasked over *"aap kaise hain"*, the contextual vector of *aap* would be built from *kaise* and *hain* too, for example 0.8 aap + 0.1 kaise + 0.1 hain. At inference those future words do not exist yet. The model would learn to "cheat" by looking ahead: excellent training loss, useless in practice.

### The mask

Compute the scores as usual, then **add** a mask matrix \(M\) with 0 on and below the diagonal and \(-\infty\) above it, before the softmax:

\[
\operatorname{MaskedAttention}(Q,K,V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V, \qquad M_{ij} = \begin{cases}0 & j \le i\\ -\infty & j > i\end{cases}
\]

Since \(e^{-\infty} = 0\), every weight on a future position becomes exactly 0, and each row still sums to 1 over the allowed positions.

<figure markdown="span">
  ![The causal mask](img/causal-mask.svg){ width="760" }
  <figcaption>Masking on "&lt;s&gt; hum dost hain" with random scores. After adding M, the softmax gives zero weight above the diagonal: "&lt;s&gt;" sees only itself, "hum" sees "&lt;s&gt;" and itself (0.45, 0.55), and only "hain" sees all four.</figcaption>
</figure>

We checked the property that matters: changing the **last** target token by +10 changed the first three decoder outputs by exactly **0.0** (NumPy tab), and in the trained model's decoder the total attention weight above the diagonal is exactly 0.

!!! note "Two small corrections to the LCS2 slides"
    The lecture describes \(QK^\top\) as an "element-wise" product and says the mask is "multiplied" by \(-\infty\). \(QK^\top\) is a **matrix** product of the query matrix with the transposed key matrix, and the mask is **added** (or, equivalently, the forbidden scores are overwritten with \(-\infty\), as `masked_fill` does). Multiplying by \(-\infty\) would also turn negative scores into \(+\infty\).

Best of both worlds: training is parallel **and** there is no leakage.

## 7. Cross-attention

!!! question "Why needed?"
    So far the encoder and decoder are two separate stacks. The decoder needs to read the source sentence.

Cross-attention is multi-head attention whose **queries come from the decoder** and whose **keys and values come from the encoder's output**:

\[
\operatorname{CrossAttention} = \operatorname{softmax}\!\left(\frac{(Y W_Q)(H_{\text{enc}} W_K)^\top}{\sqrt{d_k}}\right) H_{\text{enc}} W_V .
\]

| | Self-attention | Cross-attention |
|---|---|---|
| Inputs | one sequence | two sequences |
| Q from | that sequence | the **output** (target) sequence |
| K, V from | that sequence | the **input** (source) sequence |
| Score matrix | \(n\times n\) | \(T_{\text{target}}\times n_{\text{source}}\) |
| Output | one vector per input token | one vector per **target** token |

This is the [Bahdanau/Luong attention](../sequence/attention.md) of the RNN era, with learned projections; the paper calls it **encoder–decoder attention**. No mask is needed: decoder tokens attend only to encoder tokens, which are all legitimately available (LCS2). And, as LCS2 stresses, **every** decoder layer attends to the **final** encoder output, not to the encoder layer at the same height; some diagrams draw this misleadingly. Beyond translation, cross-attention is how one modality reads another: image captioning, text-to-image, speech (CampusX).

<figure markdown="span">
  ![Cross-attention and masked self-attention in the trained model](img/trained-attention.svg){ width="760" }
  <figcaption>The trained 2+2-layer date model on "12.3.1998" (last decoder layer, heads averaged). Each row is a decoder step: its input character, from which it predicts the next one. Left: cross-attention reads the year digits, then "3" for the month, then "1", "2" for the day, matching the reordering. Right: the decoder's masked self-attention never looks above the diagonal.</figcaption>
</figure>

## 8. The decoder during training, step by step

CampusX's example: *"We are friends"* → *"hum dost hain"*. The encoder has already produced its memory (3 vectors).

| Step | Operation | Result |
|---|---|---|
| 1 | **shift right**: prepend `<start>` | *<start> hum dost hain* |
| 2 | tokenise | 4 tokens |
| 3 | embedding + positional encoding | 4 × 512: \(\mathbf{x}_1..\mathbf{x}_4\) |
| 4 | masked multi-head self-attention, add & norm | 4 × 512 |
| 5 | cross-attention (K, V from the 3 encoder vectors), add & norm | 4 × 512 |
| 6 | feed-forward, add & norm | 4 × 512 |
| 7 | repeat steps 4–6 in decoder blocks 2–6 | 4 × 512 |
| 8 | **linear** 512 → \(V\), then **softmax**, at every position | 4 × \(V\) probabilities |

The output layer has one unit per target-vocabulary word. CampusX: with 5,000 English–Hindi sentence pairs containing 10,000 distinct Hindi words, \(V = 10{,}000\) and the linear layer has a 512 × 10,000 weight matrix. Row 1 (input `<start>`) should give the highest probability to *hum*, row 2 (*hum*) to *dost*, row 3 to *hain*, row 4 to `<end>`.

The training loss is the cross-entropy at **every** position, computed in parallel and summed (LCS2), and the gradient flows end to end through decoder, cross-attention and encoder, down to the embeddings.

## 9. How the paper trained it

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

The learning rate rises linearly for 4,000 steps, then decays as \(1/\sqrt{\text{step}}\). The warm-up matters for post-LN Transformers, whose early updates are otherwise unstable (Xiong et al., 2020).

## 10. Inference, step by step

!!! question "Why needed?"
    At test time the decoder must produce the output one token at a time, so we need to see exactly what is recomputed at each step.

From the CampusX inference lecture, for *"We are friends"*:

1. Run the **encoder once**; it behaves exactly as in training. Keep its 3 output vectors.
2. **Step 1:** decoder input `<start>` alone. Embedding + PE, masked self-attention (one token attends to itself), cross-attention (1 query against the 3 encoder keys), FFN, ×6, then linear + softmax: pick *hum*.
3. **Step 2:** input *<start> hum*. Everything runs again for 2 positions; cross-attention is now a 2 × 3 score matrix. Only the **last** position's output goes through linear + softmax: *dost*.
4. **Step 3:** *<start> hum dost* → *hain*. **Step 4:** → `<end>`: stop. Output: *hum dost hain*.

The mask is still applied at inference, so that every position computes exactly what it computed in training.

Our trained date model, decoding *"12.3.1998"* greedily:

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

The input grows by one token per step, 11 decoder passes in all.

??? note "Not from the lectures: the KV cache"
    Recomputing every earlier position at every step is wasteful: because of the mask, the keys and values of earlier positions never change. Real implementations **cache** each layer's keys and values and, at step \(t\), compute only the new token's query, key and value. This turns \(O(T^2)\) recomputation into \(O(T)\) per step and is why LLM inference memory grows with the context length. The lectures recompute everything, which gives the same outputs.

## 11. Limitations, and what came next

!!! failure "Where the original Transformer falls short"
    - **Quadratic cost:** attention over \(n\) tokens costs \(O(n^2)\) time and memory, so the context length is limited.
    - **Fixed maximum length** with learned absolute positions, and weak length extrapolation with sinusoids (fixed later by relative encodings and RoPE; see the [previous post](multihead-positional.md)).
    - **Data and compute hungry**, and hard to interpret (CampusX's list of disadvantages).
    - **Still one model per task:** the 2017 Transformer is trained from scratch for each translation direction.

!!! success "What came next: pre-training (LCS2)"
    The parallel Transformer made it practical to pre-train on huge unlabelled corpora and fine-tune on small labelled ones. The LCS2 pre-training lecture traces the path:

    - **ELMo** (Peters et al., 2018), a non-Transformer bridge: a 2-layer bidirectional LSTM language model whose hidden states serve as **contextual** word embeddings (*"I **record** the **record**"* gets two vectors), combined per task with learned weights.
    - **Encoder-only** models (BERT, RoBERTa, ALBERT): pre-trained by **masked language modelling**: hide 15% of tokens (80% replaced by `[MASK]`, 10% by a random token, 10% unchanged) and predict them, plus **next-sentence prediction** with `[CLS]` and `[SEP]` tokens. BERT-base has 12 layers and 12 heads, BERT-large 24 and 16, trained on 2.5B words of Wikipedia and 800M of BooksCorpus.
    - **Decoder-only** models (the GPT family): just the masked decoder stack, no cross-attention, trained to predict the next token.
    - **Encoder–decoder** models (T5, BART): the full architecture of this post, pre-trained with denoising objectives.

    These are the topics of the next chapter, *Pre-trained Language Models*.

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

??? question "Q3. A token has features (2, 4, 6, 8). Compute its layer-norm output with γ = 1, β = 0, ε = 0."
    \(\mu = 5\); \(\sigma^2 = (9+1+1+9)/4 = 5\), \(\sigma = 2.236\). Output: \((-3, -1, 1, 3)/2.236 = (-1.342, -0.447, 0.447, 1.342)\).

??? question "Q4. Give two reasons for residual connections, and describe what happens without them in a 6-layer Transformer."
    (1) An identity path for the gradient (\(I + \partial F/\partial x\)), so deep stacks train; (2) the input features survive even if a sub-layer is unhelpful. Without them, our 6+6-layer model reached 0% exact match (loss stuck at 1.5) while the same model with them reached 100%. At initialisation the token vectors became identical after two layers (cosine similarity 1.000, rank collapse) and the gradients reaching layers 3–6 were about \(10^{-8}\).

??? question "Q5. What is the role of the position-wise feed-forward network? Give its shapes and parameter count in the base model."
    Self-attention mixes vectors linearly; the FFN adds non-linear, per-token processing (LCS2: attention passes messages, the FFN processes them; Geva et al.: it behaves like a key–value memory). \(W_1\): 512 × 2048, ReLU, \(W_2\): 2048 × 512, applied to each token separately with shared weights. Parameters: \(512\cdot2048 + 2048 + 2048\cdot512 + 512 = 2{,}099{,}712\) per layer, about two thirds of an encoder layer.

??? question "Q6. Explain: 'the decoder is autoregressive at inference and non-autoregressive at training.' What problem does this create and how is it solved?"
    At inference each token depends on previously generated tokens, so generation is sequential. At training, teacher forcing supplies all true target tokens at once, so all positions can be computed in parallel. Problem: unmasked self-attention would let position \(i\) see future tokens (data leakage), giving great training loss and useless inference. Solution: add a causal mask (\(-\infty\) above the diagonal) to the scores before the softmax, so every future weight is exactly 0.

??? question "Q7. Write the causal mask for a 4-token target and the resulting weights for scores row 2 = (−0.5, −0.3, −2.4, −0.3)."
    \(M\) = rows (0, −∞, −∞, −∞), (0, 0, −∞, −∞), (0, 0, 0, −∞), (0, 0, 0, 0). Row 2 after masking: (−0.5, −0.3, −∞, −∞); softmax: \(e^{-0.5}/(e^{-0.5}+e^{-0.3}) = 0.45\) and 0.55, then 0, 0. (These are the numbers in our mask figure.)

??? question "Q8. In cross-attention, where do Q, K and V come from? What is the shape of the score matrix for a 7-token source and a 5-token target? Why is no mask needed?"
    Q from the decoder (output of its masked self-attention sub-layer); K and V from the final encoder output. Scores: 5 × 7 (target × source). No causal mask is needed because decoder positions attend only to source tokens, which are all known; a padding mask on the source is still used.

??? question "Q9. Describe inference for 'We are friends' → 'hum dost hain'. What is recomputed at each step, and what is an optimisation the lectures do not cover?"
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
    <span class="video-card__title">Pre-training: ELMo, BERT &amp; Transformer Families (LCS2 lecture; title unverified)</span>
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
