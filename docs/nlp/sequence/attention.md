---
title: "Attention: Bahdanau & Luong"
status: deep
description: "How attention fixed the seq2seq bottleneck: Bahdanau (additive) and Luong (multiplicative) attention, alignment, and queries, keys and values."
---

The [encoder–decoder](seq2seq.md) squeezes a whole sentence into one vector, and its quality collapses once sentences get long. **Attention** (Bahdanau, Cho & Bengio, 2014) removes the squeeze. <span class="def">The decoder keeps access to **every** encoder state, and before writing each word it decides which source words to look at, building a fresh context vector for that word alone.</span>

This post covers the idea and its notation, **Bahdanau (additive)** attention with every matrix shape worked out, **Luong (multiplicative)** attention and how it differs, then the general query–key–value view that leads straight to the Transformer. Every claim about what attention does is checked on models trained for this post.

!!! abstract "Syllabus"
    **Deep Learning:** Attention mechanism. **LLMs, Unit 1:** Encoder–decoder with attention (the bridge to self-attention).

    **Prerequisites:** [Seq2Seq: encoder–decoder, teacher forcing & beam search](seq2seq.md), [LSTM & GRU, bidirectional RNNs](lstm-gru.md), dot product, softmax, a one-hidden-layer neural network.

!!! info "The experiments on this page"
    Two tasks, both with models **trained for this post** on CPU:

    - **Copy task** (as in the [seq2seq post](seq2seq.md)): reproduce a random sequence of 5–40 symbols from an alphabet of 20. Three GRU models trained identically for 4,000 steps: no attention (453k parameters), **Bahdanau** (bidirectional encoder, 722k) and **Luong** dot attention (584k). Tested with greedy decoding on 200 new sequences per length, up to 50.
    - **Date normalisation**: rewrite *"thursday, march 12, 1998"*, *"12.3.1998"* and four other formats as *"1998-03-12"*, character by character. 20,000 training dates, 1,000 test dates, 4,000 steps. Used to look at what attention learns.

## Where we left off: the bottleneck

The seq2seq post ended with two weaknesses of the encoder–decoder, one on each side:

| Side | Problem |
|---|---|
| **Encoder** | The whole input is squeezed into one fixed vector. Beyond about 25–30 words it overflows (our copy task: 98% exact at length 5, 0% from length 25). |
| **Decoder** | Every step sees the **same** static summary, though each output word depends on only a few input words. |

An example: *"Turn off the lights"* → *"laait band karo"*. To write *laait* (lights) the decoder needs only *lights*; to write *band karo* (switch off) it needs *turn off*. A human translator does exactly this: their **attention** moves across the source sentence as they write.

## How the ideas evolved

```mermaid
flowchart TD
    A["Encoder–decoder<br/>Sutskever 2014"] -- "one fixed context vector: fails on long sentences" --> B["Additive attention<br/>Bahdanau 2014"]
    B -- "extra network per score; uses the previous state" --> C["Multiplicative attention<br/>Luong 2015"]
    C -- "keys = values = RNN states: still sequential" --> D["Self-attention<br/>Q, K, V from one sequence"]
    D --> E["Transformer<br/>Vaswani 2017"]
```

## 1. The idea: a fresh context vector for every output word

!!! question "Why needed?"
    Each output word should be able to draw on the source words it needs, however long the sentence.

Keep **all** the encoder hidden states \(\mathbf{h}_1,\dots,\mathbf{h}_n\) (Bahdanau calls them **annotations**). At decoder step \(i\), build a context vector as their weighted sum:

\[
\mathbf{c}_i = \sum_{j=1}^{n}\alpha_{ij}\,\mathbf{h}_j, \qquad \alpha_{ij}\ge 0, \quad \sum_j\alpha_{ij} = 1 .
\]

\(\mathbf{c}_i\) has the same size as each \(\mathbf{h}_j\), and it is **different at every step**. The weight \(\alpha_{ij}\) says how much output step \(i\) attends to input word \(j\). A vanilla decoder step uses two inputs, \((y_{i-1}, \mathbf{s}_{i-1})\); an attention decoder uses three, \((y_{i-1}, \mathbf{s}_{i-1}, \mathbf{c}_i)\).

!!! example "Counting the weights"
    *"Turn off the lights"* (4 encoder states) → *"laait band karo <end>"* (4 decoder steps) needs \(4\times4 = 16\) weights \(\alpha_{ij}\), one row of 4 per output step. In general: (source length) × (target length) weights per sentence pair.

<figure markdown="span" class="slide-fig">
  ![Seq2seq with attention: attention scores, distribution and output](img/slides/c53-attention-step.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> One decoder step with attention: scores, softmax, then a weighted sum of the encoder states. <span class="slide-src">LCS2 Lecture 5.3, slide 41 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

### What should \(\alpha_{ij}\) depend on?

The argument: how useful source word \(j\) is right now depends on

1. the word itself, \(\mathbf{h}_j\), and
2. **what has been translated so far**, which the decoder state \(\mathbf{s}_{i-1}\) summarises.

So \(\alpha_{ij} = f(\mathbf{s}_{i-1}, \mathbf{h}_j)\). We do not know \(f\), but a neural network can approximate any function, so we **learn** it from data, jointly with the encoder and decoder.

!!! failure "Drawback"
    The idea is clear, but we need a concrete \(f\).

## 2. Bahdanau (additive) attention

!!! question "Why needed?"
    A concrete, trainable scoring function for \(\alpha_{ij}\).

Bahdanau et al. (2014) use a small feed-forward network, the **alignment model**:

\[
e_{ij} = \mathbf{v}_a^{\top}\tanh\!\big(W_a\,\mathbf{s}_{i-1} + U_a\,\mathbf{h}_j\big), \qquad
\alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{k=1}^{n}\exp(e_{ik})}, \qquad
\mathbf{c}_i = \sum_j \alpha_{ij}\mathbf{h}_j .
\]

\(W_a\mathbf{s}_{i-1} + U_a\mathbf{h}_j\) is the same as one weight matrix applied to the concatenation \([\mathbf{s}_{i-1};\mathbf{h}_j]\), which is how it is often drawn. <span class="def">The two vectors are combined by **addition** inside the tanh, hence the name **additive attention**.</span> Then the decoder updates its state and predicts:

\[
\mathbf{s}_i = \operatorname{RNN}\big(\mathbf{s}_{i-1},\ [\,\mathbf{y}_{i-1};\ \mathbf{c}_i\,]\big), \qquad P(y_i\mid\cdot) = \operatorname{softmax}\big(g(\mathbf{s}_i, \mathbf{c}_i, \mathbf{y}_{i-1})\big).
\]

```mermaid
flowchart TD
    S["s<sub>i-1</sub><br/>previous decoder state"] --> A["alignment network<br/>e<sub>ij</sub> = vᵀ tanh(W s + U h<sub>j</sub>)"]
    H["h<sub>1</sub> … h<sub>n</sub><br/>encoder annotations"] --> A
    A --> SM["softmax over j<br/>α<sub>i1</sub> … α<sub>in</sub>"]
    SM --> C["c<sub>i</sub> = Σ α<sub>ij</sub> h<sub>j</sub>"]
    H --> C
    C --> R["decoder RNN<br/>input: [y<sub>i-1</sub>; c<sub>i</sub>]"]
    S --> R
    R --> O["s<sub>i</sub> → softmax → y<sub>i</sub>"]
```

<figure markdown="span">
  ![Shapes in additive attention](img/bahdanau-shapes.svg){ width="720" }
  <figcaption>Each row of the left matrix is one pair [s<sub>i-1</sub>; h<sub>j</sub>]. One small network (W, bias, v: 30 weights) scores all four source words at once; softmax turns the scores into weights that mix the encoder states into c<sub>i</sub>.</figcaption>
</figure>

!!! example "Worked shapes"
    Let \(\mathbf{h}_j\) and \(\mathbf{s}_{i-1}\) be 4-d, with 4 source words, and give the alignment network 3 hidden units, as in the figure above.

    The NumPy code below runs exactly these shapes; with its random weights the four \(\alpha\)s come out (0.21, 0.78, 0.01, 0.003).

Three details:

- **One network, reused.** The same \(W_a, U_a, \mathbf{v}_a\) score every pair \((i, j)\), so it is often called a *time-distributed* fully connected network. Its weights are trained by the usual backpropagation through time, from the translation loss alone: no one tells it which words align.
- **\(U_a\mathbf{h}_j\) can be pre-computed** once per sentence, since it does not depend on \(i\).
- **Bidirectional encoder.** Bahdanau et al. encode with a bidirectional RNN, so \(\mathbf{h}_j = [\overrightarrow{\mathbf{h}}_j; \overleftarrow{\mathbf{h}}_j]\) summarises the words both before and after \(j\) (see [bidirectional RNNs](lstm-gru.md)). Their decoder starts from \(\mathbf{s}_0 = \tanh(W_s\overleftarrow{\mathbf{h}}_1)\).

??? note "The paper's setup and result"
    WMT'14 English → French (348M words), 30,000-word vocabularies, GRU-style units with 1,000 hidden units, and the alignment model above. Two variants were trained on sentences of up to 30 and up to 50 words: **RNNsearch-30/50** (with attention) against **RNNenc-30/50** (the plain encoder–decoder). On the full test set, RNNsearch-50 scored **26.75 BLEU** against **17.82** for RNNenc-50; on sentences without unknown words, a longer-trained RNNsearch-50 reached 36.15, beating the phrase-based Moses system (35.63). Above all, RNNsearch kept its BLEU as sentences grew past 30 words, where RNNenc collapsed.

!!! failure "Drawback"
    Every score runs a small neural network, \(n\) times per output word. And the score uses \(\mathbf{s}_{i-1}\), the state *before* the decoder has seen the current input.

!!! success "What came next"
    A cheaper score, computed from the current state.

## 3. Luong (multiplicative) attention

!!! question "Why needed?"
    Simplify and speed up the score, and test which architectural choices matter.

Luong, Pham & Manning (2015) made two changes:

1. **Use the current decoder state \(\mathbf{s}_i\)**, not \(\mathbf{s}_{i-1}\). The decoder RNN runs first; attention comes after it.
2. **Score with a dot product**, with no neural network:

\[
e_{ij} = \mathbf{s}_i^{\top}\mathbf{h}_j \quad (\text{dot}), \qquad e_{ij} = \mathbf{s}_i^{\top}W_a\mathbf{h}_j \quad (\text{general}), \qquad e_{ij} = \mathbf{v}_a^\top\tanh(W_a[\mathbf{s}_i;\mathbf{h}_j]) \quad (\text{concat}).
\]

The dot product measures similarity directly and adds no parameters; "general" adds one matrix; "concat" is essentially Bahdanau's score. After the weights and \(\mathbf{c}_i\) come the third change: the context is used at the **output**, not the input. It is concatenated with the state into an **attentional hidden state**:

\[
\tilde{\mathbf{h}}_i = \tanh\!\big(W_c[\mathbf{c}_i;\mathbf{s}_i]\big), \qquad P(y_i\mid\cdot) = \operatorname{softmax}(W_s\tilde{\mathbf{h}}_i).
\]

```mermaid
flowchart TD
    Y["y<sub>i-1</sub>"] --> R["decoder RNN"]
    S["s<sub>i-1</sub>"] --> R
    R --> SI["s<sub>i</sub> (current state)"]
    SI --> D["scores e<sub>ij</sub> = s<sub>i</sub> · h<sub>j</sub>"]
    H["h<sub>1</sub> … h<sub>n</sub>"] --> D
    D --> SM["softmax → α<sub>ij</sub>"] --> C["c<sub>i</sub> = Σ α<sub>ij</sub> h<sub>j</sub>"]
    C --> HT["h̃<sub>i</sub> = tanh(W<sub>c</sub>[c<sub>i</sub>; s<sub>i</sub>])"]
    SI --> HT
    HT --> O["softmax → y<sub>i</sub>"]
```

| | Bahdanau (2014) | Luong (2015) |
|---|---|---|
| Name | additive, "concat" | multiplicative, "dot" / "general" |
| Score | \(\mathbf{v}^\top\tanh(W\mathbf{s}_{i-1} + U\mathbf{h}_j)\) | \(\mathbf{s}_i^\top\mathbf{h}_j\) or \(\mathbf{s}_i^\top W\mathbf{h}_j\) |
| Decoder state used | previous, \(\mathbf{s}_{i-1}\) | current, \(\mathbf{s}_i\) |
| Context enters | the RNN input | the output layer, via \(\tilde{\mathbf{h}}_i\) |
| Encoder | bidirectional, 1 layer | unidirectional, stacked (4 layers) |
| Extra parameters for scoring | \(W, U, \mathbf{v}\) | none (dot) or one matrix (general) |

Luong et al. also proposed **local attention** (attend to a window around a predicted source position, cheaper for long inputs) and **input feeding** (feed \(\tilde{\mathbf{h}}_{i-1}\) into the next RNN step so the model knows what it attended to before). With these, they reported gains of up to 5.0 BLEU over non-attentional systems, and an ensemble set a new state of the art on WMT'15 English → German (25.9 BLEU).

!!! note "A common simplification"
    Luong attention is often presented as just "dot product with the current state". The paper actually compares three scores (dot, general, concat) and two scopes (global, local); for global attention "dot" worked best and for local attention "general" did. The usual summary "Luong is faster and better" is fair of those experiments, not a universal law.

<figure markdown="span" class="slide-fig">
  ![Attention in equations](img/slides/c53-attention-eqs.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Attention in equations: dot-product scores, softmax, weighted sum, then concatenate with the decoder state. <span class="slide-src">LCS2 Lecture 5.3, slide 48 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

!!! failure "Drawback"
    The dot score needs \(\mathbf{s}_i\) and \(\mathbf{h}_j\) of the same size, and both are still produced one step at a time by RNNs.

## 4. Measured: attention removes the length cliff

We trained the three models on the copy task under identical settings (section "experiments" above):

<figure markdown="span">
  ![Copy accuracy vs length with and without attention](img/attention-vs-length.svg){ width="720" }
  <figcaption>Copy task, greedy decoding, 200 test sequences per length. With attention (blue, green) the curve stays near 100% up to the longest training length (40) and degrades only slightly beyond it (shaded). Without attention (red, orange) it collapses by length 20–25.</figcaption>
</figure>

| Exact match | length 10 | length 20 | length 30 | length 40 | length 50 (never seen) |
|---|---|---|---|---|---|
| no attention | 60.5% | 1.0% | 0% | 0% | 0% |
| no attention, reversed input | 93.5% | 18.5% | 0% | 0% | 0% |
| **Bahdanau** | 99.5% | 99.0% | 99.5% | 99.0% | 94.0% |
| **Luong (dot)** | 99.5% | 98.5% | 98.0% | 99.0% | 89.0% |

The attention models are larger (584k–722k vs 453k parameters) and about 2–3× slower to train on CPU (16–21 minutes vs 8), but parameter count is not the reason they win: the plain model's per-symbol accuracy at length 40 is 23%, near the 5% chance level, while the attention models are above 99%. The difference is **access**, not capacity.

On dates the gap is small, because dates are short: no attention 98.1% exact, Bahdanau **100%** on 1,000 test dates. Short inputs fit in one vector; long ones do not.

## 5. Attention as alignment: you can look inside

!!! question "Why needed?"
    Neural translators were black boxes. Attention weights are a by-product we can plot.

A heatmap of \(\alpha_{ij}\) (rows: output words, columns: input words) shows which input each output word used. Bahdanau et al. found that their model learned, without supervision, alignments that match human ones, including reorderings: French *"zone économique européenne"* aligns in reverse order with English *"European Economic Area"*.

Our date model (Bahdanau attention) does the same:

<figure markdown="span">
  ![Attention weights of the date model](img/alignment-dates.svg){ width="780" }
  <figcaption>Bahdanau attention weights of the date model on two test inputs (both decoded correctly). The year is copied character by character (the diagonal at top right), then the model jumps back to the day ("1", "2"). For the month digits "03" it reads the word "march" (left) or the "3" (right): the alignment is learned, not hard-coded, and the order of the output differs from the input.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Attention gives soft alignment for free](img/slides/c53-alignment.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Attention helps with the bottleneck and vanishing gradients, and its weights show a soft alignment. <span class="slide-src">LCS2 Lecture 5.3, slide 49 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

On the copy task the Luong model puts **99.98%** of its attention on the diagonal (output \(i\) reads input \(i\)), exactly the alignment the task needs.

This is often called "soft alignment for free": statistical MT needed a separate alignment model, attention gets it as a side effect of training for translation.

!!! warning "Attention is not always explanation"
    Attention weights show where the model **looked**, not necessarily **why** it decided. Jain & Wallace (2019) found that very different attention patterns can give the same prediction; Wiegreffe & Pinter (2019) answered that attention can still be a useful, if partial, explanation. Both sides have a point; treat heatmaps as evidence, not proof.

## 6. The general view: queries, keys and values

!!! question "Why needed?"
    To see that attention is not tied to translation, or even to RNNs.

Attention can be stated in a general form. Given a set of **values** \(\mathbf{h}_1,\dots,\mathbf{h}_n\) and a **query** \(\mathbf{s}\):

1. score every value against the query: \(e_j = \operatorname{score}(\mathbf{s},\mathbf{h}_j)\);
2. turn the scores into a distribution: \(\boldsymbol{\alpha} = \operatorname{softmax}(\mathbf{e})\);
3. return the weighted sum \(\mathbf{a} = \sum_j\alpha_j\mathbf{h}_j\): a **fixed-size summary** of any number of values, **selected by the query**.

In seq2seq, the decoder state is the query and the encoder states are both the keys (what is scored) and the values (what is summed). The scoring functions seen so far, in one table:

| Score | Formula | Parameters | Used in |
|---|---|---|---|
| Dot | \(\mathbf{s}^\top\mathbf{h}\) | none | Luong |
| Multiplicative (bilinear, "general") | \(\mathbf{s}^\top W\mathbf{h}\) | \(W\) | Luong |
| Additive ("concat") | \(\mathbf{v}^\top\tanh(W_1\mathbf{h} + W_2\mathbf{s})\) | \(W_1, W_2, \mathbf{v}\) | Bahdanau |
| Scaled dot | \(\mathbf{q}^\top\mathbf{k}/\sqrt{d_k}\) | (in the projections) | [Transformer](../transformers/self-attention.md) |

Three benefits:

- **Solves the bottleneck:** the decoder reads the source directly.
- **Helps vanishing gradients:** attention is a short path from every output step to every input word, like a skip connection.
- **Interpretability:** the alignment heatmaps above.

<figure markdown="span" class="slide-fig">
  ![Keys, values and queries over encoder and decoder states](img/slides/c53-qkv.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Keys, queries and values: the output is a weighted sum of value vectors. <span class="slide-src">LCS2 Lecture 5.3, slide 56 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Variants of attention scoring functions](img/slides/c53-variants.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Scoring functions: additive, bilinear, dot product and scaled dot product. <span class="slide-src">LCS2 Lecture 5.3, slide 57 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

!!! failure "Drawback: still an RNN"
    The keys and values are RNN states, so the encoder must still run word by word, and so must the decoder. Training cannot be parallelised over time steps, which limits the amount of data the model can see. The natural next question: if every decoder step can reach every encoder state through attention, **why keep the recurrence at all?**

!!! success "What came next"
    [Self-attention](../transformers/self-attention.md): let a sequence attend to **itself**, with separate learned projections for queries, keys and values, and drop the RNN. That is the core of the [Transformer](../transformers/transformer.md), whose encoder–decoder link, **cross-attention**, is exactly the attention of this post with \(Q\) from the decoder and \(K, V\) from the encoder.

## Code

All four tabs were run for this post (NumPy 2.5, PyTorch 2.15, TensorFlow 2.22, CPU). The PyTorch modules are the ones inside the models trained above.

=== "From scratch (NumPy)"

    ```python
    import numpy as np
    np.set_printoptions(precision=3, suppress=True)
    rng = np.random.default_rng(0)

    def softmax(z):
        e = np.exp(z - z.max()); return e / e.sum()

    # 4 encoder annotations h_1..h_4 and one decoder state, all 4-d (the worked shapes above)
    H = rng.normal(size=(4, 4))          # rows = h_j
    s_prev = rng.normal(size=4)          # s_{i-1}  (Bahdanau uses the PREVIOUS state)
    s_cur  = rng.normal(size=4)          # s_i      (Luong uses the CURRENT state)

    # --- Bahdanau (additive): e_ij = v^T tanh(W [s_{i-1}; h_j] + b) ---
    W, b, v = rng.normal(size=(8, 3)), np.zeros(3), rng.normal(size=3)
    concat = np.hstack([np.tile(s_prev, (4, 1)), H])     # (4, 8): one row per encoder position
    e_bahdanau = np.tanh(concat @ W + b) @ v             # (4, 8)(8, 3) -> (4, 3) -> (4,)
    a_bahdanau = softmax(e_bahdanau)
    c_bahdanau = a_bahdanau @ H                          # context vector, (4,)

    # --- Luong: dot and general scores with the current state ---
    e_dot = H @ s_cur                                    # s_i . h_j
    Wa = rng.normal(size=(4, 4)); e_general = H @ (Wa @ s_cur)   # s_i^T W_a h_j
    a_dot = softmax(e_dot); c_dot = a_dot @ H
    Wc = rng.normal(size=(4, 8)); h_tilde = np.tanh(Wc @ np.concatenate([c_dot, s_cur]))   # attentional state

    print("Bahdanau weights:", a_bahdanau)        # [0.211 0.775 0.01  0.003]
    print("Luong dot weights:", a_dot)            # [0.152 0.282 0.082 0.484]
    print("Luong general weights:", softmax(e_general))
    ```

=== "PyTorch"

    ```python
    import torch, torch.nn as nn, torch.nn.functional as F

    class AdditiveAttention(nn.Module):              # Bahdanau
        def __init__(self, dec_dim, enc_dim, att_dim):
            super().__init__()
            self.W = nn.Linear(dec_dim, att_dim, bias=False)   # acts on s_{i-1}
            self.U = nn.Linear(enc_dim, att_dim)               # acts on every h_j (precomputable)
            self.v = nn.Linear(att_dim, 1, bias=False)
        def forward(self, s_prev, H, mask):          # s_prev: (B, dec), H: (B, S, enc), mask: (B, S)
            e = self.v(torch.tanh(self.W(s_prev)[:, None] + self.U(H))).squeeze(-1)   # (B, S)
            alpha = F.softmax(e.masked_fill(~mask, -1e9), dim=-1)
            return torch.bmm(alpha[:, None], H).squeeze(1), alpha                    # c_i, alpha_i

    class DotAttention(nn.Module):                   # Luong "dot" (dec_dim must equal enc_dim)
        def forward(self, s_cur, H, mask):
            e = torch.bmm(H, s_cur[:, :, None]).squeeze(-1)
            alpha = F.softmax(e.masked_fill(~mask, -1e9), dim=-1)
            return torch.bmm(alpha[:, None], H).squeeze(1), alpha

    torch.manual_seed(0)
    H = torch.randn(2, 5, 8); mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]], dtype=torch.bool)
    c, a = AdditiveAttention(6, 8, 10)(torch.randn(2, 6), H, mask)
    print(c.shape, a[1])     # torch.Size([2, 8]); padded positions of sentence 2 get weight 0
    c, a = DotAttention()(torch.randn(2, 8), H, mask)
    print(c.shape, a[1])
    ```

=== "TensorFlow / Keras"

    ```python
    import numpy as np, tensorflow as tf
    tf.random.set_seed(0)
    H = tf.random.normal((2, 5, 8))                  # encoder annotations (batch, S, d)
    s = tf.random.normal((2, 1, 8))                  # one decoder state per sentence, as a length-1 query
    mask = tf.constant([[True] * 5, [True] * 3 + [False] * 2])

    luong = tf.keras.layers.Attention()              # dot-product (Luong) attention
    bahdanau = tf.keras.layers.AdditiveAttention()   # additive (Bahdanau-style) attention
    for name, layer in [("Luong", luong), ("Bahdanau", bahdanau)]:
        c, w = layer([s, H, H], mask=[None, mask], return_attention_scores=True)
        print(name, c.shape, np.round(w[1, 0].numpy(), 3))   # padded positions get weight 0
    # Luong (2, 1, 8) [0.041 0.013 0.946 0.    0.   ]
    # Bahdanau (2, 1, 8) [0.657 0.193 0.15  0.    0.   ]
    ```

## Exam-style questions

??? question "Q1. State the two problems of the plain encoder–decoder that attention solves, one on each side."
    Encoder side: the whole input is compressed into one fixed-size vector, which cannot hold long sentences (quality drops past ~30 words). Decoder side: every decoding step receives the same static context, though each output word depends on only a few input words. Attention gives each step \(i\) its own context \(\mathbf{c}_i = \sum_j\alpha_{ij}\mathbf{h}_j\) built from all encoder states.

??? question "Q2. A source sentence has 12 words and the translation has 9 (plus <end>). How many attention weights are computed? What constraint does each row satisfy?"
    \(12\times10 = 120\) weights (one row of 12 per output step, including the step that emits `<end>`). Each row is a softmax, so its entries are non-negative and sum to 1.

??? question "Q3. Write Bahdanau's alignment model and give every shape when h_j and s_{i-1} are 4-d, the source has 4 words and the hidden layer has 3 units."
    \(e_{ij} = \mathbf{v}^\top\tanh(W[\mathbf{s}_{i-1};\mathbf{h}_j] + \mathbf{b})\). Concatenation: 4 rows × 8. \(W\): 8 × 3, giving 4 × 3 after tanh. \(\mathbf{v}\): 3 × 1, giving 4 scores. Softmax: 4 weights. \(\mathbf{c}_i\): weighted sum of four 4-d vectors = 4-d.

??? question "Q4. Why is Bahdanau attention called 'additive' and Luong attention 'multiplicative'?"
    Bahdanau combines the decoder state and encoder state by adding their linear maps inside a tanh, \(\mathbf{v}^\top\tanh(W\mathbf{s} + U\mathbf{h})\). Luong combines them with a (possibly weighted) dot product, \(\mathbf{s}^\top\mathbf{h}\) or \(\mathbf{s}^\top W\mathbf{h}\), i.e. by multiplication.

??? question "Q5. List three differences between Bahdanau and Luong attention."
    (1) State: Bahdanau scores with the previous state \(\mathbf{s}_{i-1}\); Luong with the current state \(\mathbf{s}_i\). (2) Score: a feed-forward network vs a dot product (or bilinear form). (3) Where the context goes: Bahdanau feeds \(\mathbf{c}_i\) into the decoder RNN's input; Luong combines it with \(\mathbf{s}_i\) after the RNN, \(\tilde{\mathbf{h}}_i = \tanh(W_c[\mathbf{c}_i;\mathbf{s}_i])\), and predicts from \(\tilde{\mathbf{h}}_i\). Also: bidirectional single-layer encoder vs unidirectional stacked LSTMs; Luong adds local attention and input feeding.

??? question "Q6. How is the alignment network trained, given that no alignment labels exist?"
    Its parameters are part of the end-to-end model. The only loss is the cross-entropy of the target words; backpropagation through time sends gradients through \(\mathbf{c}_i\) into the weights \(\alpha_{ij}\) and on into \(W, U, \mathbf{v}\). Alignments that help predict the next word are reinforced; this is why the learned alignments resemble human ones without supervision.

??? question "Q7. Our copy-task results: no attention 0% exact at length 40, Bahdanau 99%. The attention model also has 60% more parameters. Argue that the parameters are not the explanation."
    The plain model's per-symbol accuracy at length 40 (23%) is near chance (5%) and its curve collapses at length 20–25 regardless of training; more hidden units would push the cliff out only slowly, because all information must still pass through one 256-d vector. The attention model reads each symbol directly at the step it is needed (its attention is 99.98% on the diagonal) and even generalises to length 50, which no training sequence had. The gain comes from the access path, not from capacity.

??? question "Q8. Describe attention in the general query–value form. Map the seq2seq case onto it."
    Given values \(\mathbf{h}_1..\mathbf{h}_n\) and a query \(\mathbf{s}\): scores \(e_j = \operatorname{score}(\mathbf{s},\mathbf{h}_j)\), weights \(\alpha = \operatorname{softmax}(e)\), output \(\sum_j\alpha_j\mathbf{h}_j\): a fixed-size, query-dependent summary of any number of values. In seq2seq the query is the decoder state and the encoder states serve as both keys and values. The Transformer separates keys from values with learned projections.

??? question "Q9. Name three benefits of attention and one remaining limitation."
    Benefits: removes the fixed-vector bottleneck; shortens gradient paths (helps vanishing gradients); gives interpretable soft alignments. Limitation: keys and values come from an RNN, so computation is still sequential over time steps and cannot be parallelised; the cost of scoring also grows with source × target length.

## Further learning

<a class="video-card" href="https://www.youtube.com/watch?v=rj5V6q6-XUM">
  <img src="https://img.youtube.com/vi/rj5V6q6-XUM/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">Attention Mechanism in 1 video | Seq2Seq Networks | Encoder Decoder Architecture</span>
    <span class="video-card__meta">CampusX · YouTube · Hindi</span>
    <span class="video-card__text">The two problems of the encoder–decoder, the "turn off the lights" example, the notation c<sub>i</sub> = Σ α<sub>ij</sub> h<sub>j</sub>, why α<sub>ij</sub> depends on s<sub>i-1</sub> and h<sub>j</sub>, and the paper's BLEU-vs-length and alignment plots.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=0hZT4_fHfNQ">
  <img src="https://img.youtube.com/vi/0hZT4_fHfNQ/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">Bahdanau Attention Vs Luong Attention</span>
    <span class="video-card__meta">CampusX · YouTube · Hindi</span>
    <span class="video-card__text">Bahdanau's alignment network with every matrix shape, the time-distributed FFNN, then Luong's two changes (current state, dot product) and where its context vector enters.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=K3onh9eo95A">
  <img src="https://img.youtube.com/vi/K3onh9eo95A/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LLMs | Neural Language Models: Sequence-to-Sequence and Attention | Lec 5.3</span>
    <span class="video-card__meta">LCS2, IIT Delhi (Prof. Tanmoy Chakraborty) · YouTube</span>
    <span class="video-card__text">The second half covers attention as direct decoder-to-encoder connections, dot-product attention step by step, its benefits (bottleneck, gradients, interpretability) and the general query–value view with its variants.</span>
  </span>
</a>

## References

1. Bahdanau, Cho & Bengio (2014). *Neural Machine Translation by Jointly Learning to Align and Translate.* ICLR 2015. <https://arxiv.org/abs/1409.0473>
2. Luong, Pham & Manning (2015). *Effective Approaches to Attention-based Neural Machine Translation.* EMNLP. <https://arxiv.org/abs/1508.04025>
3. Sutskever, Vinyals & Le (2014). *Sequence to Sequence Learning with Neural Networks.* NeurIPS. <https://arxiv.org/abs/1409.3215>
4. Graves (2013). *Generating Sequences With Recurrent Neural Networks* (early soft attention over input). <https://arxiv.org/abs/1308.0850>
5. Xu et al. (2015). *Show, Attend and Tell: Neural Image Caption Generation with Visual Attention.* ICML. <https://arxiv.org/abs/1502.03044>
6. Jain & Wallace (2019). *Attention is not Explanation.* NAACL. <https://arxiv.org/abs/1902.10186>
7. Wiegreffe & Pinter (2019). *Attention is not not Explanation.* EMNLP. <https://arxiv.org/abs/1908.04626>
8. Stanford CS224n. *Lecture notes: Machine Translation, Seq2Seq and Attention.* <https://web.stanford.edu/class/cs224n/>
9. Weng, L. (2018). *Attention? Attention!* <https://lilianweng.github.io/posts/2018-06-24-attention/>
