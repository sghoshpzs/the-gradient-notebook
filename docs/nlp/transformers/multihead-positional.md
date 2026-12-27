---
title: "Multi-Head Attention & Positional Encoding"
status: deep
description: "Why Transformers need multi-head attention and positional encoding: what each head can capture, and how sine and cosine encodings add word order."
---

[Self-attention](self-attention.md) turns static word vectors into contextual ones, but it has two blind spots. It computes **one** attention pattern per sentence, so it can hold only one reading of an ambiguous sentence. And it treats a sentence as a **bag of words**: *"Nitish killed the lion"* and *"the lion killed Nitish"* look identical to it.

This post fixes both, in two parts. <span class="def">**Multi-head attention** runs several smaller attentions side by side, each free to look for something different.</span> <span class="def">**Positional encoding** adds a position signal to every word vector</span>, and we see what such a signal must satisfy, why the famous sine–cosine formula satisfies it, then go beyond it to the relative and rotary encodings used by modern LLMs.

!!! abstract "Syllabus"
    **LLMs, Unit 1:** Position encoding; multi-head attention. **Deep Learning:** Transformers.

    **Prerequisites:** [Self-Attention](self-attention.md) (Q, K, V and scaled dot-product attention), sine and cosine, rotation matrices, complex numbers in polar form (only for the RoPE box).

!!! info "The experiments on this page"
    - The positional-encoding plots, the collision test and the rotation checks are computed exactly in NumPy.
    - The attention-head plots and the "no positional encoding" result come from small Transformers **trained for this post** on a date-normalisation task: turn *"thursday, march 12, 1998"*, *"12.3.1998"* and four other formats into *"1998-03-12"*. Training data: 20,000 random dates from 1950–2029; test: 1,000 other dates. The model is our from-scratch Transformer ([code in the Transformer post](transformer.md#code)) with \(d_{\text{model}} = 64\), 4 heads, 2 encoder and 2 decoder layers, trained for 8,000 steps on 4 CPU cores.

## Where we left off

| Limitation of single-head self-attention | Fix in this post |
|---|---|
| One set of \(W_Q, W_K\) → one attention pattern per sentence | Multi-head attention |
| Permuting the input only permutes the output: **order-blind** | Positional encoding |

## How the ideas evolved

```mermaid
flowchart TD
    A["Self-attention<br/>one head"] -- "one perspective per sentence" --> B["Multi-head attention<br/>h heads + W_O"]
    B -- "still a bag of words" --> C["Integer / normalised positions"]
    C -- "unbounded, or different per sentence length" --> D["Sinusoidal PE<br/>Vaswani 2017"]
    D -- "fixed; position only enters at the input" --> E["Learned absolute PE<br/>BERT, GPT"]
    E -- "absolute, not relative; fixed max length" --> F["Relative PE<br/>Shaw 2018, T5"]
    F -- "extra terms and parameters in every layer" --> G["RoPE<br/>Su 2021: rotate Q and K"]
```

## Part 1 — Multi-Head Attention { .part }

### 1. One head sees one perspective

!!! question "Why needed?"
    A sentence often supports several relationships at once (syntax, coreference, meaning), and sometimes several *readings*. One attention pattern must squeeze them into one set of weights.

Take the classic ambiguous sentence:

> *The man saw the astronomer with a telescope.*

Either the man used a telescope to see the astronomer, or the astronomer was holding one. A single self-attention layer computes one weight table: *telescope* attends either mostly to *saw* (instrument reading) or mostly to *astronomer* (possession reading). It cannot keep both. A second example is summarising a long document, where a good summary may need several perspectives: who did what, when, and why.

<figure markdown="span" class="slide-fig">
  ![One attention distribution is dominated by a single value](img/slides/c61-one-head.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> With one head, the softmax is dominated by a single value, so it is hard to attend to two things at once. <span class="slide-src">LCS2 Lecture 6.1, slide 37 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

!!! failure "Drawback"
    One head = one similarity table per sentence.

!!! success "What came next"
    Run several attentions in parallel and let each learn its own notion of similarity.

### 2. Multi-head attention

!!! question "Why needed?"
    To let the model attend to different things, in different representation subspaces, at the same time, without paying for \(h\) full-size attentions.

Each **head** \(j\) gets its own projections \(W_Q^{(j)}, W_K^{(j)}, W_V^{(j)}\) and runs ordinary scaled dot-product attention. The head outputs are **concatenated** and mixed by one more learned matrix \(W_O\):

\[
\operatorname{head}_j = \operatorname{softmax}\!\left(\frac{(XW_Q^{(j)})(XW_K^{(j)})^\top}{\sqrt{d_k}}\right) XW_V^{(j)}, \qquad
\operatorname{MultiHead}(X) = \big[\operatorname{head}_1;\,\dots;\,\operatorname{head}_h\big]\, W_O .
\]

<figure markdown="span">
  ![Multi-head attention: split, attend, concatenate, project](img/multihead-diagram.svg){ width="720" }
  <figcaption>Multi-head attention with h = 4. Each head projects the same input to its own small Q, K, V (d_k = d_model / h), attends independently, and the results are concatenated and mixed by W_O back to d_model.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Multi-head attention with independent weights per head](img/slides/c61-multihead.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Multi-head attention: each head has its own keys, queries and values; the outputs are concatenated. <span class="slide-src">LCS2 Lecture 6.1, slide 40 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

#### A toy: two heads on *money bank*

<figure markdown="span">
  ![Shapes in two-head attention on money bank](img/multihead-shapes.svg){ width="720" }
  <figcaption>Each head's three 4 × 4 matrices are drawn side by side as one 4 × 12 block (code stores them this way). Each head returns a 2 × 4 Z; the two are concatenated to 2 × 8 and W<sub>O</sub> (8 × 4) brings the result back to the input's 2 × 4.</figcaption>
</figure>

\(W_O\) is not a formality: it is learned, and it decides how much each head's view contributes to each output dimension.

#### The paper's sizes, and why each head is small

In the original Transformer, \(d_{\text{model}} = 512\) and \(h = 8\). Each head does **not** work in 512 dimensions; it projects down to \(d_k = d_v = 512/8 = 64\):

| | one 512-d head | eight 64-d heads |
|---|---|---|
| \(W_Q, W_K, W_V\) | \(3 \times 512 \times 512\) | \(8 \times 3 \times 512 \times 64 = 3 \times 512\times512\) |
| \(W_O\) | (none needed) \(\;\) | \(512 \times 512\) |
| score matrices | one \(n\times n\), 512-d dot products | eight \(n\times n\), 64-d dot products |
| total multiply-adds for scores | \(n^2 \cdot 512\) | \(8 \cdot n^2 \cdot 64 = n^2 \cdot 512\) |

So eight heads cost about the same as one big head (plus \(W_O\)), but give eight attention patterns. It is the best of both worlds. In code, the eight \(512\times64\) matrices are stored as one \(512\times512\) matrix, and the heads are just slices of its output columns (see the [Code](#code)).

!!! example "Counting parameters"
    One multi-head attention layer of the base Transformer has \(4 \times 512 \times 512 = 1{,}048{,}576\) weights (\(W_Q, W_K, W_V, W_O\)) plus \(4 \times 512\) biases: about **1.05 M parameters**, independent of \(h\).

An analogy from CNNs: a convolution layer uses many kernels on the same patch, one may respond to ears, another to eyes, another to tails. Heads are like kernels: one might track the subject, another part of speech, another named entities. This is only **illustrative**; nobody assigns these roles, and what a head learns is found out only by looking.

### 3. What heads actually learn

We trained the date-normalisation Transformer described above and plotted the **cross-attention** of the last decoder layer: for each output character (rows), which input characters (columns) each head reads.

<figure markdown="span">
  ![Four attention heads of a trained date model](img/heads-dates.svg){ width="712" }
  <figcaption>Cross-attention of the last decoder layer for the 4 heads, on the test input "thursday, march 12, 1998" (decoded correctly as 1998-03-12). Rows: decoder steps (input character → character produced); columns: source characters. Darker = more weight; the dashed box marks the letters of "march", which the heads must read to write the month 03.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Multi-head self-attention in the encoder on Nobel committee awards Strickland](img/slides/c61-strubell.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Multi-head self-attention in an encoder layer (figure by Emma Strubell). <span class="slide-src">LCS2 Lecture 6.1, slide 49 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

What the plot shows:

- **Where the job is simple, the heads agree.** Copying the year (rows 2–4) and the day (rows 9–10) is a one-to-one lookup, and every head puts its weight on the matching digit.
- **Where the job needs interpretation, they differ.** To write the month digits *0* and *3*, each head reads a different part of the context: head 1 looks at the *h* and *r* of *march*, head 2 at *a* and *h*, head 4 at *a* and *m*, and head 3 spreads its weight. The month is spread over five letters, and the heads split the reading between them.
- **Some heads are diffuse.** Head 3 and head 4 have the most spread-out rows (mean entropy 1.72 and 1.75 nats vs 1.47 for head 2), the kind of head that pruning studies remove with little loss (see the box below).

This is one example from one small model; it illustrates that heads **can** specialise, not that they always do.

??? note "Do we need all the heads? (research results)"
    Studies on trained translation models found that a few heads do most of the work. Voita et al. (2019) identified heads with clear roles (positional, syntactic, rare-word) and pruned most of the others with little loss in BLEU. Michel et al. (2019) removed many heads at test time, in some layers all but one, with small drops. Multiple heads help **training** find good solutions even if not all are needed at the end.

!!! failure "Drawback"
    More heads do not tell the model *where* each word is. Every head is still order-blind.

!!! success "What came next"
    Inject position information into the input vectors.

## Part 2 — Positional Encoding { .part }

### 4. Why order matters, and the evidence

!!! question "Why needed?"
    Self-attention's great strength is that it processes all words at once (a 10,000-word document is one matrix operation, not 10,000 RNN steps). The price is that it has no idea which word came first. An RNN knows order for free, because it reads words one by one.

We showed in the [self-attention post](self-attention.md) that permuting the input permutes the output and changes nothing else (difference \(1.8\times10^{-15}\)). On a real task the effect is large. We trained the same date Transformer twice, with and without positional encoding:

| Model (1,000 test dates) | exact match | per-character accuracy |
|---|---|---|
| with sinusoidal positional encoding | **100.0%** | **100.0%** |
| **without** positional encoding | 29.9% | 80.8% |

Both models have exactly the same 238,030 parameters and the same training (8,000 steps, about 8 minutes each). Without positional encoding the **encoder** sees the source as a bag of characters, so it cannot tell *"21.8.1988"* from *"12.8.1988"* or *"1988"* from *"1898"*. The failures show it: *"21 march 1958"* came out as *1985-03-21*, *"jul 27 1972"* as *1977-07-22*, *"11.1.2016"* as *2011-01-16*: right characters, wrong order. Per-character accuracy is still 81% because many characters (the dashes, the "19"/"20" of the year, months spelled as words) can be placed without order information. (The decoder still knows its own position through the causal mask, which is why the output is well-formed at all.)

??? note "A bug we hit, and why it matters"
    Our first, shorter run of this experiment (3,000 steps) showed a much smaller difference: 43% vs 23% exact, and errors that looked like order confusion even with positional encoding. The cause: PyTorch initialises `nn.Embedding` with standard deviation 1, and the paper multiplies embeddings by \(\sqrt{d_{\text{model}}} = 8\), so each embedding component was about ±8 while the positional encoding is at most ±1. The position signal was drowned. Initialising embeddings with standard deviation \(1/\sqrt{d_{\text{model}}}\) (as the reference implementation does) fixed it: 100% exact. The \(\sqrt{d_{\text{model}}}\) scaling and the embedding initialisation must match.

<figure markdown="span" class="slide-fig">
  ![Self-attention is permutation invariant](img/slides/c61-pe-motivation.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Self-attention is permutation invariant: the sun rises in the east and its shuffled version get the same bag of words. <span class="slide-src">LCS2 Lecture 6.1, slide 31 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

!!! failure "Drawback"
    We need a position signal, but what kind?

### 5. What a position signal must satisfy

!!! question "Why needed?"
    Before writing a formula, we need to know what a good position signal looks like, so we can see why the paper chose sines and cosines.

A position signal is a vector \(PE_{pos}\) added to the word vector at position \(pos\). The simple candidates each break at least one requirement:

| Requirement | Why it matters | Fails for |
|---|---|---|
| **Bounded** values | large inputs drown the embeddings and destabilise training | integer positions 1, 2, 3, … (reach 100,000 in a book) |
| **Same code for the same position** in every sentence | position 2 must always look like position 2 | position / length (position 2 is 1.0 in a 2-word sentence, 0.5 in a 4-word one) |
| **Smooth** (continuous) | networks learn more easily from smooth inputs | binary counting 0000, 0001, 0010, … (jumps between 0 and 1) |
| **Unique** for every position | two positions must never collide | one sine \(\sin(pos)\) (positions 0 and 22 differ by only 0.009) |
| **Relative distance easy to read** | language cares about "two words to the left" more than "word 37" | integer positions (nothing in 7 and 10 shows the distance 3) |

<span class="def">The **sinusoidal encoding** meets all five by using many \((\sin, \cos)\) pairs at geometrically falling frequencies</span>: each pair is bounded and smooth, the fast pairs separate neighbours, the slow pairs separate distant positions, and a collision would need every wave to repeat at once. With the full 512-d encoding over 1,000 positions the two closest positions are **3.71** apart (versus \(1.3\times10^{-7}\) for a single sine). It behaves like a smooth binary counter.

??? note "Designing a position signal from first principles (the thought process, optional)"
    How one might arrive at the sine–cosine formula, rejecting simple ideas one at a time. Good to know, but not needed to use positional encoding.

    **Attempt 1: count the positions.**

    Add the position \(1, 2, 3, \dots\) as an extra number (or a vector filled with it).

    !!! failure "Why it fails"
        - **Unbounded.** A 500-page book at 200 words a page reaches position 100,000. Such large inputs dominate the small embedding values and destabilise training.
        - **Discrete.** Networks prefer smooth, continuous inputs.
        - **Absolute only.** Nothing in "7" and "10" makes the distance 3 easy to read.

    **Attempt 2: normalise by the length.**

    Divide by the sentence length \(N\), so values stay in \([0, 1]\).

    !!! failure "Why it fails"
        The same position gets **different** values in different sentences. In the 2-word *"thank you"*, position 2 becomes 1.0; in a 4-word sentence, position 2 becomes 0.5. Put another way: the last token is always 1, but the first token is 0.33 in one sentence and 0.03 in another. Position 2 must always look like position 2.

    **Attempt 3: binary counting.**

    Write the position in binary: 0 = 0000, 1 = 0001, 2 = 0010, 3 = 0011, … Every position is unique, the values are bounded, and the code does not depend on the sentence length. And it has a beautiful structure: the lowest bit flips at every step, the next every 2 steps, the next every 4, and so on. Each bit is a **square wave**, each slower than the one before.

    <figure markdown="span">
      ![Binary counting vs sinusoids](img/binary-vs-sinusoid.svg){ width="720" }
      <figcaption>Left: the bits of 0–15 are square waves with periods 2, 4, 8 and 16. Right: the smooth version of the same idea, sines whose frequency halves from one row to the next. Sinusoidal positional encoding is a continuous binary counter.</figcaption>
    </figure>

    !!! failure "Why binary alone is not used"
        It is still discrete (jumps between 0 and 1), and adding 0/1 vectors to real-valued embeddings is crude. We want the smooth version.

    **Attempt 4: one sine wave.**

    \(\sin(pos)\) is bounded in \([-1, 1]\), smooth, and periodic, which hints at relative positions.

    !!! failure "Why it fails"
        Periodic means **repeating**. \(\sin(0) = 0\) and \(\sin(22) = -0.009\), almost the same value 22 positions apart. With one sine over 1,000 positions, the two closest positions are only \(1.3\times10^{-7}\) apart: indistinguishable. (Positions 0 and 6 are sometimes said to coincide; they are close, \(\sin 6 = -0.28\), but not equal.)

    **Attempt 5: many sines and cosines, at falling frequencies.**

    Use a **pair** \((\sin, \cos)\) at one frequency, then another pair at a lower frequency, and so on, until the vector has \(d_{\text{model}}\) components. A collision now requires *every* wave to repeat at once, which never happens in practice. With the full 512-d encoding over 1,000 positions, the closest two positions are **3.71** apart (versus \(1.3\times10^{-7}\) for one sine).

<figure markdown="span" class="slide-fig">
  ![Binary counting 0 to 15](img/slides/c62-binary.webp){ width="560" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Binary counting: each bit flips at a different rate, the idea behind sinusoids of different frequencies. <span class="slide-src">LCS2 Lecture 6.2, slide 12 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

### 6. The sinusoidal formula

For position \(pos\) and pair index \(i = 0, 1, \dots, d_{\text{model}}/2 - 1\):

\[
PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right), \qquad
PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right).
\]

The angular frequency of pair \(i\) is \(\omega_i = 10000^{-2i/d_{\text{model}}}\): pair 0 has wavelength \(2\pi \approx 6.3\) positions, the last pair about \(2\pi \times 10000\). The number 10,000 is a design choice; it sets the longest wavelength.

!!! example "Worked example: *river bank* with \(d_{\text{model}} = 6\)"
    Three pairs, with frequencies \(\omega_0 = 1\), \(\omega_1 = 10000^{-1/3} = 0.0464\), \(\omega_2 = 10000^{-2/3} = 0.00215\).

    | | dim 0: sin(ω₀·pos) | dim 1: cos | dim 2: sin(ω₁·pos) | dim 3: cos | dim 4: sin(ω₂·pos) | dim 5: cos |
    |---|---|---|---|---|---|---|
    | *river* (pos 0) | 0 | 1 | 0 | 1 | 0 | 1 |
    | *bank* (pos 1) | 0.84147 | 0.54030 | 0.04640 | 0.99892 | 0.00215 | 1.00000 |

    Position 0 is always (0, 1, 0, 1, …). The fast pair changes a lot between neighbours; the slow pairs barely move. These values are printed by the code below.

<figure markdown="span">
  ![Sinusoidal positional encoding heatmap](img/pe-heatmap.svg){ width="760" }
  <figcaption>The 50 × 128 encoding. Left columns (high frequency) change at every position; right columns (low frequency) barely change over 50 positions. Longer sequences use more of the slow columns, exactly like the higher bits of a binary counter.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Positional encoding heatmap for a 50-word sentence](img/slides/c62-pe-heatmap.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> The sinusoidal positional encodings of a 50-word sentence, one row per position. <span class="slide-src">LCS2 Lecture 6.2, slide 21 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

A useful reading of the figure: two **nearby** positions differ mainly in the high-frequency (left) dimensions, while two **distant** positions also differ in the low-frequency (right) ones.

#### Add, or concatenate?

The encoding has the same size as the embedding and is **added**: \(\mathbf{x}_{pos} = \mathbf{e}_{pos} + PE_{pos}\). Concatenating would double the width (512 → 1024), so every \(W_Q, W_K, W_V\) and every later layer would grow, making training slower; there is no deep reason beyond this, and concatenation would also work. Two details from the paper:

- The encoding is added **once**, at the input of the encoder and of the decoder, not at every layer.
- The paper multiplies the embeddings by \(\sqrt{d_{\text{model}}}\) before adding, so that the embedding is not drowned by the \(\pm1\) position values.

??? note "Why adding does not destroy the meaning (intuition)"
    In 512 dimensions, the word embeddings and the position vectors can live mostly in different directions, so after the first linear layer the network can still separate the two signals. This is an intuition, not a theorem; empirically the sum works as well as learned alternatives (Vaswani et al., 2017, Table 3, row E).

<figure markdown="span" class="slide-fig">
  ![Sinusoids of different frequencies across dimensions](img/slides/c62-varying.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Lower dimensions oscillate fast and higher ones slowly, so positions far apart differ somewhere. <span class="slide-src">LCS2 Lecture 6.2, slide 18 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

### 7. Relative position for free: the rotation property

!!! question "Why needed?"
    Language cares about **relative** position (the word two to the left) more than absolute position (word number 37). The paper chose sinusoids because "for any fixed offset \(k\), \(PE_{pos+k}\) can be represented as a linear function of \(PE_{pos}\)."

Take one pair at frequency \(\omega\). By the angle-addition formulas:

\[
\begin{pmatrix} \sin(\omega(pos+k)) \\ \cos(\omega(pos+k)) \end{pmatrix}
= \underbrace{\begin{pmatrix} \cos\omega k & \sin\omega k \\ -\sin\omega k & \cos\omega k \end{pmatrix}}_{M_k^{(\omega)}}
\begin{pmatrix} \sin(\omega\, pos) \\ \cos(\omega\, pos) \end{pmatrix}.
\]

\(M_k\) is a **rotation** that depends only on the offset \(k\), not on \(pos\). Stack one such \(2\times2\) block per frequency into a block-diagonal matrix and the whole vector obeys \(PE_{pos+k} = M_k\, PE_{pos}\). We checked this for \(d = 128\), \(k = 7\) and every position from 0 to 289: the largest error was \(3\times10^{-14}\). Concretely, the matrix that maps position 10 to 20 also maps 30 to 40.

Two consequences, both visible in the left plot of the figure below:

- \(PE_{pos}\cdot PE_{pos+k} = \sum_i \cos(\omega_i k)\) depends **only on the distance** \(k\), and is symmetric in \(\pm k\).
- It is largest at \(k = 0\) (value \(d/2 = 64\) for \(d = 128\)) and decreases, with ripples, as \(k\) grows: 62.1 at \(k = 1\), 42.8 at \(k = 10\), 27.7 at \(k = 99\).

<figure markdown="span">
  ![Dot product vs distance, and the single-sine collision](img/pe-distance.svg){ width="720" }
  <figcaption>Left: dot product between the 128-d encoding of position 100 and position 100 + k. It is largest at k = 0 and falls off with distance, symmetrically. Right: a single sine repeats, so positions 0 and 22 (and 3 and 25) get almost the same value.</figcaption>
</figure>

!!! failure "Drawback"
    The rotation property holds for the raw encodings. Inside the model, the encoding is added to the embedding and then multiplied by \(W_Q\) and \(W_K\), which mixes everything, so the attention scores are no longer a clean function of distance. Whether the model *uses* the relative structure is up to training.

### 8. Beyond sinusoids: learned, relative and rotary encodings

What came after can be organised by three properties a good position encoding should have (Wang et al., 2021):

| Property | Meaning |
|---|---|
| **Monotonicity** | the closer two positions, the more similar their encodings |
| **Translation invariance** | the similarity of positions \(x\) and \(x+k\) is the same for every \(x\) |
| **Symmetry** | similarity of \(x\) and \(y\) = similarity of \(y\) and \(x\) |

**Learned absolute encodings.** Treat \(PE_{pos}\) as a trainable lookup table, one vector per position, learned by backpropagation (BERT, GPT-2). Simple and as accurate as sinusoids in the original paper's test, but the model has no vector for positions beyond the longest training sequence.

**Relative encodings.** Encode the distance \(m - n\) between query and key directly, inside attention:

- **Shaw et al. (2018):** add a learned vector \(\mathbf{a}_{\operatorname{clip}(m-n)}\) to the key (and value), with the distance clipped to \(\pm r_{\max}\).
- **Transformer-XL (Dai et al., 2019):** expand \((\mathbf{x}_m + \mathbf{p}_m)^\top W_Q^\top W_K (\mathbf{x}_n + \mathbf{p}_n)\) into four terms (content–content, content–position, position–content, position–position), replace \(\mathbf{p}_n\) with a relative encoding \(\mathbf{r}_{m-n}\), and replace the query's \(\mathbf{p}_m\) with two learned vectors \(\mathbf{u}, \mathbf{v}\).
- **T5 (Raffel et al., 2020):** keep only the content–content term and add a learned scalar bias \(b_{m-n}\) per distance bucket to the score.

**Rotary position embedding (RoPE, Su et al., 2021).** Instead of adding a position vector, **rotate** the query and key. Split \(\mathbf{q}\) into \(d/2\) pairs and rotate pair \(i\) by angle \(m\theta_i\), with the same \(\theta_i = 10000^{-2i/d}\) as the sinusoids. Then

\[
(R_m \mathbf{q})^\top (R_n \mathbf{k}) = \mathbf{q}^\top R_m^\top R_n \mathbf{k} = \mathbf{q}^\top R_{n-m}\, \mathbf{k},
\]

so the score depends on the content and on the **relative** position only, while each vector still carries its absolute position. A picture: in *"the dog chased the pig"* and *"once upon a time the dog chased the pig"*, both words rotate by the same extra angle, so the angle **between** them, and hence their score, is unchanged.

!!! example "Checking RoPE numerically"
    With random 64-d \(\mathbf{q}, \mathbf{k}\), our code gives the same rotated score, −8.446152, for the position pairs (3, 0), (10, 7), (103, 100) and (1003, 1000): only the offset 3 matters (agreement to \(10^{-13}\)). Rotation also leaves the vector length unchanged (difference 0.0).

??? note "RoPE in complex form"
    Treat each pair \((q_{2i}, q_{2i+1})\) as a complex number \(z_i\). RoPE multiplies it by \(e^{\mathrm{i} m\theta_i}\). For query \(z\) at position \(m\) and key \(w\) at position \(n\):
    \[
    \operatorname{Re}\big[(z\,e^{\mathrm{i}m\theta})\,\overline{(w\,e^{\mathrm{i}n\theta})}\big] = \operatorname{Re}\big[z\,\bar w\, e^{\mathrm{i}(m-n)\theta}\big],
    \]
    a function of \(m - n\) only. Writing \(e^{\mathrm{i}m\theta}\) as the matrix \(\begin{pmatrix}\cos m\theta & -\sin m\theta\\ \sin m\theta & \cos m\theta\end{pmatrix}\) gives the block-diagonal rotation \(R_m\). Because \(R_m\) is mostly zeros, it is implemented with two element-wise products: \(\mathbf{q}\odot\cos + \operatorname{rotate\_half}(\mathbf{q})\odot\sin\). RoPE adds **no parameters** and is **multiplicative**, not additive.

RoFormer (a Transformer with RoPE) gave a small BLEU gain on WMT'14 English–German and faster convergence when pre-training BERT-style models (Su et al., 2021). RoPE is now the default in GPT-NeoX, GPT-J, PaLM and LLaMA. (RoPE is sometimes dated to 2023; the arXiv paper is from April 2021, the journal version from 2024.)

<figure markdown="span" class="slide-fig">
  ![RoPE implementation: rotating query and key pairs](img/slides/c62-rope.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> RoPE rotates each pair of query/key dimensions by an angle proportional to the position (figure from Su et al., 2021). <span class="slide-src">LCS2 Lecture 6.2, slide 37 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

!!! failure "Drawback"
    All of these still give the model only *where* words are. The Transformer still needs non-linearity, a way to stack layers stably, a decoder that cannot peek at the future, and a link between the encoder and the decoder.

!!! success "What came next"
    The [Transformer architecture](transformer.md): feed-forward layers, residual connections and layer normalisation, masked self-attention, cross-attention, and the full encoder–decoder.

## Code

All four tabs were run for this post (NumPy 2.5, PyTorch 2.15, TensorFlow 2.22 on CPU). The from-scratch multi-head attention is checked against PyTorch's `nn.MultiheadAttention` with the same weights.

=== "From scratch (NumPy)"

    ```python
    import numpy as np

    def softmax(S):
        E = np.exp(S - S.max(-1, keepdims=True)); return E / E.sum(-1, keepdims=True)

    def positional_encoding(n, d):
        pos = np.arange(n)[:, None]                      # (n, 1)
        i = np.arange(d // 2)[None, :]                   # (1, d/2)
        angle = pos / 10000 ** (2 * i / d)
        P = np.zeros((n, d))
        P[:, 0::2] = np.sin(angle)                       # even dimensions
        P[:, 1::2] = np.cos(angle)                       # odd dimensions
        return P

    def multi_head_attention(X, Wq, Wk, Wv, Wo, h):
        n, d = X.shape; dk = d // h
        Q, K, V = X @ Wq, X @ Wk, X @ Wv                 # (n, d) each = h heads side by side
        heads = []
        for j in range(h):                               # each head works on its own dk-slice
            s = slice(j * dk, (j + 1) * dk)
            A = softmax(Q[:, s] @ K[:, s].T / np.sqrt(dk))
            heads.append(A @ V[:, s])                    # (n, dk)
        return np.concatenate(heads, axis=1) @ Wo        # concat -> (n, d) -> W_O

    print(positional_encoding(2, 6).round(5))            # "river bank", d_model = 6
    # [[0.      1.      0.      1.      0.      1.     ]
    #  [0.84147 0.5403  0.0464  0.99892 0.00215 1.     ]]

    rng = np.random.default_rng(0); n, d, h = 5, 16, 4
    X = rng.normal(size=(n, d)) + positional_encoding(n, d)
    Wq, Wk, Wv, Wo = (rng.normal(0, d ** -0.5, (d, d)) for _ in range(4))
    Y = multi_head_attention(X, Wq, Wk, Wv, Wo, h)
    print(Y.shape)                                       # (5, 16): same shape as the input
    ```

=== "PyTorch (library check)"

    ```python
    import numpy as np, torch
    # continues from the NumPy tab: X, Wq, Wk, Wv, Wo, Y, d, h
    mha = torch.nn.MultiheadAttention(d, h, bias=False, batch_first=True)
    with torch.no_grad():   # PyTorch stores W_Q, W_K, W_V stacked and transposed
        mha.in_proj_weight.copy_(torch.tensor(np.concatenate([Wq.T, Wk.T, Wv.T]), dtype=torch.float32))
        mha.out_proj.weight.copy_(torch.tensor(Wo.T, dtype=torch.float32))
    x = torch.tensor(X, dtype=torch.float32)[None]
    y, weights = mha(x, x, x)               # weights are averaged over heads by default
    print(np.abs(y[0].detach().numpy() - Y).max() < 1e-5)   # True
    ```

=== "PyTorch (RoPE)"

    ```python
    import torch

    def rope(x, pos):                       # x: (..., d), pos: position index
        d = x.shape[-1]
        theta = 10000 ** (-torch.arange(0, d, 2, dtype=torch.float64) / d)
        ang = pos * theta
        x1, x2 = x[..., 0::2], x[..., 1::2]
        out = torch.empty_like(x)
        out[..., 0::2] = x1 * torch.cos(ang) - x2 * torch.sin(ang)
        out[..., 1::2] = x1 * torch.sin(ang) + x2 * torch.cos(ang)
        return out

    torch.manual_seed(0)
    q, k = torch.randn(64, dtype=torch.float64), torch.randn(64, dtype=torch.float64)
    for m, n in [(3, 0), (10, 7), (103, 100)]:
        print(m, n, float(rope(q, m) @ rope(k, n)))   # identical: only m - n = 3 matters
    ```

=== "TensorFlow"

    ```python
    import numpy as np, tensorflow as tf

    def positional_encoding(n, d):
        pos = tf.range(n, dtype=tf.float32)[:, None]
        i = tf.range(d // 2, dtype=tf.float32)[None, :]
        angle = pos / tf.pow(10000.0, 2 * i / d)
        # interleave sin (even dims) and cos (odd dims)
        return tf.reshape(tf.stack([tf.sin(angle), tf.cos(angle)], axis=-1), (n, d))

    x = tf.random.normal((2, 10, 512)) + positional_encoding(10, 512)   # batch of 2, 10 tokens
    mha = tf.keras.layers.MultiHeadAttention(num_heads=8, key_dim=64)
    y, scores = mha(query=x, value=x, key=x, return_attention_scores=True)
    print(y.shape, scores.shape)        # (2, 10, 512) (2, 8, 10, 10)
    print(np.round(positional_encoding(2, 6).numpy(), 5))   # same as the NumPy tab
    ```

## Exam-style questions

??? question "Q1. Why is one attention head not enough? Use an ambiguous sentence."
    One head has one \(W_Q, W_K\) and so produces one weight table per sentence. In *"The man saw the astronomer with a telescope"*, *telescope* should relate to *saw* under one reading and to *astronomer* under the other; one pattern must choose. Several heads, each with its own projections, can capture different relations (or readings) at the same time, and \(W_O\) combines them.

??? question "Q2. d_model = 512, h = 8, sentence of 10 tokens. Give the shapes in one multi-head attention layer, and its parameter count."
    \(d_k = d_v = 64\). Per head: \(W_Q^{(j)}, W_K^{(j)}, W_V^{(j)}\): \(512\times64\); \(Q_j, K_j, V_j\): \(10\times64\); scores and weights: \(10\times10\); head output: \(10\times64\). Concatenation: \(10\times512\). \(W_O\): \(512\times512\). Output: \(10\times512\). Parameters: \(4\times512\times512 = 1{,}048{,}576\) weights plus \(4\times512 = 2{,}048\) biases.

??? question "Q3. Show that 8 heads of size 64 cost about the same as one head of size 512."
    Projections: \(8\times(512\times64)\) per matrix \(= 512\times512\), the same as one head. Scores: \(8\) matrices of \(n^2\) dot products of length 64, i.e. \(8\cdot64\cdot n^2 = 512\,n^2\) multiply-adds, the same as one \(n\times n\) matrix of 512-d dot products. The only extra is \(W_O\) (\(512\times512\)).

??? question "Q4. Give three reasons why plain integer positions (1, 2, 3, …) are a poor positional encoding, and why normalising by length does not fix it."
    (1) Unbounded: positions in long documents reach \(10^5\), which swamps embeddings and destabilises training. (2) Discrete. (3) Only absolute, relative distance is not easy to read. Normalising by length \(N\) bounds the values but gives the same position different codes in different sentences (position 2 is 1.0 in a 2-word sentence and 0.5 in a 4-word one).

??? question "Q5. Compute the sinusoidal encoding of position 1 for d_model = 4."
    Frequencies \(\omega_0 = 1\), \(\omega_1 = 10000^{-2/4} = 0.01\). \(PE_1 = (\sin 1, \cos 1, \sin 0.01, \cos 0.01) = (0.8415, 0.5403, 0.0100, 0.99995)\).

??? question "Q6. Prove that PE(pos + k) is a linear function of PE(pos). Why is this useful?"
    For one frequency, \(\sin(\omega(p+k)) = \sin\omega p\cos\omega k + \cos\omega p\sin\omega k\) and \(\cos(\omega(p+k)) = \cos\omega p\cos\omega k - \sin\omega p\sin\omega k\). So the pair is multiplied by the rotation \(\begin{pmatrix}\cos\omega k & \sin\omega k\\ -\sin\omega k & \cos\omega k\end{pmatrix}\), which depends only on \(k\). A block-diagonal matrix of such rotations maps every \(PE_{p}\) to \(PE_{p+k}\). This makes relative offsets easy for a linear layer to detect, and makes \(PE_p\cdot PE_{p+k} = \sum_i\cos\omega_i k\) depend only on \(k\).

??? question "Q7. Why is the positional encoding added and not concatenated?"
    Concatenation doubles the input width, so every following weight matrix grows and training slows down. Addition keeps \(d_{\text{model}}\) fixed; in high dimensions the network can still separate the word and position signals. The choice is empirical, not forced; concatenation also works.

??? question "Q8. Compare sinusoidal, learned absolute, relative (T5) and rotary position encodings."
    Sinusoidal: fixed, no parameters, added once at the input, offsets are linear maps. Learned absolute: a trainable vector per position; flexible but no vectors beyond the training length. T5 relative: a learned scalar bias per (bucketed) distance added to each attention score in every layer; only relative information. RoPE: rotates Q and K by position-dependent angles; no parameters, multiplicative, the score depends only on relative position, used by LLaMA and most current LLMs.

??? question "Q9. Show that with RoPE, the attention score depends only on m − n."
    \(\mathbf{q}_m = R_m W_Q\mathbf{x}_m\), \(\mathbf{k}_n = R_n W_K\mathbf{x}_n\), with \(R\) orthogonal and \(R_m^\top = R_{-m}\), \(R_aR_b = R_{a+b}\). So \(\mathbf{q}_m^\top\mathbf{k}_n = \mathbf{x}_m^\top W_Q^\top R_m^\top R_n W_K\mathbf{x}_n = \mathbf{x}_m^\top W_Q^\top R_{n-m}W_K\mathbf{x}_n\): content enters through the \(\mathbf{x}\) terms, position only through \(n - m\).

## Further learning

<a class="video-card" href="https://www.youtube.com/watch?v=bX2QwpjsmuA">
  <img src="https://img.youtube.com/vi/bX2QwpjsmuA/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">What is Multi-head Attention in Transformers | Multi-head Attention v Self Attention | Deep Learning</span>
    <span class="video-card__meta">CampusX · YouTube · Hindi</span>
    <span class="video-card__text">One head gives one perspective (the telescope sentence); several heads in parallel, a two-head money-bank example with every shape, W_O, and why the paper uses eight 64-d heads.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=GeoQBNNqIbM">
  <img src="https://img.youtube.com/vi/GeoQBNNqIbM/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">Positional Encoding in Transformers | Deep Learning | CampusX</span>
    <span class="video-card__meta">CampusX · YouTube · Hindi</span>
    <span class="video-card__text">The first-principles path this post follows: counting, normalising, one sine, sine–cosine pairs at falling frequencies, the d = 6 worked example, the heatmap, the binary-counter analogy and the rotation property.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=Y9iYWoUf22Q">
  <img src="https://img.youtube.com/vi/Y9iYWoUf22Q/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LLMs | Introduction to Transformer: Positional Encoding and Layer Normalization | Lec 6.2</span>
    <span class="video-card__meta">LCS2, IIT Delhi (Prof. Tanmoy Chakraborty) · YouTube</span>
    <span class="video-card__text">Positional encoding from integers to sinusoids, the three desirable properties, relative encodings (Shaw, Transformer-XL, T5), RoPE in complex form, then residual connections and batch vs layer normalisation.</span>
  </span>
</a>

## References

1. Vaswani et al. (2017). *Attention Is All You Need.* NeurIPS. <https://arxiv.org/abs/1706.03762>
2. Voita, Talbot, Moiseev, Sennrich & Titov (2019). *Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned.* ACL. <https://arxiv.org/abs/1905.09418>
3. Michel, Levy & Neubig (2019). *Are Sixteen Heads Really Better than One?* NeurIPS. <https://arxiv.org/abs/1905.10650>
4. Shaw, Uszkoreit & Vaswani (2018). *Self-Attention with Relative Position Representations.* NAACL. <https://arxiv.org/abs/1803.02155>
5. Dai, Yang, Yang, Carbonell, Le & Salakhutdinov (2019). *Transformer-XL.* ACL. <https://arxiv.org/abs/1901.02860>
6. Raffel et al. (2020). *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer* (T5). JMLR. <https://arxiv.org/abs/1910.10683>
7. Su, Lu, Pan, Murtadha, Wen & Liu (2021). *RoFormer: Enhanced Transformer with Rotary Position Embedding.* <https://arxiv.org/abs/2104.09864>
8. Wang, Shang, Lioma, Jiang, Yang, Liu & Simonsen (2021). *On Position Embeddings in BERT.* ICLR. <https://openreview.net/forum?id=onxoVA9FxMw>
9. Dufter, Schmitt & Schütze (2022). *Position Information in Transformers: An Overview.* Computational Linguistics. <https://arxiv.org/abs/2102.11090>
10. Kazemnejad, A. (2019). *Transformer Architecture: The Positional Encoding.* <https://kazemnejad.com/blog/transformer_architecture_positional_encoding/>
