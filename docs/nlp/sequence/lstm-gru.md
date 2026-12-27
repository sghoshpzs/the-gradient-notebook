---
title: "LSTM, GRU, Deep & Bidirectional RNNs"
status: deep
description: "LSTM and GRU explained: gates, cell state and why gradients stop vanishing, plus stacked and bidirectional RNNs and a next-word predictor."
---

A vanilla RNN can in principle remember a whole sentence, but in practice training can't teach it to use words more than a few dozen steps back: the gradient [vanishes](rnn.md#vanishing-gradients). The **Long Short-Term Memory** (LSTM, Hochreiter & Schmidhuber, 1997) and the **Gated Recurrent Unit** (GRU, Cho et al., 2014) fix this with **gates** that decide what to keep, what to forget and what to write. This post builds:

- the **LSTM** cell: cell state, hidden state and its three gates, with a worked step and the reason its gradient doesn't vanish
- the **GRU**: the same idea with two gates and one state
- **LSTM vs GRU**, measured on Penn Treebank, and the two conflicting rules of thumb for choosing between them
- two ways to arrange any of these cells: **deep (stacked)** and **bidirectional** RNNs
- a **next-word predictor** and a **BiLSTM POS tagger** as applications

!!! abstract "Syllabus"
    **Deep Learning, Sequence models:** RNN, LSTM, GRU. **Deep Computer Vision, RNNs for Vision:** RNN, LSTM.

    **Prerequisites:** [Neural language models, RNNs and BPTT](rnn.md) (vanishing gradients in particular), sigmoid and tanh, element-wise (Hadamard) products.

!!! info "The experiments on this page"
    Same setup as the [RNN post](rnn.md): word-level language models on **Penn Treebank** (930k training words, \(V = 10{,}000\)), 128-d embeddings, 256 hidden units, dropout 0.3, Adam, truncated BPTT over 35 words, trained on 4 CPU cores. Only the recurrent cell changes. The tagging experiments use the 3,914-sentence Penn Treebank sample that ships with NLTK.

## How the ideas evolved

```mermaid
flowchart TD
    A["Vanilla RNN<br/>(Elman 1990)"] -->|"gradient vanishes:<br/>forgets after a few words"| B["LSTM<br/>(1997)"]
    B -->|"cell can't reset itself"| C["LSTM + forget gate<br/>(Gers 2000)"]
    C -->|"4 weight blocks; simpler?"| D["GRU<br/>(Cho 2014)"]
    A -->|"needs the words<br/>to the right"| E["Bidirectional RNN<br/>(Schuster & Paliwal 1997)"]
    A -->|"one layer =<br/>one level of features"| F["Deep / stacked RNN"]
    C --> G["Seq2Seq + attention"]
    D --> G
    G -->|"still sequential, slow to train"| H["Transformer (2017)"]
```

## 1. Why the LSTM? Short-term and long-term memory

!!! question "Why needed?"
    Many predictions depend on something said long ago. An RNN's single hidden state is rewritten at every word, so old information is diluted step by step, and the gradient that should teach the network to keep it shrinks exponentially with distance.

Three examples show the two kinds of memory a reader needs:

| Example | What must be remembered | How long |
|---|---|---|
| *Ankit is a good boy. … Then **Nitish** came, and **he** …* | the most recent subject, to choose *he* or *she* | **short-term**: replaced when a new person appears |
| *Long ago in Pratapgarh lived King **Vikram** … (twenty sentences of wars and betrayal) … so was the story good or bad?* | the main plot points, while unimportant details are dropped | **long-term**: kept across the whole story |
| *She went to the station, bought a coffee, met an old friend, … and finally printed her \_\_\_* | the trip context (→ *tickets*) | dozens of words back |

A good memory has to **add** new facts, **erase** stale ones (*Ankit* once *Nitish* arrives) and **keep** important ones for a long time. A vanilla RNN does all three implicitly through one matrix multiply and a tanh. The LSTM makes them explicit operations, controlled by learned gates.

### The LSTM as a small computer

Before the equations, think of one LSTM time step as a box with three inputs and two outputs:

| | Name | Role |
|---|---|---|
| input | \(\mathbf{x}_t\) | the current word's embedding |
| input | \(\mathbf{h}_{t-1}\) | previous **hidden state**: short-term memory, and the previous output |
| input | \(\mathbf{c}_{t-1}\) | previous **cell state**: long-term memory |
| output | \(\mathbf{c}_t\) | updated long-term memory |
| output | \(\mathbf{h}_t\) | new short-term memory, and what the layer outputs at this step |

Inside the box, three **gates** do the work: the **forget gate** erases from long-term memory, the **input gate** writes to it, and the **output gate** decides what part of it to show as \(\mathbf{h}_t\).

## 2. The LSTM cell

<figure markdown="span">
  ![LSTM cell](img/lstm-cell.svg){ width="720" }
  <figcaption>One LSTM step. The cell state (top line) runs straight through with only an element-wise × (forget) and + (write). All four boxes read the same input [h<sub>t−1</sub>, x<sub>t</sub>]. Three σ boxes are gates; the tanh box proposes new content.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![LSTM cell diagram](img/slides/c52-lstm-diagram.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> The LSTM equations drawn as a cell (diagram from colah.github.io). <span class="slide-src">LCS2 Lecture 5.2, slide 19 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

### Two lines, and pointwise operations

The cell has two horizontal lines. <span class="def">The top one is the **cell state** \(\mathbf{c}\), the "conveyor belt" of long-term memory.</span> <span class="def">The bottom one is the **hidden state** \(\mathbf{h}\).</span> Both are vectors of size \(H\), the number of **hidden units** (a hyper-parameter, like the number of neurons in a dense layer).

Everything that touches the cell state is a **pointwise** (element-wise) operation:

\[
[4, 5, 6] \odot [1, 2, 3] = [4, 10, 18], \qquad [4, 5, 6] + [1, 2, 3] = [5, 7, 9]
\]

<span class="def">A **gate** is a vector of numbers between 0 and 1, produced by a sigmoid.</span> Multiplying by it is a **filter**: a 0 blocks that component, a 1 lets it through unchanged, 0.5 lets half through.

\[
[4, 5, 6] \odot [1, 0, 0.5] = [4, 0, 3]
\]

### The equations

Every gate is a small dense layer over the concatenation \([\mathbf{h}_{t-1}; \mathbf{x}_t]\):

\[
\begin{aligned}
\mathbf{f}_t &= \sigma\!\left(W_f\,[\mathbf{h}_{t-1}; \mathbf{x}_t] + \mathbf{b}_f\right) && \text{forget gate}\\
\mathbf{i}_t &= \sigma\!\left(W_i\,[\mathbf{h}_{t-1}; \mathbf{x}_t] + \mathbf{b}_i\right) && \text{input gate}\\
\tilde{\mathbf{c}}_t &= \tanh\!\left(W_c\,[\mathbf{h}_{t-1}; \mathbf{x}_t] + \mathbf{b}_c\right) && \text{candidate cell state}\\
\mathbf{o}_t &= \sigma\!\left(W_o\,[\mathbf{h}_{t-1}; \mathbf{x}_t] + \mathbf{b}_o\right) && \text{output gate}\\[4pt]
\mathbf{c}_t &= \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t && \text{forget, then write}\\
\mathbf{h}_t &= \mathbf{o}_t \odot \tanh(\mathbf{c}_t) && \text{expose part of the memory}
\end{aligned}
\]

Many texts write each \(W\,[\mathbf{h}; \mathbf{x}]\) as two matrices, \(W\mathbf{x}_t + U\mathbf{h}_{t-1}\). It is the same thing: \(W_f = [U_f \; W_f']\) side by side.

| Step | Gate / operation | Question it answers | Activation and why |
|---|---|---|---|
| 1 | forget \(\mathbf{f}_t\) | Which parts of the long-term memory are now stale? | sigmoid: a 0–1 filter |
| 2 | candidate \(\tilde{\mathbf{c}}_t\) | What new content could be written? | tanh: values in −1…1, can add or subtract |
| 3 | input \(\mathbf{i}_t\) | How much of each candidate component to write? | sigmoid: a filter on the candidate |
| 4 | update \(\mathbf{c}_t\) | New long-term memory | none: **addition**, the key to gradient flow |
| 5 | output \(\mathbf{o}_t\), \(\mathbf{h}_t\) | Which part of the memory matters for this step's output? | sigmoid filter on \(\tanh(\mathbf{c}_t)\) |

In the *Ankit → Nitish* example: when *Nitish* arrives the forget gate clears the "subject = Ankit, male" units, the input gate writes "subject = Nitish", and the output gate exposes them when the next word is a pronoun. In a sentiment example such as *The food was good, but the service was terrible*, the forget gate can drop most of the positive signal at *but*.

!!! example "Worked example: one LSTM step with 3 hidden units"
    Take \(\mathbf{c}_{t-1} = [2.0,\ -1.0,\ 0.5]\). Suppose the four dense layers produce these pre-activations from \([\mathbf{h}_{t-1}; \mathbf{x}_t]\):
    \(\mathbf{z}_f = [3, -3, 0]\), \(\mathbf{z}_i = [-3, 3, 0]\), \(\mathbf{z}_c = [0.5, 1.5, -1]\), \(\mathbf{z}_o = [1, 0, 2]\).

    | | unit 1 | unit 2 | unit 3 |
    |---|---|---|---|
    | \(\mathbf{f}_t = \sigma(\mathbf{z}_f)\) | 0.953 | 0.047 | 0.500 |
    | \(\mathbf{i}_t = \sigma(\mathbf{z}_i)\) | 0.047 | 0.953 | 0.500 |
    | \(\tilde{\mathbf{c}}_t = \tanh(\mathbf{z}_c)\) | 0.462 | 0.905 | −0.762 |
    | \(\mathbf{f}_t \odot \mathbf{c}_{t-1}\) (kept) | 0.953 × 2.0 = 1.905 | 0.047 × (−1.0) = −0.047 | 0.5 × 0.5 = 0.250 |
    | \(\mathbf{i}_t \odot \tilde{\mathbf{c}}_t\) (written) | 0.022 | 0.862 | −0.381 |
    | \(\mathbf{c}_t\) = kept + written | **1.927** | **0.815** | **−0.131** |
    | \(\mathbf{o}_t = \sigma(\mathbf{z}_o)\) | 0.731 | 0.500 | 0.881 |
    | \(\mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t)\) | 0.731 × 0.958 = **0.701** | 0.5 × 0.672 = **0.336** | 0.881 × (−0.130) = **−0.115** |

    Unit 1 **remembers** (forget ≈ 1, input ≈ 0: the old 2.0 survives almost untouched). Unit 2 is **overwritten** (forget ≈ 0, input ≈ 1). Unit 3 **blends** old and new half-and-half. The same cell does all three, per unit, decided by the current input.

<figure markdown="span" class="slide-fig">
  ![LSTM gate and state equations](img/slides/c52-lstm-eqs.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> The LSTM equations, gate by gate. <span class="slide-src">LCS2 Lecture 5.2, slide 18 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

### The LSTM as pseudocode

The six equations fit in a ten-line loop. Here `@` is a matrix product and `*` is element-wise (\(\odot\)). <span class="def">**Pseudocode** is code-shaped notation that shows the steps of an algorithm without the details of any one library.</span>

```python
# x: input sequence of T vectors (size d each)
# H: number of hidden units
c = zeros(H)          # cell state (long-term memory)
h = zeros(H)          # hidden state (short-term memory)

for t in range(len(x)):                # t = 0 .. T-1
    # current input + previous hidden state (size d + H)
    xh = concat(x[t], h)

    f = sigmoid(Wf @ xh + bf)          # forget gate
    i = sigmoid(Wi @ xh + bi)          # input gate
    c_tilde = tanh(Wc @ xh + bc)       # candidate content
    c = f * c + i * c_tilde            # additive update

    o = sigmoid(Wo @ xh + bo)          # output gate
    h = o * tanh(c)                    # output at step t
```

Each \(W\) has shape \(H \times (d + H)\) and each \(b\) has size \(H\). Writing `concat(x, h)` instead of the equations' \([\mathbf{h}; \mathbf{x}]\) only reorders the columns of \(W\), so the model is the same.

??? note "Checking a common version of this pseudocode"
    A version that circulates in notes starts with `c = 0`, `h = 0`, loops `for i in range(0, t)`, and calls the concatenation `z`. Its gate equations are correct for the standard LSTM. Four small fixes:

    | Line | Issue | Fix |
    |---|---|---|
    | `c = 0`, `h = 0` | The states are **vectors** of size \(H\). With a scalar `h`, `concat(x[0], h)` has size \(d + 1\), not \(d + H\), so the first matrix product fails. (In our NumPy check with \(d = 3, H = 4\): size 4 instead of 7.) | `c = zeros(H)`, `h = zeros(H)` |
    | `range(0, t)` | Fine if `t` is the sequence length, but `t` usually names the time step. | `range(len(x))`, loop variable `t` |
    | `z = concat(...)` | `z` is the standard name of the GRU **update gate** (and of pre-activations). | call it `xh` |
    | (no output) | \(\mathbf{h}_t\) is the output at every step; a tagger or seq2seq encoder needs all of them. | append `h` to a list `hs` each step |

    We ran a NumPy translation of the loop above on a random sequence (\(T = 6\), \(d = 3\), \(H = 4\)) and compared it with the stacked-matrix LSTM in the [Code](#code) section: the final \(\mathbf{h}_T\) agreed to the last bit (max difference 0.0).

### Counting the weights

Each of the four blocks has a weight matrix of shape \(H \times (H + d)\) and a bias of size \(H\), where \(d\) is the input size:

\[
\#\text{params}_{\text{LSTM}} = 4\,\big(H\,d + H^2 + H\big) = 4 \times \#\text{params}_{\text{RNN}}
\]

<figure markdown="span">
  ![LSTM and GRU weight matrices with their shapes](img/lstm-gru-shapes.svg){ width="720" }
  <figcaption>All gate matrices stacked into one W that multiplies [h<sub>t-1</sub>; x<sub>t</sub>]. Each block is H × (H + d) = 5 × 37 plus a bias of 5, i.e. 190 weights: an LSTM has 4 blocks, a GRU 3. The dotted line splits the columns that read h<sub>t-1</sub> from those that read x<sub>t</sub>.</figcaption>
</figure>

The counts, checked in each framework:

| Layer (input \(d\), hidden \(H\)) | Formula | Count | Checked in |
|---|---|---|---|
| SimpleRNN(5) on 32-d embeddings | \(5 \cdot 32 + 5^2 + 5\) | 190 | Keras |
| LSTM(5) on 32-d embeddings | \(4(160 + 25 + 5)\) | 760 | Keras |
| same LSTM in PyTorch | \(4(160 + 25 + 2 \cdot 5)\) | 780 | PyTorch |
| LSTM, \(d = 128\), \(H = 256\) (our PTB model) | \(4(256 \cdot 128 + 256^2 + 2 \cdot 256)\) | 395,264 | PyTorch |

!!! warning "Keras vs PyTorch count"
    PyTorch keeps **two** bias vectors per block (`bias_ih` and `bias_hh`), so it reports \(4H\) more parameters than Keras for the same layer. The two biases are always added, so they behave like one. Exam answers use the one-bias formula.

## 3. Why the gradient doesn't vanish

!!! question "Why needed?"
    Gates are only useful if training can **learn** to keep information for many steps. That needs a gradient that survives the trip back in time.

In a vanilla RNN, every step back multiplies the gradient by \(\operatorname{diag}(1 - \mathbf{h}^2)\,W_h\), and the product of many such matrices shrinks (or explodes) exponentially. In the LSTM, the cell state update is

\[
\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t
\quad\Longrightarrow\quad
\frac{\partial \mathbf{c}_t}{\partial \mathbf{c}_{t-1}} = \operatorname{diag}(\mathbf{f}_t) + (\text{terms through } \mathbf{h}_{t-1})
\]

Along the direct cell-state path the gradient is multiplied **only by the forget gate**: no weight matrix and no tanh slope. Back over \(k\) steps:

\[
\frac{\partial \mathbf{c}_t}{\partial \mathbf{c}_{t-k}}\Big|_{\text{direct}} = \operatorname{diag}\!\Big(\prod_{j=t-k+1}^{t} \mathbf{f}_j\Big)
\]

The network **chooses** the decay rate per unit. With \(\mathbf{f} = 1\) and \(\mathbf{i} = 0\), \(\mathbf{c}_t = \mathbf{c}_{t-1}\) exactly: the cell is copied forward and the gradient passes back unchanged. This is Hochreiter's original **constant error carousel**.

| Forget gate value (kept every step) | Fraction of memory and gradient left after 50 steps |
|---|---|
| 1.0 | 1.000 |
| 0.99 | 0.605 |
| 0.95 | 0.077 |
| 0.9 | 0.005 |
| 0.5 | \(9 \times 10^{-16}\) |

??? note "Full derivative of the cell state (the indirect terms)"
    \(\mathbf{f}_t\), \(\mathbf{i}_t\) and \(\tilde{\mathbf{c}}_t\) all depend on \(\mathbf{h}_{t-1} = \mathbf{o}_{t-1} \odot \tanh(\mathbf{c}_{t-1})\), so

    \[
    \frac{\partial \mathbf{c}_t}{\partial \mathbf{c}_{t-1}}
    = \operatorname{diag}(\mathbf{f}_t)
    + \Big[\operatorname{diag}\big(\mathbf{c}_{t-1} \odot \mathbf{f}_t(1-\mathbf{f}_t)\big) W_{f,h}
    + \operatorname{diag}\big(\tilde{\mathbf{c}}_t \odot \mathbf{i}_t(1-\mathbf{i}_t)\big) W_{i,h}
    + \operatorname{diag}\big(\mathbf{i}_t \odot (1-\tilde{\mathbf{c}}_t^2)\big) W_{c,h}\Big]\,
    \operatorname{diag}\big(\mathbf{o}_{t-1} \odot (1-\tanh^2 \mathbf{c}_{t-1})\big)
    \]

    where \(W_{\cdot,h}\) is the \(\mathbf{h}\)-part of each weight matrix. The bracketed terms look like the vanilla RNN's and can still vanish or explode. The first term does not, which is why the LSTM **reduces** the problem without **guaranteeing** to remove it. In the from-scratch code below this is the line `dc = dc * f`.

!!! tip "Initialize the forget-gate bias to 1"
    With zero bias, \(\mathbf{f} \approx 0.5\) at the start, so memory halves every step and early training sees a vanilla-RNN-like gradient. Setting \(\mathbf{b}_f = 1\) (Gers et al., 2000; Jozefowicz et al., 2015) starts \(\mathbf{f} \approx 0.73\). Keras does this by default (`unit_forget_bias=True`); PyTorch does not.

### What we measured

We fed 200 random 100-word windows of the PTB test set through each trained model and measured the size of the gradient of the final next-word loss with respect to the hidden state \(d\) words earlier.

<figure markdown="span">
  ![Gradient flow](img/gradient-flow.svg){ width="720" }
  <figcaption>Gradient of the next-word loss with respect to the state d words back (mean over 200 windows of 100 test words). Left, trained: from d = 0 to d = 99 the vanilla RNN's gradient shrinks 3,600×, the LSTM's hidden state 230×, the LSTM's cell state only 17× (from d = 1), and the GRU's state only 8×. Right, the same models before training: all four vanish exponentially, because the gates start near 0.5.</figcaption>
</figure>

Two things stand out:

- **Trained gated cells keep the gradient alive.** 100 words back, the GRU's gradient is 600× larger than the vanilla RNN's (8.5 × 10⁻⁴ vs 1.4 × 10⁻⁶), and the LSTM's cell state carries 80× more than the RNN's hidden state. The LSTM's cell-state curve (dashed) is much flatter than its hidden-state curve: the long-range signal really does travel along the cell, as the derivation says.
- **The highway is learned, not built in.** Untrained, the LSTM and GRU vanish almost as fast as the RNN. Gates start at about 0.5, which halves the signal every step. Training learns to open them where memory pays off (the forget-bias trick above gives it a head start; our PyTorch models did not use it).

We also read the gates while the trained LSTM and GRU processed 20,000 test words. For the GRU we plot the fraction **kept**, \(1 - z\) in this post's convention.

<figure markdown="span">
  ![Gate statistics](img/gate-stats.svg){ width="720" }
  <figcaption>Left: distribution of every gate value over 20,000 test words × 256 units. Both cells mostly make near-binary decisions: either keep almost everything (right peak) or almost nothing (left peak). Right: each unit's memory half-life, ln 0.5 / ln(mean keep value), sorted. Most units forget within 1–2 words; a minority are long-memory units (LSTM up to 31 words, GRU up to 290).</figcaption>
</figure>

The LSTM's average forget value is only 0.58, and just 9 of its 256 units average above 0.9; the GRU has 50 such units. The cells divide the work: a few units hold long-range context, and most track the last word or two, which is what next-word prediction on PTB mostly needs. Memory is something each unit **chooses**, not something the cell has by default.

!!! failure "Drawback"
    The LSTM has **4×** the parameters and compute of a vanilla RNN of the same width, it needs more data to train well, and it still processes one word at a time. The vanishing gradient is **reduced**, not removed.

!!! success "What came next"
    Could a cell with fewer gates do as well? The **GRU** merges the cell and hidden states and uses two gates instead of three.

## 4. The Gated Recurrent Unit (GRU)

!!! question "Why needed?"
    The LSTM works, but it has two states and four weight blocks. Cho et al. (2014), building an encoder–decoder for translation, proposed a simpler gated unit with **one state** and **three** weight blocks: about 25% fewer parameters and faster steps.

<figure markdown="span">
  ![GRU cell](img/gru-cell.svg){ width="680" }
  <figcaption>One GRU step. A single state h carries both long- and short-term memory. The reset gate r decides how much of the past is used to build the candidate; the update gate z mixes the old state with the candidate (1 − z of the old, z of the new; PyTorch swaps z and 1 − z). The green line hops over the red one: they do not connect.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![GRU equations](img/slides/c52-gru.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> The GRU: an update gate and a reset gate, and no separate cell state. <span class="slide-src">LCS2 Lecture 5.2, slide 23 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

\[
\begin{aligned}
\mathbf{r}_t &= \sigma\!\left(W_r\,[\mathbf{h}_{t-1}; \mathbf{x}_t] + \mathbf{b}_r\right) && \text{reset gate}\\
\mathbf{z}_t &= \sigma\!\left(W_z\,[\mathbf{h}_{t-1}; \mathbf{x}_t] + \mathbf{b}_z\right) && \text{update gate}\\
\tilde{\mathbf{h}}_t &= \tanh\!\left(W_h\,[\mathbf{r}_t \odot \mathbf{h}_{t-1}; \mathbf{x}_t] + \mathbf{b}_h\right) && \text{candidate state}\\
\mathbf{h}_t &= (1 - \mathbf{z}_t) \odot \mathbf{h}_{t-1} + \mathbf{z}_t \odot \tilde{\mathbf{h}}_t && \text{interpolate old and new}
\end{aligned}
\]

| GRU part | Does the job of (LSTM) | Intuition |
|---|---|---|
| update gate \(\mathbf{z}_t\) | forget gate **and** input gate, tied: \(\mathbf{f} = 1 - \mathbf{z}\), \(\mathbf{i} = \mathbf{z}\) | how much to replace with new content |
| reset gate \(\mathbf{r}_t\) | (new) | how much of the past to use when proposing new content; \(\mathbf{r} \approx 0\) starts "fresh" |
| one state \(\mathbf{h}_t\) | cell state + hidden state | no separate output gate: the whole memory is exposed |

The additive path is still there: \(\partial \mathbf{h}_t / \partial \mathbf{h}_{t-1}\) contains \(\operatorname{diag}(1 - \mathbf{z}_t)\), so with \(\mathbf{z} \approx 0\) the state (and its gradient) is copied forward.

!!! example "Worked example: the GRU reading a story"
    Imagine a 4-unit hidden state where each unit tracks one aspect of a story: **power, conflict, tragedy, revenge**. (Real units are not this interpretable; it's a teaching device.) After the story of King Vikram's death, \(\mathbf{h}_{t-1} = [0.5,\ 0.6,\ 0.9,\ 0.0]\). The next sentence is *Vikram Junior vows to avenge his father.*

    Suppose the reset gate has kept most of the past (the story so far matters for the new content), and the cell produces the candidate \(\tilde{\mathbf{h}}_t = [0.6,\ 0.9,\ 0.7,\ 0.9]\) and update gate \(\mathbf{z}_t = [0.1,\ 0.3,\ 0.05,\ 0.95]\):

    | | power | conflict | tragedy | revenge |
    |---|---|---|---|---|
    | \((1-\mathbf{z}_t) \odot \mathbf{h}_{t-1}\) | 0.9 × 0.5 = 0.45 | 0.7 × 0.6 = 0.42 | 0.95 × 0.9 = 0.855 | 0.05 × 0 = 0 |
    | \(\mathbf{z}_t \odot \tilde{\mathbf{h}}_t\) | 0.1 × 0.6 = 0.06 | 0.3 × 0.9 = 0.27 | 0.05 × 0.7 = 0.035 | 0.95 × 0.9 = 0.855 |
    | \(\mathbf{h}_t\) | **0.51** | **0.69** | **0.89** | **0.855** |

    *Tragedy* is kept almost unchanged (\(z = 0.05\)), *revenge* is almost fully replaced by the new content (\(z = 0.95\)), and *conflict* moves part of the way. In a murder mystery, the update gate is what lets the state jump when the twist arrives and stay put through the filler.

!!! warning "Which side gets \(z\)? Check the convention"
    Cho et al. (2014), PyTorch, Keras and d2l.ai write \(\mathbf{h}_t = \mathbf{z}_t \odot \mathbf{h}_{t-1} + (1-\mathbf{z}_t) \odot \tilde{\mathbf{h}}_t\): there \(z\) is the fraction **kept**. Many course notes (some call the gate \(\mathbf{u}_t\)), Olah's blog and this post put \(z\) on the **new** content. Both are the same model with \(\mathbf{z} \leftrightarrow 1 - \mathbf{z}\). State your convention in an exam.

### The GRU as pseudocode

The same loop as the [LSTM pseudocode](#the-lstm-as-pseudocode), with one state, two gates and three weight matrices:

```python
# x: input sequence of T vectors (size d each)
# H: number of hidden units
h = zeros(H)          # one state: long + short-term memory

for t in range(len(x)):                # t = 0 .. T-1
    # current input + previous state (size d + H)
    xh = concat(x[t], h)

    z = sigmoid(Wz @ xh + bz)          # update gate: share of NEW
    r = sigmoid(Wr @ xh + br)          # reset gate: past to use

    # candidate from the input and the RESET past (r * h)
    h_tilde = tanh(Wh @ concat(x[t], r * h) + bh)

    # keep (1 - z) of the old state, take z of the new
    h = (1 - z) * h + z * h_tilde
```

| LSTM line | GRU line | What changed |
|---|---|---|
| `c = zeros(H)`, `h = zeros(H)` | `h = zeros(H)` | one state instead of two |
| `f = sigmoid(...)`, `i = sigmoid(...)` | `z = sigmoid(...)` | forget and input gates tied: \(\mathbf{f} = 1 - \mathbf{z}\), \(\mathbf{i} = \mathbf{z}\) |
| (none) | `r = sigmoid(...)` | new reset gate |
| `c_tilde = tanh(Wc @ xh + bc)` | `h_tilde = tanh(Wh @ concat(x[t], r * h) + bh)` | candidate sees a filtered past |
| `c = f * c + i * c_tilde` | `h = (1 - z) * h + z * h_tilde` | same additive update, one gate |
| `o = ...`, `h = o * tanh(c)` | (none) | no output gate: the whole state is exposed |

!!! warning "The PyTorch / Cho et al. version of the last line"
    In PyTorch, Keras and Cho et al. (2014) the update gate is the share **kept**, so the last line reads `h = z * h + (1 - z) * h_tilde`. PyTorch also applies the reset gate after the matrix product: `h_tilde = tanh(W_in @ x[t] + b_in + r * (W_hn @ h + b_hn))`. We checked the first point in NumPy: running both versions on the same random sequence, with \(W_z, b_z\) negated in the PyTorch-style one (because \(\sigma(-a) = 1 - \sigma(a)\)), gave identical final states (max difference 0.0).

### Counting the weights

\[
\#\text{params}_{\text{GRU}} = 3\,\big(H\,d + H^2 + H\big)
\]

The shapes are the same as the LSTM's, with three blocks instead of four (see the [LSTM weight figure](#counting-the-weights)).

| Layer | Formula | Count |
|---|---|---|
| GRU(5) on 32-d, original GRU (Keras `reset_after=False`) | \(3(160 + 25 + 5)\) | 570 |
| GRU(5) on 32-d, Keras default `reset_after=True` / PyTorch | \(3(160 + 25 + 2 \cdot 5)\) | 585 |
| our PTB GRU, \(d = 128\), \(H = 256\) | \(3(256 \cdot 128 + 256^2 + 2 \cdot 256)\) | 296,448 |

Keras's default and PyTorch apply the reset gate **after** the matrix product (\(\mathbf{r} \odot (U\mathbf{h} + \mathbf{b})\)), which needs a second bias; it is the cuDNN-compatible variant.

## 5. LSTM vs GRU

### Results on Penn Treebank

Same embedding, width (256), dropout, optimizer, schedule and 12 epochs for every cell; only the recurrent layer changes.

| Model (PTB) | Recurrent-layer params | Total params | Epochs | Valid ppl ↓ | Test ppl ↓ |
|---|---|---|---|---|---|
| Trigram, Kneser–Ney ([RNN post](rnn.md)) | – | – | – | – | 154.3 |
| Vanilla RNN (tanh) | 98,816 | 3,948,816 | 18 | 150.2 (154.2 at epoch 12) | 140.4 |
| **LSTM** | 395,264 | 4,245,264 | 12 | 128.8 | **121.2** |
| **GRU** | 296,448 | 4,146,448 | 12 | 126.9 | **119.5** |
| *Published: 2-layer LSTM, 650 units, dropout 0.5 (Zaremba et al., 2014)* | | 20M | 39 | 86.2 | *82.7* |

- Both gated cells beat the vanilla RNN by about 20 perplexity points (−14%) with **fewer** epochs. Most of the parameters are in the embedding and output layers, so the totals differ by only 7%: the gain comes from the cell design, not size.
- The GRU edged the LSTM (119.5 vs 121.2) with 25% fewer recurrent parameters. That is one seed and one setting, so treat it as a tie.
- Neither curve had flattened at epoch 12 and the learning rate was never halved, so both would improve with more epochs. The published 82.7 uses two layers, 650 units, heavier dropout and 39 epochs on a GPU.

<figure markdown="span">
  ![Validation perplexity](img/lstm-gru-curves.svg){ width="680" }
  <figcaption>Validation perplexity per epoch, same settings except the cell. The GRU leads from epoch 1. By epoch 6 both gated cells (LSTM 146.7, GRU 139.3) beat what the vanilla RNN reached after 18 epochs (150.2).</figcaption>
</figure>

### How much context does each model really use?

A model that "remembers" more should get better when it is allowed to see more of the past. We cut the input to the last \(k\) words and measured test perplexity on the same 20,000 positions:

<figure markdown="span">
  ![Context length](img/context-length.svg){ width="680" }
  <figcaption>Test perplexity when each trained model sees only the last k words (20,000 test positions). The vanilla RNN stops improving after about 20 words; the LSTM and GRU keep improving out to 100–200 words.</figcaption>
</figure>

| Words of context \(k\) | 5 | 10 | 20 | 50 | 100 | 200 | gain from 20 → 200 |
|---|---|---|---|---|---|---|---|
| Vanilla RNN | 149.3 | 142.1 | 139.0 | 138.0 | 137.9 | 137.9 | 1.1 (0.8%) |
| LSTM | 138.9 | 128.1 | 123.0 | 119.9 | 119.0 | 118.9 | 4.1 (3.3%) |
| GRU | 150.5 | 134.7 | 126.2 | 120.7 | 118.4 | 117.7 | 8.5 (6.7%) |

The vanilla RNN gets essentially nothing from words more than 20 back, which matches its vanishing gradient. The gated cells still gain from words 50–200 back, so they really do use longer context. Khandelwal et al. (2018) found the same for LSTM LMs: about 200 words of context are used, but word **order** matters only for the last ~50. (At \(k = 1\) and 2 the gated models are much worse than the RNN, 814 and 727 vs 434. They were trained with the state carried over from the previous chunk, so they almost never started from an empty memory. The chart starts at \(k = 5\).)

### Side by side

| | Vanilla RNN | LSTM | GRU |
|---|---|---|---|
| States | \(\mathbf{h}\) | \(\mathbf{c}\) (long-term) + \(\mathbf{h}\) (short-term) | \(\mathbf{h}\) |
| Gates | none | forget, input, output | update, reset |
| Weight blocks | 1 | 4 | 3 |
| Params (\(d=128, H=256\), PyTorch) | 98,816 | 395,264 | 296,448 |
| Memory control | implicit | separate keep/write, output filtered | keep and write tied (\(1-z\), \(z\)) |
| Long-range gradient | vanishes | additive cell path | additive state path |
| Year | 1990 | 1997 (forget gate 2000) | 2014 |

!!! note "Which one should you start with? Two rules of thumb"
    - **Speed first:** start with a **GRU** (fewer parameters, faster, often as good); switch to LSTM if results are not good enough.
    - **Robustness first:** start with an **LSTM** as the robust default; switch to GRU when speed or parameter count matters.

    Both accept there is **no clear winner**. Large comparisons support that: Chung et al. (2014) found GRU and LSTM comparable and both far better than tanh RNNs; Jozefowicz et al. (2015) searched 10,000 architectures and found none consistently better than an LSTM with forget-bias 1, with the GRU ahead on some tasks; Greff et al. (2017) found that the **forget gate** and the **output activation** are the LSTM's most critical parts. Our own runs agree: on Penn Treebank the GRU was slightly ahead (119.5 vs 121.2), on POS tagging the LSTM was slightly ahead (91.3% vs 91.0% bidirectional), and both gaps are within seed noise.

## 6. Application: a next-word predictor

The project builds a **next-word predictor** (the feature behind phone keyboards: SwiftKey was one of the first to use an LSTM for it, and Gmail's Smart Compose does the same for phrases). It is a many-to-one model trained as a classifier over the vocabulary.

Every prefix of every sentence becomes one training example:

| Input (padded on the left) | Target |
|---|---|
| `0 0 0 hi` | my |
| `0 0 hi my` | name |
| `0 hi my name` | is |
| `hi my name is` | nitish |

1. `Tokenizer.fit_on_texts` builds the vocabulary, `texts_to_sequences` turns words into ids.
2. Generate all prefixes, then `pad_sequences(..., padding='pre')` so the **last** position always holds the most recent word (the LSTM's final state is read after it).
3. `Embedding(V, 100) → LSTM(150) → Dense(V, softmax)`, loss `sparse_categorical_crossentropy`.
4. Predict: feed the text so far, take the argmax (or sample), append, repeat.

This is the same task as the PTB language model, but trained on independent sentences rather than one long stream, so it can't use context across sentences. The TensorFlow tab below implements it; we ran it on the first 3,000 PTB sentences (60,570 prefix pairs, 5,815 words). It reaches 14% validation accuracy (the right next word is the top guess 1 time in 7), but validation loss is lowest at epoch 4–5 and rises after, while training accuracy keeps climbing: a 1.6M-parameter model **overfits** 3,000 sentences quickly. Greedy completions also fall into the most frequent token (PTB's `<unk>`): *the federal → reserve board 's unk unk …*. Real keyboards fix both with far more data, early stopping, and sampling or beam search instead of argmax.

## 7. Deep (stacked) RNNs

!!! question "Why needed?"
    One recurrent layer learns one level of features. Language is hierarchical: characters → words → phrases → sentences → document. In a movie review, a low layer can pick up word-level cues (*not*, *great*), a middle layer phrase- or sentence-level sentiment, and a top layer the overall verdict. Stacking layers gives the network that hierarchy, as stacking dense or convolutional layers does.

<figure markdown="span">
  ![Deep RNN](img/deep-rnn.svg){ width="640" }
  <figcaption>A 2-layer (stacked) RNN unrolled in time. The whole sequence of hidden states of layer 1 is the input sequence of layer 2. Each layer has its own weights, shared across time.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![A three-layer RNN](img/slides/c52-multilayer.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> A stacked RNN: the hidden states of layer i are the inputs to layer i+1. <span class="slide-src">LCS2 Lecture 5.2, slide 27 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

\[
\mathbf{h}^{(\ell)}_t = \operatorname{cell}^{(\ell)}\!\big(\mathbf{h}^{(\ell-1)}_t,\ \mathbf{h}^{(\ell)}_{t-1}\big), \qquad \mathbf{h}^{(0)}_t = \mathbf{x}_t
\]

In Keras every recurrent layer except the last needs `return_sequences=True`, so that it passes a vector **per time step** up, not just its final state:

```python
model = Sequential([
    Embedding(10000, 32),
    SimpleRNN(5, return_sequences=True),   # 5*32 + 5*5 + 5 = 190 params
    SimpleRNN(5),                          # 5*5 + 5*5 + 5 = 55 params (input is now 5-d)
    Dense(1, activation='sigmoid'),        # 6
])
```

The counts were checked in Keras: 320,000 (embedding), 190, 55, 6. The same pattern gives deep LSTMs and deep GRUs; in PyTorch it is `nn.LSTM(..., num_layers=2)`.

| When to stack | When not to |
|---|---|
| large data, complex hierarchical patterns (speech, translation, long documents) | small data: more layers overfit |
| GNMT used 8 LSTM layers; 2–4 is common | vanilla RNN cells: gradients must cross depth **and** time, so they vanish twice as fast. Stack LSTMs/GRUs. |

!!! failure "Drawback"
    More parameters and slower training, and the last layer's state at step \(t\) has still only seen the words up to \(t\).

## 8. Bidirectional RNNs

!!! question "Why needed?"
    Sometimes the words **after** a position decide its meaning:

    - *I love **Amazon**, it's a great website.* → **Amazon** is an organization.
    - *I love **Amazon**, it's a beautiful river.* → **Amazon** is a location.

    When the tagger reaches *Amazon*, a left-to-right RNN has seen only *I love*. The deciding word comes later.

<figure markdown="span">
  ![Bidirectional RNN](img/bidirectional-rnn.svg){ width="680" }
  <figcaption>A bidirectional RNN runs one RNN left → right and a second, separate RNN right → left, and joins their states at each position. The output for "Amazon" can now use "website".</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Bidirectional RNN equations and diagram](img/slides/c52-birnn.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> A bidirectional RNN concatenates a forward and a backward hidden state. <span class="slide-src">LCS2 Lecture 5.2, slide 25 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

\[
\overrightarrow{\mathbf{h}}_t = f\big(\overrightarrow{W}\mathbf{x}_t + \overrightarrow{U}\,\overrightarrow{\mathbf{h}}_{t-1}\big),\qquad
\overleftarrow{\mathbf{h}}_t = f\big(\overleftarrow{W}\mathbf{x}_t + \overleftarrow{U}\,\overleftarrow{\mathbf{h}}_{t+1}\big),\qquad
\hat{\mathbf{y}}_t = g\big(V[\overrightarrow{\mathbf{h}}_t; \overleftarrow{\mathbf{h}}_t] + \mathbf{b}\big)
\]

In Keras, wrap any recurrent layer: `Bidirectional(LSTM(64))`. The two directions have separate weights, so the count **doubles**: `Bidirectional(SimpleRNN(5))` on 32-d input has 380 parameters (2 × 190), a BiLSTM(5) 1,520 and a BiGRU(5) 1,170. The output size also doubles (concatenation), which doubles the next layer's input.

### Measured: POS tagging with and without the right context

Part-of-speech tagging is many-to-many: one tag per word, and the tag often depends on the next word (*that* as a determiner or a complementizer, *-ing* words). We trained taggers on 3,100 sentences of the NLTK Treebank sample (45 tags) and tested on 814 sentences (19,925 words, 1,332 of them never seen in training). Each model: 100-d embeddings, 128 hidden units per direction, 12 epochs, mean of 2 seeds.

| Model | Recurrent params | Test accuracy | Accuracy on unseen words |
|---|---|---|---|
| Baseline: most frequent tag per word | 0 | 87.5% | (unseen words get the most common tag) |
| RNN | 29,440 | 89.1% | 37.4% |
| GRU | 88,320 | 89.4% | 36.0% |
| LSTM | 117,760 | 89.6% | 39.1% |
| Bi-RNN | 58,880 | **90.8%** | 47.0% |
| Bi-GRU | 176,640 | **91.0%** | 47.4% |
| Bi-LSTM | 235,520 | **91.3%** | 49.2% |
| Bi-LSTM, 2 layers | 630,784 | **91.7%** | 55.7% |

What the table shows:

- **Direction matters more than the cell.** Adding the backward RNN gains 1.4–1.7 points for every cell (RNN 89.1 → 90.8, GRU 89.4 → 91.0, LSTM 89.6 → 91.3). Swapping a vanilla RNN for an LSTM gains only 0.5. Sentences are short here (25 words on average), so long-range memory matters less than seeing the next word.
- **The gain is biggest on unseen words** (37% → 49% for the LSTM). For a word never seen in training, the tag has to come from context, and the words to the **right** (*the \_\_\_ said* → noun) are often the best clue. A second BiLSTM layer helps most here (55.7%).
- **Honest caveats.** These numbers are far below the ~97% of published taggers: 3,100 training sentences is little data, and our models see each word only as an id, with no character or suffix features (*-ing*, *-ly*). The most-frequent-tag baseline already gets 87.5%, so most of the task is remembering each word's usual tag. The two seeds of one model differ by up to 0.9 points, so the gaps between cells of the same direction are within noise; the uni- vs bidirectional gap is not.

| Use a bidirectional RNN for | Do **not** use it for |
|---|---|
| NER, POS tagging, chunking | language modelling / text generation: the future words are what you predict |
| sentence classification (sentiment) | real-time speech recognition or streaming tagging: you must wait for the sentence to end (latency) |
| the **encoder** of a translation model | the **decoder** of a translation model |
| filling a time-series gap, protein structure | forecasting the future |

!!! failure "Drawback"
    Twice the parameters and compute, so more overfitting risk and slower training. It needs the **whole** input before producing any output, which rules out streaming. And every hidden state is still computed one step at a time.

## 9. Other fixes for vanishing gradients

Gating is one way to give the gradient a short, multiplicative-free path. There are others; they reappear in deep CNNs and Transformers:

| Idea | Equation | Where it is used |
|---|---|---|
| **Residual / skip connection** (He et al., 2016) | \(\mathbf{y} = F(\mathbf{x}) + \mathbf{x}\) | ResNet; every Transformer sub-layer |
| **Highway network** (Srivastava et al., 2015) | \(\mathbf{y} = T(\mathbf{x}) \odot F(\mathbf{x}) + (1 - T(\mathbf{x})) \odot \mathbf{x}\) | a gated skip, the LSTM idea applied across depth |
| **Dense connections** (Huang et al., 2017) | layer \(\ell\) gets \([\mathbf{x}_0; \mathbf{x}_1; \dots; \mathbf{x}_{\ell-1}]\) | DenseNet |
| **Gradient clipping** | rescale if \(\lVert\mathbf{g}\rVert > \tau\) | exploding gradients only |

The derivative of \(F(\mathbf{x}) + \mathbf{x}\) is \(F'(\mathbf{x}) + I\): the identity term keeps the gradient from vanishing, exactly as \(\operatorname{diag}(\mathbf{f})\) does along the LSTM cell.

<figure markdown="span" class="slide-fig">
  ![Vanishing gradients in deep feed-forward nets and residual connections](img/slides/c52-residual.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Vanishing gradients are not only an RNN problem: residual (skip) connections help very deep networks too. <span class="slide-src">LCS2 Lecture 5.2, slide 21 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

## 10. Where gated RNNs fall short, and what came next

From about 2013 to 2016, LSTMs were the state of the art for speech recognition, handwriting, machine translation (Google's GNMT, 2016) and language modelling. Two limits remained:

!!! failure "Drawback"
    - **Sequential computation:** step \(t\) needs step \(t-1\), so a sentence of \(n\) words takes \(n\) sequential steps. Training can't use GPU parallelism across time.
    - **Bottleneck:** in an encoder–decoder, the whole input sentence must fit into one final state vector, and the reduced, not removed, vanishing gradient still makes very long dependencies hard.

!!! success "What came next"
    **Seq2seq with attention** lets the decoder look back at every encoder state instead of one vector. That is the next post, *Seq2Seq, Bahdanau Attention & Teacher Forcing*. Attention alone, without recurrence, became the **Transformer** (2017), which trains in parallel. Recent **state-space models** such as Mamba bring back RNN-like linear-time recurrence with Transformer-scale training, so the ideas on this page are still alive.

## Code

=== "From scratch"

    A NumPy LSTM with a softmax output and full BPTT, checked against numerical gradients, then trained to remember the sign of the first of 10 inputs. Plus a GRU step function.

    ```python
    import numpy as np

    def sigmoid(z):
        return 1 / (1 + np.exp(-z))

    class LSTM:
        """One-layer LSTM + softmax output, trained with full BPTT (NumPy only)."""
        def __init__(self, d, h, k, seed=0):
            rng = np.random.default_rng(seed)
            s = 1 / np.sqrt(h)
            self.W = rng.uniform(-s, s, (4 * h, d + h))   # rows: [f; i; g(=c~); o]
            self.b = np.zeros(4 * h); self.b[:h] = 1.0     # forget-gate bias = 1 (Gers 2000 / Jozefowicz 2015)
            self.V = rng.uniform(-s, s, (k, h)); self.c_ = np.zeros(k)
            self.h = h

        def forward(self, xs, y):
            H = self.h; h = np.zeros(H); c = np.zeros(H); self.cache = []
            for x in xs:
                z = self.W @ np.concatenate([x, h]) + self.b
                f, i, g, o = sigmoid(z[:H]), sigmoid(z[H:2*H]), np.tanh(z[2*H:3*H]), sigmoid(z[3*H:])
                c_new = f * c + i * g
                h_new = o * np.tanh(c_new)
                self.cache.append((x, h, c, f, i, g, o, c_new))
                h, c = h_new, c_new
            logits = self.V @ h + self.c_
            p = np.exp(logits - logits.max()); p /= p.sum()
            self.p, self.hT, self.y = p, h, y
            return -np.log(p[y])

        def backward(self):
            H = self.h
            dlog = self.p.copy(); dlog[self.y] -= 1
            g = {'V': np.outer(dlog, self.hT), 'c_': dlog, 'W': np.zeros_like(self.W), 'b': np.zeros_like(self.b)}
            dh = self.V.T @ dlog; dc = np.zeros(H)
            for x, h_prev, c_prev, f, i, gg, o, c in reversed(self.cache):
                tc = np.tanh(c)
                do = dh * tc
                dc = dc + dh * o * (1 - tc ** 2)        # two routes into c_t
                df, di, dg = dc * c_prev, dc * gg, dc * i
                dz = np.concatenate([df * f * (1 - f), di * i * (1 - i), dg * (1 - gg ** 2), do * o * (1 - o)])
                g['W'] += np.outer(dz, np.concatenate([x, h_prev])); g['b'] += dz
                dxh = self.W.T @ dz
                dh = dxh[len(x):]                        # gradient to h_{t-1}
                dc = dc * f                              # the additive "highway": dc_{t-1} = dc_t * f_t
            return g

    def gru_step(x, h, Wz, Wr, Wh, bz, br, bh):
        """One GRU step (this post's convention: z = how much NEW to take; PyTorch/Cho et al. use 1 - z)."""
        xh = np.concatenate([x, h])
        z = sigmoid(Wz @ xh + bz)                                  # update gate
        r = sigmoid(Wr @ xh + br)                                  # reset gate
        h_tilde = np.tanh(Wh @ np.concatenate([x, r * h]) + bh)    # candidate
        return (1 - z) * h + z * h_tilde

    if __name__ == '__main__':
        rng = np.random.default_rng(1)
        d, H, k, T = 3, 4, 2, 6
        net = LSTM(d, H, k)
        xs = rng.normal(size=(T, d)); y = 1
        net.forward(xs, y); grads = net.backward()
        # gradient check on every parameter
        worst = 0
        for name in ('W', 'b', 'V', 'c_'):
            P = getattr(net, name); num = np.zeros_like(P)
            for idx in np.ndindex(P.shape):
                old = P[idx]
                P[idx] = old + 1e-5; lp = net.forward(xs, y)
                P[idx] = old - 1e-5; lm = net.forward(xs, y)
                P[idx] = old; num[idx] = (lp - lm) / 2e-5
            rel = np.abs(num - grads[name]).max() / (np.abs(num).max() + 1e-12)
            worst = max(worst, rel); print(f'{name:3s} max relative error {rel:.1e}')
        assert worst < 1e-6
        # tiny training run: remember the sign of the FIRST input over 10 steps
        net = LSTM(1, 8, 2, seed=0); lr = 0.5
        for step in range(3001):
            T = 10; xs = rng.normal(size=(T, 1)) * 0.1; y = int(rng.random() < 0.5); xs[0, 0] = 1.0 if y else -1.0
            loss = net.forward(xs, y); g = net.backward()
            for name in g:
                np.clip(g[name], -1, 1, out=g[name]); getattr(net, name)[...] -= lr * g[name]
            if step % 1000 == 0:
                acc = 0
                for _ in range(200):
                    xs = rng.normal(size=(T, 1)) * 0.1; y = int(rng.random() < 0.5); xs[0, 0] = 1.0 if y else -1.0
                    net.forward(xs, y); acc += net.p.argmax() == y
                print(f'step {step:4d}  accuracy on 200 fresh sequences: {acc / 200:.2f}')
    ```

    Output:

    ```text
    W   max relative error 2.5e-10
    b   max relative error 1.2e-10
    V   max relative error 8.9e-11
    c_  max relative error 1.2e-11
    step    0  accuracy on 200 fresh sequences: 0.50
    step 1000  accuracy on 200 fresh sequences: 1.00
    step 2000  accuracy on 200 fresh sequences: 1.00
    step 3000  accuracy on 200 fresh sequences: 1.00
    ```

=== "NLTK + PyTorch (BiLSTM tagger)"

    ```python
    """BiLSTM part-of-speech tagger on the NLTK Penn Treebank sample (NLTK + PyTorch)."""
    import random, nltk, torch, torch.nn as nn
    from nltk.corpus import treebank          # first time: nltk.download('treebank')
    torch.manual_seed(0); random.seed(0)

    sents = [[(w.lower(), t) for w, t in s if t != '-NONE-'] for s in treebank.tagged_sents()]
    random.shuffle(sents); train, test = sents[:3100], sents[3100:]
    words = ['<pad>', '<unk>'] + sorted({w for s in train for w, _ in s})
    tags = sorted({t for s in sents for _, t in s})
    w2i = {w: i for i, w in enumerate(words)}; t2i = {t: i for i, t in enumerate(tags)}

    def batch(ss):
        L = max(map(len, ss))
        X = torch.zeros(len(ss), L, dtype=torch.long); Y = torch.full((len(ss), L), -100)   # -100 = ignore (padding)
        for k, s in enumerate(ss):
            X[k, :len(s)] = torch.tensor([w2i.get(w, 1) for w, _ in s]); Y[k, :len(s)] = torch.tensor([t2i[t] for _, t in s])
        return X, Y

    class BiLSTMTagger(nn.Module):
        def __init__(s, E=100, H=128):
            super().__init__()
            s.emb = nn.Embedding(len(words), E, padding_idx=0)
            s.lstm = nn.LSTM(E, H, batch_first=True, bidirectional=True)   # bidirectional=False -> plain LSTM
            s.drop = nn.Dropout(0.3); s.out = nn.Linear(2 * H, len(tags))  # 2H: [forward; backward]
        def forward(s, x):
            h, _ = s.lstm(s.drop(s.emb(x)))           # h: B x T x 2H, one vector per word
            return s.out(s.drop(h))                   # a tag score vector for EVERY word (many-to-many)

    m = BiLSTMTagger(); opt = torch.optim.Adam(m.parameters(), 2e-3)
    for epoch in range(12):
        m.train(); random.shuffle(train)
        for i in range(0, len(train), 32):
            X, Y = batch(train[i:i + 32])
            loss = nn.functional.cross_entropy(m(X).reshape(-1, len(tags)), Y.reshape(-1))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 5); opt.step()
        m.eval(); X, Y = batch(test)
        with torch.no_grad(): P = m(X).argmax(-1)
        mask = Y != -100
        print(f'epoch {epoch + 1}: test accuracy {(P[mask] == Y[mask]).float().mean():.3f}')

    s = 'the company said it will buy the stock'.split()
    with torch.no_grad(): p = m(torch.tensor([[w2i.get(w, 1) for w in s]])).argmax(-1)[0]
    print(list(zip(s, [tags[k] for k in p])))
    ```

    Output (PyTorch 2.15, one CPU core, about 1 minute):

    ```text
    epoch 1: test accuracy ...
    epoch 12: test accuracy 0.917
    [('the', 'DT'), ('company', 'NN'), ('said', 'VBD'), ('it', 'PRP'), ('will', 'MD'), ('buy', 'VB'), ('the', 'DT'), ('stock', 'NN')]
    ```

=== "PyTorch (language model)"

    The model behind the Penn Treebank table. Change `CELL` to compare cells.

    ```python
    """Word-level LSTM / GRU language model on Penn Treebank (PyTorch).
    Expects ptb.train.txt / ptb.valid.txt / ptb.test.txt (Mikolov version) in DATA."""
    import math, sys, torch, torch.nn as nn
    DATA = sys.argv[1] if len(sys.argv) > 1 else '.'
    CELL = sys.argv[2] if len(sys.argv) > 2 else 'lstm'        # 'rnn' | 'lstm' | 'gru'
    EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    MAX_BATCHES = int(sys.argv[4]) if len(sys.argv) > 4 else None   # for a quick smoke test

    def read(split): return open(f'{DATA}/ptb.{split}.txt').read().replace('\n', ' <eos> ').split()
    train, valid, test = read('train'), read('valid'), read('test')
    vocab = sorted(set(train)); w2i = {w: i for i, w in enumerate(vocab)}; V = len(vocab)
    ids = lambda t: torch.tensor([w2i[w] for w in t])
    def batchify(d, B): n = len(d) // B; return d[:n * B].view(B, n)
    tr, va, te = batchify(ids(train), 32), batchify(ids(valid), 10), batchify(ids(test), 10)

    class LM(nn.Module):
        def __init__(s, E=128, H=256):
            super().__init__()
            s.emb = nn.Embedding(V, E)
            s.rnn = {'rnn': nn.RNN, 'lstm': nn.LSTM, 'gru': nn.GRU}[CELL](E, H, batch_first=True)
            s.drop = nn.Dropout(0.3); s.out = nn.Linear(H, V)
        def forward(s, x, state=None):
            o, state = s.rnn(s.drop(s.emb(x)), state)
            return s.out(s.drop(o)), state

    def detach(state):   # LSTM state is a tuple (h, c); RNN/GRU state is one tensor
        return tuple(t.detach() for t in state) if isinstance(state, tuple) else state.detach()

    def perplexity(m, d, bptt=35):
        m.eval(); state, tot, n = None, 0.0, 0
        with torch.no_grad():
            for i in range(0, d.size(1) - 1, bptt):
                x, y = d[:, i:i + bptt], d[:, i + 1:i + 1 + bptt]; x = x[:, :y.size(1)]
                logits, state = m(x, state)
                tot += nn.functional.cross_entropy(logits.reshape(-1, V), y.reshape(-1), reduction='sum').item(); n += y.numel()
        m.train(); return math.exp(tot / n)

    torch.manual_seed(0)
    m = LM(); opt = torch.optim.Adam(m.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=0)
    print(CELL, 'parameters:', sum(p.numel() for p in m.parameters()))
    best = float('inf')
    for ep in range(EPOCHS):
        state = None
        for b, i in enumerate(range(0, tr.size(1) - 1, 35)):     # truncated BPTT, 35 steps
            if MAX_BATCHES and b >= MAX_BATCHES: break
            x, y = tr[:, i:i + 35], tr[:, i + 1:i + 36]; x = x[:, :y.size(1)]
            state = detach(state) if state is not None else None
            logits, state = m(x, state)
            loss = nn.functional.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 0.5); opt.step()
        v = perplexity(m, va); sched.step(v); print(f'epoch {ep + 1}: valid ppl {v:.1f}')
        if v < best: best = v; torch.save(m.state_dict(), f'{CELL}.pt')
    m.load_state_dict(torch.load(f'{CELL}.pt')); print('test ppl', round(perplexity(m, te), 1))
    ```

    This exact script was smoke-tested (1 epoch, 30 batches: `lstm parameters: 4245264`, valid perplexity 888.8). The full 12-epoch runs in the table used the same model, data pipeline and settings; each took about 50 minutes on 2 CPU threads:

    ```text
    python pytorch_lstm_lm.py ./ptb lstm 12   # ... epoch 12: valid ppl 128.8 / test ppl 121.2
    python pytorch_lstm_lm.py ./ptb gru 12    # ... epoch 12: valid ppl 126.9 / test ppl 119.5
    ```

=== "TensorFlow (next-word predictor)"

    ```python
    """Next-word predictor with an LSTM (Keras), step by step:
    every prefix of every sentence becomes one training example."""
    import sys, numpy as np, tensorflow as tf
    from tensorflow.keras import layers, Sequential, Input
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    text = open(sys.argv[1]).read() if len(sys.argv) > 1 else """Hi my name is Nitish
    I teach deep learning on YouTube
    deep learning is fun"""
    LINES = int(sys.argv[2]) if len(sys.argv) > 2 else None
    sentences = [s for s in text.lower().split('\n') if s.strip()][:LINES]

    tok = Tokenizer(oov_token='<unk>'); tok.fit_on_texts(sentences)
    V = len(tok.word_index) + 1                       # +1: index 0 is padding

    # "hi my name is nitish" -> [hi]->my, [hi my]->name, [hi my name]->is, ...
    seqs = []
    for s in sentences:
        ids = tok.texts_to_sequences([s])[0]
        for k in range(2, len(ids) + 1): seqs.append(ids[:k])
    maxlen = min(max(len(s) for s in seqs), 30)
    seqs = pad_sequences(seqs, maxlen=maxlen, padding='pre', truncating='pre')
    X, y = seqs[:, :-1], seqs[:, -1]
    print(f'{len(sentences)} sentences -> {len(X)} (prefix, next word) pairs, vocab {V}, input length {maxlen - 1}')

    model = Sequential([
        Input((maxlen - 1,)),
        layers.Embedding(V, 100),
        layers.LSTM(150),                            # swap in layers.GRU(150) to compare
        layers.Dense(V, activation='softmax'),
    ])
    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    model.summary()
    model.fit(X, y, epochs=int(sys.argv[3]) if len(sys.argv) > 3 else 30, batch_size=128, validation_split=0.1, verbose=2)

    def complete(seed, n=8):
        for _ in range(n):
            ids = pad_sequences(tok.texts_to_sequences([seed]), maxlen=maxlen - 1, padding='pre')
            nxt = int(model.predict(ids, verbose=0).argmax())
            seed += ' ' + tok.index_word.get(nxt, '?')
        return seed
    for s in ('the company said', 'stock prices', 'the federal'): print('>>', complete(s))

    # Deep (stacked) and bidirectional variants
    deep = Sequential([Input((maxlen - 1,)), layers.Embedding(V, 100),
                       layers.LSTM(150, return_sequences=True),   # pass the WHOLE sequence up
                       layers.LSTM(150), layers.Dense(V, activation='softmax')])
    bi = Sequential([Input((maxlen - 1,)), layers.Embedding(V, 100),
                     layers.Bidirectional(layers.LSTM(150)), layers.Dense(V, activation='softmax')])
    print('stacked LSTM params:', deep.count_params(), '| BiLSTM params:', bi.count_params())
    ```

    Run with TensorFlow 2.22 on the first 3,000 PTB sentences, 15 epochs (about 8 minutes on one CPU core):

    ```text
    3000 sentences -> 60570 (prefix, next word) pairs, vocab 5815, input length 29
    Epoch 5/15  - accuracy: 0.1419 - loss: 5.7300 - val_accuracy: 0.1286 - val_loss: 6.4918
    Epoch 15/15 - accuracy: 0.2119 - loss: 4.4418 - val_accuracy: 0.1410 - val_loss: 7.0013
    >> the company said the unk unk unk unk unk unk unk
    >> stock prices said it is not unk the unk unk
    >> the federal reserve board 's unk unk unk unk unk
    stacked LSTM params: 1790765 | BiLSTM params: 2633015
    ```

    Validation loss rises after epoch 5 (overfitting); add `EarlyStopping(patience=2, restore_best_weights=True)` for real use. A BiLSTM over the **prefix** is allowed here, because the word to predict is not part of the input.

## Exam-style questions

??? question "Q1. Count the parameters of `LSTM(64)`, `GRU(64)` and `Bidirectional(LSTM(64))` on 100-d word embeddings (Keras)."
    LSTM: \(4(Hd + H^2 + H) = 4(64 \cdot 100 + 64^2 + 64) = 4 \times 10{,}560 = \mathbf{42{,}240}\).

    GRU (Keras default `reset_after=True`, two biases): \(3(6{,}400 + 4{,}096 + 2 \cdot 64) = 3 \times 10{,}624 = \mathbf{31{,}872}\). With the original GRU (one bias) it would be \(3 \times 10{,}560 = 31{,}680\).

    BiLSTM: two independent LSTMs, \(2 \times 42{,}240 = \mathbf{84{,}480}\), and its output is 128-d.

??? question "Q2. A one-unit LSTM has \(c_{t-1} = 1.5\), \(f_t = 0.8\), \(i_t = 0.4\), \(\tilde{c}_t = 0.5\), \(o_t = 0.9\). Find \(c_t\) and \(h_t\)."
    \(c_t = f_t c_{t-1} + i_t \tilde{c}_t = 0.8 \times 1.5 + 0.4 \times 0.5 = 1.2 + 0.2 = \mathbf{1.4}\).

    \(h_t = o_t \tanh(c_t) = 0.9 \times \tanh(1.4) = 0.9 \times 0.885 = \mathbf{0.797}\).

    Note \(h_t\) is bounded in \((-1, 1)\) but \(c_t\) is not: the cell can accumulate values above 1.

??? question "Q3. Explain why an LSTM suffers less from vanishing gradients than a vanilla RNN. Does it remove the problem?"
    Vanilla RNN: \(\partial \mathbf{h}_t / \partial \mathbf{h}_{t-1} = \operatorname{diag}(1 - \mathbf{h}_t^2) W_h\). Going back \(k\) steps multiplies \(k\) such matrices, so the gradient scales roughly like \((\gamma \sigma_{\max})^k\) and vanishes (or explodes) exponentially.

    LSTM: \(\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t\), so along the cell path \(\partial \mathbf{c}_t / \partial \mathbf{c}_{t-1} = \operatorname{diag}(\mathbf{f}_t)\) plus indirect terms. There is no weight matrix and no tanh slope on this path, and the forget gate is **learned**: where information must be kept, the network sets \(\mathbf{f} \approx 1\) and the gradient passes back almost unchanged (the constant error carousel).

    It does **not** remove the problem: the indirect terms through \(\mathbf{h}_{t-1}\) behave like a vanilla RNN, and a product of forget gates below 1 still decays (0.9 per step leaves 0.5% after 50 steps). It **reduces** it, and the model must learn to use it.

??? question "Q4. A trained LSTM unit has an average forget gate of 0.97. How much of its gradient survives 30 steps along the cell path? What is its memory half-life?"
    \(0.97^{30} = \mathbf{0.40}\), so 40% survives. For a vanilla RNN factor of, say, 0.7 per step it would be \(0.7^{30} = 2 \times 10^{-5}\).

    Half-life: \(0.97^n = 0.5 \Rightarrow n = \ln 0.5 / \ln 0.97 = \mathbf{22.8}\) steps.

??? question "Q5. Show that the GRU is (almost) an LSTM with tied gates."
    Start from the LSTM and make three changes:

    1. Tie the forget and input gates: \(\mathbf{f}_t = 1 - \mathbf{z}_t\), \(\mathbf{i}_t = \mathbf{z}_t\). Then \(\mathbf{c}_t = (1 - \mathbf{z}_t) \odot \mathbf{c}_{t-1} + \mathbf{z}_t \odot \tilde{\mathbf{c}}_t\): the GRU update.
    2. Drop the output gate (\(\mathbf{o}_t = 1\)) and the tanh on the output, so the hidden state **is** the cell state: one state \(\mathbf{h}_t\).
    3. Add a reset gate inside the candidate: \(\tilde{\mathbf{h}}_t = \tanh(W[\mathbf{r}_t \odot \mathbf{h}_{t-1}; \mathbf{x}_t])\).

    Result: 3 weight blocks instead of 4. The price: the GRU can't write new content without erasing the same amount of old content, and can't hide part of its memory from the output.

??? question "Q6. Why can a bidirectional RNN be used for NER but not as a language model?"
    A language model estimates \(P(w_t \mid w_1, \dots, w_{t-1})\). A backward RNN's state at \(t\) has read \(w_{t+1}, \dots, w_n\), which includes the very words to be predicted; training would "cheat" by copying them and the model would be useless for generation, where the future doesn't exist yet.

    In NER, the whole sentence is given and only the **labels** are predicted, so using the right context is legitimate (*Amazon … website* vs *Amazon … river*).

??? question "Q7. Give the parameter count of each layer: `Embedding(5000, 64)`, `LSTM(32, return_sequences=True)`, `LSTM(16)`, `Dense(1)`. Why is `return_sequences=True` needed?"
    | Layer | Calculation | Params |
    |---|---|---|
    | Embedding | \(5000 \times 64\) | 320,000 |
    | LSTM(32), input 64 | \(4(32 \cdot 64 + 32^2 + 32) = 4 \times 3{,}104\) | 12,416 |
    | LSTM(16), input 32 | \(4(16 \cdot 32 + 16^2 + 16) = 4 \times 784\) | 3,136 |
    | Dense(1), input 16 | \(16 + 1\) | 17 |

    The second LSTM needs a **sequence** as input. Without `return_sequences=True` the first LSTM returns only its last state (a single 32-d vector), and the second layer would have nothing to recur over.

??? question "Q8. Why are the gates sigmoids, the candidate a tanh, and why is \(\tanh\) applied to \(\mathbf{c}_t\) before the output gate?"
    - **Gates (sigmoid, 0 to 1):** they are multiplied element-wise as filters: 0 = block, 1 = pass.
    - **Candidate (tanh, −1 to 1):** new content must be able to **increase or decrease** cell values, and be bounded so one step can't blow up the cell.
    - **\(\tanh(\mathbf{c}_t)\):** the cell is a running sum and can grow beyond ±1. Squashing it keeps \(\mathbf{h}_t\) in \((-1, 1)\), which keeps the next step's pre-activations (and the output layer) well scaled. Greff et al. (2017) found removing this output activation hurts performance considerably.

??? question "Q9. Why initialize the forget-gate bias to 1? Compare the memory kept after 10 steps at the start of training."
    With bias 0 and small weights, \(f \approx \sigma(0) = 0.5\): after 10 steps only \(0.5^{10} = 0.001\) of the cell (and of the gradient along it) remains, so early training behaves like a vanilla RNN and may never discover long dependencies.

    With bias 1, \(f \approx \sigma(1) = 0.731\): \(0.731^{10} = 0.044\), 45× more. The model starts by remembering and learns to forget where needed (Gers et al., 2000; Jozefowicz et al., 2015).

??? question "Q10. For sentence-level sentiment with a BiLSTM, which hidden states should go into the classifier?"
    The forward LSTM has read the whole sentence at its **last** step, \(\overrightarrow{\mathbf{h}}_n\); the backward LSTM has read it at its **first** step, \(\overleftarrow{\mathbf{h}}_1\). Concatenate those two: \([\overrightarrow{\mathbf{h}}_n; \overleftarrow{\mathbf{h}}_1]\). (This is what Keras `Bidirectional(LSTM(...))` returns with `return_sequences=False`.)

    Taking \([\overrightarrow{\mathbf{h}}_n; \overleftarrow{\mathbf{h}}_n]\) would be a mistake: the backward state at \(n\) has seen only the last word. Alternatives: mean- or max-pool all the per-position states.

## Further learning

<a class="video-card" href="https://www.youtube.com/watch?v=dn4_S_mDXSQ">
  <img src="https://img.youtube.com/vi/dn4_S_mDXSQ/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LLMs | Neural Language Models: LSTMs and GRUs | Lec 5.2</span>
    <span class="video-card__meta">LCS2, IIT Delhi (Prof. Tanmoy Chakraborty) · YouTube</span>
    <span class="video-card__text">RNNs for POS tagging and classification, the vanishing-gradient problem, LSTM equations and why the cell state helps, residual/dense/highway connections, the GRU, bidirectional and multi-layer RNNs, and where RNNs went after 2015.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=z7IPBg6MyrU">
  <img src="https://img.youtube.com/vi/z7IPBg6MyrU/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LSTM | Long Short Term Memory | Part 1 | The What? | CampusX</span>
    <span class="video-card__meta">CampusX · YouTube (Hindi)</span>
    <span class="video-card__text">Why an RNN needs separate short- and long-term memory, told through the King Vikram story and the Ankit/Nitish pronoun example; the LSTM seen as a box with three inputs, two outputs and three gates.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=Akv3poqqwI4">
  <img src="https://img.youtube.com/vi/Akv3poqqwI4/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LSTM Architecture | Part 2 | The How? | CampusX</span>
    <span class="video-card__meta">CampusX · YouTube (Hindi)</span>
    <span class="video-card__text">The cell-state and hidden-state lines, pointwise operations, and the forget gate, candidate, input gate and output gate one by one, with shapes for 3 hidden units.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=fiqo6uPCJVI">
  <img src="https://img.youtube.com/vi/fiqo6uPCJVI/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LSTM | Part 3 | Next Word Predictor Using | CampusX</span>
    <span class="video-card__meta">CampusX · YouTube</span>
    <span class="video-card__text">A next-word predictor project: building prefix training pairs, Keras Tokenizer and padding, an Embedding + LSTM + softmax model. Section 6 and the TensorFlow tab follow it.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=QQfZAoNGQmE">
  <img src="https://img.youtube.com/vi/QQfZAoNGQmE/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">Gated Recurrent Unit | Deep Learning | GRU | CampusX</span>
    <span class="video-card__meta">CampusX · YouTube (Hindi)</span>
    <span class="video-card__text">The GRU's reset and update gates and candidate state, with a 4-aspect story vector (power, conflict, tragedy, revenge), parameter shapes, and a GRU vs LSTM comparison.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=mlDkTrlLaio">
  <img src="https://img.youtube.com/vi/mlDkTrlLaio/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">Deep RNNs | Stacked RNNs | Stacked LSTMs | Stacked GRUs | CampusX</span>
    <span class="video-card__meta">CampusX · YouTube (Hindi)</span>
    <span class="video-card__text">Why stack recurrent layers (hierarchical features in a review), return_sequences in Keras, deep LSTMs and GRUs, and when stacking is not worth it.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=k2NSm3MNdYg">
  <img src="https://img.youtube.com/vi/k2NSm3MNdYg/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">Bidirectional RNN | BiLSTM | Bidirectional LSTM | Bidirectional GRU</span>
    <span class="video-card__meta">CampusX · YouTube (Hindi)</span>
    <span class="video-card__text">The Amazon NER example, forward and backward equations, the Keras Bidirectional wrapper and its doubled parameter count, applications and drawbacks.</span>
  </span>
</a>

## References

1. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.
2. Gers, F. A., Schmidhuber, J., & Cummins, F. (2000). Learning to forget: continual prediction with LSTM. *Neural Computation*, 12(10).
3. Cho, K., et al. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. *EMNLP*.
4. Chung, J., Gulcehre, C., Cho, K., & Bengio, Y. (2014). Empirical evaluation of gated recurrent neural networks on sequence modeling. arXiv:1412.3555.
5. Jozefowicz, R., Zaremba, W., & Sutskever, I. (2015). An empirical exploration of recurrent network architectures. *ICML*.
6. Greff, K., et al. (2017). LSTM: a search space odyssey. *IEEE TNNLS*, 28(10).
7. Schuster, M., & Paliwal, K. K. (1997). Bidirectional recurrent neural networks. *IEEE Trans. Signal Processing*, 45(11).
8. Graves, A., Mohamed, A., & Hinton, G. (2013). Speech recognition with deep recurrent neural networks. *ICASSP*.
9. Zaremba, W., Sutskever, I., & Vinyals, O. (2014). Recurrent neural network regularization. arXiv:1409.2329.
10. Pascanu, R., Mikolov, T., & Bengio, Y. (2013). On the difficulty of training recurrent neural networks. *ICML*.
11. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR*.
12. Srivastava, R. K., Greff, K., & Schmidhuber, J. (2015). Highway networks. arXiv:1505.00387.
13. Huang, G., Liu, Z., van der Maaten, L., & Weinberger, K. Q. (2017). Densely connected convolutional networks. *CVPR*.
14. Wu, Y., et al. (2016). Google's neural machine translation system. arXiv:1609.08144.
15. Gu, A., & Dao, T. (2023). Mamba: linear-time sequence modeling with selective state spaces. arXiv:2312.00752.
16. Jurafsky, D., & Martin, J. H. *Speech and Language Processing* (3rd ed. draft), chapter on RNNs and LSTMs.
17. Olah, C. (2015). *Understanding LSTM Networks*. colah.github.io.
18. Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. *Dive into Deep Learning*, chapter "Modern Recurrent Neural Networks" (d2l.ai).
19. LCS2, IIT Delhi. *Large Language Models* course slides, lecture 5.2 (lcs2-iitd.github.io).
20. PyTorch docs: `torch.nn.LSTM`, `torch.nn.GRU`. Keras docs: `LSTM`, `GRU`, `Bidirectional`.
