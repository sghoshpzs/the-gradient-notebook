---
title: "Neural Language Models: Fixed-Window, RNNs & BPTT"
status: deep
description: "Neural language models explained: the fixed-window model, recurrent neural networks, backpropagation through time (BPTT) and why gradients vanish."
---

An n-gram model predicts the next word by **counting**, so it breaks on anything it has never seen. A **neural language model** predicts the next word with a **neural network over word embeddings**, so similar words share what they learn. This post follows that step through two designs:

- the **fixed-window** neural LM (Bengio et al., 2003): an MLP over the last few words
- the **recurrent neural network** (RNN) LM (Mikolov et al., 2010): one cell reused at every word, carrying a memory

It then covers how an RNN is trained (**cross-entropy**, **teacher forcing**, **backpropagation through time**), and why it **forgets** long-range context (**vanishing and exploding gradients**). That forgetting is what the LSTM fixes.

!!! abstract "Syllabus"
    **LLMs, Unit 1:** Neural LMs; teacher forcing. **Speech & NLP, Unit 1:** Language modelling.

    **Prerequisites:** [n-gram language models and perplexity](../language-models/ngram-language-models.md), [word embeddings](../embeddings/word2vec.md), softmax and cross-entropy, backpropagation and the chain rule.

!!! info "The experiments on this page"
    All language models were trained for this post on the **Penn Treebank** (PTB) in Mikolov's standard version: 930k training words, 74k validation, 82k test, vocabulary \(V = 10{,}000\) (rarer words are already `<unk>`). It is the classic benchmark for RNN language models, so our numbers can be checked against published ones. (The [n-gram post](../language-models/ngram-language-models.md) used text8, so its perplexities are not comparable; we re-ran the n-gram baselines on PTB below.) Every neural model has 128-d embeddings and 256 hidden units and trained on 4 CPU cores.

## Where we left off: the limits of counting

The n-gram models from the previous chapter, re-trained on PTB:

| Model (PTB test set) | Perplexity ↓ |
|---|---|
| Unigram | 639 |
| Bigram, add-one | 824 |
| Bigram, Kneser–Ney | 186 |
| Trigram, Kneser–Ney | 154 |

Three problems remain, however good the smoothing:

!!! failure "What counting can't fix"
    - **Sparsity:** 19% of the test bigrams and 58% of the test trigrams never occur in the 930k training words. Their probability is guessed by smoothing.
    - **No similarity:** seeing *the cat sat* many times teaches nothing about *the dog sat*. To a count table, *cat* and *dog* are just different strings.
    - **Size:** the table grows with every new n-gram, and a longer context makes all three problems worse.

Word embeddings already solve the similarity problem: similar words have similar vectors. A neural LM feeds those vectors into a network that outputs the next-word distribution.

## How neural language models evolved

```mermaid
flowchart TD
    A["n-gram LM<br/>(counting)"] -- "sparse; no notion of similar words" --> B["Fixed-window neural LM<br/>Bengio 2003"]
    B -- "window is fixed; W grows with it; no weight sharing across positions" --> C["RNN LM<br/>Mikolov 2010"]
    C -- "vanishing gradients: forgets long-range context" --> D["LSTM / GRU"]
    D -- "still sequential; one vector bottleneck" --> E["Attention, Transformers"]
```

## 1. Sequential data, and why a plain ANN struggles

So far we have met two kinds of network: the **ANN** (a multilayer perceptron), used on tabular data, and the **CNN**, used on grid data like images. Neither is built for **sequential data**, where order carries meaning:

| Sequential data | Why order matters |
|---|---|
| Text: *hey my name is Nitish* | each word is read in the context of the ones before it |
| Time series (sales by year) | the future depends on the past |
| Audio (a waveform) | samples only make sense in order |
| DNA (A, C, G, T…) | the order of bases is the information |

!!! question "Why not just feed a sentence into an ANN?"
    Turn each word into a one-hot vector and concatenate them. With a vocabulary of 12 words:

    - *hey my name is Nitish* (5 words) → 60 inputs
    - a 3-word sentence → 36 inputs; a 4-word sentence → 48 inputs

    An ANN has a **fixed** input layer, so this fails straight away.

**Zero padding** is the obvious patch: pad every sentence to the longest one. It doesn't really fix anything:

| Problem | With a 10,000-word vocabulary and 100-word sentences |
|---|---|
| **Wasted computation** | 100 × 10,000 = **1,000,000 inputs**. A first layer of just 10 units already has 10 million weights, mostly multiplying zeros. |
| **Breaks at prediction time** | a 200-word review arrives, and the input layer has no room for it |
| **Order is lost** | all words enter at once. The network has no notion of "before" and "after", and what it learns about a word in slot 3 doesn't transfer to slot 7. |

The fix is a network that reads **one word at a time** and keeps a **memory** of what it has read. Before that, there is a simpler neural model that sidesteps the variable length by looking at only the last few words.

## 2. The fixed-window neural language model

!!! question "Why needed?"
    Keep the n-gram idea of a short window, but replace the count table with a neural network over **embeddings**. Similar words get similar vectors, so there are no zero counts, and knowledge about *cat* transfers to *dog*.

To predict the blank in *as the proctor started the clock, the students opened their \_\_\_*, keep the last \(n = 4\) words and discard the rest:

\[
\begin{aligned}
\mathbf{e} &= [\mathbf{e}_1; \mathbf{e}_2; \mathbf{e}_3; \mathbf{e}_4] &&\text{concatenated embeddings of } \textit{the students opened their} \\
\mathbf{h} &= \tanh(W\mathbf{e} + \mathbf{b}_1) &&\text{hidden layer} \\
\hat{\mathbf{y}} &= \operatorname{softmax}(U\mathbf{h} + \mathbf{b}_2) \in \mathbb{R}^{|V|} &&\text{distribution over the next word}
\end{aligned}
\]

With 4-d embeddings, \(\mathbf{e}\) has 16 numbers. If \(W\) is \(8 \times 16\), then \(\mathbf{h}\) has 8, and \(U\) (\(|V| \times 8\)) projects it to one score per vocabulary word. Softmax turns the scores into probabilities, and we pick or sample the next word, hopefully *books* or *laptops*.

!!! success "What it fixes over n-grams"
    - **No sparsity:** every window gets a smooth, non-zero probability. Nothing is counted, so there is no giant count table to store.
    - **Similar words share strength:** *the dog sat* benefits from training on *the cat sat*, because the embeddings are close.
    - **Unknown words** are handled systematically, through an embedding.

One can view this as a 1-D convolution: a "kernel" \(W\) slides along the sentence and sees a patch of 4 words at a time.

### Three problems with a fixed window

<figure markdown="span">
  ![Fixed window vs RNN weights](img/fixed-window-vs-rnn.svg){ width="760" }
  <figcaption>Left: in the fixed-window model each slot has its own block of W, so a word is handled differently depending on where it sits. Right: an RNN applies one shared W<sub>e</sub> to every word.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![A fixed-window neural language model](img/slides/c51-fixed-window.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> A fixed-window neural LM (Bengio et al., 2003): no sparsity problem, but the window is small and positions do not share weights. <span class="slide-src">LCS2 Lecture 5.1, slide 9 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

1. **The window is a hyperparameter.** It must be tuned, and no window is "the whole context".
2. **\(W\) grows with the window.** \(W\) has \(n \cdot d \cdot d_h\) weights, so doubling the window doubles \(W\).
3. **No sharing across positions.** Split \(W\) into one block per slot: \(W\mathbf{e} = W^{(1)}\mathbf{e}_1 + W^{(2)}\mathbf{e}_2 + W^{(3)}\mathbf{e}_3 + W^{(4)}\mathbf{e}_4\). Each word only meets its own block, so the model learns four separate functions. What it learns about *students* in slot 2 doesn't help when *students* is in slot 3.

??? example "A 4 × 4 example of problem 3"
    Take 1-d embeddings \(e_1, \dots, e_4\) for the four words, and

    \[
    W = \begin{bmatrix} 4 & 3 & 1 & 5 \\ 7 & 4 & 3 & 2 \\ 1 & 2 & 7 & 5 \\ 1 & 1 & 2 & 5 \end{bmatrix},
    \qquad
    [e_1\; e_2\; e_3\; e_4]\,W = \begin{bmatrix} 4e_1 + 7e_2 + e_3 + e_4 \\ 3e_1 + 4e_2 + 2e_3 + e_4 \\ e_1 + 3e_2 + 7e_3 + 2e_4 \\ 5e_1 + 2e_2 + 5e_3 + 5e_4 \end{bmatrix}^{\!\top}
    \]

    \(e_1\) is only ever multiplied by row 1 of \(W\), \(e_2\) only by row 2, and so on. The gradient for row 1 depends only on the word in slot 1. There is no "message passing" between positions, and no symmetry in how the inputs are processed.

We trained the model on PTB with windows of 2, 4 and 8 words:

| Window \(n\) | Size of \(W\) | Total parameters | PTB test perplexity ↓ |
|---|---|---|---|
| 2 | 256 × 256 = 65,536 | 3,915,792 | 177.7 |
| 4 | 256 × 512 = 131,072 | 3,981,328 | 177.7 |
| 8 | 256 × 1,024 = 262,144 | 4,112,400 | 184.4 |
| *Trigram KN (for reference)* | | | *154* |

There are two surprises here:

- **Most parameters aren't in \(W\).** The embedding table and the output layer hold about 3.85 million (\(10{,}000 \times 128 + 256 \times 10{,}001\)). \(W\) is the small part, but it's the part that grows with \(n\).
- **A longer window didn't help.** Windows 2 and 4 both scored 177.7. Window 8 was worse (184.4) with 4× the \(W\): each extra slot has its own weights to learn from scratch, and with the same training budget they didn't pay off.

None of our fixed-window models beat the Kneser–Ney trigram (154) on its own. Bengio et al. (2003) also got their best results by mixing the neural model with a trigram model.

!!! failure "Drawback"
    Context is capped at \(n\) words, and every extra word costs a new block of weights that learns nothing from the others.

!!! success "What came next"
    Use **one** set of weights and apply it **once per word**, carrying a running summary forward. That is the recurrent neural network.

## 3. The recurrent neural network

!!! question "Why needed?"
    An RNN reads a sequence of any length with a fixed number of weights, uses the same weights for every position, and keeps a **hidden state** that summarizes everything read so far.

### Data goes in one time step at a time

Take a toy sentiment task with a 5-word vocabulary (*movie, was, good, bad, not*), each word one-hot encoded. The review *movie was good* becomes a \(3 \times 5\) matrix: **(time steps, input features)**. In Keras a batch has shape **(batch size, time steps, input features)**.

At time \(t = 1\) the network sees *movie*, at \(t = 2\) *was*, at \(t = 3\) *good*. It doesn't receive the whole review at once.

### The architecture

An RNN looks like an ANN with an input, a hidden and an output layer, with two differences:

1. **Inputs arrive one step at a time**, not all at once.
2. **The hidden layer feeds back into itself.** Its output at step \(t-1\) becomes an extra input at step \(t\). This feedback loop is the **state**, and it is what makes the network *recurrent*.

\[
\boxed{\;\mathbf{h}_t = \tanh\!\big(W_h\,\mathbf{h}_{t-1} + W_e\,\mathbf{x}_t + \mathbf{b}\big), \qquad \hat{\mathbf{y}}_t = \operatorname{softmax}\!\big(U\,\mathbf{h}_t + \mathbf{c}\big)\;}
\]

- \(\mathbf{x}_t\) is the input at step \(t\) (a one-hot vector or an embedding). In an LM, \(W_e\mathbf{x}_t\) is just an **embedding lookup**.
- \(\mathbf{h}_0 = \mathbf{0}\), since nothing has been read before the first word.
- \(\hat{\mathbf{y}}_t\) can be read at every step (language modelling) or only at the last step (sentiment). For a binary label the output is a **sigmoid**, for several classes a softmax, and for regression a linear unit.

**Unrolling** the loop in time shows what really happens: the same cell, copied once per word.

<figure markdown="span">
  ![RNN folded and unrolled](img/rnn-unrolled.svg){ width="760" }
  <figcaption>An RNN language model reading <i>the students opened their</i>. At every step it predicts the next word and pays a cross-entropy loss J<sub>t</sub>. All copies share W<sub>e</sub>, W<sub>h</sub> and U: this is weight sharing.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![RNN core idea: apply the same weights W repeatedly](img/slides/c51-rnn-core.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> The core idea of an RNN: apply the same weights W at every step. <span class="slide-src">LCS2 Lecture 5.1, slide 10 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

### Inside the box: it is still a neural network

The box labelled "RNN cell" hides an ordinary **layer of neurons**. The *tanh* and the *softmax* in the equation are not the network: they are the **activation functions** of two layers of neurons, exactly as in an ANN.

<figure markdown="span">
  ![RNN drawn neuron by neuron](img/rnn-neurons.svg){ width="720" }
  <figcaption>(a) The same RNN drawn as neurons: 3 input neurons, a hidden layer of 2 tanh neurons and 1 sigmoid output neuron. Orange lines are W<sub>e</sub>, green lines are W<sub>out</sub>, and the blue lines (W<sub>h</sub>) are the only new part: they feed the hidden layer's own values from the previous step back in. (b) Unrolled over <i>cat mat rat</i>, with the hidden values computed in the forward-pass example below.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![A simple RNN language model on the students opened their](img/slides/c51-rnn-lm.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> A simple RNN language model, with every equation labelled. <span class="slide-src">LCS2 Lecture 5.1, slide 11 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

Each hidden neuron \(j\) does what any neuron does, a weighted sum followed by an activation. The only difference from an ANN is the second sum, over the hidden layer's own previous outputs:

\[
h_{t,j} = \tanh\Big(\underbrace{\textstyle\sum_i W_e[j,i]\,x_{t,i}}_{\text{from the input (orange)}} \;+\; \underbrace{\textstyle\sum_k W_h[j,k]\,h_{t-1,k}}_{\text{from its own past (blue)}} \;+\; b_j\Big)
\]

Stacking all hidden neurons gives the vector form \(\mathbf{h}_t = \tanh(W_e\mathbf{x}_t + W_h\mathbf{h}_{t-1} + \mathbf{b})\). The output layer is a normal dense layer on top of \(\mathbf{h}_t\): one sigmoid neuron for a yes/no label, or \(|V|\) neurons with a softmax for a language model.

### Counting the weights

The example has 5 inputs, 3 hidden units and 1 sigmoid output:

<figure markdown="span">
  ![Every matrix of the RNN with its shape](img/rnn-shapes.svg){ width="720" }
  <figcaption>Every matrix in one step, drawn to its shape. Solid blocks are learned weights; dashed ones are data that change every step. 15 + 9 + 3 + 3 + 1 = 31.</figcaption>
</figure>

Keras' `model.summary()` prints exactly 31. None of these shapes contains the **sentence length**: a 3-word review and a 300-word review use the same 31 weights. Only the hidden size and the embedding size matter.

??? example "A forward pass with real numbers"
    This is the network drawn neuron by neuron in the figure above. Vocabulary *cat, mat, rat* (one-hot, 3-d), 2 hidden units, review *cat mat rat* with label 1 (positive). Row-vector convention: \(\mathbf{o}_t = \tanh(\mathbf{x}_t W_{in} + \mathbf{o}_{t-1} W_h)\), \(\hat y = \sigma(\mathbf{o}_3 W_{out})\).

    \[
    W_{in} = \begin{bmatrix} 0.5 & -0.3 \\ 0.2 & 0.4 \\ -0.1 & 0.6 \end{bmatrix} \begin{matrix} \leftarrow \textit{cat} \\ \leftarrow \textit{mat} \\ \leftarrow \textit{rat} \end{matrix}
    \qquad
    W_h = \begin{bmatrix} 0.8 & -0.2 \\ 0.1 & 0.5 \end{bmatrix}
    \qquad
    W_{out} = \begin{bmatrix} 1.0 \\ -0.5 \end{bmatrix}
    \]

    | Step | Input | Pre-activation \(\mathbf{x}_t W_{in} + \mathbf{o}_{t-1} W_h\) | \(\mathbf{o}_t = \tanh(\cdot)\) |
    |---|---|---|---|
    | 1 | *cat* | \([0.500, -0.300] + [0, 0] = [0.500, -0.300]\) | \([0.462, -0.291]\) |
    | 2 | *mat* | \([0.200, 0.400] + [0.341, -0.238] = [0.541, 0.162]\) | \([0.493, 0.161]\) |
    | 3 | *rat* | \([-0.100, 0.600] + [0.411, -0.018] = [0.311, 0.582]\) | \([0.301, 0.524]\) |

    Output: \(\mathbf{o}_3 W_{out} = 0.301 - 0.262 = 0.039\), so \(\hat y = \sigma(0.039) = 0.510\). The loss is \(L = -\log 0.510 = 0.674\): the untrained network is unsure. Notice that \(\mathbf{o}_3\) depends on *cat* through \(\mathbf{o}_1\) and \(\mathbf{o}_2\). That chain is the memory.

### ANN vs RNN

| | ANN (feed-forward) | RNN |
|---|---|---|
| Input | whole example at once, fixed size | one step at a time, any length |
| Information flow | input → output only | also hidden(\(t-1\)) → hidden(\(t\)) |
| Weights per position | separate | **shared** across all steps |
| Memory | none | hidden state \(\mathbf{h}_t\) |

!!! success "Advantages over the fixed window"
    - Handles **any length** of context.
    - In principle, step \(t\) can use information from **every** earlier step.
    - **Model size doesn't grow** with the context.
    - **Same weights at every position**, so each word is treated the same wherever it appears.

!!! failure "Drawbacks"
    - **Slow:** \(\mathbf{h}_t\) needs \(\mathbf{h}_{t-1}\), so steps can't run in parallel.
    - **Forgets in practice:** the influence of early words fades over long distances. Section 7 shows why, with measurements.

## 4. Types of RNN

The same recurrent cell can be wired in different ways, depending on which steps take an input and which give an output:

<figure markdown="span">
  ![Types of RNN](img/rnn-types.svg){ width="720" }
  <figcaption>The input/output patterns and where each is used. One-to-one has no recurrence: it is an ordinary ANN or CNN. In the encoder–decoder (purple decoder cells) the network reads the whole input before writing anything.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![RNN for part-of-speech tagging](img/slides/c52-tagging.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Many-to-many: an RNN tagging each word with its part of speech. <span class="slide-src">LCS2 Lecture 5.2, slide 4 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

The diagram already names the use cases. What changes between the types is **where the loss is computed** and how you ask Keras for it:

| Type | Outputs used | In Keras |
|---|---|---|
| Many-to-one | only \(\hat{\mathbf{y}}_T\) | `SimpleRNN(..., return_sequences=False)` (the default) |
| Many-to-many, same length | every \(\hat{\mathbf{y}}_t\) | `return_sequences=True`, also needed to stack RNN layers |
| One-to-many, encoder–decoder | every step of a second, generating RNN | two RNNs: see [seq2seq](seq2seq.md) |

Translation must read the **whole** sentence before writing, because word order differs between languages. The reading half is the **encoder** and the writing half the **decoder**: the **seq2seq** model later in this path.

## 5. Training an RNN language model

### Loss: cross-entropy at every step

!!! question "Why needed?"
    Gradient descent needs **one number** that says how good the weights are. For a language model that number should be high when the model gives the real training text a high probability. The cross-entropy loss \(J(\theta)\) is exactly that number, turned upside down so it can be minimized.

Here \(\theta\) stands for **all** the weights (\(W_e, W_h, U, \mathbf{b}, \mathbf{c}\)), the training text is the word sequence \(x_1, x_2, \dots, x_{T+1}\), and \(\hat{\mathbf{y}}_t[w]\) is the probability the model gives word \(w\) at step \(t\). The derivation takes five steps.

**Step 1: the probability of the text.** The chain rule of probability splits the text into one next-word prediction per position:

\[
P(x_1, \dots, x_{T+1}) = P(x_1)\prod_{t=1}^{T} P(x_{t+1} \mid x_1, \dots, x_t)
\]

This is exactly what the RNN computes. After reading \(x_1 \dots x_t\), the hidden state \(\mathbf{h}_t\) summarizes the prefix, and \(\hat{\mathbf{y}}_t = \operatorname{softmax}(U\mathbf{h}_t + \mathbf{c})\) is the model's estimate of \(P(\cdot \mid x_1, \dots, x_t)\). So the probability the model gives the training text (starting from its first word) is the **likelihood**

\[
L(\theta) = \prod_{t=1}^{T} \hat{\mathbf{y}}_t[x_{t+1}]
\]

**Step 2: maximum likelihood.** Good weights make the real text likely, so we look for \(\theta^\ast = \arg\max_\theta L(\theta)\).

**Step 3: take the log.** \(\log\) is increasing, so it doesn't move the maximum, and it turns the product into a sum:

\[
\log L(\theta) = \sum_{t=1}^{T} \log \hat{\mathbf{y}}_t[x_{t+1}]
\]

There are two practical reasons. A sum has one gradient term per step, which is what BPTT adds up. And a product of hundreds of thousands of probabilities **underflows**: at our final PTB perplexity of 140 the average word gets probability \(1/140\), and \(140^{-930{,}000} \approx 10^{-1{,}995{,}899}\), far below the smallest number a computer can store (about \(10^{-308}\) in 64-bit floats).

**Step 4: negate and average.** Optimizers minimize, so flip the sign. Dividing by \(T\) makes it a loss **per word**, so its size (and a good learning rate) doesn't depend on how long the text or the training chunk is:

\[
\boxed{\;J(\theta) = -\frac{1}{T}\log L(\theta) = \frac{1}{T}\sum_{t=1}^{T} J_t(\theta), \qquad J_t(\theta) = -\log \hat{\mathbf{y}}_t[x_{t+1}]\;}
\]

**Step 5: why it is called cross-entropy.** The cross-entropy between a true distribution \(p\) and a model distribution \(q\) is \(H(p, q) = -\sum_w p(w)\log q(w)\). At step \(t\) the "true distribution" of the next word is the one-hot vector \(\mathbf{y}_t\): 1 at \(x_{t+1}\) and 0 everywhere else. Every term with \(y_{t,w} = 0\) vanishes:

\[
H(\mathbf{y}_t, \hat{\mathbf{y}}_t) = -\sum_{w \in V} y_{t,w}\log \hat y_{t,w} = -1 \cdot \log \hat{\mathbf{y}}_t[x_{t+1}] = J_t(\theta)
\]

So the **average negative log-likelihood** and the **average cross-entropy** are the same number. Two names, one loss.

**Link to perplexity.** [Perplexity](../language-models/ngram-language-models.md) is \(L^{-1/T}\), so

\[
PP = L(\theta)^{-1/T} = \exp\!\Big(-\tfrac{1}{T}\log L(\theta)\Big) = e^{J(\theta)}
\]

Minimizing the cross-entropy **is** minimizing perplexity. The PTB perplexities in this post are \(e^{J}\) on the test set.

!!! example "Worked example: the loss of a real model, before and after training"
    The from-scratch model in the [Code](#code) section (vocabulary \(|V| = 9\), 16 hidden units) scores *the students opened their books*, once untrained and once after 10 epochs. \(\hat y\) is the probability given to the target:

    | \(t\) | Input → target | \(\hat y\), untrained | \(J_t\) | \(\hat y\), 10 epochs | \(J_t\) |
    |---|---|---|---|---|---|
    | 1 | *the* → *students* | 0.111 | 2.203 | 0.290 | 1.239 |
    | 2 | *students* → *opened* | 0.107 | 2.234 | 0.283 | 1.262 |
    | 3 | *opened* → *their* | 0.112 | 2.193 | 0.412 | 0.886 |
    | 4 | *their* → *books* | 0.117 | 2.148 | 0.749 | 0.288 |
    | | **Sum** | | 8.778 | | 3.675 |
    | | \(J = \text{sum}/4\) | | **2.194** | | **0.919** |
    | | \(PP = e^{J}\) | | 8.97 | | 2.51 |

    - The untrained model is close to uniform (\(1/9 = 0.111\)), so \(J \approx \ln 9 = 2.197\) and \(PP \approx 9 = |V|\). This is a useful sanity check: **an untrained LM should start at a loss near \(\ln |V|\)**. On PTB that is \(\ln 10{,}000 = 9.21\).
    - After 10 epochs *books* after *their* is easy (0.749). At step 2 the model still prefers *closed* (0.401) to *opened* (0.283): in this corpus both follow *students*, so it can't know yet.

??? note "The gradient of \(J_t\): why the code says `p - y`"
    Write the softmax input (the **logits**) as \(\mathbf{z} = U\mathbf{h}_t + \mathbf{c}\), so \(\hat y_k = e^{z_k} / \sum_j e^{z_j}\). With target word \(w^\ast = x_{t+1}\):

    \[
    J_t = -\log \frac{e^{z_{w^\ast}}}{\sum_j e^{z_j}} = -z_{w^\ast} + \log \sum_j e^{z_j}
    \]

    Differentiate with respect to one logit \(z_k\):

    \[
    \frac{\partial J_t}{\partial z_k} = -[k = w^\ast] + \frac{e^{z_k}}{\sum_j e^{z_j}} = \hat y_k - y_k
    \qquad\Longrightarrow\qquad
    \frac{\partial J_t}{\partial \mathbf{z}} = \hat{\mathbf{y}}_t - \mathbf{y}_t
    \]

    The true word's logit is pushed **up** by \(1 - \hat y_{w^\ast}\), and every other logit is pushed **down** by its own probability. For step 1 of the trained model above:

    | Word \(w\) | \(\hat y_{1,w}\) | \(y_{1,w}\) | \(\hat y_{1,w} - y_{1,w}\) |
    |---|---|---|---|
    | *.* | 0.019 | 0 | 0.019 |
    | *books* | 0.040 | 0 | 0.040 |
    | *closed* | 0.043 | 0 | 0.043 |
    | *door* | 0.207 | 0 | 0.207 |
    | *opened* | 0.056 | 0 | 0.056 |
    | ***students*** (target) | **0.290** | **1** | **−0.710** |
    | *teacher* | 0.205 | 0 | 0.205 |
    | *the* | 0.091 | 0 | 0.091 |
    | *their* | 0.050 | 0 | 0.050 |
    | **Sum** | 1.001 (exactly 1 before rounding) | 1 | 0.001 (exactly 0) |

    The biggest push-downs go to *door* and *teacher*, the wrong words the model believed most. This is the line `dy = ps[t].copy(); dy[tgt[t]] -= 1` in the from-scratch code. From \(\partial J_t / \partial \mathbf{z}\) the chain rule gives \(\partial J_t / \partial U = (\hat{\mathbf{y}}_t - \mathbf{y}_t)\,\mathbf{h}_t^\top\), and the error flows back into \(\mathbf{h}_t\) as \(U^\top(\hat{\mathbf{y}}_t - \mathbf{y}_t)\), which is where BPTT (section 6) starts. The \(1/T\) in \(J\) simply scales every gradient by \(1/T\).

<figure markdown="span" class="slide-fig">
  ![Loss at every step of an RNN LM, with teacher forcing](img/slides/c51-rnn-loss.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> The loss is the average of the negative log-probabilities of the true next word at every step (teacher forcing). <span class="slide-src">LCS2 Lecture 5.1, slide 19 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

### Teacher forcing

!!! question "Why needed?"
    At step \(t\) the model needs an input word. Should it be the model's own (possibly wrong) prediction from step \(t-1\), or the true word?

An example, with the true text *the students opened their*. The model's first guess is wrong (*teachers*):

<figure markdown="span">
  ![Teacher forcing vs free running](img/teacher-forcing-flow.svg){ width="720" }
  <figcaption>Top: with teacher forcing every input comes from the training text, so the wrong guess <i>teachers</i> is charged in the loss but step 2 still reads <i>students</i>. Bottom: in free running each prediction becomes the next input (red dashed arrows), so one wrong word changes everything after it.</figcaption>
</figure>

- **Teacher forcing:** feed the **ground-truth** previous word, whatever the model predicted. One early mistake can't derail the rest of the sequence, and all steps can be computed in one pass. This is how LMs are trained.
- **Free running:** feed the model's **own** output back in. This is the only option at generation time, when there is no ground truth.

<span class="def">The mismatch between the two (trained on perfect history, tested on its own history) is called **exposure bias**.</span> It comes back in seq2seq models and in decoding strategies.

### Truncated BPTT in practice

The training text is one long stream of 930k words. We cut it into chunks of 35 steps and carry the hidden state from one chunk to the next, so memory can flow forward across chunks. Gradients, however, only flow back **35 steps**. <span class="def">This is **truncated backpropagation through time** (section 6).</span>

### Results on Penn Treebank

| Model | Context | Parameters | PTB test perplexity ↓ |
|---|---|---|---|
| Trigram, Kneser–Ney | 2 words | (count table) | 154 |
| Fixed-window neural LM, best window (\(n\) = 4) | 4 words | 3,981,328 | 177.7 |
| **RNN LM** (ours: tanh, 256 hidden units, 18 epochs) | unbounded | 3,948,816 | **140.4** |
| *Published: KN 5-gram (Mikolov et al., 2011)* | 4 words | | *141* |
| *Published: RNN LM (Mikolov et al., 2011)* | unbounded | | *124.7* |
| *Published: 2-layer LSTM, 650 units, dropout (Zaremba et al., 2014)* | unbounded | | *82.7* |

- **The RNN wins.** At 140.4 it beats the trigram (154) and the fixed-window model (177.7) with about the same number of parameters, and it matches the published 5-gram (141).
- **RNN and n-gram models make different mistakes.** Mixing the RNN with the Kneser–Ney trigram (\(0.6 \times\) RNN \(+ 0.4 \times\) KN, with the weight tuned on validation data) gives **117.6**.
- **LSTMs go much further.** The drop to 82.7 comes from LSTMs, the [next post](lstm-gru.md).

Text sampled from our RNN LM (one word at a time, free running):

- *the company has to spend a group of trade and ⟨unk⟩ institutions for the refinery through the law bankruptcy code*
- *stock prices are up by selling N N*

(PTB replaces every number with *N*.) The text is locally fluent, and each phrase is plausible, but the meaning drifts.

## 6. Backpropagation through time (BPTT)

!!! question "Why needed?"
    The weights are shared across all time steps, so a change to \(W_h\) affects **every** hidden state. Ordinary backpropagation has to be unrolled through time to collect all those effects.

### The setup

Take the many-to-one sentiment RNN from the forward-pass example:

\[
\mathbf{o}_t = f(\mathbf{x}_t W_{in} + \mathbf{o}_{t-1} W_h), \qquad \hat y = \sigma(\mathbf{o}_T W_{out}), \qquad L = -y\log\hat y - (1-y)\log(1-\hat y)
\]

Gradient descent needs three derivatives:

\[
W_{in} \leftarrow W_{in} - \eta\,\frac{\partial L}{\partial W_{in}}, \qquad
W_h \leftarrow W_h - \eta\,\frac{\partial L}{\partial W_h}, \qquad
W_{out} \leftarrow W_{out} - \eta\,\frac{\partial L}{\partial W_{out}}
\]

**\(W_{out}\) is easy**, because it is used only once, at the end: \(\frac{\partial L}{\partial W_{out}} = \frac{\partial L}{\partial \hat y}\frac{\partial \hat y}{\partial W_{out}}\).

**\(W_{in}\) and \(W_h\) are harder**, because they are used at **every** step. \(\mathbf{o}_3\) depends on \(W_h\) directly, but also through \(\mathbf{o}_2\), which depends on \(W_h\) directly and through \(\mathbf{o}_1\), and so on.

### The multivariable chain rule

If \(f(x, y)\) and both \(x\) and \(y\) depend on \(p\), then

\[
\frac{df}{dp} = \frac{\partial f}{\partial x}\frac{dx}{dp} + \frac{\partial f}{\partial y}\frac{dy}{dp}
\]

Every route from \(W_h\) to the loss contributes one term, and the terms add up:

<figure markdown="span">
  ![BPTT paths](img/bptt-paths.svg){ width="720" }
  <figcaption>Each use of W<sub>h</sub> gives one path back from the loss. The path to an early step passes through more hidden states, so it multiplies more Jacobians ∂h<sub>j</sub>/∂h<sub>j−1</sub>.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Backpropagation through time: summing gradients over time steps](img/slides/c51-bptt.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Backpropagation through time: the gradient for the shared W_h is the sum of its gradients at each step. <span class="slide-src">LCS2 Lecture 5.1, slide 24 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

Collecting the paths gives the **BPTT** formula. Here \(\frac{\partial^{+}\mathbf{h}_k}{\partial W}\) is the "immediate" derivative, which treats \(\mathbf{h}_{k-1}\) as a constant:

\[
\boxed{\;\frac{\partial L}{\partial W_h} = \sum_{k=1}^{T} \frac{\partial L}{\partial \mathbf{h}_T}\,\frac{\partial \mathbf{h}_T}{\partial \mathbf{h}_k}\,\frac{\partial^{+}\mathbf{h}_k}{\partial W_h},
\qquad
\frac{\partial \mathbf{h}_T}{\partial \mathbf{h}_k} = \prod_{j=k+1}^{T} \frac{\partial \mathbf{h}_j}{\partial \mathbf{h}_{j-1}}\;}
\]

The same form holds for \(W_{in}\). In this notation, for three steps:

\[
\frac{\partial L}{\partial W_{in}} = \sum_{j=1}^{3} \frac{\partial L}{\partial \hat y}\,\frac{\partial \hat y}{\partial \mathbf{o}_3}\,\frac{\partial \mathbf{o}_3}{\partial \mathbf{o}_j}\,\frac{\partial^{+} \mathbf{o}_j}{\partial W_{in}}
\]

For a **language model** there is a loss at every step, so the total gradient also sums over the losses: \(\frac{\partial J}{\partial W_h} = \sum_t \frac{\partial J_t}{\partial W_h}\). \(W_h\) is updated with contributions from every position.

??? note "Derivation: the Jacobian of one step"
    With \(\mathbf{h}_j = \tanh(\mathbf{z}_j)\) and \(\mathbf{z}_j = W_h \mathbf{h}_{j-1} + W_e \mathbf{x}_j + \mathbf{b}\):

    \[
    \frac{\partial \mathbf{h}_j}{\partial \mathbf{h}_{j-1}} = \operatorname{diag}\!\big(1 - \mathbf{h}_j^2\big)\, W_h
    \]

    So \(\frac{\partial \mathbf{h}_T}{\partial \mathbf{h}_k}\) is a product of \(T-k\) matrices, each one \(W_h\) scaled by the tanh slope (at most 1). In code, the backward pass simply carries \(\boldsymbol{\delta}_{j-1} = W_h^\top\big((1-\mathbf{h}_j^2)\odot\boldsymbol{\delta}_j\big)\) one step back at a time, which is what the from-scratch tab does.

??? example "BPTT with real numbers (continuing the forward pass)"
    From the forward pass: \(\hat y = 0.510\), \(y = 1\), so \(\partial L/\partial(\text{logit}) = \hat y - y = -0.490\).

    - \(\partial L/\partial W_{out} = -0.490 \cdot \mathbf{o}_3 = [-0.148, -0.257]^\top\)
    - Going back in time, the gradient reaching each pre-activation is:

    | Step | \(\partial L/\partial \mathbf{z}_t\) | Size \(\lVert\cdot\rVert\) |
    |---|---|---|
    | 3 (*rat*) | \([-0.446, 0.178]\) | 0.480 |
    | 2 (*mat*) | \([-0.297, 0.043]\) | 0.300 |
    | 1 (*cat*) | \([-0.193, -0.007]\) | 0.194 |

    Since each word's one-hot picks one row of \(W_{in}\), these vectors **are** the rows of \(\partial L/\partial W_{in}\) for *rat*, *mat* and *cat*. The signal gets **weaker the further back** it goes: 0.48 → 0.30 → 0.19 in only three steps. That is vanishing gradients in miniature.

    \[
    \frac{\partial L}{\partial W_h} = \sum_t \mathbf{o}_{t-1}^\top \frac{\partial L}{\partial \mathbf{z}_t} = \begin{bmatrix} -0.357 & 0.108 \\ 0.015 & 0.016 \end{bmatrix}
    \]

    These match finite differences to 6 decimal places. One gradient step with \(\eta = 0.5\) lowers the loss from 0.674 to 0.445.

### Truncated BPTT

On a 930k-word stream, full BPTT would back-propagate through the whole corpus. **Truncated BPTT** stops the gradient after \(k\) steps (35 in our runs). It is cheaper and more stable, but by design the model can't **learn** dependencies longer than \(k\) steps through the gradient. The hidden state still carries information further forward.

## 7. Problems with RNNs: forgetting and instability

### Long-term dependencies

> *Maharashtra is a beautiful place. I went there last year, but I could not enjoy it properly because I don't understand \_\_\_.*

The answer, *Marathi*, depends on *Maharashtra*, about 20 words back. A short version (*Marathi is spoken in Maharashtra*) is easy for an RNN; the long version usually isn't. The cause is in the BPTT formula.

### Vanishing gradients

Each factor \(\frac{\partial \mathbf{h}_j}{\partial \mathbf{h}_{j-1}} = \operatorname{diag}(1-\mathbf{h}_j^2)\,W_h\) has norm at most \(\gamma\,\sigma_{\max}(W_h)\), where \(\gamma \le 1\) bounds the tanh slope and \(\sigma_{\max}\) is the largest singular value. So

\[
\left\lVert \frac{\partial \mathbf{h}_T}{\partial \mathbf{h}_k} \right\rVert \le \big(\gamma\,\sigma_{\max}(W_h)\big)^{T-k}
\]

If \(\gamma\,\sigma_{\max} < 1\), the term from a word \(T-k\) steps back shrinks **exponentially**. The gradient is then dominated by the **last few words**, and \(W_h\) is never pushed to remember anything older. <span class="def">This is the **vanishing gradient problem** (Bengio et al., 1994; Pascanu et al., 2013).</span>

We measured it in our trained PTB model: the size of the gradient of the next-word loss with respect to the hidden state \(d\) steps earlier.

<figure markdown="span">
  ![Gradient vs distance](img/gradient-decay.svg){ width="720" }
  <figcaption>Left: our trained PTB model. The gradient that reaches the hidden state 59 words back is 230× smaller than at the last word, so updates to W<sub>h</sub> are dominated by recent words. Before training it falls by a factor of 10<sup>18</sup>. Right: random tanh RNNs whose W<sub>h</sub> is an orthogonal matrix scaled by 0.5, 1, 1.5 or 3. Below 1 the gradient vanishes exponentially; above 1 it explodes (10<sup>9</sup> after 60 steps at 3×).</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Vanishing gradient: chain-rule factors shrinking backwards](img/slides/c52-vanishing.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Vanishing gradients: when the chain-rule factors are small, the signal shrinks as it travels back. <span class="slide-src">LCS2 Lecture 5.2, slide 12 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

Our trained \(W_h\) has \(\sigma_{\max} = 4.4\), well above 1, yet the gradient still vanishes. Many hidden units sit in tanh's flat region, where the slope \(1 - h^2\) is close to 0, so \(\gamma\) is small. The bound needs the **product** \(\gamma\,\sigma_{\max}\) to stay near 1 at every step, and that rarely happens.

A synthetic task shows the effect on what the model can **learn**. The first token of a sequence is *A* or *B*. Then come \(L-1\) random distractor tokens, and at the end the RNN must say which letter came first:

<figure markdown="span">
  ![Memory task](img/long-range-memory.svg){ width="600" }
  <figcaption>Each dot is one training run (2,000 steps, 64 hidden units, gradient clipping). Up to 30 distractors, all 5 runs learn the task. At 50 and 80, only 2 of 5 runs fully solve it; the rest stay at chance or stall partway. The gradient that links the answer to the cue has to cross L steps, and it often arrives too weak to learn from.</figcaption>
</figure>

### Exploding gradients

If \(\gamma\,\sigma_{\max} > 1\) the same product can **grow** exponentially. This is more likely with ReLU (slope 1, unbounded) or a large learning rate. Then one huge gradient step throws the weights far away, the loss jumps or becomes NaN, and training **stagnates or diverges**.

<span class="def">**Gradient clipping** fixes it: if the gradient norm exceeds a threshold \(\tau\), rescale it.</span>

\[
\text{if } \lVert \mathbf{g} \rVert > \tau: \quad \mathbf{g} \leftarrow \tau\,\frac{\mathbf{g}}{\lVert \mathbf{g} \rVert}
\]

The direction is kept, only the step size is capped. In our PTB run the total gradient norm never went above 1.6, because tanh saturates and Adam scales its own steps. Clipping at 0.5 therefore acted on almost every step as a simple cap. Explosion is easy to see in the random networks with scale 1.5 and 3 in the chart above.

!!! warning "Clipping fixes exploding, not vanishing"
    A common mistake: clipping only shrinks gradients that are too **large**. It does nothing for gradients that are too small. Vanishing gradients need a change to the architecture.

### Fixes

| Problem | Fix | How it helps |
|---|---|---|
| Exploding | **Gradient clipping** | caps the step size |
| Exploding | lower learning rate | smaller steps |
| Vanishing | **ReLU** instead of tanh | slope 1 instead of < 1 (but risks exploding) |
| Vanishing | **identity initialization** of \(W_h\) (IRNN, Le et al., 2015) | each factor starts close to 1 |
| Vanishing | **skip connections** across time | shorter gradient paths |
| Both | **truncated BPTT** | bounds the product length (and the reachable context) |
| Vanishing | **gated cells: LSTM, GRU** | an additive memory path whose gradient doesn't shrink |

!!! failure "Drawback"
    A vanilla RNN can in principle remember everything, but training can't teach it to use context more than a few dozen steps back. It is also sequential, so it can't use parallel hardware well.

!!! success "What came next"
    The **LSTM** adds a separate **cell state** that is updated by addition, with **gates** that decide what to keep, forget and output. The gradient can flow along the cell state without being multiplied by \(W_h\) at every step. See [LSTM, GRU, Deep & Bidirectional RNNs](lstm-gru.md).

## 8. Deep and bidirectional RNNs

- <span class="def">**Deep (stacked) RNN:** the sequence of hidden states of one RNN layer is the input sequence of the next (in Keras, `return_sequences=True` on every layer but the last).</span> Lower layers capture local patterns, higher layers more abstract ones.
- <span class="def">**Bidirectional RNN:** one RNN reads left → right, another right → left, and their hidden states are concatenated: \(\mathbf{h}_t = [\overrightarrow{\mathbf{h}}_t;\overleftarrow{\mathbf{h}}_t]\).</span> This helps when a word depends on what comes **later**, as in POS tagging and NER. It can't be used for a language model, because the future words are what we are predicting.

Both are covered in depth, with parameter counts and a POS-tagging experiment, in [LSTM, GRU, Deep & Bidirectional RNNs](lstm-gru.md).

## Code

=== "From scratch"

    ```python
    import numpy as np

    corpus = ("the students opened their books . the teacher opened the door . "
              "the students closed their books . the teacher closed the door .").split()
    vocab = sorted(set(corpus)); w2i = {w: i for i, w in enumerate(vocab)}; V = len(vocab)
    data = np.array([w2i[w] for w in corpus])

    rng = np.random.default_rng(0)
    H = 16
    We = rng.normal(0, 0.1, (H, V))      # input -> hidden (x is one-hot, so this is an embedding lookup)
    Wh = rng.normal(0, 0.1, (H, H))      # hidden -> hidden (shared across time)
    U  = rng.normal(0, 0.1, (V, H))      # hidden -> vocabulary scores
    b, c = np.zeros(H), np.zeros(V)

    def softmax(z):
        z = z - z.max(); e = np.exp(z); return e / e.sum()

    def forward_backward(inp, tgt, h0):
        """Forward over a chunk, then BPTT. Returns loss, grads, last hidden state."""
        hs, ps = {-1: h0}, {}
        loss = 0.0
        for t, w in enumerate(inp):                       # forward: unroll in time
            hs[t] = np.tanh(We[:, w] + Wh @ hs[t - 1] + b)
            ps[t] = softmax(U @ hs[t] + c)
            loss -= np.log(ps[t][tgt[t]])                 # cross-entropy at every step
        dWe, dWh, dU = np.zeros_like(We), np.zeros_like(Wh), np.zeros_like(U)
        db, dc = np.zeros_like(b), np.zeros_like(c)
        dh_next = np.zeros(H)
        for t in reversed(range(len(inp))):               # backward: through time
            dy = ps[t].copy(); dy[tgt[t]] -= 1            # softmax + CE gradient: p - y
            dU += np.outer(dy, hs[t]); dc += dy
            dh = U.T @ dy + dh_next                       # from this step's loss + from the future
            dz = (1 - hs[t] ** 2) * dh                    # through tanh
            dWe[:, inp[t]] += dz; dWh += np.outer(dz, hs[t - 1]); db += dz
            dh_next = Wh.T @ dz                           # pass to h_{t-1}
        grads = [dWe, dWh, dU, db, dc]
        for g in grads: np.clip(g, -5, 5, out=g)          # gradient clipping
        return loss, grads, hs[len(inp) - 1]

    # gradient check: BPTT vs finite differences on Wh
    inp, tgt = data[:6], data[1:7]
    _, grads, _ = forward_backward(inp, tgt, np.zeros(H))
    num = np.zeros(5)
    for k, (i, j) in enumerate([(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]):
        Wh[i, j] += 1e-5; lp = forward_backward(inp, tgt, np.zeros(H))[0]
        Wh[i, j] -= 2e-5; lm = forward_backward(inp, tgt, np.zeros(H))[0]
        Wh[i, j] += 1e-5; num[k] = (lp - lm) / 2e-5
    ana = np.array([grads[1][i, j] for i, j in [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]])
    print("grad check, max abs difference:", np.abs(num - ana).max())

    lr, T = 0.1, 8                                       # T = truncated-BPTT window
    for epoch in range(301):
        h = np.zeros(H); total = 0
        for i in range(0, len(data) - 1, T):
            inp, tgt = data[i:i + T], data[i + 1:i + T + 1]; inp = inp[:len(tgt)]
            loss, grads, h = forward_backward(inp, tgt, h)
            for p, g in zip([We, Wh, U, b, c], grads): p -= lr * g
            total += loss
        if epoch % 100 == 0:
            print(f"epoch {epoch:3d}  perplexity {np.exp(total / (len(data) - 1)):.2f}")

    # generate: feed the model's own prediction back in (free running)
    h = np.zeros(H); w = w2i['the']; out = ['the']
    for _ in range(9):
        h = np.tanh(We[:, w] + Wh @ h + b); w = int(np.argmax(U @ h + c)); out.append(vocab[w])
    print(' '.join(out))
    ```

    Output: the gradient check difference is about \(2 \times 10^{-10}\), so the hand-written BPTT is correct. The perplexity drops from 8.9 to 1.0 (the tiny corpus is memorized), and the model generates *the students opened their books . the teacher opened the*.

=== "PyTorch"

    This is the script behind the RNN numbers in this post. 18 epochs take about 50 minutes on 4 CPU cores and give a test perplexity of 140.

    ```python
    # RNN language model on Penn Treebank (the setup used for the numbers in this post)
    import math, urllib.request, torch, torch.nn as nn

    URL = "https://raw.githubusercontent.com/wojzaremba/lstm/master/data/ptb.{}.txt"
    def load(split):
        text = urllib.request.urlopen(URL.format(split)).read().decode()
        return [w for line in text.splitlines() for w in line.split() + ["<eos>"]]
    train, valid, test = load("train"), load("valid"), load("test")
    vocab = sorted(set(train)); w2i = {w: i for i, w in enumerate(vocab)}; V = len(vocab)
    ids = lambda toks: torch.tensor([w2i[w] for w in toks])

    class RNNLM(nn.Module):
        def __init__(self, V, E=128, H=256, dropout=0.3):
            super().__init__()
            self.emb = nn.Embedding(V, E)                     # W_e as a lookup table
            self.rnn = nn.RNN(E, H, batch_first=True, nonlinearity="tanh")   # W_h, shared over time
            self.out = nn.Linear(H, V)                        # U
            self.drop = nn.Dropout(dropout)
        def forward(self, x, h=None):
            o, h = self.rnn(self.drop(self.emb(x)), h)        # o: hidden state at every step
            return self.out(self.drop(o)), h                  # many-to-many: a prediction per step

    def batchify(data, B):                                    # B parallel streams of text
        n = len(data) // B
        return data[: n * B].view(B, n)

    def run_epoch(model, data, T=35, opt=None, clip=0.5):
        model.train(opt is not None); h, total, count = None, 0.0, 0
        for i in range(0, data.size(1) - 1, T):
            x, y = data[:, i:i + T], data[:, i + 1:i + T + 1]; x = x[:, :y.size(1)]
            if h is not None:
                h = h.detach()                                # truncated BPTT: cut the graph here
            with torch.set_grad_enabled(opt is not None):
                logits, h = model(x, h)                       # teacher forcing: x is the true text
                loss = nn.functional.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
            if opt:
                opt.zero_grad(); loss.backward()              # BPTT through the T steps
                nn.utils.clip_grad_norm_(model.parameters(), clip)    # tames exploding gradients
                opt.step()
            total += loss.item() * y.numel(); count += y.numel()
        return math.exp(total / count)                        # perplexity

    model = RNNLM(V)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=0)
    tr, va, te = batchify(ids(train), 32), batchify(ids(valid), 10), batchify(ids(test), 10)
    for epoch in range(18):
        run_epoch(model, tr, opt=opt)
        val = run_epoch(model, va); sched.step(val)
        print(f"epoch {epoch + 1}: validation perplexity {val:.1f}")
    print("test perplexity", run_epoch(model, te))

    # sample text: free running, the model's output is fed back in
    x, h, words = torch.tensor([[w2i["the"]]]), None, ["the"]
    model.eval()
    with torch.no_grad():
        for _ in range(20):
            logits, h = model(x, h)
            nxt = torch.multinomial(torch.softmax(logits[0, -1], -1), 1).item()
            words.append(vocab[nxt]); x = torch.tensor([[nxt]])
    print(" ".join(words))
    ```

=== "TensorFlow / Keras"

    The recipe: tokenize, pad, then Embedding → SimpleRNN → sigmoid on IMDB reviews.

    ```python
    # Many-to-one RNN for IMDB sentiment (Keras)
    from tensorflow import keras
    from tensorflow.keras import layers
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.utils import pad_sequences

    # 1) Text -> integer sequences -> equal length
    docs = ["go india", "india india", "hip hip hurray", "jeetega bhai jeetega india jeetega"]
    tok = Tokenizer(oov_token="<nothing>")    # unseen words at prediction time -> <nothing>
    tok.fit_on_texts(docs)
    print(tok.word_index)                     # word -> integer id
    seqs = tok.texts_to_sequences(docs)
    print(pad_sequences(seqs, padding="post"))  # zeros added at the end

    # 2) IMDB: 25,000 train / 25,000 test reviews, already integer-encoded
    (X_train, y_train), (X_test, y_test) = keras.datasets.imdb.load_data(num_words=10000)
    X_train = pad_sequences(X_train, maxlen=50, padding="post")   # keep the first 50 words
    X_test = pad_sequences(X_test, maxlen=50, padding="post")

    # 3) Embedding -> SimpleRNN (returns only the last state) -> sigmoid
    model = keras.Sequential([
        keras.Input(shape=(50,)),
        layers.Embedding(10000, 2),                 # 20,000 parameters
        layers.SimpleRNN(32, return_sequences=False),   # 2*32 + 32*32 + 32 = 1,120
        layers.Dense(1, activation="sigmoid"),      # 33
    ])
    model.summary()
    model.compile(optimizer=keras.optimizers.Adam(clipnorm=1.0),   # gradient clipping
                  loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(X_train, y_train, epochs=5, validation_data=(X_test, y_test))
    ```

    Output: the model has 20,000 + 1,120 + 33 = 21,153 parameters, as counted in Q3. Validation accuracy reaches 79–81% within 5 epochs, about 80%, while training accuracy climbs to 89%, so it starts to overfit. Only the first 50 words of each review are used.

## Exam-style questions

??? question "Q1. Give three reasons why a feed-forward ANN on concatenated one-hot words is a poor model for text."
    (1) Sentences have **different lengths** but the input layer is fixed. Zero padding wastes computation (with \(|V| = 10{,}000\) and 100 words that is 1M inputs, mostly zeros) and still fails on a longer input at prediction time. (2) **No weight sharing:** a word in slot 3 and the same word in slot 7 meet different weights. (3) **Order and memory are lost:** all words enter at once, so the network has no notion of what came before.

??? question "Q2. A fixed-window LM has 100-d embeddings, a window of 5 and 200 hidden units. How many weights does W have? What happens when the window becomes 10?"
    \(W\) is \(200 \times (5 \cdot 100) = 100{,}000\) weights (plus 200 biases). With a window of 10, it doubles to 200,000. Each new slot adds its own \(200 \times 100\) block, which shares nothing with the other slots.

??? question "Q3. Count the parameters of a Keras model: Embedding(10000, 2) → SimpleRNN(32) → Dense(1, sigmoid). How would PyTorch's nn.RNN differ?"
    Embedding: \(10{,}000 \times 2 = 20{,}000\). SimpleRNN: \(W_e\) \(2 \times 32 = 64\), \(W_h\) \(32 \times 32 = 1024\), bias 32, total **1,120**. Dense: \(32 + 1 = 33\). Total 21,153. PyTorch's `nn.RNN` keeps **two** bias vectors (`b_ih` and `b_hh`), so its RNN layer has 1,152 parameters. The two biases are simply added, so the model is the same.

??? question "Q4. Write the RNN equations and say which quantities depend on the sequence length."
    \(\mathbf{h}_t = \tanh(W_h\mathbf{h}_{t-1} + W_e\mathbf{x}_t + \mathbf{b})\), \(\hat{\mathbf{y}}_t = \operatorname{softmax}(U\mathbf{h}_t + \mathbf{c})\), \(\mathbf{h}_0 = \mathbf{0}\). No **parameter** depends on the length: \(W_h\) is \(d_h \times d_h\), \(W_e\) is \(d_h \times d_x\) and \(U\) is \(|V| \times d_h\). Only the **computation** (the number of unrolled steps) grows with the length.

??? question "Q5. Classify each task by RNN type: sentiment analysis, image captioning, NER, English→Hindi translation, next-word prediction."
    Sentiment: many-to-one. Captioning: one-to-many. NER: many-to-many (same length). Translation: many-to-many encoder–decoder (variable length). Next-word prediction: many-to-many (same length; one prediction per input word).

??? question "Q6. What is teacher forcing, and what problem does it cause?"
    During training, the input at step \(t\) is the **true** word \(x_{t}\), not the model's own prediction \(\hat x_t\). Training is stable and parallel across steps, and one mistake doesn't derail the rest. At generation time the model must consume its own outputs, which it never saw during training, so errors can compound. This train/test mismatch is **exposure bias**.

??? question "Q7. Derive ∂L/∂W_h for a 3-step RNN with the loss only at the last step."
    \(L\) depends on \(W_h\) through \(\mathbf{h}_3\), which depends on \(W_h\) directly and through \(\mathbf{h}_2\), which in turn depends on it directly and through \(\mathbf{h}_1\). By the multivariable chain rule:

    \[
    \frac{\partial L}{\partial W_h} = \frac{\partial L}{\partial \mathbf{h}_3}\left[\frac{\partial^{+}\mathbf{h}_3}{\partial W_h} + \frac{\partial \mathbf{h}_3}{\partial \mathbf{h}_2}\frac{\partial^{+}\mathbf{h}_2}{\partial W_h} + \frac{\partial \mathbf{h}_3}{\partial \mathbf{h}_2}\frac{\partial \mathbf{h}_2}{\partial \mathbf{h}_1}\frac{\partial^{+}\mathbf{h}_1}{\partial W_h}\right]
    = \sum_{k=1}^{3}\frac{\partial L}{\partial \mathbf{h}_3}\frac{\partial \mathbf{h}_3}{\partial \mathbf{h}_k}\frac{\partial^{+}\mathbf{h}_k}{\partial W_h}
    \]

??? question "Q8. A linear RNN has W_h = 0.9·I. By how much is the gradient from 50 steps back scaled? And with 1.1·I?"
    \(\partial \mathbf{h}_T/\partial \mathbf{h}_{T-50} = (0.9)^{50} I \approx 0.0052\,I\): it **vanishes** to half a percent. With \(1.1\,I\): \((1.1)^{50} \approx 117\): it **explodes**. A 10% change in the per-step factor gives a 20,000-fold difference at distance 50.

??? question "Q9. Does gradient clipping solve the vanishing gradient problem? What does?"
    No. Clipping only rescales gradients whose norm is **above** a threshold, so it fixes **exploding** gradients. Vanishing gradients are fixed by changing the architecture or the initialization: gated cells (LSTM, GRU), identity initialization, ReLU, or skip connections. Truncated BPTT limits explosion, but it also limits how far back the model can learn.

??? question "Q10. Why can't a bidirectional RNN be used as a language model?"
    A language model predicts \(x_{t+1}\) from \(x_{1:t}\). The backward RNN reads \(x_{t+1}, x_{t+2}, \dots\), so the answer would leak into the input. Bidirectional RNNs suit tasks where the whole input is known in advance (tagging, NER, classification).

## Further learning

<a class="video-card" href="https://www.youtube.com/watch?v=KZPh8F-rymY">
  <img src="https://img.youtube.com/vi/KZPh8F-rymY/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LLMs | Neural Language Models: RNNs | Lec 5.1</span>
    <span class="video-card__meta">LCS2, IIT Delhi (Prof. Tanmoy Chakraborty) · YouTube</span>
    <span class="video-card__text">From statistical LMs to the fixed-window (CNN-style) LM and its three problems, then the RNN, cross-entropy training, teacher forcing, BPTT with the multivariable chain rule, vanishing and exploding gradients, clipping and truncated BPTT. This post follows its order.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=4KpRP-YUw6c">
  <img src="https://img.youtube.com/vi/4KpRP-YUw6c/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">Why RNNs are needed | RNNs Vs ANNs | RNN Part 1</span>
    <span class="video-card__meta">CampusX · YouTube (Hindi)</span>
    <span class="video-card__text">What sequential data is (text, time series, audio, DNA), why an ANN fails on it (variable length, zero-padding cost, lost order), and RNN applications: sentiment, sentence completion, captioning, translation.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=BjWqCcbusMM">
  <img src="https://img.youtube.com/vi/BjWqCcbusMM/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">Recurrent Neural Network | Forward Propagation | Architecture</span>
    <span class="video-card__meta">CampusX · YouTube (Hindi)</span>
    <span class="video-card__text">Input shape (time steps, features), the feedback connection, unfolding through time, the 31-weight example and the compact cell diagram.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=JgnbwKnHMZQ">
  <img src="https://img.youtube.com/vi/JgnbwKnHMZQ/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">RNN Sentiment Analysis | RNN Code Example in Keras | CampusX</span>
    <span class="video-card__meta">CampusX · YouTube (Hindi)</span>
    <span class="video-card__text">Tokenizer, padding, integer encoding vs an Embedding layer, SimpleRNN on IMDB, parameter counts and return_sequences. The Keras tab above is based on it.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=TkOBxzhIySg">
  <img src="https://img.youtube.com/vi/TkOBxzhIySg/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">Types of RNN | Many to Many | One to Many | Many to One RNNs</span>
    <span class="video-card__meta">CampusX · YouTube (Hindi)</span>
    <span class="video-card__text">Many-to-one, one-to-many, many-to-many (same and variable length, encoder–decoder) and one-to-one, each with applications.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=OvCz1acvt-k">
  <img src="https://img.youtube.com/vi/OvCz1acvt-k/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">How Backpropagation works in RNN | Backpropagation Through Time</span>
    <span class="video-card__meta">CampusX · YouTube (Hindi)</span>
    <span class="video-card__text">BPTT on a three-word sentiment example: the easy W_out gradient, then the summed paths for W_in and W_h.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=AWHSZzp96kM">
  <img src="https://img.youtube.com/vi/AWHSZzp96kM/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">Problems with RNN | 100 Days of Deep Learning</span>
    <span class="video-card__meta">CampusX · YouTube (Hindi)</span>
    <span class="video-card__text">Long-term dependency (the Marathi example), vanishing gradients and their fixes, exploding gradients and clipping, and why LSTMs are needed.</span>
  </span>
</a>

## References

1. Bengio, Ducharme, Vincent & Jauvin (2003). *A Neural Probabilistic Language Model.* JMLR 3. <https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf>
2. Mikolov, Karafiát, Burget, Černocký & Khudanpur (2010). *Recurrent neural network based language model.* Interspeech.
3. Mikolov, Deoras, Kombrink, Burget & Černocký (2011). *Empirical Evaluation and Combination of Advanced Language Modeling Techniques.* Interspeech.
4. Werbos (1990). *Backpropagation through time: what it does and how to do it.* Proceedings of the IEEE 78(10).
5. Bengio, Simard & Frasconi (1994). *Learning long-term dependencies with gradient descent is difficult.* IEEE Transactions on Neural Networks 5(2).
6. Pascanu, Mikolov & Bengio (2013). *On the difficulty of training recurrent neural networks.* ICML. <https://arxiv.org/abs/1211.5063>
7. Le, Jaitly & Hinton (2015). *A Simple Way to Initialize Recurrent Networks of Rectified Linear Units.* <https://arxiv.org/abs/1504.00941>
8. Zaremba, Sutskever & Vinyals (2014). *Recurrent Neural Network Regularization.* <https://arxiv.org/abs/1409.2329>
9. Jurafsky & Martin. *Speech and Language Processing* (3rd ed.), Ch. 8 "RNNs and LSTMs". <https://web.stanford.edu/~jurafsky/slp3/>
10. Stanford CS224N, lectures on language models and RNNs. <https://web.stanford.edu/class/cs224n/>
11. LCS2 (IIT Delhi). *Large Language Models* course. <https://lcs2-iitd.github.io/ELL881-AIL821-2401/>
