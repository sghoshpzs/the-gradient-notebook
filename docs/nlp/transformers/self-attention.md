---
title: "Self-Attention: Queries, Keys, Values & Scaled Dot-Product"
status: deep
description: "Self-attention explained step by step: static vs contextual embeddings, queries, keys and values, scaled dot-product attention and why we divide by √d."
---

Word2Vec gives the word *apple* one vector, whether the sentence is about fruit or about phones. Self-attention fixes this. <span class="def">**Self-attention** is a mechanism that takes the **static embeddings** of a sentence as input and produces **contextual embeddings** as output: one new vector per token, built as a weighted mix of all the tokens in the same sentence.</span> So *apple* next to *phones* and *apple* next to *juice* come out different.

This post builds it in order: why static embeddings are not enough, the query–key–value computation step by step on a small example, why there are three separate vectors, and a derivation of the \(\sqrt{d_k}\) in the famous formula. Self-attention is the core of the [Transformer](transformer.md), so this is the post to read slowly.

!!! abstract "Syllabus"
    **LLMs, Unit 1:** Self-attention. **Deep Learning:** Attention, Transformers.

    **Prerequisites:** [Attention: Bahdanau & Luong](../sequence/attention.md) (the query–key–value idea starts there), [Word2Vec](../embeddings/word2vec.md) (static embeddings), dot product, softmax, matrix multiplication, variance of a sum.

!!! info "The experiments on this page"
    Every number and plot here comes from code run for this post: the variance histograms use 1,000 random vector pairs per dimension, the saturation curves average 200 random queries against 10 keys, and the worked examples are printed by the code in the [Code](#code) section. The small vectors and projection matrices in the worked examples are **set by hand** for illustration (real embeddings have hundreds of dimensions), so only the procedure carries over, not the values.

## Where we left off: attention still rides on an RNN

The [attention post](../sequence/attention.md) fixed the **bottleneck** of the encoder–decoder: instead of one context vector for the whole sentence, every decoder step builds its own context \(\mathbf{c}_i = \sum_j \alpha_{ij}\mathbf{h}_j\). But the \(\mathbf{h}_j\) still come from an RNN. Here is what is still wrong after attention is added:

| Problem of RNN seq2seq | Fixed by attention? |
|---|---|
| **Bottleneck:** one vector holds the whole input | Yes: each step looks at all encoder states |
| **Vanishing gradients** over long distances | Partly: attention is a shortcut path from decoder to every encoder state |
| **Sequential:** \(\mathbf{h}_t\) waits for \(\mathbf{h}_{t-1}\), so no parallelism on a GPU | **No** |

The third row is the expensive one. Because training is sequential, an LSTM cannot be trained on internet-scale text in reasonable time. Without huge pre-training there is no transfer learning, and every new task starts from scratch with its own labelled data. The key question is:

> If every decoder state can already reach **all** encoder states through attention, why keep the recurrent links \(\mathbf{h}_{t-1} \to \mathbf{h}_t\) at all?

Remove them and every position can be computed **at the same time**. What remains is attention of a sequence over **itself**: self-attention.

<figure markdown="span" class="slide-fig">
  ![Recap of attention: do we still need recurrence?](img/slides/c61-recap.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> If attention can reach every step, do we still need recurrence? <span class="slide-src">LCS2 Lecture 6.1, slide 6 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

## How the ideas evolved

```mermaid
flowchart TD
    A["Word2Vec / GloVe<br/>one static vector per word"] -- "same vector for 'bank' in every sentence" --> B["RNN encoder + attention<br/>Bahdanau 2014"]
    B -- "still sequential: slow, no large-scale pre-training" --> C["Self-attention with learned Q, K, V<br/>no recurrence, all words in parallel"]
    C -- "dot products grow with d: softmax saturates" --> E["Scaled dot-product attention<br/>divide by √d_k"]
    E -- "one perspective; blind to word order" --> F["Multi-head attention<br/>+ positional encoding"]
```

## 1. Why the Transformer matters

Why is the Transformer worth weeks of study? In short:

| Before 2017 | After the Transformer (Vaswani et al., 2017) |
|---|---|
| A different architecture per data type: ANN (tables), CNN (images), RNN (text) | One architecture for text, images, speech, proteins (ViT, Whisper, AlphaFold 2) |
| Every NLP task trained from scratch | **Transfer learning**: pre-train once (BERT, GPT), fine-tune cheaply |
| Training is sequential | Training is **parallel**, so models scale to billions of parameters |

Its origin story is three papers, each fixing the last one's weakness: **seq2seq** (Sutskever et al., 2014) → **attention** (Bahdanau et al., 2014) → **"Attention Is All You Need"** (Vaswani et al., 2017), which drops recurrence entirely. It also has costs: heavy compute, hunger for data, energy use, and limited interpretability.

!!! failure "Drawback"
    This is history, not mechanism. To see *why* the Transformer can be parallel and still understand context, we need self-attention.

!!! success "What came next"
    The first ingredient: a way to turn **static** word vectors into **contextual** ones.

## 2. The problem: static embeddings store an average meaning

!!! question "Why needed?"
    Every NLP model must turn words into numbers. Word embeddings do this well, but each word gets **one** vector, learned once and reused everywhere.

A 2-d toy embedding makes the problem concrete. Its two dimensions are *taste* and *technology*. Suppose the training data mentions "apple" 10,000 times:

- 9,000 times as a fruit: *"an apple a day keeps the doctor away"*, *"apple is healthy"*
- 1,000 times as a company: *"apple makes great phones"*

Word2Vec learns from all of them together, so the vector of *apple* points mostly towards *taste*. It is an **average** meaning, weighted by how often each sense appears. Now translate:

> *Apple launched a new phone while I was eating an orange.*

Here *apple* is the company, but its static vector says "fruit", and the word *orange* nearby pulls the same way. Two more examples where one word has two meanings: *"I **record** the **record**"* and *"A **bat** flew out of the cave; he hit the ball with a **bat**."*

What we want is a function:

\[
\underbrace{\mathbf{x}_1, \dots, \mathbf{x}_n}_{\text{static embeddings}} \;\xrightarrow{\ \text{self-attention}\ }\; \underbrace{\mathbf{y}_1, \dots, \mathbf{y}_n}_{\text{contextual embeddings}}
\]

one output vector per input word, where each \(\mathbf{y}_i\) depends on the whole sentence.

!!! failure "Drawback"
    A static vector cannot be fixed by training longer: the two senses share one vector by design.

!!! success "What came next"
    Build each word's new vector **from the other words of the same sentence**.

## 3. Self-attention step by step

!!! question "Why needed?"
    We need a rule that rewrites each word's vector using the other words of the same sentence, so that *apple* in *"apple makes phones"* moves towards the company sense.

### The recipe

Every token gets **three** vectors, made from its static embedding \(\mathbf{x}_i\) by three learned matrices. <span class="def">The **query** \(\mathbf{q}_i = \mathbf{x}_i W_Q\) says what token \(i\) is looking for, the **key** \(\mathbf{k}_j = \mathbf{x}_j W_K\) says what token \(j\) offers to be matched on, and the **value** \(\mathbf{v}_j = \mathbf{x}_j W_V\) is what token \(j\) hands over.</span> Then five steps:

| Step | Operation | Shape (n tokens) |
|---|---|---|
| 1. Project | \(Q = XW_Q,\; K = XW_K,\; V = XW_V\) | \(n\times d_k\), \(n\times d_k\), \(n\times d_v\) |
| 2. Score | \(s_{ij} = \mathbf{q}_i\cdot\mathbf{k}_j\), i.e. \(S = QK^\top\) | \(n\times n\) |
| 3. Scale | divide every score by \(\sqrt{d_k}\) (why: [Section 5](#5-why-divide-by-sqrtd_k)) | \(n\times n\) |
| 4. Softmax | each **row** becomes weights that are positive and sum to 1 | \(n\times n\) |
| 5. Mix | \(\mathbf{y}_i = \sum_j a_{ij}\mathbf{v}_j\), i.e. \(Y = AV\) | \(n\times d_v\) |

In one line:

\[
Y = \operatorname{Attention}(Q,K,V) = \operatorname{softmax}_{\text{row}}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V,
\qquad a_{ij} = \frac{\exp(s_{ij}/\sqrt{d_k})}{\sum_{m=1}^{n}\exp(s_{im}/\sqrt{d_k})} .
\]

Here \(X\) is the \(n\times d_{\text{model}}\) matrix of static embeddings (one row per token), \(d_k\) is the length of a query or key, \(d_v\) the length of a value, and \(a_{ij}\) is how much token \(i\) attends to token \(j\).

<figure markdown="span" class="slide-fig">
  ![Self-attention over three inputs with keys, queries and values](img/slides/c61-self-attention.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Self-attention: every position computes a key, query and value, and attends to all positions. <span class="slide-src">LCS2 Lecture 6.1, slide 21 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

### A worked example: *apple makes phones*

!!! example "Worked example: every step with real numbers"
    Toy 4-d static embeddings, with dimensions read as (fruit, tech, action, object):

    | token | \(\mathbf{x}_i\) |
    |---|---|
    | *apple* | (1.0, 0.5, 0.0, 1.0): mostly fruit, as Word2Vec would learn |
    | *makes* | (0.0, 0.0, 1.0, 0.0) |
    | *phones* | (0.0, 1.0, 0.0, 1.0) |

    The projections are \(4\times3\) and **set by hand** so every step can be checked (training would learn them). \(W_Q\) copies (fruit, tech, action) and adds *object* into *tech*; \(W_K\) copies them but doubles *tech*; \(W_V\) just copies (fruit, tech, action). So \(d_k = d_v = 3\).

    **Step 1: project.** Each row of \(X\) times each matrix:

    | token | \(\mathbf{q}_i\) | \(\mathbf{k}_i\) | \(\mathbf{v}_i\) |
    |---|---|---|---|
    | *apple* | (1, 1.5, 0) | (1, 1, 0) | (1, 0.5, 0) |
    | *makes* | (0, 0, 1) | (0, 0, 1) | (0, 0, 1) |
    | *phones* | (0, 2, 0) | (0, 2, 0) | (0, 1, 0) |

    **Step 2: score.** Every query against every key. For example \(\mathbf{q}_{\text{apple}}\cdot\mathbf{k}_{\text{phones}} = 1\cdot0 + 1.5\cdot2 + 0\cdot0 = 3.0\).

    | \(s_{ij}=\mathbf{q}_i\cdot\mathbf{k}_j\) | *apple* | *makes* | *phones* |
    |---|---|---|---|
    | *apple* | 1 + 1.5 = 2.5 | 0 | 3.0 |
    | *makes* | 0 | 1.0 | 0 |
    | *phones* | 2.0 | 0 | 4.0 |

    **Steps 3–4: scale and softmax the row of *apple*.** \(\sqrt{d_k} = \sqrt3 = 1.732\).

    | | *apple* | *makes* | *phones* | total |
    |---|---|---|---|---|
    | \(s/\sqrt3\) | 2.5 / 1.732 = 1.44 | 0.00 | 3.0 / 1.732 = 1.73 | |
    | \(\exp(\cdot)\) | 4.23 | 1.00 | 5.65 | 10.88 |
    | \(a_{\text{apple},j}\) | 4.23 / 10.88 = **0.39** | 1.00 / 10.88 = **0.09** | 5.65 / 10.88 = **0.52** | 1.00 |

    The other rows the same way: *makes* → (0.26, 0.47, 0.26), *phones* → (0.22, 0.07, 0.71).

    **Step 5: mix the values.**

    \[
    \mathbf{y}_{\text{apple}} = 0.39\,(1, 0.5, 0) + 0.09\,(0, 0, 1) + 0.52\,(0, 1, 0) = (0.39,\ 0.71,\ 0.09).
    \]

    Read it in (fruit, tech, action): *apple*'s own value was (1, 0.5, 0). After attention its **fruit** part fell from 1.0 to 0.39 and its **tech** part rose from 0.5 to 0.71, because it put half its attention on *phones*. Same word, new sentence, new vector: that is a contextual embedding.

<figure markdown="span">
  ![Self-attention worked example as matrices](img/qkv-worked.svg){ width="720" }
  <figcaption>The worked example as matrices. Step 1 turns the static embeddings X into Q, K and V. Step 2 scores every query against every key, scales by √3, softmaxes each row and mixes the values. Every row is computed independently, so all tokens are processed in parallel.</figcaption>
</figure>

Nothing here waits for anything else. A 10,000-token document is a few big matrix products on a GPU, where an RNN needs 10,000 sequential steps. That is the main reason Transformers can be trained on so much data.

!!! failure "Drawback 1: order is invisible"
    Shuffle the words and the outputs are shuffled the same way, but otherwise **identical**. We checked this numerically: for 5 random 8-d vectors and a random permutation, the largest difference between "attend, then permute" and "permute, then attend" was \(1.8\times10^{-15}\), i.e. zero up to rounding. So *"the man eats a cheese"* and *"a cheese eats the man"* look the same to self-attention. (Fixed later by [positional encoding](multihead-positional.md).)

!!! failure "Drawback 2: the useful pattern must be learned"
    Our \(W_Q, W_K, W_V\) were chosen by hand to make *apple* look at *phones*. With **random** \(4\times3\) matrices (entries with standard deviation 0.5, seed 0), the same sentence gives fairly flat rows: every weight lies between 0.24 and 0.43. That is an **untrained** layer. Only training on a task (for example, translating the idiom *"piece of cake"* as *"bahut aasaan kaam"*, "a very easy job", rather than the literal *"cake ka tukda"*) sets the matrices so that the right words attend to each other.

!!! success "What came next"
    Why three separate vectors per token, and how big the matrices are in a real model.

## 4. Queries, keys and values

!!! question "Why needed?"
    Why not compare the embeddings directly, \(\mathbf{y}_i = \sum_j \operatorname{softmax}_j(\mathbf{x}_i\cdot\mathbf{x}_j)\,\mathbf{x}_j\)? That version has **no parameters**, so it can never become task-specific. The projections are where learning happens.

### Each word plays three roles

In the parameter-free formula above, the same embedding is used in three different ways:

| Role | Where it appears | What it does |
|---|---|---|
| **Query** | \(\mathbf{x}_i\) on the left of the dot product | asks every word "how similar are you to me?" |
| **Key** | \(\mathbf{x}_j\) on the right of the dot product | answers that question for word \(j\) |
| **Value** | \(\mathbf{x}_j\) in the weighted sum | what word \(j\) actually contributes |

The names come from a **Python dictionary** or from **information retrieval**. In `d = {"a": 2, "b": 3}`, the lookup `d["a"]` compares the *query* `"a"` with every *key* and returns the matching *value*. Attention is a **soft** lookup: the query matches every key a little, and the result is a weighted blend of all the values. In a search engine, the query is what the user types, the keys are each document's keywords, and the value is the part of the document that is returned.

### One vector for three jobs is a bad idea

An analogy: a matrimonial website. Your **embedding** is your full autobiography. Your **key** is your profile: the parts you show others. Your **query** is your search filter: what you look for in others. Your **value** is what you actually share once you match. Uploading the 300-page autobiography as profile, filter and conversation all at once would work badly. And just as a person tunes their profile after seeing who replies, the three roles should be **learned from data**.

### Getting three vectors from one: linear maps

The simplest learnable way to get a new vector from an old one is a **matrix multiplication**. So we learn three matrices, shared by all words. With the embeddings as rows of \(X\) (\(n \times d_{\text{model}}\)):

\[
Q = X W_Q, \quad K = X W_K, \quad V = X W_V, \qquad \operatorname{Attention}(Q,K,V) = \operatorname{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V .
\]

<figure markdown="span">
  ![Shapes of X, the projections, Q, K, V and the output](img/qkv-shapes.svg){ width="720" }
  <figcaption>One head with the paper's sizes (d<sub>model</sub> = 512, d<sub>k</sub> = d<sub>v</sub> = 64) on a 3-word sentence. Only the three projection matrices are learned; the n × n score and weight matrices grow with sentence length.</figcaption>
</figure>

The matrices start random and are trained by backpropagation together with the rest of the network, for example on translation. Two details: the same \(W_Q, W_K, W_V\) are **shared across positions** (as an RNN's weights are shared across time), but each **layer** of a stack has its **own** matrices.

<figure markdown="span">
  ![Query, key and value computation](img/qkv-pipeline.svg){ width="600" }
  <figcaption>From static embeddings to contextual vectors. The three projections are the only learnable part; the scaled dot product and the softmax have no parameters.</figcaption>
</figure>

??? note "Cost of self-attention"
    The score matrix has \(n^2\) entries, each a \(d_k\)-dimensional dot product, so time and memory grow as \(O(n^2 d_k)\). For sentences this is cheap and fully parallel. For a book it is the main bottleneck, which is why "efficient attention" variants exist. An RNN layer costs \(O(n\,d^2)\) but needs \(n\) **sequential** steps.

!!! failure "Drawback"
    The formula now contains a \(\sqrt{d_k}\) that we have not explained, and without it training breaks for realistic \(d_k\).

!!! success "What came next"
    Scaling the scores.

## 5. Why divide by \(\sqrt{d_k}\)?

!!! question "Why needed?"
    Many answers stop at one line: "to avoid unstable gradients." The square root is not an arbitrary choice: it falls out of a short variance calculation. Once you follow the derivation you will also see why the divisor is \(\sqrt{d_k}\) and not \(d_k\).

Throughout, write \(d = d_k\) and assume, as Vaswani et al. (2017) do:

- every component \(q_i\) of the query and \(k_i\) of the key has **mean 0**,
- every component has **variance 1**,
- all components are **independent** of each other.

### Step 1: one term of the dot product has variance 1

The score is a dot product of \(d\) terms:

\[
S = \mathbf{q}\cdot\mathbf{k} = q_1k_1 + q_2k_2 + \cdots + q_dk_d = X_1 + X_2 + \cdots + X_d, \qquad X_i = q_i k_i .
\]

Because \(q_i\) and \(k_i\) are independent, the expectation of their product is the product of expectations:

\[
E[X_i] = E[q_i]\,E[k_i] = 0 \cdot 0 = 0 .
\]

For the variance, use \(\operatorname{Var}(X) = E[X^2] - (E[X])^2\) and \(E[q_i^2] = \operatorname{Var}(q_i) + (E[q_i])^2 = 1 + 0 = 1\) (the same for \(k_i\)):

\[
\operatorname{Var}(X_i) = E[q_i^2 k_i^2] - 0^2 = E[q_i^2]\,E[k_i^2] = 1 \cdot 1 = 1 .
\]

So **every product term has mean 0 and variance 1**.

### Step 2: adding d terms gives variance d

The \(X_i\) are independent, so the variance of their sum is the sum of their variances:

\[
\operatorname{Var}(S) = \operatorname{Var}(X_1) + \operatorname{Var}(X_2) + \cdots + \operatorname{Var}(X_d) = \underbrace{1 + 1 + \cdots + 1}_{d\ \text{times}}
\quad\Longrightarrow\quad \boxed{\operatorname{Var}(S) = d} .
\]

This is the critical point: **the variance of the score grows linearly with the dimension**, and its standard deviation as \(\sqrt d\). At \(d = 64\) a typical score is about \(\pm 8\); at \(d = 512\) about \(\pm 23\).

### Step 3: the scale that brings the variance back to 1

Divide the score by a constant \(a\). Scaling a random variable by \(a\) scales its variance by \(a^2\), \(\operatorname{Var}(aX) = a^2\operatorname{Var}(X)\), so

\[
\operatorname{Var}\!\left(\frac{S}{a}\right) = \frac{\operatorname{Var}(S)}{a^2} = \frac{d}{a^2} .
\]

We want this to be 1, whatever \(d\) is:

\[
\frac{d}{a^2} = 1 \quad\Longrightarrow\quad a^2 = d \quad\Longrightarrow\quad \boxed{a = \sqrt{d}} .
\]

That is where the square root comes from: the variance grows as \(d\), but a divisor acts on the variance **squared**.

<figure markdown="span">
  ![Variance of dot products for d = 3, 100, 1000](img/dot-product-variance.svg){ width="720" }
  <figcaption>1,000 random pairs of standard-normal vectors. Left: the raw dot products have variance 2.9, 97 and 1,016 for d = 3, 100 and 1000 (theory: 3, 100, 1000). Right: after dividing by √d all three have variance about 1 (0.95, 0.97, 1.02).</figcaption>
</figure>

### Why a large variance hurts: the softmax saturates

A softmax of widely spread numbers puts almost all the probability on the largest one. Its gradient is \(\partial p_i / \partial s_j = p_i(\delta_{ij} - p_j)\), which is close to **zero** when one \(p_i \approx 1\) and the rest \(\approx 0\). The other words then get almost no gradient, and the layer stops learning to attend to them.

<figure markdown="span">
  ![Softmax saturation with and without scaling](img/softmax-saturation.svg){ width="720" }
  <figcaption>One random query against 10 random keys, averaged over 200 trials. Without scaling (red), the largest weight climbs to 0.96 by d = 512 and the size of the softmax gradient (Frobenius norm of the Jacobian) shrinks from 0.34 to 0.054. With scaling (blue) both stay flat: top weight about 0.31, gradient about 0.35.</figcaption>
</figure>

### Why \(\sqrt{d_k}\) and not \(d_k\)?

Dividing by \(d\) over-corrects. By the same rule,

\[
\operatorname{Var}\!\left(\frac{S}{d}\right) = \frac{d}{d^2} = \frac{1}{d} \;\xrightarrow{\ d\to\infty\ }\; 0 .
\]

At \(d = 64\) the scores now have standard deviation \(1/8 = 0.125\): they are all close to 0, so every \(\exp(\cdot)\) is close to 1 and the softmax is **nearly uniform**. Each token just averages all the others, whatever the query says, and this gets worse as \(d\) grows. Only \(\sqrt d\) keeps the scores at the same spread for every \(d\).

!!! example "The three choices, measured"
    One standard-normal query against 10 keys, 200 trials (seed 0). A uniform softmax over 10 keys would give a top weight of 0.10.

    | divisor | \(d\) | std of scores | mean top weight | softmax gradient norm |
    |---|---|---|---|---|
    | none | 64 | 8.09 | 0.85 | 0.17 |
    | \(\sqrt d = 8\) | 64 | 1.01 | 0.31 | 0.35 |
    | \(d = 64\) | 64 | 0.13 | 0.12 | 0.30 |
    | none | 512 | 22.76 | 0.96 | 0.06 |
    | \(\sqrt d \approx 22.6\) | 512 | 1.01 | 0.33 | 0.35 |
    | \(d = 512\) | 512 | 0.04 | 0.11 | 0.30 |

    No scaling: nearly one-hot and a small gradient (at \(d = 64\), \(\sqrt d\) gives about 2× more; at 512, about 6×). Dividing by \(d\): the softmax gradient looks healthy, but only because a uniform softmax is not saturated; the weights are almost all 0.10 to 0.12, so attention cannot pick out anything, and the gradient that reaches \(W_Q\) and \(W_K\) is multiplied by \(1/d\) instead of \(1/\sqrt d\). \(\sqrt d\) gives the same, selective behaviour at every size.

Why not just use small embeddings so that the variance stays small? Because a short vector holds less information. Scaling keeps the long vector and fixes only the range of the scores.

??? note "The exact assumptions, and what the paper says"
    The derivation assumes independent components with zero mean and unit variance. Real query and key components are neither independent nor unit-variance, so \(\sqrt{d_k}\) is a principled **choice**, not an exact correction. Vaswani et al. (2017, footnote 4) give exactly this variance argument, and note that additive and dot-product attention perform similarly for small \(d_k\), while unscaled dot-product attention does worse for large \(d_k\). Others call the scaling "an engineering hack"; both views are fair.

!!! failure "Drawback"
    The formula is now complete, but it is still hard to *see* what it does.

!!! success "What came next"
    A picture.

## 6. Geometric intuition: *money* pulls *bank*

Take the 2-word sentences *money bank* and *river bank* with hand-set 2-d vectors *money* = (2, 0.2), *river* = (0.2, 2), *bank* = (1, 1), and simple projections (\(W_Q\) mixes the two axes slightly, \(W_K = 1.2\,I\), \(W_V = I\)). Our code gives:

| Sentence | score of *bank* with the context word | score with itself | weights of *bank* | \(\mathbf{y}_{\text{bank}}\) |
|---|---|---|---|---|
| *money bank* | 2.24 | 2.04 | 0.55 money, 0.45 bank | (1.55, 0.56) |
| *river bank* | 2.24 | 2.04 | 0.55 river, 0.45 bank | (0.56, 1.55) |

<figure markdown="span">
  ![money pulls bank, river pulls bank](img/geometric-pull.svg){ width="680" }
  <figcaption>The output is a weighted sum of value vectors, so it lies between them (parallelogram rule). The static bank (grey) is pulled towards money in one sentence and towards river in the other, so the two contextual banks point in different directions.</figcaption>
</figure>

Think of this as **gravity**: each word pulls the others towards itself, with a strength set by the query–key similarity. Which pulls are strong is learned through \(W_Q\) and \(W_K\); where the pull leads is set by \(W_V\).

!!! failure "Drawback"
    In this toy the two sentences give *the same* weights (0.55/0.45), because the setup is symmetric. Real, useful patterns come only from training, which the [Transformer post](transformer.md) does.

## 7. Why is it called "attention", and why "self"?

This is a common interview question. The clearest answer puts the formulas side by side.

| | Luong attention (seq2seq) | Self-attention |
|---|---|---|
| scores | \(e_{ij} = \mathbf{s}_i\cdot\mathbf{h}_j\) | \(s_{ij} = \mathbf{q}_i\cdot\mathbf{k}_j\) |
| weights | \(\alpha_{ij} = \operatorname{softmax}_j(e_{ij})\) | \(w_{ij} = \operatorname{softmax}_j(s_{ij})\) |
| output | \(\mathbf{c}_i = \sum_j \alpha_{ij}\mathbf{h}_j\) | \(\mathbf{y}_i = \sum_j w_{ij}\mathbf{v}_j\) |
| the query is | decoder state \(\mathbf{s}_i\) | \(\mathbf{q}_i\), from the same sentence |
| keys and values are | encoder states \(\mathbf{h}_j\) (the same vectors for both) | \(\mathbf{k}_j, \mathbf{v}_j\), from the same sentence |

The three equations match, so it **is** attention. The difference is where the vectors come from. <span class="def">Bahdanau and Luong attention is **inter-sequence**: an English sentence and a Hindi sentence attend to each other.</span> <span class="def">Self-attention is **intra-sequence**: a sentence attends to **itself**.</span> And where the old attention used the same \(\mathbf{h}_j\) as key and value, self-attention separates them with \(W_K\) and \(W_V\).

??? note "Self-attention is linear in the values"
    For fixed weights, \(\mathbf{y}_i = \sum_j w_{ij} W_V^\top \mathbf{x}_j = W_V^\top \sum_j w_{ij}\mathbf{x}_j\) is a **linear** function of the inputs. The weights are a non-linear (softmax) function of the inputs, but the mixing step is linear. So the Transformer follows every attention layer with a **position-wise feed-forward network** that adds non-linearity. A useful picture: attention is *message passing* (fetching from memory), and the feed-forward network is the *processing unit*.

## 8. Limitations, and what came next

<figure markdown="span" class="slide-fig">
  ![Four elements needed to go from self-attention to Transformers](img/slides/c61-four-fixes.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> What self-attention still lacks: positional encoding, multiple heads, nonlinearities and masked decoding. <span class="slide-src">LCS2 Lecture 6.1, slide 29 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

!!! failure "What self-attention alone cannot do"
    - **Order-blind.** It sees a sentence as a set of words (checked above to \(10^{-15}\)).
    - **One perspective.** One set of \(W_Q, W_K\) gives one attention pattern per sentence. In *"The man saw the astronomer with a telescope"*, who has the telescope? One pattern must pick one reading.
    - **Linear mixing.** Without a feed-forward layer after it, stacking adds little.
    - **Quadratic cost** in sentence length.
    - **Interpretation is debated.** Attention weights are tempting to read as explanations. Jain & Wallace (2019) argue that they often are not; Wiegreffe & Pinter (2019) argue that they sometimes are.

!!! success "What came next"
    - [Multi-head attention and positional encoding](multihead-positional.md) fix the first two.
    - The [Transformer](transformer.md) adds feed-forward layers, residual connections, layer normalisation, masking and cross-attention, and stacks it all into an encoder and a decoder.

## Code

All four tabs were run for this post (NumPy 2.5, PyTorch 2.15, TensorFlow 2.22 on CPU). The PyTorch and TensorFlow tabs check themselves against the hand-written formula and print `True`.

=== "From scratch (NumPy)"

    ```python
    import numpy as np
    np.set_printoptions(precision=2, suppress=True)

    def softmax(S):
        S = S - S.max(axis=-1, keepdims=True)        # subtract the row max for numerical safety
        E = np.exp(S)
        return E / E.sum(axis=-1, keepdims=True)

    def self_attention(X, Wq, Wk, Wv):
        Q, K, V = X @ Wq, X @ Wk, X @ Wv             # (n, d_k), (n, d_k), (n, d_v)
        S = Q @ K.T / np.sqrt(K.shape[1])            # (n, n) scaled scores
        A = softmax(S)                               # each row sums to 1
        return A @ V, A                              # (n, d_v) contextual vectors

    # "apple makes phones": toy 4-d static embeddings (fruit, tech, action, object)
    X = np.array([[1.0, 0.5, 0.0, 1.0],    # apple
                  [0.0, 0.0, 1.0, 0.0],    # makes
                  [0.0, 1.0, 0.0, 1.0]])   # phones

    # hand-set 4x3 projections (training would learn these)
    Wq = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 0]], float)
    Wk = np.array([[1, 0, 0], [0, 2, 0], [0, 0, 1], [0, 0, 0]], float)
    Wv = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]], float)
    print(X @ Wq @ (X @ Wk).T)  # scores: [[2.5 0. 3.] [0. 1. 0.] [2. 0. 4.]]
    Y, A = self_attention(X, Wq, Wk, Wv)
    print(A)                    # [[0.39 0.09 0.52] [0.26 0.47 0.26] [0.22 0.07 0.71]]
    print(Y[0])                 # y_apple: [0.39 0.71 0.09]

    # random projections: an untrained layer gives fairly flat rows
    rng = np.random.default_rng(0)
    Wq, Wk, Wv = (rng.normal(0, 0.5, (4, 3)) for _ in range(3))
    print(self_attention(X, Wq, Wk, Wv)[1])   # every weight between 0.24 and 0.43

    # why sqrt(d) and not d: one query against 10 keys, 200 trials
    rng = np.random.default_rng(0)
    for d in (64, 512):
        q = rng.standard_normal((200, d)); k = rng.standard_normal((200, 10, d))
        S = np.einsum("td,tkd->tk", q, k)
        for name, a in (("none", 1), ("sqrt d", np.sqrt(d)), ("d", d)):
            print(d, name, round(S.std() / a, 2), round(softmax(S / a).max(1).mean(), 2))
    # 64:  none 8.09 0.85 | sqrt d 1.01 0.31 | d 0.13 0.12
    # 512: none 22.76 0.96 | sqrt d 1.01 0.33 | d 0.04 0.11
    ```

=== "PyTorch built-in (library)"

    ```python
    import torch, torch.nn.functional as F
    torch.manual_seed(0)
    X = torch.tensor([[1.0, 0.5, 0.0, 1.0],
                      [0.0, 0.0, 1.0, 0.0],
                      [0.0, 1.0, 0.0, 1.0]])
    Wq, Wk, Wv = (torch.nn.Linear(4, 4, bias=False) for _ in range(3))
    Q, K, V = Wq(X), Wk(X), Wv(X)

    # library version: a fused, memory-efficient kernel
    Y = F.scaled_dot_product_attention(Q[None], K[None], V[None])[0]

    # the same thing by hand
    A = torch.softmax(Q @ K.T / K.shape[-1] ** 0.5, dim=-1)
    print(torch.allclose(Y, A @ V, atol=1e-6))   # True
    ```

=== "PyTorch module"

    ```python
    import math, torch, torch.nn as nn

    class SelfAttention(nn.Module):
        def __init__(self, d_model, d_k):
            super().__init__()
            self.Wq = nn.Linear(d_model, d_k, bias=False)
            self.Wk = nn.Linear(d_model, d_k, bias=False)
            self.Wv = nn.Linear(d_model, d_k, bias=False)

        def forward(self, x):                      # x: (batch, n, d_model)
            Q, K, V = self.Wq(x), self.Wk(x), self.Wv(x)
            S = Q @ K.transpose(-2, -1) / math.sqrt(Q.size(-1))
            A = S.softmax(dim=-1)                  # (batch, n, n)
            return A @ V, A

    sa = SelfAttention(d_model=512, d_k=64)
    y, a = sa(torch.randn(2, 10, 512))
    print(y.shape, a.shape)    # torch.Size([2, 10, 64]) torch.Size([2, 10, 10])
    ```

=== "TensorFlow"

    ```python
    import numpy as np, tensorflow as tf
    X = tf.constant([[1.0, 0.5, 0.0, 1.0],
                     [0.0, 0.0, 1.0, 0.0],
                     [0.0, 1.0, 0.0, 1.0]])[None]          # (1, 3, 4)
    Wq, Wk, Wv = (tf.keras.layers.Dense(4, use_bias=False) for _ in range(3))
    Q, K, V = Wq(X), Wk(X), Wv(X)
    A = tf.nn.softmax(tf.matmul(Q, K, transpose_b=True) / np.sqrt(4.0), axis=-1)
    Y = tf.matmul(A, V)

    # Keras built-in: Attention() computes softmax(Q K^T) V without scaling,
    # so we scale the query first to match.
    Y2 = tf.keras.layers.Attention()([Q / np.sqrt(4.0), V, K])
    print(np.allclose(Y, Y2, atol=1e-6))   # True
    ```

## Exam-style questions

??? question "Q1. What is the difference between a static and a contextual embedding? Give an example where a static embedding fails."
    A static embedding (Word2Vec, GloVe) gives a word one vector, learned once and reused in every sentence. A contextual embedding is recomputed for each sentence from the surrounding words. In *"Apple launched a new phone while I was eating an orange"*, the static vector of *apple* mostly reflects the fruit sense (if the training data mentions the fruit more often), so a translator may mistranslate it. Self-attention mixes in *launched* and *phone* and moves it towards the company sense.

??? question "Q2. Write self-attention in matrix form for an n-token sentence with d_model-dimensional embeddings. Give every shape. Why is it parallel?"
    \(Q = XW_Q\), \(K = XW_K\) (\(n\times d_k\)), \(V = XW_V\) (\(n\times d_v\)), with \(W_Q, W_K\): \(d_{\text{model}}\times d_k\) and \(W_V\): \(d_{\text{model}}\times d_v\). Scores \(S = QK^\top/\sqrt{d_k}\) (\(n\times n\)), weights \(A = \operatorname{softmax}_{\text{row}}(S)\) (\(n\times n\)), output \(Y = AV\) (\(n\times d_v\)). No row depends on another row's result, so the whole sentence is a few matrix products done at once on a GPU. An RNN needs \(n\) sequential steps because \(\mathbf{h}_t\) needs \(\mathbf{h}_{t-1}\).

??? question "Q3. A token has query q = (1, 1.5, 0). The three keys are (1, 1, 0), (0, 0, 1) and (0, 2, 0), and the values (1, 0.5, 0), (0, 0, 1) and (0, 1, 0). Compute its attention weights and output."
    Scores: \(1+1.5 = 2.5\), \(0\), \(3.0\). Divide by \(\sqrt3 = 1.732\): 1.44, 0, 1.73. Exponentials: 4.23, 1.00, 5.65, total 10.88. Weights: 0.39, 0.09, 0.52 (sum 1). Output: \(0.39(1,0.5,0) + 0.09(0,0,1) + 0.52(0,1,0) = (0.39, 0.71, 0.09)\). This is *apple* in *"apple makes phones"*: its tech component rises from 0.5 to 0.71.

??? question "Q4. Why does self-attention need W_Q, W_K and W_V? What problem remains even with them?"
    Without them, \(\mathbf{y}_i = \sum_j \operatorname{softmax}_j(\mathbf{x}_i\cdot\mathbf{x}_j)\mathbf{x}_j\) has no learnable parameters: the contextual vectors are fixed by the embeddings and cannot adapt to a task (the "piece of cake" idiom). The projections are what training tunes. Still remaining: **order-blindness**. Permuting the input only permutes the output, so word order is lost; positional encodings fix this.

??? question "Q5. Explain the roles of query, key and value with an analogy. Why not use one vector for all three?"
    Dictionary lookup: the query is compared with every key, and the values of matching keys are returned; attention does this softly and returns a weighted blend. Matrimonial-site analogy: query = what you search for, key = your profile, value = what you share after a match. One vector for all three forces the same features to serve as "what I look for", "what I advertise" and "what I give", which are different jobs. Separate learned projections let each one specialise.

??? question "Q6. Prove that the dot product of two d-dimensional vectors with independent N(0,1) components has variance d. What scaling restores unit variance?"
    Each term \(q_m k_m\) has \(E[q_m k_m] = E[q_m]E[k_m] = 0\) and \(\operatorname{Var}(q_m k_m) = E[q_m^2]E[k_m^2] - 0 = 1\). The \(d\) terms are independent, so their variances add: \(\operatorname{Var}(\mathbf{q}\cdot\mathbf{k}) = d\). Since \(\operatorname{Var}(cX) = c^2\operatorname{Var}(X)\), multiplying by \(c = 1/\sqrt{d}\) gives variance 1. Our simulation gave 2.9, 97 and 1,016 for d = 3, 100 and 1000.

??? question "Q7. Why do we divide the scores by √d_k and not by d_k? Give the variance in each case for d_k = 64."
    Raw score variance is \(d_k = 64\) (std 8). Dividing by \(a\) gives variance \(d_k/a^2\). With \(a = \sqrt{d_k} = 8\): \(64/64 = 1\) for every \(d_k\). With \(a = d_k = 64\): \(64/64^2 = 1/64\) (std 0.125), which shrinks towards 0 as \(d_k\) grows. Scores near 0 make the softmax nearly uniform, so every token just averages the others. In our runs with 10 keys the top weight was 0.85 unscaled, 0.31 with \(\sqrt{d}\) and 0.12 with \(d\) (uniform is 0.10).

??? question "Q8. What goes wrong in training if the scores are not scaled? Refer to the softmax gradient."
    Large-variance scores make the softmax nearly one-hot. Its Jacobian \(p_i(\delta_{ij} - p_j)\) is then close to zero everywhere, so almost no gradient reaches the scores (and hence \(W_Q, W_K\)), and words with small weights are effectively never learned from. In our runs with 10 keys the top weight reached 0.96 at d = 512 and the gradient norm fell from 0.34 to 0.054; with scaling it stayed near 0.35.

??? question "Q9. A Transformer has d_model = 512 and 8 heads. Give the shapes of W_Q, Q, QKᵀ and the output for one head and a 20-token sentence."
    \(d_k = 512/8 = 64\). \(W_Q\): \(512\times64\). \(Q = XW_Q\): \(20\times64\). \(QK^\top\) and the weights: \(20\times20\). Output \(\operatorname{softmax}(\cdot)V\): \(20\times64\). The 8 heads are concatenated to \(20\times512\) and projected by \(W_O\) (see the [next post](multihead-positional.md)).

??? question "Q10. Why is self-attention called 'attention', and why 'self'?"
    Its three equations (dot-product scores, softmax weights, weighted sum) are those of Luong attention, with the query in the role of the decoder state and keys/values in the role of the encoder states. "Self" because query, keys and values all come from the **same** sequence (intra-sequence), whereas Bahdanau/Luong attention relates **two** sequences (inter-sequence).

??? question "Q11. Show that self-attention is linear in its inputs once the weights are fixed. Why does the Transformer need a feed-forward layer?"
    \(\mathbf{y}_i = \sum_j w_{ij}W_V^\top\mathbf{x}_j = W_V^\top(\sum_j w_{ij}\mathbf{x}_j)\): a weighted average followed by a linear map. Only the weights depend non-linearly on the inputs. A position-wise feed-forward network with ReLU after each attention layer supplies the non-linear processing.

## Further learning

<a class="video-card" href="https://www.youtube.com/watch?v=BjRVS2wTtcA">
  <img src="https://img.youtube.com/vi/BjRVS2wTtcA/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">Introduction to Transformers | Transformers Part 1</span>
    <span class="video-card__meta">CampusX · YouTube · Hindi</span>
    <span class="video-card__text">What a Transformer is, its impact (NLP, transfer learning, multimodal, GenAI), its origin story in three papers, a timeline, and its advantages, costs and future. Section 1 summarises it.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=XnGGmvpDLA0">
  <img src="https://img.youtube.com/vi/XnGGmvpDLA0/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">What is Self Attention | Transformers Part 2 | CampusX</span>
    <span class="video-card__meta">CampusX · YouTube · Hindi</span>
    <span class="video-card__text">From one-hot and bag-of-words to word embeddings, why embeddings store an average meaning (the apple example), and self-attention as a static-to-contextual function.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=-tCKPl_8Xb8">
  <img src="https://img.youtube.com/vi/-tCKPl_8Xb8/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">Self Attention in Transformers | Deep Learning | Simple Explanation with Code!</span>
    <span class="video-card__meta">CampusX · YouTube · Hindi</span>
    <span class="video-card__text">Builds self-attention from first principles (weighted sums, dot-product similarity, softmax, matrix form), then query/key/value through the dictionary and matrimonial-site analogies. Section 4 uses the analogies.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=r7mAt0iVqwo">
  <img src="https://img.youtube.com/vi/r7mAt0iVqwo/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">Scaled Dot Product Attention | Why do we scale Self Attention?</span>
    <span class="video-card__meta">CampusX · YouTube · Hindi</span>
    <span class="video-card__text">Why the variance of dot products grows with dimension, how that saturates the softmax, and the step-by-step derivation of the √d_k scaling. Section 5 reproduces its histograms.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=5ZgGuujZSbs">
  <img src="https://img.youtube.com/vi/5ZgGuujZSbs/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">Self Attention Geometric Intuition | How to Visualize Self Attention | CampusX</span>
    <span class="video-card__meta">CampusX · YouTube · Hindi</span>
    <span class="video-card__text">A 2-d walk-through of "money bank": the projections move the vectors, and the output vector is pulled towards the context word.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=o4ZVA0TuDRg">
  <img src="https://img.youtube.com/vi/o4ZVA0TuDRg/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">Why is Self Attention called &quot;Self&quot;? | Self Attention Vs Luong Attention in Depth Lecture | CampusX</span>
    <span class="video-card__meta">CampusX · YouTube · Hindi</span>
    <span class="video-card__text">An interview question answered by comparing Luong attention and self-attention equation by equation. Section 7 summarises it.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=RI1YX4xgAAI">
  <img src="https://img.youtube.com/vi/RI1YX4xgAAI/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LLMs | Introduction to Transformer: Self-Attention and Multi-Head Attention | Lec 6.1</span>
    <span class="video-card__meta">LCS2, IIT Delhi (Prof. Tanmoy Chakraborty) · YouTube</span>
    <span class="video-card__text">Why remove recurrence once attention exists, queries/keys/values through information retrieval, multi-head attention, why attention is linear and needs a feed-forward layer, masking and cross-attention.</span>
  </span>
</a>

## References

1. Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser & Polosukhin (2017). *Attention Is All You Need.* NeurIPS. <https://arxiv.org/abs/1706.03762>
2. Bahdanau, Cho & Bengio (2014). *Neural Machine Translation by Jointly Learning to Align and Translate.* <https://arxiv.org/abs/1409.0473>
3. Luong, Pham & Manning (2015). *Effective Approaches to Attention-based Neural Machine Translation.* <https://arxiv.org/abs/1508.04025>
4. Cheng, Dong & Lapata (2016). *Long Short-Term Memory-Networks for Machine Reading* (intra-attention). <https://arxiv.org/abs/1601.06733>
5. Jain & Wallace (2019). *Attention is not Explanation.* NAACL. <https://arxiv.org/abs/1902.10186>
6. Wiegreffe & Pinter (2019). *Attention is not not Explanation.* EMNLP. <https://arxiv.org/abs/1908.04626>
7. Jurafsky & Martin. *Speech and Language Processing* (3rd ed.), Ch. 9 "The Transformer". <https://web.stanford.edu/~jurafsky/slp3/>
8. Alammar, J. (2018). *The Illustrated Transformer.* <https://jalammar.github.io/illustrated-transformer/>
9. PyTorch documentation: `torch.nn.functional.scaled_dot_product_attention`. <https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html>
