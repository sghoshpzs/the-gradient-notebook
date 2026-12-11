---
title: "Self-Attention: Queries, Keys, Values & Scaled Dot-Product"
status: deep
---

Word2Vec gives the word *bank* one vector, whether the sentence is about money or about a river. **Self-attention** fixes this. <span class="def">Every word looks at every other word in the same sentence, decides how much each one matters, and rebuilds its own vector as a weighted mix of theirs.</span> The result is a **contextual embedding**: *bank* next to *money* and *bank* next to *river* come out different.

This post builds self-attention the way the CampusX lectures do, **from first principles**, as if we were inventing it. We start with a version that has no parameters, see why it is not enough, add the query, key and value projections, and then explain the \(\sqrt{d_k}\) in the famous formula. Self-attention is the core of the [Transformer](transformer.md), so this is the post to read slowly.

!!! abstract "Syllabus"
    **LLMs, Unit 1:** Self-attention. **Deep Learning:** Attention, Transformers.

    **Prerequisites:** [Attention: Bahdanau & Luong](../sequence/attention.md) (the query–key–value idea starts there), [Word2Vec](../embeddings/word2vec.md) (static embeddings), dot product, softmax, matrix multiplication, variance of a sum.

!!! info "The experiments on this page"
    Every number and plot here comes from code run for this post: the variance histograms use 1,000 random vector pairs per dimension, the saturation curves average 200 random queries against 10 keys, and the worked examples are printed by the code in the [Code](#code) section. The small vectors in the worked examples are **made up** for illustration (real embeddings have hundreds of dimensions), so only the procedure carries over, not the values.

## Where we left off: attention still rides on an RNN

The [attention post](../sequence/attention.md) fixed the **bottleneck** of the encoder–decoder: instead of one context vector for the whole sentence, every decoder step builds its own context \(\mathbf{c}_i = \sum_j \alpha_{ij}\mathbf{h}_j\). But the \(\mathbf{h}_j\) still come from an RNN. The LCS2 lecture lists what is still wrong after attention is added:

| Problem of RNN seq2seq | Fixed by attention? |
|---|---|
| **Bottleneck:** one vector holds the whole input | Yes: each step looks at all encoder states |
| **Vanishing gradients** over long distances | Partly: attention is a shortcut path from decoder to every encoder state |
| **Sequential:** \(\mathbf{h}_t\) waits for \(\mathbf{h}_{t-1}\), so no parallelism on a GPU | **No** |

The third row is the expensive one. Because training is sequential, an LSTM cannot be trained on internet-scale text in reasonable time. Without huge pre-training there is no transfer learning, and every new task starts from scratch with its own labelled data. The LCS2 lecture asks the key question:

> If every decoder state can already reach **all** encoder states through attention, why keep the recurrent links \(\mathbf{h}_{t-1} \to \mathbf{h}_t\) at all?

Remove them and every position can be computed **at the same time**. What remains is attention of a sequence over **itself**: self-attention.

## How the ideas evolved

```mermaid
flowchart TD
    A["Word2Vec / GloVe<br/>one static vector per word"] -- "same vector for 'bank' in every sentence" --> B["RNN encoder + attention<br/>Bahdanau 2014"]
    B -- "still sequential: slow, no large-scale pre-training" --> C["Self-attention<br/>no recurrence, all words in parallel"]
    C -- "no learnable parameters: general, not task-specific" --> D["Q, K, V projections<br/>W_Q, W_K, W_V"]
    D -- "dot products grow with d: softmax saturates" --> E["Scaled dot-product attention<br/>divide by √d_k"]
    E -- "one perspective; blind to word order" --> F["Multi-head attention<br/>+ positional encoding"]
```

## 1. Why the Transformer matters

The CampusX series opens with a full lecture on *why* the Transformer is worth weeks of study. In short:

| Before 2017 | After the Transformer (Vaswani et al., 2017) |
|---|---|
| A different architecture per data type: ANN (tables), CNN (images), RNN (text) | One architecture for text, images, speech, proteins (ViT, Whisper, AlphaFold 2) |
| Every NLP task trained from scratch | **Transfer learning**: pre-train once (BERT, GPT), fine-tune cheaply |
| Training is sequential | Training is **parallel**, so models scale to billions of parameters |

Its origin story is three papers, each fixing the last one's weakness: **seq2seq** (Sutskever et al., 2014) → **attention** (Bahdanau et al., 2014) → **"Attention Is All You Need"** (Vaswani et al., 2017), which drops recurrence entirely. The lecture also lists the costs: heavy compute, hunger for data, energy use, and limited interpretability.

!!! failure "Drawback"
    This is history, not mechanism. To see *why* the Transformer can be parallel and still understand context, we need self-attention.

!!! success "What came next"
    The first ingredient: a way to turn **static** word vectors into **contextual** ones.

## 2. The problem: static embeddings store an average meaning

!!! question "Why needed?"
    Every NLP model must turn words into numbers. Word embeddings do this well, but each word gets **one** vector, learned once and reused everywhere.

The CampusX lecture makes the problem concrete with a 2-d toy embedding whose two dimensions are *taste* and *technology*. Suppose the training data mentions "apple" 10,000 times:

- 9,000 times as a fruit: *"an apple a day keeps the doctor away"*, *"apple is healthy"*
- 1,000 times as a company: *"apple makes great phones"*

Word2Vec learns from all of them together, so the vector of *apple* points mostly towards *taste*. It is an **average** meaning, weighted by how often each sense appears. Now translate:

> *Apple launched a new phone while I was eating an orange.*

Here *apple* is the company, but its static vector says "fruit", and the word *orange* nearby pulls the same way. The LCS2 lecture gives two more examples where one word has two meanings: *"I **record** the **record**"* and *"A **bat** flew out of the cave; he hit the ball with a **bat**."*

What we want is a function:

\[
\underbrace{\mathbf{e}_1, \dots, \mathbf{e}_n}_{\text{static embeddings}} \;\xrightarrow{\ \text{self-attention}\ }\; \underbrace{\mathbf{y}_1, \dots, \mathbf{y}_n}_{\text{contextual embeddings}}
\]

one output vector per input word, where each \(\mathbf{y}_i\) depends on the whole sentence.

!!! failure "Drawback"
    A static vector cannot be fixed by training longer: the two senses share one vector by design.

!!! success "What came next"
    Build each word's new vector **from the other words of the same sentence**.

## 3. Self-attention from first principles

!!! question "Why needed?"
    We need a rule that rewrites *bank* differently in *"money bank grows"* and *"river bank flows"*, using only the sentence itself.

### Step 1: a word is a weighted sum of its neighbours

Write the new *bank* as a mix of the words around it:

\[
\mathbf{y}_{\text{bank}} = 0.2\,\mathbf{e}_{\text{money}} + 0.7\,\mathbf{e}_{\text{bank}} + 0.1\,\mathbf{e}_{\text{grows}}
\]

"*bank* is 70% itself, 20% money and 10% grows." In *river bank flows* the same rule mixes in *river* instead, so the two *bank*s now differ. In general:

\[
\mathbf{y}_i = \sum_{j=1}^{n} w_{ij}\,\mathbf{e}_j, \qquad \sum_j w_{ij} = 1 .
\]

### Step 2: the weights come from similarity

How much should *bank* take from *money*? As much as the two are **related**, and the cheapest similarity between vectors is the **dot product**. With the lecture's 2-d vectors \(\mathbf{a} = (6, 1)\), \(\mathbf{b} = (4, 2)\) and \(\mathbf{c} = (1, 5)\): \(\mathbf{a}\cdot\mathbf{b} = 26\) but \(\mathbf{a}\cdot\mathbf{c} = 11\), because \(\mathbf{a}\) and \(\mathbf{b}\) point in similar directions.

Raw dot products can be any size and even negative, so we pass each word's row of scores through a **softmax**, which makes them positive and sum to 1:

\[
s_{ij} = \mathbf{e}_i \cdot \mathbf{e}_j, \qquad w_{ij} = \frac{\exp(s_{ij})}{\sum_{k}\exp(s_{ik})}, \qquad \mathbf{y}_i = \sum_j w_{ij}\,\mathbf{e}_j .
\]

!!! example "Worked example: *money bank grows* with no parameters"
    Take made-up 4-d embeddings: *money* = (0.9, 0.1, 0.8, 0.0), *bank* = (0.6, 0.5, 0.5, 0.1), *grows* = (0.1, 0.9, 0.3, 0.7). The NumPy code in the Code section prints:

    | | money | bank | grows |
    |---|---|---|---|
    | **scores** for *bank*, \(s_{2j}\) | 0.99 | 0.87 | 0.73 |
    | **weights** for *bank*, \(w_{2j}\) | 0.38 | 0.33 | 0.29 |

    So \(\mathbf{y}_{\text{bank}} = 0.38\,\mathbf{e}_{\text{money}} + 0.33\,\mathbf{e}_{\text{bank}} + 0.29\,\mathbf{e}_{\text{grows}} = (0.57, 0.47, 0.55, 0.24)\).

    Notice two things. First, *bank* takes **more** from *money* (0.38) than from itself (0.33), because *money* has a larger norm and so a larger dot product. Raw dot products reward long vectors, not only similar ones. Second, the result is a **blend** of all three words; nothing here decides which blend is useful for a task. Both issues are handled once the model has learned projections.

### Step 3: do every word at once

Stack the \(n\) embeddings as rows of a matrix \(E\) (\(n \times d\)). Then all the scores, weights and outputs are three matrix operations:

\[
S = E E^{\top} \;(n\times n), \qquad W = \operatorname{softmax}_{\text{row}}(S), \qquad Y = W E \;(n \times d).
\]

Nothing in this computation waits for anything else. A 10,000-word document is one big matrix product on a GPU, where an RNN would need 10,000 sequential steps. That is the main reason Transformers can be trained on so much data.

<figure markdown="span">
  ![Self-attention as matrix operations](img/self-attention-matrix.svg){ width="720" }
  <figcaption>Self-attention without parameters on the worked example: scores \(EE^\top\), a row-wise softmax, and the weighted sum \(WE\). Every row is computed independently, so all words are processed in parallel.</figcaption>
</figure>

!!! failure "Drawback 1: order is invisible"
    Shuffle the words and the outputs are shuffled the same way, but otherwise **identical**. We checked this numerically: for 5 random 8-d vectors and a random permutation, the largest difference between "attend, then permute" and "permute, then attend" was \(1.8\times10^{-15}\), i.e. zero up to rounding. So *"the man eats a cheese"* and *"a cheese eats the man"* look the same to self-attention. (Fixed later by [positional encoding](multihead-positional.md).)

!!! failure "Drawback 2: nothing to learn"
    There are **no parameters**. The weights depend only on the fixed embeddings, so the contextual vectors are **general**, the same for every task. The CampusX example: to translate the idiom *"piece of cake"* into Hindi you need *"bahut aasaan kaam"* (a very easy job), not the literal *"cake ka tukda"*. Only training on translation data can teach the model to attend that way, and there is nothing here to train.

!!! success "What came next"
    Add learnable parameters, in the only place they can go: the inputs of the two dot-product steps. (The softmax has no parameters.)

## 4. Queries, keys and values

!!! question "Why needed?"
    Self-attention must become **task-specific**, so it needs weights that backpropagation can tune.

### Each word plays three roles

Look again at \(\mathbf{y}_i = \sum_j \operatorname{softmax}_j(\mathbf{e}_i\cdot\mathbf{e}_j)\,\mathbf{e}_j\). The same embedding is used in three different ways:

| Role | Where it appears | What it does |
|---|---|---|
| **Query** | \(\mathbf{e}_i\) on the left of the dot product | asks every word "how similar are you to me?" |
| **Key** | \(\mathbf{e}_j\) on the right of the dot product | answers that question for word \(j\) |
| **Value** | \(\mathbf{e}_j\) in the weighted sum | what word \(j\) actually contributes |

The names come from a **Python dictionary** (CampusX) or from **information retrieval** (LCS2). In `d = {"a": 2, "b": 3}`, the lookup `d["a"]` compares the *query* `"a"` with every *key* and returns the matching *value*. Attention is a **soft** lookup: the query matches every key a little, and the result is a weighted blend of all the values. In a search engine, the query is what the user types, the keys are each document's keywords, and the value is the part of the document that is returned.

### One vector for three jobs is a bad idea

CampusX's analogy is a matrimonial website. Your **embedding** is your full autobiography. Your **key** is your profile: the parts you show others. Your **query** is your search filter: what you look for in others. Your **value** is what you actually share once you match. Uploading the 300-page autobiography as profile, filter and conversation all at once would work badly. And just as a person tunes their profile after seeing who replies, the three roles should be **learned from data**.

### Getting three vectors from one: linear maps

The simplest learnable way to get a new vector from an old one is a **matrix multiplication**. So we learn three matrices, shared by all words. With the embeddings as rows of \(X\) (\(n \times d_{\text{model}}\)):

\[
Q = X W_Q, \quad K = X W_K, \quad V = X W_V, \qquad \operatorname{Attention}(Q,K,V) = \operatorname{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V .
\]

<figure markdown="span">
  ![Shapes of X, the projections, Q, K, V and the output](img/qkv-shapes.svg){ width="720" }
  <figcaption>One head with the paper's sizes (d<sub>model</sub> = 512, d<sub>k</sub> = d<sub>v</sub> = 64) on a 3-word sentence. Only the three projection matrices are learned; the n × n score and weight matrices grow with sentence length.</figcaption>
</figure>

The matrices start random and are trained by backpropagation together with the rest of the network, for example on translation. LCS2 adds two details: the same \(W_Q, W_K, W_V\) are **shared across positions** (as an RNN's weights are shared across time), but each **layer** of a stack has its **own** matrices.

<figure markdown="span">
  ![Query, key and value computation](img/qkv-pipeline.svg){ width="600" }
  <figcaption>From static embeddings to contextual vectors. The three projections are the only learnable part; the scaled dot product and the softmax have no parameters.</figcaption>
</figure>

!!! example "Worked example: the same sentence with random \(W_Q, W_K, W_V\)"
    With three random \(4\times4\) matrices (entries with standard deviation 0.5, seed 0), the attention weights of *money bank grows* become almost uniform: every weight lies between 0.30 and 0.37. That is what an **untrained** attention layer looks like: it has no reason yet to prefer any word. Training on a task is what sharpens these rows. Section 6 shows hand-set projections that do something meaningful.

??? note "Cost of self-attention"
    The score matrix has \(n^2\) entries, each a \(d_k\)-dimensional dot product, so time and memory grow as \(O(n^2 d_k)\). For sentences this is cheap and fully parallel. For a book it is the main bottleneck, which is why "efficient attention" variants exist. An RNN layer costs \(O(n\,d^2)\) but needs \(n\) **sequential** steps.

!!! failure "Drawback"
    The formula now contains a \(\sqrt{d_k}\) that we have not explained, and without it training breaks for realistic \(d_k\).

!!! success "What came next"
    Scaling the scores.

## 5. Why divide by \(\sqrt{d_k}\)?

!!! question "Why needed?"
    Many answers stop at one line: "to avoid unstable gradients." The CampusX lecture works out *why* the gradients become unstable, and it comes down to the nature of the dot product.

### Dot products of long vectors have large variance

Let the components of \(\mathbf{q}\) and \(\mathbf{k}\) be independent with mean 0 and variance 1. Then each product \(q_m k_m\) has mean 0 and variance 1, and the dot product adds \(d_k\) of them:

\[
\operatorname{Var}(\mathbf{q}\cdot\mathbf{k}) = \operatorname{Var}\Big(\sum_{m=1}^{d_k} q_m k_m\Big) = \sum_{m=1}^{d_k}\operatorname{Var}(q_m k_m) = d_k .
\]

So the **spread of the scores grows with the dimension**. Since \(\operatorname{Var}(cY) = c^2\operatorname{Var}(Y)\), dividing by \(c = \sqrt{d_k}\) brings the variance back to 1 for every \(d_k\).

<figure markdown="span">
  ![Variance of dot products for d = 3, 100, 1000](img/dot-product-variance.svg){ width="720" }
  <figcaption>1,000 random pairs of standard-normal vectors. Left: the raw dot products have variance 2.9, 97 and 1,016 for d = 3, 100 and 1000 (theory: 3, 100, 1000). Right: after dividing by √d all three have variance about 1 (0.95, 0.97, 1.02).</figcaption>
</figure>

### Large scores make the softmax saturate

A softmax of widely spread numbers puts almost all the probability on the largest one. Its gradient is \(\partial p_i / \partial s_j = p_i(\delta_{ij} - p_j)\), which is close to **zero** when one \(p_i \approx 1\) and the rest \(\approx 0\). The other words then get almost no gradient, and the layer stops learning to attend to them.

<figure markdown="span">
  ![Softmax saturation with and without scaling](img/softmax-saturation.svg){ width="720" }
  <figcaption>One random query against 10 random keys, averaged over 200 trials. Without scaling (red), the largest weight climbs to 0.96 by d = 512 and the size of the softmax gradient (Frobenius norm of the Jacobian) shrinks from 0.34 to 0.054. With scaling (blue) both stay flat: top weight about 0.31, gradient about 0.35.</figcaption>
</figure>

The CampusX analogy: in a classroom where heights vary wildly, the teacher only sees the raised hands of the tallest students, and the short ones never get answered. Scaling seats everyone so that all hands are visible.

!!! example "Numbers at the paper's size"
    In the original Transformer each head has \(d_k = 64\). In our runs, unscaled scores at \(d = 64\) give a mean top weight of **0.87** and a gradient norm of **0.16**; scaled scores give **0.32** and **0.35**, about **2.2× more gradient**. At \(d = 512\) the gap is about **6.5×**.

Why not just use small embeddings so that the variance stays small? Because a short vector holds less information. Scaling keeps the long vector and fixes only the range of the scores.

??? note "The exact assumptions, and what the paper says"
    The derivation assumes independent components with zero mean and unit variance. Real query and key components are neither independent nor unit-variance, so \(\sqrt{d_k}\) is a principled **choice**, not an exact correction. Vaswani et al. (2017, footnote 4) give exactly this variance argument, and note that additive and dot-product attention perform similarly for small \(d_k\), while unscaled dot-product attention does worse for large \(d_k\). The LCS2 lecture calls the scaling "an engineering hack"; both views are fair.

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

CampusX describes this as **gravity**: each word pulls the others towards itself, with a strength set by the query–key similarity. Which pulls are strong is learned through \(W_Q\) and \(W_K\); where the pull leads is set by \(W_V\).

!!! failure "Drawback"
    In this toy the two sentences give *the same* weights (0.55/0.45), because the setup is symmetric. Real, useful patterns come only from training, which the [Transformer post](transformer.md) does.

## 7. Why is it called "attention", and why "self"?

This is a common interview question. The CampusX lecture answers it by putting the formulas side by side.

| | Luong attention (seq2seq) | Self-attention |
|---|---|---|
| scores | \(e_{ij} = \mathbf{s}_i\cdot\mathbf{h}_j\) | \(s_{ij} = \mathbf{q}_i\cdot\mathbf{k}_j\) |
| weights | \(\alpha_{ij} = \operatorname{softmax}_j(e_{ij})\) | \(w_{ij} = \operatorname{softmax}_j(s_{ij})\) |
| output | \(\mathbf{c}_i = \sum_j \alpha_{ij}\mathbf{h}_j\) | \(\mathbf{y}_i = \sum_j w_{ij}\mathbf{v}_j\) |
| the query is | decoder state \(\mathbf{s}_i\) | \(\mathbf{q}_i\), from the same sentence |
| keys and values are | encoder states \(\mathbf{h}_j\) (the same vectors for both) | \(\mathbf{k}_j, \mathbf{v}_j\), from the same sentence |

The three equations match, so it **is** attention. The difference is where the vectors come from. <span class="def">Bahdanau and Luong attention is **inter-sequence**: an English sentence and a Hindi sentence attend to each other.</span> <span class="def">Self-attention is **intra-sequence**: a sentence attends to **itself**.</span> And where the old attention used the same \(\mathbf{h}_j\) as key and value, self-attention separates them with \(W_K\) and \(W_V\).

??? note "Self-attention is linear in the values (LCS2)"
    For fixed weights, \(\mathbf{y}_i = \sum_j w_{ij} W_V^\top \mathbf{x}_j = W_V^\top \sum_j w_{ij}\mathbf{x}_j\) is a **linear** function of the inputs. The weights are a non-linear (softmax) function of the inputs, but the mixing step is linear. So the Transformer follows every attention layer with a **position-wise feed-forward network** that adds non-linearity. LCS2's picture: attention is *message passing* (fetching from memory), and the feed-forward network is the *processing unit*.

## 8. Limitations, and what came next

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

    # "money bank grows": toy 4-d static embeddings
    X = np.array([[0.9, 0.1, 0.8, 0.0],    # money
                  [0.6, 0.5, 0.5, 0.1],    # bank
                  [0.1, 0.9, 0.3, 0.7]])   # grows

    # step 1: no parameters at all (Q = K = V = X, no scaling)
    A0 = softmax(X @ X.T)
    print(A0[1])            # weights of bank: [0.38 0.33 0.29]
    print(A0[1] @ X)        # y_bank:          [0.57 0.47 0.55 0.24]

    # step 2: learnable projections (random here; training would set them)
    rng = np.random.default_rng(0)
    Wq, Wk, Wv = (rng.normal(0, 0.5, (4, 4)) for _ in range(3))
    Y, A = self_attention(X, Wq, Wk, Wv)
    print(A)                # every weight between 0.30 and 0.37: untrained
    ```

=== "PyTorch built-in (library)"

    ```python
    import torch, torch.nn.functional as F
    torch.manual_seed(0)
    X = torch.tensor([[0.9, 0.1, 0.8, 0.0],
                      [0.6, 0.5, 0.5, 0.1],
                      [0.1, 0.9, 0.3, 0.7]])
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
    X = tf.constant([[0.9, 0.1, 0.8, 0.0],
                     [0.6, 0.5, 0.5, 0.1],
                     [0.1, 0.9, 0.3, 0.7]])[None]          # (1, 3, 4)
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

??? question "Q2. Write self-attention without parameters in matrix form for an n-word sentence with d-dimensional embeddings. Give every shape. Why is it parallel?"
    \(S = EE^\top\) (\(n\times n\)), \(W = \operatorname{softmax}_{\text{row}}(S)\) (\(n\times n\)), \(Y = WE\) (\(n\times d\)). No row depends on another row's result, so the whole sentence is three matrix operations done at once on a GPU. An RNN needs \(n\) sequential steps because \(\mathbf{h}_t\) needs \(\mathbf{h}_{t-1}\).

??? question "Q3. Give two problems of parameter-free self-attention and the fix for each."
    (1) **No learnable parameters:** the contextual vectors are general and cannot adapt to a task (the "piece of cake" idiom). Fix: learn \(W_Q, W_K, W_V\). (2) **Order-blind:** permuting the input only permutes the output, so word order is lost. Fix: add positional encodings to the embeddings.

??? question "Q4. Explain the roles of query, key and value with an analogy. Why not use one vector for all three?"
    Dictionary lookup: the query is compared with every key, and the values of matching keys are returned; attention does this softly and returns a weighted blend. Matrimonial-site analogy: query = what you search for, key = your profile, value = what you share after a match. One vector for all three forces the same features to serve as "what I look for", "what I advertise" and "what I give", which are different jobs. Separate learned projections let each one specialise.

??? question "Q5. Prove that the dot product of two d-dimensional vectors with independent N(0,1) components has variance d. What scaling restores unit variance?"
    Each term \(q_m k_m\) has \(E[q_m k_m] = E[q_m]E[k_m] = 0\) and \(\operatorname{Var}(q_m k_m) = E[q_m^2]E[k_m^2] - 0 = 1\). The \(d\) terms are independent, so their variances add: \(\operatorname{Var}(\mathbf{q}\cdot\mathbf{k}) = d\). Since \(\operatorname{Var}(cX) = c^2\operatorname{Var}(X)\), multiplying by \(c = 1/\sqrt{d}\) gives variance 1. Our simulation gave 2.9, 97 and 1,016 for d = 3, 100 and 1000.

??? question "Q6. What goes wrong in training if the scores are not scaled? Refer to the softmax gradient."
    Large-variance scores make the softmax nearly one-hot. Its Jacobian \(p_i(\delta_{ij} - p_j)\) is then close to zero everywhere, so almost no gradient reaches the scores (and hence \(W_Q, W_K\)), and words with small weights are effectively never learned from. In our runs with 10 keys the top weight reached 0.96 at d = 512 and the gradient norm fell from 0.34 to 0.054; with scaling it stayed near 0.35.

??? question "Q7. A Transformer has d_model = 512 and 8 heads. Give the shapes of W_Q, Q, QKᵀ and the output for one head and a 20-token sentence."
    \(d_k = 512/8 = 64\). \(W_Q\): \(512\times64\). \(Q = XW_Q\): \(20\times64\). \(QK^\top\) and the weights: \(20\times20\). Output \(\operatorname{softmax}(\cdot)V\): \(20\times64\). The 8 heads are concatenated to \(20\times512\) and projected by \(W_O\) (see the [next post](multihead-positional.md)).

??? question "Q8. Why is self-attention called 'attention', and why 'self'?"
    Its three equations (dot-product scores, softmax weights, weighted sum) are those of Luong attention, with the query in the role of the decoder state and keys/values in the role of the encoder states. "Self" because query, keys and values all come from the **same** sequence (intra-sequence), whereas Bahdanau/Luong attention relates **two** sequences (inter-sequence).

??? question "Q9. Show that self-attention is linear in its inputs once the weights are fixed. Why does the Transformer need a feed-forward layer?"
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
    <span class="video-card__text">The first-principles derivation this post follows: weighted sums, dot-product similarity, softmax, the matrix form, then query/key/value through the dictionary and matrimonial-site analogies.</span>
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
