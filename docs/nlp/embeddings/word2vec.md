---
title: "Word2Vec: Skip-gram, CBOW & Negative Sampling"
status: deep
description: "Word2Vec explained step by step: CBOW, skip-gram, negative sampling and subsampling, with worked numbers, Python code and exam-style questions."
---

**Word2Vec** (Mikolov et al., 2013) turns every word into a short list of numbers, about 100 of them, so that words with similar meanings get similar numbers. The trick: it never tries to learn *meaning* directly. It plays a guessing game, *"which words appear near this word?"*, and the meaning falls out as a side effect.

We start with **what** an embedding is and **what it can do**, then build up **how** it is trained, one step at a time. The maths is kept in collapsible boxes so the main story stays easy to follow.

!!! abstract "Syllabus"
    **Speech & NLP, Unit 1:** Word2Vec. **LLMs, Unit 1:** Word embeddings. **Information Retrieval, Module 5:** Word embeddings in IR. **Deep Learning:** shallow neural networks.

    **Prerequisites:** [Sparse Word Vectors](sparse-vectors.md), dot product, softmax, sigmoid.

!!! info "All examples are real"
    Every neighbour, similarity, analogy and plot on this page comes from a skip-gram model **trained for this post** on *text8*, the first 17 million words of English Wikipedia (100 dimensions, window 5, 5 epochs). Section 8 shows how to train it yourself.

## 1. What is a word embedding?

<span class="def">A **word embedding** is any technique that turns a word into a vector of real numbers, so that words with similar meanings end up close together.</span> You have already met some of them:

```mermaid
flowchart TD
    E["Word embeddings<br/>word → vector"] --> F["Frequency-based<br/>numbers come from counting"]
    E --> P["Prediction-based<br/>numbers come from a model's predictions"]
    F --> F1["Bag-of-Words · TF-IDF"]
    F --> F2["GloVe (matrix factorization)"]
    P --> P1["Word2Vec: CBOW, skip-gram"]
    P --> P2["fastText · contextual models"]
```

### Intuition: hand-made features

Suppose our whole vocabulary is *king, queen, man, woman, monkey*. Describe each word with features we choose ourselves:

| Word | gender (male = 1) | wealth | power | weight | can speak |
|---|---|---|---|---|---|
| king | 1 | 1 | 1 | 0.8 | 1 |
| queen | 0 | 1 | 0.7 | 0.4 | 1 |
| man | 1 | 0.3 | 0.2 | 0.6 | 1 |
| woman | 0 | 0.3 | 0.2 | 0.5 | 1 |
| monkey | 1 | 0 | 0 | 0.3 | 0 |

Each row is a **vector**, and vector arithmetic now means something:

\[
\text{king} - \text{man} + \text{woman} = (0,\ 1,\ 1,\ 0.7,\ 1) \;\approx\; \text{queen} = (0,\ 1,\ 0.7,\ 0.4,\ 1)
\]

!!! failure "Why we can't do this by hand"
    A real vocabulary has **millions** of words. Nobody can hand-craft features for all of them.

!!! success "What Word2Vec does instead"
    A small neural network **learns** around 100–300 features automatically from raw text. The catch is that the features have **no names**: we only know feature F₁ = 0.21, F₂ = −0.43, …, not that F₁ means "gender".

We can still peek at what the learned features capture by colouring each number: red for positive, blue for negative.

<figure markdown="span">
  ![Colour strips of learned embeddings](img/embedding-strips.svg){ width="760" }
  <figcaption>The first 50 of 100 learned dimensions for seven words (our text8 model). Rows that look alike are similar words: king–queen correlate at 0.71, boy–girl at 0.65, but king–water only at 0.10. Dimension 8 is positive for every person and negative for <i>water</i>: it behaves a bit like a "person vs thing" feature that nobody programmed.</figcaption>
</figure>

### Why Word2Vec beats Bag-of-Words and TF-IDF

| | Bag-of-Words / TF-IDF | Word2Vec |
|---|---|---|
| **Meaning** | *happy* and *joyful* are unrelated columns | similar words get similar vectors |
| **Size** | one dimension per vocabulary word (10k–1M) | 100–300 dimensions, so computation is faster |
| **Density** | mostly zeros (sparse) | almost every number is non-zero (dense), giving compact features that are easier for downstream models to learn from |

## 2. What can Word2Vec do? (demo)

Before looking inside, here is what the trained vectors can do.

!!! example "Most similar words"
    | Word | Top 5 neighbours (cosine similarity) |
    |---|---|
    | car | cars 0.81 · driver 0.77 · motorcycle 0.77 · **automobile 0.76** · truck 0.73 |
    | computer | computers 0.82 · computing 0.76 · bootstrap 0.76 · hardware 0.76 · microcontroller 0.76 |
    | india | pakistan 0.80 · bangladesh 0.77 · indian 0.75 · malaysia 0.75 · lanka 0.75 |

!!! example "Similarity and odd one out"
    | Pair | Similarity | | Group | Odd one out |
    |---|---|---|---|---|
    | cat, dog | 0.65 | | breakfast, lunch, dinner, car | **car** |
    | man, woman | 0.65 | | india, france, germany, banana | **banana** |
    | cat, car | 0.32 | | python, java, perl, snake | **snake** |
    | | | | red, green, blue, monday | **monday** |

!!! example "Analogies by vector arithmetic"
    | Query | Top answer |
    |---|---|
    | delhi − india + japan | **tokyo** |
    | bigger − big + small | **smaller** |
    | king − man + woman | throne, then **queen** (2nd) |

Nobody told the model that Tokyo is Japan's capital or that *smaller* is a comparative. It learned all of this from which words appear near which.

!!! tip "Two ways to get vectors"
    1. **Use a pre-trained model.** Google's *GoogleNews-vectors-negative300* has 300-dim vectors for 3 million words and phrases, trained on about 100 billion words of news: `gensim.downloader.load("word2vec-google-news-300")` (≈1.6 GB).
    2. **Train your own** on your domain's text, as in section 8. This is better when your vocabulary is specialised: medical notes, legal text, or the books of a TV series.

## 3. The big idea: learn by playing a guessing game

<span class="def">The **distributional hypothesis**: *"You shall know a word by the company it keeps"* (Firth, 1957).</span> Two words that appear in **similar contexts** get **similar vectors**:

> The **football** player ran fast.
> The **hockey** player ran fast.

*football* and *hockey* fill the same slot, so the model learns they are similar (both sports). Likewise, *car* and *automobile* keep appearing near *engine*, *drove* and *garage*.

Word2Vec turns this into a **fake task**:

```mermaid
flowchart LR
    A["Raw text<br/>(no labels needed)"] --> B["Fake task:<br/>predict nearby words"]
    B --> C["Train a tiny network<br/>with one weight matrix<br/>per role"]
    C --> D["Throw away<br/>the predictions"]
    D --> E["Keep the weights<br/>= word embeddings ✓"]
```

!!! tip "Key insight"
    We don't care how well the model predicts neighbours. We care that, **to** predict neighbours well, it is forced to give similar words similar vectors. The embeddings are a **by-product**.

This is **self-supervised learning**: the text supplies its own "labels", so any amount of raw text can be used.

<figure markdown="span" class="slide-fig">
  ![CBOW and skip-gram architectures](img/slides/c41-cbow-sg.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> The two Word2Vec models: CBOW predicts the middle word, skip-gram predicts the surrounding words (figure from Mikolov et al., 2013). <span class="slide-src">LCS2 Lecture 4.1, slide 28 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

## 4. Step 1: Turn text into training examples

Slide a **window** (here ±2 words) over the text. The word in the middle is the **centre** (target) word; the words around it are its **context**.

```mermaid
flowchart LR
    w1["<span style='color:#1f1f1f'>the</span>"] --- w2["<span style='color:#1f1f1f'>cat</span>"] --- w3(("<span style='color:#fff'>drinks</span>")) --- w4["<span style='color:#1f1f1f'>warm</span>"] --- w5["<span style='color:#1f1f1f'>milk</span>"]
    style w3 fill:#3c5ac8,color:#fff
    style w2 fill:#dfe6fb,color:#1f1f1f
    style w4 fill:#dfe6fb,color:#1f1f1f
    style w1 fill:#dfe6fb,color:#1f1f1f
    style w5 fill:#dfe6fb,color:#1f1f1f
```

*Centre = **drinks**; context (±2) = the, cat, warm, milk. Then the window slides one word to the right and repeats.*

A window of **3** words means one context word on each side; a window of **5** means two on each side, and so on. Every slide produces new training examples, so a book becomes millions of examples with no human labelling.

From this one window, the two Word2Vec architectures create different examples:

| Architecture | Input | Predict | Examples from this window |
|---|---|---|---|
| **CBOW** (Continuous Bag of Words) | the context words | the centre word | 1: *(the, cat, warm, milk) → drinks* |
| **Skip-gram** | the centre word | each context word | 4: *drinks → the*, *drinks → cat*, *drinks → warm*, *drinks → milk* |

## 5. Step 2: CBOW, step by step

CBOW is a neural network with **no hidden activation**: just two weight matrices, \(W\) (input → hidden) and \(W'\) (hidden → output).

- **V** = vocabulary size, **N** = embedding size (100–300).
- Multiplying a one-hot vector by \(W\) just **picks one row** of \(W\). That row *is* the word's embedding.
- After training, **\(W\) is the embedding table**. (\(W'\) holds a second, "context" vector per word.)

Here is one complete training step, with real numbers, for the context *(cat, warm)* and target *drinks* (vocabulary of 5 words, embedding size 3):

<figure markdown="span">
  ![CBOW forward pass with numbers](img/cbow-forward-pass.svg){ width="780" }
  <figcaption>One CBOW step. The one-hot inputs select the rows of W for <i>cat</i> and <i>warm</i> (blue lines); their average is the hidden layer h. Multiplying by W′ gives a score for every word, and softmax turns the scores into probabilities. The model gives the target <i>drinks</i> only 0.230, so the loss is 1.47, and backpropagation adjusts both matrices.</figcaption>
</figure>

!!! tip "Where is the embedding?"
    <span class="def">The embedding of a word is **the set of weights connecting its input node to the hidden layer**, i.e. its row of \(W\).</span> In the figure, *cat*'s embedding is (0.5, 0.1, 0.3). With 3 hidden nodes every word gets 3 numbers; with 300 hidden nodes, 300 numbers. The hidden-layer size **is** the embedding size you choose.

??? note "CBOW formulas"
    \[
    \mathbf{h} = \frac{1}{2m}\sum_{\substack{-m\le j\le m\\ j\ne 0}} \mathbf{v}_{w_{t+j}}, \qquad
    P(w_t \mid \text{context}) = \frac{\exp(\mathbf{u}_{w_t}^{\top}\mathbf{h})}{\sum_{w \in V}\exp(\mathbf{u}_{w}^{\top}\mathbf{h})}
    \]

    Here \(\mathbf{v}_w\) is a row of \(W\) (input vector) and \(\mathbf{u}_w\) a column of \(W'\) (output vector).

## 6. Step 3: Skip-gram, CBOW in reverse

Skip-gram takes **one** word and predicts **each** of its neighbours separately.

```mermaid
flowchart LR
    C["drinks<br/>(one-hot)"] -- "× W" --> V["v_drinks<br/>1 × N"]
    V -- "× W′ + softmax" --> O1["P(the)"]
    V -- "× W′ + softmax" --> O2["P(cat)"]
    V -- "× W′ + softmax" --> O3["P(warm)"]
    V -- "× W′ + softmax" --> O4["P(milk)"]
```

??? note "Skip-gram objective and its gradient"
    Maximize the log-probability of every context word given its centre word, over a corpus of \(T\) words and window \(m\):

    \[
    J = \frac{1}{T}\sum_{t=1}^{T}\sum_{\substack{-m\le j\le m\\ j\ne 0}} \log P(w_{t+j}\mid w_t),
    \qquad
    P(o\mid c) = \frac{\exp(\mathbf{u}_o^{\top}\mathbf{v}_c)}{\sum_{w\in V}\exp(\mathbf{u}_w^{\top}\mathbf{v}_c)}
    \]

    For one pair, the gradient with respect to the centre vector is

    \[
    \frac{\partial(-\log P(o\mid c))}{\partial \mathbf{v}_c} = \underbrace{\sum_{w} P(w\mid c)\,\mathbf{u}_w}_{\text{what the model expects}} - \underbrace{\mathbf{u}_o}_{\text{what it saw}}
    \]

    So \(\mathbf{v}_c\) moves towards the real neighbour and away from the model's current guess. The expectation sums over **all** \(V\) words, which is the speed problem below.

**CBOW vs skip-gram, measured on text8 (same settings):**

| | Skip-gram | CBOW |
|---|---|---|
| Predicts | neighbours from the centre word | centre word from its neighbours |
| Training time | 192 s | **63 s** (3× faster) |
| Analogy accuracy | **27.9%** | 22.9% |
| Word similarity (WordSim-353, ρ) | **0.68** | 0.64 |
| Rare word *sitar* → neighbours | *tabla, shankar* ✓ | *kora, rockabilly* |
| Use when | rare words matter, accuracy matters | speed matters, frequent words matter |

Skip-gram is better at rare words because each rare word is a centre word with its own updates. In CBOW it is averaged with its neighbours and its signal gets diluted.

!!! note "Advice differs between sources"
    Some tutorials recommend CBOW for small datasets (because it is faster) and skip-gram for large ones. The original authors put it the other way round: skip-gram *works well with small data and represents rare words well*, while CBOW is *several times faster with slightly better accuracy for frequent words*. On a new project, try both: it is one flag (`sg=1` / `sg=0`).

## 7. Step 4: Make it fast with negative sampling

<figure markdown="span" class="slide-fig">
  ![Positive and negative skip-gram examples for apricot](img/slides/c41-neg-examples.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> For each positive (target, context) pair, k negative pairs are sampled (example from SLP3). <span class="slide-src">LCS2 Lecture 4.1, slide 40 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Moving apricot towards jam and away from aardvark](img/slides/c41-learning.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Training pulls the target towards its context words and pushes it away from the sampled noise words. <span class="slide-src">LCS2 Lecture 4.1, slide 44 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

!!! failure "The problem"
    The softmax divides by a sum over **all** \(V\) words. With \(V = 71{,}290\) (our model) and 17 million words × 10 neighbours each, that is far too slow.

!!! success "The fix: ask an easier question"
    Replace *"which of 71,290 words is the neighbour?"* with a **yes/no** question: *"is this word a real neighbour, or a random word?"* That is a **binary classifier**. We only need to score the real neighbour plus a few (\(K = 5\)–\(20\)) random **negative** words.

**Example** (Jurafsky & Martin's): *"… lemon, a [tablespoon of **apricot** jam, a] pinch …"*, centre = **apricot**, window ±2.

| Positive pairs (real neighbours) | Negative pairs (random words, K = 2 each) |
|---|---|
| apricot, tablespoon | apricot, aardvark · apricot, my |
| apricot, of | apricot, where · apricot, coaxial |
| apricot, jam | apricot, seven · apricot, forever |
| apricot, a | apricot, dear · apricot, if |

The classifier says "real neighbour" with probability \(\sigma(\mathbf{u}_c^{\top}\mathbf{v}_w)\): **large dot product = probably a real neighbour**.

\[
\mathcal{L} = -\log \sigma(\mathbf{u}_{\text{pos}}^{\top}\mathbf{v}_w) \;-\; \sum_{k=1}^{K}\log \sigma(-\mathbf{u}_{\text{neg}_k}^{\top}\mathbf{v}_w)
\qquad \sigma(x) = \frac{1}{1+e^{-x}}
\]

In words: **pull** the real pair together, **push** the random pairs apart.

**How negatives are chosen.** Sample by frequency raised to the power 3/4:

\[
P_n(w) \propto \operatorname{count}(w)^{3/4}
\]

This gives rare words a fair chance of being picked. Without it, nearly every negative would be *the*, *of* or *and*.

??? example "Worked example: one training step by hand (d = 3, K = 2, η = 0.5)"
    \(\mathbf{v}_w = (0.2, -0.1, 0.4)\), real neighbour \(\mathbf{u}_{\text{pos}} = (0.3, 0.2, 0.1)\), negatives \(\mathbf{u}_1 = (-0.2, 0.4, 0.1)\), \(\mathbf{u}_2 = (0.1, -0.3, -0.2)\).

    | | Dot product | Probability the model assigns | Ideal |
    |---|---|---|---|
    | real pair | 0.080 | \(\sigma(0.080) = 0.520\) | 1 |
    | negative 1 | −0.040 | \(\sigma(+0.040) = 0.510\) "not neighbour" | 1 |
    | negative 2 | −0.030 | \(\sigma(+0.030) = 0.507\) "not neighbour" | 1 |

    Loss \(= -\ln 0.520 - \ln 0.510 - \ln 0.507 = 2.006\).

    Gradient \(\nabla_{\mathbf{v}_w} = (0.520-1)\mathbf{u}_{\text{pos}} + 0.490\,\mathbf{u}_1 + 0.493\,\mathbf{u}_2 = (-0.193, -0.048, -0.098)\), so \(\mathbf{v}_w \leftarrow \mathbf{v}_w - 0.5\nabla = (0.296, -0.076, 0.449)\).

    After also updating the three context vectors, the real pair's probability rises from 0.520 to **0.544** and the loss falls from 2.006 to **1.896**. Repeat a billion times.

??? note "Gradients of the negative-sampling loss"
    With \(s_+ = \mathbf{u}_{\text{pos}}^{\top}\mathbf{v}_w\) and \(s_k = \mathbf{u}_k^{\top}\mathbf{v}_w\):

    \[
    \frac{\partial \mathcal{L}}{\partial \mathbf{v}_w} = (\sigma(s_+)-1)\,\mathbf{u}_{\text{pos}} + \sum_k \sigma(s_k)\,\mathbf{u}_k, \quad
    \frac{\partial \mathcal{L}}{\partial \mathbf{u}_{\text{pos}}} = (\sigma(s_+)-1)\,\mathbf{v}_w, \quad
    \frac{\partial \mathcal{L}}{\partial \mathbf{u}_k} = \sigma(s_k)\,\mathbf{v}_w
    \]

    Only \(K+2\) vectors change per example, instead of all \(V\).

??? note "The alternative: hierarchical softmax"
    Put the vocabulary at the leaves of a binary (Huffman) tree. \(P(w\mid c)\) becomes a product of about \(\log_2 V\) left/right sigmoid decisions along the path to \(w\), so the cost drops from \(O(V)\) to \(O(\log V)\): about 17 steps for 100k words. Frequent words get shorter paths. Negative sampling is simpler and usually gives better vectors for frequent words.

### Skip the boring words: subsampling

*the* is about 6% of all text8 tokens. A pair like *(car, the)* teaches nothing about *car*. With a window of 10, every *the* we drop removes 10 useless training pairs. Each occurrence of word \(w\) is thrown away with probability

\[
P_{\text{drop}}(w) = 1 - \sqrt{\frac{t}{f(w)}}, \qquad t \approx 10^{-5}
\]

<figure markdown="span">
  ![Negative-sampling distribution and subsampling](img/sampling.svg){ width="760" }
  <figcaption>Left: the 3/4 power makes <i>the</i> about 4× less likely and <i>sitar</i> about 4× more likely to be drawn as a negative. Right: subsampling drops 99% of <i>the</i>, 70% of <i>car</i>, and none of rare words like <i>sitar</i>.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Probability of keeping a word in subsampling](img/slides/c41-subsampling.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Subsampling: the probability of keeping a word falls as its frequency rises. <span class="slide-src">LCS2 Lecture 4.1, slide 51 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

## 8. Step 5: Train your own

```mermaid
flowchart TD
    T["Raw text<br/>17M words"] --> V["Vocabulary<br/>keep words seen ≥ 5×<br/>→ 71,290 words"] --> S["Subsample<br/>frequent words"] --> W["Slide window<br/>make pairs"] --> N["Add K random<br/>negatives per pair"] --> G["SGD updates"] --> E["Embedding table W<br/>71,290 × 100"]
```

| Setting | Our value | Typical range | What it controls |
|---|---|---|---|
| `vector_size` | 100 | 100–300 | how many "features" per word |
| `window` | 5 | 2–10 | small = similar *grammar* (good, bad); large = similar *topic* (car, engine) |
| `negative` | 5 | 5–20 small data · 2–5 big data | random words per real pair |
| `sample` | 1e-4 | 1e-3 – 1e-5 | how aggressively to drop frequent words |
| `min_count` | 5 | 2–10 | rarer words are ignored |
| `epochs` | 5 | 5–15 | passes over the corpus |
| `sg` | 1 | 0 or 1 | 1 = skip-gram, 0 = CBOW |

The gensim tab in [Code](#code) below is the exact script used. On a 2-core laptop it trains in about 3 minutes.

**The usual workflow** (the same for any corpus: Wikipedia, a TV-show script, the *Game of Thrones* books):

```mermaid
flowchart TD
    A["Read text files"] --> B["Split into sentences<br/>nltk.sent_tokenize"] --> C["Clean & tokenize<br/>gensim simple_preprocess"] --> D["Word2Vec(...)<br/>build_vocab()"] --> E["train(epochs)"] --> F["Explore: most_similar,<br/>doesnt_match, similarity,<br/>PCA plot"]
```

!!! tip "How to get better embeddings"
    1. **More training data.** This matters most.
    2. **More dimensions** (`vector_size` 100 → 300), if you have enough data.
    3. **A larger window** for topical similarity, at the cost of slower training.
    4. **Remove stop words** or use subsampling, so that plots and neighbours aren't dominated by *the, of, and*.

!!! question "Try it yourself"
    Pick any text you enjoy (a novel, a TV-show script, your own notes), train a Word2Vec model on it, and test it. Do characters who appear together get similar vectors? Does `doesnt_match` find the odd character out? Reduce the vectors to 2-D or 3-D with PCA and plot the 100 most frequent words.

## 9. Why does king − man + woman ≈ queen work?

If every *capital-of* pair sits at about the same **offset** in vector space, then adding that offset to a new country should land near its capital. In our model it roughly does:

<figure markdown="span">
  ![Country to capital offsets](img/country-capital.svg){ width="620" }
  <figcaption>Country → capital arrows in our model, projected to 2-D with PCA. The arrows point in roughly the same direction, so "capital of" is approximately one vector.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Country to capital vectors](img/slides/c41-country-capital.webp){ width="560" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Country–capital offsets are nearly parallel (figure from Mikolov et al., 2013). <span class="slide-src">LCS2 Lecture 4.1, slide 54 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

The analogy *a : b :: c : ?* is answered by the word closest to \(\mathbf{v}_b - \mathbf{v}_a + \mathbf{v}_c\), excluding \(a\), \(b\) and \(c\) themselves (**3CosAdd**):

\[
d^{*} = \arg\max_{d\,\notin\,\{a,b,c\}} \cos\!\big(\mathbf{v}_d,\; \mathbf{v}_b - \mathbf{v}_a + \mathbf{v}_c\big)
\]

!!! warning "Analogies are less magical than they look"
    In our 17M-word model, *king − man + woman* gives **throne** first and **queen** second. The original results used billions of words, and the exclusion rule above does a lot of the work (Linzen, 2016). Treat analogies as a probe, not a proof.

??? note "Theory: Word2Vec secretly factorizes a PMI matrix"
    Levy & Goldberg (2014) proved that, at its optimum, skip-gram with \(K\) negatives satisfies

    \[
    \mathbf{u}_c^{\top}\mathbf{v}_w = \operatorname{PMI}(w, c) - \log K
    \]

    It learns the same statistic as the count-based [PPMI + SVD](sparse-vectors.md) pipeline, but online, one window at a time, without ever building the huge matrix.

## 10. Limitations, and what came next

!!! failure "Where Word2Vec fails (seen in our model)"
    | Problem | Evidence from our model | Fixed by |
    |---|---|---|
    | **One vector per word** | All top-10 neighbours of *bank* are financial (*monetary, fund, hsbc*); the river sense is lost | contextual embeddings (ELMo, BERT) |
    | **Antonyms look similar** | similarity(*good*, *bad*) = **0.79**, higher than (*good*, *excellent*) = 0.67, because both appear in the same contexts | task-specific fine-tuning, contextual models |
    | **No vector for unknown words** | a typo, a new word, or anything seen < 5 times has no embedding | **fastText**: *where* → ⟨wh, whe, her, ere, re⟩ + ⟨where⟩ |
    | **Ignores word structure** | *kingfisher* learns nothing from *king* + *fisher* | fastText, subword tokenizers |
    | **Only local windows** | global corpus statistics are used only implicitly | **[GloVe](glove.md)** (fits global co-occurrence counts) |
    | **Learns bias in the text** | gender stereotypes appear in analogies (Bolukbasi et al., 2016) | debiasing, careful data |

```mermaid
flowchart LR
    W["Word2Vec 2013<br/>static, word-level"] --> G["GloVe 2014<br/>global counts"]
    W --> F["fastText 2016<br/>character n-grams"]
    G --> E["ELMo 2018<br/>context-dependent"]
    F --> E
    E --> B["BERT / GPT<br/>Transformer embeddings"]
```

Next: [GloVe](glove.md), which fits word vectors directly to the global co-occurrence counts. fastText is planned (see the [NLP path](../index.md#embeddings)).

## Code

=== "From scratch (NumPy)"

    ```python
    import numpy as np

    corpus = ("the cat drinks milk . the kitten drinks warm milk . the cat chased the kitten . "
              "the car needs fuel . the automobile needs fuel and oil . she drove the car").split()
    vocab = sorted(set(corpus)); ix = {w: i for i, w in enumerate(vocab)}
    V, d, m, K, lr = len(vocab), 16, 2, 3, 0.05
    rng = np.random.default_rng(0)
    W_in = rng.normal(0, 0.1, (V, d))          # W  : centre vectors (the embeddings)
    W_out = np.zeros((V, d))                   # W' : context vectors

    counts = np.bincount([ix[w] for w in corpus], minlength=V).astype(float)
    noise = counts ** 0.75 / (counts ** 0.75).sum()            # P_n(w) ∝ count^0.75
    sig = lambda x: 1 / (1 + np.exp(-x))

    for epoch in range(300):
        for t, w in enumerate(corpus):
            c = ix[w]
            for j in range(max(0, t - m), min(len(corpus), t + m + 1)):
                if j == t: continue
                ids = np.concatenate(([ix[corpus[j]]], rng.choice(V, K, p=noise)))
                labels = np.array([1.0] + [0.0] * K)           # 1 real neighbour, K random
                g = sig(W_out[ids] @ W_in[c]) - labels          # prediction error
                grad_in = g @ W_out[ids]
                W_out[ids] -= lr * np.outer(g, W_in[c])
                W_in[c] -= lr * grad_in

    def sim(a, b):
        x, y = W_in[ix[a]], W_in[ix[b]]; return x @ y / np.linalg.norm(x) / np.linalg.norm(y)
    print("cat-kitten %.2f  car-automobile %.2f  cat-car %.2f"
          % (sim("cat", "kitten"), sim("car", "automobile"), sim("cat", "car")))
    ```

=== "gensim (used for this post)"

    ```python
    # pip install gensim ; text8: http://mattmahoney.net/dc/text8.zip
    from gensim.models import Word2Vec
    from gensim.models.word2vec import Text8Corpus
    from gensim.test.utils import datapath

    model = Word2Vec(Text8Corpus("text8"), vector_size=100, window=5, min_count=5,
                     sg=1, negative=5, sample=1e-4, epochs=5, workers=4)

    wv = model.wv
    print(wv.most_similar("car", topn=5))                                   # neighbours
    print(wv.similarity("cat", "dog"))                                      # similarity
    print(wv.doesnt_match(["breakfast", "lunch", "dinner", "car"]))         # odd one out
    print(wv.most_similar(positive=["delhi", "japan"], negative=["india"], topn=3))  # analogy
    print(wv.evaluate_word_analogies(datapath("questions-words.txt"))[0])  # accuracy
    ```

=== "PyTorch"

    ```python
    import torch, torch.nn as nn, torch.nn.functional as F

    class SkipGramNS(nn.Module):
        def __init__(self, vocab_size, dim):
            super().__init__()
            self.v = nn.Embedding(vocab_size, dim)               # W  (centre)
            self.u = nn.Embedding(vocab_size, dim)               # W' (context)
            nn.init.uniform_(self.v.weight, -0.5 / dim, 0.5 / dim); nn.init.zeros_(self.u.weight)

        def forward(self, centre, context, negatives):           # (B,), (B,), (B, K)
            vc = self.v(centre)
            pos = (self.u(context) * vc).sum(-1)
            neg = torch.bmm(self.u(negatives), vc.unsqueeze(2)).squeeze(2)
            return -(F.logsigmoid(pos) + F.logsigmoid(-neg).sum(1)).mean()

    def train(pairs, counts, dim=100, K=5, epochs=5, batch=1024):
        """pairs: LongTensor (N, 2) of (centre, context); counts: word frequencies"""
        model = SkipGramNS(len(counts), dim)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        noise = counts.float() ** 0.75; noise /= noise.sum()
        for _ in range(epochs):
            for b in torch.randperm(len(pairs)).split(batch):
                negs = torch.multinomial(noise, len(b) * K, replacement=True).view(len(b), K)
                loss = model(pairs[b, 0], pairs[b, 1], negs)
                opt.zero_grad(); loss.backward(); opt.step()
        return model.v.weight.detach()
    ```

=== "TensorFlow"

    ```python
    import tensorflow as tf

    # ids: token ids of the corpus; V: vocabulary size
    pairs, labels = tf.keras.preprocessing.sequence.skipgrams(
        ids, vocabulary_size=V, window_size=5, negative_samples=1.0,
        sampling_table=tf.keras.preprocessing.sequence.make_sampling_table(V))   # subsampling

    class Word2Vec(tf.keras.Model):
        def __init__(self, V, dim):
            super().__init__()
            self.v = tf.keras.layers.Embedding(V, dim)            # W  (centre)
            self.u = tf.keras.layers.Embedding(V, dim)            # W' (context)
        def call(self, x):                                       # x: (B, 2)
            return tf.reduce_sum(self.v(x[:, 0]) * self.u(x[:, 1]), axis=-1)

    model = Word2Vec(V, 100)
    model.compile(optimizer="adam", loss=tf.keras.losses.BinaryCrossentropy(from_logits=True))
    model.fit(tf.constant(pairs), tf.constant(labels, dtype=tf.float32), batch_size=1024, epochs=5)
    embeddings = model.v.get_weights()[0]
    ```

## Exam-style questions

??? question "Q1. Explain in two lines why Word2Vec's training task is called a 'fake task'."
    The model is trained to predict nearby words, but we never use those predictions. We keep only the learned weight matrix \(W\), because predicting neighbours well forces similar words to get similar vectors.

??? question "Q2. In CBOW with V = 10,000 and N = 300, give the shapes of the input, W, h, W′ and the output. What does multiplying a one-hot vector by W do?"
    Input \(1\times10{,}000\) (one-hot, per context word). \(W\): \(10{,}000\times300\). \(h\): \(1\times300\). \(W'\): \(300\times10{,}000\). Output: \(1\times10{,}000\) probabilities. Multiplying a one-hot vector by \(W\) **selects one row** of \(W\), which is that word's embedding.

??? question "Q3. In the CBOW forward-pass figure, why is the error for 'drinks' negative while the others are positive?"
    The error is \(p - y\). For the true word, \(y = 1\), so \(0.230 - 1 = -0.77\). For every other word, \(y = 0\), so the error equals its probability. Gradient descent therefore increases the score of *drinks* and decreases the rest.

??? question "Q4. With V = 100,000, d = 300 and K = 5, compare the cost per training pair of full softmax, hierarchical softmax and negative sampling."
    Full softmax: \(V \cdot d = 3\times10^7\). Hierarchical softmax: \(\log_2 V \cdot d \approx 17\times300 = 5{,}100\). Negative sampling: \((K+1)\,d = 1{,}800\), about 16,000× cheaper than the full softmax.

??? question "Q5. A word has relative frequency 0.01. With t = 10⁻⁵, what fraction of its occurrences is dropped? What about a word with frequency 10⁻⁶?"
    \(1-\sqrt{10^{-5}/10^{-2}} = 1 - 0.032 = 96.8\%\). For \(f = 10^{-6} < t\), the formula is negative, so **0%** is dropped.

??? question "Q6. Two words have counts 10,000 and 10. How does the 3/4 power change their relative chance of being picked as negatives?"
    Raw ratio = 1000. With the 3/4 power: \(1000^{0.75} \approx 178\). The rare word becomes about 5.6× more likely *relative to* the frequent one.

??? question "Q7. Why does skip-gram handle rare words better than CBOW? Use the text8 result."
    In skip-gram, each occurrence of a rare word is a centre word that gets \(2m\) updates of its own. In CBOW it is one of \(2m\) context vectors that are **averaged**, so its signal is diluted. In our model, *sitar* → *tabla, shankar* (skip-gram) vs *kora, rockabilly* (CBOW).

??? question "Q8. similarity(good, bad) = 0.79 in our model. Why, and what does this mean for sentiment analysis?"
    *good* and *bad* appear in the same contexts (*"the movie was ___"*), so the distributional hypothesis makes them similar. For sentiment, raw Word2Vec features blur opposite polarities. You need supervised fine-tuning, sentiment-specific embeddings, or contextual models.

??? question "Q9. State the Levy–Goldberg result. What does it say about count-based vs prediction-based methods?"
    At the optimum, \(\mathbf{u}_c^{\top}\mathbf{v}_w = \operatorname{PMI}(w,c) - \log K\). Skip-gram with negative sampling implicitly factorizes a shifted PMI matrix, the same quantity count-based methods factorize with SVD. They differ in weighting and scalability more than in what they capture.

## Further learning

<a class="video-card" href="https://www.youtube.com/watch?v=DDfLc5AHoJI">
  <img src="https://img.youtube.com/vi/DDfLc5AHoJI/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">Word2vec Complete Tutorial | CBOW and Skip-gram | Game of Thrones Word2vec</span>
    <span class="video-card__meta">CampusX · YouTube · Hindi</span>
    <span class="video-card__text">A demo with Google's pre-trained vectors, the hand-made feature intuition, CBOW and skip-gram as shallow networks on a 5-word corpus, and training your own model on the Game of Thrones books.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=VS5N6vuqYfA">
  <img src="https://img.youtube.com/vi/VS5N6vuqYfA/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LLMs | Word Representation: Word2Vec | Lec 4.1</span>
    <span class="video-card__meta">LCS2, IIT Delhi (Prof. Tanmoy Chakraborty) · YouTube</span>
    <span class="video-card__text">From one-hot and count-based vectors to Word2Vec as a binary classifier, negative sampling and fastText. Slides: lcs2-iitd.github.io/ELL881-AIL821-2401</span>
  </span>
</a>

## References

1. Mikolov, Chen, Corrado & Dean (2013). *Efficient Estimation of Word Representations in Vector Space.* <https://arxiv.org/abs/1301.3781>
2. Mikolov, Sutskever, Chen, Corrado & Dean (2013). *Distributed Representations of Words and Phrases and their Compositionality.* <https://arxiv.org/abs/1310.4546>
3. Jurafsky & Martin. *Speech and Language Processing* (3rd ed.), Ch. 6.8 "Word2vec". <https://web.stanford.edu/~jurafsky/slp3/>
4. Rong, X. (2014). *word2vec Parameter Learning Explained.* <https://arxiv.org/abs/1411.2738>
5. Goldberg & Levy (2014). *word2vec Explained.* <https://arxiv.org/abs/1402.3722>
6. Levy & Goldberg (2014). *Neural Word Embedding as Implicit Matrix Factorization.* NeurIPS.
7. Bojanowski, Grave, Joulin & Mikolov (2017). *Enriching Word Vectors with Subword Information* (fastText). <https://arxiv.org/abs/1607.04606>
8. Linzen (2016). *Issues in evaluating semantic spaces using word analogies.* <https://aclanthology.org/W16-2503/>
9. Bolukbasi et al. (2016). *Man is to Computer Programmer as Woman is to Homemaker?* <https://arxiv.org/abs/1607.06520>
10. Řehůřek & Sojka. *gensim* Word2Vec. <https://radimrehurek.com/gensim/models/word2vec.html>
