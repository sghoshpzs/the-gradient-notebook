---
title: "Sparse Word Vectors: One-hot, BoW, TF-IDF, PPMI & LSA"
status: deep
description: "Turn text into numbers by counting: one-hot encoding, bag of words, TF-IDF, PPMI and LSA, with worked examples and the limits of each method."
---

Machine-learning models only understand **numbers**, so text must be turned into vectors before any model can use it. <span class="def">This step is called **text representation**, **feature extraction from text**, or **text vectorization**.</span> This post follows the first generation of techniques, all built by **counting**. Part 1 turns **documents** into vectors: one-hot, Bag-of-Words, n-grams, TF-IDF and hand-crafted features. Part 2 turns **words** into vectors: co-occurrence, PPMI and LSA. For each technique you'll see why it was needed, a worked example, where it fails, and what fixed it.

!!! abstract "Syllabus"
    **Information Retrieval, Module 1:** vector space model, TF-IDF and term weighting, cosine similarity.
    **Speech & NLP, Unit 1 / LLMs, Unit 1:** word embeddings. Sparse vectors are the baseline that Word2Vec and GloVe improve on.

    **Prerequisites:** [Text Normalization](../foundations/text-normalization.md), [Thesaurus-based Meaning: WordNet](thesaurus-wordnet.md) (the hand-built approach this post replaces), dot product, basic probability.

## Why turn text into numbers?

Feature extraction is the step between cleaning the text and training a model:

```mermaid
flowchart LR
    A["Data<br/>acquisition"] --> B["Text<br/>pre-processing"] --> C["<span style='color:#fff'>Feature extraction<br/>text → numbers</span>"] --> D["Modelling<br/>ML algorithm"] --> E["Evaluation &<br/>deployment"]
    style C fill:#3c5ac8,color:#fff
```

!!! question "Why it matters so much"
    **Garbage in, garbage out.** A simple algorithm with good features usually beats a clever algorithm with poor features. In classical (non-deep-learning) NLP, this is the step that decides the result.

**Why is text harder than images or audio?**

| Data | Already numbers? | How |
|---|---|---|
| Image | ✓ | a grid of pixel intensities |
| Audio | ✓ | amplitude sampled at regular time intervals |
| **Text** | ✗ | *"Hello, how are you?"* has no natural numeric form. **We must design one.** |

!!! tip "The goal"
    The numbers should carry the text's **meaning**. Texts with similar meaning should get similar vectors. Every technique below is judged by how well it does this.

### Four terms used throughout

Using a dataset of 50,000 IMDB movie reviews as the example:

| Term | Meaning | IMDB example |
|---|---|---|
| **Corpus** | all the text joined together, repeats included | every word of all 50,000 reviews (millions of words) |
| **Vocabulary** \(V\) | the set of **unique** words in the corpus | perhaps 100,000 distinct words |
| **Document** | one unit of text that gets its own vector | one review |
| **Word** (term) | one token inside a document | *"brilliant"* |

### How the techniques evolved

```mermaid
flowchart TD
    OH["One-hot encoding"] -- "sparse, variable size,<br/>unknown words, no meaning" --> BOW["Bag-of-Words (counts)"]
    BOW -- "word order lost<br/>('not good' = 'good')" --> NG["Bag of n-grams"]
    NG -- "every word weighted equally" --> TFIDF["TF-IDF"]
    TFIDF -- "documents fine, but word<br/>synonyms stay unrelated" --> CO["Word–context co-occurrence"]
    CO -- "frequent words dominate" --> PPMI["PPMI"]
    PPMI -- "huge, sparse" --> LSA["LSA (truncated SVD)"]
    LSA -- "expensive, static" --> W2V["Word2Vec →"]
```

## Part 1 — Turning documents into vectors { .part }

### Running example

Four tiny documents, with a vocabulary of 5 words: *people, watch, cricket, write, comment*.

| | Document | Class |
|---|---|---|
| D1 | people watch cricket | 1 |
| D2 | cricket watch cricket | 1 |
| D3 | people write comment | 0 |
| D4 | cricket write comment | 0 |

### 1. One-hot encoding

Give each vocabulary word a vector of length \(\lvert V\rvert\) with a single 1. A document becomes the **stack** of its words' vectors.

!!! example "D1 = *people watch cricket*"
    | | people | watch | cricket | write | comment |
    |---|---|---|---|---|---|
    | people | **1** | 0 | 0 | 0 | 0 |
    | watch | 0 | **1** | 0 | 0 | 0 |
    | cricket | 0 | 0 | **1** | 0 | 0 |

    D1 is a **3 × 5** matrix. D2 is also 3 × 5, with the *cricket* row appearing twice.

**Pros:** intuitive and easy to implement. **But it is never used on its own today**, because of four problems:

!!! failure "Drawbacks"
    1. **Sparsity.** With a 50,000-word vocabulary, each word is 49,999 zeros and a single 1. That wastes memory and encourages overfitting.
    2. **No fixed size.** A 3-word document is 3 × 5, but *"people watch cricket today"* is 4 × 5. Most ML algorithms need the **same input size** for every example.
    3. **Out-of-vocabulary (OOV) words.** At prediction time, *"hello people"* contains *hello*, which has no column, so it can't be encoded.
    4. **No meaning.** All vectors are equally far apart, so *walk* is as far from *run* as from *bottle*:

<figure markdown="span">
  ![One-hot vectors are equidistant](img/one-hot-equidistant.svg){ width="720" }
  <figcaption>Left: in one-hot space every pair of words is exactly √2 apart, so similarity is invisible. Right: what we want, where similar words have similar directions.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![One-hot vectors for motel and hotel](img/slides/c41-one-hot.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> One-hot vectors: motel and hotel share no non-zero position, so their similarity is 0. <span class="slide-src">LCS2 Lecture 4.1, slide 6 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

### 2. Bag-of-Words (BoW)

!!! question "Why needed?"
    Fix the size problem: represent each **document** by **one** vector of length \(\lvert V\rvert\) that counts how often each vocabulary word appears.

\[
\mathbf{d} = \big(\operatorname{count}(w_1, d),\ \operatorname{count}(w_2, d),\ \dots,\ \operatorname{count}(w_{\lvert V\rvert}, d)\big)
\]

!!! example "BoW vectors"
    | | people | watch | cricket | write | comment |
    |---|---|---|---|---|---|
    | D1 | 1 | 1 | 1 | 0 | 0 |
    | D2 | 0 | 1 | **2** | 0 | 0 |
    | D3 | 1 | 0 | 0 | 1 | 1 |
    | D4 | 0 | 0 | 1 | 1 | 1 |

**The core idea:** documents of the same class use **similar words with similar frequencies**. Word order is ignored, as if all the words were tipped into a **bag** and counted.

**Geometric view:** each document is a point (an arrow) in a \(\lvert V\rvert\)-dimensional space. <span class="def">Documents with a small **angle** between them are similar, measured by **cosine similarity**</span>:

\[
\cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a}\cdot\mathbf{b}}{\lVert\mathbf{a}\rVert\,\lVert\mathbf{b}\rVert}
\]

!!! example "Cosine similarity between BoW vectors"
    | Pair | Same class? | \(\cos\) |
    |---|---|---|
    | D1, D2 | ✓ (1, 1) | **0.77** |
    | D3, D4 | ✓ (0, 0) | **0.67** |
    | D1, D3 | ✗ | 0.33 |
    | D1, D4 | ✗ | 0.33 |

    Same-class documents point in similar directions, which is all a classifier needs.

!!! success "What BoW fixes"
    - **Fixed size:** every document has \(\lvert V\rvert\) numbers, however long it is.
    - **OOV no longer breaks anything:** we only count vocabulary words, so *hello* is simply skipped.
    - **Some meaning:** similar documents get similar vectors.

??? tip "Useful `CountVectorizer` options"
    - `binary=True`: record **presence** (0/1) instead of counts. This often works better for **sentiment analysis**.
    - `max_features=k`: keep only the \(k\) most frequent words, dropping rare noise.
    - `ngram_range=(1, 2)`: add bigrams (next section).
    - `lowercase`, `stop_words="english"`: pre-processing built in.

!!! failure "Drawbacks"
    1. **Still sparse:** with 50k words, most counts are 0.
    2. **OOV words are silently dropped**, along with whatever information they carried.
    3. **Word order is lost.** *"this is a very good movie"* and *"this is not a very good movie"* differ by one word and get cosine **0.93**, though their meanings are opposite.

### 3. Bag of n-grams

!!! question "Why needed?"
    Recover some word **order**. Instead of single words, use sequences of \(n\) consecutive words as vocabulary items: **bigrams** (\(n=2\)), **trigrams** (\(n=3\)), …

!!! example "Bigram vocabulary of the running example (6 items)"
    *people watch · watch cricket · cricket watch · people write · write comment · cricket write*

    | | people watch | watch cricket | cricket watch | people write | write comment | cricket write |
    |---|---|---|---|---|---|---|
    | D1 | 1 | 1 | 0 | 0 | 0 | 0 |
    | D2 | 0 | 1 | 1 | 0 | 0 | 0 |
    | D3 | 0 | 0 | 0 | 1 | 1 | 0 |
    | D4 | 0 | 0 | 0 | 0 | 1 | 1 |

    Plain BoW is simply the **unigram** case, `ngram_range=(1, 1)`. With `(1, 2)` the vocabulary holds both: 5 + 6 = 11 items.

!!! example "n-grams capture negation"
    *A: "this is a very good movie"* vs *B: "this is not a very good movie"*

    | Features | B's new items | \(\cos(A, B)\) |
    |---|---|---|
    | unigrams `(1,1)` | *not* | 0.93 |
    | bigrams `(2,2)` | *is not*, *not a* | 0.73 |
    | trigrams `(3,3)` | *this is not*, *is not a*, *not a very* | **0.45** |

    The more context each feature holds, the further apart the opposite reviews move.

!!! failure "Drawbacks"
    The vocabulary **explodes**, which slows training and prediction and makes the vectors even sparser. OOV is still unsolved.

<figure markdown="span">
  ![Vocabulary size by n-gram range](img/ngram-vocab.svg){ width="560" }
  <figcaption>On 1 million real words of Wikipedia, adding bigrams multiplies the vocabulary by about 9, and adding trigrams by about 24.</figcaption>
</figure>

### 4. TF-IDF

!!! question "Why needed?"
    BoW and n-grams treat every word as **equally important**: in D1, *people*, *watch* and *cricket* each count 1. But a word that is **frequent in this document** yet **rare in the rest of the corpus** tells us much more about the document than a word found everywhere.

\[
\text{TF}(t, d) = \frac{\operatorname{count}(t, d)}{\text{number of terms in } d}
\]

\[
\text{IDF}(t) = \log\frac{N}{\text{number of documents containing } t}
\]

\[
w_{t,d} = \text{TF}(t, d) \times \text{IDF}(t)
\]

where \(N\) is the **total number of documents** in the corpus (here \(N = 4\): D1 to D4), and "number of documents containing \(t\)" is the **document frequency** \(\text{df}(t)\).

- <span class="def">**TF** measures how important \(t\) is **in this document**.</span> It is between 0 and 1: the probability of drawing \(t\) from \(d\).
- <span class="def">**IDF** measures how **rare** \(t\) is across the corpus.</span> It is **0** for a word in every document and **largest** for a word in just one.

!!! example "Worked TF-IDF (log base 10, N = 4)"
    | Term | Documents containing it | IDF |
    |---|---|---|
    | people | 2 (D1, D3) | \(\log_{10}(4/2) = 0.301\) |
    | watch | 2 | 0.301 |
    | **cricket** | **3** (D1, D2, D4) | \(\log_{10}(4/3) = \mathbf{0.125}\) |
    | write | 2 | 0.301 |
    | comment | 2 | 0.301 |

    | | people | watch | cricket | write | comment |
    |---|---|---|---|---|---|
    | D1 | 0.100 | 0.100 | 0.042 | 0 | 0 |
    | D2 | 0 | 0.100 | 0.083 | 0 | 0 |
    | D3 | 0.100 | 0 | 0 | 0.100 | 0.100 |
    | D4 | 0 | 0 | 0.042 | 0.100 | 0.100 |

    For example, \(w_{\text{people}, D1} = \tfrac{1}{3} \times 0.301 = 0.100\). *cricket* appears almost everywhere, so its weight is cut. D1–D4 similarity falls from 0.33 (BoW) to **0.08**, while D3–D4 rises to **0.78**: the shared-but-common word *cricket* no longer pulls different classes together.

??? note "Why take the log in IDF?"
    Without the log, IDF = \(N/n\). With 1,000 reviews, a word in **one** review gets IDF = 1,000, while TF is always ≤ 1. The IDF would swamp the TF and the product would mean nothing. With \(\log_{10}\), the same word gets IDF = 3, and a word in **every** review gets \(\log 1 = 0\). The log keeps both factors on comparable scales.

??? note "Why scikit-learn's numbers differ"
    `TfidfVectorizer` uses \(\text{TF} = \text{raw count}\), \(\text{IDF} = \ln\dfrac{1+N}{1+\text{df}} + 1\), then L2-normalizes each document. The **+1** means a word in every document still gets a small weight instead of exactly 0. For our corpus: IDF(cricket) = 1.223 and every other word = 1.511. The ranking is the same as ours. Other common variants: \(\text{TF} = \log(1+\text{count})\) (Jurafsky & Martin), and **BM25**, which adds TF saturation and length normalization (see the Information Retrieval chapter).

<figure markdown="span" class="slide-fig">
  ![Raw counts and tf-idf weights for four Shakespeare plays](img/slides/c41-tfidf.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Raw counts vs tf-idf on four Shakespeare plays: good appears in every play, so its weight drops to 0 (example from SLP3). <span class="slide-src">LCS2 Lecture 4.1, slide 22 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

!!! success "Where TF-IDF shines"
    **Information retrieval and search:** ranking millions of pages for a query. It is still a strong baseline for document classification.

!!! failure "Drawbacks"
    - Still **sparse** and **high-dimensional**, with an OOV problem.
    - **No word meaning:** *"this is beautiful"* and *"this is gorgeous"* share nothing, because *beautiful* and *gorgeous* are unrelated columns.

### 5. Custom (hand-crafted) features

Sometimes the best features come from **domain knowledge**. For sentiment analysis, for example:

!!! example "Hand-crafted features for two reviews"
    | Review | words | characters | positive words | negative words | positive share |
    |---|---|---|---|---|---|
    | *"Brilliant acting, loved it, great fun!"* | 6 | 38 | 4 (*brilliant, loved, great, fun*) | 0 | 1.0 |
    | *"Boring plot. Terrible."* | 3 | 22 | 0 | 2 (*boring, terrible*) | 0.0 |

In real projects you usually combine both kinds into **hybrid features**:

```mermaid
flowchart LR
    T["Text"] --> A["Automatic features<br/>BoW · n-grams · TF-IDF"]
    T --> B["Custom features<br/>counts · lexicons · ratios"]
    A --> H["Hybrid feature vector"]
    B --> H
    H --> M["ML model"]
```

!!! failure "Drawback of every Part 1 technique"
    They describe **documents** well, but **words** stay unrelated: *beautiful* ≠ *gorgeous*, *car* ≠ *automobile*. Part 2 tackles word meaning directly.

## Part 2 — Turning words into vectors { .part }

To compare **words**, we need a richer example. Seven tiny documents about vehicles and pets:

| | Document |
|---|---|
| d1 | the car engine needs fuel |
| d2 | the automobile engine needs fuel and oil |
| d3 | she drove the car to the garage |
| d4 | the automobile was parked in the garage |
| d5 | the cat drinks milk |
| d6 | the kitten drinks warm milk |
| d7 | the cat chased the kitten |

<figure markdown="span">
  ![TF-IDF term-document matrix](img/tfidf-matrix.svg){ width="520" }
  <figcaption>The TF-IDF matrix of these 7 documents (rows = words). 80% of the cells are zero. <i>car</i> appears only in d1 and d3, and <i>automobile</i> only in d2 and d4, so their rows share no non-zero position: cos(car, automobile) = 0.</figcaption>
</figure>

Synonyms rarely appear in the **same** short document, but they appear next to the **same words**. That is the key to Part 2.

!!! tip "The distributional hypothesis"
    *"You shall know a word by the company it keeps"* (Firth, 1957). Words that occur in similar contexts have similar meanings. [WordNet](thesaurus-wordnet.md) knows *car = automobile* only because a lexicographer wrote it down, and it has no entry at all for new words like *selfie*. A co-occurrence count needs only raw text, covers every word in the corpus, and also captures **relatedness** (*cup – coffee*), on which WordNet measures score ρ ≈ 0.

### 6. Word–context co-occurrence matrix

!!! question "Why needed?"
    To compare **words**, use a smaller context than a document: the words **within ± k positions**. Synonyms rarely share a document, but they share neighbours.

\(C \in \mathbb{R}^{\lvert V\rvert \times \lvert V\rvert}\), where \(C_{w,c}\) is the number of times context word \(c\) appears within the window of \(w\).

| Position | −3 | −2 | −1 | 0 | +1 | +2 |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Word | she | *drove* | *the* | **car** | *to* | *the* |
| Role | outside | context | context | **target** | context | context |

*Window ±2 around **car** in d3: the contexts are drove, the, to, the.*

!!! example "Example: rows of \(C\) (window ±2)"
    | Word | Non-zero contexts |
    |---|---|
    | car | **the 3**, drove 1, engine 1, needs 1, to 1 |
    | automobile | **the 2**, engine 1, needs 1, parked 1, was 1 |
    | cat | **the 3**, chased 1, drinks 1, milk 1 |

    | Word pair | \(\cos\) on raw counts |
    |---|---|
    | car, automobile | **0.78** ✓ (they share *engine*, *needs*) |
    | car, cat | **0.72** ✗ (they share only *the*) |
    | cat, kitten | 0.87 |

<figure markdown="span" class="slide-fig">
  ![Term-context matrix: apricot, pineapple, digital, information](img/slides/c41-term-context.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> A word–word (term–context) matrix: apricot and pineapple have similar rows. <span class="slide-src">LCS2 Lecture 4.1, slide 16 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

!!! failure "Drawback"
    Raw counts are again dominated by **frequent context words** (*the*). *car* and *cat* look almost as similar as *car* and *automobile*.

### 7. Positive Pointwise Mutual Information (PPMI)

!!! question "Why needed?"
    We want to know whether two words co-occur **more than chance**, not just how often.

**PMI** stands for **Pointwise Mutual Information**. <span class="def">"Mutual information" measures how much knowing one variable tells you about another; "pointwise" means we compute it for **one pair of values** (one word \(w\) and one context word \(c\)) instead of averaging over all pairs.</span> **PPMI** is **Positive Pointwise Mutual Information**: PMI with negative values set to 0.

\[
\text{PMI}(w, c) = \log_2 \frac{P(w, c)}{P(w)\,P(c)}, \qquad
\text{PPMI}(w, c) = \max\big(0,\ \text{PMI}(w, c)\big)
\]

with \(P(w,c) = C_{w,c} / \sum C\), \(P(w) = \sum_c C_{w,c} / \sum C\) and \(P(c) = \sum_w C_{w,c} / \sum C\).

- PMI > 0: the pair co-occurs more than expected if the words were independent.
- **Negative PMI is unreliable** (it needs huge corpora to estimate), so we clip it to 0 and get **P**PMI.

!!! example "Example: PPMI(car, engine)"
    Total co-occurrences \(\sum C = 118\). Row *car* sums to 7 and column *engine* sums to 8.

    \[
    \text{PMI} = \log_2 \frac{1/118}{(7/118)(8/118)} = \log_2 \frac{0.00847}{0.0593 \times 0.0678} = \log_2 2.11 = 1.08
    \]

    | Word pair | Raw-count \(\cos\) | PPMI \(\cos\) |
    |---|---|---|
    | car, automobile | 0.78 | 0.27 |
    | car, cat | 0.72 | **0.09** ✓ |
    | cat, kitten | 0.87 | 0.58 |

    PPMI separates the topics: *car–cat* drops from 0.72 to 0.09.

??? note "Fixing PMI's bias towards rare words"
    PMI is very high for rare pairs: one co-occurrence of two rare words gives a huge ratio. Common fixes:

    - **Context-distribution smoothing:** \(P_\alpha(c) = \dfrac{\text{count}(c)^{\alpha}}{\sum_{c'} \text{count}(c')^{\alpha}}\) with \(\alpha = 0.75\). This raises the probability of rare contexts. The same trick appears in Word2Vec's negative sampling.
    - **Add-k (Laplace) smoothing** of the counts before computing PMI.

!!! failure "Drawback"
    The vectors are still **\(\lvert V\rvert\)-dimensional** (50k+) and **sparse**. *car* and *automobile* are only similar where they share the **exact same** context words (0.27 here), and every noisy count counts.

### 8. LSA: dense vectors by truncated SVD

!!! question "Why needed?"
    Compress the big sparse matrix into a few **latent dimensions** ("topics"). Words that share *similar* contexts, not only identical ones, then end up close together. This is **Latent Semantic Analysis** (Deerwester et al., 1990).

Any matrix \(X \in \mathbb{R}^{m \times n}\) can be factored with the **Singular Value Decomposition**:

\[
X = U \Sigma V^{T}, \qquad \sigma_1 \ge \sigma_2 \ge \dots \ge 0
\]

Keep only the top \(k\) singular values:

\[
X \approx X_k = U_k\, \Sigma_k\, V_k^{T}, \qquad \text{word vectors} = U_k \Sigma_k \in \mathbb{R}^{m \times k}
\]

```mermaid
flowchart LR
    X["X<br/>|V| × N<br/>sparse"] --> U["U_k<br/>|V| × k<br/>word ↔ topic"]
    X --> S["Σ_k<br/>k × k<br/>topic strength"]
    X --> V["V_kᵀ<br/>k × N<br/>topic ↔ doc"]
```

**Why it is the best possible compression (Eckart–Young theorem):** among all matrices of rank \(k\), \(X_k\) is the closest to \(X\):

\[
\min_{\operatorname{rank}(B)=k} \lVert X - B \rVert_F = \lVert X - X_k \rVert_F = \sqrt{\textstyle\sum_{i>k} \sigma_i^2}
\]

<figure markdown="span">
  ![Words in 2 latent dimensions](img/lsa-2d.svg){ width="560" }
  <figcaption>Truncated SVD (k = 2) of the PPMI matrix. Vehicle words (blue) and pet words (orange) form two clear groups, and <i>car</i> sits next to <i>automobile</i> even though they never appear in the same document.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Low-dimensional vectors by SVD](img/slides/c41-svd.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Truncated SVD keeps the top k singular values to get dense, low-dimensional word vectors. <span class="slide-src">LCS2 Lecture 4.1, slide 24 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

!!! example "Example: *car* vs *automobile* across the whole evolution"
    | Representation | car, automobile | car, cat |
    |---|---|---|
    | One-hot | 0.00 | 0.00 |
    | Term–document (TF-IDF) | 0.00 | 0.00 |
    | Co-occurrence, raw counts | 0.78 | 0.72 ✗ |
    | PPMI | 0.27 | 0.09 |
    | **SVD of PPMI, k = 2** | **0.99** ✓ | 0.47 |
    | SVD of PPMI, k = 3 | 0.88 | 0.35 |

    Each step fixes something. The choice of \(k\) is a trade-off: a smaller \(k\) merges more, which finds synonyms but also blurs different topics together.

??? note "Practical details"
    - **Adding a new document without recomputing** (folding in): \(\hat{\mathbf{q}} = \Sigma_k^{-1} U_k^{T} \mathbf{q}\). It is approximate and drifts as the vocabulary changes.
    - **Cost:** a full SVD costs \(O(mn\min(m,n))\). Truncated or randomized SVD costs about \(O(mnk)\). Typical \(k\) is 100–300.
    - **LSA for retrieval (LSI):** project queries and documents into the same \(k\)-dim space and rank by cosine.

!!! failure "Drawback"
    - **Expensive:** the SVD must be recomputed when the corpus grows, and new words can't be added cheaply.
    - **Linear and count-based:** it squeezes co-occurrence statistics, but doesn't *learn* to predict context.
    - **One vector per word:** *bank* (river) and *bank* (money) share a single vector.
    - **Sparse inputs still need \(O(\lvert V\rvert^2)\) storage** for the co-occurrence matrix.

!!! success "What came next"
    **Prediction-based embeddings.** Instead of counting then factorizing, train a small network to **predict** context words, learning dense 300-dim vectors directly and incrementally: [Word2Vec](word2vec.md) (2013). **GloVe** (2014) later showed that the two views meet: it factorizes log co-occurrence counts with a learned objective. Levy & Goldberg (2014) proved that skip-gram with negative sampling implicitly factorizes a **shifted PMI matrix**, so this chapter is the theory behind Word2Vec.

## Summary

| Method | Vector for | Size | Fixes | Main drawback |
|---|---|---|---|---|
| One-hot | word (doc = stack) | \(\lvert V\rvert\) per word | — | sparse, variable size, OOV, no meaning |
| Bag-of-Words | document | \(\lvert V\rvert\) | fixed size, OOV doesn't crash | order lost, common words dominate |
| Bag of n-grams | document | \(\gg \lvert V\rvert\) | some word order (negation) | vocabulary explodes |
| TF-IDF | document | \(\lvert V\rvert\) | weights informative words | synonyms unrelated |
| Custom features | document | a few | domain knowledge | manual, problem-specific |
| Co-occurrence | word | \(\lvert V\rvert\) | words compared by neighbours | frequent words dominate |
| PPMI | word | \(\lvert V\rvert\) | "more than chance" association | sparse, exact contexts only |
| LSA (SVD) | word & document | \(k \approx 300\) | dense, finds synonyms | costly, static, one sense per word |

## Code

=== "From scratch (NumPy)"

    ```python
    import numpy as np

    docs = ["the car engine needs fuel", "the automobile engine needs fuel and oil",
            "she drove the car to the garage", "the automobile was parked in the garage",
            "the cat drinks milk", "the kitten drinks warm milk", "the cat chased the kitten"]
    toks = [d.split() for d in docs]
    vocab = sorted({w for t in toks for w in t}); ix = {w: i for i, w in enumerate(vocab)}
    V, N = len(vocab), len(docs)

    def cos(a, b):
        n = np.linalg.norm(a) * np.linalg.norm(b)
        return 0.0 if n == 0 else float(a @ b / n)

    one_hot = np.eye(V)                                     # 1. one-hot
    X = np.array([[t.count(w) for t in toks] for w in vocab], float)   # 2-3. BoW / term-document

    df = (X > 0).sum(1)                                     # 4. TF-IDF
    tfidf = np.log10(1 + X) * np.log10(N / df)[:, None]
    print("doc cos d1,d5 raw %.2f tfidf %.2f" % (cos(X[:, 0], X[:, 4]), cos(tfidf[:, 0], tfidf[:, 4])))

    C = np.zeros((V, V))                                    # 5. co-occurrence, window ±2
    for t in toks:
        for i, w in enumerate(t):
            for j in range(max(0, i - 2), min(len(t), i + 3)):
                if j != i: C[ix[w], ix[t[j]]] += 1

    P = C / C.sum()                                         # 6. PPMI
    with np.errstate(divide="ignore"):
        pmi = np.log2(P / np.outer(P.sum(1), P.sum(0)))
    ppmi = np.maximum(pmi, 0)

    U, S, Vt = np.linalg.svd(ppmi)                          # 7. LSA / truncated SVD
    W = U[:, :2] * S[:2]

    for name, M in [("cooc", C), ("ppmi", ppmi), ("svd-2", W)]:
        print(f"{name:6s} car-automobile {cos(M[ix['car']], M[ix['automobile']]):.2f}  "
              f"car-cat {cos(M[ix['car']], M[ix['cat']]):.2f}")
    ```

=== "scikit-learn"

    ```python
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    from sklearn.metrics.pairwise import cosine_similarity

    docs = ["people watch cricket", "cricket watch cricket",
            "people write comment", "cricket write comment"]

    bow = CountVectorizer()                                     # Bag-of-Words (counts)
    X = bow.fit_transform(docs)                                 # sparse matrix (docs × vocab)
    print(bow.get_feature_names_out()); print(X.toarray())

    print(CountVectorizer(binary=True).fit_transform(docs).toarray())     # presence 0/1
    bi = CountVectorizer(ngram_range=(1, 2))                    # unigrams + bigrams
    print(len(bi.fit(docs).vocabulary_))                        # 11 features

    print(bow.transform(["hello people watch cricket"]).toarray())  # OOV 'hello' is ignored

    tfidf = TfidfVectorizer()                                   # smoothed idf + L2 norm
    T = tfidf.fit_transform(docs)
    print(tfidf.idf_.round(3)); print(cosine_similarity(T).round(2))

    lsa = TruncatedSVD(n_components=2, random_state=0)          # LSA on the documents
    print(lsa.fit_transform(T).round(2))
    ```

=== "PyTorch"

    ```python
    import torch
    import torch.nn.functional as F

    vocab = {"car": 0, "automobile": 1, "cat": 2, "engine": 3, "the": 4}
    ids = torch.tensor([vocab[w] for w in "the car engine".split()])

    one_hot = F.one_hot(ids, num_classes=len(vocab)).float()     # (3, |V|)
    bow = one_hot.sum(0)                                         # Bag-of-Words for the sentence

    # The same BoW, computed efficiently with a fixed identity "embedding"
    bag = torch.nn.EmbeddingBag.from_pretrained(torch.eye(len(vocab)), mode="sum")
    print(bag(ids.unsqueeze(0)))                                 # == bow

    # Truncated SVD of any co-occurrence / PPMI matrix
    M = torch.rand(len(vocab), len(vocab))
    U, S, Vh = torch.linalg.svd(M)
    word_vecs = U[:, :2] * S[:2]                                 # k = 2 dense vectors
    print(F.cosine_similarity(word_vecs[0], word_vecs[1], dim=0))
    ```

=== "TensorFlow"

    ```python
    import tensorflow as tf

    docs = tf.constant(["the car engine needs fuel", "the cat drinks milk"])

    for mode in ["multi_hot", "count", "tf_idf"]:                # binary BoW, BoW, TF-IDF
        vec = tf.keras.layers.TextVectorization(output_mode=mode)
        vec.adapt(docs)
        print(mode, vec(docs).numpy().round(2))

    print(tf.one_hot([2, 0, 1], depth=4))                        # one-hot vectors

    M = tf.random.uniform((5, 5))                                # truncated SVD
    s, u, v = tf.linalg.svd(M)
    word_vecs = u[:, :2] * s[:2]
    ```

## Exam-style questions

??? question "Q1. Give four reasons one-hot encoding isn't used to represent documents today."
    (1) **Sparsity:** \(\lvert V\rvert - 1\) zeros per word. (2) **No fixed size:** a document's matrix grows with its length. (3) **OOV:** unseen words can't be encoded. (4) **No meaning:** every pair of words is equidistant (√2).

??? question "Q2. Using TF = count / document length and IDF = log₁₀(N/df): a term occurs 3 times in a 30-word document, and appears in 10 of 1,000 documents. Compute its TF-IDF."
    \(\text{TF} = 3/30 = 0.1\) and \(\text{IDF} = \log_{10}(1000/10) = 2\), so \(w = \mathbf{0.2}\).

??? question "Q3. Why is the log used in IDF?"
    Without it, a word in 1 of 1,000 documents gets IDF = 1,000, which swamps TF (≤ 1). The log compresses the scale (\(\log_{10} 1000 = 3\)) and gives exactly 0 to words that appear in every document.

??? question "Q4. Show why BoW can't separate 'this is a very good movie' from 'this is not a very good movie', and how n-grams help."
    The unigram vectors differ only in *not*, so their cosine is 0.93. Bigrams add *is not* and *not a* and remove *is a*, which drops the cosine to 0.73. Trigrams drop it to 0.45. The cost is a vocabulary that grows roughly 9× (bigrams) and 24× (trigrams) on real text.

??? question "Q5. When would you set binary=True in CountVectorizer?"
    When **presence** matters more than **frequency**, as in sentiment analysis, where one *"terrible"* is as telling as three. It also reduces the influence of long documents.

??? question "Q6. From 1,000 co-occurrence pairs: count(w, c) = 10, count(w) = 50, count(c) = 40. Compute PMI and PPMI."
    \(P(w,c) = 0.01\), \(P(w) = 0.05\), \(P(c) = 0.04\).
    \(\text{PMI} = \log_2 \frac{0.01}{0.05 \times 0.04} = \log_2 5 = \mathbf{2.32}\), and \(\text{PPMI} = 2.32\) because it is positive.

??? question "Q7. Why is cos(car, automobile) = 0 in the term–document matrix, and how does LSA fix it?"
    The words never occur in the same document, so their row vectors have no non-zero position in common and their dot product is 0. LSA projects the words onto \(k\) latent dimensions learned from **all** co-occurrence patterns. *car* and *automobile* load on the same "vehicle" dimension through shared neighbours (*engine, garage*), so their projected vectors are close (0.99 in the running example).

??? question "Q8. A matrix has singular values 5, 3, 1 and 0.5. Keeping k = 2, what fraction of the energy is kept, and what is the Frobenius error?"
    Energy kept: \(\frac{25 + 9}{25 + 9 + 1 + 0.25} = \frac{34}{35.25} = \mathbf{96.5\%}\).
    By Eckart–Young, the error is \(\sqrt{1^2 + 0.5^2} = \sqrt{1.25} = \mathbf{1.12}\).

??? question "Q9. With |V| = 50,000 and 1 million documents, how much memory does a dense float32 term–document matrix need? Why are sparse formats used?"
    \(5\times10^{4} \times 10^{6} \times 4\ \text{bytes} = 2\times10^{11}\ \text{bytes} = \mathbf{200\ GB}\). A document has only a few hundred distinct words, so more than 99% of the cells are 0. Sparse formats (CSR / inverted index) store only the non-zeros: about \(10^{6} \times 300\) entries, i.e. a few GB.

??? question "Q10. Why clip PMI at zero, and why raise context counts to the power 0.75?"
    Negative PMI means "co-occur less than chance". Estimating that reliably needs enormous corpora, so the values are noisy and get clipped to 0. PMI also over-rewards **rare** contexts. Raising counts to \(\alpha = 0.75\) flattens the context distribution, which gives rare contexts a slightly higher \(P(c)\) and reduces their inflated PMI.

## Further learning

<a class="video-card" href="https://www.youtube.com/watch?v=vo6gQz5lYRI">
  <img src="https://img.youtube.com/vi/vo6gQz5lYRI/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">Text Representation | NLP Lecture 4 | Bag of Words | Tf-Idf | N-grams, Bi-grams and Uni-grams</span>
    <span class="video-card__meta">CampusX · YouTube · Hindi</span>
    <span class="video-card__text">Why text needs feature extraction, then one-hot encoding, Bag-of-Words, n-grams, TF-IDF and custom features, with scikit-learn code on IMDB reviews. Part 1 of this post follows the same order.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=oVmwxtCoUJw">
  <img src="https://img.youtube.com/vi/oVmwxtCoUJw/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LLMs | Introduction to Natural Language Processing | Lec 2</span>
    <span class="video-card__meta">LCS2, IIT Delhi (Prof. Tanmoy Chakraborty) · YouTube</span>
    <span class="video-card__text">The semantics segment motivates distributional semantics: a word–word co-occurrence matrix from a sliding window, each row used as the word's vector and compared by cosine. Part 2 of this post builds exactly that, then fixes it with PPMI and SVD.</span>
  </span>
</a>

## References

1. Jurafsky & Martin. *Speech and Language Processing* (3rd ed.), Ch. 6 "Vector Semantics and Embeddings". <https://web.stanford.edu/~jurafsky/slp3/>
2. Manning, Raghavan & Schütze. *Introduction to Information Retrieval*, Ch. 6 (TF-IDF, vector space model) and Ch. 18 (LSI). <https://nlp.stanford.edu/IR-book/>
3. Deerwester et al. (1990). *Indexing by Latent Semantic Analysis.* JASIS 41(6).
4. Church & Hanks (1990). *Word Association Norms, Mutual Information, and Lexicography.* <https://aclanthology.org/J90-1003/>
5. Levy, Goldberg & Dagan (2015). *Improving Distributional Similarity with Lessons Learned from Word Embeddings.* <https://aclanthology.org/Q15-1016/>
6. Levy & Goldberg (2014). *Neural Word Embedding as Implicit Matrix Factorization.* NeurIPS.
7. Eckart & Young (1936). *The approximation of one matrix by another of lower rank.* Psychometrika 1(3).
8. scikit-learn: text feature extraction. <https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction>
