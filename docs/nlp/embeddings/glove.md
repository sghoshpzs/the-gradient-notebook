---
title: "GloVe: Global Vectors from Co-occurrence Counts"
status: deep
description: "How GloVe learns word vectors from co-occurrence counts: probability ratios, the weighted least-squares loss, and how it compares with Word2Vec."
---

**GloVe** (Global Vectors; Pennington, Socher & Manning, 2014) learns dense word vectors by fitting them to the **logarithm of a global co-occurrence matrix**. It came one year after [Word2Vec](word2vec.md) and tried to keep the best of both families that came before it: the **corpus-wide statistics** of count-based methods ([PPMI, LSA](sparse-vectors.md)) and the **linear vector structure** of prediction-based methods (king − man + woman ≈ queen). This post builds:

- why count-based and prediction-based vectors each fall short;
- the key observation that **ratios** of co-occurrence probabilities carry meaning (ice vs steam);
- the derivation from that observation to the model \(\mathbf{w}_i^\top\tilde{\mathbf{w}}_j + b_i + \tilde b_j = \log X_{ij}\);
- the weighted least-squares loss and its weighting function \(f(x)\);
- a GloVe trained on text8 for this post, compared with word2vec, and the pre-trained GloVe vectors used to probe analogies, bias and meaning change.

!!! abstract "Syllabus"
    **Large Language Models, Unit 1 (Lecture 4.2):** word representation: GloVe. **Speech & NLP, Unit 1:** language modelling: N-grams, Word2Vec, GloVe. **Information Retrieval, Module 5:** word embeddings.

    **Prerequisites:** [Sparse Word Vectors](sparse-vectors.md) (co-occurrence matrix, PPMI, LSA), [Word2Vec](word2vec.md) (skip-gram, negative sampling, analogies), least squares, gradient descent.

!!! info "The experiments on this page"
    - **Corpus:** *text8*, the first 17,005,207 words of English Wikipedia. Words seen fewer than 5 times are dropped, leaving **71,290** words and 16,718,844 tokens: the same vocabulary as the [Word2Vec post](word2vec.md).
    - **Our GloVe:** co-occurrence window of 10 words on each side, a word at distance \(k\) adds \(1/k\); 100 dimensions; AdaGrad with learning rate 0.05; 50 epochs; \(\alpha = 3/4\). Written for this post in NumPy + numba (the Code section has the same model in NumPy, PyTorch and TensorFlow).
    - **Word2vec baseline:** gensim skip-gram with negative sampling (SGNS), 100 dimensions, 5 negatives, 5 epochs, window 5 or 10.
    - **Pre-trained GloVe:** the official *GloVe 6B* vectors (Wikipedia 2014 + Gigaword 5, 6 billion tokens, 400,000 words, 100 dimensions) for the analogy, bias and meaning-change probes.
    - **Benchmarks:** Google analogies (19,544 questions; only questions whose four words are among the 30,000 most frequent words are asked), WordSim-353, SimLex-999, RG-65 and MEN (Spearman \(\rho\)).

## Why do we need GloVe?

By 2013 there were two ways to turn words into vectors. **Count-based** methods scan the corpus once, fill a word × context matrix, then reweight it (TF-IDF, PPMI) and often compress it with SVD (LSA). **Prediction-based** methods such as [Word2Vec](word2vec.md) slide a window over the text and train a small classifier to predict neighbours. Each has strengths the other lacks:

| | Count-based (co-occurrence, PPMI, LSA) | Prediction-based (Word2Vec skip-gram, CBOW) |
|---|---|---|
| **Training** | fast: one pass to count, then one matrix factorization | scans every window of the corpus, every epoch |
| **Use of statistics** | efficient: every co-occurrence is counted exactly once, globally | inefficient: the same pair is seen again and again, one window at a time |
| **What the vectors capture** | mainly word **similarity** | similarity *and* regular **linear patterns** (king − man + woman ≈ queen) |
| **Weak spot** | very frequent pairs (*the, of*) dominate the counts | cost grows with corpus size; global counts are never used directly |
| **Downstream tasks** | weaker features | better features for NER, sentiment, parsing |

!!! question "Why needed?"
    Count-based methods use the statistics well but produce poor vector spaces; prediction-based methods produce good vector spaces but use the statistics poorly. Can one model do both: learn word2vec-quality vectors **directly from the global co-occurrence counts**?

GloVe's answer, in one line: <span class="def">**GloVe** is a log-bilinear regression model that learns a word vector \(\mathbf{w}_i\) and a context vector \(\tilde{\mathbf{w}}_j\) for every word so that their dot product plus two biases equals \(\log X_{ij}\), the logarithm of how often the two words co-occur in the corpus</span>.

<figure markdown="span" class="slide-fig">
  ![Count-based vs prediction-based methods](img/slides/c42-count-vs-predict.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Count-based methods are fast and use global statistics; prediction-based methods scale and capture patterns beyond similarity. <span class="slide-src">LCS2 Lecture 4.2, slide 4 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

## How the ideas evolved

```mermaid
flowchart TD
    A["Co-occurrence counts · PPMI · LSA (1990s–2000s)<br/>global statistics, sparse or SVD-compressed"] -- "frequent pairs dominate; no linear analogy structure" --> B["Word2Vec (2013)<br/>predict neighbours, one window at a time"]
    B -- "never looks at global counts; cost grows with the corpus" --> C["<span style='color:#fff'>GloVe (2014)<br/>weighted least squares on log X</span>"]
    C -- "whole words only: no vector for unseen or misspelt words" --> D["fastText (2016)<br/>vectors from character n-grams"]
    D -- "still one static vector per word, whatever the context" --> E["ELMo · BERT (2018)<br/>contextual embeddings"]
    style C fill:#3c5ac8
```

## Part 1 — The idea: ratios of co-occurrence probabilities { .part }

### 1. The co-occurrence matrix, as probabilities

!!! question "Why needed?"
    GloVe trains on a matrix, not on windows. Everything that follows is a statement about this matrix, so we fix the notation first.

<span class="def">The **word–word co-occurrence matrix** \(X\) has one row and one column per vocabulary word; \(X_{ij}\) is the number of times word \(j\) appears in the context window of word \(i\), summed over the whole corpus</span>. GloVe uses a symmetric window of 10 words and counts a neighbour at distance \(k\) as \(1/k\), so nearby words count more and \(X_{ij}\) can be fractional.

From \(X\), define the row total and the conditional probability:

\[
X_i = \sum_{k} X_{ik}, \qquad P_{ik} = P(k \mid i) = \frac{X_{ik}}{X_i}
\]

Here \(X_i\) is the total context mass of word \(i\) and \(P_{ik}\) is the probability that a context slot of word \(i\) holds word \(k\).

!!! example "The rows of *ice* and *steam* in text8"
    Built for this post: 71,290 × 71,290 = 5.08 billion cells, of which **46,397,151** are non-zero (0.91%). Counting took 62 seconds.

    | context word \(k\) | \(X_{\text{ice},k}\) | \(P(k \mid \text{ice})\) | \(X_{\text{steam},k}\) | \(P(k \mid \text{steam})\) |
    |---|---|---|---|---|
    | solid | 9.95 | 9.95 / 10,058 = 9.9 × 10⁻⁴ | 1.17 | 1.17 / 2,472 = 4.7 × 10⁻⁴ |
    | gas | 3.14 | 3.1 × 10⁻⁴ | 3.22 | 1.3 × 10⁻³ |
    | water | 43.52 | 4.3 × 10⁻³ | 9.92 | 4.0 × 10⁻³ |
    | the | 718.54 | 7.1 × 10⁻² | 160.50 | 6.5 × 10⁻² |
    | fashion | 0.36 | 3.6 × 10⁻⁵ | 0 | 0 |
    | **row total** \(X_i\) | **10,058.1** | | **2,472.0** | |

    *ice* occurs 1,717 times in text8 and *steam* 422 times, which is why their row totals differ by about 4×. Raw counts are not comparable between rows; probabilities are.

<figure markdown="span" class="slide-fig">
  ![Co-occurrence matrix X for a toy corpus](img/slides/c42-cooc.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> The co-occurrence matrix X and P(j | i) = X_ij / X_i. <span class="slide-src">LCS2 Lecture 4.2, slide 7 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

### 2. Ratios carry the meaning

!!! question "Why needed?"
    A single probability such as \(P(\text{water} \mid \text{ice})\) mixes two things: how related the words are, and how frequent *water* is. We need a quantity that isolates the part that tells two words apart.

Take two words to compare, \(i = \textit{ice}\) and \(j = \textit{steam}\), and a third **probe** word \(k\). Look at the ratio

\[
\text{ratio}_k = \frac{P(k \mid \text{ice})}{P(k \mid \text{steam})}
\]

| probe \(k\) is related to … | example | \(P(k\mid\text{ice})\) | \(P(k\mid\text{steam})\) | ratio |
|---|---|---|---|---|
| ice, not steam | solid | large | small | **≫ 1** |
| steam, not ice | gas | small | large | **≪ 1** |
| both | water | large | large | **≈ 1** |
| neither | fashion | small | small | **≈ 1** |

Probes related to both or to neither cancel out. Only probes that **discriminate** between ice and steam move the ratio away from 1, and the direction tells you which word they belong to. The raw probabilities cannot do this: \(P(\text{water}\mid\text{ice}) = 4.3\times10^{-3}\) is *larger* than \(P(\text{solid}\mid\text{ice}) = 9.9\times10^{-4}\), even though *solid* says more about ice than *water* does.

<figure markdown="span">
  ![Ratio P(k|ice)/P(k|steam) for five probe words, paper vs text8](img/glove-ratios.svg){ width="700" }
  <figcaption>The ratio P(k | ice) / P(k | steam) on a log scale. Blue: Table 1 of Pennington et al. (2014), counted on 6 billion tokens. Orange: our text8 counts (17 million tokens). The pattern holds on both corpora (solid ≫ 1, gas ≪ 1, water and the ≈ 1), but the small corpus gives weaker ratios and has never seen <i>steam</i> near <i>fashion</i>, so its ratio is undefined. Rare pairs are noisy: this is why GloVe will down-weight them.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Co-occurrence probability ratios for ice and steam](img/slides/c42-ratios.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> The ratio P(k | ice) / P(k | steam) separates solid from gas (table from Pennington et al., 2014). <span class="slide-src">LCS2 Lecture 4.2, slide 6 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

!!! tip "The key insight"
    The appropriate starting point for learning word vectors is the **ratio** of co-occurrence probabilities, not the probabilities themselves. Meaning lives in the *differences* between words, and ratios are how probabilities express differences.

## Part 2 — From ratios to a model { .part }

### 3. Deriving the GloVe model

!!! question "Why needed?"
    We know which statistic carries meaning. Now we need a model: an equation that ties word vectors to that statistic, so that we can fit the vectors by optimization. The derivation shows that the final model is not arbitrary; each step follows from a reasonable requirement.

GloVe uses two vectors per word: a **word vector** \(\mathbf{w}_i\) and a **context vector** \(\tilde{\mathbf{w}}_k\), just as Word2Vec keeps \(W\) and \(W'\). The derivation asks for some function \(F\) of the vectors that reproduces the ratio.

**Step 1: the ratio depends on three words.**

\[
F(\mathbf{w}_i, \mathbf{w}_j, \tilde{\mathbf{w}}_k) = \frac{P_{ik}}{P_{jk}}
\]

**Step 2: use the vector difference.** Vector spaces are linear, and the ratio compares \(i\) with \(j\). The natural way to encode "the difference between *ice* and *steam*" is \(\mathbf{w}_i - \mathbf{w}_j\):

\[
F(\mathbf{w}_i - \mathbf{w}_j, \tilde{\mathbf{w}}_k) = \frac{P_{ik}}{P_{jk}}
\]

**Step 3: turn vectors into a scalar with a dot product.** The right side is a number, the left side takes vectors. A complicated \(F\) (say, a neural network) could mix the dimensions and hide the linear structure we want. The simplest choice is a dot product:

\[
F\big((\mathbf{w}_i - \mathbf{w}_j)^\top \tilde{\mathbf{w}}_k\big) = \frac{P_{ik}}{P_{jk}}
\]

**Step 4: require symmetry, which forces \(F = \exp\).** The roles of word and context are arbitrary: a word is a context of its contexts, and \(X\) is symmetric. If we swap \(i\) and \(j\), the left side flips the sign of its argument and the right side inverts. So \(F\) must turn subtraction into division:

\[
F\big((\mathbf{w}_i - \mathbf{w}_j)^\top \tilde{\mathbf{w}}_k\big)
= \frac{F(\mathbf{w}_i^\top \tilde{\mathbf{w}}_k)}{F(\mathbf{w}_j^\top \tilde{\mathbf{w}}_k)}
\]

A function with \(F(a - b) = F(a)/F(b)\) is a **homomorphism** from \((\mathbb{R}, +)\) to \((\mathbb{R}_{>0}, \times)\); the continuous solution is \(F = \exp\). Matching numerators then gives

\[
\exp(\mathbf{w}_i^\top \tilde{\mathbf{w}}_k) = P_{ik} = \frac{X_{ik}}{X_i}
\quad\Longrightarrow\quad
\mathbf{w}_i^\top \tilde{\mathbf{w}}_k = \log X_{ik} - \log X_i
\]

**Step 5: absorb the asymmetric term into biases.** The equation would be symmetric in \(i\) and \(k\) except for \(\log X_i\). That term depends only on word \(i\), so it can be absorbed into a learned **bias** \(b_i\). Adding a bias \(\tilde b_k\) for the context word restores the symmetry:

\[
\boxed{\;\mathbf{w}_i^\top \tilde{\mathbf{w}}_k + b_i + \tilde b_k = \log X_{ik}\;}
\]

<span class="def">The **GloVe model** says that a word vector and a context vector, plus one bias for each word, should reproduce the logarithm of the two words' co-occurrence count</span>. Note what this buys: for any probe \(k\),

\[
(\mathbf{w}_i - \mathbf{w}_j)^\top \tilde{\mathbf{w}}_k + (b_i - b_j) = \log \frac{X_{ik}}{X_{jk}} = \log \frac{P_{ik}}{P_{jk}} + \log\frac{X_i}{X_j}
\]

so the **vector difference** \(\mathbf{w}_i - \mathbf{w}_j\) encodes the **log ratio** for every probe word at once (up to a term that does not depend on \(k\)). That is exactly the linear structure analogies rely on.

??? note "A shorter route: average the two conditional probabilities (optional)"
    A quicker derivation skips the ratio and starts from \(\mathbf{w}_i^\top\mathbf{w}_j = \log P(j\mid i)\). Because \(P(j \mid i) = X_{ij}/X_i\) and \(P(i \mid j) = X_{ij}/X_j\) differ, it writes both directions, using a single vector set:

    \[
    \mathbf{w}_i^\top \mathbf{w}_j = \log X_{ij} - \log X_i, \qquad
    \mathbf{w}_j^\top \mathbf{w}_i = \log X_{ij} - \log X_j
    \]

    Adding them and dividing by 2:

    \[
    \mathbf{w}_i^\top \mathbf{w}_j = \log X_{ij} - \tfrac12 \log X_i - \tfrac12 \log X_j
    \]

    The last two terms depend on one word each, so they become learnable biases \(b_i\) and \(b_j\), giving the same model as above. This route is a good way to remember the result. It does not explain **why** the dot product and the logarithm are the right choices; the ratio argument does (Steps 2–4). Fixing \(b_i = -\tfrac12\log X_i\) instead of learning it is also possible, but learned biases fit better.

!!! warning "Common mistake"
    \(\log X_{ik}\) is undefined when \(X_{ik} = 0\), and 99.1% of the cells of our text8 matrix are zero. GloVe never fits those cells: the loss below sums only over **non-zero** \(X_{ik}\) (the weighting function makes \(f(0) = 0\)). Some write-ups add 1 to every count instead (\(\log(1+X)\)); that is a different model.

### 4. The loss: weighted least squares

!!! question "Why needed?"
    One equation per non-zero cell (46 million of them) cannot all hold exactly with 100-dimensional vectors. We need a loss that says which cells matter more.

The first idea is plain least squares over all non-zero cells:

\[
J = \sum_{i,j:\,X_{ij}>0} \big(\mathbf{w}_i^\top \tilde{\mathbf{w}}_j + b_i + \tilde b_j - \log X_{ij}\big)^2
\]

!!! failure "Drawback: every cell counts the same"
    Rare co-occurrences are noisy (one chance meeting of *steam* and *ballet* gets the same say as a thousand meetings of *steam* and *engine*), and very frequent pairs such as (*the*, *of*) carry little meaning. Plain least squares gives both the same weight. Weighting by the raw count instead goes too far the other way: in our text8 matrix, the pairs among the 100 most frequent words are 0.022% of the non-zero cells but would receive **23.2%** of the total weight.

<span class="def">The **GloVe loss** is a weighted least-squares objective over the non-zero cells of \(X\), where each cell's squared error is multiplied by a weight \(f(X_{ij})\) that depends only on its count</span>:

\[
J = \sum_{i,j=1}^{V} f(X_{ij})\,\big(\mathbf{w}_i^\top \tilde{\mathbf{w}}_j + b_i + \tilde b_j - \log X_{ij}\big)^2
\]

where \(V\) is the vocabulary size. The weighting function must satisfy **three properties**:

| # | Property | Why |
|---|---|---|
| 1 | \(f(0) = 0\), and \(f(x)\log^2 x \to 0\) as \(x \to 0\) | empty cells drop out of the sum, and the \(\log 0\) term does not blow up |
| 2 | \(f\) is **non-decreasing** | a pair seen more often is never trusted less, so rare (noisy) pairs are not over-weighted |
| 3 | \(f(x)\) is **relatively small for large \(x\)** | very frequent pairs (*the, of*) are not over-weighted |

The paper's choice, a clipped power law:

\[
f(x) =
\begin{cases}
\left(x / x_{\max}\right)^{\alpha} & \text{if } x < x_{\max} \\
1 & \text{otherwise}
\end{cases}
\qquad x_{\max} = 100,\ \ \alpha = 3/4
\]

Below \(x_{\max}\) the weight grows almost linearly; above it the weight stays at 1, so a pair seen a million times counts no more than a pair seen 100 times. The exponent \(3/4\) was chosen empirically and worked better than \(\alpha = 1\); it is the same \(3/4\) that Word2Vec uses to [smooth its negative-sampling distribution](word2vec.md#7-step-4-make-it-fast-with-negative-sampling).

<figure markdown="span">
  ![Weighting function and the distribution of co-occurrence counts](img/glove-weighting.svg){ width="720" }
  <figcaption>Left: f(x) for three exponents with x_max = 100. Right: where the counts of our text8 matrix sit. 78% of the non-zero cells are below 1 (fractional counts from distant neighbours) but hold only 11% of the total count; just 0.19% of the cells (85,915) reach x_max = 100, yet they hold 47% of all counts. f gives the first group small weights and caps the second.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![GloVe weighting function f(x)](img/slides/c42-weighting.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> The weighting function f(x) and its three required properties. <span class="slide-src">LCS2 Lecture 4.2, slide 12 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

!!! example "Worked example: one cell, one gradient step"
    Cell (*ice*, *water*) of text8: \(X = 43.52\), so \(\log X = 3.773\) and \(f = (43.52/100)^{0.75} = 0.536\). Take toy 3-dimensional parameters \(\mathbf{w}_{\text{ice}} = (0.3, 0.2, 0.4)\), \(\tilde{\mathbf{w}}_{\text{water}} = (0.5, 0.1, 0.6)\), \(b_{\text{ice}} = 0.9\), \(\tilde b_{\text{water}} = 1.2\).

    | quantity | calculation | value |
    |---|---|---|
    | prediction | \(0.15 + 0.02 + 0.24 + 0.9 + 1.2\) | 2.510 |
    | error \(e\) | \(2.510 - 3.773\) | −1.263 |
    | loss term | \(0.536 \times (-1.263)^2\) | **0.855** |
    | \(\partial J/\partial \mathbf{w}_{\text{ice}} = 2fe\,\tilde{\mathbf{w}}_{\text{water}}\) | \(-1.354 \times (0.5, 0.1, 0.6)\) | (−0.677, −0.135, −0.812) |
    | \(\partial J/\partial \tilde{\mathbf{w}}_{\text{water}} = 2fe\,\mathbf{w}_{\text{ice}}\) | \(-1.354 \times (0.3, 0.2, 0.4)\) | (−0.406, −0.271, −0.541) |
    | \(\partial J/\partial b = \partial J/\partial \tilde b = 2fe\) | | −1.354 |

    One step with learning rate 0.05 (AdaGrad's first step, with its accumulator at 1, is a plain gradient step): \(\mathbf{w}_{\text{ice}} \to (0.334, 0.207, 0.441)\), \(\tilde{\mathbf{w}}_{\text{water}} \to (0.520, 0.114, 0.627)\), biases \(\to 0.968, 1.268\). The prediction rises to 2.709 and the loss term falls from 0.855 to **0.607**. Each update touches only two vectors and two biases.

**What we measured on text8** (analogy accuracy of the \(W\) vectors and WordSim-353 \(\rho\); everything else fixed):

| weighting | epochs | analogies total | semantic | syntactic | WS-353 |
|---|---|---|---|---|---|
| none: \(f = 1\) on every non-zero cell | 25 | 22.2% | 14.1% | 26.2% | 0.469 |
| \(\alpha = 1\), \(x_{\max} = 100\) | 25 | 12.3% | 12.8% | 12.1% | 0.387 |
| \(\alpha = 3/4\), \(x_{\max} = 100\) (paper) | 25 | 22.7% | 22.4% | 22.8% | 0.454 |
| \(\alpha = 3/4\), \(x_{\max} = 100\) (paper) | 50 | 32.1% | 37.7% | 29.3% | 0.462 |
| \(\alpha = 3/4\), \(x_{\max} = 10\) | 50 | **35.5%** | 37.9% | **34.3%** | **0.471** |

Three honest observations. \(\alpha = 3/4\) clearly beats \(\alpha = 1\), as the paper reports. Weighting mainly helps the **semantic** analogies (14% → 22% at 25 epochs) and costs some syntactic accuracy, so on our small corpus the totals of "no weighting" and the paper's \(f\) are close. And \(x_{\max} = 100\) is tuned for billions of tokens: on text8 only 0.19% of cells reach it, the median weight is tiny, and lowering \(x_{\max}\) to 10 (the value the official GloVe code uses in its text8 demo) gives the best vectors. **Scale \(x_{\max}\) with the corpus.**

### 5. Training, the two vector sets, and cost

!!! question "Why needed?"
    The loss is defined; we still need to fit it, decide which vectors to keep, and know what it costs compared with word2vec.

**Training.** Shuffle the non-zero cells and run **AdaGrad** (an SGD variant with a per-parameter learning rate) over them, initial rate 0.05; the paper runs 50 epochs for vectors under 300 dimensions and 100 epochs otherwise. Each step uses one cell, as in the worked example. Our 100-dimensional model on text8 with the paper's settings (\(x_{\max} = 100\)): the mean weighted error per cell fell from 0.046 after epoch 1 to 0.013 after epoch 50, in 506 seconds on 4 CPU threads, plus 62 seconds to build \(X\).

<figure markdown="span">
  ![Heatmaps of log X and the model's reconstruction for six words](img/glove-fit.svg){ width="700" }
  <figcaption>Left: log X_ij for six text8 words. Right: what our trained GloVe (x_max = 10) predicts for the same 36 cells. The large structure is reproduced (<i>the</i> co-occurs with everything; <i>ice</i>–<i>water</i> and <i>cold</i>–<i>water</i> are high; <i>steam</i>–<i>cold</i> is low), with a mean absolute error of 0.77. Rare cells such as <i>ice</i>–<i>steam</i> (X = 0.39) carry little weight, so the model is allowed to miss them.</figcaption>
</figure>

**Two vector sets, summed.** \(X\) is symmetric, so \(W\) and \(\tilde W\) play the same role and differ only through their random initialization. <span class="def">GloVe's **final word vector** is the sum \(\mathbf{w}_i + \tilde{\mathbf{w}}_i\) of a word's two learned vectors</span>. Averaging two noisy estimates of the same thing reduces noise, much as ensembling does. The paper found a small boost, mostly on semantic analogies. On text8 (\(x_{\max}=10\)):

| vectors | analogies total | semantic | syntactic | WS-353 | MEN |
|---|---|---|---|---|---|
| \(W\) | 35.5% | 37.9% | 34.3% | 0.471 | 0.400 |
| \(\tilde W\) | 36.2% | 38.9% | 34.9% | 0.470 | 0.401 |
| \(W + \tilde W\) | 35.0% | **45.9%** | 29.5% | **0.474** | **0.435** |

The sum gives a large semantic gain (+8 points) and better similarity scores, but loses syntactic accuracy on our corpus, so the total barely moves. The paper's "small boost, mostly semantic" describes the same direction.

**Cost.** One GloVe epoch costs \(O(|X|)\), the number of **non-zero** cells, not \(O(V^2)\) and not \(O(|C|)\) for a corpus of \(|C|\) tokens. Assuming word-pair counts follow a power law, Pennington et al. showed \(|X| = O(|C|^{0.8})\) for their corpora. On text8 prefixes we measured 4.40M non-zero cells for 1M tokens, 14.79M for 4M and 46.40M for 17M: a fitted exponent of **0.83**. Window-based methods such as word2vec grow linearly with \(|C|\).

??? note "How GloVe relates to word2vec's objective (optional)"
    Skip-gram's softmax model is \(Q_{ij} = \exp(\mathbf{w}_i^\top\tilde{\mathbf{w}}_j)/\sum_k \exp(\mathbf{w}_i^\top\tilde{\mathbf{w}}_k)\), and its loss sums \(-\log Q_{ij}\) over every (word, context) occurrence in the corpus. Grouping equal pairs, the same loss is

    \[
    J_{\text{SG}} = -\sum_{i}\sum_{j} X_{ij}\log Q_{ij} = \sum_i X_i\, H(P_i, Q_i)
    \]

    a cross-entropy between the observed distribution \(P_i\) and the model \(Q_i\), weighted by each word's frequency. So skip-gram *also* fits the global co-occurrence matrix, just implicitly, one window at a time. Pennington et al. made three changes: (1) replace cross-entropy, which needs the expensive normalizer of \(Q\) and puts too much weight on unlikely events, with least squares on **unnormalized** counts; (2) take logs, \(\big(\log \hat P_{ij} - \log \hat Q_{ij}\big)^2\), because raw counts are huge; (3) replace the weight \(X_i\) with the cell-wise \(f(X_{ij})\). The result is the GloVe loss. Levy & Goldberg (2014) reached a related conclusion from the other side: SGNS factorizes a shifted PMI matrix (see the [Word2Vec post](word2vec.md#9-why-does-king-man-woman-queen-work)).

!!! failure "Drawback of the model so far"
    GloVe still gives each word **one vector** built from whole-word counts. A word never seen in training gets no vector, a rare word gets a noisy one (text8 GloVe's neighbours of *sitar*: *roshi, ravi, assembles*), and every sense of *bank* is averaged into the same point.

!!! success "What came next"
    **fastText** (2016) builds a word's vector from its character n-grams, so unseen and rare words get sensible vectors (post planned). **Contextual embeddings**, [ELMo and BERT](../pretrained-lms/bert.md) (2018), compute a new vector for every occurrence of a word from its sentence.

## Part 3 — What the vectors can do, and where they fail { .part }

### 6. Results: GloVe vs word2vec

!!! question "Why needed?"
    GloVe's claim was that the global-count route gives *better* vectors, not just different ones. Did it, and does it on a small corpus?

**In the paper** (300 dimensions, 6 billion tokens; word2vec trained by the GloVe authors on the same corpus, marked †):

| model | analogies semantic | syntactic | total | WS-353 | RG-65 | RW (rare words) |
|---|---|---|---|---|---|---|
| CBOW† | 63.6 | **67.4** | 65.7 | 57.2 | 68.2 | 32.5 |
| SG† | 73.0 | 66.0 | 69.1 | 62.8 | 69.7 | 37.2 |
| GloVe | **77.4** | 67.0 | **71.7** | **65.8** | **77.8** | **38.1** |
| GloVe, 42B tokens | 81.9 | 69.3 | 75.0 | 75.9 | 82.9 | 47.8 |

The paper also reports gains when the vectors are used as features for named entity recognition. Later careful comparisons (Levy, Goldberg & Dagan, 2015) found that much of the gap disappears when word2vec and PPMI get the same hyperparameter tricks (window weighting, summing \(W + \tilde W\), context smoothing): the methods are closer than the headline table suggests.

**On text8, measured for this post** (100 dimensions):

| model | train time | analogies total | semantic | syntactic | WS-353 | SimLex-999 | MEN |
|---|---|---|---|---|---|---|---|
| SGNS, window 5 | 87 s | 37.8% | 31.1% | 41.2% | 0.681 | **0.311** | 0.610 |
| SGNS, window 10 | 154 s | **41.0%** | 39.0% | **42.0%** | **0.692** | 0.301 | **0.651** |
| GloVe, window 10, \(x_{\max} = 10\), \(W + \tilde W\) | 62 s + 506 s | 35.0% | **45.9%** | 29.5% | 0.474 | 0.172 | 0.435 |

<figure markdown="span">
  ![Corpus scaling and analogy accuracy of GloVe and word2vec on 1M, 4M and 17M words](img/glove-vs-word2vec.svg){ width="740" }
  <figcaption>Left: non-zero cells of X grow as |C|^0.83 on text8 prefixes, slower than the linear growth of window-based training. Middle and right: analogy accuracy of GloVe (blue) and skip-gram (orange), both with window 10, trained on the first 1M, 4M and all 17M words. GloVe wins every semantic comparison (capitals, currencies, family); skip-gram wins every syntactic one (plurals, tenses, comparatives).</figcaption>
</figure>

On a small corpus the honest result is **mixed**. GloVe is clearly better at semantic analogies at every size (12% vs 7%, 22% vs 11%, 46% vs 39%), but skip-gram is better at syntactic analogies and much better at word similarity, and its rare words are better (skip-gram: *sitar* → *tabla* 0.87, *shankar* 0.86). The paper's overall win came at billions of tokens, with \(x_{\max}\) and the training budget tuned for that scale. The claim that GloVe "works well on small corpora" holds for its semantic analogies here, not across the board.

!!! note "Training time depends on the implementation"
    Our GloVe trainer is a simple numba loop and is slower than the official C code; gensim's word2vec is highly optimized C. Compare the *scaling* (the left panel), not our wall-clock seconds. The GloVe time is the clean 50-epoch run with \(x_{\max} = 100\); the cost per epoch does not depend on \(x_{\max}\).

### 7. Analogies

!!! question "Why needed?"
    The derivation promised that vector differences encode log ratios. Analogies test exactly that.

The analogy *a : b :: c : ?* is answered by the word nearest to \(\mathbf{v}_b - \mathbf{v}_a + \mathbf{v}_c\), excluding \(a, b, c\) (**3CosAdd**, as in the [Word2Vec post](word2vec.md#9-why-does-king-man-woman-queen-work)). The pre-trained GloVe 6B vectors (100-d) answer 65.5% of the Google analogy questions correctly (top-30,000 words, 14,877 questions):

| query | top answers (cosine) |
|---|---|
| man : king :: woman : ? | **queen** 0.77, monarch 0.68, throne 0.68 |
| china : beijing :: india : ? | **delhi** 0.90, pakistan 0.72, islamabad 0.71 |
| india : delhi :: japan : ? | **tokyo** 0.84, osaka 0.76, seoul 0.72 |
| france : paris :: italy : ? | **rome** 0.82, milan 0.74, naples 0.71 |
| walk : walked :: swim : ? | **swam** 0.75, swimming 0.61 |
| good : best :: bad : ? | **worst** 0.70, movie 0.67 |
| big : bigger :: small : ? | larger 0.89, **smaller** 0.87 (second) |

Our 17M-word GloVe gets *queen* only third (after *son*, *daughter*), while skip-gram on the same text puts *queen* first (0.66). Scale matters more than the method for these showcase examples.

### 8. Bias

!!! question "Why needed?"
    Vectors learned from text inherit the associations in that text. Anyone who uses them as features should know what comes along.

The same arithmetic that finds capitals finds stereotypes. In the pre-trained GloVe 6B vectors:

| query | top answers |
|---|---|
| man : doctor :: woman : ? | **nurse** 0.77, physician 0.72, doctors 0.68 |
| father : doctor :: mother : ? | **nurse** 0.79, patient 0.74, doctors 0.71 |
| man : surgeon :: woman : ? | physician 0.74, dentist 0.72, urologist 0.69, orthopedic 0.68, nurse 0.68 |
| father : engineer :: mother : ? | technician 0.72, engineers 0.66, worker 0.61, nurse 0.60 |

!!! warning "Common mistake"
    The famous example is sometimes quoted as *father : computer programmer :: mother : homemaker* in GloVe. The original finding was *man : computer programmer :: woman : homemaker*, in word2vec vectors trained on Google News (Bolukbasi et al., 2016); GloVe 6B has no *computer_programmer* token. Also, 3CosAdd is **not allowed to return an input word**. Without that rule the nearest word to *doctor − man + woman* is *doctor* itself (0.87), with *nurse* second (0.78). The bias is real (*nurse* is far closer than it should be), but the exclusion rule makes analogies look more stereotyped than the geometry is (Nissim, van Noord & van der Goot, 2020).

Bias in embeddings matters because the vectors feed downstream systems (search, résumé screening, coreference). Mitigations include projecting out a learned gender direction (Bolukbasi et al., 2016), training on balanced or counterfactually augmented data, and measuring bias with association tests (WEAT; Caliskan et al., 2017).

### 9. Tracking meaning change over time

!!! question "Why needed?"
    If vectors capture how a word is used, then vectors trained on different decades capture how its use **changed**: a quantitative tool for historical linguistics.

<span class="def">**Diachronic word embeddings** are separate embedding spaces trained on text from successive time periods and aligned so that the same word can be compared across periods</span>.

```mermaid
flowchart TD
    A["Split a dated corpus by decade<br/>1800s · 1810s · … · 1990s"] --> B["Train one embedding per decade<br/>(GloVe, SGNS, PPMI-SVD)"]
    B --> C["Align the spaces<br/>orthogonal Procrustes rotation R"]
    C --> D["Compare a word across decades<br/>cosine distance, nearest neighbours"]
    D --> E["<span style='color:#fff'>Detect meaning change<br/>broadcast, gay, awful</span>"]
    style E fill:#3c5ac8
```

Alignment is needed because each training run lands in an arbitrarily rotated space; dimension 7 in the 1900s model means nothing in the 1990s model. Orthogonal Procrustes finds the rotation \(R\) (with \(R^\top R = I\)) minimizing \(\lVert W^{(t)}R - W^{(t+1)}\rVert_F\), which keeps all within-decade cosines unchanged.

Hamilton, Leskovec & Jurafsky (2016) did this on Google Books and the Corpus of Historical American English (COHA) and found:

| word | earlier sense (moved away from) | later sense (moved towards) | shift began |
|---|---|---|---|
| broadcast | scatter, seed (sowing by hand) | transmit, radio | about 1920 |
| gay | happy, showy | homosexual, lesbian | about 1950 |
| awful | impressive, majestic ("full of awe") | disgusting, mess | before 1800 |

They also found two statistical laws: **frequent words change more slowly** (law of conformity), and, at equal frequency, **more polysemous words change faster** (law of innovation).

A trained model is a snapshot of its corpus. In GloVe 6B (2014 text), *broadcast*'s neighbours are only the modern sense: *broadcasts* 0.87, *television* 0.87, *aired* 0.84, *broadcasting* 0.83, *radio* 0.81. The farming sense has left no trace.

!!! warning "Common mistake"
    The method is sometimes described as "train GloVe on New York Times articles for each decade from 1950 to 2010". The study the *broadcast* example comes from used SGNS, PPMI and SVD embeddings on Google Books and COHA, by decade from 1800 to 1990. Any embedding method works for the idea; the corpus has to reach back before the shift (about 1920 for *broadcast*).

### 10. Limitations, and what came next

!!! failure "Where GloVe fails (seen in our models)"
    | problem | evidence | fixed by |
    |---|---|---|
    | **One static vector per word** | GloVe 6B: all top neighbours of *bank* are financial (*banks* 0.81, *banking* 0.75, *credit* 0.70); text8 GloVe mixes senses (*monetary* 0.62, *gaza* 0.61, from the West Bank) | contextual embeddings: [ELMo, BERT](../pretrained-lms/bert.md) |
    | **No polysemy** | GloVe 6B: *java* → *sumatra, surabaya, semarang*; the programming language is absent | contextual embeddings, sense embeddings |
    | **Antonyms look similar** | text8 GloVe: sim(*good*, *bad*) = 0.77, higher than sim(*good*, *excellent*) = 0.54 | supervised fine-tuning, contextual models |
    | **No vector for unseen words** | a typo or a new word has no row in \(X\) | fastText: character n-grams |
    | **Rare words are weak** | \(f\) gives rare pairs tiny weights; text8 *sitar* → *roshi, ravi, assembles* | more data, fastText |
    | **Memory for \(X\)** | 46.4M non-zero cells for 17M tokens; billions for web-scale text (the paper's 42B-token run) | streaming methods, subword models |
    | **Bias** | *man : doctor :: woman : nurse* | debiasing, careful data |

!!! success "What came next"
    Static vectors (Word2Vec, GloVe) became the standard **input layer** of neural NLP models from 2014 to 2018, either frozen or fine-tuned with the task. **fastText** (Bojanowski et al., 2017) added subword information. Then **contextual embeddings** replaced the lookup table with a network that reads the whole sentence: [ELMo and BERT](../pretrained-lms/bert.md). The sequence models that consume these vectors start with the [RNN](../sequence/rnn.md), and the Transformer's [self-attention](../transformers/self-attention.md) turns static input embeddings into contextual ones.

## Code

=== "From scratch (NumPy)"

    ```python
    import numpy as np
    from collections import Counter

    # ---- 1. corpus and vocabulary (text8: one line of lower-case Wikipedia text) ----
    words = open("text8").read().split()[:1_000_000]          # first 1M words
    cnt = Counter(words)
    vocab = [w for w, c in cnt.most_common() if c >= 5]
    ix = {w: i for i, w in enumerate(vocab)}; V = len(vocab)
    ids = np.array([ix[w] for w in words if w in ix])

    # ---- 2. co-occurrence matrix X: window 10, a word at distance k adds 1/k ----
    keys, vals = [], []
    for k in range(1, 11):
        a, b = ids[:-k], ids[k:]
        keys += [a * V + b, b * V + a]                       # symmetric: (i, j) and (j, i)
        vals += [np.full(2 * len(a), 1 / k)]
    keys, vals = np.concatenate(keys), np.concatenate(vals)
    cells, inv = np.unique(keys, return_inverse=True)
    x = np.bincount(inv, weights=vals)                       # non-zero X_ij only
    I, J = cells // V, cells % V
    print(f"V = {V:,}   non-zero cells = {len(x):,}")

    # ---- 3. GloVe: weighted least squares on log X, AdaGrad, mini-batches ----
    d, x_max, alpha, lr, epochs, B = 50, 10.0, 0.75, 0.05, 25, 20_000
    f = np.minimum((x / x_max) ** alpha, 1.0); logx = np.log(x)
    rng = np.random.default_rng(0)
    W, C = (rng.random((V, d)) - .5) / d, (rng.random((V, d)) - .5) / d
    bw, bc = np.zeros(V), np.zeros(V)
    GW, GC, Gbw, Gbc = np.ones((V, d)), np.ones((V, d)), np.ones(V), np.ones(V)

    for ep in range(epochs):
        order, J_total = rng.permutation(len(x)), 0.0
        for s in range(0, len(x), B):
            b = order[s:s + B]; i, j = I[b], J[b]
            diff = (W[i] * C[j]).sum(1) + bw[i] + bc[j] - logx[b]   # w_i.c_j + b_i + b_j - log X_ij
            J_total += (f[b] * diff ** 2).sum()
            g = (f[b] * diff)[:, None]
            gw, gc = g * C[j], g * W[i]                              # dJ/dw_i, dJ/dc_j (factor 2 folded in lr)
            for P, G, idx, grad in ((W, GW, i, gw), (C, GC, j, gc)):
                upd = np.zeros_like(P); np.add.at(upd, idx, grad)    # rows can repeat in a batch
                sq = np.zeros_like(G);  np.add.at(sq, idx, grad ** 2)
                P -= lr * upd / np.sqrt(G); G += sq
            for p, G, idx in ((bw, Gbw, i), (bc, Gbc, j)):
                upd = np.bincount(idx, g[:, 0], V)
                p -= lr * upd / np.sqrt(G); G += np.bincount(idx, g[:, 0] ** 2, V)
        print(f"epoch {ep + 1:2d}   J / cell = {J_total / len(x):.4f}")

    # ---- 4. use W + C as the word vectors ----
    E = W + C; E /= np.linalg.norm(E, axis=1, keepdims=True)
    for q in ["king", "water", "france", "three"]:
        s = E @ E[ix[q]]
        print(q, "->", [vocab[t] for t in np.argsort(-s)[1:6]])
    ```

    Output after about 6 minutes on one CPU core (13,966 words, 4,397,514 non-zero cells, J per cell 0.149 → 0.057): *king* → iii, queen, ii, henry, philip; *france* → spain, germany, portugal, russia, paris; *three* → four, six, five, two, seven.

=== "gensim (pre-trained GloVe)"

    ```python
    # pip install gensim
    import gensim.downloader as api
    kv = api.load("glove-wiki-gigaword-100")       # GloVe 6B, 100-d, 400k words (~128 MB)
    # or, from a local copy:  KeyedVectors.load_word2vec_format("glove-wiki-gigaword-100.gz")

    print(kv.most_similar("broadcast", topn=5))                                   # neighbours
    print(kv.most_similar(positive=["king", "woman"], negative=["man"], topn=3))  # analogy
    print(kv.similarity("ice", "solid"), kv.similarity("steam", "gas"))

    # bias probe: 3CosAdd never returns an input word ...
    print(kv.most_similar(positive=["doctor", "woman"], negative=["man"], topn=3))
    # ... so also look at the raw nearest words to the target vector, inputs included
    print(kv.similar_by_vector(kv["doctor"] - kv["man"] + kv["woman"], topn=3))
    ```

    Output: *broadcasts* 0.868, *television* 0.866, …; *queen* 0.770; 0.417 and 0.449; *nurse* 0.774, …; then *doctor* 0.866, *nurse* 0.776, *physician* 0.713.

=== "PyTorch"

    ```python
    import torch, torch.nn as nn

    class GloVe(nn.Module):
        def __init__(self, V, d):
            super().__init__()
            self.w, self.c = nn.Embedding(V, d), nn.Embedding(V, d)      # word and context vectors
            self.bw, self.bc = nn.Embedding(V, 1), nn.Embedding(V, 1)    # biases b_i, b~_j
            for e in (self.w, self.c): nn.init.uniform_(e.weight, -0.5 / d, 0.5 / d)
            for e in (self.bw, self.bc): nn.init.zeros_(e.weight)

        def forward(self, i, j, x, x_max=10.0, alpha=0.75):
            pred = (self.w(i) * self.c(j)).sum(1) + self.bw(i).squeeze(1) + self.bc(j).squeeze(1)
            f = torch.clamp((x / x_max) ** alpha, max=1.0)                 # weighting function
            return (f * (pred - torch.log(x)) ** 2).mean()

    def train_glove(I, J, X, V, d=50, epochs=25, batch=20_000, lr=0.05):
        """I, J: LongTensor of row/column ids of the non-zero cells; X: FloatTensor of their counts."""
        model = GloVe(V, d)
        opt = torch.optim.Adagrad(model.parameters(), lr=lr)
        for ep in range(epochs):
            total = 0.0
            for b in torch.randperm(len(X)).split(batch):
                loss = model(I[b], J[b], X[b])
                opt.zero_grad(); loss.backward(); opt.step()
                total += loss.item() * len(b)
            print(f"epoch {ep + 1}: J / cell = {total / len(X):.4f}")
        return (model.w.weight + model.c.weight).detach()                # W + C
    ```

    Run on the same 1M-word matrix for 10 epochs (J per cell 0.061): *king* → ii, iii, philip, emperor, iv; *france* → spain, germany, paris, italy, portugal.

=== "TensorFlow"

    ```python
    import tensorflow as tf

    class GloVe(tf.keras.Model):
        def __init__(self, V, d, x_max=10.0, alpha=0.75):
            super().__init__()
            init = tf.keras.initializers.RandomUniform(-0.5 / d, 0.5 / d)
            self.w = tf.keras.layers.Embedding(V, d, embeddings_initializer=init)   # word vectors
            self.c = tf.keras.layers.Embedding(V, d, embeddings_initializer=init)   # context vectors
            self.bw = tf.keras.layers.Embedding(V, 1, embeddings_initializer="zeros")
            self.bc = tf.keras.layers.Embedding(V, 1, embeddings_initializer="zeros")
            self.x_max, self.alpha = x_max, alpha

        def loss_fn(self, i, j, x):
            pred = tf.reduce_sum(self.w(i) * self.c(j), 1) + tf.squeeze(self.bw(i), 1) + tf.squeeze(self.bc(j), 1)
            f = tf.minimum((x / self.x_max) ** self.alpha, 1.0)
            return tf.reduce_mean(f * (pred - tf.math.log(x)) ** 2)

    def train_glove(I, J, X, V, d=50, epochs=25, batch=20_000, lr=0.05):
        """I, J: int arrays of row/column ids of the non-zero cells; X: float32 counts."""
        model, opt = GloVe(V, d), tf.keras.optimizers.Adagrad(lr, initial_accumulator_value=1e-8)
        data = tf.data.Dataset.from_tensor_slices((I, J, X)).shuffle(len(X)).batch(batch)
        for ep in range(epochs):
            total = 0.0
            for i, j, x in data:
                with tf.GradientTape() as tape:
                    loss = model.loss_fn(i, j, x)
                grads = tape.gradient(loss, model.trainable_variables)
                opt.apply_gradients(zip(grads, model.trainable_variables))
                total += float(loss) * len(x)
            print(f"epoch {ep + 1}: J / cell = {total / len(X):.4f}")
        return model.w.embeddings + model.c.embeddings                     # W + C
    ```

    Run on the same matrix for 10 epochs (J per cell 0.089): *france* → leader, paris, spain, …; *three* → four, five, two. It converges more slowly than the PyTorch version; give it the full 25 epochs.

## Exam-style questions

??? question "Q1. List two advantages and two drawbacks each of count-based and prediction-based word vectors. Which advantages does GloVe try to combine?"
    Count-based: fast training (one counting pass) and efficient use of global statistics; but they mainly capture similarity and give frequent pairs disproportionate weight. Prediction-based: better downstream features and linear analogy structure; but cost grows with corpus size and global statistics are used only implicitly. GloVe keeps the **global counts** of the first and the **linear vector structure** of the second, by fitting vectors to \(\log X\) with a weighted loss.

??? question "Q2. P(k|ice) and P(k|steam) for k = solid, gas, water, fashion are 1.9×10⁻⁴ / 2.2×10⁻⁵, 6.6×10⁻⁵ / 7.8×10⁻⁴, 3.0×10⁻³ / 2.2×10⁻³, 1.7×10⁻⁵ / 1.8×10⁻⁵. Compute the ratios and interpret them."
    solid: \(1.9\times10^{-4}/2.2\times10^{-5} = 8.6\) (the paper reports 8.9 from unrounded counts): related to ice. gas: \(6.6\times10^{-5}/7.8\times10^{-4} = 0.085\): related to steam. water: \(3.0/2.2 = 1.36\) and fashion: \(1.7/1.8 = 0.94\) (paper 0.96): both near 1, so they do not discriminate (water is related to both, fashion to neither). Note that \(P(\text{water}\mid\text{ice})\) is the largest raw probability; only the ratio reveals that *solid* is the informative probe.

??? question "Q3. Starting from F((wᵢ − wⱼ)ᵀw̃ₖ) = Pᵢₖ/Pⱼₖ, derive the GloVe model. Why does F have to be exp?"
    Swapping the roles of word and context must leave the model unchanged, so \(F\) must satisfy \(F(a-b) = F(a)/F(b)\): a homomorphism from addition to multiplication, whose continuous solution is \(F = \exp\). Then \(\exp(\mathbf{w}_i^\top\tilde{\mathbf{w}}_k) = P_{ik} = X_{ik}/X_i\), so \(\mathbf{w}_i^\top\tilde{\mathbf{w}}_k = \log X_{ik} - \log X_i\). \(\log X_i\) depends only on \(i\), so it becomes a bias \(b_i\); adding \(\tilde b_k\) restores symmetry: \(\mathbf{w}_i^\top\tilde{\mathbf{w}}_k + b_i + \tilde b_k = \log X_{ik}\).

??? question "Q4. Derive the same model by averaging the two conditional probabilities. What does this shortcut not explain?"
    \(\mathbf{w}_i^\top\mathbf{w}_j = \log X_{ij} - \log X_i\) and \(\mathbf{w}_j^\top\mathbf{w}_i = \log X_{ij} - \log X_j\). Adding and halving: \(\mathbf{w}_i^\top\mathbf{w}_j = \log X_{ij} - \frac12\log X_i - \frac12\log X_j\); the last two terms become biases. It assumes from the start that a dot product should equal a log probability. It does not justify that choice; the ratio argument derives it from the requirement that vector differences encode probability ratios.

??? question "Q5. With x_max = 100 and α = 0.75, compute f(x) for x = 1, 10, 43.52, 100 and 377,735 (the count of the pair (the, of) in text8)."
    \(f(1) = 0.01^{0.75} = 0.032\); \(f(10) = 0.1^{0.75} = 0.178\); \(f(43.52) = 0.4352^{0.75} = 0.536\); \(f(100) = 1\); \(f(377{,}735) = 1\) (capped). The most frequent pair in the corpus gets the same weight as a pair seen 100 times, and 31× the weight of a pair seen once.

??? question "Q6. State the three properties of the weighting function and explain what goes wrong if each is violated."
    (1) \(f(0) = 0\) with \(f(x)\log^2 x\) finite as \(x \to 0\): otherwise empty cells would enter the loss with \(\log 0 = -\infty\). (2) Non-decreasing: otherwise a rarely seen (noisy) pair could outweigh a well-attested one. (3) Relatively small for large \(x\): otherwise frequent, uninformative pairs (*the, of*) dominate; weighting by raw count would put 23% of our text8 loss on pairs of the 100 most frequent words.

??? question "Q7. One GloVe step: X = 43.52, x_max = 100, α = 0.75, w = (0.3, 0.2, 0.4), w̃ = (0.5, 0.1, 0.6), b = 0.9, b̃ = 1.2. Compute the loss term and the gradient with respect to w."
    Prediction \(= 0.41 + 2.1 = 2.51\); \(\log 43.52 = 3.773\); error \(e = -1.263\); \(f = 0.536\). Loss term \(= 0.536 \times 1.595 = 0.855\). \(\partial J/\partial\mathbf{w} = 2fe\,\tilde{\mathbf{w}} = -1.354\times(0.5, 0.1, 0.6) = (-0.677, -0.135, -0.812)\). A step with \(\eta = 0.05\) moves \(\mathbf{w}\) to \((0.334, 0.207, 0.441)\) and lowers the loss term to 0.607 (after also updating \(\tilde{\mathbf{w}}\) and both biases).

??? question "Q8. Why does GloVe learn two vectors per word, and why is their sum used? What happened on text8?"
    The model has separate word and context roles (\(\mathbf{w}_i\), \(\tilde{\mathbf{w}}_j\)). Because \(X\) is symmetric the two sets are equivalent up to random initialization, so summing them averages two noisy estimates and reduces overfitting. On text8 the sum raised semantic analogy accuracy from 37.9% to 45.9% and MEN from 0.400 to 0.435, but lowered syntactic accuracy from 34.3% to 29.5%.

??? question "Q9. A corpus grows from 4M to 17M tokens and |X| grows from 14.79M to 46.40M non-zero cells. Estimate the exponent in |X| ∝ |C|^β and compare GloVe's per-epoch cost with word2vec's."
    \(\beta = \ln(46.40/14.79)/\ln(17/4) = 1.143/1.447 = 0.79\) (0.83 fitted over 1M–17M; the paper reports 0.8). GloVe's epoch cost grows as \(|C|^{0.8}\), word2vec's linearly in \(|C|\); 4× more text costs GloVe about 3× more per epoch and word2vec 4× more. GloVe still pays one \(O(|C|)\) counting pass.

??? question "Q10. Explain how word embeddings can detect that 'broadcast' changed meaning. Why must the embedding spaces be aligned?"
    Train one embedding per decade, align consecutive spaces with an orthogonal Procrustes rotation, then compare *broadcast*'s vector or its nearest neighbours across decades: neighbours move from *scatter, seed* towards *transmit, radio* from about 1920. Alignment is needed because each run's space is arbitrarily rotated; without it, coordinates and cross-decade cosines are meaningless. An orthogonal rotation keeps every within-decade cosine unchanged.

## Further learning

<a class="video-card" href="https://www.youtube.com/watch?v=qI0O8ksKImw">
  <img src="https://img.youtube.com/vi/qI0O8ksKImw/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LLMs | Word Representation: GloVe | Lec 4.2</span>
    <span class="video-card__meta">LCS2, IIT Delhi (Prof. Tanmoy Chakraborty) · YouTube</span>
    <span class="video-card__text">Count-based vs prediction-based vectors, the ice/steam ratio intuition, the averaging route to the GloVe model, the weighting function, and uses of embeddings: analogies, bias and meaning change. This post adds the full ratio derivation and experiments on text8. Slides: lcs2-iitd.github.io/ELL881-AIL821-2401</span>
  </span>
</a>

## References

1. Pennington, Socher & Manning (2014). *GloVe: Global Vectors for Word Representation.* EMNLP. <https://aclanthology.org/D14-1162/>
2. Stanford NLP. *GloVe* project page, code and pre-trained vectors. <https://nlp.stanford.edu/projects/glove/>
3. Jurafsky & Martin. *Speech and Language Processing* (3rd ed.), Ch. 6 "Vector Semantics and Embeddings" (6.8–6.12: word2vec, other embeddings, bias, historical change). <https://web.stanford.edu/~jurafsky/slp3/>
4. Mikolov, Sutskever, Chen, Corrado & Dean (2013). *Distributed Representations of Words and Phrases and their Compositionality.* <https://arxiv.org/abs/1310.4546>
5. Levy & Goldberg (2014). *Neural Word Embedding as Implicit Matrix Factorization.* NeurIPS.
6. Levy, Goldberg & Dagan (2015). *Improving Distributional Similarity with Lessons Learned from Word Embeddings.* TACL. <https://aclanthology.org/Q15-1016/>
7. Bolukbasi, Chang, Zou, Saligrama & Kalai (2016). *Man is to Computer Programmer as Woman is to Homemaker? Debiasing Word Embeddings.* <https://arxiv.org/abs/1607.06520>
8. Caliskan, Bryson & Narayanan (2017). *Semantics derived automatically from language corpora contain human-like biases.* Science 356(6334).
9. Nissim, van Noord & van der Goot (2020). *Fair is Better than Sensational: Man is to Doctor as Woman is to Doctor.* Computational Linguistics 46(2). <https://aclanthology.org/2020.cl-2.7/>
10. Hamilton, Leskovec & Jurafsky (2016). *Diachronic Word Embeddings Reveal Statistical Laws of Semantic Change.* ACL. <https://arxiv.org/abs/1605.09096>
11. Bojanowski, Grave, Joulin & Mikolov (2017). *Enriching Word Vectors with Subword Information* (fastText). <https://arxiv.org/abs/1607.04606>
12. Chakraborty, T. *Large Language Models: Introduction and Recent Advances* (ELL881/AIL821), Lecture 4.2 slides "Word Representation Part-II", IIT Delhi. <https://lcs2-iitd.github.io/ELL881-AIL821-2401/>
13. Řehůřek & Sojka. *gensim* KeyedVectors and pre-trained models. <https://radimrehurek.com/gensim/models/keyedvectors.html>
