---
title: "Subword Tokenization: BPE, WordPiece & SentencePiece"
status: deep
description: "How LLM tokenizers work: byte-pair encoding (BPE), WordPiece, unigram and SentencePiece, built step by step and compared on the same text."
---

Every modern language model reads text as **subword tokens**: frequent words stay whole, rare words are split into reusable pieces. This post builds the three algorithms that every LLM uses, in the order they are usually taught:

- **Byte-Pair Encoding (BPE):** merge the most *frequent* pair (GPT-2/3/4, RoBERTa, BART, LLaMA).
- **WordPiece:** merge the pair that most raises the *likelihood* (BERT, DistilBERT).
- **Unigram LM + SentencePiece:** start big and *prune* with EM, sample segmentations (T5, ALBERT, XLNet, mBART).

It continues [Text Normalization](text-normalization.md), which ended with the closed-vocabulary problem, and feeds every later post on [BERT](../pretrained-lms/bert.md) and the GPT family.

!!! abstract "Syllabus"
    **Large Language Models, Unit 2:** BPE, WordPiece, SentencePiece (Lecture 11, *Tokenization Strategies*).

    **Prerequisites:** [Text Normalization](text-normalization.md) (word tokens, Zipf and Heaps' laws), [N-gram Language Models](../language-models/ngram-language-models.md) (unigram probabilities, maximum-likelihood estimates), the idea of dynamic programming (Viterbi).

!!! info "The experiments on this page"
    - **Corpus:** text8 (100M characters of cleaned English Wikipedia: lower-case letters and spaces only). **Train** on the first 5M words, **test** on the last 500k words: the same split as the [n-gram post](../language-models/ngram-language-models.md).
    - **Tokenizers:** our from-scratch BPE, WordPiece and Unigram code (the [Code](#code) section), Hugging Face `tokenizers` 0.23 and Google `sentencepiece` 0.2, with vocabularies of 1k to 32k.
    - Every toy example was re-run in code. Where our numbers differ from the commonly quoted ones, the difference is explained.

## Why do we need subwords?

A model has a fixed **vocabulary**: a table of units, each with its own embedding vector. Which units should go in it? There are two obvious answers, and both fail.

| Unit | Vocabulary on text8 | Length of a word | What goes wrong |
|---|---|---|---|
| **Word** | 36,280 types (count ≥ 5) | 1 token | **4.77%** of test tokens are out-of-vocabulary (OOV), 13,772 of 34,958 test types are unseen. All become `[UNK]`. |
| **Character** | 27 symbols | **5.86** tokens (letters + space) | no OOV, but sequences are almost 6× longer, and attention cost grows with the square of length. A character means little on its own. |
| **Subword** (BPE, 8k) | 8,000 | **1.25** tokens | no OOV; 82.7% of test words stay whole; rare words become pieces like *un · believ · ably*. |

The word row is the [Zipf's law](text-normalization.md#zipfs-law-few-words-are-common-most-are-rare) problem in action: of the 125,354 word types in our 5M training words, **57,182 occur only once**. A word-level model can never learn those, and new words (*COVID*, names, typos) keep arriving at test time. Subwords are the middle ground:

- **frequent words are not split** (*the*, *running*);
- **rare words are decomposed into meaningful subwords** (*un + believ + ably*), so their meaning can be composed from pieces the model has seen many times.

All three algorithms in this post are **data-driven** and have two parts:

1. <span class="def">a **token learner** that reads a training corpus and builds a vocabulary (and, for BPE, an ordered list of merge rules);</span>
2. a **token segmenter** that splits new text using that vocabulary.

## How the ideas evolved

```mermaid
flowchart TD
    W["Word-level vocabulary"] -- "open vocabulary: OOV words become UNK" --> C["Character-level"]
    C -- "sequences ~6× longer, characters carry little meaning" --> B["BPE (Sennrich et al., 2016)<br/>merge the most frequent pair"]
    B -- "frequency favours pairs of very common symbols" --> WP["WordPiece (Schuster & Nakajima 2012; BERT 2018)<br/>merge the pair that most raises likelihood"]
    WP -- "greedy and deterministic: one fixed split per word" --> U["Unigram LM (Kudo, 2018)<br/>probabilistic, prune with EM, sample splits"]
    U -- "still needs spaces to pre-split words" --> SP["SentencePiece (Kudo & Richardson, 2018)<br/>raw text, space as a symbol ▁"]
    style SP fill:#3c5ac8
    SP["<span style='color:#fff'>SentencePiece (Kudo & Richardson, 2018)<br/>raw text, space as a symbol ▁</span>"]
```

!!! note "A note on dates"
    The chart follows the teaching order. Historically, WordPiece (2012, for Japanese and Korean voice search) is older than BPE for NLP (2016). BPE itself is a 1994 data-compression algorithm (Gage) that Sennrich et al. re-purposed for machine translation.

## 1. Byte-Pair Encoding (BPE)

!!! question "Why needed?"
    We want a vocabulary of a chosen size that keeps frequent strings whole. The simplest rule that achieves this: start from characters and keep gluing together the pair of symbols you see most often.

### The learner

Start with a vocabulary of all characters. Repeat \(k\) times: count every pair of adjacent symbols in the corpus (weighted by word frequency), merge the most frequent pair into a new symbol, and rewrite the corpus.

\[
(a^{*}, b^{*}) = \arg\max_{(a,b)} \; \sum_{w \in \text{corpus}} \operatorname{freq}(w)\cdot \operatorname{count}_w(a\,b), \qquad V \leftarrow V \cup \{a^{*}b^{*}\}
\]

Here \(\operatorname{freq}(w)\) is how often word \(w\) occurs and \(\operatorname{count}_w(a\,b)\) is how often symbol \(a\) is directly followed by \(b\) inside \(w\). The final vocabulary size is (number of characters) + \(k\), so \(k\) is the knob that sets the vocabulary size.

```text
function BYTE-PAIR-ENCODING(strings C, number of merges k) returns vocab V
    V ← all unique characters in C
    for i = 1 to k:
        tL, tR ← most frequent pair of adjacent tokens in C
        tNEW ← tL + tR                       # concatenate
        V ← V ∪ {tNEW}
        replace every adjacent (tL, tR) in C with tNEW
    return V   (and the ordered list of merges)
```

**Pre-tokenization** comes first: the corpus is split into words (on spaces and punctuation) and each distinct word is stored once with its count. Merges never cross a word boundary. Many implementations add an end-of-word marker (`</w>`, or `▁` at the start of a word) so that *est* at the end of *newest* differs from *est* in *estimate*.

!!! example "Worked example: a toy corpus (verified in code)"
    Corpus: *cat* ×10, *bat* ×5, *bag* ×12, *tag* ×4, *cats* ×5. Base vocabulary: {a, b, c, g, s, t}.

    **Merge 1.** Count adjacent pairs, weighting by word frequency:

    | pair | from | count |
    |---|---|---|
    | **a t** | cat 10 + bat 5 + cats 5 | **20** |
    | b a | bat 5 + bag 12 | 17 |
    | a g | bag 12 + tag 4 | 16 |
    | c a | cat 10 + cats 5 | 15 |
    | t s | cats 5 | 5 |
    | t a | tag 4 | 4 |

    Merge **a + t → at**. Corpus: c·at, b·at, b·a·g, t·a·g, c·at·s.

    **Merge 2.** Counts now: a g 16, c at 15, b a 12, b at 5, at s 5, t a 4. Merge **a + g → ag**.

    **Merge 3.** c at 15, b ag 12, b at 5, at s 5, t ag 4. Merge **c + at → cat**.

    After 3 merges: vocabulary {a, b, c, g, s, t, at, ag, cat}; corpus *cat*, b·at, b·ag, t·ag, cat·s.

    (Pair tables often leave out *t a* = 4. It never wins, so the result is the same.)

<figure markdown="span" class="slide-fig">
  ![BPE training algorithm pseudocode](img/slides/l11-bpe-algorithm.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> The BPE token learner. <span class="slide-src">LLM Lecture 11, slide 5 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

### The segmenter

To tokenize new text, split each word into characters and **apply the learned merges in the order they were learned**:

- *bags* → b·a·g·s → (rule 1, a t: nothing) → (rule 2, a g) b·ag·s → (rule 3: nothing) → **b · ag · s**.
- *mat* → *m* was never seen, so it becomes **[UNK] · at**. Only the unknown character is lost, not the whole word.

### BPE on real data

On 5M words of text8, our from-scratch learner (with `</w>`) takes 4 s for the first 10 merges and 352 s for 1,000 merges, because each merge re-counts all 125,354 word types. Library implementations update the pair counts incrementally and train 8,000 merges in about 1 second.

<figure markdown="span">
  ![First BPE merges on text8](img/bpe-merges.svg){ width="680" }
  <figcaption>The first 12 merges on 5M words of text8. Green merges attach a letter to the end-of-word marker: English word endings (-e, -s, -d, -t, -y) are learned first, then frequent letter pairs (th, in, er), and by merge 10 the whole word <i>the</i>. By merge 1,000 the units are morphemes and short words: <i>party</i>, <i>west</i>, <i>electr</i>, <i>tradi</i>.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![BPE example: token counts and pair counts for cat, bat, bag, tag, cats](img/slides/l11-bpe-example.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> A toy BPE run: the most frequent pair is merged at each step. <span class="slide-src">LLM Lecture 11, slide 9 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

With 8,000 merges, the Hugging Face BPE splits rare words like this:

| word | BPE 8k segmentation |
|---|---|
| unhappiness | un · happ · iness |
| unbelievably | un · believ · ably |
| photosynthesis | photo · synthesis |
| tokenization | to · ken · ization |
| antidisestablishmentarianism | ant · id · is · establishment · arian · ism |
| the, running | the · running (whole) |

Most splits look like morphemes, but not all: *ant · id · is* is a frequency accident, not *anti · dis*.

### Byte-level BPE

!!! question "Why needed?"
    A character vocabulary for all of Unicode needs about 150k symbols before any merge, and any character missing from training still becomes `[UNK]`.

GPT-2 and RoBERTa run BPE over **bytes** of the UTF-8 encoding instead of characters. The base vocabulary is exactly **256 bytes**, so every possible string can be encoded and `[UNK]` is never needed. GPT-2 adds 50,000 merges (+1 end-of-text token = 50,257) and forbids merges across character categories (letters with punctuation), so that *dog*, *dog.* and *dog!* don't each become separate tokens.

!!! failure "Drawback"
    The merge criterion is **raw frequency**. A pair of two very common symbols (such as *e* and the end of a word) wins even if the pair carries no new information, because each part is common anyway. And the segmenter is **deterministic**: each word has exactly one split, so the model never sees that *un·believ·ably* and *unbeliev·ably* are the same word.

!!! success "What came next"
    WordPiece changes the criterion from *frequency* to *how much the merge raises the likelihood of the data*.

## 2. WordPiece

!!! question "Why needed?"
    Merge pairs whose parts appear together **more often than chance**, not just pairs that are frequent.

WordPiece (Schuster & Nakajima, 2012; used in Google's NMT system in 2016 and in BERT, DistilBERT, MobileBERT, Funnel Transformer and MPNet) has the same pre-tokenization and base vocabulary as BPE, with two differences.

**1. Word-internal marker.** Every symbol that does not start a word gets the prefix `##`. *token* → t · ##o · ##k · ##e · ##n. So *s* (start of *sun*) and *##s* (end of *flows*) are different tokens.

**2. Merge score.** Instead of the pair count, WordPiece merges the pair with the highest

\[
\operatorname{score}(a, b) = \frac{\operatorname{freq}(ab)}{\operatorname{freq}(a)\times\operatorname{freq}(b)}
\]

where \(\operatorname{freq}(ab)\) is how often the pair occurs adjacently and \(\operatorname{freq}(a)\), \(\operatorname{freq}(b)\) are how often each symbol occurs. A pair scores high when its parts **rarely occur apart**.

??? note "Why this score means 'largest likelihood gain'"
    Model the corpus as a sequence of independent symbols with probabilities \(p(x) = \operatorname{freq}(x)/N\), where \(N\) is the total number of symbols. If we merge \(a\) and \(b\), every adjacent occurrence of \(ab\) is now scored once as \(p(ab)\) instead of twice as \(p(a)\,p(b)\). Ignoring the small changes to \(N\) and to the other counts, the log-likelihood changes by about

    \[
    \Delta \log L \approx \operatorname{freq}(ab)\,\log\frac{p(ab)}{p(a)\,p(b)} .
    \]

    <span class="def">The fraction inside the log is the **pointwise mutual information** (PMI) of the pair: how much more often \(a\) and \(b\) occur together than if they were independent (the same PMI as in the [sparse vectors post](../embeddings/sparse-vectors.md)).</span> The score \(\operatorname{freq}(ab)/(\operatorname{freq}(a)\operatorname{freq}(b))\) equals \(p(ab)/(p(a)p(b))\) divided by the constant \(N\), so ranking pairs by it ranks them by PMI. The Hugging Face implementation uses exactly this score. Google's original WordPiece was described only as "maximise the language-model likelihood"; its exact rule was never published, so the PMI score is the standard reconstruction.

!!! example "Worked example: a toy corpus (verified in code)"
    Corpus: *sunflower* ×1, *sun* ×2, *flower* ×1, *flow* ×1, *flowers* ×1, *flowing* ×2, *flows* ×2, *flowed* ×1.

    Initial split: s ##u ##n ##f ##l ##o ##w ##e ##r (sunflower), s ##u ##n (sun), f ##l ##o ##w ##e ##r, … Base vocabulary: {##d, ##e, ##f, ##g, ##i, ##l, ##n, ##o, ##r, ##s, ##u, ##w, f, s}.

    **Merge 1.** *s* occurs 3 times (sunflower 1 + sun 2), *##u* 3 times, and the pair *s ##u* 3 times:

    | pair | freq(ab) | freq(a) × freq(b) | score |
    |---|---|---|---|
    | **s, ##u** | 3 | 3 × 3 | **3/9 = 0.333** |
    | ##e, ##r | 2 | 4 × 2 | 2/8 = 0.25 |
    | ##e, ##d | 1 | 4 × 1 | 1/4 = 0.25 |
    | ##u, ##n | 3 | 3 × 5 | 3/15 = 0.2 |
    | ##f, ##l | 1 | 1 × 9 | 1/9 = 0.111 |

    Merge **s + ##u → su**. Compare *f, ##l*: it occurs 8 times (in every *flow…* word), far more than *s, ##u*, but scores only 8/(8 × 9) = 0.111, because *f* and *##l* are each common on their own. Frequency alone (BPE) would have merged *##l, ##o* or *##o, ##w* first (9 each), which score only 9/(9 × 9) = 0.111.

    **Merge 2.** ##e ##r and ##e ##d tie at 0.25; the usual choice (and our code) takes **##e + ##r → ##er**.

    **Merge 3.** Now *##e* occurs only once outside *##er* (in *flowed*), so *##e, ##d* scores 1/(1 × 1) = **1.0**: merge **##e + ##d → ##ed**.

    Vocabulary after 3 merges: the 14 base symbols + {su, ##er, ##ed}.

<figure markdown="span" class="slide-fig">
  ![WordPiece pair scores](img/slides/l11-wordpiece-scores.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> WordPiece scores each pair by freq(pair) / (freq(first) × freq(second)) and merges the best. <span class="slide-src">LLM Lecture 11, slide 20 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

### The segmenter: longest match first

WordPiece stores **only the final vocabulary**, not the merge order. To tokenize a word it repeatedly takes the **longest prefix that is in the vocabulary**, then continues on the rest (with `##`):

- *fused* → longest prefix in the vocabulary is *f* → rest *##used*: longest is *##u* → rest *##sed*: *##s* → rest *##ed* is in the vocabulary → **f · ##u · ##s · ##ed**.
- *funny* → f · ##u · ##n · then *##ny*, *##y*… *##y* is not in the vocabulary → the **whole word** becomes **[UNK]**.

| unknown piece inside a word | BPE | WordPiece |
|---|---|---|
| *funny*, with no *y* in the vocabulary | f · u · n · n · [UNK] | **[UNK]** (whole word) |

On text8 with an 8k vocabulary, WordPiece gives slightly longer sequences than BPE (1.28 vs 1.25 tokens per word) and splits differently: *unbelievably* → un · ##be · ##li · ##ev · ##ably, *photosynthesis* → photos · ##yn · ##the · ##sis. BERT's English vocabulary has 30,522 WordPiece tokens.

!!! failure "Drawback"
    Both BPE and WordPiece are **greedy** (decisions are never revisited) and **deterministic** (one split per word). A single word can be split in many valid ways, and there is no probability telling us which split is best, or how likely the others are.

!!! success "What came next"
    The Unigram language model puts a **probability** on every possible segmentation.

## 3. Unigram language-model tokenization

!!! question "Why needed?"
    With the same vocabulary, *run* could be r·u·n, ru·n or r·un. BPE has no way to compare these. A probabilistic model can pick the most likely split and can also **sample** other splits during training, which makes the model robust to segmentation noise.

Unigram tokenization (Kudo, 2018) works in the opposite direction to BPE: **start with a large vocabulary and remove tokens** until it reaches the target size. It is used, through SentencePiece, by T5, ALBERT, XLNet, mBART and BigBird.

### The model

Each token \(x\) in the vocabulary \(V\) has a probability \(p(x)\), with \(\sum_{x\in V} p(x) = 1\). Tokens are assumed independent (a **unigram** language model), so a segmentation \(\mathbf{x} = (x_1, \dots, x_m)\) of a word has probability

\[
P(\mathbf{x}) = \prod_{i=1}^{m} p(x_i),
\]

and the tokenizer picks the most likely segmentation among all segmentations \(S(w)\) of the word \(w\):

\[
\mathbf{x}^{*} = \arg\max_{\mathbf{x}\in S(w)} P(\mathbf{x}) .
\]

A word of \(n\) characters has up to \(2^{n-1}\) segmentations, so they are not listed one by one. The **Viterbi algorithm** finds the best one in \(O(n^2)\) time: for each end position \(e\), keep the best score of any segmentation of the first \(e\) characters, \(\text{best}[e] = \max_{s<e} \text{best}[s] + \log p(w_{s:e})\).

### The learner

The training loss over the corpus is the negative log-likelihood of each word under its best segmentation, weighted by how often the word occurs:

\[
\mathcal{L} = \sum_{w} \operatorname{freq}(w)\cdot\big(-\log P(\mathbf{x}^{*}(w))\big).
\]

1. **Seed vocabulary:** all characters plus the most frequent substrings (or, in a toy example, *all* substrings).
2. **E/M steps:** segment every word with the current probabilities, re-estimate \(p(x)\) from how often each token is used (the full algorithm uses expected counts over all segmentations; here we use the simpler "count every occurrence of the substring" version).
3. **Score each token:** how much would \(\mathcal{L}\) increase if this token were removed?
4. **Prune** the 10–20% of tokens whose removal hurts least. **Single characters are never removed**, so every word can still be segmented.
5. Repeat until the vocabulary reaches the target size.

!!! example "Worked example: a toy corpus (verified in code)"
    Corpus: *run* ×3, *bug* ×5, *fun* ×13, *sun* ×10. Vocabulary = all strict substrings: {r, u, n, ru, un, b, g, bu, ug, f, fu, s, su}.

    Frequency of each token = how often it appears as a substring, weighted by word count; probability = frequency / 155.

    | token | r | u | n | ru | un | b | g | bu | ug | f | fu | s | su |
    |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
    | freq | 3 | 31 | 26 | 3 | 26 | 5 | 5 | 5 | 5 | 13 | 13 | 10 | 10 |
    | p | .0194 | .2000 | .1677 | .0194 | .1677 | .0323 | .0323 | .0323 | .0323 | .0839 | .0839 | .0645 | .0645 |

    Total = 3 + 31 + 26 + 3 + 26 + 4×5 + 2×13 + 2×10 = 155. For example \(p(u) = 31/155 = 0.2\).

    Segmentations of *run*:

    | split | probability |
    |---|---|
    | r · u · n | 0.0194 × 0.2 × 0.1677 = 0.00065 |
    | ru · n | 0.0194 × 0.1677 = **0.00325** |
    | r · un | 0.0194 × 0.1677 = **0.00325** |

    The two best splits tie. Either may be chosen (*ru · n* is the usual one); our Viterbi happens to pick *r · un*; the loss is the same.

    Loss with base-10 logs: \(3(-\log_{10} 0.00325) + 5(-\log_{10} 0.00104) + 13(-\log_{10} 0.01407) + 10(-\log_{10} 0.01082) = 66.11\).

    **Iteration 1.** Removing any one of {ru, un, bu, ug, fu, su} leaves the loss at 66.11 (each word has an equally good alternative split), so *un* is removed arbitrarily.

    **Iteration 2.** Re-estimate without *un*: the total becomes 155 − 26 = 129, so \(p(u) = 31/129 = 0.2403\), \(p(n) = 26/129 = 0.2016\), and the loss falls to 61.17. Now score each removal:

    | remove | ru | bu | ug | fu | su |
    |---|---|---|---|---|---|
    | loss after removal | 63.02 | **61.17** | **61.17** | 69.22 | 67.36 |

    *bu* or *ug* can go at no cost (*bug* can still be split the other way). *fu* is the most valuable token: without it, the 13 occurrences of *fun* become f·u·n.

!!! note "Common mistakes with this example"
    - The often-quoted loss of 66.102 uses **base-10** logarithms. Natural logs (used by the Hugging Face course and by SentencePiece) give 152.2. Only the ranking matters, so both are fine, but don't mix them.
    - The probability of the subword *hu* is sometimes given as 15/155. There is no *hu* in this corpus; the example meant a token with frequency 5, such as *ug* = 5/155.
    - Small differences in the last digit (66.102 vs 66.109, 61.155 vs 61.165) come from rounding probabilities to 4 decimals before multiplying.

<figure markdown="span" class="slide-fig">
  ![Unigram LM tokenizer loss on the toy corpus](img/slides/l11-unigram-loss.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> The Unigram learner: the loss of the corpus under the current vocabulary. <span class="slide-src">LLM Lecture 11, slide 36 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

### Subword regularisation: sampling segmentations

Because the model gives a probability to every segmentation, we can **sample** a different one each time a sentence is seen in training, with probability proportional to \(P(\mathbf{x})^{\alpha}\). Small \(\alpha\) gives more varied splits. This *subword regularisation* (Kudo, 2018) acts like data augmentation and improved translation quality, especially for small datasets.

!!! example "Sampling on text8 (SentencePiece Unigram, 8k vocabulary, α = 0.1, 1,000 samples)"
    | segmentation of *unbelievably* | how often |
    |---|---|
    | ▁un · be · li · ev · ably (the Viterbi best) | 21 |
    | ▁un · b · el · ie · v · ably | 17 |
    | ▁un · be · li · ev · ab · ly | 16 |
    | ▁un · be · l · ie · v · ably | 16 |
    | ▁un · be · li · e · v · ably | 13 |

    Even the most likely split is drawn only about 2% of the time at α = 0.1: the model sees *unbelievably* in hundreds of different spellings. At test time we use the single best split.

```mermaid
flowchart TD
    S["seed vocabulary<br/>(characters + frequent substrings)"] --> E["E-step: best (or expected) segmentation<br/>of every word, using p(x)"]
    E --> M["M-step: re-estimate p(x)<br/>from token counts"]
    M --> L["for each token: loss increase<br/>if it were removed"]
    L --> P["prune the 10–20% that hurt least<br/>(never single characters)"]
    P -- "vocabulary still too big" --> E
    P -- "target size reached" --> D["final vocabulary + p(x)"]
    style D fill:#3c5ac8
    D["<span style='color:#fff'>final vocabulary + p(x)</span>"]
```

!!! failure "Drawback"
    BPE, WordPiece and Unigram as described all assume the text has already been **split into words on spaces**. That fails for Chinese, Japanese and Thai, which don't use spaces, and it throws away the exact spacing, so the original text can't always be recovered from the tokens.

!!! success "What came next"
    SentencePiece removes the pre-tokenization step altogether.

## 4. SentencePiece

!!! question "Why needed?"
    One tokenizer that works on **raw text in any language**, with no language-specific word splitter, and that can always reproduce the original string exactly.

SentencePiece (Kudo & Richardson, 2018) is a **library**, not a new merge rule. It implements both BPE and Unigram, with two design choices:

1. **The space is just another symbol.** It is replaced by ▁ (U+2581) and kept inside tokens: *the cat sat* → ▁the · ▁cat · ▁sat. No pre-tokenizer is needed, so Japanese works the same way as English.
2. **Lossless.** Decoding is simply "concatenate the pieces and turn ▁ back into a space". Our test: `encode("the cat sat")` = [3, 1314, 3410], and `decode` gives back exactly *the cat sat*.

| Model | Tokenizer | Vocabulary |
|---|---|---|
| GPT-2, GPT-3, RoBERTa, BART | byte-level BPE | 50,257 (50,265 for RoBERTa/BART) |
| BERT (uncased English) | WordPiece | 30,522 |
| T5 | SentencePiece Unigram | 32,000 |
| ALBERT, XLNet | SentencePiece Unigram | 30,000 / 32,000 |
| LLaMA, LLaMA 2 | SentencePiece BPE (with byte fallback) | 32,000 |
| GPT-4 (`cl100k_base`) | byte-level BPE (tiktoken) | ~100,000 |

## Comparing the three on text8

!!! question "Why compare?"
    The vocabulary size is a trade-off. A bigger vocabulary means shorter sequences (cheaper attention, longer effective context) but a larger embedding table and rarer, less well-trained tokens.

<figure markdown="span">
  ![Tokens per word and whole words versus vocabulary size](img/tokens-vs-vocab.svg){ width="700" }
  <figcaption>Hugging Face BPE, WordPiece and Unigram trained on 5M words of text8 and measured on the last 500k words. Left: tokens per word (1.0 would be a word-level model, which however cannot represent 4.8% of the test words). Right: share of test words that stay one token. BPE and WordPiece track each other closely; the Hugging Face Unigram trainer produces longer sequences.</figcaption>
</figure>

| 8k vocabulary | tokens per word | words kept whole | *unhappiness* | *photosynthesis* |
|---|---|---|---|---|
| BPE (HF) | 1.253 | 82.7% | un · happ · iness | photo · synthesis |
| WordPiece (HF) | 1.284 | 81.5% | un · ##ha · ##pp · ##iness | photos · ##yn · ##the · ##sis |
| Unigram (HF) | 1.427 | 72.7% | un · happi · ness | photosynthe · s · is |
| BPE (SentencePiece) | 1.288 | 81.5% | ▁un · h · app · iness | ▁photos · yn · th · esis |
| Unigram (SentencePiece) | 1.316 | 78.9% | ▁un · ha · pp · ine · s · s | ▁photo · s · y · n · the · sis |

**What the numbers say, honestly:**

- **BPE gives the shortest sequences** at every vocabulary size: it is literally a compression algorithm. At 32k, BPE needs 1.086 tokens per word and keeps 93.6% of words whole.
- **Unigram gives longer sequences.** It maximises likelihood, not compression. The gap depends on the implementation: at 32k, the Hugging Face Unigram trainer gives 1.31 tokens per word, SentencePiece's gives 1.19. We did not tune either.
- **Neither is "morphological".** Some splits match morphemes (*un · happi · ness*), others are accidents (*▁un · ha · pp · ine · s · s*). Bostrom & Durrett (2020) found that Unigram splits align better with morphology on average, and that pre-training with Unigram slightly improved downstream results; one rare word is not enough to judge.
- **No algorithm produced an `[UNK]`** on the test set, because text8 has only 26 letters, all seen in training.

!!! failure "Drawback of subword tokenization in general"
    - **Arithmetic and spelling.** Numbers are split inconsistently (*2023* may be one token, *2024* two), and the model never sees the letters inside a token, so "how many r's in *strawberry*?" is hard.
    - **Unequal cost across languages.** A tokenizer trained mostly on English splits Hindi or Tamil text into many more tokens for the same meaning, so those users pay more and get a shorter effective context (Petrov et al., 2023).
    - **The tokenizer is frozen** before the model is trained; tokens that were frequent in the tokenizer corpus but rare in the model's training data end up with badly trained embeddings ("glitch tokens").

!!! success "What came next"
    Two directions. **Byte-level models** (ByT5, MEGABYTE, and the 2024 Byte Latent Transformer) drop the learned vocabulary and read raw bytes, paying with longer sequences. And comparing strings that differ by a few characters, such as a typo and the intended word, needs a measure of string similarity: [Minimum Edit Distance](edit-distance.md), the next post on this path.

## Code

=== "From scratch"

    ```python
    import math, collections

    # ---------- BPE learner and segmenter ----------
    def bpe_train(word_freq, num_merges):
        corpus = {w: list(w) for w in word_freq}
        merges = []
        for _ in range(num_merges):
            pairs = collections.Counter()
            for w, f in word_freq.items():
                for a, b in zip(corpus[w], corpus[w][1:]):
                    pairs[(a, b)] += f
            if not pairs:
                break
            best = max(pairs, key=pairs.get)
            merges.append(best)
            for w in corpus:                       # rewrite the corpus
                s, out, i = corpus[w], [], 0
                while i < len(s):
                    if i < len(s) - 1 and (s[i], s[i + 1]) == best:
                        out.append(s[i] + s[i + 1]); i += 2
                    else:
                        out.append(s[i]); i += 1
                corpus[w] = out
        return merges

    def bpe_encode(word, merges, alphabet):
        s = [c if c in alphabet else "[UNK]" for c in word]
        for a, b in merges:                        # apply merges in learned order
            out, i = [], 0
            while i < len(s):
                if i < len(s) - 1 and s[i] == a and s[i + 1] == b:
                    out.append(a + b); i += 2
                else:
                    out.append(s[i]); i += 1
            s = out
        return s

    wf = {"cat": 10, "bat": 5, "bag": 12, "tag": 4, "cats": 5}
    merges = bpe_train(wf, 3)
    print(merges)                                   # [('a','t'), ('a','g'), ('c','at')]
    print(bpe_encode("bags", merges, set("abcgst")))  # ['b', 'ag', 's']
    print(bpe_encode("mat", merges, set("abcgst")))   # ['[UNK]', 'at']

    # ---------- WordPiece segmenter: longest match first ----------
    def wordpiece_encode(word, vocab):
        out, start = [], 0
        while start < len(word):
            for end in range(len(word), start, -1):
                piece = word[start:end] if start == 0 else "##" + word[start:end]
                if piece in vocab:
                    out.append(piece); start = end; break
            else:
                return ["[UNK]"]                    # whole word is unknown
        return out

    vocab = {"##d", "##e", "##f", "##g", "##i", "##l", "##n", "##o", "##r", "##s",
             "##u", "##w", "f", "s", "su", "##er", "##ed"}
    print(wordpiece_encode("fused", vocab))         # ['f', '##u', '##s', '##ed']
    print(wordpiece_encode("funny", vocab))         # ['[UNK]']

    # ---------- Unigram: Viterbi segmentation ----------
    def viterbi(word, p):
        n = len(word)
        best = [(0.0, None)] + [(-math.inf, None)] * n
        for e in range(1, n + 1):
            for s in range(e):
                piece = word[s:e]
                if piece in p and best[s][0] > -math.inf:
                    score = best[s][0] + math.log(p[piece])
                    if score > best[e][0]:
                        best[e] = (score, s)
        pieces, e = [], n
        while e > 0:
            s = best[e][1]; pieces.append(word[s:e]); e = s
        return pieces[::-1], math.exp(best[n][0])

    freq = {"r": 3, "u": 31, "n": 26, "ru": 3, "un": 26, "b": 5, "g": 5,
            "bu": 5, "ug": 5, "f": 13, "fu": 13, "s": 10, "su": 10}
    p = {t: c / sum(freq.values()) for t, c in freq.items()}
    words = {"run": 3, "bug": 5, "fun": 13, "sun": 10}
    loss = sum(f * -math.log10(viterbi(w, p)[1]) for w, f in words.items())
    print(viterbi("fun", p), round(loss, 2))        # (['f','un'], 0.0141) 66.11
    ```

=== "Hugging Face tokenizers"

    ```python
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers

    def train(kind, files, vocab_size=8000):
        if kind == "bpe":
            tok, tr = Tokenizer(models.BPE(unk_token="[UNK]")), trainers.BpeTrainer
        elif kind == "wordpiece":
            tok, tr = Tokenizer(models.WordPiece(unk_token="[UNK]")), trainers.WordPieceTrainer
        else:
            tok, tr = Tokenizer(models.Unigram()), trainers.UnigramTrainer
        kw = {"unk_token": "[UNK]"} if kind == "unigram" else {}
        tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tok.train(files, tr(vocab_size=vocab_size, special_tokens=["[UNK]"], **kw))
        return tok

    for kind in ["bpe", "wordpiece", "unigram"]:
        tok = train(kind, ["train5m.txt"])          # first 5M words of text8
        print(kind, tok.encode("unbelievably photosynthesis").tokens)
    # bpe       ['un', 'believ', 'ably', 'photo', 'synthesis']
    # wordpiece ['un', '##be', '##li', '##ev', '##ably', 'photos', '##yn', '##the', '##sis']
    # unigram   ['un', 'believ', 'ably', 'photosynthe', 's', 'is']
    ```

=== "SentencePiece"

    ```python
    import sentencepiece as spm

    spm.SentencePieceTrainer.train(input="train5m.txt", model_prefix="uni8k",
                                   vocab_size=8000, model_type="unigram",   # or "bpe"
                                   character_coverage=1.0, max_sentence_length=20000)
    sp = spm.SentencePieceProcessor(model_file="uni8k.model")
    print(sp.encode("unbelievably", out_type=str))       # ['▁un', 'be', 'li', 'ev', 'ably']
    print(sp.nbest_encode_as_pieces("unbelievably", 3))  # the 3 most likely splits
    for _ in range(3):                                   # subword regularisation
        print(sp.encode("unbelievably", out_type=str,
                        enable_sampling=True, alpha=0.1, nbest_size=-1))
    ids = sp.encode("the cat sat")
    print(ids, "->", sp.decode(ids))                     # [3, 1314, 3410] -> the cat sat
    ```

=== "PyTorch"

    ```python
    import torch, torch.nn as nn, sentencepiece as spm

    sp = spm.SentencePieceProcessor(model_file="bpe8k.model")
    texts = ["the cat sat", "unbelievably photosynthesis happens"]
    ids = [torch.tensor(sp.encode(t)) for t in texts]
    PAD = sp.get_piece_size()                    # one extra id for padding
    batch = nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=PAD)
    mask = batch != PAD                          # True for real tokens
    emb = nn.Embedding(sp.get_piece_size() + 1, 64, padding_idx=PAD)
    x = emb(batch)                               # (batch, tokens, 64)
    print(mask.sum(1).tolist(), tuple(x.shape))  # [3, 12] (2, 12, 64)
    ```

=== "TensorFlow"

    ```python
    import tensorflow as tf, sentencepiece as spm

    sp = spm.SentencePieceProcessor(model_file="bpe8k.model")
    texts = ["the cat sat", "unbelievably photosynthesis happens"]
    ids = tf.ragged.constant([sp.encode(t) for t in texts])
    batch = ids.to_tensor(default_value=0)        # pad with id 0 (<unk>, never produced here)
    emb = tf.keras.layers.Embedding(sp.get_piece_size(), 64, mask_zero=True)
    x = emb(batch)
    print(emb.compute_mask(batch).numpy().sum(1), x.shape)   # [ 3 12] (2, 12, 64)
    ```

All five tabs were run (PyTorch 2.15, TensorFlow 2.22, CPU). The outputs in the comments are the real outputs.

## Exam-style questions

??? question "Q1. Why do LLMs use subword tokens instead of words or characters? Give one number for each failure."
    Words: a closed vocabulary. On text8, a word-level vocabulary from 5M training words (count ≥ 5, 36,280 types) leaves 4.77% of test tokens out-of-vocabulary, and 57,182 of the 125,354 training types occur only once. Characters: no OOV, but 5.86 symbols per word instead of 1, and attention cost grows quadratically with length. Subwords (BPE 8k): no OOV and only 1.25 tokens per word, with frequent words kept whole.

??? question "Q2. Run BPE for two merges on: low ×5, lower ×2, newest ×6, widest ×3 (no end-of-word marker)."
    Pairs: e s = 6 + 3 = 9, s t = 9, l o = 7, o w = 7, w e = 2 + 6 = 8, n e = 6, e w = 6, w i = 3, i d = 3, d e = 3, e r = 2. **Merge 1:** *e s* and *s t* tie at 9; taking the first found, *e + s → es*. Corpus: n·e·w·es·t, w·i·d·es·t. **Merge 2:** *es t* = 9 → *est*. (Then *l o* = 7, *o w* = 7, …) This is the Sennrich et al. example; with an end-of-word marker the merge would be *est</w>*.

??? question "Q3. How does BPE tokenize a new word? Tokenize 'bags' and 'mat' with merges (a t), (a g), (c at)."
    Split into characters, then apply the merges in the order they were learned. bags → b a g s → (a g) → **b · ag · s**. mat → *m* not in the base vocabulary → **[UNK] · at**. Only the unknown character is lost.

??? question "Q4. WordPiece: compute the score of (s, ##u) and (##u, ##n) for the corpus sunflower 1, sun 2, flower 1, flow 1, flowers 1, flowing 2, flows 2, flowed 1."
    freq(s) = 3, freq(##u) = 3, freq(##n) = 1 + 2 + 2 (fl·o·w·i·##n·g in flowing) = 5, freq(s ##u) = 3, freq(##u ##n) = 3. score(s, ##u) = 3/(3×3) = 0.333; score(##u, ##n) = 3/(3×5) = 0.2. So *s ##u* is merged first, even though both pairs occur 3 times: *##n* also occurs elsewhere.

??? question "Q5. Show that the WordPiece score ranks pairs by pointwise mutual information."
    With \(p(x) = \text{freq}(x)/N\): \(\text{freq}(ab)/(\text{freq}(a)\text{freq}(b)) = \frac{1}{N}\cdot\frac{p(ab)}{p(a)p(b)}\). For a fixed corpus \(N\) is the same for all pairs, so ordering by the score is ordering by \(p(ab)/(p(a)p(b))\), i.e. by PMI \(=\log\frac{p(ab)}{p(a)p(b)}\). Merging \(a, b\) raises the unigram log-likelihood by about \(\text{freq}(ab)\cdot\text{PMI}(a,b)\).

??? question "Q6. In WordPiece, why does 'funny' become a single [UNK] while BPE gives f · u · n · n · [UNK]?"
    WordPiece's segmenter takes the longest vocabulary prefix repeatedly; when no prefix of the remaining *##…* string is in the vocabulary, it gives up on the **whole word** (BERT's implementation). BPE applies merges to a character sequence and only the unknown characters become [UNK].

??? question "Q7. Unigram: with p(r) = 0.0194, p(u) = 0.2, p(n) = 0.1677, p(ru) = 0.0194, p(un) = 0.1677, list all segmentations of 'run' and their probabilities. Which is chosen?"
    r·u·n: 0.0194 × 0.2 × 0.1677 = 0.00065. ru·n: 0.0194 × 0.1677 = 0.00325. r·un: 0.0194 × 0.1677 = 0.00325. The two-token splits tie; either may be chosen. In general the Viterbi algorithm finds the best split in \(O(n^2)\) without listing all \(2^{n-1}\) segmentations.

??? question "Q8. Contrast how BPE and Unigram build their vocabularies, and what each optimises."
    BPE is **bottom-up**: start from characters, add one merged token at a time, chosen by pair frequency (compression). Unigram is **top-down**: start from a large seed vocabulary, repeatedly prune the 10–20% of tokens whose removal increases the corpus negative log-likelihood least (likelihood under a unigram model), keeping all single characters. BPE gives one deterministic split; Unigram gives a probability for every split and can sample them (subword regularisation). On text8 at 8k, BPE gave 1.25 tokens per word, SentencePiece Unigram 1.32.

??? question "Q9. What does SentencePiece add on top of BPE/Unigram? Why does it matter for Japanese?"
    It works on raw text with no pre-tokenizer, treating the space as an ordinary symbol ▁ inside tokens. That makes it language-independent (Japanese and Chinese have no spaces to pre-split on) and **lossless**: decoding is concatenation plus ▁ → space, so the exact original text is recovered.

??? question "Q10. GPT-2 uses byte-level BPE with 50,257 tokens. Explain the number and the advantage of bytes."
    256 byte values as the base vocabulary + 50,000 merges + 1 special end-of-text token = 50,257. Because every string is a sequence of bytes, any input (any script, emoji, typo) can be encoded with no [UNK], and the base vocabulary stays tiny instead of ~150k Unicode characters.

## Further learning

<a class="video-card" href="https://www.youtube.com/watch?v=NiFqrK9wv4k">
  <img src="https://img.youtube.com/vi/NiFqrK9wv4k/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LLMs | Tokenization Strategies | Lec 9</span>
    <span class="video-card__meta">LCS2 IIT Delhi · YouTube</span>
    <span class="video-card__text">The lecture behind the slides: BPE, WordPiece and Unigram with the same toy corpora. This post re-runs every example in code and adds byte-level BPE, SentencePiece and real-data comparisons.</span>
  </span>
</a>

## References

1. Course slides: *Large Language Models, Lecture 11: Tokenization Strategies* (K. Ghosh), adapted from LCS2, IIT Delhi, ELL881/AIL821, <https://lcs2-iitd.github.io/ELL881-AIL821-2401/lectures/>.
2. D. Jurafsky & J. H. Martin, *Speech and Language Processing* (3rd ed. draft), Ch. 2.5 "Word and Subword Tokenization" (BPE token learner and segmenter).
3. R. Sennrich, B. Haddow, A. Birch (2016). *Neural Machine Translation of Rare Words with Subword Units.* ACL.
4. P. Gage (1994). *A New Algorithm for Data Compression.* C Users Journal.
5. M. Schuster & K. Nakajima (2012). *Japanese and Korean Voice Search.* ICASSP.
6. Y. Wu et al. (2016). *Google's Neural Machine Translation System.* arXiv:1609.08144.
7. T. Kudo (2018). *Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates.* ACL.
8. T. Kudo & J. Richardson (2018). *SentencePiece: A Simple and Language Independent Subword Tokenizer and Detokenizer.* EMNLP (demo).
9. A. Radford et al. (2019). *Language Models are Unsupervised Multitask Learners* (GPT-2; byte-level BPE).
10. K. Bostrom & G. Durrett (2020). *Byte Pair Encoding is Suboptimal for Language Model Pretraining.* Findings of EMNLP.
11. A. Petrov et al. (2023). *Language Model Tokenizers Introduce Unfairness Between Languages.* NeurIPS.
12. Hugging Face LLM Course, Chapter 6: *BPE, WordPiece and Unigram tokenization*; `tokenizers` and `sentencepiece` documentation.
