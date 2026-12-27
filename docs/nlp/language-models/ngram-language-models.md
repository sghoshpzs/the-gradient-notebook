---
title: "N-gram Language Models, Smoothing & Perplexity"
status: deep
description: "N-gram language models from scratch: the Markov assumption, maximum likelihood counts, smoothing, unknown words and perplexity, with worked numbers."
---

<span class="def">A **language model** (LM) assigns a probability to a sequence of words, or equivalently predicts the **next word**.</span> Every modern LLM, from GPT to Llama, is a language model, but the idea started with simple **counting**. This post builds the classic **n-gram** language model step by step:

- why counting full histories fails
- how the **Markov assumption** fixes that
- why the resulting table is full of zeros
- how **smoothing** repairs it, from add-one to Kneser–Ney
- how **perplexity** measures the result

Every number comes from models trained for this post on real text.

!!! abstract "Syllabus"
    **Speech & NLP, Unit 1:** Language modelling: N-grams. **LLMs, Unit 1:** History and evolution of language models.

    **Prerequisites:** conditional probability, the chain rule of probability, logarithms.

!!! info "The experiments on this page"
    Trained on 5 million words of English Wikipedia (*text8*) and tested on a separate 500,000 words. Words seen fewer than 5 times are mapped to `<unk>`, giving a vocabulary of \(V = 36{,}281\).

## Where it all started: Shannon's guessing game

In the early 1950s, Claude Shannon (of information theory) played a game: show someone a piece of English text and ask them to **guess the next letter**. With 26 letters plus space, a blind guess has a 1-in-27 chance. But people who know English needed only a few guesses on average, because **context makes the next symbol predictable**.

That predictability is exactly what a language model measures. Shannon used it to estimate the **entropy** of English:

\[
H = -\sum_x p(x)\log_2 p(x), \qquad
H_{\text{uniform}} = \log_2 27 = 4.75 \text{ bits per character}
\]

Real English, with context, needs far fewer bits per character. We'll meet this link again at the end, because **perplexity is just entropy in disguise**.

## Why do we need a language model?

!!! question "Where next-word prediction is used"
    | Application | The LM prefers… | …over |
    |---|---|---|
    | Search autocomplete | *I like pizza with lots of* **cheese** | *… lots of* **tree** |
    | Speech recognition | *I bought fresh mangoes from the* **market** | *… from the* **mark kit** |
    | Machine translation | **heavy** rainfall · festival of **lights** | **big** rainfall · festival of **lamps** |
    | Spelling / grammar correction | *their car* | *there car* |
    | Text generation (GPT, chatbots) | a fluent continuation | a random one |

Notice *festival of lights* vs *lamps*: both are grammatical, but only one is what people say. An LM captures **grammar and world knowledge** at the same time.

## How statistical language models evolved

```mermaid
flowchart TD
    CR["Chain rule<br/>exact, but needs the full history"] -- "long histories never repeat:<br/>counts are 0" --> MK["Markov assumption<br/>n-gram models"]
    MK -- "unseen n-grams get<br/>probability 0" --> A1["Add-one / add-k smoothing"]
    A1 -- "steals too much<br/>from frequent n-grams" --> BI["Backoff & interpolation"]
    BI -- "ad-hoc weights" --> GT["Good–Turing discounting"]
    GT -- "noisy for large counts;<br/>discount ≈ constant anyway" --> AD["Absolute discounting<br/>+ unigram"]
    AD -- "unigram favours words that<br/>follow only one word (Angeles)" --> KN["Kneser–Ney smoothing<br/>(best n-gram method)"]
    KN -- "no long-range context,<br/>no word similarity" --> NN["Neural language models →"]
```

## 1. A language model is a probability distribution

<span class="def">A language model is a **probability distribution over sequences of tokens** \(w_1, w_2, \dots, w_n\).</span> The tokens can be characters, words or subwords. By the **chain rule** of probability, any joint probability splits into next-token predictions:

\[
P(w_1, \dots, w_n) = P(w_1)\,P(w_2 \mid w_1)\,P(w_3 \mid w_1, w_2)\cdots P(w_n \mid w_1, \dots, w_{n-1})
= \prod_{i=1}^{n} P(w_i \mid w_{1:i-1})
\]

!!! example "*The monsoon season has begun*"
    \[
    P(\text{the})\;P(\text{monsoon}\mid\text{the})\;P(\text{season}\mid\text{the monsoon})\;P(\text{has}\mid\text{the monsoon season})\;P(\text{begun}\mid\text{the monsoon season has})
    \]

    Estimate each factor by counting in a large corpus:

    \[
    P(\text{begun} \mid \text{the monsoon season has}) = \frac{\operatorname{count}(\text{the monsoon season has begun})}{\operatorname{count}(\text{the monsoon season has})}
    \]

<figure markdown="span" class="slide-fig">
  ![Guess the next word: cheese, corn or tree](img/slides/c31-next-word.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> A language model ranks possible next words: P(cheese | I like pizza with loads of) > P(corn | …) ≫ P(tree | …). <span class="slide-src">LCS2 Lecture 3.1, slide 4 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

!!! failure "Drawback"
    The longer the history, the less likely it ever appeared in the corpus. Most long histories have **count 0**, so the estimate is 0 or undefined. One zero factor makes the **whole sentence** probability zero.

## 2. The Markov assumption: n-gram models

!!! question "Why needed?"
    Keep only a **short window** of history. Short histories occur often enough to count.

<span class="def">A **(k-th order) Markov assumption** says the next word depends only on the last \(k\) words.</span> An **n-gram** model uses the previous \(n-1\) words:

| Model | Assumption | \(P(\text{begun} \mid \text{the monsoon season has})\) ≈ |
|---|---|---|
| **Unigram** (0th-order Markov) | words are independent | \(P(\text{begun})\) |
| **Bigram** (1st-order) | depends on the previous word | \(P(\text{begun} \mid \text{has})\) |
| **Trigram** (2nd-order) | depends on the previous 2 words | \(P(\text{begun} \mid \text{season has})\) |

\[
P(w_1, \dots, w_n) \approx \prod_{i=1}^{n} P(w_i \mid w_{i-n+1:i-1})
\]

<span class="def">A bigram model is a **Markov chain** whose states are words</span>:

```mermaid
flowchart TD
    S(("&lt;s&gt;")) -- "0.25" --> I(("i"))
    I -- "0.33" --> W(("want"))
    W -- "0.66" --> T(("to"))
    T -- "0.28" --> E(("eat"))
    W -- "0.0065" --> C(("chinese"))
    C -- "0.52" --> F(("food"))
    F -- "0.68" --> END(("&lt;/s&gt;"))
```

### The trade-off: more context, more zeros

What our models produce when asked to **generate** text (sampling one word at a time):

| Model | Generated text (text8 models) |
|---|---|
| Unigram | *zero external six forces parts of the contest nine to cardamom than cat b complex and civil ph* |
| Bigram | *the import ⟨unk⟩ disc brake systems were made the testimony of atoms ⟨unk⟩ several notations a tale of* |
| Trigram | *the city does have a more recent worms may be ⟨unk⟩ ⟨unk⟩ the amazing spider man movie games* |

More context gives more English-like text, but it also means far more n-grams the model **has never seen**:

<figure markdown="span">
  ![Unseen n-grams by order](img/ngram-unseen.svg){ width="560" }
  <figcaption>Share of n-grams in our 500k-word test set that never occur in the 5M-word training set. Already 21% of bigrams and 61% of trigrams are new. (Unigrams are 0% only because rare words were mapped to &lt;unk&gt;.)</figcaption>
</figure>

In practice, **trigram or 4-gram** models (with smoothing, below) were the sweet spot for decades.

## 3. Estimating probabilities by counting (MLE)

<span class="def">The **maximum-likelihood estimate** (MLE) of a bigram probability is a ratio of counts</span>:

\[
P_{\text{MLE}}(w_i \mid w_{i-1}) = \frac{\operatorname{count}(w_{i-1}\, w_i)}{\operatorname{count}(w_{i-1})}
\]

We add special tokens `<s>` (start) and `</s>` (end) to every sentence, so that the first word has a context and sentence endings get a probability too.

!!! example "Bigram tables (Jurafsky & Martin's Berkeley Restaurant corpus, 9,332 sentences)"
    **Counts** (row = first word, column = second word):

    | | i | want | to | eat | chinese | food |
    |---|---|---|---|---|---|---|
    | **i** | 5 | **827** | 0 | 9 | 0 | 0 |
    | **want** | 2 | 0 | **608** | 1 | 6 | 6 |
    | **to** | 2 | 0 | 4 | **686** | 2 | 0 |
    | **chinese** | 1 | 0 | 0 | 0 | 0 | **82** |

    **Unigram counts** (how often each row word appears in total):

    | i | want | to | eat | chinese | food |
    |---|---|---|---|---|---|
    | 2533 | 927 | 2417 | 746 | 158 | 1093 |

    **Probabilities** (bigram count ÷ unigram count of the *first* word, \(P(w_n \mid w_{n-1}) = C(w_{n-1}w_n)/C(w_{n-1})\)):

    | Bigram | Calculation | \(P\) | What it captures |
    |---|---|---|---|
    | want → to | 608 / 927 | **0.66** | grammar (*want* is followed by *to*) |
    | chinese → food | 82 / 158 | **0.52** | world knowledge (people talk about Chinese *food*) |
    | i → want | 827 / 2533 | 0.33 | *I want …* is a common request |
    | to → eat | 686 / 2417 | 0.28 | the corpus topic: restaurants |
    | i → i | 5 / 2533 | 0.002 | speech disfluency (*"I… I want"*) |
    | to → food | 0 / 2417 | **0** | never seen |

    The table shows only 6 of the 1,446 columns, so a row's visible counts don't add up to its unigram count. *want* is followed by many other words too (*a*, *some*, *the*, …).

!!! example "Probability of a sentence"
    \[
    P(\langle s\rangle \text{ i want english food } \langle/s\rangle)
    = P(\text{i}\mid\langle s\rangle)\,P(\text{want}\mid\text{i})\,P(\text{english}\mid\text{want})\,P(\text{food}\mid\text{english})\,P(\langle/s\rangle\mid\text{food})
    \]

    \[
    = 0.25 \times 0.33 \times 0.0011 \times 0.5 \times 0.68 = 0.000031
    \]

    Products of many small numbers **underflow** on a computer, so in practice we add **log-probabilities**: \(\log p_1 + \log p_2 + \dots\)

??? question "Think about it: is a row sum equal to the matching column sum?"
    Row *i* counts every bigram where *i* is the **first** word, and column *i* every bigram where *i* is the **second** word. In running text, every occurrence of *i* has exactly one word before it and one after it, as long as `<s>` and `</s>` are tokens. So **yes**: both sums equal count(*i*). Without the boundary tokens, the first and last words of each sentence would break the equality.

<figure markdown="span" class="slide-fig">
  ![Raw bigram counts and bigram probabilities for eight words of the Berkeley Restaurant corpus](img/slides/c31-bigram-counts.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Bigram counts turned into MLE probabilities on the Berkeley Restaurant Project corpus (example from Jurafsky & Martin, SLP3). <span class="slide-src">LCS2 Lecture 3.1, slide 30 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

### The table is almost all zeros

In our text8 model there are \(V^2 \approx 1.3\) billion possible bigrams, but only 1.39 million occur. **99.9% of the table is zero**, and 21% of the bigrams in the test text were never seen in training.

Not every zero means the same thing:

| Kind of zero | Example | Should it be 0? |
|---|---|---|
| **Structural** (truly impossible) | *eat want*, *food food* | yes |
| **Contingent / accidental** (valid, just unseen) | *enjoyed the festival* when training only had *enjoyed the movie / food / game* | **no** |
| Rare but valid | *to food* (*"I went to food stalls"*) | no |

<figure markdown="span" class="slide-fig">
  ![Zero-probability n-grams: enjoyed the concert, festival, walk](img/slides/c31-zero-prob.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Bigrams never seen in training get probability zero, so the whole test sentence does too. <span class="slide-src">LCS2 Lecture 3.1, slide 36 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

!!! failure "Drawback"
    MLE gives probability **0** to every unseen n-gram, so one unseen bigram makes a whole valid test sentence impossible. Perplexity (§6) becomes **infinite**.

## 4. Unknown words: the `<unk>` token

Zeros for unseen **pairs** are one problem. **Out-of-vocabulary (OOV)** words, such as *LOL* or a new name, are worse: they have no row or column at all.

```mermaid
flowchart TD
    A["Training corpus"] --> B["Count word frequencies"]
    B --> C{"count ≥ threshold?<br/>(e.g. 5)"}
    C -- "yes" --> L["Lexicon:<br/>keep the word"]
    C -- "no" --> U["Replace with &lt;unk&gt;"]
    L --> M["Train the n-gram model<br/>with &lt;unk&gt; as a normal word"]
    U --> M
    M --> T["At test time: any unseen word → &lt;unk&gt;"]
```

In our setup this keeps 36,281 of 125,354 word types. 4.8% of test tokens become `<unk>`. The cost: all rare words share one probability, so their individual information is lost.

## 5. Smoothing: giving probability to the unseen

<span class="def">**Smoothing** moves a little probability mass from seen n-grams to unseen ones, so nothing valid is impossible.</span>

### 5.1 Add-one (Laplace) and add-k smoothing

Add 1 to every bigram count. Each row gains \(V\) extra counts, so add \(V\) to the denominator to keep each row summing to 1:

\[
P_{\text{add-1}}(w_i \mid w_{i-1}) = \frac{\operatorname{count}(w_{i-1} w_i) + 1}{\operatorname{count}(w_{i-1}) + V},
\qquad
P_{\text{add-}k} = \frac{\operatorname{count}(w_{i-1} w_i) + k}{\operatorname{count}(w_{i-1}) + kV}
\]

To see the damage, convert back to **effective counts**:

\[
c^{*}(w_{i-1} w_i) = \big(\operatorname{count}(w_{i-1} w_i) + 1\big)\,\frac{\operatorname{count}(w_{i-1})}{\operatorname{count}(w_{i-1}) + V}
\]

!!! example "Add-one 'steals from the rich'"
    Berkeley Restaurant corpus: *i want* 827 → 527, *want to* 608 → 238, *to eat* 686 → 430. The zeros become small positive numbers, but frequent bigrams lose a huge share of their mass.

<figure markdown="span">
  ![Add-one smoothing reduces frequent counts](img/add-one-steals.svg){ width="560" }
  <figcaption>Effective counts after add-one smoothing in our text8 model. With V = 36,281 there are so many unseen "poor" bigrams that even <i>united states</i> keeps only 10% of its count.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Add-one smoothed bigram counts, Berkeley Restaurant corpus](img/slides/c31-add-one.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Add-one smoothed bigram counts: every zero becomes 1, and frequent counts are pushed down (example from SLP3). <span class="slide-src">LCS2 Lecture 3.1, slide 41 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

A smaller \(k\) steals less. On text8, the bigram perplexity is **1,940 with add-1** but **655 with add-0.01** (tune \(k\) on held-out data).

??? note "A better prior: add-k with the unigram distribution"
    Write \(k = m/V\). Add-k then adds \(m \cdot \frac{1}{V}\): a **uniform** prior that treats every word as equally likely to appear next. Replacing \(\frac{1}{V}\) with the word's **unigram probability** gives a smarter prior, where frequent words get more of the borrowed mass:

    \[
    P(w_i \mid w_{i-1}) = \frac{\operatorname{count}(w_{i-1} w_i) + m\,P(w_i)}{\operatorname{count}(w_{i-1}) + m}
    \]

!!! failure "Drawback"
    The same amount is added to every unseen n-gram, whether it is *enjoyed the festival* (plausible) or *food food* (impossible). The lower-order knowledge that *festival* is a common word goes unused.

### 5.2 Backoff and interpolation

!!! question "Why needed?"
    If we have no evidence for a trigram, the **bigram** or **unigram** still says something useful. Use the lower orders.

- **Backoff:** use the trigram if it was seen. Otherwise *back off* to the bigram, then to the unigram. To remain a proper distribution, the higher-order estimates are discounted (Katz backoff).
- **Linear interpolation:** always mix all orders:

\[
\hat{P}(w_n \mid w_{n-2} w_{n-1}) = \lambda_3\, P(w_n \mid w_{n-2} w_{n-1}) + \lambda_2\, P(w_n \mid w_{n-1}) + \lambda_1\, P(w_n),
\qquad \textstyle\sum_i \lambda_i = 1
\]

The \(\lambda\)s are tuned on a **held-out** set (e.g. with EM). They can also depend on the context, \(\lambda_i(w_{n-2} w_{n-1})\): trust the trigram more when its context was seen often.

On text8: bigram + unigram interpolation with \(\lambda = 0.7\) gives perplexity **449**, and adding a trigram term gives **439**.

### 5.3 Good–Turing: use the things seen once to estimate the unseen

!!! question "Why needed?"
    Choose the discount from the data, not by hand. Words or n-grams seen **once** are our best guide to how much probability **new** ones deserve.

Good–Turing needs one new quantity, the **frequency of frequencies**. Let \(N_c\) be the number of n-gram types seen exactly \(c\) times, and \(N\) the total number of tokens (or n-gram tokens) counted.

!!! example "Frequency of frequencies on a toy corpus"
    Corpus: *Rohan I am I am Rohan I like to play* (10 tokens).

    | Word | I | am | Rohan | like | to | play |
    |---|---|---|---|---|---|---|
    | count \(c\) | 3 | 2 | 2 | 1 | 1 | 1 |

    So \(N_1 = 3\) (*like, to, play*), \(N_2 = 2\) (*am, Rohan*), \(N_3 = 1\) (*I*), and \(N = 3\cdot1 + 2\cdot2 + 1\cdot3 = 10\).

Good–Turing re-estimates every count from the next frequency class up, and gives the unseen the mass of the things seen once:

\[
c^{*} = (c + 1)\,\frac{N_{c+1}}{N_c},
\qquad
P_{\text{GT}}(\text{any unseen item}) = \frac{N_1}{N},
\qquad
P_{\text{GT}}(\text{an item seen } c \text{ times}) = \frac{c^{*}}{N}
\]

!!! example "Bird-watching in Jim Corbett National Park"
    You have logged 18 birds: 10 flamingos, 3 kingfishers, 2 Indian rollers, and 1 each of woodpecker, peacock and hornbill. So \(N = 18\), \(N_1 = 3\), \(N_2 = 1\), \(N_3 = 1\).

    | Question | MLE | Good–Turing |
    |---|---|---|
    | P(next bird is a **new species**, e.g. a purple heron) | 0 / 18 = **0** | \(N_1/N\) = 3 / 18 = **0.167** |
    | P(next bird is a woodpecker), seen once | 1 / 18 = 0.056 | \(c^* = 2 \times N_2/N_1 = 2 \times 1/3 = 0.667\) → 0.667 / 18 = **0.037** (= 1/27) |

    The woodpecker's probability **drops** from 1/18 to 1/27. That lost mass, summed over the three once-seen species, is exactly what pays for the new species.

??? note "Why does the total still sum to 1?"
    The items seen \(c\) times together get \(N_c \cdot c^* / N = (c+1) N_{c+1} / N\). Summing over \(c \ge 0\) (with \(N_0 c^*_0 = N_1\) for the unseen):

    \[
    \sum_{c \ge 0} \frac{(c+1) N_{c+1}}{N} = \frac{\sum_{c' \ge 1} c' N_{c'}}{N} = \frac{N}{N} = 1 .
    \]

    Each class hands its mass down to the class below it, and class 1 hands its mass to the unseen.

**Does it work on real text?** We split text8 into a 5M-word training half and an equally large, unseen 5M-word half. For each count \(c\), we compare the Good–Turing estimate \(c^*\) with the **actual average count** of those same bigrams in the new half:

!!! example "Good–Turing on text8 bigrams (V = 36,281, 1.39M distinct bigrams seen)"
    | \(c\) (training) | \(N_c\) | GT \(c^* = (c+1)N_{c+1}/N_c\) | Real average count in the new 5M words | Real discount \(c -\) real |
    |---|---|---|---|---|
    | 0 | 1,314,921,849 | 0.00074 | 0.00081 | — |
    | 1 | 975,199 | 2 × 176,654 / 975,199 = **0.362** | **0.332** | 0.67 |
    | 2 | 176,654 | 3 × 71,998 / 176,654 = **1.223** | **1.127** | 0.87 |
    | 3 | 71,998 | 2.173 | 2.022 | 0.98 |
    | 4 | 39,108 | 3.128 | 2.945 | 1.06 |
    | 5 | 24,466 | 4.192 | 3.893 | 1.11 |

    Good–Turing also predicts that \(N_1 / N = 975{,}199 / 5{,}000{,}000 =\) **19.5%** of the next bigrams will be new. The real share of unseen bigrams in the new half was **21.3%**: close, from a formula that never looked at the new text.

<figure markdown="span">
  ![Good–Turing discount vs the real discount on text8](img/good-turing.svg){ width="600" }
  <figcaption>How much smaller a bigram's count is in new text than in training. Good–Turing (blue) tracks the real discount (orange) but underestimates it a little. Both are roughly a constant 0.7–1.2 for every c ≥ 2, not a fraction of c. That near-constant gap is the idea behind absolute discounting. (Church &amp; Gale's 0.75 came from 22M words of AP news; our smaller, sparser corpus needs a slightly larger discount.)</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Good-Turing c* table from Church and Gale](img/slides/c32-good-turing.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Good–Turing adjusted counts on 22M words of AP Newswire (Church & Gale, 1991): c* ≈ c − 0.75. <span class="slide-src">LCS2 Lecture 3.2, slide 22 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

!!! failure "Drawback"
    For large \(c\), \(N_{c+1}\) is often **0** (no n-gram was seen exactly 4,312 times), so \(c^*\) collapses. In practice the \(N_c\) curve must first be smoothed (Gale & Sampson's "Simple Good–Turing") and GT is applied only to small \(c\). Since the discount is roughly constant anyway, a simpler method suggests itself.

### 5.4 Absolute discounting: subtract a constant

!!! question "Why needed?"
    The table above says new text sees each seen bigram about \(d\) times less often than training did, whatever its count. So subtract one fixed \(d\) from every non-zero count and give the freed mass to a lower-order model.

**Interpolated absolute discounting** (bigram):

\[
P_{\text{AD}}(w_i \mid w_{i-1}) = \frac{\max\big(\operatorname{count}(w_{i-1} w_i) - d,\ 0\big)}{\operatorname{count}(w_{i-1})} + \lambda(w_{i-1})\, P(w_i)
\]

where \(P(w_i) = \operatorname{count}(w_i)/N\) is the ordinary **unigram** probability, \(d \approx 0.75\), and \(\lambda(w_{i-1})\) is the mass removed by discounting (defined in §5.5). On text8 this gives perplexity **417**, better than linear interpolation (449).

!!! failure "Drawback: the unigram is the wrong fallback"
    *"My breakfast is incomplete without a cup of ___"*. Suppose *of coffee* had never been seen, so the model falls back to \(P(w)\). On text8, *angeles* (234 times) is **more frequent** than *coffee* (204 times), so the unigram prefers it. But *angeles* **only ever follows *los***: all 234 times. It is useless as a guess after any other word.

### 5.5 Kneser–Ney: the best n-gram smoothing

!!! question "Why needed?"
    When we back off to the unigram, we are by definition in a **new context**. The right question is not "how frequent is \(w\)?" but "**how many different words has \(w\) followed?**" A word that completes many different bigrams is a good guess for a new one.

<span class="def">This is the **continuation probability**: the share of all distinct bigram types that \(w\) completes.</span>

\[
P_{\text{cont}}(w) = \frac{\lvert\{v : \operatorname{count}(v\, w) > 0\}\rvert}{\lvert\{(u, x) : \operatorname{count}(u\, x) > 0\}\rvert}
= \frac{\text{number of distinct words before } w}{\text{number of distinct bigram types}}
\]

!!! example "Continuation counts on text8 (1,389,112 distinct bigram types)"
    | Word | Frequency | Distinct words before it | \(P(w)\) unigram | \(P_{\text{cont}}(w)\) |
    |---|---|---|---|---|
    | angeles | 234 | **1** (*los*) | 4.7 × 10⁻⁵ | 1 / 1,389,112 = **7.2 × 10⁻⁷** |
    | coffee | 204 | **105** (*of, the, and, …*) | 4.1 × 10⁻⁵ | 105 / 1,389,112 = **7.6 × 10⁻⁵** |
    | york | 1,338 | **27** (1,259 of them *new*) | 2.7 × 10⁻⁴ | 1.9 × 10⁻⁵ |
    | glasses | 50 | **34** | 1.0 × 10⁻⁵ | 2.4 × 10⁻⁵ |

    The unigram ranks *angeles* above *coffee*. The continuation probability ranks *coffee* **105× higher**. In the same way, *glasses* beats *york* even though *york* is 27× more frequent.

<span class="def">**Interpolated Kneser–Ney** (bigram) is absolute discounting with \(P_{\text{cont}}\) in place of the unigram</span>:

\[
P_{\text{KN}}(w_i \mid w_{i-1}) = \frac{\max\big(\operatorname{count}(w_{i-1} w_i) - d,\ 0\big)}{\operatorname{count}(w_{i-1})} + \lambda(w_{i-1})\, P_{\text{cont}}(w_i)
\]

\[
\lambda(w_{i-1}) = \frac{d}{\operatorname{count}(w_{i-1})}\,\lvert\{w : \operatorname{count}(w_{i-1}\, w) > 0\}\rvert
\]

??? note "Where λ comes from: each row must still sum to 1"
    Think of the bigram table row for \(w_{i-1}\). Discounting removes \(d\) from **every non-zero cell** of that row. If the row has \(T(w_{i-1}) = \lvert\{w : \operatorname{count}(w_{i-1} w) > 0\}\rvert\) non-zero cells, the total removed is \(d \cdot T(w_{i-1})\) counts out of \(\operatorname{count}(w_{i-1})\). As a probability that is

    \[
    \lambda(w_{i-1}) = \frac{d \cdot T(w_{i-1})}{\operatorname{count}(w_{i-1})}.
    \]

    Since \(P_{\text{cont}}\) sums to 1 over the vocabulary, the row total is \(\big(1 - \lambda\big) + \lambda \cdot 1 = 1\). (Strictly, a cell with count below \(d\) loses only its count, not \(d\). With \(d < 1\) and integer counts this never happens.)

    *Example (text8):* after *cup*, \(\operatorname{count}(\text{cup}) = 279\) is shared among \(T = 121\) distinct next words, so \(\lambda(\text{cup}) = 0.75 \times 121 / 279 = 0.33\). A third of the probability after *cup* is reserved for the continuation distribution, because *cup* is followed by so many different words.

On text8, KN bigram perplexity is **396**, the best of all our models. Even the interpolated trigram scored 439. The discount matters, but not much:

| \(d\) | 0.5 | 0.75 | 0.9 | 1.0 |
|---|---|---|---|---|
| KN bigram perplexity (text8) | 416.5 | 395.7 | **394.9** | 416.0 |

**Modified Kneser–Ney** (Chen & Goodman, 1998) uses three discounts, \(d_1, d_2, d_{3+}\), for counts 1, 2 and ≥ 3, matching the rising curve in the Good–Turing figure. It was the standard in speech and translation systems (SRILM, KenLM) until neural LMs took over.

<figure markdown="span" class="slide-fig">
  ![Interpolated Kneser-Ney formula and lambda](img/slides/c32-kneser-ney.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Interpolated Kneser–Ney: absolute discounting plus a continuation probability, with λ chosen so the probabilities sum to 1. <span class="slide-src">LCS2 Lecture 3.2, slide 31 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

## 6. Evaluating a language model: perplexity

!!! question "Why needed?"
    You built a trigram model with Kneser–Ney and a friend built a 5-gram model with add-k. Whose is better? We need a score.

There are two ways to evaluate a language model:

| | **Extrinsic** (task-based) | **Intrinsic** |
|---|---|---|
| How | Plug LM \(L_1\), then \(L_2\), into a real task (machine translation scored by BLEU, speech recognition scored by word error rate) and compare the task scores | Measure how much probability each LM gives to **held-out test text** it never saw |
| Strength | measures what we actually care about | fast, cheap, task-independent |
| Problems | ① a weak task model can hide the difference between \(L_1\) and \(L_2\) · ② **which** task? (results on translation may not carry over to spelling correction, so one ends up testing 10–12 tasks) · ③ slow: training and testing a neural MT system can take days per LM | a better perplexity does not always mean a better task score |

The intrinsic score is **perplexity**. The intuition is Shannon's game again. After *"I always order pizza with cheese and ___"* only a handful of words are plausible (mushrooms, corn, olives…). After *"I wrote a ___"* there are thousands. A good model should feel like it is choosing among **few** options, because it gives the right word **high** probability.

<span class="def">**Perplexity** is the inverse probability of the test set, normalized by its length \(N\)</span>:

\[
\operatorname{PP}(W) = P(w_1 w_2 \dots w_N)^{-1/N} = \sqrt[N]{\prod_{i=1}^{N} \frac{1}{P(w_i \mid w_{i-n+1:i-1})}}
\]

For a bigram model the product is \(P(w_1 \mid \langle s\rangle)\,P(w_2 \mid w_1) \cdots P(w_N \mid w_{N-1})\). The \(N\)-th root makes it a **geometric mean** of the inverse probabilities, so longer test sets don't automatically get lower scores.

**Lower is better.** <span class="def">Perplexity is the **effective number of equally likely choices** at each step, a weighted **branching factor**: Shannon's guessing game turned into a number.</span>

!!! example "Intuition: digits"
    If every token is one of 10 digits, each with probability 1/10, then \(\operatorname{PP} = \big((1/10)^N\big)^{-1/N} = 10\). The model is "choosing among 10 options" at every step.

### Why this formula? Perplexity is entropy in disguise

!!! question "Why needed?"
    The \(-1/N\) power looks arbitrary. It isn't: perplexity is \(2^{\text{cross-entropy}}\), so it inherits a clear meaning from information theory.

The argument takes five steps:

| Step | Quantity | Formula |
|---|---|---|
| 1 | **Entropy** of one random variable \(X\) | \(H(X) = -\sum_x p(x)\log_2 p(x)\): expected bits to encode one outcome |
| 2 | Entropy of **sequences** of length \(n\) in language \(L\) | \(H(w_{1:n}) = -\sum_{w_{1:n} \in L} p(w_{1:n})\log_2 p(w_{1:n})\) |
| 3 | **Entropy rate** (per-word entropy), for all lengths | \(H(L) = \lim_{n\to\infty} \frac{1}{n} H(w_{1:n})\) |
| 4 | **Shannon–McMillan–Breiman**: if the language is a *stationary, ergodic* process, one very long sample is enough | \(H(L) = \lim_{n\to\infty} -\frac{1}{n}\log_2 p(w_1 \dots w_n)\) |
| 5 | **Cross-entropy** of our model \(m\) against the true language \(p\) (which nobody knows) | \(H(p, m) = \lim_{n\to\infty} -\frac{1}{n}\log_2 m(w_1 \dots w_n)\) |

Step 4 is what makes evaluation possible: instead of summing over **every possible sentence** of the language, we average the log-probability over **one long test text**. Step 5 replaces the unknown true \(p\) with our model \(m\). Dropping the limit for a finite test set of \(N\) words:

\[
H(W) = -\frac{1}{N}\log_2 m(w_1 \dots w_N)
\qquad\Longrightarrow\qquad
2^{H(W)} = m(w_1 \dots w_N)^{-1/N} = \operatorname{PP}(W)
\]

So **perplexity = 2^(cross-entropy)**. Entropy counts the bits needed per word; \(2^{\text{bits}}\) counts the **choices** those bits can tell apart (3 bits → 8 words). Saying "the model is choosing among 396 words" is easier to read than "8.63 bits per word", which is why perplexity is reported.

??? note "Proof: the true entropy is a lower bound on cross-entropy, \(H(p) \le H(p, m)\)"
    Write \(p_i\) for the true probabilities and \(m_i\) for the model's. Multiply and divide by \(m_i\) inside the log:

    \[
    H(p) = -\sum_i p_i \log p_i = -\sum_i p_i \log m_i \;-\; \sum_i p_i \log \frac{p_i}{m_i} = H(p, m) - D_{\text{KL}}(p \,\Vert\, m)
    \]

    The KL divergence is never negative (Gibbs' inequality, from \(\log x \le x - 1\)), so \(H(p) \le H(p, m)\), with equality only when \(m = p\).

    **Meaning:** no model can beat the true entropy of the language. Lowering perplexity means shrinking \(D_{\text{KL}}(p \,\Vert\, m)\): moving the model closer to the language. This is also why neural LMs are trained by **minimizing cross-entropy**: it is the same objective.

!!! example "Our text8 models in bits"
    | Model | Perplexity | Cross-entropy \(\log_2 \operatorname{PP}\) |
    |---|---|---|
    | Uniform over V = 36,281 words | 36,281 | 15.15 bits |
    | Interpolated bigram | 449 | 8.81 bits |
    | Absolute discounting | 417 | 8.70 bits |
    | Kneser–Ney bigram | 396 | **8.63 bits** |

    Each bit removed halves the perplexity. The step from no model at all (15.15 bits) to Kneser–Ney saves 6.5 bits per word. The uniform 27-character model from Shannon's game has \(\log_2 27 = 4.75\) bits and \(\operatorname{PP} = 27\).

<figure markdown="span">
  ![Test perplexity of our models](img/ngram-perplexity.svg){ width="600" }
  <figcaption>Test perplexity of the models on this page (text8, V = 36,281). Add-one is worse than having no context at all. Interpolation and Kneser–Ney make context pay off.</figcaption>
</figure>

!!! warning "Comparing perplexities fairly"
    Perplexities are comparable only with the **same vocabulary**, **tokenization** and **test set**. A model with a tiny vocabulary or many `<unk>`s gets a deceptively low perplexity. Never tune on the test set: use a separate held-out (dev) set.

## 7. Limitations, and what came next

<figure markdown="span" class="slide-fig">
  ![Timeline of language modelling from n-grams to Transformers](img/slides/c32-timeline.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> From n-grams (1948) to Transformers (2017). <span class="slide-src">LCS2 Lecture 3.2, slide 55 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

!!! failure "Where n-gram models break"
    1. **No long-range context.** *"The **project**, which he had been working on for months, was finally **approved**."* A 3- or 4-gram model sees only *"months, was finally"* and can't link *approved* to *project*.
    2. **No notion of similarity.** Seeing *enjoyed the movie* says nothing about *enjoyed the film*: *movie* and *film* are unrelated table entries.
    3. **Sparsity and size.** Tables grow with \(V^{n}\). Even 5M words leave 99.9% of bigrams unseen.
    4. **Fixed window.** \(n\) must be chosen in advance. Too small loses context; too large makes almost every n-gram unseen.
    5. **Unknown words.** `<unk>` lumps every rare or new word together, and new words (*LOL*, new names, new terms) keep arriving.
    6. **Cost.** Counting and storing trigrams over a trillion-word corpus needs huge tables, even with pruning and compression.

!!! success "What came next"
    - **Word vectors** give similar words similar representations: [sparse vectors](../embeddings/sparse-vectors.md), then [Word2Vec](../embeddings/word2vec.md).
    - **Neural language models**: first a fixed-window neural network (Bengio et al., 2003), then [RNNs](../sequence/rnn.md) and LSTMs that read the whole history, and finally Transformers. They are still trained to do exactly this: **predict the next token**, measured by **perplexity**.

## Code

=== "From scratch"

    ```python
    import math, random
    from collections import Counter

    class BigramLM:
        def __init__(self, sentences, k=0.01, min_count=1):
            words = Counter(w for s in sentences for w in s)
            self.vocab = {w for w, c in words.items() if c >= min_count} | {"<unk>", "</s>"}
            self.k, self.V = k, len(self.vocab)
            self.uni, self.bi = Counter(), Counter()
            for s in sentences:
                toks = ["<s>"] + [self.norm(w) for w in s] + ["</s>"]
                self.uni.update(toks[:-1]); self.bi.update(zip(toks, toks[1:]))

        def norm(self, w):
            return w if w in self.vocab else "<unk>"

        def prob(self, prev, w):                         # add-k smoothing
            return (self.bi[(prev, w)] + self.k) / (self.uni[prev] + self.k * self.V)

        def perplexity(self, sentences):
            logp, n = 0.0, 0
            for s in sentences:
                toks = ["<s>"] + [self.norm(w) for w in s] + ["</s>"]
                for a, b in zip(toks, toks[1:]):
                    logp += math.log(self.prob(a, b)); n += 1
            return math.exp(-logp / n)

        def generate(self, max_len=15):
            out, prev = [], "<s>"
            words = sorted(self.vocab)
            for _ in range(max_len):
                prev = random.choices(words, weights=[self.prob(prev, w) for w in words])[0]
                if prev == "</s>": break
                out.append(prev)
            return " ".join(out)

    def good_turing(counts):
        """Good-Turing adjusted counts c* = (c+1) N_{c+1} / N_c and P(unseen) = N_1 / N."""
        Nc = Counter(counts.values()); N = sum(counts.values())
        adj = {w: (c + 1) * Nc[c + 1] / Nc[c] for w, c in counts.items()}
        return adj, Nc[1] / N

    birds = Counter({"flamingo": 10, "kingfisher": 3, "roller": 2,
                     "woodpecker": 1, "peacock": 1, "hornbill": 1})
    adj, p_new = good_turing(birds)
    print(round(p_new, 3), round(adj["woodpecker"] / 18, 3))     # 0.167 0.037

    train = [s.split() for s in ["i want to eat chinese food", "i want to eat",
                                 "i want chinese food", "i like chinese food"]]
    lm = BigramLM(train, k=0.1)
    print(lm.prob("chinese", "food"), lm.prob("to", "food"))    # seen vs unseen bigram
    print(lm.perplexity([["i", "want", "chinese", "food"]]))
    print(lm.generate())
    ```

=== "NLTK"

    ```python
    from nltk.lm import MLE, Laplace, KneserNeyInterpolated
    from nltk.lm.preprocessing import padded_everygram_pipeline, pad_both_ends
    from nltk.util import bigrams

    train = [s.split() for s in ["i want to eat chinese food", "i want to eat",
                                 "i want chinese food", "i like chinese food"]]
    test = list(bigrams(pad_both_ends("i like to eat".split(), n=2)))

    for Model in [MLE, Laplace, KneserNeyInterpolated]:
        data, vocab = padded_everygram_pipeline(2, train)
        lm = Model(2); lm.fit(data, vocab)
        print(Model.__name__, lm.perplexity(test))   # MLE → inf, Laplace 5.5, Kneser-Ney 4.1

    print(lm.generate(6, text_seed=["<s>"], random_seed=1))
    ```

=== "PyTorch"

    ```python
    import torch

    words = "i want to eat chinese food </s> i want chinese food </s> i like chinese food </s>".split()
    vocab = sorted(set(words)); ix = {w: i for i, w in enumerate(vocab)}; V = len(vocab)

    N = torch.zeros(V, V)                                   # bigram count matrix
    for a, b in zip(words, words[1:]):
        N[ix[a], ix[b]] += 1

    k = 0.1
    P = (N + k) / (N + k).sum(dim=1, keepdim=True)          # add-k smoothing, rows sum to 1

    test = "i like chinese food </s>".split()
    idx = torch.tensor([ix[w] for w in test])
    nll = -torch.log(P[idx[:-1], idx[1:]]).mean()           # average negative log-likelihood
    print("perplexity", torch.exp(nll).item())              # PP = exp(cross-entropy)

    g = torch.Generator().manual_seed(0); w = ix["i"]; out = ["i"]
    for _ in range(6):
        w = torch.multinomial(P[w], 1, generator=g).item(); out.append(vocab[w])
    print(" ".join(out))
    ```

=== "TensorFlow"

    ```python
    import tensorflow as tf

    words = "i want to eat chinese food </s> i want chinese food </s> i like chinese food </s>".split()
    vocab = sorted(set(words)); ix = {w: i for i, w in enumerate(vocab)}; V = len(vocab)

    pairs = tf.constant([[ix[a], ix[b]] for a, b in zip(words, words[1:])])
    N = tf.tensor_scatter_nd_add(tf.zeros((V, V)), pairs, tf.ones(len(pairs)))   # bigram counts

    k = 0.1
    P = (N + k) / tf.reduce_sum(N + k, axis=1, keepdims=True)                     # add-k smoothing

    test = [ix[w] for w in "i like chinese food </s>".split()]
    probs = tf.gather_nd(P, list(zip(test[:-1], test[1:])))
    print("perplexity", tf.exp(-tf.reduce_mean(tf.math.log(probs))).numpy())
    ```

## Exam-style questions

??? question "Q1. Write P(the monsoon season has begun) with the chain rule, then under the bigram assumption."
    Chain rule: \(P(\text{the})P(\text{monsoon}\mid\text{the})P(\text{season}\mid\text{the monsoon})P(\text{has}\mid\text{the monsoon season})P(\text{begun}\mid\text{the monsoon season has})\).

    Bigram (with boundary tokens): \(P(\text{the}\mid\langle s\rangle)P(\text{monsoon}\mid\text{the})P(\text{season}\mid\text{monsoon})P(\text{has}\mid\text{season})P(\text{begun}\mid\text{has})P(\langle/s\rangle\mid\text{begun})\).

??? question "Q2. Using the probabilities in §3, compute P(<s> i want english food </s>)."
    \(0.25 \times 0.33 \times 0.0011 \times 0.5 \times 0.68 = 3.1 \times 10^{-5}\). In log space: \(\ln = -1.386 - 1.109 - 6.812 - 0.693 - 0.386 = -10.39\).

??? question "Q3. count(want) = 927, count(want to) = 608, V = 1446. Compute the add-one probability and the effective count c*."
    \(P = \frac{608 + 1}{927 + 1446} = \frac{609}{2373} = 0.257\) (MLE was 0.66).
    \(c^* = 609 \times \frac{927}{2373} = 238\). Add-one cut the count from 608 to 238.

??? question "Q4. Explain the trade-off between n-gram order and data sparsity, using numbers."
    A higher \(n\) captures more grammar and context, but the number of possible n-grams grows as \(V^n\). On text8, 21% of test bigrams, 61% of trigrams and 94% of 5-grams were never seen in 5M training words. Without smoothing, these all get probability 0.

??? question "Q5. Good–Turing: you have seen 10 flamingos, 3 kingfishers, 2 Indian rollers and 1 each of woodpecker, peacock and hornbill. Estimate P(next bird is a new species) and the revised P(woodpecker) and P(Indian roller)."
    \(N = 18\), \(N_1 = 3\), \(N_2 = 1\), \(N_3 = 1\). \(P(\text{new}) = N_1/N = 3/18 = 0.167\).

    Woodpecker (\(c = 1\)): \(c^* = 2 \times N_2/N_1 = 2/3 = 0.667\), so \(P = 0.667/18 = 0.037\) (MLE 0.056).

    Indian roller (\(c = 2\)): \(c^* = 3 \times N_3/N_2 = 3 \times 1/1 = 3\), so \(P = 3/18 = 0.167\), **higher** than the MLE 2/18. With so few observations the \(N_c\) are noisy, which is exactly why Simple Good–Turing smooths the \(N_c\) curve first.

??? question "Q6. Why does Kneser–Ney use the continuation probability instead of the unigram probability?"
    The lower-order distribution is used only when the higher-order n-gram is **unseen**, i.e. in a **new context**. What matters then is how likely a word is to appear after a *new* word, which is proportional to how many **distinct** words it has followed. *york* (1,338 occurrences but only 27 different predecessors) is a poor guess. *glasses* (50 occurrences, 34 predecessors) is a better one.

??? question "Q7. A model assigns probability 1/4 to each of the 8 tokens of a test text. What are its perplexity and cross-entropy?"
    \(\operatorname{PP} = \big((1/4)^8\big)^{-1/8} = 4\). \(H = \log_2 4 = 2\) bits per token.

??? question "Q8. Why can't a 4-gram model predict 'approved' in 'The project which he had been working on for months was finally approved'?"
    It conditions only on the last three words (*months was finally*), which don't mention *project*. The dependency spans about 10 words, far beyond the window, and a 10-gram would almost never be seen in training. RNNs, LSTMs and Transformers address such **long-range dependencies**.

??? question "Q9. In a bigram model with d = 0.75, count(cup) = 279 and cup is followed by 121 distinct words. count(cup of) = 9. Compute λ(cup) and the first (discounted) term of P_KN(of | cup)."
    \(\lambda(\text{cup}) = \frac{0.75 \times 121}{279} = 0.325\).
    First term: \(\frac{\max(9 - 0.75, 0)}{279} = \frac{8.25}{279} = 0.0296\).
    Then \(P_{\text{KN}}(\text{of}\mid\text{cup}) = 0.0296 + 0.325 \times P_{\text{cont}}(\text{of})\). *of* follows a huge number of distinct words, so its continuation probability is large and adds noticeably.

??? question "Q10. Show that perplexity equals 2 to the power of the per-word cross-entropy, and prove that no model can have lower cross-entropy than the true entropy of the language."
    With \(H(W) = -\frac{1}{N}\log_2 m(w_{1:N})\): \(2^{H(W)} = 2^{\log_2 m(w_{1:N})^{-1/N}} = m(w_{1:N})^{-1/N} = \operatorname{PP}(W)\).

    Lower bound: \(H(p) = H(p, m) - D_{\text{KL}}(p\Vert m)\) and \(D_{\text{KL}} \ge 0\), so \(H(p) \le H(p,m)\), with equality iff \(m = p\). Example: a model with PP = 396 uses \(\log_2 396 = 8.63\) bits per word; the true entropy of English text is lower, and the gap is the KL divergence.

## Further learning

<a class="video-card" href="https://www.youtube.com/watch?v=GIX79DnzwOk">
  <img src="https://img.youtube.com/vi/GIX79DnzwOk/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LLMs | Statistical Language Modeling | Lec 3.1</span>
    <span class="video-card__meta">LCS2, IIT Delhi (Prof. Tanmoy Chakraborty) · YouTube</span>
    <span class="video-card__text">Shannon's guessing game, applications, the chain rule and Markov assumption, bigram tables and their zeros, &lt;unk&gt;, add-k smoothing, backoff and interpolation. Sections 1–5.2 of this post follow the same order.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=0BCs3L4a9pY">
  <img src="https://img.youtube.com/vi/0BCs3L4a9pY/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LLMs | Advanced Smoothing and Evaluation | Lec 3.2</span>
    <span class="video-card__meta">LCS2, IIT Delhi (Prof. Tanmoy Chakraborty) · YouTube</span>
    <span class="video-card__text">Good–Turing with frequency of frequencies, absolute discounting, Kneser–Ney's continuation probability, extrinsic vs intrinsic evaluation, and the derivation linking perplexity to entropy and cross-entropy. Sections 5.3–7 follow it, with every number re-computed on text8.</span>
  </span>
</a>

## References

1. Jurafsky & Martin. *Speech and Language Processing* (3rd ed.), Ch. 3 "N-gram Language Models". <https://web.stanford.edu/~jurafsky/slp3/>
2. Shannon, C. E. (1951). *Prediction and Entropy of Printed English.* Bell System Technical Journal 30(1).
3. Chen & Goodman (1998). *An Empirical Study of Smoothing Techniques for Language Modeling.* Harvard TR-10-98.
4. Kneser & Ney (1995). *Improved backing-off for M-gram language modeling.* ICASSP.
5. Church & Gale (1991). *A comparison of the enhanced Good-Turing and deleted estimation methods for estimating probabilities of English bigrams.* Computer Speech & Language 5.
6. Gale & Sampson (1995). *Good-Turing frequency estimation without tears.* Journal of Quantitative Linguistics 2(3).
7. LCS2 (IIT Delhi). *Large Language Models* course, lectures 3.1–3.2 and slides. <https://lcs2-iitd.github.io/ELL881-AIL821-2401/>
8. NLTK `nltk.lm` documentation. <https://www.nltk.org/api/nltk.lm.html>
9. Cover & Thomas. *Elements of Information Theory* (2nd ed.). Ch. 2 (entropy, KL divergence, Gibbs' inequality) and the asymptotic equipartition property / Shannon–McMillan–Breiman theorem for ergodic sources.
