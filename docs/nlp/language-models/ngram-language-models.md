---
title: "N-gram Language Models, Smoothing & Perplexity"
status: deep
---

A **language model** (LM) assigns a probability to a sequence of words, or equivalently predicts the **next word**. Every modern LLM, from GPT to Llama, is a language model, but the idea started with simple **counting**. This post builds the classic **n-gram** language model step by step:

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
    GT -- "ignores how many<br/>contexts a word appears in" --> KN["Kneser–Ney smoothing<br/>(best n-gram method)"]
    KN -- "no long-range context,<br/>no word similarity" --> NN["Neural language models →"]
```

## 1. A language model is a probability distribution

A language model is a **probability distribution over sequences of tokens** \(w_1, w_2, \dots, w_n\). The tokens can be characters, words or subwords. By the **chain rule** of probability, any joint probability splits into next-token predictions:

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

!!! failure "Drawback"
    The longer the history, the less likely it ever appeared in the corpus. Most long histories have **count 0**, so the estimate is 0 or undefined. One zero factor makes the **whole sentence** probability zero.

## 2. The Markov assumption: n-gram models

!!! question "Why needed?"
    Keep only a **short window** of history. Short histories occur often enough to count.

A **(k-th order) Markov assumption** says the next word depends only on the last \(k\) words. An **n-gram** model uses the previous \(n-1\) words:

| Model | Assumption | \(P(\text{begun} \mid \text{the monsoon season has})\) ≈ |
|---|---|---|
| **Unigram** (0th-order Markov) | words are independent | \(P(\text{begun})\) |
| **Bigram** (1st-order) | depends on the previous word | \(P(\text{begun} \mid \text{has})\) |
| **Trigram** (2nd-order) | depends on the previous 2 words | \(P(\text{begun} \mid \text{season has})\) |

\[
P(w_1, \dots, w_n) \approx \prod_{i=1}^{n} P(w_i \mid w_{i-n+1:i-1})
\]

A bigram model is a **Markov chain** whose states are words:

```mermaid
flowchart LR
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

The **maximum-likelihood estimate** (MLE) of a bigram probability is a ratio of counts:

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

### The table is almost all zeros

In our text8 model there are \(V^2 \approx 1.3\) billion possible bigrams, but only 1.39 million occur. **99.9% of the table is zero**, and 21% of the bigrams in the test text were never seen in training.

Not every zero means the same thing:

| Kind of zero | Example | Should it be 0? |
|---|---|---|
| **Structural** (truly impossible) | *eat want*, *food food* | yes |
| **Contingent / accidental** (valid, just unseen) | *enjoyed the festival* when training only had *enjoyed the movie / food / game* | **no** |
| Rare but valid | *to food* (*"I went to food stalls"*) | no |

!!! failure "Drawback"
    MLE gives probability **0** to every unseen n-gram, so one unseen bigram makes a whole valid test sentence impossible. Perplexity (§6) becomes **infinite**.

## 4. Unknown words: the `<unk>` token

Zeros for unseen **pairs** are one problem. **Out-of-vocabulary (OOV)** words, such as *LOL* or a new name, are worse: they have no row or column at all.

```mermaid
flowchart LR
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

**Smoothing** moves a little probability mass from seen n-grams to unseen ones, so nothing valid is impossible.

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

Let \(N_c\) be the number of n-gram types seen exactly \(c\) times, and \(N\) the total count. Good–Turing re-estimates counts as

\[
c^{*} = (c + 1)\,\frac{N_{c+1}}{N_c},
\qquad
P_{\text{GT}}(\text{unseen}) = \frac{N_1}{N}
\]

!!! example "Fishing example"
    You catch 10 carp, 3 perch, 2 whitefish, and 1 each of trout, salmon and eel: \(N = 18\), \(N_1 = 3\), \(N_2 = 1\).

    - Probability the **next fish is a new species:** \(N_1/N = 3/18 = 0.17\).
    - Trout was seen once, so its count is re-estimated as \(c^* = 2 \times N_2/N_1 = 2 \times 1/3 = 0.67\), giving \(P = 0.67/18 = 0.037\) instead of \(1/18 = 0.056\). The mass taken from trout, salmon and eel goes to unseen species.

Church & Gale (1991) found that, on held-out data, n-grams seen \(c\) times (for \(c \ge 2\)) really occur about **\(c - 0.75\)** times. This motivates the simpler **absolute discounting**: subtract a fixed \(d \approx 0.75\) from every count.

### 5.4 Kneser–Ney: the best n-gram smoothing

!!! question "Why needed?"
    When we back off to the unigram, raw frequency is the wrong guide. *york* is frequent, but almost always after *new*. It is a bad guess after an unseen context like *"I bought new reading ___"*. *glasses* is rarer but follows many different words.

!!! example "Continuation counts on text8"
    | Word | Frequency | Number of **different** words before it |
    |---|---|---|
    | york | 1,338 | **27** (mostly *new*) |
    | glasses | 50 | **34** |

    Kneser–Ney ranks *glasses* above *york* as a continuation of a new context, even though *york* is 27× more frequent.

**Interpolated Kneser–Ney** (bigram) combines absolute discounting with a **continuation probability**:

\[
P_{\text{KN}}(w_i \mid w_{i-1}) = \frac{\max\big(\operatorname{count}(w_{i-1} w_i) - d,\ 0\big)}{\operatorname{count}(w_{i-1})} + \lambda(w_{i-1})\, P_{\text{cont}}(w_i)
\]

\[
P_{\text{cont}}(w) = \frac{\lvert\{v : \operatorname{count}(v\, w) > 0\}\rvert}{\lvert\{(u, x) : \operatorname{count}(u\, x) > 0\}\rvert},
\qquad
\lambda(w_{i-1}) = \frac{d}{\operatorname{count}(w_{i-1})}\,\lvert\{w : \operatorname{count}(w_{i-1}\, w) > 0\}\rvert
\]

\(\lambda\) hands out exactly the mass removed by discounting, so each row still sums to 1. On text8, KN bigram perplexity is **396**, the best of all our models. Even the interpolated trigram scored 439.

## 6. Evaluating a language model: perplexity

- **Extrinsic evaluation:** plug the LM into a task (speech recognition, translation) and measure that task. Accurate but slow.
- **Intrinsic evaluation:** measure how well the LM predicts **unseen test text**. A better model assigns **higher probability** to real text.

**Perplexity** is the inverse probability of the test set, normalized by its length \(N\):

\[
\operatorname{PP}(W) = P(w_1 w_2 \dots w_N)^{-1/N} = \sqrt[N]{\prod_{i=1}^{N} \frac{1}{P(w_i \mid w_{i-n+1:i-1})}}
\]

**Lower is better.** Perplexity is the **effective number of equally likely choices** at each step, a weighted **branching factor**: Shannon's guessing game turned into a number.

!!! example "Intuition: digits"
    If every token is one of 10 digits, each with probability 1/10, then \(\operatorname{PP} = \big((1/10)^N\big)^{-1/N} = 10\). The model is "choosing among 10 options" at every step.

**Perplexity is exponentiated cross-entropy.** With \(H(W) = -\frac{1}{N}\log_2 P(w_1 \dots w_N)\) bits per token:

\[
\operatorname{PP}(W) = 2^{H(W)}
\]

So the uniform 27-character model from Shannon's game has \(H = 4.75\) bits and \(\operatorname{PP} = 27\). Every bit of entropy you remove **halves** the perplexity.

<figure markdown="span">
  ![Test perplexity of our models](img/ngram-perplexity.svg){ width="600" }
  <figcaption>Test perplexity of the models on this page (text8, V = 36,281). Add-one is worse than having no context at all. Interpolation and Kneser–Ney make context pay off.</figcaption>
</figure>

!!! warning "Comparing perplexities fairly"
    Perplexities are comparable only with the **same vocabulary**, **tokenization** and **test set**. A model with a tiny vocabulary or many `<unk>`s gets a deceptively low perplexity. Never tune on the test set: use a separate held-out (dev) set.

## 7. Limitations, and what came next

!!! failure "Where n-gram models break"
    1. **No long-range context.** *"The **project**, which he had been working on for months, was finally **approved**."* A 3- or 4-gram model sees only *"months, was finally"* and can't link *approved* to *project*.
    2. **No notion of similarity.** Seeing *enjoyed the movie* says nothing about *enjoyed the film*: *movie* and *film* are unrelated table entries.
    3. **Sparsity and size.** Tables grow with \(V^{n}\). Even 5M words leave 99.9% of bigrams unseen.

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

??? question "Q5. Good–Turing: from 10 carp, 3 perch, 2 whitefish and 1 each of trout, salmon and eel, estimate P(next fish is a new species) and the revised P(trout)."
    \(N = 18\), \(N_1 = 3\), \(N_2 = 1\). \(P(\text{new}) = N_1/N = 0.17\). \(c^*_{\text{trout}} = 2 \times N_2/N_1 = 0.67\), so \(P(\text{trout}) = 0.67/18 = 0.037\).

??? question "Q6. Why does Kneser–Ney use the continuation probability instead of the unigram probability?"
    The lower-order distribution is used only when the higher-order n-gram is **unseen**, i.e. in a **new context**. What matters then is how likely a word is to appear after a *new* word, which is proportional to how many **distinct** words it has followed. *york* (1,338 occurrences but only 27 different predecessors) is a poor guess. *glasses* (50 occurrences, 34 predecessors) is a better one.

??? question "Q7. A model assigns probability 1/4 to each of the 8 tokens of a test text. What are its perplexity and cross-entropy?"
    \(\operatorname{PP} = \big((1/4)^8\big)^{-1/8} = 4\). \(H = \log_2 4 = 2\) bits per token.

??? question "Q8. Why can't a 4-gram model predict 'approved' in 'The project which he had been working on for months was finally approved'?"
    It conditions only on the last three words (*months was finally*), which don't mention *project*. The dependency spans about 10 words, far beyond the window, and a 10-gram would almost never be seen in training. RNNs, LSTMs and Transformers address such **long-range dependencies**.

## Further learning

<a class="video-card" href="https://www.youtube.com/watch?v=GIX79DnzwOk">
  <img src="https://img.youtube.com/vi/GIX79DnzwOk/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LLMs | Introduction to Language Models | Lec 3.1</span>
    <span class="video-card__meta">LCS2, IIT Delhi (Prof. Tanmoy Chakraborty) · YouTube</span>
    <span class="video-card__text">Shannon's guessing game, applications, the chain rule and Markov assumption, bigram tables and their zeros, &lt;unk&gt;, add-k smoothing, backoff and interpolation. This post follows the same order and continues with Good–Turing, Kneser–Ney and perplexity.</span>
  </span>
</a>

## References

1. Jurafsky & Martin. *Speech and Language Processing* (3rd ed.), Ch. 3 "N-gram Language Models". <https://web.stanford.edu/~jurafsky/slp3/>
2. Shannon, C. E. (1951). *Prediction and Entropy of Printed English.* Bell System Technical Journal 30(1).
3. Chen & Goodman (1998). *An Empirical Study of Smoothing Techniques for Language Modeling.* Harvard TR-10-98.
4. Kneser & Ney (1995). *Improved backing-off for M-gram language modeling.* ICASSP.
5. Church & Gale (1991). *A comparison of the enhanced Good-Turing and deleted estimation methods for estimating probabilities of English bigrams.* Computer Speech & Language 5.
6. Gale & Sampson (1995). *Good-Turing frequency estimation without tears.* Journal of Quantitative Linguistics 2(3).
7. LCS2 (IIT Delhi). *Large Language Models* course slides. <https://lcs2-iitd.github.io/ELL881-AIL821-2401/>
8. NLTK `nltk.lm` documentation. <https://www.nltk.org/api/nltk.lm.html>
