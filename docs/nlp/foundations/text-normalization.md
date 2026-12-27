---
title: "Text Normalization: Tokenization, Stemming & Lemmatization"
status: deep
description: "Text normalization in NLP: tokenization, case folding, stemming and lemmatization, how each step works, where it fails and what replaced it."
---

Before any model can learn from text, we must decide **what the units are** (tokens and sentences) and **which strings count as the same word**. That decision is called *text normalization*. This post follows how it evolved: from splitting on spaces, to hand-written rules, to dictionaries and morphology, and finally to learned subwords. At each step we look at why it was needed and where it broke.

!!! abstract "Syllabus"
    **Speech & NLP, Unit 1 — Lexical Processing:** Text Normalization: Tokenization, Stemming, Lemmatization.

    **Prerequisites:** regular expressions, basic probability, finite automata.

## The problem: why normalize at all?

A computer receives a stream of characters. It doesn't know where words start, where sentences end, or that *Run*, *running* and *ran* are related.

```mermaid
flowchart LR
    A["Raw text<br/><i>Dr. Rao doesn't run. He RAN 5km!</i>"] --> Q1{"Where are the<br/>words?"}
    A --> Q2{"Where are the<br/>sentences?"}
    A --> Q3{"Which strings are<br/>the same word?"}
    Q1 --> T["Tokenization"]
    Q2 --> S["Sentence segmentation"]
    Q3 --> N["Normalization<br/>stemming · lemmatization"]
```

Every task downstream (search, n-gram language models, TF-IDF, parsing, TTS) counts or looks up these units. If the units are inconsistent, the counts are wrong. The next section shows **how badly wrong**, which is why normalization matters.

## The vocabulary problem in numbers

!!! question "Why do I need these laws?"
    They measure the problem that normalization solves. <span class="def">**Zipf's law** says most word types are *rare*, so a model sees them too few times to learn them.</span> <span class="def">**Heaps' law** says the vocabulary *never stops growing*, so new, unseen words keep arriving.</span> Together they tell you how large and how sparse your vocabulary will be, and how much a normalization step helps.

### Zipf's law: few words are common, most are rare

Rank word types by frequency. The frequency of rank \(r\) falls as a power law:

\[
f(r) = \frac{C}{r^{s}}, \qquad s \approx 1 \qquad\Longleftrightarrow\qquad \log f(r) = \log C - s \log r
\]

<figure markdown="span">
  ![Zipf's law on English word frequencies](img/zipf.svg){ width="680" }
  <figcaption>Rank–frequency plot of the 100k most frequent English words (wordfreq data). A straight line on log–log axes is Zipf's law: the top 100 words cover about half of all tokens, while tens of thousands of words are rare.</figcaption>
</figure>

**What it implies:**

- **Head:** a handful of function words (*the, of, and*) dominate the counts. These are the classic stop words.
- **Tail:** about half of all types appear only once (*hapax legomena*). Statistics for them are unreliable. This is **data sparsity**.

### Heaps' law: the vocabulary keeps growing

\[
\lvert V \rvert = k\,N^{\beta}, \qquad 0 < \beta < 1
\]

Here \(N\) is the number of tokens and \(\lvert V \rvert\) the number of types. Typically \(\beta \approx 0.67\)–\(0.75\) for large web corpora and \(\approx 0.5\) for edited collections. **Normalization lowers \(k\) and \(\beta\)**, as the figure shows.

<figure markdown="span">
  ![Heaps' law with and without stemming](img/heaps.svg){ width="680" }
  <figcaption>Vocabulary growth simulated by sampling tokens from English word frequencies. Stemming merges word forms (<i>run, runs, running</i>), so the vocabulary is about a third smaller and grows more slowly.</figcaption>
</figure>

??? note "Derivation: Heaps' law follows from Zipf's law (\(\beta = 1/s\))"
    Treat text as \(N\) independent draws from \(p_r = r^{-s}/H\), with \(s>1\) and \(H=\sum_r r^{-s}\). Type \(r\) has been seen with probability \(1-(1-p_r)^N \approx 1-e^{-Np_r}\), so

    \[
    \mathbb{E}\lvert V(N)\rvert = \sum_r \left(1-e^{-Np_r}\right).
    \]

    Each term is \(\approx 1\) if \(Np_r \gg 1\) and \(\approx 0\) if \(Np_r \ll 1\). The cut-off rank satisfies \(Np_{r^*}=1\):

    \[
    r^{*} = \left(\tfrac{N}{H}\right)^{1/s} \;\Rightarrow\; \lvert V(N)\rvert \approx r^{*} \propto N^{1/s}.
    \]

    A Zipf exponent \(s \approx 1.3\)–\(1.5\) gives \(\beta \approx 0.67\)–\(0.75\), which matches the measured range.

??? example "Worked example: estimating \(k\) and \(\beta\)"
    A corpus has \(\lvert V\rvert = 2{,}000\) at \(N=10^4\) and \(\lvert V\rvert = 40{,}000\) at \(N=10^6\). Taking logs, \(\log\lvert V\rvert = \log k + \beta\log N\), so

    \[
    \beta = \frac{\log_{10} 20}{\log_{10} 100} = 0.65, \qquad k = \frac{2000}{10^{4\times0.65}} \approx 5.0, \qquad
    \lvert V(10^8)\rvert = 5\times10^{5.2} \approx 8\times10^{5}.
    \]

    With more points, fit \(\log k\) and \(\beta\) by least squares on \((\log N_i, \log\lvert V_i\rvert)\).

!!! success "So what?"
    We need units that **(1)** split text consistently and **(2)** merge variants of the same word, so that counts pile up on fewer, better-estimated types. The rest of the post shows how both were achieved, one fix at a time.

## How normalization evolved

```mermaid
flowchart TD
    W["Whitespace split"] -- "punctuation stuck to words,<br/>no-space languages" --> R["Rule-based regex tokenizers<br/>(Penn Treebank, 1990s)"]
    R -- "Chinese / Thai have no spaces" --> M["Dictionary segmentation<br/>MaxMatch"]
    M -- "greedy errors, unknown words" --> L["Statistical segmentation<br/>character tagging (BIES + CRF)"]
    L -- "variants still separate types" --> ST["Stemming<br/>Lovins 1968 · Porter 1980"]
    ST -- "non-words, over-merging,<br/>irregulars (went → go)" --> LE["Lemmatization<br/>dictionary + POS · FST 1983"]
    LE -- "needs dictionaries per language,<br/>still a closed vocabulary" --> SW["Learned subwords<br/>BPE 2016 · WordPiece · SentencePiece"]
```

| Era | Approach | Solved | Remaining drawback |
|---|---|---|---|
| — | whitespace split | trivial, fast | `run.` ≠ `run`; useless for Chinese |
| 1990s | regex rules (PTB) | punctuation, clitics, numbers | language-specific, can't segment without spaces |
| 1990s | MaxMatch | no-space scripts | greedy, fails on unknown words |
| 2000s | character tagging (CRF) | global, learned segmentation | needs labelled data |
| 1968–80 | stemming | merges variants cheaply | non-words, over/under-merging |
| 1983– | lemmatization | real lemmas, irregular forms | needs lexicon + POS per language |
| 2016– | subword tokenizers | open vocabulary, no rules | units aren't linguistic morphemes |

## Step 1 — Tokenization

### 1.1 Whitespace splitting

The obvious first attempt is `text.split()`.

!!! failure "Drawback"
    `"run."`, `"run,"` and `"run"` become three types. `"doesn't"` stays one opaque token. Chinese `我喜欢自然语言处理` ("I like NLP") becomes a single "word".

### 1.2 Rule-based tokenizers (Penn Treebank style)

!!! question "Why needed?"
    Punctuation, clitics, numbers and abbreviations need **consistent** handling, or counts are split across meaningless variants.

A cascade of regular expressions. **Special patterns are tried first**, then generic words:

```mermaid
flowchart TD
    I["input"] --> U["URL / e-mail?"]
    U -- yes --> T1(["one token"])
    U -- no --> A["Abbreviation? U.S.A."]
    A -- yes --> T2(["one token"])
    A -- no --> N["Number / money? $1,234.50"]
    N -- yes --> T3(["one token"])
    N -- no --> C["Clitic? n't 's 're"]
    C -- yes --> T4(["split off as a token"])
    C -- no --> W["Word or hyphenated word?<br/>state-of-the-art"]
    W -- yes --> T5(["one token"])
    W -- no --> P(["punctuation token"])
```

PTB conventions: *doesn't* → *does n't*, *they're* → *they 're*, and punctuation becomes separate tokens. Patterns that compile to a DFA run in \(O(n)\) time.

!!! example "Where rule-based tokenizers still trip (NLTK's Penn Treebank `word_tokenize`)"
    | Input | Output | Problem |
    |---|---|---|
    | `https://www.iitd.ac.in/` | `https` `:` `//www.iitd.ac.in/` | URL rule missing, so the URL is cut at the colon |
    | `#GreatDay` | `#` `GreatDay` | hashtag split from its text, and the words inside stay glued |
    | `:)` | `:` `)` | emoticon treated as punctuation |
    | `New York-New Haven Railroad` | `New` `York-New` `Haven` `Railroad` | the hyphen joins two *different* names |

    Domain-specific tokenizers add rules for their text: NLTK's `TweetTokenizer` keeps `#GreatDay`, `:)` and URLs whole.

!!! note "Multi-word expressions"
    Some units span several tokens: *New York*, *hot dog* (food, not a warm dog), *kick the bucket*, phrasal verbs (*look up*), and titles like *Let It Be*. Tokenizers split them. They are re-joined later, by a multi-word-expression lexicon (NLTK's `MWETokenizer` turns `New York` into `New_York`), by named entity recognition, or by learned phrases (word2vec's *New_York* phrase detection).

!!! failure "Drawback"
    The rules are **hand-written for one language**. They cannot split scripts without spaces.

### 1.3 Dictionary segmentation: MaxMatch

!!! question "Why needed?"
    Chinese, Japanese and Thai write words **without spaces**, so there is nothing for regex rules to split on.

Greedy longest match against a dictionary:

```text
MAXMATCH(s, D):
    if s empty: return []
    for i = min(len(s), L) down to 1:          # L = longest word in D
        if s[0:i] in D: return [s[0:i]] + MAXMATCH(s[i:], D)
    return [s[0]] + MAXMATCH(s[1:], D)          # unknown: one character
```

Cost: \(O(n \cdot L)\) dictionary look-ups. It works well for Chinese, where words average about 2.4 characters.

!!! failure "Drawback"
    **Greedy, so not globally optimal.** On English, *thetabledownthere* → *theta bled own there*. Unknown words fall apart into single characters.

### 1.4 Learned segmentation

!!! success "What came next"
    Treat segmentation as **sequence labelling**. Tag each character **B**egin / **I**nside / **E**nd / **S**ingle, and train a CRF or BiLSTM on segmented text. Alternatively, choose the segmentation that maximises \(\prod_i P(w_i)\) under a unigram LM, using Viterbi search.

| Character | 我 | 喜 | 欢 | 自 | 然 | 语 | 言 |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| **Tag** | S | B | E | B | E | B | E |
| **Word** | 我 | 喜欢 | | 自然 | | 语言 | |

Both decisions are made **globally**, so a long wrong word can't win just by being long.

The same problem appears in English wherever spaces are missing: **hashtags**, URLs and domain names. A unigram-LM segmenter is a few lines of dynamic programming:

\[
\hat{w}_{1:k} = \arg\max_{w_1 \dots w_k = s} \sum_{i=1}^{k} \log P(w_i),
\qquad
\text{best}[j] = \max_{i < j}\big(\text{best}[i] + \log P(s_{i:j})\big)
\]

!!! example "Hashtag segmentation: MaxMatch vs unigram Viterbi (dictionary and counts from text8, 71,290 words)"
    | Hashtag | MaxMatch (greedy) | Unigram Viterbi |
    |---|---|---|
    | #greatday | great day | great day |
    | #nowplaying | now playing | now playing |
    | #thetabledownthere | **theta bled own there** | the table down there |
    | #wearethechampions | **wear eth ech amp ions** | we are the champions |
    | #iloveindia | **ilo vein dia** | i love india |
    | #newyorknewhaven | new york new haven | new york new haven |

    Greedy longest-match grabs *theta*, *wear* and *ilo* (all real words in text8) and is then stuck. Scoring the **whole** split with word probabilities fixes all three.

### 1.5 Sentence segmentation

The period is ambiguous: end of sentence, *Dr.*, *3.14* or *…*. Systems evolved from rules to classifiers:

```mermaid
flowchart TD
    P["'.' found"] --> AB{"previous word a<br/>known abbreviation?"}
    AB -- yes --> NO["not a boundary"]
    AB -- no --> CAP{"next word<br/>capitalized?"}
    CAP -- yes --> EOS["sentence boundary"]
    CAP -- no --> NO
```

**Punkt** (Kiss & Strunk, 2006; NLTK's default) learns the abbreviation list **without labels**. It treats "word + period" as a collocation, scores it with Dunning's log-likelihood ratio \(-2\log\lambda\), and penalises long words (abbreviations are short).

## Step 2 — Token normalization

!!! question "Why needed?"
    After tokenizing, the *same* word can still arrive as different strings. The differences come from encoding (*café* written with 1 or 2 code points), case (*Apple / apple*), or spelling (*colour / color*). For speech, *$3.50* has to be **spoken**. Each mismatch splits counts and creates more rare types (Zipf's tail).

```mermaid
flowchart LR
    T["tokens"] --> U["Unicode NFKC<br/>é = é · ﬁ → fi"] --> C["Case folding / truecasing"] --> E["Equivalence classes<br/>U.S.A. → USA"] --> X["NSW expansion (TTS)<br/>$3.50 → three dollars fifty"]
```

| Step | Example | Trade-off |
|---|---|---|
| **Unicode NFC/NFKC** | `e`+`U+0301` → `é`; full-width `Ａ` → `A` | always do it first; NFKC also folds ligatures |
| **Case folding** | *Automobile* → *automobile* | helps IR recall; hurts NER and MT (*US* vs *us*). **Truecasing** lower-cases only sentence-initial words |
| **Equivalence classes** | *anti-discriminatory* ≡ *antidiscriminatory* | alternative: asymmetric query expansion (more precise, slower) |
| **Non-standard words** | *1998* → "nineteen ninety-eight" (year) or "one thousand…" (number) | classify the type, then verbalize. ASR does the reverse (**inverse** normalization) |

!!! failure "Drawback"
    *run, runs, running, ran* are still **four** types. Token-level clean-up can't see **inside** words.

## Step 3 — Reducing words to a base form

!!! question "Why needed?"
    A user searching *running shoes* also wants pages about *run* and *runner*. A count-based model that has seen *walked* 50 times should know something about *walks*. We need to map word forms to a shared base, using **morphology**.

**Morphology in one table:**

| | Meaning | Example |
|---|---|---|
| Morpheme | smallest meaning-bearing unit | *un · happi · ness* |
| Inflection | grammar change, **same lexeme and POS** | *walk → walked* |
| Derivation | **new lexeme**, often new POS | *happy (Adj) → happiness (N)* |
| Non-concatenative | root-and-pattern | Arabic *k-t-b* → *kataba*, *kitāb* |

A morphological parser splits a word into all its morphemes, usually with finite-state rules: *independently* → *in* (prefix, "not") + *depend* (root) + *ent* (adjective suffix) + *ly* (adverb suffix).

Morphologically rich languages (Turkish, Tamil, Finnish, Hindi, Bengali) have far more word forms per lemma. English uses *will go* for every subject. A Hindi verb also marks gender and number: मैं जाऊँगा (*I will go*, male speaker), मैं जाऊँगी (female speaker), वह जाएगा / जाएगी (*he / she will go*), हम जाएँगे (*we will go*). Their Heaps curves are steeper, so base forms matter more.

### 3.1 Stemming: chop off suffixes with rules

**Porter (1980)** — the classic. Write each word as consonant/vowel runs:

\[
[C]\,(VC)^{m}\,[V], \qquad m = \text{measure} \approx \text{syllables in the stem}
\]

| \(m=0\) | \(m=1\) | \(m=2\) |
|---|---|---|
| *tr, tree, by* | *trouble, oats, ivy* | *troubles, private, oaten* |

Rules have the form `(condition) SUFFIX → REPLACEMENT`. The condition is on the stem before the suffix: `m>k`, `*v*` (contains a vowel), `*d` (double consonant), `*o` (ends CVC, last C not w/x/y). Five steps run in order, and in each step the **longest matching suffix** wins:

```mermaid
flowchart LR
    S1["Step 1<br/>plurals, -ed, -ing<br/><i>caresses → caress</i>"] --> S2["Step 2<br/>-ational → -ate<br/>-ization → -ize"] --> S3["Step 3<br/>-alize → -al<br/>-ful, -ness → ∅"] --> S4["Step 4<br/>m>1: drop -al, -ance,<br/>-er, -ate, -ive …"] --> S5["Step 5<br/>tidy final -e, -ll"]
```

!!! example "Trace: *generalizations* → *gener*"
    | Step | Rule | Stem (m) | Output |
    |---|---|---|---|
    | 1a | S → ∅ | | generalization |
    | 2 | IZATION → IZE | *general* (3) | generalize |
    | 3 | ALIZE → AL | *gener* (2) | general |
    | 4 | AL → ∅ (m>1) | *gener* (2) | **gener** |

Cost: \(O(\ell)\) per word. No dictionary needed.

| Stemmer | Idea | Strength | *generalizations* |
|---|---|---|---|
| Lovins (1968) | longest match over 294 endings | medium | — |
| Porter (1980) | 5 measure-conditioned steps | medium | gener |
| Snowball / Porter2 | revised rules, ~20 languages | medium | general |
| Lancaster | iterative, keeps stripping | aggressive | gen |

!!! failure "Drawback"
    - **Over-stemming** (false merges): *university, universe* → *univers*; *organization, organ* → *organ*.
    - **Under-stemming** (missed merges): *alumnus* → *alumnu* but *alumni* → *alumni*.
    - **Irregular forms** aren't handled: *went* ≠ *go*, *mice* ≠ *mouse*.
    - Output is often **not a word** (*gener*, *poni*), which is useless for tasks that need real words.

??? note "Measuring stemmer errors: Paice's indices"
    Over word groups that *should* conflate:

    \[
    \text{UI} = \frac{\text{GUWT}}{\text{GDMT}}, \qquad \text{OI} = \frac{\text{GWMT}}{\text{GDNT}}, \qquad \text{SW} = \frac{\text{OI}}{\text{UI}}
    \]

    - GDMT: pairs that should merge. GUWT: those left unmerged.
    - GDNT: pairs that should stay apart. GWMT: those wrongly merged.
    - SW is the stemming weight. Lancaster's SW is higher than Porter's.

### 3.2 Lemmatization: find the dictionary form

!!! success "What came next"
    Use a **lexicon and the part of speech** to return a real lemma: *went/VBD* → *go*, *mice/NNS* → *mouse*, *better/JJR* → *good*. POS matters: *saw/VBD* → *see*, but *saw/NN* → *saw*.

**Approaches, in order of sophistication:**

1. **Lookup table:** (form, POS) → lemma. Accurate, but fails on unseen words.
2. **Rules + exceptions (WordNet *morphy*):** check the exception list (*went → go*). Otherwise strip POS-specific suffixes and **accept only candidates that exist in the lexicon**.
3. **Finite-state morphology (two-level, Koskenniemi 1983):** a transducer maps lexical ↔ surface forms.
4. **Neural:** classify the *edit tree* that turns form into lemma (UDPipe, spaCy). This generalizes to unseen words.

**Finite-state morphology**, the core idea:

```mermaid
flowchart LR
    L["Lexical<br/>fox +N +PL"] <-- "lexicon FST" --> I["Intermediate<br/>fox ^ s #"] <-- "spelling-rule FST" --> S["Surface<br/>foxes"]
```

The spelling rule for **E-insertion** is

\[
\varepsilon \rightarrow e \;/\; \{x, s, z\}\,\hat{}\;\_\_\; s\,\#
\]

so *fox^s#* → *foxes*, while *cat^s#* → *cats*. FSTs **compose** (\(T = T_{\text{lex}} \circ T_{\text{rule}}\)) and **invert**. The same machine therefore *generates* (lexical → surface) and *lemmatizes* (surface → lexical), in time linear in word length.

| | Stemming | Lemmatization |
|---|---|---|
| Knowledge | suffix rules | lexicon + morphology + POS |
| Output | stem (may be a non-word) | valid lemma |
| Irregulars | ✗ | ✓ |
| Speed | very fast | slower (needs POS tagging) |
| Best for | search, topic models | MT, QA, rich-morphology languages |

**Why keep stemming when lemmatization is more accurate?** Speed, and no dictionary to maintain: dictionaries go out of date as new words arrive, while suffix rules don't. For search, all that matters is that two forms of the same word reach the **same** key, and a stemmer does that consistently, even when the key (*gener*) is not a word.

!!! failure "Drawback"
    Every language needs its own **lexicon, rules and POS tagger**, which is expensive for low-resource languages. The vocabulary is still **closed**: a new word (*COVID*, a name, a typo) is unknown. And both methods **delete information** (tense, number) that neural models can use.

## Step 4 — Where it went next: learned subwords

!!! success "What came next"
    Instead of hand-written rules, **learn** a vocabulary of frequent character sequences from data. **Byte-Pair Encoding** repeatedly merges the most frequent adjacent pair:

    \[
    (a^{*}, b^{*}) = \arg\max_{(a,b)} \operatorname{count}(a\,b), \qquad V \leftarrow V \cup \{a^{*}b^{*}\}
    \]

    Frequent words stay whole and rare words split into pieces (*unhappiness* → *un · happi · ness*). **No word is ever out-of-vocabulary**, and no language-specific rules are needed.

Today's split is:

| Pipeline | Normalization used |
|---|---|
| Classical IR, n-gram LMs, TF-IDF | tokenization + case folding + stemming / lemmatization + stop words |
| Neural NLP and LLMs | Unicode NFKC (+ lower-casing for "uncased" models) + **subword tokenizer**. No stemming |
| Speech (TTS / ASR) | heavy rule-based or seq2seq **text normalization** of numbers, dates and abbreviations |

Full treatment, with BPE, WordPiece and Unigram worked by hand and compared on text8: [Subword Tokenization: BPE, WordPiece & SentencePiece](subword-tokenization.md) (next post).

## Code

=== "From scratch"

    ```python
    import re, math, unicodedata

    TOKEN_RE = re.compile(r"""
        https?://\S+                  # URLs
      | [\w.+-]+@\w+\.\w+             # e-mails
      | (?:[A-Z]\.)+                  # abbreviations: U.S.A.
      | \$?\d+(?:,\d{3})*(?:\.\d+)?%? # numbers, money, percent
      | \w+(?:-\w+)*(?=n't)           # 'does' in "doesn't"
      | n't | '(?:s|re|ll|ve|d|m)\b   # clitics
      | \w+(?:-\w+)*                  # words, hyphenated words
      | [^\w\s]                       # punctuation
    """, re.X)

    def tokenize(text):
        return TOKEN_RE.findall(unicodedata.normalize("NFKC", text))

    print(tokenize("The U.S.A. doesn't sell state-of-the-art ﬁsh for $1,234.50!"))
    # ['The', 'U.S.A.', 'does', "n't", 'sell', 'state-of-the-art', 'fish', 'for', '$1,234.50', '!']

    def max_match(s, D, L=10):
        out, i = [], 0
        while i < len(s):
            for j in range(min(len(s), i + L), i, -1):
                if s[i:j] in D or j == i + 1:
                    out.append(s[i:j]); i = j; break
        return out

    D = {"the", "theta", "table", "bled", "own", "down", "there"}
    print(max_match("thetabledownthere", D))    # ['theta', 'bled', 'own', 'there']

    def measure(stem):                          # Porter's m
        cv = ""
        for i, ch in enumerate(stem):
            cv += "V" if ch in "aeiou" or (ch == "y" and i and cv[-1] == "C") else "C"
        return re.sub(r"(.)\1+", r"\1", cv).count("VC")

    print([measure(w) for w in ["tr", "trouble", "troubles", "gener"]])   # [0, 1, 2, 2]

    def fit_heaps(tokens, points=20):           # least squares on log N, log |V|
        xs, ys = [], []
        for n in (int(len(tokens) * (i + 1) / points) for i in range(points)):
            xs.append(math.log(n)); ys.append(math.log(len(set(tokens[:n]))))
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        beta = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
        return math.exp(my - beta * mx), beta    # k, beta
    ```

=== "NLTK & spaCy"

    ```python
    import nltk
    from nltk.stem import PorterStemmer, SnowballStemmer, LancasterStemmer, WordNetLemmatizer
    for pkg in ["punkt_tab", "wordnet", "averaged_perceptron_tagger_eng"]:
        nltk.download(pkg, quiet=True)

    text = "Dr. Rao bought 3.5 kg of apples. He doesn't like the U.S.A. weather!"
    print(nltk.sent_tokenize(text))                      # Punkt
    print(nltk.word_tokenize(text))                      # PTB-style

    porter = PorterStemmer(mode=PorterStemmer.ORIGINAL_ALGORITHM)
    snow, lanc = SnowballStemmer("english"), LancasterStemmer()
    for w in ["generalizations", "organization", "ponies", "happily", "alumnus"]:
        print(w, porter.stem(w), snow.stem(w), lanc.stem(w))

    wnl = WordNetLemmatizer()                            # POS-aware lemmatization
    to_wn = {"N": "n", "V": "v", "J": "a", "R": "r"}
    for word, tag in nltk.pos_tag(nltk.word_tokenize("The mice were meeting and saw two saws")):
        print(word, wnl.lemmatize(word.lower(), to_wn.get(tag[0], "n")))

    import spacy                                         # python -m spacy download en_core_web_sm
    nlp = spacy.load("en_core_web_sm")
    print([(t.text, t.lemma_, t.pos_) for t in nlp("The mice were meeting and saw two saws")])
    ```

=== "PyTorch"

    ```python
    # Normalization + a learned subword tokenizer feeding a PyTorch model
    import torch
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, normalizers

    corpus = ["The U.S.A. doesn't sell state-of-the-art fish.",
              "Unhappiness and happiness are opposites.",
              "Running, runner and ran share a root."]

    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.normalizer = normalizers.Sequence([normalizers.NFKC(), normalizers.Lowercase()])
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=200, special_tokens=["[PAD]", "[UNK]"]))

    enc = tok.encode_batch(["Unhappiness of runners"])
    print(enc[0].tokens)                                 # e.g. ['unhappiness', 'of', 'runner', 's']

    ids = torch.tensor([e.ids for e in enc])             # (batch, seq_len)
    emb = torch.nn.Embedding(tok.get_vocab_size(), 16, padding_idx=0)
    print(emb(ids).shape)
    ```

=== "TensorFlow"

    ```python
    import tensorflow as tf

    def standardize(x):
        x = tf.strings.lower(x)                                   # case folding
        x = tf.strings.regex_replace(x, r"n't\b", " not")         # expand clitic
        x = tf.strings.regex_replace(x, r"\$?\d+(?:[.,]\d+)*", " <num> ")
        x = tf.strings.regex_replace(x, r"[^\w<>\s-]", " ")       # drop punctuation
        return x

    corpus = tf.constant(["The U.S.A. doesn't sell fish for $45.55!",
                          "Prices rose 3.5% in 2024."])
    vec = tf.keras.layers.TextVectorization(standardize=standardize, split="whitespace")
    vec.adapt(corpus)
    print(vec.get_vocabulary()[:12])
    print(vec(corpus))
    ```

## Exam-style questions

??? question "Q1. Compute Porter's measure \(m\) for *troubles*, *oaten*, *ivy*, *by*."
    Map letters to C/V and collapse runs: *troubles* `CCVVCCVC` → `CVCVC` → **2**. *oaten* `VVCVC` → `VCVC` → **2**. *ivy* `VCV` (y after a consonant is a vowel) → **1**. *by* `CV` → **0**.

??? question "Q2. Apply Porter to *caresses*, *hopping*, *filing*, *agreed*."
    *caresses* → SSES → SS → **caress**. *hopping* → ING → ∅ → *hopp* → double consonant → **hop**. *filing* → *fil* → (m=1, \*o) +E → **file**. *agreed* → (m>0) EED → EE → *agree* → step 5 (m>1) drop E → **agre**.

??? question "Q3. A corpus has 3,000 types at 20,000 tokens and 30,000 types at 2,000,000 tokens. Estimate \(k\), \(\beta\), and \(\lvert V\rvert\) at \(2\times10^8\) tokens."
    \(\beta = \log 10 / \log 100 = 0.5\). \(k = 3000/\sqrt{20000} \approx 21.2\). \(\lvert V\rvert \approx 21.2 \times \sqrt{2\times10^8} \approx 3.0\times10^5\). Since \(\beta = 0.5\), 100× more text gives only 10× more types.

??? question "Q4. Show that Zipf's law with exponent \(s>1\) implies Heaps' law with \(\beta = 1/s\)."
    See the derivation box above. The expected number of seen types is \(\sum_r (1-e^{-Np_r})\). Treat each term as a step at the rank where \(Np_r = 1\). That gives \(r^*=(N/H)^{1/s}\), so \(\lvert V\rvert \propto N^{1/s}\).

??? question "Q5. Why does MaxMatch work for Chinese but fail for English? Suggest a better method."
    Chinese words are short and well covered by dictionaries. English words are long and overlap: *thetabledownthere* → *theta bled own there*. Better: a **global** search (Viterbi over unigram probabilities) or **character tagging** (BIES + CRF / BiLSTM).

??? question "Q6. Give the surface forms of *box +N +PL* and *dog +N +PL* using two-level morphology."
    The lexicon gives *box^s#* and *dog^s#*. E-insertion fires only after x/s/z, giving **boxes** and **dogs**.

??? question "Q7. For a search engine and for machine translation, would you stem, lemmatize or neither?"
    **Search:** stem or lemmatize both queries and documents to raise recall, with a light stemmer to limit over-merging. **MT:** neither. Tense, number and case must be kept to translate correctly. Use subword tokenization, which shares statistics across forms without deleting information.

??? question "Q8. Groups {connect, connected, connection}, {universe, universal}, {university}. A stemmer outputs *connect*×3 and *univers*×3. Compute UI and OI."
    Desired merges GDMT = 3 + 1 = 4, all achieved, so GUWT = 0 and **UI = 0**. Desired non-merges GDNT = \(\binom{6}{2} - 4 = 11\). Wrong merges: *university* with *universe* and with *universal*, so GWMT = 2 and **OI = 2/11 ≈ 0.18**. The stemmer over-stems this sample.

??? question "Q9. Segment #iloveindia with MaxMatch and with a unigram LM. Why do they differ?"
    MaxMatch takes the longest dictionary word at each position: *ilo* (a real word in text8), then *vein*, then *dia*, giving *ilo vein dia*. The unigram Viterbi search scores every complete split by \(\sum \log P(w_i)\); *i + love + india* uses three frequent words and has a much higher total than three rare ones, so it wins. Greedy choices are local; Viterbi is global.

## Further learning

<a class="video-card" href="https://www.youtube.com/watch?v=oVmwxtCoUJw">
  <img src="https://img.youtube.com/vi/oVmwxtCoUJw/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LLMs | Introduction to Natural Language Processing | Lec 2</span>
    <span class="video-card__meta">LCS2, IIT Delhi (Prof. Tanmoy Chakraborty) · YouTube</span>
    <span class="video-card__text">Its tokenization and morphology segments show why spaces and full stops are not enough (URLs, hashtags, long numbers), morphemes and finite-state analysis, stemming vs lemmatization, and morphologically rich languages such as Hindi. This post goes deeper into each step.</span>
  </span>
</a>

## References

1. Jurafsky & Martin. *Speech and Language Processing* (3rd ed.), Ch. 2. <https://web.stanford.edu/~jurafsky/slp3/>
2. Manning, Raghavan & Schütze. *Introduction to Information Retrieval*, Ch. 2 & 5. <https://nlp.stanford.edu/IR-book/>
3. Porter, M. F. (1980). *An algorithm for suffix stripping.* <https://tartarus.org/martin/PorterStemmer/def.txt>
4. Kiss & Strunk (2006). *Unsupervised Multilingual Sentence Boundary Detection.* <https://aclanthology.org/J06-4003/>
5. Sproat et al. (2001). *Normalization of non-standard words.* Computer Speech & Language 15(3).
6. Paice (1994). *An evaluation method for stemming algorithms.* SIGIR.
7. Koskenniemi (1983). *Two-level Morphology.*
8. Unicode Normalization Forms (UAX #15). <https://unicode.org/reports/tr15/>
9. Sennrich, Haddow & Birch (2016). *Neural Machine Translation of Rare Words with Subword Units.* <https://arxiv.org/abs/1508.07909>
10. Speer, R. *wordfreq* (word-frequency data used for the figures). <https://github.com/rspeer/wordfreq>
