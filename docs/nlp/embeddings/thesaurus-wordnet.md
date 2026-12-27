---
title: "Thesaurus-based Meaning: WordNet & Word Similarity"
status: deep
description: "How WordNet stores word senses, synonyms and hypernyms, and how thesaurus-based methods measure word similarity, with worked examples and limits."
---

Before anyone learned word meaning from counts, people **wrote it down by hand**: in dictionaries, in thesauri, and finally in **WordNet**, a machine-readable network of word senses. This post covers that hand-built approach, the first answer to *"how similar are two words?"*, and the reason the field moved on to vectors learned from text. It builds:

- **decompositional** meaning: words as bundles of features
- **ontological** meaning: words as nodes in a graph of relations (WordNet)
- **thesaurus-based similarity**: path length, Wu–Palmer, Resnik, Lin and Jiang–Conrath
- an honest test against human judgements, and against word2vec

!!! abstract "Syllabus"
    **LLMs, Unit 1:** word representations (the three views of semantics before word embeddings). **Speech & NLP, Unit 3:** semantic processing; WordNet is the sense inventory used for [word sense disambiguation](../meaning/word-sense-disambiguation.md).

    **Prerequisites:** [What is NLP?](../foundations/what-is-nlp.md) (the semantics layer), trees and graphs, logarithms and probability.

!!! info "The experiments on this page"
    WordNet 3.0 through NLTK. Information content is estimated from the Brown corpus (`ic-brown.dat`). Similarity scores are compared with four human-rated benchmarks: **RG-65** (65 pairs), **WordSim-353** split into a *similarity* part (203 pairs) and a *relatedness* part (252 pairs), and **SimLex-999** (999 pairs). For comparison, a skip-gram word2vec model (100 dimensions, window 5, 5 epochs) was trained on the 17M-word *text8* corpus.

## What does *car* mean?

Ask three people and you get three kinds of answer:

| Who | Answer | View of meaning |
|---|---|---|
| A linguist | *[+vehicle, +motorised, +four wheels, −animate]* | **decompositional**: meaning is a set of features |
| A lexicographer | *"a motor vehicle with four wheels"*; a kind of *motor vehicle*; has parts *bumper*, *fender*; same as *automobile* | **ontological**: meaning is a position in a network of relations |
| A corpus | appears next to *drive*, *road*, *engine*, *park* | **distributional**: meaning is the company a word keeps |

The first two were written **by people**. This post is about them. The third is learned **from text**, and it is where the rest of this chapter goes: [sparse vectors](sparse-vectors.md), then [word2vec](word2vec.md).

## Why do we need word similarity?

[N-gram models](../language-models/ngram-language-models.md) and one-hot vectors treat every word as an unrelated symbol: *car* and *automobile* are as different as *car* and *banana*. But many tasks need to know that two different strings mean nearly the same thing:

| Task | Why similarity helps |
|---|---|
| Search / information retrieval | a query for *automobile insurance* should find pages about *car insurance* (query expansion) |
| Question answering | *"Who founded Infosys?"* is answered by *"Infosys was established by …"* |
| Word sense disambiguation | pick the sense of *bank* whose neighbours best match the context |
| Machine translation & paraphrase | judge whether two outputs say the same thing |
| Language modelling | seeing *enjoyed the movie* should help with *enjoyed the film* |

## How the ideas evolved

```mermaid
flowchart TD
    F["Decompositional features<br/>boy = +human −adult"] -- "which features?<br/>never-ending list" --> T["Thesaurus / WordNet<br/>synsets + relations"]
    T -- "a graph, not a number:<br/>need a similarity score" --> P["Path-based similarity<br/>path · LCH · Wu–Palmer"]
    P -- "every edge counts the same,<br/>but some are 'longer'" --> IC["Information content<br/>Resnik · Lin · Jiang–Conrath"]
    IC -- "hand-built, incomplete,<br/>misses relatedness" --> D["<span style='color:#fff'>Distributional vectors<br/>learned from text →</span>"]
    style D fill:#3c5ac8
```

## Part 1 — Writing meaning down by hand { .part }

### 1. Decompositional semantics: words as features

!!! question "Why needed?"
    If meaning could be broken into a few primitive features, comparing two words would just mean comparing their features.

**Decompositional** (or **componential**) semantics describes each word by binary **semantic features** (Katz & Fodor, 1963). The classic example uses three features:

| Word | human | female | adult |
|---|---|---|---|
| boy | + | − | − |
| girl | + | + | − |
| man | + | − | + |
| woman | + | + | + |

Read as vectors (+ = 1, − = 0), this is already a tiny word embedding. *boy* = (1, 0, 0) and *man* = (1, 0, 1) differ in one feature, *adult*. The analogy *man − boy + girl = woman* works by plain vector arithmetic, decades before word2vec.

!!! example "Comparing words by shared features"
    Count how many of the 3 features two words agree on:

    | Pair | Agreements | Similarity |
    |---|---|---|
    | boy, man | human, female | 2 / 3 = 0.67 |
    | boy, woman | human | 1 / 3 = 0.33 |
    | girl, woman | human, female | 2 / 3 = 0.67 |

!!! failure "Drawback"
    **Which features?** Three are enough for *boy/girl/man/woman*, but *democracy*, *running* or *blue* need others, and no one has found a finite set that covers a whole language. Features are also binary: is a *teenager* ±adult? Decomposition works for small, tidy domains (kinship terms, colours), not for a full vocabulary.

### 2. Word senses: lemmas, senses and synsets

!!! question "Why needed?"
    Before relating words, we must admit that one word has **many meanings**. *bank* the river side and *bank* the institution must be separate entries, or every similarity score mixes them up.

| Term | Meaning | Example |
|---|---|---|
| **Lemma** | the dictionary form of a word | *bank* |
| **Sense** | one discrete meaning of a lemma | *bank* = "sloping land beside water" |
| **Synset** | a **set of synonymous lemmas** sharing one sense; WordNet's basic unit | {*car, auto, automobile, machine, motorcar*} |
| **Gloss** | the short definition attached to a synset | *"a motor vehicle with four wheels; usually propelled by an internal combustion engine"* |

!!! example "*bank* in WordNet 3.0: 18 synsets (10 nouns, 8 verbs)"
    | Synset | Gloss |
    |---|---|
    | bank.n.01 | sloping land (especially the slope beside a body of water) |
    | depository_financial_institution.n.01 | a financial institution that accepts deposits and channels the money into lending activities |
    | bank.n.03 | a long ridge or pile |
    | … 15 more | (a bank of switches, a bank shot, to bank on someone, …) |

    Notice that *car* and *automobile* are in the **same synset** (car.n.01), so WordNet already knows they are synonyms. In the [sparse-vector post](sparse-vectors.md#part-2-turning-words-into-vectors) TF-IDF gave cos(car, automobile) = 0 for the same pair.

<figure markdown="span" class="slide-fig">
  ![WordNet senses of bass](img/slides/c41-senses-bass.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> The noun and adjective senses of bass in WordNet. <span class="slide-src">LCS2 Lecture 4.1, slide 10 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

### 3. WordNet: a graph of meanings

!!! question "Why needed?"
    Synonym lists say which words are the *same*. To say how *close* two different words are (*car* vs *bicycle* vs *tree*), we need **relations between senses**.

<span class="def">**WordNet** (George Miller and colleagues, Princeton, begun in 1985) is a lexical database in which synsets are nodes and **semantic relations** are edges.</span> It is like an entity–relationship diagram for word meanings. Its size, counted with NLTK:

| WordNet 3.0 | Count |
|---|---|
| Synsets, total | **117,659** |
| Noun synsets | 82,115 |
| Verb synsets | 13,767 |
| Adjective synsets (head + satellite) | 18,156 + 10,693 |
| Adverb synsets | 3,621 |
| Distinct lemma names | 147,306 |
| Depth of the deepest noun below *entity* | 19 |

The relations that matter most, with real examples from WordNet:

| Relation | Meaning | Example (WordNet 3.0) |
|---|---|---|
| **Synonymy** | same meaning (same synset) | car = auto = automobile = motorcar |
| **Antonymy** | opposite meaning (between lemmas) | good ↔ bad |
| **Hypernymy** | *is-a*, more general | car → motor_vehicle → … → entity |
| **Hyponymy** | more specific (inverse) | car → cab, minivan, limousine, … (31 hyponyms) |
| **Meronymy** | *part-of* | car has parts bumper, fender, glove_compartment, sunroof |
| **Holonymy** | *has-part* (inverse) | fender is part of car |
| **Entailment** (verbs) | doing A implies doing B | snore ⇒ sleep |
| **Troponymy** (verbs) | a manner of doing | walk → amble, hike, lumber |

The noun hierarchy is a tree-like **taxonomy** rooted at *entity*. Here is the slice used throughout this post:

```mermaid
flowchart TD
    E["entity"] --> W["whole"]
    W --> A["artifact"] --> I["instrumentality"]
    I --> CV["conveyance"] --> V["<span style='color:#1f1f1f'>vehicle</span>"]
    I --> CT["container"]
    V --> WV["<span style='color:#fff'>wheeled_vehicle</span>"]
    CT --> WV
    WV --> SP["self-propelled_vehicle"] --> MV["motor_vehicle"] --> CAR["<span style='color:#fff'>car</span>"]
    WV --> BI["<span style='color:#fff'>bicycle</span>"]
    V --> CR["craft"] --> VE["vessel"] --> BO["boat"]
    W --> LT["living_thing"] --> OR["organism"] --> PL["plant"] --> WP["woody_plant"] --> TR["tree"]
    style CAR fill:#3c5ac8
    style BI fill:#3c5ac8
    style WV fill:#3c5ac8
    style V fill:#dfe6fb,color:#1f1f1f
```

(*entity → physical_entity → object → whole* and *plant → vascular_plant → woody_plant* are shortened.) Two details matter later:

- <span class="def">The **lowest common subsumer** (LCS) of *car* and *bicycle* is *wheeled_vehicle* (dark blue).</span> For *car* and *boat* it is *vehicle* (light blue). For *car* and *tree* it is only *whole*.
- *wheeled_vehicle* has **two parents** (*vehicle* and *container*). WordNet is a directed acyclic graph, not a strict tree, so "the" depth of a node can be ambiguous.

<figure markdown="span" class="slide-fig">
  ![WordNet 3.0 counts by part of speech](img/slides/c41-wordnet.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> WordNet 3.0: about 118k nouns, 11.5k verbs, 22.5k adjectives and 4.5k adverbs. <span class="slide-src">LCS2 Lecture 4.1, slide 8 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

!!! failure "Drawback"
    WordNet is a **graph**, not a number. To use it in a model, we need a function that turns "how far apart are these two synsets?" into a **similarity score**.

## Part 2 — Measuring similarity with a thesaurus { .part }

Before scoring, separate two ideas that people often mix up:

| | **Similarity** | **Relatedness** |
|---|---|---|
| Meaning | the words can **substitute** for each other; they share many features | the words are **associated**; they occur in the same situations |
| Examples | car – automobile, car – bicycle, coast – shore | car – gasoline, cup – coffee, doctor – hospital |
| What a thesaurus captures | is-a links → **similarity** | only weakly (meronym links) |

All the measures below follow **is-a** links, so they estimate **similarity**. We'll see in §7 how much this matters.

### 4. Path-based similarity

!!! question "Why needed?"
    Two synsets that sit close together in the hierarchy should be more similar. The simplest score is the length of the path between them.

Let \(\text{pathlen}(c_1, c_2)\) be the number of edges on the shortest is-a path between synsets \(c_1\) and \(c_2\), and \(\text{LCS}(c_1, c_2)\) their lowest common subsumer. Three classic measures:

\[
\text{sim}_{\text{path}}(c_1, c_2) = \frac{1}{1 + \text{pathlen}(c_1, c_2)}
\]

\[
\text{sim}_{\text{LCH}}(c_1, c_2) = -\log \frac{1 + \text{pathlen}(c_1, c_2)}{2D}
\qquad \text{(Leacock–Chodorow; } D = \text{maximum depth of the taxonomy)}
\]

\[
\text{sim}_{\text{WuP}}(c_1, c_2) = \frac{2\,\text{depth}(\text{LCS}(c_1, c_2))}{\text{depth}(c_1) + \text{depth}(c_2)}
\qquad \text{(Wu–Palmer; depth counted from the root, root = 1)}
\]

Leacock–Chodorow scales the path by the size of the hierarchy. Wu–Palmer rewards pairs whose common ancestor is **deep** (specific): sharing *wheeled_vehicle* says more than sharing *whole*.

!!! example "Worked: *car* versus *bicycle*, *boat* and *tree* (noun senses .n.01)"
    Paths read off the taxonomy above (NLTK uses \(D = 19\) for nouns):

    | Pair | LCS | pathlen | path | LCH | Wu–Palmer (NLTK) |
    |---|---|---|---|---|---|
    | car – bicycle | wheeled_vehicle | 3 + 1 = **4** | 1/5 = **0.200** | −ln(5/38) = **2.028** | 0.727 |
    | car – boat | vehicle | 4 + 3 = **7** | 1/8 = **0.125** | −ln(8/38) = **1.558** | 0.696 |
    | car – tree | whole | **13** | 1/14 = **0.071** | −ln(14/38) = **0.999** | 0.381 |

    **Wu–Palmer by hand** for car – boat: depth(vehicle) = 8, depth(car) = 12, depth(boat) = 11, so \(2 \times 8 / (12 + 11) = 16/23 = 0.696\), matching NLTK.

    For car – bicycle the textbook formula gives \(2 \times 9 / (12 + 10) = 0.818\), but NLTK reports **0.727** \(= 16/22\). The reason is the double parent of *wheeled_vehicle*: NLTK ranks candidate subsumers by their *shortest* depth, where *wheeled_vehicle* and *vehicle* tie, and it picks *vehicle*. Same formula, different answer: always check how a library handles multiple inheritance.

!!! failure "Drawback"
    Every edge counts as **one unit of distance**. But edges near the root (*entity → physical_entity*) join hugely different things, while edges deep down (*nickel → coin*) join near-twins. Hierarchy density also varies: biology is mapped in fine detail, everyday artefacts much less.

### 5. Information content: Resnik, Lin and Jiang–Conrath

!!! question "Why needed?"
    Instead of counting edges, measure **how much information** the shared ancestor carries. Sharing a rare, specific ancestor (*wheeled_vehicle*) is strong evidence of similarity. Sharing a common, vague one (*entity*) is no evidence at all.

Count how often each concept appears in a corpus, where a word occurrence counts for its synset **and every ancestor** (seeing *car* is also seeing a *vehicle*). Then

\[
P(c) = \frac{\sum_{w \in \text{words}(c)} \operatorname{count}(w)}{N},
\qquad
\text{IC}(c) = -\log P(c)
\]

where \(\text{words}(c)\) are all words whose synsets lie under \(c\) and \(N\) is the total count. The root *entity* has \(P = 1\), so \(\text{IC} = 0\). Specific concepts have high IC.

| Measure | Formula | Idea |
|---|---|---|
| **Resnik** (1995) | \(\text{IC}(\text{LCS}(c_1, c_2))\) | information the two share |
| **Lin** (1998) | \(\dfrac{2\,\text{IC}(\text{LCS})}{\text{IC}(c_1) + \text{IC}(c_2)}\) | shared information as a fraction of all information, in [0, 1] |
| **Jiang–Conrath** (1997) | \(\dfrac{1}{\text{IC}(c_1) + \text{IC}(c_2) - 2\,\text{IC}(\text{LCS})}\) | inverse of the information that is **not** shared |

!!! example "Worked: IC from Brown-corpus counts (natural log)"
    | Synset | IC |
    |---|---|
    | entity | 0 |
    | whole | 1.532 |
    | vehicle | 5.922 |
    | wheeled_vehicle | 6.452 |
    | car | 7.591 |
    | boat | 8.670 |
    | bicycle | 9.251 |

    | Pair | Resnik | Lin | Jiang–Conrath |
    |---|---|---|---|
    | car – bicycle | IC(wheeled_vehicle) = **6.452** | 2 × 6.452 / (7.591 + 9.251) = 12.904 / 16.842 = **0.766** | 1 / (16.842 − 12.904) = 1 / 3.938 = **0.254** |
    | car – boat | IC(vehicle) = **5.922** | 11.844 / 16.261 = **0.728** | 1 / 4.417 = **0.226** |
    | car – tree | IC(whole) = **1.532** | 3.064 / 15.356 = **0.200** | 1 / 12.292 = **0.081** |

    All three agree on the order *bicycle > boat > tree*. Lin and Jiang–Conrath also account for how specific \(c_1\) and \(c_2\) themselves are, which Resnik ignores: two pairs with the same LCS get the same Resnik score.

!!! failure "Drawback"
    IC needs a **sense-tagged** corpus to count concepts. Brown is small and mostly untagged, so counts are spread over all senses of each word, and rare synsets get unreliable IC. IC is also defined only for nouns and verbs, which have hierarchies. Adjectives have no is-a tree.

### 6. Overlap-based similarity: glosses and neighbours

!!! question "Why needed?"
    Adjectives and adverbs have no is-a hierarchy, and relatedness (*cup – coffee*) has no is-a path. Another source of evidence is **word overlap**: in definitions, or among graph neighbours.

- **Lesk** (1986) and **extended Lesk** (Banerjee & Pedersen, 2003): count the words shared by the two glosses (and the glosses of their neighbours). Lesk was designed for [word sense disambiguation](../meaning/word-sense-disambiguation.md): choose the sense of *bank* whose gloss overlaps most with the context.
- **Neighbour overlap**: collect each word's neighbours in WordNet (its synonyms, hypernyms and hyponyms over all senses) and compare the sets with the **Jaccard** coefficient \(J(A, B) = \lvert A \cap B\rvert / \lvert A \cup B\rvert\).

!!! example "Neighbour overlap in WordNet 3.0"
    | Pair | \(\lvert A\rvert\) | \(\lvert B\rvert\) | shared | union | Jaccard |
    |---|---|---|---|---|---|
    | car – automobile | 97 | 76 | 71 | 102 | **0.696** |
    | coast – shore | 31 | 26 | 3 | 54 | 0.056 |
    | car – bicycle | 97 | 20 | 1 (*wheeled_vehicle*) | 116 | 0.009 |
    | cup – coffee | 45 | 44 | 0 | 89 | **0** |

    Synonyms share most neighbours. Merely similar words share almost none, and related words (*cup – coffee*) share nothing.

### 7. How good is thesaurus-based similarity?

!!! question "Why needed?"
    All these formulas are plausible. The real test is whether they agree with **people**.

Benchmarks ask people to rate word pairs (e.g. *midday – noon* 3.94 out of 4, *noon – string* 0.04). A measure is scored by the **Spearman rank correlation** \(\rho\) between its scores and the human ratings. To turn synset scores into **word** scores we take the **maximum over all sense pairs**, the usual choice.

<figure markdown="span">
  ![WordNet similarity vs word2vec on four benchmarks](img/wordnet-benchmarks.svg){ width="680" }
  <figcaption>Spearman correlation with human ratings. WordNet (grey: plain path; blue: the best of the six measures) beats a word2vec model trained on 17M words of text8 on RG-65 and SimLex-999, which rate strict similarity. word2vec wins on WordSim-353's similarity pairs and wins overwhelmingly on its relatedness pairs, where every WordNet measure scores about zero.</figcaption>
</figure>

!!! example "Full results (Spearman ρ)"
    | Measure | RG-65 | WS-353 sim | SimLex-999 | WS-353 rel |
    |---|---|---|---|---|
    | path | 0.769 | 0.588 | 0.400 | −0.007 |
    | Leacock–Chodorow | **0.789** | 0.615 | 0.448 | −0.012 |
    | Wu–Palmer | 0.759 | **0.639** | 0.332 | 0.008 |
    | Resnik | 0.748 | 0.637 | 0.376 | −0.005 |
    | Lin | 0.761 | 0.612 | 0.442 | −0.031 |
    | Jiang–Conrath | 0.770 | 0.599 | **0.463** | −0.022 |
    | Neighbour Jaccard | 0.708 | 0.614 | 0.385 | 0.083 |
    | word2vec (text8) | 0.594 | **0.722** | 0.224 | **0.661** |

    The IC measures and Leacock–Chodorow are defined only within nouns or within verbs, so on SimLex-999 they score 899 of the 999 pairs (the adjective pairs are skipped).

Three honest lessons:

1. **On pure similarity, a hand-built thesaurus still beats a small learned model.** On RG-65 even the one-line path measure (0.77) beats word2vec (0.59). (word2vec trained on billions of words does better; text8 is small.)
2. **The choice of measure matters less than the benchmark.** The six measures span only about 0.04 on RG-65 and 0.13 on SimLex-999.
3. **WordNet is blind to relatedness.** *computer – keyboard* (rated 7.62 / 10) has no is-a path worth the name; neither do *Jerusalem – Israel* or *planet – galaxy*. Correlation is ≈ 0.

??? warning "A pitfall of 'maximum over senses'"
    Taking the best sense pair inflates odd pairs. *stock – jaguar* gets Wu–Palmer **0.815**, because *stock* has a sense "livestock" that sits near *jaguar* (both animals), while humans rate the pair low. *car – tree* scores 0.083 with path at word level, higher than the 0.071 of their main senses. Better systems first [disambiguate](../meaning/word-sense-disambiguation.md) each word in context.

!!! failure "Where thesaurus-based meaning fails"
    1. **Coverage.** Of the 71,290 word types seen at least 5 times in text8, only **62.6%** are in WordNet (76.5% of running tokens). Missing: every function word (by design), many names, and every recent word: *selfie, retweet, unfriend, hashtag, emoji, blockchain, bitcoin, smartphone, chatbot* all have **0** synsets. *tweet* exists, but only as "a weak chirping sound as of a small bird".
    2. **No relatedness.** As shown above, ρ ≈ 0 on WS-353 relatedness.
    3. **Missing nuance.** *proficient* is listed as a synonym of *good* (synset adept.s.01 = {adept, expert, good, practiced, proficient, skillful}), so their word-level Wu–Palmer is **1.0**. That is true only in some contexts (*a good / proficient swimmer*, but not *a good / proficient meal*).
    4. **Manual labour.** WordNet took decades of expert work, and English is the best-resourced language. Other languages have smaller WordNets (IndoWordNet covers 18 Indian languages), built with the same cost.
    5. **Static.** New words and new senses appear every day. A hand-built resource is always behind the language.

??? note "Combining both worlds: retrofitting"
    WordNet and corpus vectors fail differently, so they can be combined. **Retrofitting** (Faruqui et al., 2015) moves each word vector towards the vectors of its WordNet synonyms, while staying near its original:

    \[
    \Psi(Q) = \sum_{i} \Big[\alpha_i \lVert q_i - \hat{q}_i \rVert^2 + \sum_{j \in \mathcal{N}(i)} \beta_{ij} \lVert q_i - q_j \rVert^2\Big],
    \qquad
    q_i \leftarrow \frac{\alpha_i \hat{q}_i + \sum_j \beta_{ij} q_j}{\alpha_i + \sum_j \beta_{ij}}
    \]

    where \(\hat{q}_i\) is the original vector, \(\mathcal{N}(i)\) the WordNet synonyms of word \(i\), \(\alpha_i = 1\) and \(\beta_{ij} = 1/\lvert\mathcal{N}(i)\rvert\). We retrofitted the text8 word2vec vectors (29,860 words have WordNet synonyms in the vocabulary, 10 iterations):

    | | RG-65 | WS-353 sim | SimLex-999 | WS-353 rel |
    |---|---|---|---|---|
    | word2vec | 0.594 | 0.722 | 0.224 | 0.661 |
    | retrofitted | 0.583 | 0.660 | **0.262** | 0.475 |

    cos(*happy, glad*) rose from 0.66 to 0.96 and cos(*car, automobile*) from 0.77 to 0.93. Strict similarity (SimLex) improved, but relatedness fell sharply, and so did WS-353 similarity. Our synonym lists use every sense of a word, so they pull in noise from rare senses. The paper reports gains with cleaner lexicons; here the honest result is "better for strict synonymy, worse for association".

!!! success "What came next"
    Stop writing meaning down; **learn it from text**. The **distributional hypothesis** says words in similar contexts have similar meanings. Counting contexts gives [sparse word vectors](sparse-vectors.md) (co-occurrence, PPMI, LSA), which cover every word in the corpus, capture relatedness, and need no lexicographers. Then [word2vec](word2vec.md) learns dense vectors directly. WordNet lives on as the sense inventory for [word sense disambiguation](../meaning/word-sense-disambiguation.md), in lemmatizers (NLTK's `WordNetLemmatizer` uses its *morphy*), and as an evaluation and retrofitting resource.

## Summary

| Approach | Meaning is… | Similarity | Strength | Weakness |
|---|---|---|---|---|
| Decompositional | a set of features | shared features | interpretable, compositional | no complete feature set |
| WordNet synsets | membership in a synonym set | same synset or not | clean synonymy, senses separated | yes/no only |
| Path-based | position in the is-a graph | short path, deep LCS | simple, no corpus needed | edges are not equal |
| Information content | position + corpus statistics | shared information | best agreement on similarity benchmarks | needs counts; nouns and verbs only |
| Overlap (Lesk, neighbours) | definitions / neighbours | shared words | works for any POS | sparse: most pairs share nothing |
| **Distributional (next post)** | context counts | cosine of vectors | full coverage, relatedness, automatic | needs lots of text; mixes senses |

## Code

=== "From scratch"

    ```python
    import math

    # A tiny hand-built is-a hierarchy (child -> parent), cut from WordNet's vehicle branch
    parent = {"vehicle": "entity", "wheeled_vehicle": "vehicle", "boat": "vehicle",
              "motor_vehicle": "wheeled_vehicle", "bicycle": "wheeled_vehicle",
              "car": "motor_vehicle", "truck": "motor_vehicle",
              "plant": "entity", "tree": "plant"}

    def path_to_root(s):
        out = [s]
        while s in parent:
            s = parent[s]; out.append(s)
        return out                                     # [s, parent, ..., entity]

    def depth(s):                                      # root has depth 1
        return len(path_to_root(s))

    def lcs(a, b):                                     # lowest common subsumer
        pa = path_to_root(a)
        return next(x for x in path_to_root(b) if x in pa)

    def path_len(a, b):                                # edges from a to b via the LCS
        c = lcs(a, b)
        return path_to_root(a).index(c) + path_to_root(b).index(c)

    def path_sim(a, b):
        return 1 / (1 + path_len(a, b))

    def wup(a, b):
        return 2 * depth(lcs(a, b)) / (depth(a) + depth(b))

    # Information content from (made-up) corpus counts: a concept's count includes its descendants
    counts = {"car": 50, "truck": 20, "bicycle": 15, "boat": 10, "tree": 40}
    total = sum(counts.values())
    def p(c):
        return sum(n for w, n in counts.items() if c in path_to_root(w)) / total
    def ic(c):
        return -math.log(p(c)) + 0.0                   # + 0.0 turns -0.0 into 0.0
    def resnik(a, b):
        return ic(lcs(a, b))
    def lin(a, b):
        return 2 * ic(lcs(a, b)) / (ic(a) + ic(b))

    for a, b in [("car", "truck"), ("car", "bicycle"), ("car", "boat"), ("car", "tree")]:
        print(f"{a:>4}-{b:<8} LCS={lcs(a, b):<15} path={path_sim(a, b):.3f} "
              f"wup={wup(a, b):.3f} resnik={resnik(a, b):.3f} lin={lin(a, b):.3f}")
    # car-truck    LCS=motor_vehicle   path=0.333 wup=0.800 resnik=0.657 lin=0.453
    # car-bicycle  LCS=wheeled_vehicle path=0.250 wup=0.667 resnik=0.463 lin=0.290
    # car-boat     LCS=vehicle         path=0.200 wup=0.500 resnik=0.351 lin=0.195
    # car-tree     LCS=entity          path=0.143 wup=0.250 resnik=0.000 lin=0.000
    ```

=== "NLTK (WordNet)"

    ```python
    from nltk.corpus import wordnet as wn, wordnet_ic
    # one-time: nltk.download("wordnet"); nltk.download("wordnet_ic")

    car = wn.synset("car.n.01")
    print(car.lemma_names(), "|", car.definition())
    print(" > ".join(s.name() for s in car.hypernym_paths()[0]))
    print([s.name() for s in car.part_meronyms()][:5])

    brown_ic = wordnet_ic.ic("ic-brown.dat")             # IC from Brown corpus counts
    for other in ["bicycle.n.01", "boat.n.01", "tree.n.01"]:
        o = wn.synset(other)
        print(other, round(car.path_similarity(o), 3), round(car.wup_similarity(o), 3),
              round(car.res_similarity(o, brown_ic), 3), round(car.lin_similarity(o, brown_ic), 3))
    # bicycle.n.01 0.2 0.727 6.452 0.766
    # boat.n.01 0.125 0.696 5.922 0.728
    # tree.n.01 0.071 0.381 1.532 0.2

    def word_sim(w1, w2, sim=lambda a, b: a.path_similarity(b)):
        """Word-level similarity = best score over all sense pairs."""
        scores = [sim(a, b) for a in wn.synsets(w1) for b in wn.synsets(w2)]
        return max((s for s in scores if s is not None), default=None)

    print(word_sim("coast", "shore"), word_sim("car", "tree"))     # 0.5 0.0833
    print([len(wn.synsets(w)) for w in ["bank", "selfie", "retweet"]])   # [18, 0, 0]
    ```

=== "PyTorch"

    ```python
    import torch

    # Retrofitting by gradient descent: pull vectors towards WordNet synonyms,
    # but keep them close to the original (corpus-learned) vectors.
    words = ["car", "automobile", "bicycle", "happy", "glad", "sad"]
    synonyms = [("car", "automobile"), ("happy", "glad")]          # from WordNet synsets
    ix = {w: i for i, w in enumerate(words)}

    torch.manual_seed(0)
    q_hat = torch.nn.functional.normalize(torch.randn(len(words), 8), dim=1)   # "original" vectors
    q = q_hat.clone().requires_grad_(True)
    opt = torch.optim.SGD([q], lr=0.1)
    pairs = torch.tensor([[ix[a], ix[b]] for a, b in synonyms])

    for step in range(200):
        stay = ((q - q_hat) ** 2).sum()                              # alpha * ||q_i - q_hat_i||^2
        pull = ((q[pairs[:, 0]] - q[pairs[:, 1]]) ** 2).sum()        # beta  * ||q_i - q_j||^2
        loss = stay + pull
        opt.zero_grad(); loss.backward(); opt.step()

    cos = torch.nn.functional.cosine_similarity
    for a, b in [("car", "automobile"), ("happy", "glad"), ("car", "bicycle")]:
        print(a, b, round(cos(q_hat[ix[a]], q_hat[ix[b]], dim=0).item(), 3),
              "->", round(cos(q[ix[a]], q[ix[b]], dim=0).item(), 3))
    # car automobile 0.312 -> 0.89     (synonyms pulled together)
    # happy glad 0.209 -> 0.864
    # car bicycle -0.137 -> -0.138     (no WordNet synonym link: unchanged)
    ```

=== "TensorFlow"

    ```python
    import tensorflow as tf

    words = ["car", "automobile", "bicycle", "happy", "glad", "sad"]
    synonyms = [("car", "automobile"), ("happy", "glad")]
    ix = {w: i for i, w in enumerate(words)}

    tf.random.set_seed(0)
    q_hat = tf.math.l2_normalize(tf.random.normal((len(words), 8)), axis=1)
    q = tf.Variable(q_hat)
    opt = tf.keras.optimizers.SGD(learning_rate=0.1)
    a_idx = [ix[a] for a, _ in synonyms]; b_idx = [ix[b] for _, b in synonyms]

    for step in range(200):
        with tf.GradientTape() as tape:
            stay = tf.reduce_sum((q - q_hat) ** 2)
            pull = tf.reduce_sum((tf.gather(q, a_idx) - tf.gather(q, b_idx)) ** 2)
            loss = stay + pull
        opt.apply_gradients([(tape.gradient(loss, q), q)])

    def cos(u, v):
        return float(tf.reduce_sum(tf.math.l2_normalize(u, 0) * tf.math.l2_normalize(v, 0)))

    for a, b in [("car", "automobile"), ("happy", "glad"), ("car", "bicycle")]:
        print(a, b, round(cos(q_hat[ix[a]], q_hat[ix[b]]), 3), "->", round(cos(q[ix[a]], q[ix[b]]), 3))
    # car automobile -0.085 -> 0.767
    # happy glad -0.091 -> 0.765
    # car bicycle -0.128 -> -0.245
    ```

## Exam-style questions

??? question "Q1. Name the three views of word meaning and give one weakness of each."
    **Decompositional** (features such as ±human, ±adult): no finite feature set covers a language. **Ontological / thesaurus-based** (WordNet relations): hand-built, incomplete, misses new words and relatedness. **Distributional** (context counts): needs large corpora, mixes all senses of a word in one vector, and treats antonyms (*hot / cold*) as similar because they share contexts.

??? question "Q2. Define synset, gloss, hypernym, hyponym, meronym, holonym, entailment and troponym, with one example each."
    Synset: set of synonyms for one sense, {car, auto, automobile}. Gloss: its definition, "a motor vehicle with four wheels…". Hypernym: more general, car → motor_vehicle. Hyponym: more specific, car → cab. Meronym: part, fender is a part of car. Holonym: whole, car has fender. Entailment (verbs): snore ⇒ sleep. Troponym (verbs): amble is a manner of walk.

??? question "Q3. pathlen(car, bicycle) = 4 and pathlen(car, boat) = 7 in WordNet, with maximum depth D = 19. Compute path similarity and Leacock–Chodorow for both."
    Path: 1/(1+4) = **0.200** and 1/(1+7) = **0.125**. LCH: −ln(5/38) = −ln(0.1316) = **2.028**, and −ln(8/38) = −ln(0.2105) = **1.558**.

??? question "Q4. depth(car) = 12, depth(boat) = 11 and their LCS vehicle has depth 8. Compute Wu–Palmer. Why can NLTK's answer for car–bicycle differ from the textbook formula?"
    \(2 \times 8 / (12 + 11) = 16/23 = 0.696\). For car–bicycle, *wheeled_vehicle* has two parents (*vehicle* and *container*), so depths and the chosen subsumer depend on the path taken. NLTK picks the subsumer by shortest depth and ends up with *vehicle*, giving 16/22 = 0.727 instead of 18/22 = 0.818.

??? question "Q5. IC(car) = 7.591, IC(bicycle) = 9.251, IC(wheeled_vehicle) = 6.452. Compute Resnik, Lin and Jiang–Conrath similarity."
    Resnik = IC(LCS) = **6.452**. Lin = 2 × 6.452 / (7.591 + 9.251) = 12.904 / 16.842 = **0.766**. JCN = 1 / (16.842 − 12.904) = 1 / 3.938 = **0.254**.

??? question "Q6. Why is IC(entity) = 0, and why does Resnik give the same score to every pair whose LCS is the same?"
    Every occurrence of every noun counts as an occurrence of *entity*, so P(entity) = 1 and −log 1 = 0. Resnik uses **only** IC(LCS); the specificity of the two words themselves is ignored. Lin and Jiang–Conrath add IC(c₁) and IC(c₂) to fix this.

??? question "Q7. What is the difference between similarity and relatedness? Which benchmark result in this post shows that WordNet measures only similarity?"
    Similar words can substitute for each other (*car – bicycle*); related words are merely associated (*cup – coffee*). On WordSim-353's relatedness pairs every WordNet measure has Spearman ρ ≈ 0 (−0.03 to 0.08), while word2vec reaches 0.66. On the similarity pairs WordNet reaches 0.59–0.64.

??? question "Q8. Using WordNet neighbour sets, |A| = 97, |B| = 76 and they share 71 words. Compute the Jaccard similarity. Why do most word pairs score 0 under this measure?"
    Union = 97 + 76 − 71 = 102, so J = 71/102 = **0.696** (car – automobile). Neighbour sets are small compared with the vocabulary and only overlap when the words share a synset or a direct parent, so merely similar pairs (*car – bicycle*: 1 shared) and related pairs (*cup – coffee*: 0 shared) get almost nothing.

??? question "Q9. Give four reasons the field moved from thesaurus-based to distributional representations."
    (1) **Coverage**: 37% of text8's frequent word types are missing from WordNet, including every new word (*selfie*, *retweet*, *blockchain*). (2) **Cost**: decades of expert labour per language. (3) **No relatedness or nuance**: ρ ≈ 0 on relatedness; *good = proficient* in every context. (4) **Static**: can't follow new words and senses. Distributional vectors are learned automatically from any corpus and update by retraining.

## Further learning

<a class="video-card" href="https://www.youtube.com/watch?v=oVmwxtCoUJw">
  <img src="https://img.youtube.com/vi/oVmwxtCoUJw/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LLMs | Introduction to Natural Language Processing | Lec 2</span>
    <span class="video-card__meta">LCS2, IIT Delhi (Prof. Tanmoy Chakraborty) · YouTube</span>
    <span class="video-card__text">Its semantics segment introduces the three views used here: decompositional (boy/girl/man/woman features), ontological (WordNet relations and neighbour overlap) and distributional (co-occurrence counts). This post extends the middle one into the full family of similarity measures.</span>
  </span>
</a>

## References

1. Jurafsky & Martin. *Speech and Language Processing* (3rd ed. draft), "Word Senses and WordNet" and "Vector Semantics and Embeddings". <https://web.stanford.edu/~jurafsky/slp3/>
2. Miller, G. A. (1995). *WordNet: A Lexical Database for English.* Communications of the ACM 38(11).
3. Fellbaum, C. (ed.) (1998). *WordNet: An Electronic Lexical Database.* MIT Press.
4. Katz, J. & Fodor, J. (1963). *The Structure of a Semantic Theory.* Language 39(2).
5. Leacock, C. & Chodorow, M. (1998). *Combining local context and WordNet similarity for word sense identification.* In Fellbaum (ed.), WordNet.
6. Wu, Z. & Palmer, M. (1994). *Verb semantics and lexical selection.* ACL.
7. Resnik, P. (1995). *Using information content to evaluate semantic similarity in a taxonomy.* IJCAI.
8. Jiang, J. & Conrath, D. (1997). *Semantic similarity based on corpus statistics and lexical taxonomy.* ROCLING.
9. Lin, D. (1998). *An information-theoretic definition of similarity.* ICML.
10. Lesk, M. (1986). *Automatic sense disambiguation using machine readable dictionaries.* SIGDOC. Banerjee, S. & Pedersen, T. (2003). *Extended gloss overlaps as a measure of semantic relatedness.* IJCAI.
11. Budanitsky, A. & Hirst, G. (2006). *Evaluating WordNet-based measures of lexical semantic relatedness.* Computational Linguistics 32(1).
12. Rubenstein, H. & Goodenough, J. (1965). *Contextual correlates of synonymy* (RG-65). Finkelstein, L. et al. (2002). *Placing search in context* (WordSim-353). Agirre, E. et al. (2009). *A study on similarity and relatedness using distributional and WordNet-based approaches* (the sim/rel split). Hill, F., Reichart, R. & Korhonen, A. (2015). *SimLex-999.* Computational Linguistics 41(4).
13. Faruqui, M. et al. (2015). *Retrofitting Word Vectors to Semantic Lexicons.* NAACL. <https://arxiv.org/abs/1411.4166>
14. Bhattacharyya, P. (2010). *IndoWordNet.* LREC.
15. NLTK WordNet interface. <https://www.nltk.org/howto/wordnet.html>
16. LCS2 (IIT Delhi). *Large Language Models* course, lecture 2. <https://lcs2-iitd.github.io/ELL881-AIL821-2401/>
