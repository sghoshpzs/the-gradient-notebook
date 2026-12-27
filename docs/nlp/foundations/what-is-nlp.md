---
title: "What is NLP? Ambiguity, Layers & Tasks"
status: deep
description: "What natural language processing is and why it is hard: ambiguity at every level, the layers of language from words to discourse, and the main NLP tasks."
---

<span class="def">**Natural Language Processing (NLP)** is the part of AI that lets computers read, understand and produce human language.</span> This first post of the NLP path explains **why** that is hard and **how** the field breaks the problem down, before later posts build the models. It covers:

- why ambiguity makes language hard, at every level, with real counts
- the **layers** of NLP, from word structure to dialogue
- the standard **tasks** used to build and evaluate NLP systems, LLMs included

!!! abstract "Syllabus"
    **Speech & NLP, Unit 1 — Lexical Processing:** What is NLP. **LLMs, Unit 1:** introduction to NLP (lecture 2 of the LCS2 course).

    **Prerequisites:** none. Familiarity with trees and basic probability helps for the parsing and tagging examples.

!!! info "The experiments on this page"
    Part-of-speech statistics come from the **Brown corpus** (1.16 million tagged words, via NLTK). Parse counts come from a small context-free grammar run through NLTK's chart parser and a from-scratch CKY counter. The neural taggers in the Code section were trained on 10,000 Brown sentences and tested on 2,000 others.

## A headline that breaks a parser

In July 2024, after Donald Trump survived an assassination attempt, a news headline read:

> **Donald Trumps Death**

Most readers first parse it as *"Donald Trump's death"* and think a word is missing. It is a correct sentence: *trumps* is a **verb** (to beat, as in a trump card). Donald **trumps** death. One word, two parts of speech, two opposite meanings.

Humans resolve this in a second, using world knowledge (he survived). A computer sees only a string of characters. That gap is what NLP is about.

<figure markdown="span" class="slide-fig">
  ![Times of India headline Donald Trumps Death](img/slides/c2-headline.webp){ width="560" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> An ambiguous headline: is trumps a verb or a name? <span class="slide-src">LCS2 Lecture 2, slide 3 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

## What is NLP?

<span class="def">A **natural language** is one that evolved among people, with grammar described **after** the fact: English, Hindi, Bengali.</span> <span class="def">A **formal language** (Python, C++, SQL) is designed the other way round: the grammar comes first and every program has exactly one meaning.</span> Natural languages are full of ambiguity, exceptions and change. Formal ones are not.

NLP sits where three fields meet:

| Field | What it contributes |
|---|---|
| **Computer science** | algorithms, data structures, efficient parsing and search |
| **Linguistics** | what the units are (morphemes, phrases), how sentences are structured, how meaning works |
| **Artificial intelligence / ML** | learning those structures from data instead of writing every rule by hand |

The field has two halves:

| | **Natural Language Understanding (NLU)** | **Natural Language Generation (NLG)** |
|---|---|---|
| Direction | text → structure or meaning | meaning or data → text |
| Examples | POS tagging, parsing, sentiment analysis, question answering | translation output, summarization, chatbot replies |

Language models like GPT do both: they understand a prompt and generate a reply.

### How NLP evolved

```mermaid
flowchart TD
    T["Turing test 1950<br/>Shannon's guessing game 1951"] -- "no way yet to<br/>describe grammar" --> R["Rules & grammars<br/>Chomsky 1957 · Georgetown MT 1954"]
    R -- "rules are brittle and<br/>can't rank ambiguous readings" --> S["Statistical NLP 1990s<br/>n-grams · HMM · CRF"]
    S -- "hand-made features,<br/>sparse counts" --> N["Neural NLP 2013–<br/>word2vec · RNN · LSTM"]
    N -- "sequential, one model<br/>per task" --> L["<span style='color:#fff'>Transformers & LLMs<br/>2017–</span>"]
    style L fill:#3c5ac8
```

- **1950:** Alan Turing's *Computing Machinery and Intelligence* proposes the **imitation game** (Turing test): a judge chats with a hidden human and a hidden machine. If the judge can't tell which is which, the machine passes. Language is the test of intelligence.
- **1954:** the **Georgetown–IBM experiment** translated about 60 Russian sentences into English with 6 grammar rules and a 250-word dictionary. Its authors predicted machine translation would be solved within a few years. It still isn't.
- **1957:** Noam Chomsky's *Syntactic Structures* introduces generative grammar. Chomsky is often called the father of modern linguistics, and his grammar hierarchy (and **Chomsky normal form**, used by the CKY parser below) is still taught.
- **1990s →:** probabilistic models learned from corpora replace hand-written rules: [n-gram models](../language-models/ngram-language-models.md), HMM taggers, statistical MT.
- **2013 →:** neural networks learn representations: [word2vec](../embeddings/word2vec.md), [RNNs](../sequence/rnn.md), then the [Transformer](../transformers/transformer.md) and LLMs.

## Why is NLP hard?

!!! question "Why needed?"
    Every later post is a tool against one of these difficulties. Knowing which difficulty a method attacks is the fastest way to understand it.

| Difficulty | Example | What it breaks |
|---|---|---|
| **Ambiguity** (Part 1 below) | *I saw a girl with a telescope* | every layer, from words to dialogue |
| **Non-standard language** | *LOL*, *gr8*, *u r late*, code-mixed *kal milte hain, ok?* | dictionaries, taggers trained on news text |
| **Segmentation** | *the New York-New Haven Railroad*, `#GreatDay` | splitting on spaces or punctuation |
| **Idioms and multi-word expressions** | *hot dog*, *kick the bucket*, *look up* | word-by-word meaning |
| **Neologisms** | *unfriend*, *retweet*, *selfie* | any fixed vocabulary ([WordNet has none of these](../embeddings/thesaurus-wordnet.md)) |
| **World knowledge** | *Virat Kohli was **on fire** last night* (he played brilliantly; nothing burned) | literal interpretation |
| **Tricky named entities** | *Let It Be was recorded in 1969* (one song title, three ordinary words) | tokenizers, taggers |
| **Diversity** | about 7,000 living languages; India's 2011 Census recorded 19,569 raw "mother tongue" names, grouped into 121 languages | one model per language |

<figure markdown="span" class="slide-fig">
  ![Why natural language understanding is difficult](img/slides/c2-why-hard.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> More reasons: non-standard English, segmentation, idioms, neologisms, world knowledge, tricky entity names. <span class="slide-src">LCS2 Lecture 2, slide 40 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

## Part 1 — Ambiguity at every level { .part }

### 1. Lexical ambiguity: one word, many meanings

!!! question "Why needed?"
    Before structure or context, the dictionary itself is ambiguous. Every later step inherits this.

- *bank*: river side or financial institution (WordNet lists **18** senses).
- *Mary had a little lamb*: she owned one, or she **ate** some.
- *Buffalo*: a city, an animal, and a verb meaning *to bully*.

!!! example "A grammatical sentence of eight identical words"
    > Buffalo buffalo Buffalo buffalo buffalo buffalo Buffalo buffalo.

    Read it as: *(Bison from Buffalo) [that (bison from Buffalo) bully] bully (bison from Buffalo).* Capitals mark the city. With a small grammar (city + animal = noun phrase, noun phrase + verb = relative clause), NLTK's chart parser finds **2** complete parse trees for it, one of them the reading above.

### 2. Part-of-speech ambiguity: one word, many roles

!!! question "Why needed?"
    "Just look the word up in a list of tags" fails, because the same word plays different grammatical roles in different sentences.

| Sentence | *park* is a… | NLTK tagger output |
|---|---|---|
| He went to the **park** in a car. | noun | `park/NN` ✓ |
| They went to **park** the car in the shed. | verb | `park/VB` ✓ |

**How often does this happen?** Counting every word in the Brown corpus with the 12 universal tags:

!!! example "POS ambiguity in the Brown corpus (1,161,192 tokens, 49,815 word types)"
    | | Unambiguous (always one tag) | Ambiguous (2+ tags) |
    |---|---|---|
    | Word **types** | 93.2% | **6.8%** |
    | Word **tokens** (running text) | 44.3% | **55.7%** |

    Only 6.8% of distinct words are ambiguous, but they are the **common** ones, so more than half of running text needs a decision. Examples: *that* is ADP 6,467 times, DET 2,272, PRON 1,798; *back* is ADV 734, NOUN 178, ADJ 29, VERB 25; *down* is a particle 696 times and a preposition 192.

The answer also depends on how fine the tag set is:

| Tag set | Tags | Used by |
|---|---|---|
| Universal POS (Petrov et al.) | 12 | multilingual tools, Universal Dependencies |
| **Penn Treebank** | **45** | most English parsers (NN, NNS, VBD, PRP, DT, …) |
| Brown corpus | 87 base tags | the Brown corpus (1960s) |
| CLAWS C7 | 146 | British National Corpus |

With the full Brown tags (472 distinct labels once compound and title tags are counted) **84%** of tokens are ambiguous.

!!! warning "An honest failure"
    *Time flies like an arrow* has several readings. NLTK's tagger chose `Time/NNP flies/NNS like/IN`, i.e. *"Time-flies (a kind of fly) are fond of an arrow"*, not the intended *time/NN flies/VBZ*. Statistics picks the reading most like its training data, not the one that makes sense.

<figure markdown="span" class="slide-fig">
  ![POS tags for park as noun and verb](img/slides/c2-pos.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> POS ambiguity: park is a noun in one sentence and a verb in the other. <span class="slide-src">LCS2 Lecture 2, slide 53 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

### 3. Structural ambiguity: one sentence, many trees

!!! question "Why needed?"
    Even with every tag right, words can be **grouped** in more than one way, and the grouping decides the meaning.

> *I saw a girl with a telescope.*

| Reading | Who has the telescope? | Bracketing |
|---|---|---|
| **VP attachment** | I do (I looked through it) | I [saw [a girl] [with a telescope]] |
| **NP attachment** | the girl does | I [saw [a girl [with a telescope]]] |

The same syntax is **not** ambiguous with other nouns: *I saw a girl with a **bicycle*** (you can't see through a bicycle, so the girl has it), *I saw a **bus** with a telescope* (a bus doesn't hold telescopes, so I do). Syntax alone can't decide. **Semantics** and world knowledge must.

Each added prepositional phrase can attach to any noun or verb before it, so the number of trees explodes:

<figure markdown="span">
  ![Number of parse trees grows with each prepositional phrase](img/pp-attachment.svg){ width="600" }
  <figcaption>Parse trees for "I saw a girl with a telescope on the hill in the park with a bicycle in a week", adding one prepositional phrase at a time, counted with NLTK's chart parser. The counts 1, 2, 5, 14, 42, 132 are the Catalan numbers: five phrases already give 132 trees.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Two parse trees for I saw a girl with a telescope](img/slides/c2-parse-trees.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> The two parse trees of I saw a girl with a telescope. <span class="slide-src">LCS2 Lecture 2, slide 61 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

\[
C_n = \frac{1}{n+1}\binom{2n}{n} = \frac{(2n)!}{(n+1)!\,n!},
\qquad C_1 = 1,\ C_2 = 2,\ C_3 = 5,\ C_4 = 14,\ C_5 = 42,\ C_6 = 132
\]

With \(k\) prepositional phrases after the object there are \(C_{k+1}\) trees. Listing them all is hopeless for long sentences, which is why parsers use **dynamic programming** (CKY, see [Constituency Parsing](../structure/constituency-parsing.md)) and **probabilities** to pick the best tree.

<figure markdown="span" class="slide-fig">
  ![I saw a girl with a telescope: who had the telescope?](img/slides/c2-telescope.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> I saw a girl with a telescope: who had the telescope? <span class="slide-src">LCS2 Lecture 2, slide 20 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

### 4. Semantic ambiguity: same structure, different roles

> *I ate rice with a **spoon**.* · *I ate rice with **curd**.* · *I ate rice with **Rahul**.*

All three have the same syntax, but *with* means three different things:

| Sentence | Role of the *with*-phrase |
|---|---|
| … with a spoon | **instrument** (what I ate with) |
| … with curd | **accompaniment** (food eaten together with the rice) |
| … with Rahul | **companion** (who I ate with) |

<span class="def">Labelling such roles is the task of **semantic role labelling** (Part 3).</span>

### 5. Punctuation and segmentation ambiguity

| Text | Meaning |
|---|---|
| *Let's eat, Grandma.* | an invitation to Grandma |
| *Let's eat Grandma.* | a very different plan |
| *A woman, without her man, is nothing.* | |
| *A woman: without her, man is nothing.* | the same words, the opposite claim |

Splitting text into units is ambiguous too. Real tokenizer output (NLTK):

| Input | `str.split()` | Penn Treebank `word_tokenize` |
|---|---|---|
| `Visit https://www.iitd.ac.in/ today.` | …, `today.` | `https`, `:`, `//www.iitd.ac.in/`, `today`, `.` (URL broken) |
| `What a #GreatDay with Dr. Rao!` | `Rao!` | `#`, `GreatDay` (hashtag broken), `Dr.` kept |
| `New York-New Haven Railroad cost $1,234.50` | `York-New` | `York-New`, `$`, `1,234.50` |
| `Don't eat the hot dog, LOL :)` | `Don't`, `dog,` | `Do`, `n't`, `:`, `)` (emoticon broken) |

A tweet-aware tokenizer keeps `#GreatDay`, `:)` and the URL whole. [Text Normalization](text-normalization.md) covers these choices in depth.

<figure markdown="span" class="slide-fig">
  ![Let's eat Grandma vs Let's eat, Grandma](img/slides/c2-punctuation.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Punctuation changes meaning. <span class="slide-src">LCS2 Lecture 2, slide 33 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

### 6. Pragmatic and discourse ambiguity

| Utterance | Literal meaning | Intended meaning |
|---|---|---|
| *Can you pass the water bottle?* | a question about your ability | a polite **request**: just pass it (answering "Yes, I can" and doing nothing is wrong) |
| *Do you know what time it is?* (to a latecomer) | a question about the clock | **you are late** |

And across sentences:

> *John showed Bob his Toyota yesterday. It is similar to the one he bought five years ago. That was really nice, but he likes this one even better.*

Whose Toyota is it, *his* = John or Bob? Does *that* refer to the new Toyota or the old one? Who likes it better? <span class="def">Resolving such references is **coreference resolution**, and it gets harder as the context grows.</span>

## Part 2 — The layers of NLP { .part }

!!! question "Why needed?"
    Ambiguity appears at every level, so classical NLP splits language into **layers** and solves each with its own tools. Even end-to-end neural models are evaluated layer by layer.

```mermaid
flowchart BT
    M["1. Morphology<br/>word structure: un · happi · ness"] --> SY["2. Syntax<br/>POS tagging · chunking · parsing"]
    SY --> SE["3. Semantics<br/>meaning of words and sentences"]
    SE --> PR["4. Pragmatics<br/>meaning in context, intention"]
    PR --> DI["<span style='color:#fff'>5. Discourse<br/>meaning across sentences and turns</span>"]
    style DI fill:#3c5ac8
```

Going **up** the ladder, problems get harder and connect more to the world outside the text. Morphology and syntax deal with the **surface form**. Semantics, pragmatics and discourse need **context and world knowledge**. (Phonology, the sound system, sits below morphology for speech, which is out of scope for this site.)

| Layer | Question | Unit | Classic tools | Post |
|---|---|---|---|---|
| Morphology | How are words built? | morpheme | finite-state transducers, stemmers, lemmatizers | [Text Normalization](text-normalization.md) |
| Syntax | How do words combine? | phrase, tree | HMM / CRF taggers, CFG + CKY parsers | [Constituency Parsing](../structure/constituency-parsing.md) |
| Semantics | What does it mean? | sense, predicate | WordNet, word vectors, role labelling | [WordNet](../embeddings/thesaurus-wordnet.md), [WSD](../meaning/word-sense-disambiguation.md) |
| Pragmatics | What does the speaker intend? | utterance | dialogue acts, context models | — |
| Discourse | How do sentences connect? | text, dialogue | coreference, discourse relations | — |

<figure markdown="span" class="slide-fig">
  ![NLP layers from morphology to pragmatics](img/slides/c2-layers.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> NLP happens in layers, from morphology up to pragmatics and discourse. <span class="slide-src">LCS2 Lecture 2, slide 42 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

### The NLP trinity: language × task × algorithm

Every NLP system is one point in a three-dimensional space:

| Axis | Examples |
|---|---|
| **Language** | English, Hindi, Marathi, French, Bengali, … |
| **Task** | morphology, POS tagging, parsing, semantic role labelling, … |
| **Algorithm** | HMM, MEMM, CRF, deep neural networks, LLMs |

Classical NLP built one model per (language, task) cell. Multilingual LLMs try to cover the whole cube with one model.

<figure markdown="span" class="slide-fig">
  ![The NLP trinity: problem, language, algorithm](img/slides/c2-trinity.webp){ width="560" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> The NLP trinity: problem × language × algorithm. <span class="slide-src">LCS2 Lecture 2, slide 43 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

### 7. Morphology: the structure of words

<span class="def">**Morphology** studies how words are built from **morphemes**, the smallest units that carry meaning: roots, prefixes, suffixes (and, in some languages, infixes and circumfixes).</span> A morphological analyser maps

\[
\textit{independently} \;\rightarrow\; \textit{in} + \textit{depend} + \textit{ent} + \textit{ly}
\]

(prefix *in-* "not", root *depend*, suffix *-ent* making an adjective, suffix *-ly* making an adverb). Such analysers are typically built as **finite-state automata/transducers** with rules for each affix.

Languages differ greatly in how much they pack into a word:

| | Morphologically **poor** (analytic) | Morphologically **rich** |
|---|---|---|
| Languages | English, Chinese | Hindi, Bengali, Turkish, Finnish, Hungarian |
| *I/you/he/she will go* | **will go** for every subject | Hindi: मैं जाऊँगा (*I, male*), मैं जाऊँगी (*I, female*), तुम जाओगे (*you*), वह जाएगा (*he*), वह जाएगी (*she*) |
| Consequence | few forms per word | the verb itself marks person, number and **gender**, so one lemma has many forms and vocabularies grow much faster |

Two practical ways to undo morphology are **stemming** (chop suffixes by rule; fast, no dictionary, may give non-words like *gener*) and **lemmatization** (look up the dictionary form; slower, needs a lexicon). Why still use stemming? It is fast and needs no dictionary, and it maps forms of the same word to the **same** stem consistently, which is all a search engine needs. Details, algorithms and errors: [Text Normalization](text-normalization.md).

### 8. Syntax: POS tagging, chunking, parsing

<span class="def">**Syntax** is about how words combine into sentences.</span> It is done in three steps:

1. **POS tagging**: one tag per word (Part 1 §2).
2. **Chunking** (shallow parsing): group words into non-overlapping phrases.
3. **Parsing**: build the full tree.

!!! example "Chunking"
    | [He] | [went] | [to] | [the Indian city Mumbai] |
    |---|---|---|---|
    | NP | VP | PP | NP |

    A harder one, a headline about Mumbai's pedestrian signals switching to female figures:

    > *Mumbai green-light women icons on traffic signals earn global praise*

    A reader may first take *green-light* as the verb (*Mumbai approves…*). The main verb is actually *earn*, so the first chunk is one long noun phrase: [NP *Mumbai green-light women icons*] [PP *on*] [NP *traffic signals*] [VP *earn*] [NP *global praise*].

!!! example "Parsing *He eats a mango*"
    Tags: He/PRP eats/VBZ a/DT mango/NN. The parser combines DT + NN → NP, VBZ + NP → VP, NP + VP → S:

    ```text
    (S (NP (PRP He))
       (VP (VBZ eats)
           (NP (DT a) (NN mango))))
    ```

    For *I saw a girl with a telescope* the parser must choose between the two trees of Part 1 §3; the Code section prints both.

### 9. Semantics: three views of meaning

<span class="def">**Semantics** is about the meaning of words and how they combine into the meaning of phrases and sentences.</span> There are three classic views, each with its own post:

| View | Meaning is… | Example | Post |
|---|---|---|---|
| **Decompositional** | a bundle of features | *boy* = +human −female −adult | [WordNet & Word Similarity](../embeddings/thesaurus-wordnet.md) |
| **Ontological** | a node in a network of relations | *car* is-a *motor vehicle*, has-part *bumper* (WordNet) | [WordNet & Word Similarity](../embeddings/thesaurus-wordnet.md) |
| **Distributional** | the contexts a word appears in | *dog* and *cat* both co-occur with *pet, owner, run* | [Sparse Vectors](../embeddings/sparse-vectors.md), [Word2Vec](../embeddings/word2vec.md) |

The distributional view, learned from raw text, is the premise of every modern embedding and of LLMs.

<figure markdown="span" class="slide-fig">
  ![Decompositional semantics: boy, girl, man, woman as features](img/slides/c2-decompositional.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Decompositional semantics: meaning as features such as ±human, ±female, ±adult. <span class="slide-src">LCS2 Lecture 2, slide 65 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

### 10. Pragmatics and discourse

<span class="def">**Pragmatics** is "the negotiation of meaning between speaker and listener": what the speaker **intends**, given context, tone and shared knowledge (the *water bottle* request above).</span> **Discourse** looks at meaning across sentences and dialogue turns: references (*he, it, that*), and relations such as explanation, contrast and elaboration.

These are the hardest layers. Even chat LLMs show it: switch topic abruptly inside one conversation and a model may interpret an acronym in the old context (*NLP* read as "neuro-linguistic programming" instead of "natural language processing"). Search for *NLP* and you will find more than a dozen expansions.

## Part 3 — NLP tasks { .part }

!!! question "Why needed?"
    Tasks turn "understanding language" into something measurable. They are how models, LLMs included, are trained and compared.

| Task | Input → output | Example |
|---|---|---|
| **Part-of-speech tagging** | sentence → tag per word | park/VB the/DT car/NN |
| **Named entity recognition** | sentence → typed spans | [Infosys]ORG was founded in [Pune]LOC in [1981]DATE |
| **Semantic role labelling** | sentence + roles → role per phrase | [John]agent drove [Mary]patient from [Delhi]source to [Pune]destination in [his car]instrument |
| **Textual entailment** | premise + hypothesis → entail / contradict / neutral | *Ram hit Shyam with a hockey stick yesterday* ⇒ *Shyam got hurt* (entails); *Shyam did not get hurt* (contradicts); *Shyam scored his first goal* (neutral) |
| **Coreference resolution** | text → clusters of mentions | {John, he}, {his Toyota, it} |
| **Information extraction & relation extraction** | text → structured records | a hotel-booking email → calendar entry; (Sundar Pichai, CEO-of, Google) |
| **Word sense disambiguation** | word in context → sense | *bank* in *the river bank* → bank.n.01 |
| **Sentiment & emotion analysis** | text → positive / negative / neutral, or happy, sad, … | *the battery dies by noon* → negative |
| **Machine translation** | sentence in L1 → sentence in L2 | English ↔ Hindi |
| **Summarization** | long text → short text | extractive (copy key sentences), abstractive (rewrite), aspect-based (only about *battery life*), extreme (one-line TL;DR) |
| **Question answering** | question (+ documents) → answer | factoid (*Who is the President of India?*), list (*Which islands belong to India?*), descriptive (*Why did the Mughal empire decline?*, hardest to evaluate) |
| **Dialogue systems** | conversation → next turn | chatbots, assistants |

!!! warning "Tasks expose bias"
    Machine translation shows that models learn the statistics of their training text, biases included. Older systems translated the gender-neutral Hindi *वह डॉक्टर है* (*vah doctor hai*, "that person is a doctor") into English as *He is a doctor*, even when the source sentence was about a woman. Fluent output is not the same as correct output.

!!! failure "Drawback of the layered view"
    A classical pipeline (tokenize → tag → parse → semantic analysis) needs a separate model, a separate annotated corpus and separate rules for each layer **and each language**, and errors made early (a wrong tag) cascade into every later layer. Hand-written rules also can't keep up with new words and usage.

!!! success "What came next"
    Start at the bottom and make each step learnable. The very first step is deciding what the **units** are: [Text Normalization](text-normalization.md) (tokenization, stemming, lemmatization). Then units become probabilities ([n-gram language models](../language-models/ngram-language-models.md)) and vectors ([WordNet](../embeddings/thesaurus-wordnet.md) → [sparse vectors](../embeddings/sparse-vectors.md) → [word2vec](../embeddings/word2vec.md)). Eventually one neural network, trained to predict the next token, learns all the layers at once.

## Code

=== "From scratch"

    ```python
    from collections import defaultdict

    # CKY parse counting for a small grammar in Chomsky Normal Form
    grammar = {                      # A -> B C
        ("NP", "VP"): ["S"], ("Det", "N"): ["NP"], ("NP", "PP"): ["NP"],
        ("V", "NP"): ["VP"], ("VP", "PP"): ["VP"], ("P", "NP"): ["PP"],
    }
    lexicon = {"I": ["NP"], "saw": ["V"], "a": ["Det"], "the": ["Det"],
               "girl": ["N"], "telescope": ["N"], "hill": ["N"], "park": ["N"],
               "with": ["P"], "on": ["P"], "in": ["P"]}

    def count_parses(words):
        n = len(words)
        chart = defaultdict(lambda: defaultdict(int))     # chart[(i, j)][A] = number of trees
        for i, w in enumerate(words):
            for A in lexicon[w]:
                chart[(i, i + 1)][A] += 1
        for span in range(2, n + 1):
            for i in range(n - span + 1):
                j = i + span
                for k in range(i + 1, j):
                    for B, nb in chart[(i, k)].items():
                        for C, nc in chart[(k, j)].items():
                            for A in grammar.get((B, C), []):
                                chart[(i, j)][A] += nb * nc
        return chart[(0, n)]["S"]

    s = "I saw a girl"
    for pp in ["", " with a telescope", " on the hill", " in the park"]:
        s += pp
        print(count_parses(s.split()), "|", s)
    # 1 | I saw a girl
    # 2 | I saw a girl with a telescope
    # 5 | I saw a girl with a telescope on the hill
    # 14 | I saw a girl with a telescope on the hill in the park
    ```

=== "NLTK"

    ```python
    import nltk
    from nltk.tokenize import TweetTokenizer
    # one-time: nltk.download(["punkt_tab", "averaged_perceptron_tagger_eng", "brown", "universal_tagset"])

    # 1. Tokenization: whitespace vs Penn Treebank vs a tweet-aware tokenizer
    s = "What a #GreatDay with Dr. Rao! LOL :) https://t.co/x1"
    print(s.split())
    print(nltk.word_tokenize(s))            # '#', 'GreatDay', ':', ')', 'https', ':', '//t.co/x1'
    print(TweetTokenizer().tokenize(s))     # '#GreatDay', ':)', 'https://t.co/x1' kept whole

    # 2. POS ambiguity: same word, different tag
    for sent in ["He went to the park in a car.", "They went to park the car in the shed."]:
        print(nltk.pos_tag(nltk.word_tokenize(sent)))       # park/NN, then park/VB

    # 3. How ambiguous is English? (Brown corpus, 12 universal tags)
    from collections import defaultdict, Counter
    tags = defaultdict(Counter)
    for w, t in nltk.corpus.brown.tagged_words(tagset="universal"):
        tags[w.lower()][t] += 1
    amb = [w for w in tags if len(tags[w]) > 1]
    tokens = sum(sum(c.values()) for c in tags.values())
    print(f"ambiguous types {len(amb) / len(tags):.3f}, "
          f"ambiguous tokens {sum(sum(tags[w].values()) for w in amb) / tokens:.3f}")   # 0.068, 0.557

    # 4. Attachment ambiguity: two parse trees
    g = nltk.CFG.fromstring("""
    S -> NP VP
    NP -> Det N | NP PP | 'I'
    VP -> V NP | VP PP
    PP -> P NP
    Det -> 'a'
    N -> 'girl' | 'telescope'
    V -> 'saw'
    P -> 'with'
    """)
    for tree in nltk.ChartParser(g).parse("I saw a girl with a telescope".split()):
        tree.pretty_print()
    ```

=== "PyTorch"

    ```python
    import torch, torch.nn as nn
    from nltk.corpus import brown
    from collections import Counter

    sents = brown.tagged_sents(tagset="universal")[:12000]
    train, test = sents[:10000], sents[10000:]
    words = Counter(w.lower() for s in train for w, _ in s)
    w2i = {w: i + 2 for i, w in enumerate(w for w, c in words.items() if c >= 2)}  # 0 = pad, 1 = unk
    tags = sorted({t for s in train for _, t in s}); t2i = {t: i for i, t in enumerate(tags)}

    def encode(batch):
        L = max(len(s) for s in batch)
        X = torch.zeros(len(batch), L, dtype=torch.long); Y = torch.full((len(batch), L), -100)
        for b, s in enumerate(batch):
            for i, (w, t) in enumerate(s):
                X[b, i] = w2i.get(w.lower(), 1); Y[b, i] = t2i[t]
        return X, Y

    class Tagger(nn.Module):                     # tokens -> embedding -> BiLSTM -> tag scores
        def __init__(self, V, T, d=64, h=64):
            super().__init__()
            self.emb = nn.Embedding(V, d, padding_idx=0)
            self.lstm = nn.LSTM(d, h, batch_first=True, bidirectional=True)
            self.out = nn.Linear(2 * h, T)
        def forward(self, x):
            return self.out(self.lstm(self.emb(x))[0])

    torch.manual_seed(0)
    model = Tagger(len(w2i) + 2, len(tags)); opt = torch.optim.Adam(model.parameters(), 1e-3)
    for epoch in range(8):
        for i in range(0, len(train), 32):
            X, Y = encode(train[i:i + 32])
            loss = nn.functional.cross_entropy(model(X).reshape(-1, len(tags)), Y.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()

    X, Y = encode(test)
    pred = model(X).argmax(-1); mask = Y != -100
    print(f"test accuracy {(pred[mask] == Y[mask]).float().mean():.3f}")      # 0.940
    x, _ = encode([[("They", "X"), ("went", "X"), ("to", "X"), ("park", "X"), ("the", "X"), ("car", "X")]])
    print([tags[i] for i in model(x).argmax(-1)[0]])   # ['PRON', 'VERB', 'PRT', 'VERB', 'DET', 'NOUN']
    ```

=== "TensorFlow"

    ```python
    import numpy as np, tensorflow as tf
    from nltk.corpus import brown
    from collections import Counter

    sents = brown.tagged_sents(tagset="universal")[:12000]
    train, test = sents[:10000], sents[10000:]
    words = Counter(w.lower() for s in train for w, _ in s)
    w2i = {w: i + 2 for i, w in enumerate(w for w, c in words.items() if c >= 2)}  # 0 = pad, 1 = unk
    tags = sorted({t for s in train for _, t in s}); t2i = {t: i + 1 for i, t in enumerate(tags)}  # 0 = pad

    def encode(data, L=60):
        X = np.zeros((len(data), L), "int32"); Y = np.zeros((len(data), L), "int32")
        for b, s in enumerate(data):
            for i, (w, t) in enumerate(s[:L]):
                X[b, i] = w2i.get(w.lower(), 1); Y[b, i] = t2i[t]
        return X, Y

    tf.random.set_seed(0)
    model = tf.keras.Sequential([
        tf.keras.layers.Embedding(len(w2i) + 2, 64, mask_zero=True),
        tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(64, return_sequences=True)),
        tf.keras.layers.Dense(len(tags) + 1),
    ])
    model.compile("adam", tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    Xtr, Ytr = encode(train); Xte, Yte = encode(test)
    model.fit(Xtr, Ytr, batch_size=32, epochs=8, verbose=0)

    pred = model.predict(Xte, verbose=0).argmax(-1); mask = Yte > 0
    print(f"test accuracy {(pred[mask] == Yte[mask]).mean():.3f}")          # 0.946
    ```

The neural taggers reach **94.0%** (PyTorch) and **94.6%** (TensorFlow) on 2,000 held-out Brown sentences. A trivial baseline that gives each word its most frequent training tag already scores **92.4%**, because most tokens are easy. The hard cases are exactly the 55.7% of ambiguous tokens and the unknown words.

## Exam-style questions

??? question "Q1. Distinguish natural and formal languages, and NLU and NLG, with an example of each."
    Natural languages (Hindi, English) evolved first and were described by grammar later, so they are ambiguous and change over time. Formal languages (Python, SQL) are defined by their grammar first, and every valid program has one meaning. NLU maps text to structure or meaning (sentiment analysis, parsing). NLG maps meaning or data to text (summarization, chatbot replies). LLMs do both.

??? question "Q2. Give one example each of lexical, part-of-speech, structural, semantic and pragmatic ambiguity."
    Lexical: *bank* (river vs money). POS: *park* noun vs verb; *Donald Trumps Death*. Structural: *I saw a girl with a telescope* (VP vs NP attachment). Semantic: *I ate rice with a spoon / curd / Rahul* (instrument, accompaniment, companion). Pragmatic: *Can you pass the water bottle?* (request, not a question about ability).

??? question "Q3. In the Brown corpus only 6.8% of word types are POS-ambiguous, yet 55.7% of tokens are. Explain the difference."
    Types are counted once each; tokens are counted every time they occur. Ambiguous words are mostly **frequent function words** (*that, to, back, down, like*), each occurring thousands of times, while the huge tail of rare words (names, technical terms) usually has one tag. So a small share of types covers more than half of running text.

??? question "Q4. How many parse trees does 'I saw a girl with a telescope on the hill in the park' have under the grammar in this post? Show the formula."
    Three prepositional phrases after the object give \(C_{3+1} = C_4 = \frac{1}{5}\binom{8}{4} = \frac{70}{5} = 14\) trees. (1 PP → 2, 2 PPs → 5, 4 PPs → 42.)

??? question "Q5. Why is 'I saw a girl with a bicycle' not ambiguous to people when 'I saw a girl with a telescope' is? What does this say about which layer resolves attachment?"
    The syntax is identical, so syntax allows both attachments in both sentences. People reject *saw … with a bicycle* (seeing through a bicycle) using **semantics and world knowledge**. Attachment must therefore be resolved with lexical semantics (which nouns make good instruments of *see*) or statistics over word pairs, not with grammar rules alone.

??? question "Q6. List the five layers of NLP from bottom to top and give one task for each."
    Morphology (morphological analysis, stemming/lemmatization) → Syntax (POS tagging, chunking, parsing) → Semantics (word sense disambiguation, semantic role labelling) → Pragmatics (intent and dialogue-act recognition) → Discourse (coreference resolution). Complexity and dependence on world knowledge increase going up.

??? question "Q7. Why is Hindi called morphologically richer than English? What does that mean for vocabulary size and for stemming?"
    A Hindi verb marks person, number and gender: *jāūṅgā / jāūṅgī / jāoge / jāegā / jāegī* where English uses *will go* for every subject. One lemma has many surface forms, so the vocabulary grows faster with corpus size, more forms are rare or unseen, and stemming / lemmatization (or subword tokenization) matters more.

??? question "Q8. Classify each pair as entailment, contradiction or neutral: premise 'Ram hit Shyam with a hockey stick yesterday', hypotheses (a) 'Shyam got hurt', (b) 'Shyam did not get hurt', (c) 'Shyam scored his first goal'."
    (a) Entailment: a typical reader infers it from the premise. (b) Contradiction. (c) Neutral: unrelated to the premise. Note that (a) relies on world knowledge (being hit with a stick hurts), which is why entailment is a test of understanding rather than of syntax.

??? question "Q9. Explain extractive, abstractive and aspect-based summarization, and why descriptive questions are harder to evaluate than factoid ones."
    Extractive copies the most important sentences; abstractive rewrites the content in new words; aspect-based summarizes only what concerns one aspect (e.g. battery life across phone reviews). Factoid and list answers can be checked against a gold answer by exact match. Descriptive answers can be correct in many different wordings, so they need human judgement or similarity-based metrics.

## Further learning

<a class="video-card" href="https://www.youtube.com/watch?v=oVmwxtCoUJw">
  <img src="https://img.youtube.com/vi/oVmwxtCoUJw/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LLMs | Introduction to Natural Language Processing | Lec 2</span>
    <span class="video-card__meta">LCS2, IIT Delhi (Prof. Tanmoy Chakraborty) · YouTube</span>
    <span class="video-card__text">A one-hour tour: ambiguity (the telescope, Buffalo and punctuation examples), why NLP is hard, the layers from morphology to discourse, the NLP trinity, and the main NLP tasks. This post follows its order and adds real counts from the Brown corpus and parsers.</span>
  </span>
</a>

## References

1. Jurafsky & Martin. *Speech and Language Processing* (3rd ed. draft), Ch. 1 (introduction), Ch. 17 (sequence labelling for POS and NER), Ch. 18 (context-free grammars and constituency parsing). <https://web.stanford.edu/~jurafsky/slp3/>
2. Turing, A. M. (1950). *Computing Machinery and Intelligence.* Mind 59(236).
3. Hutchins, J. (2004). *The Georgetown-IBM experiment demonstrated in January 1954.* AMTA.
4. Chomsky, N. (1957). *Syntactic Structures.* Mouton.
5. Petrov, S., Das, D. & McDonald, R. (2012). *A Universal Part-of-Speech Tagset.* LREC.
6. Marcus, M. et al. (1993). *Building a Large Annotated Corpus of English: the Penn Treebank.* Computational Linguistics 19(2).
7. Church, K. & Patil, R. (1982). *Coping with Syntactic Ambiguity, or How to Put the Block in the Box on the Table.* American Journal of Computational Linguistics 8(3–4) (the Catalan-number result for attachment ambiguity).
8. Office of the Registrar General, India. *Census of India 2011, Language data* (19,569 raw mother tongues; 121 languages).
9. Bird, Klein & Loper. *Natural Language Processing with Python* (NLTK book). <https://www.nltk.org/book/>
10. LCS2 (IIT Delhi). *Large Language Models* course, lecture 2. <https://lcs2-iitd.github.io/ELL881-AIL821-2401/>
