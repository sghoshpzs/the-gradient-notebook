---
title: "What is NLP?"
status: basic
---

## Introduction

**Natural Language Processing (NLP)** teaches computers to read, understand and produce human language, like English, Hindi or Bengali. **Speech processing** does the same for spoken sound.

## Intuition

Think about how *you* understand the sentence **"Can you pass the water bottle?"**

1. You hear **sounds** and turn them into words.
2. You know the **pieces** of each word ("bottle", "pass").
3. You know the **grammar** (who does what).
4. You know the **meaning** (a bottle being handed over).
5. You know the **intention**: it's a polite request, not a question about your ability!

A computer has to learn every one of these layers.

## Details — the levels of language

| Level | Question it answers | Example |
|---|---|---|
| **Phonology** | How are sounds organised? | "cat" = /k/ /æ/ /t/ |
| **Morphology** | How are words built? | un + happy + ness |
| **Syntax** | How do words form sentences? | Subject → Verb → Object |
| **Semantics** | What does it mean? | "bank" of a river vs. money bank |
| **Pragmatics** | What did the speaker *intend*? | "Can you pass…?" = "Please pass…" |
| **Discourse** | How do sentences connect? | "Ravi came. **He** was late." (He = Ravi) |

### Phonology — sound patterns
- The rules that organise **sounds** in a language.
- Used to decide **pronunciation**, in **speech synthesis** (text-to-speech) and **accent models**.
- Sounds are written with the **IPA** (International Phonetic Alphabet), one symbol per sound.

### Morphology — word formation
- How words are built from **morphemes**, the smallest pieces with meaning.
- Example: *unhappiness* = **un** (prefix) + **happy** (root) + **ness** (suffix).
- Used in stemming, lemmatization, search and speech synthesis. (Covered in [Text Normalization](text-normalization.md).)

### Syntax — sentence structure
- The rules that decide how words can be arranged into sentences.
- Word order differs between languages:
    - **English** → Subject, Verb, Object (*Alice eats strawberries*)
    - **Hindi / Bengali** → Subject, Object, Verb (*Alice strawberries eats*)
- Tools such as the **Stanford Parser** build sentence trees. (See [Constituency Parsing](../structure/constituency-parsing.md).)

### Semantics — meaning
- The study of the meaning of words, phrases and sentences.

### Pragmatics — meaning in context
- Asks: *what did the speaker actually mean?*
- Infers **intent, tone and implied meaning**.

### Discourse analysis
- Looks at how sentences relate to each other: **explanation**, **elaboration**, **contrast**.
- Used in **summarization**, **coreference resolution** (who "he" or "it" refers to) and document understanding.

## Diagram — the stages of NLP

Understanding (**analysis**) goes **up** the ladder. Producing language (**generation**) comes **down**.

```mermaid
flowchart BT
    P1["1. Phonology<br/>sounds"] --> P2["2. Morphology<br/>stemming / lemmatization"]
    P2 --> P3["3. Syntax<br/>POS tagging · chunking · parsing"]
    P3 --> P4["4. Semantics<br/>meaning"]
    P4 --> P5["5. Pragmatics<br/>meaning in context"]
```

Example of **POS (Part-of-Speech) tagging**, the first step in syntax:

| Alice | eats | strawberries | with | chocolate |
|---|---|---|---|---|
| Noun | Verb | Noun | Preposition | Noun |

- **POS tagging** — label each word as noun, verb, etc.
- **Chunking** — group words into meaningful phrases, e.g. *[strawberries with chocolate]*.
- **Parsing** — build the full grammar tree.

## Code

=== "Python"

    ```python
    # POS tagging with NLTK
    import nltk
    nltk.download("punkt_tab"); nltk.download("averaged_perceptron_tagger_eng")

    sentence = "Alice eats strawberries with chocolate"
    tokens = nltk.word_tokenize(sentence)
    print(nltk.pos_tag(tokens))
    # [('Alice', 'NNP'), ('eats', 'VBZ'), ('strawberries', 'NNS'), ('with', 'IN'), ('chocolate', 'NN')]
    ```

=== "PyTorch"

    ```python
    # TODO: PyTorch placeholder
    # Idea: a small neural POS tagger
    #   tokens -> nn.Embedding -> nn.LSTM -> nn.Linear(num_tags)
    ```

=== "TensorFlow"

    ```python
    # TODO: TensorFlow placeholder
    # Idea: a small neural POS tagger
    #   tokens -> layers.Embedding -> layers.LSTM(return_sequences=True) -> layers.Dense(num_tags)
    ```

## References

- Jurafsky & Martin, SLP3 Ch. 1, 17 (POS tagging) — <https://web.stanford.edu/~jurafsky/slp3/>
- International Phonetic Association (IPA chart) — <https://www.internationalphoneticassociation.org/>
- Stanford Parser — <https://nlp.stanford.edu/software/lex-parser.shtml>
- NLTK book — <https://www.nltk.org/book/>
