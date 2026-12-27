---
title: "Semantics & Word Sense Disambiguation"
status: basic
description: "Semantics and word sense disambiguation: how a program picks the right meaning of a word such as bank from its context, with a worked similarity example."
---

## Introduction

<span class="def">**Semantics** is the meaning of words and how words combine into meaningful phrases and sentences.</span> <span class="def">**Pragmatics** is meaning **in context**: what the speaker actually wants.</span>

## Intuition

"**Bank**" can be where you keep money or the side of a river. You pick the right meaning from the **words around it**. That idea, *a word is known by the company it keeps*, drives most of modern NLP.

## Details

### Three ways to describe meaning

```mermaid
flowchart TD
    S["Semantics"] --> D["Decompositional<br/>What are the parts of a word's meaning?"]
    S --> O["Ontological<br/>How does a word relate to other words?"]
    S --> R["Distributional<br/>In what context does the word appear?"]
```

### 1. Decompositional semantics

Break meaning into **features**:

| Word | human | female | adult |
|---|---|---|---|
| boy | + | − | − |
| girl | + | + | − |
| man | + | − | + |
| woman | + | + | + |

### 2. Ontological semantics

A word's meaning is its **relationship to other words**. Example resource: **WordNet**.

| Relation | Meaning | Example |
|---|---|---|
| **Synonymy** | same meaning | ⟨small, little⟩ |
| **Antonymy** | opposite meaning | ⟨small, large⟩ |
| **Hypernymy** | "is a kind of" | dog → animal |

WordNet groups near-synonyms into a **synset** (synonym set). <span class="def">Each synset is one sense, with a short definition called a **gloss**.</span>

> **chump** (noun): *"a person who is gullible and easy to take advantage of"*

Full treatment, with similarity measures computed on WordNet: [Thesaurus-based Meaning: WordNet & Word Similarity](../embeddings/thesaurus-wordnet.md).

### 3. Distributional semantics

The meaning of a word comes from **where it appears** in large amounts of text. We count how often words appear near each other in a **co-occurrence matrix**, built with a **sliding window** (e.g. 2 words left and right).

| | leash | walk | run | owner | pet | barn |
|---|---|---|---|---|---|---|
| **dog** | 3 | 5 | 2 | 5 | 3 | 2 |
| **cat** | 0 | 3 | 3 | 2 | 3 | 0 |
| **lion** | 0 | 3 | 2 | 0 | 1 | 0 |
| **light** | 0 | 0 | 0 | 0 | 0 | 0 |
| **dark** | 1 | 0 | 0 | 2 | 1 | 0 |
| **car** | 0 | 0 | 1 | 3 | 0 | 0 |

Each **row** is a vector for that word. *dog* and *cat* have similar rows, so they are similar words.

### Pragmatics

Pragmatics covers:

- the **negotiation of meaning** between speaker and listener
- the **context** of the utterance
- the **intention** of the speaker

> *"Can you pass the water bottle?"*
>
> - **Literal meaning:** Are you *able* to pass the bottle?
> - **Pragmatic meaning:** Please pass me the bottle.

### Semantic ambiguity

> *"The doctor examined the patient with the microscope."*

1. The doctor **used** a microscope to examine the patient.
2. The doctor examined a patient **who had** a microscope.

- A **knowledge-based** system uses world knowledge (doctors use microscopes, patients rarely carry them) to choose meaning 1.
- A **neural model** learns from context. Words like *doctor*, *examine* and *microscope* often appear together, and **attention** links "with the microscope" to *examined* rather than to *patient*.

## Mathematics — cosine similarity

To compare two word vectors \(\mathbf{a}\) and \(\mathbf{b}\), measure the **angle** between them:

\[
\cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\lVert \mathbf{a} \rVert \, \lVert \mathbf{b} \rVert}
= \frac{\sum_i a_i b_i}{\sqrt{\sum_i a_i^2}\,\sqrt{\sum_i b_i^2}}
\]

- \(1\) → same direction (very similar)
- \(0\) → unrelated

Example: \(\cos(\text{dog}, \text{cat}) \approx 0.82\), but \(\cos(\text{dog}, \text{car}) \approx 0.62\).

## Code

=== "Python"

    ```python
    import numpy as np
    from nltk.corpus import wordnet as wn   # nltk.download("wordnet")

    # Cosine similarity on the co-occurrence matrix
    dog = np.array([3, 5, 2, 5, 3, 2])
    cat = np.array([0, 3, 3, 2, 3, 0])
    car = np.array([0, 0, 1, 3, 0, 0])
    cos = lambda a, b: a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
    print(round(cos(dog, cat), 2), round(cos(dog, car), 2))   # 0.82 0.62

    # WordNet synsets, glosses and relations
    for s in wn.synsets("chump"):
        print(s.name(), "-", s.definition())
    print(wn.synset("dog.n.01").hypernyms())
    ```

=== "PyTorch"

    ```python
    # TODO: PyTorch placeholder
    # Idea: torch.nn.functional.cosine_similarity(vec_a, vec_b, dim=0)
    ```

=== "TensorFlow"

    ```python
    # TODO: TensorFlow placeholder
    # Idea: -tf.keras.losses.cosine_similarity(vec_a, vec_b)
    ```

## References

- Jurafsky & Martin, SLP3 Ch. 6 "Vector Semantics and Embeddings" — <https://web.stanford.edu/~jurafsky/slp3/>
- WordNet — <https://wordnet.princeton.edu/>
- Sentence-BERT (sentence similarity) — <https://www.sbert.net/>
