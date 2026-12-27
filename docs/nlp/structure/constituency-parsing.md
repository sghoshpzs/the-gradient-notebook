---
title: "Context-Free Grammars & Constituency Parsing (CKY)"
status: basic
description: "Context-free grammars and constituency parsing: phrase structure rules, parse trees, ambiguity and the CKY algorithm, with an example sentence."
---

## Introduction

**Syntactic processing** checks how **grammar** organises words into a sentence. The result is a **parse tree**, which later steps such as semantic analysis and information extraction use.

## Intuition

A sentence is like a family tree. *"Fed raises interest rates"* has two big branches: **who** (Fed) and **what they did** (raises interest rates). Each branch splits into smaller ones until we reach single words.

## Details

### Two ways to show structure

| Phrase structure (constituency) | Dependency structure |
|---|---|
| Groups words into **nested phrases** (constituents) | Links each word to the word it **depends on** |
| Noun Phrase (NP), Verb Phrase (VP)… | *raises → Fed* (subject), *raises → rates* (object) |

Common labels: **S** = sentence, **NP** = noun phrase, **VP** = verb phrase, **N** = noun, **V** = verb, **Det** = determiner (*the, a*).

### Context-Free Grammar (CFG)

<span class="def">A **CFG** is a set of rules that says how tokens can be **grouped, ordered and classified**.</span>

\[
G = (T,\; N,\; S,\; R)
\]

| Symbol | Meaning |
|---|---|
| \(T\) | **Terminals** — the actual words (*dog, cat, the*) |
| \(N\) | **Non-terminals** — categories (S, NP, VP, N, V) |
| \(S\) | **Start symbol**, \(S \in N\) |
| \(R\) | **Rules** of the form \(X \rightarrow Y\) |

- <span class="def">The rules that introduce words (terminals) are called the **lexicon**, e.g. \(N \rightarrow \text{dog}\).</span>
- A grammar \(G\) **generates** a language \(L\): all sentences its rules can build.

### Example grammar

\[
\begin{aligned}
S &\rightarrow NP\ VP & \quad Det &\rightarrow \text{the}\\
NP &\rightarrow Det\ N & N &\rightarrow \text{dog} \mid \text{cat}\\
VP &\rightarrow V\ NP & V &\rightarrow \text{chased}
\end{aligned}
\]

### Syntactic ambiguity

One sentence can have **many possible parse trees**.

> *"I saw the Eiffel Tower flying to Paris."*
> Was **I** flying, or was the **tower** flying?

**Syntactic disambiguation** = choosing the single correct parse. It's usually done with **dynamic programming**, most commonly the **CKY (Cocke–Kasami–Younger) algorithm**.

### Chomsky Normal Form (CNF)

CKY needs the grammar in **CNF**. Every rule must be one of:

\[
A \rightarrow B\,C \quad \text{(two non-terminals)} \qquad \text{or} \qquad A \rightarrow w \quad \text{(one terminal)}
\]

## Diagram

**Parse tree for "Fed raises interest rates"**

```mermaid
graph TD
    S --> NP1[NP]
    S --> VP
    NP1 --> N1[N] --> Fed
    VP --> V --> raises
    VP --> NP2[NP]
    NP2 --> N2[N] --> interest
    NP2 --> N3[N] --> rates
```

**Parse tree for "The dog chased the cat"**

```mermaid
graph TD
    S --> NP1[NP]
    S --> VP
    NP1 --> D1[Det] --> the1[the]
    NP1 --> N1[N] --> dog
    VP --> V --> chased
    VP --> NP2[NP]
    NP2 --> D2[Det] --> the2[the]
    NP2 --> N2[N] --> cat
```

## Mathematics — CKY in one line

Fill a triangular table where cell \([i, j]\) holds every non-terminal that can produce words \(i\) to \(j\):

\[
A \in \text{table}[i,j] \iff \exists\, k,\ (A \rightarrow B\,C) \in R:\ B \in \text{table}[i,k],\ C \in \text{table}[k,j]
\]

Time complexity: \(O(n^3 \cdot |G|)\) for \(n\) words.

## Code

=== "Python"

    ```python
    import nltk

    grammar = nltk.CFG.fromstring("""
        S   -> NP VP
        NP  -> Det N
        VP  -> V NP
        Det -> 'the'
        N   -> 'dog' | 'cat'
        V   -> 'chased'
    """)

    parser = nltk.ChartParser(grammar)
    for tree in parser.parse("the dog chased the cat".split()):
        tree.pretty_print()
    ```

=== "PyTorch"

    ```python
    # TODO: PyTorch placeholder
    # Idea: neural dependency parser — BiLSTM encoder + biaffine scorer for head selection
    ```

=== "TensorFlow"

    ```python
    # TODO: TensorFlow placeholder
    # Idea: BiLSTM encoder + Dense scorer to predict each word's head (dependency parsing)
    ```

## References

- Jurafsky & Martin, SLP3 Ch. 18 "Context-Free Grammars and Constituency Parsing" — <https://web.stanford.edu/~jurafsky/slp3/>
- Jurafsky & Martin, SLP3 Ch. 19 "Dependency Parsing" — <https://web.stanford.edu/~jurafsky/slp3/>
- Stanford Parser — <https://nlp.stanford.edu/software/lex-parser.shtml>
- NLTK grammar & parsing — <https://www.nltk.org/book/ch08.html>
