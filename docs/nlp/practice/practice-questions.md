---
title: "NLP Practice Questions"
status: basic
description: "NLP practice questions with full answers: tokens, types and lemmas, minimum edit distance, phrase structure trees, ambiguity and semantic similarity."
---

Practice questions covering the Speech & NLP series. Try each question first, then open the answer.

---

## Q1. Tokens, types and lemmas

> *"The children are playing in the playground. A child plays happily while the others played earlier. They have been playing every afternoon."*

**A. Tokenize the text. B. Count types and tokens. C. Lemmatize all nouns. D. Lemmatize all verbs.**

??? success "Answer"
    **A. Tokens (punctuation removed)**

    `The, children, are, playing, in, the, playground, A, child, plays, happily, while, the, others, played, earlier, They, have, been, playing, every, afternoon`

    **B. Counts**

    - Tokens \(N = 22\)
    - Types \(\lvert V \rvert = 20\) (case-sensitive: *the* and *playing* repeat)
    - Types after case folding = **19** (*The* and *the* merge)

    **C. Nouns → lemma**

    | children | playground | child | others | afternoon |
    |---|---|---|---|---|
    | child | playground | child | other | afternoon |

    **D. Verbs → lemma**

    | are | playing | plays | played | have | been |
    |---|---|---|---|---|---|
    | be | play | play | play | have | be |

---


## Q2. Minimum edit distance

> Compute the minimum edit distance from **kitten** to **sitting** with substitution cost 2. Show the backtrace.

??? success "Answer"
    **5**. See the full table in [Minimum Edit Distance](../foundations/edit-distance.md#worked-example-kitten-sitting-substitution-cost-2).

    Backtrace (bottom-right to top-left): insert *g* (+1) → *n = n* (0) → substitute *e → i* (+2) → *t, t, i* match (0) → substitute *k → s* (+2). Total = 5.

---

## Q3. Phrase structure tree

> Using \(S \rightarrow NP\ VP,\ NP \rightarrow Det\ N,\ VP \rightarrow V\ NP,\ Det \rightarrow \text{the},\ N \rightarrow \text{dog} \mid \text{cat},\ V \rightarrow \text{chased}\), parse **"The dog chased the cat"**.

??? success "Answer"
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

---

## Q4. Semantic ambiguity

> *"The doctor examined the patient with the microscope."*
> (a) Give two meanings. (b) How would a knowledge-based approach resolve it? (c) Suggest one contextual feature a neural model could use.

??? success "Answer"
    **(a)** This is structural ambiguity caused by "with the microscope":

    1. The doctor **used** a microscope to examine the patient.
    2. The doctor examined a patient **who had** a microscope.

    **(b)** It uses **real-world knowledge and rules**. Doctors use microscopes as instruments, and patients rarely carry one. So meaning 1 gets the higher likelihood.

    **(c)** **Distributional context**: *doctor*, *examine* and *microscope* often appear together. **Attention** links "with the microscope" more strongly to the verb *examined* than to *patient*.

---

## Q5. Semantic similarity

> S1: *The student solved the problem quickly.*
> S2: *The learner found the solution fast.*
> S3: *The student solved the problem quickly.*
> S4: *The student solved the puzzle slowly.*
>
> (a) Which pair is more similar, and why? (b) How do word embeddings or sentence transformers handle this better?

??? success "Answer"
    **(a)** **(S1, S2)** are more similar. The word pairs mean nearly the same: *student ≈ learner*, *solved ≈ found*, *quickly ≈ fast*. (S3, S4) share many words, but *quickly* vs. *slowly* flips the meaning.

    **(b)**

    - **Word embeddings** (Word2Vec) place similar words like *student* and *learner* close together in vector space, even though the spelling differs.
    - **Sentence transformers** (SBERT) encode the **whole sentence**, including word order and context, into one vector. (S1, S2) get a **high cosine similarity**. (S3, S4) get a lower one, despite the shared words.

    \[
    \cos(\mathbf{s}_1, \mathbf{s}_2) = \frac{\mathbf{s}_1 \cdot \mathbf{s}_2}{\lVert \mathbf{s}_1 \rVert \lVert \mathbf{s}_2 \rVert}
    \]

=== "Python"

    ```python
    from sentence_transformers import SentenceTransformer, util   # pip install sentence-transformers

    model = SentenceTransformer("all-MiniLM-L6-v2")
    s = ["The student solved the problem quickly.",
         "The learner found the solution fast.",
         "The student solved the puzzle slowly."]
    emb = model.encode(s, convert_to_tensor=True)
    print("S1 vs S2:", util.cos_sim(emb[0], emb[1]).item())
    print("S3 vs S4:", util.cos_sim(emb[0], emb[2]).item())
    ```

=== "PyTorch"

    ```python
    # TODO: PyTorch placeholder
    # Mean-pool BERT token outputs -> sentence vector -> F.cosine_similarity
    ```

=== "TensorFlow"

    ```python
    # TODO: TensorFlow placeholder
    # Use a TF-Hub Universal Sentence Encoder -> cosine similarity
    ```

## References

- Jurafsky & Martin, SLP3 — <https://web.stanford.edu/~jurafsky/slp3/>
- Sentence-BERT — <https://www.sbert.net/>
