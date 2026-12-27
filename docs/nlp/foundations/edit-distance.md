---
title: "Minimum Edit Distance"
status: basic
description: "Minimum edit distance explained: how dynamic programming counts the insertions, deletions and substitutions between two strings, with a worked example."
---

## Introduction

**How similar are two strings?** <span class="def">The **minimum edit distance** is the smallest number of edits needed to turn one word into another.</span> It powers spell-checkers ("did you mean…?") and DNA matching.

## Intuition

To turn **kitten** into **sitting**:

1. **k**itten → **s**itten (substitute k → s)
2. sitt**e**n → sitt**i**n (substitute e → i)
3. sittin → sittin**g** (insert g)

Fewer edits means the words are more similar.

## Details

Three allowed operations:

| Operation | Example | Usual cost |
|---|---|---|
| **Insert** a letter | cat → ca**r**t | 1 |
| **Delete** a letter | cart → cat | 1 |
| **Substitute** (update) a letter | cat → c**u**t | 1 or **2** |

!!! note "Levenshtein distance"
    When substitution costs **2**, a substitution equals one delete plus one insert. This version is common in textbooks (Jurafsky & Martin).

We solve it with **dynamic programming**: fill a table, cell by cell, re-using answers we already computed.

## Mathematics

Let \(X\) have length \(n\), \(Y\) have length \(m\). \(D(i, j)\) = distance between the first \(i\) letters of \(X\) and the first \(j\) letters of \(Y\).

**Start:**

\[
D(i, 0) = i, \qquad D(0, j) = j
\]

**Fill each cell:**

\[
D(i,j) = \min
\begin{cases}
D(i-1,\, j) + 1 & \text{(delete)}\\[2pt]
D(i,\, j-1) + 1 & \text{(insert)}\\[2pt]
D(i-1,\, j-1) + \begin{cases} 2 & \text{if } X(i) \neq Y(j) \\ 0 & \text{if } X(i) = Y(j) \end{cases} & \text{(substitute / match)}
\end{cases}
\]

**Answer:** \(D(n, m)\).

| | Complexity |
|---|---|
| Time | \(O(nm)\) |
| Space | \(O(nm)\) |
| Backtrace (recover the edits) | \(O(n+m)\) |

### Worked example: kitten → sitting (substitution cost 2)

| | **#** | **k** | **i** | **t** | **t** | **e** | **n** |
|---|---|---|---|---|---|---|---|
| **#** | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| **s** | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| **i** | 2 | 3 | **2** | 3 | 4 | 5 | 6 |
| **t** | 3 | 4 | 3 | **2** | 3 | 4 | 5 |
| **t** | 4 | 5 | 4 | 3 | **2** | 3 | 4 |
| **i** | 5 | 6 | 5 | 4 | 3 | **4** | 5 |
| **n** | 6 | 7 | 6 | 5 | 4 | 5 | **4** |
| **g** | 7 | 8 | 7 | 6 | 5 | 6 | **5** |

**Minimum edit distance = 5**: substitute k→s (2) + substitute e→i (2) + insert g (1).

**Backtrace:** store an arrow in each cell showing which neighbour gave the minimum. Follow the arrows back from the bottom-right corner to read off the edits.

## Diagram

```mermaid
flowchart LR
    A["D(i-1, j-1)"] -- "substitute / match" --> D["D(i, j)"]
    B["D(i-1, j)"] -- "delete +1" --> D
    C["D(i, j-1)"] -- "insert +1" --> D
```

## Code

=== "Python"

    ```python
    def min_edit_distance(source, target, sub_cost=2):
        n, m = len(source), len(target)
        D = [[0] * (m + 1) for _ in range(n + 1)]
        for i in range(n + 1): D[i][0] = i
        for j in range(m + 1): D[0][j] = j

        for i in range(1, n + 1):
            for j in range(1, m + 1):
                same = source[i - 1] == target[j - 1]
                D[i][j] = min(D[i - 1][j] + 1,                            # delete
                              D[i][j - 1] + 1,                            # insert
                              D[i - 1][j - 1] + (0 if same else sub_cost)) # substitute
        return D[n][m]

    print(min_edit_distance("kitten", "sitting"))              # 5
    print(min_edit_distance("kitten", "sitting", sub_cost=1))  # 3
    ```

=== "PyTorch"

    ```python
    # TODO: PyTorch placeholder
    # Idea: batch edit distance on GPU using tensors for the DP table
    ```

=== "TensorFlow"

    ```python
    # TODO: TensorFlow placeholder
    # Idea: tf.edit_distance works on SparseTensors (normalized Levenshtein, sub cost 1)
    ```

## References

- Jurafsky & Martin, SLP3 Ch. 2.8 "Minimum Edit Distance" — <https://web.stanford.edu/~jurafsky/slp3/>
- `tf.edit_distance` — <https://www.tensorflow.org/api_docs/python/tf/edit_distance>
