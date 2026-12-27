---
title: "Scaling Laws & Mixture of Experts"
status: deep
description: "Kaplan and Chinchilla scaling laws, and how mixture-of-experts models add parameters without adding compute per token, tested on a small GPT."
---

Bigger language models are better, and the gain is **predictable**: loss falls as a power law in parameters, data and compute. This post asks how to spend a compute budget (scaling laws, Chinchilla) and how to add parameters **without** adding compute per token (mixture of experts), and tests both on our small text8 GPT:

- **Kaplan** and **Chinchilla** scaling laws, the compute-optimal split, and a power law fitted to our own models;
- **emergent abilities**, and why the choice of metric can create them;
- **sparse mixture of experts**: noisy top-\(k\) gating, load balancing, the **Switch Transformer** and **Mixtral**, with dense vs MoE runs measured on text8.

!!! abstract "Syllabus"
    **Large Language Models, Unit 3:** Mixture of Experts (Lecture 9); scaling laws and emergent abilities (Lecture 11). **Generative AI Applications, Module 1:** why model size matters.

    **Prerequisites:** [GPT: Causal LM Pre-training](gpt.md) (the model and the text8 setup used here), [The Transformer](../transformers/transformer.md) (the FFN sub-layer that MoE replaces).

!!! info "The experiments on this page"
    All on 4 CPU cores, text8 with the SentencePiece BPE tokenizer (8k vocabulary) from the [GPT post](gpt.md), 128-token contexts. **Scaling:** four GPTs with 4 layers and widths \(d = 32, 64, 128, 256\), each trained for 2,000 steps. **MoE:** 4-layer, \(d = 128\) models trained for 2,000 steps, comparing a dense FFN, a dense FFN 2× wider, top-2 MoE with and without the balance loss, and a top-1 Switch layer with capacity factor 1.25.

## Why care about model size?

From GPT-1 (117M parameters, 2018) to GPT-3 (175B, 2020) the parameter count grew 1,500 times, and each jump brought abilities the smaller model lacked: coherent paragraphs, few-shot learning, arithmetic, code. Two practical questions follow:

1. **Is the gain predictable?** Before spending millions on one training run, can we predict the loss of a model 100× bigger from small runs? And for a fixed compute budget, should we buy a bigger model or more data? → **scaling laws** (Part 1).
2. **Can we grow the parameters without growing the compute?** A dense model uses every weight for every token. → **mixture of experts**, where each token uses only a few "expert" sub-networks (Part 2).

## How the ideas evolved

```mermaid
flowchart TD
    A["Bigger models do better<br/>(GPT-1 → GPT-3)"] -- "how much better? which to grow?" --> K["Kaplan scaling laws (2020)<br/>loss is a power law in N, D, C"]
    K -- "fixed-length schedules biased the fit<br/>towards big models, little data" --> C["Chinchilla (2022)<br/>grow N and D equally: ~20 tokens/param"]
    C -- "abilities seem to appear suddenly" --> E["Emergence (2022)<br/>or a mirage of the metric? (2023)"]
    A -- "every token uses every weight:<br/>compute grows with size" --> M["Sparsely-gated MoE (2017)<br/>noisy top-k routing over experts"]
    M -- "top-2 routing is costly and complex;<br/>training is unstable" --> S["Switch Transformer (2021)<br/>top-1, capacity factor, balance loss"]
    S --> X["Mixtral 8x7B (2024)<br/>open sparse MoE LLM"]
    style C fill:#3c5ac8
    C["<span style='color:#fff'>Chinchilla (2022)<br/>grow N and D equally: ~20 tokens/param</span>"]
    style S fill:#3c5ac8
    S["<span style='color:#fff'>Switch Transformer (2021)<br/>top-1, capacity factor, balance loss</span>"]
```

## Part 1 — Scaling laws { .part }

### 1. Neural scaling laws (Kaplan et al., 2020)

!!! question "Why needed?"
    Training a frontier model once costs months of compute. We need a way to choose its size and data **before** training, from cheap small runs.

Kaplan et al. trained hundreds of Transformer language models (768 to 1.5B non-embedding parameters, up to 23B tokens) and found that test loss follows a **power law** in each of three quantities, when the other two are not the bottleneck:

\[
L(N) = \left(\frac{N_c}{N}\right)^{\alpha_N}, \qquad
L(D) = \left(\frac{D_c}{D}\right)^{\alpha_D}, \qquad
L(C_{\min}) = \left(\frac{C_c}{C_{\min}}\right)^{\alpha_C},
\]

where \(N\) = number of **non-embedding** parameters, \(D\) = number of training tokens, \(C\) = training compute in FLOPs (about \(6ND\): 2 FLOPs per parameter per token forward, 4 backward), and \(N_c, D_c, C_c\) are fitted constants. Fitted exponents: \(\alpha_N \approx 0.076\), \(\alpha_D \approx 0.095\), \(\alpha_C \approx 0.050\). On a log–log plot each law is a straight line with slope \(-\alpha\).

!!! example "What α = 0.076 means"
    Multiply \(N\) by 10: the loss is multiplied by \(10^{-0.076} = 0.839\), a 16% drop. To halve the loss you would need \(2^{1/0.076} = 2^{13.2} \approx 9{,}000\) times more parameters. Steady, predictable, and expensive.

The paper's main observations:

| # | Observation | Meaning |
|---|---|---|
| 1a | **universality of overfitting**: \(L(N, D) = \Big[\big(\tfrac{N_c}{N}\big)^{\alpha_N/\alpha_D} + \tfrac{D_c}{D}\Big]^{\alpha_D}\) | the overfitting penalty depends on \(N^{0.74}/D\): grow data 5× when you grow the model 8× |
| 1b | **sample efficiency**: big models reach a given loss with fewer tokens | per token seen, bigger is better |
| 2 | **universality of training**: learning curves have a predictable shape | extrapolate a run from its early part |
| 3 | **model shape does not matter** (much) | depth vs width vs heads change loss by a few % at fixed \(N\) |
| 4 | **embedding parameters do not matter** | the laws are clean only when embeddings are excluded from \(N\) |
| 5 | **dataset composition** shifts the loss by a constant | transfer to other text distributions follows the same slope |

From these fits Kaplan concluded that, as compute grows, most of it should go into **model size**: \(N_{\text{opt}} \propto C^{0.73}\), \(D_{\text{opt}} \propto C^{0.27}\). GPT-3 (175B parameters, 300B tokens, under 2 tokens per parameter) followed this advice.

<figure markdown="span" class="slide-fig">
  ![Loss vs compute, dataset size and parameters on log-log axes](img/slides/c110-kaplan.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Test loss falls as a power law in compute, data and parameters (Kaplan et al., 2020). <span class="slide-src">LCS2 Lecture 11, slide 19 (Sourish Dasgupta, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

### 2. Chinchilla: compute-optimal training (Hoffmann et al., 2022)

!!! question "Why needed?"
    Kaplan's small models were all trained with the same learning-rate schedule length, so they were not trained to their best for each token count. That biased the fit towards "big model, little data".

Hoffmann et al. trained over 400 models (70M to 16B parameters, 5B to 500B tokens), each with a cosine schedule matched to its own number of tokens, and fitted a law with an irreducible term:

\[
L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}, \qquad E = 1.69,\; A = 406.4,\; B = 410.7,\; \alpha = 0.34,\; \beta = 0.28,
\]

where \(E\) is the entropy of natural text (loss no model can beat), the second term is the penalty for a finite model and the third for finite data. Minimising \(L\) subject to \(C = 6ND\) gives

\[
N_{\text{opt}} \propto C^{a}, \quad D_{\text{opt}} \propto C^{b}, \qquad a = \frac{\beta}{\alpha + \beta} \approx 0.45\text{–}0.5, \quad b = \frac{\alpha}{\alpha+\beta} \approx 0.5\text{–}0.55,
\]

(their three fitting approaches gave \(a\) between 0.46 and 0.50): **scale parameters and tokens equally**, about **20 tokens per parameter**.

??? note "Derivation of the compute-optimal split"
    Substitute \(D = C/(6N)\): \(L(N) = E + A N^{-\alpha} + B (6N/C)^{\beta}\). Set \(dL/dN = 0\):

    \[
    -\alpha A N^{-\alpha-1} + \beta B\, 6^{\beta} C^{-\beta} N^{\beta-1} = 0
    \;\Rightarrow\; N^{\alpha+\beta} = \frac{\alpha A}{\beta B\, 6^{\beta}}\, C^{\beta}
    \;\Rightarrow\; N_{\text{opt}} = G \left(\frac{C}{6}\right)^{\beta/(\alpha+\beta)},
    \]

    with \(G = \left(\frac{\alpha A}{\beta B}\right)^{1/(\alpha+\beta)}\), and \(D_{\text{opt}} = G^{-1}(C/6)^{\alpha/(\alpha+\beta)}\). With \(\alpha = 0.34\), \(\beta = 0.28\): \(N_{\text{opt}} \propto C^{0.45}\), \(D_{\text{opt}} \propto C^{0.55}\).

!!! example "Gopher vs Chinchilla, same compute"
    Gopher: \(N = 280\)B, \(D = 300\)B tokens: \(C = 6 \times 280\text{B} \times 300\text{B} = 5.04 \times 10^{23}\) FLOPs.
    Chinchilla: \(N = 70\)B, \(D = 1.4\)T tokens: \(C = 6 \times 70\text{B} \times 1.4\text{T} = 5.88 \times 10^{23}\) FLOPs (about the same).

    Plug into the fitted law:

    | | \(A/N^{\alpha}\) | \(B/D^{\beta}\) | \(L = 1.69 + \ldots\) |
    |---|---|---|---|
    | Gopher (280B, 300B) | \(406.4 / (2.8\times10^{11})^{0.34} = 0.052\) | \(410.7 / (3\times10^{11})^{0.28} = 0.251\) | **1.993** |
    | Chinchilla (70B, 1.4T) | \(406.4/(7\times10^{10})^{0.34} = 0.083\) | \(410.7/(1.4\times10^{12})^{0.28} = 0.163\) | **1.937** |

    A model 4× smaller, trained on 4.7× more data, has lower loss for the same compute. In practice Chinchilla beat Gopher on almost every benchmark, and it is 4× cheaper to run.

!!! note "Kaplan vs Chinchilla, and the revised fit"
    The two papers disagree on the exponents mainly because of (1) the learning-rate schedule issue above, (2) counting non-embedding vs all parameters, and (3) the small model sizes in Kaplan's fits. A replication by Besiroglu et al. (2024) refitted Chinchilla's own data and found the published parametric fit was off; their **revised** fit, \(E = 1.82\), \(A = 482\), \(B = 2085\), \(\alpha = 0.35\), \(\beta = 0.37\), agrees with the "about 20 tokens per parameter" rule from Chinchilla's other two methods. Modern models (LLaMA-3 8B on 15T tokens: about 1,900 tokens per parameter) deliberately train far past compute-optimal, because a smaller model is cheaper to **serve**.

!!! example "A scaling curve from our own GPTs"
    We trained four GPTs that differ only in width (\(d = 32, 64, 128, 256\); 4 layers, 4 heads, the 8k-token vocabulary) for the same 2,000 steps (8.2M tokens) on text8, and fitted the held-out loss against the number of **non-embedding** parameters \(N\), as Kaplan et al. do.

    | \(d\) | non-embedding \(N\) | all parameters | held-out loss | slope to the next size, \(\Delta \ln L / \Delta \ln N\) |
    |---|---|---|---|---|
    | 32 | 50,880 | 310,976 | 5.890 | −0.032 |
    | 64 | 200,064 | 720,256 | 5.640 | −0.031 |
    | 128 | 793,344 | 1,833,728 | 5.402 | −0.019 |
    | 256 | 3,159,552 | 5,240,320 | 5.265 | — |

    The first three points lie on a straight line in log–log (slope −0.031, i.e. \(\alpha \approx 0.03\)); the biggest model falls short of it. A pure power law over all four gives \(\alpha = 0.028\); adding an irreducible term, \(L = E + A N^{-\alpha}\), fits better with \(E = 4.73\), \(A = 9.13\), \(\alpha = 0.19\) (with four points and three parameters, treat these numbers as a description, not a law).

    Why the bend, and why our \(\alpha\) differs from Kaplan's 0.076: every model saw only 8.2M tokens, so the data term \(B/D^{\beta}\) of the Chinchilla law is the same large constant for all of them and acts as a floor; the biggest model is the most **data-limited** (Chinchilla's rule would give it about 20 × 3.2M ≈ 63M tokens). The same \(d = 256\) model trained 3× longer (6,000 steps, the [GPT post](gpt.md)'s main run) reached 4.696: more tokens helped far more than more width. This is the Chinchilla lesson in miniature.

<figure markdown="span">
  ![Training curves of four GPT widths, and their final loss against non-embedding parameters on log-log axes with two fits](img/scaling-fit.svg){ width="700" }
  <figcaption>(a) Wider models learn faster from the same data. (b) Final loss vs non-embedding parameters: straight on log–log axes at first (a power law), then flattening towards a floor set by the fixed 8.2M training tokens.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![The Chinchilla scaling law](img/slides/c110-chinchilla.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> The Chinchilla law: fitting the constants gives α ≈ β, so N and D should grow equally. <span class="slide-src">LCS2 Lecture 11, slide 32 (Sourish Dasgupta, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

### 3. Emergent abilities: real or a mirage?

!!! question "Why needed?"
    Loss falls smoothly, yet some benchmark scores stay near zero and then jump at a certain scale (Wei et al., 2022, "Emergent Abilities of Large Language Models", on BIG-Bench tasks such as 3-digit arithmetic). If abilities appear suddenly, we cannot predict them from small models.

Schaeffer et al. (2023) argued that much of the "emergence" comes from the **metric**, not the model:

| Metric type | Example | Why it looks sudden | Smooth alternative |
|---|---|---|---|
| **non-linear** | exact string match on a 5-digit answer | if per-token accuracy \(p\) improves smoothly, all 5 tokens are right with probability \(p^5\), which stays near 0 and then rises steeply | token **edit distance** |
| **discontinuous** | multiple-choice grade (1 if the top option is right, else 0) | a small shift in probabilities flips the argmax all at once | **Brier score** (squared error of the probabilities) |

!!! example "Smooth per-token accuracy, sudden exact match"
    | per-token accuracy \(p\) | 0.5 | 0.7 | 0.8 | 0.9 | 0.95 |
    |---|---|---|---|---|---|
    | exact match on 5 tokens, \(p^5\) | 0.031 | 0.168 | 0.328 | 0.590 | 0.774 |

    \(p\) rises steadily, but \(p^5\) is almost flat at first and then climbs fast. Plotted against log model size, this looks like a capability "switching on".

Under smooth metrics, most emergent curves become predictable power laws. Some researchers still find abilities whose loss on the task drops sharply past a threshold of pre-training loss, so the debate is not closed: is the value of scaling laws only in predicting? The practical lesson: **measure abilities with continuous metrics** when you want to extrapolate.

<figure markdown="span" class="slide-fig">
  ![Few-shot accuracy jumping with model size on three tasks](img/slides/c110-emergence.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Few-shot accuracy that seems to jump with scale (from Wei et al., 2022). <span class="slide-src">LCS2 Lecture 11, slide 5 (Sourish Dasgupta, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Exact match vs token edit distance on k-digit addition](img/slides/c110-edit-distance.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> The same model scored with a continuous metric (token edit distance) improves smoothly (Schaeffer et al., 2023). <span class="slide-src">LCS2 Lecture 11, slide 41 (Sourish Dasgupta, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

!!! failure "Drawback"
    Scaling laws tell us bigger is better, but a **dense** model's compute per token grows with its size: a 10× bigger model is 10× more expensive for every token, in training and in serving.

!!! success "What came next"
    Decouple **parameters** from **compute per token**: a mixture of experts.

## Part 2 — Mixture of Experts { .part }

### 4. The mixture-of-experts idea

!!! question "Why needed?"
    To grow capacity (knowledge) without growing the computation for each token: have many sub-networks, but run only a few of them per input.

<span class="def">A **mixture of experts** (MoE) has \(n\) **experts** \(E_1, \dots, E_n\) (each a small network) and a **gating network** (router) \(G\) that decides how much each expert contributes</span>:

\[
y = \sum_{i=1}^{n} G(x)_i\, E_i(x), \qquad G(x) = \operatorname{softmax}(x W_g),
\]

where \(W_g\) (\(d \times n\)) is a trainable matrix and \(G(x)_i\) is the weight of expert \(i\) for input \(x\).

| Year | Work | Contribution |
|---|---|---|
| 1991 | Jacobs, Jordan, Nowlan, Hinton, *Adaptive Mixtures of Local Experts* | experts + gate trained together; each expert specialises on part of the input space |
| 1994 | Jordan & Jacobs, *Hierarchical MoE* | tree of gates, trained with EM |
| 2013 | Eigen, Ranzato, Sutskever | MoE as a **layer** inside a deep network, stacked |
| 2017 | Shazeer et al., *Sparsely-Gated MoE* | **sparse** top-k gating with noise; 137B-parameter LSTM LM |
| 2020 | GShard (Lepikhin et al.) | top-2 MoE in every other Transformer FFN; 600B parameters for translation |
| 2021 | Switch Transformer (Fedus et al.) | **top-1** routing, capacity factor, up to 1.6T parameters |
| 2024 | Mixtral 8x7B (Jiang et al.) | open-weight sparse MoE LLM, top-2 of 8 experts |

**Backpropagation** through a (dense) MoE layer is ordinary: \(\partial y / \partial E_i(x) = G(x)_i\), so each expert's gradient is scaled by its gate weight, and \(\partial y / \partial G(x)_i = E_i(x)\) trains the router to give more weight to experts whose output reduces the loss. Experts that a token routes to strongly learn more from it; this is what makes them **specialise**.

<figure markdown="span" class="slide-fig">
  ![Mixture of experts with a softmax gating network](img/slides/c101-moe.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> A mixture of experts: a gating network weights the experts' outputs. <span class="slide-src">LCS2 Lecture 10.1, slide 27 (Yatin Nandwani, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

### 5. Sparse MoE: noisy top-k gating (Shazeer et al., 2017)

!!! question "Why needed?"
    A dense mixture computes all \(n\) experts for every token: no saving. Keep only the \(k\) largest gate values (\(k = 1\) or 2) and skip the other experts.

**Greedy top-k selection.** Compute the router logits, keep the top \(k\), set the others to \(-\infty\), then softmax:

\[
G(x) = \operatorname{softmax}\big(\operatorname{KeepTopK}(H(x), k)\big), \qquad
\operatorname{KeepTopK}(v, k)_i = \begin{cases} v_i & \text{if } v_i \text{ is among the top } k \\ -\infty & \text{otherwise.}\end{cases}
\]

**Noisy gating.** Add trainable, input-dependent Gaussian noise to the logits before choosing:

\[
H(x)_i = (x W_g)_i + \varepsilon_i \cdot \operatorname{softplus}\big((x W_{\text{noise}})_i\big), \qquad \varepsilon_i \sim \mathcal{N}(0, 1),
\]

where \(W_{\text{noise}}\) is a second trainable matrix that learns how much noise each expert gets. The noise lets tokens sometimes try experts they would not otherwise pick, which helps balance the load.

!!! example "Routing one token, n = 4 experts, k = 2"
    Logits \(H(x) = (2.0, 0.5, 1.5, -1.0)\). Top-2: experts 1 and 3. Softmax over \((2.0, 1.5)\): \(e^{2}/(e^{2}+e^{1.5}) = 7.389/(7.389+4.482) = 0.622\) and \(0.378\).

    \[
    y = 0.622\, E_1(x) + 0.378\, E_3(x).
    \]

    Experts 2 and 4 are never run for this token: half the FFN compute of a dense 4-expert mixture, and half of the expert parameters touched.

<figure markdown="span">
  ![A sparse MoE layer: inside a pre-LN Transformer block it replaces the dense FFN; the router turns the token's logits into top-2 gate weights, only experts 1 and 3 run, and their outputs are added with weights 0.622 and 0.378](img/moe-layer.svg){ width="700" }
  <figcaption>(A) The MoE layer takes the place of the feed-forward network in a Transformer block; attention, LayerNorm and the residual connections are unchanged. (B) The router scores all \(n = 4\) experts, keeps the top \(k = 2\) and softmaxes them; the token is sent only to experts 1 and 3, and their outputs are mixed with the gate weights. All experts are stored, but each token pays for only \(k\) of them.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![A dense Transformer block vs a sparsely activated MoE block](img/slides/c101-moe-layer.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> An MoE layer replaces the FFN in a Transformer block. <span class="slide-src">LCS2 Lecture 10.1, slide 39 (Yatin Nandwani, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Noisy top-k gating equations](img/slides/c101-noisy-topk.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Noisy top-k gating: add learned noise, keep the top k logits, softmax. <span class="slide-src">LCS2 Lecture 10.1, slide 66 (Yatin Nandwani, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

### 6. Why do experts not collapse? Load balancing

!!! question "Why needed?"
    Training is self-reinforcing: an expert that is chosen early gets more gradient, becomes better, and is chosen even more. Left alone, the router sends almost all tokens to a few experts (**collapse**), the others never train, and the model is effectively dense and small.

Shazeer et al. add auxiliary losses. The **importance loss** penalises unequal total gate weight per expert over a batch \(X\):

\[
\operatorname{Importance}(X) = \sum_{x \in X} G(x), \qquad
\mathcal{L}_{\text{importance}} = w \cdot \operatorname{CV}\big(\operatorname{Importance}(X)\big)^2,
\]

where CV is the coefficient of variation (standard deviation / mean) across experts and \(w\) a hand-set weight. A second **load loss** uses the noise to make the expected **number** of tokens per expert smooth and differentiable, and balances that too.

The **Switch Transformer** uses one simpler loss for \(n\) experts and a batch of \(T\) tokens:

\[
\mathcal{L}_{\text{balance}} = \alpha \cdot n \sum_{i=1}^{n} f_i \, P_i, \qquad
f_i = \frac{1}{T}\sum_{x} \mathbb{1}\{\operatorname{argmax} p(x) = i\}, \quad
P_i = \frac{1}{T}\sum_x p_i(x),
\]

where \(f_i\) is the fraction of tokens **dispatched** to expert \(i\) (not differentiable), \(P_i\) the average router **probability** for expert \(i\) (differentiable), and \(\alpha = 0.01\). It equals \(\alpha\) when routing is perfectly uniform (\(f_i = P_i = 1/n\)) and grows as routing concentrates; the gradient flows through \(P_i\).

!!! example "Balanced vs collapsed, n = 4"
    | | \(f\) | \(P\) | \(n \sum f_i P_i\) |
    |---|---|---|---|
    | uniform | (0.25, 0.25, 0.25, 0.25) | (0.25, 0.25, 0.25, 0.25) | \(4 \times 4 \times 0.0625 = 1.00\) |
    | skewed | (0.7, 0.1, 0.1, 0.1) | (0.6, 0.15, 0.15, 0.1) | \(4\,(0.42 + 0.015 + 0.015 + 0.01) = 1.84\) |
    | collapsed | (1, 0, 0, 0) | (0.97, 0.01, 0.01, 0.01) | \(4 \times 0.97 = 3.88\) |

**Learning dynamics.** Theory and experiments (Chen et al., 2022, "Towards Understanding the Mixture-of-Experts Layer in Deep Learning") suggest the router and experts co-evolve: early in training small random differences make each expert slightly better on some cluster of inputs; the router learns to send that cluster there; the expert then specialises further. Noise and the balance loss keep this from running away into collapse.

!!! note "Pros and cons of a sparse MoE layer"
    | Pros | Cons |
    |---|---|
    | many more parameters at about the same FLOPs per token | all experts must sit in memory: a lot of GPU memory |
    | faster pre-training to a given loss | load imbalance, dropped tokens, unstable training |
    | experts can be spread over devices (expert parallelism) | all-to-all communication between devices |
    | | harder to fine-tune (overfits), harder to serve at small batch sizes |

<figure markdown="span" class="slide-fig">
  ![Mixture of linear experts at initialization, training and finished](img/slides/c101-collapse.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Experts specialise during training on clustered data (Chen et al., 2022). <span class="slide-src">LCS2 Lecture 10.1, slide 71 (Yatin Nandwani, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Load balancing loss](img/slides/c102-balance.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> The load-balancing loss: α·N·Σ f_i·P_i. <span class="slide-src">LCS2 Lecture 10.2, slide 46 (Yatin Nandwani, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

### 7. Switch Transformer

!!! question "Why needed?"
    Top-2 routing doubles expert compute and needs two all-to-all exchanges. Fedus et al. (2021) asked: is **one** expert per token enough?

The Switch layer replaces the FFN of a Transformer block: the router picks the **single** best expert, and the output is that expert's output scaled by its router probability \(p_i(x)\) (so the router still gets a gradient).

**Expert capacity.** On hardware, each expert processes a fixed-size buffer:

\[
\text{expert capacity} = \left(\frac{\text{tokens per batch}}{\text{number of experts}}\right) \times \text{capacity factor}.
\]

Tokens routed to a full expert **overflow**: they skip the layer and pass through unchanged on the residual connection ("dropped"). A capacity factor of 1.0–1.25 worked well; higher wastes compute on padding, lower drops more tokens.

!!! example "Capacity, one batch"
    1,024 tokens, 8 experts, capacity factor 1.25: capacity \(= 1{,}024/8 \times 1.25 = 160\) tokens per expert. If the router sends 230 tokens to expert 3, then 70 of them are dropped for this layer.

**Training tricks** from the paper:

| Trick | Why |
|---|---|
| **selective precision**: router computed in float32, rest in bfloat16 | the softmax's exponentials are unstable in low precision; float32 only where needed keeps the speed |
| **smaller initialisation** (weights scaled by 0.1) | fewer early divergences |
| **expert dropout** 0.4 inside experts during fine-tuning (0.1 elsewhere) | experts have many parameters and overfit small fine-tuning sets |
| **expert parallelism**: each device holds some experts; tokens are exchanged all-to-all | scales parameters with the number of devices |

Results: Switch-Base reached T5-Base quality **7× faster** at the same FLOPs per token, and a 1.6T-parameter Switch-C was trained. Compared with top-2 MoE at the same compute, Switch (top-1) was faster per step and reached better quality per unit of wall-clock time.

<figure markdown="span" class="slide-fig">
  ![Switch Transformer layer routing to one expert](img/slides/c102-switch.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> The Switch Transformer routes each token to a single expert. <span class="slide-src">LCS2 Lecture 10.2, slide 7 (Yatin Nandwani, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Switch-Base reaching T5-Base quality 7 times faster](img/slides/c102-speedup.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Switch-Base reaches T5-Base quality 7× faster (Fedus et al., 2021). <span class="slide-src">LCS2 Lecture 10.2, slide 18 (Yatin Nandwani, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

### 8. Mixtral 8x7B

Mixtral (Jiang et al., 2024) replaces every FFN of a Mistral-7B-style model with **8 experts** and top-2 routing. Attention weights are shared, so the total is **46.7B parameters**, not 56B, and each token uses **12.9B** (two experts plus the shared parts). It matched or beat LLaMA-2-70B on most benchmarks while using about 5× fewer active parameters per token.

What the routing analysis found:

- experts do **not** specialise by topic (biology, philosophy, code, maths get similar expert distributions);
- they specialise by **syntax**: e.g. `self` in Python, indentation, and consecutive tokens often go to the same expert;
- on **knowledge-intensive** tasks the MoE gains most (more parameters store more facts); on **reasoning** tasks it gains less than its total size would suggest.

### 9. Dense vs MoE on our small GPT

!!! question "Why do this?"
    To see on a model we can train here what the load-balancing loss does, and whether a sparse model beats a dense one at the same compute per token.

**Setup.** Five 4-layer GPTs with \(d = 128\), trained identically for 2,000 steps (32 × 128 tokens per step) on text8; only the FFN of every block differs. The MoE layers have 8 experts, each the size of the dense FFN, and a linear router; the balance loss is the Switch loss above with \(\alpha = 0.01\).

| Model | total parameters | active per token | held-out loss, step 500 | step 1,000 | step 2,000 |
|---|---|---|---|---|---|
| dense FFN | 1.83M | 1.83M | 5.993 | 5.640 | **5.397** |
| dense, FFN 2× wider | 2.36M | 2.36M | 5.979 | 5.643 | **5.391** |
| MoE top-2 of 8 + balance loss | 5.53M | 2.37M | 6.062 | 5.680 | 5.419 |
| MoE top-2 of 8, no balance loss | 5.53M | 2.37M | 6.030 | 5.652 | 5.400 |
| Switch top-1 of 8, capacity factor 1.25 | 5.53M | 1.84M | 6.169 | 5.826 | 5.558 |

<figure markdown="span">
  ![Held-out loss of each model minus the dense model's, and the share of tokens routed to each expert with and without the balance loss](img/moe-runs.svg){ width="700" }
  <figcaption>(a) Loss relative to the dense model: in this short run the MoE models are slightly behind, and the gap shrinks with training. (b) Without the balance loss, two experts per layer take over 80% of the routed tokens and several experts receive none (collapse); with it, every expert gets a share close to uniform.</figcaption>
</figure>

What we found, honestly:

- **The balance loss prevents collapse.** Without it, routing collapsed in every layer: in layer 1, 97% of tokens chose expert 1 and 86% chose expert 8 among their two experts, while four experts were chosen by under 1% of tokens. With it, every expert in every layer received between 8% and 21% of the routed tokens (uniform is 12.5%). The Switch model's balance was even closer to uniform (10–15% each), and its capacity buffers dropped 6.7% of tokens at step 500 and none by step 2,000.
- **Sparse did not beat dense here.** At 2,000 steps, top-2 MoE (5.53M parameters, 2.37M active) is 0.02 nats **worse** than a dense model with the same active size (5.391), and Switch is 0.16 worse than the dense model of equal compute. Each expert sees only a fraction of the tokens, so in a short run it is under-trained; the gap shrinks steadily (top-2 vs dense: 0.069 at step 500, 0.021 at step 2,000). The MoE gains in the papers come from much larger models trained for far more tokens (Switch: 7× faster pre-training to the same quality at billions of parameters). With 8M training tokens and 2,000 steps we could not reach that regime.
- **Collapse did not hurt the loss yet.** The collapsed model even scored slightly better (5.400 vs 5.419), because the balance loss constrains routing early on. Collapse matters at scale: experts that receive no tokens are wasted parameters, and a few overloaded experts limit throughput and overflow their capacity.

!!! failure "Drawback"
    MoE reduces compute per token but **not memory**: all experts must be loaded. And neither scaling nor MoE addresses the other big cost of serving LLMs: attention over long contexts, whose KV cache grows with length, layers and heads.

!!! success "What came next"
    Make attention itself cheaper: KV caching, grouped-query attention and FlashAttention in [Efficient Attention](efficient-attention.md).
## Code

=== "From scratch"

    ```python
    import numpy as np
    rng = np.random.default_rng(0)
    softplus = lambda z: np.log1p(np.exp(z))

    def noisy_top_k(X, Wg, Wn, k, train=True, b=0.0):
        """Shazeer et al. (2017): H = XWg + eps * softplus(XWn); keep top-k; softmax over them."""
        H = X @ Wg + b
        if train: H = H + rng.normal(size=H.shape) * softplus(X @ Wn)
        top = np.argsort(-H, axis=1)[:, :k]
        G = np.full_like(H, -np.inf); np.put_along_axis(G, top, np.take_along_axis(H, top, 1), 1)
        G = np.exp(G - G.max(1, keepdims=True)); return G / G.sum(1, keepdims=True), H

    def balance_loss(H, G):
        """Switch Transformer: n * sum_i f_i * P_i (equals 1 when routing is uniform)."""
        n = H.shape[1]; P = np.exp(H - H.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
        f = np.bincount(G.argmax(1), minlength=n) / len(G)
        return n * np.sum(f * P.mean(0))

    def moe_layer(X, experts, G):
        Y = np.zeros_like(X)
        for i, (W1, W2) in enumerate(experts):
            rows = np.nonzero(G[:, i])[0]                     # only the tokens routed to expert i
            if len(rows): Y[rows] += G[rows, i, None] * (np.maximum(0, X[rows] @ W1) @ W2)
        return Y

    d, n, k, T = 16, 4, 2, 1000
    X = rng.normal(size=(T, d))
    experts = [(rng.normal(0, 0.1, (d, 4 * d)), rng.normal(0, 0.1, (4 * d, d))) for _ in range(n)]
    Wn = np.zeros((d, n))
    Wg = rng.normal(0, 0.1, (d, n))
    for name, b in [("balanced router ", 0.0), ("expert 1 favoured", np.array([1.5, 0, 0, 0]))]:
        G, H = noisy_top_k(X, Wg, Wn, k, train=False, b=b)
        load = (G > 0).mean(0)
        print(name, "share of tokens per expert", load.round(2), "balance loss %.2f" % balance_loss(H, G))
    Y = moe_layer(X, experts, G)
    print("expert evaluations: %d of %d (dense)" % ((G > 0).sum(), T * n))

    # One token from the text: logits (2.0, 0.5, 1.5, -1.0), k = 2
    H = np.array([2.0, 0.5, 1.5, -1.0]); top = np.argsort(-H)[:2]; w = np.exp(H[top]) / np.exp(H[top]).sum()
    print("experts", top + 1, "weights", w.round(3))          # experts [1 3] weights [0.622 0.378]

    # Fitting a scaling law L(N) = (Nc / N)^alpha from small runs: a straight line in log-log space
    N = np.array([1e6, 3e6, 1e7, 3e7, 1e8]); L = (8.8e13 / N) ** 0.076            # Kaplan's fitted law
    slope, intercept = np.polyfit(np.log(N), np.log(L), 1)
    print("fitted alpha = %.3f, Nc = %.2e" % (-slope, np.exp(intercept / -slope)))  # 0.076, 8.80e+13
    ```

=== "Hugging Face"

    ```python
    import torch
    from transformers import MixtralConfig, MixtralForCausalLM

    cfg = MixtralConfig(vocab_size=8000, hidden_size=128, intermediate_size=512, num_hidden_layers=4,
                        num_attention_heads=4, num_key_value_heads=4, num_local_experts=8, num_experts_per_tok=2,
                        output_router_logits=True, router_aux_loss_coef=0.01)
    torch.manual_seed(0); m = MixtralForCausalLM(cfg)

    total = sum(p.numel() for p in m.parameters())
    one_expert = sum(p.numel() for n, p in m.named_parameters() if "experts" in n) // (8 * 4)
    active = total - 4 * (8 - 2) * one_expert           # 6 unused experts per layer per token
    print("total %.2fM, active per token %.2fM" % (total / 1e6, active / 1e6))   # total 8.61M, active per token 3.89M

    x = torch.randint(0, 8000, (2, 64))
    out = m(x, labels=x)
    print("LM loss %.3f, load-balancing aux loss %.3f" % ((out.loss - 0.01 * out.aux_loss).item(), out.aux_loss.item()))
    # LM loss 9.029, load-balancing aux loss 2.014   (HF counts both top-2 picks: uniform = 2.0)
    probs = out.router_logits[0].softmax(-1)               # layer 0 router: (tokens, 8 experts)
    top2 = probs.topk(2, -1).indices
    print("tokens per expert in layer 0:", torch.bincount(top2.flatten(), minlength=8).tolist())
    # tokens per expert in layer 0: [18, 27, 33, 24, 26, 39, 39, 50]   (128 tokens x 2 picks)
    ```

=== "PyTorch"

    ```python
    import torch, torch.nn as nn, torch.nn.functional as F

    class SparseMoE(nn.Module):
        """Replaces a Transformer FFN: E experts, top-k noisy gating, Switch balance loss, optional capacity."""
        def __init__(self, d, E=8, k=2, noisy=True, capacity_factor=None):
            super().__init__()
            self.E, self.k, self.noisy, self.cf = E, k, noisy, capacity_factor
            self.experts = nn.ModuleList([nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
                                          for _ in range(E)])
            self.w_gate = nn.Linear(d, E, bias=False); self.w_noise = nn.Linear(d, E, bias=False)
            nn.init.zeros_(self.w_noise.weight)

        def forward(self, x):
            B, T, D = x.shape; x = x.reshape(-1, D); n = len(x)
            logits = self.w_gate(x)
            if self.noisy and self.training:
                logits = logits + torch.randn_like(logits) * F.softplus(self.w_noise(x))
            top_v, top_i = logits.topk(self.k, -1)
            gates = torch.zeros_like(logits).scatter(1, top_i, top_v.softmax(-1))
            probs = logits.softmax(-1)                                   # Switch loss: E * sum f_i P_i
            f = torch.bincount(top_i[:, 0], minlength=self.E).float() / n
            self.aux_loss = self.E * (f * probs.mean(0)).sum()
            out = torch.zeros_like(x)
            for e, expert in enumerate(self.experts):
                rows = gates[:, e].nonzero().squeeze(1)
                if self.cf is not None:                                  # overflow tokens are dropped
                    rows = rows[: int(self.cf * n * self.k / self.E)]
                if len(rows): out[rows] += gates[rows, e, None] * expert(x[rows])
            return out.view(B, T, D)

    torch.manual_seed(0)
    moe = SparseMoE(128, E=8, k=2)
    x = torch.randn(4, 32, 128)
    y = moe(x); (y.pow(2).mean() + 0.01 * moe.aux_loss).backward()
    print(tuple(y.shape), "aux %.3f" % moe.aux_loss.item(),
          "router grad norm %.4f" % moe.w_gate.weight.grad.norm().item())   # (4, 32, 128) aux 1.012 router grad norm 0.0078
    # In a GPT block: replace  x = x + ffn(ln2(x))  with  x = x + moe(ln2(x)),
    # and add 0.01 * sum of the layers' aux_loss to the language-model loss (as in our experiment).
    ```

=== "TensorFlow"

    ```python
    import numpy as np, tensorflow as tf

    class TopKMoE(tf.keras.layers.Layer):
        def __init__(self, d, E=4, k=2):
            super().__init__(); self.E, self.k = E, k
            self.gate = tf.keras.layers.Dense(E, use_bias=False)
            self.experts = [tf.keras.Sequential([tf.keras.layers.Dense(4 * d, "gelu"), tf.keras.layers.Dense(d)])
                            for _ in range(E)]
        def call(self, x):                                       # x: (tokens, d)
            logits = self.gate(x)
            top_v, top_i = tf.math.top_k(logits, self.k)
            w = tf.nn.softmax(top_v)                             # softmax over the k chosen experts
            gates = tf.reduce_sum(tf.one_hot(top_i, self.E) * w[..., None], 1)    # (tokens, E), k non-zeros
            f = tf.reduce_mean(tf.one_hot(top_i[:, 0], self.E), 0); P = tf.reduce_mean(tf.nn.softmax(logits), 0)
            self.add_loss(0.01 * self.E * tf.reduce_sum(f * P))  # Switch load-balancing loss
            # for clarity every expert runs on every token here; real kernels gather only routed tokens
            return tf.add_n([gates[:, e:e + 1] * self.experts[e](x) for e in range(self.E)]), gates

    # toy regression: 4 clusters of inputs, each needs a different function -> experts should specialise
    rng = np.random.default_rng(0); d = 8
    centres = rng.normal(0, 3, (4, d)); c = rng.integers(0, 4, 4000)
    X = (centres[c] + rng.normal(size=(4000, d))).astype("float32")
    Y = np.stack([np.sin(X[:, 0]), X[:, 1] ** 2 / 5, -X[:, 2], np.cos(X[:, 3])], 1)[np.arange(4000), c][:, None].astype("float32")
    moe = TopKMoE(d); head = tf.keras.layers.Dense(1); opt = tf.keras.optimizers.Adam(3e-3)
    for step in range(1501):
        idx = rng.integers(0, 4000, 256)
        with tf.GradientTape() as tape:
            h, gates = moe(X[idx]); loss = tf.reduce_mean((head(h) - Y[idx]) ** 2) + tf.add_n(moe.losses)
        vars_ = moe.trainable_variables + head.trainable_variables
        opt.apply_gradients(zip(tape.gradient(loss, vars_), vars_))
        if step % 500 == 0: print(step, round(float(loss), 4))    # 0 4.1568 | 500 0.0443 | 1000 0.0206 | 1500 0.0198
    _, gates = moe(X)
    top1 = np.argmax(gates.numpy(), 1)
    print("cluster -> most used expert:", [int(np.bincount(top1[c == j], minlength=4).argmax()) for j in range(4)])
    # cluster -> most used expert: [0, 0, 2, 1]   (three experts used; two clusters share expert 0)
    ```

All four tabs were run on CPU (NumPy, Transformers, PyTorch, TensorFlow). The PyTorch tab is the MoE layer used in our text8 runs; the Hugging Face tab builds a tiny randomly initialised Mixtral (8.61M parameters, 3.89M active per token) to show the router outputs and auxiliary loss.

## Exam-style questions

??? question "Q1. A model has α_N = 0.076. By what factor does the loss change when N grows 100×? How much bigger must N be to cut the loss by 25%?"
    \(L \propto N^{-0.076}\): \(100^{-0.076} = 10^{-0.152} = 0.705\), a 29.5% drop. For \(L_2/L_1 = 0.75\): \(N_2/N_1 = 0.75^{-1/0.076} = e^{0.2877/0.076} = e^{3.785} \approx 44\times\).

??? question "Q2. Estimate the training compute of GPT-3 (175B parameters, 300B tokens) and of LLaMA-2-7B (2T tokens). Which used more?"
    \(C \approx 6ND\). GPT-3: \(6 \times 1.75\times10^{11} \times 3\times10^{11} = 3.15\times10^{23}\) FLOPs. LLaMA-2-7B: \(6 \times 7\times10^{9} \times 2\times10^{12} = 8.4\times10^{22}\) FLOPs, 3.75× less. GPT-3 saw 1.7 tokens per parameter, LLaMA-2-7B 286.

??? question "Q3. Derive the Chinchilla compute-optimal split from L = E + A/N^α + B/D^β with C = 6ND, and evaluate the exponents for α = 0.34, β = 0.28."
    Substitute \(D = C/(6N)\) and set \(dL/dN = 0\): \(\alpha A N^{-\alpha-1} = \beta B 6^{\beta} C^{-\beta} N^{\beta-1}\), so \(N^{\alpha+\beta} \propto C^{\beta}\): \(N_{\text{opt}} \propto C^{\beta/(\alpha+\beta)} = C^{0.28/0.62} = C^{0.45}\) and \(D_{\text{opt}} \propto C^{0.55}\). Both grow roughly as \(\sqrt{C}\): a 10× bigger budget should buy about 2.8× more parameters and 3.5× more tokens (Kaplan's 0.73/0.27 would say 5.4× and 1.9×).

??? question "Q4. Using the Chinchilla fit, compute the loss of a 1B model trained on 20B tokens and on 200B tokens. What does the difference tell you?"
    \(A/N^{\alpha} = 406.4/(10^9)^{0.34} = 406.4/1{,}148 = 0.354\). \(B/D^{\beta}\): \(410.7/(2\times10^{10})^{0.28} = 410.7/766 = 0.536\); for \(2\times10^{11}\): \(410.7/1{,}460 = 0.281\). Losses: \(1.69 + 0.354 + 0.536 = 2.580\) and \(1.69 + 0.354 + 0.281 = 2.325\). 10× more data cuts the loss by 0.255 nats, but the model term 0.354 stays: past a point only a bigger model helps. (LLaMA-style over-training buys a smaller, cheaper-to-serve model at extra training cost.)

??? question "Q5. Per-token accuracy rises from 0.6 to 0.9 smoothly with scale. What does exact match on a 10-token answer do? Why does this matter for 'emergence'?"
    Exact match \(= p^{10}\): \(0.6^{10} = 0.006\), \(0.7^{10} = 0.028\), \(0.8^{10} = 0.107\), \(0.9^{10} = 0.349\). It is near zero for most of the range and then rises steeply, which on a log-scale x-axis looks like a sudden ability. The underlying per-token skill improved smoothly the whole time (Schaeffer et al., 2023): a non-linear metric manufactures the jump.

??? question "Q6. Router logits for one token are (1.0, 3.0, 0.0, 2.0, −1.0, 2.5, 0.5, 1.5). Give the top-2 gate weights. What fraction of the expert FLOPs of a dense 8-expert mixture does this token use?"
    Top-2: experts 2 (3.0) and 6 (2.5). Weights \(e^{3}/(e^{3}+e^{2.5}) = 20.09/(20.09 + 12.18) = 0.622\) and \(0.378\) (the same as any pair 0.5 apart). The token runs 2 of 8 experts: 25% of the expert FLOPs; total parameters touched in the layer are 2/8 of the experts plus the router.

??? question "Q7. Compute the Switch balance loss (α = 0.01, n = 4) when f = (0.4, 0.3, 0.2, 0.1) and P = (0.35, 0.3, 0.2, 0.15). Which expert's router probability gets the largest push down?"
    \(n\sum f_i P_i = 4\,(0.14 + 0.09 + 0.04 + 0.015) = 4 \times 0.285 = 1.14\); loss \(= 0.0114\) (uniform would give 0.0100). \(\partial \mathcal{L}/\partial P_i = \alpha n f_i\), largest for expert 1 (\(f_1 = 0.4\)): the gradient lowers the probability of the most-loaded expert most.

??? question "Q8. 4,096 tokens, 16 experts, capacity factor 1.0 and 1.5. The busiest expert receives 400 tokens. How many tokens are dropped? What is the cost of the larger factor?"
    Capacity \(= 4{,}096/16 \times \text{CF}\): 256 at CF = 1.0, 384 at CF = 1.5. Dropped from the busiest expert: \(400 - 256 = 144\) and \(400 - 384 = 16\). Cost: every expert buffer is padded to 384 slots, so the layer's expert compute and memory are 1.5× the balanced amount, even for experts that received fewer tokens.

??? question "Q9. Mixtral 8x7B has 46.7B parameters but 12.9B active per token. Explain both numbers, and say which one sets GPU memory and which sets FLOPs."
    Each of the 32 layers has 8 expert FFNs and one shared attention block; embeddings are shared too. Total = shared (attention, embeddings, norms) + 8 × expert FFNs ≈ 46.7B, less than 8 × 7B = 56B because attention is not replicated. Active = shared + 2 × expert FFNs ≈ 12.9B, because top-2 routing runs two experts per token. **Memory** is set by the total (all experts must be loaded: about 93 GB in fp16); **FLOPs per token** by the active count (about \(2 \times 12.9\)B), close to a 13B dense model.

## Further learning

<a class="video-card" href="https://www.youtube.com/watch?v=wbG71yjomgY">
  <img src="https://img.youtube.com/vi/wbG71yjomgY/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LLMs | Mixture of Experts-I | Lec 10.1</span>
    <span class="video-card__meta">LCS2 IIT Delhi · YouTube</span>
    <span class="video-card__text">The history of mixtures of experts, gating and the sparsely-gated MoE layer with noisy top-k routing.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=ZrhfnJY9Gjs">
  <img src="https://img.youtube.com/vi/ZrhfnJY9Gjs/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LLMs | Mixture of Experts-II | Lec 10.2</span>
    <span class="video-card__meta">LCS2 IIT Delhi · YouTube</span>
    <span class="video-card__text">Load balancing, the Switch Transformer, capacity and Mixtral's routing analysis. This post adds dense vs MoE runs on text8.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=S7GOt85DWBs">
  <img src="https://img.youtube.com/vi/S7GOt85DWBs/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LLMs | Scaling Laws | Lec 11</span>
    <span class="video-card__meta">LCS2 IIT Delhi · YouTube</span>
    <span class="video-card__text">Kaplan and Chinchilla scaling laws and the emergence debate. This post fits a power law to our own four GPTs.</span>
  </span>
</a>

## References

1. Course slides: *Large Language Models, Lecture 9: Mixture of Experts* and *Lecture 11: Scaling Laws* (K. Ghosh), adapted from LCS2, IIT Delhi, ELL881/AIL821.
2. J. Kaplan et al. (2020). *Scaling Laws for Neural Language Models.* arXiv:2001.08361.
3. J. Hoffmann et al. (2022). *Training Compute-Optimal Large Language Models.* NeurIPS (Chinchilla).
4. T. Besiroglu, E. Erdil, M. Barnett, J. You (2024). *Chinchilla Scaling: A replication attempt.* arXiv:2404.10102.
5. J. Wei et al. (2022). *Emergent Abilities of Large Language Models.* TMLR.
6. R. Schaeffer, B. Miranda, S. Koyejo (2023). *Are Emergent Abilities of Large Language Models a Mirage?* NeurIPS.
7. R. A. Jacobs, M. I. Jordan, S. J. Nowlan, G. E. Hinton (1991). *Adaptive Mixtures of Local Experts.* Neural Computation 3(1).
8. N. Shazeer et al. (2017). *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer.* ICLR.
9. D. Lepikhin et al. (2021). *GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding.* ICLR.
10. W. Fedus, B. Zoph, N. Shazeer (2022). *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity.* JMLR.
11. A. Q. Jiang et al. (2024). *Mixtral of Experts.* arXiv:2401.04088.
12. Z. Chen, Y. Deng, Y. Wu, Q. Gu, Y. Li (2022). *Towards Understanding the Mixture-of-Experts Layer in Deep Learning.* NeurIPS.
13. Hugging Face Transformers documentation: *Mixtral* (`MixtralConfig`, `router_aux_loss_coef`).
