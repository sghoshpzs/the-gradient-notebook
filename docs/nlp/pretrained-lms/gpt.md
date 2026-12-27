---
title: "GPT: Causal LM Pre-training & In-Context Learning"
status: deep
description: "How GPT works: causal language model pre-training on a Transformer decoder, what changed from GPT-1 to GPT-3, and why in-context learning works."
---

[BERT](bert.md) learns excellent representations, but it cannot write a sentence. <span class="def">**GPT** (Generative Pre-trained Transformer) keeps only the Transformer **decoder**, trains it to predict the next token on a very large amount of raw text, and gets a model you can **sample** text from.</span> Scaled up, the same model learns new tasks from a few examples in its prompt, with no weight updates: **in-context learning**. This post builds:

- why we pre-train at all, and how to turn a Transformer into a generative model of sentences (the **causal mask**);
- GPT-1, GPT-2 and GPT-3, and what changed between them;
- what goes into pre-training: data curation, the token stream, the hyper-parameters, with a small GPT trained on text8 for this series;
- in-context learning: what it is, how to make it work better, and two explanations of **why** it works, one of them tested in code.

!!! abstract "Syllabus"
    **Large Language Models, Unit 2:** GPT; pre-training vs fine-tuning. **Unit 3:** pre-training of causal LMs and in-context learning (Lecture 13, part 1). **Generative AI Applications, Module 1:** language models, GPT-1/2/3, training types. **Deep Learning:** generative pre-trained transformer. **Introduction to Generative AI, Unit 2:** introduction to LLMs.

    **Prerequisites:** [Transformer Architecture](../transformers/transformer.md) (masked self-attention, the decoder block), [N-gram Language Models](../language-models/ngram-language-models.md) (chain rule, perplexity), [Subword Tokenization](../foundations/subword-tokenization.md), [Contextual Embeddings & BERT](bert.md).

!!! info "The experiments on this page"
    - **Our GPT:** 4 decoder blocks, \(d = 256\), 4 heads, 128-token context, SentencePiece BPE vocabulary of 8,000 (from the [tokenization post](../foundations/subword-tokenization.md)), tied input/output embeddings: **5,240,320 parameters**, the same count as a Hugging Face `GPT2LMHeadModel` of that shape. Trained on text8 (95% of its 21.7M tokens for training, the last 5% held out) for 6,000 steps of 32 × 128 tokens (24.6M tokens, about 1.2 epochs) with AdamW, peak learning rate \(1.5\times10^{-3}\), warm-up and cosine decay, on 4 CPU cores. The same model is used in [Decoding Strategies](decoding-strategies.md).
    - **In-context regression:** a 4-layer Transformer (\(d = 64\)) trained on random linear-regression tasks given in its prompt (Garg et al., 2022), and a one-layer **linear** self-attention model compared with one step of gradient descent (von Oswald et al., 2023). Both are small enough to train in minutes.

## Why do we need pre-training?

Start from a contrast. Humans generalise from very few examples: after *C-A-T → T-A-C*, everyone answers *D-O-G → G-O-D*, because they bring a lifetime of knowledge. Classical machine learning instead learns every task **from scratch**, so it needs a large labelled dataset per task. The web, however, holds trillions of words of **unlabelled** text.

**Pre-training** uses that text to learn general knowledge of language once, so that each later task needs little or no labelled data. For a language model the "label" is free: it is simply the next word. ChatGPT-style assistants are built in three stages:

| Stage | What it teaches | Data |
|---|---|---|
| **1. Pre-training** (this post) | language, facts, most of the "reasoning power" | billions to trillions of tokens of raw web text |
| **2. Instruction tuning** (a later post) | to follow natural-language instructions | thousands to millions of (task, instruction, output) examples |
| **3. Alignment, e.g. RLHF** | to give the answers humans prefer | thousands of prompts with human or reward-model preferences |

## How the ideas evolved

```mermaid
flowchart TD
    B["BERT: masked LM, encoder only"] -- "not a generative model:<br/>can't sample a sentence" --> G["Generative model of sentences<br/>p(s) = Π p(t_j+1 | t_1..t_j)"]
    G -- "RNN encoder: sequential, slow" --> C["Transformer + causal mask<br/>GPT-1, 2018"]
    C -- "still fine-tuned per task" --> Z["Scale: GPT-2, 2019<br/>zero-shot from the prompt"]
    Z -- "zero-shot is weak" --> F["GPT-3, 2020<br/>few-shot in-context learning"]
    F -- "can't follow instructions" --> I["Instruction tuning"]
    style F fill:#3c5ac8
    F["<span style='color:#fff'>GPT-3, 2020<br/>few-shot in-context learning</span>"]
```

## 1. A generative model of sentences

!!! question "Why needed?"
    BERT's masked language model fills in blanks, but it gives no probability for a whole sentence and no way to **sample** one. To generate text we need a model from which sentences can be drawn.

By the chain rule of probability, any sentence \(s = (t_1, \dots, t_m)\) has probability

\[
p(s) = p_1(t_1)\prod_{j=1}^{m-1} p_{j+1}\big(t_{j+1}\mid t_1, \dots, t_j\big),
\]

where each \(p_{j+1}(\cdot\mid t_1, \dots, t_j)\) is a distribution over the vocabulary. <span class="def">A model that provides all these conditional distributions is **autoregressive**, and sampling from it is easy, because each \(p_j\) is just a softmax over the vocabulary</span>:

1. sample \(t_1 \sim p_1\);
2. for each later step, sample \(t_{j+1} \sim p_{j+1}(\cdot\mid t_1, \dots, t_j)\), append it, repeat.

This is exactly the [n-gram language model](../language-models/ngram-language-models.md) without the Markov cut-off: the condition is the **whole** prefix, not the last \(n-1\) words. How to choose each token (greedy, sampling, top-p) is the subject of [Decoding Strategies](decoding-strategies.md).

!!! example "Worked example: our text8 GPT scores three sentences"
    Each row is \(p_{j+1}(t_{j+1}\mid t_1, \dots, t_j)\) read from the model; the product is the probability of the sentence given its first token *the* (or *country*).

    | sentence | next-token probabilities | \(\log_{10} p\) |
    |---|---|---|
    | *the* city is the capital of the country | city 0.0040 · is 0.0756 · the 0.1289 · capital 0.0434 · of 0.3251 · the 0.4542 · country 0.0289 | **−8.14** |
    | *the* capital is the city of the country | capital 0.0010 · is 0.0240 · the 0.1878 · city 0.0136 · of 0.2384 · the 0.1330 · country 0.0249 | −10.30 |
    | *country* the of capital the is city the | the 0.0405 · of 0.0001 · capital 0.0002 · the 0.0346 · is 0.0014 · city 0.0001 · the 0.0562 | −18.71 |

    The same eight words in a scrambled order are \(10^{10}\) times less likely. After *capital*, the model gives *of* 33%: it has learned the phrase *the capital of*.

### What should compute the \(p_j\)?

Put a `BOS` (beginning-of-sequence) token in front, run a network over *BOS The cat ran*, and read the distribution \(p_{j+1}\) from the output vector \(e_j\) at position \(j\) through an output matrix \(W\). There are three choices of network:

| Network | \(p_{j+1}\) depends on | Verdict |
|---|---|---|
| Transformer encoder, **full** attention mask | every token, **including** \(t_{j+1}, t_{j+2}, \dots\) | ✗ the answer leaks in: the model copies the next token instead of predicting it |
| **RNN** | \(h_j\), which summarises \(t_1, \dots, t_j\) | ✓ correct, but \(h_{j+1}\) needs \(h_j\): training time grows with length and cannot be parallelised ([RNN post](../sequence/rnn.md)) |
| Transformer with a **causal mask** | only \(t_1, \dots, t_j\) | ✓ correct **and** every position is computed in parallel |

<span class="def">The **causal mask** sets the attention score from position \(i\) to every later position \(k > i\) to \(-\infty\) before the softmax, so those weights are exactly 0 (the masked self-attention of the [Transformer decoder](../transformers/transformer.md#7-masked-self-attention))</span>:

\[
\operatorname{Attn}(Q,K,V) = \operatorname{softmax}\!\Big(\frac{QK^\top}{\sqrt{d_k}} + M\Big)V, \qquad M_{ik} = \begin{cases} 0 & k \le i \\ -\infty & k > i .\end{cases}
\]

Our NumPy check in the [Code](#code) section confirms it: changing token 8 leaves the outputs at positions 0–7 identical.

<figure markdown="span" class="slide-fig">
  ![Transformer encoder with a causal attention mask producing p1..p4](img/slides/l13-causal-mask.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> With a causal mask, one Transformer pass gives every next-token distribution p_j at once. <span class="slide-src">LLM Lecture 13, slide 14 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

### The pre-training objective

Maximise the log-likelihood of every next token in the corpus, i.e. minimise the average cross-entropy

\[
\mathcal{L}(\theta) = -\frac{1}{N}\sum_{j} \log p_\theta\big(t_{j+1}\mid t_1, \dots, t_j\big).
\]

Thanks to the causal mask, **one sequence of 128 tokens gives 128 training examples in one forward pass**: position 1 predicts token 2, position 2 predicts token 3, and so on. That is why decoder-only training is so efficient. For *I love machine learning*: row 1 (*I*) predicts *love*, row 2 (*I love*) predicts *machine*, row 3 predicts *learning*, row 4 predicts whatever comes next.

## 2. GPT-1, GPT-2, GPT-3

!!! question "Why needed?"
    The same recipe, scaled up three times, changed how models are used: from "fine-tune for each task" to "describe the task in the prompt".

All three are stacks of Transformer **decoder** blocks without cross-attention (there is no encoder): masked multi-head self-attention, then a position-wise feed-forward network, each with a residual connection and layer normalisation.

| | GPT-1 (2018) | GPT-2 (2019) | GPT-3 (2020) |
|---|---|---|---|
| layers × width | 12 × 768 | 48 × 1600 (largest) | 96 × 12,288 (largest) |
| parameters | 117M | 1.5B | 175B |
| context | 512 | 1024 | 2048 |
| data | BooksCorpus (~5 GB, 7,000 books) | WebText, 40 GB (pages linked from Reddit) | 570 GB filtered Common Crawl + books, Wikipedia, WebText2 (300B tokens seen) |
| tokenizer | BPE, 40k merges | byte-level BPE, 50,257 | byte-level BPE, 50,257 |
| how it is used | **fine-tune** on each task | **zero-shot**: describe the task in text | **few-shot in-context learning** |

- **GPT-1** (Radford et al., 2018) proved the recipe: pre-train a causal LM, then fine-tune the whole model on each task with a small new output layer, turning each task into one token sequence (for entailment: `start premise $ hypothesis extract`). It beat task-specific models on 9 of 12 benchmarks.
- **GPT-2** (2019) moved layer norm to the **input** of each sub-layer (pre-LN, more stable when deep), and showed that a big LM can do tasks **zero-shot** if the task is written as text: append *TL;DR:* to an article and it summarises. OpenAI first withheld the full model because of misuse concerns.
- **GPT-3** (Brown et al., 2020) showed that at 175B parameters the model can learn a task from **a few examples placed in the prompt**, without any gradient update, and that this ability grows with model size.

??? example "Worked example: where do 175 billion parameters come from?"
    Each decoder block has about \(12d^2\) parameters: \(4d^2\) in attention (\(W_Q, W_K, W_V, W_O\), each \(d \times d\)) and \(8d^2\) in the feed-forward network (\(d \times 4d\) and \(4d \times d\)). Biases and layer norms are tiny. Add the embedding table \(|V| \times d\):

    | model | \(L\) | \(d\) | \(12Ld^2\) | \(\lvert V\rvert d\) | total | reported |
    |---|---|---|---|---|---|---|
    | GPT-1 | 12 | 768 | 84.9M | 40,478 × 768 = 31.1M | **116M** | 117M |
    | GPT-2 XL | 48 | 1600 | 1,474.6M | 50,257 × 1600 = 80.4M | **1.55B** | 1.5B |
    | GPT-3 | 96 | 12,288 | 173.9B | 50,257 × 12,288 = 0.6B | **174.6B** | 175B |
    | ours | 4 | 256 | 3.1M | 8,000 × 256 = 2.0M | **5.2M** | 5,240,320 |

    For big models the embedding is negligible; parameters grow with \(L d^2\).

## 3. Pre-training in practice

!!! question "Why needed?"
    "Train on the internet" hides most of the work. There are four groups of decisions.

| Decision | Choices |
|---|---|
| **Data** | which sources; how to clean, de-duplicate and filter them |
| **Tokenization** | tokenizer type and vocabulary size ([subword post](../foundations/subword-tokenization.md)) |
| **Architecture** | number of layers, hidden size, number of heads, maximum sequence length |
| **Optimizer** | Adam / AdamW / Adafactor; learning rate, warm-up and decay, \(\beta\) values, batch size |

### Data curation and filtering

```mermaid
flowchart TD
    A["scrape the web: HTML pages"] --> B["parse HTML, remove tags and boilerplate"]
    B --> C["de-duplicate pages (exact and near-duplicate)"]
    C --> D["remove non-informative documents:<br/>logs, error pages, spam"]
    D --> E["remove outliers: documents with<br/>a weird token distribution"]
    E --> F["optional: a classifier scores quality<br/>(GPT-3: 'looks like WebText / books?')"]
    F --> G["tokenize and pack into a stream"]
```

De-duplication matters more than it looks: repeated documents are memorised, waste compute, and leak test sets into training.

### The token stream

Documents have different lengths, but training wants fixed-length blocks. So every document is tokenized, an end-of-text token is appended (`<|endoftext|>` in GPT-2), and **all documents are concatenated into one long stream** that is cut into blocks of the context length. A block may therefore start in the middle of one document and end in the middle of the next; the end-of-text token tells the model where the boundary is. Our text8 model does the same: 100M characters → one stream of 21.7M tokens → random 128-token windows.

<figure markdown="span" class="slide-fig">
  ![Documents concatenated into one token stream separated by endoftext](img/slides/l13-token-stream.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Documents are joined into one long token stream, separated by an end-of-text token. <span class="slide-src">LLM Lecture 13, slide 18 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

### Our GPT on text8

| | GPT-3 175B | our text8 GPT |
|---|---|---|
| layers / \(d\) / heads | 96 / 12,288 / 96 | 4 / 256 / 4 |
| context | 2,048 | 128 |
| vocabulary | 50,257 (byte-level BPE) | 8,000 (SentencePiece BPE) |
| tokens seen | 300B | 24.6M |
| batch | 3.2M tokens | 4,096 tokens (32 × 128) |
| optimizer | Adam, \(\beta = (0.9, 0.95)\), warm-up, cosine decay, weight decay 0.1 | AdamW, \(\beta = (0.9, 0.95)\), 200 warm-up steps, cosine decay, weight decay 0.1 |
| peak learning rate | \(0.6\times10^{-4}\) | \(1.5\times10^{-3}\) (small models tolerate larger rates) |

<figure markdown="span">
  ![Training curve of our GPT](img/gpt-training.svg){ width="680" }
  <figcaption>Cross-entropy per token while pre-training our GPT (6,000 steps, 66 minutes on 4 CPU cores). The loss starts at ln 8000 = 8.99, a uniform guess over the vocabulary, drops fastest in the first million tokens (word frequencies, common phrases) and is still falling slowly at the end: the model is under-trained, as small runs usually are.</figcaption>
</figure>

| measure on held-out text | value |
|---|---|
| loss per token (last 5% of text8) | 4.696 nats → **perplexity 110 per token** |
| perplexity per **word** on the last 500k words of text8 (1.288 tokens per word) | **406** |
| Kneser–Ney bigram on the same 500k words ([n-gram post](../language-models/ngram-language-models.md)) | 395.7 |

Per word, our small GPT is roughly level with a Kneser–Ney bigram. That is less impressive than it sounds for the n-gram: the n-gram model maps the 4.8% of test words it has never seen to a single `<UNK>` token and so never pays for spelling them, while the GPT must predict every rare word piece by piece. A fair conclusion is that a 5M-parameter Transformer trained for an hour matches a well-smoothed count model, and that the gains of neural LMs come with scale. Our [LSTM](../sequence/lstm-gru.md) results on Penn Treebank showed the same pattern at small scale (LSTM 121 vs Kneser–Ney trigram 154).

## 4. What pre-trained models can and can't do

!!! question "Why needed?"
    A pre-trained LM is not yet an assistant. Knowing what it does by default explains why the next two stages exist.

**They imitate their training text.** GPT-2's paper found English–French translation pairs that occur naturally on web pages (*"I'm not the cleverest man in the world, but like they say in French: Je ne suis pas un imbecile [I'm not a fool]"*). Given a prompt that looks like the start of such text, the model continues it in the same style. Given the first lines of a poem, LLaMA-3-8B continues the poem.

**They can't follow instructions.** For example, prompted with *"Write a poem that describes a sun getting dipped in chocolate. It should be a haiku…"*, the base model **repeats the instruction** over and over instead of writing a haiku. Its training data contains very few "instruction → answer" pairs, so "continue this text" means "write more instructions".

Two ways to make them useful:

1. **In-context learning** (this post): show examples of the task in the prompt.
2. **Instruction tuning**: fine-tune on (instruction, output) pairs. In the FLAN results, instruction-tuned models beat untuned ones by a growing margin as training compute grows.

## 5. In-context learning

!!! question "Why needed?"
    Fine-tuning needs labelled data, compute and one model copy per task. If the model can learn the task from the prompt, one frozen model serves every task.

<span class="def">**In-context learning (ICL)** means learning a task from \(k\) demonstrations written inside the prompt, with the parameters **frozen**.</span> A prompt has a template, \(k\) filled-in demonstrations, and the new query:

```text
Review: Delicious food!       Sentiment: Positive     ┐
Review: The food is awful.    Sentiment: Negative     │ k demonstrations
Review: Terrible dishes!      Sentiment: Negative     ┘
Review: Good meal!            Sentiment:              ← new query; the model writes "Positive"
```

| Setting | Demonstrations in the prompt |
|---|---|
| zero-shot | 0 (only a task description) |
| one-shot | 1 |
| few-shot | typically 2–64, as many as fit in the context |

GPT-3's key finding: few-shot ability **emerges with scale**. On many tasks the 175B model's few-shot accuracy approached fine-tuned models, while small models barely benefited from demonstrations. The takeaway: **ICL is an emergent property of pre-trained models**.

<figure markdown="span" class="slide-fig">
  ![In-context learning: k demonstrations and a query fed to a frozen LLM](img/slides/l13-icl.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> In-context learning: demonstrations and a new query in the prompt, model weights frozen. <span class="slide-src">LLM Lecture 13, slide 22 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

### Making ICL better during pre-training

ICL improves when the pre-training data contains **related documents next to each other**, so the model learns to use earlier text in its context. In-context pre-training (Shi et al., 2024) retrieves similar documents and packs them into the same training sequence, instead of concatenating random documents. The takeaways: **diverse** pre-training corpora help ICL, and **clustered** data (similar examples occurring together) helps ICL.

### Making ICL better at inference: choose the demonstrations

Which \(k\) examples go into the prompt matters a lot. **KATE** (Liu et al., 2022) embeds the query and all training examples with a sentence encoder such as RoBERTa, and picks the \(k\) **nearest neighbours** by cosine similarity:

\[
\operatorname{score}(x) = \Big\langle \frac{e(x)}{\lVert e(x)\rVert}, \frac{e(q)}{\lVert e(q)\rVert} \Big\rangle ,
\]

where \(e(\cdot)\) is the sentence embedding, \(q\) the query and \(x\) a candidate example. For the query *"What county is Frederick, MD in?"*, the selected demonstration is *"What county is Duluth, Minnesota in? → St. Louis County"*, and GPT-3 answers *Frederick County*.

A better similarity metric can be **learned**: EPR (Rubin et al., 2022) scores candidate demonstrations by how much they raise the LM's probability of the correct answer, then trains a retriever with **contrastive learning** (top-scored candidates as positives, low-scored ones as hard negatives). The open question, "how can you make this set diverse?", matters because the \(k\) nearest neighbours are often near-duplicates of each other; methods that trade similarity against diversity (such as maximal marginal relevance) usually help.

<figure markdown="span" class="slide-fig">
  ![Choosing in-context examples nearest to the query](img/slides/l13-icl-knn.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Choosing the demonstrations nearest to the query in embedding space. <span class="slide-src">LLM Lecture 13, slide 24 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

## 6. Why does in-context learning work?

!!! question "Why needed?"
    No weights change, yet the model behaves as if it had learned. Two explanations are studied; we test the second one.

GPT-3 motivates the question: given *(apples are red) (bananas are yellow) (grapes are ??)* it says *purple*; given *(lemons are sour) (cranberries are bitter) (grapes are ??)* it says *sweet*. The demonstrations don't teach new facts. They tell the model **which task** (colour or taste) is being asked.

**Claim 1: ICL is implicit Bayesian inference** (Xie et al., 2022). Pre-training text is a mixture of documents, each generated by some hidden "concept" (topic, format, task). To predict the next token well, the model must infer the concept from the context. A few-shot prompt is just a document whose concept is the task, so the model infers it and continues accordingly:

\[
p(\text{output}\mid\text{prompt}) = \int p(\text{output}\mid\text{concept}, \text{prompt})\, p(\text{concept}\mid\text{prompt})\, d(\text{concept}).
\]

**Claim 2: Transformers learn in context by gradient descent** (von Oswald et al., 2023; Akyürek et al., 2023). On a simple problem, the forward pass of a Transformer can carry out the steps of a learning algorithm on the demonstrations.

The setting: each prompt is a new linear-regression task. Draw a weight vector \(\theta^{*}\), draw inputs \(x^{(1)}, \dots, x^{(n)}\) and a query \(x^{(n+1)}\), and give the model the tokens \([x^{(i)}; y^{(i)}]\) with \(y^{(i)} = \langle\theta^{*}, x^{(i)}\rangle\), plus \([x^{(n+1)}; 0]\). The model must output \(y^{(n+1)}\). Plain gradient descent on the loss \(R(\theta) = \frac{1}{2n}\sum_i (y^{(i)} - \theta^\top x^{(i)})^2\) would update

\[
\theta_{t+1} = \theta_t - \eta\,\nabla_\theta R(\theta_t), \qquad \nabla_\theta R(\theta) = -\frac{1}{n}\sum_{i}\big(y^{(i)} - \theta^\top x^{(i)}\big)x^{(i)} .
\]

??? note "Derivation: one layer of linear self-attention can do one gradient step"
    Remove the softmax (**linear attention**). Choose \(W_K\) and \(W_Q\) to read out the \(x\) part of each token and \(W_V\) to read out the \(y\) part, scaled by \(\eta\). The attention output for the query token is then

    \[
    \sum_{i=1}^{n} (W_V e_i)\,(W_K e_i)^\top (W_Q e_q) = \frac{\eta}{n}\sum_i y^{(i)}\, x^{(i)\top} x^{(n+1)} .
    \]

    Starting gradient descent from \(\theta_0 = 0\), the gradient is \(-\frac{1}{n}\sum_i y^{(i)}x^{(i)}\), so one step gives \(\theta_1 = \frac{\eta}{n}\sum_i y^{(i)}x^{(i)}\) and the prediction \(\theta_1^\top x^{(n+1)} = \frac{\eta}{n}\sum_i y^{(i)}x^{(i)\top}x^{(n+1)}\): **the same expression**. Each additional layer can perform another step, so an \(L\)-layer linear Transformer can match \(L\) steps of (a variant of) gradient descent. Von Oswald et al. prove that such weights are a stationary point of training, and find that trained models land there.

We tested both parts of the claim.

**Test 1: a trained Transformer learns regression in context.** We trained a 4-layer softmax Transformer (\(d = 64\), causal mask) for 20,000 steps on fresh random tasks in \(d = 5\) dimensions, with 1 to 20 demonstrations per prompt, then **froze** it and gave it 2,000 new tasks per prompt length.

<figure markdown="span">
  ![In-context linear regression](img/icl-regression.svg){ width="680" }
  <figcaption>Error on the query point as the number of in-context examples grows (2,000 new tasks per point; error divided by d, so predicting 0 scores about 1). The frozen Transformer's error falls steadily as demonstrations are added, close to least squares for small n and far below 3-nearest-neighbours and one plain gradient step. Least squares is exact once n ≥ 5 because the data are noiseless; the Transformer gets close (0.015 at n = 20) but not exact.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Linear transformer layers as gradient-descent steps](img/slides/l13-icl-gd.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Each linear self-attention layer can perform one gradient-descent step on the in-context examples. <span class="slide-src">LLM Lecture 13, slide 30 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

| in-context examples \(n\) | 1 | 3 | 5 | 10 | 20 |
|---|---|---|---|---|---|
| Transformer (frozen) | 0.854 | 0.483 | 0.210 | 0.042 | **0.015** |
| least squares | 0.819 | 0.405 | 0.000 | 0.000 | 0.000 |
| one GD step (\(\eta = 1\), from 0) | 7.12 | 2.25 | 1.26 | 0.609 | 0.322 |
| 3-nearest neighbours | 2.03 | 1.34 | 0.941 | 0.564 | 0.412 |

No weight changed between rows: the model **learned a learning algorithm** during training and runs it on each new prompt. It does much better than one gradient step, so a 4-layer softmax Transformer is doing something closer to several steps or a least-squares-like solver.

**Test 2: one layer of linear attention *is* one gradient step.** We trained a single linear self-attention layer (three free \(6\times6\) matrices \(W_Q, W_K, W_V\), no softmax) on the same tasks with \(n = 20\), and compared it with one GD step from \(\theta_0 = 0\), choosing the step size \(\eta\) that minimises the error.

| on 5,000 new tasks | value |
|---|---|
| mean squared error, trained linear-attention layer | 1.1475 |
| mean squared error, one GD step with the best \(\eta = 0.76\) | 1.1488 |
| correlation between their predictions | **0.9994** |
| mean squared difference between their predictions | 0.0048 |

Gradient training of the attention weights found (almost exactly) the gradient-descent solution from the derivation. This supports the claim for linear attention on regression; whether large softmax LLMs do the same on language tasks is still debated, and the Bayesian view and the gradient-descent view are not mutually exclusive.

!!! failure "Drawback"
    A pre-trained GPT continues text; it does not follow instructions, and ICL is sensitive to which examples are chosen, their order, and the format of the prompt. Every demonstration also uses context and compute on every call. And the model only gives distributions: how to turn them into text is a separate choice.

!!! success "What came next"
    [Decoding Strategies](decoding-strategies.md) turn the distributions into text (greedy, beam, temperature, top-k, top-p), and [instruction tuning](../adapting-llms/instruction-tuning.md) fine-tunes the model to follow instructions directly. Encoder–decoder models (BART, T5) combine BERT's bidirectional encoder with GPT's generative decoder.

## Code

=== "From scratch"

    ```python
    import numpy as np
    rng = np.random.default_rng(0)

    def layer_norm(x, eps=1e-5):
        return (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + eps)

    def causal_self_attention(x, Wq, Wk, Wv, Wo, h):
        T, d = x.shape; dk = d // h
        q, k, v = [(x @ W).reshape(T, h, dk).transpose(1, 0, 2) for W in (Wq, Wk, Wv)]
        scores = q @ k.transpose(0, 2, 1) / np.sqrt(dk)          # (h, T, T)
        scores += np.triu(np.full((T, T), -np.inf), k=1)         # causal mask: no peeking ahead
        w = np.exp(scores - scores.max(-1, keepdims=True)); w /= w.sum(-1, keepdims=True)
        return (w @ v).transpose(1, 0, 2).reshape(T, d) @ Wo

    def gpt_forward(ids, P):
        x = P["tok"][ids] + P["pos"][: len(ids)]
        for B in P["blocks"]:                                     # pre-LN decoder blocks
            x = x + causal_self_attention(layer_norm(x), *B["attn"], h=P["h"])
            x = x + np.maximum(0, layer_norm(x) @ B["W1"]) @ B["W2"]
        return layer_norm(x) @ P["tok"].T                        # tied output layer -> logits

    def lm_loss(ids, P):                                         # mean -log p(t_{j+1} | t_1..t_j)
        z = gpt_forward(ids[:-1], P)
        z = z - z.max(-1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(-1, keepdims=True))
        return -logp[np.arange(len(ids) - 1), ids[1:]].mean()

    V, d, h, L, ctx = 50, 32, 4, 2, 16
    g = lambda *s: rng.normal(0, 0.02, s)
    P = {"tok": g(V, d), "pos": g(ctx, d), "h": h,
         "blocks": [{"attn": [g(d, d) for _ in range(4)], "W1": g(d, 4 * d), "W2": g(4 * d, d)}
                    for _ in range(L)]}
    ids = rng.integers(0, V, 12)
    print("loss at init %.3f  (ln V = %.3f)" % (lm_loss(ids, P), np.log(V)))   # 3.905 (3.912)

    ids2 = ids.copy(); ids2[8] = (ids2[8] + 1) % V                # change a future token
    print("positions 0-7 unchanged:",
          np.allclose(gpt_forward(ids, P)[:8], gpt_forward(ids2, P)[:8]))   # True

    def sample(prompt, n, P, T=1.0):                             # autoregressive generation
        ids = list(prompt)
        for _ in range(n):
            z = gpt_forward(np.array(ids[-ctx:]), P)[-1] / T
            p = np.exp(z - z.max()); p /= p.sum()
            ids.append(int(rng.choice(V, p=p)))
        return ids
    ```

=== "Hugging Face"

    ```python
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel

    # The same shape as our text8 model: 8k vocabulary, 4 layers, d = 256, 4 heads, 128 context
    cfg = GPT2Config(vocab_size=8000, n_positions=128, n_embd=256, n_layer=4, n_head=4)
    model = GPT2LMHeadModel(cfg)                       # random init: pre-training starts here
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters")   # 5,240,320

    x = torch.randint(0, 8000, (2, 128))
    out = model(input_ids=x, labels=x)                 # labels are shifted inside the model
    print(round(out.loss.item(), 3))                   # 9.05, close to ln(8000) = 8.99
    out.loss.backward()                                # one pre-training step would follow

    # With internet access, GPT2LMHeadModel.from_pretrained("gpt2") loads the 124M model.
    ```

=== "PyTorch"

    ```python
    import math, torch, torch.nn as nn, torch.nn.functional as F

    class Block(nn.Module):
        def __init__(s, d, h):
            super().__init__(); s.h = h
            s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
            s.qkv, s.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
            s.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        def forward(s, x):
            B, T, D = x.shape
            q, k, v = s.qkv(s.ln1(x)).split(D, 2)
            q, k, v = [t.view(B, T, s.h, D // s.h).transpose(1, 2) for t in (q, k, v)]
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)     # causal mask
            x = x + s.proj(y.transpose(1, 2).reshape(B, T, D))
            return x + s.ff(s.ln2(x))

    class GPT(nn.Module):
        def __init__(s, V, d=256, L=4, h=4, ctx=128):
            super().__init__()
            s.tok, s.pos = nn.Embedding(V, d), nn.Embedding(ctx, d)
            s.blocks = nn.ModuleList([Block(d, h) for _ in range(L)])
            s.ln, s.head = nn.LayerNorm(d), nn.Linear(d, V, bias=False)
            s.head.weight = s.tok.weight                                    # tied embeddings
            for p in s.parameters():
                if p.dim() == 2: nn.init.normal_(p, 0, 0.02)
        def forward(s, idx):
            x = s.tok(idx) + s.pos(torch.arange(idx.shape[1]))
            for b in s.blocks: x = b(x)
            return s.head(s.ln(x))

    def train(model, ids, steps=6000, B=32, T=128, lr=1.5e-3):
        """ids: one long LongTensor of token ids (all documents concatenated)."""
        opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
        for step in range(steps):
            for g in opt.param_groups:                                      # warm-up + cosine
                g["lr"] = lr * min(1, (step + 1) / 200) * 0.5 * (1 + math.cos(math.pi * step / steps))
            ix = torch.randint(len(ids) - T - 1, (B,))
            x = torch.stack([ids[i:i + T] for i in ix])
            y = torch.stack([ids[i + 1:i + T + 1] for i in ix])            # targets: shifted by one
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    ```

=== "TensorFlow"

    ```python
    import numpy as np, tensorflow as tf
    V, T, d, h, L = 8000, 128, 256, 4, 4

    def block(x):
        a = tf.keras.layers.LayerNormalization()(x)
        a = tf.keras.layers.MultiHeadAttention(h, d // h)(a, a, use_causal_mask=True)
        x = x + a
        f = tf.keras.layers.LayerNormalization()(x)
        f = tf.keras.layers.Dense(4 * d, activation="gelu")(f)
        return x + tf.keras.layers.Dense(d)(f)

    class TokPos(tf.keras.layers.Layer):
        def build(self, _):
            self.tok = tf.keras.layers.Embedding(V, d); self.pos = tf.keras.layers.Embedding(T, d)
        def call(self, ids):
            return self.tok(ids) + self.pos(tf.range(tf.shape(ids)[1]))

    ids = tf.keras.Input((None,), dtype="int32")
    x = TokPos()(ids)
    for _ in range(L):
        x = block(x)
    logits = tf.keras.layers.Dense(V)(tf.keras.layers.LayerNormalization()(x))
    model = tf.keras.Model(ids, logits)
    model.compile(tf.keras.optimizers.AdamW(1e-3),
                  tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True))

    data = np.load("ids.npy")[:200_000].astype("int32")       # SentencePiece-encoded text8
    starts = np.random.default_rng(0).integers(0, len(data) - T - 1, 256)
    X = np.stack([data[s:s + T] for s in starts]); Y = np.stack([data[s + 1:s + T + 1] for s in starts])
    hist = model.fit(X, Y, batch_size=32, epochs=2, verbose=0)  # targets = inputs shifted by one
    print(model.count_params(), hist.history["loss"])          # 7,296,320 [8.385, 7.32]
    ```

All four tabs were run on CPU (NumPy, Transformers 5.27, PyTorch 2.15, TensorFlow 2.22). The PyTorch tab is the code that trained the model on this page; the TensorFlow model is larger (7.3M parameters) only because it does not tie the input and output embeddings, and was trained for two quick epochs on 256 windows as a smoke test.

## Exam-style questions

??? question "Q1. Why can't BERT be used to generate text, and what makes GPT a generative model?"
    BERT is trained to fill masked positions using context on both sides; it never defines \(p(t_{j+1}\mid t_1..t_j)\), so there is no left-to-right distribution to sample from. GPT factorises \(p(s) = \prod_j p(t_{j+1}\mid t_{\le j})\) with a causal mask, so every conditional is a softmax over the vocabulary and sentences can be sampled one token at a time.

??? question "Q2. Compare a full-attention encoder, an RNN and a causal Transformer as ways to compute the p_j."
    Full attention: \(p_{j+1}\) can see \(t_{j+1}\) itself, so training leaks the answer and the model learns to copy (invalid). RNN: correct (\(h_j\) depends only on the prefix) but sequential, \(O(n)\) dependent steps per sequence, so training does not parallelise. Causal Transformer: correct and parallel: all \(n\) positions are trained in one pass; the cost is \(O(n^2)\) attention.

??? question "Q3. Write the causal mask for 4 tokens. If the raw scores of row 3 are (1, 2, 0.5, 3), what are the attention weights?"
    \(M\) has 0 on and below the diagonal and \(-\infty\) above. Row 3 (the third token) keeps positions 1–3: scores (1, 2, 0.5, −∞). Softmax: \(e^1 = 2.718\), \(e^2 = 7.389\), \(e^{0.5} = 1.649\); total 11.756 → (0.231, 0.629, 0.140, 0).

??? question "Q4. How many training examples does one sequence of 1,024 tokens give a causal LM? Why is this an advantage over BERT?"
    1,023 next-token predictions (every position except the last predicts its successor), all in one forward pass. BERT's MLM predicts only the 15% masked tokens, about 154 per 1,024-token sequence, so it gets less training signal per sequence.

??? question "Q5. Estimate the parameters of a decoder with L = 24, d = 1024, |V| = 50,257."
    \(12Ld^2 = 12 \times 24 \times 1{,}048{,}576 = 302.0\)M; embeddings \(50{,}257 \times 1024 = 51.5\)M; total ≈ **353M** (GPT-2 Medium is reported as 345M–355M).

??? question "Q6. Describe how pre-training data is prepared and packed."
    Scrape HTML, extract text, de-duplicate, remove non-informative documents (logs, errors) and outliers (unusual token distributions), optionally filter with a quality classifier; tokenize; append an end-of-text token to every document; concatenate everything into one stream; cut it into context-length blocks. Blocks can span document boundaries; the end-of-text token marks them.

??? question "Q7. Our GPT reaches a held-out loss of 4.696 nats per token at 1.288 tokens per word. Compute the token and word perplexities."
    Token perplexity \(= e^{4.696} = 109.5\). Per word: the loss per word is \(4.696 \times 1.288 = 6.05\) nats (on the 500k-word test, 4.664 × 1.288 = 6.007), so word perplexity \(= e^{6.007} \approx 406\). Perplexities in different units must be converted before they are compared.

??? question "Q8. What is in-context learning? How does it differ from fine-tuning?"
    Learning a task from \(k\) demonstrations placed in the prompt, with **frozen** weights; the "learning" happens in the forward pass and disappears after the call. Fine-tuning updates weights with gradients on labelled data and is permanent. ICL needs no training but uses context length and compute on every call and is sensitive to example choice and order.

??? question "Q9. How can the choice of in-context examples be improved at inference time?"
    Retrieve demonstrations similar to the query (KATE): embed query and candidates with a sentence encoder, score by cosine similarity \(\langle e(x)/\lVert e(x)\rVert, e(q)/\lVert e(q)\rVert\rangle\), take the top \(k\). Better: learn the similarity with a contrastive retriever trained on which examples help the LM (EPR). Also add diversity so the \(k\) examples are not near-duplicates.

??? question "Q10. Show that one linear self-attention layer can compute the prediction of one gradient-descent step for linear regression from θ₀ = 0."
    GD on \(R(\theta) = \frac{1}{2n}\sum_i(y_i - \theta^\top x_i)^2\) from 0: \(\theta_1 = \frac{\eta}{n}\sum_i y_i x_i\), prediction \(\frac{\eta}{n}\sum_i y_i x_i^\top x_q\). Linear attention for the query token: \(\sum_i (W_V e_i)(W_K e_i)^\top(W_Q e_q)\). Choosing \(W_K, W_Q\) to extract \(x\) and \(W_V\) to extract \(\eta y/n\) gives exactly \(\frac{\eta}{n}\sum_i y_i x_i^\top x_q\). Our trained linear-attention layer matched the best one-step GD (η = 0.76) with prediction correlation 0.9994.

## Further learning

<a class="video-card" href="https://www.youtube.com/watch?v=xGL15KimKL4">
  <img src="https://img.youtube.com/vi/xGL15KimKL4/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LLMs | Pre-training of Causal LMs and In-context Learning | Lec 12.1</span>
    <span class="video-card__meta">LCS2 IIT Delhi · YouTube</span>
    <span class="video-card__text">The lecture behind the slides: generative modelling with a causal mask, pre-training data, in-context learning and why it works. This post adds GPT-1/2/3, a GPT trained on text8, and the regression experiments.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=QxFI3T_tvNw">
  <img src="https://img.youtube.com/vi/QxFI3T_tvNw/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LLMs | Pre-training Strategies | Lec 7</span>
    <span class="video-card__meta">LCS2 IIT Delhi · YouTube</span>
    <span class="video-card__text">The three pre-training families (decoders, encoders, encoder–decoders) that place GPT next to BERT and T5.</span>
  </span>
</a>

## References

1. Course slides: *Large Language Models, Lecture 13: Pre-training of Causal LMs, In-context Learning & Instruction Tuning* (K. Ghosh), adapted from LCS2, IIT Delhi, ELL881/AIL821.
2. Course slides: *Generative AI Applications, Module 1* (N. K. S.): language models, GPT-1/2/3, training types.
3. D. Jurafsky & J. H. Martin, *Speech and Language Processing* (3rd ed. draft), Ch. 9 "The Transformer" and Ch. 10 "Large Language Models".
4. A. Radford, K. Narasimhan, T. Salimans, I. Sutskever (2018). *Improving Language Understanding by Generative Pre-Training* (GPT-1).
5. A. Radford et al. (2019). *Language Models are Unsupervised Multitask Learners* (GPT-2).
6. T. Brown et al. (2020). *Language Models are Few-Shot Learners.* NeurIPS (GPT-3).
7. J. Liu et al. (2022). *What Makes Good In-Context Examples for GPT-3?* DeeLIO (KATE).
8. O. Rubin, J. Herzig, J. Berant (2022). *Learning To Retrieve Prompts for In-Context Learning.* NAACL (EPR).
9. W. Shi et al. (2024). *In-Context Pretraining: Language Modeling Beyond Document Boundaries.* ICLR.
10. S. M. Xie, A. Raghunathan, P. Liang, T. Ma (2022). *An Explanation of In-context Learning as Implicit Bayesian Inference.* ICLR.
11. J. von Oswald et al. (2023). *Transformers Learn In-Context by Gradient Descent.* ICML.
12. E. Akyürek et al. (2023). *What Learning Algorithm is In-Context Learning? Investigations with Linear Models.* ICLR.
13. S. Garg, D. Tsipras, P. Liang, G. Valiant (2022). *What Can Transformers Learn In-Context? A Case Study of Simple Function Classes.* NeurIPS.
