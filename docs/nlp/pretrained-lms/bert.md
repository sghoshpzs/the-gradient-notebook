---
title: "Contextual Embeddings & BERT: ELMo, Masked LM & Fine-tuning"
status: deep
description: "From ELMo to BERT: contextual embeddings, masked language modelling, next sentence prediction and fine-tuning, with a small BERT trained as an example."
---

[Word2Vec](../embeddings/word2vec.md) gives every word one vector, whatever the sentence. <span class="def">**Contextual embeddings** compute a word's vector from the sentence around it, using a language model trained on raw text.</span> This post follows that idea from **ELMo** (a biLSTM language model used as a feature extractor) to **BERT** (a Transformer encoder pre-trained with a masked language model and then fine-tuned), the model that started the "pre-train, then fine-tune" era of NLP. It builds:

- why static vectors are not enough, and how ELMo mixes the layers of a biLSTM LM into one vector per token;
- the three families of pre-trained Transformers (encoders, decoders, encoder–decoders);
- BERT in detail: masked LM with the 80/10/10 rule, next sentence prediction, the input embeddings, pre-training and fine-tuning recipes;
- a small BERT trained on text8 for this post: what it predicts, whether its vectors really depend on context, and how much pre-training helps sentiment classification.

!!! abstract "Syllabus"
    **Large Language Models, Unit 2:** BERT and its applications. **Unit 3:** pre-training strategies: ELMo, encoder, decoder and encoder–decoder pre-training (Lecture 9). **Deep Learning:** pre-trained Transformers (BERT).

    **Prerequisites:** [Transformer Architecture](../transformers/transformer.md) (self-attention, the encoder block), [LSTM & GRU](../sequence/lstm-gru.md) (for ELMo), [Word2Vec](../embeddings/word2vec.md), [Subword Tokenization](../foundations/subword-tokenization.md).

!!! info "The experiments on this page"
    - **Our small BERT:** 4 encoder blocks, \(d = 256\), 4 heads, pre-LN, the 8,000-piece SentencePiece BPE vocabulary of the [tokenization post](../foundations/subword-tokenization.md) plus `[MASK]`, `[CLS]`, `[PAD]`: **5,315,907 parameters**, the same shape as [our GPT](gpt.md). Pre-trained with masked LM only (no NSP) on the same 95% of text8, 3,000 steps of 32 sequences × 128 tokens (12.3M tokens, about 0.6 epochs), on 4 CPU cores.
    - **Fine-tuning:** SST-2 (Stanford Sentiment Treebank, binary; 6,920 training and 1,821 test sentences), lower-cased and spelled the text8 way (digits as words, no punctuation). The same classifier is trained from the pre-trained weights and from random weights.

## Why do we need contextual representations?

*"You shall know a word by the company it keeps"* (Firth, 1957) is the idea behind [Word2Vec](../embeddings/word2vec.md): a word's vector is learned from its contexts. But Word2Vec and GloVe then give each word **one vector**, the same in every sentence. Firth's fuller statement (1935) goes further: *"the complete meaning of a word is always contextual, and no study of meaning apart from a complete context can be taken seriously."*

| Sentence | Static vector (Word2Vec) | Contextual vector |
|---|---|---|
| *A **bat** flew out of the cave.* | the same vector for both | one vector (animal) |
| *He hit the ball with a **bat**.* | | a different vector (club) |
| *I **record** the **record**.* | the same vector for both | a verb vector and a noun vector |

The representation of a word should depend on the sentence it appears in. The solution: run a **language model** over the sentence and use its hidden states as word vectors.

## How the ideas evolved

```mermaid
flowchart TD
    W["Static word vectors<br/>Word2Vec, GloVe (2013–14)"] -- "one vector per word, whatever the context" --> E["ELMo (2018)<br/>biLSTM language model states"]
    E -- "LSTMs are sequential; left and right LMs<br/>are trained separately; used only as features" --> G["GPT-1 (2018)<br/>pre-train a whole Transformer, fine-tune it"]
    G -- "left-to-right only: no right context" --> B["BERT (2018)<br/>masked LM: deeply bidirectional encoder"]
    B -- "cannot generate text" --> N["GPT-2/3 for generation,<br/>BART/T5 for both"]
    style B fill:#3c5ac8
    B["<span style='color:#fff'>BERT (2018)<br/>masked LM: deeply bidirectional encoder</span>"]
```

## 1. ELMo: Embeddings from Language Models

!!! question "Why needed?"
    Replace the lookup table of static vectors with vectors **computed from the whole sentence** by a deep language model.

ELMo (Peters et al., 2018) trains a two-layer **bidirectional LSTM language model** on raw text (the 1B Word Benchmark), freezes it, and uses its internal states as contextual word vectors.

**Input layer: characters, not words.** Each token is spelled out, passed through a character CNN (2,048 character n-gram filters), two highway layers, and a linear projection to 512 dimensions. This gives \(x_k\) (also written \(h_{k,0}\)). Because it starts from characters, ELMo has **no out-of-vocabulary words**: misspellings and new words still get a vector, and morphology (*-ing*, *un-*) is visible.

**Two language models over the same sentence:**

- the **forward LM** reads left to right and predicts each token from its prefix: \(p(t_k \mid t_1, \dots, t_{k-1})\);
- the **backward LM** reads right to left and predicts each token from its suffix: \(p(t_k \mid t_{k+1}, \dots, t_N)\).

They share the token representation (\(\Theta_x\)) and the softmax layer (\(\Theta_s\)) but have separate LSTMs (\(\overrightarrow{\Theta}_{LSTM}\), \(\overleftarrow{\Theta}_{LSTM}\)), and are trained jointly by maximising

\[
\sum_{k=1}^{N}\Big(\log p\big(t_k \mid t_1, \dots, t_{k-1}; \Theta_x, \overrightarrow{\Theta}_{LSTM}, \Theta_s\big) + \log p\big(t_k \mid t_{k+1}, \dots, t_N; \Theta_x, \overleftarrow{\Theta}_{LSTM}, \Theta_s\big)\Big).
\]

An example on the corpus *I love NLP*: the forward LM pays \(-\log P(\textit{love}\mid I) - \log P(\textit{NLP}\mid I, \textit{love})\), the backward LM pays \(-\log P(\textit{love}\mid \textit{NLP}) - \log P(I\mid \textit{NLP}, \textit{love})\), and the total loss is their sum. No labels are needed.

**From layers to one vector.** With \(L = 2\) LSTM layers, each token \(k\) has \(2L + 1\) representations, collected as \(L + 1\) vectors

\[
R_k = \{\,\mathbf{h}^{LM}_{k,j} \mid j = 0, \dots, L\,\}, \qquad \mathbf{h}^{LM}_{k,j} = [\overrightarrow{\mathbf{h}}^{LM}_{k,j}; \overleftarrow{\mathbf{h}}^{LM}_{k,j}], \quad \mathbf{h}^{LM}_{k,0} = \mathbf{x}_k .
\]

Each downstream task learns its own **softmax-normalised layer weights** \(s^{task}_j\) and a scale \(\gamma^{task}\):

\[
\mathrm{ELMo}^{task}_k = \gamma^{task}\sum_{j=0}^{L} s^{task}_j\,\mathbf{h}^{LM}_{k,j}.
\]

<figure markdown="span">
  ![ELMo: character CNN, two biLSTM layers with forward and backward states, and a task-specific weighted sum of the three layers](img/elmo-architecture.svg){ width="700" }
  <figcaption>ELMo on <i>I record the record</i>. Left: the pre-trained biLM. Each token is spelled through a character CNN (<i>h</i><sub>k,0</sub>); each biLSTM layer holds a forward state (blue, reads left to right) and a backward state (orange, reads right to left), concatenated into <i>h</i><sub>k,j</sub>. Right: for token <i>k</i> (the second <i>record</i>), a task mixes the three layers with softmax weights <i>s</i><sub>j</sub> (values from the worked example below) and a scale γ. The two <i>record</i>s get different vectors because their LSTM states differ.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![ELMo forward and backward LMs over the word cute](img/slides/l09-elmo-architecture.webp){ width="380" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> ELMo's forward and backward LSTM language models; the hidden states at every layer together represent the word. <span class="slide-src">LLM Lecture 9, slide 7 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

!!! example "Worked example: combining the layers"
    For the word *love*: character-CNN output \(h_0 = [0.2, 0.5, 0.8]\), biLSTM layer 1 \(h_1 = [0.7, 0.1, 0.4]\), layer 2 \(h_2 = [0.9, 0.8, 0.2]\).

    Suppose a task learns raw weights \(w = (0, 1, 0.5)\). The softmax gives \(s = (e^0, e^1, e^{0.5})/(1 + 2.718 + 1.649) = (0.186, 0.506, 0.307)\). With \(\gamma = 1\):

    | dimension | \(0.186\,h_0\) | \(+\;0.506\,h_1\) | \(+\;0.307\,h_2\) | ELMo |
    |---|---|---|---|---|
    | 1 | 0.037 | 0.354 | 0.277 | **0.668** |
    | 2 | 0.093 | 0.051 | 0.246 | **0.390** |
    | 3 | 0.149 | 0.202 | 0.062 | **0.413** |

    A syntax-heavy task (POS tagging) would learn more weight on layer 1; a meaning-heavy task (word sense) more on layer 2. Peters et al. found exactly this split: the first biLSTM layer is better for POS tagging, the second for word sense disambiguation. The "simple version" uses only the top layer, \([\overrightarrow{h}_{k,2}; \overleftarrow{h}_{k,2}]\).

!!! note "A detail the toy example hides"
    In the real model, \(h_1\) and \(h_2\) concatenate a forward and a backward state (2 × 512 = 1,024 dimensions) while the character layer \(h_0\) has 512; ELMo duplicates \(h_0\) (\([x_k; x_k]\)) so that all three have the same size before mixing.

**Usage:** freeze the biLM, compute ELMo vectors, and concatenate them with the inputs (and sometimes outputs) of an existing task model. Adding ELMo improved the state of the art on six tasks, with relative error reductions of 6–25%:

| Task | Previous best | Baseline | Baseline + ELMo | Gain (abs. / rel.) |
|---|---|---|---|---|
| SQuAD (QA) | 84.4 | 81.1 | **85.8** | 4.7 / 24.9% |
| SNLI (entailment) | 88.6 | 88.0 | **88.7** | 0.7 / 5.8% |
| SRL (semantic roles) | 81.7 | 81.4 | **84.6** | 3.2 / 17.2% |
| Coref | 67.2 | 67.2 | **70.4** | 3.2 / 9.8% |
| NER | 91.93 | 90.15 | **92.22** | 2.06 / 21% |
| SST-5 (sentiment) | 53.7 | 51.4 | **54.7** | 3.3 / 6.8% |

!!! failure "Drawback"
    - **Shallowly bidirectional:** the two LSTMs never see each other; each position's left and right context are only concatenated at the end.
    - **Feature-based:** the task model on top is still a separate architecture, trained mostly from scratch.
    - **LSTMs are sequential**, so pre-training does not parallelise over positions.

!!! success "What came next"
    Pre-train **the whole network**, not just the input vectors, with a Transformer, then fine-tune it end to end.

## 2. From pre-trained word vectors to pre-trained models

!!! question "Why needed?"
    With word vectors, only the first layer is pre-trained; everything above it is learned from the (small) task dataset.

| Before (≈ 2017) | After (2018 →) |
|---|---|
| pre-trained word embeddings (no context) | **all, or almost all, parameters** are pre-trained |
| context is learned by an LSTM or Transformer **while training on the task** | the network learns context **during pre-training** |
| the task dataset must teach every aspect of language | the task dataset only has to teach the task |
| most parameters randomly initialised | the model is a strong initialisation, and also a probability distribution we can sample from |

Pre-training methods **hide part of the input and train the model to reconstruct it**. Which parts can be hidden depends on the architecture, which gives three families:

| Family | Attention | Pre-training | Good at | Examples |
|---|---|---|---|---|
| **Decoders** | causal (left to right) | next-token prediction | generation; can't condition on future words | GPT, LLaMA |
| **Encoders** | bidirectional | masked LM | understanding, classification, tagging | BERT, RoBERTa |
| **Encoder–decoders** | bidirectional encoder + causal decoder | span corruption / denoising | sequence-to-sequence: translation, summarisation | T5, BART |

<figure markdown="span" class="slide-fig">
  ![Decoders, encoders and encoder-decoders as pre-training architectures](img/slides/l09-three-architectures.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> The three Transformer families and how each one is pre-trained. <span class="slide-src">LLM Lecture 9, slide 13 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

## 3. BERT: deeply bidirectional pre-training

!!! question "Why needed?"
    Understanding is bidirectional. In *"Apple is my favourite **fruit** and I eat it all the time"* versus *"Apple is my favourite **brand** for buying laptops"*, the words that decide what *Apple* means come **after** it. A left-to-right model cannot use them.

Why not simply train a bidirectional Transformer as a language model? Because in a bidirectional model **every word can see itself** through the layers above: predicting word \(i\) becomes trivial copying. Directionality is what makes the standard LM a well-formed probability distribution.

BERT (Devlin et al., 2019) solves this with a different task.

<figure markdown="span">
  ![Connectivity of ELMo, GPT and BERT over four tokens and two layers](img/elmo-gpt-bert.svg){ width="700" }
  <figcaption>How each model sees context, over two layers. <b>ELMo:</b> a left-to-right and a right-to-left LSTM that never exchange information; their states are only concatenated. <b>GPT:</b> each position attends to itself and the positions to its left. <b>BERT:</b> each position attends to every position at every layer, which is only possible because the words to be predicted are hidden from the input.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Unidirectional vs bidirectional RNN language models](img/slides/l09-uni-vs-bi.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> A unidirectional model sees only the left context; a bidirectional one also sees the right. <span class="slide-src">LLM Lecture 9, slide 24 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

### Masked language modelling (MLM)

Choose **15%** of the input tokens at random, and predict the original tokens at those positions from the whole (bidirectional) context:

*I like going to the [MASK] in the evening* → **park**.

- Too little masking: very little signal per sequence, so training is expensive.
- Too much masking: not enough context left to predict from.

But `[MASK]` never appears when the model is later fine-tuned. To reduce this train/test mismatch, the chosen 15% are not always masked:

| Of the chosen tokens | Becomes | Example: *I like going to the park* |
|---|---|---|
| 80% | `[MASK]` | *I like going to the [MASK]* |
| 10% | a random token | *I like going to the store* |
| 10% | unchanged | *I like going to the park* |

The model must predict *park* in all three cases, so it cannot assume that unmasked words are correct; it has to build a good representation of **every** token. The loss is cross-entropy at the chosen positions only:

\[
\mathcal{L}_{\text{MLM}} = -\sum_{i \in \mathcal{M}} \log p_\theta\big(t_i \mid \tilde{\mathbf{t}}\big),
\]

where \(\mathcal{M}\) is the set of chosen positions and \(\tilde{\mathbf{t}}\) the corrupted input.

### Next sentence prediction (NSP)

To learn relations **between** sentences (needed for question answering and natural language inference), BERT also classifies whether sentence B really follows sentence A: 50% of pairs are consecutive (**IsNext**), 50% use a random sentence from the corpus (**NotNext**).

```text
[CLS] I enjoy read ##ing book ##s [SEP] I finish ##ed a [MASK] novel [SEP]     → IsNext
[CLS] I enjoy read ##ing book [MASK] [SEP] The dog ran [MASK] the street [SEP] → NotNext
```

(Later work, RoBERTa in particular, found NSP unnecessary and dropped it.)

**Both tasks in one network.** The two losses are added and trained together. MLM reads the output vectors at the masked positions; NSP reads only the output of `[CLS]`, written \(C\):

<figure markdown="span">
  ![BERT pre-training: embeddings, a bidirectional Transformer encoder stack, an NSP head on C and MLM heads on the masked positions](img/bert-architecture.svg){ width="700" }
  <figcaption>BERT pre-training on a sentence pair with two masked tokens. The encoder is a stack of <i>L</i> Transformer encoder blocks with no attention mask (dark lines: the attention of the first <code>[MASK]</code> to every position). The MLM head (linear + softmax over the 30k WordPiece vocabulary) is applied only at masked positions; the NSP head (linear + softmax over 2 classes) only at <i>C</i>. Highlighted outputs feed a loss; the others are ignored during pre-training.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![BERT pre-training with NSP and Mask LM, then fine-tuning on MNLI, NER, SQuAD](img/slides/l09-bert-pretrain-finetune.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> BERT pre-training (NSP and masked LM heads) and fine-tuning with the same network. <span class="slide-src">LLM Lecture 9, slide 29 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

### Input representation

BERT uses a **30,000-token WordPiece** vocabulary (30,522 in the released English model; see [WordPiece](../foundations/subword-tokenization.md#2-wordpiece)). Each input vector is the **sum** of three embeddings:

<figure markdown="span">
  ![BERT input: token, segment and position embeddings summed for each WordPiece of a sentence pair](img/bert-input-embeddings.svg){ width="660" }
  <figcaption>BERT's input for the pair <i>my dog is cute</i> / <i>he likes playing</i>. Each row is one WordPiece token: its vector (768 numbers in BERT-Base) is the sum of a token embedding, a segment embedding (A or B) and a position embedding. All three are learned lookup tables.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![BERT input: token, segment and position embeddings summed](img/slides/l09-input-representation.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> BERT's input is the sum of token, segment and position embeddings. <span class="slide-src">LLM Lecture 9, slide 27 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

`[CLS]` is a special first token whose final vector summarises the sequence (used for classification); `[SEP]` separates the two sentences; the **segment** embedding marks sentence A or B; **position** embeddings are learned (not sinusoidal).

### Pre-training details

| | BERT-Base | BERT-Large |
|---|---|---|
| layers / hidden size / heads | 12 / 768 / 12 | 24 / 1024 / 16 |
| parameters | 110M | 340M |
| data | BooksCorpus (800M words) + English Wikipedia (2,500M words) | same |
| batch | 256 sequences × 512 tokens = 131,072 tokens | same |
| steps | 1,000,000 (≈ 40 epochs over 3.3B words) | same |
| optimizer | Adam, learning rate \(10^{-4}\), weight decay 0.01, warm-up 10k steps, linear decay | same |
| hardware | 4 Cloud TPUs (16 chips), 4 days | 16 Cloud TPUs (64 chips), 4 days |

!!! note "Common mistakes"
    BERT's batch is often quoted as "131,072 **words**"; it counts **tokens** (WordPiece pieces), and the paper's actual schedule used length 128 for 90% of the steps and 512 for the last 10%. "AdamW" is close: the paper's optimizer is Adam with L2 weight decay, which most re-implementations now run as AdamW.

### Fine-tuning

!!! question "Why needed?"
    Pre-training gives a general encoder. Each task adds a tiny output layer, and **all** parameters are then trained for a few epochs on the labelled data.

| Task type | Input | Output layer |
|---|---|---|
| single sentence classification (SST-2, CoLA) | [CLS] sentence [SEP] | linear + softmax on the final [CLS] vector |
| sentence-pair classification (MNLI, QQP) | [CLS] A [SEP] B [SEP] | linear + softmax on [CLS] |
| token tagging (NER) | [CLS] sentence [SEP] | linear + softmax on **every** token |
| extractive QA (SQuAD) | [CLS] question [SEP] paragraph [SEP] | two vectors \(S\), \(E\): start and end of the answer span |

For SQuAD, BERT learns a start vector \(S\) and an end vector \(E\). The probability that paragraph token \(i\) starts the answer is a softmax over the paragraph:

\[
P_{\text{start}}(i) = \frac{e^{S\cdot T_i}}{\sum_j e^{S\cdot T_j}},
\]

where \(T_i\) is the final hidden vector of token \(i\); the end is scored the same way with \(E\), and the predicted span \((i, j)\), \(j \ge i\), maximises \(S\cdot T_i + E\cdot T_j\).

BERT set a new state of the art on 11 tasks. On GLUE (test set):

| System | MNLI | QQP | QNLI | SST-2 | CoLA | STS-B | MRPC | RTE | Avg |
|---|---|---|---|---|---|---|---|---|---|
| Pre-OpenAI best | 80.6 | 66.1 | 82.3 | 93.2 | 35.0 | 81.0 | 86.0 | 61.7 | 74.0 |
| BiLSTM + ELMo + Attn | 76.4 | 64.8 | 79.8 | 90.4 | 36.0 | 73.3 | 84.9 | 56.8 | 71.0 |
| OpenAI GPT | 82.1 | 70.3 | 87.4 | 91.3 | 45.4 | 80.0 | 82.3 | 56.0 | 75.1 |
| BERT-Base | 84.6 | 71.2 | 90.5 | 93.5 | 52.1 | 85.8 | 88.9 | 66.4 | 79.6 |
| BERT-Large | **86.7** | **72.1** | **92.7** | **94.9** | **60.5** | **86.5** | **89.3** | **70.1** | **82.1** |

The jump from GPT (75.1) to BERT-Base (79.6), at nearly the same size, is the value of **bidirectional** context.

## 4. A small BERT, trained for this post

!!! question "Why do this?"
    To see each claim with real numbers: that MLM learns useful predictions, that the vectors really depend on context, and that pre-training helps a downstream task most when labels are scarce.

We pre-trained the small BERT described at the top of the page with masked LM (80/10/10 rule, no NSP) for 3,000 steps, then ran three tests.

**1. Pre-training.** Held-out MLM loss fell from 9.00 (\(\approx \ln 8003\), a uniform guess) to **5.71** nats per masked token, and **18.8%** of masked tokens were predicted exactly (panel a below). That is a perplexity of \(e^{5.71} = 302\); RoBERTa (Liu et al., 2019) reports held-out MLM perplexities of about 3.7–4.0 for BERT-Base-sized models (loss about 1.3–1.4 nats; a different tokenizer and corpus, so only roughly comparable). Our model saw about 12.4M tokens, while BERT-Base saw about 128B (1M steps × 256 sequences × 512 tokens), some 10,000 times more.

**2. Fill in the blank.** The top-5 predictions for a `[MASK]` (probabilities in brackets):

| Input | Top predictions |
|---|---|
| the capital of france is [MASK] | it (0.139), there (0.107), which (0.019), that (0.017), a (0.015) |
| she was born in one nine [MASK] four | one (0.220), eight (0.144), nine (0.121), three (0.080), six (0.080) |
| the [MASK] river flows into the sea | river (0.090), and (0.034), of (0.030), sea (0.024), in (0.022) |
| water is made of hydrogen and [MASK] | water (0.108), one (0.016), c (0.013), the (0.010), m (0.010) |
| the cat sat on the [MASK] | of (0.078), is (0.045), on (0.031), in (0.021), and (0.019) |

Honest reading: the model has learned **syntax-level** patterns (a digit word goes in a year, a noun-ish word after *the … river*, a pronoun after *is*), but no world knowledge: *paris* and *oxygen* are nowhere near the top. Facts need much more data and parameters, which is exactly what the scaling of BERT-Base and BERT-Large bought.

**3. Are the vectors contextual?** We took three ambiguous words from text8 and, for each, 60 occurrences of each sense, labelled by keywords in the surrounding 12 words (*plant*: power/nuclear/factory… vs species/flower/seeds…; *bank*: river/shore… vs central/money/loan…; *cell*: membrane/protein/dna… vs phone/prison/battery…). We fed each occurrence with 30 words of context on each side and asked, layer by layer: does a vector lie closer to the centroid of its own sense than of the other sense (leave-one-out nearest-centroid accuracy)?

<figure markdown="span">
  ![Left: MLM loss and accuracy during pre-training. Right: sense accuracy per layer for plant, bank and cell, pre-trained vs random init.](img/bert-pretrain-senses.svg){ width="700" }
  <figcaption>(a) Masked-LM pre-training on text8. (b) Nearest-centroid word-sense accuracy of the vector of <i>plant</i>, <i>bank</i> and <i>cell</i> at each layer, for our pre-trained BERT (solid) and the same network with random weights (dotted). A static embedding gives the same vector for both senses: 50%.</figcaption>
</figure>

| Word | embedding layer | layer 1 | layer 2 | layer 3 | layer 4 | layer 4, random weights |
|---|---|---|---|---|---|---|
| plant | 65.0% | 84.2% | 85.0% | 85.8% | 85.0% | 69.2% |
| bank | 54.2% | 82.5% | 81.7% | 80.0% | 80.0% | 65.0% |
| cell | 53.3% | 72.5% | 71.7% | 73.3% | 73.3% | 62.5% |

- At the **embedding layer** the vector is the same token embedding plus a position embedding, so it is close to chance (the 65% for *plant* comes from position differences, not meaning).
- **One** layer of self-attention already separates the senses well (73–84%): the vector of *plant* now carries information from *nuclear* or *flowers* nearby.
- The **random-weight** control matters: a Transformer with random weights also mixes in the context and reaches 63–69%. Pre-training adds about 10–16 points on top of plain mixing: it learned **which** context words matter.

**4. Does pre-training help a downstream task?** We fine-tuned on SST-2 (binary sentiment), with 500, 2,000 or all 6,920 labelled sentences, from our pre-trained weights and from random weights (3 seeds each; [CLS] vector → linear layer; 3 epochs). We also tried the ELMo-style **feature-based** route: freeze the encoder, average the token vectors of a layer, and train a logistic regression on top.

| labelled sentences | fine-tuned, pre-trained (mean; 3 seeds) | fine-tuned, random init | frozen layer 2 + logistic regression, pre-trained | same, random weights |
|---|---|---|---|---|
| 500 | 62.4 (63.3, 61.0, 63.0) | 57.6 (63.4, 50.0, 59.3) | 61.4 | 57.8 |
| 2,000 | 69.9 (71.6, 66.7, 71.6) | 71.8 (72.9, 71.0, 71.6) | 64.1 | 61.0 |
| 6,920 | 78.8 (78.4, 79.5, 78.5) | 77.6 (76.5, 78.3, 77.9) | 67.3 | 62.2 |

(Test accuracy in % on the 1,821 SST-2 test sentences. Chance is 50%; the frozen-feature columns use one run, as logistic regression is deterministic.)

What we found, honestly:

- **Feature-based**, pre-training clearly helps: frozen pre-trained features beat frozen random ones by 3.1 to 5.1 points at every data size (and by 5–7 points at the embedding layer: 55.1/59.0/62.5% vs 49.9/52.3/55.5%).
- **Fine-tuned**, the gain is small and not consistent: +4.8 points with 500 labels, −1.9 with 2,000, +1.2 with all 6,920. The seed-to-seed spread (up to 13 points for random init at 500 labels) is as large as the effect.
- The reason is scale. With only 12.4M pre-training tokens and 18.8% MLM accuracy, our BERT knows little that 6,920 labelled sentences cannot teach a 5M-parameter network directly. BERT-Base's 4-point GLUE gain over GPT and its 93.5% on SST-2 came from 10,000× more pre-training. The **shape** of the result still matches the paper: pre-training helps most when labels are scarce (500 sentences), and fine-tuning beats frozen features (78.8% vs 67.3% with all the data).

!!! failure "Drawback"
    - **BERT cannot generate text.** It has no left-to-right factorisation, so there is no natural way to sample a sentence from it.
    - **Pre-train/fine-tune mismatch:** `[MASK]` appears only in pre-training.
    - **Inefficient signal:** only 15% of tokens are predicted per sequence.
    - **Fixed length** (512 tokens) and quadratic attention cost.

!!! success "What came next"
    Many variants fixed BERT's weak points: **RoBERTa** (more data, longer training, no NSP, dynamic masking), **ALBERT** (shared parameters), **DistilBERT** (distilled, 40% smaller), **ELECTRA** (learn from every token by detecting replaced tokens). For **generation**, the decoder-only line continues in [GPT: Causal LM Pre-training & In-Context Learning](gpt.md), the next post.

## Code

=== "From scratch"

    ```python
    import numpy as np
    rng = np.random.default_rng(0)
    V, MASK, d, h, L, ctx = 60, 59, 32, 4, 2, 16                    # id 59 = [MASK]

    def layer_norm(x, eps=1e-5):
        return (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + eps)

    def mask_tokens(ids, p=0.15):
        """BERT corruption: pick 15% of positions; 80% -> [MASK], 10% -> random, 10% unchanged."""
        ids = ids.copy(); labels = np.full_like(ids, -1)
        sel = rng.random(len(ids)) < p
        labels[sel] = ids[sel]
        r = rng.random(len(ids))
        ids[sel & (r < 0.8)] = MASK
        rnd = sel & (r >= 0.8) & (r < 0.9)
        ids[rnd] = rng.integers(0, MASK, rnd.sum())
        return ids, labels

    def self_attention(x, Wq, Wk, Wv, Wo):                         # NO causal mask: every token sees all
        T, _ = x.shape; dk = d // h
        q, k, v = [(x @ W).reshape(T, h, dk).transpose(1, 0, 2) for W in (Wq, Wk, Wv)]
        s = q @ k.transpose(0, 2, 1) / np.sqrt(dk)
        w = np.exp(s - s.max(-1, keepdims=True)); w /= w.sum(-1, keepdims=True)
        return (w @ v).transpose(1, 0, 2).reshape(T, d) @ Wo

    def bert_forward(ids, P):
        x = P["tok"][ids] + P["pos"][: len(ids)]
        for B in P["blocks"]:
            x = x + self_attention(layer_norm(x), *B["attn"])
            x = x + np.maximum(0, layer_norm(x) @ B["W1"]) @ B["W2"]
        return layer_norm(x) @ P["tok"].T                          # logits for every position

    def mlm_loss(ids, P):
        x, y = mask_tokens(ids)
        z = bert_forward(x, P); z = z - z.max(-1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(-1, keepdims=True))
        sel = y >= 0                                               # loss only on the selected 15%
        return -logp[sel, y[sel]].mean(), sel.sum()

    g = lambda *s: rng.normal(0, 0.02, s)
    P = {"tok": g(V, d), "pos": g(ctx, d),
         "blocks": [{"attn": [g(d, d) for _ in range(4)], "W1": g(d, 4 * d), "W2": g(4 * d, d)}
                    for _ in range(L)]}

    ids = rng.integers(0, MASK, 2000)
    x, y = mask_tokens(ids)
    sel = y >= 0
    print("selected %.3f | of those: [MASK] %.2f, random %.2f, kept %.2f" % (
        sel.mean(), (x[sel] == MASK).mean(),
        ((x[sel] != MASK) & (x[sel] != ids[sel])).mean(), (x[sel] == ids[sel]).mean()))
    # selected 0.152 | of those: [MASK] 0.77, random 0.12, kept 0.12

    seq = rng.integers(0, MASK, 16)
    loss, n = mlm_loss(seq, P)
    print("MLM loss at init %.3f on %d targets (ln V = %.3f)" % (loss, n, np.log(V)))
    # MLM loss at init 4.103 on 3 targets (ln V = 4.094)

    seq2 = seq.copy(); seq2[12] = (seq2[12] + 1) % MASK            # change a LATER token
    print("position 3 changes too (bidirectional):",
          not np.allclose(bert_forward(seq, P)[3], bert_forward(seq2, P)[3]))   # True
    # (in a causal GPT this would print False)
    ```

=== "Hugging Face"

    ```python
    import torch
    from transformers import BertConfig, BertForMaskedLM, BertForSequenceClassification, DataCollatorForLanguageModeling
    from transformers import PreTrainedTokenizerFast
    from tokenizers import Tokenizer, models, pre_tokenizers

    # BERT-Base exactly as in the paper: L=12, d=768, A=12, WordPiece vocab 30,522
    base = BertForMaskedLM(BertConfig())
    print("BERT-Base parameters: %.1f M" % (sum(p.numel() for p in base.bert.parameters()) / 1e6))   # 108.9 M (+0.6 M pooler = 109.5 M)

    # a toy word-level tokenizer so the example runs offline
    words = "[PAD] [UNK] [CLS] [SEP] [MASK] the cat sat on mat dog ran in park a".split()
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tk = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]",
                                 cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]")

    # the 80/10/10 masking is built into the data collator
    coll = DataCollatorForLanguageModeling(tk, mlm=True, mlm_probability=0.15)
    torch.manual_seed(0)
    batch = coll([tk("[CLS] the cat sat on the mat [SEP]")["input_ids"]] * 4)
    print(batch["input_ids"][0].tolist(), batch["labels"][0].tolist())
    # [2, 5, 4, 4, 8, 5, 9, 3] [-100, -100, 6, 7, -100, -100, -100, -100]   (-100 = not a target)

    small = BertConfig(vocab_size=len(words), hidden_size=64, num_hidden_layers=2,
                       num_attention_heads=2, intermediate_size=128, num_labels=2)
    mlm = BertForMaskedLM(small)
    print("MLM loss at init: %.3f" % mlm(**batch).loss.item())          # 2.447

    clf = BertForSequenceClassification(small)        # adds a linear layer on [CLS]
    out = clf(input_ids=batch["input_ids"], labels=torch.tensor([0, 1, 0, 1]))
    print("classifier logits shape", tuple(out.logits.shape))  # (4, 2)

    # with internet access, the real model is two lines:
    # from transformers import pipeline
    # pipeline("fill-mask", model="bert-base-uncased")("the capital of france is [MASK].")
    ```

=== "PyTorch"

    ```python
    import torch, torch.nn as nn, torch.nn.functional as F
    V, MASK, CLS, PAD = 8003, 8000, 8001, 8002
    class Block(nn.Module):
        def __init__(s, d, h):
            super().__init__(); s.h=h; s.qkv=nn.Linear(d,3*d); s.proj=nn.Linear(d,d); s.ln1=nn.LayerNorm(d); s.ln2=nn.LayerNorm(d)
            s.ff=nn.Sequential(nn.Linear(d,4*d), nn.GELU(), nn.Linear(4*d,d))
        def forward(s, x, pad):
            B,T,D=x.shape; q,k,v=s.qkv(s.ln1(x)).split(D,2)
            q,k,v=[t.view(B,T,s.h,D//s.h).transpose(1,2) for t in (q,k,v)]
            m = (~pad)[:,None,None,:]                  # attend to every non-pad token, both directions
            y = F.scaled_dot_product_attention(q,k,v,attn_mask=m)
            x = x + s.proj(y.transpose(1,2).reshape(B,T,D)); return x + s.ff(s.ln2(x))
    class MiniBERT(nn.Module):
        def __init__(s, d=256, L=4, h=4, ctx=130):
            super().__init__(); s.tok=nn.Embedding(V,d); s.pos=nn.Embedding(ctx,d)
            s.blocks=nn.ModuleList([Block(d,h) for _ in range(L)]); s.ln=nn.LayerNorm(d)
            s.mlm=nn.Sequential(nn.Linear(d,d), nn.GELU(), nn.LayerNorm(d)); s.out_bias=nn.Parameter(torch.zeros(V))
            for n,p in s.named_parameters():
                if p.dim()==2: nn.init.normal_(p,0,0.02)
        def encode(s, idx, layers=False):
            pad = idx==PAD; x=s.tok(idx)+s.pos(torch.arange(idx.shape[1])); hs=[x]
            for b in s.blocks: x=b(x,pad); hs.append(x)
            x=s.ln(x); return (x, hs) if layers else x
        def forward(s, idx):
            return s.mlm(s.encode(idx)) @ s.tok.weight.T + s.out_bias
    def mask_tokens(x, gen=None, p=0.15):
        x=x.clone(); labels=torch.full_like(x,-100)
        sel=(torch.rand(x.shape,generator=gen)<p)&(x<8000)
        labels[sel]=x[sel]; r=torch.rand(x.shape,generator=gen)
        x[sel&(r<0.8)]=MASK
        rnd=sel&(r>=0.8)&(r<0.9); x[rnd]=torch.randint(0,8000,(int(rnd.sum()),),generator=gen)
        return x, labels                         # remaining 10% of selected: unchanged

    # ---- pre-training loop (as run for this post: 3,000 steps of 32 x 129 tokens) ----
    import math, numpy as np
    ids = torch.from_numpy(np.load("text8_bpe8000_ids.npy").astype(np.int64))   # text8 as BPE ids
    m = MiniBERT(); B, T, steps = 32, 128, 3000
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, betas=(0.9, 0.98), weight_decay=0.01)
    for s in range(steps + 1):
        lr = 1e-3 * min(1, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * s / steps))   # warm-up + cosine
        for g in opt.param_groups: g["lr"] = lr
        ix = torch.randint(len(ids) - T, (B,))
        x = torch.cat([torch.full((B, 1), CLS), torch.stack([ids[i:i + T] for i in ix])], 1)
        x, y = mask_tokens(x)
        loss = F.cross_entropy(m(x).flatten(0, 1), y.flatten(), ignore_index=-100)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    ```

=== "TensorFlow"

    ```python
    import numpy as np, tensorflow as tf
    V, MASK, d, h, L, T = 1000, 999, 64, 4, 2, 32

    class Block(tf.keras.layers.Layer):
        def __init__(self):
            super().__init__()
            self.att = tf.keras.layers.MultiHeadAttention(h, d // h)
            self.ln1, self.ln2 = tf.keras.layers.LayerNormalization(), tf.keras.layers.LayerNormalization()
            self.ff = tf.keras.Sequential([tf.keras.layers.Dense(4 * d, "gelu"), tf.keras.layers.Dense(d)])
        def call(self, x):
            y = self.ln1(x); x = x + self.att(y, y)              # no causal mask -> bidirectional
            return x + self.ff(self.ln2(x))

    class MiniBERT(tf.keras.Model):
        def __init__(self):
            super().__init__()
            self.tok = tf.keras.layers.Embedding(V, d); self.pos = tf.keras.layers.Embedding(T, d)
            self.blocks = [Block() for _ in range(L)]; self.ln = tf.keras.layers.LayerNormalization()
            self.head = tf.keras.layers.Dense(V)
        def call(self, ids):
            x = self.tok(ids) + self.pos(tf.range(tf.shape(ids)[1]))
            for b in self.blocks: x = b(x)
            return self.head(self.ln(x))

    def mask_tokens(x, rng, p=0.15):                            # 80/10/10 corruption, NumPy side
        x = x.copy(); y = np.full_like(x, -1); sel = rng.random(x.shape) < p
        y[sel] = x[sel]; r = rng.random(x.shape)
        x[sel & (r < .8)] = MASK
        rnd = sel & (r >= .8) & (r < .9); x[rnd] = rng.integers(0, MASK, rnd.sum())
        return x, y

    def mlm_loss(y, logits):                                     # only the selected positions count
        sel = y >= 0
        return tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(
            tf.boolean_mask(y, sel), tf.boolean_mask(logits, sel), from_logits=True))

    rng = np.random.default_rng(0); model = MiniBERT(); opt = tf.keras.optimizers.Adam(1e-3)
    data = np.tile(np.arange(200) % 50, 40)                     # a toy repetitive "corpus"
    for step in range(301):
        ix = rng.integers(0, len(data) - T, 32); x, y = mask_tokens(np.stack([data[i:i + T] for i in ix]), rng)
        with tf.GradientTape() as tape: loss = mlm_loss(y, model(x))
        opt.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))
        if step % 100 == 0: print(step, round(float(loss), 3))
    # 0 6.933 | 100 3.206 | 200 1.056 | 300 0.205   (ln V = 6.908)
    ```

## Exam-style questions

??? question "Q1. Why are Word2Vec/GloVe vectors called static? Give two sentences where this fails."
    A static embedding is a lookup table: word *w* always maps to the same row of the matrix, whatever sentence it is in. *"He sat on the river **bank**"* and *"She robbed the **bank**"* get one vector, which ends up as an average of the "river" and "money" senses and represents neither well. Part-of-speech is lost too: *"I **record** the **record**"*. A contextual model computes the vector of *bank* from the whole sentence, so the two uses get different vectors (our small BERT separates the senses of *plant*, *bank* and *cell*, Section 4).

??? question "Q2. ELMo has three layers with vectors h₀ = (1, 0), h₁ = (0.4, 0.8), h₂ = (0.2, 1.2) for a token. The task learns s = (0, 1, 0.5) and γ = 2. Compute the ELMo vector."
    Softmax of s: \(e^0, e^1, e^{0.5} = 1, 2.718, 1.649\), sum 5.367, so \(w = (0.186, 0.506, 0.307)\).

    | Layer | weight | weight × h |
    |---|---|---|
    | 0 | 0.186 | (0.186, 0.000) |
    | 1 | 0.506 | (0.203, 0.405) |
    | 2 | 0.307 | (0.061, 0.369) |
    | sum | 1.000 | (0.450, 0.774) |

    ELMo \(= \gamma \times\) sum \(= (0.901, 1.548)\). The task mostly uses the middle layer here, which ELMo found carries more syntax; the top layer carries more word sense.

??? question "Q3. Why can't we train a deep bidirectional Transformer with the ordinary next-word objective? How does BERT get around it?"
    If every layer lets token *i* attend to all tokens, then after one layer the vector at position *i − 1* already contains token *i*. Predicting token *i* from it is copying: the loss goes to zero and nothing is learned ("the word can see itself" through the other positions). ELMo avoids this by training two **separate** one-directional LSTMs and concatenating them (shallow bidirectionality); GPT uses a causal mask (one direction only). BERT instead **hides** the input: it replaces 15% of tokens with `[MASK]` (or a random token, or leaves them) and predicts the original only at those positions. The model can now use full left and right context at every layer without seeing the answer.

??? question "Q4. A 512-token sequence is masked BERT-style. What are the expected numbers of predicted, [MASK]ed, randomly replaced and unchanged-but-predicted tokens? Why not mask all of them?"
    Predicted: \(0.15 \times 512 = 76.8\). Of those, 80% → `[MASK]`: 61.4; 10% → random token: 7.7; 10% left unchanged: 7.7.

    `[MASK]` never appears at fine-tuning time. If every target were `[MASK]`, the model would learn useful representations only for `[MASK]` positions and could ignore the real token elsewhere. The random 10% forces it to check every token (any token might be wrong), and the unchanged 10% pulls the representation of a target towards the real word. Our NumPy check of the rule on 2,000 tokens gave 15.2% selected, of which 77% / 12% / 12%.

??? question "Q5. Estimate the parameters of BERT-Base (L = 12, d = 768, 12 heads, V = 30,522, 512 positions, 2 segments)."
    | Part | Formula | Count |
    |---|---|---|
    | token + position + segment embeddings + LayerNorm | \((30{,}522 + 512 + 2)\cdot 768 + 2\cdot 768\) | 23,837,184 |
    | attention per layer (Q, K, V, O with biases) | \(4(d^2 + d)\) | 2,362,368 |
    | feed-forward per layer | \(d\cdot 4d + 4d + 4d\cdot d + d\) | 4,722,432 |
    | 2 LayerNorms per layer | \(4d\) | 3,072 |
    | 12 layers | \(12 \times 7{,}087{,}872\) | 85,054,464 |
    | pooler ([CLS] dense layer) | \(d^2 + d\) | 590,592 |
    | **total** | | **109,482,240 ≈ 110M** |

    The Hugging Face `BertForMaskedLM` encoder (no pooler) prints 108.9M, which matches 109.48M − 0.59M. Roughly \(12Ld^2\) for the layers plus \(Vd\) for embeddings, as for GPT.

??? question "Q6. How are NSP examples built? Why did later models (RoBERTa) drop NSP?"
    Take sentence A from the corpus; with probability 0.5 take the true next sentence as B (label IsNext), otherwise a random sentence from another document (NotNext). The `[CLS]` vector is classified. NSP was meant to help pair tasks (QA, NLI). RoBERTa found that removing it and packing full sentences up to 512 tokens matched or improved results: NSP is too easy, because a random B usually changes **topic**, so the model learns topic detection rather than coherence. ALBERT replaced it with sentence-order prediction (same two sentences, swapped order), which is harder.

??? question "Q7. For a SQuAD paragraph of 5 tokens, S·Tᵢ = (1, 3, 0.5, 2, −1) and E·Tⱼ = (0, 1, 2.5, 1.5, 0.5). Find the start probabilities and the predicted span."
    Start softmax: \(e^{(1, 3, 0.5, 2, -1)} = (2.72, 20.09, 1.65, 7.39, 0.37)\), sum 32.2, so \(P_{\text{start}} = (0.084, 0.624, 0.051, 0.229, 0.011)\).

    The span score is \(S\cdot T_i + E\cdot T_j\) with \(j \ge i\). The best start is \(i = 1\) (3); the best end at or after 1 is \(j = 2\) (2.5). Span (1, 2), score 5.5. (Choosing start and end independently could give an end before the start; the constraint \(j \ge i\) rules that out.)

??? question "Q8. Feature-based (ELMo) vs fine-tuning (BERT): what is the difference? Use our SST-2 results to say when pre-training matters most."
    **Feature-based:** the pre-trained model is frozen; its vectors are inputs to a separate task model (ELMo + a biLSTM). **Fine-tuning:** a small output layer is added and **all** weights are updated on the task (BERT, GPT-1). Fine-tuning adapts the whole network to the task and needs almost no task-specific architecture.

    | labelled sentences | fine-tuned, pre-trained | fine-tuned, random init | frozen features, pre-trained | frozen, random |
    |---|---|---|---|---|
    | 500 | 62.4% | 57.6% | 61.4% | 57.8% |
    | 6,920 | 78.8% | 77.6% | 67.3% | 62.2% |

    Two lessons: (1) pre-training matters most when labelled data is **scarce** (the gap is largest at 500); (2) fine-tuning beats frozen features once there is enough data, because the whole network adapts to the task. With our tiny pre-training budget the fine-tuned gain is small and noisy; BERT's large gains need pre-training at a scale 10,000× larger.

??? question "Q9. Compare ELMo, GPT-1 and BERT."
    | | ELMo | GPT-1 | BERT |
    |---|---|---|---|
    | architecture | 2-layer biLSTM + char CNN | 12-layer Transformer decoder | 12/24-layer Transformer encoder |
    | objective | forward LM + backward LM, separately | next-token LM (left to right) | masked LM + NSP |
    | context | shallow concatenation of two directions | left only | left and right in every layer |
    | used as | frozen features | fine-tuned | fine-tuned |
    | can generate? | yes, in principle (LM) | yes | no |
    | GLUE avg (test) | 71.0 | 75.1 | 79.6 (Base), 82.1 (Large) |

??? question "Q10. List three weaknesses of BERT and the model that fixed each."
    1. **Only 15% of tokens give a training signal** → ELECTRA trains a discriminator to detect replaced tokens at **every** position, reaching BERT's quality with far less compute.
    2. **NSP is weak, masking is static, training was too short** → RoBERTa: dynamic masking, no NSP, 10× more data, larger batches.
    3. **Too large for deployment** → DistilBERT (40% smaller, 97% of GLUE quality by distillation) and ALBERT (factorised embeddings and shared layers).
    4. **Cannot generate** → decoder-only GPT models, and encoder–decoder models (BART, T5) for sequence-to-sequence tasks.

## Further learning

<a class="video-card" href="https://www.youtube.com/watch?v=QxFI3T_tvNw">
  <img src="https://img.youtube.com/vi/QxFI3T_tvNw/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LLMs | Pre-training Strategies | Lec 7</span>
    <span class="video-card__meta">LCS2 IIT Delhi · YouTube</span>
    <span class="video-card__text">The lecture the slides adapt: contextual representations, ELMo, the three pre-training families and BERT. This post adds a small BERT trained on text8 and fine-tuned on SST-2.</span>
  </span>
</a>

## References

1. Course slides: *Large Language Models, Lecture 9: Pre-training Strategies* (K. Ghosh), adapted from LCS2, IIT Delhi, ELL881/AIL821 (lecture "Pre-training Strategies").
2. D. Jurafsky & J. H. Martin, *Speech and Language Processing* (3rd ed. draft), Ch. 11 "Masked Language Models".
3. M. E. Peters et al. (2018). *Deep Contextualized Word Representations.* NAACL (ELMo).
4. J. Devlin, M.-W. Chang, K. Lee, K. Toutanova (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL.
5. A. Radford, K. Narasimhan, T. Salimans, I. Sutskever (2018). *Improving Language Understanding by Generative Pre-Training* (GPT-1).
6. Y. Liu et al. (2019). *RoBERTa: A Robustly Optimized BERT Pretraining Approach.* arXiv:1907.11692.
7. Z. Lan et al. (2020). *ALBERT: A Lite BERT for Self-supervised Learning of Language Representations.* ICLR.
8. V. Sanh, L. Debut, J. Chaumond, T. Wolf (2019). *DistilBERT, a distilled version of BERT.* arXiv:1910.01108.
9. K. Clark, M.-T. Luong, Q. V. Le, C. D. Manning (2020). *ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators.* ICLR.
10. A. Wang et al. (2019). *GLUE: A Multi-Task Benchmark and Analysis Platform for Natural Language Understanding.* ICLR.
11. R. Socher et al. (2013). *Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank.* EMNLP (SST-2).
12. Hugging Face Transformers documentation: `BertForMaskedLM`, `DataCollatorForLanguageModeling`.
