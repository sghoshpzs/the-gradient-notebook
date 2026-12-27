---
title: "Seq2Seq: Encoder–Decoder, Teacher Forcing & Beam Search"
status: deep
description: "Sequence-to-sequence models explained: the RNN encoder-decoder, teacher forcing, greedy decoding, beam search and the one-vector bottleneck."
---

Translation, summarisation and chatbots all map a **sequence to a sequence**: the input and the output are both sentences, of different and unknown lengths. <span class="def">A **sequence-to-sequence (seq2seq)** model is an **encoder–decoder** built from two RNNs: a special **many-to-many** RNN set-up designed for **machine translation**, where the input and the output are sentences of different, unrelated lengths.</span> It is one of the [types of RNN](rnn.md#4-types-of-rnn), the one where the network reads the whole input before it writes anything. The encoder–decoder (Sutskever, Vinyals & Le, 2014; Cho et al., 2014) was the first neural model to translate end to end. One LSTM, the **encoder**, reads the input into a single **context vector**; a second LSTM, the **decoder**, a language model conditioned on that vector, writes the output one word at a time.

This post builds the encoder–decoder step by step: the simplest version, how it is **trained** (teacher forcing), how it **generates** (greedy decoding and **beam search**), the three **improvements** of the original paper, and finally the problem that sank it: **one vector cannot hold a long sentence**. That problem is what [attention](attention.md) fixes.

!!! abstract "Syllabus"
    **Deep Learning:** Seq2seq models. **LLMs, Unit 1:** Teacher forcing; encoder–decoder. **LLMs, Unit 2:** Decoding (greedy and beam search; sampling methods are in [Decoding Strategies](../pretrained-lms/decoding-strategies.md)).

    **Prerequisites:** [RNN language models, teacher forcing and BPTT](rnn.md), [LSTM & GRU, deep and bidirectional RNNs](lstm-gru.md), softmax and cross-entropy, log-probabilities.

!!! info "The experiments on this page"
    All models were **trained for this post** on a **copy task**: the input is a random sequence of 5–40 symbols from an alphabet of 20, and the correct output is the same sequence. Copying is trivial for a human but is a pure test of **memory**: the decoder must reproduce, from one vector, every symbol in order. Because the task has no ambiguity, every error is a memory error. Each model has 32-d embeddings and a 256-unit GRU encoder and decoder (453k parameters), was trained for 4,000 steps of 64 sequences with Adam (learning rate \(10^{-3}\)) on one CPU core, and was tested on 200 fresh sequences per length with greedy decoding. We used a small synthetic task instead of WMT translation data so that every run fits on a laptop; the trends, not the absolute numbers, carry over to translation.

## Where we left off: RNNs map sequences, but only of matching shape

The [RNN post](rnn.md#4-types-of-rnn) listed the RNN types. Three of them cover most of NLP with a single RNN, but one case does not fit:

| Type | Input → output | Example | Fits a plain RNN? |
|---|---|---|---|
| many-to-one | sentence → label | sentiment analysis | yes |
| one-to-many | image → sentence | image captioning | yes |
| many-to-many, aligned | one output per input word | POS tagging | yes |
| **many-to-many, unaligned** | sentence → sentence of another length | **translation**, summarisation, dialogue, question answering | **no** |

The last row, **machine translation**, is the case seq2seq was built for. Three things make it hard:

1. The **input length varies** from sentence to sentence.
2. The **output length varies** too.
3. The two lengths are **unrelated**: *"Nice to meet you"* (4 words) → *"aapse milkar accha laga"* (4 words) is a coincidence; *"Thank you"* (2) → *"dhanyavaad"* (1) is not.

A tagger emits one label per input word as it reads. A translator cannot: it must **read the whole sentence first**, because word order differs between languages and the first output word may depend on the last input word.

So seq2seq is still an RNN model, but wired as a special **many-to-many** case: one RNN only **reads** (the encoder), a second RNN only **writes** (the decoder), and the two are joined by the encoder's final state.

## How the ideas evolved

```mermaid
flowchart TD
    A["RNN / LSTM<br/>one output per input step"] -- "input and output lengths differ" --> B["Encoder–decoder<br/>Sutskever 2014, Cho 2014"]
    B -- "training on its own mistakes is slow" --> C["Teacher forcing"]
    C -- "greedy decoding can't undo a bad word" --> D["Beam search"]
    D -- "one context vector forgets long inputs" --> E["Deep LSTMs, reversed input"]
    E -- "still one fixed vector: quality falls after ~30 words" --> F["Attention<br/>Bahdanau 2014"]
```

## 1. The encoder–decoder architecture

!!! question "Why needed?"
    We need a model that first **reads** an input of any length, and then **writes** an output of any other length.

The answer is two RNNs joined end to end (in practice LSTMs or GRUs; a vanilla RNN forgets too fast, as the [LSTM post](lstm-gru.md) showed):

- The **encoder** reads the source word by word. Its outputs are thrown away; only its **final state** is kept. For an LSTM that is \((\mathbf{h}_T, \mathbf{c}_T)\). <span class="def">This is the **context vector**: a fixed-size summary of the whole input.</span>
- The **decoder** starts from the context vector as its initial state. At each step it takes the previous output word, updates its state, and a softmax layer over the target vocabulary picks the next word. It stops when it emits `<end>`.

<figure markdown="span">
  ![Encoder-decoder unrolled on "think about it" → "soch lo"](img/encoder-decoder.svg){ width="720" }
  <figcaption>Top (blue): the <b>encoder</b> RNN. Bottom (green): the <b>decoder</b> RNN. The encoder compresses "think about it" into the context vector; the decoder, starting from it, generates "soch lo &lt;end&gt;". At inference each output is fed back as the next input (dashed).</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Encoder RNN and decoder RNN translating il m'a entarté](img/slides/c53-encoder-decoder.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> The sequence-to-sequence model: the encoder RNN's final state initialises the decoder RNN. <span class="slide-src">LCS2 Lecture 5.3, slide 6 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

### The decoder is a conditional language model

In one line: a [language model](../language-models/ngram-language-models.md) assigns \(P(y_1,\dots,y_T)\). The decoder assigns the same thing **given the source** \(\mathbf{x}\):

\[
P(\mathbf{y}\mid\mathbf{x}) = \prod_{t=1}^{T} P\big(y_t \mid y_1,\dots,y_{t-1},\ \mathbf{x}\big), \qquad
P(y_t\mid\cdot) = \operatorname{softmax}(U\mathbf{s}_t + \mathbf{b}),
\]

where \(\mathbf{s}_t\) is the decoder state and \(\mathbf{x}\) enters only through \(\mathbf{s}_0 = \)  context vector. The parameters are the encoder's LSTM and embedding weights, the decoder's (separate) LSTM and embedding weights, and the output matrix \(U\). For translation the two embedding tables are different, one per language; for summarisation they can be shared.

!!! example "A toy dataset"
    Two training pairs: *"Think about it"* → *"soch lo"* and *"Come in"* → *"andar aa jao"*. The English vocabulary has 5 words; the Hindi vocabulary has 5 words plus `<start>` and `<end>`, so the decoder's softmax has **7 units**. Words enter as one-hot vectors in the simplest version. Before training the weights are random, so the first prediction is wrong: the decoder outputs *"lo"* where *"soch"* is needed.

!!! failure "Drawback"
    Random weights give random words. How do we train the decoder when its own early outputs are garbage?

!!! success "What came next"
    Teacher forcing.

## 2. Training with teacher forcing

!!! question "Why needed?"
    During training, if the decoder's wrong word at step 1 is fed in at step 2, every later step is conditioned on nonsense, and the error signal for step 2 says little about what step 2 should have done.

<span class="def">**Teacher forcing** feeds the **true** previous word, from the training data, as the decoder input at every step, whatever the decoder actually predicted.</span> On the toy example: the decoder predicts *"lo"* at step 1, the loss records the mistake, but step 2 still receives *"soch"*. (The [RNN post](rnn.md#teacher-forcing) introduced the same idea for language models.)

The loss is the cross-entropy of the true word at every step, summed (or averaged) over the output:

\[
J = -\frac{1}{T}\sum_{t=1}^{T}\log P(y_t^{*}\mid y_1^{*},\dots,y_{t-1}^{*},\ \mathbf{x}).
\]

Backpropagation through time runs through the decoder **and on into the encoder** through the context vector, so both are trained together, **end to end**, by one optimiser (SGD or Adam).

!!! example "One training step, by hand"
    Pair: *"Think about it"* → *"soch lo <end>"*. Suppose the untrained decoder gives the true word probability 0.2 at step 1 (*soch*), 0.3 at step 2 (*lo*) and 0.5 at step 3 (`<end>`). The step losses are \(-\ln 0.2 = 1.61\), \(-\ln 0.3 = 1.20\) and \(-\ln 0.5 = 0.69\), so \(J = 3.50\) summed or 1.17 averaged. The gradient of this loss updates every weight, from \(U\) back to the encoder's embedding table.

<figure markdown="span" class="slide-fig">
  ![Training an NMT system end to end](img/slides/c53-training.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Training: the loss is the average negative log-probability of each correct target word. <span class="slide-src">LCS2 Lecture 5.3, slide 9 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

### Measured: training with and without teacher forcing

We trained the same model twice on copies of length 5–15 for 1,500 steps: once with teacher forcing, once feeding its own greedy predictions back in ("free running").

<figure markdown="span">
  ![Teacher forcing vs free running](img/teacher-forcing.svg){ width="720" }
  <figcaption>Left: the training loss with teacher forcing falls to 0.32; free running stalls at 0.75. Right: exact-match accuracy on test sequences with greedy decoding (no teacher forcing at test time for either model).</figcaption>
</figure>

| Exact match after 1,500 steps | length 5 | length 10 | length 15 |
|---|---|---|---|
| teacher forcing | **97.0%** | **31.5%** | 0% |
| free running | 74.0% | 4.5% | 0% |

Teacher forcing learned several times faster. (Both fail at length 15 after this short training; the next sections show why long inputs are hard.)

!!! failure "Drawback: exposure bias"
    At test time there is no teacher: the decoder sees its **own** previous words, which it never saw during training. One early mistake puts it in a state it has never been trained on, and errors can snowball. <span class="def">This train–test mismatch is called **exposure bias**.</span> Teacher forcing is, in effect, a kind of cheating that works. Remedies include **scheduled sampling** (Bengio et al., 2015), which feeds the model's own predictions with a probability that rises during training.

!!! success "What came next"
    Decide how to pick words at test time.

## 3. Inference: greedy decoding

!!! question "Why needed?"
    At test time we must turn the decoder's probabilities into one output sentence.

The simplest rule: at each step pick the **most probable** word (argmax), feed it back, repeat until `<end>`. An example of how an error propagates: for the input *"I am fine"* the decoder emits *"main"*, then *"ghatiya"* (bad) instead of *"badhiya"* (good), then *"hoon"*: every word after the mistake is conditioned on it.

Greedy decoding maximises each step, not the **whole** sentence. For example, when translating the French *"il a m'entarté"* ("he hit me with a pie"), a greedy decoder may commit to *"he hit a …"* at step 3 and can never go back.

The best sentence is \(\arg\max_{\mathbf{y}} P(\mathbf{y}\mid\mathbf{x})\), but searching all of them costs \(O(|V|^T)\): with a 50,000-word vocabulary and 20 output words, \(50{,}000^{20} \approx 10^{94}\) sentences.

<figure markdown="span" class="slide-fig">
  ![Problems with greedy decoding](img/slides/c53-greedy.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Greedy decoding cannot undo a decision. <span class="slide-src">LCS2 Lecture 5.3, slide 11 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

!!! failure "Drawback"
    Greedy is fast but short-sighted; exhaustive search is exact but impossible.

!!! success "What came next"
    Keep a few candidates instead of one.

## 4. Beam search

!!! question "Why needed?"
    A middle path between greedy (keep 1 hypothesis) and exhaustive search (keep all).

<span class="def">**Beam search** keeps the \(k\) best partial sentences (the **beam**; \(k\) = 5–10 in practice).</span> Each hypothesis is scored by its log-probability:

\[
\operatorname{score}(y_1,\dots,y_t) = \log P(y_1,\dots,y_t\mid\mathbf{x}) = \sum_{i=1}^{t}\log P(y_i\mid y_{<i},\mathbf{x}).
\]

At every step, extend each of the \(k\) hypotheses by its \(k\) most probable next words, giving \(k^2\) candidates; keep the best \(k\). A hypothesis that emits `<end>` is set aside as finished. Stop after a maximum length or when enough hypotheses have finished, then return the best finished one.

!!! example "Worked example: greedy vs beam with k = 2"
    A tiny decoder: from `<s>` it gives *the* 0.5, *a* 0.4, `<eos>` 0.1. After *the* it is unsure (*cat*, *dog*, *mat* 0.3 each); after *a* it is confident (*cat* 0.9).

    - **Greedy** takes *the* (0.5), then *cat* (0.3): \(P = 0.5\times0.3 = 0.15\).
    - **Beam, k = 2**, keeps *the* (log 0.5 = −0.69) and *a* (−0.92). At step 2 the best two extensions are *a cat* (\(0.4\times0.9 = 0.36\)) and *the cat* (0.15). Final answer: *a cat* `<eos>`, \(P = 0.36\), more than twice the greedy result.

    The NumPy code in the Code section prints exactly these numbers.

<figure markdown="span">
  ![Beam search tree for the worked example](img/beam-search.svg){ width="720" }
  <figcaption>The search tree of the worked example. Greedy commits to "the" at step 1; beam search keeps "a" alive and finds the more probable sentence.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Beam search tree with k = 2](img/slides/c53-beam.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Beam search with k = 2: backtrack from the best finished hypothesis. <span class="slide-src">LCS2 Lecture 5.3, slide 27 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

### Length normalisation

Every extra word multiplies by a probability below 1, so raw scores **favour short outputs**. The fix is to compare finished hypotheses by the average log-probability per word:

\[
\operatorname{score}_{\text{norm}}(\mathbf{y}) = \frac{1}{|\mathbf{y}|^{\alpha}}\sum_{i=1}^{|\mathbf{y}|}\log P(y_i\mid y_{<i},\mathbf{x}),
\]

with \(\alpha = 1\) (the simplest version) or a tuned \(\alpha \approx 0.6\)–\(0.7\) (Wu et al., 2016).

### Measured: greedy vs beam search

We decoded 150 test sequences per length with the plain encoder–decoder from section 6, greedily and with a beam of 5:

| Length | greedy exact match | beam 5 exact match | mean log P, greedy | mean log P, beam 5 |
|---|---|---|---|---|
| 8 | 85.3% | **89.3%** | −0.88 | **−0.86** |
| 12 | 36.7% | **44.7%** | −2.45 | **−2.38** |
| 16 | 4.7% | **8.7%** | −4.86 | **−4.67** |

Beam search always found outputs with higher model probability, and they were correct more often. But it cannot fix what the model does not know: at length 16 both are poor, because the context vector has already lost the information.

!!! failure "Drawback"
    Beam search costs \(k\) times more decoding work and finds the most *probable* sentence, which is not always the best one; large beams can even prefer short or generic outputs. (For open-ended generation, sampling methods such as top-k and top-p are used instead; they get their own post in the *Pre-trained Language Models* chapter.)

## 5. Three improvements from the original paper

Three steps take us from the toy model to the paper's model.

### Improvement 1: embeddings instead of one-hot vectors

With a 100,000-word vocabulary, one-hot inputs are 100,000-dimensional and say nothing about similarity. An **embedding layer** maps each word to a dense vector (the paper: 1,000-d). It can be initialised from [Word2Vec](../embeddings/word2vec.md) or GloVe, or learned with the rest of the model (Keras `Embedding`, PyTorch `nn.Embedding`). Both the encoder and the decoder get one.

### Improvement 2: deep (stacked) LSTMs

Stack several LSTM layers in the encoder and the decoder; the final state of encoder layer \(\ell\) initialises decoder layer \(\ell\) (see [deep RNNs](lstm-gru.md)). There are three reasons: more capacity for long inputs, **hierarchical** features (lower layers closer to words, higher layers to phrases and sentences; e.g. *"the phone's battery is bad but overall the phone is great"* needs both levels), and more parameters. The paper found each extra layer cut perplexity by nearly 10%, and used **4 layers**.

### Improvement 3: reverse the input

Feed *"it about think"* instead of *"think about it"*. Then the **first** source word is the **last** one the encoder reads, right next to the decoder's **first** output word. The paper's explanation: reversing introduces many short-term dependencies between the start of the source and the start of the target, which makes optimisation easier. It raised the paper's BLEU from 25.9 to 30.6 for a single LSTM. One caveat: it helps for language pairs with similar word order (English–French) and is not a universal rule.

!!! example "Measured: reversing the input on the copy task"
    The output must start with the first input symbol. Without reversal, that symbol is the oldest thing in the encoder's memory; with reversal, it is the newest.

    | Exact match | length 10 | length 15 | length 20 | length 25 |
    |---|---|---|---|---|
    | normal input | 60.5% | 7.5% | 1.0% | 0% |
    | **reversed input** | **93.5%** | **56.0%** | **18.5%** | **2.0%** |

    Reversal helps a lot for medium lengths, but both collapse beyond about 25 symbols (figure in section 7).

## 6. The paper: Sutskever, Vinyals & Le (2014)

| Setting | Value |
|---|---|
| Task | WMT'14 English → French |
| Training data | 12M sentence pairs (348M French words, 304M English words) |
| Vocabulary | 160,000 source words, 80,000 target words; others → `UNK` |
| Model | 4-layer LSTMs, 1,000 cells per layer, 1,000-d embeddings, **reversed** source |
| Size and training | 384M parameters; about 10 days on an 8-GPU machine |
| Decoding | left-to-right beam search |
| Result | ensemble of 5 reversed LSTMs, beam 12: **34.81 BLEU** vs 33.30 for the phrase-based SMT baseline |

It was the first time a pure neural model beat a strong phrase-based system on a large translation benchmark. Cho et al. (2014) proposed the same encoder–decoder idea in parallel (with the GRU) and used it to re-score SMT output.

??? note "Common errors in these numbers"
    The vocabulary sizes are sometimes quoted as "1,600" and "8,000"; the paper says 160,000 and 80,000. Attention is sometimes dated to 2016; Bahdanau et al. appeared on arXiv in September 2014 and at ICLR 2015.

## 7. The bottleneck: one vector for the whole sentence

!!! question "Why needed?"
    Everything the decoder knows about the source must pass through the context vector, a few hundred numbers regardless of input length. Is that enough?

A human analogy: read a 50-word sentence once, close your eyes, and translate it from memory. You will manage 5 words, perhaps 15, but not 50. The encoder is in the same position.

<figure markdown="span">
  ![Copy accuracy vs length for the encoder-decoder](img/copy-length.svg){ width="720" }
  <figcaption>Copy task, greedy decoding. Left: share of sequences reproduced exactly; right: share of symbols correct. The plain encoder–decoder (red) falls from 98% exact at length 5 to 61% at 10, 7.5% at 15 and 0% from 25 on; per-symbol accuracy approaches the 5% chance level. Reversed input (orange) pushes the cliff out by about 5 symbols but does not remove it. Shaded: lengths longer than any training sequence.</figcaption>
</figure>

The same cliff appears in real translation: Cho et al. (2014) and Bahdanau et al. (2014) showed BLEU of encoder–decoder models falling sharply once sentences exceed about 20–30 words.

<figure markdown="span" class="slide-fig">
  ![The information bottleneck in seq2seq](img/slides/c53-bottleneck.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> The bottleneck: the last encoder state must hold everything about the source sentence. <span class="slide-src">LCS2 Lecture 5.3, slide 34 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)</span></figcaption>
</figure>

!!! failure "Drawback"
    1. **Encoder side:** a fixed-size vector must hold an input of any length; long inputs overflow it.
    2. **Decoder side:** every step sees the **same** static summary, though each output word depends mostly on a few input words (to write *"laait"* in *"Turn off the lights → laait band karo"*, only *"lights"* matters).
    3. The model is still **sequential**, so it cannot be parallelised over time steps.

!!! success "What came next"
    [Attention](attention.md) lets every decoder step look back at **all** encoder states and build its own context vector. On the same copy task it lifts exact match at length 40 from 0% to 99%.

## Code

All four tabs were run for this post (NumPy 2.5, PyTorch 2.15, TensorFlow 2.22, on CPU). The PyTorch tab is a compact version of the model used for the experiments.

=== "From scratch (NumPy): greedy vs beam"

    ```python
    import numpy as np

    # A tiny "decoder": next-token probabilities given the prefix (hand-made for illustration)
    P = {
        ("<s>",):               {"the": 0.5, "a": 0.4, "<eos>": 0.1},
        ("<s>", "the"):         {"cat": 0.3, "dog": 0.3, "mat": 0.3, "<eos>": 0.1},
        ("<s>", "a"):           {"cat": 0.9, "dog": 0.05, "<eos>": 0.05},
    }
    def next_probs(prefix):
        return P.get(tuple(prefix), {"<eos>": 1.0})       # after a noun the sentence ends

    def greedy(max_len=5):
        seq, logp = ["<s>"], 0.0
        while seq[-1] != "<eos>" and len(seq) <= max_len:
            tok, p = max(next_probs(seq).items(), key=lambda kv: kv[1])
            seq.append(tok); logp += np.log(p)
        return seq[1:], logp

    def beam_search(k=2, max_len=5, alpha=1.0):
        beams, done = [(["<s>"], 0.0)], []
        for _ in range(max_len):
            cand = [(seq + [t], lp + np.log(p))
                    for seq, lp in beams for t, p in next_probs(seq).items()]
            cand.sort(key=lambda c: c[1], reverse=True)
            beams = []
            for seq, lp in cand:
                (done if seq[-1] == "<eos>" else beams).append((seq, lp))
                if len(beams) == k: break
            if not beams: break
        # length normalisation: divide log-prob by (length)^alpha
        best = max(done, key=lambda c: c[1] / (len(c[0]) - 1) ** alpha)
        return best[0][1:], best[1]

    for name, (seq, lp) in [("greedy", greedy()), ("beam k=2", beam_search())]:
        print(f"{name:9s} {' '.join(seq):18s} log p = {lp:.3f}   p = {np.exp(lp):.3f}")
    # greedy    the cat <eos>      log p = -1.897   p = 0.150
    # beam k=2  a cat <eos>        log p = -1.022   p = 0.360
    ```

=== "PyTorch"

    ```python
    import random, torch, torch.nn as nn, torch.nn.functional as F
    PAD, SOS, EOS, V = 0, 1, 2, 23            # 20 symbols (ids 3..22) + 3 special tokens
    torch.manual_seed(0); random.seed(0)

    class Seq2Seq(nn.Module):
        def __init__(self, V, E=32, H=256):
            super().__init__()
            self.src_emb, self.tgt_emb = nn.Embedding(V, E), nn.Embedding(V, E)
            self.encoder = nn.GRU(E, H, batch_first=True)
            self.decoder = nn.GRUCell(E, H)
            self.out = nn.Linear(H, V)

        def forward(self, x, y_in):                    # teacher forcing: y_in = <s> + target
            _, h = self.encoder(self.src_emb(x))       # h: the context vector (1, B, H)
            h, logits = h[0], []
            for t in range(y_in.size(1)):
                h = self.decoder(self.tgt_emb(y_in[:, t]), h)   # feed the TRUE previous token
                logits.append(self.out(h))
            return torch.stack(logits, 1)

        @torch.no_grad()
        def greedy(self, x, max_len):
            _, h = self.encoder(self.src_emb(x)); h = h[0]
            tok, out = torch.full((x.size(0),), SOS), []
            for _ in range(max_len):
                h = self.decoder(self.tgt_emb(tok), h)
                tok = self.out(h).argmax(-1); out.append(tok)   # feed back OUR prediction
            return torch.stack(out, 1)

    def batch(n, L):                                   # copy task: output = input
        x = torch.randint(3, 23, (n, L))
        y_in = torch.cat([torch.full((n, 1), SOS), x], 1)
        y_out = torch.cat([x, torch.full((n, 1), EOS)], 1)
        return x, y_in, y_out

    model = Seq2Seq(V); opt = torch.optim.Adam(model.parameters(), 1e-3)
    for step in range(1500):
        x, y_in, y_out = batch(64, random.randint(3, 8))
        loss = F.cross_entropy(model(x, y_in).reshape(-1, V), y_out.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    x, _, y_out = batch(200, 6)
    print("exact match at length 6:", (model.greedy(x, 7) == y_out).all(1).float().mean().item())
    # exact match at length 6: 0.96
    ```

=== "TensorFlow / Keras"

    ```python
    import numpy as np, tensorflow as tf
    tf.random.set_seed(0); np.random.seed(0)
    pairs = [("think about it", "soch lo"), ("come in", "andar aa jao"),
             ("thank you", "dhanyavaad"), ("how are you", "aap kaise hain")]
    src_vocab = {w: i + 1 for i, w in enumerate(sorted({w for s, _ in pairs for w in s.split()}))}
    tgt_words = sorted({w for _, t in pairs for w in t.split()}) + ["<start>", "<end>"]
    tgt_vocab = {w: i + 1 for i, w in enumerate(tgt_words)}; inv = {i: w for w, i in tgt_vocab.items()}
    S, T = 3, 5                                              # max source / target length (+1 for tokens)
    def enc(words, vocab, n): ids = [vocab[w] for w in words]; return ids + [0] * (n - len(ids))
    X  = np.array([enc(s.split(), src_vocab, S) for s, _ in pairs])
    Yi = np.array([enc(["<start>"] + t.split(), tgt_vocab, T) for _, t in pairs])   # decoder input
    Yo = np.array([enc(t.split() + ["<end>"], tgt_vocab, T) for _, t in pairs])     # decoder target

    V_s, V_t, E, H = len(src_vocab) + 1, len(tgt_vocab) + 1, 16, 32
    # --- encoder: embedding + LSTM, keep only the final states (the context vector) ---
    enc_in = tf.keras.Input((None,))
    _, h, c = tf.keras.layers.LSTM(H, return_state=True)(tf.keras.layers.Embedding(V_s, E, mask_zero=True)(enc_in))
    # --- decoder: starts from (h, c); trained with teacher forcing on Yi ---
    dec_in = tf.keras.Input((None,))
    dec_emb = tf.keras.layers.Embedding(V_t, E, mask_zero=True)
    dec_lstm = tf.keras.layers.LSTM(H, return_sequences=True, return_state=True)
    dec_out = tf.keras.layers.Dense(V_t)
    seq, _, _ = dec_lstm(dec_emb(dec_in), initial_state=[h, c])
    model = tf.keras.Model([enc_in, dec_in], dec_out(seq))
    model.compile("adam", tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True, ignore_class=0))
    model.fit([X, Yi], Yo, epochs=300, verbose=0)

    # --- inference: greedy, one token at a time, feeding back our own prediction ---
    encoder = tf.keras.Model(enc_in, [h, c])
    st_h, st_c = tf.keras.Input((H,)), tf.keras.Input((H,))
    o, h2, c2 = dec_lstm(dec_emb(dec_in), initial_state=[st_h, st_c])
    decoder = tf.keras.Model([dec_in, st_h, st_c], [dec_out(o), h2, c2])
    def translate(sentence):
        state = encoder.predict(np.array([enc(sentence.split(), src_vocab, S)]), verbose=0)
        tok, out = tgt_vocab["<start>"], []
        for _ in range(T):
            logits, *state = decoder.predict([np.array([[tok]])] + state, verbose=0)
            tok = int(logits[0, -1].argmax())
            if inv[tok] == "<end>": break
            out.append(inv[tok])
        return " ".join(out)
    for s, t in pairs: print(f"{s!r:18} -> {translate(s)!r}")
    # 'think about it'   -> 'soch lo'  ... all four pairs reproduced (memorised: 4 training pairs only)
    ```

## Exam-style questions

??? question "Q1. Why can't a single RNN that emits one output per input word do machine translation? List the three challenges of seq2seq data."
    (1) Input length varies, (2) output length varies, (3) the two lengths are unrelated. A one-output-per-step RNN forces equal lengths and emits each word before seeing the rest of the sentence, but the first target word may depend on the last source word (word order differs between languages). The encoder–decoder reads everything first, then writes an output of its own length, stopping at `<end>`.

??? question "Q2. Write the probability that the decoder assigns to an output sentence. Why is it called a conditional language model?"
    \(P(\mathbf{y}\mid\mathbf{x}) = \prod_t P(y_t\mid y_{<t},\mathbf{x})\), each factor a softmax over the target vocabulary computed from the decoder state, which starts from the encoder's context vector. It is a language model over \(\mathbf{y}\) (predicts the next word from the previous ones) whose predictions are conditioned on the source \(\mathbf{x}\).

??? question "Q3. What is teacher forcing? Give one advantage and one disadvantage."
    During training the decoder receives the ground-truth previous word as input, not its own prediction. Advantage: faster, more stable learning, since each step is trained in the correct context (in our run: loss 0.32 vs 0.75 after 1,500 steps; 97% vs 74% exact at length 5). Disadvantage: **exposure bias**, the model never practises recovering from its own mistakes, which it must do at test time. Scheduled sampling is one remedy.

??? question "Q4. A decoder's true-word probabilities on a 4-word target (including <end>) are 0.5, 0.25, 0.8 and 0.9. Compute the summed and averaged cross-entropy loss."
    \(-\ln 0.5 = 0.693\), \(-\ln 0.25 = 1.386\), \(-\ln 0.8 = 0.223\), \(-\ln 0.9 = 0.105\). Sum = 2.408; average = 0.602.

??? question "Q5. Explain why greedy decoding can fail, and how beam search with k = 2 fixes the example: P(the)=0.5, P(a)=0.4; P(cat|the)=0.3; P(cat|a)=0.9."
    Greedy picks the locally best first word *the* and can only reach \(0.5\times0.3 = 0.15\). Beam search keeps the two best prefixes *the* and *a*; at step 2, *a cat* scores \(0.4\times0.9 = 0.36\) and wins. Greedy cannot undo a choice; beam search delays the decision while \(k\) hypotheses remain.

??? question "Q6. Why does beam search need length normalisation? Give the formula."
    Each additional token adds a negative log-probability, so longer hypotheses always score lower and the search prefers ending early. Comparing \(\frac{1}{|\mathbf{y}|^{\alpha}}\sum_i\log P(y_i\mid y_{<i},\mathbf{x})\) (with \(\alpha\) = 1, or about 0.6–0.7 as in Wu et al., 2016) removes most of this bias.

??? question "Q7. What are the three improvements Sutskever et al. made over the basic encoder–decoder, and why does reversing the source help?"
    Dense embeddings (1,000-d) instead of one-hot; 4-layer stacked LSTMs; reversed source sentences. Reversal puts the first source word next to the first target word in time, creating short dependencies at the start of the output, which makes optimisation easier (BLEU 25.9 → 30.6 for a single model). On our copy task it raised exact match at length 15 from 7.5% to 56%.

??? question "Q8. What is the bottleneck problem? Describe evidence for it."
    All information about the source must pass through one fixed-size context vector, and every decoder step sees the same summary. Long inputs overflow it. Evidence: BLEU of encoder–decoder models drops sharply beyond 20–30 words (Cho et al., 2014; Bahdanau et al., 2014); in our copy task exact match fell from 98% (length 5) to 7.5% (15) and 0% (≥ 25), with per-symbol accuracy approaching chance (5%) at long lengths.

??? question "Q9. Count the output-layer parameters of a decoder with 1,000 hidden units and an 80,000-word target vocabulary. What does this say about the cost of the softmax?"
    \(U\) is \(80{,}000\times1{,}000 = 80\)M weights plus 80,000 biases, about a fifth of the paper's 384M parameters. Every decoding step computes 80,000 logits and a softmax over them; large vocabularies dominate both memory and time, which later motivated subword vocabularies (BPE) of 30–50k units.

## Further learning

<a class="video-card" href="https://www.youtube.com/watch?v=KiL74WsgxoA">
  <img src="https://img.youtube.com/vi/KiL74WsgxoA/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">Encoder Decoder | Sequence-to-Sequence Architecture | Deep Learning | CampusX</span>
    <span class="video-card__meta">CampusX · YouTube · Hindi</span>
    <span class="video-card__text">The three challenges of seq2seq data, the encoder–decoder on the "think about it" → "soch lo" toy set, teacher forcing, loss and backprop by hand, inference, and the three improvements of Sutskever et al. This post follows its order.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=K3onh9eo95A">
  <img src="https://img.youtube.com/vi/K3onh9eo95A/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LLMs | Neural Language Models: Sequence-to-Sequence and Attention | Lec 5.3</span>
    <span class="video-card__meta">LCS2, IIT Delhi (Prof. Tanmoy Chakraborty) · YouTube</span>
    <span class="video-card__text">Seq2seq as a conditional language model, end-to-end training, greedy and exhaustive decoding, beam search with a worked tree and length normalisation, then the bottleneck and dot-product attention.</span>
  </span>
</a>

## References

1. Sutskever, Vinyals & Le (2014). *Sequence to Sequence Learning with Neural Networks.* NeurIPS. <https://arxiv.org/abs/1409.3215>
2. Cho, van Merriënboer, Gulcehre, Bahdanau, Bougares, Schwenk & Bengio (2014). *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation.* EMNLP. <https://arxiv.org/abs/1406.1078>
3. Cho, van Merriënboer, Bahdanau & Bengio (2014). *On the Properties of Neural Machine Translation: Encoder–Decoder Approaches.* <https://arxiv.org/abs/1409.1259>
4. Bahdanau, Cho & Bengio (2014). *Neural Machine Translation by Jointly Learning to Align and Translate.* <https://arxiv.org/abs/1409.0473>
5. Bengio, Vinyals, Jaitly & Shazeer (2015). *Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks.* NeurIPS. <https://arxiv.org/abs/1506.03099>
6. Wu et al. (2016). *Google's Neural Machine Translation System* (length penalty in beam search). <https://arxiv.org/abs/1609.08144>
7. Jurafsky & Martin. *Speech and Language Processing* (3rd ed.), Ch. 13 "Machine Translation" (beam search). <https://web.stanford.edu/~jurafsky/slp3/>
8. Stanford CS224n (2024). *Lecture 7: Machine Translation, Seq2Seq and Attention.* <https://web.stanford.edu/class/cs224n/>
