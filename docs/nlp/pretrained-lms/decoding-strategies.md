---
title: "Decoding: Greedy, Beam Search, Temperature, Top-k & Top-p"
status: deep
description: "How LLMs choose the next token: greedy decoding, beam search, temperature, top-k and top-p sampling, measured side by side, with settings for each task."
---

A language model does not output text. <span class="def">At every step it outputs a **probability distribution over the vocabulary**, and a **decoding strategy** turns that distribution into one chosen token.</span> The same trained model can sound dull and repetitive, creative, or incoherent depending only on this choice. This post builds the strategies in the order they were invented:

- **search** for the most likely text: greedy decoding and beam search;
- **sample** from the distribution, reshaped by **temperature**;
- **truncate** the unreliable tail first: **top-k**, then **top-p (nucleus) sampling**;
- and how to pick settings per task, as the Prompt Engineering course teaches.

It follows [GPT: Causal LM Pre-training](gpt.md) (which produces the distributions) and extends the greedy and beam search of [Seq2Seq](../sequence/seq2seq.md#3-inference-greedy-decoding).

!!! abstract "Syllabus"
    **Large Language Models, Unit 2:** Decoding: greedy, beam, top-k, top-p. **Prompt Engineering, Modules 1–3:** language model control (temperature, top-k, top-p); which settings suit summarisation, QA, classification, code and reasoning.

    **Prerequisites:** softmax and logits, [N-gram Language Models](../language-models/ngram-language-models.md) (perplexity), [Seq2Seq](../sequence/seq2seq.md) (greedy and beam search), [Subword Tokenization](../foundations/subword-tokenization.md).

!!! info "The experiments on this page"
    - **Model:** a small GPT trained for this series on text8 (100M characters of Wikipedia, lower-case, numbers spelled out as words): SentencePiece BPE with 8,000 tokens, 4 Transformer decoder layers, \(d = 256\), 4 heads, 128-token context, 5.2M parameters, about 24M training tokens on 4 CPU cores. Its held-out perplexity is 110 per token (406 per word). It is a weak model by modern standards, which makes the failure modes of each decoding method easy to see.
    - **Generation test:** 40 random 40-token prompts from the held-out last 5% of text8; each method writes 60 tokens. We measure repetition, diversity and how probable the model finds the text, and compare with the real 60-token continuation.
    - The small worked examples (four words, seven words) use commonly quoted textbook numbers, re-computed exactly.

## Why do we need a decoding strategy?

A causal language model factorises the probability of a text \(\mathbf{y} = (y_1, \dots, y_T)\) given a prompt \(\mathbf{x}\) as

\[
P(\mathbf{y}\mid\mathbf{x}) = \prod_{t=1}^{T} P(y_t \mid y_{<t}, \mathbf{x}),
\]

and at step \(t\) the network gives a vector of **logits** \(\mathbf{z} \in \mathbb{R}^{|V|}\) (one unnormalised score per vocabulary token), turned into probabilities by the softmax \(p_i = e^{z_i}/\sum_j e^{z_j}\). Generation is a loop: pick a token, append it, run the model again.

```mermaid
flowchart TD
    A["prompt tokens"] --> B["Transformer decoder"]
    B --> C["logits z for every token in V"]
    C --> D["decoding strategy:<br/>reshape (temperature), cut (top-k / top-p),<br/>then choose (argmax or sample)"]
    D --> E["next token"]
    E -- "append and repeat until end-of-text or max length" --> A
    style D fill:#3c5ac8
    D["<span style='color:#fff'>decoding strategy:<br/>reshape (temperature), cut (top-k / top-p),<br/>then choose (argmax or sample)</span>"]
```

The model is the same in every row of this post. **Only the box in blue changes.** The two families answer different questions:

| Family | Question it answers | Good for |
|---|---|---|
| **Search** (greedy, beam) | "Which text is *most likely*?" | tasks with one right answer: translation, classification, extraction, code |
| **Sampling** (temperature, top-k, top-p) | "Which text is *typical* of what a writer might say?" | open-ended text: stories, dialogue, brainstorming |

## How the ideas evolved

```mermaid
flowchart TD
    G["Greedy decoding<br/>argmax at every step"] -- "locally best ≠ globally best" --> B["Beam search<br/>keep the k best prefixes"]
    B -- "most likely text is dull and repetitive<br/>(degeneration)" --> S["Pure sampling<br/>draw from p"]
    S -- "the long tail of bad tokens<br/>gets picked often" --> T["Temperature<br/>sharpen or flatten p"]
    T -- "low T is repetitive again,<br/>high T is incoherent" --> K["Top-k sampling (2018)<br/>keep the k best tokens"]
    K -- "fixed k: too many when confident,<br/>too few when unsure" --> P["Top-p / nucleus sampling (2020)<br/>keep the smallest set with mass ≥ p"]
    style P fill:#3c5ac8
    P["<span style='color:#fff'>Top-p / nucleus sampling (2020)<br/>keep the smallest set with mass ≥ p</span>"]
```

## 1. Greedy decoding

!!! question "Why needed?"
    The simplest possible rule, and the baseline every other method is compared with.

Pick the most probable token at every step:

\[
y_t = \arg\max_{w \in V} P(w \mid y_{<t}, \mathbf{x}).
\]

It is deterministic and cheap (one forward pass per token). The [Seq2Seq post](../sequence/seq2seq.md#3-inference-greedy-decoding) showed its weakness for translation: a locally best choice can lead to a globally worse sentence. With step-1 probabilities A 0.5, B 0.4, and step-2 probabilities after A at most 0.4 but after B 0.9, greedy takes A and ends with \(0.5 \times 0.4 = 0.20\), while B then its best token gives \(0.4 \times 0.9 = 0.36\).

!!! failure "Drawback"
    Greedy decoding cannot go back. One early mistake is permanent, and the text it finds is often not the most likely one overall.

!!! success "What came next"
    Keep several candidates alive instead of one.

## 2. Beam search

!!! question "Why needed?"
    Exhaustive search over all \(|V|^T\) texts is impossible, but we can keep a few good prefixes and extend all of them.

<span class="def">Keep the \(k\) best partial sequences (the **beam**, \(k\) = beam width).</span> At each step extend every beam by every token, score each candidate by its total log-probability \(\sum_t \log P(y_t\mid y_{<t}, \mathbf{x})\), and keep the best \(k\). Finished hypotheses are compared after **length normalisation** (dividing by \(|\mathbf{y}|^{\alpha}\)), because every extra token lowers the total. Greedy decoding is beam search with \(k = 1\). The full algorithm, a worked tree and length normalisation are in the [Seq2Seq post](../sequence/seq2seq.md#4-beam-search).

Beam search works well when the output is tightly constrained by the input (translation, summarisation, speech recognition). For **open-ended** generation it fails in a surprising way.

!!! failure "Drawback: neural text degeneration"
    Holtzman et al. (2020) showed that maximising probability gives **bland, repetitive text**. Once a phrase is repeated, the model becomes *more* confident that it will repeat again, so search falls into loops. And human text is not the most probable text: people regularly choose words the model finds surprising.

We measured this on our text8 GPT. Prompt: *"the river flows through the old town and"*.

| method | continuation (first 35 tokens) |
|---|---|
| greedy | *the river is the capital of the river the river is the capital of the river is the capital of the river the river is the capital…* |
| beam search, \(k = 5\) | *the city of the city is the largest city in the city the city is the largest city in the city the city is the largest city in the city…* |

Over 40 held-out prompts (60 new tokens each), **75.6%** of the 4-grams written by greedy decoding and **79.5%** by beam search were repeats of an earlier 4-gram in the same output; the real continuations had **0.8%**. Beam search found text the model rates as *more* probable (mean log-probability −0.89 per token versus −1.19 for greedy), and it is even more repetitive. Higher probability made the text worse.

!!! success "What came next"
    Stop searching for the most likely text; **sample** from the distribution instead.

## 3. Sampling and temperature

!!! question "Why needed?"
    Sampling produces varied text with the statistics of real writing. Temperature gives one knob to move between "safe" and "creative".

<span class="def">**Pure (ancestral) sampling** draws \(y_t \sim P(\cdot\mid y_{<t}, \mathbf{x})\) at every step.</span> Every token keeps its chance, so the output is diverse. <span class="def">**Temperature** \(T > 0\) divides the logits before the softmax</span>:

\[
p_i(T) = \frac{\exp(z_i / T)}{\sum_{j} \exp(z_j / T)} .
\]

| \(T\) | effect | limit |
|---|---|---|
| \(T < 1\) | sharper: likely tokens gain, unlikely ones lose | \(T \to 0\): all mass on the argmax = **greedy** |
| \(T = 1\) | the model's own distribution | pure sampling |
| \(T > 1\) | flatter: unlikely tokens gain | \(T \to \infty\): **uniform** over the vocabulary |

Temperature never removes a token and never changes the **order** of tokens; it only changes how far apart their probabilities are. Dividing logits by \(T\) is the same as raising each probability to the power \(1/T\) and renormalising: \(p_i(T) \propto p_i^{1/T}\).

!!! example "Worked example: *The best way to learn is by ___* (verified in code)"
    The model's probabilities at \(T = 1\): *doing* 50%, *reading* 30%, *teaching* 15%, *guessing* 5%. Raise to the power \(1/T\) and renormalise.

    **\(T = 0.5\)** (square each, since \(1/T = 2\)): \(0.25, 0.09, 0.0225, 0.0025\), total \(0.365\):

    | word | \(T = 0.5\) | \(T = 1\) | \(T = 2\) |
    |---|---|---|---|
    | doing | 0.25 / 0.365 = **68.5%** | 50.0% | 0.707 / 1.866 = **37.9%** |
    | reading | 0.09 / 0.365 = 24.7% | 30.0% | 0.548 / 1.866 = 29.4% |
    | teaching | 0.0225 / 0.365 = 6.2% | 15.0% | 0.387 / 1.866 = 20.8% |
    | guessing | 0.0025 / 0.365 = 0.7% | 5.0% | 0.224 / 1.866 = 12.0% |
    | entropy | 1.17 bits | 1.65 bits | 1.89 bits |

    At \(T = 2\) the column is the square roots (\(1/T = 0.5\)), total 1.866. No word is removed: *guessing* can still appear at \(T = 0.5\), with probability 0.7%.

On our model, temperature changes the next-token distribution like this:

| context | \(T\) | top token | its probability | entropy (bits) |
|---|---|---|---|---|
| *he was elected president of the united* | 0.5 | states | 0.956 | 0.31 |
| | 1.0 | states | 0.695 (then kingdom 0.111, nations 0.099) | 2.23 |
| | 2.0 | states | 0.049 | 11.77 |
| *she was born in* | 0.5 | one | 0.608 | 2.17 |
| | 1.0 | one | 0.117 (then the 0.070, new 0.031) | 8.60 |
| | 2.0 | one | 0.008 | 12.07 |

At \(T = 2\) even the near-certain *states* falls to 4.9%: the 7,999 other tokens together take 95% of the probability. (Entropy of a uniform distribution over 8,000 tokens is \(\log_2 8000 = 12.97\) bits.)

!!! failure "Drawback"
    Temperature treats the whole vocabulary the same. To make the head of the distribution varied enough (higher \(T\)), we also raise thousands of nonsense tokens in the tail; to suppress the tail (lower \(T\)), we drift back toward greedy repetition. The tail is the problem: each tail token is unlikely, but with 8,000 (or 100,000) of them, their **total** probability is large, and one bad token derails everything after it.

!!! success "What came next"
    Cut the tail off before sampling.

## 4. Top-k sampling

!!! question "Why needed?"
    Remove the unreliable tail entirely, then sample from what is left.

Keep only the \(k\) most probable tokens \(V^{(k)}\), set the others to zero, and renormalise (Fan et al., 2018, used \(k = 40\) for story generation; GPT-2's samples used \(k = 40\) too):

\[
p'_i = \begin{cases} \dfrac{p_i}{\sum_{j \in V^{(k)}} p_j} & i \in V^{(k)} \\[4pt] 0 & \text{otherwise.} \end{cases}
\]

\(k = 1\) is greedy decoding; \(k = |V|\) is pure sampling.

!!! example "Worked example (same four words)"
    Top-\(k = 2\) keeps *doing* and *reading*: total \(0.50 + 0.30 = 0.80\), so \(0.50/0.80 = 62.5\%\) and \(0.30/0.80 = 37.5\%\).

!!! failure "Drawback"
    A **fixed** \(k\) ignores how confident the model is. After *the capital of France is*, almost all mass is on one token, and \(k = 40\) still lets 39 poor candidates in. After *a good name for my bakery is*, there may be hundreds of fine answers, and \(k = 40\) throws most of them away.

!!! success "What came next"
    Let the size of the kept set depend on the distribution itself.

## 5. Top-p (nucleus) sampling

!!! question "Why needed?"
    Keep many tokens when the model is unsure and few when it is sure.

Sort tokens by probability and keep the **smallest set whose total probability reaches \(p\)**, the *nucleus* \(V^{(p)}\) (Holtzman et al., 2020):

\[
V^{(p)} = \text{smallest } V' \subseteq V \text{ such that } \sum_{w \in V'} P(w \mid y_{<t}) \ge p,
\]

then renormalise inside \(V^{(p)}\) as in top-k. Typical values are \(p = 0.9\)–\(0.95\). The token that makes the running total cross \(p\) is **included**.

!!! example "Worked example (same four words)"
    Cumulative: *doing* 50%, + *reading* 80%, + *teaching* 95% ≥ 90%. So top-\(p = 0.9\) keeps three words: \(0.50/0.95 = 52.6\%\), \(0.30/0.95 = 31.6\%\), \(0.15/0.95 = 15.8\%\). *Guessing* is cut.

!!! note "A common mistake with this example"
    A widely shown version of this example lists seven next-token probabilities, *the* 37%, *a* 18%, *cat* 8%, *dog* 5%, *pizza* 2%, *moon* 1%, *void* 0.7%, and conclude that with \(p = 0.9\) "we haven't hit 90%, so we keep all of them". These seven numbers add up to only **72.4%**, so they cannot be a complete softmax; the other 27.6% belongs to tokens not shown, and running the code keeps 5 tokens at \(p = 0.9\), not 7. If the seven tokens were the whole vocabulary, renormalising gives cumulative totals 51.0%, 76.2%, 87.6%, 94.5%, …, so \(p = 0.7\) keeps 2 tokens (*the*, *a*), \(p = 0.9\) keeps 4 (*the, a, cat, dog*) and \(p = 0.95\) keeps 5. Either way, the rule is: add tokens from the top until the running total first reaches \(p\).

How much does the nucleus size really vary? We measured the top-\(p = 0.9\) nucleus at 2,048 held-out positions of text8.

<figure markdown="span">
  ![Distribution of nucleus sizes](img/nucleus-size.svg){ width="680" }
  <figcaption>Size of the top-p = 0.9 nucleus at 2,048 positions of held-out text, our text8 GPT. It ranges from 1 token (7% of positions need at most 5) to 2,698 tokens, with a median of 850. A fixed top-k = 40 is far too large at the confident positions on the left and far too small at most others.</figcaption>
</figure>

| context | top tokens | nucleus (\(p = 0.9\)) | mass inside top-40 |
|---|---|---|---|
| *he was elected president of the united* | states 0.695, kingdom 0.111, nations 0.099 | **3 tokens** | 94.6% |
| *the theory of general* | rel(ativity) 0.248, theory 0.041, …izations 0.028 | 1,562 tokens | 49.6% |
| *she was born in* | one 0.117, the 0.070, new 0.031 | 1,107 tokens | 46.9% |

In the first row top-k = 40 keeps 37 tokens that share only 5% of the mass; in the other two it throws away half the distribution. Top-p adapts to both. (The flat distributions also show how weak our 5M-parameter model is: a large LLM is far more certain after *the theory of general*.)

!!! failure "Drawback"
    Top-p still trusts the model's ranking inside the nucleus, and when the model is very unsure (a flat distribution) the nucleus can contain thousands of tokens, some of them poor. It also does nothing about repetition over long outputs, and it does not make results **reproducible**: two runs give two texts.

!!! success "What came next"
    Newer truncation rules adapt the cut-off further, for example **min-p** sampling (keep tokens with \(p_i \ge p_{\min}\cdot p_{\max}\), Nguyen et al., 2024), **typical sampling** (Meister et al., 2023) and **η-sampling** (Hewitt et al., 2022). Production systems combine temperature with top-p and add **repetition** or **frequency penalties**. Decoding can also be made faster without changing its output distribution: speculative decoding is covered in the *Efficient LLM Inference* post later on this path.

## 6. All the methods, measured

!!! question "Why measure?"
    "Sampling is more human-like" is a claim we can test: compare each method's output with real text on repetition, diversity and probability.

For 40 random 40-token prompts from held-out text8, each method wrote 60 tokens (sampling methods with a fixed seed per prompt). We report the mean over prompts of three measures, and the same measures for the **real** 60-token continuation:

- **repeated 4-grams:** share of 4-token sequences that already occurred earlier in the same output (degeneration);
- **distinct-2:** number of different 2-grams divided by the number of 2-grams (diversity);
- **log-probability per token** of the output under the model (how "safe" the text is).

<figure markdown="span">
  ![Repetition and likelihood by decoding method](img/decoding-compare.svg){ width="700" }
  <figcaption>Left: greedy and beam search repeat themselves; every sampling method is close to human text. Right: search finds text the model considers far more probable than anything a human wrote (dashed line = the real continuation, −4.78 per token); pure sampling matches the human level, while temperature and truncation sit in between.</figcaption>
</figure>

| method | repeated 4-grams | distinct-2 | log-prob / token |
|---|---|---|---|
| greedy | 75.6% | 0.19 | −1.19 |
| beam search (\(k = 5\)) | **79.5%** | 0.16 | **−0.89** |
| \(T = 0.7\) | 5.2% | 0.80 | −2.83 |
| top-\(p = 0.9\), \(T = 0.8\) | 5.7% | 0.82 | −2.90 |
| top-\(k = 40\) | 1.7% | 0.89 | −3.09 |
| top-\(p = 0.9\) | 0.4% | 0.97 | −4.33 |
| pure sampling (\(T = 1\)) | 0.3% | 0.98 | −5.01 |
| **human text** | 0.8% | 0.94 | −4.78 |

Same prompt, *"the river flows through the old town and"*, 35 tokens:

| method | output |
|---|---|
| pure sampling | *road district that election begins home to the belbast port new trip the town s base is stay paved twice as one five days laterhire is accused of in cryon* |
| \(T = 0.7\) | *the district has its own capital the province of the river port is located in the ninth town of pontloquification the state of the ninth council is located in* |
| top-\(k = 40\) | *the town has its heights the highest altitude runs from the city of great poland is situated on paved of finland and the state of the city has a considerable point of* |
| top-\(p = 0.9\) | *road district that is finally caught the province of the river port is far from the nahi river pour of saification since the laterjjana province in northe* |
| top-\(p = 0.9\), \(T = 0.8\) | *the district has its own capital the province of the river port is located in the ninth town s pour of ninthde to the area is the main way and the* |

**What the numbers say:**

1. **Search is the wrong goal for open-ended text.** Greedy and beam repeat 76–80% of their 4-grams, a hundred times more than real text.
2. **Human text is not high-probability text.** The real continuations score −4.78 per token, close to pure sampling (−5.01), and very far from beam search (−0.89). This is Holtzman et al.'s main observation, reproduced on a 5M-parameter model.
3. **Pure sampling has the right statistics but poor quality.** It invents words (*laterhire*, *cryon*) because it often lands in the tail: a 5M-parameter model's tail is large.
4. **Truncation and temperature trade diversity for safety.** Top-\(p = 0.9\) stays close to human statistics while removing the worst tail tokens; adding \(T = 0.8\) or using top-\(k = 40\) gives safer, slightly more repetitive text. With a weak model, the safer settings read better; with a strong model, \(p = 0.9\)–\(0.95\) alone is a common default.

!!! note "A word of caution"
    These are automatic measures on a small model. Holtzman et al. also ran human evaluations on GPT-2 Large, where nucleus sampling was judged best. Our measures cannot judge meaning, only the statistical symptoms.

## 7. Choosing settings for a task

!!! question "Why needed?"
    The Prompt Engineering course frames decoding as a **randomness budget**: spend it only where many different answers are acceptable.

A useful guiding question: **how many different answers would I accept?** If one (a label, a fact, a working program), use no randomness. If many (a slogan, a story), spend more. The subject does not decide it.

| Task | Acceptable answers | Temperature | Top-p | Top-k |
|---|---|---|---|---|
| classification, extraction, JSON | one label | 0 | n/a | 1 |
| Q&A from a given text | one | 0–0.2 | 0.5–0.9 | 10–40 |
| summarisation | one faithful summary, many wordings | 0–0.3 | 0.9–1.0 | 20–40 |
| code, one answer | one working program | 0–0.2 | 0.9–0.95 | optional |
| code, many tries + unit tests | any that passes | 0.6–0.8 | 0.95 | 40 |
| reasoning, one chain | one final answer | 0–0.3 | 0.9 | optional |
| reasoning, vote over N chains (self-consistency) | one answer, many routes | 0.5–0.8 | 0.9–0.95 | 40 |
| brainstorming, stories | many | 0.8–1.2 | 0.95 | 50+ |

These are common starting points, to be tuned on your own data. Four rules go with them:

- **Change one setting at a time**, otherwise you cannot tell what caused a change. Many providers advise tuning temperature *or* top-p, not both.
- **\(T = 0\) switches the other knobs off**: the top token always wins, so top-k and top-p do nothing.
- **\(T = 0\) is not a guarantee of identical outputs.** If two tokens have almost equal scores (for example 14.3021 and 14.3020), tiny floating-point differences between runs, batch sizes or hardware can swap them, and every later token changes. Keep outputs short and structured, pin the model version, and set a seed where offered.
- **Self-consistency needs randomness.** Voting over 5 reasoning chains at \(T = 0\) gives 5 identical chains; use \(T \approx 0.7\) (covered with the other prompting techniques in the Prompt Engineering chapter).

!!! note "Faithfulness and temperature"
    For summaries of legal, medical or financial text stay near \(T = 0\): the risky words are numbers, negations (*not*, *no*) and near-pairs (*may/must*, *increase/decrease*). A random slip to *60 days' notice* instead of *30* still reads smoothly, so a reader may not notice.

Some newer hosted reasoning models fix or ignore these parameters; then the prompt (format, examples, length) is the only control.

## Code

=== "From scratch"

    ```python
    import numpy as np

    def softmax(z):
        e = np.exp(z - z.max()); return e / e.sum()

    def apply_temperature(logits, T):
        return logits / T                         # T -> 0: argmax, T -> inf: uniform

    def top_k_filter(logits, k):
        kth = np.sort(logits)[-k]
        return np.where(logits >= kth, logits, -np.inf)

    def top_p_filter(logits, p):
        order = np.argsort(logits)[::-1]
        probs = softmax(logits)[order]
        before = np.cumsum(probs) - probs         # mass of the tokens ranked above
        keep = order[before < p]                  # the token that crosses p is kept
        out = np.full_like(logits, -np.inf); out[keep] = logits[keep]
        return out

    def next_token(logits, T=1.0, k=None, p=None, greedy=False,
                   rng=np.random.default_rng(0)):
        if greedy:
            return int(np.argmax(logits))
        z = apply_temperature(logits, T)
        if k: z = top_k_filter(z, k)
        if p: z = top_p_filter(z, p)
        return int(rng.choice(len(z), p=softmax(z)))

    # doing 50%, reading 30%, teaching 15%, guessing 5%
    logits = np.log([0.50, 0.30, 0.15, 0.05])
    for T in (0.5, 1.0, 2.0):
        print(f"T={T}:", np.round(100 * softmax(apply_temperature(logits, T)), 1))
    print("top-k=2:", np.round(100 * softmax(top_k_filter(logits, 2)), 1))
    print("top-p=0.9:", np.round(100 * softmax(top_p_filter(logits, 0.9)), 1))
    # T=0.5: [68.5 24.7  6.2  0.7]   T=1.0: [50. 30. 15. 5.]   T=2.0: [37.9 29.4 20.8 12.]
    # top-k=2: [62.5 37.5  0.  0.]   top-p=0.9: [52.6 31.6 15.8  0.]
    ```

=== "Hugging Face"

    ```python
    import torch, sentencepiece as spm
    from transformers import GPT2LMHeadModel

    # Our text8 GPT, converted to a GPT2LMHeadModel (same architecture;
    # max logit difference after conversion: 1.8e-5)
    sp = spm.SentencePieceProcessor(model_file="bpe8k.model")
    model = GPT2LMHeadModel.from_pretrained("text8-gpt").eval()
    prompt = torch.tensor([sp.encode("the river flows through the old town and")])

    settings = {
        "greedy":      dict(do_sample=False),
        "beam search": dict(do_sample=False, num_beams=5),
        "temperature": dict(do_sample=True, temperature=0.7, top_k=0),
        "top-k":       dict(do_sample=True, top_k=40),
        "top-p":       dict(do_sample=True, top_p=0.9, top_k=0),
        "top-p + T":   dict(do_sample=True, top_p=0.9, temperature=0.8, top_k=0),
    }
    for name, kw in settings.items():
        torch.manual_seed(3)
        out = model.generate(prompt, max_new_tokens=20, pad_token_id=0, **kw)
        print(f"{name:12s}", sp.decode(out[0, prompt.shape[1]:].tolist()))
    # greedy       the river is the capital of the river the river is the capital of ...
    # beam search  the city of the city is the largest city in the city the city is ...
    # top-p        road district that is finally caught the province of the river port ...
    ```

    Note `top_k=0`: `generate` applies top-k = 50 by default, so it must be switched off to get pure temperature or pure top-p sampling.

=== "PyTorch"

    ```python
    import torch

    def filter_logits(lo, T=1.0, k=None, p=None):
        lo = lo / T
        if k:
            kth = lo.topk(k).values[..., -1:]
            lo = lo.masked_fill(lo < kth, float("-inf"))
        if p:
            s, idx = lo.sort(descending=True)
            probs = s.softmax(-1)
            drop = probs.cumsum(-1) - probs >= p          # mass above >= p: outside nucleus
            s = s.masked_fill(drop, float("-inf"))
            lo = torch.full_like(lo, float("-inf")).scatter(-1, idx, s)
        return lo

    @torch.no_grad()
    def generate(model, prompt, n, T=1.0, k=None, p=None, greedy=False, seed=0):
        g = torch.Generator().manual_seed(seed)
        x = prompt.clone()
        for _ in range(n):
            lo = model(x[:, -128:])[:, -1]                 # logits for the next token
            nxt = (lo.argmax(-1, keepdim=True) if greedy else
                   torch.multinomial(filter_logits(lo, T, k, p).softmax(-1), 1, generator=g))
            x = torch.cat([x, nxt], 1)
        return x[:, prompt.shape[1]:]

    @torch.no_grad()
    def beam_search(model, prompt, n, B=5):
        beams = [(0.0, prompt[0].tolist())]
        for _ in range(n):
            x = torch.tensor([b[1] for b in beams])
            lp = model(x[:, -128:])[:, -1].log_softmax(-1)
            cand = [(s + v, seq + [i]) for (s, seq), row in zip(beams, lp)
                    for v, i in zip(*map(torch.Tensor.tolist, row.topk(B)))]
            beams = sorted(cand, key=lambda c: -c[0])[:B]
        return torch.tensor(beams[0][1][prompt.shape[1]:])[None]
    ```

=== "TensorFlow"

    ```python
    import tensorflow as tf

    def sample_next(logits, temperature=1.0, top_k=0, top_p=1.0, seed=0):
        """logits: (batch, vocab). Returns one sampled token id per row."""
        z = logits / temperature
        if top_k:
            kth = tf.math.top_k(z, k=top_k).values[:, -1:]
            z = tf.where(z < kth, -1e9, z)
        if top_p < 1.0:
            sorted_z = tf.sort(z, direction="DESCENDING")
            before = tf.cumsum(tf.nn.softmax(sorted_z), axis=-1, exclusive=True)
            cutoff = tf.reduce_min(tf.where(before < top_p, sorted_z, 1e9), axis=-1, keepdims=True)
            z = tf.where(z < cutoff, -1e9, z)
        return tf.random.stateless_categorical(z, 1, seed=[seed, 0])[:, 0]

    logits = tf.math.log([[0.50, 0.30, 0.15, 0.05]])
    draws = tf.concat([sample_next(logits, top_p=0.9, seed=s) for s in range(5000)], 0)
    print((tf.math.bincount(tf.cast(draws, tf.int32), minlength=4) / 5000).numpy())
    # [0.526  0.3196 0.1544 0.    ]   (expected 0.526, 0.316, 0.158, 0)
    ```

All four tabs were run (NumPy, Transformers 5.27, PyTorch 2.15, TensorFlow 2.22, CPU); the outputs shown are real. The PyTorch functions produced every number and sample in this post.

## Exam-style questions

??? question "Q1. Logits for four tokens are (2.0, 1.0, 0.5, −1.0). Give the probabilities at T = 1 and T = 0.5."
    \(T = 1\): \(e^{2} = 7.389\), \(e^{1} = 2.718\), \(e^{0.5} = 1.649\), \(e^{-1} = 0.368\); total 12.124 → (0.609, 0.224, 0.136, 0.030). \(T = 0.5\): logits double to (4, 2, 1, −2): \(54.598, 7.389, 2.718, 0.135\); total 64.840 → (0.842, 0.114, 0.042, 0.002). Lower temperature sharpens; the order is unchanged.

??? question "Q2. Show that T → 0 gives greedy decoding and T → ∞ gives the uniform distribution."
    \(p_i(T) = e^{z_i/T}/\sum_j e^{z_j/T}\). Divide top and bottom by \(e^{z_{\max}/T}\): \(p_i = e^{(z_i - z_{\max})/T}/\sum_j e^{(z_j-z_{\max})/T}\). As \(T\to 0\), every term with \(z_j < z_{\max}\) goes to \(e^{-\infty} = 0\), so all mass goes to the argmax (split equally if there are ties). As \(T\to\infty\), every exponent goes to 0, every term to 1, so \(p_i = 1/|V|\).

??? question "Q3. Probabilities (0.40, 0.25, 0.15, 0.10, 0.06, 0.04). Which tokens does top-p = 0.8 keep, and what are their new probabilities? What does top-k = 2 give?"
    Cumulative: 0.40, 0.65, 0.80 → the third token brings the total to 0.80 ≥ 0.8, so keep the first three. Renormalise by 0.80: (0.50, 0.3125, 0.1875). Top-k = 2: (0.40, 0.25)/0.65 = (0.615, 0.385).

??? question "Q4. Why does beam search produce worse open-ended text than sampling, even though it finds more probable sequences?"
    The most probable continuation of a language model is generic and repetitive, and repetition reinforces itself: after one repeat the model is more confident of the next. Human text regularly contains lower-probability tokens. On our text8 GPT, beam search reached −0.89 log-prob per token but 79.5% repeated 4-grams; the real continuation had −4.78 and 0.8%. Maximising likelihood is the wrong objective when many outputs are valid.

??? question "Q5. Give one situation where top-k = 40 is too permissive and one where it is too restrictive. How does top-p fix both?"
    Too permissive: after *president of the united*, our model puts 90% on 3 tokens (*states, kingdom, nations*); top-40 also allows 37 tokens holding 5% of the mass. Too restrictive: after *she was born in*, the top 40 tokens cover only 47% of the mass, so half of the plausible continuations are cut. Top-p = 0.9 keeps 3 tokens in the first case and 1,107 in the second, because the nucleus size follows the model's confidence.

??? question "Q6. Is temperature applied before or after top-k / top-p? Does it matter?"
    Usually before (Hugging Face applies temperature first). For top-k it does not matter which tokens are kept (temperature preserves the order) but it changes their final probabilities. For top-p it matters: a lower \(T\) sharpens the distribution, so the nucleus for the same \(p\) gets smaller.

??? question "Q7. A support-ticket classifier must output one of 4 labels. Which settings and why? What if you also want a confidence score?"
    \(T = 0\) (or top-k = 1): one correct label, and the same input should always get the same label; top-p is irrelevant at \(T = 0\). For a confidence estimate, sample the answer 5 times at \(T \approx 0.7\) and report how often the labels agree, or read the label token's probability if the API exposes log-probabilities.

??? question "Q8. Why can T = 0 still give different outputs on two runs?"
    Greedy decoding picks the argmax, but when two tokens have nearly equal logits (e.g. 14.3021 vs 14.3020), floating-point differences from batching, parallel reductions or different hardware can swap them. After one different token, the whole continuation differs. Mitigate with short, structured outputs, pinned model versions and seeds where available.

??? question "Q9. In self-consistency, 5 reasoning chains give the answers 42, 42, 38, 42, 40. What is the output, and why is T = 0 useless here?"
    The majority answer, 42 (3 of 5 votes). At \(T = 0\) all 5 chains are identical, so the vote adds nothing; a moderate temperature (0.5–0.8) is needed so that the chains take different routes, letting wrong answers scatter while the right one repeats.

??? question "Q10. Compute the entropy of (0.5, 0.3, 0.15, 0.05) and of its T = 0.5 version (0.685, 0.247, 0.062, 0.007)."
    \(H = -\sum p\log_2 p\). Original: \(0.5(1) + 0.3(1.737) + 0.15(2.737) + 0.05(4.322) = 0.5 + 0.521 + 0.411 + 0.216 = 1.65\) bits. At \(T = 0.5\): \(0.685(0.546) + 0.247(2.017) + 0.062(4.012) + 0.007(7.16) = 0.374 + 0.498 + 0.249 + 0.050 = 1.17\) bits. Lower temperature, lower entropy, less randomness.

## Further learning

There is no single lecture video for this topic in the course; the Prompt Engineering course points to the Hugging Face blog post *How to generate text: using different decoding methods for language generation with Transformers* (von Platen, 2020), which walks through greedy, beam, top-k and top-p with GPT-2 examples. For the theory of degeneration, read the first four pages of Holtzman et al. (2020).

## References

1. Course material: *Prompt Engineering, Course Introduction* (language model control: temperature, top-k, top-p) and *Prompting for Tasks* (settings per task, randomness budget, evaluation).
2. D. Jurafsky & J. H. Martin, *Speech and Language Processing* (3rd ed. draft), Ch. 10 "Large Language Models", §10.2 "Sampling for LLM generation" (top-k, top-p, temperature).
3. A. Holtzman, J. Buys, L. Du, M. Forbes, Y. Choi (2020). *The Curious Case of Neural Text Degeneration.* ICLR.
4. A. Fan, M. Lewis, Y. Dauphin (2018). *Hierarchical Neural Story Generation.* ACL (top-k sampling).
5. A. Radford et al. (2019). *Language Models are Unsupervised Multitask Learners* (GPT-2; top-k = 40 samples).
6. I. Sutskever, O. Vinyals, Q. Le (2014). *Sequence to Sequence Learning with Neural Networks* (beam search for NMT).
7. Y. Wu et al. (2016). *Google's Neural Machine Translation System* (length normalisation).
8. J. Hewitt, C. Manning, P. Liang (2022). *Truncation Sampling as Language Model Desmoothing* (η-sampling).
9. C. Meister, T. Pimentel, G. Wiher, R. Cotterell (2023). *Locally Typical Sampling.* TACL.
10. M. Nguyen et al. (2024). *Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs.* arXiv:2407.01082.
11. X. Wang et al. (2023). *Self-Consistency Improves Chain of Thought Reasoning in Language Models.* ICLR.
12. P. von Platen (2020). *How to generate text: using different decoding methods for language generation with Transformers.* Hugging Face blog.

