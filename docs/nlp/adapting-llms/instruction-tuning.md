---
title: "Instruction Tuning: FLAN, Self-Instruct & LIMA"
status: deep
description: "Instruction tuning (SFT) explained: how FLAN, Self-Instruct, Evol-Instruct, Orca and LIMA built their data, with a small GPT tuned as an example."
---

A pre-trained GPT continues text; a chat model **follows instructions**. Instruction tuning (supervised fine-tuning, SFT) bridges the two by fine-tuning on (instruction, answer) pairs from many tasks. This post follows how that data was obtained, from human templates to LLM-written data to a small curated set, and instruction-tunes our own small GPT:

- the SFT objective, and why only the **answer** tokens carry loss;
- human-crafted data: **FLAN**, **T0**, **Super-NaturalInstructions**;
- synthetic data: **Self-Instruct** and Alpaca, **Evol-Instruct**, **Orca**, **instruction back-translation**;
- **LIMA** and the superficial alignment hypothesis;
- an experiment: does pre-training help a tiny model follow instructions phrased in ways it never saw?

!!! abstract "Syllabus"
    **Large Language Models, Unit 4:** instruction tuning: FLAN, Super-NaturalInstructions, Self-Instruct, Evol-Instruct, Orca, instruction back-translation, LIMA (Lecture 13). **Generative AI Applications, Module 1:** SFT and RLHF (how ChatGPT was trained); training LLMs: instruction and task fine-tuning.

    **Prerequisites:** [GPT: Causal LM Pre-training](../pretrained-lms/gpt.md) (the model, causal LM loss, in-context learning), [BERT](../pretrained-lms/bert.md) (pre-train then fine-tune), [Decoding Strategies](../pretrained-lms/decoding-strategies.md).

!!! info "The experiments on this page"
    Our text8 GPT (4 layers, \(d = 256\), 5.3M parameters, SentencePiece BPE 8k) is fine-tuned on six synthetic word tasks (reverse, first word, last word, count, repeat twice, copy), each asked in 3 **training** phrasings; it is tested on the training phrasings and on 2 **unseen** phrasings per task, with 60, 600 or 6,000 training examples, against the same network trained from random initialisation. Exact-match accuracy with greedy decoding, 300 test prompts each, 1 seed. All on 4 CPU cores.

## Why do we need instruction tuning?

A pre-trained GPT is trained to **continue text**. Ask it a question and it often continues with another question, a list of similar questions, or an essay that never answers. GPT-3 needed carefully written few-shot prompts to do a task. The gap in one line:

| | Behaviour |
|---|---|
| **observed** (pre-training) | next-word prediction on web text |
| **desired** | follow an instruction: answer, summarise, translate, refuse, "answer all questions as Shakespeare would" |

<span class="def">**Instruction tuning** (also called **supervised fine-tuning, SFT**) closes that gap: continue training the pre-trained model on many \((\text{instruction}, \text{output})\) pairs written in natural language, covering many different tasks.</span> The model learns the **format** "an instruction is followed by its answer", and because the tasks are diverse, this carries over to **new** instructions it never saw.

The catch: *the instruction-tuning data should be diverse and have high coverage.* Most of this post is about where that data comes from.

!!! note "Where this sits"
    Instruction tuning is the first of the three stages that turned GPT-3 into ChatGPT: **pre-training** (next-token prediction on raw text, [GPT](../pretrained-lms/gpt.md)) → **instruction tuning / SFT** (this post) → **preference alignment** (RLHF or DPO, the next post).

## How the ideas evolved

```mermaid
flowchart TD
    A["GPT-3 (2020)<br/>few-shot prompting only"] -- "prompts must be engineered;<br/>zero-shot is weak" --> B["FLAN, T0 (2021)<br/>NLP datasets rewritten with templates"]
    B -- "few tasks, templated,<br/>not like real user requests" --> C["Super-NaturalInstructions (2022)<br/>1,616 tasks with written definitions"]
    C -- "human data is slow and costly to write" --> D["Self-Instruct, Alpaca (2022–23)<br/>an LLM writes the instructions"]
    D -- "synthetic instructions are simple" --> E["Evol-Instruct (WizardLM), Orca (2023)<br/>harder instructions, explained answers"]
    D -- "outputs are only as good as the teacher" --> F["Instruction back-translation (2023)<br/>human text as outputs, LLM writes the instruction"]
    E --> G["LIMA (2023)<br/>1,000 curated examples are enough"]
    F --> G
    style G fill:#3c5ac8
    G["<span style='color:#fff'>LIMA (2023)<br/>1,000 curated examples are enough</span>"]
```

## 1. How instruction tuning works

!!! question "Why needed?"
    We need an objective that teaches "given this instruction, produce this answer", using the same model and the same loss as pre-training.

### Decoder-only models

Write the instruction as tokens \(i_{1:m}\) and the desired output as \(o_{1:n}\), followed by an end token \(o_{n+1} = \langle|\text{endoftext}|\rangle\). Concatenate them into one sequence and train with the usual next-token loss, but **only on the output tokens**:

\[
\mathcal{L}(\theta) = -\sum_{j=0}^{n} \log p_\theta\big(o_{j+1} \mid o_{1:j},\, i_{1:m}\big),
\]

where \(o_{1:0}\) is empty. The instruction tokens are inputs only: their next-token predictions are not scored (they are **masked** out of the loss, label \(-100\) in PyTorch). The model must learn to produce answers, not to produce instructions.

!!! example "Which tokens carry loss"
    Sequence: `instruction reverse the words input red green blue answer` → `blue green red <eos>`.

    | position | input token | target (next token) | in the loss? |
    |---|---|---|---|
    | 1 | instruction | reverse | no |
    | … | … | … | no |
    | 8 | blue | answer | no |
    | 9 | answer | **blue** | yes |
    | 10 | blue | **green** | yes |
    | 11 | green | **red** | yes |
    | 12 | red | **\<eos\>** | yes |

    Four of the twelve positions are trained. Learning to emit `<eos>` matters: it teaches the model to **stop** when the answer is complete, which a pre-trained model never learned.

<figure markdown="span" class="slide-fig">
  ![Instruction tuning a decoder-only model](img/slides/l13-it-decoder.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Instruction tuning a decoder-only model: the loss is on the output tokens only. <span class="slide-src">LLM Lecture 13, slide 33 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

### Encoder–decoder models

For T5-style models (FLAN-T5, T0, Tk-Instruct), the instruction goes into the **encoder** and the decoder generates the output with cross-attention to it. The loss is the same sum over output tokens; there is nothing to mask because the instruction is never a decoder target.

| | Decoder-only (GPT, LLaMA) | Encoder–decoder (T5) |
|---|---|---|
| instruction | prefix of the same sequence | encoder input |
| attention to instruction | causal self-attention | bidirectional encoder + cross-attention |
| loss | output tokens only (instruction masked) | decoder tokens (all are output) |
| examples | Alpaca, Vicuna, WizardLM, LIMA | FLAN-T5, T0, Tk-Instruct |

<figure markdown="span" class="slide-fig">
  ![Instruction tuning an encoder-decoder model](img/slides/l13-it-encdec.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Instruction tuning an encoder-decoder model: the instruction goes to the encoder, the output is decoded. <span class="slide-src">LLM Lecture 13, slide 34 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

## 2. Human-crafted instruction data

!!! question "Why needed?"
    The first idea: thousands of labelled NLP datasets already exist. Rewrite each as natural-language instructions.

### FLAN and T0: templates over existing datasets

**FLAN** (Wei et al., 2021) took 62 NLP datasets in 12 task clusters (NLI, sentiment, QA, translation, …) and wrote about 10 **templates** per dataset that turn each example into an instruction. One premise/hypothesis pair from an NLI dataset becomes several instructions:

| Template | Text sent to the model |
|---|---|
| 1 | `<premise>` Based on the paragraph above, can we conclude that `<hypothesis>`? `<options>` |
| 2 | `<premise>` Can we infer the following? `<hypothesis>` `<options>` |
| 3 | Read the following and determine if the hypothesis can be inferred from the premise. Premise: `<premise>` Hypothesis: `<hypothesis>` `<options>` |

The key test was **unseen task clusters**: to evaluate on NLI, all NLI datasets were held out of training. Instruction-tuned FLAN (137B) beat zero-shot GPT-3 (175B) on 20 of 25 datasets. T0 (Sanh et al., 2021) did the same on T5 with crowd-sourced prompts (PromptSource).

<figure markdown="span" class="slide-fig">
  ![FLAN instruction templates for an NLI example](img/slides/l13-flan-templates.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> FLAN turns one NLI example into several instruction templates. <span class="slide-src">LLM Lecture 13, slide 35 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

### Super-NaturalInstructions

FLAN's tasks were templated versions of classic benchmarks. **Super-NaturalInstructions** (Wang et al., 2022) collected **1,616 tasks** from NLP practitioners, each with:

- a **definition** written in plain language ("Given an utterance and recent dialogue context …, output Yes if the utterance contains the small-talk strategy, otherwise output No"),
- **positive examples** with explanations, and **negative examples** with explanations of what went wrong,
- the task instances.

Tasks come from three sources: tasks contributed by practitioners, creative modifications of existing NLP tasks, and synthetic tasks that can be described in a few sentences. Tk-Instruct (T5-11B) trained on it generalised to unseen tasks better than the much larger InstructGPT on this benchmark.

!!! example "Instruction-tuned models are quick learners"
    Gupta et al. (2023) fine-tuned an instruction-tuned model (Tk-Instruct) on a fraction of each downstream task's training data, against a plain T5 fine-tuned on all of it (ROUGE-L on Super-NaturalInstructions tasks; from the paper):

    | Model | training data used | ROUGE-L |
    |---|---|---|
    | Tk-Instruct, few-shot in context | none | 54.30 |
    | Tk-Instruct, fine-tuned | 6% | 70.40 |
    | Tk-Instruct, fine-tuned | 25% | 73.14 |
    | T5, fine-tuned (supervised SOTA) | 100% | 70.99 |

    With 6% of the data, the instruction-tuned model nearly matches the fully supervised one; with 25% it beats it.

!!! failure "Drawback"
    Human-written data is **slow and expensive**, and benchmark-derived tasks look little like what users actually ask a chatbot (write an email, plan a trip, debug code).

## 3. Synthetic instruction data: Self-Instruct

!!! question "Why needed?"
    Use a pre-trained LLM itself to write new tasks and their answers. Cheap, fast, and often better than templated human data.

**Self-Instruct** (Wang et al., 2023) starts from **175 seed tasks**, each with one instruction and one instance, and grows a task pool in four steps:

```mermaid
flowchart TD
    S["Task pool<br/>(175 human seed tasks)"] --> G["1. Instruction generation<br/>prompt the LM with 8 tasks from the pool<br/>(6 human + 2 generated); it writes Task 9"]
    G --> C["2. Classification task identification<br/>few-shot: 'Is it classification? Yes/No'"]
    C -- "yes" --> O["3a. Output-first instance generation<br/>write the class label, then an input for it"]
    C -- "no" --> I["3b. Input-first instance generation<br/>write an input, then the output"]
    O --> F["4. Filtering<br/>keep if ROUGE-L with every pooled<br/>instruction < 0.7; drop invalid, duplicate"]
    I --> F
    F -- "add to pool" --> S
```

Why two ways of generating instances? For classification, **input-first** generation is biased towards one label (the model writes a positive review, then labels it positive, again and again). Writing the **label first** and then an input for it gives balanced classes.

The result with GPT-3 (davinci): about 52k instructions and 82k instances. Fine-tuning GPT-3 on its own generated data closed most of the gap to InstructGPT (ROUGE-L on unseen Super-NaturalInstructions tasks, from the paper):

| Model (175B) | ROUGE-L |
|---|---|
| GPT-3 (vanilla) | 6.8 |
| GPT-3 + T0 training data | 37.9 |
| GPT-3 Self-Instruct | 39.9 |
| InstructGPT-001 | 40.8 |
| GPT-3 + SuperNI training | 49.5 |
| GPT-3 Self-Instruct + SuperNI training | 51.6 |

**Alpaca** (Stanford, 2023) applied the same recipe with text-davinci-003 as the generator and fine-tuned LLaMA-7B on the 52k results, for a few hundred dollars.

<figure markdown="span" class="slide-fig">
  ![Self-Instruct pipeline](img/slides/l13-self-instruct.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> The Self-Instruct pipeline: generate instructions, classify the task type, generate instances, filter. <span class="slide-src">LLM Lecture 13, slide 43 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

!!! failure "Drawback"
    Generated instructions are **simple and similar to the seeds**, and the outputs are no better than the generator model.

## 4. Harder and richer synthetic data: Evol-Instruct and Orca

### Evol-Instruct (WizardLM)

!!! question "Why needed?"
    Most instruction datasets contain only easy instructions. Ask an LLM to **rewrite** instructions into harder or rarer ones.

Evol-Instruct (Xu et al., 2023) has two parts:

| Part | What it does | Prompt idea |
|---|---|---|
| **Instruction evolver, in-depth** | makes an instruction harder: *add constraints*, *deepen*, *concretise*, *increase reasoning steps*, *complicate the input* | "You are a Prompt Rewriter … rewrite the given prompt into a more complex version … add one more constraint" |
| **Instruction evolver, in-breadth** | writes a **new** instruction in the same domain but rarer, for topic and skill coverage | "You are a Prompt Creator … draw inspiration from the #Given Prompt# to create a brand new prompt … even more rare" |
| **Instruction eliminator** | discards failed evolutions | e.g. the response is non-informative ("sorry, I cannot"), the new prompt copies the old one, or it is only punctuation |

!!! example "One instruction, evolved in depth"
    | Round | Instruction |
    |---|---|
    | seed | Write a function that adds two numbers. |
    | + constraints | Write a function that adds two numbers **without using the + operator**. |
    | + reasoning | … and **explain step by step** why your bit-level method handles negative numbers. |
    | in-breadth | Write a function that **checks whether two strings are anagrams**. |

    (Illustrative example, written for this post.)

Fine-tuning LLaMA on the evolved data gave **WizardLM**, which human raters preferred to Alpaca and Vicuna on complex instructions.

### Orca: learning the explanation, not only the answer

!!! question "Why needed?"
    Small models trained on short teacher answers learn the **style** of a large model but not its reasoning. Orca (Mukherjee et al., 2023) asks the teacher for **explanations**.

Orca adds a **system instruction** to each FLAN-v2 query, sampled from a diverse set: *"explain like I'm five"*, *"think step by step and justify your answer"*, *"you are a helpful assistant who always provides explanations"*. The teacher (ChatGPT for about 5M examples, then GPT-4 for about 1M) answers with its reasoning, and the 13B student is trained on these **explanation traces**.

| Data | Teacher response to "Which of A–E is an Italian word for light? …" |
|---|---|
| ordinary | `B frigorifero` (just the label) |
| Orca-style (with a system instruction) | a short paragraph explaining what each option means, then the answer |

The information content per example is far higher, and Orca-13B came much closer to ChatGPT on reasoning benchmarks (BigBench-Hard, AGIEval) than Vicuna-13B.

<figure markdown="span" class="slide-fig">
  ![Orca: adding a system instruction to get explanations from GPT-4](img/slides/l13-orca.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Orca adds system instructions so the teacher explains its reasoning. <span class="slide-src">LLM Lecture 13, slide 49 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

!!! failure "Drawback"
    The student is capped by the teacher, and "imitation" can copy style without capability: small models trained on ChatGPT outputs sound confident even when wrong (Gudibande et al., 2023, "The False Promise of Imitating Proprietary LLMs").

## 5. Instruction back-translation

!!! question "Why needed?"
    Humans have written billions of good **answers** on the web (how-to guides, explanations, stories). What is missing is the **instruction** each one answers. Generate the instruction instead of the answer, so the outputs stay human-quality.

Named after back-translation in machine translation (translate target-language text back into the source language to make extra training pairs). Li et al. (2023, "Humpback") with LLaMA:

| Step | What happens |
|---|---|
| 1. gather data | a small **seed** set of 3,200 human (instruction, response) pairs (Open Assistant) and a large set of **unlabelled** web text (ClueWeb) |
| 2. back-translation model | fine-tune LLaMA on the seed pairs **reversed**: input = response, output = instruction |
| 3. generate raw data | feed it the web passages: each gets a predicted instruction → candidate (instruction, response) pairs |
| 4. evaluation model | a seed-tuned model rates each candidate pair for quality (1–5 scale) |
| 5. filter and fine-tune | keep the high-scoring pairs, fine-tune; repeat the curation with the improved model |

The resulting model ranked above other LLaMA-based models that did not use distilled data from proprietary models, on the Alpaca leaderboard.

<figure markdown="span" class="slide-fig">
  ![Instruction back-translation steps](img/slides/l13-backtranslation.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Instruction back-translation, step by step. <span class="slide-src">LLM Lecture 13, slide 50 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

## 6. Instruction tuning a small GPT

!!! question "Why do this?"
    To see each claim with real numbers on a model small enough to train here: does a pre-trained model follow instructions before tuning? How much tuning data does it need? Does it generalise to **phrasings it never saw**, and does pre-training matter for that?

**Setup.** Six word tasks (reverse the words, first word, last word, count the words, repeat twice, copy), each asked in 3 **training** phrasings ("what is the last word", "give the last word", "write only the last word") and tested also on 2 **unseen** phrasings ("which word comes at the end", "name the final word"). The prompt is `instruction <phrasing> input <3–6 words> answer`, the target is the answer plus `<eos>`, and the loss covers only the answer (§1). Each model is fine-tuned for 600 steps of 32 examples drawn from a pool of 60, 600 or 6,000 distinct examples; exact match with greedy decoding on 300 test prompts per condition, one seed.

| tuning pool | pre-trained GPT, seen phrasings | random init, seen | pre-trained, **unseen** phrasings | random init, unseen |
|---|---|---|---|---|
| none (before tuning) | 0.0% | — | 0.0% | — |
| 60 | 8.0% | 9.0% | 4.3% | 6.0% |
| 600 | 18.7% | 22.0% | 9.3% | 9.7% |
| 6,000 | **56.7%** | 18.0% | 5.3% | 3.7% |

Per task, with 6,000 examples (seen phrasings): pre-trained *first word* 97%, *last word* 96%, *count* 62%, *copy* 53%, *repeat* 26%, *reverse* 0%; from random init only *count* was learned (98%: it needs one of four number words), everything else stayed near 0.

<figure markdown="span">
  ![Exact-match accuracy of the pre-trained and randomly initialised GPT after instruction tuning, on training phrasings and unseen phrasings](img/inst-results.svg){ width="680" }
  <figcaption>(a) With enough diverse examples, the pre-trained model learns the tasks three times better than the same network from scratch. (b) Neither model follows the instructions when they are worded differently. Before tuning, both scored 0%.</figcaption>
</figure>

What this shows, and what it does not:

- **Before tuning the model never answered correctly** (0%): a pre-trained LM continues the text instead of answering, exactly the gap instruction tuning closes.
- **Pre-training helps, given enough distinct examples.** With 6,000 examples the pre-trained model reached 56.7% against 18.0% from scratch, learning to copy, select and stop with `<eos>`. With 60 or 600 examples the two were equal: the small pools were memorised rather than learned from. Diversity of data mattered more than the number of steps, which were the same in every run.
- **No generalisation to new wording.** "Which word comes at the end" was answered correctly 2% of the time after learning "what is the last word" to 96%. A 5M-parameter model trained on Wikipedia does not know that these phrasings mean the same thing; FLAN's zero-shot gains appeared only for models of tens of billions of parameters, and smaller models were even hurt by instruction tuning on unseen tasks (Wei et al., 2021). This is the same limit the [Prompting for Tasks](../../genai-apps/prompt-engineering/prompting-for-tasks.md#4-classification) experiment found for few-shot prompting: following new instructions is a capability of scale.
- One seed per condition, so differences of a few points (e.g. 18.7% vs 22.0%) are noise.

## 7. LIMA: less is more

!!! question "Why needed?"
    If pre-training already provides the knowledge, how much instruction data is really needed?

**Superficial alignment hypothesis** (Zhou et al., 2023): *a model's knowledge and capabilities are learnt almost entirely during pre-training, while alignment teaches it which sub-distribution of formats should be used when interacting with users.* Corollary: a small number of examples should be enough.

LIMA fine-tunes LLaMA-65B on only **1,000** carefully chosen examples, with no RLHF:

| Source | Examples | Avg input length | Avg output length |
|---|---|---|---|
| Stack Exchange (STEM) | 200 | 117 | 523 |
| Stack Exchange (Other) | 200 | 119 | 530 |
| wikiHow | 200 | 12 | 1,811 |
| Pushshift r/WritingPrompts | 150 | 34 | 274 |
| Natural Instructions | 50 | 236 | 92 |
| Paper Authors (Group A) | 200 | 40 | 334 |

On 300 test prompts, human raters judged LIMA's answer **equal to or better than** the baseline's in this share of cases (wins + ties, from the paper's figure):

| Baseline | LIMA wins | tie | LIMA loses | wins + ties |
|---|---|---|---|---|
| Alpaca 65B (52k examples) | 53% | 21% | 26% | 74% |
| DaVinci003 (RLHF) | 44% | 21% | 35% | 65% |
| Bard (April 2023) | 33% | 25% | 42% | 58% |
| Claude (April 2023) | 24% | 22% | 54% | 46% |
| GPT-4 (April 2023) | 18% | 25% | 57% | 43% |

So 1,000 good examples beat 52,000 generated ones (Alpaca), and came close to RLHF-trained models. **Quality and diversity matter more than quantity.**

<figure markdown="span" class="slide-fig">
  ![LIMA human and GPT-4 preference evaluations](img/slides/l13-lima.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> LIMA (1,000 examples) against five baselines, judged by humans (left) and GPT-4 (right). <span class="slide-src">LLM Lecture 13, slide 54 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

!!! failure "Drawback"
    Instruction tuning is **imitation**: the model learns to produce outputs that look like the demonstrations. It cannot learn what humans **prefer** between two acceptable answers, it learns to imitate even the demonstrators' mistakes, and it gets no signal for what **not** to say (harmful, untruthful or overconfident answers). LIMA's authors note the same: the model was less robust to adversarial prompts.

!!! success "What came next"
    Learn from **comparisons** instead of demonstrations: humans rank model outputs, a **reward model** learns their preferences, and the LLM is optimised against it (RLHF with PPO), or directly on the preference pairs (DPO). This is the alignment stage, the next post.
## Code

=== "From scratch"

    ```python
    import numpy as np
    rng = np.random.default_rng(0)

    def sft_loss(logits, tokens, n_prompt):
        """Next-token cross-entropy scored ONLY on the response tokens (instruction masked out)."""
        z = logits - logits.max(-1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(-1, keepdims=True))
        targets = tokens[1:]                                   # position j predicts token j+1
        mask = np.arange(1, len(tokens)) >= n_prompt           # targets that belong to the response
        nll = -logp[np.arange(len(targets)), targets]
        return nll[mask].mean(), mask

    vocab = "<eos> instruction reverse the words input red green blue answer".split()
    tok = {w: i for i, w in enumerate(vocab)}
    prompt = [tok[w] for w in "instruction reverse the words input red green blue answer".split()]
    response = [tok[w] for w in "blue green red".split()] + [tok["<eos>"]]
    tokens = np.array(prompt + response)

    logits = rng.normal(size=(len(tokens) - 1, len(vocab)))    # stand-in for a model's outputs
    loss, mask = sft_loss(logits, tokens, len(prompt))
    print("positions in the loss:", mask.astype(int))           # [0 0 0 0 0 0 0 0 1 1 1 1]
    print("SFT loss %.3f (uniform guess would be ln V = %.3f)" % (loss, np.log(len(vocab))))   # 3.345 vs 2.303 (random logits)
    ```

=== "Hugging Face"

    ```python
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel
    torch.manual_seed(0)
    V, EOS = 50, 0
    model = GPT2LMHeadModel(GPT2Config(vocab_size=V, n_positions=64, n_embd=64, n_layer=2, n_head=2,
                                       eos_token_id=EOS, bos_token_id=EOS))

    def example(seq):            # instruction id 1 = "reverse", 2 = "answer"
        prompt = [1] + seq + [2]; response = seq[::-1] + [EOS]
        ids = prompt + response
        labels = [-100] * len(prompt) + response               # -100 = ignored by the loss (instruction masked)
        return ids, labels

    def batch(n):
        exs = [example(torch.randint(3, V, (5,)).tolist()) for _ in range(n)]
        return torch.tensor([e[0] for e in exs]), torch.tensor([e[1] for e in exs])

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for step in range(301):
        ids, labels = batch(64)
        loss = model(input_ids=ids, labels=labels).loss       # HF shifts labels internally
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 0: print(step, round(loss.item(), 3))      # 0 3.933 | 100 0.085 | 200 0.057 | 300 0.045

    prompt = torch.tensor([[1, 10, 20, 30, 40, 7, 2]])
    out = model.generate(prompt, max_new_tokens=6, do_sample=False, eos_token_id=EOS, pad_token_id=EOS)
    print(out[0, 7:].tolist())                                 # [7, 40, 30, 20, 10, 0]: reversed, then <eos>
    # With the TRL library the same is: SFTTrainer(model, train_dataset=..., args=SFTConfig(completion_only_loss=True))
    ```

=== "PyTorch"

    ```python
    # Instruction tuning our pre-trained text8 GPT (as run for this post; the GPT class is the one from the GPT post)
    import random, torch, torch.nn.functional as F

    def batchify(examples, EOS=2):
        """examples: list of (prompt_ids, output_ids). Returns inputs X and targets Y with the prompt masked."""
        T = max(len(p) + len(o) for p, o in examples)
        X = torch.full((len(examples), T), EOS); Y = torch.full((len(examples), T), -100)
        for i, (p, o) in enumerate(examples):
            s = p + o; X[i, :len(s)] = torch.tensor(s)
            Y[i, len(p) - 1:len(s) - 1] = torch.tensor(o)      # position j predicts token j+1: only output tokens
        return X, Y

    def instruction_tune(model, data, steps=600, lr=1e-4, batch_size=32, seed=0):
        opt = torch.optim.AdamW(model.parameters(), lr=lr); g = random.Random(seed)
        for _ in range(steps):
            X, Y = batchify([g.choice(data) for _ in range(batch_size)])
            loss = F.cross_entropy(model(X).flatten(0, 1), Y.flatten(), ignore_index=-100)
            opt.zero_grad(); loss.backward(); opt.step()
        return model

    @torch.no_grad()
    def answer(model, prompt_ids, max_new=12, EOS=2):            # greedy until <eos>
        ids = list(prompt_ids)
        for _ in range(max_new):
            nxt = int(model(torch.tensor([ids[-128:]]))[0, -1].argmax()); ids.append(nxt)
            if nxt == EOS: break
        return ids[len(prompt_ids):]

    # data: sp.encode("instruction reverse the words input red green blue answer"),
    #       sp.encode("blue green red") + [EOS]      (SentencePiece BPE-8k ids, <eos> = 2)
    ```

=== "TensorFlow"

    ```python
    import numpy as np, tensorflow as tf
    V, EOS, T = 50, 0, 13
    rng = np.random.default_rng(0)

    def example():
        seq = list(rng.integers(3, V, 5)); prompt = [1] + seq + [2]; out = seq[::-1] + [EOS]
        s = prompt + out
        y = [-1] * (len(prompt) - 1) + out                       # targets, -1 = masked (instruction)
        return s[:-1], y

    inp = tf.keras.Input((T - 1,), dtype="int32")
    x = tf.keras.layers.Embedding(V, 64)(inp) + tf.keras.layers.Embedding(T, 64)(tf.range(T - 1))
    for _ in range(2):
        h = tf.keras.layers.LayerNormalization()(x)
        x = x + tf.keras.layers.MultiHeadAttention(2, 32)(h, h, use_causal_mask=True)
        x = x + tf.keras.layers.Dense(64)(tf.keras.layers.Dense(256, activation="gelu")(tf.keras.layers.LayerNormalization()(x)))
    model = tf.keras.Model(inp, tf.keras.layers.Dense(V)(x))

    def masked_loss(y, logits):
        y = tf.cast(y, tf.int32); m = tf.cast(y >= 0, tf.float32)
        l = tf.keras.losses.sparse_categorical_crossentropy(tf.maximum(y, 0), logits, from_logits=True)
        return tf.reduce_sum(l * m) / tf.reduce_sum(m)              # mean over output tokens only

    data = [example() for _ in range(6000)]
    X = np.array([d[0] for d in data]); Y = np.array([d[1] for d in data])
    model.compile(tf.keras.optimizers.Adam(3e-3), loss=masked_loss)
    hist = model.fit(X, Y, epochs=4, batch_size=64, verbose=0)
    print([round(v, 3) for v in hist.history["loss"]])   # [0.583, 0.0, 0.0, 0.0]
    test = [example() for _ in range(500)]; Xt = np.array([d[0] for d in test]); Yt = np.array([d[1] for d in test])
    pred = model.predict(Xt, verbose=0).argmax(-1); m = Yt >= 0
    print("held-out: all answer tokens right in %.1f%% of prompts" % (100 * np.mean([(pred[i][m[i]] == Yt[i][m[i]]).all() for i in range(500)])))   # 100.0%
    # A tiny transformer learns one fixed task (reverse 5 tokens) almost at once; the hard part of real SFT is diversity.
    ```

The from-scratch, Hugging Face (a tiny randomly initialised GPT-2) and TensorFlow tabs were run on CPU. The PyTorch tab is the training loop of our experiment in §6, shortened; the full script ran as described there, while this shortened tab was only syntax-checked.

## Exam-style questions

??? question "Q1. Write the SFT loss for a decoder-only model. Why are instruction tokens masked out, and why is the end-of-sequence token included?"
    \(\mathcal{L} = -\sum_{j=0}^{n} \log p_\theta(o_{j+1} \mid o_{1:j}, i_{1:m})\) over the output tokens \(o_1 \dots o_n\) and \(o_{n+1} = \langle\text{eos}\rangle\). Instruction tokens are conditioning only: training on them would spend capacity on **predicting user prompts** instead of answering them, and for long prompts with short answers it would swamp the answer signal. The end token is trained so the model learns **when to stop**; a pre-trained model has no notion of an answer being complete and rambles on.

??? question "Q2. A training sequence has a 40-token instruction and a 10-token answer plus end token. What fraction of positions carries loss? If the instruction were not masked, how would the gradient be split?"
    Sequence length 51; scored positions: 11 (10 answer tokens + end). Fraction \(11/50 = 22\%\) of the 50 next-token predictions. Unmasked, all 50 predictions count equally, so 39/50 = 78% of the loss (and gradient) would be about predicting the instruction itself.

??? question "Q3. FLAN held out whole task clusters for evaluation. Why not just hold out some examples of each dataset?"
    The claim being tested is **zero-shot generalisation to new tasks**. If any NLI dataset were in training, evaluation on another NLI dataset would measure transfer within a seen task type, not the ability to follow an unseen instruction. Holding out the whole cluster (all NLI datasets) removes that leak.

??? question "Q4. In Self-Instruct, a new instruction has ROUGE-L 0.72 with one pool instruction and below 0.4 with all others. Is it kept? Why is the filter based on the maximum?"
    Rejected: the rule keeps an instruction only if its ROUGE-L with **every** pooled instruction is below 0.7. One near-duplicate is enough to add nothing new, so the filter uses the maximum similarity. The goal is **diversity**: without the filter the pool fills with paraphrases of the 175 seeds.

??? question "Q5. Why does Self-Instruct generate classification instances output-first? Give an example of the bias it avoids."
    Input-first, the model writes an input and then labels it, and LMs tend to write inputs of the most typical class: for "classify the sentiment of a review" it writes mostly positive reviews, so labels are skewed. Output-first, the label is chosen (e.g. "negative") and the model writes an input for it, so each class gets examples.

??? question "Q6. Compare Self-Instruct, Evol-Instruct and instruction back-translation: who writes the instruction, who writes the answer, and what is the main risk?"
    | Method | instruction written by | answer written by | main risk |
    |---|---|---|---|
    | Self-Instruct / Alpaca | LLM (from seed tasks) | LLM | simple, seed-like instructions; answers capped by the generator |
    | Evol-Instruct | LLM rewrites instructions to be harder/rarer | LLM | failed evolutions (filtered by the eliminator); still capped by the generator |
    | Back-translation (Humpback) | LLM (from the human text) | **human** (web text) | mismatched or low-quality pairs; needs the self-curation scoring step |

??? question "Q7. State the superficial alignment hypothesis. What evidence does LIMA give for it, and what is a limitation of that evidence?"
    Knowledge and capabilities come almost entirely from pre-training; alignment only teaches the **format** and style to use with users. Evidence: LLaMA-65B tuned on 1,000 curated examples was judged equal or better than Alpaca-65B (52k examples) in 74% of comparisons and than DaVinci003 in 65%. Limitations: a 65B base model (small bases benefit more from data), 300 test prompts judged on preference (helpfulness/style, not factuality or safety), and weaker robustness to adversarial prompts.

??? question "Q8. In our experiment the pre-trained and from-scratch models are compared on unseen phrasings. What result would support the claim that pre-training helps instruction following, and what would weaken it?"
    Support: at the same number of tuning examples, the pre-trained model scores clearly higher on the **unseen** phrasings (it maps a new wording like *"list these words from last to first"* to a known task using word meanings learned in pre-training), while both may be similar on the seen phrasings. Weaken: equal unseen accuracy, or a gap that vanishes once there is enough tuning data. Our measured numbers (§6): pre-training helped on the training phrasings (56.7% vs 18.0% with 6,000 examples) but neither model handled unseen phrasings (5.3% vs 3.7%).

??? question "Q9. Instruction tuning is called 'imitation'. Name two failures that follow from this, and what the next stage adds."
    (1) It copies the demonstrators' flaws and the teacher's confident errors (Gudibande et al.: style without capability). (2) It gets no signal about **which of two acceptable answers is better** or about what **not** to say: every demonstration is equally "correct". The next stage (RLHF / DPO) learns from **comparisons**: humans rank outputs, and the model is optimised towards preferred ones.

## Further learning

<a class="video-card" href="https://www.youtube.com/watch?v=-rBYX6PMXXQ">
  <img src="https://img.youtube.com/vi/-rBYX6PMXXQ/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LLMs | Instruction Tuning | Lec 12.2</span>
    <span class="video-card__meta">LCS2 IIT Delhi · YouTube</span>
    <span class="video-card__text">The lecture behind the slides: FLAN, Super-NaturalInstructions, Self-Instruct, Evol-Instruct, Orca, back-translation and LIMA. This post adds an instruction-tuning run on our small GPT.</span>
  </span>
</a>

## References

1. Course slides: *Large Language Models, Lecture 13: Pre-training of Causal LMs, In-context Learning & Instruction Tuning* (K. Ghosh), adapted from LCS2, IIT Delhi, ELL881/AIL821.
2. J. Wei et al. (2022). *Finetuned Language Models Are Zero-Shot Learners.* ICLR (FLAN).
3. V. Sanh et al. (2022). *Multitask Prompted Training Enables Zero-Shot Task Generalization.* ICLR (T0).
4. Y. Wang et al. (2022). *Super-NaturalInstructions: Generalization via Declarative Instructions on 1600+ NLP Tasks.* EMNLP.
5. H. W. Chung et al. (2022). *Scaling Instruction-Finetuned Language Models.* arXiv:2210.11416 (FLAN-T5, FLAN-PaLM).
6. Y. Wang et al. (2023). *Self-Instruct: Aligning Language Models with Self-Generated Instructions.* ACL.
7. R. Taori et al. (2023). *Stanford Alpaca: An Instruction-following LLaMA model.* GitHub.
8. C. Xu et al. (2024). *WizardLM: Empowering Large Language Models to Follow Complex Instructions.* ICLR (Evol-Instruct).
9. S. Mukherjee et al. (2023). *Orca: Progressive Learning from Complex Explanation Traces of GPT-4.* arXiv:2306.02707.
10. X. Li et al. (2024). *Self-Alignment with Instruction Backtranslation.* ICLR (Humpback).
11. C. Zhou et al. (2023). *LIMA: Less Is More for Alignment.* NeurIPS.
12. H. Gupta et al. (2023). *Instruction Tuned Models are Quick Learners.* arXiv:2306.05539.
13. A. Gudibande et al. (2023). *The False Promise of Imitating Proprietary LLMs.* arXiv:2305.15717.
14. L. Ouyang et al. (2022). *Training language models to follow instructions with human feedback.* NeurIPS (InstructGPT).
