---
title: "Prompting for Tasks: Summarization, QA, Classification, Code & Role-play"
status: deep
description: "Prompt patterns for summarization, question answering, classification, code and role-play, with settings, common failures and ways to evaluate the output."
---

[Prompt Basics](prompt-basics.md) gave the general recipe: building blocks, roles and model controls. Real applications need a specific task done well and a way to **prove** it was done well. This post goes task by task, giving the prompt pattern, the settings and the failure to watch for, and then shows how to evaluate the outputs with numbers:

- prompt formulation: zero-, one- and few-shot, and examples chosen to teach edge cases;
- **summarisation**, **question answering**, **classification**, **code generation**, **reasoning** and **role-play**;
- **evaluation**: accuracy, precision, recall and F1, exact match, ROUGE (and why it misses wrong facts), pass@k, LLM-as-a-judge and inter-rater agreement;
- an experiment: can a small model classify sentiment from a prompt alone?

!!! abstract "Syllabus"
    **Prompt Engineering course, Module 3:** summarisation and question answering, classification, reasoning and code generation, role-play and scenarios; settings per task; evaluating outputs. **Generative AI Applications, Module 1:** zero-shot and few-shot prompting.

    **Prerequisites:** [Prompt Elements, Structure & Model Controls](prompt-basics.md), [GPT: Causal LM Pre-training](../../nlp/pretrained-lms/gpt.md) (in-context learning), [Decoding Strategies](../../nlp/pretrained-lms/decoding-strategies.md).

!!! info "The experiments on this page"
    As in Prompt Basics, no commercial LLM can be called from this site's build sandbox, so example **model answers are illustrative** (written for this post and labelled). The numbers come from code that was run: every metric on its worked example, the pass@k estimator checked by simulation, and **prompted sentiment classification** with our text8 GPT (5.3M parameters) on the 1,821 SST-2 test sentences, with four templates, zero-shot, few-shot and calibrated.

## Why does each task need its own prompt?

One general prompt fails on specific tasks because tasks differ in what a good answer is:

| Task | A good answer is… | Typical failure |
|---|---|---|
| summarisation | short, faithful to the source, keeps key numbers | invented or altered facts, dropped numbers, length ignored |
| question answering | correct, and grounded when a text is supplied | confident wrong answer; answering from memory instead of the text |
| classification | exactly one label from a fixed set | a label outside the set, chatty output, inconsistent boundary |
| code generation | a program that runs **and** is correct | made-up functions, outdated syntax, code that runs but is wrong |
| reasoning | the right final answer | one arithmetic slip ruins it |
| role-play | consistent persona, useful practice | drifting out of character; persona overrides facts or safety |

A single question decides the settings for each: **how many different answers would I accept?** (the cheat sheet is in §7).

## How the ideas evolved

```mermaid
flowchart TD
    A["Zero-shot instruction<br/>'Summarize this'"] -- "model guesses format,<br/>labels, length" --> B["Specific prompts<br/>format, grounding, an exit"]
    B -- "custom labels and formats<br/>are hard to describe" --> C["Few-shot examples<br/>show edge cases once"]
    C -- "each task fails differently" --> D["Task patterns<br/>summarise, QA, classify, code, reason, role-play"]
    D -- "one good-looking answer<br/>proves nothing" --> E["Evaluation<br/>F1, exact match, pass@k, rubrics, judges"]
    style D fill:#3c5ac8
    D["<span style='color:#fff'>Task patterns<br/>summarise, QA, classify, code, reason, role-play</span>"]
```

## Part 1 — Prompt formulation { .part }

### 1. Zero-shot, one-shot and few-shot

!!! question "Why needed?"
    Describing a label set or an output format in words is hard; showing it is easy. <span class="def">A **shot** is a worked example placed inside the prompt (the idea behind [in-context learning](../../nlp/pretrained-lms/gpt.md)).</span>

| | Prompt contains | Best for |
|---|---|---|
| **zero-shot** | the instruction only | common tasks with well-known labels (spam, sentiment) |
| **one-shot** | instruction + 1 example | showing an exact output format |
| **few-shot** | instruction + 2–5 examples, including tricky ones | your own labels, formats and tone; borderline cases |

Examples must be **correct and balanced**: four "Positive" out of five pushes the model to answer Positive (majority-label bias, Zhao et al. 2021), and the last example has extra pull (recency bias).

!!! example "Few-shot that teaches edge cases (a sentiment prompt)"
    ```text
    Classify each review as Positive, Negative or Mixed. Return only the label.
    Review: "Battery lasts two days, love it!" → Positive
    Review: "Stopped working after a week." → Negative
    Review: "Great screen, but the battery is awful." → Mixed
    Review: "Oh great, another update that breaks my phone." → Negative
    Review: "Not bad at all." → Positive
    Review: "Works fine, but I expected better for the price." →
    ```

    | Example | Why it is there |
    |---|---|
    | 1–2 | the easy cases, one per main label |
    | 3 | good **and** bad in one review: defines *Mixed* |
    | 4 | sarcasm: positive words, negative meaning |
    | 5 | negation: "not bad" is good |

    Pick examples from your own past mistakes: a tricky example is one where the model would otherwise guess wrong.

!!! example "Few-shot that teaches a format (JSON extraction)"
    ```text
    Extract the person and amount. Return JSON only.
    Text: "Ravi paid 1,200 rupees for the course."   → {"person": "Ravi", "amount": 1200}
    Text: "Meera got a refund of ₹450."             → {"person": "Meera", "amount": 450}
    Text: "The fee was waived for Arjun."           → {"person": "Arjun", "amount": 0}
    Text: "Sana and Dev split the 900 bill."        → {"person": "Sana, Dev", "amount": 900}
    Text: "Kiran bought a pen for 20 rupees."       →
    ```

    Examples 1–2 fix the keys and the number style (no commas, no currency); 3 says what to do when no amount is given (0, not a guess); 4 says how to write two people. Each edge case is decided once and reused on every call.

!!! failure "Drawback"
    Examples cost tokens on every call, and the right prompt pattern differs by task: a summary needs grounding and length control, QA needs an exit, a classifier a closed label set.

!!! success "What came next"
    Task-specific patterns, below. Few-shot, chain-of-thought and their extensions are developed further in [Advanced Prompting](advanced-prompting.md).

## Part 2 — Prompting for each task { .part }

### 2. Summarisation

!!! question "Why needed?"
    Summaries are read instead of the source, so a summary that changes a number or drops a negation does real damage, and the reader will not notice.

| Prompt element | Example |
|---|---|
| audience and purpose | "You write briefings for executives." |
| length and format | "4 bullets, each under 20 words." |
| what to keep | "Include decisions made, owners, key numbers and risks." |
| grounding | "Use only the transcript." |
| data in delimiters | `<transcript> … </transcript>` |

**Long documents** that exceed the context window are summarised in pieces, then the pieces' summaries are summarised (**map-reduce**); a refinement variant carries a running summary forward chunk by chunk.

**Settings.** Temperature 0–0.3 (near 0 for legal, medical and financial text; up to about 0.5 for a friendly newsletter), top-p left at 0.9–1.0. The source already contains the facts; the model's job is to select and compress, not to invent, so variety in wording adds nothing and a variation is more likely to be a mistake than an improvement.

!!! example "The risky words (a contract example)"
    Source: *"Either party may terminate this agreement with 30 days' written notice. Late payments incur 1.5% monthly interest."*

    | Summary | Problem |
    |---|---|
    | Either party can terminate with 30 days' written notice; late payments carry 1.5% monthly interest. | faithful |
    | Either party can terminate with 60 days' written notice; late payments carry 2% monthly interest. | two wrong numbers |
    | Neither party can terminate with 30 days' notice; late payments carry 1.5% monthly interest. | meaning reversed, "written" dropped |

    Numbers, negations and pairs like *may/must*, *increase/decrease* look alike to the model, so a random slip is easy, and the summary still reads smoothly. §8 shows that the standard overlap metric barely notices these errors.

### 3. Question answering

!!! question "Why needed?"
    A question can be answered from a supplied text (**open-book**) or from the model's own memory (**closed-book**). They fail differently and need different prompts.

| | Open-book | Closed-book |
|---|---|---|
| prompt | "Answer using only the context below. If the answer is not there, reply exactly: *Not found in context.* Give one sentence, then quote the supporting line." | "Answer from your own knowledge in one sentence. If you are not sure, say *I am not sure* instead of guessing." |
| strength | facts come from your text; the quote can be checked | no text needed |
| risk | answering from memory when the text says something else | wrong or outdated facts |

Open-book QA is the core of **retrieval-augmented generation**: retrieve relevant passages, then prompt open-book.

**By question type.** The subject does not decide the prompt; the number of acceptable answers does.

| Question type | Prompt pattern | Temperature |
|---|---|---|
| MCQ, one correct | list options A–D; "Reply with one letter." | 0 |
| MCQ, several correct | "Mark each option True/False, then list all correct letters." | 0 |
| maths (one attempt) | "Solve step by step. End with: *Answer: <number>*." | 0–0.3 |
| maths (hard, majority vote of 5) | same, sampled 5 times | 0.5–0.8 |
| grammar / vocabulary | "Return only the corrected sentence." | 0–0.2 |
| explain / write | set length, level and tone | 0.4–0.8 |
| facts (science, history) | "One line; say if unsure." | 0–0.2 |

### 4. Classification

!!! question "Why needed?"
    Software downstream needs **exactly one** label from a fixed set, in a fixed form, every time.

```text
Classify the message into exactly one of: Billing, Technical Issue, Cancellation, Other.
Billing = money, charges, invoices. Technical Issue = the app or website is not working;
a bug on the payment page is a Technical Issue. Return only the label.

"I was charged twice." → Billing
"The app crashes on upload." → Technical Issue
"Please stop my subscription." →
```

| Rule | Why |
|---|---|
| list the allowed labels and **define overlapping ones** | "I can't pay, the payment page shows an error" fits both Billing and Technical Issue until a boundary rule decides |
| include **Other** | otherwise every message is forced into some wrong label |
| force a tiny output: "Return only the label", a small max-tokens, or JSON like `{"label": "Billing"}` | "Sure! I think this is about billing because…" cannot be parsed |
| start zero-shot; add examples only where it makes mistakes | each example costs tokens on every call |
| temperature 0 (top-k = 1) | the same input must always get the same label |

For a confidence score, sample 5 times at \(T \approx 0.7\) and report how often the labels agree.

**When are examples needed?** For common labels (spam, positive/negative) zero-shot is often enough. Your **own** labels (P1/P2/P3, Sev-1/2/3, Gold/Silver client, Workload/Management/Pay/Culture) need examples, because the model cannot know where your boundaries are.

#### Can a small model classify from a prompt alone?

!!! question "Why do this?"
    Few-shot prompting looks free: no training, just text. We test it on a model small enough to run here, to see what prompting needs from the model.

**Setup.** Our text8 GPT (5.3M parameters, pre-trained on Wikipedia text only, never instruction-tuned) reads a template with the review inserted and we compare the probability of two **label words** as the next token; the more likely word is the prediction. Four templates, each tried zero-shot, with **contextual calibration** (Zhao et al., 2021: subtract the label-word scores the template gives a content-free input, which removes the template's built-in preference), and few-shot with 4 balanced demonstrations (3 random draws). Test: the 1,821 SST-2 test sentences, of which 50.1% are positive.

| Template (review = `{x}`) | label words | zero-shot | % predicted positive | calibrated | 4-shot (3 draws) |
|---|---|---|---|---|---|
| `{x} it was ___` | good / bad | 50.1% | 99.3% | 50.7% | 52.9, 50.6, 52.8 |
| `{x} overall the film was ___` | great / terrible | **53.5%** | 77.3% | 53.5% | 49.8, 49.8, 49.5 |
| `review {x} sentiment ___` | positive / negative | 49.9% | 100% | 49.0% | 49.9, 49.9, 49.9 |
| `{x} in short the movie is ___` | excellent / awful | 51.3% | 12.2% | 52.9% | **54.9**, 55.0, 53.4 |

Every setting is within 5 points of always guessing the majority class (50.1%). The second column explains why: the prediction is driven by the **template and the label words**, not the review (*good* beats *bad* after "it was" for 99.3% of reviews; *awful* beats *excellent* for 88%). Calibration removes some of that bias but finds no signal underneath, and demonstrations do not help a model that never learned in-context learning at this scale.

Compare: the same kind of small model **fine-tuned** on the labelled data reaches 78.8% ([BERT](../../nlp/pretrained-lms/bert.md)'s MiniBERT), and GPT-3 needed tens of billions of parameters before few-shot prompting became competitive (Brown et al., 2020). **Prompting is a capability of large, instruction-tuned models**; with a small model, train it.

### 5. Code generation

!!! question "Why needed?"
    "One wrong word can break a program." Code is the task where the output can be **checked automatically**, which changes how we prompt and sample.

```text
Write a Python 3.11 function dedupe(records) that removes duplicate dictionaries
from a list, keeps the first occurrence and preserves order. Standard library only.
Add 3 pytest tests, including an empty list. Return only code.
```

| Prompt element | Example |
|---|---|
| language, version, libraries | "Python 3.11, standard library only" |
| inputs, outputs, edge cases | "keeps the first occurrence, preserves order, empty list" |
| tests | "Add 3 pytest tests" |
| debugging | paste the code, the **full error message** and the expected behaviour |
| big tasks | ask for a plan or function signatures first, then each function |

Watch for made-up library functions, outdated syntax, and code that runs but is wrong. Always run it.

**Two sampling modes.** For one best answer: \(T = 0\)–0.2. For **many candidates + tests**: \(T = 0.6\)–0.8, generate \(k\) programs and keep any that passes the tests. The second mode is measured by **pass@k** (§8): how likely at least one of \(k\) samples passes.

### 6. Reasoning

!!! question "Why needed?"
    Multi-step problems (word problems, logic, planning) fail when the model jumps straight to an answer.

| Technique | Prompt |
|---|---|
| chain-of-thought | "Think step by step, then give the final answer as: *Answer: <number>*." |
| few-shot chain-of-thought | solved examples **with the working shown**, so the model copies the style of reasoning |
| break it down | split into small questions, solve one at a time |
| self-check | "Check your answer and fix any mistake." |
| self-consistency | sample several chains at \(T \approx 0.7\) and take the majority answer (5 samples giving 42, 42, 38, 42, 40 → 42) |

At \(T = 0\) all sampled chains are identical, so voting gives nothing: self-consistency needs randomness. Newer **reasoning models** already think at length before answering and often fix their sampling settings, so "think step by step" adds little there; test both on your own questions. Chain-of-thought, self-consistency, PAL and ReAct are developed with numbers in [Advanced Prompting](advanced-prompting.md).

### 7. Role-play and scenarios

!!! question "Why needed?"
    Many applications need the model to **act** as someone: a patient for a medical student, an interviewer, a difficult customer for support training, a Socratic tutor that asks rather than tells.

A role-play prompt has four parts:

| Part | Example: interview practice |
|---|---|
| persona | "You are a senior data-science interviewer at a product company." |
| scenario and goal | "Interview me for a junior ML engineer role. Ask one question at a time and wait for my answer." |
| rules of play | "Stay in character. Ask a follow-up when my answer is vague. Do not give the answer." |
| exit and debrief | "When I type END, step out of the role and give 3 strengths and 3 improvements, quoting my answers." |

!!! example "Illustrative exchange (written for this post, not a real model output)"
    **Model:** Let's start. You trained a churn model with 95% accuracy. Your manager is not impressed. Why might that be?<br/>
    **User:** Maybe the data is imbalanced?<br/>
    **Model:** Good instinct. Suppose 5% of customers churn. What would a model that predicts "no churn" for everyone score, and which metric would you report instead?

Role prompts also set the viewpoint and vocabulary of ordinary answers ("You are a senior financial analyst"). Two cautions: a persona does not add knowledge (a model told it is a doctor is not more accurate), and role-play is a common **jailbreak** route ("pretend you are an AI without rules"), so the system prompt's rules must still hold in character.

### Settings cheat sheet

Starting points to tune on your own data:

| Task | Temperature | Top-p | Top-k |
|---|---|---|---|
| classification, extraction / JSON | 0 | n/a | 1 |
| QA from a given text | 0–0.2 | 0.5–0.9 | 10–40 |
| summarisation | 0–0.3 | 0.9–1.0 | 20–40 |
| code, one answer | 0–0.2 | 0.9–0.95 | optional |
| code, many tries + tests | 0.6–0.8 | 0.95 | 40 |
| reasoning, one chain | 0–0.3 | 0.9 | optional |
| reasoning, vote over N chains | 0.5–0.8 | 0.9–0.95 | 40 |
| brainstorming, stories | 0.8–1.2 | 0.95 | 50+ |

Change one setting at a time (start with temperature). At \(T = 0\) top-p and top-k do nothing. Some hosted models ignore or fix these settings: then control the output through the prompt (format, examples, short answers). **Prompt first; settings are fine-tuning, not a fix for a vague prompt.**

!!! failure "Drawback"
    Two prompts, or two models, give two answers. Without measurement we pick the one that **reads** best, which is not the same as the one that is right.

!!! success "What came next"
    Evaluation with a fixed test set and a metric matched to the task.

## Part 3 — Evaluating the outputs { .part }

### 8. Matching the metric to the task

!!! question "Why needed?"
    "Do not pick the answer that reads best: test it." A comparison needs known answers, identical prompts and settings, repeated runs, and a score.

| Task | Method | Measures | Watch out |
|---|---|---|---|
| classification / extraction | accuracy; precision, recall, F1 | match with the gold label | a 95% "Other" class makes accuracy meaningless |
| QA / maths | exact match of the final answer | equals the key | normalise "42" vs "42.0" vs "Answer: 42" |
| code | unit tests; pass@k | passes the tests (one of \(k\) tries) | tests must cover edge cases |
| summarisation | faithfulness check; rubric; ROUGE | claims supported by the source | ROUGE is word overlap, not truth |
| open-ended writing | rubric; pairwise preference | quality against criteria | subjective: several raters |

The workflow: build a test set of 20–50 real examples checked by a person; give every model the identical prompt and input; run each 3–5 times; look at the disagreements; and count cost, speed and privacy as well as accuracy. Agreement between two models is not proof: both can be wrong.

#### Precision, recall and F1

\[
P = \frac{TP}{TP + FP}, \qquad R = \frac{TP}{TP + FN}, \qquad F_1 = \frac{2PR}{P + R},
\]

where \(TP\) = true positives (spam flagged as spam), \(FP\) = false positives (normal mail flagged), \(FN\) = false negatives (spam missed).

!!! example "A spam example (checked with scikit-learn)"
    100 emails, 10 really spam. Model A flags 8 emails, 6 of them spam. Model B says "not spam" for everything.

    | | TP | FP | FN | TN | accuracy | precision | recall | F1 |
    |---|---|---|---|---|---|---|---|---|
    | A | 6 | 2 | 4 | 88 | (6 + 88)/100 = **94%** | 6/8 = 75% | 6/10 = 60% | 2(0.75)(0.6)/1.35 = **0.667** |
    | B | 0 | 0 | 10 | 90 | 90/100 = **90%** | undefined (0) | 0/10 = 0% | **0** |

    B has 90% accuracy and catches no spam. F1 exposes it.

#### Exact match needs normalisation

!!! example "Six model answers against the key (run in the code below)"
    | model answer | key | raw string match | after normalising |
    |---|---|---|---|
    | 42 | 42 | ✓ | ✓ |
    | Answer: 42 | 42 | ✗ | ✓ |
    | 42.0 | 42 | ✗ | ✓ |
    | 42. | 42 | ✗ | ✓ |
    | forty-two | 42 | ✗ | ✗ |
    | 1,200 | 1200 | ✗ | ✓ |

    Normalising (lower-case, strip an "Answer:" prefix and a final full stop, parse numbers) turns 1/6 into 5/6. Asking for a fixed format such as `Answer: <number>` in the prompt avoids the last case.

#### ROUGE: overlap, not truth

**ROUGE-N** (Lin, 2004) counts overlapping n-grams between a candidate summary \(c\) and a reference \(r\):

\[
P_N = \frac{\sum_{g \in \text{n-grams}(c)} \min\big(\#_c(g), \#_r(g)\big)}{|\text{n-grams}(c)|}, \qquad
R_N = \frac{\sum_{g} \min\big(\#_c(g), \#_r(g)\big)}{|\text{n-grams}(r)|}, \qquad
F_N = \frac{2 P_N R_N}{P_N + R_N},
\]

where \(\#_c(g)\) is how often n-gram \(g\) occurs in \(c\). **ROUGE-L** uses the longest common subsequence instead of n-grams.

!!! example "ROUGE on the contract summaries (reference = the source sentence; `rouge-score` with stemming)"
    | Summary | ROUGE-1 | ROUGE-2 | ROUGE-L |
    |---|---|---|---|
    | faithful | 0.824 | 0.625 | 0.824 |
    | wrong numbers (60 days, 2%) | 0.667 | 0.387 | 0.667 |
    | reversed meaning ("Neither party can"), "written" dropped | **0.727** | 0.452 | 0.727 |

    ROUGE-1 by hand for the faithful summary: the source has 18 tokens, the summary 16, and 14 unigrams overlap: \(P = 14/16\), \(R = 14/18\), \(F = 2 \cdot 14/(16 + 18) = 0.824\). The summary that **reverses** the contract's meaning scores 0.727, closer to the faithful one than the one with wrong numbers. ROUGE rewards shared words; it cannot see that one word flips the meaning. Use it to compare systems on many summaries, never as a check of a single summary's correctness.

A **faithfulness check** splits a summary into single claims and checks each against the source: 9 of 10 claims supported = 90% faithful. It can be done by people or by a judge model with the source in its prompt.

#### pass@k for code

Generate \(n \ge k\) samples per problem, count the \(c\) that pass the tests, and estimate the probability that **at least one of \(k\)** random samples passes (Chen et al., 2021):

\[
\text{pass@}k = \mathbb{E}_{\text{problems}}\left[1 - \frac{\binom{n - c}{k}}{\binom{n}{k}}\right],
\]

where \(\binom{n-c}{k}/\binom{n}{k}\) is the probability that \(k\) samples drawn without replacement are all failures.

!!! example "pass@k from n = 10 samples"
    | passing samples \(c\) | pass@1 | pass@3 | pass@5 |
    |---|---|---|---|
    | 1 | 0.100 | 0.300 | 0.500 |
    | 3 | 0.300 | 0.708 | 0.917 |
    | 5 | 0.500 | 0.917 | 0.996 |

    Worked: \(c = 3\), \(k = 3\): \(1 - \binom{7}{3}/\binom{10}{3} = 1 - 35/120 = 0.708\).

    **Why not just take the first \(k\) samples?** We simulated a problem whose samples pass with probability 0.3 (true pass@5 \(= 1 - 0.7^5 = 0.832\)), 20,000 times with \(n = 10\). Both the estimator and "did any of the first 5 pass?" average 0.832, but the estimator's standard deviation is **0.21** against **0.37**: it uses all 10 samples, so the same compute gives a much less noisy score.

#### Judges and agreement

| Method | How | Watch out |
|---|---|---|
| **LLM-as-a-judge** | a strong model scores answers against your rubric ("Score 1–5: are all facts from the source? Explain.") | check against human scores on a sample first |
| **pairwise comparison** | show A and B: which is better? Then swap to B and A | judges favour the first position and the longer answer; count wins over both orders |
| **human review** | 2+ reviewers, same rubric | measure agreement with Cohen's kappa; low agreement = unclear rubric |

**Cohen's kappa** corrects raw agreement for agreement by chance:

\[
\kappa = \frac{p_o - p_e}{1 - p_e},
\]

where \(p_o\) is the observed share of items on which the two raters agree and \(p_e\) the agreement expected if each rated at random with their own pass rate.

!!! example "Two reviewers mark 20 answers pass/fail"
    Reviewer 1 passes 16 of 20, reviewer 2 passes 15; they agree on 17 items: \(p_o = 0.85\). By chance: \(p_e = 0.80 \times 0.75 + 0.20 \times 0.25 = 0.65\). \(\kappa = (0.85 - 0.65)/(1 - 0.65) = 0.571\): only "moderate" agreement, although 85% sounds high, because both reviewers pass most answers anyway.

**Report the spread.** If prompt A scores 17, 18, 16 correct out of 20 over three runs and prompt B 18, 15, 17, there is no clear winner. Keep a **held-out** set you never tune on, or you overfit the prompt to the test; and remember that public benchmarks may have leaked into the model's training data (contamination). Fix the metric and rubric **before** looking at outputs.

!!! failure "Drawback"
    With good prompts and honest evaluation, one-shot prompting still fails on hard multi-step reasoning, and the model cannot look things up or calculate reliably.

!!! success "What came next"
    [Advanced Prompting](advanced-prompting.md): few-shot design, chain-of-thought, self-consistency, program-aided language models (PAL) and ReAct, which let the model reason in steps, vote, run code and use tools.

## Code

=== "From scratch"

    ```python
    import re
    from collections import Counter
    from math import comb

    def prf(gold, pred, positive=1):
        tp = sum(g == positive and p == positive for g, p in zip(gold, pred))
        fp = sum(g != positive and p == positive for g, p in zip(gold, pred))
        fn = sum(g == positive and p != positive for g, p in zip(gold, pred))
        P = tp / (tp + fp) if tp + fp else 0.0; R = tp / (tp + fn) if tp + fn else 0.0
        return P, R, (2 * P * R / (P + R) if P + R else 0.0)

    gold = [1] * 10 + [0] * 90
    model_a = [1] * 6 + [0] * 4 + [1] * 2 + [0] * 88            # 6 caught, 4 missed, 2 false alarms
    print("A: P=%.2f R=%.2f F1=%.3f" % prf(gold, model_a))        # A: P=0.75 R=0.60 F1=0.667
    print("B: P=%.2f R=%.2f F1=%.3f" % prf(gold, [0] * 100))      # B: P=0.00 R=0.00 F1=0.000

    def normalise(ans):                                           # for exact match on short answers
        a = re.sub(r"^answer:\s*", "", ans.lower().strip()).rstrip(".").strip()
        try: return str(float(a.replace(",", "")))
        except ValueError: return a
    print([normalise(a) == normalise("42") for a in ["42", "Answer: 42", "42.0", "forty-two"]])
    # [True, True, True, False]

    def rouge_n(cand, ref, n=1):
        toks = lambda s: re.findall(r"[a-z0-9]+", s.lower())
        grams = lambda t: Counter(zip(*[t[i:] for i in range(n)]))
        c, r = grams(toks(cand)), grams(toks(ref)); overlap = sum((c & r).values())
        P, R = overlap / max(sum(c.values()), 1), overlap / max(sum(r.values()), 1)
        return 2 * P * R / (P + R) if P + R else 0.0
    src = "Either party may terminate this agreement with 30 days' written notice. Late payments incur 1.5% monthly interest."
    for s in ["Either party can terminate with 30 days' written notice; late payments carry 1.5% monthly interest.",
              "Neither party can terminate with 30 days' notice; late payments carry 1.5% monthly interest."]:
        print("ROUGE-1 %.3f  ROUGE-2 %.3f" % (rouge_n(s, src, 1), rouge_n(s, src, 2)))
    # ROUGE-1 0.824  ROUGE-2 0.625   (faithful)
    # ROUGE-1 0.727  ROUGE-2 0.452   (meaning reversed: still scores well)

    def pass_at_k(n, c, k):                                       # Chen et al. (2021), unbiased
        return 1.0 if n - c < k else 1 - comb(n - c, k) / comb(n, k)
    print([round(pass_at_k(10, 3, k), 3) for k in (1, 3, 5)])     # [0.3, 0.708, 0.917]

    def cohen_kappa(a, b):
        po = sum(x == y for x, y in zip(a, b)) / len(a)
        pa, pb = sum(a) / len(a), sum(b) / len(b); pe = pa * pb + (1 - pa) * (1 - pb)
        return (po - pe) / (1 - pe)
    r1 = [1,1,1,0,1,1,0,1,1,1,0,1,1,1,1,0,1,1,1,1]; r2 = [1,1,0,0,1,1,1,1,1,1,0,1,1,0,1,0,1,1,1,1]
    print("kappa = %.3f" % cohen_kappa(r1, r2))                   # kappa = 0.571
    ```

=== "scikit-learn + rouge-score"

    ```python
    # The same metrics with libraries: scikit-learn and Google's rouge-score (pip install rouge-score)
    from sklearn.metrics import classification_report, cohen_kappa_score
    from rouge_score import rouge_scorer

    gold = [1] * 10 + [0] * 90
    pred = [1] * 6 + [0] * 4 + [1] * 2 + [0] * 88
    print(classification_report(gold, pred, target_names=["not spam", "spam"], digits=3))
    #               precision    recall  f1-score   support
    #     not spam      0.957     0.978     0.967        90
    #         spam      0.750     0.600     0.667        10
    #     accuracy                          0.940       100

    src = "Either party may terminate this agreement with 30 days' written notice. Late payments incur 1.5% monthly interest."
    summaries = {"faithful": "Either party can terminate with 30 days' written notice; late payments carry 1.5% monthly interest.",
                 "wrong numbers": "Either party can terminate with 60 days' written notice; late payments carry 2% monthly interest.",
                 "reversed": "Neither party can terminate with 30 days' notice; late payments carry 1.5% monthly interest."}
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    for name, s in summaries.items():
        print(f"{name:14s}", {k: round(v.fmeasure, 3) for k, v in scorer.score(src, s).items()})
    # faithful       {'rouge1': 0.824, 'rouge2': 0.625, 'rougeL': 0.824}
    # wrong numbers  {'rouge1': 0.667, 'rouge2': 0.387, 'rougeL': 0.667}
    # reversed       {'rouge1': 0.727, 'rouge2': 0.452, 'rougeL': 0.727}

    r1 = [1,1,1,0,1,1,0,1,1,1,0,1,1,1,1,0,1,1,1,1]; r2 = [1,1,0,0,1,1,1,1,1,1,0,1,1,0,1,0,1,1,1,1]
    print("Cohen's kappa:", round(cohen_kappa_score(r1, r2), 3))  # Cohen's kappa: 0.571
    ```

=== "PyTorch"

    ```python
    # Prompted classification with a causal LM: compare the label words' probabilities after a template
    import torch, torch.nn.functional as F

    @torch.no_grad()
    def label_scores(model, encode, prompts, label_words, pad_id=2):
        """log p(label word | prompt) for each prompt; uses each word's first token."""
        word_ids = [encode(w)[0] for w in label_words]
        enc = [encode(p)[-127:] for p in prompts]
        L = max(map(len, enc)); X = torch.full((len(enc), L), pad_id)
        for i, e in enumerate(enc): X[i, :len(e)] = torch.tensor(e)
        last = torch.tensor([len(e) - 1 for e in enc])
        logp = F.log_softmax(model(X), -1)[torch.arange(len(enc)), last]
        return logp[:, word_ids]                                   # (n_texts, n_labels)

    def classify(model, encode, texts, template, label_words, calibrate=False, demos=""):
        s = label_scores(model, encode, [demos + template.format(x=t) for t in texts], label_words)
        if calibrate:                                              # contextual calibration (Zhao et al. 2021)
            s = s - label_scores(model, encode, [template.format(x=c) for c in ["n a", "", " "]], label_words).mean(0)
        return s.argmax(-1)                                        # index into label_words

    # With our text8 GPT on SST-2 (as run for this post; "it was" template, label words good / bad):
    # pred = classify(gpt, sp.encode, test_texts, "{x} it was", ["good", "bad"])
    # accuracy 50.1% (good predicted for 99.3% of reviews); calibrated 50.7%; 4-shot 50.6–52.9%
    ```

=== "TensorFlow"

    ```python
    # Keras metrics for the spam example, and pass@k checked by simulation in TensorFlow
    import numpy as np, tensorflow as tf
    gold = np.array([1] * 10 + [0] * 90); pred = np.array([1] * 6 + [0] * 4 + [1] * 2 + [0] * 88)
    P = tf.keras.metrics.Precision(); R = tf.keras.metrics.Recall(); A = tf.keras.metrics.BinaryAccuracy()
    for m in (P, R, A): m.update_state(gold, pred)
    p, r = float(P.result()), float(R.result())
    print("precision %.3f recall %.3f F1 %.3f accuracy %.3f" % (p, r, 2 * p * r / (p + r), float(A.result())))
    # precision 0.750 recall 0.600 F1 0.667 accuracy 0.940

    # pass@5 for a problem whose samples pass with probability 0.3; estimate from n = 10 samples, 20,000 times
    n, k, p_true, trials = 10, 5, 0.3, 20_000
    passed = tf.cast(tf.random.stateless_uniform((trials, n), seed=[0, 0]) < p_true, tf.float32)
    c = tf.reduce_sum(passed, 1)
    lgamma = tf.math.lgamma
    log_comb = lambda a, b: lgamma(a + 1) - lgamma(b + 1) - lgamma(a - b + 1)
    est = tf.where(n - c < k, 1.0, 1 - tf.exp(log_comb(n - c, float(k)) - log_comb(float(n), float(k))))
    naive = tf.reduce_max(passed[:, :k], 1)                    # "did any of the first k pass?"
    print("true %.3f | estimator mean %.3f sd %.3f | first-k mean %.3f sd %.3f" % (
          1 - (1 - p_true) ** k, tf.reduce_mean(est), tf.math.reduce_std(est), tf.reduce_mean(naive), tf.math.reduce_std(naive)))
    # true 0.832 | estimator mean 0.832 sd 0.209 | first-k mean 0.834 sd 0.372
    # Same average, but the estimator uses all n samples, so it is far less noisy.
    ```

The from-scratch, library and TensorFlow tabs were run. The PyTorch tab is a tidied version of the scoring functions behind §4 (few-shot demonstrations are passed as `demos`, a string of filled-in templates with their label words); the original script ran as reported there, this tidied tab was only syntax-checked.

## Exam-style questions

??? question "Q1. Write a few-shot prompt to classify support tickets into P1/P2/P3 priority. Which examples would you include and why?"
    State the labels with definitions (P1 = service down or data loss for many users; P2 = a feature broken for some users with a workaround; P3 = questions, cosmetic issues), "Return only the label", then 3–6 examples: one clear case per label, plus the borderline cases the model gets wrong (e.g. "one VIP customer cannot log in": P2 by the rule, though it feels urgent). Keep the labels balanced and the order mixed, so neither the majority label nor the last example biases the answer. Temperature 0.

??? question "Q2. A classifier labels 1,000 messages; 50 are really 'Cancellation'. It predicts Cancellation for 40 messages, 30 correctly. Compute precision, recall, F1 for that class, and say why accuracy would mislead."
    \(TP = 30\), \(FP = 10\), \(FN = 20\). \(P = 30/40 = 0.75\), \(R = 30/50 = 0.60\), \(F_1 = 2(0.75)(0.6)/1.35 = 0.667\). A model that never predicts Cancellation is right on 950 of 1,000 messages for this class (95% "accuracy") while finding none of them; F1 for the class is 0.

??? question "Q3. Why is ROUGE a weak check of a single summary's correctness? Use the contract example."
    ROUGE counts overlapping words and n-grams with a reference. Changing "Either" to "Neither" reverses the contract but changes one token, so the reversed summary scored ROUGE-1 0.727, higher than a summary with two wrong numbers (0.667) and not far from the faithful one (0.824). ROUGE is useful for averaging over many summaries when comparing systems; correctness needs a claim-by-claim faithfulness check against the source.

??? question "Q4. n = 20 samples of a program are generated and c = 4 pass the tests. Compute pass@1 and pass@5."
    pass@1 \(= 1 - \binom{16}{1}/\binom{20}{1} = 1 - 16/20 = 0.20\). pass@5 \(= 1 - \binom{16}{5}/\binom{20}{5} = 1 - 4{,}368/15{,}504 = 1 - 0.2817 = 0.718\).

??? question "Q5. Open-book vs closed-book QA: write one prompt for each, and say which failure each prompt guards against."
    Open-book: "Answer using only the context below. If the answer is not in the context, reply exactly: Not found in context. Then quote the sentence that supports your answer. Context: <ctx>…</ctx> Question: …" It guards against answering from memory and lets a reader verify the quote. Closed-book: "Answer in one sentence from your own knowledge. If you are not sure, say 'I am not sure'." It guards against confident guessing; important facts still need checking in a trusted source.

??? question "Q6. For each task choose temperature and justify: invoice field extraction, a 200-word legal summary, 20 candidate programs filtered by tests, a short story."
    Extraction: 0 (one correct value; same output every run). Legal summary: 0–0.1 (faithfulness first; numbers and negations must not drift). 20 candidates + tests: 0.6–0.8 (diversity is the point; tests pick the winner, measured by pass@k). Story: 0.8–1.0 with top-p 0.95 (many good answers; variety is wanted).

??? question "Q7. Two reviewers grade 50 summaries as faithful/unfaithful. They agree on 40. Reviewer A says faithful for 35, reviewer B for 30. Compute Cohen's kappa and interpret it."
    \(p_o = 40/50 = 0.80\). \(p_e = 0.70 \times 0.60 + 0.30 \times 0.40 = 0.42 + 0.12 = 0.54\). \(\kappa = (0.80 - 0.54)/(1 - 0.54) = 0.26/0.46 = 0.565\): moderate agreement. The rubric is probably unclear on some cases; examine the 10 disagreements and sharpen it before using these labels to compare prompts.

??? question "Q8. An LLM judge prefers answer A in the order (A, B) and answer B in the order (B, A). What does this show, and how should pairwise judging be done?"
    **Position bias**: the judge prefers whichever answer comes first, so this pair is effectively a tie. Run both orders for every pair, count a win only if it holds in both (or score 0.5 each when they disagree), keep answer lengths comparable or tell the judge to ignore length, and validate the judge against human labels on a sample.

??? question "Q9. Why did our 5.3M-parameter text8 GPT fail at prompted sentiment classification (at most 55%, majority class 50.1%) while our small fine-tuned MiniBERT reached 78.8%? What does it suggest about prompting?"
    Prompted classification relies on abilities that come from scale and from the right training data: the model must have learned, from pre-training alone, that review text predicts words like "good" or "bad" after a cue. Our model saw only Wikipedia text and has 5.3M parameters, so its label-word scores mostly reflect word frequency, not the review. Fine-tuning ([BERT](../../nlp/pretrained-lms/bert.md); [parameter-efficient fine-tuning](../../nlp/adapting-llms/peft.md)) instead trains a classifier directly on labelled examples. Prompting is powerful only with large instruction-tuned models; with small models, fine-tune.

## Further learning

- Prompt Engineering Guide (DAIR.AI), <https://www.promptingguide.ai/>: *Examples of Prompts* (summarisation, extraction, QA, classification, conversation, code, reasoning).
- Hugging Face *Evaluate* documentation, metric cards for ROUGE, exact match and F1.
- C.-Y. Lin's ROUGE paper (reference 3) and the HumanEval paper (reference 4) for the original definitions.

## References

1. Course slides: *Prompting for Tasks* (Prompt Engineering course).
2. Course slides: *Generative AI Applications, Module 1* (zero-shot and few-shot prompting).
3. C.-Y. Lin (2004). *ROUGE: A Package for Automatic Evaluation of Summaries.* ACL Workshop on Text Summarization Branches Out.
4. M. Chen et al. (2021). *Evaluating Large Language Models Trained on Code.* arXiv:2107.03374 (HumanEval, pass@k).
5. T. Brown et al. (2020). *Language Models are Few-Shot Learners.* NeurIPS.
6. Z. Zhao, E. Wallace, S. Feng, D. Klein, S. Singh (2021). *Calibrate Before Use: Improving Few-Shot Performance of Language Models.* ICML.
7. S. Min et al. (2022). *Rethinking the Role of Demonstrations: What Makes In-Context Learning Work?* EMNLP.
8. L. Zheng et al. (2023). *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* NeurIPS (position and verbosity bias).
9. J. Cohen (1960). *A Coefficient of Agreement for Nominal Scales.* Educational and Psychological Measurement 20(1).
10. W. Kryściński, B. McCann, C. Xiong, R. Socher (2020). *Evaluating the Factual Consistency of Abstractive Text Summarization.* EMNLP.
11. J. Wei et al. (2022). *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models.* NeurIPS.
12. X. Wang et al. (2023). *Self-Consistency Improves Chain of Thought Reasoning in Language Models.* ICLR.
