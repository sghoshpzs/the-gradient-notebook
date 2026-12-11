---
title: "Few-shot, Chain-of-Thought, Self-Consistency, PAL & ReAct"
status: deep
---

One prompt, one answer works for easy tasks. Hard tasks (multi-step arithmetic, logic, questions that need facts the model does not have) need the model to **work in steps**, to **try several times**, to **hand off computation**, or to **use tools**. This post follows the advanced techniques of the course in the order they were invented, each with the paper's headline result and a small experiment that shows *why* it works:

- zero-shot and few-shot prompting, and where few-shot stops helping;
- **chain-of-thought** (few-shot and zero-shot), **prompt chaining** and **meta prompting**;
- **self-consistency**: sample several reasoning paths and vote, and when voting hurts;
- **knowledge-augmented** prompting: generated knowledge and retrieval;
- **program-aided language models (PAL)**, **ReAct**, **ART** and **Reflexion**: code, tools and feedback.

!!! abstract "Syllabus"
    **Prompt Engineering course, Module 4:** zero-shot and few-shot prompting; chain-of-thought and knowledge-augmented prompting; self-consistency, PAL and ReAct frameworks. **Generative AI Applications, Module 1:** zero-shot, few-shot, chain-of-thought, zero-shot CoT, prompt chaining, meta prompting, self-consistency, ART, Reflexion, RAG.

    **Prerequisites:** [Prompt Elements, Structure & Model Controls](prompt-basics.md), [Prompting for Tasks](prompting-for-tasks.md) (evaluation, settings per task), [GPT: Causal LM Pre-training](../../nlp/pretrained-lms/gpt.md) (in-context learning).

!!! info "The experiments on this page"
    No commercial LLM is reachable from this site's build sandbox, so model **prompts and answers are illustrative** (from the papers and slides, or written for this post) and labelled as such. Three things were run: a tiny Transformer trained to answer the slides' "odd numbers" question **directly** or **step by step** (why chain-of-thought helps); a simulation of **self-consistency** voting; and a **PAL** program and a **ReAct** loop whose tools really execute.

## Why do we need advanced prompting?

The *Generative AI Applications* slides show the limit of plain few-shot prompting with one task:

```text
The odd numbers in this group add up to an even number: 4, 8, 9, 15, 12, 2, 1.        A: False.
The odd numbers in this group add up to an even number: 17, 10, 19, 4, 8, 12, 24.     A: True.
The odd numbers in this group add up to an even number: 16, 11, 14, 4, 8, 13, 24.     A: True.
The odd numbers in this group add up to an even number: 15, 32, 5, 13, 82, 7, 1.      A:
```

The model answered *True*; the right answer is *False* (\(15 + 5 + 13 + 7 + 1 = 41\)). The examples show the **format** of the answer but not **how to get it**, and the model must do all the work inside the computation for a single token. Each technique below gives the model more room to work, or someone else (a program, a tool, a vote) to do part of the work.

## How the ideas evolved

```mermaid
flowchart TD
    Z["Zero-shot (instruction-tuned models)"] -- "custom tasks need examples" --> F["Few-shot / in-context learning (2020)"]
    F -- "multi-step problems: the answer<br/>in one token is too hard" --> C["Chain-of-thought (2022)<br/>show the steps; 'Let's think step by step'"]
    C -- "one sampled chain can go wrong" --> S["Self-consistency (2022)<br/>sample many chains, majority vote"]
    C -- "arithmetic slips inside the chain" --> P["PAL / Program-of-Thoughts (2022)<br/>write code, let Python compute"]
    C -- "facts missing or outdated;<br/>no way to act" --> R["ReAct (2022)<br/>interleave thoughts with tool calls"]
    R -- "hand-written demos per task;<br/>no learning from failure" --> A["ART (2023), Reflexion (2023)<br/>tool libraries, self-reflection memory"]
    style C fill:#3c5ac8
    C["<span style='color:#fff'>Chain-of-thought (2022)<br/>show the steps; 'Let's think step by step'</span>"]
```

## Part 1 — Learning from examples { .part }

### 1. Zero-shot and few-shot prompting

!!! question "Why needed?"
    To know when examples are worth their tokens, and what they actually teach.

**Zero-shot** prompting gives only the instruction:

```text
Classify the text into neutral, negative, or positive.
Text: I think the vacation is okay.
Sentiment:
```

Instruction-tuned models (with RLHF) answer this well (*Neutral*), because [instruction tuning](../../nlp/adapting-llms/instruction-tuning.md) trained them on thousands of tasks phrased as instructions. Pre-trained-only models often fail at it.

**Few-shot** prompting adds demonstrations (Brown et al., 2020). The slides' example teaches a made-up word's usage from **one** example:

```text
A "whatpu" is a small, furry animal native to Tanzania. An example of a sentence that
uses the word whatpu is: We saw very cute whatpus.
A "farduddle" means to jump up and down really fast. An example of a sentence that
uses the word farduddle is:
```

(Answer from the slides: *We all started to farduddle in celebration.*)

**What do the demonstrations teach?** Min et al. (2022) replaced the labels in few-shot classification demonstrations with **random** labels and found accuracy dropped only a little for many models and tasks. What mattered more was the **label space** (which answers are possible), the **distribution of the input text**, and the **format**. Demonstrations mostly tell the model *what kind of task this is and how to answer*, not new input–output facts.

| Use few-shot when… | Prefer zero-shot when… |
|---|---|
| labels or formats are your own (P1/P2/P3, a JSON schema) | the task and labels are common |
| borderline cases keep going wrong | prompts must be short or cheap |
| a style must be imitated | examples could bias the answer (majority or recent label) |

!!! failure "Drawback"
    Few-shot examples show **answers**, not **reasoning**. On multi-step problems (the odd-numbers task above, arithmetic word problems) adding more such examples helps little.

!!! success "What came next"
    Put the reasoning into the examples.

## Part 2 — Reasoning in steps { .part }

### 2. Chain-of-thought prompting

!!! question "Why needed?"
    A model produces one token per forward pass, with a fixed amount of computation per token. A problem that needs several dependent steps cannot be solved in one token, but it can be solved one step per token if the model is allowed to **write the steps**.

<span class="def">**Few-shot chain-of-thought** (Wei et al., 2022): the demonstrations include the reasoning, written in natural language, before the answer.</span> The slides' odd-numbers example becomes:

```text
The odd numbers in this group add up to an even number: 4, 8, 9, 15, 12, 2, 1.
A: Adding all the odd numbers (9, 15, 1) gives 25. The answer is False.
The odd numbers in this group add up to an even number: 17, 10, 19, 4, 8, 12, 24.
A: Adding all the odd numbers (17, 19) gives 36. The answer is True.
The odd numbers in this group add up to an even number: 15, 32, 5, 13, 82, 7, 1.
A:
```

Model answer from the slides: *Adding all the odd numbers (15, 5, 13, 7, 1) gives 41. The answer is False.* Correct.

| Model (Wei et al., 2022) | GSM8K maths word problems, standard prompting | with chain-of-thought |
|---|---|---|
| PaLM 540B | 17.9% | **56.9%** |

The gain appeared only in large models (around 100B parameters in the paper); small models wrote fluent but wrong chains, and CoT sometimes hurt them.

<span class="def">**Zero-shot chain-of-thought** (Kojima et al., 2022) needs no demonstrations at all</span>: append *"Let's think step by step."* and, in a second call, extract the answer (*"Therefore, the answer (arabic numerals) is"*). With text-davinci-002 it raised MultiArith accuracy from 17.7% to 78.7% and GSM8K from 10.4% to 40.7%.

!!! example "Why writing the steps helps: a tiny Transformer (run for this post)"
    We trained the same 2-layer Transformer (\(d = 128\), about 0.4M parameters) for 4,000 steps on random instances of the odd-numbers question (7 numbers from 1 to 99), in two ways:

    | Training target after the 7 numbers | held-out accuracy (2,000 new questions) |
    |---|---|
    | the answer directly (True / False) | **47.7–52.3%** for all 4,000 steps: chance |
    | 7 "running parity" tokens (even/odd after each number), then the answer | **99.95% after 500 steps, 100% from step 1,000** |

    The sum of the odd numbers is even exactly when an **even count** of the numbers is odd, so the direct answer is the parity of 7 bits: every number matters and no single position gives a hint, which a small Transformer cannot compute in one step. Written out, each step is trivial (update one bit), and the model learns it almost at once. Chain-of-thought gives the model **more computation**, one token at a time, and turns one hard step into several easy ones. (Large LLMs learn to write such steps from human-written explanations in their training data, which is why CoT works for them only once they are large enough to produce correct steps.)

<figure markdown="span">
  ![Left: accuracy of direct vs step-by-step training on the odd-numbers task. Right: majority-vote accuracy against number of samples](img/cot-selfconsistency.svg){ width="700" }
  <figcaption>(a) A tiny Transformer never learns to answer the odd-numbers question directly, but learns it at once when it writes the running parity first. (b) Self-consistency, simulated: when wrong answers scatter, voting over more samples raises accuracy even from 30% per sample; when most wrong answers are the same "trap", voting amplifies the trap.</figcaption>
</figure>

### 3. Prompt chaining and meta prompting

<span class="def">**Prompt chaining** splits a task into subtasks, each a separate prompt whose output becomes the next one's input.</span> For example, to answer a question about a long document: prompt 1 extracts the relevant quotes, prompt 2 answers using only those quotes. Compared with one big prompt, each step is simpler, intermediate outputs can be checked, logged and fixed, and the pipeline is easier to debug and control.

**Meta prompting** (the *GenAI Applications* slides) gives the model the **structure** of a solution instead of concrete examples: a template of steps, a required output syntax, categories to fill. It uses fewer tokens than few-shot, works zero-shot, and avoids biasing the model towards the content of particular examples.

!!! example "Meta prompt (illustrative, written for this post)"
    ```text
    Solve the problem using this structure:
    Problem type: <one of: rate, ratio, percentage, geometry, counting>
    Known quantities: <list with units>
    Unknown: <name and unit>
    Equations: <one per line>
    Solution: <step-by-step algebra>
    Answer: <number with unit>
    ```

!!! failure "Drawback"
    A single sampled chain can take a wrong turn early, and every later step builds on it. Greedy decoding gives the same wrong chain every time.

!!! success "What came next"
    Sample several chains and let them vote.

### 4. Self-consistency

!!! question "Why needed?"
    A hard problem can be solved by several different routes. Wrong routes tend to end at **different** wrong answers, while correct routes agree.

Self-consistency (Wang et al., 2023):

1. prompt with chain-of-thought;
2. sample \(N\) reasoning paths at moderate temperature (\(T \approx 0.5\)–0.8);
3. extract each path's final answer and take the **most frequent** one:

\[
\hat a = \arg\max_{a} \sum_{i=1}^{N} \mathbb{1}[a_i = a],
\]

where \(a_i\) is the final answer of path \(i\). It marginalises over reasoning paths: the answer with the most probability mass across paths wins.

!!! example "The slides' example"
    *A student buys 3 notebooks at ₹40 and 2 pens at ₹15 and pays ₹200. What is the change?* Five sampled paths answer ₹50, ₹50, ₹65, ₹50, ₹40. Majority: **₹50** (3 of 5), which is correct: \(200 - (3 \times 40 + 2 \times 15) = 200 - 150 = 50\).

| Model (Wang et al., 2023), GSM8K | chain-of-thought, greedy | self-consistency (40 paths) |
|---|---|---|
| PaLM 540B | 56.5% | **74.4%** |
| GPT-3 code-davinci-002 | 60.1% | **78.0%** |

!!! example "When does voting help? (simulated, 20,000 problems per point)"
    Each sample is correct with probability \(p\). We compare two kinds of mistakes: **scattered** (wrong answers spread evenly over 8 values) and a **common trap** (80% of wrong answers are the same value).

    | per-sample accuracy \(p\) | wrong answers | \(N = 1\) | \(N = 5\) | \(N = 21\) | \(N = 41\) |
    |---|---|---|---|---|---|
    | 0.3 | scattered | 29% | 45% | 80% | 95% |
    | 0.3 | common trap | 30% | 25% | 9% | **3%** |
    | 0.5 | scattered | 50% | 77% | 99% | 100% |
    | 0.5 | common trap | 51% | 59% | 69% | 75% |
    | 0.7 | common trap | 70% | 88% | 99% | 100% |

    Voting works when the correct answer is the **most likely single answer**, even at 30% per sample. With a trap, the trap answer has probability \(0.7 \times 0.8 = 0.56 > 0.3\), and more votes make the wrong answer win more surely. This is the slides' warning: "majority agreement does not guarantee correctness", and why recent studies find self-consistency can hurt on hard questions for small models.

**Cost and limits.** \(N\) paths cost \(N\) times the tokens. Answers must be comparable (a fixed "Answer: <number>" line); open-ended outputs need other aggregations (e.g. asking a model to pick the most consistent response). Newer **reasoning models** already explore several lines of thought internally and often fix their temperature, so voting gives less extra gain for its cost; test it on your own problems.

### 5. Knowledge-augmented prompting

!!! question "Why needed?"
    Reasoning cannot fix missing facts. A model may know the facts but not bring them to mind, or not know them at all.

| Approach | How | Fixes |
|---|---|---|
| **generated knowledge prompting** (Liu et al., 2022) | first prompt the model to write relevant facts ("Generate some knowledge about the input"), then answer with those facts in the prompt | knowledge the model has but does not use |
| **retrieval-augmented generation (RAG)** | retrieve passages from documents or the web and put them in the prompt (open-book QA, see [Prompting for Tasks](prompting-for-tasks.md)) | knowledge the model does not have, or that has changed |

!!! example "Generated knowledge (the style of Liu et al., 2022; illustrative)"
    *Input:* "Part of golf is trying to get a higher point total than others. Yes or no?"<br/>
    *Knowledge prompt output:* "The objective of golf is to play a set of holes in the least number of strokes."<br/>
    *Answer with that knowledge:* "No. In golf the lowest score wins."

RAG's limits (from the slides): wrong or irrelevant retrieved text leads to wrong answers, retrieval adds latency, a retrieved chunk can be out of context, and hallucination and bias still exist.

!!! failure "Drawback"
    Even with the right facts, language models make arithmetic and symbolic slips inside a chain (a correct plan with \(3 \times 4{,}617{,}293\) computed wrong), and they cannot look things up or act on their own.

!!! success "What came next"
    Let the model write **code** for the computation, or call **tools**.

## Part 3 — Programs and tools { .part }

### 6. PAL: program-aided language models

!!! question "Why needed?"
    LLMs are good at turning a word problem into steps, and bad at exact arithmetic. A Python interpreter is the opposite.

PAL (Gao et al., 2023): the few-shot demonstrations show problems solved as **Python programs**, with comments carrying the reasoning; the model writes a program for the new problem, and the program is **executed** to get the answer.

!!! example "PAL on the slides' problem (program illustrative, execution real)"
    ```python
    notebooks = 3 * 40          # 3 notebooks at Rs 40
    pens = 2 * 15               # 2 pens at Rs 15
    paid = 200
    answer = paid - (notebooks + pens)
    ```
    Executed: `50`. With big numbers (3 notebooks at ₹4,617,293, 2 pens at ₹98,765, paid ₹20,000,000) the same program gives `5950591` exactly; a chain-of-thought must multiply 7-digit numbers token by token.

| Codex (Gao et al., 2023) | chain-of-thought | PAL |
|---|---|---|
| GSM8K | 65.6% | **72.0%** |
| GSM-HARD (GSM8K with large numbers) | 23.1% | **61.2%** |

The model only has to get the **logic** right. Caution: executing model-written code needs a **sandbox** (no file system, network or arbitrary imports).

### 7. ReAct: reasoning and acting

!!! question "Why needed?"
    Chain-of-thought reasons only over what the model already knows, so it can invent facts; an agent that only acts (searches, clicks) without reasoning loses track of its plan. ReAct (Yao et al., 2023) interleaves the two.

The prompt shows a few trajectories in the format **Thought → Action → Observation**, repeated until **Answer**. The application parses each action, runs the tool, appends its output as the observation, and calls the model again.

```mermaid
flowchart TD
    Q["Question"] --> T["Thought<br/>(model: what do I need next?)"]
    T --> A["Action<br/>(model: search[...], calculate[...])"]
    A --> O["Observation<br/>(the tool's real output)"]
    O --> T
    T --> F["Answer"]
```

!!! example "A ReAct trace (thoughts illustrative; the search and calculator tools really ran)"
    ```text
    Question: How many years after the Taj Mahal was completed was the Eiffel Tower completed?
    Thought: I need the completion years of both buildings.
    Action: search[Taj Mahal]
    Observation: The Taj Mahal is a mausoleum in Agra, India. Construction of the complex was completed in 1653.
    Thought: The Taj Mahal was completed in 1653. Now the Eiffel Tower.
    Action: search[Eiffel Tower]
    Observation: The Eiffel Tower is a wrought-iron tower in Paris, completed in 1889 for the World's Fair.
    Thought: The Eiffel Tower was completed in 1889. Subtract.
    Action: calculate[1889 - 1653]
    Observation: 236
    Answer: 236 years
    ```

| Task (Yao et al., 2023; PaLM 540B) | Act only | ReAct |
|---|---|---|
| ALFWorld (text household tasks), success | 45% | **71%** |
| WebShop (online shopping), success | 30.1% | **40.0%** |

On HotpotQA (multi-hop questions) ReAct alone (27.4% exact match) was slightly below CoT (29.4%), but **combining** them, falling back from one to the other, gave the best results (35.1%): CoT reasons fluently but hallucinates facts, ReAct is grounded but can get stuck in search loops.

### 8. ART and Reflexion

**ART, Automatic Reasoning and Tool-use** (Paranjape et al., 2023) removes the need to hand-write ReAct-style demonstrations for every task:

1. **select** demonstrations of multi-step reasoning and tool use for related tasks from a **task library**;
2. a frozen LLM **generates** a program of reasoning steps and tool calls for the new task;
3. generation **pauses** at each tool call, the tool runs, its output is inserted, and generation resumes.

Humans can improve it by fixing examples or adding tools to the libraries, without any training.

**Reflexion** (Shinn et al., 2023) lets an agent learn from failure **without updating weights**:

| Component | Role |
|---|---|
| actor (LLM) | attempts the task, producing a trajectory |
| evaluator | checks the outcome (unit tests, environment reward, a judge) |
| self-reflection (LLM) | explains in words what went wrong |
| experience memory | stores that lesson in the prompt for the next attempt |

The loop is attempt → evaluate → reflect → retry. With unit tests as the evaluator, Reflexion reached 91% pass@1 on HumanEval, against 80% for GPT-4 alone at the time.

!!! failure "Drawback"
    Every technique here feeds text into the model's context: demonstrations, retrieved documents, tool outputs, web pages. The model cannot reliably tell **instructions** from **data**, so text hidden in a retrieved page or a tool result can redirect it.

!!! success "What came next"
    [Prompt Injection, Leaking & Jailbreaking](prompt-security.md): the attacks that exploit this, and how to reduce the risk.

## Code

=== "From scratch"

    ```python
    import numpy as np
    rng = np.random.default_rng(0)

    def self_consistency(sample_answer, N):
        """Sample N reasoning paths, keep each final answer, return the most frequent one."""
        answers = [sample_answer() for _ in range(N)]
        values, counts = np.unique(answers, return_counts=True)
        return values[rng.choice(np.flatnonzero(counts == counts.max()))]   # random tie-break

    # The slides' five paths
    paths = iter([50, 50, 65, 50, 40]); print(self_consistency(lambda: next(paths), 5))   # 50

    # A "model" that is right 30% of the time; compare scattered mistakes with one common trap
    def model(p=0.3, trap=False):
        def sample():
            if rng.random() < p: return 50                                   # the correct answer
            if trap and rng.random() < 0.8: return 65                       # the same wrong answer
            return int(rng.integers(1, 9)) * 100                             # other wrong answers
        return sample
    for trap in (False, True):
        acc = [np.mean([self_consistency(model(trap=trap), N) == 50 for _ in range(2000)]) for N in (1, 5, 21)]
        print("trap" if trap else "scattered", np.round(acc, 2))
    # scattered [0.29 0.43 0.8 ]
    # trap [0.3  0.26 0.08]

    # PAL: the model writes the program, Python computes (program illustrative, execution real)
    program = """
    notebooks = 3 * 40
    pens = 2 * 15
    answer = 200 - (notebooks + pens)
    """
    env = {}; exec(program, {"__builtins__": {}}, env); print(env["answer"])   # 50
    ```

=== "ReAct loop (Python)"

    ```python
    # A ReAct loop: the model alternates Thought -> Action -> Observation until it can Answer.
    # Tools are real Python functions. The "model" here is a scripted stand-in (its thoughts are ILLUSTRATIVE);
    # with a real LLM, each step would be the model's next completion of the growing transcript.
    import re
    WIKI = {"taj mahal": "The Taj Mahal is a mausoleum in Agra, India. Construction of the complex was completed in 1653.",
            "eiffel tower": "The Eiffel Tower is a wrought-iron tower in Paris, completed in 1889 for the World's Fair."}
    def search(q): return WIKI.get(q.lower().strip(), "No page found.")
    def calculate(expr):
        if not re.fullmatch(r"[0-9+\-*/(). ]+", expr): return "error: only arithmetic allowed"
        return str(eval(expr))
    TOOLS = {"search": search, "calculate": calculate}

    scripted_model = iter([
        "Thought: I need the completion years of both buildings.\nAction: search[Taj Mahal]",
        "Thought: The Taj Mahal was completed in 1653. Now the Eiffel Tower.\nAction: search[Eiffel Tower]",
        "Thought: The Eiffel Tower was completed in 1889. Subtract.\nAction: calculate[1889 - 1653]",
        "Thought: The difference is 236 years.\nAnswer: 236 years",
    ])
    transcript = "Question: How many years after the Taj Mahal was completed was the Eiffel Tower completed?\n"
    for step in range(8):
        out = next(scripted_model); transcript += out + "\n"           # with an LLM: out = llm(prompt + transcript, stop=["Observation:"])
        if out.splitlines()[-1].startswith("Answer:"): break
        tool, arg = re.search(r"Action: (\w+)\[(.*)\]", out).groups()
        transcript += f"Observation: {TOOLS[tool](arg)}\n"              # the tool really runs
    print(transcript)
    # Question: How many years after the Taj Mahal was completed was the Eiffel Tower completed?
    # Thought: I need the completion years of both buildings.
    # Action: search[Taj Mahal]
    # Observation: The Taj Mahal is a mausoleum in Agra, India. Construction of the complex was completed in 1653.
    # ...
    # Action: calculate[1889 - 1653]
    # Observation: 236
    # Thought: The difference is 236 years.
    # Answer: 236 years
    ```

=== "PyTorch"

    ```python
    # Why step-by-step helps: a tiny Transformer learns "do the odd numbers add up to an even number?"
    # answering directly vs writing the running parity first (a chain of thought / scratchpad).
    import time, random, torch, torch.nn as nn, torch.nn.functional as F
    torch.set_num_threads(1); NUMS=7
    V=100+5; SEP,T_,F_,E_,O_=100,101,102,103,104           # tokens: numbers 0-99, SEP, True, False, Even, Odd
    def example(r, cot):
        xs=[r.randrange(1,100) for _ in range(NUMS)]; s=0; steps=[]
        for x in xs:
            if x%2: s+=x
            steps.append(E_ if s%2==0 else O_)              # running parity of the sum of odd numbers so far
        ans=T_ if s%2==0 else F_
        out=(steps if cot else [])+[ans]
        return xs+[SEP], out
    class TF(nn.Module):
        def __init__(s,d=128,L=2,h=4,T=32):
            super().__init__(); s.tok=nn.Embedding(V,d); s.pos=nn.Embedding(T,d)
            s.blocks=nn.ModuleList([nn.TransformerEncoderLayer(d,h,4*d,0.0,batch_first=True,norm_first=True) for _ in range(L)])
            s.ln=nn.LayerNorm(d); s.head=nn.Linear(d,V)
        def forward(s,x):
            T=x.shape[1]; h=s.tok(x)+s.pos(torch.arange(T)); mask=nn.Transformer.generate_square_subsequent_mask(T)
            for b in s.blocks: h=b(h,src_mask=mask,is_causal=True)
            return s.head(s.ln(h))
    def batch(r,n,cot):
        ex=[example(r,cot) for _ in range(n)]; L=len(ex[0][0])+len(ex[0][1])
        X=torch.tensor([p+o for p,o in ex]); Y=torch.full_like(X,-100)
        for i,(p,o) in enumerate(ex): Y[i,len(p)-1:L-1]=torch.tensor(o)
        return X,Y
    @torch.no_grad()
    def accuracy(m,cot,n=2000):
        r=random.Random(12345); ex=[example(r,cot) for _ in range(n)]; P=torch.tensor([p for p,_ in ex])
        for _ in range(len(ex[0][1])): P=torch.cat([P,m(P)[:,-1].argmax(-1,keepdim=True)],1)
        return float((P[:,-1]==torch.tensor([o[-1] for _,o in ex])).float().mean())
    res={}
    for cot in [False,True]:
        torch.manual_seed(0); r=random.Random(0); m=TF(); opt=torch.optim.AdamW(m.parameters(),3e-4); log=[]; t0=time.time()
        for step in range(1,4001):
            X,Y=batch(r,64,cot); loss=F.cross_entropy(m(X).flatten(0,1),Y.flatten(),ignore_index=-100)
            opt.zero_grad(); loss.backward(); opt.step()
            if step%500==0: a=accuracy(m,cot); log.append((step,round(loss.item(),4),a)); print('cot' if cot else 'direct',step,round(loss.item(),4),a,round(time.time()-t0),flush=True)
        res['cot' if cot else 'direct']=log
    # direct 500 0.6932 0.508      ...  direct 4000 0.6831 0.523   (chance, for all 4,000 steps)
    # cot    500 0.0035 0.9995     ...  cot    4000 0.0001 1.0     (solved almost at once)
    ```

=== "TensorFlow"

    ```python
    # Exact majority-vote accuracy when every wrong sample gives the SAME wrong answer (two answers only):
    # P(more than half of N samples are correct) = sum over k > N/2 of Binomial(N, p) probabilities.
    import tensorflow as tf

    def vote_accuracy(p, N):                                     # N odd, so there are no ties
        k = tf.range(N + 1, dtype=tf.float64); p = tf.constant(p, tf.float64); n = tf.constant(float(N), tf.float64)
        log_binom = tf.math.lgamma(n + 1) - tf.math.lgamma(k + 1) - tf.math.lgamma(n - k + 1)
        probs = tf.exp(log_binom + k * tf.math.log(p) + (n - k) * tf.math.log(1 - p))
        return float(tf.reduce_sum(tf.where(k > n / 2, probs, tf.zeros_like(probs))))

    for p in (0.4, 0.5, 0.6, 0.8):
        print(f"p = {p}:", [round(vote_accuracy(p, N), 3) for N in (1, 5, 21, 41)])
    # p = 0.4: [0.4, 0.317, 0.174, 0.097]
    # p = 0.5: [0.5, 0.5, 0.5, 0.5]
    # p = 0.6: [0.6, 0.683, 0.826, 0.903]
    # p = 0.8: [0.8, 0.942, 0.999, 1.0]
    # With one competing answer, voting is the Condorcet jury theorem: it helps only if p > 0.5.
    ```

All four tabs were run on CPU. The PyTorch tab is the script behind the chain-of-thought experiment in §2 (about 3 minutes per run on one core). The ReAct tab uses a scripted stand-in for the model, so its thoughts are illustrative; the tools and the loop are real, and the comment shows where an LLM call goes.

## Exam-style questions

??? question "Q1. What do few-shot demonstrations actually teach a model, according to Min et al. (2022)? How should that change how you choose them?"
    Replacing demonstration labels with random labels hurt accuracy only a little; what mattered was the **label space**, the **distribution of inputs** and the **format**. So choose demonstrations that cover all labels and the real input style, in the exact output format, balanced and in mixed order. Spending effort on "perfect" labels matters less than showing the right kind of inputs and answers (for reasoning tasks, though, the demonstrated **steps** must be correct).

??? question "Q2. Explain why chain-of-thought helps, using the computation-per-token argument and our odd-numbers experiment."
    A Transformer does a fixed amount of computation per generated token (one forward pass through \(L\) layers). The odd-numbers answer is the parity of 7 bits, which our 2-layer model could not compute in one pass (chance accuracy for all 4,000 steps). Writing the running parity gives one easy update per token; the model learned it in 500 steps (99.95%). CoT lets the model spend more forward passes on a problem and makes each intermediate result available to later steps as input.

??? question "Q3. Write a zero-shot CoT prompt pipeline for 'A shop sells pens at ₹12 each and offers 1 free pen for every 5 bought. How much do 18 pens cost?' and solve it."
    Call 1: "Q: … A: Let's think step by step." Call 2: the question, the reasoning from call 1, then "Therefore, the answer (in rupees) is". Solution: in each group of 6 pens, 5 are paid; 18 pens = 3 groups, so 15 paid pens: \(15 \times 12 = 180\): ₹180.

??? question "Q4. Five sampled paths give 12, 15, 12, 18, 15. What does self-consistency return? What would you change?"
    12 and 15 tie with 2 votes each: there is no majority, so the result is a random tie-break, and the agreement (2 of 5) is too weak to trust. Sample more paths (e.g. 15), check that the answers are extracted in one format, and report the vote share as a confidence; if no answer gets a clear majority, flag the item for review.

??? question "Q5. Each sample is correct with probability 0.4, and every wrong sample gives the same wrong answer. What is the majority-vote accuracy with N = 3 and N = 5? Interpret."
    \(N = 3\): \(P(\ge 2 \text{ correct}) = 3(0.4^2)(0.6) + 0.4^3 = 0.288 + 0.064 = 0.352\). \(N = 5\): \(P(\ge 3) = 10(0.4^3)(0.6^2) + 5(0.4^4)(0.6) + 0.4^5 = 0.2304 + 0.0768 + 0.01024 = 0.317\). Both are below 0.4: with one competing answer, voting amplifies whichever answer is more likely per sample (Condorcet's jury theorem), so it **hurts** when \(p < 0.5\). Self-consistency needs the correct answer to be the most likely single answer.

??? question "Q6. Why does PAL beat chain-of-thought most on GSM-HARD? What new risk does it introduce?"
    GSM-HARD replaces numbers with large ones. The reasoning (which operations) is the same, but CoT must do multi-digit arithmetic token by token, where LLMs slip (Codex: 23.1% with CoT). PAL writes `3 * 4617293` and Python computes it exactly (61.2%). The risk is **executing model-written code**: it must run in a sandbox with no file, network or system access, a time limit, and a restricted set of imports.

??? question "Q7. Describe the ReAct loop and explain why ReAct and CoT were best combined on HotpotQA."
    The prompt shows trajectories of Thought → Action → Observation; the system parses each action, runs the tool (search, lookup, calculator), appends the real output as the observation, and calls the model again until it writes an answer. CoT reasons fluently but can hallucinate facts; ReAct is grounded in retrieved text but can loop on unhelpful searches and reason less flexibly. Falling back from one to the other (ReAct → CoT-SC when ReAct fails to answer, or the reverse when CoT-SC has low agreement) used each one's strength: 35.1% EM vs 27.4% (ReAct) and 29.4% (CoT).

??? question "Q8. How does Reflexion improve an agent without changing its weights? Give the role of each component for a coding task."
    The **actor** LLM writes code; the **evaluator** runs unit tests and reports which fail; the **self-reflection** LLM writes a short diagnosis ("the function fails on empty input because it indexes `xs[0]`"); the **memory** stores that reflection and adds it to the next attempt's prompt. Learning happens in the context, as verbal feedback, not in the parameters. Reported: 91% pass@1 on HumanEval vs 80% for GPT-4 alone.

??? question "Q9. Match each failure to a technique: (a) arithmetic slips in long calculations, (b) a correct method sometimes takes a wrong turn, (c) the question needs today's exchange rate, (d) the model ignores facts it knows."
    (a) PAL (let Python compute). (b) Self-consistency (sample several chains and vote; helps if the right answer is the most common). (c) ReAct or RAG (a tool call or retrieval for current data). (d) Generated knowledge prompting (ask it to write the relevant facts first), or chain-of-thought.

## Further learning

- Prompt Engineering Guide (DAIR.AI), <https://www.promptingguide.ai/techniques>: pages on few-shot, CoT, self-consistency, generated knowledge, prompt chaining, meta prompting, ART, PAL, ReAct and Reflexion, with the prompts used in the papers.
- J. Wei's and S. Yao's original papers (references 3 and 8) include their full prompts in the appendices; reading one is the fastest way to see how much detail a working few-shot prompt has.
- [GPT: Causal LM Pre-training](../../nlp/pretrained-lms/gpt.md) on this site: in-context learning measured on a small model.

## References

1. Course slides: *Prompt Engineering, Course Introduction* (Module 4, Advanced Prompting Techniques).
2. Course slides: *Generative AI Applications, Module 1* (zero-shot, few-shot, CoT, zero-shot CoT, prompt chaining, meta prompting, self-consistency, ART, Reflexion, RAG).
3. J. Wei et al. (2022). *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models.* NeurIPS.
4. T. Kojima, S. S. Gu, M. Reid, Y. Matsuo, Y. Iwasawa (2022). *Large Language Models are Zero-Shot Reasoners.* NeurIPS.
5. X. Wang et al. (2023). *Self-Consistency Improves Chain of Thought Reasoning in Language Models.* ICLR.
6. J. Liu et al. (2022). *Generated Knowledge Prompting for Commonsense Reasoning.* ACL.
7. L. Gao et al. (2023). *PAL: Program-aided Language Models.* ICML.
8. S. Yao et al. (2023). *ReAct: Synergizing Reasoning and Acting in Language Models.* ICLR.
9. B. Paranjape et al. (2023). *ART: Automatic multi-step reasoning and tool-use for large language models.* arXiv:2303.09014.
10. N. Shinn et al. (2023). *Reflexion: Language Agents with Verbal Reinforcement Learning.* NeurIPS.
11. S. Min et al. (2022). *Rethinking the Role of Demonstrations: What Makes In-Context Learning Work?* EMNLP.
12. T. Brown et al. (2020). *Language Models are Few-Shot Learners.* NeurIPS.
13. M. Nye et al. (2021). *Show Your Work: Scratchpads for Intermediate Computation with Language Models.* arXiv:2112.00114.
14. Y. Zhang, Y. Yuan, A. C.-C. Yao (2023). *Meta Prompting for AI Systems.* arXiv:2311.11482.
