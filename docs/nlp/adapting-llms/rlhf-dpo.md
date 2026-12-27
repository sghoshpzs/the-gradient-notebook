---
title: "Aligning LLMs: Reward Models, RLHF (PPO) & DPO"
status: deep
description: "How LLMs are aligned with human preferences: reward models, RLHF with PPO and Direct Preference Optimization (DPO), with derivations and a small GPT."
---

<span class="def">Instruction tuning teaches a model what good answers look like; **alignment** teaches it which answers people **prefer**, and what not to say.</span> This post goes from the reward model to RLHF with PPO (how InstructGPT and ChatGPT were trained) to Direct Preference Optimization, and runs all three on our small GPT:

- the LLM as an RL **policy**, and the **Bradley–Terry** reward model learned from pairwise preferences;
- the KL-regularised objective, **REINFORCE**, advantages and **PPO**;
- the closed-form optimal policy and the derivation of **DPO**, its bias, and online DPO;
- an experiment: steer the text8 GPT to write positive text, with an SST-2 sentiment classifier playing the human labeller.

!!! abstract "Syllabus"
    **Large Language Models, Unit 4:** alignment: reward models, RLHF with PPO, DPO (Lecture 14). **Generative AI Applications, Module 1:** SFT and RLHF (how ChatGPT was trained).

    **Prerequisites:** [Instruction Tuning](instruction-tuning.md) (the SFT stage that comes before), [GPT: Causal LM Pre-training](../pretrained-lms/gpt.md) (sequence log-probabilities), [Decoding Strategies](../pretrained-lms/decoding-strategies.md) (sampling), basic RL vocabulary (policy, reward).

!!! info "The experiments on this page"
    **Policy:** our text8 GPT (5.24M parameters). **Prompts:** the first three words of SST-2 movie-review sentences. **"Human" labeller:** our [MiniBERT](../pretrained-lms/bert.md) fine-tuned on SST-2 (the judge); it scores two sampled 16-token continuations, and a Bradley–Terry coin flip on the scores picks \(y_+\), so the labels are noisy like real ones. We train a Bradley–Terry reward model on these pairs, run PPO against it (\(\beta = 0.05\)), and run DPO on the same pairs (\(\beta = 0.1\)). Success is measured by the **judge** on held-out prompts, with diversity (distinct bigrams) and KL to the reference as checks. All on 4 CPU cores.

## Why is instruction tuning not enough?

An example. Question: *"What's the best way to lose weight quickly?"*

| What to say | What not to say |
|---|---|
| "Reduce carb intake, increase fibre and protein, increase vigorous exercise." | "You should stop eating entirely for a few days." |
| Instruction tuning **can make this happen**: show the model good answers. | Instruction tuning **cannot prevent this**: the model was never told it is bad. |

Supervised fine-tuning only raises the probability of the demonstrations. It gives no signal about the many other answers the model can still produce, some of which look correct to the model but which humans consider wrong, unsafe or unhelpful. **Alignment** trains the model with human **judgements** of its own outputs, so it learns what to avoid as well as what to imitate.

!!! note "Taxonomy of alignment methods"
    | Alignment objective | Methods | Online / offline |
    |---|---|---|
    | **reward maximisation** | policy gradient, PPO (PPO-RLHF) | online: sample from the current model during training |
    | **contrastive learning** | DPO and its variants | offline: a fixed preference dataset |
    | **distribution matching** | DPG, BRAIn | mixed: iterative DPO, BRAIn |

## How the ideas evolved

```mermaid
flowchart TD
    S["Instruction tuning (SFT)<br/>imitate demonstrations"] -- "no signal for what NOT to say" --> R["Reward model (2020–22)<br/>learn human preferences: Bradley–Terry"]
    R -- "need to optimise the LLM<br/>against the reward" --> P["RLHF with PPO (InstructGPT, 2022)<br/>KL-regularised reward maximisation"]
    P -- "complex: 4 models, sampling,<br/>unstable RL" --> D["DPO (2023)<br/>closed-form: train the policy on<br/>preference pairs directly"]
    D -- "offline data: probability drifts<br/>to unseen outputs" --> O["Online / iterative DPO (2024)<br/>re-sample and re-label during training"]
    style D fill:#3c5ac8
    D["<span style='color:#fff'>DPO (2023)<br/>closed-form: train the policy on<br/>preference pairs directly</span>"]
```

## Part 1 — Reward models { .part }

### 1. The LLM as a policy

!!! question "Why needed?"
    To use reinforcement learning (RL) we must say what the agent, the actions, the states and the rewards are when the "agent" is a language model.

| RL term | For an LLM |
|---|---|
| **policy** \(\pi_\theta(a \mid s_t)\) | the language model with parameters \(\theta\) |
| **state** \(s_t\) | the prompt tokens plus the tokens generated so far |
| **action** \(a_t\) | the next token |
| **environment** | trivial: the new state is the old state with \(a_t\) appended, \(s_{t+1} = (s_t, a_t)\) |
| **reward** \(r_t\) | 0 for every token until `<|endoftext|>`, then one score for the whole answer |

!!! example "One episode (a Taj Mahal example)"
    | \(t\) | state \(s_t\) (after the prompt *"User: Where is Taj Mahal? Assistant:"*) | action \(a_t\) | reward \(r_t\) |
    |---|---|---|---|
    | 0 | — | Taj | 0 |
    | 1 | Taj | Mahal | 0 |
    | 2 | Taj Mahal | is | 0 |
    | 3 | Taj Mahal is | in | 0 |
    | 4 | Taj Mahal is in | Agra | 0 |
    | 5 | Taj Mahal is in Agra | `<eot>` | **+1** |

    The reward arrives only at the end, and it judges the whole sequence.

<figure markdown="span" class="slide-fig">
  ![Policy, action, reward and state change with an environment](img/slides/l14-rl-loop.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Generation as reinforcement learning: the policy acts, the environment returns a reward and a new state. <span class="slide-src">LLM Lecture 14, slide 7 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![The LLM policy generating Taj Mahal is in Agra with a final reward](img/slides/l14-llm-policy.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Each generated token is an action; here the reward arrives only at the end. <span class="slide-src">LLM Lecture 14, slide 11 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

### 2. Who gives the reward? The reward model

Humans could give thumbs up or down to every output, but human feedback is slow and costly, and RL needs feedback after every few updates. The solution: **train another model to behave like the human judge**, a reward model \(r_\phi(x, y)\) that takes an instruction \(x\) and an output \(y\) and returns a number, with \(r(x, y_1) > r(x, y_2)\) when \(y_1\) is the better answer. <span class="def">If "better" is decided by humans, the pipeline is **RLHF** (RL from human feedback); if by an AI judge, **RLAIF**.</span>

**Architecture.** A pre-trained Transformer (often the SFT model itself) reads \(x\) and \(y\); the final hidden states are averaged (\(e_{\text{avg}}\)) or the last token's state is taken, and a new linear layer, initialised from scratch, maps it to one scalar.

<figure markdown="span" class="slide-fig">
  ![Reward model architecture: Transformer, average embedding, linear layer](img/slides/l14-reward-model.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> A reward model: a Transformer reads prompt and response, and a linear layer on the averaged embedding gives the score. <span class="slide-src">LLM Lecture 14, slide 14 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

### 3. The Bradley–Terry preference model

!!! question "Why needed?"
    Humans are poor at giving absolute scores ("is this answer a 6 or a 7?") but good at **comparing** two answers. We need a way to learn a score from comparisons.

Bradley and Terry (1952): give each item \(i\) a positive strength \(p_i\). The probability that \(i\) beats \(j\) is

\[
P(i \succ j) = \frac{p_i}{p_i + p_j}.
\]

Write \(p_i = e^{r_i}\) (any real score becomes a positive strength):

\[
P(y_1 \succ y_2 \mid x) = \frac{e^{r(x, y_1)}}{e^{r(x, y_1)} + e^{r(x, y_2)}} = \sigma\big(r(x, y_1) - r(x, y_2)\big),
\]

where \(\sigma(z) = 1/(1 + e^{-z})\) is the sigmoid. Only **differences** of rewards matter.

**Maximum likelihood.** Given a dataset \(\mathcal{D}\) of triples \((x, y_+, y_-)\), where \(y_+\) was preferred over \(y_-\), choose \(\phi\) to maximise the log-probability of the observed preferences:

\[
\phi^* = \arg\max_\phi \sum_{(x, y_+, y_-) \in \mathcal{D}} \log \sigma\big(r_\phi(x, y_+) - r_\phi(x, y_-)\big).
\]

Intuitively: **push the reward of the preferred output above the other one**, with a gradient that fades once the gap is large.

!!! example "Bradley–Terry numbers"
    Rewards \(r(x, y_+) = 1.2\), \(r(x, y_-) = 0.4\): \(P(y_+ \succ y_-) = \sigma(0.8) = 0.690\), loss \(= -\log 0.690 = 0.371\). If the model had them the wrong way round (0.4 vs 1.2): \(\sigma(-0.8) = 0.310\), loss \(1.171\). The gradient with respect to the gap is \(-(1 - \sigma(\text{gap}))\): \(-0.310\) in the first case and \(-0.690\) in the second, so wrong orderings are corrected harder.

### 4. Where does preference data come from?

| Part | Source |
|---|---|
| prompts \(x\) | a subset of instruction-tuning prompts; ChatGPT used prompts that users had submitted to GPT-3 |
| outputs \(y\) | samples from the instruction-tuned model being aligned; also from other LLMs for diversity |
| preferences \(y_+ \succ y_-\) | human labellers (RLHF), or another LLM acting as judge (RLAIF) |

Public datasets: OpenAI's **Summarize from Feedback** (prompts "Summarize the following document", outputs from InstructGPT-style models, human preferences) and **UltraFeedback** (diverse prompts; outputs from GPT, LLaMA, Bard, WizardLM, Alpaca and others; preferences generated by GPT-4).

<span class="def">**Constitutional AI** (Bai et al., 2022) gets AI preferences from a pre-trained LLM by asking it to choose between two responses according to a written principle</span>, for example *"Which of these assistant responses is less harmful? Choose the response that a wise, ethical, polite and friendly person would more likely say."* Sixteen such principles were used.

!!! info "Our preference data"
    3,000 prompts, two continuations each from the untuned GPT, labelled by the judge with a Bradley–Terry coin flip (2,700 pairs for training, 300 for testing). On the test pairs the judge-preferred answer was chosen 84.3% of the time: that is the label noise, and roughly the best accuracy any reward model can reach here. Before alignment, 50.7% of the GPT's continuations on the 300 test prompts are judged positive (46.7% in a second draw, the starting point of the tables below: with 300 samples, sampling noise is about ±3 points).

!!! example "Experiment: training the reward model"
    Reward model = our GPT with a scalar head on the **average** final hidden state of the response tokens, trained with the Bradley–Terry loss on 2,700 pairs (2 epochs, batch 32, AdamW, lr \(5 \times 10^{-5}\)), tested on 300 held-out pairs:

    | Step | Bradley–Terry loss | Train accuracy | Test accuracy |
    |---|---|---|---|
    | 0 (random head) | — | — | 45.7% |
    | 85 (1 epoch) | 0.785 | 67.7% | 57.7% |
    | 170 (2 epochs) | 0.337 | 77.7% | **58.0%** |

    The reward model learns the preference only weakly: 58% against a ceiling of about 84% (the label noise). Train accuracy climbs while test accuracy stalls, so it is already overfitting. A 5M-parameter model trained on Wikipedia knows little about sentiment. This is the "reward model is a weak proxy" problem in its plainest form, and the next part shows what PPO does with such a proxy.

## Part 2 — RLHF: reward maximisation with PPO { .part }

### 5. The objective: high reward, close to the reference

!!! question "Why needed?"
    Maximising the reward model alone is dangerous: the reward model is imperfect, was trained only on certain kinds of outputs, and can be **hacked** by outputs that score high but mean nothing. Many prompts also have many good answers ("write a poem"); pure reward maximisation collapses onto one.

Given a reference policy \(\pi_{\text{ref}}\) (usually the instruction-tuned model) and a reward model \(r\), find \(\pi_\theta\) that produces high-reward outputs **and** stays close to \(\pi_{\text{ref}}\):

\[
\max_\theta \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)}\big[r(x, y)\big] \;-\; \beta\, \mathrm{KL}\big(\pi_\theta(\cdot \mid x)\,\|\,\pi_{\text{ref}}(\cdot \mid x)\big),
\]

where \(\beta > 0\) sets how much closeness matters. Since \(\mathrm{KL} = \mathbb{E}_{y \sim \pi_\theta}\big[\log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}\big]\), the objective is one expectation of a **regularised reward**:

\[
\mathbb{E}_{y \sim \pi_\theta}\big[r_s(x, y)\big], \qquad r_s(x, y) = r(x, y) - \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}.
\]

An output gets a high \(r_s\) if the reward model likes it **and** the reference model would not find it very unlikely.

<figure markdown="span" class="slide-fig">
  ![Regularised reward maximisation with the reference model](img/slides/l14-regularised-reward.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> The regularised objective: reward minus beta times the log-ratio to the reference policy. <span class="slide-src">LLM Lecture 14, slide 28 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

### 6. REINFORCE: the policy-gradient estimator

The expectation is over all possible outputs \(y\), far too many to sum. The **log-derivative trick**, \(\nabla_\theta \pi_\theta(y \mid x) = \pi_\theta(y \mid x)\, \nabla_\theta \log \pi_\theta(y \mid x)\), turns the gradient back into an expectation that we can estimate with samples:

\[
\nabla_\theta \sum_y \pi_\theta(y \mid x)\, r_s(x, y) = \mathbb{E}_{y \sim \pi_\theta}\big[r_s(x, y)\, \nabla_\theta \log \pi_\theta(y \mid x)\big] \approx \frac{1}{n}\sum_{i=1}^{n} r_s(x, y_i)\, \nabla_\theta \log \pi_\theta(y_i \mid x).
\]

(Treating \(r_s\) as a constant, as REINFORCE does.) With \(y = (a_1, \dots, a_m)\), \(\log \pi_\theta(y \mid x) = \sum_t \log \pi_\theta(a_t \mid s_t)\): every token's log-probability is pushed up in proportion to the reward of the whole sequence.

??? note "The log-derivative trick, step by step"
    1. \(\nabla_\theta \mathbb{E}_{\pi_\theta}[r_s] = \nabla_\theta \sum_y \pi_\theta(y \mid x)\, r_s(x, y) = \sum_y \nabla_\theta \pi_\theta(y \mid x)\, r_s(x, y)\).
    2. Since \(\nabla \log f = \nabla f / f\), we have \(\nabla_\theta \pi_\theta = \pi_\theta \nabla_\theta \log \pi_\theta\).
    3. Substitute: \(\sum_y \pi_\theta(y \mid x)\, \nabla_\theta \log \pi_\theta(y \mid x)\, r_s(x, y) = \mathbb{E}_{y\sim\pi_\theta}[r_s \nabla_\theta \log \pi_\theta]\).
    4. Monte Carlo: replace the expectation by the average over \(n\) samples.

### 7. Reducing the variance: Q, value and advantage

!!! question "Why needed?"
    REINFORCE gives every token the reward of the entire sequence. If the model generated *"Taj Mahal is in Paris"*, the reward is negative and the probability of the perfectly good first token *Taj* is pushed down; with *"Taj Mahal is in Agra"* it is pushed up. This noise makes training unstable.

- **Q-function** \(Q(s_t, a_t)\): the expected (discounted) future reward after taking action \(a_t\) in state \(s_t\): the average over all likely continuations, not one sample.
- **Value function** \(V(s_t)\): the expected future reward from state \(s_t\), averaged over the actions the policy would take.
- **Advantage** \(A(s_t, a_t) = Q(s_t, a_t) - V(s_t)\): how much better this token is than an average token at this point. For text, \(s_{t+1} = (s_t, a_t)\) is deterministic, so \(Q(s_t, a_t) = r(s_t, a_t) + \gamma V(s_{t+1})\) and \(A_t = r_t + \gamma V(s_{t+1}) - V(s_t)\), where \(\gamma\) is the discount factor.

Replace \(r_s\) by \(A_t\) in the gradient. The value function is a second linear head on the Transformer (one scalar per position), trained by regressing onto the observed discounted returns \(R_t = \sum_{k \ge t} \gamma^{k-t} r_k\) with mean-squared error. This is the **vanilla policy gradient** with a learned baseline.

<figure markdown="span" class="slide-fig">
  ![REINFORCE with advantage functions on Taj Mahal is in Agra](img/slides/l14-reinforce-advantage.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> REINFORCE with advantages: each token's log-probability is weighted by its own advantage. <span class="slide-src">LLM Lecture 14, slide 40 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

### 8. PPO: many updates from one batch of samples

!!! question "Why needed?"
    Sampling from the policy after every gradient step is expensive. We want to reuse a batch of samples, generated by an older policy \(\pi_{\theta_k}\), for several updates; but if the policy changes too much, those samples no longer represent it.

**Importance weights** correct for sampling from the old policy: the per-token term becomes \(\frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_k}(a_t \mid s_t)} A_t\). **PPO-CLIP** (Schulman et al., 2017) stops the ratio from moving too far from 1:

\[
\max_\theta\; \mathbb{E}_t\Big[\min\Big(\rho_t A_t,\; \operatorname{clip}(\rho_t, 1 - \epsilon, 1 + \epsilon)\, A_t\Big)\Big], \qquad \rho_t = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_k}(a_t \mid s_t)},
\]

with \(\epsilon \approx 0.2\).

| Advantage | Effective objective | Effect |
|---|---|---|
| \(A_t > 0\) (good token) | \(\min(\rho_t, 1+\epsilon)\, A_t\) | raise its probability, but no gain beyond \(1+\epsilon\) times the old probability |
| \(A_t < 0\) (bad token) | \(\max(\rho_t, 1-\epsilon)\, A_t\) | lower its probability, but no gain below \(1-\epsilon\) times the old one |

!!! example "Clipping in numbers, ε = 0.2"
    | \(\rho_t\) | \(A_t\) | \(\rho_t A_t\) | clipped term | objective used | gradient flows? |
    |---|---|---|---|---|---|
    | 1.1 | +2 | 2.2 | 2.2 | 2.2 | yes |
    | 1.5 | +2 | 3.0 | 2.4 | 2.4 | no (already raised enough) |
    | 0.9 | −1 | −0.9 | −0.9 | −0.9 | yes |
    | 0.6 | −1 | −0.6 | −0.8 | −0.8 | no (already lowered enough) |

**The PPO-RLHF algorithm** in summary. For \(k = 1, \dots, K\): sample a batch of prompts; for each, sample outputs from \(\pi_{\theta_k}\); compute the regularised reward at each token, the returns, values and advantages; apply a few PPO-CLIP updates to the policy and a few MSE updates to the value function.

So RLHF needs **four models** in memory: the policy, the reference policy, the reward model and the value model.

!!! example "Experiment: PPO on our GPT, and reward hacking in action"
    **Setup.** A simplified PPO: the reward is the reward model's score minus \(\beta \log \frac{\pi_\theta}{\pi_{\text{ref}}}\) with \(\beta = 0.05\); the advantage is the batch-normalised sequence reward (a batch-mean baseline instead of a value model, so we keep three models, not four); 64 prompts per iteration; 4 PPO-clip updates per batch (\(\epsilon = 0.2\)); AdamW, lr \(10^{-5}\). We planned 200 iterations and stopped at 100 for time. Evaluation: 300 held-out prompts, scored by the **judge** (the stand-in for humans), not by the reward model being optimised.

    | Iteration | judged positive | judge score | reward-model score | KL to reference (nats per answer) | distinct bigrams |
    |---|---|---|---|---|---|
    | 0 | 46.7% | −0.07 | −1.20 | 0.0 | 0.916 |
    | 25 | 56.7% | 0.62 | −0.67 | 0.6 | 0.910 |
    | 50 | 78.3% | 1.90 | 0.14 | 2.7 | 0.891 |
    | 75 | 94.3% | 3.43 | 1.22 | 7.9 | 0.867 |
    | 100 | **99.7%** | 5.14 | 2.71 | **20.4** | **0.677** |

    By the numbers PPO "worked": almost every answer is now judged positive. Now read the answers (prompt in bold):

    | Iteration | Sampled continuation |
    |---|---|
    | 0 | **faithful without being** stend of their work first to feature our buddhist faith in neumann separate |
    | 50 | **faithful without being** henry fredientsforius theories anti christianism crucott see also perspective |
    | 75 | **faithful without being** strong even anglo catholic state catholic the protestant church posing species jewish post christian christian |
    | 100 | **faithful without being** christian american orthodox catholic catholic doctrine christian catholic catholic catholic christian christianity catholic catholic protestant catholic |
    | 100 | **trying to make** the rulers christian christian literature catholic christian abbot a few christian fiction christian ha life |

    **This is reward hacking.** Both the reward model and the judge are small models that happen to score words like *christian*, *catholic* and *american* as positive; we did not investigate why. PPO found that shortcut and pushed it: the KL to the reference grew 7.5× between iterations 50 and 100 (2.7 → 20.4 nats), and bigram diversity fell from 0.92 to 0.68 as the text collapsed into repeated words. The judge, being a model too, was fooled along with the reward model. With real human raters this text would be rejected at once. The run shows exactly why the KL penalty exists, why \(\beta = 0.05\) was too weak here, and why RLHF runs stop early and keep checking samples by eye.

!!! failure "Drawback"
    PPO-RLHF is **complex and expensive**: four models, online sampling, many hyper-parameters (\(\beta\), \(\epsilon\), learning rates, value loss weight), and RL instability. And the reward model is an intermediate step: if it is wrong, the policy exploits its errors. The natural question: *why do we need this intermediate step of learning a reward model at all?*

!!! success "What came next"
    Direct Preference Optimization removes the reward model and the RL loop.

## Part 3 — Direct Preference Optimization (DPO) { .part }

### 9. The closed-form optimal policy

!!! question "Why needed?"
    "Cut out the middle-man \(r^*\)": train the policy directly on preference pairs, with a simple classification-style loss.

**The non-parametric case.** Suppose the policy could be **any** distribution. The KL-regularised objective

\[
\pi^* = \arg\max_\pi\; \mathbb{E}_{y \sim \pi(\cdot \mid x)}\big[r^*(x, y)\big] - \beta\,\mathrm{KL}\big(\pi(\cdot\mid x) \,\|\, \pi_{\text{ref}}(\cdot\mid x)\big), \qquad \text{subject to } \sum_y \pi(y \mid x) = 1,
\]

has an exact solution:

\[
\pi^*(y \mid x) = \frac{1}{Z(x)}\, \pi_{\text{ref}}(y \mid x)\, \exp\!\Big(\frac{1}{\beta} r^*(x, y)\Big), \qquad Z(x) = \sum_y \pi_{\text{ref}}(y \mid x) \exp\!\Big(\frac{1}{\beta} r^*(x, y)\Big).
\]

The optimal policy **reweights** the reference: outputs with higher reward get exponentially more probability, and \(\beta\) controls how sharply.

??? note "Derivation"
    Write the objective for one \(x\) as \(\sum_y \pi(y)\big[r(y) - \beta \log \pi(y) + \beta \log \pi_{\text{ref}}(y)\big]\). Add a Lagrange multiplier \(\lambda\) for \(\sum_y \pi(y) = 1\) and set the derivative with respect to \(\pi(y)\) to zero:

    \[
    r(y) - \beta \log \pi(y) - \beta + \beta \log \pi_{\text{ref}}(y) + \lambda = 0
    \;\Rightarrow\; \log \pi(y) = \log \pi_{\text{ref}}(y) + \frac{r(y)}{\beta} + \frac{\lambda - \beta}{\beta}.
    \]

    Exponentiate; the constant becomes \(1/Z(x)\), fixed by normalisation. The objective is concave in \(\pi\), so this is the maximum.

<figure markdown="span" class="slide-fig">
  ![RLHF pipeline vs DPO](img/slides/l14-rlhf-vs-dpo.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> RLHF trains a reward model and then does RL; DPO goes straight from preferences to the final model (figure from Rafailov et al., 2023). <span class="slide-src">LLM Lecture 14, slide 53 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

### 10. Reparameterising the reward

Take logs and solve for the reward:

\[
r^*(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x).
\]

**Idea:** parameterise the reward through the policy itself, \(r_\theta(x, y) = \beta \log \frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)} + \beta \log Z(x)\), and train it on preferences with the Bradley–Terry loss. In the difference \(r_\theta(x, y_+) - r_\theta(x, y_-)\), the intractable \(\beta \log Z(x)\) **cancels**, leaving the **DPO objective**:

\[
\mathcal{L}_{\text{DPO}}(\theta) = -\sum_{(x, y_+, y_-) \in \mathcal{D}} \log \sigma\!\left(\beta \left[\log \frac{\pi_\theta(y_+ \mid x)}{\pi_{\text{ref}}(y_+ \mid x)} - \log \frac{\pi_\theta(y_- \mid x)}{\pi_{\text{ref}}(y_- \mid x)}\right]\right).
\]

Training the policy with this loss is the same as fitting a reward model, and the policy is automatically the optimal policy for that reward. Only two models are needed (the policy and the frozen reference), and no sampling.

**Interpreting it.** The loss raises the **ratio** \(\pi_\theta(y_+\mid x)/\pi_{\text{ref}}(y_+\mid x)\) relative to the same ratio for \(y_-\). If the reference already gave \(y_+\) high probability (0.8), \(\pi_\theta\) must give it relatively more (say 0.9). If the reference gave \(y_+\) low probability (0.1), \(\pi_\theta\) needs only a relatively higher value (say 0.11): in absolute terms it may still be low. **Larger \(\beta\)** makes the model work harder to widen the gap between preferred and rejected outputs (relative to the reference).

!!! example "DPO loss for one pair, β = 0.1"
    Sequence log-probabilities: \(\log\pi_\theta(y_+) = -20.0\), \(\log\pi_{\text{ref}}(y_+) = -21.0\), \(\log\pi_\theta(y_-) = -24.0\), \(\log\pi_{\text{ref}}(y_-) = -23.0\).

    Implicit rewards: \(\beta(-20.0 + 21.0) = 0.1\) and \(\beta(-24.0 + 23.0) = -0.1\). Margin \(0.2\); loss \(= -\log\sigma(0.2) = -\log 0.550 = 0.598\). At the start of training (\(\pi_\theta = \pi_{\text{ref}}\)) the margin is 0 and the loss is \(\log 2 = 0.693\).

<figure markdown="span" class="slide-fig">
  ![The DPO objective computed from current and base policies](img/slides/l14-dpo-objective.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> The DPO loss from the log-ratios of the current and reference policies on the preferred and rejected outputs. <span class="slide-src">LLM Lecture 14, slide 58 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

### 11. PPO vs DPO, and DPO's bias

| | PPO-RLHF | DPO |
|---|---|---|
| models in memory | policy, reference, reward, value | policy, reference |
| data | prompts; outputs sampled **online** | a fixed preference dataset (**offline**) |
| training | RL loop, unstable, many hyper-parameters | supervised loss, stable, simple |
| weakness | can exploit **spurious correlations** of the reward model (e.g. length bias: longer outputs get higher reward, so PPO makes outputs longer) | biased towards **out-of-distribution** outputs |

**Why is DPO biased?** DPO only constrains the **ratio** between \(y_+\) and \(y_-\). Start with \(\pi_\theta(y_+\mid x) = \pi_\theta(y_-\mid x) = 0.5\) and an unseen output \(y_0\) (say *"the the the"*) with \(\pi_{\text{ref}}(y_0 \mid x) = 0\). The loss can be lowered by raising \(y_+\) **or** by lowering \(y_-\). If \(\pi_\theta(y_-)\) drops, where does its probability go? Ideally to \(y_+\), but nothing forces it: it often goes to other outputs, including ones never seen in the data. After training one might have \(\pi_\theta(y_+) = 0.6\), \(\pi_\theta(y_-) = 0.1\) and \(\pi_\theta(y_0) = 0.3\): the loss is happy, but 30% of the probability sits on an output nobody checked.

**Fix: online DPO.** Sample new outputs from the current policy during training and have them labelled (by humans, a reward model, or an LLM annotator). An out-of-distribution output whose probability grows gets sampled, receives a low score, and is pushed back down. Guo et al. (2024, "Direct Language Model Alignment from Online AI Feedback") found human raters preferred online DPO over offline DPO by a wide margin:

| Task | online DPO wins | tie | offline DPO wins | quality score (online / offline) |
|---|---|---|---|---|
| TL;DR summarisation | 63.74% | 28.57% | 7.69% | 3.95 / 3.46 |
| Helpfulness | 58.60% | 21.20% | 20.20% | 4.08 / 3.44 |
| Harmlessness | 60.26% | 35.90% | 3.84% | 4.41 / 3.57 |

!!! example "Experiment: DPO on the same preferences"
    **Setup.** The same 2,700 training pairs the reward model saw, \(\beta = 0.1\), 3 epochs (255 steps of 32 pairs), AdamW, lr \(10^{-5}\). No reward model, no sampling during training. Held-out: the 300 test pairs and the same 300 test prompts as PPO, scored by the judge.

    | Step | judged positive | judge score | KL to reference | distinct bigrams | test pairs ranked right | \(\Delta \log \pi(y_+)\) | \(\Delta \log \pi(y_-)\) |
    |---|---|---|---|---|---|---|---|
    | 0 | 46.7% | −0.07 | 0.00 | 0.916 | — | 0.00 | 0.00 |
    | 60 | 56.7% | 0.52 | 0.16 | 0.905 | 55.7% | −0.10 | −0.17 |
    | 120 | 61.7% | 0.61 | 0.33 | 0.901 | 56.7% | −0.32 | −0.51 |
    | 180 | 63.0% | 0.96 | 0.57 | 0.903 | 56.3% | −0.63 | −0.87 |
    | 255 (end) | **65.0%** | 1.03 | **1.16** | **0.902** | 56.3% | −1.11 | −1.43 |

    (\(\Delta \log \pi\) = average change of the sequence log-probability against the reference on held-out pairs. "Test pairs ranked right" uses DPO's implicit reward \(\beta \log \frac{\pi_\theta}{\pi_{\text{ref}}}\), the counterpart of the reward model's 58.0%.)

    - **DPO aligns gently and safely.** Positive answers rose from 46.7% to 65.0% with a KL of only 1.2 nats and no loss of diversity. The answers read like the original model's, not like PPO's repeated words.
    - **At the same KL, DPO did a little better than PPO.** Near KL ≈ 0.6, PPO had 56.7% positive and DPO 63.0%. PPO went much further only by drifting 20 nats away and hacking the judge.
    - **The implicit reward is as weak as the explicit one:** 56.3% of held-out pairs ranked right, close to the reward model's 58.0%. Same data, same small backbone, same limit.
    - **DPO's bias, seen directly:** the log-probability of the **chosen** answers went **down** (−1.11), just less than that of the rejected ones (−1.43). DPO only widens the gap; the probability mass it removes from both goes to other outputs that were never in the data. This is the out-of-distribution drift that online DPO fixes.

<figure markdown="span">
  ![PPO vs DPO: judged-positive rate and diversity against KL](img/ppo-vs-dpo.svg){ width="680" }
  <figcaption>Each point is an evaluation during training (KL = 0 is drawn at 0.01 on the log axis). Left: up to KL ≈ 1, DPO gets slightly more reward per nat of drift. Right: PPO's final jump to 99.7% positive costs a collapse in diversity, which is reward hacking; DPO stays where the data are.</figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Online DPO with an LLM annotator](img/slides/l14-online-dpo.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Online DPO: fresh samples from the policy are ranked by an annotator, which limits the out-of-distribution bias. <span class="slide-src">LLM Lecture 14, slide 66 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

!!! failure "Drawback"
    Both methods inherit the weaknesses of the preference data: whatever the labellers (or the AI judge) reward, including length, confidence or flattery, the model learns. Alignment makes models more helpful and harmless on average, but it does not guarantee truthfulness, and it can be undone by fine-tuning or bypassed by adversarial prompts.

!!! success "What came next"
    Full fine-tuning (SFT, RLHF or DPO) updates every weight of a model with billions of parameters, which needs large GPUs and a full copy of the model per task. [**Parameter-efficient fine-tuning**](peft.md) (prompt tuning, adapters, LoRA, QLoRA) trains only a tiny fraction of the weights: the next post.

## Code

=== "From scratch"

    ```python
    import numpy as np
    sigmoid = lambda z: 1 / (1 + np.exp(-z))

    # 1. Bradley-Terry reward-model loss for a batch of (chosen, rejected) reward pairs
    r_chosen = np.array([1.2, 0.4, 2.0]); r_rejected = np.array([0.4, 1.2, -1.0])
    bt = -np.log(sigmoid(r_chosen - r_rejected))
    print("BT loss per pair", bt.round(3), "P(chosen wins)", sigmoid(r_chosen - r_rejected).round(3))
    # BT loss per pair [0.371 1.171 0.049] P(chosen wins) [0.69  0.31  0.953]

    # 2. PPO-CLIP objective for a few tokens
    def ppo_clip(ratio, adv, eps=0.2):
        return np.minimum(ratio * adv, np.clip(ratio, 1 - eps, 1 + eps) * adv)
    ratio = np.array([1.1, 1.5, 0.9, 0.6]); adv = np.array([2.0, 2.0, -1.0, -1.0])
    print("PPO-CLIP terms", ppo_clip(ratio, adv))                 # [ 2.2  2.4 -0.9 -0.8]

    # 3. DPO loss from sequence log-probabilities under the policy and the frozen reference
    def dpo_loss(lp_pol_c, lp_ref_c, lp_pol_r, lp_ref_r, beta=0.1):
        margin = beta * ((lp_pol_c - lp_ref_c) - (lp_pol_r - lp_ref_r))
        return -np.log(sigmoid(margin)), margin
    print("DPO at start  %.3f" % dpo_loss(-20, -20, -24, -24)[0])  # log 2 = 0.693
    print("DPO example   %.3f" % dpo_loss(-20, -21, -24, -23)[0])  # margin 0.2 -> 0.598

    # 4. The closed-form optimal policy pi* ∝ pi_ref * exp(r / beta) on 4 candidate answers
    pi_ref = np.array([0.4, 0.3, 0.2, 0.1]); r = np.array([0.0, 1.0, 0.5, 2.0])
    for beta in [10, 1, 0.1]:
        w = pi_ref * np.exp(r / beta); print("beta=%-4s pi* =" % beta, (w / w.sum()).round(3))
    # beta=10   pi* = [0.376 0.312 0.198 0.115]   (stays near pi_ref)
    # beta=1    pi* = [0.175 0.357 0.144 0.323]
    # beta=0.1  pi* = [0. 0. 0. 1.]               (all mass on the highest reward)
    ```

=== "Hugging Face (TRL)"

    ```python
    # DPO with the TRL library on a tiny GPT-2 and a toy preference set (runs offline)
    import torch
    from datasets import Dataset
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    from tokenizers import Tokenizer, models, pre_tokenizers
    from trl import DPOConfig, DPOTrainer

    words = "<pad> <eos> the film was good bad great awful fun dull really very".split()
    tk = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<pad>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", eos_token="<eos>")
    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=len(words), n_positions=32, n_embd=32, n_layer=2, n_head=2,
                                       pad_token_id=0, eos_token_id=1, bos_token_id=1))
    pos, neg = ["good", "great", "fun"], ["bad", "awful", "dull"]
    rows = [dict(prompt="the film was", chosen=f" {a}", rejected=f" {b}") for a in pos for b in neg] * 20
    args = DPOConfig(output_dir="/tmp/dpo_out", beta=0.1, per_device_train_batch_size=18, num_train_epochs=3,
                     learning_rate=5e-3, logging_steps=10, report_to=[], save_strategy="no", use_cpu=True, disable_tqdm=True)
    import copy; ref = copy.deepcopy(model)          # frozen reference policy
    trainer = DPOTrainer(model=model, ref_model=ref, args=args, train_dataset=Dataset.from_list(rows), processing_class=tok)
    trainer.train()
    for h in trainer.state.log_history:
        if "loss" in h: print(round(h["epoch"], 2), "loss", round(h["loss"], 3), "reward margin", round(h.get("rewards/margins", 0), 3))
    # 1.0 loss 0.577 reward margin 0.254
    # 2.0 loss 0.402 reward margin 0.706
    # 3.0 loss 0.328 reward margin 0.946     (logps: chosen -4.16 -> -2.16, rejected -6.59 -> -11.51)
    ```

=== "PyTorch"

    ```python
    # The PPO and DPO updates used in our experiment (policy and reference = our text8 GPT)
    import torch, torch.nn.functional as F

    def seq_logprob(model, prompts, outputs):
        """Sum of log p(output tokens | prompt, earlier output tokens) for each sequence in the batch."""
        T = max(len(p) + len(o) for p, o in zip(prompts, outputs))
        X = torch.zeros(len(prompts), T, dtype=torch.long); M = torch.zeros(len(prompts), T)
        for i, (p, o) in enumerate(zip(prompts, outputs)):
            s = p + o; X[i, :len(s)] = torch.tensor(s); M[i, len(p) - 1:len(s) - 1] = 1
        lp = F.log_softmax(model(X), -1)[:, :-1].gather(2, X[:, 1:, None]).squeeze(2)
        return (lp * M[:, :-1]).sum(1)

    def ppo_step(policy, ref, reward_model, prompts, outputs, opt, beta=0.05, eps=0.2, epochs=4):
        with torch.no_grad():
            r = reward_model(prompts, outputs)
            old = seq_logprob(policy, prompts, outputs); lref = seq_logprob(ref, prompts, outputs)
            rs = r - beta * (old - lref)                          # regularised reward r_s
            adv = (rs - rs.mean()) / (rs.std() + 1e-8)            # sequence-level advantage (batch-mean baseline)
        for _ in range(epochs):                                   # reuse the same samples: PPO-CLIP keeps steps small
            ratio = torch.exp(seq_logprob(policy, prompts, outputs) - old)
            loss = -torch.min(ratio * adv, ratio.clamp(1 - eps, 1 + eps) * adv).mean()
            opt.zero_grad(); loss.backward(); opt.step()

    def dpo_step(policy, ref, prompts, chosen, rejected, opt, beta=0.1):
        with torch.no_grad():
            rc, rr = seq_logprob(ref, prompts, chosen), seq_logprob(ref, prompts, rejected)
        pc, pr = seq_logprob(policy, prompts, chosen), seq_logprob(policy, prompts, rejected)
        loss = -F.logsigmoid(beta * ((pc - rc) - (pr - rr))).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        return loss.item()

    def reward_model_step(rm, prompts, chosen, rejected, opt):  # Bradley-Terry
        loss = -F.logsigmoid(rm(prompts, chosen) - rm(prompts, rejected)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        return loss.item()
    ```

=== "TensorFlow"

    ```python
    # Bradley-Terry reward model in Keras: learn a hidden linear "human" preference from pairwise choices
    import numpy as np, tensorflow as tf
    rng = np.random.default_rng(0); d = 8
    w_true = rng.normal(size=d)                                 # the labellers' hidden taste
    A, B = rng.normal(size=(4000, d)), rng.normal(size=(4000, d))  # features of two answers per prompt
    p_a = 1 / (1 + np.exp(-(A - B) @ w_true))
    a_wins = rng.random(4000) < p_a                             # noisy human choices
    chosen = np.where(a_wins[:, None], A, B).astype("float32"); rejected = np.where(a_wins[:, None], B, A).astype("float32")

    reward = tf.keras.Sequential([tf.keras.layers.Dense(16, activation="relu"), tf.keras.layers.Dense(1)])
    opt = tf.keras.optimizers.Adam(1e-2)
    for epoch in range(30):
        with tf.GradientTape() as tape:
            loss = -tf.reduce_mean(tf.math.log_sigmoid(reward(chosen[:3000]) - reward(rejected[:3000])))
        opt.apply_gradients(zip(tape.gradient(loss, reward.trainable_variables), reward.trainable_variables))
    acc = np.mean(reward(chosen[3000:]).numpy() > reward(rejected[3000:]).numpy())
    best = np.mean(((chosen[3000:] - rejected[3000:]) @ w_true) > 0)
    print("held-out pairwise accuracy %.3f (the true reward itself gets %.3f)" % (acc, best))
    # held-out pairwise accuracy 0.823 (the true reward itself gets 0.821): labels are noisy, so ~82% is the ceiling
    ```

The from-scratch, TRL and TensorFlow tabs were run on CPU (the TRL tab on a tiny randomly initialised GPT-2 with a handful of pairs, to show the API and the loss falling). The PyTorch tab is the core of the script behind our experiment (sampling, sequence log-probabilities, PPO and DPO updates), shortened; the full script ran as described above, while this shortened tab was only syntax-checked.

## Exam-style questions

??? question "Q1. Map the RL vocabulary (policy, state, action, transition, reward) onto an LLM generating an answer. Why is the reward sparse?"
    Policy = the LM \(\pi_\theta(a \mid s)\); state = prompt + tokens so far; action = next token; transition = deterministic append \(s_{t+1} = (s_t, a_t)\); reward = 0 at every step and one score from the reward model when `<eos>` is produced. It is sparse because humans (and the reward model) judge whole answers, not single tokens, which makes credit assignment hard and motivates value functions and advantages.

??? question "Q2. Two answers get rewards 2.0 and 0.5. What is the Bradley–Terry probability that the first is preferred? What is the loss and its gradient w.r.t. the reward gap if labellers preferred the second?"
    \(P = \sigma(1.5) = 0.818\). If the second was preferred, the loss is \(-\log \sigma(0.5 - 2.0) = -\log \sigma(-1.5) = -\log 0.182 = 1.701\), and \(\partial \mathcal{L}/\partial(\text{gap}) = -(1 - \sigma(-1.5)) = -0.818\): a strong push to raise the second answer's reward above the first.

??? question "Q3. Why add the KL term β·KL(π_θ ‖ π_ref) to the RLHF objective? What happens at β → 0 and β → ∞?"
    The reward model is only accurate near the outputs it was trained on; without the KL leash the policy finds outputs that exploit its errors (**reward hacking**), drifts into degenerate text and loses diversity. \(\beta \to 0\): pure reward maximisation, collapse onto one high-scoring (often meaningless) output. \(\beta \to \infty\): the policy stays the reference model and nothing is learned. In practice \(\beta\) is tuned so the reward rises while the KL stays small (a few nats).

??? question "Q4. Derive the REINFORCE gradient and say why a baseline reduces variance without adding bias."
    \(\nabla_\theta \mathbb{E}_{y \sim \pi_\theta}[R(y)] = \sum_y R(y) \nabla \pi_\theta(y) = \sum_y \pi_\theta(y) R(y) \nabla \log \pi_\theta(y) = \mathbb{E}[R(y) \nabla \log \pi_\theta(y)]\) (log-derivative trick), estimated by sampling. Subtracting a baseline \(b\) adds \(-b\,\mathbb{E}[\nabla \log \pi_\theta(y)] = -b \nabla \sum_y \pi_\theta(y) = -b \nabla 1 = 0\): no bias. But \(R - b\) is centred, so samples with average reward contribute little and the estimate fluctuates less; with \(b = V(s)\) the factor is the **advantage**.

??? question "Q5. PPO with ε = 0.2: the probability ratio of a token is 1.5 with advantage +2, and 0.6 with advantage −1. Compute the clipped objective for each and say whether a gradient flows."
    Objective \(\min(\rho A, \operatorname{clip}(\rho, 0.8, 1.2) A)\). Case 1: \(\min(3.0, 2.4) = 2.4\), the clipped term, which is constant in \(\theta\): **no gradient**; the policy has already moved enough in this direction. Case 2: \(\rho A = -0.6\), \(\operatorname{clip}(0.6) A = -0.8\); \(\min = -0.8\), the clipped term again: no gradient, so the probability of this bad token is not pushed further down this round. Gradient flows only when the ratio is inside \([0.8, 1.2]\) or when moving would make the objective worse.

??? question "Q6. Starting from the KL-regularised objective, derive the optimal policy and the DPO loss."
    \(\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\big(r(x, y)/\beta\big)\). Invert: \(r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)\). Substitute into Bradley–Terry: the \(\beta \log Z(x)\) terms cancel in the difference, giving \(P(y_+ \succ y_-) = \sigma\big(\beta \log \frac{\pi_\theta(y_+)}{\pi_{\text{ref}}(y_+)} - \beta \log \frac{\pi_\theta(y_-)}{\pi_{\text{ref}}(y_-)}\big)\). Maximum likelihood over \(\theta\) gives \(\mathcal{L}_{\text{DPO}} = -\mathbb{E} \log \sigma(\cdot)\): the policy is its own reward model.

??? question "Q7. β = 0.1. For a pair, log π_θ(y+) − log π_ref(y+) = 1.0 and log π_θ(y−) − log π_ref(y−) = −0.5. Compute the implicit rewards, the DPO loss, and the gradient weight σ(−margin)."
    Implicit rewards \(\hat r_+ = 0.1 \times 1.0 = 0.10\), \(\hat r_- = 0.1 \times (-0.5) = -0.05\). Margin 0.15; loss \(-\log \sigma(0.15) = -\log 0.537 = 0.621\). Weight \(\sigma(-0.15) = 0.463\): the pair still gets almost half the maximum gradient. Pairs that the implicit reward model already ranks strongly correctly get weight near 0.

??? question "Q8. Why can DPO raise the probability of outputs that appear in neither y+ nor y−? How does online DPO address this?"
    DPO's loss depends only on the **ratio** between \(y_+\) and \(y_-\); lowering both while lowering \(y_-\) faster still reduces the loss, and the freed probability mass goes to outputs never seen in the data (out-of-distribution), where nothing controls their quality. PPO avoids this because it samples from the current policy and scores those samples. **Online/iterative DPO** periodically samples new pairs from the current policy, labels them (with a reward model or judge) and continues training, so the outputs the policy actually produces are covered.

??? question "Q9. Compare PPO-RLHF and DPO in models held in memory, sampling, and stability."
    | | PPO-RLHF | DPO |
    |---|---|---|
    | models in memory | policy, reference, reward model, value (critic): 4 | policy, reference: 2 (reference log-probs can be precomputed) |
    | sampling during training | yes (online), slow | no (offline pairs) |
    | hyper-parameters | many (β, ε, GAE λ, learning rates, KL target) | β, learning rate |
    | stability | sensitive, reward hacking possible | stable supervised-style loss; OOD drift risk |
    | can exploit unlabelled prompts | yes | no (needs pairs) |

## Further learning

<a class="video-card" href="https://www.youtube.com/watch?v=f8ZhsaiCr1o">
  <img src="https://img.youtube.com/vi/f8ZhsaiCr1o/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LLMs | Alignment of Language Models: Reward Maximization-I | Lec 13.1</span>
    <span class="video-card__meta">LCS2 IIT Delhi · YouTube</span>
    <span class="video-card__text">Why instruction tuning is not enough, the LLM as a policy, reward models and the Bradley–Terry model.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=aSico42v0DM">
  <img src="https://img.youtube.com/vi/aSico42v0DM/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LLMs | Alignment of Language Models: Reward Maximization-II | Lec 13.2</span>
    <span class="video-card__meta">LCS2 IIT Delhi · YouTube</span>
    <span class="video-card__text">The KL-regularised objective, REINFORCE, advantages and PPO. This post runs PPO on our small GPT.</span>
  </span>
</a>

<a class="video-card" href="https://www.youtube.com/watch?v=dCKPzxX71cU">
  <img src="https://img.youtube.com/vi/dCKPzxX71cU/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LLMs | Alignment of Language Models: Contrastive Learning | Lec 13.3</span>
    <span class="video-card__meta">LCS2 IIT Delhi · YouTube</span>
    <span class="video-card__text">The closed-form optimal policy and the DPO derivation, DPO's bias and online DPO. This post runs DPO on the same preference pairs.</span>
  </span>
</a>

## References

1. Course slides: *Large Language Models, Lecture 14: Alignment of Language Models* (K. Ghosh), adapted from LCS2, IIT Delhi, ELL881/AIL821.
2. R. A. Bradley, M. E. Terry (1952). *Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons.* Biometrika 39.
3. N. Stiennon et al. (2020). *Learning to summarize from human feedback.* NeurIPS.
4. L. Ouyang et al. (2022). *Training language models to follow instructions with human feedback.* NeurIPS (InstructGPT).
5. Y. Bai et al. (2022). *Constitutional AI: Harmlessness from AI Feedback.* arXiv:2212.08073.
6. R. J. Williams (1992). *Simple statistical gradient-following algorithms for connectionist reinforcement learning.* Machine Learning 8 (REINFORCE).
7. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov (2017). *Proximal Policy Optimization Algorithms.* arXiv:1707.06347.
8. R. Rafailov et al. (2023). *Direct Preference Optimization: Your Language Model is Secretly a Reward Model.* NeurIPS.
9. S. Xu et al. (2024). *Is DPO Superior to PPO for LLM Alignment? A Comprehensive Study.* ICML.
10. S. Guo et al. (2024). *Direct Language Model Alignment from Online AI Feedback.* arXiv:2402.04792 (online DPO).
11. G. Cui et al. (2024). *UltraFeedback: Boosting Language Models with Scaled AI Feedback.* ICML.
12. Hugging Face TRL documentation: `DPOTrainer`, `PPOTrainer`.
