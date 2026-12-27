---
title: "PEFT: Prompt Tuning, Adapters, LoRA & QLoRA"
status: deep
description: "Parameter-efficient fine-tuning explained: prompt tuning, prefix tuning, adapters, LoRA and QLoRA, with the maths and a comparison on a small GPT."
---

Fine-tuning every weight of an LLM needs many times the model's memory and a full copy per task. **Parameter-efficient fine-tuning (PEFT)** freezes the pre-trained model and trains a tiny number of new parameters instead. This post goes through the main families and compares them on one task with our small GPT:

- why full fine-tuning and in-context learning both fall short;
- **soft prompt tuning** and **prefix tuning**: learn virtual tokens;
- **adapters**: small bottleneck layers inside each block;
- **intrinsic dimension** and **LoRA**: a low-rank weight update that merges away at inference; **QLoRA** on a 4-bit base;
- an experiment: all of them, plus full fine-tuning and a linear head, on SST-2 sentiment.

!!! abstract "Syllabus"
    **Large Language Models, Unit 4:** parameter-efficient fine-tuning: prompt tuning, prefix tuning, adapters, LoRA, QLoRA (Lecture 15). **Generative AI Applications, Module 1:** fine-tuning LLMs for domains: LoRA, QLoRA, 4-bit quantization.

    **Prerequisites:** [Instruction Tuning](instruction-tuning.md) (what fine-tuning is for), [GPT: Causal LM Pre-training](../pretrained-lms/gpt.md) (the model), [BERT](../pretrained-lms/bert.md) (pre-train then fine-tune), linear algebra: rank and SVD.

!!! info "The experiments on this page"
    Our text8 GPT (4 layers, \(d = 256\), 5.3M parameters) is adapted to **SST-2** sentence sentiment (6,920 training and 1,821 test sentences) with each method: a linear head on the frozen model, LoRA of rank 1 and 8, adapters, soft prompts, prefix tuning, and full fine-tuning. We report trainable parameters, test accuracy and training time, all on 4 CPU cores with one seed (so differences under about 1 point are noise).

## Why do we need parameter-efficient fine-tuning?

Before LLMs, transfer learning meant: pre-train (Word2Vec, GloVe, ELMo, ULMFiT, BERT), then **fine-tune all the weights** for each task (classification, sequence labelling, QA). With LLMs (GPT-4, LLaMA, Mixtral, PaLM), **in-context learning** replaced much of this: write a few examples in the prompt, no training at all. It is the only option when the model sits behind an API.

But in-context learning has four downsides:

| Downside | Evidence |
|---|---|
| **poor performance**: prompting is usually worse than fine-tuning | Brown et al., 2020 (GPT-3 few-shot vs fine-tuned SOTA) |
| **sensitivity** to the wording of the prompt and the order of examples | Webson & Pavlick 2022; Zhao et al. 2021; Lu et al. 2022 |
| **lack of clarity** about what the model learns from the prompt: even random labels work | Min et al., 2022 |
| **inefficiency**: the examples are processed again for every prediction | every call pays for the long prompt |

And **full fine-tuning** of an LLM is hard:

1. **Hardware.** Training needs memory for the weights, the gradients, the optimizer states (Adam keeps two numbers per weight), the forward activations and temporary buffers: about **12–20 times** the memory of the weights alone.
2. **Storage.** Each task (QA, summarisation, classification) gets its own full copy of the model: a 7B model is 14 GB per task in fp16.

!!! example "Memory for full fine-tuning of a 7B model with Adam (mixed precision)"
    | Item | Bytes per parameter | 7B model |
    |---|---|---|
    | fp16 weights | 2 | 14 GB |
    | fp16 gradients | 2 | 14 GB |
    | fp32 master weights | 4 | 28 GB |
    | Adam moments \(m, v\) (fp32) | 4 + 4 | 56 GB |
    | **total before activations** | **16** | **112 GB** |

    16 bytes per parameter is 8× the fp16 weights; activations push it higher. It does not fit on one 80 GB GPU.

<span class="def">**Parameter-efficient fine-tuning (PEFT)** freezes (almost) all pre-trained weights and trains a small number of new or selected parameters.</span> Advantages: lower compute and GPU memory (no gradients or optimizer states for the frozen weights), often **better** generalisation on small data (less overfitting and less catastrophic forgetting), and tiny per-task storage, because the big model is shared across tasks.

<figure markdown="span" class="slide-fig">
  ![Hardware and storage cost of full fine-tuning](img/slides/l15-full-ft-cost.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Why full fine-tuning is hard: 12–20× the weights in memory, and one full copy per task. <span class="slide-src">LLM Lecture 15, slide 7 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

## How the ideas evolved

```mermaid
flowchart TD
    F["Full fine-tuning<br/>all weights, one copy per task"] -- "too much memory and storage" --> A["Adapters (2019)<br/>small bottleneck layers inside each block"]
    A -- "extra layers add inference latency" --> P["Prompt tuning & prefix tuning (2021)<br/>learn virtual tokens; model untouched"]
    P -- "weak for small models and hard tasks;<br/>uses up context length" --> L["LoRA (2021)<br/>low-rank update ΔW = BA, merged at inference"]
    L -- "the frozen base model<br/>still needs 16-bit memory" --> Q["QLoRA (2023)<br/>LoRA on a 4-bit NF4 base model"]
    style L fill:#3c5ac8
    L["<span style='color:#fff'>LoRA (2021)<br/>low-rank update ΔW = BA, merged at inference</span>"]
```

## 1. Soft prompt tuning

!!! question "Why needed?"
    Prompt engineering searches over **discrete** words by hand. Why not let gradient descent find the best "prompt", as continuous vectors?

Prompt tuning (Lester et al., 2021) prepends \(k\) trainable vectors \(P \in \mathbb{R}^{k \times d}\) to the input embeddings. The model is frozen; only \(P\) is trained:

\[
\text{input} = [\,P_1, \dots, P_k,\; e(x_1), \dots, e(x_n)\,], \qquad \min_P\; -\log p_{\theta}(y \mid P, x),
\]

where \(e(x_i)\) are the frozen token embeddings and \(\theta\) the frozen model weights. These **soft prompts** need not correspond to any real word.

- **Parameters:** \(k \times d\): 20 × 4,096 = 81,920 for a 7B model (0.001%).
- **Multi-task serving:** one frozen model, one small prompt per task. A batch can mix tasks: each row gets its own soft prompt.
- Initialising \(P\) from real token embeddings (e.g. class label words) works better than random.

The findings of Lester et al.: prompt tuning is poor for small models and harder tasks, but approaches full fine-tuning as T5 grows to 11B parameters; longer prompts help up to about 20 tokens, with only marginal gains beyond. On out-of-domain QA it even generalised better than fine-tuning (e.g. TextbookQA F1 66.8 vs 54.3).

<figure markdown="span" class="slide-fig">
  ![Soft prompt prepended to the input embeddings](img/slides/l15-soft-prompt.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Soft prompt tuning: a trainable tensor is prepended to the input embeddings. <span class="slide-src">LLM Lecture 15, slide 11 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![Prompt tuning vs model tuning across T5 sizes](img/slides/l15-prompt-tuning-scale.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Prompt tuning only catches up with full fine-tuning at large model sizes (Lester et al., 2021). <span class="slide-src">LLM Lecture 15, slide 15 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

## 2. Prefix tuning

!!! question "Why needed?"
    A soft prompt only touches the **input** layer; its influence must survive every layer above. Give every layer its own trainable vectors.

Prefix tuning (Li & Liang, 2021) prepends trainable **key and value** vectors to the attention of **every** layer. Each token can attend to them as if there were \(|P|\) extra tokens before the input. Directly optimising the prefixes was unstable, so they are produced through a small MLP during training,

\[
h_i = \operatorname{MLP}_\phi\big(P'_i\big), \qquad P' \in \mathbb{R}^{|P| \times d'}, \; d' < d,
\]

and only the resulting prefixes are kept afterwards. With GPT-2 (table-to-text) and BART (summarisation), prefix tuning trained **0.1%** of the parameters and came close to full fine-tuning, and it extrapolated better to topics unseen in training.

<figure markdown="span" class="slide-fig">
  ![Transformer block with prefix](img/slides/l15-prefix-tuning.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Prefix tuning adds trainable prefix vectors at every layer. <span class="slide-src">LLM Lecture 15, slide 18 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

## 3. Adapters

!!! question "Why needed?"
    Add a few new trainable layers **inside** each Transformer block, small enough to be cheap, placed where they can change every layer's output.

Houlsby et al. (2019) insert a **bottleneck adapter** after the attention sublayer and after the feed-forward sublayer of each block:

\[
\operatorname{Adapter}(h) = h + W_{\text{up}}\, f\big(W_{\text{down}}\, h\big), \qquad W_{\text{down}} \in \mathbb{R}^{m \times d},\; W_{\text{up}} \in \mathbb{R}^{d \times m},\; m \ll d,
\]

where \(f\) is a non-linearity. The residual connection and a near-zero initialisation of \(W_{\text{up}}\) make the adapter start as the identity, so training starts from the pre-trained model.

!!! example "Parameter count"
    \(d = 1{,}024\), bottleneck \(m = 24\): one adapter has \(2 \times 1{,}024 \times 24 = 49{,}152\) weights, against \(1{,}024 \times 1{,}024 = 1{,}048{,}576\) for one full \(d \times d\) layer: 21× fewer. \(m\) sets the trade-off between parameters and performance.

On GLUE with BERT-Large, adapters came within 0.4% of full fine-tuning while training **3.6%** of the parameters; adapters tuning 3% of the parameters matched prefix tuning with 0.1%. **Drawback:** the extra layers run sequentially at inference, adding **latency**.

<figure markdown="span" class="slide-fig">
  ![Transformer block with adapters](img/slides/l15-adapters.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Adapters: small bottleneck layers inserted after attention and after the FFN (Houlsby et al., 2019). <span class="slide-src">LLM Lecture 15, slide 22 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

## 4. LoRA: low-rank adaptation

### Low-rank composition and intrinsic dimension

!!! question "Why needed?"
    How many directions in weight space does fine-tuning really need? If very few, we can train only those.

Li et al. (2018) trained models in a random **low-dimensional subspace**:

\[
\text{standard: } \theta^{(D)} = \theta_0^{(D)} + \theta_\tau^{(D)}, \qquad
\text{low-rank: } \theta^{(D)} = \theta_0^{(D)} + P\, \theta^{(d)},
\]

where \(\theta_0^{(D)}\) are the \(D\) pre-trained parameters, \(\theta^{(d)}\) the only \(d \ll D\) trainable numbers, and \(P\) a fixed random \(D \times d\) projection. <span class="def">The **intrinsic dimension** \(d_{90}\) is the smallest \(d\) that reaches 90% of full fine-tuning performance.</span> Aghajanyan et al. (2021) measured it for NLP tasks and found it is tiny, and **shrinks** as pre-trained models get larger:

| Model | \(d_{90}\), MRPC (SAID) | \(d_{90}\), QQP (SAID) |
|---|---|---|
| BERT-Base | 1,608 | 8,030 |
| BERT-Large | 1,037 | 1,200 |
| RoBERTa-Base | 896 | 896 |
| RoBERTa-Large | 207 | 774 |

So about 200 numbers suffice to fine-tune RoBERTa-Large (355M parameters) to 90% on MRPC. (SAID, "structure-aware intrinsic dimension", adds one scale \(\lambda_i\) per layer.) But storing a random \(D \times d\) matrix is itself huge (about 1 TB for BERT), and training through it is slow.

### LoRA

Hu et al. (2021): instead of a random projection, **learn** a low-rank update for selected weight matrices directly. For a frozen matrix \(W_0 \in \mathbb{R}^{d \times k}\):

\[
h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r}\, B A x, \qquad B \in \mathbb{R}^{d \times r},\; A \in \mathbb{R}^{r \times k},\; r \ll \min(d, k),
\]

where only \(A\) and \(B\) are trained, \(r\) is the rank and \(\alpha\) a scaling constant.

- **Initialisation:** \(A \sim \mathcal{N}(0, \sigma^2)\), \(B = 0\). Then \(\Delta W = BA = 0\) at the start: training begins exactly at the pre-trained model. A Gaussian \(A\) has no preferred direction, so no update is biased when \(B\) starts to change.
- **No inference latency:** after training, merge \(W = W_0 + \frac{\alpha}{r} BA\). The model has its original shape and speed. Switching task = subtract one \(BA\), add another.
- **Parameters:** \(r(d + k)\) per matrix instead of \(dk\).

!!! example "LoRA parameter count"
    One \(4{,}096 \times 4{,}096\) attention matrix: full update 16.8M numbers. LoRA \(r = 8\): \(8 \times (4{,}096 + 4{,}096) = 65{,}536\), 256× fewer. On GPT-3 175B (from the paper): LoRA trains **4.7M** parameters (0.003%) and matches or beats full fine-tuning (WikiSQL 73.4 vs 73.8, MNLI 91.7 vs 89.5, SAMSum 53.8 vs 52.0 ROUGE-1).

**Which matrices, which rank?** With a fixed budget of 18M trainable parameters on GPT-3, adapting \(W_q\) and \(W_v\) together (rank 4 each) beat putting rank 8 on \(W_q\) alone (WikiSQL 73.7 vs 70.4); spreading over \(W_q, W_k, W_v, W_o\) at rank 2 was equally good. And rank 1–4 was already about as good as rank 64: the update really is low-rank.

**Extensions**: **QLoRA** (Dettmers et al., 2023) backpropagates through a 4-bit quantised base model (next post); **LongLoRA** (Chen et al., 2024) uses sparse local attention for long-context fine-tuning; **LoRA+** (Hayou et al., 2024) uses a larger learning rate for \(B\) than for \(A\); **DyLoRA** (Valipour et al., 2023) trains many ranks at once so the rank need not be chosen in advance.

<figure markdown="span" class="slide-fig">
  ![Regular fine-tuning vs LoRA](img/slides/l15-lora-vs-ft.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> Regular fine-tuning learns a full weight update ΔW. <span class="slide-src">LLM Lecture 15, slide 31 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

<figure markdown="span" class="slide-fig">
  ![LoRA initialisation: B = 0, A Gaussian](img/slides/l15-lora-init.webp){ width="640" loading=lazy }
  <figcaption><span class="slide-tag">Lecture slide</span> LoRA replaces ΔW with BA; B starts at zero so training starts from the original model. <span class="slide-src">LLM Lecture 15, slide 37 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
</figure>

## 5. Comparing the methods on our GPT

!!! question "Why do this?"
    To compare all five methods on the same model and task: trainable parameters, accuracy and training time.

!!! info "Setup"
    **Base model:** our text8 GPT (5.24M parameters, \(d = 256\), 4 layers), frozen except in full fine-tuning. **Task:** SST-2 sentiment, 6,919 training and 1,820 test sentences. A linear head (514 parameters) reads the hidden state of the last token and is trained in every method. 3 epochs, batch 32, AdamW, 1 seed, 2 CPU threads.

    - **LoRA** on the fused \(W_{qkv}\) (\(256 \to 768\)) of all 4 layers, \(\alpha = 2r\).
    - **Adapters**: two per block (after attention and after the MLP), bottleneck 16.
    - **Prompt tuning**: 20 soft tokens, initialised from real token embeddings.
    - **Prefix tuning**: 20 key/value prefixes per layer, produced by a small MLP as in Li & Liang. The MLP holds most of the 597,762 trained numbers; after training only the \(20 \times 4 \times 2 \times 256 = 40{,}960\) prefix values need to be kept.

| Method | Trainable parameters | % of the model | Test accuracy | Training time |
|---|---|---|---|---|
| head only (linear probe) | 514 | 0.01% | 62.8% | 45 s |
| prompt tuning | 5,634 | 0.11% | 64.1% | 131 s |
| prefix tuning | 597,762 | 11.4% | 64.4% | 100 s |
| LoRA \(r = 1\) | 4,610 | 0.09% | 69.4% | 85 s |
| LoRA \(r = 8\) | 33,282 | 0.64% | 70.5% | 93 s |
| adapters | 68,226 | 1.30% | 70.1% | 88 s |
| full fine-tuning | 5,240,834 | 100% | **78.0%** | 135 s |

The LoRA counts check out: each layer adds \(r(256 + 768) = 1{,}024\,r\) numbers, so \(r = 1\) gives \(4 \times 1{,}024 + 514 = 4{,}610\).

<figure markdown="span">
  ![PEFT accuracy vs trainable parameters](img/peft-compare.svg){ width="680" }
  <figcaption>Accuracy against trainable parameters (log scale). LoRA and adapters sit on the best frontier; the prompt-based methods barely beat a linear probe; full fine-tuning is still 7.5 points ahead on this small model.</figcaption>
</figure>

**What the run shows**

- **LoRA is the best deal.** Rank 1 (0.09% of the weights) already reaches 69.4%; rank 8 adds only 1.1 points. This is the paper's "very low rank is enough" finding, at toy scale.
- **Adapters match LoRA** with twice the parameters. Their real cost is at inference (extra layers in sequence), which this accuracy table does not show.
- **Prompt and prefix tuning barely beat the linear probe** (+1.3 and +1.6 points). This matches Lester et al. (2021): soft prompts close the gap to full fine-tuning only for models of about 10B parameters and up. Our 5M model is far below that.
- **Full fine-tuning wins by 7.5 points here**, unlike the near-parity reported for GPT-3 and RoBERTa. With so few weights, the base model's features are weak, so a low-rank update cannot reach what changing every weight can. PEFT's "same accuracy" claim is a large-model result.
- **Caveat:** one seed per method (time limits), and the test set has 1,820 sentences, so one standard error of an accuracy near 70% is about \(\sqrt{0.7 \times 0.3 / 1820} \approx 1.1\) points. Read LoRA r=8 versus adapters (0.4 points apart) as a tie.

!!! failure "Drawback"
    PEFT shrinks what we **train**, not what we **run**: the frozen base model still needs its full 16-bit weights in memory for fine-tuning and serving. A 65B model needs over 130 GB just to be loaded.

!!! success "What came next"
    Shrink the model itself: quantization (including QLoRA's 4-bit base), pruning and distillation, in [Model Compression](model-compression.md).

## Code

=== "From scratch"

    ```python
    import numpy as np
    rng = np.random.default_rng(0)
    d, k, r, alpha = 256, 256, 8, 16
    W0 = rng.normal(0, 0.02, (d, k))                       # frozen pre-trained weight
    A = rng.normal(0, 1 / np.sqrt(k), (r, k))              # Gaussian init
    B = np.zeros((d, r))                                   # zero init: Delta W = BA = 0 at the start
    x = rng.normal(size=(5, k))

    lora = lambda x: x @ W0.T + (alpha / r) * (x @ A.T) @ B.T
    print("starts as the base model:", np.allclose(lora(x), x @ W0.T))          # True

    B = rng.normal(0, 0.01, (d, r))                        # pretend B was trained
    W_merged = W0 + (alpha / r) * B @ A                    # merge for inference: no extra latency
    print("merged == adapter path:", np.allclose(lora(x), x @ W_merged.T))      # True
    print("rank of the update:", np.linalg.matrix_rank(B @ A))                   # 8
    print("trainable: LoRA %d vs full %d (%.1fx fewer)" % (r * (d + k), d * k, d * k / (r * (d + k))))
    # trainable: LoRA 4096 vs full 65536 (16.0x fewer)

    # Adapter: bottleneck m, residual, near-identity at init
    m = 16
    W_down = rng.normal(0, 0.02, (m, d)); W_up = np.zeros((d, m))
    adapter = lambda h: h + np.maximum(0, h @ W_down.T) @ W_up.T
    print("adapter starts as identity:", np.allclose(adapter(x), x), " params:", 2 * d * m)   # True 8192
    ```

=== "Hugging Face (PEFT)"

    ```python
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel
    from peft import LoraConfig, PromptTuningConfig, get_peft_model
    cfg = GPT2Config(vocab_size=8000, n_positions=128, n_embd=256, n_layer=4, n_head=4, bos_token_id=0, eos_token_id=0)   # our GPT's shape
    torch.manual_seed(0); base = GPT2LMHeadModel(cfg).eval()         # eval(): no dropout

    lora = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, target_modules=["c_attn"], lora_dropout=0.0,
                                        fan_in_fan_out=True))           # GPT-2 stores weights as (in, out)
    lora.print_trainable_parameters()
    # trainable params: 32,768 || all params: 5,273,088 || trainable%: 0.6214

    x = torch.randint(0, 8000, (2, 16))
    with torch.no_grad():
        before = lora(x).logits
        for n, p in lora.named_parameters():
            if "lora_B" in n: p.normal_(0, 0.01)                 # pretend training changed B
        adapted = lora(x).logits
        merged = lora.merge_and_unload()                         # W <- W + (alpha/r) B A ; plain GPT-2 again
        print("merged == adapted:", torch.allclose(merged(x).logits, adapted, atol=1e-5), "| changed:", not torch.allclose(before, adapted))
    # merged == adapted: True | changed: True

    torch.manual_seed(0)
    pt = get_peft_model(GPT2LMHeadModel(cfg), PromptTuningConfig(task_type="CAUSAL_LM", num_virtual_tokens=20))
    pt.print_trainable_parameters()
    # trainable params: 5,120 || all params: 5,245,440 || trainable%: 0.0976
    ```

=== "PyTorch"

    ```python
    # PEFT methods for our text8 GPT (classification head on the last token), as run for this post
    import math, torch, torch.nn as nn, torch.nn.functional as F
    from model import GPT                                     # the GPT from the GPT post

    class LoRALinear(nn.Module):
        def __init__(s, base, r, alpha):
            super().__init__(); s.base=base; s.r=r; s.scale=alpha/r
            s.A=nn.Parameter(torch.randn(r,base.in_features)/math.sqrt(base.in_features)); s.B=nn.Parameter(torch.zeros(base.out_features,r))  # B=0: starts as the base model
        def forward(s,x): return s.base(x)+s.scale*(x@s.A.T@s.B.T)
    class Adapter(nn.Module):
        def __init__(s,d,m):
            super().__init__(); s.down=nn.Linear(d,m); s.up=nn.Linear(m,d); nn.init.zeros_(s.up.weight); nn.init.zeros_(s.up.bias)
        def forward(s,x): return x+s.up(F.gelu(s.down(x)))
    class Model(nn.Module):
        def __init__(s, method, r=8, n_prompt=20, bottleneck=16):
            super().__init__(); s.method=method; g=GPT(8000,256,4,4); g.load_state_dict(torch.load('/tmp/exp/gpt/main_final.pt')); s.g=g
            for p in g.parameters(): p.requires_grad=(method=='full')
            s.head=nn.Linear(256,2)
            if method=='prompt': s.P=nn.Parameter(g.tok.weight[torch.randint(0,8000,(n_prompt,))].detach().clone())   # init from real token embeddings
            if method=='prefix':   # trainable key/value prefixes for every layer (via a small reparameterisation MLP, as Li & Liang)
                s.n=n_prompt; s.pref=nn.Parameter(torch.randn(n_prompt,256)*0.02); s.mlp=nn.Sequential(nn.Linear(256,256),nn.Tanh(),nn.Linear(256,len(g.blocks)*2*256))
            if method=='adapter':
                s.ad=nn.ModuleList([nn.ModuleList([Adapter(256,bottleneck),Adapter(256,bottleneck)]) for _ in g.blocks])
            if method.startswith('lora'):
                for b in g.blocks: b.qkv=LoRALinear(b.qkv,r,2*r)
        def forward(s, X, lens):
            g=s.g; B,T=X.shape; x=g.tok(X)
            if s.method=='prompt': x=torch.cat([s.P[None].expand(B,-1,-1),x],1); T2=x.shape[1]
            else: T2=T
            x=x+g.pos(torch.arange(T2)); pk=None
            if s.method=='prefix': pk=s.mlp(s.pref).view(s.n,len(g.blocks),2,4,64).permute(1,2,3,0,4)   # (L,2,h,n,dh)
            for li,b in enumerate(g.blocks):
                h=b.ln1(x); q,k,v=b.qkv(h).split(256,2); q,k,v=[t.view(B,T2,4,64).transpose(1,2) for t in (q,k,v)]
                mask=torch.ones(T2,T2,dtype=torch.bool).tril()
                if pk is not None:
                    k=torch.cat([pk[li,0][None].expand(B,-1,-1,-1),k],2); v=torch.cat([pk[li,1][None].expand(B,-1,-1,-1),v],2)
                    mask=torch.cat([torch.ones(T2,s.n,dtype=torch.bool),mask],1)
                y=F.scaled_dot_product_attention(q,k,v,attn_mask=mask).transpose(1,2).reshape(B,T2,256)
                a=b.proj(y)
                if s.method=='adapter': a=s.ad[li][0](a)
                x=x+a; f=b.ff(b.ln2(x))
                if s.method=='adapter': f=s.ad[li][1](f)
                x=x+f
            h=g.ln(x); off=T2-T
            last=h[torch.arange(B),off+lens-1]                     # hidden state of the last real token
            return s.head(last)
    ```

=== "TensorFlow"

    ```python
    import numpy as np, tensorflow as tf

    class LoRADense(tf.keras.layers.Layer):
        """Wraps a frozen Dense layer: y = W0 x + (alpha/r) B A x."""
        def __init__(self, base, r=4, alpha=8):
            super().__init__(); self.base, self.r, self.scale = base, r, alpha / r
            base.trainable = False
        def build(self, shape):
            k, d = shape[-1], self.base.units
            self.A = self.add_weight(shape=(k, self.r), initializer=tf.keras.initializers.RandomNormal(0, 1 / np.sqrt(k)))
            self.B = self.add_weight(shape=(self.r, d), initializer="zeros")
        def call(self, x): return self.base(x) + self.scale * (x @ self.A) @ self.B

    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 64)).astype("float32")
    base = tf.keras.layers.Dense(64, use_bias=False); base.build((None, 64))
    W_task = base.kernel.numpy() + 0.5 * rng.normal(size=(64, 2)) @ rng.normal(size=(2, 64))   # task needs a rank-2 change
    Y = X @ W_task
    layer = LoRADense(base, r=4); layer(X[:1])
    print("trainable:", sum(int(np.prod(v.shape)) for v in layer.trainable_variables), "of", 64 * 64 + 2 * 4 * 64)
    opt = tf.keras.optimizers.Adam(1e-2)
    for step in range(501):
        with tf.GradientTape() as t: loss = tf.reduce_mean((layer(X) - Y) ** 2)
        opt.apply_gradients(zip(t.gradient(loss, layer.trainable_variables), layer.trainable_variables))
        if step % 250 == 0: print(step, float(loss))
    # trainable: 512 of 4608 | 0 27.35 | 250 0.00048 | 500 0.0000126: a rank-4 update fits a rank-2 task change
    ```

The from-scratch, PEFT-library and TensorFlow tabs were run on CPU (the PEFT tab on a tiny randomly initialised GPT-2, checking that the merged LoRA model gives the same outputs). The PyTorch tab holds the LoRA, adapter and prompt modules from the script behind our comparison; the full script ran as described above, while this shortened tab was only syntax-checked.

## Exam-style questions

??? question "Q1. Estimate the GPU memory to fully fine-tune a 13B model with Adam in mixed precision, and to LoRA-tune it with 0.1% trainable parameters."
    Full: 16 bytes per parameter (fp16 weights 2 + fp16 gradients 2 + fp32 master copy 4 + Adam \(m, v\) 8) × 13B = **208 GB** plus activations. LoRA: frozen fp16 weights 2 × 13B = 26 GB; the 13M trainable parameters need 16 bytes each = 0.21 GB; activations remain. About **26–30 GB**: one 40 GB GPU instead of three 80 GB GPUs.

??? question "Q2. A 768 × 768 projection gets LoRA of rank r = 8. How many trainable parameters? What fraction is that? Do it for every Q and V projection of a 12-layer model."
    \(r(d_{\text{in}} + d_{\text{out}}) = 8 \times 1{,}536 = 12{,}288\), versus \(768^2 = 589{,}824\): **2.08%**. For Q and V in 12 layers: \(24 \times 12{,}288 = 294{,}912\) trainable parameters, about 0.27% of a 110M-parameter model.

??? question "Q3. Why is B initialised to zero and A randomly in LoRA? What would go wrong if both were zero?"
    With \(B = 0\), \(\Delta W = BA = 0\) at the start, so the adapted model equals the pre-trained one: training starts from the known-good function. \(A\) must be random: the gradients are \(\partial L/\partial B = (\partial L/\partial h)\,(Ax)^\top\) and \(\partial L/\partial A = B^\top (\partial L/\partial h)\, x^\top\). If both were zero, both gradients would be zero forever and nothing would train.

??? question "Q4. Explain the scale α/r in LoRA. With α = 16, how does the update scale change from r = 4 to r = 16?"
    \(h = W_0 x + \frac{\alpha}{r} BAx\). The factor keeps the update's size roughly stable when \(r\) changes, so the same learning rate works across ranks. \(\alpha/r = 4\) at \(r = 4\), \(1\) at \(r = 16\). In practice \(\alpha\) is set once (often \(2r\) or a fixed 16) and only \(r\) is tuned.

??? question "Q5. Why does LoRA add no inference latency while adapters do? When can't LoRA be merged?"
    After training, \(W = W_0 + \frac{\alpha}{r}BA\) is computed once and stored: the network has exactly the original shapes and cost. Adapters add new sequential layers (down-projection, non-linearity, up-projection) in every block, which cost time even if they are small, especially at batch size 1. LoRA is kept unmerged when one base model serves **many tasks** at once (swap \(BA\) per request) or when the base is quantized (QLoRA), where merging into 4-bit weights would lose precision.

??? question "Q6. Prompt tuning with 20 virtual tokens on a model with d = 4,096. How many trainable parameters? Prefix tuning with the same length in 32 layers?"
    Prompt tuning: \(20 \times 4{,}096 = 81{,}920\) (input embeddings only). Prefix tuning: a key and a value vector per virtual token per layer: \(2 \times 32 \times 20 \times 4{,}096 = 5{,}242{,}880\) (during training often produced by a reparameterisation MLP, discarded afterwards). Both are under 0.1% of a 7B model, but prefix tuning acts on every layer and is more expressive.

??? question "Q7. What is the intrinsic dimension of a fine-tuning problem, and how does it motivate LoRA?"
    Aghajanyan et al. (2021) fine-tuned with \(\theta = \theta_0 + P\, z\), where \(P\) is a fixed random projection and only the low-dimensional \(z\) is trained. The **intrinsic dimension** is the smallest size of \(z\) that reaches 90% of full fine-tuning performance; for RoBERTa on MRPC it was about 200 numbers, and larger pre-trained models had **smaller** intrinsic dimension. If the needed update lives in a tiny subspace, the weight change of each matrix should be low-rank: LoRA's hypothesis.

??? question "Q8. What three tricks does QLoRA add, and what memory does a 65B model need with it?"
    (1) **NF4**: 4-bit NormalFloat, whose 16 levels are quantiles of a normal distribution, matching the bell-shaped weight distribution. (2) **Double quantization**: the fp32 scale of each 64-weight block is itself quantized to 8 bits (in blocks of 256), cutting the overhead from 0.5 to about 0.127 bits per weight. (3) **Paged optimizers**: optimizer states move to CPU memory when the GPU runs out. Memory: \(65\text{B} \times (4 + 0.127)/8\) bytes ≈ **33.5 GB** for weights, plus the LoRA parameters and activations: under 48 GB, on one GPU.

??? question "Q9. Rank the methods by trainable parameters and by how much they change the model's computation. Which would you choose for (a) one task, small data, (b) 100 tasks served from one GPU?"
    By trainable parameters (typical): prompt tuning < LoRA (low \(r\)) ≈ prefix < adapters < full. By change to the computation at inference: LoRA (merged: none) < prompt tuning (longer input) < prefix < adapters (extra layers). (a) LoRA with a small rank: strong results, no latency, little overfitting. (b) LoRA kept **unmerged**, swapping each task's \(BA\) (a few MB each) on a shared base model; prompt tuning is also attractive because tasks can be mixed in one batch.

## Further learning

<a class="video-card" href="https://www.youtube.com/watch?v=SHY034_kMs0">
  <img src="https://img.youtube.com/vi/SHY034_kMs0/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
  <span class="video-card__body">
    <span class="video-card__title">LLMs | Parameter Efficient Fine-Tuning (PEFT) | Lec 14.1</span>
    <span class="video-card__meta">LCS2 IIT Delhi · YouTube</span>
    <span class="video-card__text">The lecture behind the slides: limits of ICL and full fine-tuning, prompt and prefix tuning, adapters, intrinsic dimension, LoRA and QLoRA. This post compares them on our small GPT.</span>
  </span>
</a>

## References

1. Course slides: *Large Language Models, Lecture 15: Parameter-Efficient Fine-Tuning* (K. Ghosh), adapted from LCS2, IIT Delhi, ELL881/AIL821.
2. N. Houlsby et al. (2019). *Parameter-Efficient Transfer Learning for NLP.* ICML (adapters).
3. B. Lester, R. Al-Rfou, N. Constant (2021). *The Power of Scale for Parameter-Efficient Prompt Tuning.* EMNLP.
4. X. L. Li, P. Liang (2021). *Prefix-Tuning: Optimizing Continuous Prompts for Generation.* ACL.
5. A. Aghajanyan, L. Zettlemoyer, S. Gupta (2021). *Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning.* ACL.
6. E. J. Hu et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR.
7. T. Dettmers, A. Pagnoni, A. Holtzman, L. Zettlemoyer (2023). *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS.
8. X. Liu et al. (2022). *P-Tuning v2: Prompt Tuning Can Be Comparable to Fine-tuning Universally Across Scales and Tasks.* ACL.
9. S. Min et al. (2022). *Rethinking the Role of Demonstrations: What Makes In-Context Learning Work?* EMNLP.
10. Hugging Face PEFT documentation: `LoraConfig`, `PromptTuningConfig`, `get_peft_model`.
