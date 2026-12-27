---
title: "The Gradient Notebook"
kind: home
description: "In-depth machine learning, NLP, LLM and generative AI notes with maths, worked numbers, code and exam-style questions, ordered by how the ideas evolved."
---

<p class="lead">In-depth notes for the M.Tech in Data Science & AI, organised into four learning paths. Topics are ordered by how the ideas evolved, and every post answers four questions: <b>why</b> it's needed, <b>how</b> it works, <b>where it fails</b>, and <b>what came next</b>.</p>

<div class="path-grid">
<a class="path-card" href="ml/"><span class="path-card__num">Path 1</span><span class="path-card__title">ML Foundations</span><span class="path-card__text">The maths, models and training ideas that every other path builds on.</span><span class="path-card__meta">7 chapters · 0/23 posts written</span><span class="path-progress"><span class="path-progress__bar" style="width:0%"></span></span></a>
<a class="path-card" href="cv/"><span class="path-card__num">Path 2</span><span class="path-card__title">Computer Vision</span><span class="path-card__text">From pixels and CNNs to detection, vision transformers and image generation.</span><span class="path-card__meta">6 chapters · 0/18 posts written</span><span class="path-progress"><span class="path-progress__bar" style="width:0%"></span></span></a>
<a class="path-card" href="nlp/"><span class="path-card__num">Path 3</span><span class="path-card__title">NLP &amp; Large Language Models</span><span class="path-card__text">From tokens and n-grams to search engines, Transformers and LLMs.</span><span class="path-card__meta">12 chapters · 29/52 posts written</span><span class="path-progress"><span class="path-progress__bar" style="width:56%"></span></span></a>
<a class="path-card" href="genai-apps/"><span class="path-card__num">Path 4</span><span class="path-card__title">GenAI Apps: Build &amp; Deploy</span><span class="path-card__text">Using generative models in real products: prompting, RAG, agents, evaluation and deployment.</span><span class="path-card__meta">7 chapters · 4/18 posts written</span><span class="path-progress"><span class="path-progress__bar" style="width:22%"></span></span></a>
</div>

## How the paths connect

```mermaid
flowchart LR
    ML["1. ML Foundations<br/>maths · models · neural nets · RL"]
    CV["2. Computer Vision<br/>CNNs · detection · ViT · diffusion"]
    NLP["3. NLP & LLMs<br/>tokens · IR · Transformers · LLMs"]
    APP["4. GenAI Apps<br/>prompting · RAG · agents · deployment"]
    ML --> CV
    ML --> NLP
    CV --> APP
    NLP --> APP
    click ML "ml/"
    click CV "cv/"
    click NLP "nlp/"
    click APP "genai-apps/"
```

Following a course? The [syllabus map](syllabus.md) shows where each syllabus item is covered.
