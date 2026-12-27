---
title: "NLP & Large Language Models"
kind: path
seo_title: "NLP & LLM Notes: Word2Vec, Transformers, BERT & GPT"
description: "In-depth NLP and large language model notes with maths, code and practice questions: from tokens and n-grams to Transformers, BERT, GPT and RLHF."
---

<p class="lead">From tokens and n-grams to search engines, Transformers and LLMs.</p>

<div class="path-progress"><div class="path-progress__bar" style="width:56%"></div></div>
<p class="path-progress__label">29 of 52 posts written</p>


## 1. Foundations: From Raw Text to Tokens {#foundations}

Models can't read characters. They need clean, consistent units (tokens) first.

<div class="post-list">
<a class="post-item" href="foundations/what-is-nlp/"><span class="post-item__title">What is NLP? Ambiguity, Layers &amp; Tasks</span><span class="pill pill--deep">In-depth</span></a>
<a class="post-item" href="foundations/text-normalization/"><span class="post-item__title">Text Normalization: Tokenization, Stemming &amp; Lemmatization</span><span class="pill pill--deep">In-depth</span></a>
<a class="post-item" href="foundations/subword-tokenization/"><span class="post-item__title">Subword Tokenization: BPE, WordPiece &amp; SentencePiece</span><span class="pill pill--deep">In-depth</span></a>
<a class="post-item" href="foundations/edit-distance/"><span class="post-item__title">Minimum Edit Distance</span><span class="pill pill--basic">Draft</span></a>
</div>

## 2. Statistical Language Models {#language-models}

Before neural networks, language was modelled by counting how often word sequences occur.

<div class="post-list">
<a class="post-item" href="language-models/ngram-language-models/"><span class="post-item__title">N-gram Language Models, Smoothing &amp; Perplexity</span><span class="pill pill--deep">In-depth</span></a>
</div>

## 3. Word Representations: Sparse to Dense {#embeddings}

To compare words and documents, turn them into vectors: first by counting, then by learning.

<div class="post-list">
<a class="post-item" href="embeddings/thesaurus-wordnet/"><span class="post-item__title">Thesaurus-based Meaning: WordNet &amp; Word Similarity</span><span class="pill pill--deep">In-depth</span></a>
<a class="post-item" href="embeddings/sparse-vectors/"><span class="post-item__title">Sparse Word Vectors: One-hot, BoW, TF-IDF, PPMI &amp; LSA</span><span class="pill pill--deep">In-depth</span></a>
<a class="post-item" href="embeddings/word2vec/"><span class="post-item__title">Word2Vec: Skip-gram, CBOW &amp; Negative Sampling</span><span class="pill pill--deep">In-depth</span></a>
<a class="post-item" href="embeddings/glove/"><span class="post-item__title">GloVe: Global Vectors from Co-occurrence Counts</span><span class="pill pill--deep">In-depth</span></a>
<div class="post-item post-item--planned"><span class="post-item__title">fastText: Subword Word Vectors</span><span class="pill pill--planned">Planned</span></div>
</div>

## 4. Linguistic Structure: Tagging & Parsing {#structure}

Words alone aren't enough. We need each word's role and how words group into phrases.

<div class="post-list">
<div class="post-item post-item--planned"><span class="post-item__title">POS Tagging: HMM, Viterbi &amp; CRF</span><span class="pill pill--planned">Planned</span></div>
<div class="post-item post-item--planned"><span class="post-item__title">Named Entity Recognition: BIO Tagging</span><span class="pill pill--planned">Planned</span></div>
<a class="post-item" href="structure/constituency-parsing/"><span class="post-item__title">Context-Free Grammars &amp; Constituency Parsing (CKY)</span><span class="pill pill--basic">Draft</span></a>
<div class="post-item post-item--planned"><span class="post-item__title">Dependency Parsing</span><span class="pill pill--planned">Planned</span></div>
</div>

## 5. Meaning in Context {#meaning}

Structure tells us how words connect. Semantics tells us what they mean.

<div class="post-list">
<a class="post-item" href="meaning/word-sense-disambiguation/"><span class="post-item__title">Semantics &amp; Word Sense Disambiguation</span><span class="pill pill--basic">Draft</span></a>
<div class="post-item post-item--planned"><span class="post-item__title">Semantic Role Labeling</span><span class="pill pill--planned">Planned</span></div>
<div class="post-item post-item--planned"><span class="post-item__title">Coreference Resolution</span><span class="pill pill--planned">Planned</span></div>
</div>

## 6. Sequence Models: RNNs to Attention {#sequence}

Fixed windows and static vectors ignore long context and word order. Recurrent models read the whole sequence.

<div class="post-list">
<a class="post-item" href="sequence/rnn/"><span class="post-item__title">Neural Language Models: Fixed-Window, RNNs &amp; BPTT</span><span class="pill pill--deep">In-depth</span></a>
<a class="post-item" href="sequence/lstm-gru/"><span class="post-item__title">LSTM, GRU, Deep &amp; Bidirectional RNNs</span><span class="pill pill--deep">In-depth</span></a>
<a class="post-item" href="sequence/seq2seq/"><span class="post-item__title">Seq2Seq: Encoder–Decoder, Teacher Forcing &amp; Beam Search</span><span class="pill pill--deep">In-depth</span></a>
<a class="post-item" href="sequence/attention/"><span class="post-item__title">Attention: Bahdanau &amp; Luong</span><span class="pill pill--deep">In-depth</span></a>
</div>

## 7. The Transformer {#transformers}

RNNs are sequential and slow. Attention alone can model sequences in parallel.

<div class="post-list">
<a class="post-item" href="transformers/self-attention/"><span class="post-item__title">Self-Attention: Queries, Keys, Values &amp; Scaled Dot-Product</span><span class="pill pill--deep">In-depth</span></a>
<a class="post-item" href="transformers/multihead-positional/"><span class="post-item__title">Multi-Head Attention &amp; Positional Encoding</span><span class="pill pill--deep">In-depth</span></a>
<a class="post-item" href="transformers/transformer/"><span class="post-item__title">Transformer Architecture: Encoder &amp; Decoder</span><span class="pill pill--deep">In-depth</span></a>
</div>

## 8. Pre-trained Language Models {#pretrained-lms}

Train one big model on raw text once, then reuse it for many tasks.

<div class="post-list">
<div class="post-item post-item--planned"><span class="post-item__title">Evolution of Language Models: N-grams to LLMs</span><span class="pill pill--planned">Planned</span></div>
<a class="post-item" href="pretrained-lms/bert/"><span class="post-item__title">Contextual Embeddings &amp; BERT: ELMo, Masked LM &amp; Fine-tuning</span><span class="pill pill--deep">In-depth</span></a>
<a class="post-item" href="pretrained-lms/gpt/"><span class="post-item__title">GPT: Causal LM Pre-training &amp; In-Context Learning</span><span class="pill pill--deep">In-depth</span></a>
<a class="post-item" href="pretrained-lms/decoding-strategies/"><span class="post-item__title">Decoding: Greedy, Beam Search, Temperature, Top-k &amp; Top-p</span><span class="pill pill--deep">In-depth</span></a>
<div class="post-item post-item--planned"><span class="post-item__title">Encoder-Decoder LMs: BART &amp; T5 (Text-to-Text)</span><span class="pill pill--planned">Planned</span></div>
<div class="post-item post-item--planned"><span class="post-item__title">Pre-training vs Fine-tuning</span><span class="pill pill--planned">Planned</span></div>
<a class="post-item" href="pretrained-lms/scaling-moe/"><span class="post-item__title">Scaling Laws &amp; Mixture of Experts</span><span class="pill pill--deep">In-depth</span></a>
<a class="post-item" href="pretrained-lms/efficient-attention/"><span class="post-item__title">Efficient Attention: KV Cache, MQA, GQA &amp; FlashAttention</span><span class="pill pill--deep">In-depth</span></a>
<div class="post-item post-item--planned"><span class="post-item__title">Small Language Models</span><span class="pill pill--planned">Planned</span></div>
</div>

## 9. Information Retrieval {#information-retrieval}

Finding the right documents is the oldest language task and the backbone of RAG.

<div class="post-list">
<div class="post-item post-item--planned"><span class="post-item__title">IR Systems: Boolean Retrieval &amp; the Inverted Index</span><span class="pill pill--planned">Planned</span></div>
<div class="post-item post-item--planned"><span class="post-item__title">Vector Space Model, TF-IDF Weighting &amp; Cosine Ranking</span><span class="pill pill--planned">Planned</span></div>
<div class="post-item post-item--planned"><span class="post-item__title">Evaluating IR: Precision, Recall, MAP &amp; nDCG</span><span class="pill pill--planned">Planned</span></div>
<div class="post-item post-item--planned"><span class="post-item__title">Probabilistic IR: BM25 &amp; Query-Likelihood Models</span><span class="pill pill--planned">Planned</span></div>
<div class="post-item post-item--planned"><span class="post-item__title">Web Search: Crawling, PageRank &amp; HITS</span><span class="pill pill--planned">Planned</span></div>
<div class="post-item post-item--planned"><span class="post-item__title">Query Expansion: Rocchio &amp; Pseudo-Relevance Feedback</span><span class="pill pill--planned">Planned</span></div>
<div class="post-item post-item--planned"><span class="post-item__title">Neural IR: DSSM, ColBERT &amp; BERT Rankers</span><span class="pill pill--planned">Planned</span></div>
<div class="post-item post-item--planned"><span class="post-item__title">Cross-lingual, Personalized &amp; Domain IR</span><span class="pill pill--planned">Planned</span></div>
</div>

## 10. Adapting LLMs {#adapting-llms}

A pre-trained LM only continues text. Adapting it makes it follow instructions, match human preferences and fit on cheap hardware.

<div class="post-list">
<a class="post-item" href="adapting-llms/instruction-tuning/"><span class="post-item__title">Instruction Tuning: FLAN, Self-Instruct &amp; LIMA</span><span class="pill pill--deep">In-depth</span></a>
<a class="post-item" href="adapting-llms/rlhf-dpo/"><span class="post-item__title">Aligning LLMs: Reward Models, RLHF (PPO) &amp; DPO</span><span class="pill pill--deep">In-depth</span></a>
<a class="post-item" href="adapting-llms/peft/"><span class="post-item__title">PEFT: Prompt Tuning, Adapters, LoRA &amp; QLoRA</span><span class="pill pill--deep">In-depth</span></a>
<a class="post-item" href="adapting-llms/model-compression/"><span class="post-item__title">Model Compression: Quantization, Pruning &amp; Distillation</span><span class="pill pill--deep">In-depth</span></a>
</div>

## 11. LLM Challenges & Frontiers {#llm-frontiers}

Powerful models can be biased, wrong or unsafe, and are hard to understand.

<div class="post-list">
<div class="post-item post-item--planned"><span class="post-item__title">Bias, Toxicity &amp; Hallucination</span><span class="pill pill--planned">Planned</span></div>
<div class="post-item post-item--planned"><span class="post-item__title">Interpretability of LLMs</span><span class="pill pill--planned">Planned</span></div>
<div class="post-item post-item--planned"><span class="post-item__title">Multimodal &amp; Long-Context LLMs</span><span class="pill pill--planned">Planned</span></div>
<a class="post-item" href="llm-frontiers/efficient-inference/"><span class="post-item__title">Efficient LLM Inference: PagedAttention, Speculative Decoding &amp; Batching</span><span class="pill pill--deep">In-depth</span></a>
<div class="post-item post-item--planned"><span class="post-item__title">Model Editing &amp; Self-Evolving LLMs</span><span class="pill pill--planned">Planned</span></div>
<div class="post-item post-item--planned"><span class="post-item__title">Ethics &amp; the Future of LLMs</span><span class="pill pill--planned">Planned</span></div>
</div>

## 12. Practice {#practice}

Practice questions across the NLP path.

<div class="post-list">
<a class="post-item" href="practice/practice-questions/"><span class="post-item__title">NLP Practice Questions</span><span class="pill pill--basic">Draft</span></a>
</div>
