"""Single source of truth for the four learning paths.

Edit PATHS / COURSES below, then run:   python tools/build_site.py

Regenerates:
  * the `nav:` block in mkdocs.yml (between "# >>> nav" and "# <<< nav")
  * docs/index.md                         home: the four paths
  * docs/<path>/index.md                  path page: chapters and posts
  * docs/syllabus.md                      course syllabus -> post map
  * `title` / `status` front matter of every written post

Rules
  * Topics are ordered by how the ideas EVOLVED.
  * Every topic is written ONCE. If several courses list it, the syllabus map points them all to it.
  * status: "deep" = in-depth · "basic" = early version · None = planned (no file yet)
  * limit: the drawback of this topic that the NEXT topic fixes (labels the arrows).
"""
import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"


def T(slug, title, status=None, limit=None):
    return (slug, title, status, limit)


PATHS = [
    {
        "key": "ml", "title": "ML Foundations", "icon": "∑",
        "tagline": "The maths, models and training ideas that every other path builds on.",
        "seo_title": "Machine Learning Foundations: Maths, Models & Training",
        "seo_desc": "Machine learning foundations in order: the maths, models and training ideas that computer vision, NLP and generative AI all build on.",
        "chapters": [
            {"key": "math-toolkit", "title": "Maths Toolkit",
             "why": "Every model is linear algebra plus probability plus optimisation.",
             "topics": [
                 T("linear-algebra", "Vectors, Matrices & Eigen-decomposition", None, "Need a decomposition that works for any matrix"),
                 T("svd", "Singular Value Decomposition (SVD)", None, "Need to reason about uncertainty, not just geometry"),
                 T("probability-mle", "Probability, MLE & KL Divergence", None, "Need a way to find the best parameters"),
                 T("gradient-descent", "Gradient Descent, SGD, Momentum & Adam"),
             ]},
            {"key": "ml-basics", "title": "Learning Paradigms",
             "why": "Before choosing a model, decide what kind of learning problem you have and how to judge success.",
             "topics": [
                 T("ml-paradigms", "AI, ML & DL: Supervised, Unsupervised & Reinforcement Learning", None, "Need to measure whether a model generalises"),
                 T("evaluation-bias-variance", "Model Evaluation, Bias–Variance & Regularization"),
             ]},
            {"key": "linear-models", "title": "Linear Models",
             "why": "The simplest models that learn from labelled data, and the basis of neural networks.",
             "topics": [
                 T("linear-regression", "Linear Regression & Loss Functions", None, "Outputs are unbounded; can't classify"),
                 T("logistic-regression", "Logistic & Softmax Regression", None, "Many boundaries fit; which is best? Only linear"),
                 T("svm", "Support Vector Machines & Kernels"),
             ]},
            {"key": "trees-ensembles", "title": "Trees & Ensembles",
             "why": "Non-linear, interpretable models that dominate tabular data.",
             "topics": [
                 T("decision-trees", "Decision Trees: Entropy, Gini & Pruning", None, "High variance: small data changes, different tree"),
                 T("random-forests", "Bagging & Random Forests", None, "Averaging reduces variance but not bias"),
                 T("gradient-boosting", "Boosting: AdaBoost, Gradient Boosting & XGBoost"),
             ]},
            {"key": "unsupervised", "title": "Unsupervised Learning",
             "why": "Most data has no labels. Find structure on your own.",
             "topics": [
                 T("clustering", "Clustering: k-Means, GMM & EM", None, "Clusters found, but data is still high-dimensional"),
                 T("dimensionality-reduction", "Dimensionality Reduction: PCA & t-SNE"),
             ]},
            {"key": "neural-networks", "title": "Neural Networks",
             "why": "Hand-designed features hit a ceiling. Learn the features too.",
             "topics": [
                 T("perceptron-mlp", "From Perceptron to Multi-Layer Networks", None, "How to train hidden layers?"),
                 T("backpropagation", "Backpropagation", None, "Deep stacks train badly: vanishing gradients, overfitting"),
                 T("training-deep-networks", "Training Deep Networks: Activations, Initialization, Dropout & Optimizers", None, "Activations drift between layers"),
                 T("normalization-layers", "Batch Norm vs Layer Norm"),
             ]},
            {"key": "reinforcement-learning", "title": "Reinforcement Learning",
             "why": "Some problems have no labels, only rewards for good actions.",
             "topics": [
                 T("rl-mdp", "RL Basics & Markov Decision Processes", None, "Need methods to compute the best policy"),
                 T("dp-monte-carlo", "Dynamic Programming, Value Iteration & Monte Carlo", None, "DP needs a model; MC waits for episode end"),
                 T("td-learning", "TD Learning: SARSA, Q-learning & Exploration", None, "Q-tables don't scale to large state spaces"),
                 T("dqn", "Deep Q-Networks", None, "Discrete actions only; unstable for language models"),
                 T("policy-gradients-ppo", "Policy Gradients & PPO"),
             ]},
        ],
    },
    {
        "key": "cv", "title": "Computer Vision", "icon": "◉",
        "tagline": "From pixels and CNNs to detection, vision transformers and image generation.",
        "seo_title": "Computer Vision Notes: CNNs, Detection & Vision Transformers",
        "seo_desc": "A computer vision learning path, ordered by how the ideas evolved: from pixels and CNNs to detection, vision transformers and image generation.",
        "chapters": [
            {"key": "image-basics", "title": "Images as Data",
             "why": "A picture is a grid of numbers. Classic vision hand-designed features from it.",
             "topics": [
                 T("pixels-to-features", "From Pixels to Features: Filters, Edges & Why CNNs"),
             ]},
            {"key": "cnn", "title": "Convolutional Neural Networks",
             "why": "Fully-connected networks ignore spatial structure and need too many weights.",
             "topics": [
                 T("cnn-basics", "Convolution, Pooling & Backprop in CNNs", None, "Deeper is better, but deep CNNs are hard to train"),
                 T("cnn-architectures", "CNN Architectures: VGG, Inception, ResNet & MobileNet", None, "Big models need big labelled datasets"),
                 T("transfer-learning", "Augmentation, Transfer Learning & Fine-tuning"),
             ]},
            {"key": "detection-segmentation", "title": "Detection & Segmentation",
             "why": "Classification says *what*. Detection and segmentation say *where*.",
             "topics": [
                 T("object-detection", "Object Detection: IoU, mAP, Sliding Windows to Faster R-CNN", None, "Two stages are slow"),
                 T("single-stage-detectors", "Single-Stage Detectors: YOLO & SSD", None, "Boxes are coarse; need pixel-level masks"),
                 T("segmentation", "Segmentation: FCN, SegNet, Dilated Conv, U-Net & Mask R-CNN", None, "Every task needs its own trained model"),
                 T("vision-transformers-sam", "Vision Transformers & Segment Anything (SAM)"),
             ]},
            {"key": "video", "title": "Video Understanding",
             "why": "Video adds time. Single-frame CNNs miss motion.",
             "topics": [
                 T("video-understanding", "Video Understanding with CNNs + RNNs"),
             ]},
            {"key": "self-supervised-vlm", "title": "Self-Supervised & Vision-Language Models",
             "why": "Labelled images are expensive; text paired with images is plentiful.",
             "topics": [
                 T("contrastive-learning", "Self-Supervised Learning: SimCLR & Contrastive Learning", None, "Learns visual features but not language"),
                 T("clip-vlm", "Vision-Language Models: CLIP & Image Captioning"),
             ]},
            {"key": "generative-models", "title": "Deep Generative Models",
             "why": "Discriminative models label data. Generative models create it.",
             "topics": [
                 T("generative-foundations", "Generative vs Discriminative: MLE, KL & Explicit vs Implicit Models", None, "Exact likelihoods are slow to sample"),
                 T("autoregressive-models", "Latent-Variable & Autoregressive Models: EM, PixelRNN, MADE", None, "Sequential, pixel-by-pixel sampling is slow"),
                 T("vae", "Variational Autoencoders: ELBO, Reparameterization, β-VAE", None, "Blurry samples"),
                 T("gan", "GANs: DCGAN, WGAN, WGAN-GP & StyleGAN", None, "Unstable training, mode collapse"),
                 T("normalizing-flows", "Normalizing Flows: RealNVP & Glow", None, "Invertibility limits architecture"),
                 T("diffusion-models", "Diffusion Models: DDPM, Guidance & Text-to-Image", None, "How do we compare generators?"),
                 T("generative-evaluation", "Evaluating Generative Models: FID, IS & Likelihood"),
             ]},
        ],
    },
    {
        "key": "nlp", "title": "NLP & Large Language Models", "icon": "¶",
        "tagline": "From tokens and n-grams to search engines, Transformers and LLMs.",
        "seo_title": "NLP & LLM Notes: Word2Vec, Transformers, BERT & GPT",
        "seo_desc": "In-depth NLP and large language model notes with maths, code and exam questions: from tokens and n-grams to Transformers, BERT, GPT and RLHF.",
        "chapters": [
            {"key": "foundations", "title": "Foundations: From Raw Text to Tokens",
             "why": "Models can't read characters. They need clean, consistent units (tokens) first.",
             "topics": [
                 T("what-is-nlp", "What is NLP? Ambiguity, Layers & Tasks", "deep", "Language has layers; the first one is turning text into units"),
                 T("text-normalization", "Text Normalization: Tokenization, Stemming & Lemmatization", "deep", "Word-level vocabularies stay open: new words are always unknown"),
                 T("subword-tokenization", "Subword Tokenization: BPE, WordPiece & SentencePiece", "deep", "Units exist, but we still can't compare strings"),
                 T("edit-distance", "Minimum Edit Distance", "basic"),
             ]},
            {"key": "language-models", "title": "Statistical Language Models",
             "why": "Before neural networks, language was modelled by counting how often word sequences occur.",
             "topics": [
                 T("ngram-language-models", "N-gram Language Models, Smoothing & Perplexity", "deep", "Counts can't tell that 'movie' and 'film' are similar"),
             ]},
            {"key": "embeddings", "title": "Word Representations: Sparse to Dense",
             "why": "To compare words and documents, turn them into vectors: first by counting, then by learning.",
             "topics": [
                 T("thesaurus-wordnet", "Thesaurus-based Meaning: WordNet & Word Similarity", "deep", "Hand-built and incomplete: learn meaning from text counts instead"),
                 T("sparse-vectors", "Sparse Word Vectors: One-hot, BoW, TF-IDF, PPMI & LSA", "deep", "Huge, sparse and static: learn dense vectors instead"),
                 T("word2vec", "Word2Vec: Skip-gram, CBOW & Negative Sampling", "deep", "Uses only local windows, ignores global counts"),
                 T("glove", "GloVe: Global Vectors from Co-occurrence Counts", "deep", "Whole words only: no vector for unseen or misspelt words"),
                 T("fasttext", "fastText: Subword Word Vectors", None, "Still one static vector per word, whatever the context"),
             ]},
            {"key": "structure", "title": "Linguistic Structure: Tagging & Parsing",
             "why": "Words alone aren't enough. We need each word's role and how words group into phrases.",
             "topics": [
                 T("pos-tagging", "POS Tagging: HMM, Viterbi & CRF", None, "Tags each word, but not multi-word entities"),
                 T("named-entity-recognition", "Named Entity Recognition: BIO Tagging", None, "Flat labels miss the sentence's tree structure"),
                 T("constituency-parsing", "Context-Free Grammars & Constituency Parsing (CKY)", "basic", "Phrase trees don't directly show who-did-what-to-whom"),
                 T("dependency-parsing", "Dependency Parsing"),
             ]},
            {"key": "meaning", "title": "Meaning in Context",
             "why": "Structure tells us how words connect. Semantics tells us what they mean.",
             "topics": [
                 T("word-sense-disambiguation", "Semantics & Word Sense Disambiguation", "basic", "Knows word senses, but not the roles in the event"),
                 T("semantic-role-labeling", "Semantic Role Labeling", None, "Works within one sentence; misses references across sentences"),
                 T("coreference-resolution", "Coreference Resolution"),
             ]},
            {"key": "sequence", "title": "Sequence Models: RNNs to Attention",
             "why": "Fixed windows and static vectors ignore long context and word order. Recurrent models read the whole sequence.",
             "topics": [
                 T("rnn", "Neural Language Models: Fixed-Window, RNNs & BPTT", "deep", "Vanishing gradients: forgets long-range context"),
                 T("lstm-gru", "LSTM, GRU, Deep & Bidirectional RNNs", "deep", "One fixed vector must hold the whole input sentence"),
                 T("seq2seq", "Seq2Seq: Encoder–Decoder, Teacher Forcing & Beam Search", "deep", "One fixed context vector forgets long inputs"),
                 T("attention", "Attention: Bahdanau & Luong", "deep", "Still an RNN underneath: sequential and slow to train"),
             ]},
            {"key": "transformers", "title": "The Transformer",
             "why": "RNNs are sequential and slow. Attention alone can model sequences in parallel.",
             "topics": [
                 T("self-attention", "Self-Attention: Queries, Keys, Values & Scaled Dot-Product", "deep", "One attention pattern; no notion of order"),
                 T("multihead-positional", "Multi-Head Attention & Positional Encoding", "deep", "Pieces exist; need a full trainable architecture"),
                 T("transformer", "Transformer Architecture: Encoder & Decoder", "deep", "One model per task, trained from scratch"),
             ]},
            {"key": "pretrained-lms", "title": "Pre-trained Language Models",
             "why": "Train one big model on raw text once, then reuse it for many tasks.",
             "topics": [
                 T("evolution-of-language-models", "Evolution of Language Models: N-grams to LLMs", None, "Recap; next: the three Transformer families"),
                 T("bert", "Contextual Embeddings & BERT: ELMo, Masked LM & Fine-tuning", "deep", "Great at understanding, can't generate text"),
                 T("gpt", "GPT: Causal LM Pre-training & In-Context Learning", "deep", "Generation needs a decoding strategy"),
                 T("decoding-strategies", "Decoding: Greedy, Beam Search, Temperature, Top-k & Top-p", "deep", "Encoders understand, decoders generate: combine both"),
                 T("bart-t5", "Encoder-Decoder LMs: BART & T5 (Text-to-Text)", None, "How to train and adapt them well?"),
                 T("pretraining-finetuning", "Pre-training vs Fine-tuning", None, "Bigger is better, but how much bigger?"),
                 T("scaling-moe", "Scaling Laws & Mixture of Experts", "deep", "Long contexts make attention memory the bottleneck"),
                 T("efficient-attention", "Efficient Attention: KV Cache, MQA, GQA & FlashAttention", "deep", "Big models don't fit small devices"),
                 T("small-language-models", "Small Language Models"),
             ]},
            {"key": "information-retrieval", "title": "Information Retrieval",
             "why": "Finding the right documents is the oldest language task and the backbone of RAG.",
             "topics": [
                 T("ir-boolean-index", "IR Systems: Boolean Retrieval & the Inverted Index", None, "Boolean matches can't be ranked"),
                 T("vector-space-ranking", "Vector Space Model, TF-IDF Weighting & Cosine Ranking", None, "Need to measure ranking quality"),
                 T("ir-evaluation", "Evaluating IR: Precision, Recall, MAP & nDCG", None, "TF-IDF weights are heuristic"),
                 T("bm25-language-models", "Probabilistic IR: BM25 & Query-Likelihood Models", None, "Text scores ignore which pages are trusted"),
                 T("pagerank-hits", "Web Search: Crawling, PageRank & HITS", None, "Queries are short and miss synonyms"),
                 T("relevance-feedback", "Query Expansion: Rocchio & Pseudo-Relevance Feedback", None, "Still exact word matching"),
                 T("neural-ir", "Neural IR: DSSM, ColBERT & BERT Rankers", None, "Beyond English and generic web search"),
                 T("ir-applications", "Cross-lingual, Personalized & Domain IR"),
             ]},
            {"key": "adapting-llms", "title": "Adapting LLMs",
             "why": "A pre-trained LM only continues text. Adapting it makes it follow instructions, match human preferences and fit on cheap hardware.",
             "topics": [
                 T("instruction-tuning", "Instruction Tuning: FLAN, Self-Instruct & LIMA", "deep", "Imitating demonstrations doesn't teach what humans prefer"),
                 T("rlhf-dpo", "Aligning LLMs: Reward Models, RLHF (PPO) & DPO", "deep", "Updating every weight is too expensive"),
                 T("peft", "PEFT: Prompt Tuning, Adapters, LoRA & QLoRA", "deep", "Fine-tuned models are still too big to serve cheaply"),
                 T("model-compression", "Model Compression: Quantization, Pruning & Distillation", "deep"),
             ]},
            {"key": "llm-frontiers", "title": "LLM Challenges & Frontiers",
             "why": "Powerful models can be biased, wrong or unsafe, and are hard to understand.",
             "topics": [
                 T("alignment-safety", "Bias, Toxicity & Hallucination", None, "Aligned behaviour, but why does the model do it?"),
                 T("interpretability", "Interpretability of LLMs", None, "Text-only and short context limit what models can do"),
                 T("multimodal-long-context", "Multimodal & Long-Context LLMs", None, "Knowledge goes stale; inference is costly"),
                 T("efficient-inference", "Efficient LLM Inference: PagedAttention, Speculative Decoding & Batching", "deep", "Fast models still hold stale knowledge"),
                 T("editing-self-evolving", "Model Editing & Self-Evolving LLMs", None, "Technology is ahead of the rules"),
                 T("ethics-future", "Ethics & the Future of LLMs"),
             ]},
            {"key": "practice", "title": "Practice",
             "why": "Exam-style questions across the NLP path.",
             "topics": [
                 T("practice-questions", "NLP Practice Questions", "basic"),
             ]},
        ],
    },
    {
        "key": "genai-apps", "title": "GenAI Apps: Build & Deploy", "icon": "⚙",
        "tagline": "Using generative models in real products: prompting, RAG, agents, evaluation and deployment.",
        "seo_title": "Build GenAI Apps: Prompting, RAG, Agents & Evaluation",
        "seo_desc": "How to use generative AI models in real products: a learning path through prompting, RAG, agents, evaluation and deployment.",
        "chapters": [
            {"key": "genai-overview", "title": "The Generative AI Landscape",
             "why": "Know what generative models can do, and which tool fits which job, before building.",
             "topics": [
                 T("what-is-genai", "What Makes Generative AI Different: Evolution & Capabilities", None, "Knowing models isn't knowing how to use them"),
                 T("genai-tools", "Tools for Text, Image, Audio, Video & Code Generation"),
             ]},
            {"key": "prompt-engineering", "title": "Prompt Engineering",
             "why": "The cheapest way to steer a model is to change what you ask it.",
             "topics": [
                 T("prompt-basics", "Prompt Elements, Structure & Model Controls", "deep", "One generic prompt fails on specific tasks"),
                 T("prompting-for-tasks", "Prompting for Tasks: Summarization, QA, Classification, Code & Role-play", "deep", "Hard reasoning still fails in one shot"),
                 T("advanced-prompting", "Few-shot, Chain-of-Thought, Self-Consistency, PAL & ReAct", "deep", "Prompts can be attacked"),
                 T("prompt-security", "Prompt Injection, Leaking & Jailbreaking", "deep"),
             ]},
            {"key": "rag", "title": "Retrieval-Augmented Generation",
             "why": "Models don't know recent or private facts, and they hallucinate. Give them documents.",
             "topics": [
                 T("embeddings-vector-stores", "Embedding Models & Vector Stores (FAISS, Chroma)", None, "Similar vectors aren't always the right passages"),
                 T("rag-pipeline", "RAG Pipeline: Chunking, Indexing & Re-ranking", None, "Some answers need live APIs, not documents"),
                 T("tool-augmentation", "Tool & API Augmentation"),
             ]},
            {"key": "orchestration-agents", "title": "Orchestration & Agents",
             "why": "Real tasks need several steps, tools and memory, not one model call.",
             "topics": [
                 T("langchain-langgraph", "LangChain & LangGraph: Chains, Tools & Memory", None, "Fixed chains can't plan or adapt"),
                 T("ai-agents", "AI Agents: Planning, Memory & Tool Use", None, "One agent can't do every role well"),
                 T("multi-agent-systems", "Multi-Agent Systems: CrewAI, Roles & MCP"),
             ]},
            {"key": "multimedia-apps", "title": "Image & Multimedia Apps",
             "why": "Generative models also create images, audio and video.",
             "topics": [
                 T("multimedia-generation", "Image & Multimedia Generation Apps: Stable Diffusion, Style Transfer & Cross-modal"),
             ]},
            {"key": "evaluation-deployment", "title": "Evaluation, Guardrails & Deployment",
             "why": "A demo isn't a product. It must be measured, made safe and served at scale.",
             "topics": [
                 T("llm-app-evaluation", "Evaluating LLM Apps: Fluency, Relevance & Hallucination", None, "Measuring problems doesn't prevent them"),
                 T("guardrails-structured-outputs", "Guardrails & Structured Outputs", None, "Safe outputs still need to reach users reliably"),
                 T("deployment-scaling", "Deploying GenAI: APIs, Web & Mobile Integration, Scaling & Cost", None, "Scale magnifies harm"),
                 T("responsible-genai", "Ethics, Safety & Bias in Deployment"),
             ]},
            {"key": "projects", "title": "Projects",
             "why": "Put it all together.",
             "topics": [
                 T("case-studies", "Case Studies: Report Generator, Content Assistant & Q&A Bot"),
             ]},
        ],
    },
]

# course -> list of (unit, [(syllabus item, [path/chapter/slug, ...]), ...]).  Empty list = syllabus not provided.
COURSES = {
    "Machine Learning Paradigms": [],
    "Introduction to Generative AI": [
        ("Unit 1 — Overview of AI and Generative AI", [
            ("AI, ML, DL; supervised, unsupervised & reinforcement learning", ["ml/ml-basics/ml-paradigms"]),
            ("Neural network as an AI model", ["ml/neural-networks/perceptron-mlp"]),
            ("Why GenAI; capabilities; how it differs; evolution", ["genai-apps/genai-overview/what-is-genai"]),
        ]),
        ("Unit 2 — Tools and Models", [
            ("GANs, VAEs, diffusion models", ["cv/generative-models/gan", "cv/generative-models/vae", "cv/generative-models/diffusion-models"]),
            ("Introduction to LLMs", ["nlp/pretrained-lms/gpt"]),
            ("Tools for text, image, audio, video & code", ["genai-apps/genai-overview/genai-tools"]),
            ("Basics of prompt engineering", ["genai-apps/prompt-engineering/prompt-basics"]),
        ]),
        ("Unit 3 — Applications", [
            ("Real-world applications; conversational AI & chatbots", ["genai-apps/projects/case-studies"]),
            ("Creativity: image, music & video", ["genai-apps/multimedia-apps/multimedia-generation"]),
            ("Code generation & automation", ["genai-apps/genai-overview/genai-tools"]),
        ]),
    ],
    "Deep Learning": [
        ("Neural networks", [
            ("Neurons, learning laws, feedforward/feedback nets, backpropagation", ["ml/neural-networks/perceptron-mlp", "ml/neural-networks/backpropagation"]),
            ("Deep feedforward nets, greedy layer-wise training", ["ml/neural-networks/training-deep-networks"]),
        ]),
        ("CNNs", [
            ("CNN modules, training, feature extractor & classifier", ["cv/cnn/cnn-basics", "cv/cnn/cnn-architectures"]),
        ]),
        ("Sequence models", [
            ("RNN, LSTM, GRU", ["nlp/sequence/rnn", "nlp/sequence/lstm-gru"]),
            ("Seq2seq, attention, Transformers", ["nlp/sequence/seq2seq", "nlp/sequence/attention", "nlp/transformers/transformer"]),
        ]),
        ("Generative models", [
            ("Generative vs discriminative; VAE; GAN", ["cv/generative-models/generative-foundations", "cv/generative-models/vae", "cv/generative-models/gan"]),
            ("Generative pre-trained transformer (GPT)", ["nlp/pretrained-lms/gpt"]),
        ]),
    ],
    "Reinforcement Learning": [
        ("1 — Introduction", [
            ("RL vs supervised/unsupervised; agent, environment, reward; MDPs", ["ml/reinforcement-learning/rl-mdp"]),
        ]),
        ("2 — Classical RL", [
            ("Dynamic programming, value iteration, Monte Carlo", ["ml/reinforcement-learning/dp-monte-carlo"]),
            ("TD learning: SARSA, Q-learning; ε-greedy & softmax exploration", ["ml/reinforcement-learning/td-learning"]),
        ]),
        ("3 — Deep RL", [
            ("Deep Q-Networks; exploration; stability & sample efficiency", ["ml/reinforcement-learning/dqn"]),
        ]),
    ],
    "Introduction to Speech and NLP (text units)": [
        ("Unit 1 — Lexical Processing", [
            ("What is NLP", ["nlp/foundations/what-is-nlp"]),
            ("Tokenization, stemming, lemmatization", ["nlp/foundations/text-normalization"]),
            ("N-grams, Word2Vec, GloVe", ["nlp/language-models/ngram-language-models", "nlp/embeddings/word2vec", "nlp/embeddings/glove"]),
        ]),
        ("Unit 2 — Syntactic Processing", [
            ("POS tagging and NER", ["nlp/structure/pos-tagging", "nlp/structure/named-entity-recognition"]),
            ("CFGs and constituency parsing", ["nlp/structure/constituency-parsing"]),
            ("Dependency parsing", ["nlp/structure/dependency-parsing"]),
        ]),
        ("Unit 3 — Semantic Processing", [
            ("Word sense disambiguation", ["nlp/meaning/word-sense-disambiguation", "nlp/embeddings/thesaurus-wordnet"]),
            ("Semantic role labeling", ["nlp/meaning/semantic-role-labeling"]),
            ("Coreference resolution", ["nlp/meaning/coreference-resolution"]),
        ]),
    ],
    "Information Retrieval": [
        ("Module 1 — Classical IR", [
            ("IR components; Boolean model; inverted index", ["nlp/information-retrieval/ir-boolean-index"]),
            ("Vector space model, TF-IDF, cosine ranking", ["nlp/information-retrieval/vector-space-ranking", "nlp/embeddings/sparse-vectors"]),
            ("Evaluation of IR systems", ["nlp/information-retrieval/ir-evaluation"]),
        ]),
        ("Module 2 — Probabilistic IR", [("BM25, language models, query likelihood", ["nlp/information-retrieval/bm25-language-models"])]),
        ("Module 3 — Web Search", [("Crawling, indexing, PageRank, HITS", ["nlp/information-retrieval/pagerank-hits"])]),
        ("Module 4 — Query Expansion", [("Rocchio, pseudo-relevance feedback", ["nlp/information-retrieval/relevance-feedback"])]),
        ("Module 5 — Neural IR", [("Embeddings in IR; DSSM, ColBERT, BERT retrieval", ["nlp/information-retrieval/neural-ir"])]),
        ("Module 6 — Trends", [("Cross-lingual, personalized, legal/medical/scholarly IR", ["nlp/information-retrieval/ir-applications"])]),
    ],
    "Large Language Models": [
        ("Unit 1 — Foundations", [
            ("History & evolution of LMs", ["nlp/pretrained-lms/evolution-of-language-models", "nlp/language-models/ngram-language-models"]),
            ("Word embeddings; neural LMs", ["nlp/embeddings/thesaurus-wordnet", "nlp/embeddings/word2vec", "nlp/sequence/rnn"]),
            ("Self-attention; encoder-decoder; encoder stack", ["nlp/transformers/self-attention", "nlp/transformers/transformer"]),
            ("Position encoding; batch & layer normalization", ["nlp/transformers/multihead-positional", "nlp/transformers/transformer", "ml/neural-networks/normalization-layers"]),
            ("Teacher forcing; masked attention", ["nlp/sequence/seq2seq", "nlp/transformers/transformer"]),
        ]),
        ("Unit 2 — Architectures", [
            ("GPT; pre-training vs fine-tuning", ["nlp/pretrained-lms/gpt", "nlp/pretrained-lms/pretraining-finetuning"]),
            ("Decoding: greedy, beam, top-k, top-p", ["nlp/pretrained-lms/decoding-strategies"]),
            ("BERT and its applications", ["nlp/pretrained-lms/bert"]),
            ("BPE, WordPiece, SentencePiece", ["nlp/foundations/subword-tokenization"]),
            ("Small language models", ["nlp/pretrained-lms/small-language-models"]),
        ]),
        ("Unit 3 — Advanced Architectures & Adaptation", [
            ("BART, T5, text-to-text, zero-shot", ["nlp/pretrained-lms/bart-t5"]),
            ("Pre-training strategies: ELMo, encoder/decoder/encoder-decoder pre-training", ["nlp/pretrained-lms/bert", "nlp/pretrained-lms/gpt", "nlp/pretrained-lms/bart-t5"]),
            ("Advanced attention: KV cache, sliding window, MQA, GQA, FlashAttention", ["nlp/pretrained-lms/efficient-attention"]),
            ("Mixture of Experts; scaling laws", ["nlp/pretrained-lms/scaling-moe"]),
            ("Pre-training causal LMs; in-context learning", ["nlp/pretrained-lms/gpt"]),
            ("Instruction tuning: Self-Instruct, Evol-Instruct, LIMA", ["nlp/adapting-llms/instruction-tuning"]),
            ("Alignment: reward models, RLHF with PPO, DPO", ["nlp/adapting-llms/rlhf-dpo"]),
            ("PEFT: prompt/prefix tuning, adapters, LoRA, QLoRA", ["nlp/adapting-llms/peft"]),
            ("Quantization, pruning & distillation", ["nlp/adapting-llms/model-compression"]),
            ("Retrieval & tool augmentation", ["genai-apps/rag/rag-pipeline", "genai-apps/rag/tool-augmentation"]),
            ("Prompt engineering, chains, memory, agents", ["genai-apps/prompt-engineering/prompt-basics", "genai-apps/orchestration-agents/langchain-langgraph", "genai-apps/orchestration-agents/ai-agents"]),
        ]),
        ("Unit 4 — Practice & Future", [
            ("Bias, toxicity, hallucination, alignment", ["nlp/llm-frontiers/alignment-safety", "nlp/adapting-llms/rlhf-dpo"]),
            ("Interpreting LLMs", ["nlp/llm-frontiers/interpretability"]),
            ("Multimodal, vision-language, long-context", ["nlp/llm-frontiers/multimodal-long-context", "cv/self-supervised-vlm/clip-vlm"]),
            ("Model editing, self-evolving LLMs", ["nlp/llm-frontiers/editing-self-evolving"]),
            ("Efficient decoding: PagedAttention, speculative decoding, Medusa, continuous batching", ["nlp/llm-frontiers/efficient-inference"]),
            ("Ethics & future", ["nlp/llm-frontiers/ethics-future"]),
        ]),
    ],
    "Prompt Engineering": [
        ("1–2 — Introduction, Elements & Structure", [
            ("Motivation; temperature & top-p; instruction, context, input, output format", ["genai-apps/prompt-engineering/prompt-basics", "nlp/pretrained-lms/decoding-strategies"]),
        ]),
        ("3 — Prompting for Tasks", [
            ("Summarization, QA, classification, code, reasoning, role-play", ["genai-apps/prompt-engineering/prompting-for-tasks"]),
            ("Settings per task (temperature, top-p, top-k); evaluating outputs (F1, pass@k, LLM-as-judge)", ["genai-apps/prompt-engineering/prompting-for-tasks", "nlp/pretrained-lms/decoding-strategies"]),
        ]),
        ("4 — Advanced Techniques", [("Zero/few-shot, CoT, knowledge-augmented, self-consistency, PAL, ReAct", ["genai-apps/prompt-engineering/advanced-prompting"])]),
        ("5 — Safety and Risks", [("Prompt injection, leaking, jailbreaking, mitigation", ["genai-apps/prompt-engineering/prompt-security"])]),
    ],
    "Generative AI Applications": [
        ("1 — Advanced Text Generation", [
            ("Language models, attention, Transformers; GPT-1/2/3", ["nlp/pretrained-lms/gpt", "nlp/transformers/transformer"]),
            ("SFT and RLHF (how ChatGPT was trained)", ["nlp/adapting-llms/instruction-tuning", "nlp/adapting-llms/rlhf-dpo"]),
            ("Prompting: zero/few-shot, CoT, meta prompting, self-consistency, ART, Reflexion", ["genai-apps/prompt-engineering/prompt-basics", "genai-apps/prompt-engineering/advanced-prompting"]),
            ("Retrieval-augmented generation", ["genai-apps/rag/rag-pipeline"]),
            ("Training LLMs: pre-training, continued pre-training, instruction & task fine-tuning", ["nlp/pretrained-lms/gpt", "nlp/adapting-llms/instruction-tuning", "nlp/adapting-llms/peft"]),
            ("Fine-tuning LLMs for domains: LoRA, QLoRA, 4-bit quantization", ["nlp/adapting-llms/peft", "nlp/adapting-llms/model-compression"]),
            ("Prompt chaining for complex tasks", ["genai-apps/orchestration-agents/langchain-langgraph"]),
            ("Case studies: reports, creative writing, summarization; LLM-corrected medical transcripts, explainable stock forecasting", ["genai-apps/projects/case-studies"]),
        ]),
        ("2 — Image & Multimedia Synthesis", [
            ("GANs and diffusion for image creation & editing", ["cv/generative-models/diffusion-models", "genai-apps/multimedia-apps/multimedia-generation"]),
            ("Style transfer; audio, video & cross-modal generation", ["genai-apps/multimedia-apps/multimedia-generation"]),
        ]),
        ("3 — Deployment and Integration", [
            ("Web & mobile integration; scalability & performance", ["genai-apps/evaluation-deployment/deployment-scaling"]),
            ("Ethics, safety & bias in deployment", ["genai-apps/evaluation-deployment/responsible-genai"]),
        ]),
        ("4 — Labs & Project", [("Content assistant, image generator, creative app", ["genai-apps/projects/case-studies"])]),
    ],
    "Agentic AI": [
        ("Units I–II — LangChain / LangGraph", [
            ("Chains, tools, agents, memory", ["genai-apps/orchestration-agents/langchain-langgraph"]),
            ("External APIs; retrieval chains", ["genai-apps/rag/tool-augmentation"]),
        ]),
        ("Unit III — RAG", [
            ("Vector stores (FAISS, Chroma); embedding models", ["genai-apps/rag/embeddings-vector-stores"]),
            ("Chunking, indexing, re-ranking", ["genai-apps/rag/rag-pipeline"]),
        ]),
        ("Unit IV — Agents", [
            ("Agent roles, planning", ["genai-apps/orchestration-agents/ai-agents"]),
            ("Multi-agent collaboration: CrewAI, MCP", ["genai-apps/orchestration-agents/multi-agent-systems"]),
        ]),
        ("Unit V — Evaluation & Guardrails", [
            ("Fluency, relevance, hallucination metrics", ["genai-apps/evaluation-deployment/llm-app-evaluation"]),
            ("Guardrails, structured outputs", ["genai-apps/evaluation-deployment/guardrails-structured-outputs"]),
        ]),
    ],
    "Introduction to Computer Vision": [
        ("Foundations of Neural Networks", [
            ("FFNs, activations, cost functions, backprop, SGD variants, regularization", ["ml/neural-networks/perceptron-mlp", "ml/neural-networks/backpropagation", "ml/neural-networks/training-deep-networks", "ml/math-toolkit/gradient-descent"]),
        ]),
        ("CNNs for Classification", [
            ("Convolution, pooling, backprop in CNNs", ["cv/cnn/cnn-basics"]),
            ("VGG, Inception-V3, ResNet-50, MobileNet", ["cv/cnn/cnn-architectures"]),
            ("Augmentation, transfer learning, fine-tuning", ["cv/cnn/transfer-learning"]),
        ]),
        ("CNNs for Detection & Segmentation", [
            ("IoU, mAP; sliding windows; Fast/Faster R-CNN", ["cv/detection-segmentation/object-detection"]),
            ("YOLO, SSD", ["cv/detection-segmentation/single-stage-detectors"]),
            ("FCN, SegNet, dilated conv, U-Net, Mask R-CNN", ["cv/detection-segmentation/segmentation"]),
        ]),
        ("RNNs for Vision", [("RNN, LSTM; video understanding", ["cv/video/video-understanding", "nlp/sequence/lstm-gru"])]),
    ],
    "Deep Computer Vision": [
        ("CNNs & Transformers for Detection/Segmentation", [
            ("Detection & segmentation models", ["cv/detection-segmentation/object-detection", "cv/detection-segmentation/segmentation"]),
            ("Segment Anything, prompt-based & zero-shot segmentation", ["cv/detection-segmentation/vision-transformers-sam"]),
            ("Image captioning", ["cv/self-supervised-vlm/clip-vlm"]),
        ]),
        ("Diffusion Models", [("DDPM, classifier & classifier-free guidance, text-conditioned diffusion", ["cv/generative-models/diffusion-models"])]),
        ("Vision-Language Models", [
            ("SimCLR, contrastive learning", ["cv/self-supervised-vlm/contrastive-learning"]),
            ("CLIP", ["cv/self-supervised-vlm/clip-vlm"]),
        ]),
    ],
    "Generative Modelling": [
        ("Module 1 — Foundations", [("Explicit vs implicit models; MLE; KL divergence", ["cv/generative-models/generative-foundations", "ml/math-toolkit/probability-mle"])]),
        ("Module 2 — Latent & Autoregressive", [("EM, Gaussian mixtures, PixelRNN, MADE", ["cv/generative-models/autoregressive-models", "ml/unsupervised/clustering"])]),
        ("Modules 3–4 — VAEs", [("Variational inference, ELBO, reparameterization; β-VAE, conditional VAE", ["cv/generative-models/vae"])]),
        ("Module 5 — GANs", [("DCGAN, WGAN, WGAN-GP, StyleGAN", ["cv/generative-models/gan"])]),
        ("Module 6 — Flows, Diffusion & Evaluation", [
            ("RealNVP, Glow", ["cv/generative-models/normalizing-flows"]),
            ("DDPM, denoising score matching", ["cv/generative-models/diffusion-models"]),
            ("FID, IS, likelihood", ["cv/generative-models/generative-evaluation"]),
        ]),
    ],
}

STATUS_LABEL = {"deep": "In-depth", "basic": "Draft", None: "Planned"}


# ----------------------------------------------------------------------------------------------
def all_topics():
    for pi, p in enumerate(PATHS, 1):
        for ci, ch in enumerate(p["chapters"], 1):
            for slug, title, status, limit in ch["topics"]:
                yield p, pi, ch, ci, slug, title, status, limit


def index():
    return {f"{p['key']}/{ch['key']}/{slug}": (title, status, p, ch, ci)
            for p, pi, ch, ci, slug, title, status, limit in all_topics()}


def pill(status):
    return f'<span class="pill pill--{status or "planned"}">{STATUS_LABEL[status]}</span>'


def post_list(items, base):
    """items: (slug, title, status). base: relative path prefix to the chapter folder."""
    out = ['<div class="post-list">']
    for slug, title, status in items:
        t = html.escape(title)
        if status:
            out.append(f'<a class="post-item" href="{base}{slug}/"><span class="post-item__title">{t}</span>{pill(status)}</a>')
        else:
            out.append(f'<div class="post-item post-item--planned"><span class="post-item__title">{t}</span>{pill(None)}</div>')
    out.append("</div>")
    return "\n".join(out)


def progress(topics):
    w = sum(1 for t in topics if t[2])
    return w, len(topics)


def mermaid_chain(items, link_prefix=""):
    lines = ["```mermaid", "flowchart TD"]
    for i, (key, label, written, limit) in enumerate(items):
        lines.append(f'    N{i}["{label}"]')
        if written:
            lines.append(f'    click N{i} "{link_prefix}{key}/"')
    for i in range(len(items) - 1):
        lim = items[i][3]
        lines.append(f'    N{i} -- "{lim}" --> N{i+1}' if lim else f"    N{i} --> N{i+1}")
    planned = [f"N{i}" for i, it in enumerate(items) if not it[2]]
    lines.append("    classDef planned stroke-dasharray: 5 5,opacity:0.65")
    if planned:
        lines.append(f"    class {','.join(planned)} planned")
    lines.append("```")
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------
def write_chapter_pages():
    for p in PATHS:
        chs = p["chapters"]
        for ci, ch in enumerate(chs, 1):
            d = DOCS / p["key"] / ch["key"]
            d.mkdir(parents=True, exist_ok=True)
            items = [(s, t.split(":")[0].replace('"', "'"), st, lim) for s, t, st, lim in ch["topics"]]
            out = [f'---\ntitle: "{ci}. {ch["title"]}"\nkind: chapter\n---\n',
                   f'<p class="lead">{html.escape(ch["why"]).replace("*", "")}</p>\n']
            if len(items) > 1:
                out += ["## How the ideas evolved\n",
                        "Each arrow names the **drawback** that the next idea fixes. Dashed boxes are planned posts.\n",
                        ""]
            out += ["## Posts\n", post_list([(s, t, st) for s, t, st, _ in ch["topics"]], ""), ""]
            if ci < len(chs):
                nxt = chs[ci]
                out.append(f'\n**Next chapter →** [{ci+1}. {nxt["title"]}](../{nxt["key"]}/index.md)')
            (d / "index.md").write_text("\n".join(out) + "\n", encoding="utf-8")


def write_path_pages():
    for pi, p in enumerate(PATHS, 1):
        d = DOCS / p["key"]
        d.mkdir(exist_ok=True)
        topics = [t for ch in p["chapters"] for t in ch["topics"]]
        w, n = progress(topics)
        items = [(ch["key"], f'{ci}. {ch["title"].split(":")[0]}', True, None) for ci, ch in enumerate(p["chapters"], 1)]
        out = [f'---\ntitle: "{p["title"]}"\nkind: path\nseo_title: "{p["seo_title"]}"\ndescription: "{p["seo_desc"]}"\n---\n',
               f'<p class="lead">{html.escape(p["tagline"])}</p>\n',
               f'<div class="path-progress"><div class="path-progress__bar" style="width:{100*w/n:.0f}%"></div></div>',
               f'<p class="path-progress__label">{w} of {n} posts written</p>\n',
               ""]
        for ci, ch in enumerate(p["chapters"], 1):
            out.append(f'## {ci}. {ch["title"]} {{#{ch["key"]}}}\n')
            out.append(f'{ch["why"]}\n')
            out.append(post_list([(s, t, st) for s, t, st, _ in ch["topics"]], f'{ch["key"]}/'))
            out.append("")
        (d / "index.md").write_text("\n".join(out), encoding="utf-8")


def write_home():
    out = ['---\ntitle: "The Gradient Notebook"\nkind: home\ndescription: "In-depth machine learning, NLP, LLM and generative AI notes with maths, worked numbers, code and exam-style questions, ordered by how the ideas evolved."\n---\n',
           '<p class="lead">In-depth notes for the M.Tech in Data Science & AI, organised into four learning paths. '
           "Topics are ordered by how the ideas evolved, and every post answers four questions: "
           "<b>why</b> it's needed, <b>how</b> it works, <b>where it fails</b>, and <b>what came next</b>.</p>\n",
           '<div class="path-grid">']
    for pi, p in enumerate(PATHS, 1):
        topics = [t for ch in p["chapters"] for t in ch["topics"]]
        w, n = progress(topics)
        out.append(
            f'<a class="path-card" href="{p["key"]}/">'
            f'<span class="path-card__num">Path {pi}</span>'
            f'<span class="path-card__title">{html.escape(p["title"])}</span>'
            f'<span class="path-card__text">{html.escape(p["tagline"])}</span>'
            f'<span class="path-card__meta">{len(p["chapters"])} chapters · {w}/{n} posts written</span>'
            f'<span class="path-progress"><span class="path-progress__bar" style="width:{100*w/n:.0f}%"></span></span>'
            f"</a>")
    out += ["</div>\n", "## How the paths connect\n",
            "```mermaid", "flowchart LR",
            '    ML["1. ML Foundations<br/>maths · models · neural nets · RL"]',
            '    CV["2. Computer Vision<br/>CNNs · detection · ViT · diffusion"]',
            '    NLP["3. NLP & LLMs<br/>tokens · IR · Transformers · LLMs"]',
            '    APP["4. GenAI Apps<br/>prompting · RAG · agents · deployment"]',
            "    ML --> CV", "    ML --> NLP", "    CV --> APP", "    NLP --> APP",
            '    click ML "ml/"', '    click CV "cv/"', '    click NLP "nlp/"', '    click APP "genai-apps/"',
            "```", "",
            "Following a course? The [syllabus map](syllabus.md) shows where each syllabus item is covered.", ""]
    (DOCS / "index.md").write_text("\n".join(out), encoding="utf-8")


def write_syllabus():
    idx = index()
    out = ['---\ntitle: "Syllabus Map"\nkind: page\nseo_title: "ML, NLP & GenAI Syllabus Map for the M.Tech in Data Science & AI"\ndescription: "Find the post for each course topic: a syllabus map for M.Tech Data Science & AI subjects, from machine learning and deep learning to NLP and generative AI."\n---\n',
           '<p class="lead">Where each course topic is covered. A topic shared by several courses is written once, '
           "in the path where it fits the evolution best.</p>\n"]
    for course, units in COURSES.items():
        out.append(f"## {course}\n")
        if not units:
            out.append("!!! info \"Syllabus not provided yet\"\n    Its topics are covered by the [ML Foundations](ml/index.md) path. "
                       "The detailed mapping will be added once the syllabus is available.\n")
            continue
        for unit, items in units:
            out += [f"### {unit}\n", "| Syllabus item | Covered in |", "|---|---|"]
            for item, refs in items:
                cells = []
                for r in refs:
                    if r not in idx:
                        raise SystemExit(f"Unknown topic in COURSES: {r}")
                    title, status, p, ch, ci = idx[r]
                    name = f"[{title}]({r}.md)" if status else title
                    cells.append(f'{name} {pill(status)}<br><small>{p["title"]} › {ch["title"].split(":")[0]}</small>')
                out.append(f"| {item} | {'<br>'.join(cells)} |")
            out.append("")
    (DOCS / "syllabus.md").write_text("\n".join(out), encoding="utf-8")


def update_posts():
    for p, pi, ch, ci, slug, title, status, limit in all_topics():
        f = DOCS / p["key"] / ch["key"] / f"{slug}.md"
        if not status:
            continue
        if not f.exists():
            raise SystemExit(f"Missing file for written topic: {f}")
        s = f.read_text(encoding="utf-8")
        body = re.sub(r"\A---\n.*?\n---\n\n?", "", s, flags=re.S)
        fm = re.match(r"\A---\n(.*?)\n---\n", s, flags=re.S)
        extra = "".join(l + "\n" for l in fm.group(1).splitlines()
                        if not l.startswith(("title:", "status:"))) if fm else ""
        if "description:" not in extra:
            print(f"Note: no description (search snippet) in {f.relative_to(ROOT)}")
        f.write_text(f'---\ntitle: "{title.replace(chr(34), chr(92) + chr(34))}"\nstatus: {status}\n{extra}---\n\n{body}', encoding="utf-8")


def write_nav():
    lines = ["nav:", "  - Home: index.md"]
    for pi, p in enumerate(PATHS, 1):
        lines.append(f'  - "{p["title"]}":')
        lines.append(f'      - {p["key"]}/index.md')
        for ci, ch in enumerate(p["chapters"], 1):
            written = [(slug, title) for slug, title, status, _ in ch["topics"] if status]
            if not written:
                continue                                  # chapters with no posts yet stay off the menu
            lines.append(f'      - "{ci}. {ch["title"].split(":")[0]}":')
            for slug, title in written:
                lines.append(f'          - "{title}": {p["key"]}/{ch["key"]}/{slug}.md')
    lines.append("  - Syllabus Map: syllabus.md")
    cfg = ROOT / "mkdocs.yml"
    s = cfg.read_text(encoding="utf-8")
    s = re.sub(r"# >>> nav\n.*?# <<< nav\n", "# >>> nav\n" + "\n".join(lines) + "\n# <<< nav\n", s, flags=re.S)
    cfg.write_text(s, encoding="utf-8")


if __name__ == "__main__":
    update_posts()
    write_path_pages()
    write_home()
    write_syllabus()
    write_nav()
    tops = list(all_topics())
    print(f"{len(PATHS)} paths, {sum(len(p['chapters']) for p in PATHS)} chapters, "
          f"{len(tops)} topics, {sum(1 for t in tops if t[6])} written")
