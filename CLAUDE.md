# Writing guide for The Gradient Notebook

Every chat thread that writes, rewrites or reviews a post for this site follows this guide, so all posts read as one consistent blog. The reference posts are the "In-depth" ones:

- `docs/nlp/language-models/ngram-language-models.md` (best overall example)
- `docs/nlp/embeddings/word2vec.md`
- `docs/nlp/embeddings/sparse-vectors.md`
- `docs/nlp/foundations/text-normalization.md`

Read at least one of them before writing. When this guide and those posts disagree, the posts win.

## 1. Who the site is for

- **Reader:** an M.Tech (Data Science & AI) student preparing for exams and interviews. Depth is M.Tech level: definitions, derivations, worked numbers, complexity, exam questions. (The very first "grade 8" style was rejected as too basic.)
- **Owner:** Sourav. No author bio anywhere; the footer has only an email and GitHub icon. No dates, no Archive page.

## 2. Site structure (do not change without asking)

- MkDocs Material, restyled after Hugo PaperMod / lilianweng.github.io: one centred column, Table of Contents box at the top, sticky TOC on the left on wide screens, dash "progress rail" on the right.
- **Four learning paths:** ML Foundations (`docs/ml/`), Computer Vision (`docs/cv/`), NLP & LLMs (`docs/nlp/`), GenAI Apps: Build & Deploy (`docs/genai-apps/`).
- Chapters are ordered by **how the ideas evolved**, not by course or unit. Chapters are only nav headings: there are **no chapter index pages**.
- **Each topic is written once.** If several courses cover it, `docs/syllabus.md` (Syllabus Map) points them all to the one post.
- Speech processing is **out of scope**.
- `tools/build_site.py` is the single source of truth for paths, chapters, topics, status and the course map. Never hand-edit the generated files (`docs/index.md`, `docs/<path>/index.md`, `docs/syllabus.md`, the `nav:` block in `mkdocs.yml`, post `title`/`status` front matter).

## 3. Adding or upgrading a post

1. Find the topic in `PATHS` in `tools/build_site.py` (slug, title, `limit` = the drawback the next topic fixes). If it is missing, add it in evolution order and suggest where it fits.
2. Start from `templates/post-template.md`; save as `docs/<path>/<chapter>/<slug>.md`; figures go in `docs/<path>/<chapter>/img/`.
3. Set the topic's status to `"deep"` (finished) or `"basic"` (draft) in `build_site.py`.
4. Run `python tools/build_site.py`, then `mkdocs build` (must finish with no errors or warnings about missing files).
5. Deliver the post `.md`, any new figures, and a fresh zip of the whole `ai-ml-notes/` folder. Also update the copy in project files.

## 4. Shape of every post

Each post answers four questions: **why is it needed → how does it work → where does it fail (drawback) → what came next**.

1. Front matter (`title`, `status`), then a 1–3 sentence intro saying what it is and where it sits in the evolution, often with a short bullet list of what the post builds.
2. `!!! abstract "Syllabus"` box: course + unit it covers, and **Prerequisites**.
3. Optional `!!! info "The experiments on this page"` box describing the data used.
4. A motivating opener (history or the problem), then "Why do we need …?"
5. A mermaid `flowchart LR` of how the ideas evolved, each arrow labelled with the drawback the next idea fixed.
6. Numbered `##` sections, one per method, in evolution order. For each method:
   - If a post groups its methods into parts, write each part as `## Part N — … { .part }` (bigger heading, bold in the TOCs) and its numbered sections as `###`, so the TOC nests sections under their part. Posts without parts keep numbered sections at `##`.
   - `!!! question "Why needed?"`
   - core idea → formal definition → LaTeX maths
   - `!!! example` worked example with real numbers
   - figure or diagram
   - `!!! failure "Drawback"` then `!!! success "What came next"` (link to the next post)
7. Heavy material (derivations, proofs, long hand calculations, gradients) goes in **collapsed** `??? note` / `??? example` boxes so the main story reads quickly.
8. `## Code` in content tabs: `=== "From scratch"` (NumPy), a library tab (scikit-learn / NLTK / gensim / Hugging Face, whichever fits), `=== "PyTorch"`, `=== "TensorFlow"`.
9. `## Exam-style questions`: 7–10 `??? question "Qn. …"` items with full worked answers, several numeric.
10. `## Further learning`: a **video card** for each YouTube source (see §7).
11. `## References`: numbered list: textbook chapters (Jurafsky & Martin SLP3 etc.), original papers, course slides, library docs.

## 5. Writing style

- **Diagrams, tables and figures over prose.** If a paragraph can be a flowchart or table, make it one.
- Short sentences, plain English, bold the key term on first use. Explain *why* a reader needs each section before the details (e.g. why vocabulary laws matter before stating them).
- **Highlight every definition.** Wrap the defining sentence (the one that says what a term *is*) in `<span class="def">…</span>`, e.g. `<span class="def">**Perplexity** is the inverse probability of the test set, normalized by its length \(N\)</span>:`. Markdown and inline maths work inside the span. Keep the span inside one sentence/line, with balanced `**` and `\( \)`; leave a trailing colon before display maths outside it. Don't highlight inside tables, headings, code or exam answers. The style (marker-pen background, light and dark mode) is `.md-typeset .def` in `docs/stylesheets/extra.css`.
- **Keep interesting side stories as small "additional knowledge" notes.** Anecdotes, history and memorable stories that are not needed for the main argument (e.g. "a Kaggle user dropped the residual connections and the model never converged") are worth keeping, but not in the main text. Write them as their own paragraph with `{ .aside }` on a line of its own right after the text (no blank line); the CSS (`.md-typeset p.aside` in `extra.css`) sets it in small, muted text and adds a leading `*` so readers see it is extra. Don't cut such stories when shortening a post; move them into an aside. Never attribute them to a video or lecture (§5 rule above still applies).
- **Tables are centred** on every page by global CSS in `extra.css` (main text and call-out boxes). Write ordinary Markdown tables; no extra markup needed.
- **Collapse the thought process, keep the core.** A section that shows how one *might arrive* at a method (brainstorming, "designing X from first principles", a chain of rejected attempts such as integer → normalised → binary → one sine → many sines for positional encoding) goes in a collapsed `??? note "… (the thought process, optional)"` box. In the main flow, keep a short summary of what it establishes (e.g. a requirements table) so the post reads fully without opening the box. Use bold run-in labels, not headings, inside the box. Exception: derivations Sourav asked to be in the main text stay there (e.g. the \(\sqrt{d_k}\) derivation in Self-Attention, the RNN/BPTT derivations).
- **One running example** through the whole post where possible (e.g. one small corpus used for every vector type).
- **Every number must come from actually running code** (train real small models, e.g. on text8 / Wikipedia samples). Report honest results, including surprising ones (e.g. *queen* came second, not first).
- **No narrator-style attributions to video, lecture or slide sources in the text.** Don't write "CampusX lists the three challenges…", "The LCS2 lecture asks…", "the slides' example", "as shown in the video". Present the idea or example directly ("Three challenges remain:", "An example:", "A worked example:"). Sources are credited only in `## Further learning` (video cards) and `## References`. Papers may still be named in the text (e.g. "Vaswani et al. (2017) found…"), and the Syllabus box may still name course units and lecture numbers. When correcting a source's mistake, write it as a neutral "Common mistake" note ("X is sometimes quoted as…; the paper says…") and list the correction in the reply to Sourav.
- When sources disagree, show both views and say so, without naming the video or lecture (e.g. "Two rules of thumb:").
- Correct mistakes in the source notes and tell Sourav what was corrected.
- Show the working in tables of calculations (e.g. `608 / 927 = 0.66`), and include the totals the reader needs to check them.

## 6. Maths, diagrams and figures

- LaTeX via MathJax: display `\[ … \]`, inline `\( … \)`. Check that all maths renders.
- Flowcharts and pipelines: mermaid fenced blocks.
- Mermaid node colours: Material forces its own label colour, so `style X color:…` is ignored. To highlight a node, set the fill with `style` **and** wrap the label in a span: dark fill `style C fill:#3c5ac8` + `C["<span style='color:#fff'>label</span>"]`; light fill `style B fill:#dfe6fb,color:#1f1f1f` + `B["<span style='color:#1f1f1f'>label</span>"]`. Otherwise text is unreadable (dark on dark blue in light mode, light on pale blue in dark mode).
- Data figures: SVG made with matplotlib from real computations, in `img/`, embedded as
  ```
  <figure markdown="span">
    ![alt](img/name.svg){ width="680" }
    <figcaption>What it shows and why it matters.</figcaption>
  </figure>
  ```
- Prefer a clear diagram (SVG) to a big worked table when explaining a forward pass or pipeline.
- **Lecture slide figures as well (Sourav, 2026-12-18).** Keep making our own SVGs, *and* add the matching figure from the lecture slides (LCS2 IIT Delhi / the LLM course decks) next to them, so readers recognise what they saw in the video lectures. Crop just the figure from the slide (no title bar or footer), save as WebP in `img/slides/` named `l<lecture>-<topic>.webp`, and place it right after our SVG for the same idea, or at the end of that section before the Drawback box. Pick slides with a real diagram, table or plot; skip text-only slides. Embed as:
  ```
  <figure markdown="span" class="slide-fig">
    ![alt](img/slides/l10-sliding-window.webp){ width="640" loading=lazy }
    <figcaption><span class="slide-tag">Lecture slide</span> What it shows. <span class="slide-src">LLM Lecture 10, slide 9 (K. Ghosh, adapted from LCS2, IIT Delhi)</span></figcaption>
  </figure>
  ```
  For decks from the LCS2 course site (<https://lcs2-iitd.github.io/ELL881-AIL821-2401/lectures/>), the credit reads `LCS2 Lecture 6.1, slide 21 (Tanmoy Chakraborty, ELL881/AIL821, IIT Delhi)`. For Sourav's course decks (LLM 9–16, K. Ghosh), use the deck's own lecture number, in captions and in the Syllabus box and References too (Sourav, 2026-12-18).
  The caption credits the slide (this is the one place a source is named next to a figure); the `.slide-fig` CSS gives it a white card in dark mode. If a slide figure is copied from a paper, say so in the caption (e.g. "figure from Rafailov et al., 2023").
- Must look right in light and dark mode.

## 7. Turning sources into posts

- **Handwritten notes / scans:** transcribe, fill gaps, reorder into evolution order, correct errors (list the corrections).
- **YouTube lectures:** Sourav usually pastes the transcript (transcripts can't be fetched here). Follow the lecture's teaching order and its examples, then extend with what the lecture leaves out, but never attribute them to the lecture in the text (see §5). Fetch the video's real title and channel for the card. "Review of the video" means a **preview card** at the end, not a written review:
  ```
  <a class="video-card" href="https://www.youtube.com/watch?v=ID">
    <img src="https://img.youtube.com/vi/ID/hqdefault.jpg" alt="Video thumbnail" loading="lazy">
    <span class="video-card__body">
      <span class="video-card__title">Exact video title</span>
      <span class="video-card__meta">Channel · YouTube</span>
      <span class="video-card__text">One or two lines on what it covers and how this post relates.</span>
    </span>
  </a>
  ```
- Write each video card as its own paragraph, one after another. `docs/javascripts/video-row.js` turns consecutive cards into one horizontal row with arrows, so no extra markup is needed.
- **Course syllabi:** map every syllabus item to a post in `COURSES` in `build_site.py`.

## 8. Checks before delivering

- `mkdocs build` passes; all LaTeX renders; mermaid diagrams render.
- From-scratch and library code tabs are run and work. Say plainly which tabs were not run (PyTorch/TensorFlow often can't be installed).
- Reply with a short summary: what changed, key real numbers, what was tested and what wasn't.

## 9. Publishing

Repo: `sghoshpzs/the-gradient-notebook`, live at <https://sghoshpzs.github.io/the-gradient-notebook/>. Pushing to `main` triggers `.github/workflows/deploy.yml` (`mkdocs build --strict`, then `tools/make_pdfs.mjs` makes one PDF per post, then `ghp-import` to `gh-pages`). Ask Sourav before pushing. The build must pass `mkdocs build --strict`.

Every post automatically gets the clap / share / PDF toolbar and giscus comments (`overrides/partials/post-actions.html`, `post-end.html`, `docs/javascripts/post-actions.js`); nothing to add in the Markdown. Settings are under `extra.claps` and `extra.giscus` in `mkdocs.yml`.
