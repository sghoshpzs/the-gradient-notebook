# The Gradient Notebook

In-depth notes for the M.Tech in Data Science & AI, organised into **four learning paths**: ML Foundations, Computer Vision, NLP & LLMs, and GenAI Apps (build & deploy). Topics are ordered by **how the ideas evolved**. Each topic is written once, even if several courses list it, and every post answers four questions: why it's needed, how it works, where it fails, and what came next.

Built with MkDocs Material, restyled after Hugo PaperMod (the theme behind lilianweng.github.io): one centred column, a Table of Contents box at the top, a sticky contents list on the left, and a dash "progress rail" on the right.

Live site: <https://sghoshpzs.github.io/the-gradient-notebook/>

## Run locally

```bash
pip install -r requirements.txt
mkdocs serve          # open http://127.0.0.1:8000
```

## Publish to GitHub Pages

Every push to `main` runs `.github/workflows/deploy.yml`, which builds the site with `mkdocs gh-deploy` and pushes it to the `gh-pages` branch. GitHub Pages serves that branch (Settings → Pages → *Deploy from a branch*, `gh-pages` / root).

## Structure

```
docs/
├── index.md                          # Home: the four path cards            (generated)
├── syllabus.md                       # Course syllabus → post map            (generated)
├── <path>/index.md                   # Path page: chapters + posts           (generated)
├── <path>/<chapter>/index.md         # Chapter page: evolution chain + posts (generated)
├── <path>/<chapter>/<post>.md        # Posts
└── <path>/<chapter>/img/             # Figures
paths: ml/  cv/  nlp/  genai-apps/
overrides/                            # Layout (post header, TOC box, header menu)
docs/javascripts/toc.js               # Left sticky TOC + right dash rail
docs/stylesheets/extra.css            # PaperMod-style look, status pills, path cards
hooks/reading_time.py                 # "Estimated reading time"
tools/build_site.py                   # PATHS + COURSES: single source of truth
templates/post-template.md            # Start new posts from this
```

## Adding or upgrading a post

1. Copy `templates/post-template.md` to `docs/<path>/<chapter>/<slug>.md`.
2. In `tools/build_site.py`, set that topic's status to `"deep"` or `"basic"`. Topics with status `None` are planned and have no file yet.
3. Run `python tools/build_site.py`. It regenerates the home page, chapter pages, syllabus map, nav and post titles.
4. Run `mkdocs serve` to preview.

Each topic entry also has a `limit`: the drawback that the next topic fixes. It labels the arrows in the chapter's evolution diagram.
