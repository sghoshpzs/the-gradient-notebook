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

Every push to `main` runs `.github/workflows/deploy.yml`: `mkdocs build --strict`, then `tools/make_pdfs.mjs` (one PDF per post, rendered in headless Chromium), then `ghp-import` pushes `site/` to the `gh-pages` branch. GitHub Pages serves that branch (Settings → Pages → *Deploy from a branch*, `gh-pages` / root).

## Claps, share, PDF and comments

Every post (not index pages) gets a toolbar under the title and again at the end, then a comments section.

| Feature | How it works | Setting (`mkdocs.yml` → `extra`) |
|---|---|---|
| Clap | Anonymous counter in a free Cloudflare Worker (`tools/claps-worker/`); up to 10 claps per reader per post; no cookies | `claps.api` (empty = hidden) |
| Share | Phone share sheet; on desktop a menu: copy link, X, LinkedIn, WhatsApp, email. No third-party scripts | none |
| PDF | Links to `<slug>.pdf` made in CI; falls back to the browser's print dialog (print stylesheet opens collapsed boxes and shows every code tab) | none |
| Comments | [giscus](https://giscus.app): GitHub Discussions, readers sign in with GitHub | `giscus.category_id` (empty = hidden) |

Make PDFs locally: `mkdocs build && node tools/make_pdfs.mjs site` (needs Playwright with Chromium).

## Install as an app (PWA)

The site is a progressive web app. Readers can install it from the browser ("Install app" / "Add to Home Screen") and read any post they have opened before while offline.

- `docs/manifest.webmanifest`: app name, colours and icons (`docs/assets/pwa/`).
- `docs/sw.js`: service worker. Pages are network-first (always fresh online, cached copy offline); CSS, JS, images and the MathJax/mermaid CDN files are cached and refreshed in the background. PDFs, claps and comments are never cached. Unsaved pages fall back to `docs/offline.html`, which lists the posts saved on the device.
- `hooks/pwa.py` stamps a build id into `site/sw.js`, so every deploy gets fresh caches and old ones are deleted.
- Head tags and the service-worker registration are in `overrides/main.html`.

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
overrides/                            # Layout (post header, TOC box, header menu, toolbar, comments)
docs/javascripts/toc.js               # Left sticky TOC + right dash rail
docs/javascripts/post-actions.js      # Clap, share, PDF buttons; giscus theme
tools/make_pdfs.mjs                   # One PDF per post (run in CI)
tools/claps-worker/                   # Clap counter (Cloudflare Worker) + setup steps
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
