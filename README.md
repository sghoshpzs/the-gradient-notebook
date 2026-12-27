# The Gradient Notebook

**[Read the blog](https://sghoshpzs.github.io/the-gradient-notebook/)** · [Contribute](#contributing) · [Test locally](#test-locally)

## About this blog

The Gradient Notebook is a free learning blog for the M.Tech in Data Science & AI, useful for exams and interviews. It goes to M.Tech depth: definitions, derivations, worked numbers, code and exam-style questions with full answers.

| Path | What it covers |
|---|---|
| **ML Foundations** | The machine learning basics the other paths build on |
| **Computer Vision** | Models that work with images |
| **NLP & LLMs** | From text processing and n-grams to Transformers and large language models |
| **GenAI Apps** | Building and deploying applications on top of LLMs |

Topics are ordered by **how the ideas evolved**. Each one is written once, even if several courses list it, and every post answers four questions: **why** it's needed, **how** it works, **where it fails**, and **what came next**.

The blog is still growing. Topics marked *Planned* on the site haven't been written yet.

## Contributing

Corrections, clearer explanations, better diagrams and new posts are all welcome.

| You want to | Do this |
|---|---|
| Ask a question about a post | Comment at the end of that post |
| Report a mistake or a broken link | [Open an issue](https://github.com/sghoshpzs/the-gradient-notebook/issues) with the post's link, what's wrong and, if you can, a source |
| Fix something small | Open a pull request |
| Write or rewrite a post | Open an issue first, so we can agree the topic and where it fits |

To open a pull request:

1. Fork the repo and create a branch: `git checkout -b fix-softmax-example`
2. Make your change. Posts are Markdown files in `docs/<path>/<chapter>/`. For a new post, follow [Adding or upgrading a post](#adding-or-upgrading-a-post).
3. [Test it locally](#test-locally). The strict build must pass.
4. Open a pull request against `main` that says what changed and why.

Before you open it, check that:

- [ ] numbers come from code you ran, and calculations show their working
- [ ] papers, books and docs you used are listed under *References*
- [ ] text and diagrams are your own, or their licence allows reuse and you credit the source
- [ ] maths renders, and diagrams are readable in light and dark mode

[CLAUDE.md](CLAUDE.md) has the full writing guide: post structure, style, maths and figure rules.

**Don't edit generated content by hand**, because the script overwrites it: `docs/index.md`, `docs/<path>/index.md`, `docs/syllabus.md`, the `nav:` block in `mkdocs.yml`, and the `title` and `status` lines at the top of posts.

## Test locally

You need Git and Python 3.10 or newer.

```bash
git clone https://github.com/sghoshpzs/the-gradient-notebook.git
cd the-gradient-notebook
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
mkdocs serve
```

Open <http://127.0.0.1:8000/the-gradient-notebook/>. The page reloads when you save a post. After changing `overrides/` or `hooks/`, stop the server with Ctrl+C and start it again.

Then run the same check as the live site. It must finish without errors or warnings:

```bash
mkdocs build --strict
```

> [!NOTE]
> In local preview, claps aren't sent to the counter, but **comments are real**: anything you post appears publicly in this repo's Discussions.

If a style change doesn't show up, hard-refresh the page (Ctrl+F5, or Cmd+Shift+R on a Mac). The offline copy is turned off in local preview.

## Install as an app

The Gradient Notebook is a progressive web app: it can be installed, and pages you have opened can be read offline.

| Device | How to install |
|---|---|
| Android (Chrome) | Menu → **Add to Home screen** or **Install app** |
| iPhone / iPad (Safari) | Share → **Add to Home Screen** |
| Computer (Chrome, Edge) | Install icon in the address bar |

It's built from `docs/manifest.webmanifest`, `docs/sw.js` (offline copy), `docs/offline.html` and `docs/assets/pwa/` (icons). Local preview at `127.0.0.1` turns the offline copy off.

## Search engines

- Each post has a `description` (110–160 characters) at the top of its file. It's the text under the title in search results. `build_site.py` prints a note if one is missing.
- Page titles, link previews, structured data and the sitemap are built automatically (`overrides/main.html`, `hooks/seo.py`).
- Search titles and descriptions of the path pages are `seo_title` and `seo_desc` in `tools/build_site.py`.

To register the site with Google:

1. In [Search Console](https://search.google.com/search-console), add the **URL prefix** `https://sghoshpzs.github.io/the-gradient-notebook/` and choose **HTML tag**.
2. Copy only the `content="..."` value into `extra.search_verification.google` in `mkdocs.yml`, then publish.
3. Click **Verify**, then submit `sitemap.xml` under **Sitemaps**.

## Publish to GitHub Pages

Every push to `main` runs `.github/workflows/deploy.yml`: `mkdocs build --strict`, then `tools/make_pdfs.mjs` (one PDF per post, rendered in headless Chromium), then `ghp-import` pushes `site/` to the `gh-pages` branch. GitHub Pages serves that branch (Settings → Pages → *Deploy from a branch*, `gh-pages` / root).

## Claps, share, PDF and comments

Every post (not index pages) gets a toolbar under the title and again at the end, then a comments section.

| Feature | How it works | Setting (`mkdocs.yml` → `extra`) |
|---|---|---|
| Clap | Anonymous counter in a free Cloudflare Worker (`tools/claps-worker/`); up to 10 claps per reader per post; no cookies | `claps.api` (empty = hidden) |
| Share | Phone share sheet; on desktop a menu: copy link, X, LinkedIn, WhatsApp, email. No third-party scripts | none |
| PDF | Links to `<slug>.pdf` made in CI; falls back to the browser's print dialog. Both use the "PDF / print" styles in `extra.css`: linked header, open contents box, every code tab shown, diagrams kept on one page | none |
| Comments | [giscus](https://giscus.app): GitHub Discussions (Announcements category), readers sign in with GitHub. The icon in the toolbar shows the number of comments | `giscus.category_id` (empty = hidden) |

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
docs/javascripts/post-actions.js      # Clap, comments, share, PDF buttons
docs/javascripts/zoom.js              # Enlarge / zoom button on diagrams and figures
tools/make_pdfs.mjs                   # One PDF per post (run in CI)
tools/claps-worker/                   # Clap counter (Cloudflare Worker) + setup steps
docs/stylesheets/extra.css            # PaperMod-style look, status pills, path cards
hooks/reading_time.py                 # "Estimated reading time"
hooks/seo.py                          # Page descriptions, sitemap dates
tools/build_site.py                   # PATHS + COURSES: single source of truth
templates/post-template.md            # Start new posts from this
```

Built with [MkDocs Material](https://squidfunk.github.io/mkdocs-material/), restyled after Hugo PaperMod (the theme behind lilianweng.github.io).

## Adding or upgrading a post

1. Copy `templates/post-template.md` to `docs/<path>/<chapter>/<slug>.md`.
2. In `tools/build_site.py`, set that topic's status to `"deep"` or `"basic"`. Topics with status `None` are planned and have no file yet.
3. Run `python tools/build_site.py`. It regenerates the home page, chapter pages, syllabus map, nav and post titles.
4. Run `mkdocs serve` to preview.

Each topic entry also has a `limit`: the drawback that the next topic fixes. It labels the arrows in the chapter's evolution diagram.
