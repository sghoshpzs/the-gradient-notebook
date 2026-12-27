<p align="center">
  <a href="https://sghoshpzs.github.io/the-gradient-notebook/"><img src="docs/assets/logo.png" alt="The Gradient Notebook logo" height="140"></a>
</p>

<h1 align="center">The Gradient Notebook: Machine Learning and AI in Depth</h1>

<p align="center"><b><a href="https://sghoshpzs.github.io/the-gradient-notebook/">Read the blog</a></b> · <a href="#contributing">Contribute</a> · <a href="#test-locally">Test locally</a></p>

## About this blog

The Gradient Notebook is a free learning blog on machine learning and artificial intelligence, for anyone who wants to understand how the models work and not just how to call them. Posts start from the problem and build up to the full maths, with code you can run.

| Path | What it covers |
|---|---|
| **ML Foundations** | The maths, models and training ideas the other paths build on |
| **Computer Vision** | From pixels and CNNs to detection, vision transformers and image generation |
| **NLP & LLMs** | From tokens and n-grams to Transformers, BERT, GPT and efficient inference |
| **GenAI Apps** | Using generative models in real products: prompting, RAG, agents, evaluation, deployment |

Topics are ordered by **how the ideas evolved**: each one fixes a drawback of the one before. Every post answers four questions: **why** it's needed, **how** it works, **where it fails**, and **what came next**. In-depth posts have derivations, worked numbers, diagrams, code (from scratch and with common libraries) and practice questions with full answers. Every post can be downloaded as a PDF.

The blog is still growing. Most posts so far are in NLP & LLMs and GenAI Apps; topics marked *Planned* on the site haven't been written yet.

## Contributing

Corrections, clearer explanations, better diagrams and new posts are all welcome.

| You want to | Do this |
|---|---|
| Ask a question about a post | Comment at the end of that post |
| Report a mistake or a broken link | [Open an issue](https://github.com/sghoshpzs/the-gradient-notebook/issues) with the post's link, what's wrong and, if you can, a source |
| Fix something small | Open a pull request |
| Write or rewrite a post | Open an issue first, so we can agree the topic and where it fits |

### Open a pull request

1. Fork the repo and create a branch: `git checkout -b fix-softmax-example`
2. Make your change. Posts are Markdown files in `docs/<path>/<chapter>/`.
3. [Test it locally](#test-locally). The strict build must pass.
4. Open a pull request against `main` that says what changed and why. For factual changes, link a paper or other source.

### Write a post

1. Find the topic in `PATHS` in `tools/build_site.py`. If it isn't there, suggest it in an issue first.
2. Copy `templates/post-template.md` to `docs/<path>/<chapter>/<slug>.md`, using the topic's slug. Figures go in an `img/` folder next to it.
3. In `tools/build_site.py`, set the topic's status to `"deep"` (finished) or `"basic"` (early version).
4. Set its `limit`: the drawback that the next topic fixes.
5. Run `python tools/build_site.py` to update the home page, path pages and menu.

Before you open the pull request, check that:

- [ ] claims are backed by papers, books or official docs listed under *References*
- [ ] numbers come from code you ran, and calculations show their working
- [ ] code samples run, or the pull request says which ones you couldn't test
- [ ] text and diagrams are your own, or their licence allows reuse and you credit the source
- [ ] maths renders, and diagrams are readable in both light and dark mode

By contributing, you agree that your text and figures are published under CC BY-NC 4.0 and your code under Apache 2.0 (see [License](#license)).

[CLAUDE.md](CLAUDE.md) has the full writing guide: post structure, style, maths and figure rules.

**Don't edit generated content by hand**, because the script overwrites it: `docs/index.md`, `docs/<path>/index.md`, the `nav:` block in `mkdocs.yml`, and the `title` and `status` lines at the top of posts.

## Test locally

You need Git and Python 3.10 or newer.

**1. Get the code** (use your fork's address if you plan to contribute)

```bash
git clone https://github.com/sghoshpzs/the-gradient-notebook.git
cd the-gradient-notebook
```

**2. Create a virtual environment and install the tools**

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**3. Preview the site**

```bash
mkdocs serve
```

Open <http://127.0.0.1:8000/the-gradient-notebook/>. The page reloads when you save a post. After changing `overrides/` or `hooks/`, stop the server with Ctrl+C and start it again.

**4. Run the same check as the live site**

```bash
mkdocs build --strict
```

It must finish without errors or warnings; broken internal links fail it. The result goes to `site/`, which Git ignores.

**5. Look at your page** in light and dark mode, in a narrow window, and as a PDF (the download icon at the top of a post, which opens the print dialog in local preview).

**6. Optional: build the PDFs** as the live site does. This needs Node.js.

```bash
npm install --no-save playwright@1
npx playwright install chromium
node tools/make_pdfs.mjs site
```

> [!NOTE]
> In local preview, claps aren't sent to the counter, but **comments are real**: anything you post appears publicly in this repo's Discussions.

If a style change doesn't show up, hard-refresh the page (Ctrl+F5, or Cmd+Shift+R on a Mac).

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

## Project structure

```
docs/
├── index.md                          # Home: the four path cards    (generated)
├── <path>/index.md                   # Path page: chapters + posts  (generated)
├── <path>/<chapter>/<post>.md        # Posts
├── <path>/<chapter>/img/             # Figures
├── assets/                           # Logo, app icons, link-preview image
├── javascripts/                      # Contents, zoom, claps, share, comments, PDF, maths
└── stylesheets/extra.css             # Look and feel, including the PDF layout
hooks/                                # Reading time, descriptions, sitemap dates, app cache version
overrides/                            # Page layout and header
templates/post-template.md            # Start new posts from this
tools/build_site.py                   # PATHS: the list of paths, chapters and topics
tools/make_pdfs.mjs                   # Builds one PDF per post
tools/claps-worker/                   # Clap counter (Cloudflare Worker)
mkdocs.yml                            # Site settings
```

Built with [MkDocs Material](https://squidfunk.github.io/mkdocs-material/), styled after the [PaperMod](https://github.com/adityatelange/hugo-PaperMod) theme for Hugo.

## Publishing (maintainer notes)

Every push to `main`, including a merged pull request, runs `.github/workflows/deploy.yml`. It builds the site with `mkdocs build --strict`, makes one PDF per post with `tools/make_pdfs.mjs`, and pushes the result to the `gh-pages` branch. In the repo settings, Pages must be set to *Deploy from a branch*, `gh-pages` / root.

If the PDF step fails, the site is still published and the download icon opens the browser's print dialog instead.

## Comments and claps (maintainer notes)

Settings are under `extra` in `mkdocs.yml`; the code is in `docs/javascripts/post-actions.js` and `overrides/partials/`.

**Comments** use [giscus](https://giscus.app): each post gets a thread under **Announcements** in this repo's GitHub Discussions, and readers sign in with GitHub. Moderate them in the Discussions tab. An empty `giscus.category_id` hides comments.

**Claps** are counted by a small Cloudflare Worker, without cookies. Each reader can give 10 claps per post. Setup steps are in [tools/claps-worker](tools/claps-worker/README.md). An empty `claps.api` hides the button.

## License

| What | Licence |
|---|---|
| **Posts and figures:** the text and original diagrams in `docs/` | [CC BY-NC 4.0](LICENSE-CONTENT) |
| **Code:** `tools/`, `hooks/`, `overrides/`, `docs/javascripts/`, `docs/stylesheets/`, site settings, and code samples in posts | [Apache 2.0](LICENSE) |

You can share and adapt the posts for non-commercial use if you give credit, link to the original post and the licence, and say if you changed anything. For example:

> "Post title" by Sourav Ghosh, [The Gradient Notebook](https://sghoshpzs.github.io/the-gradient-notebook/), licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

**Not covered:** other people's material, which stays under its owners' terms. This includes:

- figures labelled **Lecture slide** (the files in `img/slides/` folders), which belong to the authors credited in their captions
- video thumbnails, quotations, product names and logos
- figures marked as adapted from another source, and datasets used in experiments

For commercial use of the posts, open an issue to ask.
