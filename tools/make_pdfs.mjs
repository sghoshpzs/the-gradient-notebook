// Builds a PDF of every post in the built site, saved next to the post as <slug>.pdf
// (the "PDF" button in overrides/partials/post-actions.html links to it).
//
// Each page is opened in headless Chromium so MathJax, mermaid and SVG figures render
// exactly as on the site; collapsed boxes are opened and every code tab is shown
// (window.gnPrepPrint in docs/javascripts/post-actions.js), then the page is printed
// with the site's print stylesheet.
//
//   mkdocs build --strict && node tools/make_pdfs.mjs [site-dir]
//
// Needs Playwright with Chromium (CI: npm i playwright && npx playwright install --with-deps chromium).
// CDN_MIRROR=<dir> (testing only) serves cdn.jsdelivr.net / unpkg.com files from <dir>/node_modules.
import { createRequire } from "node:module";
import http from "node:http";
import fs from "node:fs";
import path from "node:path";

const { chromium } = createRequire(import.meta.url)("playwright");  // CommonJS; also honours NODE_PATH

const SITE = path.resolve(process.argv[2] || "site");
const CONCURRENCY = 3;
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml",
  ".png": "image/png", ".jpg": "image/jpeg", ".json": "application/json", ".woff2": "font/woff2" };

function findPosts(dir, out = []) {
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, e.name);
    if (e.isDirectory()) findPosts(p, out);
    else if (e.name === "index.html") {
      const m = fs.readFileSync(p, "utf8").match(/class="pa-btn pa-pdf" href="([^"]+\.pdf)"/);
      if (m) out.push({ dir: path.dirname(p), pdf: m[1] });
    }
  }
  return out;
}

function serve(root) {
  const server = http.createServer((req, res) => {
    let f = path.join(root, decodeURIComponent(new URL(req.url, "http://x").pathname));
    if (!f.startsWith(root)) { res.writeHead(403); return res.end(); }
    if (fs.existsSync(f) && fs.statSync(f).isDirectory()) f = path.join(f, "index.html");
    if (!fs.existsSync(f)) { res.writeHead(404); return res.end(); }
    res.writeHead(200, { "Content-Type": TYPES[path.extname(f)] || "application/octet-stream" });
    fs.createReadStream(f).pipe(res);
  });
  return new Promise((ok) => server.listen(0, "127.0.0.1", () => ok(server)));
}

async function settle(page) {
  // MathJax: wait for the first typeset to finish.
  await page.waitForFunction(() => window.MathJax && MathJax.startup && MathJax.startup.promise, null, { timeout: 30000 });
  await page.evaluate(() => MathJax.startup.promise);
  // Open collapsed boxes and label code tabs, then re-typeset anything newly visible.
  await page.evaluate(() => window.gnPrepPrint && window.gnPrepPrint());
  await page.evaluate(() => MathJax.typesetPromise());
  // Mermaid: Material swaps each <pre class="mermaid"> for a <div class="mermaid"> host
  // (closed shadow root) once the diagram is drawn.
  await page.waitForFunction(() => !document.querySelector("pre.mermaid") &&
    [...document.querySelectorAll("div.mermaid")].every((el) => el.getBoundingClientRect().height > 0),
    null, { timeout: 30000 });
  // Images (lazy ones included).
  await page.evaluate(async () => {
    const imgs = [...document.images];
    imgs.forEach((i) => { i.loading = "eager"; });
    await Promise.all(imgs.map((i) => i.complete ? 0 : new Promise((r) => { i.onload = i.onerror = r; })));
  });
}

const footer = `<div style="font-size:7.5px;color:#888;width:100%;padding:0 14mm;display:flex;justify-content:space-between;font-family:sans-serif">
  <span class="url"></span><span><span class="pageNumber"></span> / <span class="totalPages"></span></span></div>`;

async function main() {
  const posts = findPosts(SITE);
  if (!posts.length) { console.log("No posts with a PDF button found in", SITE); return; }
  const server = await serve(SITE);
  const base = `http://127.0.0.1:${server.address().port}`;
  const browser = await chromium.launch();
  const context = await browser.newContext({ colorScheme: "light", viewport: { width: 1000, height: 1400 },
                                              serviceWorkers: "block" });  // PDFs come from the network, not the offline cache
  if (process.env.CDN_MIRROR) {
    const mirror = path.resolve(process.env.CDN_MIRROR, "node_modules");
    await context.route(/https:\/\/(cdn\.jsdelivr\.net\/npm|unpkg\.com)\/.*/, (route) => {
      const u = new URL(route.request().url());
      const rel = u.pathname.replace(/^\/npm\//, "/").replace(/^\/([^/@]+)@[^/]+/, "/$1");
      const f = path.join(mirror, rel);
      if (fs.existsSync(f)) route.fulfill({ path: f, contentType: "text/javascript" });
      else route.abort();
    });
  }

  let done = 0, failed = 0;
  const queue = [...posts];
  async function worker() {
    const page = await context.newPage();
    for (let post; (post = queue.shift()); ) {
      const rel = path.relative(SITE, post.dir).split(path.sep).join("/");
      const url = `${base}/${rel}/`;
      try {
        await page.goto(url, { waitUntil: "load", timeout: 60000 });
        await settle(page);
        const title = await page.evaluate(() => document.querySelector(".post-title")?.textContent.trim() || document.title);
        const siteUrl = (await page.evaluate(() => document.querySelector(".post-actions")?.dataset.url)) || url;
        await page.pdf({
          path: path.join(post.dir, post.pdf), format: "A4", printBackground: true,
          margin: { top: "16mm", bottom: "16mm", left: "14mm", right: "14mm" },
          displayHeaderFooter: true, headerTemplate: "<span></span>",
          footerTemplate: footer.replace('<span class="url"></span>', `<span>${title.replace(/</g, "&lt;")} · ${siteUrl}</span>`),
        });
        done++;
        console.log(`PDF ${rel}/${post.pdf}`);
      } catch (e) {
        failed++;
        console.error(`FAILED ${rel}: ${e.message.split("\n")[0]}`);
      }
    }
    await page.close();
  }
  await Promise.all(Array.from({ length: CONCURRENCY }, worker));
  await browser.close();
  server.close();
  console.log(`${done} PDFs written, ${failed} failed.`);
  // A missing PDF is not fatal: the button falls back to the browser's print dialog.
}

main().catch((e) => { console.error(e); process.exit(1); });
