// Article toolbar: clap, share, PDF download; giscus theme sync; print preparation.
// Markup: overrides/partials/post-actions.html and post-end.html. Settings: mkdocs.yml `extra`.
(function () {
  "use strict";

  var IS_PREVIEW = /^(localhost|127\.0\.0\.1)$/.test(location.hostname);  // mkdocs serve
  var MAX_CLAPS = 10;  // per reader per post, as on Medium (which allows 50)

  /* ---------- Print / PDF preparation ------------------------------------ */
  // Styles are in the "PDF / print" section of extra.css. Runs for the browser's print dialog
  // and tools/make_pdfs.mjs; everything is put back afterwards.
  var PRINT_W = 688;       // px: A4 width minus the side margins (182mm)
  var PRINT_MAX_H = 718;   // px: tallest diagram, 190mm, so it always fits on one page
  var undo = [];
  function undoPrint() {
    while (undo.length) undo.pop()();
  }
  function prepPrint() {
    undoPrint();
    var body = document.body, scheme = body.getAttribute("data-md-color-scheme");
    if (scheme && scheme !== "default") {
      body.setAttribute("data-md-color-scheme", "default");
      undo.push(function () { body.setAttribute("data-md-color-scheme", scheme); });
    }
    // Collapsed boxes and inactive code tabs would be missing from a printout.
    document.querySelectorAll(".md-typeset details:not([open])").forEach(function (d) {
      d.setAttribute("open", "");
      undo.push(function () { d.removeAttribute("open"); });
    });
    document.querySelectorAll(".post-content .tabbed-set").forEach(function (set) {
      var labels = set.querySelectorAll(":scope > .tabbed-labels > label");
      var blocks = set.querySelectorAll(":scope > .tabbed-content > .tabbed-block");
      blocks.forEach(function (b, i) {
        if (labels[i]) b.setAttribute("data-tab-label", labels[i].textContent.trim());
      });
    });
    // Mermaid draws inside a closed shadow root, so CSS can't cap its height: measure and scale it.
    document.querySelectorAll(".md-typeset div.mermaid").forEach(function (m) {
      var old = m.getAttribute("style");
      m.style.boxSizing = "border-box";
      m.style.width = PRINT_W + "px";
      var scale = Math.min(1, PRINT_MAX_H / m.offsetHeight);
      m.style.width = "";
      if (scale < 1) {
        m.style.zoom = scale;
        // keep the panel full width but the drawing at the size just measured
        m.style.paddingInline = Math.max(16, (PRINT_W / scale - PRINT_W) / 2 + 16) + "px";
      }
      undo.push(function () {
        if (old === null) m.removeAttribute("style"); else m.setAttribute("style", old);
      });
    });
  }
  window.gnPrepPrint = prepPrint;  // used by tools/make_pdfs.mjs
  window.addEventListener("beforeprint", prepPrint);
  window.addEventListener("afterprint", undoPrint);

  function initPdf(link) {
    // The CI build writes <slug>.pdf next to each post. When it is missing
    // (local preview, or a failed PDF step) fall back to the browser's print dialog.
    var fallback = function () { link.dataset.mode = "print"; link.removeAttribute("download"); };
    if (location.protocol === "file:") { fallback(); }
    else {
      fetch(link.href, { method: "HEAD" }).then(function (r) {
        var type = r.headers.get("content-type") || "";
        if (!r.ok || type.indexOf("pdf") < 0) fallback();
      }).catch(fallback);
    }
    link.addEventListener("click", function (e) {
      if (link.dataset.mode !== "print") return;
      e.preventDefault();
      window.print();
    });
  }

  /* ---------- Share ------------------------------------------------------ */
  function initShare(bar) {
    var url = bar.dataset.url, title = bar.dataset.title;
    var box = bar.querySelector(".pa-share");
    if (!box) return;
    var btn = box.querySelector(".pa-share__btn"), menu = box.querySelector(".pa-share__menu");
    var u = encodeURIComponent(url), t = encodeURIComponent(title);
    var links = {
      x: "https://twitter.com/intent/tweet?url=" + u + "&text=" + t,
      linkedin: "https://www.linkedin.com/sharing/share-offsite/?url=" + u,
      whatsapp: "https://wa.me/?text=" + t + "%20" + u,
      email: "mailto:?subject=" + t + "&body=" + u
    };
    menu.querySelectorAll("a[data-share]").forEach(function (a) { a.href = links[a.dataset.share]; });

    function close() { menu.hidden = true; btn.setAttribute("aria-expanded", "false"); }
    btn.addEventListener("click", function (e) {
      e.stopPropagation();
      // Phones and tablets: use the system share sheet.
      if (navigator.share && window.matchMedia("(pointer: coarse)").matches) {
        navigator.share({ title: title, url: url }).catch(function () {});
        return;
      }
      var open = menu.hidden;
      document.querySelectorAll(".pa-share__menu").forEach(function (m) { m.hidden = true; });
      menu.hidden = !open;
      btn.setAttribute("aria-expanded", String(open));
    });
    document.addEventListener("click", function (e) { if (!box.contains(e.target)) close(); });
    document.addEventListener("keydown", function (e) { if (e.key === "Escape") close(); });

    var copy = menu.querySelector('[data-share="copy"]');
    copy.addEventListener("click", function () {
      var label = copy.querySelector(".pa-share__label");
      var done = function () {
        label.textContent = "Link copied";
        setTimeout(function () { label.textContent = "Copy link"; close(); }, 1200);
      };
      if (navigator.clipboard && window.isSecureContext) {
        navigator.clipboard.writeText(url).then(done, function () { window.prompt("Copy this link:", url); });
      } else { window.prompt("Copy this link:", url); }
    });
  }

  /* ---------- Claps ------------------------------------------------------ */
  // Anonymous counter (tools/claps-worker). No cookies; the reader's own
  // clap count is kept only in this browser's localStorage.
  function initClaps(bars) {
    var btns = [];
    bars.forEach(function (b) { var c = b.querySelector(".pa-clap"); if (c) btns.push(c); });
    if (!btns.length) return;
    var api = btns[0].dataset.api.replace(/\/+$/, "");
    if (!/^https?:\/\//.test(api)) api = "https://" + api;  // tolerate a URL written without https://
    var path = bars[0].dataset.path;
    var key = "gn-claps:" + path;
    var mine = parseInt(localStorage.getItem(key) || "0", 10) || 0;
    var total = null, pending = 0, timer = null;

    function render() {
      btns.forEach(function (b) {
        b.querySelector(".pa-clap__count").textContent = total ? String(total) : "";
        b.classList.toggle("is-clapped", mine > 0);
        b.classList.toggle("is-maxed", mine >= MAX_CLAPS);
        b.title = mine >= MAX_CLAPS ? "Thanks! You gave the maximum " + MAX_CLAPS + " claps"
          : mine ? "You clapped " + mine + "× (up to " + MAX_CLAPS + ")" : "Clap (up to " + MAX_CLAPS + " times)";
      });
    }
    function flush() {
      if (!pending || IS_PREVIEW) return;  // local preview shows totals but never sends claps
      var add = pending; pending = 0;
      fetch(api + "/claps", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path: path, add: add }), keepalive: true
      }).then(function (r) { return r.json(); })
        .then(function (d) { if (typeof d.claps === "number") { total = d.claps; render(); } })
        .catch(function () {});
    }
    fetch(api + "/claps?path=" + encodeURIComponent(path))
      .then(function (r) { return r.json(); })
      .then(function (d) { total = typeof d.claps === "number" ? d.claps : null; render(); })
      .catch(function () { render(); });

    btns.forEach(function (b) {
      b.addEventListener("click", function () {
        if (mine >= MAX_CLAPS) return;
        mine += 1; pending += 1; total = (total || 0) + 1;
        localStorage.setItem(key, String(mine));
        b.classList.remove("pop"); void b.offsetWidth; b.classList.add("pop");
        render();
        clearTimeout(timer); timer = setTimeout(flush, 900);
      });
    });
    window.addEventListener("pagehide", flush);
    render();
  }

  /* ---------- giscus: follow the site's light/dark toggle ----------------- */
  function giscusTheme() {
    var s = document.body.getAttribute("data-md-color-scheme");
    return s === "slate" ? "dark" : "light";
  }
  function sendGiscusTheme() {
    var f = document.querySelector("iframe.giscus-frame");
    if (f && f.contentWindow) {
      f.contentWindow.postMessage({ giscus: { setConfig: { theme: giscusTheme() } } }, "https://giscus.app");
    }
  }
  // Loads the widget in the background once the page is done; it also reports the comment
  // count for the icon in the top toolbar. Skipped while make_pdfs.mjs drives the browser.
  function initGiscus() {
    var holder = document.querySelector(".post-comments .giscus");
    var icon = document.querySelector(".pa-comments");
    if (!holder || !icon || navigator.webdriver) return;
    window.addEventListener("message", function (e) {
      var d = e.origin === "https://giscus.app" && e.data && e.data.giscus;
      if (!d || !d.discussion) return;
      var n = (d.discussion.totalCommentCount || 0) + (d.discussion.totalReplyCount || 0);
      var label = n > 0 ? n + (n === 1 ? " comment" : " comments") : "Go to comments";
      icon.querySelector(".pa-comments__count").textContent = n > 0 ? n : "";
      icon.title = label;
      icon.setAttribute("aria-label", label);
    });
    function load() {
      var s = document.createElement("script");
      var data = {
        reactionsEnabled: "1", emitMetadata: "1", inputPosition: "top", strict: "1",
        lang: "en", loading: "eager", theme: giscusTheme()
      };
      Object.keys(data).forEach(function (k) { s.dataset[k] = data[k]; });
      Object.keys(holder.dataset).forEach(function (k) { s.dataset[k] = holder.dataset[k]; });
      s.src = "https://giscus.app/client.js";
      s.async = true;
      s.crossOrigin = "anonymous";
      document.body.appendChild(s);
      new MutationObserver(sendGiscusTheme)
        .observe(document.body, { attributes: true, attributeFilter: ["data-md-color-scheme"] });
    }
    if (document.readyState === "complete") load();
    else window.addEventListener("load", load);
  }

  function init() {
    var bars = Array.prototype.slice.call(document.querySelectorAll(".post-actions"));
    if (!bars.length) return;
    bars.forEach(initShare);
    initClaps(bars);
    var pdf = document.querySelector(".pa-pdf");
    if (pdf) initPdf(pdf);
    initGiscus();
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
