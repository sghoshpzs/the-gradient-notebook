// Article toolbar: clap, share, PDF download; giscus theme sync; print preparation.
// Markup: overrides/partials/post-actions.html and post-end.html. Settings: mkdocs.yml `extra`.
(function () {
  "use strict";

  var MAX_CLAPS = 10;  // per reader per post, as on Medium (which allows 50)

  /* ---------- Print / PDF preparation ------------------------------------ */
  // Collapsed boxes and inactive code tabs would be missing from a printout,
  // so open every <details> and label every tab block before printing.
  var reopened = [];
  function prepPrint() {
    reopened = [];
    document.querySelectorAll(".post-content details:not([open])").forEach(function (d) {
      d.setAttribute("open", ""); reopened.push(d);
    });
    document.querySelectorAll(".post-content .tabbed-set").forEach(function (set) {
      var labels = set.querySelectorAll(":scope > .tabbed-labels > label");
      var blocks = set.querySelectorAll(":scope > .tabbed-content > .tabbed-block");
      blocks.forEach(function (b, i) {
        if (labels[i]) b.setAttribute("data-tab-label", labels[i].textContent.trim());
      });
    });
  }
  function undoPrint() {
    reopened.forEach(function (d) { d.removeAttribute("open"); });
    reopened = [];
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
      if (!pending) return;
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
  function initGiscus() {
    var s = document.querySelector('script[src^="https://giscus.app"]');
    if (!s) return;
    window.addEventListener("message", function (e) {
      if (e.origin === "https://giscus.app" && e.data && e.data.giscus) sendGiscusTheme();
    });
    new MutationObserver(sendGiscusTheme)
      .observe(document.body, { attributes: true, attributeFilter: ["data-md-color-scheme"] });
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
