// Clap counter for The Gradient Notebook: a Cloudflare Worker with one KV namespace.
//
//   GET  /claps?path=/nlp/foundations/edit-distance/   -> {"claps": 42}
//   POST /claps  {"path": "...", "add": 3}              -> {"claps": 45}
//
// Privacy: no cookies and no IP addresses are stored. To slow down scripted
// clapping, the worker keeps a salted SHA-256 hash of (IP, post, day) for one
// day and allows at most PER_IP_DAY claps per post from one address per day
// (generous, because a whole classroom can share one IP).
//
// Bindings (see README.md): KV namespace CLAPS; variables ALLOWED_ORIGINS
// (comma-separated) and SALT (any random string).

const MAX_ADD = 10;      // a reader can give at most 10 claps per post (the site enforces it too)
const PER_IP_DAY = 60;   // claps per post per IP address per day
const PATH_RE = /^\/[a-z0-9][a-z0-9\-\/]{0,200}$/;

function cors(origin, env) {
  const allowed = (env.ALLOWED_ORIGINS || "").split(",").map((s) => s.trim()).filter(Boolean);
  const ok = allowed.includes(origin) || /^http:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/.test(origin || "");
  return {
    "Access-Control-Allow-Origin": ok ? origin : allowed[0] || "*",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type",
    "Access-Control-Max-Age": "86400",
    Vary: "Origin",
  };
}

function json(body, status, headers) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json", "Cache-Control": "no-store", ...headers },
  });
}

async function sha256(text) {
  const buf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

async function getCount(env, path) {
  return parseInt((await env.CLAPS.get("c:" + path)) || "0", 10) || 0;
}

export default {
  async fetch(request, env) {
    const origin = request.headers.get("Origin") || "";
    const h = cors(origin, env);
    const url = new URL(request.url);

    if (request.method === "OPTIONS") return new Response(null, { status: 204, headers: h });
    if (url.pathname !== "/claps") return json({ error: "not found" }, 404, h);

    if (request.method === "GET") {
      const path = url.searchParams.get("path") || "";
      if (!PATH_RE.test(path)) return json({ error: "bad path" }, 400, h);
      return json({ claps: await getCount(env, path) }, 200, h);
    }

    if (request.method === "POST") {
      // Browsers always send Origin on cross-site POSTs; refuse other sites.
      const allowed = h["Access-Control-Allow-Origin"] === origin;
      if (!allowed) return json({ error: "origin not allowed" }, 403, h);

      let body;
      try { body = await request.json(); } catch { return json({ error: "bad json" }, 400, h); }
      const path = String(body.path || "");
      let add = Math.floor(Number(body.add));
      if (!PATH_RE.test(path)) return json({ error: "bad path" }, 400, h);
      if (!(add >= 1)) return json({ error: "bad add" }, 400, h);
      add = Math.min(add, MAX_ADD);

      const ip = request.headers.get("CF-Connecting-IP") || "unknown";
      const day = new Date().toISOString().slice(0, 10);
      const rlKey = "r:" + (await sha256((env.SALT || "") + "|" + ip + "|" + path + "|" + day));
      const used = parseInt((await env.CLAPS.get(rlKey)) || "0", 10) || 0;
      add = Math.min(add, PER_IP_DAY - used);
      if (add <= 0) return json({ claps: await getCount(env, path), limited: true }, 200, h);

      const total = (await getCount(env, path)) + add;
      await env.CLAPS.put("c:" + path, String(total));
      await env.CLAPS.put(rlKey, String(used + add), { expirationTtl: 86400 });
      return json({ claps: total }, 200, h);
    }

    return json({ error: "method not allowed" }, 405, h);
  },
};
