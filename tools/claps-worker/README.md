# Clap counter (Cloudflare Worker)

GitHub Pages only serves files, so the clap counts live in a tiny Cloudflare
Worker on the free plan. It stores one number per post. No cookies, no
accounts, and no IP addresses are kept (only a salted hash, for one day, to
slow down scripted clapping).

Free-plan limits that matter: 100,000 requests a day and 1,000 KV writes a day.
Each burst of claps from one reader costs 2 writes, so about 500 clapping
readers a day fit in the free plan. Page views only read, which is not limited
in practice.

## Set it up in the dashboard (about 10 minutes, no command line)

1. Sign up at <https://dash.cloudflare.com/sign-up> (free plan; no domain needed).
2. **Storage & Databases → KV → Create**. Name it `gradient-claps`.
3. **Compute (Workers) → Workers & Pages → Create → Create Worker** (start from
   "Hello World"). Name it `gradient-claps`, click **Deploy**.
4. Click **Edit code**, replace everything with the contents of `worker.js`,
   click **Deploy**.
5. In the Worker, open **Settings → Bindings → Add → KV namespace**.
   Variable name `CLAPS`, namespace `gradient-claps`. Save.
6. **Settings → Variables and Secrets → Add**:
   - `ALLOWED_ORIGINS` (text) = `https://sghoshpzs.github.io`
   - `SALT` (secret) = any long random string (e.g. mash the keyboard)
   Save and deploy.
7. Copy the Worker's URL from its overview page, e.g.
   `https://gradient-claps.<your-subdomain>.workers.dev`.
8. Check it: open `<URL>/claps?path=/nlp/foundations/edit-distance/` in a
   browser. It should show `{"claps":0}`.
9. Put the URL in `mkdocs.yml`:

   ```yaml
   extra:
     claps:
       api: "https://gradient-claps.<your-subdomain>.workers.dev"
   ```

   The clap button appears on every post on the next build. While `api` is
   empty, the button stays hidden.

## Or deploy from the command line

```bash
cd tools/claps-worker
npx wrangler login
npx wrangler kv namespace create CLAPS     # paste the id into wrangler.toml
npx wrangler secret put SALT
npx wrangler deploy
```

## API

| Request | Answer |
|---|---|
| `GET /claps?path=/nlp/foundations/edit-distance/` | `{"claps": 42}` |
| `POST /claps` with `{"path": "...", "add": 3}` | `{"claps": 45}` |

`add` is capped at 10 per request, and at 60 claps per post per IP address per
day (generous because a classroom can share one IP). POSTs are accepted only
from `ALLOWED_ORIGINS` and `localhost`.
