# Cool Weather — Cloudflare Worker pinger

Deploys a 60-line Cloudflare Worker that calls GitHub's `workflow_dispatch` API every N minutes to force our forecasting workflows to run on schedule, replacing GitHub Actions' unreliable `on: schedule:` cron.

## Monthly cost

**$0/month** on Cloudflare's free plan (100,000 Worker requests/day). We use 96 requests/day for the base cron tick, plus one request per actual dispatch. Hard ceiling if we overshoot the free plan: Workers Paid at **$5/month** (10M requests, far more than we need).

## One-time setup

### 1. Install the Cloudflare CLI

```bash
npm install -g wrangler
wrangler login
```

### 2. Create a fine-grained GitHub PAT

- Go to <https://github.com/settings/personal-access-tokens/new>
- Repository access: **kwcool87/weather-tracker** only
- Permissions → Actions → **Read and write**
- Nothing else. Copy the token.

### 3. Deploy

```bash
cd infrastructure/cloudflare-pinger
wrangler secret put GITHUB_TOKEN   # paste the PAT when prompted
wrangler secret put ADMIN_TOKEN    # any random string, for manual dispatches
wrangler deploy
```

That's it. Cloudflare will start firing the Worker every minute, which in turn dispatches each workflow on its own cadence (live-engine every 15 min, op-window every 60 min, etc.).

## Verify

- **Dashboard**: <https://dash.cloudflare.com> → Workers → cool-weather-pinger → Logs tab. You'll see per-minute logs of which workflows got dispatched.
- **GitHub**: <https://github.com/kwcool87/weather-tracker/actions> — you should see workflow runs with the "workflow_dispatch" event triggered about every 15 minutes.
- **End-to-end**: within an hour of deployment, `data/live_engine.json`'s `issuance_utc` should update at the stated cadence instead of the random 4-8 fires/day pattern.

## Manual dispatch (debugging)

```bash
curl -X POST https://cool-weather-pinger.<your-subdomain>.workers.dev/dispatch/live-engine.yml \
  -H "x-admin-token: $ADMIN_TOKEN"
```

## Tearing down

```bash
wrangler delete
```

(Or just revoke the GitHub PAT, which stops dispatches without removing the Worker.)
