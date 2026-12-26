# Hosting Infrastructure Evaluation and Deployment

Goal: replace unreliable GitHub Actions `cron` with reliable scheduled execution so the live engine, the MRMS nowcast and the operating-window issuances fire on their declared cadence.

## The problem we're solving

On 2026-12-23, the live-engine workflow was scheduled to run every 30 minutes (48 fires/day) but actually ran **4 times**. GitHub Actions `on: schedule:` is explicitly best-effort — their docs warn that scheduled workflows can be delayed by 30+ minutes or skipped entirely during periods of high load, and the free tier is deprioritized first.

This isn't a bug we can patch inside this repo. We need a reliable scheduler somewhere else.

## Options evaluated

| Option | Reliability | Monthly cost | Complexity | Verdict |
|---|---|---|---|---|
| **Cloudflare Worker Cron Triggers** (chosen) | Firm at the minute | **$0** (free plan) | Low — 30 lines of JS | ✅ |
| AWS Lambda + EventBridge | Firm at the minute | $0.01-0.50 | Medium — need IAM, deploy script | Viable, more moving parts |
| Fly.io Machine + APScheduler | Firm, but needs a persistent process | $0-5 (free allowance covers 3 shared-cpu-1x) | High — port engine code, manage state | Overkill for a cron trigger |
| Railway | Firm | $5 flat | Low | Works, but costs more than CF |
| Self-hosted GitHub Actions runner | Depends on your machine's uptime | $0 (electricity) | Medium | Requires a machine always on |
| Keep GitHub Actions `cron` | 4-8 of 48 fires on bad days | $0 | None | Rejected — this is the bug |

## Chosen: Cloudflare Worker as an external pinger

Rather than port the engine to Cloudflare Workers (would require a JS/TS rewrite), we use a **tiny Worker that calls GitHub's `workflow_dispatch` API** on a reliable cron. GitHub then runs the workflow using the compute we already have — but triggered by Cloudflare, not GitHub's unreliable scheduler.

This gives us:
- Firm-at-the-minute firing (Cloudflare delivers cron within seconds of scheduled time).
- Zero monthly cost on the free plan (100k requests/day, well above our need of 96 pings/day).
- No engine rewrite — our existing `python -I engine/live_engine.py` keeps running on GitHub Actions.
- The architecture degrades gracefully — if the pinger fails, GitHub's own `cron` still fires (poorly) as a backup.
- Keeps the engine code private (Worker only has a one-shot dispatch token with workflow-trigger scope).

**Expected cost: $0/month**, with a hard ceiling of **$5/month** if we outgrow the free tier (10M requests, not plausible here).

## What's in this directory

- `cloudflare-pinger/worker.js` — the Cloudflare Worker source.
- `cloudflare-pinger/wrangler.toml` — deployment config.
- `cloudflare-pinger/README.md` — step-by-step deployment instructions.

## Verification plan

Once deployed, the Worker logs every dispatch to Cloudflare's dashboard. We track two metrics:

1. **Dispatch reliability**: % of expected ping-times that resulted in a successful GitHub dispatch. Expected: > 99.5%.
2. **End-to-end reliability**: % of expected workflow runs that completed in `data/live_engine.json`. Expected: > 95% (accounts for GitHub Actions runner failures, API rate limits).

These populate automatically from GitHub's `/actions/workflows/.../runs` endpoint — see `backtest/ops_health.py` for the daily job.
