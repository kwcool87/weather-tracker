# Deploying the Cool Weather pinger — plain-English walkthrough

**What this does:** Starts a tiny program on Cloudflare's servers that pokes GitHub every 15 minutes to run the weather engine on schedule. Without it, GitHub only runs the engine ~4 times a day instead of the 48 it's supposed to.

**Time to set up:** about 15 minutes.
**Cost:** **$0/month** (free plan).
**Hard ceiling if something bizarre happens:** $5/month.
**No credit card required** for the free plan.

You'll end up with:
- A Cloudflare account (free).
- A GitHub "personal access token" that lets Cloudflare dispatch the weather workflows (and nothing else).
- The pinger running in Cloudflare's dashboard, visible with per-minute logs.

You will **not** need to install anything on your own computer. Everything happens in two web browser tabs: cloudflare.com and github.com.

---

## Part A — Create a Cloudflare account (3 minutes)

1. Open **https://dash.cloudflare.com/sign-up** in a new tab.
2. Enter your email + a password. Click **Sign Up**.
3. Cloudflare will email you a verification link. Click it. You're now logged into the Cloudflare dashboard at **https://dash.cloudflare.com**.
4. You may be asked to "Add a website" on first login. **Skip that** — click **Skip for now** or close the modal. The pinger doesn't need a website attached to the account.

You're done with Part A. You're now looking at the Cloudflare dashboard home.

---

## Part B — Make the GitHub token that Cloudflare will use (4 minutes)

Cloudflare's pinger needs permission to tell GitHub "run the weather workflow now." We give it a *fine-grained personal access token* (PAT) that can do **only** that one thing and **nothing else** — not read your code, not touch any other repo, not even see your other repos.

1. Open **https://github.com/settings/personal-access-tokens/new** in a new tab (sign in if needed).
2. In **Token name**, type: `cool-weather-pinger`
3. In **Expiration**, pick **1 year** (or "No expiration" if you want to never touch this again).
4. In **Repository access**, pick **Only select repositories**, then in the dropdown choose **kwcool87/weather-tracker**.
5. Scroll down to **Repository permissions**. Find **Actions** in the list. Click its dropdown and change it from "No access" to **Read and write**. Leave every other permission at "No access".
6. Scroll to the bottom and click the green **Generate token** button.
7. GitHub shows you the token starting with `github_pat_...`. **Copy it to your clipboard right now** — GitHub will never show it to you again. If you lose it you have to make a new one.

Keep this tab open (or at least the token on your clipboard) — you'll paste it in Part C step 5.

---

## Part C — Deploy the pinger on Cloudflare (7 minutes)

You can do this entirely in the Cloudflare dashboard web UI. No command-line tools required.

### 1. Open the Workers dashboard

Go to **https://dash.cloudflare.com/?to=/:account/workers-and-pages**. On the left sidebar click **Workers & Pages**.

### 2. Create a new Worker

Click the blue **Create** button in the top right. Choose **Create Worker** (not Pages, not Hyperdrive).

Cloudflare gives you a random name like `late-sun-a1b2`. Change it to `cool-weather-pinger` by clicking the pencil icon next to the name. Click **Deploy**. Cloudflare shows a tiny "Hello World" page confirming the worker is live. Ignore it; we're about to replace the code.

### 3. Paste in the pinger code

Click the **Edit code** button (top right of the worker's page). This opens a code editor.

Delete everything in the editor (Ctrl+A, Delete).

Open **https://github.com/kwcool87/weather-tracker/blob/main/infrastructure/cloudflare-pinger/worker.js** in another tab, click the **Raw** button, select-all (Ctrl+A), copy (Ctrl+C), paste (Ctrl+V) into the Cloudflare editor.

Click **Deploy** in the top right of the editor. Cloudflare says "Successfully deployed version X". Close the editor by clicking the ← back arrow.

### 4. Set the environment variables

Back on the worker's main page, click the **Settings** tab, then **Variables and Secrets**.

Under **Environment Variables** click **Add variable** three times to add:
- **Variable name**: `OWNER`, **Value**: `kwcool87`
- **Variable name**: `REPO`, **Value**: `weather-tracker`
- **Variable name**: `REF`, **Value**: `main`

Click **Save and Deploy**.

### 5. Add the GitHub token as a secret

Still in **Variables and Secrets**, under **Secrets** (separate section below environment variables), click **Add secret**.
- **Variable name**: `GITHUB_TOKEN`
- **Value**: paste the `github_pat_...` token from Part B.
- Type: **Secret** (the padlock icon — this hides the value even from you after saving).

Click **Save and Deploy**.

Add one more secret (for manually poking the pinger over HTTPS, optional but recommended):
- **Variable name**: `ADMIN_TOKEN`
- **Value**: any random string — e.g. click here: https://1password.com/password-generator/ and copy the generated password.

Click **Save and Deploy**.

### 6. Turn on the cron trigger

Click the **Settings** tab, then **Triggers**. Under **Cron Triggers** click **Add Cron Trigger**. Enter: `* * * * *` (five asterisks — means "every minute"). Click **Add**. You'll see "Cron trigger * * * * * saved."

That's it. The pinger is now live. It will tick every minute and dispatch the weather workflows at the right times (live engine every 15 min, nowcast every 15 min, op-window every 60 min).

---

## Part D — Verify it's working (2 minutes)

### 1. Check the Cloudflare logs

On the worker's page, click the **Logs** tab, then **Begin log stream**. Wait up to a minute. You should see JSON lines like:

```
{"ts":"2026-12-26T02:15:00.000Z","results":[{"filename":"live-engine.yml","status":204}]}
```

A `status` of `204` means GitHub accepted the dispatch request. Any other status is a problem — see **Troubleshooting** below.

### 2. Check the weather-tracker Actions page

Open **https://github.com/kwcool87/weather-tracker/actions**. Within ~15 minutes you should see workflow runs labeled **"Live Engine Issuance"** and **"Live MRMS Nowcast"** triggered by **workflow_dispatch** (not `schedule`) at the correct cadence.

### 3. Check the live payload freshness

Open **https://github.com/kwcool87/weather-tracker/commits/main**. You should see commits named `live-engine issuance: 2026-12-26THH:MMZ` arriving every ~15 min, and `live-nowcast: ...` every ~15 min.

Those three checks all passing = the pinger is doing its job. Nothing more to do.

---

## Part E — Monthly cost (complete picture)

**Cloudflare**: $0/month on the free plan.
- Free plan: 100,000 Worker requests/day, up to 10 ms CPU each.
- Our usage: 1,440 ticks/day (every minute) + ~96 actual GitHub dispatches/day = 1,536 requests/day. Uses 1.5% of the free quota.
- If we ever exceeded the free plan, the next tier is Workers Paid at **$5/month flat** for 10M requests. We'd need to be dispatching ~100× more workflows to hit that.

**GitHub Actions** (what the pinger triggers):
- The live-engine workflow uses ~2 min of runner time per fire.
- The live-nowcast workflow uses ~1 min per fire.
- Op-window, rich-spatial, engine-v1 workflows use ~1-3 min each per fire.
- At the planned cadence: 192 live-engine fires + 192 nowcast fires + 72 op-window + 72 rich-spatial + 72 engine-v1 per day = **~600 fires/day × ~2 min = ~1,200 min/day = ~36,000 min/month**.
- GitHub free tier for **public repositories** is **unlimited Actions minutes**. The weather-tracker repo is public, so **you pay nothing**.
- If the repo were private, 36,000 min/month at $0.008/min = ~$290/month. This is why keeping the repo public matters.

**GitHub PAT**: free.

**Total: $0/month.** The only paid risk is making the repo private. If you ever do that, delete the Cloudflare cron first or set it to much slower cadence.

---

## Part F — Troubleshooting

| Cloudflare log shows… | What it means | Fix |
|---|---|---|
| `"status": 204` | GitHub accepted the dispatch | Everything's working. |
| `"status": 401` | GitHub rejected the token | The PAT is wrong, expired, or lacks Actions:write. Re-create it (Part B) and re-save the secret (Part C.5). |
| `"status": 404` | GitHub can't find the workflow | Either the `OWNER`/`REPO`/`REF` env vars are wrong, or the workflow filename changed. Check the names in https://github.com/kwcool87/weather-tracker/tree/main/.github/workflows. |
| `"status": 422` | Workflow exists but doesn't support `workflow_dispatch` | Shouldn't happen — every weather workflow has `workflow_dispatch: {}` in its triggers. If it does, open an issue in the repo. |
| `"error": "..."` | Worker code errored before calling GitHub | Check the error message. Usually a missing env var or secret — re-check Part C steps 4-5. |

## Part G — Stopping or pausing

**To pause**: in the Cloudflare dashboard, go to your worker → **Settings** → **Triggers** → click the trash can next to the cron trigger. Takes effect within a minute. The weather workflows fall back to GitHub's own flaky schedule.

**To stop permanently**: in the worker's page, click the three-dot menu in the top right → **Delete**. Or revoke the GitHub PAT at https://github.com/settings/personal-access-tokens — the Worker will keep trying but every dispatch will fail with 401.

**To rotate the GitHub token** (e.g. yearly): make a new token following Part B, then in the Cloudflare dashboard go to your worker → **Settings** → **Variables and Secrets** → click **Edit** next to `GITHUB_TOKEN` → paste the new value → **Save and Deploy**. Revoke the old token at https://github.com/settings/personal-access-tokens.

---

## Part H — If you'd rather not deal with Cloudflare at all

Three alternatives I considered and rejected for this project, but any of them works if you prefer:

1. **Just leave GitHub Actions cron as-is.** The engine will keep running at the current 4-8 fires/day instead of the planned 48. Your Dec 23 problem will keep recurring. Free, zero setup, but defeats the point.
2. **Buy a tiny Fly.io or Railway VM** (~$5/month) and run a persistent Python process with APScheduler that hits GitHub every N minutes. More moving parts than the Worker, same $0 ceiling but requires maintaining a Linux box.
3. **Keep your laptop/desktop always on** and set up a self-hosted GitHub Actions runner on it. Then the "schedule" trigger becomes reliable because your machine is always listening. Free in dollars, but your machine has to be always online.

The Cloudflare path is the lowest-ongoing-maintenance option, which is why I recommended it.
