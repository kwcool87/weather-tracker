/**
 * Cool Weather — scheduled workflow pinger
 *
 * Replaces GitHub Actions' unreliable `on: schedule:` cron. Dispatches
 * each of our forecasting workflows on a firm cadence so live-engine,
 * live-nowcast and op-window issuances fire when they're supposed to.
 *
 * Deployed to Cloudflare Workers. See wrangler.toml for the cron
 * schedule bindings.
 *
 * Required secret (set with `wrangler secret put GITHUB_TOKEN`):
 *   GITHUB_TOKEN — a fine-grained PAT with Actions:write on
 *                   kwcool87/weather-tracker, no other permissions.
 *
 * Required vars (set in wrangler.toml [vars]):
 *   OWNER = "kwcool87"
 *   REPO  = "weather-tracker"
 *   REF   = "main"
 */

const WORKFLOWS = {
  // Scheduled every 15 minutes: the live engine
  "live-engine.yml":        { cadence_min: 15 },
  // Scheduled every 15 minutes: the MRMS nowcast
  "live-nowcast.yml":       { cadence_min: 15 },
  // Scheduled every 60 minutes: the slower op-window issuance pipeline
  "op-window-issuance.yml": { cadence_min: 60 },
  // Rich-spatial every 60 minutes
  "rich-spatial-issuance.yml": { cadence_min: 60 },
  // Engine V1 integrated issuance every 60 minutes
  "engine-v1-issuance.yml": { cadence_min: 60 },
};

export default {
  async scheduled(event, env, ctx) {
    const nowMin = Math.floor(event.scheduledTime / 60000);
    const results = [];
    for (const [filename, cfg] of Object.entries(WORKFLOWS)) {
      // Only dispatch if this minute is on the workflow's cadence
      if (nowMin % cfg.cadence_min !== 0) continue;
      try {
        const r = await dispatchWorkflow(env, filename);
        results.push({ filename, status: r.status });
      } catch (e) {
        results.push({ filename, error: e.message });
      }
    }
    console.log(JSON.stringify({ ts: new Date(event.scheduledTime).toISOString(), results }));
  },

  // Optional: a manual HTTP endpoint for debugging
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname === "/health") {
      return new Response("ok", { status: 200 });
    }
    if (url.pathname.startsWith("/dispatch/")) {
      const auth = request.headers.get("x-admin-token");
      if (!auth || auth !== env.ADMIN_TOKEN) return new Response("unauthorized", { status: 401 });
      const filename = url.pathname.replace("/dispatch/", "");
      if (!WORKFLOWS[filename]) return new Response("unknown workflow", { status: 404 });
      const r = await dispatchWorkflow(env, filename);
      return new Response(`dispatched ${filename} -> ${r.status}`, { status: r.status });
    }
    return new Response("Cool Weather pinger. See /health or POST /dispatch/<workflow>.yml.", { status: 200 });
  },
};

async function dispatchWorkflow(env, filename) {
  const url = `https://api.github.com/repos/${env.OWNER}/${env.REPO}/actions/workflows/${filename}/dispatches`;
  const r = await fetch(url, {
    method: "POST",
    headers: {
      "Authorization": `Bearer ${env.GITHUB_TOKEN}`,
      "Accept": "application/vnd.github+json",
      "X-GitHub-Api-Version": "2022-11-28",
      "User-Agent": "cool-weather-pinger/1.0",
    },
    body: JSON.stringify({ ref: env.REF }),
  });
  return { status: r.status };
}
