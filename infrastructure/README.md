# Infrastructure

Cool Weather runs as a dedicated service on the same Hetzner server that hosts the Cool Soil App, isolated under the `coolweather` user with its own storage (`/var/lib/coolweather/data/`), nginx reverse-proxy route (`https://coolsoilconsulting.com/weather/api/*`) and two systemd units (`coolweather-api`, `coolweather-scheduler`).

See `server/README.md` for the service layout, `server/scheduler.py` for the schedule, `server/deploy/` for the systemd and nginx snippets.

## What was here before (and why it's gone)

The `cloudflare-pinger/` directory used to live here. It was a Cloudflare Worker that pinged GitHub's `workflow_dispatch` API to work around GitHub Actions' unreliable `on: schedule:` cron. That whole pattern is **obsolete** now that the engine runs on Hetzner — the scheduler lives inside `coolweather-scheduler.service` and fires on APScheduler cron with sub-minute reliability, no GitHub involvement. The pinger has been removed.

If you are reading this from a running Cloudflare Worker deployment: **delete that Worker and revoke its GitHub PAT.** It is now a liability, not a dependency.
