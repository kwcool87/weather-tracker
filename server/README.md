# Hosted Cool Weather service

- `api.py`: read-only API over `data/*.json`, public at `https://coolsoilconsulting.com/weather/api/`
- `scheduler.py`: runs the forecast jobs on a timer (replaces the GitHub Actions workflows)
- `run_experimental.py`: low-memory runner for `fetch_experimental_precip.py`
- `deploy/`: systemd units and the nginx snippet

On the server the code is in `/opt/coolweather/app`. `data/`, `backtest/data/`
and `backtest/cache/` are links into `/var/lib/coolweather`, left out of the
checkout with git sparse-checkout, so generated data never enters git.

Update: `runuser -u coolweather -- git -C /opt/coolweather/app pull`, then
`systemctl restart coolweather-api coolweather-scheduler`.

Run one batch job by hand (as `coolweather`, from the app folder):
`../venv/bin/python -m server.scheduler op-window`
