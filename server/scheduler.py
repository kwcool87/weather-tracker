"""Runs the forecasting jobs that used to be GitHub Actions workflows.

Times are UTC and copied from the workflow each job replaces; the live engine
and nowcast run every 15 minutes. Each job is a separate process, so a crash
or a memory leak in one cannot take the scheduler down.

Two lanes, one job at a time in each: `live` for the 15-minute jobs, `batch`
for everything that appends to the archives. The batch lane being serial is
what keeps two jobs from writing prospective_forecasts.jsonl at once.
"""
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone

from apscheduler.executors.pool import ThreadPoolExecutor
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

from server.config import CACHE_DIR, DATA_DIR, ROOT, STATUS_PATH

PY = sys.executable
MIN_FREE_GB = 15          # batch jobs stop below this; the disk is shared
CACHE_KEEP_HOURS = 48     # downloaded GRIB slices, re-fetchable
log = logging.getLogger("coolweather")
_lock = threading.Lock()


def _record(name, **fields):
    with _lock:
        try:
            status = json.loads(STATUS_PATH.read_text())
        except (OSError, ValueError):
            status = {}
        status[name] = fields
        tmp = STATUS_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(status, indent=2))
        os.replace(tmp, STATUS_PATH)


def run(name, commands, timeout_min):
    """Run each command in turn. A failure is logged and recorded, and the
    remaining commands still run, as the workflows' continue-on-error did."""
    started = datetime.now(timezone.utc)
    t0, codes = time.monotonic(), []
    for argv in commands:
        log.info("%s: start %s", name, " ".join(argv)[:120])
        try:
            code = subprocess.run([PY, *argv], cwd=ROOT,
                                  timeout=timeout_min * 60).returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
        codes.append(code)
    ok = all(c == 0 for c in codes)
    secs = round(time.monotonic() - t0, 1)
    (log.info if ok else log.error)("%s: exit %s in %ss", name, codes, secs)
    _record(name, ok=ok, exit=codes, started_utc=started.isoformat(),
            seconds=secs)


def batch(name, make_commands, timeout_min):
    free = shutil.disk_usage(DATA_DIR).free / 1e9
    if free < MIN_FREE_GB:
        log.error("%s: skipped, only %.1f GB free", name, free)
        _record(name, ok=False, exit=["low disk"],
                started_utc=datetime.now(timezone.utc).isoformat(), seconds=0)
        return
    run(name, make_commands(), timeout_min)


def _yesterday():
    return (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d")


def _nbm():
    d = _yesterday()
    return [["-m", "backtest.acquire", "--start", d, "--end", d,
             "--models", "nbm", "--cycles", "12", "--vars", "APCP_srf",
             "--max-workers", "2"]]


MRMS = """
import json, sys
from datetime import datetime, timezone
from backtest.mrms_hourly import acquire_hourly_mrms
d = datetime.strptime(sys.argv[1], "%Y-%m-%d").replace(tzinfo=timezone.utc)
print(json.dumps(acquire_hourly_mrms(d, d.replace(hour=23)), indent=2))
"""


def prune_cache():
    cutoff, removed = time.time() - CACHE_KEEP_HOURS * 3600, 0
    # resolve(): the cache is a symlink on the server, and rglob won't enter one
    for p in CACHE_DIR.resolve().rglob("*"):
        try:
            if p.is_file() and p.stat().st_mtime < cutoff:
                p.unlink()
                removed += 1
        except FileNotFoundError:
            pass
    log.info("prune-cache: removed %d files", removed)


# name, commands, timeout (min), hour, minute
BATCH_JOBS = [
    ("engine-v1", lambda: [["prospective_integrated_engine_v1.py"]], 30, "4,10,16,22", 30),
    ("experimental-precip", lambda: [["-m", "server.run_experimental"],
                                     ["experimental_accuracy.py"]], 30, "4,10,16,22", 31),
    ("rich-spatial", lambda: [["prospective_rich_spatial.py"]], 30, "5,11,17,23", 10),
    ("op-window", lambda: [["prospective_operating_windows.py"]], 30, "5,11,17,23", 15),
    ("mrms-daily", lambda: [["-c", MRMS, _yesterday()]], 45, "5", 0),
    ("nbm-daily", _nbm, 30, "6", 0),
    # Nowcast verification: scores archived nowcasts (3-6 h old) against
    # subsequently observed MRMS. Runs hourly at :22 past so it doesn't
    # collide with any 15-min lane fire or an on-the-hour batch job.
    ("nowcast-verification", lambda: [["-I", "engine/run_verification.py"]],
     10, "*", 22),
]


def build():
    s = BlockingScheduler(
        timezone="UTC",
        executors={"live": ThreadPoolExecutor(1), "batch": ThreadPoolExecutor(1)},
        job_defaults={"coalesce": True, "max_instances": 1,
                      "misfire_grace_time": 3600})
    now = datetime.now(timezone.utc)
    # nowcast first: the engine reads its output
    s.add_job(run, CronTrigger(minute="*/15", timezone="UTC"), id="live-nowcast",
              executor="live", next_run_time=now,
              args=["live-nowcast", [["-I", "engine/live_nowcast.py"]], 10])
    s.add_job(run, CronTrigger(minute="1-59/15", timezone="UTC"), id="live-engine",
              executor="live", next_run_time=now + timedelta(seconds=5),
              args=["live-engine", [["-I", "engine/live_engine.py"]], 10])
    for name, commands, timeout, hour, minute in BATCH_JOBS:
        s.add_job(batch, CronTrigger(hour=hour, minute=minute, timezone="UTC"),
                  id=name, executor="batch", args=[name, commands, timeout])
    s.add_job(prune_cache, CronTrigger(hour=3, timezone="UTC"),
              id="prune-cache", executor="batch")
    return s


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s %(message)s")
    # run one batch job by hand:  python -m server.scheduler op-window
    if len(sys.argv) > 1:
        for job in BATCH_JOBS:
            if job[0] == sys.argv[1]:
                batch(*job[:3])
                break
        else:
            sys.exit("unknown job; one of: " + ", ".join(j[0] for j in BATCH_JOBS))
    else:
        build().start()
