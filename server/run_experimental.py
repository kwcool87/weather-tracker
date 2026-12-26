"""Runs fetch_experimental_precip.py within the server's limits.

The script calls load_archive() for every horizon, station and GEFS member,
which re-parses the whole archive (1.5 GB) each time, though every caller
keeps only APCP_srf records for one recent cycle. Here load_archive() returns
just the recent APCP_srf records and remembers them until a file changes.
Downloads use 2 workers, since each decodes a full model grid in memory.
"""
import functools
import json
from datetime import datetime, timedelta, timezone

from backtest import acquire, archive_loader

RECENT_DAYS = 5     # the oldest cycle the script can ask for is 48 h back
WORKERS = 2
_cache: dict = {}


def recent_archive(model, now=None):
    model_dir = archive_loader.DATA_ROOT / model
    if not model_dir.exists():
        return []
    today = (now or datetime.now(timezone.utc)).date()
    days = tuple((today - timedelta(days=i)).isoformat()
                 for i in range(RECENT_DAYS + 1))
    # month files are named by init month
    paths = [p for p in sorted(model_dir.glob("*.jsonl"))
             if p.stem in {d[:7] for d in days}]
    stamp = (days, tuple((p.name, p.stat().st_mtime_ns, p.stat().st_size)
                         for p in paths))
    if model in _cache and _cache[model][0] == stamp:
        return _cache[model][1]
    keyed = {}
    for p in paths:
        with open(p, encoding="utf-8") as fp:
            for line in fp:
                if "APCP_srf" not in line or not any(d in line for d in days):
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                k = (r.get("station_id"), r.get("model"),
                     r.get("init_datetime"), r.get("fxx"), r.get("variable"))
                if (None in k or k[4] != "APCP_srf"
                        or not k[2].startswith(days)):
                    continue
                keyed[k] = r
    records = list(keyed.values())
    _cache[model] = (stamp, records)
    return records


if __name__ == "__main__":
    archive_loader.load_archive = recent_archive
    acquire.run = functools.partial(acquire.run, max_workers=WORKERS)
    import fetch_experimental_precip
    fetch_experimental_precip.main()
