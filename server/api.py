"""Read-only HTTP API over the engine's JSON output.

    GET /api/live_engine.json      any top-level data/*.json file
    GET /api/variants/<name>.json  data/variants/*.json
    GET /api/health                payload ages and last scheduler runs

The engine rewrites its files in place, so a request can land mid-write.
Each file is parsed before it is served; if it is incomplete, the last good
copy is served instead.
"""
import json
import os
import re
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware

from server.config import DATA_DIR, STATUS_PATH

ORIGINS = os.environ.get(
    "COOLWEATHER_ORIGINS", "https://kwcool87.github.io").split(",")
NAME_RE = re.compile(r"^[A-Za-z0-9_]+\.json$")
# minutes after which each live payload counts as unhealthy
MAX_AGE_MIN = {"live_engine.json": 45, "live_nowcast.json": 45}

app = FastAPI(title="Cool Weather API", docs_url=None, redoc_url=None,
              openapi_url=None)
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS,
                   allow_methods=["GET"], allow_headers=["*"])

_good: dict = {}   # path -> (mtime_ns, bytes)


def _read(path):
    try:
        mtime = path.stat().st_mtime_ns
    except FileNotFoundError:
        raise HTTPException(404, "not found")
    cached = _good.get(path)
    if cached and cached[0] == mtime:
        return cached[1]
    body = path.read_bytes()
    try:
        json.loads(body)
    except ValueError:
        if cached:
            return cached[1]
        raise HTTPException(503, "payload is being written, retry")
    _good[path] = (mtime, body)
    return body


def _serve(path):
    return Response(_read(path), media_type="application/json",
                    headers={"Cache-Control": "no-store"})


# declared before the catch-all name route
@app.get("/api/health")
def health(response: Response):
    now = datetime.now(timezone.utc)
    files, ok = {}, True
    for name, limit in MAX_AGE_MIN.items():
        try:
            doc = json.loads(_read(DATA_DIR / name))
            issued = datetime.fromisoformat(
                doc["issuance_utc"].replace("Z", "+00:00"))
            age = round((now - issued).total_seconds() / 60, 1)
            fresh = age <= limit
            files[name] = {"issuance_utc": doc["issuance_utc"],
                           "age_min": age, "fresh": fresh,
                           "status": doc.get("status")}
        except (HTTPException, KeyError, ValueError) as e:
            fresh = False
            files[name] = {"fresh": False, "error": str(e)}
        ok = ok and fresh
    try:
        jobs = json.loads(STATUS_PATH.read_text())
    except (OSError, ValueError):
        jobs = {}
    response.headers["Cache-Control"] = "no-store"
    if not ok:
        response.status_code = 503
    return {"ok": ok, "now_utc": now.isoformat(), "files": files, "jobs": jobs}


@app.get("/api/variants/{name}")
def variant(name: str):
    if not NAME_RE.match(name):
        raise HTTPException(404, "not found")
    return _serve(DATA_DIR / "variants" / name)


@app.get("/api/{name}")
def data_file(name: str):
    if not NAME_RE.match(name):
        raise HTTPException(404, "not found")
    return _serve(DATA_DIR / name)
