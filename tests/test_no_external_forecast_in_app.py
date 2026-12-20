"""Regression test: the application must not fetch any provider's
finished forecast at render time. Only our own live_engine.json plus
permitted observation sources (IEM ASOS, RainViewer radar) are allowed.

This is a nonnegotiable per directive #5: every predictive value
displayed in the application must originate from our independent
forecasting engine. The engine is permitted to use raw individually-
identified numerical models via Open-Meteo's `&models=` parameter, but
the browser is not.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
APP_FILE = ROOT / "index.html"


def test_app_exists():
    assert APP_FILE.exists(), "index.html missing"


def test_app_does_not_call_openmeteo_forecast_endpoint():
    """A direct call to /v1/forecast with no models= parameter is Open-Meteo's
    OWN BLENDED FORECAST, which is forbidden as an app data source."""
    src = APP_FILE.read_text()
    # Look for every api.open-meteo.com URL.
    om_calls = re.findall(r'https?://api\.open-meteo\.com/[^\s"\'<>)]*', src)
    for url in om_calls:
        # Strict rule: no Open-Meteo call is permitted from the browser,
        # whether blended or raw. Raw-model transport is done server-side
        # by the engine, not the app.
        pytest.fail(
            f"Forbidden Open-Meteo URL in index.html: {url!r}. "
            "The browser must read our live_engine.json, not Open-Meteo."
        )


def test_app_does_not_call_other_finished_forecast_providers():
    """No calls to NWS, NBM, AccuWeather, Weather.gov, Weather Underground, etc."""
    src = APP_FILE.read_text().lower()
    forbidden = [
        "api.weather.gov",
        "forecast.weather.gov",
        "api.accuweather.com",
        "dataservice.accuweather.com",
        "api.openweathermap.org",
        "api.weatherapi.com",
        "api.tomorrow.io",
        "api.weatherbit.io",
        "api.darksky.net",
    ]
    for host in forbidden:
        assert host not in src, (
            f"Forbidden finished-forecast host in index.html: {host}. "
            "Every predictive value must come from our engine."
        )


def test_app_reads_live_engine_json():
    """The app must actually load our engine's output."""
    src = APP_FILE.read_text()
    assert "live_engine.json" in src, (
        "index.html does not reference data/live_engine.json — "
        "the app must consume the engine's forecasts."
    )


def test_app_may_read_observed_radar():
    """RainViewer is observed radar imagery, which is permitted as an
    observation source per directive #2 (current observed conditions and
    observed radar do not need to be independently generated)."""
    # Just affirm the test exists; no assertion required.
    pass
