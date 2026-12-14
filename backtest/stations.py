"""
Point locations for multi-location backtesting.

The live weather-tracker fetch runs at the ZIP 47341 centroid in Fountain
City, IN (39.9499, -84.9385) and takes its observations from the KRID
ASOS station ~13 miles south-west. For backtest continuity with the
existing 7 months of data, FTCY (the ZIP centroid) is the primary. The
other stations are at their own airport coordinates so forecast model
grid nearest-neighbour and ASOS observations both anchor to the same
point.

Each entry has:
  - id:      4-char station or location code
  - network: IEM network code when applicable (IN_ASOS, OH_ASOS, IL_ASOS)
             None for a non-station location like a ZIP centroid.
  - name:    human name
  - lat/lon: nearest decimal degrees from NOAA / USGS data
  - role:    "primary" (matches the live tracker) or "replica"

Keep additional stations ≥ ~100 km apart so day-to-day error correlation
does not trivialise a "multi-location" accuracy claim.
"""

STATIONS = [
    {"id": "FTCY", "network": None,       "name": "Fountain City ZIP 47341 (IN) — primary",
     "lat": 39.9499, "lon": -84.9385, "role": "primary"},
    {"id": "RID",  "network": "IN_ASOS",  "name": "Richmond Municipal (IN) — obs station",
     "lat": 39.7572, "lon": -84.8428, "role": "obs_only"},
    {"id": "IND",  "network": "IN_ASOS",  "name": "Indianapolis Int'l (IN)",
     "lat": 39.7173, "lon": -86.2944, "role": "replica"},
    {"id": "DAY",  "network": "OH_ASOS",  "name": "Dayton Int'l (OH)",
     "lat": 39.9024, "lon": -84.2194, "role": "replica"},
    {"id": "CMH",  "network": "OH_ASOS",  "name": "Columbus (OH)",
     "lat": 40.0000, "lon": -82.8928, "role": "replica"},
    {"id": "SPI",  "network": "IL_ASOS",  "name": "Springfield Abraham Lincoln (IL)",
     "lat": 39.8441, "lon": -89.6779, "role": "replica"},
]


def by_id(station_id: str) -> dict:
    for s in STATIONS:
        if s["id"] == station_id:
            return s
    raise KeyError(station_id)


def backtest_stations() -> list[dict]:
    """Stations we actually score on (primary + replicas; not obs-only ones)."""
    return [s for s in STATIONS if s["role"] in ("primary", "replica")]
