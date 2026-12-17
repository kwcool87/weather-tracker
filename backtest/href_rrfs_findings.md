# HREF / RRFS availability findings (2026-12-17)

Probe results from `backtest/href_rrfs_probe.py` run under
workflow `.github/workflows/href-rrfs-probe.yml`.

| Bucket                 | Status                                                       |
|------------------------|--------------------------------------------------------------|
| `noaa-href-pds`        | **DOES NOT EXIST** (NoSuchBucket)                            |
| `noaa-nbm-grib2-pds`   | ✓ exists — this is NBM blend, already in acquire catalogue  |
| `noaa-rrfs-pds`        | exists — only `retro_output_final/`, `rrfs_retro_maps/`,     |
|                        | `sample_rotlat_awips/`, `index.html` at the top level.       |
|                        | NOT an operational real-time archive at the common pattern.  |
| `noaa-hrrr-bdp-pds`    | ✓ existing HRRR archive                                      |
| `noaa-gefs-pds`        | ✓ existing GEFS archive                                      |

**Interpretation:**

- **HREF** historical archive does NOT appear to be published on
  NOAA Open Data at any of the obvious bucket names. HREF guidance
  is available via NOMADS realtime but no retrospective S3 archive
  is reachable from here. **Directive priority #3 for HREF is
  blocked externally.**
- **RRFS** is only available as "retro_output" demo/experimental
  data, not a daily operational archive comparable to HRRR. The
  operational RRFS replacement for HRRR appears NOT yet to have
  a public retrospective S3 archive.

**Fallback plan:**
- Use NBM (which we already acquire) as the primary probabilistic
  external benchmark. NBM is multi-model blended probability
  guidance from the NWS and serves a similar operational role.
- Continue with GEFS 31-member ensemble + HRRR deterministic as
  our native probability source.
- Revisit HREF/RRFS periodically; NOAA is migrating archives.

**Caveat on bucket names:**
- HREF might be published under a non-NOAA S3 path (NOMADS https
  download, NCEP ftp). Those are not directly accessible via boto3
  anonymous-signature and were not probed.
- If the user has a specific HREF archive URL, point to it and
  acquisition is straightforward (byte-range GRIB2 extraction).
