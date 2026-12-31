"""Fetch real USGS stream-gauge daily discharge/stage records to anchor flood windows."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any


def fetch_gauge_extremes(
    site_id: str,
    start_dt: str = "2018-01-01",
    end_dt: str = "2023-12-31",
    timeout: int = 20,
) -> dict[str, Any]:
    """Query USGS NWIS daily values API and return verified peak and low-flow dates."""
    url = (
        "https://waterservices.usgs.gov/nwis/dv/"
        f"?format=json&sites={site_id}&startDT={start_dt}&endDT={end_dt}&parameterCd=00060,00065"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "understory-flood/0.1 (research)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read())

    series_list = payload.get("value", {}).get("timeSeries", [])
    if not series_list:
        return {"site_id": site_id, "status": "no_series"}

    # Prefer discharge (00060), else gage height (00065)
    chosen = None
    for ts in series_list:
        code = ts.get("variable", {}).get("variableCode", [{}])[0].get("value")
        if code == "00060":
            chosen = ts
            break
    if chosen is None:
        chosen = series_list[0]

    raw_vals = chosen.get("values", [{}])[0].get("value", [])
    parsed = [
        (float(v["value"]), v["dateTime"][:10])
        for v in raw_vals
        if v.get("value") not in ("", None, "-999999")
    ]
    if not parsed:
        return {"site_id": site_id, "status": "empty"}

    peak_val, peak_date = max(parsed)
    low_val, low_date = min(parsed)
    var_name = chosen.get("variable", {}).get("variableName", "")
    unit = chosen.get("variable", {}).get("unit", {}).get("unitCode", "")
    return {
        "site_id": site_id,
        "status": "ok",
        "n_days": len(parsed),
        "variable": var_name,
        "unit": unit,
        "peak_date": peak_date,
        "peak_value": peak_val,
        "low_date": low_date,
        "low_value": low_val,
    }


def save_all_gauge_records(basins: dict[str, dict[str, Any]], out_path: Path) -> list[dict[str, Any]]:
    records = []
    for name, cfg in basins.items():
        sid = cfg.get("usgs_gauge_id")
        if not sid:
            continue
        try:
            rec = fetch_gauge_extremes(sid)
        except Exception as exc:
            rec = {"site_id": sid, "status": "error", "error": str(exc)}
        rec["basin"] = name
        rec["gauge_name"] = cfg.get("usgs_gauge_name", "")
        records.append(rec)
        if rec.get("status") == "ok":
            print(
                f"  [OK] {name:16s} ({sid}) | PEAK={rec['peak_date']} ({rec['peak_value']:,.1f} {rec['unit']}) "
                f"| LOW={rec['low_date']} ({rec['low_value']:,.1f} {rec['unit']}) | n={rec['n_days']}d"
            )
        else:
            print(f"  [--] {name:16s} ({sid}) | {rec.get('status')}: {rec.get('error', '')}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(records, indent=2))
    return records
