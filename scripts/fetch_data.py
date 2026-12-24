#!/usr/bin/env python3
"""Fetch, aggregate, pack, and verify primary-source 2025 EPA CAMPD & EIA-930 hourly datasets.

Default mode (`--verify`, or no flags) is STRICTLY READ-ONLY and fails closed if
`data/manifest.json` is missing/empty or if any pinned output file mismatches its
expected SHA-256 or byte count.

Use `--fetch` to download fresh primary-source CSVs from EPA CAMPD and EIA-930,
aggregate exact 2025 hourly regional panels, write binary inputs for `dist/mef_arm64`,
and update `data/manifest.json`.

Primary Sources (100% US Federal Government Public Domain):
  1. US EPA Clean Air Markets Program Data (CAMPD) Bulk Hourly Emissions (2025 annual):
     https://api.epa.gov/easey/bulk-files/emissions/hourly/state/emissions-hourly-2025-{ny,ca,tx,wv}.csv
     - Timestamps are Local Standard Time (LST), no DST transitions: 365 days x 24h = 8,760h.
     - Exact unit conversions:
         CO2 (lbs) = CO2 Mass (short tons) * 2000.0   (1 US short ton = 2,000 lbs exact)
         SO2 (lbs) = SO2 Mass (lbs)                   (direct stack CEMS lbs)
         NOx (lbs) = NOx Mass (lbs)                   (direct stack CEMS lbs)
         Gross Load (MWh) = Gross Load (MW) * 1.0 h   (hourly average MW integrated over 1h)
  2. US EIA Hourly Electric Grid Monitor (Form EIA-930, 2025 full year):
     https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_2025_Jan_Jun.csv
     https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_2025_Jul_Dec.csv
     - Aligned to EPA CAMPD LST via exact UTC-end-of-hour minus 1h minus fixed LST offset
       (NYIS: UTC-5 EST, CISO: UTC-8 PST, ERCO: UTC-6 CST).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import hashlib
import io
import json
import math
import pathlib
import struct
import sys
import urllib.request
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MANIFEST_PATH = DATA_DIR / "manifest.json"

MEF_MAGIC = 0x4D454653494C3031  # "MEFSIL01" in big-endian conceptual bytes
YEAR = 2025
DAYS_IN_YEAR = 365
HOURS_IN_YEAR = DAYS_IN_YEAR * 24  # 8,760 hours

SHORT_TON_TO_LBS = 2000.0
LBS_TO_KG = 0.45359237

CAMPD_STATES = [
    {"code": "NY", "ba": "NYIS", "name": "New York (NYISO)", "lst_offset_h": -5},
    {"code": "CA", "ba": "CISO", "name": "California (CAISO)", "lst_offset_h": -8},
    {"code": "TX", "ba": "ERCO", "name": "Texas (ERCOT)", "lst_offset_h": -6},
    {"code": "WV", "ba": "PJM-WV", "name": "West Virginia (PJM Coal-Heavy)", "lst_offset_h": -5},
]

EIA930_BAS = [
    {"code": "NY", "ba": "NYIS", "name": "NYISO (New York)", "lst_offset_h": -5},
    {"code": "CA", "ba": "CISO", "name": "CAISO (California)", "lst_offset_h": -8},
    {"code": "TX", "ba": "ERCO", "name": "ERCOT (Texas)", "lst_offset_h": -6},
]

EIA930_URLS = {
    "eia930_2025_h1": "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_2025_Jan_Jun.csv",
    "eia930_2025_h2": "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_2025_Jul_Dec.csv",
}


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_float(s: str) -> float:
    s = s.strip()
    if not s:
        return 0.0
    v = float(s)
    return v if math.isfinite(v) else 0.0


def _date_hour_to_idx(date_str: str, hour_int: int) -> int | None:
    """Convert YYYY-MM-DD and LST hour 0..23 into 0..8759 index for 2025."""
    y, m, d = int(date_str[0:4]), int(date_str[5:7]), int(date_str[8:10])
    if y != YEAR or not (0 <= hour_int <= 23):
        return None
    day_idx = (dt.date(y, m, d) - dt.date(YEAR, 1, 1)).days
    if not (0 <= day_idx < DAYS_IN_YEAR):
        return None
    return day_idx * 24 + hour_int


def _month_of_day_2025() -> list[int]:
    start = dt.date(YEAR, 1, 1)
    return [(start + dt.timedelta(days=d)).month - 1 for d in range(DAYS_IN_YEAR)]


def _stream_campd_state(state_code: str) -> tuple[dict[str, Any], dict[str, list[float]]]:
    url = f"https://api.epa.gov/easey/bulk-files/emissions/hourly/state/emissions-hourly-{YEAR}-{state_code.lower()}.csv"
    req = urllib.request.Request(
        url,
        headers={
            "Accept-Encoding": "gzip",
            "User-Agent": "mef-silicon/1.0 (energy-economics-research)",
        },
    )
    gross_load = [0.0] * HOURS_IN_YEAR
    co2_lbs = [0.0] * HOURS_IN_YEAR
    so2_lbs = [0.0] * HOURS_IN_YEAR
    nox_lbs = [0.0] * HOURS_IN_YEAR
    heat_mmbtu = [0.0] * HOURS_IN_YEAR
    active_units = [0] * HOURS_IN_YEAR

    raw_hasher = hashlib.sha256()
    uncompressed_bytes = 0
    row_count = 0
    operating_rows = 0
    missing_co2_when_loaded = 0
    unique_units: set[str] = set()

    with urllib.request.urlopen(req, timeout=180) as resp:
        etag = resp.headers.get("ETag", "").strip('"')
        last_mod = resp.headers.get("Last-Modified", "")
        is_gz = "gzip" in resp.headers.get("Content-Encoding", "").lower()

        class _HashingStream(io.RawIOBase):
            def __init__(self, inner: Any) -> None:
                self._inner = inner

            def readable(self) -> bool:
                return True

            def readinto(self, b: bytearray | memoryview) -> int:
                nonlocal uncompressed_bytes
                data = self._inner.read(len(b))
                if not data:
                    return 0
                raw_hasher.update(data)
                uncompressed_bytes += len(data)
                n = len(data)
                b[:n] = data
                return n

        decompressed = gzip.GzipFile(fileobj=resp) if is_gz else resp
        text_stream = io.TextIOWrapper(io.BufferedReader(_HashingStream(decompressed), buffer_size=1 << 20), encoding="utf-8", errors="replace", newline="")
        reader = csv.reader(text_stream)
        header = next(reader)
        col = {name.strip(): idx for idx, name in enumerate(header)}

        i_fac = col["Facility ID"]
        i_unit = col["Unit ID"]
        i_date = col["Date"]
        i_hour = col["Hour"]
        i_opt = col["Operating Time"]
        i_load = col["Gross Load (MW)"]
        i_so2 = col["SO2 Mass (lbs)"]
        i_co2 = col["CO2 Mass (short tons)"]
        i_nox = col["NOx Mass (lbs)"]
        i_heat = col["Heat Input (mmBtu)"]

        for row in reader:
            row_count += 1
            if len(row) <= i_heat:
                continue
            unique_units.add(f"{row[i_fac]}:{row[i_unit]}")
            t = _date_hour_to_idx(row[i_date], int(row[i_hour]))
            if t is None:
                continue
            opt = _parse_float(row[i_opt])
            gl = _parse_float(row[i_load])
            c2 = _parse_float(row[i_co2])
            s2 = _parse_float(row[i_so2])
            nx = _parse_float(row[i_nox])
            ht = _parse_float(row[i_heat])
            if opt > 0.0 or gl > 0.0 or c2 > 0.0:
                operating_rows += 1
                active_units[t] += 1
            if gl > 0.0 and not row[i_co2].strip():
                missing_co2_when_loaded += 1
            gross_load[t] += gl
            co2_lbs[t] += c2 * SHORT_TON_TO_LBS
            so2_lbs[t] += s2
            nox_lbs[t] += nx
            heat_mmbtu[t] += ht

    meta = {
        "url": url,
        "state": state_code,
        "etag": etag,
        "last_modified": last_mod,
        "uncompressed_bytes": uncompressed_bytes,
        "uncompressed_sha256": raw_hasher.hexdigest(),
        "total_unit_hour_rows": row_count,
        "operating_unit_hour_rows": operating_rows,
        "unique_cems_units": len(unique_units),
        "loaded_rows_missing_co2": missing_co2_when_loaded,
        "annual_gross_load_twh": round(sum(gross_load) / 1e6, 4),
        "annual_co2_m_short_tons": round(sum(co2_lbs) / (SHORT_TON_TO_LBS * 1e6), 4),
        "annual_so2_short_tons": round(sum(so2_lbs) / SHORT_TON_TO_LBS, 2),
        "annual_nox_short_tons": round(sum(nox_lbs) / SHORT_TON_TO_LBS, 2),
    }
    series = {
        "gross_load_mwh": gross_load,
        "co2_lbs": co2_lbs,
        "so2_lbs": so2_lbs,
        "nox_lbs": nox_lbs,
        "heat_mmbtu": heat_mmbtu,
        "active_units": [float(x) for x in active_units],
    }
    print(
        f"  [CAMPD {state_code}] {uncompressed_bytes / 1e6:6.1f} MB | {len(unique_units):3d} units | "
        f"{meta['annual_gross_load_twh']:6.2f} TWh | {meta['annual_co2_m_short_tons']:5.2f} Mt CO2 | "
        f"SO2={meta['annual_so2_short_tons']:8.1f} t | NOx={meta['annual_nox_short_tons']:8.1f} t"
    )
    return meta, series


def _parse_eia_utc(ts: str) -> dt.datetime | None:
    ts = ts.strip()
    if not ts:
        return None
    # Format: "01/01/2025 7:00:00 AM"
    return dt.datetime.strptime(ts, "%m/%d/%Y %I:%M:%S %p")


def _stream_eia930() -> tuple[dict[str, Any], dict[str, dict[str, list[float]]]]:
    ba_offsets = {b["ba"]: b["lst_offset_h"] for b in EIA930_BAS}
    data: dict[str, dict[str, list[float]]] = {}
    counts: dict[str, list[int]] = {}
    for ba in ba_offsets:
        data[ba] = {
            "demand_mwh": [math.nan] * HOURS_IN_YEAR,
            "net_gen_mwh": [math.nan] * HOURS_IN_YEAR,
            "interchange_mwh": [math.nan] * HOURS_IN_YEAR,
            "solar_mwh": [0.0] * HOURS_IN_YEAR,
            "wind_mwh": [0.0] * HOURS_IN_YEAR,
        }
        counts[ba] = [0] * HOURS_IN_YEAR

    sources_meta: dict[str, Any] = {}
    for key, url in EIA930_URLS.items():
        req = urllib.request.Request(
            url,
            headers={
                "Accept": "*/*",
                "User-Agent": "curl/8.7.1",
            },
        )
        hasher = hashlib.sha256()
        raw_bytes = 0
        with urllib.request.urlopen(req, timeout=180) as resp:
            etag = resp.headers.get("ETag", "").strip('"')
            last_mod = resp.headers.get("Last-Modified", "")
            is_gz = "gzip" in resp.headers.get("Content-Encoding", "").lower()
            payload = gzip.decompress(resp.read()) if is_gz else resp.read()
            hasher.update(payload)
            raw_bytes = len(payload)

        sources_meta[key] = {
            "url": url,
            "etag": etag,
            "last_modified": last_mod,
            "bytes": raw_bytes,
            "sha256": hasher.hexdigest(),
        }
        reader = csv.reader(io.StringIO(payload.decode("utf-8-sig", errors="replace"), newline=""))
        header = next(reader)
        col = {name.strip(): idx for idx, name in enumerate(header)}

        i_ba = col["Balancing Authority"]
        i_utc = col["UTC Time at End of Hour"]
        i_dem_adj = col["Demand (MW) (Adjusted)"]
        i_dem_imp = col["Demand (MW) (Imputed)"]
        i_dem_raw = col["Demand (MW)"]
        i_ng_adj = col["Net Generation (MW) (Adjusted)"]
        i_ng_imp = col["Net Generation (MW) (Imputed)"]
        i_ng_raw = col["Net Generation (MW)"]
        i_ti_adj = col["Total Interchange (MW) (Adjusted)"]
        i_ti_raw = col["Total Interchange (MW)"]
        # Solar & Wind adjusted columns (both standalone and integrated battery)
        solar_cols = [idx for name, idx in col.items() if "Solar" in name and "(Adjusted)" in name]
        wind_cols = [idx for name, idx in col.items() if "Wind" in name and "(Adjusted)" in name]

        for row in reader:
            if not row:
                continue
            ba = row[i_ba].strip()
            if ba not in ba_offsets:
                continue
            utc_end = _parse_eia_utc(row[i_utc])
            if utc_end is None:
                continue
            # Hour-beginning in fixed Local Standard Time (exact match to EPA CAMPD Hour 0..23 LST)
            lst_start = utc_end - dt.timedelta(hours=1) + dt.timedelta(hours=ba_offsets[ba])
            if lst_start.year != YEAR:
                continue
            day_idx = (lst_start.date() - dt.date(YEAR, 1, 1)).days
            t = day_idx * 24 + lst_start.hour
            if not (0 <= t < HOURS_IN_YEAR):
                continue

            dem_s = row[i_dem_adj].strip() or row[i_dem_imp].strip() or row[i_dem_raw].strip()
            ng_s = row[i_ng_adj].strip() or row[i_ng_imp].strip() or row[i_ng_raw].strip()
            ti_s = row[i_ti_adj].strip() or row[i_ti_raw].strip()
            if dem_s:
                dv = float(dem_s)
                if dv > 0.0:
                    data[ba]["demand_mwh"][t] = dv
                    counts[ba][t] += 1
            if ng_s:
                nv = float(ng_s)
                if nv > 0.0:
                    data[ba]["net_gen_mwh"][t] = nv
            if ti_s:
                data[ba]["interchange_mwh"][t] = float(ti_s)
            data[ba]["solar_mwh"][t] = sum(_parse_float(row[c]) for c in solar_cols if c < len(row))
            data[ba]["wind_mwh"][t] = sum(_parse_float(row[c]) for c in wind_cols if c < len(row))

    # Flag isolated >50% single-hour telemetry glitches in demand/net_gen (e.g. CISO 2025-07-31 h12)
    glitches_repaired: dict[str, list[dict[str, Any]]] = {ba: [] for ba in ba_offsets}
    start_date = dt.date(YEAR, 1, 1)
    for ba in ba_offsets:
        for field in ("demand_mwh", "net_gen_mwh"):
            arr = data[ba][field]
            for i in range(1, HOURS_IN_YEAR - 1):
                if math.isfinite(arr[i]) and math.isfinite(arr[i - 1]) and math.isfinite(arr[i + 1]):
                    nbr = 0.5 * (arr[i - 1] + arr[i + 1])
                    if nbr > 0.0 and abs(arr[i] - nbr) > 0.45 * nbr and abs(arr[i - 1] - arr[i + 1]) < 0.15 * nbr:
                        d_gl = start_date + dt.timedelta(days=i // 24)
                        glitches_repaired[ba].append(
                            {"field": field, "date_lst": d_gl.isoformat(), "hour_lst": i % 24, "raw_mw": arr[i], "repaired_mw": round(nbr, 2)}
                        )
                        arr[i] = math.nan

    # Linearly interpolate missing or flagged telemetry-dropout hours and record exact counts
    missing_summary: dict[str, dict[str, int]] = {}
    for ba in ba_offsets:
        missing_summary[ba] = {}
        for field in ("demand_mwh", "net_gen_mwh", "interchange_mwh"):
            arr = data[ba][field]
            miss = [i for i, v in enumerate(arr) if not math.isfinite(v)]
            missing_summary[ba][field] = len(miss)
            if miss:
                for i in miss:
                    lo = i - 1
                    while lo >= 0 and not math.isfinite(arr[lo]):
                        lo -= 1
                    hi = i + 1
                    while hi < HOURS_IN_YEAR and not math.isfinite(arr[hi]):
                        hi += 1
                    if lo >= 0 and hi < HOURS_IN_YEAR:
                        frac = (i - lo) / (hi - lo)
                        arr[i] = arr[lo] + frac * (arr[hi] - arr[lo])
                    elif lo >= 0:
                        arr[i] = arr[lo]
                    elif hi < HOURS_IN_YEAR:
                        arr[i] = arr[hi]
                    else:
                        raise RuntimeError(f"All values missing for {ba}.{field}")
        print(
            f"  [EIA-930 {ba}] missing_or_repaired={missing_summary[ba]} glitches={len(glitches_repaired[ba])} | "
            f"mean_demand={sum(data[ba]['demand_mwh']) / HOURS_IN_YEAR:7.1f} MW | "
            f"mean_solar={sum(data[ba]['solar_mwh']) / HOURS_IN_YEAR:6.1f} MW | "
            f"mean_wind={sum(data[ba]['wind_mwh']) / HOURS_IN_YEAR:6.1f} MW"
        )

    return {
        "sources": sources_meta,
        "missing_or_repaired_hours": missing_summary,
        "telemetry_glitches_repaired": glitches_repaired,
    }, data


def pack_mef_binary(
    out_path: pathlib.Path,
    g_regions: list[list[float]],
    e_regions: list[list[list[float]]],
    month_of_day: list[int],
    nw_lags: int = 48,
    w_days: int = 90,
    n_boot: int = 1000,
    seed: int = 20261224,
) -> dict[str, Any]:
    """Pack canonical MEFSIL01 little-endian binary input file."""
    R = len(g_regions)
    P = len(e_regions[0])
    D = len(month_of_day)
    T = 24 * D
    assert all(len(g) == T for g in g_regions)
    assert all(len(er) == P and all(len(ep) == T for ep in er) for er in e_regions)

    buf = bytearray()
    buf.extend(struct.pack("<8Q", MEF_MAGIC, R, P, D, nw_lags, w_days, n_boot, seed))
    buf.extend(struct.pack(f"<{D}Q", *month_of_day))
    for r in range(R):
        buf.extend(struct.pack(f"<{T}d", *g_regions[r]))
    for r in range(R):
        for p in range(P):
            buf.extend(struct.pack(f"<{T}d", *e_regions[r][p]))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(buf))
    return {
        "path": out_path.relative_to(ROOT).as_posix(),
        "bytes": len(buf),
        "sha256": sha256_file(out_path),
        "R": R,
        "P": P,
        "D": D,
        "T": T,
        "nw_lags": nw_lags,
        "w_days": w_days,
        "n_boot": n_boot,
        "seed": seed,
    }


def fetch_and_build() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("Streaming real 2025 US EPA CAMPD hourly CEMS unit-level files (NY, CA, TX, WV)...")
    campd_meta: dict[str, Any] = {}
    campd_series: dict[str, dict[str, list[float]]] = {}
    for st in CAMPD_STATES:
        code = st["code"]
        meta, series = _stream_campd_state(code)
        campd_meta[code] = meta
        campd_series[code] = series

    print("Streaming real 2025 US EIA-930 hourly balancing authority files (Jan-Jun & Jul-Dec)...")
    eia_meta, eia_series = _stream_eia930()

    # Write LF-normalized aggregated hourly CSVs
    campd_csv = DATA_DIR / "campd_hourly_2025.csv"
    start_date = dt.date(YEAR, 1, 1)
    with campd_csv.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["region", "date_lst", "hour_lst", "month", "gross_load_mwh", "co2_lbs", "so2_lbs", "nox_lbs", "heat_mmbtu", "active_units"])
        for st in CAMPD_STATES:
            code = st["code"]
            s = campd_series[code]
            for t in range(HOURS_IN_YEAR):
                d = start_date + dt.timedelta(days=t // 24)
                h = t % 24
                w.writerow(
                    [
                        code,
                        d.isoformat(),
                        h,
                        d.month,
                        f"{s['gross_load_mwh'][t]:.4f}",
                        f"{s['co2_lbs'][t]:.4f}",
                        f"{s['so2_lbs'][t]:.4f}",
                        f"{s['nox_lbs'][t]:.4f}",
                        f"{s['heat_mmbtu'][t]:.4f}",
                        int(s["active_units"][t]),
                    ]
                )

    eia_csv = DATA_DIR / "eia930_hourly_2025.csv"
    with eia_csv.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["ba", "state", "date_lst", "hour_lst", "month", "demand_mwh", "net_gen_mwh", "interchange_mwh", "solar_mwh", "wind_mwh", "campd_gross_load_mwh", "co2_lbs", "so2_lbs", "nox_lbs"])
        for b in EIA930_BAS:
            ba = b["ba"]
            code = b["code"]
            es = eia_series[ba]
            cs = campd_series[code]
            for t in range(HOURS_IN_YEAR):
                d = start_date + dt.timedelta(days=t // 24)
                h = t % 24
                w.writerow(
                    [
                        ba,
                        code,
                        d.isoformat(),
                        h,
                        d.month,
                        f"{es['demand_mwh'][t]:.4f}",
                        f"{es['net_gen_mwh'][t]:.4f}",
                        f"{es['interchange_mwh'][t]:.4f}",
                        f"{es['solar_mwh'][t]:.4f}",
                        f"{es['wind_mwh'][t]:.4f}",
                        f"{cs['gross_load_mwh'][t]:.4f}",
                        f"{cs['co2_lbs'][t]:.4f}",
                        f"{cs['so2_lbs'][t]:.4f}",
                        f"{cs['nox_lbs'][t]:.4f}",
                    ]
                )

    month_of_day = _month_of_day_2025()

    # Binary 1: 4-region EPA CAMPD Fossil Gross-Load Panel (NY, CA, TX, WV)
    g_campd = [campd_series[st["code"]]["gross_load_mwh"] for st in CAMPD_STATES]
    e_campd = [
        [
            campd_series[st["code"]]["co2_lbs"],
            campd_series[st["code"]]["so2_lbs"],
            campd_series[st["code"]]["nox_lbs"],
        ]
        for st in CAMPD_STATES
    ]
    bin_campd_meta = pack_mef_binary(
        DATA_DIR / "mef_campd_2025.bin",
        g_campd,
        e_campd,
        month_of_day,
        nw_lags=48,
        w_days=90,
        n_boot=1000,
        seed=20261224,
    )

    # Binary 2: 3-BA EIA-930 System-Demand + EPA CAMPD Emissions Panel (NYIS, CISO, ERCO)
    g_eia = [eia_series[b["ba"]]["demand_mwh"] for b in EIA930_BAS]
    e_eia = [
        [
            campd_series[b["code"]]["co2_lbs"],
            campd_series[b["code"]]["so2_lbs"],
            campd_series[b["code"]]["nox_lbs"],
        ]
        for b in EIA930_BAS
    ]
    bin_eia_meta = pack_mef_binary(
        DATA_DIR / "mef_eia930_2025.bin",
        g_eia,
        e_eia,
        month_of_day,
        nw_lags=48,
        w_days=90,
        n_boot=1000,
        seed=20261224,
    )

    manifest = {
        "dataset": "US EPA CAMPD (2025 Annual CEMS Hourly) + US EIA-930 (2025 Hourly Balancing Authority Grid Monitor)",
        "vintage_checked_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "year": YEAR,
        "days": DAYS_IN_YEAR,
        "hours_per_region": HOURS_IN_YEAR,
        "timezone_alignment": (
            "EPA CAMPD reports Local Standard Time (LST) year-round with no DST shift (365x24=8,760 hours). "
            "EIA-930 UTC Time at End of Hour is shifted by -1h (hour-beginning) plus each BA's fixed LST offset "
            "(NYIS=UTC-5 EST, CISO=UTC-8 PST, ERCO=UTC-6 CST) for exact hour-for-hour alignment."
        ),
        "units": {
            "load": "MWh (CAMPD: hourly Gross Load MW x 1h; EIA-930: hourly Adjusted System Demand MW x 1h)",
            "co2": "lbs (exact conversion: CAMPD CO2 Mass short tons x 2000.0; metric: 1 lb/MWh = 0.45359237 kg/MWh)",
            "so2": "lbs (direct CAMPD CEMS stack SO2 Mass lbs)",
            "nox": "lbs (direct CAMPD CEMS stack NOx Mass lbs)",
            "mef": "lbs/MWh (multiply by 0.45359237 for kg/MWh)",
        },
        "regions_campd": [st["code"] for st in CAMPD_STATES],
        "regions_eia930": [b["ba"] for b in EIA930_BAS],
        "pollutants": ["CO2", "SO2", "NOx"],
        "citations": [
            "Graff Zivin, J. S., Kotchen, M. J., & Mansur, E. T. (2014). Spatial and temporal heterogeneity of marginal emissions: Implications for electric cars and other electricity-shifting policies. Journal of Economic Behavior & Organization, 107, 248-268.",
            "Holland, S. P., Mansur, E. T., Muller, N. Z., & Yates, A. J. (2016). Are There Environmental Benefits from Driving Electric Vehicles? The Importance of Local Factors. American Economic Review, 106(12), 3700-3729.",
            "Holland, S. P., Kotchen, M. J., Mansur, E. T., & Yates, A. J. (2022). Why marginal CO2 emissions are not decreasing for US electricity: Estimates and implications for climate policy. PNAS, 119(8), e2116632119.",
            "US Environmental Protection Agency (2026). Clean Air Markets Program Data (CAMPD) 2025 Hourly Emissions Bulk Files.",
            "US Energy Information Administration (2026). Hourly Electric Grid Monitor (Form EIA-930) 2025 Six-Month Balance Files.",
        ],
        "primary_sources": {
            "epa_campd_2025": campd_meta,
            "eia930_2025": eia_meta,
        },
        "outputs": {
            "campd_hourly_csv": {
                "path": campd_csv.relative_to(ROOT).as_posix(),
                "bytes": campd_csv.stat().st_size,
                "sha256": sha256_file(campd_csv),
                "rows": len(CAMPD_STATES) * HOURS_IN_YEAR,
            },
            "eia930_hourly_csv": {
                "path": eia_csv.relative_to(ROOT).as_posix(),
                "bytes": eia_csv.stat().st_size,
                "sha256": sha256_file(eia_csv),
                "rows": len(EIA930_BAS) * HOURS_IN_YEAR,
            },
            "campd_binary": bin_campd_meta,
            "eia930_binary": bin_eia_meta,
        },
    }

    with MANIFEST_PATH.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    print(f"Wrote {MANIFEST_PATH} ({MANIFEST_PATH.stat().st_size:,} B)")
    return 0


def verify_manifest() -> int:
    """Read-only verification of data/manifest.json and all pinned output files (fail closed)."""
    if not MANIFEST_PATH.is_file():
        print(f"FAIL: missing manifest {MANIFEST_PATH}", file=sys.stderr)
        return 1
    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"FAIL: invalid JSON in {MANIFEST_PATH}: {exc}", file=sys.stderr)
        return 1

    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict) or not outputs:
        print("FAIL: manifest.outputs is missing or empty", file=sys.stderr)
        return 1

    sources = manifest.get("primary_sources")
    if not isinstance(sources, dict) or not sources.get("epa_campd_2025") or not sources.get("eia930_2025"):
        print("FAIL: manifest.primary_sources is incomplete", file=sys.stderr)
        return 1

    verified = 0
    for key, info in outputs.items():
        rel = info.get("path")
        exp_bytes = info.get("bytes")
        exp_sha = info.get("sha256")
        if not rel or not isinstance(exp_bytes, int) or exp_bytes <= 0 or not isinstance(exp_sha, str) or len(exp_sha) != 64:
            print(f"FAIL: malformed manifest entry for {key}", file=sys.stderr)
            return 1
        p = ROOT / rel
        if not p.is_file():
            print(f"FAIL: missing pinned file {rel}", file=sys.stderr)
            return 1
        actual_bytes = p.stat().st_size
        actual_sha = sha256_file(p)
        if actual_bytes != exp_bytes or actual_sha != exp_sha:
            print(
                f"FAIL: SHA-256/size mismatch for {rel}: "
                f"expected ({exp_bytes} B, {exp_sha}), got ({actual_bytes} B, {actual_sha})",
                file=sys.stderr,
            )
            return 1
        verified += 1

    print(
        f"PASS: verified {verified} pinned outputs in {MANIFEST_PATH.name} "
        f"(EPA CAMPD 2025 + EIA-930 2025, {manifest['hours_per_region']}h/region, read-only)"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch or verify 2025 EPA CAMPD & EIA-930 datasets.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Read-only manifest & SHA-256 verification (default).")
    mode.add_argument("--fetch", action="store_true", help="Download primary EPA CAMPD & EIA-930 files and rebuild manifest.")
    args = parser.parse_args()

    if args.fetch:
        return fetch_and_build()
    return verify_manifest()


if __name__ == "__main__":
    raise SystemExit(main())
