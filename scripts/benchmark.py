#!/usr/bin/env python3
"""Interleaved matched-workload benchmark & empirical receipt generator for mef-silicon.

Writes `data/benchmark_results.json` with:
  - Machine, OS, compiler, Python/NumPy/statsmodels versions, live CNTFRQ_EL0 per binary
  - Binary SHA-256, byte size, measured NEON .2d/.16b opcode & svc #0x80 counts
  - NaN-safe dynamically computed FP64 parity errors, exact worst-error location, and
    error-driven parity classes (never conditioned on bootstrap count)
  - Full 12-pair (4 regions x 3 pollutants) statsmodels OLS(HAC) cross-check receipt
  - Interleaved multi-rep compute-only timings across ARM64 NEON, matched NEON-C
    (Barrett + 3-rep x 4-hour microkernel), Scalar-C, and Python NumPy
  - Full 2025 EPA CAMPD & EIA-930 empirical MEF curves, 95% block-bootstrap bands,
    Newey-West HAC SEs, and 90-day rolling MEF trajectories for 1:1 plotting and README tables
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import platform
import re
import subprocess
import sys
import tempfile
from typing import Any

# Force single-threaded BLAS/Accelerate so Python/NumPy matches single-threaded ARM64/C
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import statsmodels

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.mef_oracle import (
    load_binary_file,
    pack_input,
    run_mef_oracle,
    unpack_output,
    verify_with_statsmodels,
)

ARM64_BIN = ROOT / "dist" / "mef_arm64"
NEON_C_BIN = ROOT / "build" / "mef_c_simd"
SCALAR_C_BIN = ROOT / "build" / "mef_c"
OUT_JSON = ROOT / "data" / "benchmark_results.json"

PARITY_KEYS = (
    "beta_fd",
    "se_fd_nw",
    "beta_fe",
    "se_fe_nw",
    "boot_se",
    "boot_lo95",
    "boot_hi95",
    "scalars",
    "beta_roll",
)


def _sysctl(key: str) -> str:
    res = subprocess.run(["sysctl", "-n", key], check=False, capture_output=True, text=True)
    return res.stdout.strip() if res.returncode == 0 else "unknown"


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _compute_errors(
    got: dict[str, Any],
    ref: dict[str, Any],
    regions: list[str],
    pollutants: list[str],
) -> dict[str, Any]:
    """NaN-safe FP64 parity comparison assigning parity class strictly by measured error."""
    if got["boot_resampled_draws"] != ref["boot_resampled_draws"] or got["boot_degen_hours"] != ref["boot_degen_hours"]:
        raise RuntimeError(
            f"Bootstrap degenerate counter mismatch: got=({got['boot_resampled_draws']}, {got['boot_degen_hours']}) "
            f"vs ref=({ref['boot_resampled_draws']}, {ref['boot_degen_hours']})"
        )

    max_abs = 0.0
    max_rel = 0.0
    worst_loc: dict[str, Any] = {}
    for k in PARITY_KEYS:
        a = np.asarray(got[k], dtype=np.float64)
        b = np.asarray(ref[k], dtype=np.float64)
        if a.shape != b.shape:
            raise RuntimeError(f"Shape mismatch on {k}: {a.shape} vs {b.shape}")
        if a.size == 0:
            if k == "beta_roll" and got["N_win"] == 0:
                continue
            raise RuntimeError(f"Unexpected empty array for parity key {k}")
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            return {
                "max_abs_err": float("nan"),
                "max_rel_err": float("nan"),
                "parity_class": "FAIL",
                "worst_location": {"field": k, "reason": "non-finite value detected"},
            }
        diff = np.abs(a - b)
        rel = diff / np.maximum(1.0, np.abs(b))
        cur_abs = float(diff.max())
        flat_idx = int(np.argmax(rel))
        cur_rel = float(rel.flat[flat_idx])
        max_abs = max(max_abs, cur_abs)
        if cur_rel >= max_rel:
            max_rel = cur_rel
            unr = tuple(int(x) for x in np.unravel_index(flat_idx, rel.shape))
            loc: dict[str, Any] = {
                "field": k,
                "region": regions[unr[0]],
                "pollutant": pollutants[unr[1]],
                "index": list(unr[2:]),
            }
            if k == "beta_roll" and len(unr) == 4:
                loc["window_idx"] = unr[2]
                loc["hour_lst"] = unr[3]
            elif len(unr) == 3:
                loc["hour_or_scalar_idx"] = unr[2]
            worst_loc = loc

    # Assign parity class strictly by measured relative error (never by bootstrap count!)
    if max_rel < 1e-12:
        pclass = "A"
    elif max_rel < 1e-9:
        pclass = "B"
    else:
        pclass = "FAIL"

    return {
        "max_abs_err": max_abs,
        "max_rel_err": max_rel,
        "parity_class": pclass,
        "worst_location": worst_loc,
    }


def _run_bin(exe: pathlib.Path, in_p: pathlib.Path, out_p: pathlib.Path) -> dict[str, Any]:
    subprocess.run([str(exe), str(in_p), str(out_p)], check=True, capture_output=True)
    return unpack_output(out_p.read_bytes())


def _interleaved_bench(
    inp: dict[str, Any],
    *,
    label: str,
    regions: list[str],
    pollutants: list[str],
    n_boot: int,
    n_trials: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    raw_in = pack_input(
        inp["G"],
        inp["E"],
        inp["month_of_day"],
        nw_lags=inp["L"],
        w_days=inp["W_days"],
        n_boot=n_boot,
        seed=inp["seed"],
    )
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        in_p = tdp / "in.bin"
        out_p = tdp / "out.bin"
        in_p.write_bytes(raw_in)

        # Warmup + parity check
        ora_ref = run_mef_oracle(
            inp["G"],
            inp["E"],
            inp["month_of_day"],
            nw_lags=inp["L"],
            w_days=inp["W_days"],
            n_boot=n_boot,
            seed=inp["seed"],
        )
        arm_ref = _run_bin(ARM64_BIN, in_p, out_p)
        neon_ref = _run_bin(NEON_C_BIN, in_p, out_p)
        scal_ref = _run_bin(SCALAR_C_BIN, in_p, out_p)

        parity = {
            "arm64_vs_oracle": _compute_errors(arm_ref, ora_ref, regions, pollutants),
            "arm64_vs_neon_c": _compute_errors(arm_ref, neon_ref, regions, pollutants),
            "arm64_vs_scalar_c": _compute_errors(arm_ref, scal_ref, regions, pollutants),
        }
        cntfrq = {
            "arm64": int(arm_ref["cntfrq_hz"]),
            "neon_c": int(neon_ref["cntfrq_hz"]),
            "scalar_c": int(scal_ref["cntfrq_hz"]),
        }

        engines = ["arm64", "neon_c", "scalar_c", "python"]
        samples: dict[str, list[float]] = {e: [] for e in engines}
        for trial in range(n_trials):
            order = engines[trial % len(engines) :] + engines[: trial % len(engines)]
            for eng in order:
                if eng == "arm64":
                    samples[eng].append(float(_run_bin(ARM64_BIN, in_p, out_p)["compute_ms"]))
                elif eng == "neon_c":
                    samples[eng].append(float(_run_bin(NEON_C_BIN, in_p, out_p)["compute_ms"]))
                elif eng == "scalar_c":
                    samples[eng].append(float(_run_bin(SCALAR_C_BIN, in_p, out_p)["compute_ms"]))
                else:
                    r = run_mef_oracle(
                        inp["G"],
                        inp["E"],
                        inp["month_of_day"],
                        nw_lags=inp["L"],
                        w_days=inp["W_days"],
                        n_boot=n_boot,
                        seed=inp["seed"],
                    )
                    samples[eng].append(float(r["compute_ms"]))

    stats: dict[str, dict[str, float]] = {}
    for eng, vals in samples.items():
        arr = np.array(vals, dtype=np.float64)
        med = float(np.median(arr))
        stats[eng] = {
            "median_ms": med,
            "p25_ms": float(np.percentile(arr, 25)),
            "p75_ms": float(np.percentile(arr, 75)),
            "min_ms": float(arr.min()),
            "max_ms": float(arr.max()),
        }

    med_arm = stats["arm64"]["median_ms"]
    entry = {
        "label": label,
        "R": inp["R"],
        "P": inp["P"],
        "D": inp["D"],
        "T": inp["T"],
        "L": inp["L"],
        "W_days": inp["W_days"],
        "N_win": int(arm_ref["N_win"]),
        "B": n_boot,
        "n_trials": n_trials,
        "boot_resampled_draws": int(arm_ref["boot_resampled_draws"]),
        "boot_degen_hours": int(arm_ref["boot_degen_hours"]),
        "cntfrq_hz": cntfrq,
        "timings": stats,
        "speedups": {
            "arm64_vs_neon_c": stats["neon_c"]["median_ms"] / med_arm,
            "arm64_vs_scalar_c": stats["scalar_c"]["median_ms"] / med_arm,
            "arm64_vs_python": stats["python"]["median_ms"] / med_arm,
        },
        "parity": parity,
    }
    return entry, arm_ref


def _pack_empirical(res: dict[str, Any], regions: list[str], pollutants: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {"regions": regions, "pollutants": pollutants, "N_win": int(res["N_win"]), "data": {}}
    for r, rg in enumerate(regions):
        out["data"][rg] = {}
        for p, pol in enumerate(pollutants):
            sc = res["scalars"][r, p]
            roll = res["beta_roll"][r, p]  # (N_win, 24)
            out["data"][rg][pol] = {
                "beta_fd": [round(float(x), 6) for x in res["beta_fd"][r, p]],
                "se_fd_nw": [round(float(x), 6) for x in res["se_fd_nw"][r, p]],
                "beta_fe": [round(float(x), 6) for x in res["beta_fe"][r, p]],
                "se_fe_nw": [round(float(x), 6) for x in res["se_fe_nw"][r, p]],
                "boot_se": [round(float(x), 6) for x in res["boot_se"][r, p]],
                "boot_lo95": [round(float(x), 6) for x in res["boot_lo95"][r, p]],
                "boot_hi95": [round(float(x), 6) for x in res["boot_hi95"][r, p]],
                "beta_fd_pool": round(float(sc[0]), 6),
                "se_fd_pool_nw": round(float(sc[1]), 6),
                "beta_fe_pool": round(float(sc[2]), 6),
                "se_fe_pool_nw": round(float(sc[3]), 6),
                "peak_mean_fd": round(float(sc[4]), 6),
                "offpeak_mean_fd": round(float(sc[5]), 6),
                "peak_offpeak_diff": round(float(sc[6]), 6),
                "peak_offpeak_boot_se": round(float(sc[7]), 6),
                "peak_offpeak_boot_lo95": round(float(sc[8]), 6),
                "peak_offpeak_boot_hi95": round(float(sc[9]), 6),
                "roll_all_mean": [round(float(x), 4) for x in roll.mean(axis=1)] if roll.size else [],
                "roll_peak_mean": [round(float(x), 4) for x in roll[:, 16:21].mean(axis=1)] if roll.size else [],
                "roll_offpeak_mean": [round(float(x), 4) for x in roll[:, 0:6].mean(axis=1)] if roll.size else [],
                "roll_midday_mean": [round(float(x), 4) for x in roll[:, 11:15].mean(axis=1)] if roll.size else [],
            }
    return out


def _verify_all_statsmodels_campd(
    campd_in: dict[str, Any],
    arm_out: dict[str, Any],
    regions: list[str],
    pollutants: list[str],
) -> dict[str, Any]:
    """Cross-verify ALL 12 CAMPD (region x pollutant) pairs against statsmodels.OLS(HAC)."""
    per_pair: dict[str, float] = {}
    overall_max_fd = 0.0
    overall_max_fe = 0.0
    for r, rg in enumerate(regions):
        for p, pol in enumerate(pollutants):
            sm_ref = verify_with_statsmodels(
                campd_in["G"][r], campd_in["E"][r, p], campd_in["month_of_day"], nw_lags=campd_in["L"]
            )
            err_fd = max(
                float(np.max(np.abs(arm_out["beta_fd"][r, p] - sm_ref["beta_fd"]) / np.maximum(1.0, np.abs(sm_ref["beta_fd"])))),
                float(np.max(np.abs(arm_out["se_fd_nw"][r, p] - sm_ref["se_fd_nw"]) / np.maximum(1.0, np.abs(sm_ref["se_fd_nw"])))),
                float(abs(arm_out["scalars"][r, p, 0] - sm_ref["beta_fd_pool"]) / max(1.0, abs(sm_ref["beta_fd_pool"]))),
                float(abs(arm_out["scalars"][r, p, 1] - sm_ref["se_fd_pool_nw"]) / max(1.0, abs(sm_ref["se_fd_pool_nw"]))),
            )
            err_fe = max(
                float(np.max(np.abs(arm_out["beta_fe"][r, p] - sm_ref["beta_fe"]) / np.maximum(1.0, np.abs(sm_ref["beta_fe"])))),
                float(np.max(np.abs(arm_out["se_fe_nw"][r, p] - sm_ref["se_fe_nw"]) / np.maximum(1.0, np.abs(sm_ref["se_fe_nw"])))),
                float(abs(arm_out["scalars"][r, p, 2] - sm_ref["beta_fe_pool"]) / max(1.0, abs(sm_ref["beta_fe_pool"]))),
                float(abs(arm_out["scalars"][r, p, 3] - sm_ref["se_fe_pool_nw"]) / max(1.0, abs(sm_ref["se_fe_pool_nw"]))),
            )
            pair_max = max(err_fd, err_fe)
            per_pair[f"{rg}_{pol}"] = pair_max
            overall_max_fd = max(overall_max_fd, err_fd)
            overall_max_fe = max(overall_max_fe, err_fe)
    return {
        "scope": "all_12_campd_region_pollutant_pairs_hourly_and_pooled_FD_and_FE_NW48",
        "max_rel_err_fd": overall_max_fd,
        "max_rel_err_fe": overall_max_fe,
        "max_rel_err_all": max(overall_max_fd, overall_max_fe),
        "per_pair_max_rel_err": per_pair,
    }


def main() -> int:
    dis = subprocess.check_output(["otool", "-tvj", str(ARM64_BIN)], text=True)
    neon_count = sum(1 for ln in dis.splitlines() if re.search(r"\.(2d|16b)\b", ln))
    svc_count = sum(1 for ln in dis.splitlines() if re.search(r"\bsvc\s+#0x80\b", ln))
    instr_count = sum(1 for ln in dis.splitlines() if re.match(r"^[0-9a-f]+\t[0-9a-f]+\t", ln))
    clang_ver = subprocess.check_output(["clang", "--version"], text=True).splitlines()[0]

    campd_in = load_binary_file(ROOT / "data" / "mef_campd_2025.bin")
    eia_in = load_binary_file(ROOT / "data" / "mef_eia930_2025.bin")
    campd_regions = ["NY", "CA", "TX", "WV"]
    eia_regions = ["NYIS", "CISO", "ERCO"]
    pollutants = ["CO2", "SO2", "NOx"]

    workloads = [
        ("campd_2025_b0", campd_in, campd_regions, "CAMPD 2025 (4 reg x 3 pol, FD+FE+NW48+Roll90, B=0)", 0, 9),
        ("campd_2025_b1000", campd_in, campd_regions, "CAMPD 2025 Full Pipeline (+B=1,000 Day-Block Boot)", 1000, 9),
        ("eia930_2025_b0", eia_in, eia_regions, "EIA-930 2025 (3 BAs x 3 pol, FD+FE+NW48+Roll90, B=0)", 0, 9),
        ("eia930_2025_b1000", eia_in, eia_regions, "EIA-930 2025 Full Pipeline (+B=1,000 Day-Block Boot)", 1000, 9),
        ("campd_2025_b2000", campd_in, campd_regions, "CAMPD 2025 Stress (+B=2,000 Day-Block Boot)", 2000, 5),
    ]

    benchmarks: dict[str, Any] = {}
    emp_campd: dict[str, Any] = {}
    emp_eia: dict[str, Any] = {}
    sm_receipt: dict[str, Any] = {}

    for key, inp, regs, label, n_boot, n_trials in workloads:
        entry, arm_out = _interleaved_bench(
            inp, label=label, regions=regs, pollutants=pollutants, n_boot=n_boot, n_trials=n_trials
        )
        benchmarks[key] = entry
        if key == "campd_2025_b1000":
            emp_campd = _pack_empirical(arm_out, campd_regions, pollutants)
            sm_receipt = _verify_all_statsmodels_campd(campd_in, arm_out, campd_regions, pollutants)
            entry["statsmodels_hac_verification"] = sm_receipt
        elif key == "eia930_2025_b1000":
            emp_eia = _pack_empirical(arm_out, eia_regions, pollutants)

        t = entry["timings"]
        sp = entry["speedups"]
        pa = entry["parity"]["arm64_vs_oracle"]
        print(
            f"{key:18s} | ARM64={t['arm64']['median_ms']:6.2f}ms "
            f"NEON-C={t['neon_c']['median_ms']:6.2f}ms "
            f"Scalar-C={t['scalar_c']['median_ms']:6.2f}ms "
            f"Py={t['python']['median_ms']:7.2f}ms | "
            f"vs NEON-C={sp['arm64_vs_neon_c']:.2f}x vs Scalar-C={sp['arm64_vs_scalar_c']:.2f}x "
            f"vs Py={sp['arm64_vs_python']:.1f}x | rel_err={pa['max_rel_err']:.2e} (Class {pa['parity_class']}, loc={pa['worst_location']})"
        )

    print(
        f"statsmodels OLS(HAC) 12/12 CAMPD pairs: max_rel_fd={sm_receipt['max_rel_err_fd']:.2e}, "
        f"max_rel_fe={sm_receipt['max_rel_err_fe']:.2e}, max_rel_all={sm_receipt['max_rel_err_all']:.2e}"
    )

    freq = benchmarks["campd_2025_b1000"]["cntfrq_hz"]["arm64"]
    payload = {
        "system": {
            "cpu_brand": _sysctl("machdep.cpu.brand_string"),
            "ncpu": int(_sysctl("hw.ncpu") or 0),
            "arch": platform.machine(),
            "os": platform.platform(),
            "clang_version": clang_ver,
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "statsmodels_version": statsmodels.__version__,
            "cntfrq_hz": freq,
            "cntvct_resolution_ns": round(1e9 / freq, 3),
        },
        "binary": {
            "path": "dist/mef_arm64",
            "total_bytes": ARM64_BIN.stat().st_size,
            "sha256": _sha256(ARM64_BIN),
            "instruction_count": instr_count,
            "neon_simd_opcodes": neon_count,
            "svc_syscalls": svc_count,
        },
        "c_baselines": {
            "neon_c_sha256": _sha256(NEON_C_BIN),
            "scalar_c_sha256": _sha256(SCALAR_C_BIN),
        },
        "benchmarks": benchmarks,
        "empirical_campd_2025": emp_campd,
        "empirical_eia930_2025": emp_eia,
    }

    with OUT_JSON.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    print(f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
