"""Exact FP64 parity, statsmodels HAC cross-check, alignment, bootstrap & adversarial exit-code tests."""

from __future__ import annotations

import csv
import math
import os
import pathlib
import struct
import subprocess
import tempfile

import numpy as np
import pytest

from baselines.mef_oracle import (
    MEF_IN_MAGIC,
    load_binary_file,
    pack_input,
    run_mef_oracle,
    unpack_output,
    verify_with_statsmodels,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
ARM64_BIN = ROOT / "dist" / "mef_arm64"
NEON_C_BIN = ROOT / "build" / "mef_c_simd"
SCALAR_C_BIN = ROOT / "build" / "mef_c"
ALL_BINS = [ARM64_BIN, NEON_C_BIN, SCALAR_C_BIN]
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


def _run_bin(exe: pathlib.Path, in_p: pathlib.Path, out_p: pathlib.Path) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run([str(exe), str(in_p), str(out_p)], check=False, capture_output=True, timeout=30)


def _max_rel_err(a: dict, b: dict) -> float:
    """NaN-safe, non-empty-enforced maximum relative FP64 error across all output tensors."""
    assert a["boot_resampled_draws"] == b["boot_resampled_draws"]
    assert a["boot_degen_hours"] == b["boot_degen_hours"]
    worst = 0.0
    for k in PARITY_KEYS:
        xa = np.asarray(a[k], dtype=np.float64)
        xb = np.asarray(b[k], dtype=np.float64)
        assert xa.shape == xb.shape, f"Shape mismatch on {k}: {xa.shape} vs {xb.shape}"
        if xa.size == 0:
            assert k == "beta_roll" and a["N_win"] == 0, f"Unexpected empty output array {k}"
            continue
        assert np.all(np.isfinite(xa)), f"Non-finite values in got[{k}]"
        assert np.all(np.isfinite(xb)), f"Non-finite values in ref[{k}]"
        rel = np.abs(xa - xb) / np.maximum(1.0, np.abs(xb))
        cur = float(rel.max())
        assert math.isfinite(cur)
        worst = max(worst, cur)
    return worst


@pytest.mark.parametrize("bin_rel", ["data/mef_campd_2025.bin", "data/mef_eia930_2025.bin"])
def test_exact_fp64_parity_on_real_2025_panels(bin_rel: str) -> None:
    in_path = ROOT / bin_rel
    inp = load_binary_file(in_path)
    ora = run_mef_oracle(
        inp["G"],
        inp["E"],
        inp["month_of_day"],
        nw_lags=inp["L"],
        w_days=inp["W_days"],
        n_boot=inp["B"],
        seed=inp["seed"],
    )

    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        results = {}
        for exe in ALL_BINS:
            out_p = tdp / f"{exe.name}.out"
            proc = _run_bin(exe, in_path, out_p)
            assert proc.returncode == 0, f"{exe.name} failed with rc={proc.returncode}"
            res = unpack_output(out_p.read_bytes())
            # Exact Apple Silicon architectural counter frequency (24 MHz or 1 GHz)
            assert res["cntfrq_hz"] in (24_000_000, 1_000_000_000), f"Unexpected CNTFRQ_EL0: {res['cntfrq_hz']}"
            assert res["elapsed_ns"] > 0
            tol_ora = 1e-12 if "campd" in bin_rel else 1e-10
            assert _max_rel_err(res, ora) < tol_ora, f"{exe.name} vs oracle rel err too high"
            results[exe.name] = res

        assert _max_rel_err(results["mef_arm64"], results["mef_c_simd"]) < 1e-13
        assert _max_rel_err(results["mef_arm64"], results["mef_c"]) < 1e-13


def test_per_ba_per_month_lag0_alignment_all_36_ba_months() -> None:
    """Verify every BA (NYIS, CISO, ERCO) x every month (1..12) peaks strictly at lag 0."""
    eia_csv = ROOT / "data" / "eia930_hourly_2025.csv"
    rows: dict[str, list[dict[str, str]]] = {"NYIS": [], "CISO": [], "ERCO": []}
    with eia_csv.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[r["ba"]].append(r)

    for ba, arr in rows.items():
        assert len(arr) == 8760, f"{ba} expected 8760 rows, got {len(arr)}"
        dem = np.array([float(x["demand_mwh"]) for x in arr], dtype=np.float64)
        sol = np.array([float(x["solar_mwh"]) for x in arr], dtype=np.float64)
        wnd = np.array([float(x["wind_mwh"]) for x in arr], dtype=np.float64)
        gl = np.array([float(x["campd_gross_load_mwh"]) for x in arr], dtype=np.float64)
        months = np.array([int(x["month"]) for x in arr], dtype=np.int64)
        nl = dem - sol - wnd
        for m in range(1, 13):
            idx = np.where(months == m)[0]
            i0 = max(2, int(idx[0]))
            i1 = min(len(dem) - 3, int(idx[-1]))
            dg = gl[i0 + 1 : i1 + 1] - gl[i0:i1]
            corrs = {}
            for lag in (-2, -1, 0, 1, 2):
                dn = nl[i0 + 1 + lag : i1 + 1 + lag] - nl[i0 + lag : i1 + lag]
                corrs[lag] = float(np.corrcoef(dn, dg)[0, 1])
            best_lag = max(corrs, key=corrs.get)
            assert best_lag == 0, f"Alignment failure for {ba} month {m:02d}: best={best_lag}, corrs={corrs}"
            assert corrs[0] > 0.65, f"Weak lag-0 correlation for {ba} month {m:02d}: {corrs[0]:.3f}"


def test_independent_statsmodels_newey_west_hac_verification() -> None:
    inp = load_binary_file(ROOT / "data" / "mef_campd_2025.bin")
    with tempfile.TemporaryDirectory() as td:
        out_p = pathlib.Path(td) / "arm.out"
        proc = _run_bin(ARM64_BIN, ROOT / "data" / "mef_campd_2025.bin", out_p)
        assert proc.returncode == 0
        arm = unpack_output(out_p.read_bytes())

    # Independently verify NY (r=0) CO2 (p=0), CA (r=1) SO2 (p=1), and TX (r=2) NOx (p=2)
    for r, p in ((0, 0), (1, 1), (2, 2)):
        sm_ref = verify_with_statsmodels(inp["G"][r], inp["E"][r, p], inp["month_of_day"], nw_lags=inp["L"])
        assert np.allclose(arm["beta_fd"][r, p], sm_ref["beta_fd"], rtol=1e-11, atol=1e-10)
        assert np.allclose(arm["se_fd_nw"][r, p], sm_ref["se_fd_nw"], rtol=1e-11, atol=1e-10)
        assert np.isclose(arm["scalars"][r, p, 0], sm_ref["beta_fd_pool"], rtol=1e-11, atol=1e-10)
        assert np.isclose(arm["scalars"][r, p, 1], sm_ref["se_fd_pool_nw"], rtol=1e-11, atol=1e-10)
        assert np.allclose(arm["beta_fe"][r, p], sm_ref["beta_fe"], rtol=1e-10, atol=1e-9)
        assert np.allclose(arm["se_fe_nw"][r, p], sm_ref["se_fe_nw"], rtol=1e-10, atol=1e-9)
        assert np.isclose(arm["scalars"][r, p, 2], sm_ref["beta_fe_pool"], rtol=1e-10, atol=1e-9)
        assert np.isclose(arm["scalars"][r, p, 3], sm_ref["se_fe_pool_nw"], rtol=1e-10, atol=1e-9)


@pytest.mark.parametrize("n_boot,w_days,nw_lags", [(0, 0, 0), (1, 5, 24), (2, 5, 48), (5, 0, 12), (17, 7, 72)])
def test_edge_cases_bootstrap_batches_and_windows(n_boot: int, w_days: int, nw_lags: int) -> None:
    """Exercise B not divisible by 3 (1, 2, 5, 17), B=0, W_days=0, L=0, and L=72."""
    rng = np.random.default_rng(42)
    R, P, D = 2, 2, 16
    T = 24 * D
    months = np.array([d % 3 for d in range(D)], dtype=np.uint64)
    G = 5000.0 + 1000.0 * np.sin(np.linspace(0, 20, T))[None, :] + rng.normal(0, 200, size=(R, T))
    E = 900.0 * G[:, None, :] + rng.normal(0, 50000, size=(R, P, T))
    raw_in = pack_input(G, E, months, nw_lags=nw_lags, w_days=w_days, n_boot=n_boot, seed=12345)
    ora = run_mef_oracle(G, E, months, nw_lags=nw_lags, w_days=w_days, n_boot=n_boot, seed=12345)

    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        ip = tdp / "edge.bin"
        ip.write_bytes(raw_in)
        for exe in ALL_BINS:
            op = tdp / f"{exe.name}.out"
            proc = _run_bin(exe, ip, op)
            assert proc.returncode == 0, f"{exe.name} failed rc={proc.returncode}"
            got = unpack_output(op.read_bytes())
            assert _max_rel_err(got, ora) < 1e-12


def test_minimum_d4_single_day_bootstrap_resampling_parity() -> None:
    """At permitted minimum D=4 (D_eff=3), single-day draws (1/9) must be rejected/resampled & counted identically."""
    rng = np.random.default_rng(2026)
    R, P, D = 1, 1, 4
    T = 24 * D
    months = np.zeros(D, dtype=np.uint64)
    G = 2000.0 + rng.normal(0, 300.0, size=(R, T))
    E = 950.0 * G[:, None, :] + rng.normal(0, 8000.0, size=(R, P, T))
    raw_in = pack_input(G, E, months, nw_lags=24, w_days=2, n_boot=300, seed=777)
    ora = run_mef_oracle(G, E, months, nw_lags=24, w_days=2, n_boot=300, seed=777)
    assert ora["boot_resampled_draws"] > 10, f"Expected ~33 resampled single-day draws, got {ora['boot_resampled_draws']}"
    assert ora["boot_degen_hours"] == 0

    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        ip = tdp / "d4.bin"
        ip.write_bytes(raw_in)
        for exe in ALL_BINS:
            op = tdp / f"{exe.name}.out"
            proc = _run_bin(exe, ip, op)
            assert proc.returncode == 0, f"{exe.name} failed on D=4 with rc={proc.returncode}"
            got = unpack_output(op.read_bytes())
            assert got["boot_resampled_draws"] == ora["boot_resampled_draws"]
            assert got["boot_degen_hours"] == 0
            assert _max_rel_err(got, ora) < 1e-12


def _make_valid_small_payload() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    R, P, D = 1, 1, 8
    T = 24 * D
    months = np.zeros(D, dtype=np.uint64)
    G = 1000.0 + rng.normal(0, 100.0, size=(R, T))
    E = 850.0 * G[:, None, :] + rng.normal(0, 2000.0, size=(R, P, T))
    return G, E, months


@pytest.mark.parametrize("exe", ALL_BINS, ids=["arm64", "neon_c", "scalar_c"])
def test_adversarial_exact_exit_codes_and_overflow_guards(exe: pathlib.Path) -> None:
    """Verify exact deterministic exit codes (1, 2, 3, 4, 11, 12) including finite-input overflow."""
    G, E, months = _make_valid_small_payload()
    valid_bytes = pack_input(G, E, months, nw_lags=24, w_days=4, n_boot=10, seed=99)

    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)

        # Exit 1: wrong argc
        r1 = subprocess.run([str(exe)], check=False, capture_output=True, timeout=5)
        assert r1.returncode == 1

        # Exit 2: missing input file & undersized (< 64B) file
        r2a = _run_bin(exe, tdp / "does_not_exist.bin", tdp / "out.bin")
        assert r2a.returncode == 2
        tiny = tdp / "tiny.bin"
        tiny.write_bytes(b"short")
        r2b = _run_bin(exe, tiny, tdp / "out.bin")
        assert r2b.returncode == 2

        # Exit 3: bad magic, truncated payload, trailing bytes, invalid month >= 12
        bad_magic = bytearray(valid_bytes)
        struct.pack_into("<Q", bad_magic, 0, MEF_IN_MAGIC ^ 1)
        p_bm = tdp / "bad_magic.bin"
        p_bm.write_bytes(bytes(bad_magic))
        assert _run_bin(exe, p_bm, tdp / "out.bin").returncode == 3

        p_trunc = tdp / "trunc.bin"
        p_trunc.write_bytes(valid_bytes[:-8])
        assert _run_bin(exe, p_trunc, tdp / "out.bin").returncode == 3

        p_trail = tdp / "trail.bin"
        p_trail.write_bytes(valid_bytes + b"\x00" * 8)
        assert _run_bin(exe, p_trail, tdp / "out.bin").returncode == 3

        bad_m = months.copy()
        bad_m[3] = 12
        p_m = tdp / "bad_month.bin"
        p_m.write_bytes(pack_input(G, E, bad_m, nw_lags=24, w_days=4, n_boot=10, seed=99))
        assert _run_bin(exe, p_m, tdp / "out.bin").returncode == 3

        # Exit 4: input == output aliasing (same path, symlink, and hardlink sharing st_dev/st_ino)
        p_valid = tdp / "valid.bin"
        p_valid.write_bytes(valid_bytes)
        assert _run_bin(exe, p_valid, p_valid).returncode == 4
        assert p_valid.read_bytes() == valid_bytes, "Input file was corrupted on same-path aliasing!"

        p_sym = tdp / "alias_link.bin"
        os.symlink(p_valid, p_sym)
        assert _run_bin(exe, p_valid, p_sym).returncode == 4
        assert p_valid.read_bytes() == valid_bytes, "Input file was corrupted on symlink aliasing!"

        p_hard = tdp / "alias_hard.bin"
        os.link(p_valid, p_hard)
        assert _run_bin(exe, p_valid, p_hard).returncode == 4
        assert p_valid.read_bytes() == valid_bytes, "Input file was corrupted on hardlink aliasing!"

        # Exit 11: strict finiteness guard rejecting NaN, +Inf, AND -Inf
        for label, bad_val in (("nan", math.nan), ("pos_inf", math.inf), ("neg_inf", -math.inf)):
            G_bad = G.copy()
            G_bad[0, 37] = bad_val
            p_nf = tdp / f"nf_{label}.bin"
            p_nf.write_bytes(pack_input(G_bad, E, months, nw_lags=24, w_days=4, n_boot=10, seed=99))
            assert _run_bin(exe, p_nf, tdp / "out.bin").returncode == 11, f"Failed to reject {label} with rc=11"

            E_bad = E.copy()
            E_bad[0, 0, 55] = bad_val
            p_nfe = tdp / f"nfe_{label}.bin"
            p_nfe.write_bytes(pack_input(G, E_bad, months, nw_lags=24, w_days=4, n_boot=10, seed=99))
            assert _run_bin(exe, p_nfe, tdp / "out.bin").returncode == 11, f"Failed to reject E {label} with rc=11"

        # Exit 12: degenerate constant regressor AND finite-input arithmetic overflow (1.79e308)
        G_const = np.full_like(G, 1000.0)
        p_deg = tdp / "degen.bin"
        p_deg.write_bytes(pack_input(G_const, E, months, nw_lags=24, w_days=4, n_boot=10, seed=99))
        assert _run_bin(exe, p_deg, tdp / "out.bin").returncode == 12

        E_ovf = E.copy()
        E_ovf[0, 0, 40] = 1.79e308
        p_eovf = tdp / "e_overflow.bin"
        p_eovf.write_bytes(pack_input(G, E_ovf, months, nw_lags=24, w_days=4, n_boot=10, seed=99))
        assert _run_bin(exe, p_eovf, tdp / "out.bin").returncode == 12, "Finite E overflow must exit 12"

        G_ovf = G.copy()
        G_ovf[0, 40] = 1.79e308
        p_govf = tdp / "g_overflow.bin"
        p_govf.write_bytes(pack_input(G_ovf, E, months, nw_lags=24, w_days=4, n_boot=10, seed=99))
        assert _run_bin(exe, p_govf, tdp / "out.bin").returncode == 12, "Finite G overflow must exit 12"
