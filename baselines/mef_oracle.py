"""Independent Python econometric oracle for Marginal Emissions Factors (mef-silicon).

Implements:
  1. First-Differenced Hourly & Pooled MEF (`dE_t = alpha_h + beta_h dG_t + u_t`)
     with Exact Newey-West Bartlett HAC Standard Errors (lag L).
  2. Hour x Month x Region Fixed-Effects Levels MEF (`E_t = mu_{m,h} + beta_h G_t + eps_t`)
     with Exact Newey-West Bartlett HAC Standard Errors (lag L).
  3. Rolling-Window Hourly MEF Trajectory (`W_days` days) via O(1) prefix-summed
     cross-products over centered first differences.
  4. Day-Level 24-Hour Block Bootstrap (B reps, SplitMix64 PRNG) for 95% confidence
     bands and Peak (16:00-20:59 LST) vs Off-Peak (00:00-05:59 LST) diurnal tests,
     with single-day degenerate draw rejection/resampling and exact rejection counters.
  5. Independent `statsmodels.OLS(..., cov_type='HAC')` cross-verification helper.
"""

from __future__ import annotations

import math
import pathlib
import struct
import time
from typing import Any

import numpy as np

MEF_IN_MAGIC = 0x4D454653494C3031
MEF_OUT_MAGIC = 0x4D45464F55543031
MASK64 = 0xFFFFFFFFFFFFFFFF
DEGEN_TOL = 1e-12
MAX_BOOT_RETRIES = 1024
OUT_HEADER_BYTES = 112


def _splitmix64_next(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    z = (z ^ (z >> 31)) & MASK64
    return state, z


def pack_input(
    G: np.ndarray,
    E: np.ndarray,
    month_of_day: np.ndarray,
    *,
    nw_lags: int = 48,
    w_days: int = 90,
    n_boot: int = 1000,
    seed: int = 20261224,
) -> bytes:
    """Pack numpy arrays G[R, T], E[R, P, T], month_of_day[D] into MEFSIL01 bytes."""
    G_arr = np.ascontiguousarray(G, dtype="<f8")
    E_arr = np.ascontiguousarray(E, dtype="<f8")
    m_arr = np.ascontiguousarray(month_of_day, dtype="<u8")
    R, T = G_arr.shape
    R2, P, T2 = E_arr.shape
    D = m_arr.shape[0]
    assert R == R2 and T == T2 and T == 24 * D
    header = struct.pack("<8Q", MEF_IN_MAGIC, R, P, D, nw_lags, w_days, n_boot, seed)
    return header + m_arr.tobytes() + G_arr.tobytes() + E_arr.tobytes()


def unpack_input(raw: bytes) -> dict[str, Any]:
    if len(raw) < 64:
        raise ValueError("Input too small")
    magic, R, P, D, L, W_days, B, seed = struct.unpack_from("<8Q", raw, 0)
    if magic != MEF_IN_MAGIC:
        raise ValueError(f"Bad input magic: {magic:#x}")
    T = 24 * D
    off = 64
    month_of_day = np.frombuffer(raw, dtype="<u8", count=D, offset=off).copy()
    off += 8 * D
    G = np.frombuffer(raw, dtype="<f8", count=R * T, offset=off).reshape(R, T).copy()
    off += 8 * R * T
    E = np.frombuffer(raw, dtype="<f8", count=R * P * T, offset=off).reshape(R, P, T).copy()
    return {
        "R": int(R),
        "P": int(P),
        "D": int(D),
        "T": int(T),
        "L": int(L),
        "W_days": int(W_days),
        "B": int(B),
        "seed": int(seed),
        "month_of_day": month_of_day,
        "G": G,
        "E": E,
    }


def unpack_output(raw: bytes) -> dict[str, Any]:
    if len(raw) < OUT_HEADER_BYTES:
        raise ValueError(f"Output buffer too small: {len(raw)} B")
    magic, R, P, D, L, W_days, B, N_win = struct.unpack_from("<8Q", raw, 0)
    if magic != MEF_OUT_MAGIC:
        raise ValueError(f"Bad output magic: {magic:#x}")
    t0, t1, freq, elapsed_ns, boot_resampled, boot_degen_hours = struct.unpack_from("<6Q", raw, 64)

    off = OUT_HEADER_BYTES
    beta_fd = np.empty((R, P, 24), dtype=np.float64)
    se_fd_nw = np.empty((R, P, 24), dtype=np.float64)
    beta_fe = np.empty((R, P, 24), dtype=np.float64)
    se_fe_nw = np.empty((R, P, 24), dtype=np.float64)
    boot_se = np.empty((R, P, 24), dtype=np.float64)
    boot_lo95 = np.empty((R, P, 24), dtype=np.float64)
    boot_hi95 = np.empty((R, P, 24), dtype=np.float64)
    scalars = np.empty((R, P, 10), dtype=np.float64)
    beta_roll = np.empty((R, P, N_win, 24), dtype=np.float64)

    for r in range(R):
        for p in range(P):
            for arr in (beta_fd, se_fd_nw, beta_fe, se_fe_nw, boot_se, boot_lo95, boot_hi95):
                arr[r, p] = np.frombuffer(raw, dtype="<f8", count=24, offset=off)
                off += 24 * 8
            scalars[r, p] = np.frombuffer(raw, dtype="<f8", count=10, offset=off)
            off += 10 * 8
            if N_win > 0:
                cnt = N_win * 24
                beta_roll[r, p] = np.frombuffer(raw, dtype="<f8", count=cnt, offset=off).reshape(N_win, 24)
                off += cnt * 8

    if off != len(raw):
        raise ValueError(f"Output byte length mismatch: parsed {off}, total {len(raw)}")

    return {
        "R": int(R),
        "P": int(P),
        "D": int(D),
        "L": int(L),
        "W_days": int(W_days),
        "B": int(B),
        "N_win": int(N_win),
        "t0_ticks": int(t0),
        "t1_ticks": int(t1),
        "cntfrq_hz": int(freq),
        "elapsed_ns": int(elapsed_ns),
        "compute_ms": elapsed_ns / 1e6,
        "boot_resampled_draws": int(boot_resampled),
        "boot_degen_hours": int(boot_degen_hours),
        "beta_fd": beta_fd,
        "se_fd_nw": se_fd_nw,
        "beta_fe": beta_fe,
        "se_fe_nw": se_fe_nw,
        "boot_se": boot_se,
        "boot_lo95": boot_lo95,
        "boot_hi95": boot_hi95,
        "scalars": scalars,
        "beta_roll": beta_roll,
    }


def _nw_hac_variance_1d(z: np.ndarray, L: int) -> float:
    """Exact Newey-West Bartlett HAC variance meat sum over contiguous series z[0..N-1]."""
    n = z.shape[0]
    meat = float(np.dot(z, z))
    max_lag = min(L, n - 1)
    inv_lp1 = 1.0 / (L + 1.0)
    for lag in range(1, max_lag + 1):
        w = 1.0 - lag * inv_lp1
        gamma = float(np.dot(z[lag:], z[:-lag]))
        meat += 2.0 * w * gamma
    if not math.isfinite(meat):
        raise ValueError("Non-finite HAC meat")
    return max(0.0, meat)


def _nw_hac_hourly_24(scores: np.ndarray, L: int) -> np.ndarray:
    """Exact Newey-West Bartlett HAC meat for 24-hour interacted slopes."""
    n_days = scores.shape[0]
    meat = np.sum(scores * scores, axis=0)
    max_k = min(L // 24, n_days - 1)
    inv_lp1 = 1.0 / (L + 1.0)
    for k in range(1, max_k + 1):
        w = 1.0 - (24.0 * k) * inv_lp1
        meat += 2.0 * w * np.sum(scores[k:] * scores[:-k], axis=0)
    if not np.all(np.isfinite(meat)):
        raise ValueError("Non-finite hourly HAC meat")
    return np.maximum(0.0, meat)


def run_mef_oracle(
    G: np.ndarray,
    E: np.ndarray,
    month_of_day: np.ndarray,
    *,
    nw_lags: int = 48,
    w_days: int = 90,
    n_boot: int = 1000,
    seed: int = 20261224,
) -> dict[str, Any]:
    """Run the full MEF econometric pipeline in pure NumPy/Python with matched timing."""
    G_arr = np.asarray(G, dtype=np.float64)
    E_arr = np.asarray(E, dtype=np.float64)
    m_arr = np.asarray(month_of_day, dtype=np.int64)
    if not (np.all(np.isfinite(G_arr)) and np.all(np.isfinite(E_arr))):
        raise ValueError("Non-finite input detected")

    R, T = G_arr.shape
    _, P, _ = E_arr.shape
    D = T // 24
    D_eff = D - 1
    N_win = (D_eff - w_days + 1) if w_days > 0 else 0

    t0_ns = time.perf_counter_ns()

    beta_fd = np.zeros((R, P, 24), dtype=np.float64)
    se_fd_nw = np.zeros((R, P, 24), dtype=np.float64)
    beta_fe = np.zeros((R, P, 24), dtype=np.float64)
    se_fe_nw = np.zeros((R, P, 24), dtype=np.float64)
    boot_se = np.zeros((R, P, 24), dtype=np.float64)
    boot_lo95 = np.zeros((R, P, 24), dtype=np.float64)
    boot_hi95 = np.zeros((R, P, 24), dtype=np.float64)
    scalars = np.zeros((R, P, 10), dtype=np.float64)
    beta_roll = np.zeros((R, P, N_win, 24), dtype=np.float64)
    boot_resampled_draws = 0
    boot_degen_hours = 0

    inv_deff = 1.0 / D_eff
    inv_w = (1.0 / w_days) if w_days > 0 else 0.0
    idx_lo = (25 * (n_boot - 1)) // 1000 if n_boot > 0 else 0
    idx_hi = (975 * (n_boot - 1)) // 1000 if n_boot > 0 else 0

    for r in range(R):
        g_flat = G_arr[r]
        g_2d = g_flat.reshape(D, 24)
        dg = (g_flat[24:] - g_flat[23:-1]).reshape(D_eff, 24)
        dg_mean = dg.mean(axis=0)
        xd = dg - dg_mean
        sxx_fd = np.sum(xd * xd, axis=0)
        scale_fd = np.sum(dg * dg, axis=0)
        if not (np.all(np.isfinite(sxx_fd)) and np.all(np.isfinite(scale_fd))):
            raise ValueError("Non-finite first-differenced regressor variance")
        if np.any(sxx_fd <= DEGEN_TOL * np.maximum(1.0, scale_fd)):
            raise ValueError("Degenerate first-differenced regressor variance")

        xg = np.empty_like(g_2d)
        for m in range(12):
            mask = m_arr == m
            if np.any(mask):
                xg[mask] = g_2d[mask] - g_2d[mask].mean(axis=0)
        sxx_fe = np.sum(xg * xg, axis=0)
        scale_fe = np.sum(g_2d * g_2d, axis=0)
        if not (np.all(np.isfinite(sxx_fe)) and np.all(np.isfinite(scale_fe))):
            raise ValueError("Non-finite FE regressor variance")
        if np.any(sxx_fe <= DEGEN_TOL * np.maximum(1.0, scale_fe)):
            raise ValueError("Degenerate FE regressor variance")

        xd2 = xd * xd
        sxx_fd_pool = float(np.sum(sxx_fd))
        sxx_fe_pool = float(np.sum(sxx_fe))

        for p in range(P):
            e_flat = E_arr[r, p]
            e_2d = e_flat.reshape(D, 24)

            # 1. First-Differenced Hourly & Pooled MEF + Exact Newey-West HAC
            de = (e_flat[24:] - e_flat[23:-1]).reshape(D_eff, 24)
            yd = de - de.mean(axis=0)
            sxy_fd = np.sum(xd * yd, axis=0)
            b_fd = sxy_fd / sxx_fd
            u_fd = yd - xd * b_fd
            scores_fd = xd * u_fd
            meat_fd = _nw_hac_hourly_24(scores_fd, nw_lags)
            se_fd = np.sqrt(meat_fd) / sxx_fd

            b_fd_pool = float(np.sum(sxy_fd)) / sxx_fd_pool
            z_fd_pool = (xd * (yd - b_fd_pool * xd)).reshape(-1)
            se_fd_pool = math.sqrt(_nw_hac_variance_1d(z_fd_pool, nw_lags)) / sxx_fd_pool

            beta_fd[r, p] = b_fd
            se_fd_nw[r, p] = se_fd

            # 2. Hour x Month FE Levels MEF + Exact Newey-West HAC
            ye = np.empty_like(e_2d)
            for m in range(12):
                mask = m_arr == m
                if np.any(mask):
                    ye[mask] = e_2d[mask] - e_2d[mask].mean(axis=0)
            sxy_fe = np.sum(xg * ye, axis=0)
            b_fe = sxy_fe / sxx_fe
            u_fe = ye - xg * b_fe
            scores_fe = xg * u_fe
            meat_fe = _nw_hac_hourly_24(scores_fe, nw_lags)
            se_fe = np.sqrt(meat_fe) / sxx_fe

            b_fe_pool = float(np.sum(sxy_fe)) / sxx_fe_pool
            z_fe_pool = (xg * (ye - b_fe_pool * xg)).reshape(-1)
            se_fe_pool = math.sqrt(_nw_hac_variance_1d(z_fe_pool, nw_lags)) / sxx_fe_pool

            beta_fe[r, p] = b_fe
            se_fe_nw[r, p] = se_fe

            # 3. Rolling-Window MEF Trajectory via O(1) prefix sums
            xdy = xd * yd
            if N_win > 0:
                px = np.zeros((D_eff + 1, 24), dtype=np.float64)
                py = np.zeros((D_eff + 1, 24), dtype=np.float64)
                pxx = np.zeros((D_eff + 1, 24), dtype=np.float64)
                pxy = np.zeros((D_eff + 1, 24), dtype=np.float64)
                np.cumsum(xd, axis=0, out=px[1:])
                np.cumsum(yd, axis=0, out=py[1:])
                np.cumsum(xd2, axis=0, out=pxx[1:])
                np.cumsum(xdy, axis=0, out=pxy[1:])

                sx = px[w_days:] - px[:-w_days]
                sy = py[w_days:] - py[:-w_days]
                raw_xx = pxx[w_days:] - pxx[:-w_days]
                raw_xy = pxy[w_days:] - pxy[:-w_days]
                win_xx = raw_xx - (sx * sx) * inv_w
                win_xy = raw_xy - (sx * sy) * inv_w
                if not (np.all(np.isfinite(win_xx)) and np.all(np.isfinite(win_xy))):
                    raise ValueError("Non-finite rolling window value")
                if np.any(win_xx <= DEGEN_TOL * np.maximum(1.0, raw_xx)):
                    raise ValueError("Degenerate rolling window variance")
                beta_roll[r, p] = win_xy / win_xx

            # 4. Day-Level 24-Hour Block Bootstrap (SplitMix64 PRNG, single-day draw rejection)
            peak_mean = float(np.mean(b_fd[16:21]))
            offpeak_mean = float(np.mean(b_fd[0:6]))
            peak_diff = peak_mean - offpeak_mean

            diff_se = 0.0
            diff_lo = 0.0
            diff_hi = 0.0
            if n_boot > 0:
                state = seed & MASK64
                b_draws = np.empty((24, n_boot), dtype=np.float64)
                d_draws = np.empty(n_boot, dtype=np.float64)
                day_w = np.empty(D_eff, dtype=np.float64)
                for b in range(n_boot):
                    day_w.fill(0.0)
                    retries = 0
                    while True:
                        last_idx = 0
                        for _ in range(D_eff):
                            state, rv = _splitmix64_next(state)
                            last_idx = rv % D_eff
                            day_w[last_idx] += 1.0
                        if day_w[last_idx] == D_eff:
                            day_w[last_idx] = 0.0
                            boot_resampled_draws += 1
                            retries += 1
                            if retries >= MAX_BOOT_RETRIES:
                                raise ValueError("Exceeded bootstrap retry cap")
                            continue
                        break
                    sG = day_w @ xd
                    sE = day_w @ yd
                    sGG = day_w @ xd2
                    sGE = day_w @ xdy
                    den = sGG - (sG * sG) * inv_deff
                    num = sGE - (sG * sE) * inv_deff
                    safe = den > DEGEN_TOL * np.maximum(1.0, sGG)
                    boot_degen_hours += int(np.sum(~safe))
                    b_star = np.where(safe, num / np.where(safe, den, 1.0), b_fd)
                    b_draws[:, b] = b_star
                    d_draws[b] = float(np.mean(b_star[16:21]) - np.mean(b_star[0:6]))

                for h in range(24):
                    col = np.sort(b_draws[h])
                    boot_se[r, p, h] = float(np.std(col, ddof=1)) if n_boot > 1 else 0.0
                    boot_lo95[r, p, h] = float(col[idx_lo])
                    boot_hi95[r, p, h] = float(col[idx_hi])

                d_sorted = np.sort(d_draws)
                diff_se = float(np.std(d_sorted, ddof=1)) if n_boot > 1 else 0.0
                diff_lo = float(d_sorted[idx_lo])
                diff_hi = float(d_sorted[idx_hi])

            scalars[r, p] = np.array(
                [
                    b_fd_pool,
                    se_fd_pool,
                    b_fe_pool,
                    se_fe_pool,
                    peak_mean,
                    offpeak_mean,
                    peak_diff,
                    diff_se,
                    diff_lo,
                    diff_hi,
                ],
                dtype=np.float64,
            )

    # Strict post-compute finiteness check on all output arrays
    for arr in (beta_fd, se_fd_nw, beta_fe, se_fe_nw, boot_se, boot_lo95, boot_hi95, scalars, beta_roll):
        if arr.size > 0 and not np.all(np.isfinite(arr)):
            raise ValueError("Non-finite output detected after computation")

    t1_ns = time.perf_counter_ns()
    elapsed_ns = t1_ns - t0_ns
    return {
        "R": R,
        "P": P,
        "D": D,
        "L": nw_lags,
        "W_days": w_days,
        "B": n_boot,
        "N_win": N_win,
        "t0_ticks": t0_ns,
        "t1_ticks": t1_ns,
        "cntfrq_hz": 1_000_000_000,
        "elapsed_ns": elapsed_ns,
        "compute_ms": elapsed_ns / 1e6,
        "boot_resampled_draws": boot_resampled_draws,
        "boot_degen_hours": boot_degen_hours,
        "beta_fd": beta_fd,
        "se_fd_nw": se_fd_nw,
        "beta_fe": beta_fe,
        "se_fe_nw": se_fe_nw,
        "boot_se": boot_se,
        "boot_lo95": boot_lo95,
        "boot_hi95": boot_hi95,
        "scalars": scalars,
        "beta_roll": beta_roll,
    }


def verify_with_statsmodels(
    G_1d: np.ndarray,
    E_1d: np.ndarray,
    month_of_day: np.ndarray,
    nw_lags: int = 48,
) -> dict[str, Any]:
    """Completely independent verification via statsmodels OLS + Newey-West HAC."""
    import statsmodels.api as sm

    D = len(month_of_day)
    D_eff = D - 1
    T_fd = 24 * D_eff

    # 1. First-Differenced Hourly Interacted OLS + HAC (use_correction=False = asymptotic NW)
    dg_flat = G_1d[24:] - G_1d[23:-1]
    de_flat = E_1d[24:] - E_1d[23:-1]
    hours_fd = np.tile(np.arange(24), D_eff)

    X_fd = np.zeros((T_fd, 48), dtype=np.float64)
    for h in range(24):
        m = hours_fd == h
        X_fd[m, h] = 1.0
        X_fd[m, 24 + h] = dg_flat[m]
    res_fd = sm.OLS(de_flat, X_fd).fit(cov_type="HAC", cov_kwds={"maxlags": nw_lags, "use_correction": False})

    X_fd_pool = np.zeros((T_fd, 25), dtype=np.float64)
    for h in range(24):
        X_fd_pool[hours_fd == h, h] = 1.0
    X_fd_pool[:, 24] = dg_flat
    res_fd_pool = sm.OLS(de_flat, X_fd_pool).fit(
        cov_type="HAC", cov_kwds={"maxlags": nw_lags, "use_correction": False}
    )

    # 2. Hour x Month FE Levels OLS + HAC
    T = 24 * D
    months_t = np.repeat(month_of_day, 24)
    hours_t = np.tile(np.arange(24), D)
    present_cells = sorted({(int(m), int(h)) for m, h in zip(months_t, hours_t)})
    cell_map = {c: i for i, c in enumerate(present_cells)}
    n_cells = len(present_cells)
    X_fe = np.zeros((T, n_cells + 24), dtype=np.float64)
    for t in range(T):
        X_fe[t, cell_map[(int(months_t[t]), int(hours_t[t]))]] = 1.0
        X_fe[t, n_cells + int(hours_t[t])] = G_1d[t]
    res_fe = sm.OLS(E_1d, X_fe).fit(cov_type="HAC", cov_kwds={"maxlags": nw_lags, "use_correction": False})

    X_fe_pool = np.zeros((T, n_cells + 1), dtype=np.float64)
    X_fe_pool[:, :n_cells] = X_fe[:, :n_cells]
    X_fe_pool[:, n_cells] = G_1d
    res_fe_pool = sm.OLS(E_1d, X_fe_pool).fit(
        cov_type="HAC", cov_kwds={"maxlags": nw_lags, "use_correction": False}
    )

    return {
        "beta_fd": res_fd.params[24:48],
        "se_fd_nw": res_fd.bse[24:48],
        "beta_fd_pool": float(res_fd_pool.params[24]),
        "se_fd_pool_nw": float(res_fd_pool.bse[24]),
        "beta_fe": res_fe.params[n_cells : n_cells + 24],
        "se_fe_nw": res_fe.bse[n_cells : n_cells + 24],
        "beta_fe_pool": float(res_fe_pool.params[n_cells]),
        "se_fe_pool_nw": float(res_fe_pool.bse[n_cells]),
    }


def load_binary_file(path: pathlib.Path) -> dict[str, Any]:
    return unpack_input(path.read_bytes())
