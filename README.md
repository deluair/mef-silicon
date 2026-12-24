![mef-silicon header](assets/header.jpg)

# `mef-silicon`

**Hourly Marginal Emissions Factors ($\text{CO}_2$, $\text{SO}_2$, $\text{NO}_x$), Exact Newey-West Bartlett HAC Standard Errors, $O(1)$ Prefix-Summed 90-Day Rolling Trajectories & Day-Level Block Bootstrap in Raw Hand-Emitted Apple Silicon ARM64 + NEON Machine Code.**

Zero C compiler, zero assembler, zero linker, zero `libc`/`libm` imports: `silicon/build_mef.py` emits raw 32-bit little-endian AArch64 + 128-bit FP64 NEON `.2d` instruction words directly into a signed **16,630-byte** macOS Mach-O executable (`dist/mef_arm64`) using direct XNU kernel traps (`svc #0x80`). Following Graff Zivin, Kotchen & Mansur (2014, *JEBO*) and Holland, Mansur, Muller & Yates (2016, *AER*; 2022, *PNAS*), it estimates 2025 hourly marginal emissions across major US power markets directly from primary-source US EPA CAMPD and US EIA-930 records.

---

## Key Results on 2025 US Electricity Grids

![2025 US Hourly Marginal Emissions Factors & ARM64 NEON Benchmark](assets/mef_benchmark.png)

### Primary-Source Dataset Provenance (2025 Full Year, Newest Annual Vintage)

All datasets are built directly from US Federal Government public-domain primary sources (vintage checked `2026-12-24`; 2026 full-year EPA CAMPD state files are not yet published). Every derived panel and binary input is SHA-256 pinned in `data/manifest.json` and enforced read-only by default via `python3 scripts/fetch_data.py --verify`.

1. **US EPA Clean Air Markets Program Data (CAMPD) — 2025 Annual Bulk Hourly CEMS Emissions (`1.857 GB` raw unit-hour CSVs, `956` unique CEMS units):**
   - `NY` (`emissions-hourly-2025-ny.csv`, `442.2 MB`, `234` units, `67.37 TWh` gross load, `32.97 Mt CO₂`, `2,121.9 t SO₂`, `10,739.1 t NOx`)
   - `CA` (`emissions-hourly-2025-ca.csv`, `430.4 MB`, `240` units, `63.52 TWh` gross load, `27.96 Mt CO₂`, `139.8 t SO₂`, `1,984.2 t NOx`)
   - `TX` (`emissions-hourly-2025-tx.csv`, `874.5 MB`, `428` units, `346.46 TWh` gross load, `213.37 Mt CO₂`, `109,445.9 t SO₂`, `89,306.4 t NOx`)
   - `WV` (`emissions-hourly-2025-wv.csv`, `110.1 MB`, `54` units, `52.98 TWh` gross load, `51.34 Mt CO₂`, `38,657.7 t SO₂`, `32,924.8 t NOx`)
   - **Unit Conversions (Exact):** $\text{CO}_2\text{ (lbs)} = \text{CO}_2\text{ Mass (short tons)} \times 2{,}000.0$; $\text{SO}_2$ and $\text{NO}_x$ are reported directly in stack-measured `lbs`; hourly `Gross Load (MW)` integrated over 1 hour gives `MWh`. To convert any reported `lbs/MWh` MEF to metric `kg/MWh`, multiply by `0.45359237`.
2. **US EIA Hourly Electric Grid Monitor (Form EIA-930, 2025 Six-Month Balance Files, last modified `2026-12-23`):**
   - `EIA930_BALANCE_2025_Jan_Jun.csv` (`47.57 MB`) & `EIA930_BALANCE_2025_Jul_Dec.csv` (`48.26 MB`) for the three single-state ISO balancing authorities (`NYIS`, `CISO`, `ERCO`).
   - **Exact UTC $\to$ LST Alignment:** EPA CAMPD timestamps are Local Standard Time (LST) year-round with zero Daylight Saving Time transitions (`365 × 24 = 8,760` hours). EIA-930 `UTC Time at End of Hour` is shifted by `-1h` (hour-beginning) plus each BA's fixed LST offset (`NYIS = UTC-5 EST`, `CISO = UTC-8 PST`, `ERCO = UTC-6 CST`), verified by peak lag-0 correlation (`+0.929` on `ERCO` net load vs CAMPD fossil load; `+0.905` on `NYIS` net generation).
   - **Transparent Telemetry Hygiene:** Three isolated EIA-930 demand telemetry dropouts (`NYIS` `2025-01-15` hours 17–18 reporting `0 MW`, and `CISO` `2025-07-31` hour 12 dropping `29,881 -> 11,819 -> 29,886 MW`) plus 24 missing hours in `ERCO` are linearly interpolated and logged explicitly in `data/manifest.json`.
3. **Citations:**
   - Graff Zivin, J. S., Kotchen, M. J., & Mansur, E. T. (2014). *Spatial and temporal heterogeneity of marginal emissions: Implications for electric cars and other electricity-shifting policies.* Journal of Economic Behavior & Organization, 107, 248–268.
   - Holland, S. P., Mansur, E. T., Muller, N. Z., & Yates, A. J. (2016). *Are There Environmental Benefits from Driving Electric Vehicles? The Importance of Local Factors.* American Economic Review, 106(12), 3700–3729.
   - Holland, S. P., Kotchen, M. J., Mansur, E. T., & Yates, A. J. (2022). *Why marginal CO2 emissions are not decreasing for US electricity: Estimates and implications for climate policy.* PNAS, 119(8), e2116632119.

### Empirical 2025 Marginal Emissions Factors (`dist/mef_arm64`, `L = 48`h NW HAC, `B = 1,000` Day-Block Bootstrap)

#### Panel 1: EPA CAMPD Stack-Matched Fossil Gross-Load MEFs (`lbs / MWh`, 4 Regions × 3 Pollutants)

| Region | Pollutant | Pooled FD MEF (±NW-48 SE) | Pooled Hr×Mo FE MEF (±NW-48 SE) | Evening Peak (16–20h) | Off-Peak (00–05h) | Peak − Off-Peak [95% Boot CI] | Min Hour | Max Hour |
|---|---|---:|---:|---:|---:|---|---:|---:|
| **`NY`** (NYISO) | **$\text{CO}_2$** | **933.2** (±10.1) | 1,087.1 (±19.6) | 955.5 | 856.3 | **+99.2** [+69.9, +130.8] | 812.2 (h04) | 1,013.6 (h19) |
| **`NY`** (NYISO) | **$\text{SO}_2$** | **0.108** (±0.025) | 0.278 (±0.060) | 0.202 | 0.093 | **+0.110** [+0.009, +0.211] | 0.035 (h04) | 0.362 (h18) |
| **`NY`** (NYISO) | **$\text{NO}_x$** | **0.496** (±0.023) | 0.626 (±0.037) | 0.600 | 0.321 | **+0.279** [+0.203, +0.353] | 0.185 (h04) | 0.781 (h19) |
| **`CA`** (CAISO) | **$\text{CO}_2$** | **833.4** (±3.5) | 848.8 (±3.3) | 809.7 | 780.2 | **+29.5** [+9.1, +50.1] | 734.2 (h17) | 930.7 (h21) |
| **`CA`** (CAISO) | **$\text{SO}_2$** | **0.004** (±0.000) | 0.004 (±0.000) | 0.004 | 0.004 | +0.000 [+0.000, +0.000] | 0.004 (h02) | 0.005 (h23) |
| **`CA`** (CAISO) | **$\text{NO}_x$** | **0.034** (±0.004) | 0.050 (±0.001) | -0.003 | 0.040 | **-0.043** [-0.065, -0.020] | -0.039 (h16) | 0.131 (h11) |
| **`TX`** (ERCOT) | **$\text{CO}_2$** | **1,123.2** (±4.3) | 1,112.1 (±8.7) | 1,125.0 | 1,142.0 | -17.0 [-41.2, +7.2] | 997.8 (h16) | 1,232.6 (h19) |
| **`TX`** (ERCOT) | **$\text{SO}_2$** | **0.757** (±0.030) | 0.563 (±0.044) | 0.714 | 1.096 | **-0.382** [-0.581, -0.189] | 0.348 (h09) | 1.536 (h03) |
| **`TX`** (ERCOT) | **$\text{NO}_x$** | **0.591** (±0.013) | 0.593 (±0.021) | 0.630 | 0.614 | +0.015 [-0.033, +0.066] | 0.380 (h16) | 0.844 (h20) |
| **`WV`** (PJM-WV) | **$\text{CO}_2$** | **1,690.8** (±8.9) | 1,859.1 (±11.7) | 1,677.7 | 1,690.8 | -13.1 [-54.6, +30.6] | 1,597.0 (h12) | 1,749.4 (h23) |
| **`WV`** (PJM-WV) | **$\text{SO}_2$** | **1.999** (±0.070) | 1.509 (±0.077) | 1.997 | 1.906 | +0.091 [-0.423, +0.608] | 1.257 (h06) | 2.726 (h22) |
| **`WV`** (PJM-WV) | **$\text{NO}_x$** | **1.397** (±0.035) | 1.276 (±0.029) | 1.373 | 1.400 | -0.027 [-0.230, +0.172] | 0.945 (h08) | 1.755 (h07) |

- **Spatial & Diurnal Economics:** Appalachian coal-heavy `WV` sits at **1,690.8 lbs $\text{CO}_2$/MWh** (`766.9 kg/MWh`) and **1.999 lbs $\text{SO}_2$/MWh**—more than **2×** California's fossil thermal margin (**833.4 lbs $\text{CO}_2$/MWh**, near-zero **0.004 lbs $\text{SO}_2$/MWh**). In `NY`, evening peak ramps dispatch older combustion-turbine and dual-fuel oil peakers, pushing marginal $\text{CO}_2$ up **+99.2 lbs/MWh** (`95% CI [+69.9, +130.8]`) and marginal $\text{NO}_x$ up **+0.279 lbs/MWh** (`+87%`) relative to overnight combined-cycle baseload. In `TX`, residual coal units respond more heavily during overnight hours, raising off-peak marginal $\text{SO}_2$ to **1.096 lbs/MWh** vs **0.714** at evening peak (`-0.382`, `95% CI [-0.581, -0.189]`).

#### Panel 2: EIA-930 System-Demand Margin vs CAMPD Fossil-Only Margin (`CO₂ lbs / MWh`)

| Balancing Authority | CAMPD Fossil Gross Load (FD) | EIA-930 System Demand (FD, ±NW-48 SE) | EIA-930 System Demand (Hr×Mo FE, ±NW-48 SE) | Structural Driver of Gap |
|---|---:|---:|---:|---|
| **`NYIS`** (New York) | 933.2 (±10.1) | **687.9** (±17.3) | **914.7** (±26.7) | ~25% of 1-hour ramps absorbed by Quebec/Ontario hydro imports, PJM ties & pumped storage |
| **`CISO`** (California) | 833.4 (±3.5) | **147.2** (±12.7) | **770.7** (±45.2) | 10+ GW utility battery dispatch, midday solar (`5.67 GW` avg) & WECC imports absorb 1-hour ramps; day-to-day FE levels recover thermal gas margin |
| **`ERCO`** (Texas) | 1,123.2 (±4.3) | **881.4** (±26.1) | **1,019.8** (±83.8) | Near-isolated grid: ~21% gap reflects wind (`13.11 GW` avg), solar (`7.70 GW` avg), batteries & parasitic gross-vs-net load |

---

## Estimator & Raw ARM64+NEON Architecture

1. **First-Differenced Hourly & Pooled MEF (`dE_t = α_h + β_h dG_t + u_t`):**
   - Exact FWL hour-demeaned slopes over all `D_eff = D - 1 = 364` complete 24-hour calendar days (`8,736` hours/region), matching `statsmodels.OLS(dE, X).fit(cov_type="HAC", cov_kwds={"maxlags": 48, "use_correction": False})` to **`3.24e-11` max relative error**.
   - Exact Newey-West Bartlett HAC standard errors (`L = 48` hours): 24-hour interacted slopes exploit orthogonal hour blocks (non-zero autocovariances at day multiples `24k <= L`), while pooled all-hours slopes run a 4-wide unrolled NEON `fmla.2d` dot-product kernel across every hourly lag `ℓ = 1..L`.
2. **Hour × Month × Region Fixed-Effects Levels MEF (`E_t = μ_{m,h} + β_h G_t + ε_t`):**
   - Vectorized 288-cell (`12 months × 24 hours`) demeaning over all `8,760` hours/region plus exact 48-hour Newey-West HAC SEs.
3. **$O(1)$ Rolling-Window MEF Trajectory (`W_days = 90` days, `275` overlapping windows × `24` hours):**
   - Builds four 24-hour prefix-sum arrays (`P_x, P_y, P_xx, P_xy`) over globally centered first differences (`xd, yd`) via NEON `fadd.2d`, then evaluates every rolling window slope in **$O(1)$** using NEON `fsub.2d` / `fmls.2d` / `fdiv.2d` with per-window scale-aware singularity checks.
4. **3-Rep × 4-Hour GEMM-Style L1-Resident Day-Block Bootstrap (`B = 1,000`, SplitMix64 PRNG):**
   - Resamples complete 24-hour calendar days to preserve intra-day diurnal covariance for 95% confidence bands and Peak (`16:00–20:00 LST`) vs Off-Peak (`00:00–05:00 LST`) difference tests.
   - **Zero-`UDIV` Exact Barrett Reduction:** Replaces `4.37M` hardware `udiv` stalls in `splitmix64() % D_eff` with a precomputed exact 64-bit reciprocal `M = floor((2^64 - 1) / D_eff)` using 4 pipelined instructions (`umulh` + `msub` + `subs` + `csel`)—100% bit-exact for every 64-bit integer.
   - **24-Accumulator Register-Resident NEON Microkernel:** Packs `(xd, yd, xd2, xdy)` into six `46.6 KiB` L1-resident 4-hour slices and sweeps 3 bootstrap reps simultaneously using 31 of 32 NEON registers (`v0..v23` accumulators, `v24..v26` weights, `v27..v30` load staging), tripling arithmetic intensity per cache line loaded.

### Binary Properties & Disassembly Proof (`otool -tvj dist/mef_arm64`)

- **Total Size:** **16,630 bytes** (`6,880 B` `__text` = `1,720` AArch64 instructions, `40 B` `__const` rodata, inline SHA-256 ad-hoc `LC_CODE_SIGNATURE`).
- **SIMD & Syscalls:** **142** genuine 128-bit NEON `.2d`/`.16b` instructions, **29** direct XNU `svc #0x80` traps (`open`, `fstat64`, `stat64`, `lseek`, `mmap`, `write`, `close`, `exit`), **0** undefined symbols (`nm -u` empty), **0** Darwin `x18` references, **0** reg-31/SP/XZR/WZR violations.
- **Dynamic Linking Note:** `LC_LOAD_DYLIB /usr/lib/libSystem.B.dylib` is included solely because macOS `dyld` mandates it on main executables; `nm -u dist/mef_arm64` exits 0 with empty output (zero libc/libm symbols imported or called).

| Address | Machine Word | Assembly | Kernel Role |
|---|---|---|---|
| `0x100001444` | `d53be000` | `mrs x0, CNTFRQ_EL0` | Read live hardware counter frequency (`24 MHz` / `1 GHz`) |
| `0x100001450` | `d53be041` | `mrs x1, CNTVCT_EL0` | Architectural timer start (preceded by `isb`) |
| `0x100001840` | `4e64cc40` | `fmla.2d v0, v2, v4` | 4-wide unrolled NEON Newey-West lagged score dot product |
| `0x100001854` | `7e70d800` | `faddp.2d d0, v0` | Pairwise horizontal lane reduction |
| `0x10000237c` | `4eeccd04` | `fmls.2d v4, v8, v12` | $O(1)$ prefix-sum rolling denominator `rxx - sx^2 / W` |
| `0x1000023b4` | `6e64fcc6` | `fdiv.2d v6, v6, v4` | Vectorized rolling 90-day MEF slope |
| `0x100002598` | `9bd17cc7` | `umulh x7, x6, x17` | Exact 0-`udiv` Barrett SplitMix64 day-index modulo |
| `0x100002818` | `4e78cf60` | `fmla.2d v0, v27, v24` | 3-rep × 4-hour L1-resident bootstrap microkernel (rep 0) |
| `0x100002820` | `4e79cf68` | `fmla.2d v8, v27, v25` | 3-rep × 4-hour L1-resident bootstrap microkernel (rep 1) |
| `0x100002828` | `4e7acf70` | `fmla.2d v16, v27, v26` | 3-rep × 4-hour L1-resident bootstrap microkernel (rep 2) |

---

## Verified Parity & Matched-Workload Benchmarks

- **Host:** Apple M5 (`arm64`, 10-core, `macOS 27.3.1`, `Apple clang version 21.0.0`, Python `3.14.4`, NumPy `2.5.5`, statsmodels `0.15.0`, single-threaded BLAS pinned via `VECLIB_MAXIMUM_THREADS=1`).
- **Matched Timer Boundaries & Live `CNTFRQ_EL0`:** All compiled engines measure compute-only wall time inside identical `isb` + `CNTVCT_EL0` guards (file I/O, aliasing/finiteness validation, and `mmap`/`malloc` stay outside the timer), converting ticks via overflow-safe `(ticks / freq) * 1e9 + ((ticks % freq) * 1e9) / freq`. Live `CNTFRQ_EL0` is recorded per binary in `data/benchmark_results.json` (`24,000,000 Hz` for `dist/mef_arm64` targeting macOS 14+ `LC_BUILD_VERSION`, `1,000,000,000 Hz` for host-SDK Clang binaries).
- **Interleaved Protocol:** 1 warmup + 9 interleaved trials (5 for `B = 2,000`) rotating engine order per trial; medians reported directly from `data/benchmark_results.json`.

| Workload | Raw ARM64 NEON (`dist/mef_arm64`) | Clang NEON-C (`mef_c_simd`) | Clang Scalar-C (`mef_c`, no-vec) | Python NumPy (1-thr) | ARM64 vs NEON-C | ARM64 vs Scalar-C | ARM64 vs Python | Max Rel Err vs Oracle (vs NEON-C) | Parity Class |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **CAMPD 2025 (`B=0`)** | 2.75 ms | **2.61 ms** | 8.88 ms | 5.52 ms | 0.95× | **3.23×** | 2.0× | `1.74e-14` (`1.74e-14`) | **A** |
| **CAMPD 2025 Full (`B=1,000`)** | **36.00 ms** | 39.02 ms | 76.55 ms | 1,565.86 ms | **1.08×** | **2.13×** | **43.5×** | `3.16e-14` (`1.74e-14`) | **A** |
| **EIA-930 2025 (`B=0`)** | 2.04 ms | **1.93 ms** | 6.57 ms | 4.19 ms | 0.95× | **3.22×** | 2.1× | `3.19e-11`\* (`1.02e-15`) | **B** |
| **EIA-930 2025 Full (`B=1,000`)** | **28.75 ms** | 31.20 ms | 61.45 ms | 1,257.16 ms | **1.09×** | **2.14×** | **43.7×** | `3.19e-11`\* (`2.22e-15`) | **C** |
| **CAMPD 2025 Stress (`B=2,000`)** | **75.99 ms** | 80.34 ms | 152.79 ms | 3,473.45 ms | **1.06×** | **2.01×** | **45.7×** | `1.32e-13` (`3.03e-14`) | **A** |

\*On `EIA-930`, `ARM64` matches both `NEON-C` and `Scalar-C` to `1.02e-15`–`2.22e-15` (machine epsilon); the `3.19e-11` difference against Python NumPy arises solely from pairwise vs sequential FP64 summation inside `np.cumsum` over large `10^{10}` MW² prefix-sum accumulators in `CISO`'s 90-day rolling windows.

---

## Scope, Limitations & Where We Lose

- **Short-Run Dispatch Margin vs Long-Run Capacity Buildout:** Reduced-form hourly MEFs (Graff Zivin et al. 2014; Holland et al. 2016) identify the **short-run operating margin** (holding the existing fleet fixed). Large permanent load additions (e.g., multi-GW data centers, full-fleet EV adoption, or building electrification) induce **long-run capacity entry and retirement** (solar, wind, storage, gas turbines), which requires capacity-expansion or structural dispatch modeling rather than short-run hourly regressions.
- **EPA CAMPD Small-Unit Coverage:** CEMS reporting under 40 CFR Part 75 covers fossil units $\ge 25\text{ MW}$ serving generators for sale. Small municipal peaking engines, behind-the-meter diesel backup generators, and non-emitting resources (nuclear, hydro, wind, solar, utility batteries) are absent from CAMPD's denominator.
- **Gross vs Net Load & Interstate Imports/Exports:** EPA CAMPD reports **gross** generator load (including ~3–7% station parasitic load), whereas EIA-930 reports **net** balancing-authority demand and interchange. In heavily interconnected regions (`NYIS`, `CISO`) and multi-state RTOs (`PJM`), marginal demand changes are partly served by cross-border imports whose stack emissions occur outside the home state's CEMS footprint (causing in-state `EIA-930` regressions to understate total continental emissions whenever imports are fossil-backed). Conversely, `TX` (`ERCOT`) is electrically near-isolated, and `WV` is analyzed strictly on stack-matched CAMPD fossil generation rather than multi-state PJM system demand.
- **Bootstrap Block Length:** Resampling complete 24-hour calendar days preserves intra-day diurnal correlation and cross-hour covariance for Peak vs Off-Peak tests, while assuming approximate independence across distinct calendar days (multi-day heatwaves or multi-day wind lulls exhibit serial correlation captured by the `L = 48`h Newey-West HAC SEs, whereas multi-day moving-block bootstraps are left as an extension).
- **Where Clang NEON-C Beats Raw ARM64 (`B=0`):** On the lightweight non-bootstrap pass (`B = 0`, ~`2–3 ms`), Clang `-O3` NEON-C edges out `dist/mef_arm64` by **~5%** (`2.61 ms` vs `2.75 ms` on CAMPD; `1.93 ms` vs `2.04 ms` on EIA-930) due to aggressive loop unrolling across the small fixed 24-hour setup and prefix-sum passes. Once the day-block bootstrap dominates (`B >= 1,000`), `dist/mef_arm64`'s 3-rep × 4-hour L1-resident NEON microkernel + 0-`udiv` Barrett SplitMix64 beats Clang NEON-C by **1.06×–1.09×**, Clang Scalar-C by **2.01×–2.14×**, and single-threaded Python NumPy by **43.5×–45.7×**.
- **Platform:** `dist/mef_arm64` is a macOS Apple Silicon (AArch64 Darwin) Mach-O binary. Linux and x86_64 users can compile the portable `baselines/c/mef_c.c` (`#if defined(__aarch64__)` guarded) or run `baselines/mef_oracle.py`.

---

## Reproducing All 6 Local Verification Gates

```bash
bash scripts/verify.sh
```

`scripts/verify.sh` runs 100% locally (zero GitHub-hosted CI minutes, zero hardcoded user paths):
1. Read-only SHA-256 verification of `data/manifest.json` (`scripts/fetch_data.py --verify`), byte-identical rebuild check of `dist/mef_arm64`, and clean `-Wall -Wextra -Werror` builds of `mef_c` and `mef_c_simd`.
2. Binary hygiene (`<= 65,536 B`, `nm -u` empty, valid `codesign -vvv`, `>= 100` NEON ops, `0` Darwin `x18` hits, `0` reg-31/SP/XZR/WZR hits).
3. Full disassembly, manifest, LF line-ending, and zero-leak pytest suite (`tests/test_binary_hygiene.py`).
4. Exact FP64 parity vs `statsmodels.OLS(HAC)`, C baselines, edge-case bootstrap batches, and exact adversarial exit codes (`1, 2, 3, 4, 11, 12`) including `NaN`/`±Inf` rejection and `(st_dev, st_ino)` input==output aliasing protection (`tests/test_parity.py`).
5. Static lint (`ruff check`) and benchmark/chart artifact presence checks.
6. Zero billable `.github/workflows` enforcement.
