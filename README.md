![mef-silicon header](assets/header.jpg)

# `mef-silicon`

**Hourly Marginal Emissions Factors ($\text{CO}_2$, $\text{SO}_2$, $\text{NO}_x$), Exact Newey-West Bartlett HAC Standard Errors, $O(1)$ Prefix-Summed 90-Day Rolling Trajectories & Day-Level Block Bootstrap in Raw Hand-Emitted Apple Silicon ARM64 + NEON Machine Code.**

Zero C compiler, zero assembler, zero linker, zero `libc`/`libm` imports: `silicon/build_mef.py` emits raw 32-bit little-endian AArch64 + 128-bit FP64 NEON `.2d` instruction words directly into a signed **16,630-byte** macOS Mach-O executable (`dist/mef_arm64`) using direct XNU kernel traps (`svc #0x80`). Building on the reduced-form hourly marginal-emissions framework of Graff Zivin, Kotchen & Mansur (2014, *JEBO*), Holland, Mansur, Muller & Yates (2016, *AER*), and Holland, Kotchen, Mansur & Yates (2022, *PNAS*), it estimates 2025 hourly marginal emissions across major US power markets directly from primary-source US EPA CAMPD and US EIA-930 records.

---

## Key Results on 2025 US Electricity Grids

![2025 US Hourly Marginal Emissions Factors & ARM64 NEON Benchmark](assets/mef_benchmark.png)

### Primary-Source Dataset Provenance (2025 Full Year, Newest Annual Vintage)

All datasets are built directly from US Federal Government public-domain primary sources (vintage checked `2026-12-24`; 2026 full-year EPA CAMPD state files are not yet published). Every derived panel and all six raw primary-source SHA-256 digests are pinned in `data/manifest.json` and enforced fail-closed (read-only by default) via `python3 scripts/fetch_data.py --verify`.

1. **US EPA Clean Air Markets Program Data (CAMPD) — 2025 Annual Bulk Hourly CEMS Emissions (`1.857 GB` raw unit-hour CSVs, `956` unique CEMS units, state-level footprints):**
   - **Exact Hourly Energy & Mass Conversions:** Following EPA CAMPD's hourly bulk-file specification, unit-hour electrical energy is $\text{Gross Load (MWh)} = \text{Gross Load (MW)} \times \text{Operating Time (hr)}$ (accounting for partial-hour startups and shutdowns). $\text{CO}_2\text{ (lbs)} = \text{CO}_2\text{ Mass (short tons)} \times 2{,}000.0$ (`1 US short ton = 0.90718474 metric tonnes`); $\text{SO}_2$ and $\text{NO}_x$ are reported directly in stack-measured `lbs`. Multiply any reported `lbs/MWh` MEF by `0.45359237` for metric `kg/MWh`.
   - **Clean Stack-Matched Unit-Hours (`campd_hourly_2025.csv`, `mef_campd_2025.bin`):** To ensure numerator and denominator span identical CEMS unit-hours, Panel 1 retains unit-hours with both positive energy ($\text{Gross Load} \times \text{Operating Time} > 0$) and positive monitored $\text{CO}_2$ mass. Both all-row state totals and excluded unmatched rows (`18,589` loaded unit-hours with blank $\text{CO}_2$, plus `0.27%–2.91%` of state $\text{CO}_2$ emitted during zero-load hours) are logged explicitly in `data/manifest.json`:
     - `NY` (`442.2 MB`, `234` units): all rows `67.14 TWh`, `32.97M short tons` (`29.91 Mt`) $\text{CO}_2$, `2,121.9 short tons` (`1,924.9 t`) $\text{SO}_2$, `10,739.1 short tons` (`9,742.4 t`) $\text{NO}_x$; stack-matched `67.10 TWh`, `32.01M short tons` (`29.04 Mt`) $\text{CO}_2$ (excludes `3,925` loaded rows with blank $\text{CO}_2$ and `32,675` zero-load $\text{CO}_2$ rows = `2.91%` of state $\text{CO}_2$).
     - `CA` (`430.4 MB`, `240` units): all rows `62.98 TWh`, `27.96M short tons` (`25.36 Mt`) $\text{CO}_2$, `139.8 short tons` (`126.8 t`) $\text{SO}_2$, `1,984.2 short tons` (`1,800.0 t`) $\text{NO}_x$; stack-matched `62.98 TWh`, `27.88M short tons` (`25.29 Mt`) $\text{CO}_2$ (excludes `0` blank-$\text{CO}_2$ loaded rows and `20,712` zero-load $\text{CO}_2$ rows = `0.27%`).
     - `TX` (`874.5 MB`, `428` units): all rows `345.23 TWh`, `213.37M short tons` (`193.56 Mt`) $\text{CO}_2$, `109,445.9 short tons` (`99,287.7 t`) $\text{SO}_2$, `89,306.4 short tons` (`81,017.4 t`) $\text{NO}_x$; stack-matched `344.71 TWh`, `211.16M short tons` (`191.56 Mt`) $\text{CO}_2$ (excludes `14,664` loaded rows with blank $\text{CO}_2$ and `44,136` zero-load $\text{CO}_2$ rows = `1.03%`).
     - `WV` (`110.1 MB`, `54` units): all rows `52.88 TWh`, `51.34M short tons` (`46.57 Mt`) $\text{CO}_2$, `38,657.7 short tons` (`35,069.7 t`) $\text{SO}_2$, `32,924.8 short tons` (`29,868.9 t`) $\text{NO}_x$; stack-matched `52.88 TWh`, `50.24M short tons` (`45.58 Mt`) $\text{CO}_2$ (excludes `0` blank-$\text{CO}_2$ loaded rows and `20,374` zero-load $\text{CO}_2$ rows = `2.13%`).
2. **US EIA Hourly Electric Grid Monitor (Form EIA-930, 2025 Six-Month Balance Files, last modified `2026-12-23`):**
   - `EIA930_BALANCE_2025_Jan_Jun.csv` (`47.57 MB`) & `EIA930_BALANCE_2025_Jul_Dec.csv` (`48.26 MB`) for balancing authorities `NYIS`, `CISO`, and `ERCO` (paired in Panel 2 with all-row state CEMS emissions from `NY`, `CA`, and `TX`).
   - **Exact UTC $\to$ LST Alignment & CISO Clock Correction:** EPA CAMPD reports Local Standard Time (LST) year-round with no DST shift (`365 × 24 = 8,760` hours). EIA-930 `UTC Time at End of Hour` is shifted by `-1h` (hour-beginning) plus each BA's fixed LST offset (`NYIS = UTC-5 EST`, `CISO = UTC-8 PST`, `ERCO = UTC-6 CST`). In raw 2025 EIA-930 records for `CISO`, timestamps from `2025-01-01` through `2025-12-02 19:00 UTC` carried an upstream `+1h` clock shift that EIA/CAISO corrected starting at `2025-12-02 20:00 UTC`. Shifting those `8,051` `CISO` rows by `-1h` aligns all **36/36** BA × month pairs strictly at **lag 0** (automated test in `tests/test_parity.py`; annual lag-0 `corr(Δnet_load, Δcampd_load)`: `NYIS = +0.8543`, `CISO = +0.8023`, `ERCO = +0.9375`).
   - **Complete Telemetry Repair Log (Every Timestamp in `data/manifest.json`):**
     - `NYIS`: `2` missing/zero demand hours (`2025-01-15` hours `17–18` EST) linearly interpolated.
     - `CISO`: `1` isolated `>45%` demand glitch (`2025-07-31` hour `11` PST: `11,819 -> 29,883.5 MW`), `1` realignment gap (`2025-12-02` hour `10` PST across demand, net generation, interchange, solar, and wind created by the upstream clock jump), plus `48` missing interchange hours (`2025-03-07/08` and `2025-10-31/11-01`) linearly interpolated.
     - `ERCO`: `24` full-day missing telemetry hours (`2025-12-05` hours `00–23` CST) across demand, net generation, solar, and wind—all interpolated rather than left as zero wind/solar—plus `48` missing interchange hours (`2025-12-04/05`) linearly interpolated.
3. **Citations:**
   - Graff Zivin, J. S., Kotchen, M. J., & Mansur, E. T. (2014). *Spatial and temporal heterogeneity of marginal emissions: Implications for electric cars and other electricity-shifting policies.* Journal of Economic Behavior & Organization, 107, 248–268.
   - Holland, S. P., Mansur, E. T., Muller, N. Z., & Yates, A. J. (2016). *Are There Environmental Benefits from Driving Electric Vehicles? The Importance of Local Factors.* American Economic Review, 106(12), 3700–3729.
   - Holland, S. P., Kotchen, M. J., Mansur, E. T., & Yates, A. J. (2022). *Why marginal CO2 emissions are not decreasing for US electricity: Estimates and implications for climate policy.* PNAS, 119(8), e2116632119.

### Empirical 2025 Marginal Emissions Factors (`dist/mef_arm64`, `L = 48`h NW HAC, `B = 1,000` Day-Block Bootstrap)

#### Panel 1: State-Level EPA CAMPD Stack-Matched Fossil Gross-Load MEFs (`lbs / MWh`, `gl * opt`, 4 States × 3 Pollutants)

Evening Peak averages the 5 hourly bins `h = 16..20` (`16:00–20:59 LST`); Off-Peak averages the 6 hourly bins `h = 0..5` (`00:00–05:59 LST`).

| State Footprint | Pollutant | Pooled FD MEF (±NW-48 SE) | Pooled Hr×Mo FE MEF (±NW-48 SE) | Evening Peak (`16:00–20:59`) | Off-Peak (`00:00–05:59`) | Peak − Off-Peak [95% Boot CI] | Min Hour | Max Hour |
|---|---|---:|---:|---:|---:|---|---:|---:|
| **`NY`** State CEMS | **$\text{CO}_2$** | **936.6** (±10.2) | 1,080.6 (±19.6) | 959.5 | 869.8 | **+89.6** [+60.6, +121.3] | 817.3 (h04) | 1,004.7 (h19) |
| **`NY`** State CEMS | **$\text{SO}_2$** | **0.108** (±0.025) | 0.273 (±0.059) | 0.209 | 0.096 | **+0.113** [+0.007, +0.217] | 0.042 (h04) | 0.351 (h18) |
| **`NY`** State CEMS | **$\text{NO}_x$** | **0.483** (±0.023) | 0.611 (±0.037) | 0.599 | 0.321 | **+0.279** [+0.200, +0.357] | 0.197 (h04) | 0.775 (h19) |
| **`CA`** State CEMS | **$\text{CO}_2$** | **815.0** (±4.1) | 854.0 (±3.5) | 813.3 | 801.3 | +12.1 [-6.0, +28.8] | 737.0 (h17) | 938.1 (h20) |
| **`CA`** State CEMS | **$\text{SO}_2$** | **0.004216** (±0.000028) | 0.004385 (±0.000037) | 0.004222 | 0.004100 | +0.000122 [-0.000082, +0.000320] | 0.003774 (h02) | 0.004642 (h12) |
| **`CA`** State CEMS | **$\text{NO}_x$** | **0.028** (±0.004) | 0.050 (±0.001) | -0.009 | 0.038 | **-0.047** [-0.067, -0.026] | -0.043 (h16) | 0.133 (h11) |
| **`TX`** State CEMS | **$\text{CO}_2$** | **1,135.4** (±4.8) | 1,122.5 (±9.2) | 1,129.5 | 1,184.7 | **-55.2** [-75.9, -32.4] | 1,044.9 (h16) | 1,228.9 (h05) |
| **`TX`** State CEMS | **$\text{SO}_2$** | **0.767** (±0.031) | 0.578 (±0.043) | 0.710 | 1.145 | **-0.435** [-0.634, -0.234] | 0.337 (h09) | 1.517 (h03) |
| **`TX`** State CEMS | **$\text{NO}_x$** | **0.565** (±0.012) | 0.579 (±0.020) | 0.540 | 0.626 | **-0.085** [-0.132, -0.037] | 0.371 (h16) | 0.753 (h22) |
| **`WV`** State CEMS | **$\text{CO}_2$** | **1,712.3** (±5.5) | 1,849.6 (±8.0) | 1,679.8 | 1,743.9 | **-64.1** [-90.0, -40.2] | 1,646.8 (h20) | 1,782.4 (h01) |
| **`WV`** State CEMS | **$\text{SO}_2$** | **2.005** (±0.071) | 1.468 (±0.071) | 2.023 | 1.927 | +0.096 [-0.349, +0.594] | 1.362 (h06) | 2.728 (h22) |
| **`WV`** State CEMS | **$\text{NO}_x$** | **1.353** (±0.033) | 1.261 (±0.026) | 1.317 | 1.418 | -0.101 [-0.302, +0.109] | 0.874 (h08) | 1.704 (h04) |

- **Empirical Spatial & Diurnal Patterns:** West Virginia's stack-matched fossil margin stands at **1,712.3 lbs $\text{CO}_2$/MWh** (`776.7 kg/MWh`) and **2.005 lbs $\text{SO}_2$/MWh**—more than **2.1×** California's fossil thermal margin (**815.0 lbs $\text{CO}_2$/MWh**, **0.004216 lbs $\text{SO}_2$/MWh**). Diurnal differentials diverge sharply across states once partial-hour operating time (`gl * opt`) is properly applied: `NY` exhibits a statistically positive evening-peak premium (**+89.6 lbs $\text{CO}_2$/MWh**, `+0.113 lbs SO₂/MWh`, `+0.279 lbs NOx/MWh`), `CA` shows no statistically significant $\text{CO}_2$ peak–off-peak spread (`+12.1 [-6.0, +28.8]`), whereas `TX` (**-55.2 lbs $\text{CO}_2$/MWh**, `-0.435 lbs SO₂/MWh`) and `WV` (**-64.1 lbs $\text{CO}_2$/MWh**) exhibit significantly higher marginal $\text{CO}_2$ intensity during overnight off-peak hours (`00:00–05:59 LST`) than during evening peak (`16:00–20:59 LST`). (Unit-level fuel/technology decomposition is outside the aggregate hourly CEMS panel.)

#### Panel 2: State CEMS Emissions Regressed on BA-Level EIA-930 System Demand (`CO₂ lbs / MWh`)

Note: Panel 2 pairs **state-level** total EPA CAMPD $\text{CO}_2$ emissions (`NY`, `CA`, `TX`) with **balancing-authority-level** EIA-930 system demand (`NYIS`, `CISO`, `ERCO`). These are reduced-form in-state emissions slopes per MWh of BA demand change—not interconnection-wide causal MEFs (cf. Graff Zivin et al. 2014; Holland et al. 2022)—because state borders and BA footprints do not coincide identically (e.g., non-ERCOT Texas plants in SPP/MISO/WECC account for roughly ~9% of TX CEMS $\text{CO}_2$, and municipal California utilities such as LADWP/SMUD outside CAISO account for roughly ~12.6% of CA CEMS $\text{CO}_2$) and cross-border interchange is not allocated to out-of-state stacks.

| State CEMS / BA Demand Pair | State CAMPD Fossil Load (FD) | BA EIA-930 Demand (FD, ±NW-48 SE) | BA EIA-930 Demand (Hr×Mo FE, ±NW-48 SE) | Directly Measured EIA-930 Series Context (2025) |
|---|---:|---:|---:|---|
| **`NY` / `NYIS`** | 936.6 (±10.2) | **687.9** (±17.3) | **914.7** (±26.7) | Mean demand `17.31 GW`, wind `0.80 GW`; non-fossil/interchange share & footprint gap attenuate 1-hour FD slope relative to Hr×Mo FE levels |
| **`CA` / `CISO`** | 815.0 (±4.1) | **102.6** (±13.8) | **766.0** (±45.1) | Mean demand `25.57 GW`, solar `5.67 GW` annual (`14.08 GW` midday `11:00–14:59 PST`), wind `2.26 GW`; strong non-CEMS & interchange cushioning on 1-hour FD vs day-to-day FE levels |
| **`TX` / `ERCO`** | 1,135.4 (±4.8) | **881.4** (±26.1) | **1,019.8** (±83.8) | Mean demand `55.70 GW`, wind `13.14 GW` annual, solar `7.70 GW` annual (`19.97 GW` midday `11:00–14:59 CST`); near-isolated BA with ~9% out-of-BA TX plants & gross-vs-net load gap |

---

## Estimator & Raw ARM64+NEON Architecture

1. **First-Differenced Hourly & Pooled MEF (`dE_t = α_h + β_h dG_t + u_t`):**
   - Exact FWL hour-demeaned slopes over all `D_eff = D - 1 = 364` complete 24-hour calendar days (`8,736` hours/region), independently cross-verified across **all 12 CAMPD `(state, pollutant)` pairs** (hourly + pooled FD and FE, `L = 48`h NW HAC) against `statsmodels.OLS(..., cov_type="HAC", cov_kwds={"maxlags": 48, "use_correction": False})` to **`1.48e-13`** max relative error on FD and **`8.31e-11`** max relative error on full 312-column FE (recorded per pair in `data/benchmark_results.json`).
   - Exact Newey-West Bartlett HAC standard errors (`L = 48` hours): 24-hour interacted slopes exploit orthogonal hour blocks (non-zero autocovariances at day multiples `24k <= L`), while pooled all-hours slopes run a 4-wide unrolled NEON `fmla.2d` dot-product kernel across every hourly lag `ℓ = 1..L`.
2. **Hour × Month × Region Fixed-Effects Levels MEF (`E_t = μ_{m,h} + β_h G_t + ε_t`):**
   - Vectorized 288-cell (`12 months × 24 hours`) demeaning over all `8,760` hours/region plus exact 48-hour Newey-West HAC SEs.
3. **$O(1)$ Rolling-Window MEF Trajectory (`W_days = 90` days, `275` overlapping windows × `24` hours):**
   - Builds four 24-hour prefix-sum arrays (`P_x, P_y, P_xx, P_xy`) over globally centered first differences (`xd, yd`) via NEON `fadd.2d`, then evaluates every rolling window slope in **$O(1)$** using NEON `fsub.2d` / `fmls.2d` / `fdiv.2d` with per-window scale-aware singularity checks.
4. **3-Rep × 4-Hour GEMM-Style L1-Resident Day-Block Bootstrap (`B = 1,000`, SplitMix64 PRNG):**
   - Resamples complete 24-hour calendar days to preserve intra-day diurnal covariance for 95% confidence bands and Peak (`16:00–20:59 LST`) vs Off-Peak (`00:00–05:59 LST`) difference tests.
   - **Single-Day Degenerate Draw Rejection & Exact Counters:** Any resample that draws only 1 distinct day (`day_w[last_idx] == D_eff`, which occurs with probability $1/9$ at the permitted minimum `D = 4`) is rejected and redrawn rather than collapsing onto the point estimate; both `boot_resampled_draws` and residual `boot_degen_hours` are reported in the 112-byte output header (verified identically across all 4 engines; both equal `0` on all 2025 empirical panels).
   - **Zero-`UDIV` Exact Barrett Reduction:** Replaces hardware `udiv` stalls in `splitmix64() % D_eff` with a precomputed exact 64-bit reciprocal `M = floor((2^64 - 1) / D_eff)` using 4 pipelined instructions (`umulh` + `msub` + `subs` + `csel`)—100% bit-exact for every 64-bit integer.
   - **24-Accumulator Register-Resident NEON Microkernel:** Packs `(xd, yd, xd2, xdy)` into six **`45.5 KiB`** (`364 × 128 B = 46,592 B`) L1-resident 4-hour slices and sweeps 3 bootstrap reps simultaneously using 31 of 32 NEON registers (`v0..v23` accumulators, `v24..v26` weights, `v27..v30` load staging). **Both optimizations (Barrett reduction + 3-rep × 4-hour packed microkernel) are ported identically into `baselines/c/mef_c_simd.c` for a 100% apples-to-apples comparison.**
5. **Hardened Systems Safety (Matched Across ARM64, NEON-C & Scalar-C):**
   - **Private Immutable Input Buffering:** Full input payload is read via `read()` into private anonymous memory (`MAP_PRIVATE | MAP_ANON` / `malloc`) before validating header dimensions, `month_of_day`, or finiteness—eliminating mutable-`mmap` TOCTOU bounds invalidation and `SIGBUS`.
   - **TOCTOU-Safe Output Aliasing Protection:** Output is opened **without** `O_TRUNC` (`O_WRONLY | O_CREAT`), checked via `fstat64(fd_out)` against the input's `(st_dev, st_ino)` (closing and exiting `4` on any match), and only then truncated via `ftruncate(fd_out, 0)` before writing.
   - **Post-Compute Finiteness Guard:** Every output FP64 word is scanned for IEEE-754 exponent `0x7FF` (`NaN` / `±Inf`, e.g., from finite-input overflow like `1.79e308`) before writing—exiting deterministically with code `12` across all three compiled binaries.

### Binary Properties & Disassembly Proof (`otool -tvj dist/mef_arm64`)

- **Total Size:** **16,630 bytes** (`7,744 B` `__text` = `1,936` AArch64 instructions, `40 B` `__const` rodata, inline SHA-256 ad-hoc `LC_CODE_SIGNATURE`).
- **SIMD & Syscalls:** **199** genuine 128-bit NEON `.2d` instructions (`45` Apple Silicon dependency-breaking `movi.2d #0`, `0` `eor.16b`), **49** direct XNU `svc #0x80` traps (`open`, `fstat64`, `stat64`, `lseek`, `read`, `mmap`, `ftruncate`, `write`, `close`, `exit`), **0** undefined symbols (`nm -u` empty), **0** Darwin `x18` references, **0** reg-31/SP/XZR/WZR violations across an exhaustive instruction-by-instruction audit.
- **Dynamic Linking Note:** `LC_LOAD_DYLIB /usr/lib/libSystem.B.dylib` is included solely because macOS `dyld` mandates it on main executables; `nm -u dist/mef_arm64` exits 0 with empty output (zero libc/libm symbols imported or called).

| Address | Machine Word | Assembly | Kernel Role |
|---|---|---|---|
| `0x100001470` | `d53be000` | `mrs x0, CNTFRQ_EL0` | Read live hardware counter frequency (`24 MHz` / `1 GHz`) |
| `0x10000147c` | `d53be041` | `mrs x1, CNTVCT_EL0` | Architectural timer start (preceded by `isb`) |
| `0x100001a28` | `4e64cc40` | `fmla.2d v0, v2, v4` | 4-wide unrolled NEON Newey-West lagged score dot product |
| `0x100001a3c` | `7e70d800` | `faddp.2d d0, v0` | Pairwise horizontal lane reduction |
| `0x100001aa8` | `1e62ac21` | `fcsel d1, d1, d2, ge` | Branchless child selection in top-down bootstrap heapsort |
| `0x100002558` | `4eeccd04` | `fmls.2d v4, v8, v12` | $O(1)$ prefix-sum rolling denominator `rxx - sx^2 / W` |
| `0x100002590` | `6e64fcc6` | `fdiv.2d v6, v6, v4` | Vectorized rolling 90-day MEF slope |
| `0x100002760` | `ca5b7b66` | `eor x6, x27, x27, lsr #30` | Fused-shift SplitMix64 PRNG mixing step |
| `0x100002774` | `9bd17cc7` | `umulh x7, x6, x17` | Exact 0-`udiv` Barrett SplitMix64 day-index modulo |
| `0x1000027dc` | `6e61d800` | `ucvtf.2d v0, v0` | Vectorized 8-wide NEON `uint64 -> FP64` weight conversion |
| `0x1000029e8` | `6f00e400` | `movi.2d v0, #0000000000000000` | Dependency-breaking Apple Silicon NEON accumulator zeroing |
| `0x100002a74` | `4fd81360` | `fmla.2d v0, v27, v24[0]` | 2× unrolled indexed-lane 3-rep × 4-hour microkernel (day `d`, rep 0) |
| `0x100002af4` | `4fda1b70` | `fmla.2d v16, v27, v26[1]` | 2× unrolled indexed-lane 3-rep × 4-hour microkernel (day `d+1`, rep 2) |

---

## Verified Parity & Matched-Workload Benchmarks

- **Host:** Apple M5 Max (`arm64`, 18-core, `macOS 27.3.1`, `Apple clang version 21.0.0`, Python `3.13.18`, NumPy `2.5.5`, statsmodels `0.15.0`, single-threaded BLAS pinned via `VECLIB_MAXIMUM_THREADS=1`).
- **Matched Algorithm & Timer Boundaries:** All compiled engines run the exact same algorithm (including 0-`udiv` Barrett reduction, top-down heapsort, and the 6-slice 3-rep × 4-hour NEON bootstrap microkernel in `mef_c_simd.c`, compiled with strict IEEE-754 `clang -O3 -mcpu=native` and zero `-ffast-math`) inside identical `isb` + `CNTVCT_EL0` compute-only boundaries, converting ticks via overflow-safe `(ticks / freq) * 1e9 + ((ticks % freq) * 1e9) / freq`. Live `CNTFRQ_EL0` is verified in `(24,000,000, 1,000,000,000)` Hz per binary in `data/benchmark_results.json`.
- **Interleaved Protocol & Parity Classes:** 1 warmup + 9 interleaved trials (5 for `B = 2,000`) rotating engine order per trial; medians reported directly from `data/benchmark_results.json`. Parity classes are assigned strictly by measured relative error (`Class A`: `< 1e-12`, `Class B`: `< 1e-9`, `FAIL`: otherwise or any non-finite value).

| Workload | Raw ARM64 NEON (`dist/mef_arm64`) | Matched NEON-C (`mef_c_simd`) | Clang Scalar-C (`mef_c`, no-vec) | Python NumPy (1-thr) | ARM64 vs Matched NEON-C | ARM64 vs Scalar-C | ARM64 vs Python | Max Rel Err vs Oracle (vs NEON-C) | Parity Class |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **CAMPD 2025 (`B=0`)** | **2.53 ms** | 2.54 ms | 8.44 ms | 5.25 ms | **1.00×** | **3.33×** | **2.1×** | `9.43e-15` (`4.12e-15`) | **A** |
| **CAMPD 2025 Full (`B=1,000`)** | **24.43 ms** | 25.34 ms | 74.48 ms | 1,403.32 ms | **1.04×** | **3.05×** | **57.5×** | `1.91e-14` (`1.92e-14`) | **A** |
| **EIA-930 2025 (`B=0`)** | **1.91 ms** | 1.94 ms | 6.51 ms | 4.04 ms | **1.02×** | **3.41×** | **2.1×** | `3.19e-11`\* (`1.02e-15`) | **B** |
| **EIA-930 2025 Full (`B=1,000`)** | **18.81 ms** | 19.29 ms | 56.59 ms | 1,042.42 ms | **1.03×** | **3.01×** | **55.4×** | `3.19e-11`\* (`2.22e-15`) | **B** |
| **CAMPD 2025 Stress (`B=2,000`)** | **49.50 ms** | 50.61 ms | 146.83 ms | 2,752.38 ms | **1.02×** | **2.97×** | **55.6×** | `1.91e-14` (`1.92e-14`) | **A** |

\*On `EIA-930`, `ARM64` matches both `NEON-C` and `Scalar-C` to `1.02e-15`–`2.22e-15` (machine epsilon). The `3.19e-11` difference against Python NumPy occurs specifically at **`ERCO` $\text{CO}_2$, rolling window index `118`, hour `06` (`06:00–06:59 CST`)**, arising solely from pairwise vs sequential FP64 summation inside `np.cumsum` over large `10^{10}` MW² prefix-sum accumulators.

### Lower-Tail Two-Sided Audit Receipt (Apple M5 Max, Dec 25, 2026)

| Field | Value |
|---|---|
| **`arm64_ms`** | **`24.43 ms`** (primary `CAMPD 2025 B=1,000`; pre-fix live M5 Max: `35.65 ms`) |
| **`fair_c_ms`** | **`25.34 ms`** (`clang -O3 -mcpu=native`, strict IEEE-754; pre-fix live M5 Max: `26.27 ms`) |
| **`live_ratio`** | **`1.037×`** (`1.04×`, `fair_c_ms / arm64_ms`; `1.00×–1.04×` across all 5 workloads; pre-fix live M5 Max: `0.737×`) |
| **`prior_ratio`** | **`0.601×`** (`0.60×` on Apple M5: `32.58 ms / 54.25 ms`) |
| **`asm_handicap_found`** | **`YES`** — 5 genuine Apple Silicon assembly handicaps (all already optimized by Clang, fixed with zero algorithmic change): (1) 45 `eor.16b v, v, v` false-dependency zeroings including all 24 bootstrap accumulators `v0..v23` $\to$ `movi.2d v, #0`; (2) 26.3M redundant `dup.2d` + scalar weight loads in `_pc_mk_day` $\to$ 2× day-unrolled `ldr q` + software-pipelined indexed-lane `fmla.2d Vd, Vn, Vm[0/1]`; (3) scalar cross-domain GP$\to$FP `ucvtf d0, x6` weight conversion $\to$ 8-wide NEON `ucvtf.2d`; (4) 3 unfused `lsr` instructions per SplitMix64 draw + unhoisted constants $\to$ fused `eor Xd, Xn, Xm, lsr #imm` + hoisted constants; (5) unpredictable 50/50 left-vs-right child branch + per-level `a[root]` store-to-load forwarding hazard in `_heapsort` $\to$ branchless `csel`/`fcsel` + register-held sift value (identical top-down heapsort algorithm). |
| **`c_ffast_math_check`** | **`CLEAN`** — `baselines/c/mef_c_simd.c` compiles with `clang -O3 -mcpu=native -Wall -Wextra -Werror` (zero `-ffast-math`), confirmed strict IEEE-754 via `otool -tV`. |
| **`verdict`** | **`PARITY_RESTORED (TIE)`** — removing the 5 assembly-side handicaps eliminated 100% of the `9.4 ms` (`~32%`) gap and moved all 5 workloads to `1.00×–1.04×` live parity at `1.91e-14` (Class A) FP64 accuracy and 100% 6-gate `scripts/verify.sh` pass. |

---

## Scope, Limitations & Where We Lose

- **Matched Clang `-O3` NEON-C Parity (`1.00×–1.04×`):** Once both `dist/mef_arm64` and `baselines/c/mef_c_simd.c` execute the exact same algorithm without Apple Silicon assembly-side handicaps (`movi.2d #0`, indexed-lane `fmla.2d`, 8-wide `ucvtf.2d`, fused-shift `eor`, branchless `csel`/`fcsel` top-down heapsort), raw ARM64+NEON and Apple Clang 21 (`-O3 -mcpu=native`, strict IEEE-754) tie within `0%–4%` (`1.00×–1.04×`) across all five workloads (`24.43 ms` vs `25.34 ms` on `CAMPD B=1,000`). The standalone zero-libc `16.6 KiB` Mach-O beats Clang Scalar-C by **2.97×–3.41×** and single-threaded Python NumPy by **55.4×–57.5×** on full bootstrap runs with exact FP64 parity.
- **Short-Run Dispatch Margin vs Long-Run Capacity Buildout:** Reduced-form hourly MEFs (Graff Zivin et al. 2014; Holland et al. 2016) identify the **short-run operating margin** (holding the existing fleet fixed). Large permanent load additions induce **long-run capacity entry and retirement**, which requires capacity-expansion or structural dispatch modeling rather than short-run hourly regressions.
- **State vs BA Footprints & Interstate Imports:** EPA CAMPD reports state-level **gross** generator load for fossil units $\ge 25\text{ MW}$ under 40 CFR Part 75 (excluding non-emitting resources and small units), whereas EIA-930 reports balancing-authority **net** system demand and interchange. In Panel 2, state CEMS boundaries do not exactly match BA boundaries (roughly ~9% of TX CEMS $\text{CO}_2$ sits outside ERCOT and ~12.6% of CA CEMS $\text{CO}_2$ sits outside CAISO), and cross-border import emissions occur outside the home state's CEMS footprint; Graff Zivin et al. (2014) and Holland et al. (2022) instead estimate interconnection-level models.
- **Bootstrap Block Length:** Resampling complete 24-hour calendar days preserves intra-day diurnal covariance for Peak vs Off-Peak tests while assuming approximate independence across distinct calendar days (multi-day autocorrelation is captured by the `L = 48`h Newey-West HAC SEs).
- **Platform:** `dist/mef_arm64` is a macOS Apple Silicon (AArch64 Darwin) Mach-O binary. Linux and x86_64 users can compile the portable `baselines/c/mef_c.c` (`#if defined(__aarch64__)` guarded) or run `baselines/mef_oracle.py`.

---

## Reproducing All 6 Local Verification Gates

```bash
bash scripts/verify.sh
```

`scripts/verify.sh` runs 100% locally (zero GitHub-hosted CI minutes, zero hardcoded user paths):
1. Strict fail-closed SHA-256 verification of `data/manifest.json` + all 6 raw upstream pins (`scripts/fetch_data.py --verify`), byte-identical rebuild check of `dist/mef_arm64`, and clean `-Wall -Wextra -Werror` builds of `mef_c` and `mef_c_simd`.
2. Binary hygiene (`<= 65,536 B`, `nm -u` empty, valid `codesign -vvv`, `>= 100` NEON ops, `0` Darwin `x18` hits, `0` exhaustive reg-31/SP/XZR/WZR hits).
3. Full disassembly, fail-closed manifest negative tests, README-vs-JSON consistency, LF line-ending, and zero-leak pytest suite (`tests/test_binary_hygiene.py`).
4. Exact NaN-safe FP64 parity vs `statsmodels.OLS(HAC)` and C baselines, 36/36 per-BA × per-month lag-0 alignment verification, `D = 4` single-day bootstrap resampling parity, and exact adversarial exit codes (`1, 2, 3, 4, 11, 12`) including `1.79e308` finite-input overflow and TOCTOU-safe `(st_dev, st_ino)` aliasing protection (`tests/test_parity.py`).
5. Static lint (`ruff check`) and benchmark/chart artifact presence checks.
6. Zero billable `.github/workflows` enforcement.

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (mef-silicon):** **No — Rust / C (LLVM) with explicit NEON intrinsics ties raw ASM within ~4% (`1.04×` live on Apple M5 Max after fixing 5 assembly handicaps, up from `0.60×` prior on M5).** Once the hand-emitted kernel eliminates Apple Silicon `eor.16b` false dependencies (`movi.2d #0`), redundant `dup.2d` broadcasts (indexed-lane `fmla.2d`), scalar `ucvtf` conversions (`ucvtf.2d`), unfused SplitMix64 shifts, and the 50/50 child branch in heapsort (`csel`/`fcsel`), raw ARM64 and matched Clang `-O3 -mcpu=native` NEON-C execute at virtual parity (`24.43 ms` vs `25.34 ms`, `1.04×`, and `1.00×–1.04×` across all 5 workloads). Because Rust (`rustc -C opt-level=3 -C target-cpu=native` + `std::arch::aarch64`) shares the same LLVM AArch64 backend as Clang `-O3 -mcpu=native`, Rust/C delivers virtually identical speed alongside compile-time safety, `x86_64`/Linux portability, and easy multi-core scaling without raw assembly maintenance.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3 -mcpu=native` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`EPA CAMPD 2025 Hourly MEF + B=1,000 Day-Block Boot`) | **`24.43 ms`** (`1.00×`) | `25.34 ms` (**`1.04×`**) | `74.48 ms` (`3.05×`) | 1,403.32 ms (`57.5×` vs Python NumPy (55.4× EIA)) |
| **Binary Footprint & Imports** | **`16,630 B`**, `378` NEON/Q ops, **`0` libc/libm imports** | `50,728 B` (`clang`/LLVM; same backend as `rustc`) | `50,696 B` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.
