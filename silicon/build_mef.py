#!/usr/bin/env python3
"""Pure raw ARM64+NEON Mach-O executable builder for mef-silicon (dist/mef_arm64).

Zero compiler (no clang/gcc/as/ld), zero libc/libm imports (direct XNU svc #0x80),
inline SHA-256 LC_CODE_SIGNATURE, <= 65,536 B binary budget.

Implements:
  1. First-Differenced Hourly & Pooled MEF (`dE_t = alpha_h + beta_h dG_t + u_t`)
     with Exact Newey-West Bartlett HAC Standard Errors (lag L, NEON .2d dot products).
  2. Hour x Month x Region Fixed-Effects Levels MEF (`E_t = mu_{m,h} + beta_h G_t + eps_t`)
     with Exact Newey-West Bartlett HAC Standard Errors.
  3. Rolling-Window Hourly MEF Trajectory (`W_days` days) via O(1) NEON .2d prefix sums.
  4. Day-Level 24-Hour Block Bootstrap (B reps, SplitMix64 PRNG + 0-UDIV Barrett modulo)
     using a 3-rep x 4-hour 24-accumulator register-resident NEON .2d microkernel over
     six 45.5 KiB L1-resident slices (v0..v23 accumulators, v24..v26 weights, v27..v30 data),
     with single-day degenerate draw resampling and exact rejection counters.

Exit codes (strict deterministic contract):
  0  = success
  1  = bad CLI args (expected: mef_arm64 <input.bin> <output.bin>)
  2  = input open / fstat / lseek / read error or size < 64 B
  3  = bad header magic / bounds / file-size overflow / invalid month_of_day
  4  = output aliases input (path or fstat st_dev/st_ino) or output open error
  5  = output ftruncate / write error
  6  = anonymous mmap allocation error
  11 = non-finite FP64 input (NaN or +/-Inf via IEEE-754 exponent 0x7FF)
  12 = degenerate regressor variance or non-finite output (overflow to NaN / +/-Inf)
"""

from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    emit_check_not_same_file_subroutine,
    emit_exit,
    emit_mmap_anon,
    emit_open_and_read_private_subroutine,
    emit_write_file_subroutine,
)

MEF_IN_MAGIC = 0x4D454653494C3031
MEF_OUT_MAGIC = 0x4D45464F55543031
OUT_HEADER_SIZE = 112  # 14 uint64s (16-byte aligned)
MAX_INPUT_BYTES = 512 * 1024 * 1024  # 512 MiB hard upper bound on private input copy
MAX_BOOT_RETRIES = 1024

# Context struct layout relative to x20 (CTX base in anonymous mmap workspace).
# All offsets are 8- or 16-byte aligned and < 0x4000 (16 KiB reserved header page).
CTX_R = 0x000
CTX_P = 0x008
CTX_D = 0x010
CTX_L = 0x018
CTX_W_DAYS = 0x020
CTX_B = 0x028
CTX_SEED = 0x030
CTX_T = 0x038
CTX_D_EFF = 0x040
CTX_T_FD = 0x048
CTX_N_WIN = 0x050
CTX_OUT_SIZE = 0x058
CTX_IDX_LO = 0x060
CTX_IDX_HI = 0x068
CTX_FREQ = 0x070
CTX_T0 = 0x078

CTX_PTR_MONTH = 0x080
CTX_PTR_G_ALL = 0x088
CTX_PTR_E_ALL = 0x090
CTX_PTR_DG = 0x098
CTX_PTR_XD = 0x0A0
CTX_PTR_XD2 = 0x0A8
CTX_PTR_YD = 0x0B0
CTX_PTR_XDY = 0x0B8
CTX_PTR_SCORES_FD = 0x0C0
CTX_PTR_Z_POOL = 0x0C8
CTX_PTR_XG = 0x0D0
CTX_PTR_YE = 0x0D8
CTX_PTR_SCORES_FE = 0x0E0
CTX_PTR_PX = 0x0E8
CTX_PTR_PY = 0x0F0
CTX_PTR_PXX = 0x0F8
CTX_PTR_PXY = 0x100
CTX_PTR_BOOT_PACK = 0x108
CTX_PTR_DAY_W = 0x110
CTX_PTR_NZ_DAY = 0x118
CTX_PTR_NZ_W = 0x120
CTX_PTR_BOOT_BETA = 0x128
CTX_PTR_BOOT_DIFF = 0x130
CTX_PTR_OUT_BUF = 0x138
CTX_CUR_G = 0x140
CTX_CUR_E = 0x148
CTX_BOOT_RESAMPLED = 0x150
CTX_BOOT_DEGEN_H = 0x158

# Scalar FP64 slots inside CTX (offset 0x160..0x1F8)
CTX_INV_DEFF = 0x160
CTX_INV_LP1 = 0x168
CTX_INV_W = 0x170
CTX_SXX_FD_POOL = 0x178
CTX_SXX_FE_POOL = 0x180
CTX_BETA_FD_POOL = 0x188
CTX_SE_FD_POOL = 0x190
CTX_BETA_FE_POOL = 0x198
CTX_SE_FE_POOL = 0x1A0
CTX_PEAK_MEAN = 0x1A8
CTX_OFFPEAK_MEAN = 0x1B0
CTX_PEAK_DIFF = 0x1B8
CTX_DIFF_SE = 0x1C0
CTX_DIFF_LO = 0x1C8
CTX_DIFF_HI = 0x1D0
CTX_IN_PATH = 0x1D8
CTX_OUT_PATH = 0x1E0
CTX_IN_DEV = 0x1E8
CTX_IN_INO = 0x1F0

# Fixed small tables inside CTX (16-byte aligned)
CTX_MONTH_CNT = 0x200       # 12 * 8 = 96 B
CTX_INV_MONTH_CNT = 0x260   # 12 * 8 = 96 B
CTX_MEAN_DG = 0x300         # 24 * 8 = 192 B
CTX_SXX_FD = 0x3C0
CTX_SCALE_FD = 0x480
CTX_SXX_FE = 0x540
CTX_SCALE_FE = 0x600
CTX_MEAN_DE = 0x6C0
CTX_SXY_FD = 0x780
CTX_BETA_FD = 0x840
CTX_MEAT_FD_H = 0x900
CTX_SXY_FE = 0x9C0
CTX_BETA_FE = 0xA80
CTX_MEAT_FE_H = 0xB40
CTX_SG = 0xC00
CTX_SE = 0xCC0
CTX_SGG = 0xD80
CTX_SGE = 0xE40
CTX_MEAN_G_MH = 0x1000      # 12 * 24 * 8 = 2304 B (0x900)
CTX_MEAN_E_MH = 0x1900      # 12 * 24 * 8 = 2304 B (0x900)
CTX_HEADER_SIZE = 0x4000    # 16 KiB


def _add_ctx_ptr(asm: Arm64Asm, dst: int, off: int) -> None:
    """Compute dst = x20 + off (handles off up to 0x3FFF cleanly)."""
    if off < 4096:
        asm.add_imm(dst, 20, off)
    else:
        asm.add_imm(dst, 20, off >> 12, shift12=True)
        rem = off & 0xFFF
        if rem:
            asm.add_imm(dst, dst, rem)


def _emit_zero_24_subroutine(asm: Arm64Asm) -> None:
    """Zero 24 FP64 values (192 bytes) at x0 using NEON movi.2d #0 + stp_q."""
    asm.label("_zero_24")
    asm.movi_2d_zero(0)
    for off in range(0, 192, 32):
        asm.stp_q(0, 0, 0, off)
    asm.ret()


def _emit_zero_288_subroutine(asm: Arm64Asm) -> None:
    """Zero 12 x 24 FP64 values (2304 bytes) at x0 using NEON movi.2d #0 + stp_q_post."""
    asm.label("_zero_288")
    asm.movi_2d_zero(0)
    asm.movz(1, 72)  # 72 * 32 = 2304 B
    asm.label("_zero_288_loop")
    asm.stp_q_post(0, 0, 0, 32)
    asm.subs_imm(1, 1, 1)
    asm.b_cond("ne", "_zero_288_loop")
    asm.ret()


def _emit_copy_24_subroutine(asm: Arm64Asm) -> None:
    """Copy 24 FP64 values (192 bytes) from x1 to x0 via NEON ldp_q/stp_q."""
    asm.label("_copy_24")
    for off in range(0, 192, 32):
        asm.ldp_q(0, 1, 1, off)
        asm.stp_q(0, 1, 0, off)
    asm.ret()


def _emit_neon_dot_subroutine(asm: Arm64Asm) -> None:
    """Compute exact FP64 dot product sum_{i=0}^{n-1} a[i]*b[i] using 4-wide NEON fmla.2d.

    Input:  x0 = a, x1 = b, x2 = n
    Output: d0 = dot product
    Clobbers: x0-x3, v0-v5
    """
    asm.label("_neon_dot")
    asm.movi_2d_zero(0)  # acc0
    asm.movi_2d_zero(1)  # acc1

    asm.lsr_imm(3, 2, 2)  # x3 = n // 4
    asm.cbz(3, "_ndot_tail_check")
    asm.label("_ndot_loop4")
    asm.ldp_q_post(2, 3, 0, 32)
    asm.ldp_q_post(4, 5, 1, 32)
    asm.fmla_2d(0, 2, 4)
    asm.fmla_2d(1, 3, 5)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_ndot_loop4")

    asm.label("_ndot_tail_check")
    asm.fadd_2d(0, 0, 1)
    asm.faddp_d(0, 0)  # d0 = acc0[0] + acc0[1]

    asm.ubfx(3, 2, 0, 2)  # x3 = n & 3
    asm.cbz(3, "_ndot_done")
    asm.label("_ndot_tail")
    asm.ldr_d_post(2, 0, 8)
    asm.ldr_d_post(3, 1, 8)
    asm.fmadd_d(0, 2, 3, 0)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_ndot_tail")

    asm.label("_ndot_done")
    asm.ret()


def _emit_heapsort_f64_subroutine(asm: Arm64Asm) -> None:
    """In-place ascending branchless top-down heapsort for FP64 array a[0..n-1].

    Algorithm-identical to baselines/c/mef_c_simd.c (standard top-down sift-down),
    fixing the two assembly handicaps:
      1. Branchless csel/fcsel for left-vs-right child selection (matching Clang's csel
         and eliminating ~1.5M unpredictable 50/50 data-dependent branch mispredicts).
      2. Keeping the sifted root value in d0 during sift-down (eliminating per-level
         a[root] store-to-load forwarding hazards).

    Input: x0 = a, x1 = n. Preserves x19-x28, FP, LR. Clobbers x2-x5, d0-d3.
    """
    asm.label("_heapsort")
    asm.cmp_imm(1, 2)
    asm.b_cond("lo", "_hs_ret")

    # Phase 1: heapify from start = n/2 - 1 down to 0
    asm.lsr_imm(2, 1, 1)  # x2 = start
    asm.label("_hs_build_loop")
    asm.cbz(2, "_hs_extract_init")
    asm.sub_imm(2, 2, 1)
    asm.mov(3, 2)  # root = start
    asm.ldr_d_reg_lsl3(0, 0, 3)  # d0 = val = a[start]

    asm.label("_hs_sift1")
    asm.lsl_imm(4, 3, 1)
    asm.add_imm(4, 4, 1)  # child = 2*root + 1
    asm.cmp(4, 1)
    asm.b_cond("hs", "_hs_sift1_store")
    asm.add_imm(5, 4, 1)  # right = child + 1
    asm.ldr_d_reg_lsl3(1, 0, 4)  # d1 = a[child]
    asm.cmp(5, 1)
    asm.b_cond("hs", "_hs_sift1_cmp")
    asm.ldr_d_reg_lsl3(2, 0, 5)  # d2 = a[right]
    asm.fcmp_d(1, 2)
    asm.csel(4, 4, 5, "ge")
    asm.fcsel_d(1, 1, 2, "ge")

    asm.label("_hs_sift1_cmp")
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_hs_sift1_store")
    asm.str_d_reg_lsl3(1, 0, 3)
    asm.mov(3, 4)
    asm.b("_hs_sift1")

    asm.label("_hs_sift1_store")
    asm.str_d_reg_lsl3(0, 0, 3)
    asm.b("_hs_build_loop")

    # Phase 2: standard top-down extraction from end = n - 1 down to 1
    asm.label("_hs_extract_init")
    asm.sub_imm(2, 1, 1)  # x2 = end
    asm.label("_hs_ext_loop")
    asm.cbz(2, "_hs_ret")
    asm.ldr_d(3, 0, 0)            # d3 = max = a[0]
    asm.ldr_d_reg_lsl3(0, 0, 2)   # d0 = val = a[end]
    asm.str_d_reg_lsl3(3, 0, 2)   # a[end] = max

    asm.movz(3, 0)  # root = 0
    asm.label("_hs_sift2")
    asm.lsl_imm(4, 3, 1)
    asm.add_imm(4, 4, 1)  # child = 2*root + 1
    asm.cmp(4, 2)
    asm.b_cond("hs", "_hs_ext_store")
    asm.add_imm(5, 4, 1)  # right = child + 1
    asm.ldr_d_reg_lsl3(1, 0, 4)  # d1 = a[child]
    asm.cmp(5, 2)
    asm.b_cond("hs", "_hs_sift2_cmp")
    asm.ldr_d_reg_lsl3(2, 0, 5)  # d2 = a[right]
    asm.fcmp_d(1, 2)
    asm.csel(4, 4, 5, "ge")
    asm.fcsel_d(1, 1, 2, "ge")

    asm.label("_hs_sift2_cmp")
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_hs_ext_store")
    asm.str_d_reg_lsl3(1, 0, 3)
    asm.mov(3, 4)
    asm.b("_hs_sift2")

    asm.label("_hs_ext_store")
    asm.str_d_reg_lsl3(0, 0, 3)
    asm.sub_imm(2, 2, 1)
    asm.b("_hs_ext_loop")

    asm.label("_hs_ret")
    asm.ret()


def _emit_boot_stats_subroutine(asm: Arm64Asm) -> None:
    """Compute (se, lo95, hi95) from sorted FP64 array a[0..B-1].

    Input:  x0 = a (sorted), x1 = B (B >= 1), x20 = CTX
    Output: d0 = sample SD (ddof=1, 0.0 if B < 2), d1 = a[idx_lo], d2 = a[idx_hi]
    Clobbers: x2-x5, v0-v7
    """
    asm.label("_boot_stats")
    # Pass 1: NEON sum -> mean
    asm.mov(2, 0)
    asm.movi_2d_zero(4)
    asm.lsr_imm(3, 1, 1)
    asm.cbz(3, "_bs_sum_tail")
    asm.label("_bs_sum_loop")
    asm.ldr_q_post(5, 2, 16)
    asm.fadd_2d(4, 4, 5)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_bs_sum_loop")
    asm.label("_bs_sum_tail")
    asm.faddp_d(4, 4)
    asm.tbz(1, 0, "_bs_mean_div")
    asm.ldr_d(5, 2, 0)
    asm.fadd_d(4, 4, 5)
    asm.label("_bs_mean_div")
    asm.ucvtf_d_x(6, 1)
    asm.fdiv_d(4, 4, 6)  # d4 = mean
    asm.dup_2d_elem0(4, 4)

    # Pass 2: NEON sum of squared deviations
    asm.mov(2, 0)
    asm.movi_2d_zero(3)
    asm.lsr_imm(3, 1, 1)
    asm.cbz(3, "_bs_ss_tail")
    asm.label("_bs_ss_loop")
    asm.ldr_q_post(5, 2, 16)
    asm.fsub_2d(5, 5, 4)
    asm.fmla_2d(3, 5, 5)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_bs_ss_loop")
    asm.label("_bs_ss_tail")
    asm.faddp_d(3, 3)
    asm.tbz(1, 0, "_bs_sd_calc")
    asm.ldr_d(5, 2, 0)
    asm.fsub_d(5, 5, 4)
    asm.fmadd_d(3, 5, 5, 3)

    asm.label("_bs_sd_calc")
    asm.cmp_imm(1, 2)
    asm.b_cond("lo", "_bs_sd_zero")
    asm.sub_imm(4, 1, 1)
    asm.ucvtf_d_x(6, 4)
    asm.fdiv_d(0, 3, 6)
    asm.fsqrt_d(0, 0)
    asm.b("_bs_quantiles")
    asm.label("_bs_sd_zero")
    asm.movi_2d_zero(0)

    asm.label("_bs_quantiles")
    asm.ldr(4, 20, CTX_IDX_LO)
    asm.ldr(5, 20, CTX_IDX_HI)
    asm.ldr_d_reg_lsl3(1, 0, 4)
    asm.ldr_d_reg_lsl3(2, 0, 5)
    asm.ret()


def _emit_nw_hourly_24_subroutine(asm: Arm64Asm) -> None:
    """Compute Newey-West Bartlett HAC meat across 24 hours for scores[n_days, 24].

    Input: x0 = scores_ptr, x1 = n_days, x2 = meat_dst_24_ptr, x20 = CTX
    Preserves x19-x28, FP, LR. Clobbers x3-x12, v0-v7.
    """
    asm.label("_nw_hourly_24")
    asm.stp_pre(FP, LR, SP, -16)
    asm.mov(9, 0)   # x9 = scores
    asm.mov(10, 1)  # x10 = n_days
    asm.mov(11, 2)  # x11 = meat_dst

    # Zero meat_dst[24]
    asm.mov(0, 11)
    asm.bl("_zero_24")

    # Lag 0: meat[h] += sum_d scores[d, h]^2
    asm.mov(3, 9)   # row ptr
    asm.mov(4, 10)  # day counter
    asm.label("_nwh_lag0_day")
    asm.mov(5, 11)  # meat cursor
    asm.movz(6, 12)  # 12 x .2d = 24 hours
    asm.label("_nwh_lag0_h")
    asm.ldr_q_post(0, 3, 16)
    asm.ldr_q(1, 5, 0)
    asm.fmla_2d(1, 0, 0)
    asm.str_q_post(1, 5, 16)
    asm.subs_imm(6, 6, 1)
    asm.b_cond("ne", "_nwh_lag0_h")
    asm.subs_imm(4, 4, 1)
    asm.b_cond("ne", "_nwh_lag0_day")

    # Day-multiple lags k = 1 .. min(L // 24, n_days - 1)
    asm.ldr(3, 20, CTX_L)
    asm.movz(4, 24)
    asm.udiv(5, 3, 4)  # x5 = L // 24
    asm.sub_imm(6, 10, 1)  # x6 = n_days - 1
    asm.cmp(5, 6)
    asm.csel(5, 5, 6, "lo")  # x5 = max_k
    asm.cbz(5, "_nwh_done")

    asm.movz(7, 1)  # x7 = k
    asm.ldr_d(6, 20, CTX_INV_LP1)  # d6 = 1/(L+1)
    asm.ldr_d_lit(7, "_c_one")
    asm.ldr_d_lit(5, "_c_two")

    asm.label("_nwh_k_loop")
    # w = 2.0 * (1.0 - (24 * k) * inv_lp1)
    asm.movz(4, 24)
    asm.mul(4, 7, 4)
    asm.ucvtf_d_x(4, 4)
    asm.fmsub_d(4, 4, 6, 7)  # 1.0 - (24*k)*inv_lp1
    asm.fmul_d(4, 4, 5)      # * 2.0
    asm.dup_2d_elem0(4, 4)   # v4 = [w, w]

    # cur_ptr = scores + k * 192, lag_ptr = scores, count = n_days - k
    asm.movz(4, 192)
    asm.mul(8, 7, 4)
    asm.add(8, 9, 8)     # x8 = cur_ptr
    asm.mov(3, 9)        # x3 = lag_ptr
    asm.sub(4, 10, 7)    # x4 = n_days - k
    asm.label("_nwh_k_day")
    asm.mov(12, 11)      # meat cursor
    asm.movz(6, 12)
    asm.label("_nwh_k_h")
    asm.ldr_q_post(0, 8, 16)
    asm.ldr_q_post(1, 3, 16)
    asm.fmul_2d(0, 0, 1)
    asm.ldr_q(2, 12, 0)
    asm.fmla_2d(2, 4, 0)
    asm.str_q_post(2, 12, 16)
    asm.subs_imm(6, 6, 1)
    asm.b_cond("ne", "_nwh_k_h")
    asm.subs_imm(4, 4, 1)
    asm.b_cond("ne", "_nwh_k_day")

    asm.add_imm(7, 7, 1)
    asm.cmp(7, 5)
    asm.b_cond("ls", "_nwh_k_loop")

    asm.label("_nwh_done")
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_nw_pooled_subroutine(asm: Arm64Asm) -> None:
    """Compute full all-lag Newey-West Bartlett HAC SE for z_pool[0..N-1].

    Input:  x0 = z_pool, x1 = N, d0 = sxx_pool, x20 = CTX
    Output: d0 = sqrt(max(0.0, meat)) / sxx_pool
    Preserves x19-x28, FP, LR. Clobbers x2-x12, v0-v11.
    """
    asm.label("_nw_pooled")
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 32)
    asm.str_d(0, SP, 0)   # save sxx_pool
    asm.str(0, SP, 8)     # save z_pool
    asm.str(1, SP, 16)    # save N

    # lag 0: dot(z, z, N)
    asm.mov(2, 1)
    asm.mov(1, 0)
    asm.bl("_neon_dot")
    asm.str_d(0, SP, 24)  # meat = dot0

    # max_lag = min(L, N - 1)
    asm.ldr(10, SP, 16)   # N
    asm.sub_imm(11, 10, 1)
    asm.ldr(12, 20, CTX_L)
    asm.cmp(12, 11)
    asm.csel(11, 12, 11, "lo")  # x11 = max_lag
    asm.cbz(11, "_nwp_finish")

    asm.movz(9, 1)  # x9 = lag
    asm.label("_nwp_lag_loop")
    # dot(z + lag, z, N - lag)
    asm.ldr(1, SP, 8)         # z
    asm.add(0, 1, 9, shift_lsl=3)   # z + lag
    asm.ldr(2, SP, 16)        # N
    asm.sub(2, 2, 9)          # N - lag
    asm.bl("_neon_dot")       # d0 = gamma_lag

    # w = 2.0 * (1.0 - lag * inv_lp1)
    asm.ucvtf_d_x(1, 9)
    asm.ldr_d(2, 20, CTX_INV_LP1)
    asm.ldr_d_lit(3, "_c_one")
    asm.fmsub_d(1, 1, 2, 3)   # 1 - lag * inv_lp1
    asm.ldr_d_lit(4, "_c_two")
    asm.fmul_d(1, 1, 4)
    asm.ldr_d(5, SP, 24)      # meat
    asm.fmadd_d(5, 1, 0, 5)
    asm.str_d(5, SP, 24)

    asm.add_imm(9, 9, 1)
    asm.cmp(9, 11)
    asm.b_cond("ls", "_nwp_lag_loop")

    asm.label("_nwp_finish")
    asm.ldr_d(0, SP, 24)
    asm.movi_2d_zero(1)
    asm.fcmp_d(0, 1)
    asm.fcsel_d(0, 0, 1, "gt")
    asm.fsqrt_d(0, 0)
    asm.ldr_d(2, SP, 0)
    asm.fdiv_d(0, 0, 2)
    asm.add_imm(SP, SP, 32)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_region_precompute_subroutine(asm: Arm64Asm) -> None:
    """Precompute region-r FD (dg, xd, xd2, sxx_fd) and Hour x Month FE (xg, sxx_fe).

    Input: x20 = CTX (with CTX_CUR_G set to G + r*T).
    Exits with code 12 on degenerate variance. Preserves x19-x28, FP, LR.
    """
    asm.label("_region_precompute")
    asm.stp_pre(FP, LR, SP, -16)

    # 1. Vectorized dg[i] = g[24 + i] - g[23 + i] for i = 0..T_fd-1 (T_fd is multiple of 24 => even)
    asm.ldr(0, 20, CTX_CUR_G)
    asm.add_imm(1, 0, 192)  # g + 24
    asm.add_imm(2, 0, 184)  # g + 23
    asm.ldr(3, 20, CTX_PTR_DG)
    asm.ldr(4, 20, CTX_T_FD)
    asm.lsr_imm(4, 4, 1)    # T_fd / 2 vectors
    asm.label("_rp_dg_loop")
    asm.ldr_q_post(0, 1, 16)
    asm.ldr_q_post(1, 2, 16)
    asm.fsub_2d(0, 0, 1)
    asm.str_q_post(0, 3, 16)
    asm.subs_imm(4, 4, 1)
    asm.b_cond("ne", "_rp_dg_loop")

    # Zero mean_dg, sxx_fd, scale_fd
    _add_ctx_ptr(asm, 0, CTX_MEAN_DG)
    asm.bl("_zero_24")
    _add_ctx_ptr(asm, 0, CTX_SXX_FD)
    asm.bl("_zero_24")
    _add_ctx_ptr(asm, 0, CTX_SCALE_FD)
    asm.bl("_zero_24")

    # Accumulate mean_dg and scale_fd over D_eff days
    asm.ldr(1, 20, CTX_PTR_DG)
    asm.ldr(2, 20, CTX_D_EFF)
    asm.label("_rp_mdg_day")
    _add_ctx_ptr(asm, 3, CTX_MEAN_DG)
    _add_ctx_ptr(asm, 4, CTX_SCALE_FD)
    asm.movz(5, 12)
    asm.label("_rp_mdg_h")
    asm.ldr_q_post(0, 1, 16)
    asm.ldr_q(1, 3, 0)
    asm.fadd_2d(1, 1, 0)
    asm.str_q_post(1, 3, 16)
    asm.ldr_q(2, 4, 0)
    asm.fmla_2d(2, 0, 0)
    asm.str_q_post(2, 4, 16)
    asm.subs_imm(5, 5, 1)
    asm.b_cond("ne", "_rp_mdg_h")
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_rp_mdg_day")

    # Scale mean_dg by inv_deff
    _add_ctx_ptr(asm, 3, CTX_MEAN_DG)
    asm.ldr_d(7, 20, CTX_INV_DEFF)
    asm.dup_2d_elem0(7, 7)
    asm.movz(5, 12)
    asm.label("_rp_mdg_scale")
    asm.ldr_q(0, 3, 0)
    asm.fmul_2d(0, 0, 7)
    asm.str_q_post(0, 3, 16)
    asm.subs_imm(5, 5, 1)
    asm.b_cond("ne", "_rp_mdg_scale")

    # Compute xd, xd2, sxx_fd
    asm.ldr(1, 20, CTX_PTR_DG)
    asm.ldr(2, 20, CTX_PTR_XD)
    asm.ldr(3, 20, CTX_PTR_XD2)
    asm.ldr(4, 20, CTX_D_EFF)
    asm.label("_rp_xd_day")
    _add_ctx_ptr(asm, 5, CTX_MEAN_DG)
    _add_ctx_ptr(asm, 6, CTX_SXX_FD)
    asm.movz(7, 12)
    asm.label("_rp_xd_h")
    asm.ldr_q_post(0, 1, 16)
    asm.ldr_q_post(1, 5, 16)
    asm.fsub_2d(0, 0, 1)
    asm.fmul_2d(2, 0, 0)
    asm.str_q_post(0, 2, 16)
    asm.str_q_post(2, 3, 16)
    asm.ldr_q(3, 6, 0)
    asm.fadd_2d(3, 3, 2)
    asm.str_q_post(3, 6, 16)
    asm.subs_imm(7, 7, 1)
    asm.b_cond("ne", "_rp_xd_h")
    asm.subs_imm(4, 4, 1)
    asm.b_cond("ne", "_rp_xd_day")

    # Scale-aware denominator check + sxx_fd_pool
    _add_ctx_ptr(asm, 1, CTX_SXX_FD)
    _add_ctx_ptr(asm, 2, CTX_SCALE_FD)
    asm.ldr_d_lit(4, "_c_one")
    asm.ldr_d_lit(5, "_c_tol")
    asm.movi_2d_zero(6)  # sxx_fd_pool
    asm.movz(3, 24)
    asm.label("_rp_fd_chk")
    asm.ldr_d_post(0, 1, 8)
    asm.ldr_d_post(1, 2, 8)
    asm.fcmp_d(1, 4)
    asm.fcsel_d(1, 1, 4, "gt")
    asm.fmul_d(1, 1, 5)
    asm.fcmp_d(0, 1)
    asm.b_cond("le", "_exit_degenerate")
    asm.fadd_d(6, 6, 0)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_rp_fd_chk")
    asm.str_d(6, 20, CTX_SXX_FD_POOL)

    # 2. Hour x Month FE demeaning of G
    _add_ctx_ptr(asm, 0, CTX_MEAN_G_MH)
    asm.bl("_zero_288")
    _add_ctx_ptr(asm, 0, CTX_SXX_FE)
    asm.bl("_zero_24")
    _add_ctx_ptr(asm, 0, CTX_SCALE_FE)
    asm.bl("_zero_24")

    asm.ldr(1, 20, CTX_CUR_G)
    asm.ldr(2, 20, CTX_PTR_MONTH)
    asm.ldr(3, 20, CTX_D)
    _add_ctx_ptr(asm, 8, CTX_MEAN_G_MH)
    asm.movz(9, 192)
    asm.label("_rp_fe_sum_day")
    asm.ldr_post(4, 2, 8)    # m = month_of_day[d]
    asm.madd(4, 4, 9, 8)     # mean_g_mh[m]
    _add_ctx_ptr(asm, 5, CTX_SCALE_FE)
    asm.movz(6, 12)
    asm.label("_rp_fe_sum_h")
    asm.ldr_q_post(0, 1, 16)
    asm.ldr_q(1, 4, 0)
    asm.fadd_2d(1, 1, 0)
    asm.str_q_post(1, 4, 16)
    asm.ldr_q(2, 5, 0)
    asm.fmla_2d(2, 0, 0)
    asm.str_q_post(2, 5, 16)
    asm.subs_imm(6, 6, 1)
    asm.b_cond("ne", "_rp_fe_sum_h")
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_rp_fe_sum_day")

    # Divide mean_g_mh[m] by month_cnt[m] (using precomputed inv_month_cnt[m])
    _add_ctx_ptr(asm, 1, CTX_MEAN_G_MH)
    _add_ctx_ptr(asm, 2, CTX_INV_MONTH_CNT)
    asm.movz(3, 12)
    asm.label("_rp_fe_div_m")
    asm.ldr_d_post(7, 2, 8)
    asm.dup_2d_elem0(7, 7)
    asm.movz(4, 12)
    asm.label("_rp_fe_div_h")
    asm.ldr_q(0, 1, 0)
    asm.fmul_2d(0, 0, 7)
    asm.str_q_post(0, 1, 16)
    asm.subs_imm(4, 4, 1)
    asm.b_cond("ne", "_rp_fe_div_h")
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_rp_fe_div_m")

    # Compute xg and sxx_fe
    asm.ldr(1, 20, CTX_CUR_G)
    asm.ldr(2, 20, CTX_PTR_XG)
    asm.ldr(3, 20, CTX_PTR_MONTH)
    asm.ldr(4, 20, CTX_D)
    _add_ctx_ptr(asm, 8, CTX_MEAN_G_MH)
    asm.movz(9, 192)
    asm.label("_rp_xg_day")
    asm.ldr_post(5, 3, 8)
    asm.madd(5, 5, 9, 8)
    _add_ctx_ptr(asm, 6, CTX_SXX_FE)
    asm.movz(7, 12)
    asm.label("_rp_xg_h")
    asm.ldr_q_post(0, 1, 16)
    asm.ldr_q_post(1, 5, 16)
    asm.fsub_2d(0, 0, 1)
    asm.str_q_post(0, 2, 16)
    asm.ldr_q(2, 6, 0)
    asm.fmla_2d(2, 0, 0)
    asm.str_q_post(2, 6, 16)
    asm.subs_imm(7, 7, 1)
    asm.b_cond("ne", "_rp_xg_h")
    asm.subs_imm(4, 4, 1)
    asm.b_cond("ne", "_rp_xg_day")

    # Scale-aware denominator check + sxx_fe_pool
    _add_ctx_ptr(asm, 1, CTX_SXX_FE)
    _add_ctx_ptr(asm, 2, CTX_SCALE_FE)
    asm.ldr_d_lit(4, "_c_one")
    asm.ldr_d_lit(5, "_c_tol")
    asm.movi_2d_zero(6)
    asm.movz(3, 24)
    asm.label("_rp_fe_chk")
    asm.ldr_d_post(0, 1, 8)
    asm.ldr_d_post(1, 2, 8)
    asm.fcmp_d(1, 4)
    asm.fcsel_d(1, 1, 4, "gt")
    asm.fmul_d(1, 1, 5)
    asm.fcmp_d(0, 1)
    asm.b_cond("le", "_exit_degenerate")
    asm.fadd_d(6, 6, 0)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_rp_fe_chk")
    asm.str_d(6, 20, CTX_SXX_FE_POOL)

    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_pollutant_compute_subroutine(asm: Arm64Asm) -> None:
    """Compute all 4 estimators for current (r, p) pair and write to out_cursor (x22).

    Inputs: x20 = CTX (with CTX_CUR_E set), x22 = out_cursor (updated on return).
    Preserves x19-x21, x23-x28, FP, LR.
    """
    asm.label("_pollutant_compute")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.stp_pre(25, 26, SP, -16)
    asm.stp_pre(27, 28, SP, -16)

    # ------------------------------------------------------------------
    # STAGE 1: First-Differenced Hourly & Pooled MEF + Newey-West HAC
    # ------------------------------------------------------------------
    _add_ctx_ptr(asm, 0, CTX_MEAN_DE)
    asm.bl("_zero_24")
    _add_ctx_ptr(asm, 0, CTX_SXY_FD)
    asm.bl("_zero_24")

    # de -> yd, accumulate mean_de
    asm.ldr(0, 20, CTX_CUR_E)
    asm.add_imm(1, 0, 192)  # e + 24
    asm.add_imm(2, 0, 184)  # e + 23
    asm.ldr(3, 20, CTX_PTR_YD)
    asm.ldr(4, 20, CTX_D_EFF)
    asm.label("_pc_de_day")
    _add_ctx_ptr(asm, 5, CTX_MEAN_DE)
    asm.movz(6, 12)
    asm.label("_pc_de_h")
    asm.ldr_q_post(0, 1, 16)
    asm.ldr_q_post(1, 2, 16)
    asm.fsub_2d(0, 0, 1)
    asm.str_q_post(0, 3, 16)
    asm.ldr_q(2, 5, 0)
    asm.fadd_2d(2, 2, 0)
    asm.str_q_post(2, 5, 16)
    asm.subs_imm(6, 6, 1)
    asm.b_cond("ne", "_pc_de_h")
    asm.subs_imm(4, 4, 1)
    asm.b_cond("ne", "_pc_de_day")

    # Scale mean_de by inv_deff
    _add_ctx_ptr(asm, 5, CTX_MEAN_DE)
    asm.ldr_d(7, 20, CTX_INV_DEFF)
    asm.dup_2d_elem0(7, 7)
    asm.movz(6, 12)
    asm.label("_pc_mde_scale")
    asm.ldr_q(0, 5, 0)
    asm.fmul_2d(0, 0, 7)
    asm.str_q_post(0, 5, 16)
    asm.subs_imm(6, 6, 1)
    asm.b_cond("ne", "_pc_mde_scale")

    # Center yd, compute xdy and sxy_fd
    asm.ldr(1, 20, CTX_PTR_XD)
    asm.ldr(2, 20, CTX_PTR_YD)
    asm.ldr(3, 20, CTX_PTR_XDY)
    asm.ldr(4, 20, CTX_D_EFF)
    asm.label("_pc_yd_day")
    _add_ctx_ptr(asm, 5, CTX_MEAN_DE)
    _add_ctx_ptr(asm, 6, CTX_SXY_FD)
    asm.movz(7, 12)
    asm.label("_pc_yd_h")
    asm.ldr_q(0, 2, 0)
    asm.ldr_q_post(1, 5, 16)
    asm.fsub_2d(0, 0, 1)
    asm.str_q_post(0, 2, 16)
    asm.ldr_q_post(2, 1, 16)
    asm.fmul_2d(3, 2, 0)
    asm.str_q_post(3, 3, 16)
    asm.ldr_q(4, 6, 0)
    asm.fadd_2d(4, 4, 3)
    asm.str_q_post(4, 6, 16)
    asm.subs_imm(7, 7, 1)
    asm.b_cond("ne", "_pc_yd_h")
    asm.subs_imm(4, 4, 1)
    asm.b_cond("ne", "_pc_yd_day")

    # beta_fd[h] = sxy_fd[h] / sxx_fd[h] + sxy_fd_pool
    _add_ctx_ptr(asm, 1, CTX_SXY_FD)
    _add_ctx_ptr(asm, 2, CTX_SXX_FD)
    _add_ctx_ptr(asm, 3, CTX_BETA_FD)
    asm.movi_2d_zero(6)
    asm.movz(4, 12)
    asm.label("_pc_bfd_loop")
    asm.ldr_q_post(0, 1, 16)
    asm.ldr_q_post(1, 2, 16)
    asm.fadd_2d(6, 6, 0)
    asm.fdiv_2d(2, 0, 1)
    asm.str_q_post(2, 3, 16)
    asm.subs_imm(4, 4, 1)
    asm.b_cond("ne", "_pc_bfd_loop")
    asm.faddp_d(6, 6)
    asm.ldr_d(7, 20, CTX_SXX_FD_POOL)
    asm.fdiv_d(6, 6, 7)
    asm.str_d(6, 20, CTX_BETA_FD_POOL)

    # Hourly FD scores -> scores_fd
    asm.ldr(1, 20, CTX_PTR_XD)
    asm.ldr(2, 20, CTX_PTR_YD)
    asm.ldr(3, 20, CTX_PTR_SCORES_FD)
    asm.ldr(4, 20, CTX_D_EFF)
    asm.label("_pc_scfd_day")
    _add_ctx_ptr(asm, 5, CTX_BETA_FD)
    asm.movz(6, 12)
    asm.label("_pc_scfd_h")
    asm.ldr_q_post(0, 1, 16)
    asm.ldr_q_post(1, 2, 16)
    asm.ldr_q_post(2, 5, 16)
    asm.fmls_2d(1, 2, 0)  # yd - beta_fd * xd
    asm.fmul_2d(1, 0, 1)  # xd * u
    asm.str_q_post(1, 3, 16)
    asm.subs_imm(6, 6, 1)
    asm.b_cond("ne", "_pc_scfd_h")
    asm.subs_imm(4, 4, 1)
    asm.b_cond("ne", "_pc_scfd_day")

    # Hourly FD NW HAC meat -> meat_fd_h
    asm.ldr(0, 20, CTX_PTR_SCORES_FD)
    asm.ldr(1, 20, CTX_D_EFF)
    _add_ctx_ptr(asm, 2, CTX_MEAT_FD_H)
    asm.bl("_nw_hourly_24")

    # Pooled FD z_pool[0..T_fd-1] + all-lag NW HAC
    asm.ldr(1, 20, CTX_PTR_XD)
    asm.ldr(2, 20, CTX_PTR_YD)
    asm.ldr(3, 20, CTX_PTR_Z_POOL)
    asm.ldr(4, 20, CTX_T_FD)
    asm.lsr_imm(4, 4, 1)
    asm.ldr_d(7, 20, CTX_BETA_FD_POOL)
    asm.dup_2d_elem0(7, 7)
    asm.label("_pc_zfd_loop")
    asm.ldr_q_post(0, 1, 16)
    asm.ldr_q_post(1, 2, 16)
    asm.fmls_2d(1, 7, 0)
    asm.fmul_2d(1, 0, 1)
    asm.str_q_post(1, 3, 16)
    asm.subs_imm(4, 4, 1)
    asm.b_cond("ne", "_pc_zfd_loop")

    asm.ldr(0, 20, CTX_PTR_Z_POOL)
    asm.ldr(1, 20, CTX_T_FD)
    asm.ldr_d(0, 20, CTX_SXX_FD_POOL)
    asm.bl("_nw_pooled")
    asm.str_d(0, 20, CTX_SE_FD_POOL)

    # ------------------------------------------------------------------
    # STAGE 2: Hour x Month FE Levels MEF + Newey-West HAC
    # ------------------------------------------------------------------
    _add_ctx_ptr(asm, 0, CTX_MEAN_E_MH)
    asm.bl("_zero_288")
    _add_ctx_ptr(asm, 0, CTX_SXY_FE)
    asm.bl("_zero_24")

    asm.ldr(1, 20, CTX_CUR_E)
    asm.ldr(2, 20, CTX_PTR_MONTH)
    asm.ldr(3, 20, CTX_D)
    _add_ctx_ptr(asm, 8, CTX_MEAN_E_MH)
    asm.movz(9, 192)
    asm.label("_pc_me_sum_day")
    asm.ldr_post(4, 2, 8)
    asm.madd(4, 4, 9, 8)
    asm.movz(5, 12)
    asm.label("_pc_me_sum_h")
    asm.ldr_q_post(0, 1, 16)
    asm.ldr_q(1, 4, 0)
    asm.fadd_2d(1, 1, 0)
    asm.str_q_post(1, 4, 16)
    asm.subs_imm(5, 5, 1)
    asm.b_cond("ne", "_pc_me_sum_h")
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_pc_me_sum_day")

    # Divide mean_e_mh by month_cnt
    _add_ctx_ptr(asm, 1, CTX_MEAN_E_MH)
    _add_ctx_ptr(asm, 2, CTX_INV_MONTH_CNT)
    asm.movz(3, 12)
    asm.label("_pc_me_div_m")
    asm.ldr_d_post(7, 2, 8)
    asm.dup_2d_elem0(7, 7)
    asm.movz(4, 12)
    asm.label("_pc_me_div_h")
    asm.ldr_q(0, 1, 0)
    asm.fmul_2d(0, 0, 7)
    asm.str_q_post(0, 1, 16)
    asm.subs_imm(4, 4, 1)
    asm.b_cond("ne", "_pc_me_div_h")
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_pc_me_div_m")

    # Demean E -> ye, accumulate sxy_fe
    asm.ldr(1, 20, CTX_CUR_E)
    asm.ldr(2, 20, CTX_PTR_XG)
    asm.ldr(3, 20, CTX_PTR_YE)
    asm.ldr(4, 20, CTX_PTR_MONTH)
    asm.ldr(5, 20, CTX_D)
    _add_ctx_ptr(asm, 8, CTX_MEAN_E_MH)
    asm.movz(9, 192)
    asm.label("_pc_ye_day")
    asm.ldr_post(6, 4, 8)
    asm.madd(6, 6, 9, 8)
    _add_ctx_ptr(asm, 7, CTX_SXY_FE)
    asm.movz(10, 12)
    asm.label("_pc_ye_h")
    asm.ldr_q_post(0, 1, 16)
    asm.ldr_q_post(1, 6, 16)
    asm.fsub_2d(0, 0, 1)
    asm.str_q_post(0, 3, 16)
    asm.ldr_q_post(2, 2, 16)
    asm.ldr_q(3, 7, 0)
    asm.fmla_2d(3, 2, 0)
    asm.str_q_post(3, 7, 16)
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", "_pc_ye_h")
    asm.subs_imm(5, 5, 1)
    asm.b_cond("ne", "_pc_ye_day")

    # beta_fe[h] = sxy_fe[h] / sxx_fe[h] + beta_fe_pool
    _add_ctx_ptr(asm, 1, CTX_SXY_FE)
    _add_ctx_ptr(asm, 2, CTX_SXX_FE)
    _add_ctx_ptr(asm, 3, CTX_BETA_FE)
    asm.movi_2d_zero(6)
    asm.movz(4, 12)
    asm.label("_pc_bfe_loop")
    asm.ldr_q_post(0, 1, 16)
    asm.ldr_q_post(1, 2, 16)
    asm.fadd_2d(6, 6, 0)
    asm.fdiv_2d(2, 0, 1)
    asm.str_q_post(2, 3, 16)
    asm.subs_imm(4, 4, 1)
    asm.b_cond("ne", "_pc_bfe_loop")
    asm.faddp_d(6, 6)
    asm.ldr_d(7, 20, CTX_SXX_FE_POOL)
    asm.fdiv_d(6, 6, 7)
    asm.str_d(6, 20, CTX_BETA_FE_POOL)

    # Hourly FE scores -> scores_fe
    asm.ldr(1, 20, CTX_PTR_XG)
    asm.ldr(2, 20, CTX_PTR_YE)
    asm.ldr(3, 20, CTX_PTR_SCORES_FE)
    asm.ldr(4, 20, CTX_D)
    asm.label("_pc_scfe_day")
    _add_ctx_ptr(asm, 5, CTX_BETA_FE)
    asm.movz(6, 12)
    asm.label("_pc_scfe_h")
    asm.ldr_q_post(0, 1, 16)
    asm.ldr_q_post(1, 2, 16)
    asm.ldr_q_post(2, 5, 16)
    asm.fmls_2d(1, 2, 0)
    asm.fmul_2d(1, 0, 1)
    asm.str_q_post(1, 3, 16)
    asm.subs_imm(6, 6, 1)
    asm.b_cond("ne", "_pc_scfe_h")
    asm.subs_imm(4, 4, 1)
    asm.b_cond("ne", "_pc_scfe_day")

    # Hourly FE NW HAC meat -> meat_fe_h
    asm.ldr(0, 20, CTX_PTR_SCORES_FE)
    asm.ldr(1, 20, CTX_D)
    _add_ctx_ptr(asm, 2, CTX_MEAT_FE_H)
    asm.bl("_nw_hourly_24")

    # Pooled FE z_pool[0..T-1] + all-lag NW HAC
    asm.ldr(1, 20, CTX_PTR_XG)
    asm.ldr(2, 20, CTX_PTR_YE)
    asm.ldr(3, 20, CTX_PTR_Z_POOL)
    asm.ldr(4, 20, CTX_T)
    asm.lsr_imm(4, 4, 1)
    asm.ldr_d(7, 20, CTX_BETA_FE_POOL)
    asm.dup_2d_elem0(7, 7)
    asm.label("_pc_zfe_loop")
    asm.ldr_q_post(0, 1, 16)
    asm.ldr_q_post(1, 2, 16)
    asm.fmls_2d(1, 7, 0)
    asm.fmul_2d(1, 0, 1)
    asm.str_q_post(1, 3, 16)
    asm.subs_imm(4, 4, 1)
    asm.b_cond("ne", "_pc_zfe_loop")

    asm.ldr(0, 20, CTX_PTR_Z_POOL)
    asm.ldr(1, 20, CTX_T)
    asm.ldr_d(0, 20, CTX_SXX_FE_POOL)
    asm.bl("_nw_pooled")
    asm.str_d(0, 20, CTX_SE_FE_POOL)

    # ------------------------------------------------------------------
    # Write out_beta_fd, out_se_fd, out_beta_fe, out_se_fe; reserve boot + scalars + roll
    # Keep section pointers in x23..x27:
    #   x23 = out_boot_se, x24 = out_boot_lo, x25 = out_boot_hi,
    #   x26 = out_scalars, x27 = out_roll
    # ------------------------------------------------------------------
    asm.mov(0, 22)
    _add_ctx_ptr(asm, 1, CTX_BETA_FD)
    asm.bl("_copy_24")
    asm.add_imm(22, 22, 192)

    # out_se_fd[h] = sqrt(max(0, meat_fd_h[h])) / sxx_fd[h]
    _add_ctx_ptr(asm, 1, CTX_MEAT_FD_H)
    _add_ctx_ptr(asm, 2, CTX_SXX_FD)
    asm.movi_2d_zero(3)
    asm.movz(3, 24)
    asm.label("_pc_sefd_out")
    asm.ldr_d_post(0, 1, 8)
    asm.ldr_d_post(1, 2, 8)
    asm.fcmp_d(0, 3)
    asm.fcsel_d(0, 0, 3, "gt")
    asm.fsqrt_d(0, 0)
    asm.fdiv_d(0, 0, 1)
    asm.str_d_post(0, 22, 8)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_pc_sefd_out")

    asm.mov(0, 22)
    _add_ctx_ptr(asm, 1, CTX_BETA_FE)
    asm.bl("_copy_24")
    asm.add_imm(22, 22, 192)

    # out_se_fe[h] = sqrt(max(0, meat_fe_h[h])) / sxx_fe[h]
    _add_ctx_ptr(asm, 1, CTX_MEAT_FE_H)
    _add_ctx_ptr(asm, 2, CTX_SXX_FE)
    asm.movi_2d_zero(3)
    asm.movz(3, 24)
    asm.label("_pc_sefe_out")
    asm.ldr_d_post(0, 1, 8)
    asm.ldr_d_post(1, 2, 8)
    asm.fcmp_d(0, 3)
    asm.fcsel_d(0, 0, 3, "gt")
    asm.fsqrt_d(0, 0)
    asm.fdiv_d(0, 0, 1)
    asm.str_d_post(0, 22, 8)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_pc_sefe_out")

    asm.mov(23, 22)
    asm.add_imm(24, 23, 192)
    asm.add_imm(25, 24, 192)
    asm.add_imm(26, 25, 192)
    asm.add_imm(27, 26, 80)  # 10 scalars * 8 = 80 B

    # Advance x22 past out_roll: x22 = x27 + N_win * 192
    asm.ldr(0, 20, CTX_N_WIN)
    asm.movz(1, 192)
    asm.madd(22, 0, 1, 27)

    # ------------------------------------------------------------------
    # STAGE 3: Rolling-Window Hourly MEF via O(1) NEON .2d Prefix Sums
    # ------------------------------------------------------------------
    asm.ldr(0, 20, CTX_N_WIN)
    asm.cbz(0, "_pc_skip_roll")

    # Zero row 0 of px, py, pxx, pxy
    asm.ldr(0, 20, CTX_PTR_PX)
    asm.bl("_zero_24")
    asm.ldr(0, 20, CTX_PTR_PY)
    asm.bl("_zero_24")
    asm.ldr(0, 20, CTX_PTR_PXX)
    asm.bl("_zero_24")
    asm.ldr(0, 20, CTX_PTR_PXY)
    asm.bl("_zero_24")

    # Build prefix sums across D_eff days
    asm.ldr(1, 20, CTX_PTR_XD)
    asm.ldr(2, 20, CTX_PTR_YD)
    asm.ldr(3, 20, CTX_PTR_XD2)
    asm.ldr(4, 20, CTX_PTR_XDY)
    asm.ldr(5, 20, CTX_PTR_PX)
    asm.ldr(6, 20, CTX_PTR_PY)
    asm.ldr(7, 20, CTX_PTR_PXX)
    asm.ldr(8, 20, CTX_PTR_PXY)
    asm.ldr(9, 20, CTX_D_EFF)
    asm.label("_pc_pfx_day")
    asm.movz(10, 12)
    asm.label("_pc_pfx_h")
    asm.ldr_q_post(0, 1, 16)
    asm.ldr_q(4, 5, 0)
    asm.fadd_2d(4, 4, 0)
    asm.str_q(4, 5, 192)
    asm.add_imm(5, 5, 16)

    asm.ldr_q_post(1, 2, 16)
    asm.ldr_q(5, 6, 0)
    asm.fadd_2d(5, 5, 1)
    asm.str_q(5, 6, 192)
    asm.add_imm(6, 6, 16)

    asm.ldr_q_post(2, 3, 16)
    asm.ldr_q(6, 7, 0)
    asm.fadd_2d(6, 6, 2)
    asm.str_q(6, 7, 192)
    asm.add_imm(7, 7, 16)

    asm.ldr_q_post(3, 4, 16)
    asm.ldr_q(7, 8, 0)
    asm.fadd_2d(7, 7, 3)
    asm.str_q(7, 8, 192)
    asm.add_imm(8, 8, 16)

    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", "_pc_pfx_h")
    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", "_pc_pfx_day")

    # Evaluate all N_win rolling windows in O(1) per (w, h) using NEON .2d
    asm.ldr(11, 20, CTX_W_DAYS)
    asm.movz(12, 192)
    asm.mul(11, 11, 12)  # byte stride = W_days * 192

    asm.ldr(1, 20, CTX_PTR_PX)
    asm.add(2, 1, 11)   # px_hi
    asm.ldr(3, 20, CTX_PTR_PY)
    asm.add(4, 3, 11)   # py_hi
    asm.ldr(5, 20, CTX_PTR_PXX)
    asm.add(6, 5, 11)   # pxx_hi
    asm.ldr(7, 20, CTX_PTR_PXY)
    asm.add(8, 7, 11)   # pxy_hi
    asm.mov(9, 27)      # out_roll cursor
    asm.ldr(10, 20, CTX_N_WIN)
    asm.ldr_d(12, 20, CTX_INV_W)
    asm.dup_2d_elem0(12, 12)
    asm.ldr_d_lit(13, "_c_one")
    asm.ldr_d_lit(14, "_c_tol")

    asm.label("_pc_roll_w")
    asm.movz(12, 12)  # 12 pairs = 24 hours
    asm.label("_pc_roll_h")
    asm.ldr_q_post(0, 2, 16)
    asm.ldr_q_post(1, 1, 16)
    asm.fsub_2d(0, 0, 1)  # sx

    asm.ldr_q_post(2, 4, 16)
    asm.ldr_q_post(3, 3, 16)
    asm.fsub_2d(2, 2, 3)  # sy

    asm.ldr_q_post(4, 6, 16)
    asm.ldr_q_post(5, 5, 16)
    asm.fsub_2d(4, 4, 5)  # rxx

    asm.ldr_q_post(6, 8, 16)
    asm.ldr_q_post(7, 7, 16)
    asm.fsub_2d(6, 6, 7)  # rxy

    asm.fmul_2d(8, 0, 0)     # sx*sx
    asm.fmul_2d(9, 0, 2)     # sx*sy
    asm.fmov_d(10, 4)        # save rxx lane 0
    asm.umov_x_d1(13, 4)     # save rxx lane 1 bits
    asm.fmov_d_x(11, 13)     # d11 = rxx lane 1
    asm.fmls_2d(4, 8, 12)    # den = rxx - (sx*sx)*inv_w
    asm.fmls_2d(6, 9, 12)    # num = rxy - (sx*sy)*inv_w

    # Degeneracy check on both lanes of den
    asm.fcmp_d(10, 13)
    asm.fcsel_d(10, 10, 13, "gt")
    asm.fmul_d(10, 10, 14)
    asm.fcmp_d(4, 10)
    asm.b_cond("le", "_exit_degenerate")

    asm.umov_x_d1(13, 4)
    asm.fmov_d_x(15, 13)
    asm.fcmp_d(11, 13)
    asm.fcsel_d(11, 11, 13, "gt")
    asm.fmul_d(11, 11, 14)
    asm.fcmp_d(15, 11)
    asm.b_cond("le", "_exit_degenerate")

    asm.fdiv_2d(6, 6, 4)
    asm.str_q_post(6, 9, 16)
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", "_pc_roll_h")
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", "_pc_roll_w")

    asm.label("_pc_skip_roll")

    # ------------------------------------------------------------------
    # STAGE 4: Peak vs Off-Peak Point Estimate & Day-Block Bootstrap (B reps)
    # ------------------------------------------------------------------
    _add_ctx_ptr(asm, 1, CTX_BETA_FD)
    # Peak = mean(beta_fd[16..20])
    asm.ldr_d(0, 1, 16 * 8)
    for h in range(17, 21):
        asm.ldr_d(1, 1, h * 8)
        asm.fadd_d(0, 0, 1)
    asm.ldr_d_lit(2, "_c_fifth")
    asm.fmul_d(0, 0, 2)
    asm.str_d(0, 20, CTX_PEAK_MEAN)

    # OffPeak = mean(beta_fd[0..5])
    asm.ldr_d(3, 1, 0)
    for h in range(1, 6):
        asm.ldr_d(1, 1, h * 8)
        asm.fadd_d(3, 3, 1)
    asm.ldr_d_lit(2, "_c_sixth")
    asm.fmul_d(3, 3, 2)
    asm.str_d(3, 20, CTX_OFFPEAK_MEAN)
    asm.fsub_d(0, 0, 3)
    asm.str_d(0, 20, CTX_PEAK_DIFF)

    # Default zero boot outputs
    asm.movi_2d_zero(0)
    asm.str_d(0, 20, CTX_DIFF_SE)
    asm.str_d(0, 20, CTX_DIFF_LO)
    asm.str_d(0, 20, CTX_DIFF_HI)
    asm.mov(0, 23)
    asm.bl("_zero_24")
    asm.mov(0, 24)
    asm.bl("_zero_24")
    asm.mov(0, 25)
    asm.bl("_zero_24")

    asm.ldr(0, 20, CTX_B)
    asm.cbz(0, "_pc_write_scalars")

    # Pack (xd, yd, xd2, xdy) into 6 L1-resident 128B-per-day 4-hour slices:
    # boot_pack[slice][d] holds 4 doubles xd, 4 yd, 4 xd2, 4 xdy (128 B/day = 45.5 KiB/slice for D_eff=364)
    asm.ldr(1, 20, CTX_PTR_BOOT_PACK)
    asm.ldr(2, 20, CTX_D_EFF)
    asm.movz(3, 0)  # slice = 0..5 (byte offset in row = slice * 32)
    asm.label("_pc_pack_blk")
    asm.lsl_imm(4, 3, 5)  # x4 = slice * 32
    asm.ldr(5, 20, CTX_PTR_XD)
    asm.add(5, 5, 4)
    asm.ldr(6, 20, CTX_PTR_YD)
    asm.add(6, 6, 4)
    asm.ldr(7, 20, CTX_PTR_XD2)
    asm.add(7, 7, 4)
    asm.ldr(8, 20, CTX_PTR_XDY)
    asm.add(8, 8, 4)
    asm.mov(9, 2)  # day counter
    asm.label("_pc_pack_day")
    asm.ldp_q(0, 1, 5, 0)
    asm.ldp_q(2, 3, 6, 0)
    asm.ldp_q(4, 5, 7, 0)
    asm.ldp_q(6, 7, 8, 0)
    asm.stp_q_post(0, 1, 1, 32)
    asm.stp_q_post(2, 3, 1, 32)
    asm.stp_q_post(4, 5, 1, 32)
    asm.stp_q_post(6, 7, 1, 32)
    asm.add_imm(5, 5, 192)
    asm.add_imm(6, 6, 192)
    asm.add_imm(7, 7, 192)
    asm.add_imm(8, 8, 192)
    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", "_pc_pack_day")
    asm.add_imm(3, 3, 1)
    asm.cmp_imm(3, 6)
    asm.b_cond("lo", "_pc_pack_blk")

    # Precompute exact Barrett reciprocal M = floor((2^64 - 1) / D_eff) in x17
    asm.movn(17, 0)
    asm.ldr(1, 20, CTX_D_EFF)
    asm.udiv(17, 17, 1)  # x17 = M

    # 3-rep batched bootstrap loop (x28 = b_base = 0, 3, 6, ...; x27 = SplitMix64 state)
    # Reuse day_w / nz_day / nz_w as the 3 contiguous f64 weight vectors w0, w1, w2!
    asm.ldr(27, 20, CTX_SEED)
    asm.movz(28, 0)
    asm.label("_pc_boot_batch")

    # Determine batch_cnt = min(3, B - b_base) -> save on stack [SP - 16]
    asm.ldr(11, 20, CTX_B)
    asm.sub(11, 11, 28)
    asm.movz(12, 3)
    asm.cmp(11, 12)
    asm.csel(11, 11, 12, "lo")  # x11 = batch_cnt in {1, 2, 3}
    asm.sub_imm(SP, SP, 16)
    asm.str(11, SP, 0)          # [SP+0] = batch_cnt

    # Draw SplitMix64 day weights into w0 (CTX_PTR_DAY_W), w1 (CTX_PTR_NZ_DAY), w2 (CTX_PTR_NZ_W)
    # and convert uint64 counts -> FP64 in-place via 8-wide NEON ucvtf.2d (unused slots stay 0.0).
    # Hoist SplitMix64 constants in x3..x5 once per batch (preserved across zeroing & ucvtf loops).
    asm.mov_imm64(3, 0x9E3779B97F4A7C15)
    asm.mov_imm64(4, 0xBF58476D1CE4E5B9)
    asm.mov_imm64(5, 0x94D049BB133111EB)
    for slot_idx, w_ptr_off in enumerate((CTX_PTR_DAY_W, CTX_PTR_NZ_DAY, CTX_PTR_NZ_W)):
        # Zero slot buffer (64-byte chunks covering ceil(D_eff / 8) * 8 elements)
        asm.ldr(0, 20, w_ptr_off)
        asm.ldr(1, 20, CTX_D_EFF)
        asm.add_imm(1, 1, 7)
        asm.lsr_imm(1, 1, 3)
        asm.movi_2d_zero(0)
        z_lbl = f"_pc_bz_{slot_idx}"
        asm.label(z_lbl)
        asm.stp_q(0, 0, 0, 0)
        asm.stp_q(0, 0, 0, 32)
        asm.add_imm(0, 0, 64)
        asm.subs_imm(1, 1, 1)
        asm.b_cond("ne", z_lbl)

        skip_lbl = f"_pc_bskip_{slot_idx}"
        if slot_idx > 0:
            asm.ldr(11, SP, 0)
            asm.cmp_imm(11, slot_idx)
            asm.b_cond("ls", skip_lbl)

        # Draw D_eff indices via fused-shift Barrett SplitMix64 (0 udiv!), rejecting single-day draws
        asm.movz(13, 0)  # retry counter
        retry_lbl = f"_pc_bretry_{slot_idx}"
        ok_draw_lbl = f"_pc_bdraw_ok_{slot_idx}"
        asm.label(retry_lbl)
        asm.ldr(0, 20, w_ptr_off)
        asm.ldr(1, 20, CTX_D_EFF)
        asm.mov(2, 1)
        draw_lbl = f"_pc_bdraw_{slot_idx}"
        asm.label(draw_lbl)
        asm.add(27, 27, 3)
        asm.eor_reg_lsr(6, 27, 27, 30)
        asm.mul(6, 6, 4)
        asm.eor_reg_lsr(6, 6, 6, 27)
        asm.mul(6, 6, 5)
        asm.eor_reg_lsr(6, 6, 6, 31)
        asm.umulh(7, 6, 17)
        asm.msub(8, 7, 1, 6)
        asm.subs(10, 8, 1)
        asm.csel(8, 10, 8, "hs")
        asm.ldr_reg_lsl3(9, 0, 8)
        asm.add_imm(9, 9, 1)
        asm.str_reg_lsl3(9, 0, 8)
        asm.subs_imm(2, 2, 1)
        asm.b_cond("ne", draw_lbl)

        # Single-day check: iff all D_eff draws hit the same day x8, then w_ptr[x8] (x9) == D_eff (x1)
        asm.cmp(9, 1)
        asm.b_cond("ne", ok_draw_lbl)
        asm.movz(9, 0)
        asm.str_reg_lsl3(9, 0, 8)  # clear only the single nonzero entry
        asm.ldr(10, 20, CTX_BOOT_RESAMPLED)
        asm.add_imm(10, 10, 1)
        asm.str(10, 20, CTX_BOOT_RESAMPLED)
        asm.add_imm(13, 13, 1)
        asm.cmp_imm(13, MAX_BOOT_RETRIES)
        asm.b_cond("hs", "_exit_degenerate")
        asm.b(retry_lbl)

        asm.label(ok_draw_lbl)
        # Vectorized 8-wide in-place uint64 -> FP64 conversion via NEON ucvtf.2d (zero GP->FP crossing)
        asm.ldr(0, 20, w_ptr_off)
        asm.ldr(1, 20, CTX_D_EFF)
        asm.add_imm(1, 1, 7)
        asm.lsr_imm(1, 1, 3)
        cvt_lbl = f"_pc_bcvt_{slot_idx}"
        asm.label(cvt_lbl)
        asm.ldp_q(0, 1, 0, 0)
        asm.ldp_q(2, 3, 0, 32)
        asm.ucvtf_2d(0, 0)
        asm.ucvtf_2d(1, 1)
        asm.ucvtf_2d(2, 2)
        asm.ucvtf_2d(3, 3)
        asm.stp_q(0, 1, 0, 0)
        asm.stp_q(2, 3, 0, 32)
        asm.add_imm(0, 0, 64)
        asm.subs_imm(1, 1, 1)
        asm.b_cond("ne", cvt_lbl)
        asm.label(skip_lbl)

    # ------------------------------------------------------------------
    # 3-Rep x 4-Hour GEMM-Style L1-Resident NEON .2d Microkernel (2x Day-Unrolled)!
    # 6 slices x 4 hours = 24 hours; each slice is 45.5 KiB (100% L1-resident!).
    #   v0..v7   = rep 0 (sG[2], sE[2], sGG[2], sGE[2])
    #   v8..v15  = rep 1
    #   v16..v23 = rep 2
    #   v24..v26 = paired day weights [w(d), w(d+1)] via indexed-lane fmla.2d Vd, Vn, Vm.D[0/1]
    #   v27..v30 = software-pipelined slice data vectors (xd, yd, xd2, xdy)
    # ------------------------------------------------------------------
    asm.sub_imm(SP, SP, 48)  # [SP+0..23]=pk[0..2], [SP+24..47]=op[0..2]
    asm.movi_2d_zero(0)
    asm.stp_q(0, 0, SP, 0)
    asm.str_q(0, SP, 32)

    asm.ldr(6, 20, CTX_PTR_BOOT_PACK)  # slice base ptr
    asm.movz(12, 0)                    # slice = 0..5

    asm.label("_pc_mk_slice")
    for vr in range(24):
        asm.movi_2d_zero(vr)

    asm.ldr(1, 20, CTX_PTR_DAY_W)   # w0
    asm.ldr(2, 20, CTX_PTR_NZ_DAY)  # w1
    asm.ldr(3, 20, CTX_PTR_NZ_W)    # w2
    asm.ldr(4, 20, CTX_D_EFF)       # day count
    asm.lsr_imm(5, 4, 1)            # D_eff // 2 pairs
    asm.cbz(5, "_pc_mk_day_tail")

    asm.label("_pc_mk_day2")
    asm.ldr_q_post(24, 1, 16)
    asm.ldr_q_post(25, 2, 16)
    asm.ldr_q_post(26, 3, 16)

    # Day d (lane 0): xd[0..3], yd[0..3], xd2[0..3], xdy[0..3] with pipelined ldp_q
    asm.ldp_q(27, 28, 6, 0)
    asm.ldp_q(29, 30, 6, 32)
    asm.fmla_2d_elem(0, 27, 24, 0)
    asm.fmla_2d_elem(1, 28, 24, 0)
    asm.fmla_2d_elem(8, 27, 25, 0)
    asm.fmla_2d_elem(9, 28, 25, 0)
    asm.fmla_2d_elem(16, 27, 26, 0)
    asm.fmla_2d_elem(17, 28, 26, 0)
    asm.ldp_q(27, 28, 6, 64)

    asm.fmla_2d_elem(2, 29, 24, 0)
    asm.fmla_2d_elem(3, 30, 24, 0)
    asm.fmla_2d_elem(10, 29, 25, 0)
    asm.fmla_2d_elem(11, 30, 25, 0)
    asm.fmla_2d_elem(18, 29, 26, 0)
    asm.fmla_2d_elem(19, 30, 26, 0)
    asm.ldp_q(29, 30, 6, 96)

    asm.fmla_2d_elem(4, 27, 24, 0)
    asm.fmla_2d_elem(5, 28, 24, 0)
    asm.fmla_2d_elem(12, 27, 25, 0)
    asm.fmla_2d_elem(13, 28, 25, 0)
    asm.fmla_2d_elem(20, 27, 26, 0)
    asm.fmla_2d_elem(21, 28, 26, 0)
    asm.ldp_q(27, 28, 6, 128)

    asm.fmla_2d_elem(6, 29, 24, 0)
    asm.fmla_2d_elem(7, 30, 24, 0)
    asm.fmla_2d_elem(14, 29, 25, 0)
    asm.fmla_2d_elem(15, 30, 25, 0)
    asm.fmla_2d_elem(22, 29, 26, 0)
    asm.fmla_2d_elem(23, 30, 26, 0)

    # Day d+1 (lane 1): [x6 + 128..255]
    asm.ldp_q(29, 30, 6, 160)
    asm.fmla_2d_elem(0, 27, 24, 1)
    asm.fmla_2d_elem(1, 28, 24, 1)
    asm.fmla_2d_elem(8, 27, 25, 1)
    asm.fmla_2d_elem(9, 28, 25, 1)
    asm.fmla_2d_elem(16, 27, 26, 1)
    asm.fmla_2d_elem(17, 28, 26, 1)
    asm.ldp_q(27, 28, 6, 192)

    asm.fmla_2d_elem(2, 29, 24, 1)
    asm.fmla_2d_elem(3, 30, 24, 1)
    asm.fmla_2d_elem(10, 29, 25, 1)
    asm.fmla_2d_elem(11, 30, 25, 1)
    asm.fmla_2d_elem(18, 29, 26, 1)
    asm.fmla_2d_elem(19, 30, 26, 1)
    asm.ldp_q(29, 30, 6, 224)
    asm.add_imm(6, 6, 256)

    asm.fmla_2d_elem(4, 27, 24, 1)
    asm.fmla_2d_elem(5, 28, 24, 1)
    asm.fmla_2d_elem(12, 27, 25, 1)
    asm.fmla_2d_elem(13, 28, 25, 1)
    asm.fmla_2d_elem(20, 27, 26, 1)
    asm.fmla_2d_elem(21, 28, 26, 1)

    asm.fmla_2d_elem(6, 29, 24, 1)
    asm.fmla_2d_elem(7, 30, 24, 1)
    asm.fmla_2d_elem(14, 29, 25, 1)
    asm.fmla_2d_elem(15, 30, 25, 1)
    asm.fmla_2d_elem(22, 29, 26, 1)
    asm.fmla_2d_elem(23, 30, 26, 1)

    asm.subs_imm(5, 5, 1)
    asm.b_cond("ne", "_pc_mk_day2")

    # Odd-day tail when D_eff is odd (e.g., D=4 => D_eff=3)
    asm.label("_pc_mk_day_tail")
    asm.tbz(4, 0, "_pc_mk_day_done")
    asm.ldr_d(24, 1, 0)
    asm.ldr_d(25, 2, 0)
    asm.ldr_d(26, 3, 0)
    asm.ldp_q(27, 28, 6, 0)
    asm.ldp_q(29, 30, 6, 32)
    asm.fmla_2d_elem(0, 27, 24, 0)
    asm.fmla_2d_elem(1, 28, 24, 0)
    asm.fmla_2d_elem(8, 27, 25, 0)
    asm.fmla_2d_elem(9, 28, 25, 0)
    asm.fmla_2d_elem(16, 27, 26, 0)
    asm.fmla_2d_elem(17, 28, 26, 0)
    asm.fmla_2d_elem(2, 29, 24, 0)
    asm.fmla_2d_elem(3, 30, 24, 0)
    asm.fmla_2d_elem(10, 29, 25, 0)
    asm.fmla_2d_elem(11, 30, 25, 0)
    asm.fmla_2d_elem(18, 29, 26, 0)
    asm.fmla_2d_elem(19, 30, 26, 0)
    asm.ldp_q(27, 28, 6, 64)
    asm.ldp_q(29, 30, 6, 96)
    asm.add_imm(6, 6, 128)
    asm.fmla_2d_elem(4, 27, 24, 0)
    asm.fmla_2d_elem(5, 28, 24, 0)
    asm.fmla_2d_elem(12, 27, 25, 0)
    asm.fmla_2d_elem(13, 28, 25, 0)
    asm.fmla_2d_elem(20, 27, 26, 0)
    asm.fmla_2d_elem(21, 28, 26, 0)
    asm.fmla_2d_elem(6, 29, 24, 0)
    asm.fmla_2d_elem(7, 30, 24, 0)
    asm.fmla_2d_elem(14, 29, 25, 0)
    asm.fmla_2d_elem(15, 30, 25, 0)
    asm.fmla_2d_elem(22, 29, 26, 0)
    asm.fmla_2d_elem(23, 30, 26, 0)
    asm.label("_pc_mk_day_done")

    # Spill the 3 reps' 4-hour accumulators to CTX_SG/SE/SGG/SGE scratch (4*3*32=384B fits easily!)
    # Layout in CTX_SG (0xC00..0xE7F): rep r in {0,1,2} at offset r*128: [sG(32), sE(32), sGG(32), sGE(32)]
    _add_ctx_ptr(asm, 7, CTX_SG)
    for rep_i, base_v in ((0, 0), (1, 8), (2, 16)):
        for k in range(0, 8, 2):
            asm.stp_q(base_v + k, base_v + k + 1, 7, rep_i * 128 + k * 16)

    # Compute bstar for the 4 hours of this slice across active reps r_i = 0..batch_cnt-1
    asm.ldr(11, SP, 48)  # batch_cnt
    asm.movz(13, 0)      # r_i = 0
    asm.label("_pc_slice_rep")
    asm.lsl_imm(14, 13, 7)  # r_i * 128
    _add_ctx_ptr(asm, 15, CTX_SG)
    asm.add(15, 15, 14)     # &acc[r_i]

    # h0 = slice * 4
    asm.lsl_imm(8, 12, 2)
    _add_ctx_ptr(asm, 5, CTX_BETA_FD)
    asm.add(5, 5, 8, shift_lsl=3)  # &beta_fd[h0]

    # &boot_beta[h0 * B + (b_base + r_i)]
    asm.ldr(9, 20, CTX_B)
    asm.mul(10, 8, 9)
    asm.add(10, 10, 28)
    asm.add(10, 10, 13)
    asm.ldr(4, 20, CTX_PTR_BOOT_BETA)
    asm.add(4, 4, 10, shift_lsl=3)
    asm.lsl_imm(9, 9, 3)  # stride = B * 8

    asm.ldr_d(8, 20, CTX_INV_DEFF)
    asm.ldr_d_lit(9, "_c_one")
    asm.ldr_d_lit(10, "_c_tol")
    asm.ldr_d_reg_lsl3(11, SP, 13)  # pk[r_i]
    asm.add_imm(1, SP, 24)
    asm.ldr_d_reg_lsl3(12, 1, 13)   # op[r_i]

    asm.movz(2, 0)  # j = 0..3
    asm.label("_pc_slice_h")
    asm.ldr_d(0, 15, 0)    # sG
    asm.ldr_d(1, 15, 32)   # sE
    asm.ldr_d(2, 15, 64)   # sGG
    asm.ldr_d(3, 15, 96)   # sGE
    asm.add_imm(15, 15, 8)
    asm.ldr_d_post(4, 5, 8)  # beta_fd fallback
    asm.fmul_d(5, 0, 0)
    asm.fmsub_d(5, 5, 8, 2)
    asm.fcmp_d(2, 9)
    asm.fcsel_d(6, 2, 9, "gt")
    asm.fmul_d(6, 6, 10)
    asm.fcmp_d(5, 6)
    asm.b_cond("gt", "_pc_sl_ok")
    asm.ldr(3, 20, CTX_BOOT_DEGEN_H)
    asm.add_imm(3, 3, 1)
    asm.str(3, 20, CTX_BOOT_DEGEN_H)
    asm.b("_pc_sl_fb")
    asm.label("_pc_sl_ok")
    asm.fmul_d(7, 0, 1)
    asm.fmsub_d(7, 7, 8, 3)
    asm.fdiv_d(4, 7, 5)
    asm.label("_pc_sl_fb")
    asm.str_d(4, 4, 0)
    asm.add(4, 4, 9)

    # h = h0 + j
    asm.add(3, 8, 2)
    asm.cmp_imm(3, 5)
    asm.b_cond("hi", "_pc_sl_chk_pk")
    asm.fadd_d(12, 12, 4)
    asm.b("_pc_sl_hnext")
    asm.label("_pc_sl_chk_pk")
    asm.cmp_imm(3, 16)
    asm.b_cond("lo", "_pc_sl_hnext")
    asm.cmp_imm(3, 20)
    asm.b_cond("hi", "_pc_sl_hnext")
    asm.fadd_d(11, 11, 4)
    asm.label("_pc_sl_hnext")
    asm.add_imm(2, 2, 1)
    asm.cmp_imm(2, 4)
    asm.b_cond("lo", "_pc_slice_h")

    # Save updated pk[r_i] and op[r_i]
    asm.str_d_reg_lsl3(11, SP, 13)
    asm.add_imm(1, SP, 24)
    asm.str_d_reg_lsl3(12, 1, 13)

    asm.add_imm(13, 13, 1)
    asm.cmp(13, 11)
    asm.b_cond("lo", "_pc_slice_rep")

    asm.add_imm(12, 12, 1)
    asm.cmp_imm(12, 6)
    asm.b_cond("lo", "_pc_mk_slice")

    # Store boot_diff[b_base + r_i] = pk[r_i]*0.2 - op[r_i]/6.0
    asm.ldr(11, SP, 48)  # batch_cnt
    asm.ldr(9, 20, CTX_PTR_BOOT_DIFF)
    asm.ldr_d_lit(13, "_c_fifth")
    asm.ldr_d_lit(14, "_c_sixth")
    asm.add_imm(1, SP, 24)
    asm.movz(13, 0)
    asm.label("_pc_bdiff_store")
    asm.ldr_d_reg_lsl3(0, SP, 13)
    asm.ldr_d_reg_lsl3(1, 1, 13)
    asm.fmul_d(0, 0, 13)
    asm.fmul_d(1, 1, 14)
    asm.fsub_d(0, 0, 1)
    asm.add(2, 28, 13)
    asm.str_d_reg_lsl3(0, 9, 2)
    asm.add_imm(13, 13, 1)
    asm.cmp(13, 11)
    asm.b_cond("lo", "_pc_bdiff_store")

    asm.add_imm(SP, SP, 64)  # pop 48B pk/op + 16B batch_cnt
    asm.add_imm(28, 28, 3)
    asm.ldr(9, 20, CTX_B)
    asm.cmp(28, 9)
    asm.b_cond("lo", "_pc_boot_batch")

    # 4f. Sort & summarize all 24 hour columns
    asm.ldr(27, 20, CTX_PTR_BOOT_BETA)
    asm.movz(28, 0)  # h = 0..23
    asm.label("_pc_bsumm_h")
    asm.mov(0, 27)
    asm.ldr(1, 20, CTX_B)
    asm.bl("_heapsort")
    asm.mov(0, 27)
    asm.ldr(1, 20, CTX_B)
    asm.bl("_boot_stats")
    asm.str_d_reg_lsl3(0, 23, 28)
    asm.str_d_reg_lsl3(1, 24, 28)
    asm.str_d_reg_lsl3(2, 25, 28)
    asm.ldr(2, 20, CTX_B)
    asm.add(27, 27, 2, shift_lsl=3)
    asm.add_imm(28, 28, 1)
    asm.cmp_imm(28, 24)
    asm.b_cond("lo", "_pc_bsumm_h")

    # Sort & summarize boot_diff
    asm.ldr(0, 20, CTX_PTR_BOOT_DIFF)
    asm.ldr(1, 20, CTX_B)
    asm.bl("_heapsort")
    asm.ldr(0, 20, CTX_PTR_BOOT_DIFF)
    asm.ldr(1, 20, CTX_B)
    asm.bl("_boot_stats")
    asm.str_d(0, 20, CTX_DIFF_SE)
    asm.str_d(1, 20, CTX_DIFF_LO)
    asm.str_d(2, 20, CTX_DIFF_HI)

    # ------------------------------------------------------------------
    # Write 10 output scalars to x26
    # ------------------------------------------------------------------
    asm.label("_pc_write_scalars")
    scalar_offs = [
        CTX_BETA_FD_POOL,
        CTX_SE_FD_POOL,
        CTX_BETA_FE_POOL,
        CTX_SE_FE_POOL,
        CTX_PEAK_MEAN,
        CTX_OFFPEAK_MEAN,
        CTX_PEAK_DIFF,
        CTX_DIFF_SE,
        CTX_DIFF_LO,
        CTX_DIFF_HI,
    ]
    for idx, off in enumerate(scalar_offs):
        asm.ldr_d(0, 20, off)
        asm.str_d(0, 26, idx * 8)

    asm.ldp_post(27, 28, SP, 16)
    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def build_mef_binary(out_path: pathlib.Path) -> dict[str, object]:
    asm = Arm64Asm()

    # Immutable FP64 constants
    asm.add_f64_const("_c_one", 1.0)
    asm.add_f64_const("_c_two", 2.0)
    asm.add_f64_const("_c_tol", 1e-12)
    asm.add_f64_const("_c_fifth", 0.2)
    asm.add_f64_const("_c_sixth", 1.0 / 6.0)

    # ======================================================================
    # ENTRY POINT: _start (x0 = argc, x1 = argv)
    # ======================================================================
    asm.label("_start")
    asm.cmp_imm(0, 3)
    asm.b_cond("eq", "_args_ok")
    emit_exit(asm, 1)

    asm.label("_args_ok")
    asm.ldr(26, 1, 8)   # x26 = in_path
    asm.ldr(27, 1, 16)  # x27 = out_path

    # Open, fstat64, read entire input into immutable private anon memory (zero mutable-mmap / SIGBUS)
    asm.mov(0, 26)
    asm.movz(1, 64)
    asm.mov_imm64(2, MAX_INPUT_BYTES)
    asm.bl("_open_read_private")
    asm.mov(19, 0)  # x19 = private in_buf (immutable)
    asm.mov(25, 1)  # x25 = in_size
    asm.mov(23, 2)  # x23 = in_dev (saved for TOCTOU-safe _write_file)
    asm.mov(24, 3)  # x24 = in_ino (saved for TOCTOU-safe _write_file)

    # Fast pre-compute aliasing guard (exits 4 if same path or (st_dev, st_ino));
    # _write_file also re-verifies via fstat64 on the open output fd BEFORE ftruncate(0).
    asm.mov(0, 26)
    asm.mov(1, 27)
    asm.mov(2, 23)
    asm.mov(3, 24)
    asm.bl("_check_not_same_file")

    # Validate header fields
    asm.ldr(0, 19, 0)   # magic
    asm.mov_imm64(1, MEF_IN_MAGIC)
    asm.cmp(0, 1)
    asm.b_cond("ne", "_exit_bad_hdr")

    asm.ldr(2, 19, 8)   # R
    asm.ldr(3, 19, 16)  # P
    asm.ldr(4, 19, 24)  # D
    asm.ldr(5, 19, 32)  # L
    asm.ldr(6, 19, 40)  # W_days
    asm.ldr(7, 19, 48)  # B

    # Bounds: 1<=R<=64, 1<=P<=8, 4<=D<=4000, B<=20000
    asm.cbz(2, "_exit_bad_hdr")
    asm.cmp_imm(2, 64)
    asm.b_cond("hi", "_exit_bad_hdr")
    asm.cbz(3, "_exit_bad_hdr")
    asm.cmp_imm(3, 8)
    asm.b_cond("hi", "_exit_bad_hdr")
    asm.cmp_imm(4, 4)
    asm.b_cond("lo", "_exit_bad_hdr")
    asm.cmp_imm(4, 4000)
    asm.b_cond("hi", "_exit_bad_hdr")
    asm.mov_imm64(8, 20000)
    asm.cmp(7, 8)
    asm.b_cond("hi", "_exit_bad_hdr")

    # T = 24*D, D_eff = D-1, T_fd = 24*D_eff
    asm.movz(8, 24)
    asm.mul(9, 4, 8)     # x9 = T
    asm.sub_imm(10, 4, 1)  # x10 = D_eff
    asm.mul(11, 10, 8)   # x11 = T_fd

    # L < T_fd
    asm.cmp(5, 11)
    asm.b_cond("hs", "_exit_bad_hdr")

    # W_days == 0 or (2 <= W_days <= D_eff)
    asm.cbz(6, "_w_ok")
    asm.cmp_imm(6, 2)
    asm.b_cond("lo", "_exit_bad_hdr")
    asm.cmp(6, 10)
    asm.b_cond("hi", "_exit_bad_hdr")
    asm.label("_w_ok")

    # Overflow-checked exact expected file size: 64 + 8*D + 8*R*T + 8*R*P*T
    asm.mul(12, 2, 9)    # R * T
    asm.mul(13, 12, 3)   # R * P * T
    asm.add(14, 12, 13)  # total_floats = R*T + R*P*T
    asm.add(15, 14, 4)   # total_u64s_after_hdr = D + total_floats
    asm.lsl_imm(15, 15, 3)
    asm.add_imm(15, 15, 64)
    asm.cmp(15, 25)
    asm.b_cond("ne", "_exit_bad_hdr")

    # Validate month_of_day[d] < 12 for all d in 0..D-1
    asm.add_imm(0, 19, 64)
    asm.mov(1, 4)
    asm.label("_chk_month_loop")
    asm.ldr_post(8, 0, 8)
    asm.cmp_imm(8, 12)
    asm.b_cond("hs", "_exit_bad_hdr")
    asm.subs_imm(1, 1, 1)
    asm.b_cond("ne", "_chk_month_loop")

    # Strict IEEE-754 finiteness check on ALL FP64 inputs (rejects BOTH NaN & +/-Inf!)
    # x0 now points right at G_all (in_map + 64 + 8*D), x14 = total_floats
    asm.mov(1, 14)
    asm.movz(8, 0x7FF)
    asm.label("_chk_finite_loop")
    asm.ldr_post(9, 0, 8)
    asm.ubfx(10, 9, 52, 11)
    asm.cmp(10, 8)
    asm.b_cond("eq", "_exit_nonfinite")
    asm.subs_imm(1, 1, 1)
    asm.b_cond("ne", "_chk_finite_loop")

    # Compute N_win, out_size, and total anonymous mmap workspace size
    # Reload header fields cleanly into registers x2..x7
    asm.ldr(2, 19, 8)    # R
    asm.ldr(3, 19, 16)   # P
    asm.ldr(4, 19, 24)   # D
    asm.ldr(5, 19, 32)   # L
    asm.ldr(6, 19, 40)   # W_days
    asm.ldr(7, 19, 48)   # B
    asm.movz(8, 24)
    asm.mul(9, 4, 8)     # T
    asm.sub_imm(10, 4, 1)  # D_eff
    asm.mul(11, 10, 8)   # T_fd

    # N_win = (W_days > 0) ? (D_eff - W_days + 1) : 0
    asm.movz(12, 0)
    asm.cbz(6, "_nwin_done")
    asm.sub(12, 10, 6)
    asm.add_imm(12, 12, 1)
    asm.label("_nwin_done")

    # out_size = OUT_HEADER_SIZE + 8 * R * P * (178 + 24 * N_win)
    asm.mul(13, 12, 8)
    asm.add_imm(13, 13, 178)
    asm.mul(14, 2, 3)    # R * P
    asm.mul(13, 13, 14)
    asm.lsl_imm(13, 13, 3)
    asm.add_imm(13, 13, OUT_HEADER_SIZE)  # x13 = out_size

    # Total workspace size = CTX_HEADER_SIZE + dynamic arrays + out_size
    asm.mov_imm64(15, CTX_HEADER_SIZE)
    # 6 * 8 * T_fd = 48 * T_fd
    asm.movz(14, 48)
    asm.madd(15, 11, 14, 15)
    # 4 * 8 * T = 32 * T
    asm.movz(14, 32)
    asm.madd(15, 9, 14, 15)
    # 4 * 8 * (D_eff + 1) * 24 = 768 * D (since D_eff + 1 == D!)
    asm.movz(14, 768)
    asm.madd(15, 4, 14, 15)
    # boot_pack: 3 * 256 * D_eff = 768 * D_eff
    asm.madd(15, 10, 14, 15)
    # day_w + nz_day + nz_w: 24 * D_eff
    asm.madd(15, 10, 8, 15)
    # boot_beta + boot_diff: 25 * 8 * B = 200 * B
    asm.movz(14, 200)
    asm.madd(15, 7, 14, 15)
    # + out_size + 4096 slack, rounded up to 16 KiB
    asm.add(15, 15, 13)
    asm.mov_imm64(14, 0x4FFF)
    asm.add(15, 15, 14)
    asm.mov_imm64(14, ~0x3FFF)
    asm.and_reg(15, 15, 14)

    # Allocate workspace -> x20 = CTX
    emit_mmap_anon(asm, 15, 20, err_code=6)

    # Populate CTX header fields & pointers (in_buf is private immutable anon memory)
    asm.str(26, 20, CTX_IN_PATH)
    asm.str(27, 20, CTX_OUT_PATH)
    asm.str(23, 20, CTX_IN_DEV)
    asm.str(24, 20, CTX_IN_INO)
    asm.ldr(2, 19, 8)    # R
    asm.ldr(3, 19, 16)   # P
    asm.ldr(4, 19, 24)   # D
    asm.ldr(5, 19, 32)   # L
    asm.ldr(6, 19, 40)   # W_days
    asm.ldr(7, 19, 48)   # B
    asm.ldr(8, 19, 56)   # seed
    asm.str(2, 20, CTX_R)
    asm.str(3, 20, CTX_P)
    asm.str(4, 20, CTX_D)
    asm.str(5, 20, CTX_L)
    asm.str(6, 20, CTX_W_DAYS)
    asm.str(7, 20, CTX_B)
    asm.str(8, 20, CTX_SEED)

    asm.movz(8, 24)
    asm.mul(9, 4, 8)      # T
    asm.sub_imm(10, 4, 1)  # D_eff
    asm.mul(11, 10, 8)    # T_fd
    asm.str(9, 20, CTX_T)
    asm.str(10, 20, CTX_D_EFF)
    asm.str(11, 20, CTX_T_FD)

    # N_win
    asm.movz(12, 0)
    asm.cbz(6, "_ctx_nwin_done")
    asm.sub(12, 10, 6)
    asm.add_imm(12, 12, 1)
    asm.label("_ctx_nwin_done")
    asm.str(12, 20, CTX_N_WIN)

    # out_size
    asm.mul(13, 12, 8)
    asm.add_imm(13, 13, 178)
    asm.mul(14, 2, 3)
    asm.mul(13, 13, 14)
    asm.lsl_imm(13, 13, 3)
    asm.add_imm(13, 13, OUT_HEADER_SIZE)
    asm.str(13, 20, CTX_OUT_SIZE)

    # idx_lo = (25*(B-1))//1000, idx_hi = (975*(B-1))//1000
    asm.movz(14, 0)
    asm.movz(15, 0)
    asm.cbz(7, "_ctx_idx_done")
    asm.sub_imm(13, 7, 1)
    asm.movz(14, 25)
    asm.mul(14, 13, 14)
    asm.movz(15, 1000)
    asm.udiv(14, 14, 15)
    asm.movz(15, 975)
    asm.mul(15, 13, 15)
    asm.movz(13, 1000)
    asm.udiv(15, 15, 13)
    asm.label("_ctx_idx_done")
    asm.str(14, 20, CTX_IDX_LO)
    asm.str(15, 20, CTX_IDX_HI)

    # Precompute inv_deff, inv_lp1, inv_w
    asm.ldr_d_lit(7, "_c_one")
    asm.ucvtf_d_x(0, 10)
    asm.fdiv_d(0, 7, 0)
    asm.str_d(0, 20, CTX_INV_DEFF)

    asm.add_imm(13, 5, 1)
    asm.ucvtf_d_x(0, 13)
    asm.fdiv_d(0, 7, 0)
    asm.str_d(0, 20, CTX_INV_LP1)

    asm.movi_2d_zero(0)
    asm.cbz(6, "_ctx_invw_done")
    asm.ucvtf_d_x(0, 6)
    asm.fdiv_d(0, 7, 0)
    asm.label("_ctx_invw_done")
    asm.str_d(0, 20, CTX_INV_W)

    # Input pointers: month_of_day, G_all, E_all
    asm.add_imm(13, 19, 64)
    asm.str(13, 20, CTX_PTR_MONTH)
    asm.add(14, 13, 4, shift_lsl=3)   # G_all = in_map + 64 + 8*D
    asm.str(14, 20, CTX_PTR_G_ALL)
    asm.mul(15, 2, 9)           # R * T
    asm.add(15, 14, 15, shift_lsl=3)  # E_all = G_all + 8*R*T
    asm.str(15, 20, CTX_PTR_E_ALL)

    # Compute month_cnt[0..11] and inv_month_cnt[0..11]
    _add_ctx_ptr(asm, 14, CTX_MONTH_CNT)
    asm.mov(15, 4)  # D
    asm.label("_mcnt_loop")
    asm.ldr_post(1, 13, 8)
    asm.ldr_reg_lsl3(0, 14, 1)
    asm.add_imm(0, 0, 1)
    asm.str_reg_lsl3(0, 14, 1)
    asm.subs_imm(15, 15, 1)
    asm.b_cond("ne", "_mcnt_loop")

    _add_ctx_ptr(asm, 14, CTX_MONTH_CNT)
    _add_ctx_ptr(asm, 15, CTX_INV_MONTH_CNT)
    asm.movz(1, 12)
    asm.label("_minv_loop")
    asm.ldr_post(0, 14, 8)
    asm.movi_2d_zero(0)
    asm.cbz(0, "_minv_zero")
    asm.ucvtf_d_x(1, 0)
    asm.fdiv_d(0, 7, 1)
    asm.label("_minv_zero")
    asm.str_d_post(0, 15, 8)
    asm.subs_imm(1, 1, 1)
    asm.b_cond("ne", "_minv_loop")

    # Carve dynamic workspace pointers sequentially from x20 + CTX_HEADER_SIZE (16B aligned)
    asm.add_imm(13, 20, CTX_HEADER_SIZE >> 12, shift12=True)
    asm.lsl_imm(14, 11, 3)  # 8 * T_fd (multiple of 192 => 16B aligned)
    for slot in (CTX_PTR_DG, CTX_PTR_XD, CTX_PTR_XD2, CTX_PTR_YD, CTX_PTR_XDY, CTX_PTR_SCORES_FD):
        asm.str(13, 20, slot)
        asm.add(13, 13, 14)

    asm.lsl_imm(14, 9, 3)   # 8 * T (multiple of 192 => 16B aligned)
    for slot in (CTX_PTR_Z_POOL, CTX_PTR_XG, CTX_PTR_YE, CTX_PTR_SCORES_FE):
        asm.str(13, 20, slot)
        asm.add(13, 13, 14)

    # px, py, pxx, pxy: each 8 * D * 24 = 8 * T
    for slot in (CTX_PTR_PX, CTX_PTR_PY, CTX_PTR_PXX, CTX_PTR_PXY):
        asm.str(13, 20, slot)
        asm.add(13, 13, 14)

    # boot_pack: 768 * D_eff (multiple of 256 => 16B aligned)
    asm.str(13, 20, CTX_PTR_BOOT_PACK)
    asm.movz(14, 768)
    asm.madd(13, 10, 14, 13)

    # day_w, nz_day, nz_w: round each UP to 64B boundary (ceil(D_eff / 8) * 64 for 8-wide NEON ucvtf.2d)
    asm.add_imm(14, 10, 7)
    asm.lsl_imm(14, 14, 3)
    asm.mov_imm64(15, ~63)
    asm.and_reg(14, 14, 15)
    for slot in (CTX_PTR_DAY_W, CTX_PTR_NZ_DAY, CTX_PTR_NZ_W):
        asm.str(13, 20, slot)
        asm.add(13, 13, 14)

    # boot_beta: 24 * 8 * B = 192 * B (16B aligned)
    asm.str(13, 20, CTX_PTR_BOOT_BETA)
    asm.movz(14, 192)
    asm.madd(13, 7, 14, 13)

    # boot_diff: round 8*B UP to 32B boundary: ((B + 3) << 3) & ~31
    asm.str(13, 20, CTX_PTR_BOOT_DIFF)
    asm.add_imm(14, 7, 3)
    asm.lsl_imm(14, 14, 3)
    asm.mov_imm64(15, ~31)
    asm.and_reg(14, 14, 15)
    asm.add(13, 13, 14)

    # out_buf
    asm.str(13, 20, CTX_PTR_OUT_BUF)
    asm.mov(21, 13)
    asm.add_imm(22, 21, OUT_HEADER_SIZE)  # out_cursor starts after 112B header+timer+boot counters

    # ======================================================================
    # ARCHITECTURAL TIMER START (CNTFRQ_EL0 + ISB + CNTVCT_EL0)
    # ======================================================================
    asm.mrs_cntfrq(0)
    asm.str(0, 20, CTX_FREQ)
    asm.isb()
    asm.mrs_cntvct(1)
    asm.str(1, 20, CTX_T0)

    # ======================================================================
    # MAIN COMPUTE LOOPS: r = 0..R-1, p = 0..P-1
    # ======================================================================
    asm.movz(23, 0)  # r = 0
    asm.label("_main_r_loop")
    # cur_g = G_all + r * T * 8
    asm.ldr(0, 20, CTX_PTR_G_ALL)
    asm.ldr(1, 20, CTX_T)
    asm.mul(2, 23, 1)
    asm.add(0, 0, 2, shift_lsl=3)
    asm.str(0, 20, CTX_CUR_G)

    asm.bl("_region_precompute")

    asm.movz(24, 0)  # p = 0
    asm.label("_main_p_loop")
    # cur_e = E_all + (r * P + p) * T * 8
    asm.ldr(0, 20, CTX_PTR_E_ALL)
    asm.ldr(1, 20, CTX_P)
    asm.madd(2, 23, 1, 24)
    asm.ldr(3, 20, CTX_T)
    asm.mul(2, 2, 3)
    asm.add(0, 0, 2, shift_lsl=3)
    asm.str(0, 20, CTX_CUR_E)

    asm.bl("_pollutant_compute")

    asm.add_imm(24, 24, 1)
    asm.ldr(1, 20, CTX_P)
    asm.cmp(24, 1)
    asm.b_cond("lo", "_main_p_loop")

    asm.add_imm(23, 23, 1)
    asm.ldr(1, 20, CTX_R)
    asm.cmp(23, 1)
    asm.b_cond("lo", "_main_r_loop")

    # ======================================================================
    # ARCHITECTURAL TIMER STOP & OVERFLOW-SAFE NS CONVERSION
    # ======================================================================
    asm.isb()
    asm.mrs_cntvct(2)         # x2 = t1
    asm.ldr(1, 20, CTX_T0)    # x1 = t0
    asm.ldr(3, 20, CTX_FREQ)  # x3 = freq
    asm.sub(4, 2, 1)          # x4 = ticks = t1 - t0
    asm.udiv(5, 4, 3)         # x5 = q = ticks / freq
    asm.msub(6, 5, 3, 4)      # x6 = rem = ticks % freq
    asm.mov_imm64(7, 1_000_000_000)
    asm.mul(8, 5, 7)          # q * 1e9
    asm.mul(9, 6, 7)          # rem * 1e9 (< 1e18 even at 1 GHz!)
    asm.udiv(9, 9, 3)         # (rem * 1e9) / freq
    asm.add(10, 8, 9)         # x10 = elapsed_ns

    # Write 112-byte output header (including bootstrap degenerate counters)
    asm.mov_imm64(0, MEF_OUT_MAGIC)
    asm.str(0, 21, 0)
    for idx, off in enumerate((CTX_R, CTX_P, CTX_D, CTX_L, CTX_W_DAYS, CTX_B, CTX_N_WIN), start=1):
        asm.ldr(0, 20, off)
        asm.str(0, 21, idx * 8)
    asm.str(1, 21, 64)   # t0
    asm.str(2, 21, 72)   # t1
    asm.str(3, 21, 80)   # freq
    asm.str(10, 21, 88)  # elapsed_ns
    asm.ldr(0, 20, CTX_BOOT_RESAMPLED)
    asm.str(0, 21, 96)   # boot_resampled_draws
    asm.ldr(0, 20, CTX_BOOT_DEGEN_H)
    asm.str(0, 21, 104)  # boot_degen_hours

    # Strict post-compute finiteness guard on ALL output FP64 values (NaN or +/-Inf -> exit 12)
    asm.add_imm(0, 21, OUT_HEADER_SIZE)
    asm.ldr(1, 20, CTX_OUT_SIZE)
    asm.sub_imm(1, 1, OUT_HEADER_SIZE)
    asm.lsr_imm(1, 1, 3)
    asm.movz(8, 0x7FF)
    asm.label("_chk_out_finite_loop")
    asm.cbz(1, "_chk_out_finite_done")
    asm.ldr_post(9, 0, 8)
    asm.ubfx(10, 9, 52, 11)
    asm.cmp(10, 8)
    asm.b_cond("eq", "_exit_degenerate")
    asm.subs_imm(1, 1, 1)
    asm.b_cond("ne", "_chk_out_finite_loop")
    asm.label("_chk_out_finite_done")

    # TOCTOU-safe output write (open without O_TRUNC, fstat64 check, ftruncate(0), write) & exit 0
    asm.ldr(0, 20, CTX_OUT_PATH)
    asm.mov(1, 21)
    asm.ldr(2, 20, CTX_OUT_SIZE)
    asm.ldr(3, 20, CTX_IN_DEV)
    asm.ldr(4, 20, CTX_IN_INO)
    asm.bl("_write_file")
    emit_exit(asm, 0)

    # Error exit stubs
    asm.label("_exit_bad_hdr")
    emit_exit(asm, 3)
    asm.label("_exit_nonfinite")
    emit_exit(asm, 11)
    asm.label("_exit_degenerate")
    emit_exit(asm, 12)

    # Subroutines
    emit_open_and_read_private_subroutine(asm)
    emit_check_not_same_file_subroutine(asm)
    emit_write_file_subroutine(asm)
    _emit_zero_24_subroutine(asm)
    _emit_zero_288_subroutine(asm)
    _emit_copy_24_subroutine(asm)
    _emit_neon_dot_subroutine(asm)
    _emit_heapsort_f64_subroutine(asm)
    _emit_boot_stats_subroutine(asm)
    _emit_nw_hourly_24_subroutine(asm)
    _emit_nw_pooled_subroutine(asm)
    _emit_region_precompute_subroutine(asm)
    _emit_pollutant_compute_subroutine(asm)

    raw_bytes, code_len = asm.assemble()
    return emit_macho_arm64(raw_bytes, code_len, out_path, identifier="mef_arm64")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build raw ARM64+NEON Mach-O binary dist/mef_arm64.")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "dist" / "mef_arm64")
    args = parser.parse_args()
    info = build_mef_binary(args.out)
    print(
        f"Built {info['binary']} | {info['total_bytes']:,} B "
        f"({info['instruction_count']} ARM64 instructions, {info['rodata_bytes']} B rodata) | "
        f"sha256={info['sha256'][:16]}..."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
