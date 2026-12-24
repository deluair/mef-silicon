/* Matched NEON-C SIMD Baseline for mef-silicon (explicit arm_neon.h 128-bit FP64).
 * Compiled with: clang -O3 -mcpu=native -Wall -Wextra -Werror
 *
 * Implements the exact same algorithm, SplitMix64 day-block bootstrap, Newey-West HAC,
 * O(1) prefix-sum rolling windows, binary I/O, safety guards, and CNTVCT_EL0 timing
 * boundaries as dist/mef_arm64 and baselines/c/mef_c.c.
 */

#include <arm_neon.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define MEF_IN_MAGIC  0x4D454653494C3031ULL
#define MEF_OUT_MAGIC 0x4D45464F55543031ULL
#define DEGEN_TOL     1e-12

static inline uint64_t read_cntfrq(void) {
    uint64_t v;
    __asm__ __volatile__("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
}

static inline uint64_t read_cntvct(void) {
    uint64_t v;
    __asm__ __volatile__("isb\n\tmrs %0, cntvct_el0" : "=r"(v));
    return v;
}

static inline uint64_t ticks_to_ns(uint64_t ticks, uint64_t freq) {
    uint64_t q = ticks / freq;
    uint64_t rem = ticks % freq;
    return q * 1000000000ULL + (rem * 1000000000ULL) / freq;
}

static inline int is_strictly_finite_f64(double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return ((bits >> 52) & 0x7FFULL) != 0x7FFULL;
}

static inline uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline double neon_dot_f64(const double *a, const double *b, uint64_t n) {
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    uint64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        acc0 = vfmaq_f64(acc0, vld1q_f64(a + i), vld1q_f64(b + i));
        acc1 = vfmaq_f64(acc1, vld1q_f64(a + i + 2), vld1q_f64(b + i + 2));
    }
    acc0 = vaddq_f64(acc0, acc1);
    double sum = vaddvq_f64(acc0);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

static void heapsort_f64(double *a, uint64_t n) {
    if (n < 2) return;
    for (uint64_t start = n / 2; start > 0; ) {
        --start;
        uint64_t root = start;
        for (;;) {
            uint64_t child = 2 * root + 1;
            if (child >= n) break;
            if (child + 1 < n && a[child] < a[child + 1]) child++;
            if (a[root] < a[child]) {
                double tmp = a[root];
                a[root] = a[child];
                a[child] = tmp;
                root = child;
            } else {
                break;
            }
        }
    }
    for (uint64_t end = n - 1; end > 0; --end) {
        double tmp = a[end];
        a[end] = a[0];
        a[0] = tmp;
        uint64_t root = 0;
        for (;;) {
            uint64_t child = 2 * root + 1;
            if (child >= end) break;
            if (child + 1 < end && a[child] < a[child + 1]) child++;
            if (a[root] < a[child]) {
                double t2 = a[root];
                a[root] = a[child];
                a[child] = t2;
                root = child;
            } else {
                break;
            }
        }
    }
}

static int write_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t rem = len;
    while (rem > 0) {
        ssize_t w = write(fd, p, rem);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return -1;
        }
        p += (size_t)w;
        rem -= (size_t)w;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    const char *in_path = argv[1];
    const char *out_path = argv[2];

    int fd_in = open(in_path, O_RDONLY);
    if (fd_in < 0) return 2;

    struct stat st_in;
    if (fstat(fd_in, &st_in) != 0 || st_in.st_size < 64) {
        close(fd_in);
        return 2;
    }
    size_t in_size = (size_t)st_in.st_size;

    if (strcmp(in_path, out_path) == 0) {
        close(fd_in);
        return 4;
    }
    struct stat st_out;
    if (stat(out_path, &st_out) == 0) {
        if (st_out.st_dev == st_in.st_dev && st_out.st_ino == st_in.st_ino) {
            close(fd_in);
            return 4;
        }
    }

    void *in_map = mmap(NULL, in_size, PROT_READ, MAP_PRIVATE, fd_in, 0);
    close(fd_in);
    if (in_map == MAP_FAILED) return 2;

    const uint64_t *hdr = (const uint64_t *)in_map;
    uint64_t magic = hdr[0];
    uint64_t R = hdr[1];
    uint64_t P = hdr[2];
    uint64_t D = hdr[3];
    uint64_t L = hdr[4];
    uint64_t W_days = hdr[5];
    uint64_t B = hdr[6];
    uint64_t seed = hdr[7];

    if (magic != MEF_IN_MAGIC || R < 1 || R > 64 || P < 1 || P > 8 || D < 4 || D > 4000 || B > 20000) {
        munmap(in_map, in_size);
        return 3;
    }
    uint64_t T = 24ULL * D;
    uint64_t D_eff = D - 1ULL;
    uint64_t T_fd = 24ULL * D_eff;
    if (L >= T_fd) {
        munmap(in_map, in_size);
        return 3;
    }
    if (W_days != 0 && (W_days < 2 || W_days > D_eff)) {
        munmap(in_map, in_size);
        return 3;
    }
    uint64_t expected_size = 64ULL + 8ULL * D + 8ULL * R * T + 8ULL * R * P * T;
    if (expected_size != (uint64_t)in_size) {
        munmap(in_map, in_size);
        return 3;
    }

    const uint64_t *month_of_day = (const uint64_t *)((const uint8_t *)in_map + 64ULL);
    for (uint64_t d = 0; d < D; ++d) {
        if (month_of_day[d] >= 12ULL) {
            munmap(in_map, in_size);
            return 3;
        }
    }

    const double *G_all = (const double *)((const uint8_t *)in_map + 64ULL + 8ULL * D);
    const double *E_all = G_all + R * T;

    uint64_t total_floats = R * T + R * P * T;
    for (uint64_t i = 0; i < total_floats; ++i) {
        if (!is_strictly_finite_f64(G_all[i])) {
            munmap(in_map, in_size);
            return 11;
        }
    }

    uint64_t N_win = (W_days > 0) ? (D_eff - W_days + 1ULL) : 0ULL;
    uint64_t per_rp_doubles = 7ULL * 24ULL + 10ULL + N_win * 24ULL;
    size_t out_size = (size_t)(96ULL + 8ULL * R * P * per_rp_doubles);

    uint8_t *out_buf = (uint8_t *)calloc(1, out_size);
    double *dg = (double *)malloc((size_t)(T_fd * sizeof(double)));
    double *xd = (double *)malloc((size_t)(T_fd * sizeof(double)));
    double *xd2 = (double *)malloc((size_t)(T_fd * sizeof(double)));
    double *yd = (double *)malloc((size_t)(T_fd * sizeof(double)));
    double *xdy = (double *)malloc((size_t)(T_fd * sizeof(double)));
    double *scores_fd = (double *)malloc((size_t)(T_fd * sizeof(double)));
    double *z_pool = (double *)malloc((size_t)(T * sizeof(double)));
    double *xg = (double *)malloc((size_t)(T * sizeof(double)));
    double *ye = (double *)malloc((size_t)(T * sizeof(double)));
    double *scores_fe = (double *)malloc((size_t)(T * sizeof(double)));
    double *px = (double *)malloc((size_t)((D_eff + 1ULL) * 24ULL * sizeof(double)));
    double *py = (double *)malloc((size_t)((D_eff + 1ULL) * 24ULL * sizeof(double)));
    double *pxx = (double *)malloc((size_t)((D_eff + 1ULL) * 24ULL * sizeof(double)));
    double *pxy = (double *)malloc((size_t)((D_eff + 1ULL) * 24ULL * sizeof(double)));
    uint32_t *day_w = (uint32_t *)malloc((size_t)(D_eff * sizeof(uint32_t)));
    double *boot_beta = (B > 0) ? (double *)malloc((size_t)(24ULL * B * sizeof(double))) : NULL;
    double *boot_diff = (B > 0) ? (double *)malloc((size_t)(B * sizeof(double))) : NULL;

    if (!out_buf || !dg || !xd || !xd2 || !yd || !xdy || !scores_fd || !z_pool ||
        !xg || !ye || !scores_fe || !px || !py || !pxx || !pxy || !day_w ||
        (B > 0 && (!boot_beta || !boot_diff))) {
        munmap(in_map, in_size);
        return 6;
    }

    uint64_t month_cnt[12];
    memset(month_cnt, 0, sizeof(month_cnt));
    for (uint64_t d = 0; d < D; ++d) month_cnt[month_of_day[d]]++;

    double inv_deff = 1.0 / (double)D_eff;
    double inv_lp1 = 1.0 / (double)(L + 1ULL);
    double inv_w = (W_days > 0) ? (1.0 / (double)W_days) : 0.0;
    float64x2_t v_inv_w = vdupq_n_f64(inv_w);
    uint64_t idx_lo = (B > 0) ? (25ULL * (B - 1ULL)) / 1000ULL : 0ULL;
    uint64_t idx_hi = (B > 0) ? (975ULL * (B - 1ULL)) / 1000ULL : 0ULL;

    uint64_t freq = read_cntfrq();
    uint64_t t0 = read_cntvct();

    double *out_cursor = (double *)(out_buf + 96ULL);

    for (uint64_t r = 0; r < R; ++r) {
        const double *g = G_all + r * T;

        /* Vectorized first differences */
        for (uint64_t i = 0; i < T_fd; i += 2) {
            float64x2_t va = vld1q_f64(g + 24ULL + i);
            float64x2_t vb = vld1q_f64(g + 23ULL + i);
            vst1q_f64(dg + i, vsubq_f64(va, vb));
        }

        double mean_dg[24], sxx_fd[24], scale_fd[24];
        memset(mean_dg, 0, sizeof(mean_dg));
        memset(sxx_fd, 0, sizeof(sxx_fd));
        memset(scale_fd, 0, sizeof(scale_fd));

        for (uint64_t d = 0; d < D_eff; ++d) {
            const double *row = dg + d * 24ULL;
            for (int h = 0; h < 24; h += 2) {
                float64x2_t vr = vld1q_f64(row + h);
                vst1q_f64(mean_dg + h, vaddq_f64(vld1q_f64(mean_dg + h), vr));
                vst1q_f64(scale_fd + h, vfmaq_f64(vld1q_f64(scale_fd + h), vr, vr));
            }
        }
        float64x2_t v_inv_deff = vdupq_n_f64(inv_deff);
        for (int h = 0; h < 24; h += 2) {
            vst1q_f64(mean_dg + h, vmulq_f64(vld1q_f64(mean_dg + h), v_inv_deff));
        }

        for (uint64_t d = 0; d < D_eff; ++d) {
            const double *r_dg = dg + d * 24ULL;
            double *r_xd = xd + d * 24ULL;
            double *r_xd2 = xd2 + d * 24ULL;
            for (int h = 0; h < 24; h += 2) {
                float64x2_t v = vsubq_f64(vld1q_f64(r_dg + h), vld1q_f64(mean_dg + h));
                float64x2_t v2 = vmulq_f64(v, v);
                vst1q_f64(r_xd + h, v);
                vst1q_f64(r_xd2 + h, v2);
                vst1q_f64(sxx_fd + h, vaddq_f64(vld1q_f64(sxx_fd + h), v2));
            }
        }
        double sxx_fd_pool = 0.0;
        for (int h = 0; h < 24; ++h) {
            double sc = scale_fd[h] > 1.0 ? scale_fd[h] : 1.0;
            if (sxx_fd[h] <= DEGEN_TOL * sc) return 12;
            sxx_fd_pool += sxx_fd[h];
        }

        /* Hour x Month FE demeaning of G */
        double mean_g_mh[12][24];
        memset(mean_g_mh, 0, sizeof(mean_g_mh));
        double scale_fe[24], sxx_fe[24];
        memset(scale_fe, 0, sizeof(scale_fe));
        memset(sxx_fe, 0, sizeof(sxx_fe));

        for (uint64_t d = 0; d < D; ++d) {
            uint64_t m = month_of_day[d];
            const double *row = g + d * 24ULL;
            for (int h = 0; h < 24; h += 2) {
                float64x2_t vr = vld1q_f64(row + h);
                vst1q_f64(mean_g_mh[m] + h, vaddq_f64(vld1q_f64(mean_g_mh[m] + h), vr));
                vst1q_f64(scale_fe + h, vfmaq_f64(vld1q_f64(scale_fe + h), vr, vr));
            }
        }
        for (int m = 0; m < 12; ++m) {
            if (month_cnt[m] > 0) {
                float64x2_t vim = vdupq_n_f64(1.0 / (double)month_cnt[m]);
                for (int h = 0; h < 24; h += 2) {
                    vst1q_f64(mean_g_mh[m] + h, vmulq_f64(vld1q_f64(mean_g_mh[m] + h), vim));
                }
            }
        }
        for (uint64_t d = 0; d < D; ++d) {
            uint64_t m = month_of_day[d];
            const double *row = g + d * 24ULL;
            double *r_xg = xg + d * 24ULL;
            for (int h = 0; h < 24; h += 2) {
                float64x2_t v = vsubq_f64(vld1q_f64(row + h), vld1q_f64(mean_g_mh[m] + h));
                vst1q_f64(r_xg + h, v);
                vst1q_f64(sxx_fe + h, vfmaq_f64(vld1q_f64(sxx_fe + h), v, v));
            }
        }
        double sxx_fe_pool = 0.0;
        for (int h = 0; h < 24; ++h) {
            double sc = scale_fe[h] > 1.0 ? scale_fe[h] : 1.0;
            if (sxx_fe[h] <= DEGEN_TOL * sc) return 12;
            sxx_fe_pool += sxx_fe[h];
        }

        for (uint64_t p = 0; p < P; ++p) {
            const double *e = E_all + (r * P + p) * T;

            /* 1. FD Hourly & Pooled MEF + NW HAC */
            double mean_de[24], sxy_fd[24];
            memset(mean_de, 0, sizeof(mean_de));
            memset(sxy_fd, 0, sizeof(sxy_fd));

            for (uint64_t d = 0; d < D_eff; ++d) {
                const double *ea = e + 24ULL + d * 24ULL;
                const double *eb = e + 23ULL + d * 24ULL;
                double *r_yd = yd + d * 24ULL;
                for (int h = 0; h < 24; h += 2) {
                    float64x2_t dv = vsubq_f64(vld1q_f64(ea + h), vld1q_f64(eb + h));
                    vst1q_f64(r_yd + h, dv);
                    vst1q_f64(mean_de + h, vaddq_f64(vld1q_f64(mean_de + h), dv));
                }
            }
            for (int h = 0; h < 24; h += 2) {
                vst1q_f64(mean_de + h, vmulq_f64(vld1q_f64(mean_de + h), v_inv_deff));
            }
            for (uint64_t d = 0; d < D_eff; ++d) {
                const double *r_xd = xd + d * 24ULL;
                double *r_yd = yd + d * 24ULL;
                double *r_xdy = xdy + d * 24ULL;
                for (int h = 0; h < 24; h += 2) {
                    float64x2_t v = vsubq_f64(vld1q_f64(r_yd + h), vld1q_f64(mean_de + h));
                    float64x2_t xy = vmulq_f64(vld1q_f64(r_xd + h), v);
                    vst1q_f64(r_yd + h, v);
                    vst1q_f64(r_xdy + h, xy);
                    vst1q_f64(sxy_fd + h, vaddq_f64(vld1q_f64(sxy_fd + h), xy));
                }
            }

            double beta_fd[24], se_fd_nw[24];
            double sxy_fd_pool = 0.0;
            for (int h = 0; h < 24; ++h) {
                beta_fd[h] = sxy_fd[h] / sxx_fd[h];
                sxy_fd_pool += sxy_fd[h];
            }
            double beta_fd_pool = sxy_fd_pool / sxx_fd_pool;

            double meat_fd_h[24];
            memset(meat_fd_h, 0, sizeof(meat_fd_h));
            for (uint64_t d = 0; d < D_eff; ++d) {
                const double *r_xd = xd + d * 24ULL;
                const double *r_yd = yd + d * 24ULL;
                double *r_sc = scores_fd + d * 24ULL;
                for (int h = 0; h < 24; h += 2) {
                    float64x2_t vx = vld1q_f64(r_xd + h);
                    float64x2_t vy = vld1q_f64(r_yd + h);
                    float64x2_t vb = vld1q_f64(beta_fd + h);
                    float64x2_t vu = vfmsq_f64(vy, vb, vx);
                    float64x2_t vs = vmulq_f64(vx, vu);
                    vst1q_f64(r_sc + h, vs);
                    vst1q_f64(meat_fd_h + h, vfmaq_f64(vld1q_f64(meat_fd_h + h), vs, vs));
                }
            }
            uint64_t max_k_fd = L / 24ULL;
            if (max_k_fd >= D_eff) max_k_fd = D_eff - 1ULL;
            for (uint64_t k = 1; k <= max_k_fd; ++k) {
                float64x2_t vw = vdupq_n_f64(2.0 * (1.0 - (double)(24ULL * k) * inv_lp1));
                for (uint64_t d = k; d < D_eff; ++d) {
                    const double *s_cur = scores_fd + d * 24ULL;
                    const double *s_lag = scores_fd + (d - k) * 24ULL;
                    for (int h = 0; h < 24; h += 2) {
                        float64x2_t prod = vmulq_f64(vld1q_f64(s_cur + h), vld1q_f64(s_lag + h));
                        vst1q_f64(meat_fd_h + h, vfmaq_f64(vld1q_f64(meat_fd_h + h), vw, prod));
                    }
                }
            }
            for (int h = 0; h < 24; ++h) {
                double mv = meat_fd_h[h] > 0.0 ? meat_fd_h[h] : 0.0;
                se_fd_nw[h] = sqrt(mv) / sxx_fd[h];
            }

            /* Pooled FD all-lag NW HAC with NEON dot products */
            float64x2_t vbp_fd = vdupq_n_f64(beta_fd_pool);
            for (uint64_t i = 0; i < T_fd; i += 2) {
                float64x2_t vx = vld1q_f64(xd + i);
                float64x2_t vy = vld1q_f64(yd + i);
                float64x2_t vz = vmulq_f64(vx, vfmsq_f64(vy, vbp_fd, vx));
                vst1q_f64(z_pool + i, vz);
            }
            double meat_fd_pool = neon_dot_f64(z_pool, z_pool, T_fd);
            uint64_t max_l_fd = (L < T_fd) ? L : (T_fd - 1ULL);
            for (uint64_t lag = 1; lag <= max_l_fd; ++lag) {
                double w = 2.0 * (1.0 - (double)lag * inv_lp1);
                meat_fd_pool += w * neon_dot_f64(z_pool + lag, z_pool, T_fd - lag);
            }
            double se_fd_pool_nw = sqrt(meat_fd_pool > 0.0 ? meat_fd_pool : 0.0) / sxx_fd_pool;

            /* 2. Hour x Month FE Levels MEF + NW HAC */
            double mean_e_mh[12][24];
            memset(mean_e_mh, 0, sizeof(mean_e_mh));
            for (uint64_t d = 0; d < D; ++d) {
                uint64_t m = month_of_day[d];
                const double *row = e + d * 24ULL;
                for (int h = 0; h < 24; h += 2) {
                    vst1q_f64(mean_e_mh[m] + h, vaddq_f64(vld1q_f64(mean_e_mh[m] + h), vld1q_f64(row + h)));
                }
            }
            for (int m = 0; m < 12; ++m) {
                if (month_cnt[m] > 0) {
                    float64x2_t vim = vdupq_n_f64(1.0 / (double)month_cnt[m]);
                    for (int h = 0; h < 24; h += 2) {
                        vst1q_f64(mean_e_mh[m] + h, vmulq_f64(vld1q_f64(mean_e_mh[m] + h), vim));
                    }
                }
            }
            double sxy_fe[24];
            memset(sxy_fe, 0, sizeof(sxy_fe));
            for (uint64_t d = 0; d < D; ++d) {
                uint64_t m = month_of_day[d];
                const double *row = e + d * 24ULL;
                const double *r_xg = xg + d * 24ULL;
                double *r_ye = ye + d * 24ULL;
                for (int h = 0; h < 24; h += 2) {
                    float64x2_t v = vsubq_f64(vld1q_f64(row + h), vld1q_f64(mean_e_mh[m] + h));
                    vst1q_f64(r_ye + h, v);
                    vst1q_f64(sxy_fe + h, vfmaq_f64(vld1q_f64(sxy_fe + h), vld1q_f64(r_xg + h), v));
                }
            }
            double beta_fe[24], se_fe_nw[24];
            double sxy_fe_pool = 0.0;
            for (int h = 0; h < 24; ++h) {
                beta_fe[h] = sxy_fe[h] / sxx_fe[h];
                sxy_fe_pool += sxy_fe[h];
            }
            double beta_fe_pool = sxy_fe_pool / sxx_fe_pool;

            double meat_fe_h[24];
            memset(meat_fe_h, 0, sizeof(meat_fe_h));
            for (uint64_t d = 0; d < D; ++d) {
                const double *r_xg = xg + d * 24ULL;
                const double *r_ye = ye + d * 24ULL;
                double *r_sc = scores_fe + d * 24ULL;
                for (int h = 0; h < 24; h += 2) {
                    float64x2_t vx = vld1q_f64(r_xg + h);
                    float64x2_t vy = vld1q_f64(r_ye + h);
                    float64x2_t vb = vld1q_f64(beta_fe + h);
                    float64x2_t vs = vmulq_f64(vx, vfmsq_f64(vy, vb, vx));
                    vst1q_f64(r_sc + h, vs);
                    vst1q_f64(meat_fe_h + h, vfmaq_f64(vld1q_f64(meat_fe_h + h), vs, vs));
                }
            }
            uint64_t max_k_fe = L / 24ULL;
            if (max_k_fe >= D) max_k_fe = D - 1ULL;
            for (uint64_t k = 1; k <= max_k_fe; ++k) {
                float64x2_t vw = vdupq_n_f64(2.0 * (1.0 - (double)(24ULL * k) * inv_lp1));
                for (uint64_t d = k; d < D; ++d) {
                    const double *s_cur = scores_fe + d * 24ULL;
                    const double *s_lag = scores_fe + (d - k) * 24ULL;
                    for (int h = 0; h < 24; h += 2) {
                        float64x2_t prod = vmulq_f64(vld1q_f64(s_cur + h), vld1q_f64(s_lag + h));
                        vst1q_f64(meat_fe_h + h, vfmaq_f64(vld1q_f64(meat_fe_h + h), vw, prod));
                    }
                }
            }
            for (int h = 0; h < 24; ++h) {
                double mv = meat_fe_h[h] > 0.0 ? meat_fe_h[h] : 0.0;
                se_fe_nw[h] = sqrt(mv) / sxx_fe[h];
            }

            float64x2_t vbp_fe = vdupq_n_f64(beta_fe_pool);
            for (uint64_t i = 0; i < T; i += 2) {
                float64x2_t vx = vld1q_f64(xg + i);
                float64x2_t vy = vld1q_f64(ye + i);
                vst1q_f64(z_pool + i, vmulq_f64(vx, vfmsq_f64(vy, vbp_fe, vx)));
            }
            double meat_fe_pool = neon_dot_f64(z_pool, z_pool, T);
            uint64_t max_l_fe = (L < T) ? L : (T - 1ULL);
            for (uint64_t lag = 1; lag <= max_l_fe; ++lag) {
                double w = 2.0 * (1.0 - (double)lag * inv_lp1);
                meat_fe_pool += w * neon_dot_f64(z_pool + lag, z_pool, T - lag);
            }
            double se_fe_pool_nw = sqrt(meat_fe_pool > 0.0 ? meat_fe_pool : 0.0) / sxx_fe_pool;

            /* 3. Rolling-window MEF via O(1) NEON prefix sums */
            double *out_beta_fd = out_cursor; out_cursor += 24;
            double *out_se_fd = out_cursor; out_cursor += 24;
            double *out_beta_fe = out_cursor; out_cursor += 24;
            double *out_se_fe = out_cursor; out_cursor += 24;
            double *out_boot_se = out_cursor; out_cursor += 24;
            double *out_boot_lo = out_cursor; out_cursor += 24;
            double *out_boot_hi = out_cursor; out_cursor += 24;
            double *out_scalars = out_cursor; out_cursor += 10;
            double *out_roll = out_cursor; out_cursor += N_win * 24ULL;

            memcpy(out_beta_fd, beta_fd, 24 * sizeof(double));
            memcpy(out_se_fd, se_fd_nw, 24 * sizeof(double));
            memcpy(out_beta_fe, beta_fe, 24 * sizeof(double));
            memcpy(out_se_fe, se_fe_nw, 24 * sizeof(double));

            if (N_win > 0) {
                memset(px, 0, 24 * sizeof(double));
                memset(py, 0, 24 * sizeof(double));
                memset(pxx, 0, 24 * sizeof(double));
                memset(pxy, 0, 24 * sizeof(double));
                for (uint64_t d = 0; d < D_eff; ++d) {
                    const double *r_xd = xd + d * 24ULL;
                    const double *r_yd = yd + d * 24ULL;
                    const double *r_xd2 = xd2 + d * 24ULL;
                    const double *r_xdy = xdy + d * 24ULL;
                    const double *px0 = px + d * 24ULL;
                    const double *py0 = py + d * 24ULL;
                    const double *pxx0 = pxx + d * 24ULL;
                    const double *pxy0 = pxy + d * 24ULL;
                    double *px1 = px + (d + 1ULL) * 24ULL;
                    double *py1 = py + (d + 1ULL) * 24ULL;
                    double *pxx1 = pxx + (d + 1ULL) * 24ULL;
                    double *pxy1 = pxy + (d + 1ULL) * 24ULL;
                    for (int h = 0; h < 24; h += 2) {
                        vst1q_f64(px1 + h, vaddq_f64(vld1q_f64(px0 + h), vld1q_f64(r_xd + h)));
                        vst1q_f64(py1 + h, vaddq_f64(vld1q_f64(py0 + h), vld1q_f64(r_yd + h)));
                        vst1q_f64(pxx1 + h, vaddq_f64(vld1q_f64(pxx0 + h), vld1q_f64(r_xd2 + h)));
                        vst1q_f64(pxy1 + h, vaddq_f64(vld1q_f64(pxy0 + h), vld1q_f64(r_xdy + h)));
                    }
                }
                for (uint64_t w = 0; w < N_win; ++w) {
                    const double *px_hi = px + (w + W_days) * 24ULL;
                    const double *px_lo = px + w * 24ULL;
                    const double *py_hi = py + (w + W_days) * 24ULL;
                    const double *py_lo = py + w * 24ULL;
                    const double *pxx_hi = pxx + (w + W_days) * 24ULL;
                    const double *pxx_lo = pxx + w * 24ULL;
                    const double *pxy_hi = pxy + (w + W_days) * 24ULL;
                    const double *pxy_lo = pxy + w * 24ULL;
                    double *dst = out_roll + w * 24ULL;
                    for (int h = 0; h < 24; h += 2) {
                        float64x2_t sx = vsubq_f64(vld1q_f64(px_hi + h), vld1q_f64(px_lo + h));
                        float64x2_t sy = vsubq_f64(vld1q_f64(py_hi + h), vld1q_f64(py_lo + h));
                        float64x2_t rxx = vsubq_f64(vld1q_f64(pxx_hi + h), vld1q_f64(pxx_lo + h));
                        float64x2_t rxy = vsubq_f64(vld1q_f64(pxy_hi + h), vld1q_f64(pxy_lo + h));
                        float64x2_t den = vfmsq_f64(rxx, vmulq_f64(sx, sx), v_inv_w);
                        float64x2_t num = vfmsq_f64(rxy, vmulq_f64(sx, sy), v_inv_w);
                        double d0 = vgetq_lane_f64(den, 0), d1 = vgetq_lane_f64(den, 1);
                        double rx0 = vgetq_lane_f64(rxx, 0), rx1 = vgetq_lane_f64(rxx, 1);
                        if (d0 <= DEGEN_TOL * (rx0 > 1.0 ? rx0 : 1.0) ||
                            d1 <= DEGEN_TOL * (rx1 > 1.0 ? rx1 : 1.0)) {
                            return 12;
                        }
                        vst1q_f64(dst + h, vdivq_f64(num, den));
                    }
                }
            }

            /* 4. Day-Level 24-Hour Block Bootstrap with NEON .2d accumulation */
            double peak_mean = 0.0;
            for (int h = 16; h <= 20; ++h) peak_mean += beta_fd[h];
            peak_mean *= 0.2;
            double offpeak_mean = 0.0;
            for (int h = 0; h <= 5; ++h) offpeak_mean += beta_fd[h];
            offpeak_mean /= 6.0;
            double peak_diff = peak_mean - offpeak_mean;

            double diff_se = 0.0, diff_lo = 0.0, diff_hi = 0.0;
            if (B > 0) {
                uint64_t state = seed;
                for (uint64_t b = 0; b < B; ++b) {
                    memset(day_w, 0, (size_t)(D_eff * sizeof(uint32_t)));
                    for (uint64_t k = 0; k < D_eff; ++k) {
                        uint64_t idx = splitmix64_next(&state) % D_eff;
                        day_w[idx]++;
                    }
                    double sG[24], sE[24], sGG[24], sGE[24];
                    memset(sG, 0, sizeof(sG));
                    memset(sE, 0, sizeof(sE));
                    memset(sGG, 0, sizeof(sGG));
                    memset(sGE, 0, sizeof(sGE));
                    for (uint64_t d = 0; d < D_eff; ++d) {
                        uint32_t wc = day_w[d];
                        if (wc == 0) continue;
                        float64x2_t vw = vdupq_n_f64((double)wc);
                        const double *r_xd = xd + d * 24ULL;
                        const double *r_yd = yd + d * 24ULL;
                        const double *r_xd2 = xd2 + d * 24ULL;
                        const double *r_xdy = xdy + d * 24ULL;
                        for (int h = 0; h < 24; h += 2) {
                            vst1q_f64(sG + h, vfmaq_f64(vld1q_f64(sG + h), vw, vld1q_f64(r_xd + h)));
                            vst1q_f64(sE + h, vfmaq_f64(vld1q_f64(sE + h), vw, vld1q_f64(r_yd + h)));
                            vst1q_f64(sGG + h, vfmaq_f64(vld1q_f64(sGG + h), vw, vld1q_f64(r_xd2 + h)));
                            vst1q_f64(sGE + h, vfmaq_f64(vld1q_f64(sGE + h), vw, vld1q_f64(r_xdy + h)));
                        }
                    }
                    double pk = 0.0, op = 0.0;
                    for (int h = 0; h < 24; ++h) {
                        double den = sGG[h] - (sG[h] * sG[h]) * inv_deff;
                        double sc = sGG[h] > 1.0 ? sGG[h] : 1.0;
                        double bstar = (den > DEGEN_TOL * sc)
                                           ? ((sGE[h] - (sG[h] * sE[h]) * inv_deff) / den)
                                           : beta_fd[h];
                        boot_beta[(uint64_t)h * B + b] = bstar;
                        if (h >= 16 && h <= 20) pk += bstar;
                        if (h <= 5) op += bstar;
                    }
                    boot_diff[b] = pk * 0.2 - op / 6.0;
                }

                for (int h = 0; h < 24; ++h) {
                    double *col = boot_beta + (uint64_t)h * B;
                    heapsort_f64(col, B);
                    double mean_b = 0.0;
                    for (uint64_t b = 0; b < B; ++b) mean_b += col[b];
                    mean_b /= (double)B;
                    double ss = 0.0;
                    for (uint64_t b = 0; b < B; ++b) {
                        double df = col[b] - mean_b;
                        ss += df * df;
                    }
                    out_boot_se[h] = (B > 1) ? sqrt(ss / (double)(B - 1ULL)) : 0.0;
                    out_boot_lo[h] = col[idx_lo];
                    out_boot_hi[h] = col[idx_hi];
                }

                heapsort_f64(boot_diff, B);
                double mean_d = 0.0;
                for (uint64_t b = 0; b < B; ++b) mean_d += boot_diff[b];
                mean_d /= (double)B;
                double ssd = 0.0;
                for (uint64_t b = 0; b < B; ++b) {
                    double df = boot_diff[b] - mean_d;
                    ssd += df * df;
                }
                diff_se = (B > 1) ? sqrt(ssd / (double)(B - 1ULL)) : 0.0;
                diff_lo = boot_diff[idx_lo];
                diff_hi = boot_diff[idx_hi];
            }

            out_scalars[0] = beta_fd_pool;
            out_scalars[1] = se_fd_pool_nw;
            out_scalars[2] = beta_fe_pool;
            out_scalars[3] = se_fe_pool_nw;
            out_scalars[4] = peak_mean;
            out_scalars[5] = offpeak_mean;
            out_scalars[6] = peak_diff;
            out_scalars[7] = diff_se;
            out_scalars[8] = diff_lo;
            out_scalars[9] = diff_hi;
        }
    }

    uint64_t t1 = read_cntvct();
    uint64_t elapsed_ns = ticks_to_ns(t1 - t0, freq);

    uint64_t *ohdr = (uint64_t *)out_buf;
    ohdr[0] = MEF_OUT_MAGIC;
    ohdr[1] = R;
    ohdr[2] = P;
    ohdr[3] = D;
    ohdr[4] = L;
    ohdr[5] = W_days;
    ohdr[6] = B;
    ohdr[7] = N_win;
    ohdr[8] = t0;
    ohdr[9] = t1;
    ohdr[10] = freq;
    ohdr[11] = elapsed_ns;

    int fd_out = open(out_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd_out < 0) return 4;
    if (write_all(fd_out, out_buf, out_size) != 0) {
        close(fd_out);
        return 5;
    }
    close(fd_out);
    munmap(in_map, in_size);
    return 0;
}
