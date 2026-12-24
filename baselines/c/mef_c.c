/* Matched Scalar-C Baseline for mef-silicon (no SIMD/auto-vectorization).
 * Compiled with: clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror
 *
 * Implements the exact same algorithm, SplitMix64 day-block bootstrap with single-day
 * draw rejection, Newey-West HAC, O(1) prefix-sum rolling windows, private immutable input
 * buffering, TOCTOU-safe output aliasing check (fstat before ftruncate), post-compute
 * finiteness guard, and CNTVCT_EL0 timing boundaries as dist/mef_arm64 and mef_c_simd.c.
 */

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define MEF_IN_MAGIC      0x4D454653494C3031ULL
#define MEF_OUT_MAGIC     0x4D45464F55543031ULL
#define DEGEN_TOL         1e-12
#define OUT_HEADER_BYTES  112ULL
#define MAX_INPUT_BYTES   (512ULL * 1024ULL * 1024ULL)
#define MAX_BOOT_RETRIES  1024ULL

static inline uint64_t read_cntfrq(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ __volatile__("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
#else
    return 1000000000ULL;
#endif
}

static inline uint64_t read_cntvct(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ __volatile__("isb\n\tmrs %0, cntvct_el0" : "=r"(v));
    return v;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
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

static int read_all(int fd, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    size_t rem = len;
    while (rem > 0) {
        ssize_t r = read(fd, p, rem);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return -1;
        }
        p += (size_t)r;
        rem -= (size_t)r;
    }
    return 0;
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
    if ((uint64_t)st_in.st_size > MAX_INPUT_BYTES) {
        close(fd_in);
        return 3;
    }
    size_t in_size = (size_t)st_in.st_size;

    /* Fast pre-compute aliasing guard; re-verified via fstat on open output fd before ftruncate */
    if (strcmp(in_path, out_path) == 0) {
        close(fd_in);
        return 4;
    }
    struct stat st_out_pre;
    if (stat(out_path, &st_out_pre) == 0) {
        if (st_out_pre.st_dev == st_in.st_dev && st_out_pre.st_ino == st_in.st_ino) {
            close(fd_in);
            return 4;
        }
    }

    /* Copy full input into private heap memory before validation (eliminates mutable-mmap races & SIGBUS) */
    uint8_t *in_buf = (uint8_t *)malloc(in_size);
    if (!in_buf) {
        close(fd_in);
        return 6;
    }
    if (read_all(fd_in, in_buf, in_size) != 0) {
        free(in_buf);
        close(fd_in);
        return 2;
    }
    close(fd_in);

    const uint64_t *hdr = (const uint64_t *)in_buf;
    uint64_t magic = hdr[0];
    uint64_t R = hdr[1];
    uint64_t P = hdr[2];
    uint64_t D = hdr[3];
    uint64_t L = hdr[4];
    uint64_t W_days = hdr[5];
    uint64_t B = hdr[6];
    uint64_t seed = hdr[7];

    if (magic != MEF_IN_MAGIC || R < 1 || R > 64 || P < 1 || P > 8 || D < 4 || D > 4000 || B > 20000) {
        free(in_buf);
        return 3;
    }
    uint64_t T = 24ULL * D;
    uint64_t D_eff = D - 1ULL;
    uint64_t T_fd = 24ULL * D_eff;
    if (L >= T_fd) {
        free(in_buf);
        return 3;
    }
    if (W_days != 0 && (W_days < 2 || W_days > D_eff)) {
        free(in_buf);
        return 3;
    }
    uint64_t expected_size = 64ULL + 8ULL * D + 8ULL * R * T + 8ULL * R * P * T;
    if (expected_size != (uint64_t)in_size) {
        free(in_buf);
        return 3;
    }

    const uint64_t *month_of_day = (const uint64_t *)(in_buf + 64ULL);
    for (uint64_t d = 0; d < D; ++d) {
        if (month_of_day[d] >= 12ULL) {
            free(in_buf);
            return 3;
        }
    }

    const double *G_all = (const double *)(in_buf + 64ULL + 8ULL * D);
    const double *E_all = G_all + R * T;

    /* Strict IEEE-754 finiteness validation rejecting BOTH NaN and +/-Inf */
    uint64_t total_floats = R * T + R * P * T;
    for (uint64_t i = 0; i < total_floats; ++i) {
        if (!is_strictly_finite_f64(G_all[i])) {
            free(in_buf);
            return 11;
        }
    }

    uint64_t N_win = (W_days > 0) ? (D_eff - W_days + 1ULL) : 0ULL;
    uint64_t per_rp_doubles = 7ULL * 24ULL + 10ULL + N_win * 24ULL;
    size_t out_size = (size_t)(OUT_HEADER_BYTES + 8ULL * R * P * per_rp_doubles);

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
        free(in_buf);
        return 6;
    }

    uint64_t month_cnt[12];
    memset(month_cnt, 0, sizeof(month_cnt));
    for (uint64_t d = 0; d < D; ++d) month_cnt[month_of_day[d]]++;

    double inv_deff = 1.0 / (double)D_eff;
    double inv_lp1 = 1.0 / (double)(L + 1ULL);
    double inv_w = (W_days > 0) ? (1.0 / (double)W_days) : 0.0;
    uint64_t idx_lo = (B > 0) ? (25ULL * (B - 1ULL)) / 1000ULL : 0ULL;
    uint64_t idx_hi = (B > 0) ? (975ULL * (B - 1ULL)) / 1000ULL : 0ULL;
    uint64_t boot_resampled_draws = 0;
    uint64_t boot_degen_hours = 0;

    uint64_t freq = read_cntfrq();
    uint64_t t0 = read_cntvct();

    double *out_cursor = (double *)(out_buf + OUT_HEADER_BYTES);

    for (uint64_t r = 0; r < R; ++r) {
        const double *g = G_all + r * T;

        /* First differences on days d=0..D_eff-1 */
        for (uint64_t i = 0; i < T_fd; ++i) {
            dg[i] = g[24ULL + i] - g[23ULL + i];
        }

        double mean_dg[24], sxx_fd[24], scale_fd[24];
        for (int h = 0; h < 24; ++h) {
            mean_dg[h] = 0.0;
            sxx_fd[h] = 0.0;
            scale_fd[h] = 0.0;
        }
        for (uint64_t d = 0; d < D_eff; ++d) {
            const double *row = dg + d * 24ULL;
            for (int h = 0; h < 24; ++h) {
                mean_dg[h] += row[h];
                scale_fd[h] += row[h] * row[h];
            }
        }
        for (int h = 0; h < 24; ++h) mean_dg[h] *= inv_deff;

        for (uint64_t d = 0; d < D_eff; ++d) {
            const double *r_dg = dg + d * 24ULL;
            double *r_xd = xd + d * 24ULL;
            double *r_xd2 = xd2 + d * 24ULL;
            for (int h = 0; h < 24; ++h) {
                double v = r_dg[h] - mean_dg[h];
                r_xd[h] = v;
                double v2 = v * v;
                r_xd2[h] = v2;
                sxx_fd[h] += v2;
            }
        }
        double sxx_fd_pool = 0.0;
        for (int h = 0; h < 24; ++h) {
            double sc = scale_fd[h] > 1.0 ? scale_fd[h] : 1.0;
            if (!is_strictly_finite_f64(sxx_fd[h]) || !is_strictly_finite_f64(sc) ||
                sxx_fd[h] <= DEGEN_TOL * sc) {
                return 12;
            }
            sxx_fd_pool += sxx_fd[h];
        }

        /* Hour x Month FE demeaning of G */
        double mean_g_mh[12][24];
        memset(mean_g_mh, 0, sizeof(mean_g_mh));
        double scale_fe[24], sxx_fe[24];
        for (int h = 0; h < 24; ++h) {
            scale_fe[h] = 0.0;
            sxx_fe[h] = 0.0;
        }
        for (uint64_t d = 0; d < D; ++d) {
            uint64_t m = month_of_day[d];
            const double *row = g + d * 24ULL;
            for (int h = 0; h < 24; ++h) {
                mean_g_mh[m][h] += row[h];
                scale_fe[h] += row[h] * row[h];
            }
        }
        for (int m = 0; m < 12; ++m) {
            if (month_cnt[m] > 0) {
                double inv_m = 1.0 / (double)month_cnt[m];
                for (int h = 0; h < 24; ++h) mean_g_mh[m][h] *= inv_m;
            }
        }
        for (uint64_t d = 0; d < D; ++d) {
            uint64_t m = month_of_day[d];
            const double *row = g + d * 24ULL;
            double *r_xg = xg + d * 24ULL;
            for (int h = 0; h < 24; ++h) {
                double v = row[h] - mean_g_mh[m][h];
                r_xg[h] = v;
                sxx_fe[h] += v * v;
            }
        }
        double sxx_fe_pool = 0.0;
        for (int h = 0; h < 24; ++h) {
            double sc = scale_fe[h] > 1.0 ? scale_fe[h] : 1.0;
            if (!is_strictly_finite_f64(sxx_fe[h]) || !is_strictly_finite_f64(sc) ||
                sxx_fe[h] <= DEGEN_TOL * sc) {
                return 12;
            }
            sxx_fe_pool += sxx_fe[h];
        }

        for (uint64_t p = 0; p < P; ++p) {
            const double *e = E_all + (r * P + p) * T;

            /* 1. FD Hourly & Pooled MEF + NW HAC */
            double mean_de[24], sxy_fd[24];
            for (int h = 0; h < 24; ++h) {
                mean_de[h] = 0.0;
                sxy_fd[h] = 0.0;
            }
            for (uint64_t i = 0; i < T_fd; ++i) {
                double dv = e[24ULL + i] - e[23ULL + i];
                yd[i] = dv;
                mean_de[i % 24ULL] += dv;
            }
            for (int h = 0; h < 24; ++h) mean_de[h] *= inv_deff;

            for (uint64_t d = 0; d < D_eff; ++d) {
                const double *r_xd = xd + d * 24ULL;
                double *r_yd = yd + d * 24ULL;
                double *r_xdy = xdy + d * 24ULL;
                for (int h = 0; h < 24; ++h) {
                    double v = r_yd[h] - mean_de[h];
                    r_yd[h] = v;
                    double xy = r_xd[h] * v;
                    r_xdy[h] = xy;
                    sxy_fd[h] += xy;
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
            for (int h = 0; h < 24; ++h) meat_fd_h[h] = 0.0;
            for (uint64_t d = 0; d < D_eff; ++d) {
                const double *r_xd = xd + d * 24ULL;
                const double *r_yd = yd + d * 24ULL;
                double *r_sc = scores_fd + d * 24ULL;
                for (int h = 0; h < 24; ++h) {
                    double u = r_yd[h] - beta_fd[h] * r_xd[h];
                    double s = r_xd[h] * u;
                    r_sc[h] = s;
                    meat_fd_h[h] += s * s;
                }
            }
            uint64_t max_k_fd = L / 24ULL;
            if (max_k_fd >= D_eff) max_k_fd = D_eff - 1ULL;
            for (uint64_t k = 1; k <= max_k_fd; ++k) {
                double w = 2.0 * (1.0 - (double)(24ULL * k) * inv_lp1);
                for (uint64_t d = k; d < D_eff; ++d) {
                    const double *s_cur = scores_fd + d * 24ULL;
                    const double *s_lag = scores_fd + (d - k) * 24ULL;
                    for (int h = 0; h < 24; ++h) {
                        meat_fd_h[h] += w * s_cur[h] * s_lag[h];
                    }
                }
            }
            for (int h = 0; h < 24; ++h) {
                double mv = meat_fd_h[h] > 0.0 ? meat_fd_h[h] : 0.0;
                se_fd_nw[h] = sqrt(mv) / sxx_fd[h];
            }

            /* Pooled FD all-lag NW HAC */
            double meat_fd_pool = 0.0;
            for (uint64_t i = 0; i < T_fd; ++i) {
                double z = xd[i] * (yd[i] - beta_fd_pool * xd[i]);
                z_pool[i] = z;
                meat_fd_pool += z * z;
            }
            uint64_t max_l_fd = (L < T_fd) ? L : (T_fd - 1ULL);
            for (uint64_t lag = 1; lag <= max_l_fd; ++lag) {
                double w = 2.0 * (1.0 - (double)lag * inv_lp1);
                double dot = 0.0;
                for (uint64_t i = lag; i < T_fd; ++i) {
                    dot += z_pool[i] * z_pool[i - lag];
                }
                meat_fd_pool += w * dot;
            }
            double se_fd_pool_nw = sqrt(meat_fd_pool > 0.0 ? meat_fd_pool : 0.0) / sxx_fd_pool;

            /* 2. Hour x Month FE Levels MEF + NW HAC */
            double mean_e_mh[12][24];
            memset(mean_e_mh, 0, sizeof(mean_e_mh));
            for (uint64_t d = 0; d < D; ++d) {
                uint64_t m = month_of_day[d];
                const double *row = e + d * 24ULL;
                for (int h = 0; h < 24; ++h) mean_e_mh[m][h] += row[h];
            }
            for (int m = 0; m < 12; ++m) {
                if (month_cnt[m] > 0) {
                    double inv_m = 1.0 / (double)month_cnt[m];
                    for (int h = 0; h < 24; ++h) mean_e_mh[m][h] *= inv_m;
                }
            }
            double sxy_fe[24];
            for (int h = 0; h < 24; ++h) sxy_fe[h] = 0.0;
            for (uint64_t d = 0; d < D; ++d) {
                uint64_t m = month_of_day[d];
                const double *row = e + d * 24ULL;
                const double *r_xg = xg + d * 24ULL;
                double *r_ye = ye + d * 24ULL;
                for (int h = 0; h < 24; ++h) {
                    double v = row[h] - mean_e_mh[m][h];
                    r_ye[h] = v;
                    sxy_fe[h] += r_xg[h] * v;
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
            for (int h = 0; h < 24; ++h) meat_fe_h[h] = 0.0;
            for (uint64_t d = 0; d < D; ++d) {
                const double *r_xg = xg + d * 24ULL;
                const double *r_ye = ye + d * 24ULL;
                double *r_sc = scores_fe + d * 24ULL;
                for (int h = 0; h < 24; ++h) {
                    double u = r_ye[h] - beta_fe[h] * r_xg[h];
                    double s = r_xg[h] * u;
                    r_sc[h] = s;
                    meat_fe_h[h] += s * s;
                }
            }
            uint64_t max_k_fe = L / 24ULL;
            if (max_k_fe >= D) max_k_fe = D - 1ULL;
            for (uint64_t k = 1; k <= max_k_fe; ++k) {
                double w = 2.0 * (1.0 - (double)(24ULL * k) * inv_lp1);
                for (uint64_t d = k; d < D; ++d) {
                    const double *s_cur = scores_fe + d * 24ULL;
                    const double *s_lag = scores_fe + (d - k) * 24ULL;
                    for (int h = 0; h < 24; ++h) {
                        meat_fe_h[h] += w * s_cur[h] * s_lag[h];
                    }
                }
            }
            for (int h = 0; h < 24; ++h) {
                double mv = meat_fe_h[h] > 0.0 ? meat_fe_h[h] : 0.0;
                se_fe_nw[h] = sqrt(mv) / sxx_fe[h];
            }

            double meat_fe_pool = 0.0;
            for (uint64_t i = 0; i < T; ++i) {
                double z = xg[i] * (ye[i] - beta_fe_pool * xg[i]);
                z_pool[i] = z;
                meat_fe_pool += z * z;
            }
            uint64_t max_l_fe = (L < T) ? L : (T - 1ULL);
            for (uint64_t lag = 1; lag <= max_l_fe; ++lag) {
                double w = 2.0 * (1.0 - (double)lag * inv_lp1);
                double dot = 0.0;
                for (uint64_t i = lag; i < T; ++i) {
                    dot += z_pool[i] * z_pool[i - lag];
                }
                meat_fe_pool += w * dot;
            }
            double se_fe_pool_nw = sqrt(meat_fe_pool > 0.0 ? meat_fe_pool : 0.0) / sxx_fe_pool;

            /* 3. Rolling-window MEF via O(1) prefix sums */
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
                for (int h = 0; h < 24; ++h) {
                    px[h] = 0.0; py[h] = 0.0; pxx[h] = 0.0; pxy[h] = 0.0;
                }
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
                    for (int h = 0; h < 24; ++h) {
                        px1[h] = px0[h] + r_xd[h];
                        py1[h] = py0[h] + r_yd[h];
                        pxx1[h] = pxx0[h] + r_xd2[h];
                        pxy1[h] = pxy0[h] + r_xdy[h];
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
                    for (int h = 0; h < 24; ++h) {
                        double sx = px_hi[h] - px_lo[h];
                        double sy = py_hi[h] - py_lo[h];
                        double raw_xx = pxx_hi[h] - pxx_lo[h];
                        double raw_xy = pxy_hi[h] - pxy_lo[h];
                        double den = raw_xx - (sx * sx) * inv_w;
                        double sc = raw_xx > 1.0 ? raw_xx : 1.0;
                        if (!is_strictly_finite_f64(den) || !is_strictly_finite_f64(sc) ||
                            den <= DEGEN_TOL * sc) {
                            return 12;
                        }
                        double num = raw_xy - (sx * sy) * inv_w;
                        dst[h] = num / den;
                    }
                }
            }

            /* 4. Day-Level 24-Hour Block Bootstrap (rejecting single-day draws) */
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
                    uint64_t retries = 0;
                    for (;;) {
                        uint64_t last_idx = 0;
                        for (uint64_t k = 0; k < D_eff; ++k) {
                            last_idx = splitmix64_next(&state) % D_eff;
                            day_w[last_idx]++;
                        }
                        if ((uint64_t)day_w[last_idx] == D_eff) {
                            day_w[last_idx] = 0;
                            boot_resampled_draws++;
                            retries++;
                            if (retries >= MAX_BOOT_RETRIES) return 12;
                            continue;
                        }
                        break;
                    }
                    double sG[24], sE[24], sGG[24], sGE[24];
                    for (int h = 0; h < 24; ++h) {
                        sG[h] = 0.0; sE[h] = 0.0; sGG[h] = 0.0; sGE[h] = 0.0;
                    }
                    for (uint64_t d = 0; d < D_eff; ++d) {
                        uint32_t wc = day_w[d];
                        if (wc == 0) continue;
                        double w = (double)wc;
                        const double *r_xd = xd + d * 24ULL;
                        const double *r_yd = yd + d * 24ULL;
                        const double *r_xd2 = xd2 + d * 24ULL;
                        const double *r_xdy = xdy + d * 24ULL;
                        for (int h = 0; h < 24; ++h) {
                            sG[h] += w * r_xd[h];
                            sE[h] += w * r_yd[h];
                            sGG[h] += w * r_xd2[h];
                            sGE[h] += w * r_xdy[h];
                        }
                    }
                    double pk = 0.0, op = 0.0;
                    for (int h = 0; h < 24; ++h) {
                        double den = sGG[h] - (sG[h] * sG[h]) * inv_deff;
                        double sc = sGG[h] > 1.0 ? sGG[h] : 1.0;
                        double bstar;
                        if (den > DEGEN_TOL * sc) {
                            bstar = (sGE[h] - (sG[h] * sE[h]) * inv_deff) / den;
                        } else {
                            bstar = beta_fd[h];
                            boot_degen_hours++;
                        }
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
    ohdr[12] = boot_resampled_draws;
    ohdr[13] = boot_degen_hours;

    /* Strict post-compute finiteness guard across ALL output doubles (NaN / +/-Inf -> exit 12) */
    const double *out_doubles = (const double *)(out_buf + OUT_HEADER_BYTES);
    uint64_t n_out_doubles = (uint64_t)(out_size - OUT_HEADER_BYTES) / 8ULL;
    for (uint64_t i = 0; i < n_out_doubles; ++i) {
        if (!is_strictly_finite_f64(out_doubles[i])) {
            free(in_buf);
            return 12;
        }
    }

    /* TOCTOU-safe output writer: open WITHOUT O_TRUNC, fstat alias check, ftruncate(0), write */
    int fd_out = open(out_path, O_WRONLY | O_CREAT, 0644);
    if (fd_out < 0) {
        free(in_buf);
        return 4;
    }
    struct stat st_out;
    if (fstat(fd_out, &st_out) != 0 ||
        (st_out.st_dev == st_in.st_dev && st_out.st_ino == st_in.st_ino)) {
        close(fd_out);
        free(in_buf);
        return 4;
    }
    if (ftruncate(fd_out, 0) != 0) {
        close(fd_out);
        free(in_buf);
        return 5;
    }
    if (write_all(fd_out, out_buf, out_size) != 0) {
        close(fd_out);
        free(in_buf);
        return 5;
    }
    close(fd_out);
    free(in_buf);
    return 0;
}
