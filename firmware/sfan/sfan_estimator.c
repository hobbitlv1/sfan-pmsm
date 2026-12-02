/* sfan_estimator.c -- the SFAN v3d estimator outside the network cell (see sfan_estimator.h).
 *
 * Every expression follows the operation order of the Python reference (thermal.export.sfan_export.front_end,
 * M55Reference, thermal.data.features.derived_channels), so that the double build reproduces it up to the
 * rounding of the math library and of the summation order of the two readout dot products.
 */
#include <math.h>

#include "sfan_cell.h"
#include "sfan_estimator.h"

/* Literals, constants and math calls in the precision of sfan_real_t. RL(1.5) is 1.5 or 1.5f; RC(c) promotes a
 * float constant of the header (double build) or keeps it (float build). */
#ifdef SFAN_REAL_FLOAT
#define RL(x) (x##f)
#define R_EXP expf
#define R_EXPM1 expm1f
#define R_SQRT sqrtf
#define R_FABS fabsf
#else
#define RL(x) (x)
#define R_EXP exp
#define R_EXPM1 expm1
#define R_SQRT sqrt
#define R_FABS fabs
#endif
#define RC(c) ((sfan_real_t)(c))
#define R_PI RL(3.14159265358979323846)

/* compile-time checks of the dimensions this code assumes (C99: a negative array size stops the build) */
#define SFAN_STATIC_ASSERT(name, cond) typedef char sfan_static_assert_##name[(cond) ? 1 : -1]
SFAN_STATIC_ASSERT(n_phi, SFAN_N_PHI == 14);
SFAN_STATIC_ASSERT(k, SFAN_K == 8);
SFAN_STATIC_ASSERT(j, SFAN_J == 6);
SFAN_STATIC_ASSERT(n_learned, SFAN_N_LEARNED == SFAN_J - 1);
SFAN_STATIC_ASSERT(n_out, SFAN_N_OUT == 4);
SFAN_STATIC_ASSERT(n_corr, SFAN_N_CORR == SFAN_N_OUT + 1);
SFAN_STATIC_ASSERT(n_tokens, SFAN_N_TOKENS == SFAN_K * (SFAN_J + 1));
SFAN_STATIC_ASSERT(n_state, SFAN_N_STATE == 73);
SFAN_STATIC_ASSERT(off_s, SFAN_OFF_S == 0);
SFAN_STATIC_ASSERT(off_b, SFAN_OFF_B == SFAN_OFF_S + SFAN_K * SFAN_J);
SFAN_STATIC_ASSERT(off_cbar, SFAN_OFF_CBAR == SFAN_OFF_B + SFAN_K);
SFAN_STATIC_ASSERT(off_u_prev, SFAN_OFF_U_PREV == SFAN_OFF_CBAR + SFAN_N_CORR);
SFAN_STATIC_ASSERT(off_c_prev, SFAN_OFF_C_PREV == SFAN_OFF_U_PREV + SFAN_J + 1);
SFAN_STATIC_ASSERT(state_end, SFAN_N_STATE == SFAN_OFF_C_PREV + SFAN_N_CORR);
SFAN_STATIC_ASSERT(copper, SFAN_COPPER_PHI_INDEX == 5);
SFAN_STATIC_ASSERT(margin_row, SFAN_MARGIN_ROW == SFAN_N_OUT);
SFAN_STATIC_ASSERT(point_rows, SFAN_POINT_ROWS_LEN == SFAN_N_OUT);
SFAN_STATIC_ASSERT(log_tau0, SFAN_LOG_TAU0_LEN == SFAN_K);
SFAN_STATIC_ASSERT(pi_dims, SFAN_PI_DIM0 == SFAN_N_OUT && SFAN_PI_DIM1 == SFAN_K);
SFAN_STATIC_ASSERT(r_dims, SFAN_R_DIM0 == SFAN_N_OUT && SFAN_R_DIM1 == SFAN_K && SFAN_R_DIM2 == SFAN_J);
SFAN_STATIC_ASSERT(phi_scale, SFAN_PHI_SCALE_LEN == SFAN_N_PHI);
SFAN_STATIC_ASSERT(raw_order, SFAN_RAW_COOLANT == 5 && SFAN_RAW_AMBIENT == 6 && SFAN_N_RAW == 7);

/* boundary temperature T_b = T_c + sigma_eta (T_a - T_c) */
static sfan_real_t boundary(sfan_real_t tc, sfan_real_t ta)
{
    return tc + RC(SFAN_SIGMA_ETA) * (ta - tc);
}

void sfan_init_cold(sfan_state_t *st)
{
    int i;
    for (i = 0; i < SFAN_N_STATE; ++i) {
        st->x[i] = RL(0.0);
    }
    st->slew[0] = RL(0.0);
    st->slew[1] = RL(0.0);
    st->slew_valid = 0u;
    st->pending = SFAN_PENDING_COLD;
}

void sfan_init_from_state(sfan_state_t *st, const sfan_real_t x[SFAN_N_STATE], int pending,
                          const sfan_real_t slew[2], int slew_valid)
{
    int i;
    for (i = 0; i < SFAN_N_STATE; ++i) {
        st->x[i] = x[i];
    }
    st->pending = pending ? SFAN_PENDING_VALID : SFAN_PENDING_NONE;
    if (slew != 0 && slew_valid) {
        st->slew[0] = slew[0];
        st->slew[1] = slew[1];
        st->slew_valid = 1u;
    } else {
        st->slew[0] = RL(0.0);
        st->slew[1] = RL(0.0);
        st->slew_valid = 0u;
    }
}

void sfan_front_end(sfan_state_t *st, const float raw[SFAN_N_RAW], float phi[SFAN_N_PHI], sfan_real_t *tc,
                    sfan_real_t *ta)
{
    const sfan_real_t m = RC(SFAN_DEGLITCH_SLEW_K);
    const sfan_real_t u_d = (sfan_real_t)raw[0];
    const sfan_real_t u_q = (sfan_real_t)raw[1];
    const sfan_real_t i_d = (sfan_real_t)raw[2];
    const sfan_real_t i_q = (sfan_real_t)raw[3];
    const sfan_real_t n = (sfan_real_t)raw[4];
    sfan_real_t f[SFAN_N_PHI];
    sfan_real_t i_s2, u_s2, u_s, w, w0, den;
    int c;

    /* slew limiter (features.slew_limit): d = x - y; clip d to [-m, m]; y += d; y_-1 = x_0 */
    if (!st->slew_valid) {
        st->slew[0] = (sfan_real_t)raw[SFAN_RAW_COOLANT];
        st->slew[1] = (sfan_real_t)raw[SFAN_RAW_AMBIENT];
        st->slew_valid = 1u;
    }
    for (c = 0; c < 2; ++c) {
        sfan_real_t d = (sfan_real_t)raw[SFAN_RAW_COOLANT + c] - st->slew[c];
        if (d > m) {
            d = m;
        } else if (d < -m) {
            d = -m;
        }
        st->slew[c] = st->slew[c] + d;
    }

    /* derived channels (features.derived_channels, flux_proxy), in PHI_NAMES order */
    i_s2 = i_d * i_d + i_q * i_q;
    u_s2 = u_d * u_d + u_q * u_q;
    u_s = R_SQRT(u_s2);
    w = RL(2.0) * R_PI * n / RL(60.0);
    w0 = RL(2.0) * R_PI * RC(SFAN_OMEGA0_RPM) / RL(60.0);
    den = w * w + w0 * w0;
    f[0] = i_d;
    f[1] = i_q;
    f[2] = u_d;
    f[3] = u_q;
    f[4] = n;
    f[5] = i_s2;
    f[6] = u_s2;
    f[7] = n * n;
    f[8] = R_FABS(n) * u_s;
    f[9] = RL(1.5) * (u_d * i_d + u_q * i_q);
    f[10] = u_q * w / den;
    f[11] = u_d * w / den;
    f[12] = st->slew[0];
    f[13] = st->slew[1];
    for (c = 0; c < SFAN_N_PHI; ++c) {
        phi[c] = (float)(f[c] / RC(SFAN_PHI_SCALE[c]));
    }

    if (st->pending == SFAN_PENDING_COLD) {
        const sfan_real_t tb = boundary(st->slew[0], st->slew[1]);
        int k;
        for (k = 0; k < SFAN_K; ++k) {
            st->x[SFAN_OFF_B + k] = tb;
        }
        st->pending = SFAN_PENDING_NONE;
    }
    *tc = st->slew[0];
    *ta = st->slew[1];
}

void sfan_tokens(const sfan_state_t *st, sfan_real_t tc, float tok[SFAN_N_TOKENS])
{
    const sfan_real_t scale = RC(SFAN_TOKEN_TEMP_SCALE_K);
    int k, j;
    for (k = 0; k < SFAN_K; ++k) {
        for (j = 0; j < SFAN_J; ++j) {
            tok[k * (SFAN_J + 1) + j] = (float)st->x[SFAN_OFF_S + k * SFAN_J + j];
        }
        tok[k * (SFAN_J + 1) + SFAN_J] = (float)((st->x[SFAN_OFF_B + k] - tc) / scale);
    }
}

void sfan_poles(const float g[SFAN_K], sfan_real_t k[SFAN_K])
{
    int i;
    for (i = 0; i < SFAN_K; ++i) {
        const sfan_real_t e = RC(SFAN_LOG_TAU0[i]) + RC(SFAN_BETA) * (sfan_real_t)g[i];
        const sfan_real_t log_a = -RC(SFAN_TS_S) * R_EXP(-e);
        k[i] = -R_EXPM1(log_a);
    }
}

void sfan_update(sfan_state_t *st, float phi_cu, const float P[SFAN_N_LEARNED], const float rho[SFAN_N_OUT],
                 const float mu[1], const sfan_real_t k[SFAN_K], sfan_real_t tc, sfan_real_t ta)
{
    sfan_real_t u_t[SFAN_J + 1], c_t[SFAN_N_CORR], u_in[SFAN_J + 1], c_in[SFAN_N_CORR];
    sfan_real_t *x = st->x;
    int i, kk, j, use_pending;

    u_t[0] = (sfan_real_t)phi_cu;
    for (j = 1; j < SFAN_J; ++j) {
        u_t[j] = (sfan_real_t)P[j - 1];
    }
    u_t[SFAN_J] = boundary(tc, ta);
    for (i = 0; i < SFAN_N_OUT; ++i) {
        c_t[i] = RC(SFAN_R_MAX_K) * (sfan_real_t)rho[i];
    }
    c_t[SFAN_N_OUT] = RC(SFAN_MARGIN_MAX_K) * (sfan_real_t)mu[0];

#if defined(SFAN_TEST_MUTANT) && SFAN_TEST_MUTANT == 1
    use_pending = 0; /* test mutant only: the delayed injection removed (present inputs always) */
#else
    use_pending = (st->pending == SFAN_PENDING_VALID);
#endif
    for (j = 0; j <= SFAN_J; ++j) {
        u_in[j] = use_pending ? x[SFAN_OFF_U_PREV + j] : u_t[j];
    }
    for (i = 0; i < SFAN_N_CORR; ++i) {
        c_in[i] = use_pending ? x[SFAN_OFF_C_PREV + i] : c_t[i];
    }

    for (kk = 0; kk < SFAN_K; ++kk) {
        sfan_real_t *s = &x[SFAN_OFF_S + kk * SFAN_J];
        for (j = 0; j < SFAN_J; ++j) {
            s[j] = s[j] + k[kk] * (u_in[j] - s[j]);
        }
        x[SFAN_OFF_B + kk] = x[SFAN_OFF_B + kk] + k[kk] * (u_in[SFAN_J] - x[SFAN_OFF_B + kk]);
    }
    for (i = 0; i < SFAN_N_CORR; ++i) {
        x[SFAN_OFF_CBAR + i] = x[SFAN_OFF_CBAR + i] + RC(SFAN_K_R) * (c_in[i] - x[SFAN_OFF_CBAR + i]);
    }
    for (j = 0; j <= SFAN_J; ++j) {
        x[SFAN_OFF_U_PREV + j] = u_t[j];
    }
    for (i = 0; i < SFAN_N_CORR; ++i) {
        x[SFAN_OFF_C_PREV + i] = c_t[i];
    }
    st->pending = SFAN_PENDING_VALID;
}

void sfan_readout(const sfan_state_t *st, sfan_real_t y[SFAN_N_OUT], sfan_real_t *margin)
{
    const sfan_real_t *x = st->x;
    int o, i;
    for (o = 0; o < SFAN_N_OUT; ++o) {
        sfan_real_t yb = RL(0.0);
        sfan_real_t ys = RL(0.0);
        for (i = 0; i < SFAN_K; ++i) {
            yb = yb + RC(SFAN_PI[o * SFAN_K + i]) * x[SFAN_OFF_B + i];
        }
        for (i = 0; i < SFAN_K * SFAN_J; ++i) {
            ys = ys + RC(SFAN_R[o * SFAN_K * SFAN_J + i]) * x[SFAN_OFF_S + i];
        }
        y[o] = yb + ys + x[SFAN_OFF_CBAR + SFAN_POINT_ROWS[o]];
    }
    *margin = x[SFAN_OFF_CBAR + SFAN_MARGIN_ROW];
}

void sfan_step(sfan_state_t *st, const float raw[SFAN_N_RAW], sfan_real_t y[SFAN_N_OUT], sfan_real_t *margin)
{
    float phi[SFAN_N_PHI], tok[SFAN_N_TOKENS], P[SFAN_N_LEARNED], g[SFAN_K], rho[SFAN_N_OUT], mu[1];
    sfan_real_t k[SFAN_K], tc, ta;
    sfan_front_end(st, raw, phi, &tc, &ta);
    sfan_tokens(st, tc, tok);
    sfan_cell_run(phi, tok, P, g, rho, mu);
    sfan_poles(g, k);
    sfan_update(st, phi[SFAN_COPPER_PHI_INDEX], P, rho, mu, k, tc, ta);
    sfan_readout(st, y, margin);
}
