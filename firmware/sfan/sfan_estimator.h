/* sfan_estimator.h -- the SFAN v3d estimator outside the network cell.
 *
 * C form of thermal.export.sfan_export (front_end, M55Reference): slew limiter and features (front end), state
 * tokens, scheduled poles, delayed-injection state update and Foster readout. One step every Ts = 0.5 s:
 *
 *   raw[7] -> sfan_front_end -> phi[14] (float32), T_c, T_a
 *          -> sfan_tokens     -> tok[56] (float32, from the PREVIOUS state and the present T_c)
 *          -> sfan_cell_run   -> P[5], g[8], rho[4], mu[1] (float32 network cell, sfan_cell.h)
 *          -> sfan_poles      -> k[8] = -expm1(-Ts exp(-(log_tau0 + beta g)))
 *          -> sfan_update     -> new state (73 values)
 *          -> sfan_readout    -> y[4] (pm, stator winding, stator tooth, stator yoke) in degC, margin in K
 *
 * Raw input order: u_d, u_q [V], i_d, i_q [A], motor_speed [rpm], coolant, ambient [degC].
 *
 * Arithmetic: sfan_real_t is double (the reference precision). Compiled with -DSFAN_REAL_FLOAT it is float, and
 * every operation, literal and math call of sfan_estimator.c is then single precision. The constants of the model's
 * header sfan_constants.h (model/<name>/, a byte copy of the exported *_constants.h, found through -Imodel/<name>)
 * are float values promoted to sfan_real_t, as the Python reference does. The cell works in float32 in both builds.
 *
 * No dynamic memory, no global state, no I/O. Every function takes its state explicitly.
 */
#ifndef SFAN_ESTIMATOR_H_
#define SFAN_ESTIMATOR_H_

#include <stdint.h>

#include "sfan_constants.h"

#ifdef SFAN_REAL_FLOAT
typedef float sfan_real_t;
#else
typedef double sfan_real_t;
#endif

/* raw input vector */
#define SFAN_N_RAW 7
#define SFAN_RAW_COOLANT 5
#define SFAN_RAW_AMBIENT 6

/* values of sfan_state_t.pending */
#define SFAN_PENDING_NONE 0u  /* no pending input: the next update injects the inputs of its own step */
#define SFAN_PENDING_VALID 1u /* x[u_prev], x[c_prev] hold the inputs of the previous step (delayed injection) */
#define SFAN_PENDING_COLD 2u  /* cold start armed: as NONE, and the next front end also sets every boundary state
                                 b_k to T_b = T_c + sigma_eta (T_a - T_c) of its own (first) de-glitched sample */

/* The whole state of the estimator.
 * x          flat state, layout of the constants header: s (K*J loss states, k-major) | b (K boundary states, degC)
 *            | cbar (n_corr low-passed corrections, K) | u_prev (J + 1) | c_prev (n_corr).
 * slew       last outputs of the slew limiter (coolant, ambient) in degC.
 * pending    SFAN_PENDING_NONE, _VALID or _COLD.
 * slew_valid 0: the limiter takes its state from the next sample (y_-1 = x_0); 1: slew holds that state. */
typedef struct {
    sfan_real_t x[SFAN_N_STATE];
    sfan_real_t slew[2];
    uint8_t pending;
    uint8_t slew_valid;
} sfan_state_t;

/* Cold start (M55Reference.init_cold): loss states, corrections and pending inputs 0, no pending input, limiter
 * state from the first sample; the boundary states are set inside the first step to T_b of the first de-glitched
 * sample (pending = SFAN_PENDING_COLD until then). */
void sfan_init_cold(sfan_state_t *st);

/* Start from a stored or host-computed state: x copied, pending (0 or nonzero), slew[2] copied when slew is not
 * NULL and slew_valid is nonzero (otherwise the limiter takes its state from the next sample). */
void sfan_init_from_state(sfan_state_t *st, const sfan_real_t x[SFAN_N_STATE], int pending,
                          const sfan_real_t slew[2], int slew_valid);

/* Front end: slew limiter on coolant and ambient (state in st), the 14 features and their scaling. Writes phi
 * (the float32 cell input) and the de-glitched coolant and ambient temperatures tc, ta. With pending ==
 * SFAN_PENDING_COLD it also sets the boundary states from tc, ta (cold start) and clears that mark. */
void sfan_front_end(sfan_state_t *st, const float raw[SFAN_N_RAW], float phi[SFAN_N_PHI], sfan_real_t *tc,
                    sfan_real_t *ta);

/* State tokens of the cell (float32): per pole the J loss states and (b_k - tc) / token_temp_scale_k, from the
 * present state (the state of the previous step) and the present coolant temperature tc. */
void sfan_tokens(const sfan_state_t *st, sfan_real_t tc, float tok[SFAN_N_TOKENS]);

/* Scheduled poles: k[i] = -expm1(-Ts exp(-(log_tau0[i] + beta g[i]))). */
void sfan_poles(const float g[SFAN_K], sfan_real_t k[SFAN_K]);

/* State update of one step (delayed injection): u_t = [phi_cu ; P ; T_b], c_t = [r_max rho ; M_max mu]; the
 * one-pole lags take the pending inputs of the previous step (or u_t, c_t when none is pending); then u_t, c_t
 * become the pending inputs. phi_cu is the float32 phi[SFAN_COPPER_PHI_INDEX] fed to the cell. */
void sfan_update(sfan_state_t *st, float phi_cu, const float P[SFAN_N_LEARNED], const float rho[SFAN_N_OUT],
                 const float mu[1], const sfan_real_t k[SFAN_K], sfan_real_t tc, sfan_real_t ta);

/* Foster readout: y[o] = sum_k pi[o][k] b_k + sum_kj R[o][k][j] s_kj + cbar[point_rows[o]]; margin = cbar[margin_row]
 * (the margin output is untrained in the v3d_s0 checkpoint: no upper bound may be read from it). */
void sfan_readout(const sfan_state_t *st, sfan_real_t y[SFAN_N_OUT], sfan_real_t *margin);

/* One complete step: front end, tokens, cell, poles, update, readout. */
void sfan_step(sfan_state_t *st, const float raw[SFAN_N_RAW], sfan_real_t y[SFAN_N_OUT], sfan_real_t *margin);

#endif /* SFAN_ESTIMATOR_H_ */
