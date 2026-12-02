/* sfan_cell_ref.c -- the float32 network cell of SFAN v3d in plain C (reference implementation of sfan_cell.h).
 *
 * The graph of the model's float32 ONNX cell (checked node by node by scripts/23_firmware_gen.py, which writes the
 * weights header model/<name>/sfan_cell_weights.h):
 *
 *   loss net    P   = sigmoid(W2 tanh(W1 phi + b1) + b2)                 16 hidden units, 5 outputs
 *   schedule    g   = tanh(Ws phi + bs)                                  8 outputs
 *   head        h   = tanh((Wp phi + bp) + (Wt tok + bt))                10 hidden units
 *               rho = tanh(Wr h + br),  mu = sigmoid(Wm h + bm)          4 + 1 outputs
 *
 * Every layer is y[o] = (sum_i W[o][i] x[i]) + b[o], summed in index order in float32; tanh is tanhf and the
 * sigmoid is 1 / (1 + expf(-v)). onnxruntime computes the same function with its own kernels (blocked sums,
 * approximated tanh and logistic), so the two agree to a few float32 rounding steps, not bit for bit.
 */
#include <math.h>

#include "sfan_cell.h"
#include "sfan_cell_weights.h"

#define SFAN_CELL_STATIC_ASSERT(name, cond) typedef char sfan_cell_static_assert_##name[(cond) ? 1 : -1]
SFAN_CELL_STATIC_ASSERT(loss_fc1, SFAN_CW_LOSS_FC1_IN == SFAN_N_PHI);
SFAN_CELL_STATIC_ASSERT(loss_fc2, SFAN_CW_LOSS_FC2_IN == SFAN_CW_LOSS_FC1_OUT && SFAN_CW_LOSS_FC2_OUT == SFAN_N_LEARNED);
SFAN_CELL_STATIC_ASSERT(sched, SFAN_CW_SCHED_IN == SFAN_N_PHI && SFAN_CW_SCHED_OUT == SFAN_K);
SFAN_CELL_STATIC_ASSERT(head_phi, SFAN_CW_HEAD_PHI_IN == SFAN_N_PHI);
SFAN_CELL_STATIC_ASSERT(head_tok, SFAN_CW_HEAD_TOK_IN == SFAN_N_TOKENS && SFAN_CW_HEAD_TOK_OUT == SFAN_CW_HEAD_PHI_OUT);
SFAN_CELL_STATIC_ASSERT(head_rho, SFAN_CW_HEAD_RHO_IN == SFAN_CW_HEAD_PHI_OUT && SFAN_CW_HEAD_RHO_OUT == SFAN_N_OUT);
SFAN_CELL_STATIC_ASSERT(head_mu, SFAN_CW_HEAD_MU_IN == SFAN_CW_HEAD_PHI_OUT && SFAN_CW_HEAD_MU_OUT == 1);
SFAN_CELL_STATIC_ASSERT(n_weights, SFAN_CELL_N_WEIGHTS == 1220);

/* y = W x + b, W row-major [n_out][n_in] */
static void dense(const float *x, int n_in, const float *w, const float *b, int n_out, float *y)
{
    int o, i;
    for (o = 0; o < n_out; ++o) {
        float acc = 0.0f;
        for (i = 0; i < n_in; ++i) {
            acc = acc + w[o * n_in + i] * x[i];
        }
        y[o] = acc + b[o];
    }
}

static float sigmoid(float v)
{
    return 1.0f / (1.0f + expf(-v));
}

void sfan_cell_run(const float phi[SFAN_N_PHI], const float tok[SFAN_N_TOKENS], float P[SFAN_N_LEARNED],
                   float g[SFAN_K], float rho[SFAN_N_OUT], float mu[1])
{
    float loss_hidden[SFAN_CW_LOSS_FC1_OUT];
    float head_phi[SFAN_CW_HEAD_PHI_OUT], head_tok[SFAN_CW_HEAD_TOK_OUT], head_hidden[SFAN_CW_HEAD_PHI_OUT];
    int i;

    dense(phi, SFAN_CW_LOSS_FC1_IN, SFAN_CW_LOSS_FC1_W, SFAN_CW_LOSS_FC1_B, SFAN_CW_LOSS_FC1_OUT, loss_hidden);
    for (i = 0; i < SFAN_CW_LOSS_FC1_OUT; ++i) {
        loss_hidden[i] = tanhf(loss_hidden[i]);
    }
    dense(loss_hidden, SFAN_CW_LOSS_FC2_IN, SFAN_CW_LOSS_FC2_W, SFAN_CW_LOSS_FC2_B, SFAN_CW_LOSS_FC2_OUT, P);
    for (i = 0; i < SFAN_N_LEARNED; ++i) {
        P[i] = sigmoid(P[i]);
    }

    dense(phi, SFAN_CW_SCHED_IN, SFAN_CW_SCHED_W, SFAN_CW_SCHED_B, SFAN_CW_SCHED_OUT, g);
    for (i = 0; i < SFAN_K; ++i) {
        g[i] = tanhf(g[i]);
    }

    dense(phi, SFAN_CW_HEAD_PHI_IN, SFAN_CW_HEAD_PHI_W, SFAN_CW_HEAD_PHI_B, SFAN_CW_HEAD_PHI_OUT, head_phi);
    dense(tok, SFAN_CW_HEAD_TOK_IN, SFAN_CW_HEAD_TOK_W, SFAN_CW_HEAD_TOK_B, SFAN_CW_HEAD_TOK_OUT, head_tok);
    for (i = 0; i < SFAN_CW_HEAD_PHI_OUT; ++i) {
        head_hidden[i] = tanhf(head_phi[i] + head_tok[i]);
    }
    dense(head_hidden, SFAN_CW_HEAD_RHO_IN, SFAN_CW_HEAD_RHO_W, SFAN_CW_HEAD_RHO_B, SFAN_CW_HEAD_RHO_OUT, rho);
    for (i = 0; i < SFAN_N_OUT; ++i) {
        rho[i] = tanhf(rho[i]);
    }
    dense(head_hidden, SFAN_CW_HEAD_MU_IN, SFAN_CW_HEAD_MU_W, SFAN_CW_HEAD_MU_B, SFAN_CW_HEAD_MU_OUT, mu);
    mu[0] = sigmoid(mu[0]);
}

uint32_t sfan_cell_id(void)
{
    return SFAN_CELL_WEIGHTS_CRC32;
}

const char *sfan_cell_name(void)
{
    return "plain-C float32 (sfan_cell_ref.c)";
}
