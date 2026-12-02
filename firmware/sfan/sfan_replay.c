/* sfan_replay.c -- replay server of the SFAN estimator over a byte stream (see sfan_replay.h).
 *
 * Payloads (little-endian; f32 / f64 = IEEE-754 binary32 / binary64, u8 / u16 / u32 / u64 unsigned integers):
 *
 *   INFO         request: empty
 *                reply:   u16 protocol version, u32 SFAN_FINGERPRINT, u32 cell id (sfan_cell_id(): the weights CRC-32
 *                         of the plain-C cell, 0 for another cell), u8 sizeof(sfan_real_t), u16 sizeof(sfan_state_t),
 *                         u32 __ARM_FP (0 when undefined), u32 cpu_hz, u16 maximum samples per STEP frame, then three
 *                         strings, each u8 length + ASCII bytes (at most 64): compiler version, build_id, cell name
 *   START_COLD   request: empty; sfan_init_cold                                  reply: empty
 *   START_STATE  request: 73 f64 state, u8 pending (0/1), 2 f64 slew, u8 slew_valid (0/1) = 602 bytes;
 *                sfan_init_from_state                                            reply: empty
 *   STEP         request: n samples (1..32) of 7 f32 raw signals, n = len / 28
 *                reply:   u16 n, then per step 4 f64 outputs y, f64 margin, 7 u32 counts (front end, tokens, cell,
 *                         poles, update, readout, whole step) = 2 + 68 n bytes
 *   GET_STATE    request: empty                                                  reply: as START_STATE's request
 *                (pending is 2 between START_COLD and the first step)
 *   BENCH        request: u32 m (1..100000), 7 f32 raw signals; m calls of sfan_step on that sample from the present
 *                state, no I/O in between (the state is advanced)
 *                reply:   u32 m, u64 total count (sum of the per-step differences), u32 min, u32 max per step
 *   CELL         request: 14 f32 phi, 56 f32 tokens                              reply: 5 f32 P, 8 f32 g, 4 f32 rho,
 *                1 f32 mu (sfan_cell_run; the state is not touched)
 *   UPDATE       request: 5 f32 P, 8 f32 g, 4 f32 rho, 1 f32 mu, f32 phi_cu, f64 tc, f64 ta = 92 bytes
 *                reply:   4 f64 y, f64 margin, 8 f64 poles k = 104 bytes (sfan_poles, sfan_update, sfan_readout on the
 *                present state)
 *   FRONT        request: 7 f32 raw signals                                     reply: 14 f32 phi, f64 tc, f64 ta
 *                (sfan_front_end on the present state: it advances the slew limiter and ends a cold start)
 *   error reply  u8 code (SFAN_ERR_*), u8 request command
 *
 * Counts are differences of port->cycles() taken modulo 2^32: each stage between its own pair of counter reads, the
 * whole step between a separate outer pair; critical_enter / critical_exit (when given) are held for the whole step.
 * No stdio, no floating-point formatting, no dynamic memory.
 */
#include <string.h>

#include "sfan_cell.h"
#include "sfan_replay.h"

#if defined(__ARM_FP)
#define SFAN_ARM_FP_VALUE ((uint32_t)(__ARM_FP))
#else
#define SFAN_ARM_FP_VALUE 0u
#endif

#if defined(__VERSION__)
#define SFAN_COMPILER_TEXT __VERSION__
#else
#define SFAN_COMPILER_TEXT "unknown"
#endif

#define SFAN_REPLAY_STATIC_ASSERT(name, cond) typedef char sfan_replay_static_assert_##name[(cond) ? 1 : -1]
SFAN_REPLAY_STATIC_ASSERT(float_size, sizeof(float) == 4);
SFAN_REPLAY_STATIC_ASSERT(double_size, sizeof(double) == 8);
SFAN_REPLAY_STATIC_ASSERT(state_fits_request, SFAN_STATE_BYTES <= SFAN_MAX_REQUEST_PAYLOAD);
SFAN_REPLAY_STATIC_ASSERT(state_fits_reply, SFAN_STATE_BYTES <= SFAN_MAX_REPLY_PAYLOAD);
SFAN_REPLAY_STATIC_ASSERT(info_fits_reply, 23u + 3u * (1u + SFAN_INFO_TEXT_MAX) <= SFAN_MAX_REPLY_PAYLOAD);

#define CELL_IN_BYTES ((SFAN_N_PHI + SFAN_N_TOKENS) * 4u)                   /* 280 */
#define CELL_OUT_BYTES ((SFAN_N_LEARNED + SFAN_K + SFAN_N_OUT + 1u) * 4u)    /* 72 */
#define UPDATE_IN_BYTES ((SFAN_N_LEARNED + SFAN_K + SFAN_N_OUT + 2u) * 4u + 16u) /* 92 */
#define UPDATE_OUT_BYTES ((SFAN_N_OUT + 1u + SFAN_K) * 8u)                  /* 104 */
#define FRONT_OUT_BYTES (SFAN_N_PHI * 4u + 16u)                             /* 72 */
#define BENCH_IN_BYTES (4u + SFAN_RAW_BYTES)                                /* 32 */
#define BENCH_OUT_BYTES 20u

/* ---- little-endian encoding --------------------------------------------------------------------------------- */
static void put_u16(uint8_t *p, uint16_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)(v >> 8);
}

static void put_u32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)(v >> 24);
}

static void put_u64(uint8_t *p, uint64_t v)
{
    put_u32(p, (uint32_t)(v & 0xFFFFFFFFu));
    put_u32(p + 4, (uint32_t)(v >> 32));
}

static void put_f32(uint8_t *p, float v)
{
    uint32_t u;
    memcpy(&u, &v, sizeof u);
    put_u32(p, u);
}

static void put_f64(uint8_t *p, double v)
{
    uint64_t u;
    memcpy(&u, &v, sizeof u);
    put_u64(p, u);
}

static uint32_t get_u32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t get_u64(const uint8_t *p)
{
    return (uint64_t)get_u32(p) | ((uint64_t)get_u32(p + 4) << 32);
}

static float get_f32(const uint8_t *p)
{
    uint32_t u = get_u32(p);
    float v;
    memcpy(&v, &u, sizeof v);
    return v;
}

static double get_f64(const uint8_t *p)
{
    uint64_t u = get_u64(p);
    double v;
    memcpy(&v, &u, sizeof v);
    return v;
}

/* u8 length + at most SFAN_INFO_TEXT_MAX bytes of s; returns the bytes written */
static uint32_t put_text(uint8_t *p, const char *s)
{
    uint32_t n = 0;
    if (s != 0) {
        while (n < SFAN_INFO_TEXT_MAX && s[n] != '\0') {
            p[1 + n] = (uint8_t)s[n];
            ++n;
        }
    }
    p[0] = (uint8_t)n;
    return 1u + n;
}

/* ---- frames ------------------------------------------------------------------------------------------------- */
/* CRC-16/CCITT-FALSE, bitwise */
static uint16_t crc16(uint16_t crc, const uint8_t *d, uint32_t n)
{
    uint32_t i;
    int b;
    for (i = 0; i < n; ++i) {
        crc = (uint16_t)(crc ^ (uint16_t)((uint16_t)d[i] << 8));
        for (b = 0; b < 8; ++b) {
            crc = (crc & 0x8000u) ? (uint16_t)((uint16_t)(crc << 1) ^ 0x1021u) : (uint16_t)(crc << 1);
        }
    }
    return crc;
}

/* frame the payload already written at tx + SFAN_FRAME_HEAD and send it */
static int send_frame(const sfan_replay_port_t *port, uint8_t *tx, uint8_t cmd, uint32_t len)
{
    uint16_t crc;
    tx[0] = (uint8_t)SFAN_MAGIC0;
    tx[1] = (uint8_t)SFAN_MAGIC1;
    tx[2] = cmd;
    put_u16(tx + 3, (uint16_t)len);
    crc = crc16(0xFFFFu, tx + 2, 3u + len);
    put_u16(tx + SFAN_FRAME_HEAD + len, crc);
    return port->write(port->ctx, tx, SFAN_FRAME_OVERHEAD + len);
}

static int send_error(const sfan_replay_port_t *port, uint8_t *tx, uint8_t code, uint8_t cmd)
{
    tx[SFAN_FRAME_HEAD] = code;
    tx[SFAN_FRAME_HEAD + 1u] = cmd;
    return send_frame(port, tx, (uint8_t)SFAN_CMD_ERROR, 2u);
}

/* read bytes until the two magic bytes have been seen in a row; nonzero when the stream ends */
static int sync_magic(const sfan_replay_port_t *port)
{
    uint8_t b = 0, prev = 0;
    for (;;) {
        if (port->read(port->ctx, &b, 1u) != 0) {
            return 1;
        }
        if (prev == SFAN_MAGIC0 && b == SFAN_MAGIC1) {
            return 0;
        }
        prev = b;
    }
}

/* ---- commands ----------------------------------------------------------------------------------------------- */
/* one step, each stage between its own pair of counter reads, the whole step between an outer pair */
static void timed_step(const sfan_replay_port_t *port, sfan_state_t *st, const float raw[SFAN_N_RAW],
                       sfan_real_t y[SFAN_N_OUT], sfan_real_t *margin, uint32_t cyc[SFAN_N_CYCLE_FIELDS])
{
    float phi[SFAN_N_PHI], tok[SFAN_N_TOKENS], P[SFAN_N_LEARNED], g[SFAN_K], rho[SFAN_N_OUT], mu[1];
    sfan_real_t k[SFAN_K], tc, ta;
    uint32_t t0, t1, a, b;
    if (port->critical_enter != 0) {
        port->critical_enter(port->ctx);
    }
    t0 = port->cycles(port->ctx);
    a = port->cycles(port->ctx);
    sfan_front_end(st, raw, phi, &tc, &ta);
    b = port->cycles(port->ctx);
    cyc[0] = b - a;
    a = port->cycles(port->ctx);
    sfan_tokens(st, tc, tok);
    b = port->cycles(port->ctx);
    cyc[1] = b - a;
    a = port->cycles(port->ctx);
    sfan_cell_run(phi, tok, P, g, rho, mu);
    b = port->cycles(port->ctx);
    cyc[2] = b - a;
    a = port->cycles(port->ctx);
    sfan_poles(g, k);
    b = port->cycles(port->ctx);
    cyc[3] = b - a;
    a = port->cycles(port->ctx);
    sfan_update(st, phi[SFAN_COPPER_PHI_INDEX], P, rho, mu, k, tc, ta);
    b = port->cycles(port->ctx);
    cyc[4] = b - a;
    a = port->cycles(port->ctx);
    sfan_readout(st, y, margin);
    b = port->cycles(port->ctx);
    cyc[5] = b - a;
    t1 = port->cycles(port->ctx);
    cyc[6] = t1 - t0;
    if (port->critical_exit != 0) {
        port->critical_exit(port->ctx);
    }
}

static void read_raw(const uint8_t *p, float raw[SFAN_N_RAW])
{
    int i;
    for (i = 0; i < SFAN_N_RAW; ++i) {
        raw[i] = get_f32(p + 4 * i);
    }
}

static uint32_t put_state(uint8_t *p, const sfan_state_t *st)
{
    uint32_t o = 0;
    int i;
    for (i = 0; i < SFAN_N_STATE; ++i, o += 8u) {
        put_f64(p + o, (double)st->x[i]);
    }
    p[o++] = st->pending;
    put_f64(p + o, (double)st->slew[0]);
    put_f64(p + o + 8u, (double)st->slew[1]);
    o += 16u;
    p[o++] = st->slew_valid;
    return o;
}

static uint32_t cmd_info(uint8_t *p, const sfan_replay_port_t *port)
{
    uint32_t o;
    put_u16(p, (uint16_t)SFAN_PROTOCOL_VERSION);
    put_u32(p + 2, (uint32_t)SFAN_FINGERPRINT);
    put_u32(p + 6, sfan_cell_id());
    p[10] = (uint8_t)sizeof(sfan_real_t);
    put_u16(p + 11, (uint16_t)sizeof(sfan_state_t));
    put_u32(p + 13, SFAN_ARM_FP_VALUE);
    put_u32(p + 17, port->cpu_hz);
    put_u16(p + 21, (uint16_t)SFAN_MAX_STEPS_PER_FRAME);
    o = 23u;
    o += put_text(p + o, SFAN_COMPILER_TEXT);
    o += put_text(p + o, port->build_id);
    o += put_text(p + o, sfan_cell_name());
    return o;
}

/* START_STATE; returns an SFAN_ERR_* code or 0 */
static uint8_t cmd_start_state(sfan_state_t *st, const uint8_t *p)
{
    sfan_real_t x[SFAN_N_STATE], slew[2];
    uint32_t o = 0;
    uint8_t pending, slew_valid;
    int i;
    for (i = 0; i < SFAN_N_STATE; ++i, o += 8u) {
        x[i] = (sfan_real_t)get_f64(p + o);
    }
    pending = p[o++];
    slew[0] = (sfan_real_t)get_f64(p + o);
    slew[1] = (sfan_real_t)get_f64(p + o + 8u);
    o += 16u;
    slew_valid = p[o];
    if (pending > 1u || slew_valid > 1u) {
        return (uint8_t)SFAN_ERR_ARGUMENT;
    }
    sfan_init_from_state(st, x, (int)pending, slew, (int)slew_valid);
    return 0u;
}

static uint32_t cmd_step(const sfan_replay_port_t *port, sfan_state_t *st, const uint8_t *rx, uint32_t n,
                         uint8_t *p)
{
    uint32_t s, o = 2u;
    put_u16(p, (uint16_t)n);
    for (s = 0; s < n; ++s) {
        float raw[SFAN_N_RAW];
        sfan_real_t y[SFAN_N_OUT], margin;
        uint32_t cyc[SFAN_N_CYCLE_FIELDS];
        uint32_t i;
        read_raw(rx + s * SFAN_RAW_BYTES, raw);
        timed_step(port, st, raw, y, &margin, cyc);
        for (i = 0; i < (uint32_t)SFAN_N_OUT; ++i, o += 8u) {
            put_f64(p + o, (double)y[i]);
        }
        put_f64(p + o, (double)margin);
        o += 8u;
        for (i = 0; i < SFAN_N_CYCLE_FIELDS; ++i, o += 4u) {
            put_u32(p + o, cyc[i]);
        }
    }
    return o;
}

static uint32_t cmd_bench(const sfan_replay_port_t *port, sfan_state_t *st, uint32_t m, const float raw[SFAN_N_RAW],
                          uint8_t *p)
{
    uint64_t total = 0;
    uint32_t i, lo = 0xFFFFFFFFu, hi = 0;
    sfan_real_t y[SFAN_N_OUT], margin;
    for (i = 0; i < m; ++i) {
        uint32_t a, b, d;
        if (port->critical_enter != 0) {
            port->critical_enter(port->ctx);
        }
        a = port->cycles(port->ctx);
        sfan_step(st, raw, y, &margin);
        b = port->cycles(port->ctx);
        if (port->critical_exit != 0) {
            port->critical_exit(port->ctx);
        }
        d = b - a;
        total += d;
        if (d < lo) {
            lo = d;
        }
        if (d > hi) {
            hi = d;
        }
    }
    put_u32(p, m);
    put_u64(p + 4, total);
    put_u32(p + 12, lo);
    put_u32(p + 16, hi);
    return BENCH_OUT_BYTES;
}

static uint32_t cmd_cell(const uint8_t *rx, uint8_t *p)
{
    float phi[SFAN_N_PHI], tok[SFAN_N_TOKENS], out[SFAN_N_LEARNED + SFAN_K + SFAN_N_OUT + 1];
    int i;
    for (i = 0; i < SFAN_N_PHI; ++i) {
        phi[i] = get_f32(rx + 4 * i);
    }
    for (i = 0; i < SFAN_N_TOKENS; ++i) {
        tok[i] = get_f32(rx + 4 * (SFAN_N_PHI + i));
    }
    sfan_cell_run(phi, tok, out, out + SFAN_N_LEARNED, out + SFAN_N_LEARNED + SFAN_K,
                  out + SFAN_N_LEARNED + SFAN_K + SFAN_N_OUT);
    for (i = 0; i < SFAN_N_LEARNED + SFAN_K + SFAN_N_OUT + 1; ++i) {
        put_f32(p + 4 * i, out[i]);
    }
    return CELL_OUT_BYTES;
}

static uint32_t cmd_update(sfan_state_t *st, const uint8_t *rx, uint8_t *p)
{
    float P[SFAN_N_LEARNED], g[SFAN_K], rho[SFAN_N_OUT], mu[1], phi_cu;
    sfan_real_t k[SFAN_K], y[SFAN_N_OUT], margin, tc, ta;
    uint32_t o = 0;
    int i;
    for (i = 0; i < SFAN_N_LEARNED; ++i, o += 4u) {
        P[i] = get_f32(rx + o);
    }
    for (i = 0; i < SFAN_K; ++i, o += 4u) {
        g[i] = get_f32(rx + o);
    }
    for (i = 0; i < SFAN_N_OUT; ++i, o += 4u) {
        rho[i] = get_f32(rx + o);
    }
    mu[0] = get_f32(rx + o);
    phi_cu = get_f32(rx + o + 4u);
    tc = (sfan_real_t)get_f64(rx + o + 8u);
    ta = (sfan_real_t)get_f64(rx + o + 16u);
    sfan_poles(g, k);
    sfan_update(st, phi_cu, P, rho, mu, k, tc, ta);
    sfan_readout(st, y, &margin);
    o = 0;
    for (i = 0; i < SFAN_N_OUT; ++i, o += 8u) {
        put_f64(p + o, (double)y[i]);
    }
    put_f64(p + o, (double)margin);
    o += 8u;
    for (i = 0; i < SFAN_K; ++i, o += 8u) {
        put_f64(p + o, (double)k[i]);
    }
    return o;
}

static uint32_t cmd_front(sfan_state_t *st, const uint8_t *rx, uint8_t *p)
{
    float raw[SFAN_N_RAW], phi[SFAN_N_PHI];
    sfan_real_t tc, ta;
    int i;
    read_raw(rx, raw);
    sfan_front_end(st, raw, phi, &tc, &ta);
    for (i = 0; i < SFAN_N_PHI; ++i) {
        put_f32(p + 4 * i, phi[i]);
    }
    put_f64(p + 4 * SFAN_N_PHI, (double)tc);
    put_f64(p + 4 * SFAN_N_PHI + 8, (double)ta);
    return FRONT_OUT_BYTES;
}

/* one verified request -> one reply; returns the result of write() */
static int dispatch(const sfan_replay_port_t *port, sfan_state_t *st, uint8_t cmd, const uint8_t *rx, uint32_t len,
                    uint8_t *tx)
{
    uint8_t *p = tx + SFAN_FRAME_HEAD;
    const uint8_t reply = (uint8_t)(cmd | SFAN_REPLY_BIT);
    switch (cmd) {
    case SFAN_CMD_INFO:
        if (len != 0u) {
            break;
        }
        return send_frame(port, tx, reply, cmd_info(p, port));
    case SFAN_CMD_START_COLD:
        if (len != 0u) {
            break;
        }
        sfan_init_cold(st);
        return send_frame(port, tx, reply, 0u);
    case SFAN_CMD_START_STATE: {
        uint8_t err;
        if (len != SFAN_STATE_BYTES) {
            break;
        }
        err = cmd_start_state(st, rx);
        return err ? send_error(port, tx, err, cmd) : send_frame(port, tx, reply, 0u);
    }
    case SFAN_CMD_STEP:
        if (len == 0u || len % SFAN_RAW_BYTES != 0u || len / SFAN_RAW_BYTES > SFAN_MAX_STEPS_PER_FRAME) {
            break;
        }
        return send_frame(port, tx, reply, cmd_step(port, st, rx, len / SFAN_RAW_BYTES, p));
    case SFAN_CMD_GET_STATE:
        if (len != 0u) {
            break;
        }
        return send_frame(port, tx, reply, put_state(p, st));
    case SFAN_CMD_BENCH: {
        float raw[SFAN_N_RAW];
        uint32_t m;
        if (len != BENCH_IN_BYTES) {
            break;
        }
        m = get_u32(rx);
        if (m == 0u || m > SFAN_MAX_BENCH_STEPS) {
            return send_error(port, tx, (uint8_t)SFAN_ERR_ARGUMENT, cmd);
        }
        read_raw(rx + 4, raw);
        return send_frame(port, tx, reply, cmd_bench(port, st, m, raw, p));
    }
    case SFAN_CMD_CELL:
        if (len != CELL_IN_BYTES) {
            break;
        }
        return send_frame(port, tx, reply, cmd_cell(rx, p));
    case SFAN_CMD_UPDATE:
        if (len != UPDATE_IN_BYTES) {
            break;
        }
        return send_frame(port, tx, reply, cmd_update(st, rx, p));
    case SFAN_CMD_FRONT:
        if (len != SFAN_RAW_BYTES) {
            break;
        }
        return send_frame(port, tx, reply, cmd_front(st, rx, p));
    default:
        return send_error(port, tx, (uint8_t)SFAN_ERR_COMMAND, cmd);
    }
    return send_error(port, tx, (uint8_t)SFAN_ERR_LENGTH, cmd);
}

int sfan_replay_serve(const sfan_replay_port_t *port)
{
    sfan_state_t st;
    uint8_t rx[SFAN_MAX_REQUEST_PAYLOAD + 2u];                  /* 898 bytes: payload and CRC of one request */
    uint8_t tx[SFAN_FRAME_OVERHEAD + SFAN_MAX_REPLY_PAYLOAD];   /* 2185 bytes: the largest reply frame */
    sfan_init_cold(&st);
    for (;;) {
        uint8_t hdr[3];
        uint32_t len;
        uint16_t crc;
        if (sync_magic(port) != 0 || port->read(port->ctx, hdr, 3u) != 0) {
            return 0;
        }
        len = (uint32_t)hdr[1] | ((uint32_t)hdr[2] << 8);
        if (len > SFAN_MAX_REQUEST_PAYLOAD) {
            if (send_error(port, tx, (uint8_t)SFAN_ERR_LENGTH, hdr[0]) != 0) {
                return 1;
            }
            continue; /* resynchronise on the next magic */
        }
        if (port->read(port->ctx, rx, len + 2u) != 0) {
            return 0;
        }
        crc = crc16(crc16(0xFFFFu, hdr, 3u), rx, len);
        if (crc != (uint16_t)((uint16_t)rx[len] | (uint16_t)((uint16_t)rx[len + 1u] << 8))) {
            if (send_error(port, tx, (uint8_t)SFAN_ERR_CRC, hdr[0]) != 0) {
                return 1;
            }
            continue;
        }
        if (dispatch(port, &st, hdr[0], rx, len, tx) != 0) {
            return 1;
        }
    }
}
