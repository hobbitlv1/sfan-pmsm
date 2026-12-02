/* main.c -- the SFAN replay server (firmware/sfan) on the STM32N6570-DK, over the ST-LINK virtual COM port.
 *
 * Start: paint the stack, set up the board (board.c), run the self checks, then serve the replay protocol of
 * sfan_replay.h. The self checks go into the build_id text of the INFO reply (at most SFAN_INFO_TEXT_MAX = 64
 * characters, sfan_replay.c put_text), in this order, each token only when it fits whole:
 *
 *   O2 fpdp=2 mvfr0=0x........ cyc100ms=80000000 stack=4520 [no-f64] dp-f64
 *
 *   O2        optimisation of this build (BOARD_OPT_TEXT, from the Makefile)
 *   fpdp      bits 11:8 of FPU->MVFR0: 2 = double precision in hardware, 0 = none
 *   mvfr0     the raw register
 *   cyc100ms  cycle-counter delta over 100 ticks of the 1 ms SysTick (both run from the CPU clock: this checks that
 *             the counter counts, not the absolute frequency); 0 when SysTick did not advance
 *   stack     high-water mark of the stack in bytes since the start, refreshed while the port is idle
 *   no-f64    present when the build uses hardware double arithmetic and fpdp is not 2: the estimator is never
 *             called (a double instruction would fault), only INFO is answered, every other request gets an
 *             error reply (unknown command). Load the FPU=sp build into RAM instead.
 *   dp-f64    FPU and REAL of the build (Makefile variables FPU and REAL)
 * The compiler version is the INFO compiler string, the CPU clock its cpu_hz field (HAL_RCC_GetCpuClockFreq) and
 * the model is identified by the fingerprint and the cell id, which scripts/23_board_replay.py checks against its
 * --model: they are not repeated here for lack of room.
 */
#include <stdint.h>

#include "board.h"
#include "sfan_cell.h"
#include "sfan_replay.h"

#if !defined(BOARD_BAUD) || !defined(BOARD_OPT_TEXT) || !defined(BOARD_VARIANT_TEXT) || !defined(BOARD_FPU_DP)
#error "BOARD_BAUD, BOARD_OPT_TEXT, BOARD_VARIANT_TEXT and BOARD_FPU_DP are set by the Makefile"
#endif

#if defined(__ARM_FP) && ((__ARM_FP & 0x8) != 0)
#define BOARD_HW_DOUBLE 1
#else
#define BOARD_HW_DOUBLE 0
#endif

#if BOARD_FPU_DP != BOARD_HW_DOUBLE
#error "FPU=dp must compile with hardware double (__ARM_FP bit 3), FPU=sp without it"
#endif

#if defined(__ARM_FP)
#define BOARD_ARM_FP_VALUE ((uint32_t)(__ARM_FP))
#else
#define BOARD_ARM_FP_VALUE 0u
#endif

#if defined(__VERSION__)
#define BOARD_COMPILER_TEXT __VERSION__
#else
#define BOARD_COMPILER_TEXT "unknown"
#endif

static char build_id[SFAN_INFO_TEXT_MAX + 1u];
static uint32_t s_mvfr0;
static uint32_t s_cyc100ms;
static int s_estimator;

/* ---- build_id text ------------------------------------------------------------------------------------------ */
static uint32_t fmt_str(char *p, const char *s)
{
    uint32_t n = 0;
    while (s[n] != '\0') {
        p[n] = s[n];
        ++n;
    }
    return n;
}

static uint32_t fmt_dec(char *p, uint32_t v)
{
    char tmp[10];
    uint32_t n = 0, i;
    do {
        tmp[n++] = (char)('0' + (char)(v % 10u));
        v /= 10u;
    } while (v != 0u);
    for (i = 0; i < n; ++i) {
        p[i] = tmp[n - 1u - i];
    }
    return n;
}

static uint32_t fmt_hex8(char *p, uint32_t v)
{
    static const char digits[] = "0123456789abcdef";
    uint32_t i;
    for (i = 0; i < 8u; ++i) {
        p[i] = digits[(v >> (28u - 4u * i)) & 0xFu];
    }
    return 8u;
}

/* append the token t[0..n) after a space, only when it fits whole */
static void text_add(uint32_t *len, const char *t, uint32_t n)
{
    const uint32_t sep = (*len > 0u) ? 1u : 0u;
    uint32_t i;
    if (*len + sep + n > SFAN_INFO_TEXT_MAX) {
        return;
    }
    if (sep != 0u) {
        build_id[(*len)++] = ' ';
    }
    for (i = 0; i < n; ++i) {
        build_id[(*len)++] = t[i];
    }
    build_id[*len] = '\0';
}

/* (re)write build_id; also the stack hook of board.c */
static void build_text(uint32_t stack_used)
{
    char t[32];
    uint32_t len = 0, n;

    build_id[0] = '\0';
    n = fmt_str(t, BOARD_OPT_TEXT);
    text_add(&len, t, n);
    n = fmt_str(t, "fpdp=");
    n += fmt_dec(t + n, (s_mvfr0 >> 8) & 0xFu);
    text_add(&len, t, n);
    n = fmt_str(t, "mvfr0=0x");
    n += fmt_hex8(t + n, s_mvfr0);
    text_add(&len, t, n);
    n = fmt_str(t, "cyc100ms=");
    n += fmt_dec(t + n, s_cyc100ms);
    text_add(&len, t, n);
    n = fmt_str(t, "stack=");
    n += fmt_dec(t + n, stack_used);
    text_add(&len, t, n);
    if (!s_estimator) {
        n = fmt_str(t, "no-f64");
        text_add(&len, t, n);
    }
    n = fmt_str(t, BOARD_VARIANT_TEXT);
    text_add(&len, t, n);
}

/* ---- INFO-only server (no double-precision hardware) ------------------------------------------------------- */
#define INFO_MAX_PAYLOAD (23u + 3u * (1u + SFAN_INFO_TEXT_MAX))

static void put16(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void put32(uint8_t *p, uint32_t v)
{
    put16(p, v & 0xFFFFu);
    put16(p + 2, v >> 16);
}

static uint32_t put_text(uint8_t *p, const char *s)
{
    uint32_t n = 0;
    if (s != 0) {
        while (n < SFAN_INFO_TEXT_MAX && s[n] != '\0') {
            p[1u + n] = (uint8_t)s[n];
            ++n;
        }
    }
    p[0] = (uint8_t)n;
    return 1u + n;
}

/* CRC-16/CCITT-FALSE, as sfan_replay.c */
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

static int send_frame(const sfan_replay_port_t *port, uint8_t *tx, uint8_t cmd, uint32_t len)
{
    tx[0] = (uint8_t)SFAN_MAGIC0;
    tx[1] = (uint8_t)SFAN_MAGIC1;
    tx[2] = cmd;
    put16(tx + 3, len);
    put16(tx + SFAN_FRAME_HEAD + len, crc16(0xFFFFu, tx + 2, 3u + len));
    return port->write(port->ctx, tx, SFAN_FRAME_OVERHEAD + len);
}

static int send_error(const sfan_replay_port_t *port, uint8_t *tx, uint8_t code, uint8_t cmd)
{
    tx[SFAN_FRAME_HEAD] = code;
    tx[SFAN_FRAME_HEAD + 1u] = cmd;
    return send_frame(port, tx, (uint8_t)SFAN_CMD_ERROR, 2u);
}

/* the INFO reply of sfan_replay.c (cmd_info), byte for byte */
static uint32_t info_payload(uint8_t *p, const sfan_replay_port_t *port)
{
    uint32_t o;
    put16(p, SFAN_PROTOCOL_VERSION);
    put32(p + 2, (uint32_t)SFAN_FINGERPRINT);
    put32(p + 6, sfan_cell_id());
    p[10] = (uint8_t)sizeof(sfan_real_t);
    put16(p + 11, (uint32_t)sizeof(sfan_state_t));
    put32(p + 13, BOARD_ARM_FP_VALUE);
    put32(p + 17, port->cpu_hz);
    put16(p + 21, SFAN_MAX_STEPS_PER_FRAME);
    o = 23u;
    o += put_text(p + o, BOARD_COMPILER_TEXT);
    o += put_text(p + o, port->build_id);
    o += put_text(p + o, sfan_cell_name());
    return o;
}

/* Frames as sfan_replay_serve reads them; INFO is answered, every other command gets SFAN_ERR_COMMAND. The
 * estimator is never called. Returns when the port fails. */
static void info_only_serve(const sfan_replay_port_t *port)
{
    static uint8_t rx[SFAN_MAX_REQUEST_PAYLOAD + 2u];
    static uint8_t tx[SFAN_FRAME_OVERHEAD + INFO_MAX_PAYLOAD];
    for (;;) {
        uint8_t b = 0, prev = 0, hdr[3];
        uint32_t len;
        uint16_t crc;
        int r;
        for (;;) {
            if (port->read(port->ctx, &b, 1u) != 0) {
                return;
            }
            if (prev == SFAN_MAGIC0 && b == SFAN_MAGIC1) {
                break;
            }
            prev = b;
        }
        if (port->read(port->ctx, hdr, 3u) != 0) {
            return;
        }
        len = (uint32_t)hdr[1] | ((uint32_t)hdr[2] << 8);
        if (len > SFAN_MAX_REQUEST_PAYLOAD) {
            r = send_error(port, tx, (uint8_t)SFAN_ERR_LENGTH, hdr[0]);
        } else if (port->read(port->ctx, rx, len + 2u) != 0) {
            return;
        } else {
            crc = crc16(crc16(0xFFFFu, hdr, 3u), rx, len);
            if (crc != (uint16_t)((uint16_t)rx[len] | (uint16_t)((uint16_t)rx[len + 1u] << 8))) {
                r = send_error(port, tx, (uint8_t)SFAN_ERR_CRC, hdr[0]);
            } else if (hdr[0] != SFAN_CMD_INFO) {
                r = send_error(port, tx, (uint8_t)SFAN_ERR_COMMAND, hdr[0]);
            } else if (len != 0u) {
                r = send_error(port, tx, (uint8_t)SFAN_ERR_LENGTH, hdr[0]);
            } else {
                r = send_frame(port, tx, (uint8_t)(SFAN_CMD_INFO | SFAN_REPLY_BIT),
                               info_payload(tx + SFAN_FRAME_HEAD, port));
            }
        }
        if (r != 0) {
            return;
        }
    }
}

/* ---- entry ------------------------------------------------------------------------------------------------- */
int main(void)
{
    sfan_replay_port_t port;

    board_stack_paint(); /* first: nothing deeper than main's frame has run yet */
    board_init((uint32_t)BOARD_BAUD);

    s_mvfr0 = board_mvfr0();
    s_cyc100ms = board_cyc100ms();
#if BOARD_HW_DOUBLE
    s_estimator = (((s_mvfr0 >> 8) & 0xFu) == 2u);
#else
    s_estimator = 1; /* double arithmetic in software: runs on a single-precision FPU */
#endif
    build_text(board_stack_used());
    board_set_stack_hook(build_text);

    port.read = board_uart_read;
    port.write = board_uart_write;
    port.cycles = board_cycles;
    port.critical_enter = board_critical_enter;
    port.critical_exit = board_critical_exit;
    port.ctx = 0;
    port.cpu_hz = board_cpu_hz();
    port.build_id = build_id;

    for (;;) {
        if (s_estimator) {
            (void)sfan_replay_serve(&port);
        } else {
            info_only_serve(&port);
        }
    }
}
