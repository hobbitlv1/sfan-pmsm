/* sfan_replay.h -- target-independent replay server of the SFAN estimator over a byte stream.
 *
 * The same code runs on the host (host_main.c: stdin / stdout) and on the board (UART glue, not in this folder).
 * The PC side is scripts/23_board_replay.py. Frame format (every integer and float little-endian):
 *
 *   0xA5 0x5A | cmd (u8) | len (u16) | payload (len bytes) | crc (u16)
 *
 * crc = CRC-16/CCITT-FALSE (polynomial 0x1021, initial value 0xFFFF, not reflected, no final XOR) over cmd, the two
 * length bytes and the payload. Every request is answered by exactly one reply frame: cmd | 0x80 on success, or
 * SFAN_CMD_ERROR with the payload { code (u8), request cmd (u8) }. After a bad CRC or a length above the largest
 * request the server answers with an error and hunts for the next 0xA5 0x5A. The payload layouts are in
 * firmware/README.md and in the comments of sfan_replay.c.
 */
#ifndef SFAN_REPLAY_H_
#define SFAN_REPLAY_H_

#include <stdint.h>

#include "sfan_estimator.h"

#define SFAN_PROTOCOL_VERSION 1u

#define SFAN_MAGIC0 0xA5u
#define SFAN_MAGIC1 0x5Au

/* request commands; the reply carries cmd | SFAN_REPLY_BIT */
#define SFAN_CMD_INFO 0x01u
#define SFAN_CMD_START_COLD 0x02u
#define SFAN_CMD_START_STATE 0x03u
#define SFAN_CMD_STEP 0x04u
#define SFAN_CMD_GET_STATE 0x05u
#define SFAN_CMD_BENCH 0x06u
#define SFAN_CMD_CELL 0x10u   /* debug: the cell alone */
#define SFAN_CMD_UPDATE 0x11u /* debug: poles + update + readout from given cell outputs */
#define SFAN_CMD_FRONT 0x12u  /* debug: the front end alone */
#define SFAN_REPLY_BIT 0x80u
#define SFAN_CMD_ERROR 0xFFu

/* error codes (first payload byte of an SFAN_CMD_ERROR reply) */
#define SFAN_ERR_CRC 1u      /* CRC mismatch */
#define SFAN_ERR_LENGTH 2u   /* payload length wrong for the command, or above SFAN_MAX_REQUEST_PAYLOAD */
#define SFAN_ERR_COMMAND 3u  /* unknown command */
#define SFAN_ERR_ARGUMENT 4u /* a value out of range (pending or slew_valid not 0/1, BENCH count) */

#define SFAN_MAX_STEPS_PER_FRAME 32u
#define SFAN_MAX_BENCH_STEPS 100000u
#define SFAN_N_CYCLE_FIELDS 7u /* front end, tokens, cell, poles, update, readout, whole step */

#define SFAN_FRAME_HEAD 5u     /* magic (2), cmd (1), len (2) */
#define SFAN_FRAME_OVERHEAD 7u /* head + crc (2) */
#define SFAN_RAW_BYTES (SFAN_N_RAW * 4u)                             /* 7 float32 = 28 */
#define SFAN_STEP_RECORD_BYTES ((SFAN_N_OUT + 1u) * 8u + SFAN_N_CYCLE_FIELDS * 4u) /* 68 */
#define SFAN_STATE_BYTES (SFAN_N_STATE * 8u + 1u + 2u * 8u + 1u)    /* 602 */
#define SFAN_INFO_TEXT_MAX 64u                                       /* longest string in the INFO reply */
/* largest request payload: STEP with 32 samples (896 bytes); START_STATE is 602, CELL 280 */
#define SFAN_MAX_REQUEST_PAYLOAD (SFAN_MAX_STEPS_PER_FRAME * SFAN_RAW_BYTES)
/* largest reply payload: STEP with 32 records, 2 + 32 * 68 = 2178 bytes */
#define SFAN_MAX_REPLY_PAYLOAD (2u + SFAN_MAX_STEPS_PER_FRAME * SFAN_STEP_RECORD_BYTES)

typedef struct {
    int (*read)(void *ctx, uint8_t *buf, uint32_t n);        /* blocking; 0 = ok, nonzero = end of stream or error */
    int (*write)(void *ctx, const uint8_t *buf, uint32_t n); /* 0 = ok */
    uint32_t (*cycles)(void *ctx);                           /* free-running counter of CPU cycles, wraps */
    void (*critical_enter)(void *ctx);                       /* may be NULL: mask interrupts around a timed section */
    void (*critical_exit)(void *ctx);
    void *ctx;
    uint32_t cpu_hz;      /* reported in the info reply */
    const char *build_id; /* short ASCII text, reported in the info reply (may be NULL) */
} sfan_replay_port_t;

/* Serve requests until read() fails (returns 0) or write() fails (returns 1). The estimator state lives on the
 * stack of this function (cold start until the first START command). Stack use: about 4 kB (the reply buffer of
 * 2185 bytes, the request buffer of 898 bytes, the state of sizeof(sfan_state_t) bytes and the locals of one step). */
int sfan_replay_serve(const sfan_replay_port_t *port);

#endif /* SFAN_REPLAY_H_ */
