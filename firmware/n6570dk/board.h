/* board.h -- the board-specific part of the SFAN replay firmware on the STM32N6570-DK (Cortex-M55, RAM only).
 *
 * board.c sets up the chip in the order of the vendor sources (reports/firmware/n6570dk_bringup_notes.md, sections
 * 4.4, 5, 6, 7) and implements the port of firmware/sfan/sfan_replay.h: a polled USART1 (the ST-LINK virtual COM
 * port, PE5 / PE6, AF7), the DWT cycle counter and a nesting-safe PRIMASK critical section. Nothing here writes
 * Flash, OTP fuses, BSEC or any security register: the image runs from AXISRAM2 only.
 */
#ifndef BOARD_H_
#define BOARD_H_

#include <stdint.h>

/* Bytes of RAM below the top of the stack that are painted and watched (the stack limit register MSPLIM is set
 * to their lower end, so an overflow faults instead of overwriting data). */
#define BOARD_STACK_RESERVE_BYTES 32768u

/* Values of board_fail_code (readable from GDB after a stop: "print board_fail_code"). */
#define BOARD_FAIL_NONE 0u
#define BOARD_FAIL_HAL_INIT 1u
#define BOARD_FAIL_SUPPLY 2u
#define BOARD_FAIL_SUPPLY_CHECK 3u
#define BOARD_FAIL_VOS 4u
#define BOARD_FAIL_HSI 5u
#define BOARD_FAIL_TO_HSI 6u
#define BOARD_FAIL_PLL1 7u
#define BOARD_FAIL_CLOCKS 8u
#define BOARD_FAIL_UART_CLOCK 9u
#define BOARD_FAIL_UART_INIT 10u
#define BOARD_FAIL_UART_FIFO 11u

extern volatile uint32_t board_fail_code;

/* Error counters of the serial port (readable from GDB): overrun, framing, noise, parity. */
typedef struct {
    uint32_t overrun;
    uint32_t framing;
    uint32_t noise;
    uint32_t parity;
} board_uart_errors_t;

extern volatile board_uart_errors_t board_uart_errors;

/* Paint the stack reserve and set MSPLIM to its lower end. Call it first in main(), before any other call. */
void board_stack_paint(void);

/* Caches, HAL, supplies, clocks (CPU 800 MHz on the STM32N6570-DK, 600 MHz on the NUCLEO-N657X0-Q), USART1 at baud,
 * cycle counter. Parks in board_fail() on an error. */
void board_init(uint32_t baud);

/* Stop here for good: interrupts off, board_fail_code set and written back to RAM. */
void board_fail(uint32_t code) __attribute__((noreturn));

/* Self-check values */
uint32_t board_cpu_hz(void);          /* HAL_RCC_GetCpuClockFreq() */
uint32_t board_mvfr0(void);           /* raw FPU->MVFR0 */
uint32_t board_cyc100ms(void);        /* cycle-counter delta over 100 ticks of the 1 ms SysTick (blocks 100 ms) */
uint32_t board_stack_used(void);      /* high-water mark of the stack in bytes, as of the last scan */

/* Called from board_uart_read() when a new stack scan gives a larger high-water mark (at most every 100 ms, only
 * while no byte is waiting). May be NULL. */
void board_set_stack_hook(void (*hook)(uint32_t stack_used));

/* Port functions of sfan_replay_port_t */
int board_uart_read(void *ctx, uint8_t *buf, uint32_t n);
int board_uart_write(void *ctx, const uint8_t *buf, uint32_t n);
uint32_t board_cycles(void *ctx);
void board_critical_enter(void *ctx);
void board_critical_exit(void *ctx);

#endif /* BOARD_H_ */
