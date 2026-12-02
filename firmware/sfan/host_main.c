/* host_main.c -- the replay server on a POSIX host, over stdin (requests) and stdout (replies), binary.
 *
 * The "cycle" counts of the host build are NANOSECONDS of a monotonic clock, not CPU cycles: cpu_hz is reported
 * as 1000000000 so that the PC tool converts them to microseconds correctly. They exercise the timing path of the
 * protocol; they are not a measurement of the target.
 */
#define _POSIX_C_SOURCE 200809L
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE 1
#endif

#include <errno.h>
#include <stdint.h>
#include <time.h>
#include <unistd.h>

#include "sfan_replay.h"

#ifdef SFAN_REAL_FLOAT
#define HOST_BUILD_PRECISION "host-f32"
#else
#define HOST_BUILD_PRECISION "host-f64"
#endif
#if defined(SFAN_TEST_MUTANT) && SFAN_TEST_MUTANT == 1
#define HOST_BUILD_ID HOST_BUILD_PRECISION "-mutant"
#else
#define HOST_BUILD_ID HOST_BUILD_PRECISION
#endif

static int host_read(void *ctx, uint8_t *buf, uint32_t n)
{
    (void)ctx;
    while (n > 0u) {
        ssize_t r = read(STDIN_FILENO, buf, (size_t)n);
        if (r > 0) {
            buf += r;
            n -= (uint32_t)r;
        } else if (r < 0 && errno == EINTR) {
            continue;
        } else {
            return 1; /* end of stream or error */
        }
    }
    return 0;
}

static int host_write(void *ctx, const uint8_t *buf, uint32_t n)
{
    (void)ctx;
    while (n > 0u) {
        ssize_t r = write(STDOUT_FILENO, buf, (size_t)n);
        if (r > 0) {
            buf += r;
            n -= (uint32_t)r;
        } else if (r < 0 && errno == EINTR) {
            continue;
        } else {
            return 1;
        }
    }
    return 0;
}

/* CLOCK_MONOTONIC_RAW where it exists: on macOS CLOCK_MONOTONIC only advances in whole microseconds */
#if defined(CLOCK_MONOTONIC_RAW)
#define HOST_CLOCK CLOCK_MONOTONIC_RAW
#else
#define HOST_CLOCK CLOCK_MONOTONIC
#endif

static uint32_t host_nanoseconds(void *ctx)
{
    struct timespec ts;
    (void)ctx;
    if (clock_gettime(HOST_CLOCK, &ts) != 0) {
        return 0u;
    }
    return (uint32_t)((uint64_t)ts.tv_sec * 1000000000u + (uint64_t)ts.tv_nsec);
}

int main(void)
{
    sfan_replay_port_t port;
    port.read = host_read;
    port.write = host_write;
    port.cycles = host_nanoseconds;
    port.critical_enter = 0;
    port.critical_exit = 0;
    port.ctx = 0;
    port.cpu_hz = 1000000000u;
    port.build_id = HOST_BUILD_ID;
    return sfan_replay_serve(&port) == 0 ? 0 : 1;
}
