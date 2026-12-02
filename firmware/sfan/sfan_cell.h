/* sfan_cell.h -- interface of the float32 network cell of SFAN v3d.
 *
 * (phi[14], tok[56]) -> (P[5], g[8], rho[4], mu[1]), the function of the model's float32 ONNX cell. The plain-C
 * cell is sfan_cell_ref.c; a board build may link another translation unit with the same three functions instead
 * (for example a wrapper around vendor-generated network code).
 */
#ifndef SFAN_CELL_H_
#define SFAN_CELL_H_

#include <stdint.h>

#include "sfan_constants.h"

void sfan_cell_run(const float phi[SFAN_N_PHI], const float tok[SFAN_N_TOKENS], float P[SFAN_N_LEARNED],
                   float g[SFAN_K], float rho[SFAN_N_OUT], float mu[1]);

/* Identity of the linked cell: the weights checksum SFAN_CELL_WEIGHTS_CRC32 for the plain-C cell, 0 for any
 * other implementation. */
uint32_t sfan_cell_id(void);

/* Short ASCII name of the linked cell implementation. */
const char *sfan_cell_name(void);

#endif /* SFAN_CELL_H_ */
