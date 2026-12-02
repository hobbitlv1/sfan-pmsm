# Host builds of the SFAN replay server for one model (the board build is done by the board project with its own
# toolchain).
#
#   make host     [MODEL=<name>]   build/<name>/sfan_replay_host      state update in double, plain-C float32 cell
#   make host-f32 [MODEL=<name>]   build/<name>/sfan_replay_host_f32  the same with -DSFAN_REAL_FLOAT (single
#                                                                     precision outside the cell)
#   make clean
#
# MODEL names a model folder model/<name>/ with the model's two headers, sfan_constants.h and sfan_cell_weights.h
# (written by scripts/23_firmware_gen.py --model <name>); the sources find them through -Imodel/$(MODEL). The
# default is the model to measure on the board.
# BUILD (output folder) and EXTRA_CFLAGS may be given on the command line, e.g. for the test mutant:
#   make host BUILD=/some/tmp EXTRA_CFLAGS=-DSFAN_TEST_MUTANT=1
# -ffp-contract=off keeps every a*b+c as two rounded operations, as the numpy reference computes them.

CC = clang
MODEL = v3d_rpos_s0
MODEL_DIR = model/$(MODEL)
MODEL_HDR = $(MODEL_DIR)/sfan_constants.h $(MODEL_DIR)/sfan_cell_weights.h
BUILD = build/$(MODEL)
EXTRA_CFLAGS =
CFLAGS = -O2 -std=c99 -Wall -Wextra -Wpedantic -ffp-contract=off -I$(MODEL_DIR) -I.
# the float build must not promote anything to double implicitly
F32_FLAGS = -DSFAN_REAL_FLOAT -Wdouble-promotion
LDLIBS = -lm

SRC = sfan_estimator.c sfan_cell_ref.c sfan_replay.c host_main.c
HDR = sfan_estimator.h sfan_cell.h sfan_replay.h $(MODEL_HDR)

ifneq ($(filter-out clean,$(or $(MAKECMDGOALS),host)),)
ifneq ($(words $(wildcard $(MODEL_HDR))),2)
$(error model folder $(MODEL_DIR)/ missing or incomplete: it needs sfan_constants.h and sfan_cell_weights.h \
(write them with scripts/23_firmware_gen.py --model $(MODEL)); model folders present: \
$(or $(notdir $(wildcard model/*)),none))
endif
endif

.PHONY: host host-f32 clean

host: $(BUILD)/sfan_replay_host

host-f32: $(BUILD)/sfan_replay_host_f32

$(BUILD)/sfan_replay_host: $(SRC) $(HDR)
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS) $(EXTRA_CFLAGS) -o $@ $(SRC) $(LDLIBS)

$(BUILD)/sfan_replay_host_f32: $(SRC) $(HDR)
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS) $(F32_FLAGS) $(EXTRA_CFLAGS) -o $@ $(SRC) $(LDLIBS)

clean:
	rm -rf build
