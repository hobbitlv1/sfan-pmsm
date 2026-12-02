# Board build of the SFAN replay server for the STM32N6570-DK (Cortex-M55), loaded into RAM (AXISRAM2) by GDB, and
# with BOARD=nucleo for the NUCLEO-N657X0-Q (board MB1940).
#
#   make [BOARD=dk|nucleo] [MODEL=<name>] [FPU=dp|sp] [REAL=double|float] [BAUD=921600] [TAG=<text>]
#                                                                       ELF, BIN and MAP in build/<MODEL>_<FPU>_<REAL><TAG>/
#                                                                       (BOARD=nucleo: build/nucleo/<MODEL>_<FPU>_<REAL><TAG>/)
#   make size [same variables]                                          sizes of the ELF and of this project's objects
#   make clean                                                          removes build/ of this folder
#
# Run it in this folder (make -C firmware/n6570dk ...).
#   BOARD=dk      the STM32N6570-DK (the default): every flag and every build folder as without BOARD
#   BOARD=nucleo  adds -DSFAN_BOARD_NUCLEO_N657X0_Q to the flags of this project's files (board.c: no supply pin,
#                 ST's 600 MHz clock setup of that board) and builds into build/nucleo/, a folder level of its own
#   FPU=dp    -mfpu=fpv5-d16: double arithmetic in hardware (the build of record)
#   FPU=sp    -mfpu=fpv5-sp-d16: double arithmetic in software routines (the fallback when MVFR0.FPDP is not 2)
#   REAL=float adds -DSFAN_REAL_FLOAT (single precision outside the cell, as the host build host-f32)
#   MODEL     a model folder ../sfan/model/<name>/ with sfan_constants.h and sfan_cell_weights.h, as in
#             ../sfan/Makefile; default v3d_rpos_s0, and when that folder is missing (and MODEL was not given)
#             the first model folder present
# Vendor sources (startup, system file, HAL, CMSIS, the Template linker script) are compiled from the tools folder,
# unchanged; the Template's stm32n6xx_hal_conf.h only tests HAL_UART_MODULE_ENABLED, which is set here on the
# command line.

GCC_PATH ?= ../../tools/arm-gnu-13.3.rel1/bin
ST_ROOT ?= ../../tools/st_n6_v1.4.1
MODEL ?= v3d_rpos_s0
BAUD ?= 921600
FPU ?= dp
REAL ?= double
BOARD ?= dk

HERE := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))
ifneq ($(abspath $(CURDIR))/,$(HERE))
$(error run make in $(HERE) (make -C firmware/n6570dk): the paths and "clean" are relative to it)
endif

CC := $(GCC_PATH)/arm-none-eabi-gcc
OBJCOPY := $(GCC_PATH)/arm-none-eabi-objcopy
SIZE := $(GCC_PATH)/arm-none-eabi-size

# ---- model ------------------------------------------------------------------------------------------------------
SFAN := ../sfan
MODEL_FILES = $(SFAN)/model/$(1)/sfan_constants.h $(SFAN)/model/$(1)/sfan_cell_weights.h
ifeq ($(origin MODEL),file)
ifneq ($(words $(wildcard $(call MODEL_FILES,$(MODEL)))),2)
MODEL_FOUND := $(firstword $(notdir $(patsubst %/,%,$(dir $(wildcard $(SFAN)/model/*/sfan_cell_weights.h)))))
ifneq ($(MODEL_FOUND),)
$(info model folder $(SFAN)/model/$(MODEL)/ not found: using $(MODEL_FOUND))
MODEL := $(MODEL_FOUND)
endif
endif
endif
MODEL_DIR := $(SFAN)/model/$(MODEL)
ifneq ($(filter-out clean,$(or $(MAKECMDGOALS),all)),)
ifneq ($(words $(wildcard $(call MODEL_FILES,$(MODEL)))),2)
$(error model folder $(MODEL_DIR)/ missing or incomplete: it needs sfan_constants.h and sfan_cell_weights.h \
(write them with scripts/23_firmware_gen.py --model $(MODEL)); model folders present: \
$(or $(notdir $(patsubst %/,%,$(dir $(wildcard $(SFAN)/model/*/sfan_constants.h)))),none))
endif
endif

# ---- variant ----------------------------------------------------------------------------------------------------
ifeq ($(FPU),dp)
FPU_FLAG := -mfpu=fpv5-d16
FPU_DP := 1
else ifeq ($(FPU),sp)
FPU_FLAG := -mfpu=fpv5-sp-d16
FPU_DP := 0
else
$(error FPU must be dp or sp)
endif
ifeq ($(REAL),double)
REAL_FLAGS :=
REAL_TAG := f64
else ifeq ($(REAL),float)
REAL_FLAGS := -DSFAN_REAL_FLOAT -Wdouble-promotion
REAL_TAG := f32
else
$(error REAL must be double or float)
endif

# TAG: optional text appended to the name of the build folder (a build with another compiler:
# GCC_PATH=<its bin folder> TAG=_cubeclt), so that the build of record stays in place
TAG ?=

# BOARD: dk builds into build/, nucleo into build/nucleo/ with one definition more for this project's files. A "/" in
# MODEL or TAG could let a DK build name a folder under build/nucleo/, so it is refused.
ifneq ($(findstring /,$(MODEL)$(TAG)),)
$(error MODEL and TAG must not contain "/")
endif
ifeq ($(BOARD),dk)
OUT_ROOT := build
else ifeq ($(BOARD),nucleo)
OUT_ROOT := build/nucleo
else
$(error BOARD must be dk or nucleo)
endif
OUT := $(OUT_ROOT)/$(MODEL)_$(FPU)_$(REAL)$(TAG)
ELF := $(OUT)/sfan_n6570dk.elf
BIN := $(OUT)/sfan_n6570dk.bin
MAP := $(OUT)/sfan_n6570dk.map

# ---- vendor tree (tag v1.4.1, read-only) --------------------------------------------------------------------------
CUBE := $(ST_ROOT)/STM32CubeN6
TEMPLATE := $(CUBE)/Projects/STM32N6570-DK/Templates/Template
HAL := $(ST_ROOT)/stm32n6xx-hal-driver
CMSISDEV := $(ST_ROOT)/cmsis-device-n6
CMSIS := $(CUBE)/Drivers/CMSIS/Include
LDSCRIPT := $(TEMPLATE)/STM32CubeIDE/FSBL/STM32N657X0HXQ_AXISRAM2_fsbl.ld
STARTUP := $(CMSISDEV)/Source/Templates/gcc/startup_stm32n657xx_fsbl.s
SYSTEM_C := $(TEMPLATE)/FSBL/Src/system_stm32n6xx_fsbl.c
HAL_C := $(addprefix $(HAL)/Src/stm32n6xx_hal,.c _cortex.c _dma.c _dma_ex.c _exti.c _gpio.c _pwr.c _pwr_ex.c \
           _rcc.c _rcc_ex.c _uart.c _uart_ex.c)
ifeq ($(wildcard $(LDSCRIPT)),)
$(error vendor tree not found: $(LDSCRIPT) (set ST_ROOT))
endif

# ---- flags ------------------------------------------------------------------------------------------------------
OPT := -O2
MCU := -mcpu=cortex-m55 -mthumb -mcmse $(FPU_FLAG) -mfloat-abi=hard
DEFS := -DSTM32N657xx -DUSE_HAL_DRIVER -DHAL_UART_MODULE_ENABLED
INC := -I. -I$(SFAN) -I$(MODEL_DIR) -I$(TEMPLATE)/FSBL/Inc -I$(HAL)/Inc -I$(HAL)/Inc/Legacy -I$(CMSISDEV)/Include \
       -I$(CMSIS)
BOARD_DEFS := -DBOARD_BAUD=$(BAUD)u -DBOARD_FPU_DP=$(FPU_DP) -DBOARD_OPT_TEXT='"$(OPT:-%=%)"' \
              -DBOARD_VARIANT_TEXT='"$(FPU)-$(REAL_TAG)"'
ifeq ($(BOARD),nucleo)
BOARD_DEFS += -DSFAN_BOARD_NUCLEO_N657X0_Q
endif
# this project's files (main.c, board.c and the three sources of ../sfan); -g changes no generated code
CFLAGS := $(MCU) $(OPT) -std=c99 -ffp-contract=off -ffunction-sections -fdata-sections -fstack-usage -Wall -Wextra \
          -g $(DEFS) $(REAL_FLAGS) $(BOARD_DEFS) $(INC) -MMD -MP
# vendor files: ST's optimisation and C dialect (STM32CubeIDE Release: -Os, gnu11), warnings off
VENDOR_CFLAGS := $(MCU) -Os -std=gnu11 -ffunction-sections -fdata-sections -fstack-usage -w -g $(DEFS) $(INC) -MMD -MP
ASFLAGS := $(MCU) -x assembler-with-cpp -g
# --no-warn-rwx-segments as in ST's own N6 Makefile (the Template regions are xrw)
LDFLAGS := $(MCU) -specs=nano.specs -T$(LDSCRIPT) -Wl,--gc-sections -Wl,-Map=$(MAP) -Wl,--print-memory-usage \
           -Wl,--no-warn-rwx-segments
LDLIBS := -lc -lm -lnosys

OWN_OBJ := $(OUT)/own/main.o $(OUT)/own/board.o
SFAN_OBJ := $(addprefix $(OUT)/sfan/,sfan_estimator.o sfan_cell_ref.o sfan_replay.o)
VENDOR_OBJ := $(OUT)/vendor/startup_stm32n657xx_fsbl.o $(OUT)/vendor/system_stm32n6xx_fsbl.o \
              $(patsubst $(HAL)/Src/%.c,$(OUT)/vendor/%.o,$(HAL_C))
OBJ := $(OWN_OBJ) $(SFAN_OBJ) $(VENDOR_OBJ)

.PHONY: all size clean

all: $(ELF) $(BIN)

$(OUT)/own/%.o: %.c Makefile
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(OUT)/sfan/%.o: $(SFAN)/%.c Makefile
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(OUT)/vendor/%.o: $(HAL)/Src/%.c Makefile
	@mkdir -p $(dir $@)
	$(CC) $(VENDOR_CFLAGS) -c $< -o $@

$(OUT)/vendor/system_stm32n6xx_fsbl.o: $(SYSTEM_C) Makefile
	@mkdir -p $(dir $@)
	$(CC) $(VENDOR_CFLAGS) -c $< -o $@

$(OUT)/vendor/startup_stm32n657xx_fsbl.o: $(STARTUP) Makefile
	@mkdir -p $(dir $@)
	$(CC) $(ASFLAGS) -c $< -o $@

$(ELF): $(OBJ) $(LDSCRIPT)
	$(CC) $(LDFLAGS) $(OBJ) $(LDLIBS) -o $@

$(BIN): $(ELF)
	$(OBJCOPY) -O binary $< $@

size: $(ELF)
	$(SIZE) $(ELF)
	$(SIZE) $(OWN_OBJ) $(SFAN_OBJ)

clean:
	rm -rf build

-include $(OBJ:.o=.d)
