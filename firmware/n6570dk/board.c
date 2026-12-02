/* board.c -- setup and port of the SFAN replay firmware on the STM32N6570-DK (see board.h), and, when built with
 * -DSFAN_BOARD_NUCLEO_N657X0_Q (make BOARD=nucleo), on the NUCLEO-N657X0-Q (board MB1940).
 *
 * Setup order (board_init), each step from the vendor sources named in reports/firmware/n6570dk_bringup_notes.md:
 *   1. cache RAMs powered (MEMSYSCTL MSCR ICACTIVE / DCACTIVE, as the ST AI application does), then
 *      SCB_EnableICache / SCB_EnableDCache before HAL_Init (Template main)
 *   2. HAL_Init (Template main)
 *   3. RCC->BUSENSR, VDDA and VDDIO2..5, PWR clock, external supply and its read-back (UART_HyperTerminal_IT main)
 *   4. CPU and system clock forced back to HSI (UART_HyperTerminal_IT main): the image may be reloaded on a board
 *      that still runs from the PLL
 *   5. external SMPS to overdrive: PF4 high (BSP_SMPS_Init of the board support package, written out here)
 *   6. SystemClock_Config of the Template: supply, VOS0, HSI, switch to HSI if still on IC1 / IC2, PLL1 = HSI 64 MHz
 *      / 8 * 100 = 800 MHz, CPU = IC1 / 1 = 800 MHz, AXI = IC2 / 2 = 400 MHz, IC6 / 4, IC11 / 2, AHB / 2, APB / 1
 *   7. USART1 (HAL_UART_MspInit below: kernel clock PCLK2, PE5 / PE6 AF7), polled, FIFO mode on
 *   8. DWT cycle counter and the PMU cycle counter (its alias), as the vendor AI test code
 * The MPU is left as the vendor startup leaves it: SystemInit does not touch it, so after reset it is off and the
 * default memory map applies (AXISRAM normal memory, cacheable, executable). No DMA, no interrupt but SysTick.
 *
 * On the NUCLEO-N657X0-Q (SFAN_BOARD_NUCLEO_N657X0_Q) two steps differ, everything else is the same:
 *   5. no pin is driven for the external supply. Board revision A has no documented supply pin: ST's BSP_SMPS_Init
 *      for this board (stm32n6xx_nucleo.c) uses PB12 and is "only usable from board revisions C01". Neither PF4 (the
 *      DK's pin) nor PB12 is configured or written.
 *   6. SystemClock_Config of that board's Template (Projects/NUCLEO-N657X0-Q/Templates/Template/FSBL/Src/main.c of
 *      the STM32CubeN6 package): supply, VOS1, HSI, switch to HSI if still on IC1 / IC2, PLL1 =
 *      HSI 64 MHz / 4 * 75 = 1200 MHz, CPU = IC1 / 2 = 600 MHz, AXI = IC2 / 3 = 400 MHz, IC6 / 4, IC11 / 3, AHB / 2,
 *      APB / 1 (HCLK 200 MHz and PCLKx 200 MHz as on the DK, so USART1 has the same kernel clock)
 * The serial port is the same on both boards: ST's board packages put COM1 on USART1, PE5 / PE6, AF7.
 */
#include "board.h"

#include "stm32n6xx_hal.h"

/* symbols of the Template linker script STM32N657X0HXQ_AXISRAM2_fsbl.ld */
extern char _estack[];        /* top of the stack, end of the RAM region */
extern char _end[];           /* start of the heap reserve, after .bss */
extern char _Min_Heap_Size[]; /* absolute symbol: the heap reserve in bytes */

#define STACK_PATTERN 0x5AFE57ACu
#define STACK_SCAN_PERIOD_MS 100u
#define STACK_SCAN_CHUNK_WORDS 64u      /* the serial port is checked after each chunk of an idle scan */
#define CYC100MS_SPIN_LIMIT 400000000u  /* gives up when SysTick does not advance */
#define UART_ERROR_FLAGS (UART_FLAG_ORE | UART_FLAG_FE | UART_FLAG_NE | UART_FLAG_PE)

volatile uint32_t board_fail_code = BOARD_FAIL_NONE;
volatile board_uart_errors_t board_uart_errors;

static UART_HandleTypeDef huart1;
static uint32_t stack_bottom;      /* lowest painted address (= MSPLIM) */
static uint32_t stack_painted_end; /* first address above the painted words */
static uint32_t stack_hwm;         /* bytes from the top of the stack to the lowest word found changed */
static uint32_t stack_scan_tick;
static void (*stack_hook)(uint32_t stack_used);
static uint32_t crit_depth;
static uint32_t crit_primask;

void SysTick_Handler(void);

/* ---- failure -------------------------------------------------------------------------------------------- */
void board_fail(uint32_t code)
{
    __disable_irq();
    board_fail_code = code;
    SCB_CleanDCache(); /* so that a debugger reading RAM sees the code */
    for (;;) {
        __NOP();
    }
}

/* ---- stack ---------------------------------------------------------------------------------------------- */
void board_stack_paint(void)
{
    const uint32_t top = (uint32_t)_estack;
    const uint32_t floor = ((uint32_t)_end + (uint32_t)_Min_Heap_Size + 7u) & ~7u;
    uint32_t bottom = (top - BOARD_STACK_RESERVE_BYTES) & ~7u;
    uint32_t primask, end, p;

    if (bottom < floor) {
        bottom = floor;
    }
    primask = __get_PRIMASK();
    __disable_irq();
    /* The vendor startup sets MSPLIM = _estack - _Min_Stack_Size (2 kB); the replay server needs about 4 kB. */
    __set_MSPLIM(bottom);
    end = (__get_MSP() - 64u) & ~3u; /* stay clear of the frames that are live now */
    for (p = bottom; p < end; p += 4u) {
        *(volatile uint32_t *)p = STACK_PATTERN;
    }
    stack_bottom = bottom;
    stack_painted_end = end;
    stack_hwm = top - end;
    __set_PRIMASK(primask);
}

static int uart_rx_pending(void)
{
    return (huart1.Instance->ISR & UART_FLAG_RXFNE) != 0u;
}

/* lowest changed word of the painted area; returns 0 when an abortable scan gave way to a waiting byte */
static int stack_scan(int abortable)
{
    const volatile uint32_t *p = (const volatile uint32_t *)stack_bottom;
    const volatile uint32_t *const end = (const volatile uint32_t *)stack_painted_end;
    uint32_t n = 0;
    uint32_t used;

    while (p < end && *p == STACK_PATTERN) {
        ++p;
        if (abortable && (++n % STACK_SCAN_CHUNK_WORDS) == 0u && uart_rx_pending()) {
            return 0;
        }
    }
    used = (uint32_t)_estack - (uint32_t)p;
    if (used > stack_hwm) {
        stack_hwm = used;
    }
    return 1;
}

uint32_t board_stack_used(void)
{
    (void)stack_scan(0);
    return stack_hwm;
}

void board_set_stack_hook(void (*hook)(uint32_t stack_used))
{
    stack_hook = hook;
}

/* called by board_uart_read while no byte is waiting */
static void idle_poll(void)
{
    const uint32_t now = HAL_GetTick();
    uint32_t before;

    if ((now - stack_scan_tick) < STACK_SCAN_PERIOD_MS) {
        return;
    }
    stack_scan_tick = now;
    before = stack_hwm;
    if (stack_scan(1) && stack_hwm != before && stack_hook != 0) {
        stack_hook(stack_hwm);
    }
}

/* ---- clocks and supplies -------------------------------------------------------------------------------- */
#ifdef SFAN_BOARD_NUCLEO_N657X0_Q
/* SystemClock_Config of Projects/NUCLEO-N657X0-Q/Templates/Template/FSBL/Src/main.c of the STM32CubeN6 package
 * (GitHub, branch main): CPU 600 MHz, AXI 400 MHz, NPU 300 MHz, AXISRAM3..6 400 MHz, HCLK 200 MHz,
 * PCLKx 200 MHz. No supply pin is driven (header comment, step 5). */
#define CLOCK_VOLTAGE_SCALE PWR_REGULATOR_VOLTAGE_SCALE1
#define CLOCK_PLL1_M 4
#define CLOCK_PLL1_N 75
#define CLOCK_IC1_DIVIDER 2
#define CLOCK_IC2_DIVIDER 3
#define CLOCK_IC6_DIVIDER 4
#define CLOCK_IC11_DIVIDER 3
#else
/* SystemClock_Config of Projects/STM32N6570-DK/Templates/Template/FSBL/Src/main.c (CUBEN6 v1.4.1): CPU 800 MHz,
 * AXI 400 MHz, NPU 200 MHz, AXISRAM3..6 400 MHz, HCLK 200 MHz, PCLKx 200 MHz */
#define CLOCK_VOLTAGE_SCALE PWR_REGULATOR_VOLTAGE_SCALE0
#define CLOCK_PLL1_M 8
#define CLOCK_PLL1_N 100
#define CLOCK_IC1_DIVIDER 1
#define CLOCK_IC2_DIVIDER 2
#define CLOCK_IC6_DIVIDER 4
#define CLOCK_IC11_DIVIDER 2

/* BSP_SMPS_Init(SMPS_VOLTAGE_OVERDRIVE) of stm32n6570_discovery.c: PF4 push-pull output, high */
static void smps_overdrive(void)
{
    GPIO_InitTypeDef gpio = {0};

    __HAL_RCC_GPIOF_CLK_ENABLE();
    gpio.Pin = GPIO_PIN_4;
    gpio.Mode = GPIO_MODE_OUTPUT_PP;
    gpio.Pull = GPIO_NOPULL;
    gpio.Speed = GPIO_SPEED_FREQ_VERY_HIGH;
    HAL_GPIO_Init(GPIOF, &gpio);
    HAL_GPIO_WritePin(GPIOF, GPIO_PIN_4, GPIO_PIN_SET);
}
#endif

/* SystemClock_Config of the Template of the board (the constants above) */
static void clock_config(void)
{
    RCC_OscInitTypeDef osc = {0};
    RCC_ClkInitTypeDef clk = {0};

    if (HAL_PWREx_ConfigSupply(PWR_EXTERNAL_SOURCE_SUPPLY) != HAL_OK) {
        board_fail(BOARD_FAIL_SUPPLY);
    }
    if (HAL_PWREx_ControlVoltageScaling(CLOCK_VOLTAGE_SCALE) != HAL_OK) {
        board_fail(BOARD_FAIL_VOS);
    }

    /* HSI on */
    osc.OscillatorType = RCC_OSCILLATORTYPE_HSI;
    osc.HSIState = RCC_HSI_ON;
    osc.HSIDiv = RCC_HSI_DIV1;
    osc.HSICalibrationValue = RCC_HSICALIBRATION_DEFAULT;
    osc.PLL1.PLLState = RCC_PLL_NONE;
    osc.PLL2.PLLState = RCC_PLL_NONE;
    osc.PLL3.PLLState = RCC_PLL_NONE;
    osc.PLL4.PLLState = RCC_PLL_NONE;
    if (HAL_RCC_OscConfig(&osc) != HAL_OK) {
        board_fail(BOARD_FAIL_HSI);
    }

    /* switch to HSI first if CPU or system bus still run from IC1 / IC2_IC6_IC11 */
    HAL_RCC_GetClockConfig(&clk);
    if (clk.CPUCLKSource == RCC_CPUCLKSOURCE_IC1 || clk.SYSCLKSource == RCC_SYSCLKSOURCE_IC2_IC6_IC11) {
        clk.ClockType = (RCC_CLOCKTYPE_CPUCLK | RCC_CLOCKTYPE_SYSCLK);
        clk.CPUCLKSource = RCC_CPUCLKSOURCE_HSI;
        clk.SYSCLKSource = RCC_SYSCLKSOURCE_HSI;
        if (HAL_RCC_ClockConfig(&clk) != HAL_OK) {
            board_fail(BOARD_FAIL_TO_HSI);
        }
    }

    /* PLL1 = 64 MHz / M * N (DK: / 8 * 100 = 800 MHz, Nucleo: / 4 * 75 = 1200 MHz) */
    osc.OscillatorType = RCC_OSCILLATORTYPE_NONE;
    osc.PLL1.PLLState = RCC_PLL_ON;
    osc.PLL1.PLLSource = RCC_PLLSOURCE_HSI;
    osc.PLL1.PLLM = CLOCK_PLL1_M;
    osc.PLL1.PLLN = CLOCK_PLL1_N;
    osc.PLL1.PLLFractional = 0;
    osc.PLL1.PLLP1 = 1;
    osc.PLL1.PLLP2 = 1;
    osc.PLL2.PLLState = RCC_PLL_NONE;
    osc.PLL3.PLLState = RCC_PLL_NONE;
    osc.PLL4.PLLState = RCC_PLL_NONE;
    if (HAL_RCC_OscConfig(&osc) != HAL_OK) {
        board_fail(BOARD_FAIL_PLL1);
    }

    /* DK: CPU 800 MHz, NPU 200 MHz. Nucleo: CPU 600 MHz, NPU 300 MHz. Both: AXI 400 MHz, AXISRAM3..6 400 MHz,
     * HCLK 200 MHz, PCLKx 200 MHz */
    clk.ClockType = RCC_CLOCKTYPE_CPUCLK | RCC_CLOCKTYPE_HCLK | RCC_CLOCKTYPE_SYSCLK | RCC_CLOCKTYPE_PCLK1 |
                    RCC_CLOCKTYPE_PCLK2 | RCC_CLOCKTYPE_PCLK5 | RCC_CLOCKTYPE_PCLK4;
    clk.CPUCLKSource = RCC_CPUCLKSOURCE_IC1;
    clk.SYSCLKSource = RCC_SYSCLKSOURCE_IC2_IC6_IC11;
    clk.AHBCLKDivider = RCC_HCLK_DIV2;
    clk.APB1CLKDivider = RCC_APB1_DIV1;
    clk.APB2CLKDivider = RCC_APB2_DIV1;
    clk.APB4CLKDivider = RCC_APB4_DIV1;
    clk.APB5CLKDivider = RCC_APB5_DIV1;
    clk.IC1Selection.ClockSelection = RCC_ICCLKSOURCE_PLL1;
    clk.IC1Selection.ClockDivider = CLOCK_IC1_DIVIDER;
    clk.IC2Selection.ClockSelection = RCC_ICCLKSOURCE_PLL1;
    clk.IC2Selection.ClockDivider = CLOCK_IC2_DIVIDER;
    clk.IC6Selection.ClockSelection = RCC_ICCLKSOURCE_PLL1;
    clk.IC6Selection.ClockDivider = CLOCK_IC6_DIVIDER;
    clk.IC11Selection.ClockSelection = RCC_ICCLKSOURCE_PLL1;
    clk.IC11Selection.ClockDivider = CLOCK_IC11_DIVIDER;
    if (HAL_RCC_ClockConfig(&clk) != HAL_OK) {
        board_fail(BOARD_FAIL_CLOCKS);
    }
}

/* ---- serial port ---------------------------------------------------------------------------------------- */
/* MSP of USART1, from HAL_UART_MspInit of UART_HyperTerminal_IT (kernel clock) and UART_MspInit of the BSP (pins);
 * no NVIC line is enabled: the port is polled. */
void HAL_UART_MspInit(UART_HandleTypeDef *huart)
{
    GPIO_InitTypeDef gpio = {0};
    RCC_PeriphCLKInitTypeDef pclk = {0};

    if (huart->Instance != USART1) {
        return;
    }
    pclk.PeriphClockSelection = RCC_PERIPHCLK_USART1;
    pclk.Usart1ClockSelection = RCC_USART1CLKSOURCE_PCLK2;
    if (HAL_RCCEx_PeriphCLKConfig(&pclk) != HAL_OK) {
        board_fail(BOARD_FAIL_UART_CLOCK);
    }
    __HAL_RCC_USART1_CLK_ENABLE();
    __HAL_RCC_GPIOE_CLK_ENABLE();
    /* PE5 = USART1_TX, PE6 = USART1_RX */
    gpio.Pin = GPIO_PIN_5 | GPIO_PIN_6;
    gpio.Mode = GPIO_MODE_AF_PP;
    gpio.Pull = GPIO_PULLUP;
    gpio.Speed = GPIO_SPEED_FREQ_HIGH;
    gpio.Alternate = GPIO_AF7_USART1;
    HAL_GPIO_Init(GPIOE, &gpio);
}

/* 8N1, oversampling 16, no hardware flow control, FIFO mode */
static void uart_init(uint32_t baud)
{
    huart1.Instance = USART1;
    huart1.Init.BaudRate = baud;
    huart1.Init.WordLength = UART_WORDLENGTH_8B;
    huart1.Init.StopBits = UART_STOPBITS_1;
    huart1.Init.Parity = UART_PARITY_NONE;
    huart1.Init.Mode = UART_MODE_TX_RX;
    huart1.Init.HwFlowCtl = UART_HWCONTROL_NONE;
    huart1.Init.OverSampling = UART_OVERSAMPLING_16;
    huart1.Init.OneBitSampling = UART_ONE_BIT_SAMPLE_DISABLE;
    huart1.Init.ClockPrescaler = UART_PRESCALER_DIV1;
    huart1.AdvancedInit.AdvFeatureInit = UART_ADVFEATURE_NO_INIT;
    if (HAL_UART_Init(&huart1) != HAL_OK) {
        board_fail(BOARD_FAIL_UART_INIT);
    }
    if (HAL_UARTEx_SetTxFifoThreshold(&huart1, UART_TXFIFO_THRESHOLD_1_8) != HAL_OK ||
        HAL_UARTEx_SetRxFifoThreshold(&huart1, UART_RXFIFO_THRESHOLD_1_8) != HAL_OK ||
        HAL_UARTEx_EnableFifoMode(&huart1) != HAL_OK) {
        board_fail(BOARD_FAIL_UART_FIFO);
    }
}

/* clear the error flags; an overrun loses bytes, the CRC of the frame catches it and the PC tool resends */
static void uart_clear_errors(uint32_t isr)
{
    if ((isr & UART_FLAG_ORE) != 0u) {
        board_uart_errors.overrun++;
    }
    if ((isr & UART_FLAG_FE) != 0u) {
        board_uart_errors.framing++;
    }
    if ((isr & UART_FLAG_NE) != 0u) {
        board_uart_errors.noise++;
    }
    if ((isr & UART_FLAG_PE) != 0u) {
        board_uart_errors.parity++;
    }
    huart1.Instance->ICR = UART_CLEAR_OREF | UART_CLEAR_FEF | UART_CLEAR_NEF | UART_CLEAR_PEF;
}

int board_uart_read(void *ctx, uint8_t *buf, uint32_t n)
{
    USART_TypeDef *const u = huart1.Instance;

    (void)ctx;
    while (n > 0u) {
        const uint32_t isr = u->ISR;
        if ((isr & UART_ERROR_FLAGS) != 0u) {
            uart_clear_errors(isr);
        }
        if ((isr & UART_FLAG_RXFNE) != 0u) {
            *buf++ = (uint8_t)(u->RDR & 0xFFu);
            --n;
        } else {
            idle_poll();
        }
    }
    return 0;
}

int board_uart_write(void *ctx, const uint8_t *buf, uint32_t n)
{
    USART_TypeDef *const u = huart1.Instance;

    (void)ctx;
    while (n > 0u) {
        while ((u->ISR & UART_FLAG_TXFNF) == 0u) {
        }
        u->TDR = *buf++;
        --n;
    }
    return 0;
}

/* ---- cycle counter and critical sections ---------------------------------------------------------------- */
static void cycle_counter_init(void)
{
    DCB->DEMCR |= DCB_DEMCR_TRCENA_Msk;
    DWT->CTRL &= ~DWT_CTRL_CYCDISS_Msk; /* count in the Secure state too */
    DWT->CYCCNT = 0u;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
    ARM_PMU_Enable(); /* PMU_CCNTR is an alias of DWT_CYCCNT */
    ARM_PMU_CNTR_Enable(PMU_CNTENSET_CCNTR_ENABLE_Msk);
}

uint32_t board_cycles(void *ctx)
{
    (void)ctx;
    return DWT->CYCCNT;
}

void board_critical_enter(void *ctx)
{
    const uint32_t primask = __get_PRIMASK();

    (void)ctx;
    __disable_irq();
    if (crit_depth == 0u) {
        crit_primask = primask;
    }
    ++crit_depth;
}

void board_critical_exit(void *ctx)
{
    (void)ctx;
    if (crit_depth == 0u) {
        return;
    }
    --crit_depth;
    if (crit_depth == 0u) {
        __set_PRIMASK(crit_primask);
    }
}

/* ---- self checks ---------------------------------------------------------------------------------------- */
uint32_t board_cpu_hz(void)
{
    return HAL_RCC_GetCpuClockFreq();
}

uint32_t board_mvfr0(void)
{
    return FPU->MVFR0;
}

uint32_t board_cyc100ms(void)
{
    uint32_t t0 = HAL_GetTick();
    uint32_t spins = 0;
    uint32_t c0, c1;

    while (HAL_GetTick() == t0) { /* start on a tick edge */
        if (++spins > CYC100MS_SPIN_LIMIT) {
            return 0u;
        }
    }
    t0 = HAL_GetTick();
    c0 = DWT->CYCCNT;
    spins = 0;
    while ((HAL_GetTick() - t0) < 100u) {
        if (++spins > CYC100MS_SPIN_LIMIT) {
            return 0u;
        }
    }
    c1 = DWT->CYCCNT;
    return c1 - c0;
}

/* ---- setup ---------------------------------------------------------------------------------------------- */
void board_init(uint32_t baud)
{
    /* 1. caches */
    MEMSYSCTL->MSCR |= MEMSYSCTL_MSCR_ICACTIVE_Msk;
    SCB_EnableICache();
    MEMSYSCTL->MSCR |= MEMSYSCTL_MSCR_DCACTIVE_Msk;
    SCB_EnableDCache();

    /* 2. HAL: SysTick at 1 ms from the present clock */
    if (HAL_Init() != HAL_OK) {
        board_fail(BOARD_FAIL_HAL_INIT);
    }

    /* 3. bus clocks, supplies */
    RCC->BUSENSR = 0xFFFFFFFFu;
    HAL_PWREx_EnableVddA();
    HAL_PWREx_EnableVddIO2();
    HAL_PWREx_EnableVddIO3();
    HAL_PWREx_EnableVddIO4();
    HAL_PWREx_EnableVddIO5();
    __HAL_RCC_PWR_CLK_ENABLE();
    if (HAL_PWREx_ConfigSupply(PWR_EXTERNAL_SOURCE_SUPPLY) != HAL_OK) {
        board_fail(BOARD_FAIL_SUPPLY);
    }
    if (HAL_PWREx_GetSupplyConfig() != PWR_EXTERNAL_SOURCE_SUPPLY) {
        board_fail(BOARD_FAIL_SUPPLY_CHECK);
    }

    /* 4. CPU and system clock back to HSI before the PLL is touched */
    __HAL_RCC_CPUCLK_CONFIG(RCC_CPUCLKSOURCE_HSI);
    __HAL_RCC_SYSCLK_CONFIG(RCC_SYSCLKSOURCE_HSI);

#ifdef SFAN_BOARD_NUCLEO_N657X0_Q
    /* 5. no supply pin is driven on this board (revision A has none documented, see the header comment) */
#else
    /* 5. VDDCORE overdrive, before the frequency is raised */
    smps_overdrive();
#endif

    /* 6. the clock tree of the board's Template (DK: VOS0, CPU 800 MHz. Nucleo: VOS1, CPU 600 MHz) */
    clock_config();

    /* 7. serial port */
    uart_init(baud);

    /* 8. cycle counter */
    cycle_counter_init();
}

void SysTick_Handler(void)
{
    HAL_IncTick();
}
