// mic_pins.h -- INMP441 I2S microphone GPIOs, shared by music_3d, music_layered and mic_test.
// Wiring: VDD 3.3 V, GND, L/R to GND (left slot), SCK, WS and SD below. Override with -DMIC_SCK=N etc.
#pragma once

#ifndef MIC_SCK
#define MIC_SCK 14  // INMP441 SCK (bit clock)
#endif
#ifndef MIC_WS
#define MIC_WS 27  // INMP441 WS (word select)
#endif
#ifndef MIC_SD
#define MIC_SD 4  // INMP441 SD (data out)
#endif
