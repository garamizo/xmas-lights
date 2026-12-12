# Hardware

- ESP32 NodeMCU-32S.
- 450 WS2811 bulbs: 9 strings of 50, data on GPIO 13.
- Power supply for the strings, with power injected every 2 strings (directly from the supply) to avoid voltage
  drop along the daisy chain; otherwise colours shift (the colours that need more voltage suffer most). The
  ESP32, the strings and the supply share one ground. A 220 uF capacitor across the board's VIN and GND
  helps against brownouts. On this tree's supply the firmware runs at brightness 64 of 255 (255 browns out).
- Mind the data direction when connecting the strings: the board drives the input end.
- An INMP441 I2S MEMS microphone, facing the room, away from the LED power supply:

| INMP441 | ESP32 |
| ------- | ----- |
| VDD | 3.3 V |
| GND | GND |
| L/R | GND (left channel) |
| SCK | GPIO 14 |
| WS | GPIO 27 |
| SD | GPIO 4 |

The firmware enables the ESP32's pull-down on SD, so a loose data wire reads silence. Other pins:
`-DMIC_SCK=N`, `-DMIC_WS=N`, `-DMIC_SD=N` (defaults in `Arduino/common/mic_pins.h`).

## Bench tests

**Strip test.** `just pio /dev/ttyUSB0 strip_test` lights one 50-bulb block at a time for 1 s (all other bulbs
off), then the next block; every pass through the blocks uses the next colour (red, green, blue, white). Watch
the serial log with `pio device monitor -d Arduino/strip_test` (`block 3: bulbs 150-199, red`).

- Data pin: nothing lights on a wrong pin. Try another with `-DLED_PIN=5` (default 13); a pin that cannot drive
  LEDs (e.g. input-only GPIO 34-39) fails the build.
- Bulb count: the firmware only walks the bulbs it is built for (default 450, 9 blocks), so check it on the
  tree: block 0 starts at the first bulb, the last block ends at the last physical bulb, and no bulb stays dark.
  If in doubt, rerun with `-DLED_COUNT=500`: block 9 must light nothing.
- Fading: in the white pass, the far end of a block should not turn yellow or dim. Only 50 bulbs are lit at
  once, so this is not the calibration's all-on load.
- Colour clip (for tuning the calibration colours): build with the calibration brightness,
  `-DLED_BRIGHTNESS=N`, and film one full 32 s cycle (red, green, blue, white) from before the first block,
  camera resting still, room lit as for calibration, tree about half the frame.

**Microphone test** (USB power, no strip): `just mic-test /dev/ttyUSB0` flashes `Arduino/mic_test`, which lights
the board's onboard LED with the microphone level. Talk or clap about 30 cm away: the LED brightens and fades out
over about a second, and `pio device monitor -d Arduino/mic_test` prints the level once per second (it should
move by tens of dB between silence and a clap). Dark with sound: check the wiring (SD unplugged reads `-inf`),
then try `-DMIC_SLOT_RIGHT`. Blinking at 2 Hz: the I2S init failed (wrong pin; retried every 5 s) or no data
arrives; serial says which. If the LED is always dark or always full, move its range with
`-DMIC_TEST_FLOOR_DB=N` (default -75, LED off) and `-DMIC_TEST_FULL_DB=N` (default -30, full). It takes the same
`-DMIC_SCK/WS/SD` flags as the tree firmware.
