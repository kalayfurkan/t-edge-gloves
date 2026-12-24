# Hardware

What is known about the project's hardware. **Anything marked "unknown" is not documented yet.**

## Board

- Microcontroller: **ESP32-S3-MINI-1** module on a custom black PCB, USB-C. **COM6** on Windows.
  - Chip: ESP32-S3 (QFN56, rev v0.1), dual core + LP core, **240 MHz**, Wi-Fi + BT 5 (LE), 40 MHz crystal.
  - Flash: **8 MB** embedded quad flash (GigaDevice, `c8/4017`, 3.3 V). PSRAM: **none** (ESP32-S3FN8 profile;
    PSRAM is off in the firmware). SRAM: 512 KB internal.
  - USB: native USB-Serial/JTAG (CDC). Source: esptool output during upload + an old session note.
- ADC:
  - **0x48 = ADS1015 (12 bit)**: index, middle, ring, pinky.
  - **0x49 = ADS1115 (16 bit)**: thumb.
  - Confirmed by measurement (19 December, a separate chip test): 0x48 conversion time 8.3 ms @DR=000, lowest 4 bits always 0 → ADS1015; 0x49 123.8 ms, low bits in use → ADS1115. The 1 mV step is smaller than the noise (~2 mV) and finger differences are 100–260 mV: no need to resolder.
- IMU: **BNO055** (blue breakout), address **0x29** (the firmware tries 0x28 first).
- I2C: SDA = **GPIO7**, SCL = **GPIO6**. 100 kHz in the startup tests, 400 kHz while streaming, 50 ms timeout.
- The glove wires plug into the **6-pin female connector** on the edge of the board: 5 finger signals + 1 shared 3V3.
- Power: USB or **battery** (since 22 December). Battery type, capacity and running time are **unknown**; the firmware does not
  measure battery voltage. On battery, all five finger voltages dropped 7–12% in 3 hours (may be the battery, not proven): calibrate often.
- Bluetooth: 5 LE, device name **TEdge-Glove**, no pairing needed, one client at a time.
- Schematic / PCB files: **not in this repo**.

## Finger circuit (the same for every finger)

```
+3V3 ──[ R_flex (thread sensor) ]──┬──[ R_bottom: R9 / R11 / R13 / R15 / R17 ]── GND
                          (INx-1)  │
                                   └──[ R_series: R8 / R10 / R12 / R14 / R16 ]──┬── ADC input (INx)
                                                                                └──[ 1 µF ]── GND
```

- Voltage seen by the ADC: `V = Vcc · R_bottom / (R_flex + R_bottom)` → `R_flex = R_bottom · (Vcc − V) / V`.
  R_series and the 1 µF are only an RC filter (delay/smoothing); they do not change the DC value.
- When the finger bends, the thread stretches, R_flex rises and **the voltage drops.**
- R_bottom was measured as **214 Ω** on one finger (`tools/flex_ohm_config.json`, `rb`). The other fingers' R_bottom
  was not measured separately; the part values (R8–R17) are unknown.

## Finger → ADC input

| Finger | Input | Chip | Resolution | Reading |
|---|---|---|---|---|
| Thumb | B0 | 0x49 AIN0, ADS1115 | 125 µV (±4.096 V, v4) | continuous mode, 860 SPS, newest sample in every frame |
| Index | A1 | 0x48 AIN1, ADS1015 | 1 mV (±2.048 V) | single-shot, one after another |
| Middle | A0 | 0x48 AIN0, ADS1015 | 1 mV | single-shot, one after another |
| Ring | A2 | 0x48 AIN2, ADS1015 | 1 mV | single-shot, one after another |
| Pinky | A3 | 0x48 AIN3, ADS1015 | 1 mV | single-shot, one after another |

In code: `glove_io.DEFAULT_MAP = [4, 1, 0, 2, 3]`. Inputs B1–B3 of 0x49 are not read (unconnected).

**Middle finger: contact fault on the glove side** (20 December swap test: the middle finger's wire gave the same
jumps on the thumb input too; the board is fine). Details in FINDINGS.md. The model uses the five fingers separately; the fault did
not affect results on 40 takes.

## Frame contents

12 channels per frame: 5 flex + 3× linear acceleration (`m/s²`, sensor axes) and 4× unit quaternion
(`w, x, y, z`) from the BNO055.

## Firmware (GloveStream v6)

- ADC range: **0x48 ±2.048 V** (ADS1015, 1 mV/step), **0x49 ±4.096 V** (ADS1115, 125 µV/step). `fsV` (0x48) and `fsVB` (0x49) in the `INFO` line. `flags` bit5 when full scale is reached.
- Frame time **8 ms → 125 Hz**. The 4 channels of 0x48 are read one after another, waiting ~1350 µs per channel for the conversion
  (longer than the ADS1015 needs, but harmless; the rate stays 125 Hz). Every ADC address must answer at startup; if not, `flags` bit0/bit1.
- BNO055: Adafruit library, default fusion mode, external crystal on. One small read every 10 ms:
  quaternion and linear acceleration in turn (50 Hz each), calibration status once a second.
- No filter / normalisation: raw microvolts are streamed. Line format and flags: [AGENTS.md](../AGENTS.md).
- **Bluetooth:** the same frames in packets of 4, ~31 packets per second. 22 December test: 1,960 frames in 16 s, no loss,
  values identical to USB, longest pause 65 ms, latency in the browser ~12 ms. When the connection drops the board advertises
  again and the recorder page reconnects by itself.
- **On battery:** without USB nothing is waited for. An ADC that does not answer at startup is retried (the I2C bus is
  cleared first, then every 2 s).
- v5 (the one loaded on the board by Furkan, Bluetooth + Wi-Fi) never went into the repo. v6 uses the same Bluetooth name, UUIDs and
  packet layout; it has no Wi-Fi.
- The "started late" flag (bit3) is set on most frames, but no frames are lost; not investigated.

## Build environment

- arduino-cli from Arduino IDE 2:
  `%LOCALAPPDATA%\Programs\Arduino IDE\resources\app\lib\backend\resources\arduino-cli.exe`
- FQBN: `esp32:esp32:esp32s3:CDCOnBoot=cdc,FlashSize=8M,PSRAM=disabled` (esp32 core 3.3.12)
- Libraries (`Documents\Arduino\libraries`): Adafruit BNO055 1.6.4, Adafruit BusIO 1.17.4,
  Adafruit Unified Sensor 1.1.15.
- Program 617 KB (47%), RAM 30 KB (9%). The first build takes ~10 min because of the Bluetooth library, later ones ~2.5 min.

## Measured voltage ranges

Open hand 1.53–2.01 V, fist 1.39–1.86 V. The thumb reaches 2.014 V with the hand open, so its chip (0x49) is set to ±4.096 V;
the other fingers do not go above ~1.70 V, so theirs is ±2.048 V.

## Glove (since 18 December)

- Physical build (fabric, how the thread sensor is sewn, wire connections, shared 3V3 line): **unknown,
  should be documented.**
- Electrical behaviour: 5/5 fingers reliable, details in [FINDINGS.md](FINDINGS.md).
