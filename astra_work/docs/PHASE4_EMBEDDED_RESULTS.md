# Phase 4 · ESP32-S3 glove recognition

## Deployment

[GloveRecognition](../firmware/GloveRecognition/) runs the frozen [Fuse-R int16 + Relative16](PHASE2_CHAMPION.json) model. The Pool / Quarter enrollment reserves 55 observations for cutoff calibration and refits on all 545 valid takes (50 words, 100 signer-word prototypes). Snapshot `1da12a29e797b433`, acceptance score ≤ 0.985970259. Enrollment replay checks implementation parity only. Use the [team benchmark](TEAM_BENCHMARK_RESULTS.md) for isolated-word accuracy.

The exporter writes read-only int16 prototypes, ridge weights, compact centroids, scales, kernels and verifier coefficients. The bounded inference path uses float32 scoring and double precision for the raw encoder and cohort moments. The acquisition loop and recognition worker on core 0 exchange ownership of a fixed 512-frame buffer. A 16,248-byte workspace and 29,056-byte capture state are included in static RAM. No allocation occurs in the model path. BLE, NVS and the OS use additional memory.

Arduino ESP32 3.3.12, `esp32:esp32:esp32s3:CDCOnBoot=cdc,FlashSize=8M,PSRAM=disabled`. This installed core links NimBLE through BLEDevice.h. The compiled partition table places app0 at 0x10000 with 3,145,728 bytes. The [v6 fallback](../firmware/GloveStream/) is unchanged.

## Measurements

The final app was uploaded to COM6 and verified by esptool. Arduino reports 950,861 bytes (30% of app0) and 75,368 bytes of static RAM. The padded app binary is 951,008 bytes. The int16 arrays, scales, coefficients, kernel bank and cutoff account for 291,780 bytes excluding strings, alignment and the replay fixture.

| Check | Result |
|---|---|
| Host replay, all 545 raw inputs against the frozen Python encoder and PC engine | 545/545 identical top five and acceptance. Maximum absolute differences across all 448 encoded values, 50 probabilities and verifier scores were zero. |
| Board replay, same 228-frame `I_love_you_fuat_20261222_224426` repeated 25 times | 25/25 passed expected label and verifier tolerance. Min / median / p95 / max 159.232 / 159.429 / 159.872 / 159.947 ms. |
| Simultaneous USB stream | 1,000 frames at 125.000 Hz, zero sequence gaps. Largest interval 9 ms, maximum sensor busy time 8,419 µs. |
| USB worker resources | Minimum free heap 153,600 bytes. Inference task stack high-water mark 8,304 bytes free out of 12,288. |
| Physical BLE test, Windows Bleak | 161 four-frame packets, 644 frames, zero gaps. STATUS and TEST succeeded. Replay 162.664 ms, free heap 153,096 bytes, minimum 152,376 bytes, minimum free worker stack 8,304 bytes. |
| USB idle diagnostic → PC live HTTP comparison | 181 frames, 1,440 ms. Board 168.919 ms, PC 2.273 ms. Identical top five, both rejected. Largest top-five probability difference 3.73e-9, score difference 4.27e-9. |

The USB diagnostic uses `PROBE` and `STOP` with temporary bench scaling. It does not modify NVS or constitute a signed-word trial. The first build averaged 123.121 Hz. Reducing the 0x48 ADS1015 wait from 1,350 to 1,050 µs restored the target rate on this hardware. The 0x49 ADS1115 stays in continuous mode. A near-static quaternion also exposed sign-sensitive rounding at Rocket's zero threshold. The final encoder uses compensated reference summation. PC live and board use the same wire encoder, with separate PC and embedded scoring implementations.

On-board replay exceeded the previous 31–108 ms estimate and met the sub-second goal. Hardware testing covered an idle glove and recorded replay. Manual and automatic use by a signer, return false-trigger rate, calibration persistence across a battery cycle, and live recognition accuracy remain unmeasured. Host tests covered FSM transitions and overflow, raw-frame replay, saved-mode regression, live HTTP input validation, UI controls, BLE fragment reassembly and comparison boundaries.

USB identity after reset, queried with `i`

```text
INFO,fw=7,adcA=0x48:ADS1015,adcB=0x49:ADS1115,bno=1,bnoAddr=0x29,rateHz=125,fsV=2.048,fsVB=4.096,ble=0
CHIP,0x48,ADS1015,conv_us=1062,err=0
CHIP,0x49,ADS1115,conv_us=2201,err=0
```

App SHA-256 `d2635b4f89c00344874b57c5b71cfe1d5503d3250b4fe9e7e83a7a7b3798726f`. Model header SHA-256 `4aed1ccabd7d7bfd680b3022da6f44382e95b4f889db222d3999d0ca441085e8`.

## Using the recorder

Launch **Start recorder.bat**, connect over USB or Bluetooth, and calibrate after putting on the glove. Reuse calibration only if the glove stayed on. Choose a mode and inference engine. Live gestures require no label and are never saved.

- **Record Training Data** keeps the original save and playback workflow.
- **Manual** — press Space with the hand open and flat on the desk. Wait about 0.3 s, sign once, then press Space in the final pose before lowering the hand.
- **Automatic** — press Start once with the hand flat. Wait for Ready. Sign, hold the final pose, then return to the same flat position. End the session with Space. Initial rest requires 48 stable samples. Six consecutive departure frames start a capture with 38 preceding samples. The endpoint requires 40 quiet samples and at least 88 captured frames. Return motion stays locked out until the open, stable pose matches the initial reference. Desk contact is inferred from sensor pose. This is isolated recognition.
- **ESP32-S3** classifies locally. **PC** uses board segmentation and sends only the selected interval to the local PC classifier. **Compare** shows both. The page uses the first sequence number, frame count and sample checksum to check alignment. PC live scoring uses the portable wire encoder and original PC champion on the same pinned enrollment. New saves do not update this enrollment. Missing or altered enrollment files block a fresh PC fit. The training-mode saved-take predictor remains separate.

## Transport and reproducibility

USB retains `D,...` and `i`. BLE service 7e0a0001 retains 0002 raw notify and 0003 info read. New 0004 accepts ASCII writes and 0005 notifies newline-delimited events, possibly split across packets. Both transports accept `CAL` with ten comma-separated microvolt integers (five open, five closed in thumb-first order), `START`, `STOP`, `AUTO`, `CANCEL`, `STATUS` and `TEST`. Changed calibration persists in NVS. Sessions over 512 samples (~4.1 s) fail explicitly. `E,RESULT` includes session ID, first sequence, count, duration in ms, checksum, inference µs, acceptance flag, score, threshold and five label/probability pairs. PC time excludes fitting and HTTP. Board time excludes capture, queueing, transport and display.

From the project root with Python 3.12, g++, Node and Arduino CLI installed, reproduce against the same 545-file snapshot. Export replaces the deployment tables and snapshot. Upload writes the connected board.

```powershell
python tools/phase4/export.py
g++ -O3 -std=c++17 -ffp-contract=off tools/phase4/parity.cpp -o build/phase4/parity.exe
build/phase4/parity.exe
g++ -O2 -std=c++17 tools/phase4/test_capture.cpp -o build/phase4/test_capture.exe
build/phase4/test_capture.exe
python tools/phase4/test_live.py
node tools/phase4/test_ui.js
tools/phase4/board.ps1 compile
tools/phase4/board.ps1 upload
tools/phase4/board.ps1 bench
tools/phase4/probe.ps1
python tools/phase4/probe.py
python tools/phase4/ble_test.py  # optional bleak 1.1.1
```
