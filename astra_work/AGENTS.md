# AGENTS.md — T-Edge ASL Sensor Glove

A wearable sensor glove for American Sign Language (ASL) recognition (graduation project). Worn on the **left hand**, it measures finger bend on all 5 fingers (conductive-thread sensors read by external ADCs) and 3D hand orientation + linear acceleration (BNO055 IMU), streaming raw measurements at **125 Hz** to the PC over **Bluetooth LE or USB**. The glove runs on USB or battery.

## Project Goal (Clean Slate for Recognition)

**Build an ASL word-recognition system from scratch** using the hardware, recorder, and raw dataset in this repository:
1. **PC milestone:** Accurately recognise the **50 recorded one-handed ASL words** across different wearings/calibrations and across signers (`fuat` and `furkan`, plus unseen users with minimal or zero calibration), while **rejecting non-signs and unknown gestures** instead of always forcing a word label.
2. **Embedded milestone:** Port and run the final recognition algorithm directly on the glove's **ESP32-S3-MINI-1** microcontroller (**240 MHz** dual-core Xtensa LX7 with hardware single-precision FPU, **512 KB internal SRAM**, **8 MB quad Flash**, **no PSRAM**) with sub-second latency alongside BLE/sensor acquisition (streaming firmware currently uses ~30 KB RAM and ~617 KB Flash).

Recognition uses the frozen [Phase 2 champion](docs/PHASE2_CHAMPION.json). Preserve both frozen manifests and their pinned code.

---

## Dataset (`recordings/`) — Status as of 30 December 2026

- **513 raw takes across 50 one-handed ASL words**, recorded 22–30 December 2026 across **34 distinct calibration sessions (`cal_time`)**.
  - **`fuat`** recorded 313 takes covering all 50 words.
  - **`furkan`** recorded 200 takes covering all 50 words.
  - The one-time [Phase 3 exam](docs/FINAL_EXAM_RESULTS.md) is complete. The original 348 development takes supplied all enrollment. The 80 locked takes and 86 later Fuat takes were scored once. Keep these results fixed. Recorder predictions use separate enrollment and are not benchmark results.
- **Word inventory** in total (Fuat, Furkan) order
  - **Core 31 words** — `better` 13 (6,7), `friday` 13 (8,5), `deaf_1` 11 (6,5), `dog` 11 (6,5), `drink` 11 (6,5), `everyday` 11 (6,5), `hello` 11 (6,5), `hold` 11 (6,5), `I_love_you` 12 (7,5), `let_me_see` 12 (8,4), `light_2` 11 (7,4), `oh_I_see` 11 (7,4), `see` 12 (8,4), `soon_1` 12 (8,4), `thank_you` 11 (7,4), `hot` 10 (6,4), `like` 10 (6,4), `me` 10 (6,4), `milk` 10 (6,4), `must` 10 (6,4), `my` 10 (6,4), `this_it` 10 (6,4), `tomorrow` 10 (6,4), `water` 11 (7,4), `where` 10 (6,4), `who` 10 (6,4), `why` 9 (6,3), `will` 9 (6,3), `woman_2` 9 (6,3), `yes` 8 (6,2), `you` 8 (6,2).
  - **Intermediate 5 words** — `bed` 12 (6,6), `boy` 11 (6,5), `one` 10 (6,4), `please` 10 (6,4), `think_ponder` 10 (6,4).
  - **Newest 14 words** — `best` 10 (6,4), `dont_like` 10 (6,4), `eat_1` 10 (6,4), `we` 10 (6,4), `wrong_1` 10 (6,4), `always` 10 (6,4), `money_2` 9 (6,3), `point_index` 9 (6,3), `should` 9 (6,3), `something` 10 (6,4), `tell` 9 (6,3), `three` 9 (6,3), `toothbrush-ca` 9 (6,3), `understand` 9 (6,3).
- **Archived takes (`old_recordings/`):**
  - The earliest 40 takes (10 words: 30 Furkan, 10 Fuat) were recorded before the glove hardware/battery changed on 22 December. **Never use `old_recordings/` for training, validation, or testing, and do not delete them.**

### Official team benchmark

Use [team_benchmark.py](tools/phase3/team_benchmark.py) and the [shared split](docs/team_benchmark_split.csv). Compare the **filename** timestamp `YYYYMMDD_HHMMSS` strictly before `20261231_000000`. For each word, take the single latest eligible recording across both signers as test (50 total, 30 Fuat and 20 Furkan). All remaining eligible recordings form training (463 total, 283 Fuat and 180 Furkan). Ignore later recordings.

Only the literal team comparison permits overlap of wearings. Label it explicitly. The [disjoint control](docs/TEAM_BENCHMARK_RESULTS.md) keeps those same 50 queries, removes each query's whole `(who, cal_time)` group from training and calibration, and never enrolls any of the 50 test files. Use this cleaned inventory independently of the historical exam.

### File & Column Format

Each take consists of a `.csv` and a companion `.json` in `recordings/<word>/<word>_<who>_YYYYMMDD_HHMMSS.{csv,json}` (exception: ASL browser sign `hold_2` uses folder `hold`).

- **CSV columns (125 Hz, typically 1.1–2.5 s / 140–310 frames per take):**
  `t_ms,f0,f1,f2,f3,f4,uv0,uv1,uv2,uv3,uv4,v0,v1,v2,v3,v4,m0,m1,m2,m3,m4,mr_avg,mr_ring,mr_mid,ax,ay,az,qw,qx,qy,qz,sgam,flags`
  - **Finger order (`0..4`):** `0` = thumb (`B0`), `1` = index (`A1`), `2` = middle (`A0`), `3` = ring (`A2`), `4` = pinky (`A3`) (`glove_io.DEFAULT_MAP = [4, 1, 0, 2, 3]`).
  - `uv0..uv4`: raw ADC reading in microvolts.
  - `v0..v4`: raw volts (`uv / 1e6`). **Voltage drops when a finger bends.**
  - `m0..m4`: centred 170 ms rolling median of `v0..v4` (suppresses single-frame spikes/contact dips).
  - `f0..f4`: 0–1 display values clipped for the 3D hand visualiser. **Do not train solely on `f0..f4`** — real ASL signs routinely go well outside `[0, 1]` relative to open/fist calibration, so clipping discards peak bend and extension information. Use raw `v0..v4` or `m0..m4` together with `.json` calibration metadata.
  - `mr_avg`, `mr_ring`, `mr_mid`: optional combined middle+ring display helpers; all 5 individual sensors (`0..4`) are reliable on the current glove.
  - `ax, ay, az`: BNO055 linear acceleration (`m/s²`, gravity already subtracted by BNO055 fusion, in **sensor axes**). Sampled at **50 Hz** and repeated on intermediate 125 Hz frames.
  - `qw, qx, qy, qz`: BNO055 unit quaternion (`sensor → BNO world frame`, where world `z` is up and horizontal yaw depends on initial/magnetic heading; remember `q` and `-q` represent the same 3D rotation). Sampled at **50 Hz** and repeated in between.
  - `sgam`: 4-digit BNO055 internal calibration status (`System, Gyro, Accel, Mag`, each `0..3`).
  - `flags`: bitmask (`bit0` 0x48 missing, `bit1` 0x49 missing, `bit2` BNO055 missing, `bit3` frame started late — normal/harmless when `seq` has no gaps, `bit4` I2C read error, `bit5` ADC full scale).
- **JSON metadata fields:**
  - `word`, `who`, `timestamp`, `frames`, `duration_s`, `rate_hz`, `map`
  - `v_open`, `v_closed`: 5-element arrays (volts) from the user's open-hand and closed-fist calibration.
  - `cal_time`: ISO timestamp of the calibration. **All takes sharing the same `cal_time` belong to the same physical wearing of the glove** (`cal_reused: true` means the user reconnected without taking the glove off).
  - `cal_rounds`: per-round (`R1..R5`, weighted `1..5`) open/closed voltages; `thumb_separate: true` indicates takes where the thumb was calibrated in a separate 5-round open/folded step with the other 4 fingers straight (introduced 29 December).
  - `link` (`"bluetooth"` or `"usb"`), `lost_frames`, `mount_B` (sensor-to-hand axis quaternion from 90° calibration poses), `head_q` (display heading quaternion).

---

## Physical Domain Facts & Evaluation Rules

1. **Take protocol (start & end pose):**
   - Every take **starts with the palm flat and still on the table** (~0.2–0.4 s before lifting). This initial still window reveals both the user's starting hand orientation/heading (horizontal yaw depends on where the user sits in the room) and the current wearing's flat-hand finger voltages.
   - Every take **ends in the sign's final pose** without returning the hand to the table.
2. **Re-wearing shift & calibration limits (the main physical challenge):**
   - Taking the glove off and putting it back on (or wearing latex inner gloves, fabric relaxation, or 7–12% battery voltage drift over hours) shifts per-finger voltage baselines and ranges nearly as much as changing the sign itself.
   - Standard open-hand + fist calibration spans only **~1/2 (sometimes ~1/3 on the thumb)** of the voltage range fingers actually traverse during signs (in a tight fist the 4 fingers fill the palm and block the thumb from folding all the way, whereas signs like `hello` and `friday` fold the thumb flat across an open palm).
3. **Sensor observability limits (visually distinct ASL signs that look close to the glove):**
   - The glove **cannot** directly measure **where the hand is relative to the body** (forehead vs chin vs chest — double-integrating linear acceleration drifts by ~11–14 cm over a take) and **cannot** sense **finger splay or crossing** (`U` vs `V` vs `R`) or skin contact.
   - Watch out for naturally confusable groups (`see` vs `let_me_see`; `soon_1` / `friday` / `thank_you` / `light_2`; `I_love_you` vs `oh_I_see`) and inter-signer style differences (e.g. Fuat and Furkan signed `you` with hand orientation ~83° apart).
4. **Known raw data quirks (do not delete raw files):**
   - The cleaned inventory excludes the fist-start `yes_furkan_20261229_215629` and relabels `tomorrow_fuat_20261230_203138` as `water_fuat_20261230_203138`. Keep historical Phase 1-3 artifacts, including `docs/phase1_split.csv`, unchanged.
   - Middle finger has an intermittent glove-side 3V3 thread contact dip of 20–100 mV (~0.2–0.3 s RC recovery) even when still (see [docs/FINDINGS.md](docs/FINDINGS.md)).
   - Three early Fuat takes have atypical single-finger amplitudes (`deaf_1` take 1 thumb, `milk` take 3 thumb, `must` take 3 index).
5. **Strict evaluation rules (no data leakage):**
   - Takes recorded back-to-back in the **same wearing (`cal_time`)** have nearly identical sensor seating and make almost any method look near 100%. **Except for the literal team comparison above, never put takes from the same `(who, cal_time)` wearing in both train and validation/test.**
   - **Same-signer test:** Hold out entire wearings (`cal_time`), ideally across different times/days.
   - **Cross-signer test:** Hold out an entire person (`who`), testing both zero-shot and few-shot user adaptation.
   - **Open-set rejection test:** Hold out untaught words (or non-sign motions) and measure false-accept rate at a threshold that retains e.g. 95% of known signs.
   - Keep a locked final test split completely untouched during algorithm exploration and hyperparameter tuning.

---

## Working Rules

- Match the language of the user's prompt (English or Turkish); keep all code, comments, and technical documentation in English. Explain hardware terms in plain words.
- Do not hand the user a list of "do this" instructions: **if a tool can do the job, build the tool and run it.** The only things the user should have to do by hand are put on the glove and move.
- The recorder page's interface (`web/sign_recorder.html`) is in **English**; new UI text should also be English, short, one clear command at a time.
- **Visualisation shows what the sensors really measure.** Do not add hidden drift or thresholding to the recorded stream; raw channels always go into the recording. Any signal normalisation belongs inside the recognition pipeline.
- **Reports** must be technical and concise: no animations, decoration, metaphors, or sales talk; only results on real takes, with every metric and test split defined clearly. Do not present synthetic/chimera combinations as real sign accuracy.
- `recordings/`, `old_recordings/`, and `data/diagnostics/` are raw measurements: **never modify, overwrite, or delete them.**
- Only one program can hold **COM6** at a time, and only one client can connect over **Bluetooth**. If busy, tell the user; **do not kill processes** (except ones you started yourself).
- Verify changes without requiring the physical glove whenever possible (`py_compile` + unit/offline tests for Python; feed `"D,..."` frames to `handleLine(...)` on a test port with a copy of `recordings/` for `sign_recorder.html`), and state clearly if something was not yet tested with the physical glove.

---

## Hardware Summary

- **MCU:** ESP32-S3-MINI-1 (240 MHz dual-core, 512 KB SRAM, 8 MB Flash, no PSRAM). USB on **COM6**, BLE device name **TEdge-Glove**.
- **ADCs (I2C SDA=GPIO7, SCL=GPIO6):**
  - `0x48` = ADS1015 (12-bit, ±2.048 V, 1 mV/step): index (`A1`), middle (`A0`), ring (`A2`), pinky (`A3`).
  - `0x49` = ADS1115 (16-bit, ±4.096 V, 125 µV/step, continuous 860 SPS): thumb (`B0`).
- **IMU:** BNO055 @ `0x29` (50 Hz quaternion + 50 Hz linear acceleration).
- **Circuit:** `+3V3 ── R_flex (conductive thread) ──┬── R_bottom (~214 Ω) ── GND` (+ RC filter to ADC). Bending stretches the thread, increases `R_flex`, and **lowers voltage**.
- Full hardware & sensor test documentation: [docs/HARDWARE.md](docs/HARDWARE.md) and [docs/FINDINGS.md](docs/FINDINGS.md).

## Data Stream (125 Hz)

USB serial line (115200 baud):
`D,seq,t_ms,a0,a1,a2,a3,b0,b1,b2,b3,ax,ay,az,qw,qx,qy,qz,SGAM,flags,busy_us`
- `a*` / `b*` in microvolts (`-999999` = unread; `B1..B3` are always `-999999`).
- `INFO` / `CHIP` lines appear at boot; sending `i` prints them again.
- Bluetooth LE sends identical values packed 4 frames per binary notification (UUIDs & binary struct in `firmware/GloveStream/GloveStream.ino`).
- **Windows Bluetooth note:** Windows occasionally stops discovering BLE devices; `sign_server.py` triggers a background Windows BLE scan via `/api/wake` on **Connect Bluetooth** and stops it once connected.

## Repo Layout

```
firmware/GloveStream/       ESP32-S3 firmware v6: raw 125 Hz stream over USB + Bluetooth LE, no filter
firmware/flash.bat          build + upload (COM6) + log first 8 s of serial output to flash_log.txt
Start recorder.bat          double-click: starts tools/sign_server.py and the ASL word browser, opens both pages
tools/sign_server.py        local HTTP server for the recorder page (lists/saves/renames/deletes recordings/, wakes BLE, serves word videos)
tools/flex_diag.py          sensor health diagnostics: live plot + guided repeatability tests (USB)
tools/flex_ohm.py           live finger resistance (Ω) monitor (USB)
tools/glove_io.py           USB serial connection and D-line parser for diagnostic tools
web/sign_recorder.html      recorder UI: connect (BLE/USB), 5-round + separate thumb calibration, record, 3D replay, delete/rename
words/                      ASL word browser with 200 one-handed sign videos (http://127.0.0.1:8000, separate git repo)
recordings/<word>/          RAW DATASET: 50 words, 513 takes (.csv + .json)
old_recordings/             archive of first 40 pre-modification takes (do not use)
data/diagnostics/           raw sensor noise & open/fist repeatability logs (see docs/FINDINGS.md)
docs/HARDWARE.md            board, ADC/IMU wiring, divider circuit, firmware & build environment details
docs/FINDINGS.md            sensor repeatability, noise, latex inner-glove & middle-finger contact tests
```

## Commands (Windows, PowerShell)

```powershell
python tools\sign_server.py                    # recorder UI: http://127.0.0.1:8770 + ASL word browser (--no-words to skip)
python tools\flex_diag.py --port COM6          # live sensor diagnostics (USB); saves to data\diagnostics\<time>\
python tools\flex_ohm.py --port COM6           # live finger resistance in ohms (USB)
firmware\flash.bat                             # build + upload ESP32-S3 firmware (COM6)
```
