# AGENTS.md — T-Edge sensor glove

A sensor glove for sign language (ASL), a graduation project. It measures finger bend (5 conductive-thread sensors) and hand
orientation (BNO055) and streams to the PC over **Bluetooth or USB**. The glove can run on a battery.

**Current target: about 50 words on the PC,** then the same model on the ESP32. Method, ideas tried, stages and
test rules: [docs/50 word target.md](<docs/50 word target.md>). **Read it before starting on model work;** the plan is guidance,
not a limit. New models that could be added to DTW: [docs/model ideas.md](<docs/model ideas.md>).
Hardware: [docs/HARDWARE.md](docs/HARDWARE.md). Sensor tests: [docs/FINDINGS.md](docs/FINDINGS.md).

## Status (23 December 2026)

- **Data:** Fuat only, 20 words × 4 rounds = 80 takes, all in one evening, recalibrated for every round.
- The first 40 takes (10 words, 3 each by Furkan, 1 each by Fuat) are archived in `old_recordings/`: the glove changed afterwards
  (battery etc.). **Do not use them for training, templates or tests, and do not delete them.**
- On those takes: 100% when a person is tested against their own takes; against the other person's takes DTW 35/40, the convolution
  model about 39/40. Not confirmed on the new takes.
- **Best model: fused DTW** (`tools/fusion_lab/excuse.py`). It corrects the finger scale itself before comparing: from the flat hand
  on the table, from the hand's rotation, and from a small "excuse" that each word pays for. Each round against the other three: 80/80;
  the version (without the excuse) trained on the first three rounds and tested once on round 4: 20/20. With that round's calibration
  removed, the DTW in the recorder page gets 67/80 and this model 80/80.
- This model is **not in the recorder page and has not been tried live with the glove**; the page still uses `dtw_core.py`.
- Results: `docs/model ideas.md`. Short report: `docs/report/index.html`.
- It is **not proven on real takes** that the fused model beats the DTW + convolution average (both 80/80); the difference shows only
  on made-up words. Do not present made-up word results as accuracy.
- **Round 5 is for testing only:** the model and settings are frozen before recording, tried once, and the round is not used in training.
- **Next:** put the fused model into the recorder page; round 5 (test only, on another day); new words that resemble each other;
  try numbers of points per sign other than 50. Details: `docs/model ideas.md`, "Next".

## Working rules

- Speak **Turkish** with the user. Explain hardware terms in plain words.
- Do not hand the user a list of "do this" instructions: **if a tool can do the job, build the tool and run it.**
  The only things the user should have to do by hand are put on the glove and move.
- The recorder page's interface is in **English**; new text should also be English, short, one clear command at a time.
- **The point of the visualisation is to see what the sensor really measures.** Do not add corrections that hide the raw behaviour
  (thresholding, a calibration that drifts by itself); the raw channels always go into the recording. The fused model's finger
  correction stays inside the model.
- **The model is trained on raw volts (or unclipped u)**, not on the 0–1 values shown on screen.
- **Reports** should be technical and short: no animations, decoration or sales talk; only results from real takes; every test and
  column name explained with a short example; the report must make sense on its own. Do not explain DTW, trees or convolution with metaphors.
- `recordings/`, `old_recordings/` and `data/diagnostics/` are raw measurements: do not change or overwrite them.
- Only one program can hold COM6 at a time, and only one client can connect over Bluetooth. If it is busy, tell the user;
  **do not kill processes** (except ones you started).
- After a change, verify without the glove: `py_compile` + `dtw_sign.py eval` for Python; "Demo (no glove)" for the page.
  If it was not tried with the glove, say so clearly.

## Hardware summary

- ESP32-S3-MINI-1. ADC: 0x48 = ADS1015 (1 mV/step): index, middle, ring, pinky; 0x49 = ADS1115 (125 µV/step):
  thumb. BNO055 @0x29. I2C SDA=7, SCL=6. **COM6** over USB, **TEdge-Glove** over Bluetooth.
- **The voltage drops** when a finger bends. Finger → input: thumb **B0**, index **A1**, middle **A0**, ring **A2**, pinky **A3**
  (`glove_io.DEFAULT_MAP = [4, 1, 0, 2, 3]`).
- The model uses the five fingers separately. The glove is worn on the **left hand**.

## Repo layout

```
firmware/GloveStream/       ESP32 firmware v6: raw stream, USB + Bluetooth, no filter
firmware/flash.bat          build + upload (COM6) + write the first 8 s of output to flash_log.txt
firmware/DTWFitCheck/       old C++ DTW trial for the ESP32 (memory/speed test); starting point for stage 5
Start recorder.bat          double-click: starts tools/sign_server.py and opens the page
tools/sign_server.py        opens the recorder page, writes to recordings/, returns the DTW guess
tools/dtw_core.py           DTW model: features, trimming, DTW, templates; pure Python
tools/dtw_sign.py           DTW tests: eval, test, templates, split, compare, search, classify
tools/model_lab.py          DTW / convolution / style translator comparison (needs numpy + scikit-learn)
tools/model_sweep/          89 model trials, exam and closest words (also needs numba; fixed to rounds 1–3)
tools/fusion_lab/           fused models and hard tests (also needs numba; fixed to rounds 1–4; guide: top of core.py)
tools/flex_diag.py          sensor health: live plot + guided tests (USB)
tools/flex_ohm.py           shows finger resistance (Ω) live (USB)
tools/glove_io.py           USB connection and line parsing for those two tools
web/sign_recorder.html      recorder page: connect, calibrate, record, replay, delete (uses three.min.js)
recordings/<word>/          MODEL DATA: <word>_<person>_YYYYMMDD_HHMMSS.csv + .json
old_recordings/             archive: the first 40 takes, not used anywhere
data/diagnostics/           flex_diag and old stress test recordings (see FINDINGS.md)
docs/                       plan, hardware, sensor findings, model results
docs/report/                model report: what was tried on the 80 real takes and the results (index.html)
```

## Commands (Windows, PowerShell)

```powershell
python tools\sign_server.py                    # recorder page: http://127.0.0.1:8770 (Chrome or Edge)
python tools\dtw_sign.py eval                  # every take against all other takes
python tools\dtw_sign.py templates --holdout person --who-default furkan   # new-person test (session: new wearing)
#   --who-default: the first "you" take has no name; without this it leaks into the templates and the result looks better than it is
python tools\dtw_sign.py split --templates "who!=fuat" --queries "who=fuat"   # pick template and test takes by hand
python tools\model_lab.py                      # all candidate models, ~30 s
python tools\flex_diag.py --port COM6          # sensor tests; saved to: data\diagnostics\<time>\
firmware\flash.bat                             # build + upload firmware (first build ~10 min because of Bluetooth)
```

## Data stream (125 Hz)

USB line (115200 baud):
`D,seq,t_ms,a0,a1,a2,a3,b0,b1,b2,b3,ax,ay,az,qw,qx,qy,qz,SGAM,flags,busy_us`
— a*/b* in microvolts (−999999 = not read; B1..B3 are always −999999). flags: bit0/1 ADC missing, bit2 BNO missing, bit3 frame
started late, bit4 read error, bit5 full scale. Quaternion and acceleration refresh at 50 Hz and repeat in between.
`INFO` / `CHIP` lines come at startup; the `i` command prints them again.

Bluetooth sends the same values in binary packets of 4 frames (compared: identical). UUIDs and packet
layout: header of `GloveStream.ino`.

## Model data

- **Recording plan:** 3 takes per word per person, over at least 2 separate wearings (glove taken off and recalibrated).
  "Use last calibration" is only for when the glove stayed on the hand; takes with the same calibration count as the same wearing in tests.
- **Choosing words:** there is no fixed list, words are picked while recording. The glove cannot measure where the hand is relative to
  the body, or whether the fingers are spread or crossed. A new word should be at least 2.5 times as far from the nearest word as two
  takes of the same word typically are from each other.
- **Templates are kept separate per person;** two people's takes are not merged into one average.
- **Success is measured on an unseen wearing and an unseen person.** Settings are frozen before looking at new takes.
- Every take starts with the palm flat and still on the table: the model gets the starting orientation and the finger correction from
  this. The existing takes end in the sign's last pose, without returning to the table.

CSV columns: `t_ms,f0..f4,uv0..uv4,v0..v4,m0..m4,mr_avg,mr_ring,mr_mid,ax,ay,az,qw,qx,qy,qz,sgam,flags`.
Order: thumb, index, middle, ring, pinky. `v` = raw volts (model input), `m` = averaged median of `v` over 170 ms,
`f` = display only. `.json`: person, `v_open` / `v_closed` calibration, mapping; after 22 December also
`cal_time`, `cal_reused`, `link` (bluetooth / usb), `lost_frames`.

## Open issues

- The outlier rule in `dtw_core.py` goes wrong when two people's data is mixed: it drops Fuat's take in 4 of 10 words.
  Until templates are built per person, do not use `dba*` / `medoid*` results on two-person data.
- Fuat and Furkan sign *you* differently (hand turned 83° apart); they should agree on one form.
- **The open hand + fist calibration** covers only half of the range the fingers use in signs (a third in the worst case).
- **To do:** look into three odd takes (finger or sensor?): *deaf_1* round 1 thumb, *milk* round 3 thumb, *must* round 3
  index. Do not delete them; the model recognises all three.
- **Middle finger contact fault** (glove side): downward jumps of 20–100 mV with the hand still. It did not affect results on 40 takes.
- Battery: type, running time and noise on battery are not documented. The firmware does not measure battery voltage.
