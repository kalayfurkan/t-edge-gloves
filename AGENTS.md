# AGENTS.md — T-Edge sensor glove, Fable's classifier

A sensor glove for sign language (ASL), a graduation project. It measures finger bend (5 conductive-thread sensors) and hand
orientation (BNO055) and streams to the PC over Bluetooth or USB.

**This folder continues Fable's work and nothing else.** Fable was given only the recordings and this task: *build and train a classifier that
takes one recording and says which of the 50 words was signed; it should work for both people in the data*. It was given no plans, so that it
would not be biased. The earlier work lives in the separate folder `C:\Users\fuatk\Desktop\t-edge-gloves`.

Fable's report: [fable/REPORT.md](fable/REPORT.md). **Read it before any model work.**
Hardware: [docs/HARDWARE.md](docs/HARDWARE.md). Sensor tests: [docs/FINDINGS.md](docs/FINDINGS.md).

## Rules

- **The recordings are read only.** They are in `C:\Users\fuatk\Desktop\t-edge-gloves\recordings`. Read them from there; never write, rename, move or
  delete anything in it, by any tool, script or shell command, and do not copy them into this repo (a run makes its own converted copy in
  `runs/<name>/send_to_Fable/`; delete it when the run is finished, it can always be made again). `.claude/settings.json` blocks the
  edit tools there; for shell commands and scripts this rule is the only protection. Change nothing else in that folder either.
- **Do not bring in plans, models or results from the `t-edge-gloves` folder** (its `docs/`, `AGENTS.md` and `tools/` hold them).
- **`fable/` is Fable's delivery and never changes.** New work goes into `runs/<name>/`.
- New recordings are made with the recorder in the `t-edge-gloves` folder (`Start recorder.bat` there). People may be recording while you work,
  so counts change: look them up, do not rely on numbers in a text.
- Explain hardware terms in plain words. If a tool can do the job, build the tool and run it instead of handing over a list of instructions.
- Page text is in English, short, one clear command at a time.
- Reports are technical and short: no decoration or sales talk, only results from real recordings, every test and column name explained,
  no metaphors for how a model works. A report must make sense on its own.
- `data/diagnostics/` holds raw measurements: do not change them.
- **Do not train before Fuat says that all recordings are finished.** Git is local here: commit when it helps, **never push to GitHub**.
- Only one program can hold COM6 at a time, and only one client can connect over Bluetooth. If it is busy, tell the user;
  **do not kill processes** (except ones you started).
- After a change, verify without the glove (see "Commands") and say clearly if it was not tried with the glove.

## Status (30 December 2026)

- **Fable's model:** 133 numbers per recording (finger bend, tilt and hand direction in 8 time slices, plus movement statistics), then linear
  discriminant analysis with automatic shrinkage. Tested once on three glove sessions it had never seen: 65 of 68 right (Fuat 31/31, Furkan 34/37).
- **Its results were repeated exactly** on 30 December from the original recordings: the same tables and the same models (Python 3.12.7,
  scikit-learn 1.5.1; Fable used 1.9.1). Fable's input data was then deleted; it is not needed any more.
- **Fable had 251 recordings** (187 Fuat, 64 Furkan), up to 28 December 18:03; 14 words had a single recording and were never tested. Many more
  have been recorded since. Three of the 251 were deleted by Furkan on 29 December (one *always*, one *something*, one *you*); new runs do not have them.
- `Try Fable model.bat` uses `fable/model.joblib`. Checked with recorded signals played through the page, **not yet with the glove**.

## Next: train again when all recordings are finished (only when Fuat asks)

The prompt for it: [docs/next chat prompt.md](<docs/next chat prompt.md>). The same way as Fable, in this order:

1. **Split first, from `metadata.csv` alone**, before looking at any signal or any answer of a model:
   `python tools\fable_run.py <name> --steps split`. This makes `runs/<name>/` with all recordings there are and a copy of Fable's scripts.
   **Test set (Fuat, 30 December):** one recording per word, the last one recorded before midnight at the end of 30 December 2026 (time stamp earlier
   than `20261231_000000`), whoever signed it. Everything else is training. Write this rule into `runs/<name>/work/01_make_split.py` and run the step again.
2. **Choose on the development recordings only** (`--steps dev`, about 20 minutes): leave out one session at a time.
3. **Write the plan down** in `runs/<name>/work/out/PLAN_BEFORE_TEST.md`: the recipe, the main result, the breakdowns.
4. **Open the test once** (`--steps test`). Change nothing afterwards.
5. **Train the delivered model on everything** (`--steps final`) and write the report, with the same parts as Fable's.

To decide or change in the run's copy of the scripts:
- **Test set.** `01_make_split.py` holds out Fable's whole sessions (`TEST_CALS`: `cal_11`, `cal_20`, `cal_21`). Replace this with the rule in step 1.
  Most test recordings then share their glove session with training recordings of other words, so the test is easier than Fable's was. That is why the
  prompt also asks for the strict result, and why the group names in `03_final_test.py` ("new session") are no longer right.
- **Already seen:** on 30 December, while the tools were checked, Fable's delivered model was run over the newer recordings of 28 and 29 December (up to
  `cal_28`) and the answers were on screen. They were not counted, and nothing was chosen from them.
- `02_dev_experiments.py` and `02b_robustness.py` leave out all of person_2's sessions together ("new person"), because person_2 had one development
  session then. They know two people only.
- Texts with fixed numbers: "183" in `03_final_test.py`, "all 251 recordings" in `04_train_final.py`, "2 days after" in the group names of `03`.
- To use the new model on the page and in `fable_guess.py`: set `MODEL_DIR` in `tools/fable_guess.py`.

## Repo layout

```
fable/                      Fable's delivery, unchanged: report, code, model.joblib (all 251), model_tested.joblib (the tested one), results in out/
runs/<name>/                a new training: send_to_Fable/ (its data, not in git) and work/ (scripts, models, out/)
tools/fable_data.py         recordings -> the data format Fable's scripts read; holds the path of the recordings
tools/fable_run.py          runs Fable's steps in runs/<name>/
tools/fable_guess.py        the model on one recording of the glove recorder (fable/predict.py reads only Fable's format)
Try Fable model.bat         double-click: starts tools/sign_server.py and opens the page
tools/sign_server.py        serves the page, the recordings (read only) and the model's guesses
web/sign_recorder.html      the page: connect, calibrate, try a sign, replay recordings (uses three.min.js). It cannot save
tools/flex_diag.py          sensor health: live plot + guided tests (USB)
tools/flex_ohm.py           shows finger resistance (Ω) live (USB)
tools/glove_io.py           USB connection and line parsing for those two tools
firmware/GloveStream/       ESP32 firmware v6: raw stream, USB + Bluetooth, no filter
firmware/flash.bat          build + upload (COM6) + write the first 8 s of output to flash_log.txt
words/                      ASL word browser: the 200 signs and their videos, shown on the page. Its own git repository; may be missing
data/diagnostics/           sensor test recordings (see FINDINGS.md); data/report/: tables of those tests
docs/                       hardware, sensor findings, the prompt for the next training
```

## Commands (Windows, PowerShell)

```powershell
python tools\fable_run.py <name> --steps split                  # a new run in runs\<name>\; then --steps dev, test, final
python tools\fable_guess.py <recording.csv> --top 3              # the model's guesses for one recording
python tools\sign_server.py                                      # the page: http://127.0.0.1:8771 (Chrome, Edge or Brave); --no-browser: server only
python tools\flex_diag.py --port COM6                            # sensor tests; saved to: data\diagnostics\<time>\
firmware\flash.bat                                               # build + upload firmware (first build ~10 min because of Bluetooth)
```

Without the glove: `py_compile` for Python; for the page, open it and feed readings of a recording to `handleLine("D,...")` from the browser console at
125 per second between two clicks on Start / Stop. The guess must be the same as for the saved recording.

## Hardware summary

- ESP32-S3-MINI-1. ADC: 0x48 = ADS1015 (1 mV/step): index, middle, ring, pinky; 0x49 = ADS1115 (125 µV/step):
  thumb. BNO055 @0x29. I2C SDA=7, SCL=6. **COM6** over USB, **TEdge-Glove** over Bluetooth.
- **The voltage drops** when a finger bends. Finger → input: thumb **B0**, index **A1**, middle **A0**, ring **A2**, pinky **A3**
  (`glove_io.DEFAULT_MAP = [4, 1, 0, 2, 3]`).
- The glove is worn on the **left hand**. It cannot measure where the hand is relative to the body, or whether the fingers are spread or crossed.

## Data stream (125 Hz)

USB line (115200 baud):
`D,seq,t_ms,a0,a1,a2,a3,b0,b1,b2,b3,ax,ay,az,qw,qx,qy,qz,SGAM,flags,busy_us`
— a*/b* in microvolts (−999999 = not read; B1..B3 are always −999999). flags: bit0/1 ADC missing, bit2 BNO missing, bit3 frame
started late, bit4 read error, bit5 full scale. Quaternion and acceleration refresh at 50 Hz and repeat in between.
`INFO` / `CHIP` lines come at startup; the `i` command prints them again.

Bluetooth sends the same values in binary packets of 4 frames (compared: identical). UUIDs and packet
layout: header of `GloveStream.ino`.

## Recordings

`<word>/<word>_<person>_YYYYMMDD_HHMMSS.csv` + `.json`. Every one starts with the palm flat and still on the table and ends in the sign's last pose. Fable's
method depends on both. The folder of the sign *hold_2* is `hold`.

CSV columns: `t_ms,f0..f4,uv0..uv4,v0..v4,m0..m4,mr_avg,mr_ring,mr_mid,ax,ay,az,qw,qx,qy,qz,sgam,flags`.
Order: thumb, index, middle, ring, pinky. `v` = raw volts, `uv` = the same in microvolts, `m` = median of `v` over 170 ms, `f` = display only.
`.json`: person (`who`), `v_open` / `v_closed` and `cal_rounds` (calibration), `cal_time`, `cal_reused`, `link` (bluetooth / usb), `lost_frames`.

**Fable's format** (made by `tools/fable_data.py`): only `t_ms` (from 0), `v`, `ax..az` and `qw..qz`, under the names `flex_thumb_v` ... `quat_z`. person_1 = Fuat,
person_2 = Furkan. Recordings with the same `cal_time` share a calibration id; ids count up in time and Fable's `cal_01`–`cal_23` stay the same.

## Open issues

- **Middle finger contact fault** (glove side): downward jumps of 20–100 mV with the hand still. Details: FINDINGS.md.
- **The PC's Bluetooth sometimes stops hearing every device**, so the glove is missing from the list. A Windows device search wakes it. The page
  starts one on **Connect Bluetooth** and while reconnecting (`/api/wake` in `sign_server.py`) and stops it once connected. By hand: Windows
  Settings > Bluetooth > **Add device**. If other devices are heard but not the glove, check the glove's battery.
- Battery: type, running time and noise on battery are not documented. The firmware does not measure battery voltage.
