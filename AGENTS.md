# AGENTS.md — T-Edge sensor glove

A sensor glove for sign language (ASL), a graduation project. It measures finger bend (5 conductive-thread sensors) and hand
orientation (BNO055) and streams to the PC over **Bluetooth or USB**. The glove can run on a battery.

**Current target: about 50 words on the PC,** then the same model on the ESP32. Method, ideas tried, stages and
test rules: [docs/50 word target.md](<docs/50 word target.md>). **Read it before starting on model work;** the plan is guidance,
not a limit. New models that could be added to DTW: [docs/model ideas.md](<docs/model ideas.md>).
Hardware: [docs/HARDWARE.md](docs/HARDWARE.md). Sensor tests: [docs/FINDINGS.md](docs/FINDINGS.md).

## Status (30 December 2026)

- **Data:** 50 words, 513 takes: Fuat 313, Furkan 200, 34 calibrations. Recording is finished.
- The first 40 takes (10 words, 3 each by Furkan, 1 each by Fuat) are archived in `old_recordings/`: the glove changed afterwards
  (battery etc.). **Do not use them for training, templates or tests, and do not delete them.** What they showed: 100% on the person's own
  takes; on the other person's takes DTW 35/40, the convolution model about 39/40. Not confirmed on the new takes.
- **Results on the 50 words:** all models were trained from scratch on the same 463 takes and tested on the same 50. Words right: convolution 49, trees 49, DTW +
  convolution average 49, fused DTW + convolution average 49, DTW 0–1 47, fused DTW with changing parts counting less 47, fused DTW 46, the recorder's first DTW 46,
  fused DTW without the correction per word 45. An extra mix (six convolution models 70%, fused DTW with a template per person 30%) also gets 49.
  All of them misread *hot* (Furkan) as *dont_like*. With an old calibration only the averages with convolution keep 49–50.
- **No model is chosen (Fuat, 31 December).** Do not pick one or call one the best: one or two words do not separate models. New models are trained and tested the same way
  and added to the list. Do not present results on made-up words as accuracy.
- **Test set (Fuat, 30 December):** one take per word, the last one recorded before midnight at the end of 30 December 2026, whoever signed it (30 Fuat, 20 Furkan).
  All other takes are training (463), also takes recorded later. No take is in both parts. Settings are never changed because of a test result.
  The list: `results_50/test_takes.json` (`pick_test.py` checks it). If a rename or deletion changes the list, the scripts stop: ask Fuat, then split again.
- **The split was made twice.** After a first test (kept in `results_50/first_test/`) Fuat corrected two takes: a *water* saved as *tomorrow*, and a *yes* without a flat
  start, deleted. Then everything was split, trained and tested again. `compare.json`, `tune_*.json` and `old_ideas.json` are experiments on the first split's 464 training takes;
  the extra mix got its settings there, when today's test takes of *tomorrow* and *yes* were still among them. Starting `compare.py` or `tune.py` now replaces these files (about an hour).
- **The recorder page guesses with the fused DTW + convolution average, template per person** (`MODEL` in `tools/live_model.py`), trained on all takes of both people, **test takes
  included**, only to show it live. Fuat asked for the 49/50 model that is best at rejecting unknown words (31 December): it lets in 14/50 on the test and 25% on the training takes.
  The page does not reject yet, it always names a word. It never counts for reports. A saved take is guessed by a model that learned all the others. Checked without the glove, not yet tried live.
- **One recording to its word:** `python tools\predict.py FILE.csv`.
- **Weak points:** *hot* / *dont_like*, *best* / *better*, untaught words (every model lets in at least 14 of 50), a new person and a new day (extra mix, training takes: 13% and 4.4% mistakes).
- Short report: `docs/report/index.html` (50 words; before: `31-words.html`, `20-words.html` in the same folder). Details: `docs/model ideas.md`.
- **Finger speed as input** (Fuat's idea): no gain on 50 words either; kept on the to-do list for when a CNN is trained (not now).
- **Direction:** the 50 words. CNNs are set aside for now (Fuat, 25 December).
- **Next** (details: `docs/model ideas.md`, "Next"; read it before recording or testing more): try it live; agree on clearer forms of *best* and
  *better*; "not one of my words" and a "too close to another word" warning in the recorder; a third person.
- **New on 31 December, not yet tried with the glove:** the hand on the recorder page follows faster (fingers about 70 ms behind instead of 118, turning about 18 instead of 54,
  measured with recordings replayed as Bluetooth sends them). It has its own filter (`HAND` in the page) and moves on between two Bluetooth packets; this is only for the screen, calibration,
  recordings and guesses still use the 170 ms median. Both pages can count the recordings of Fuat, Furkan or both; the recorder's words can be sorted.
- **New on 25 December, not yet tried with the glove:** Connect Bluetooth wakes the PC's Bluetooth; the recorder also starts the word browser.

## Working rules

- Explain hardware terms in plain words.
- Do not hand the user a list of "do this" instructions: **if a tool can do the job, build the tool and run it.**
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
- After a change, verify without the glove: `py_compile` + `dtw_sign.py eval` for Python; for the page, open it on
  another port with a copy of `recordings/` and feed readings to `handleLine("D,...")` from the browser console (the demo button was removed).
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
Start recorder.bat          double-click: starts tools/sign_server.py and the word browser, opens both pages; closing the window stops both
tools/sign_server.py        opens the recorder page, writes to recordings/, returns the guess
tools/live_model.py         the recorder's model: fused DTW + convolution average, template per person, trained on all takes of both people, for live use only (needs numpy, scipy, numba; without them the plain DTW)
tools/predict.py            one recording file -> prints the predicted word (the recorder's model)
tools/dtw_core.py           DTW model: features, trimming, DTW, templates; pure Python
tools/dtw_sign.py           DTW tests: eval, test, templates, split, compare, search, classify
tools/model_lab.py          DTW / convolution / style translator comparison (needs numpy + scikit-learn)
tools/model_sweep/          89 model trials, exam and closest words (also needs numba; fixed to rounds 1–3)
tools/word_lab/             50 words: pick_test, check, compare, tune, cut, speed, old_ideas, exam (needs numba; guide: top of data.py);
                            every answer of every model is saved in results_50/ (results/ = the earlier 31 words)
tools/fusion_lab/           fused models and hard tests (also needs numba; fixed to rounds 1–4; guide: top of core.py)
tools/flex_diag.py          sensor health: live plot + guided tests (USB)
tools/flex_ohm.py           shows finger resistance (Ω) live (USB)
tools/glove_io.py           USB connection and line parsing for those two tools
words/                      ASL word browser with 200 videos (http://127.0.0.1:8000, keep this address: the shortlist is saved per address).
                            Its own git repository (FuatKarakaya/ASL-Sign-Browser), ignored by this one; may be missing on other PCs
web/sign_recorder.html      recorder page: connect, calibrate, record, replay, delete (uses three.min.js)
recordings/<word>/          MODEL DATA: <word>_<person>_YYYYMMDD_HHMMSS.csv + .json
old_recordings/             archive: the first 40 takes, not used anywhere
work done by fable/         a separate word classifier, made by Fable from the recordings alone, with its own report, tools and notes (its AGENTS.md). Reads recordings/
data/diagnostics/           flex_diag and old stress test recordings (see FINDINGS.md)
docs/                       plan, hardware, sensor findings, model results
docs/report/                model report: 50 words (index.html); 31-words.html and 20-words.html = the ones before, the last explains the models
```

## Commands (Windows, PowerShell)

```powershell
python tools\sign_server.py                    # recorder page: http://127.0.0.1:8770 (Chrome or Brave ) + word browser; --no-words: without it
python tools\dtw_sign.py eval                  # every take against all other takes
python tools\dtw_sign.py templates --holdout person --who-default furkan   # new-person test (session: new wearing)
#   --who-default: the first "you" take has no name; without this it leaks into the templates and the result looks better than it is
python tools\dtw_sign.py split --templates "who!=fuat" --queries "who=fuat"   # pick template and test takes by hand
python tools\model_lab.py                      # all candidate models, ~30 s
python tools\predict.py recordings\milk\milk_fuat_20261229_113933.csv     # prints: milk
python tools\word_lab\pick_test.py             # the split: one test take per word, checked against the recordings
python tools\word_lab\check.py                 # are all 50 words there and healthy?
python tools\word_lab\exam.py                  # prints all models on the 50 tests (the * and "main result" mark the extra mix; that is no choice)
python tools\word_lab\compare.py               # experiments on the training takes (then tune.py). Replaces the saved files, see Status, "The split was made twice"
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

- **Recording plan:** both people, over at least 2 separate wearings (glove taken off and recalibrated).
  "Use last calibration" is only for when the glove stayed on the hand; takes with the same calibration count as the same wearing in tests.
- **Choosing words:** words are picked while recording, but only from the 200 signs of the word browser; the recorder refuses any other name
  (page and server; without `words/` it accepts any). The folder of *hold_2* is `hold`. The glove cannot measure where the hand is relative to
  the body, or whether the fingers are spread or crossed. A new word should be at least 2.5 times as far from the nearest word as two
  takes of the same word typically are from each other.
- **Templates are kept separate per person;** two people's takes are not merged into one average. Measured on 50 words: the fused DTW makes 5.8% instead of
  11.0% mistakes in normal use.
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
- Fuat and Furkan sign some words differently, most of all *something*, *always* and *toothbrush-ca*. The models that learn from every take, and those with a template per person, cope with it better.
- ***best* and *better*** are the most mixed-up pair (40 of 140 mix-ups on the training takes): Furkan signs them almost the same.
- **The glove drifts:** the open-hand voltage fell by 0.25–0.42 V from 22 to 30 December, more than a whole bend. Calibrate at every wearing.
- **The open hand + fist calibration** covers only half of the range the fingers use in signs (a third in the worst case).
- **To do:** look into three odd takes (finger or sensor?): *deaf_1* round 1 thumb, *milk* round 3 thumb, *must* round 3
  index. Do not delete them; the model recognises all three.
- **Middle finger contact fault** (glove side): downward jumps of 20–100 mV with the hand still. It did not affect results on 40 takes.
- **The PC's Bluetooth sometimes stops hearing every device** (seen on Fuat's PC), so the glove is missing from the list.
  A Windows device search wakes it. The recorder starts one on **Connect Bluetooth** and while reconnecting (`/api/wake` in `sign_server.py`)
  and stops it once connected. By hand: Windows Settings > Bluetooth > **Add device**. If other devices are heard but not the glove, check
  the glove's battery.
- Battery: type, running time and noise on battery are not documented. The firmware does not measure battery voltage.
