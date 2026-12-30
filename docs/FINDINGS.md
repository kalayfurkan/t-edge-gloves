# Sensor evaluation — findings (6–20 December 2026)

## Summary

- **The measurement electronics are fine.** With the hand still on the table, noise is 1.7–2.8 mV std; correlation between fingers
  is low (so it does not come from the supply); at 125 Hz no frames are lost and there are no ADC read errors.
- **The old glove was unusable:** only 2 of 5 fingers (ring, pinky) could tell an open hand from a fist
  on every repeat. The cause is the fabric: it does not recover after stretching, and it slides on the finger.
- **New glove (18 December): 5/5 fingers reliable.** Same board, same test, same analysis; in none of the 15 repeats
  did the open–fist difference of any finger fall below 30 mV.
- Caution: the ring finger is at the threshold (50% separation margin), and the middle finger's fist level varies by 127 mV from repeat
  to repeat (cause: the contact fault below). The thumb being close to the ADC limit was fixed in firmware v4.

## Tests

| Test | Tool | What it measures |
|---|---|---|
| Stress test | old tool, removed | 12 s hand flat on the table (noise), then 4× 5 s fist / 5 s flat on the table |
| Open/fist by button | `tools/flex_diag.py`, "Open/Fist by button (no timer)" | The screen says "open"/"close", the button is pressed once in the pose, 3 s recording; 15 repeats |
| Multimeter | by hand | Open-hand and fist resistance of the thread sensor, repeated back to back |

Definitions:
- **Difference (step):** fist minus the open hand just before it (medians; the first 1.5 s of each hold is dropped).
- **Separation margin:** the gap between the worst open hand and the worst fist, as a share of the average difference (using 100 ms
  averages). 50%+ reliable, 0–50 borderline, <0 open and fist overlap.
- **Give-back:** in a fist, the share given back after the deepest point while the hand is still closed.
- **Weak repeat:** a repeat where the absolute difference is below 30 mV.

## New glove — open/fist by button, 15 repeats (18 December, `data/diagnostics/20261218_154407`)

| Finger | Avg. difference | Separation margin | Weak repeats | Open level variation | Fist level variation | Open drift (first→last) | Result |
|---|---|---|---|---|---|---|---|
| Thumb | −106 mV | 56% | 0 | 85 mV | 46 mV | −77 mV | Reliable |
| Index | −147 mV | 81% | 0 | 47 mV | 18 mV | −41 mV | Reliable |
| Middle | −260 mV | 55% | 0 | 45 mV | **127 mV** | −7 mV | Reliable |
| Ring | −166 mV | **50%** | 0 | 62 mV | 19 mV | −18 mV | Reliable (at the threshold) |
| Pinky | −125 mV | 75% | 0 | 26 mV | 21 mV | −6 mV | Reliable |

- Open hand 1.53–2.01 V, fist 1.39–1.86 V.

## Old glove (until 18 December)

Of the 5 fingers only ring and pinky were reliable (weak repeats out of 15: thumb 5, index 1, middle 8, ring 0,
pinky 0). Causes:
- **The fabric did not recover:** open-hand resistance rose with every repeat while fist resistance stayed the same, so the difference
  shrank (thumb 21% → 11%).
- **The fabric slid on the finger:** with the hand still closed, index and middle gave back more than half of the difference.
- The pinky had an intermittent short circuit; the wire connections were at knuckle level and bent in a fist.

Detailed tables: the version of this file in commit `6d6985b`.

## Middle finger fault (19–20 December)

**Symptom:** with the hand completely still, the middle finger channel jumps down by 20–100 mV; each jump returns to the old level
along a curve in ~0.2–0.3 s (the board's RC filter responding to a brief loss of contact). Now and then
it steps up by +50 mV on its own and stays calm for a while. The other fingers do not move by even ±2 mV at the same time.
In the latex test (`20261219_171619`) there were 38 jumps during still holds, and 0 on the other fingers (8 steps on the ring finger).
The resting level was 1525 mV on 18 December and has been ~1250–1320 mV since 19 December (resistance ~250 → ~320–350 Ω, the same
with latex): the connection is getting worse day by day. In this circuit 1 Ω ≈ 2–2.5 mV, so a 50 mV dip is a momentary ~20 Ω.

**Interpretation:** downward = series resistance is rising on the thread side (loose / intermittent contact). If it were the shared
3V3 or ground, all fingers would move together; if it were R_bottom's ground solder joint, the jumps would go up.

**Swap test (20 December):** the middle finger's jumper wire was plugged into the thumb input (B0, 0x49); the same jumps appeared
on screen under the "Thumb" label. With the thumb's own wire connected, this input had worked
properly. **Conclusion: the board, solder joints and ADC channel are fine; the fault is on the glove side.** Remaining suspects:
(1) the middle finger's jumper wire / its end, (2) the connection between the jumper and the conductive fabric, (3) the fabric/thread.

**Locating it (20 December):** the jumps continued when the signal side was taken straight from the fabric with an alligator clip
(this rules out the signal jumper and the signal connection). When the middle finger's **connection on the 3V3 side** (the point where
the shared 3V3 joins this finger's fabric) was moved by hand, the jumps responded directly: the fault is in that area —
the connection itself **or the fabric right next to it** (both move together when touched). The jumps also continued when the clip was
tried right at the end of the 3V3 connection; if the clip was attached to the fabric beyond the connection, this rules out the
connection and puts the fault in the fabric. Which side the clip was on was never settled.
This connection belongs to one finger only, so the other fingers are not affected. To confirm: feed 3V3 straight into the fabric with a clip too.

## Latex inner glove trial (19 December, `data/diagnostics/20261219_171619`)

Goal: have the glove sit in the same place on the hand every time it is put on. 2 layers of latex glove were worn underneath;
open/fist by button, 10 repeats, one wearing (repeatability between wearings has not been measured yet).

| Finger | Avg. difference | Separation margin | Open / fist variation | Compared with 18 December |
|---|---|---|---|---|
| Thumb | −40 mV | 27% | 16 / 17 mV | difference fell to a third; drifts 15–20 mV during a hold |
| Index | −179 mV | 78% | 27 / 30 mV | stronger |
| Middle | −218 mV | 15% | 92 / 125 mV | contact fault (above) |
| Ring | −190 mV | 30% | 102 / 123 mV | step shifts (stick-slip on the latex?) |
| Pinky | −196 mV | 88% | 14 / 16 mV | best result |

These recordings were made with firmware v3 (thumb at 62.5 µV per step).

## Putting it on and calibrating

- Put the glove on the same way every time, with the fingertips all the way in.
- Open and close the hand a few times before calibrating (the fabric settles).
- Open hand: hand completely flat on the table. Fist: thumb over the index and middle fingers, always the same way.
- The recorder page asks for the open hand + fist pair 5 times; later rounds count more. The result screen shows how well
  the rounds agree with each other (consistency of the same pose = sensor health).

## Data (`data/diagnostics/`)

| File | Glove | Contents |
|---|---|---|
| `noise_20261206_201952.csv` | old | first stress test (open hand in the air, 2 repeats) |
| `noise_20261206_213703.csv` | old | stress test, pinky short-circuit jumps |
| `noise_20261207_155941.csv` | old | stress test (new wearing, hand on the table, 4 repeats) |
| `20261209_143748/` | old | flex_diag open/fist by button, 15 repeats (raw.csv + report) |
| `20261218_154407/` | **new** | flex_diag open/fist by button, 15 repeats (raw.csv + report) |
| `20261219_164822/` | new | flex_diag free 5× open/fist (the "OVERLAP" result comes from short open holds; clearly separated in the middle of the holds) |
| `20261219_171619/` | new + 2 layers of latex | flex_diag open/fist by button, 10 repeats; middle finger contact jumps |

The CSVs hold raw values. To analyse flex_diag recordings: `python tools\flex_diag.py --analyze <raw.csv>`.

## Reports (claude.ai, private to the owner)

- Old glove evaluation: https://claude.ai/artifact/FzcRc1StN3PKFpVMKKf1Ns
- Old glove, open/fist by button test: https://claude.ai/artifact/TBxj436ky85QGzuoLEReBL
- New glove, open/fist by button test + comparison: https://claude.ai/artifact/AoGTZSHrsVPmsj968pk8DJ
