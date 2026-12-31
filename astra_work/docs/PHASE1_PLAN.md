# Phase 1 inventory, frozen split and experiment plan

## Pre-benchmark audit of the 428-take snapshot

The initial `tools/audit_recordings.py --lock` pass read only `recordings/`, before any
recognition work. It wrote [the take manifest](phase1_split.csv) once. The script
refuses to overwrite it. Normal runs read only the development allowlist.
The lock uses labels, counts and wearing IDs only. The signal summaries below
describe the one-time audit. Subsequent design and analysis use development only.

| Quantity | Full inventory | Development |
|---|---:|---:|
| CSV/JSON pairs, words, wearings | 428, 50, 29 | 348, 50, 27 |
| Fuat takes / wearings | 227 / 20 | 196 / 19 |
| Furkan takes / wearings | 201 / 9 | 152 / 8 |
| Frames, min–max per take | 99,620, 112–420 | 81,312, 112–420 |
| Duration in seconds, min / P05 / median / P95 / max | 0.888 / 1.303 / 1.814 / 2.518 / 3.354 | 0.888 / 1.301 / 1.842 / 2.548 / 3.354 |
| Median duration in seconds, Fuat / Furkan | 1.913 / 1.684 | 1.941 / 1.656 |
| Quiet through 80 / 160 / 240 / 320 / 400 ms | 418 / 376 / 300 / 219 / 137 | 339 / 302 / 242 / 178 / 114 |
| Separate thumb calibration | 71 takes, 2 wearings | 71 takes, 2 wearings |

Quiet means every sample in the half-open prefix stays within 3° and 0.75 m/s²
of the initial orientation and acceleration vector. This checks motion only.
The independent closed-hand screen uses the median across fingers of
`(v_open - median(v in first 160 ms)) / (v_open - v_closed)` ≥ 0.75.
Only `yes_furkan_20261229_215629` triggered it (1.19–1.69 spans by finger).
It remains in development, along with the previously documented unusual
Fuat amplitudes in `deaf_1`, `milk` and `must`. No per-label exclusions or repairs.

| Finger | Span in mV, min / median / max across 29 wearings | Dev median span, mV | Dev start offset P05–P95, spans | Takes outside calibration, all |
|---|---:|---:|---:|---:|
| Thumb | 56.4 / 98.2 / 156.8 | 100.4 | −0.89 to 0.60 | 400 |
| Index | 43.4 / 88.9 / 165.7 | 83.1 | −1.16 to 0.19 | 408 |
| Middle | 38.9 / 141.7 / 194.8 | 136.7 | −1.06 to 0.19 | 398 |
| Ring | 89.7 / 153.0 / 242.7 | 148.8 | −1.34 to 0.23 | 406 |
| Pinky | 128.4 / 170.5 / 235.1 | 164.3 | −0.52 to 0.14 | 394 |

Span is open minus closed. Outside means the recorded 170 ms median passed
either endpoint by >10 mV at least once. This affected 427/428 takes (347/348
dev). Display clipping would hide some of this variation. A rapid drop alone
cannot identify the documented intermittent middle-finger fault. All five
channels sometimes fall ≥20 mV between frames.

All pairs had consistent labels, finger order, frame counts and calibration
within wearing. No duplicate CSV hashes. All links were Bluetooth. Board
intervals were 7–10 ms, with zero reported lost frames. Only flag values 0 and
8 occurred (12,589 late frames). Maximum quaternion norm error was 0.000009,
with no consecutive negative dot products. Still handle both quaternion signs.

## Immutable outer split

| Signer | Locked cal_time (UTC) | Locked takes / words | Dev takes / words |
|---|---|---:|---:|
| fuat | 2026-12-24T17:15:01.559Z | 31 / 31 | 196 / 50 |
| furkan | 2026-12-29T17:01:36.317Z | 49 / 49 | 152 / 50 |

This reserves one broad wearing per signer while preserving every word in
both development galleries. The 80 final queries cover 49 distinct words.
All four Furkan `we` takes share a single wearing. Fuat's only `always` and
`something` share his latest wearing. A latest-session split would remove
these words from their respective galleries. The lock tests unseen wearings.
It does not cover future dates, a third signer, or separate-thumb calibration. There is no
final claim for `we`. A prospective session would improve coverage.

## Predeclared sequence

1. Verify the manifest and every fold before loading signals. Group everywhere
   by the entire (who, cal_time) pair. Preserve per-take hashes. Reject overlap
   even across different words. No random frame splits. No test reader in
   the development benchmark.
2. **Same signer.** Leave one complete development wearing out at a time.
   Use only the other wearings of that signer. Score closed-set accuracy only
   where at least one other wearing teaches the label. This covers 194/196
   Fuat and 147/152 Furkan queries, 48 words each. The seven unsupported
   takes are Fuat's `always`, `something` and Furkan's `we` (4), `you` (1).
3. **Cross signer.** For each target wearing use all opposite-signer dev
   takes. Zero-shot uses no target examples or statistics from other target
   takes. For one and two shots add the earliest take per word from each of
   the first one or two other target wearings with that word, ordered by
   cal_time then take ID. Words short of the quota remain source-only.
   Report the exact-quota query subset and compare zero, one and two shots
   on identical two-shot-eligible queries. All 50 labels compete throughout.
   Fuat → Furkan has 152 / 147 / 122 eligible queries, reverse 196 / 194 / 165.
   Two-shot coverage is 36 and 34 words respectively. Each query uses only
   its own rest and recorder calibration. Zero-shot means zero labeled
   target examples, with the glove's open/fist calibration available.
4. **Open set.** Sort the 50 case-sensitive labels by Unicode code point
   and hold out indices modulo 5, one residue at a time. Each dev wearing
   serves as query once per residue. Pool both signers for the gallery,
   withholding the query wearing and two complete calibration wearings.
   Reserve Fuat 22 Dec 22:18:06.258Z and Furkan 28 Dec 12:23:38.806Z for
   calibration. If queried, replace just that one with Fuat 22 Dec
   22:02:11.315Z or Furkan 26 Dec 11:53:49.697Z respectively. Remove the ten
   unknown words from both gallery and calibration before any fitted step.
   Set each fold's cutoff to sorted taught calibration nearest distance at
   rank ceil(0.95 n), one-based, including misclassifications. Accept on ≤.
   Report unknown acceptance over 348 trials and achieved known acceptance
   plus correctly identified-and-accepted over 1,392 repeated taught trials.
   These are word holdouts, with no non-sign or continuous-stream negatives.
5. **Signals.** Use board time, an early quiet prefix, sign-aligned normalized
   quaternions relative to the initial pose, two rotation columns and
   start-frame linear acceleration. Use the 170 ms voltage medians, preserve
   values beyond calibration, compare open, rest and fractional voltage
   baselines. Detect sustained motion and keep the final handshape. Use 32
   interpolated time points. No double integration or identifier features.
6. **Fixed comparison.** Compare Euclidean 1-NN and 3-NN, cosine and
   gallery-only diagonal variance weighting. Test full DTW, a ±4 frame
   band, a non-diagonal penalty, velocity, and changes to finger, middle,
   orientation and acceleration weights. Compare one medoid per word per
   signer with all templates. Keep the grid fixed across protocols. Never
   use target performance to fit zero-shot settings.
7. **Reporting.** Tabulate pooled top-1 and per-word macro recall, coverage,
   directional confusions and paired comparisons. Time uncached query
   preprocessing and matching on the PC. Give a reproducible Flash, peak
   working RAM and cycle-based latency estimate per method for the S3.
   Treat all results as development comparisons. Keep the final test
   sealed until a method, enrollment policy and threshold procedure have
   been frozen for a separate final evaluation. No Phase 2 training.
