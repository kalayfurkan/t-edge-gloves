# ASL glove recognition — Phase 1 development results

**Snapshot.** The audit froze 428 takes at repository revision `3b628be`.
While the study was running, revision `3f959ea` added 19 Fuat takes from
another wearing, bringing the repository to 447 takes. Those 19 are outside
both partitions. Their signals remain unexamined. According to the updated
inventory, this wearing includes `we` and could supply a separate prospective
evaluation. The original split and denominators remain fixed.

**Variance-weighted banded DTW (DiagBand) had the highest pooled closed-set
top-1 accuracy. Rejection remains unreliable.** At the taught-only 95%
calibration target it accepted 272/348 untaught-word queries (78.2%) and retained
1,325/1,392 taught trials (95.2%). Of the taught trials, 1,157/1,392 were
both accepted and correct. The corpus contains no background or non-sign
takes. These experiments cannot estimate false triggers per hour.

| DiagBand development protocol | Correct / eligible | Top-1 | Macro recall |
|---|---:|---:|---:|
| Same signer, unseen wearing | 299 / 341 | 87.7% | 85.0% |
| Cross signer, zero-shot | 240 / 348 | 69.0% | 64.6% |
| Cross signer, one-shot | 280 / 341 | 82.1% | 80.0% |
| Cross signer, two-shot | 255 / 287 | 88.9% | 87.2% |

On the **same 287 queries**, 0 / 1 / 2 target examples per eligible word
gave **212 / 240 / 255 correct**. The first target example added 28 correct
predictions net. The second added 15. The 61 other development queries
lack enough independent target wearings for this comparison.

The original 18-method comparison favored Rotation on same-signer accuracy.
DiagBand was exploratory and improved on Rotation by four same-signer
queries and one zero-shot query. Rotation retained higher zero-shot macro
recall (66.1% vs 64.6%). The distance ratio reduced false accepts, but
retention fell to 91.6%, below the 95% target. None of the tested methods
supports reliable open-set use.

**Deployment trade-off.** Preserve DiagBand as the reference for further
development. Keeping a single Rotation medoid per signer and word reduces
template storage by about 71%, with 80.9% same-signer and 62.1% zero-shot
accuracy. The full Rotation gallery scored 86.5% and 68.7%. Limiting the
DTW band to four steps reduces comparisons from 1,024 to 268 per template.
No phase 2 model or final-test evaluation is included.

## How to read the tables

The [audit and split plan](PHASE1_PLAN.md) defines the frozen [manifest](phase1_split.csv),
27 development wearings and 242 folds. This is a development study on isolated takes from
two people. The 80 locked takes have no predictions. No synthetic signals enter the metrics.

- **Same** is leave-one-wearing-out within signer. Seven queries have no same-signer
  reference outside their wearing. Each fold searches all available words. The 341
  eligible queries span 50 labels pooled and 48 per signer.
- **0, 1, 2** are cross-signer top-1 rates at the stated number of target examples.
  All opposite-signer development takes are references. A target word with insufficient
  other wearings receives zero target examples and remains a source-only competitor.
  Only queries with the exact requested quota enter that column. The 0/1/2 columns
  therefore have 348/341/287 queries and cover 50/50/41 pooled words.
  The **paired** columns restrict all three to the same 287 takes. Support comes
  from one take per other wearing, earliest first. These are enrollment conditions,
  not a chronological deployment replay. Zero-shot still uses the query's own
  open/fist calibration and rest.
- **Top-1** counts correct labels divided by evaluated queries before rejection.
  **Macro** averages per-word recall with equal word weight across represented labels.
  Individual takes in one wearing and repeated trials are correlated. Small
  percentage differences do not establish superiority on new people.
- **Open** pools both signers, with ten untaught labels per fold, 40 taught labels,
  and two disjoint threshold-calibration wearings. Calibration uses the nearest
  distance for every taught calibration query, regardless of correctness. Accept if
  the score is at most the one-based rank `ceil(0.95 n)` among 34–47 calibration
  scores. **FAR** is accepted untaught / 348. **Kept** is accepted taught / 1,392.
  **ID+kept** is correctly labeled and accepted taught / 1,392. Each take is unknown
  once and known four times, under different galleries. No threshold uses query
  scores. Actual retention can deviate from the 95% calibration target.

## Signal and distance definitions

All decisions use one recording at a time. A run of ≥40 ms beyond 3° or
0.75 m/s² from the starting orientation or acceleration marks onset. Search
backward from the final sample for the last motion. Pad by 48 ms at the start
and 120 ms at the end. Retain the full interval if the result is shorter than
240 ms. The last feature always uses the actual final frame.

Use the samples before onset, capped at 160 ms, to compute a per-finger
voltage median and initial orientation. When the prefix spans <64 ms or at least
three fingers are ≥0.75 calibration spans below open, use open voltages and
zero acceleration bias. This fallback fired on 8/348 development takes, all
Furkan, including the known fist start. The initial orientation is still an
estimate in these cases.

Bend is `(baseline - centered_median(v)) / max(open - closed, 0.05 V)`.
The centered window is 170 ms, truncated at the edges as in the recorder.
Values remain unclipped. Normalize quaternions, flip signs for continuity,
and use `conjugate(mean_start) * q(t)` with a normalized start mean. This
removes initial tilt as well as yaw. Encode the first two rotation columns
minus identity, avoiding a discontinuity at 180°. Rotate five-frame averaged
linear acceleration into the initial frame, subtract its rest estimate, then
divide by 4 m/s². Interpolate at 32 time points by board time using normalized
linear interpolation for rotations. No absolute heading or position is used.

The base frame cost sums mean squared differences within each modality
(5 bend, 6 rotation, 3 acceleration channels). L2 and DTW scores take the square
root of total cost divided by 32. DTW matches both endpoints with horizontal,
vertical and diagonal steps. All methods use one nearest neighbor unless
specified. A medoid minimizes total within-group distance in the gallery
for each signer and word. Ties use take ID. In particular, two references
give a tie, so the first is retained.

| Method | Change |
|---|---|
| L2 | Fixed length, rest baseline, trimmed |
| Open / Fraction / Untrimmed | L2 with open baseline, or scale equal to 10% of baseline, or full time interval, respectively |
| 3-NN | L2 majority vote, nearest breaks ties. Rejection uses nearest distance |
| Cosine | One minus weighted cosine on the flattened sequence |
| Diagonal | L2 channel weights divided by `0.2 + 0.8 × within-word variance / mean variance`. Pool gallery residuals about word-by-time means only |
| Full / Band | Unrestricted DTW / DTW with ±4 steps |
| Penalty / Velocity | Band plus 0.05 per non-diagonal step / Band plus equally weighted first differences per resampled step |
| Middle / Bend / Rotation / Accel / NoAccel | Band with middle channel ×0.25, all fingers ×2, orientation ×2, acceleration ×2 or acceleration ×0 in the squared cost |
| L2-med / Band-med | Corresponding distance with one medoid per word per signer |
| Rot-ratio / Rot-med / DiagBand | Exploratory follow-ups. Rotation with nearest distance divided by nearest different-label distance for rejection, Rotation with medoids, or Band with gallery-only diagonal weighting |

The first 18 rows are the initial comparison. The last three rows were added
after seeing development results. No zero-shot fold fits a parameter on the
target. Method selection on this dataset still exposes the designer to both
signers, so these results cannot measure population-level generalization.

## Closed-set results by method

Percentages in each of the first four columns give pooled top-1 / macro recall.
The last column gives top-1 on identical queries.

| Method | Same / macro | 0 / macro | 1 / macro | 2 / macro | Paired 0 / 1 / 2 |
|---|---:|---:|---:|---:|---:|
| Open | 70.4 / 67.2 | 63.5 / 61.8 | 73.3 / 70.8 | 79.1 / 76.3 | 63.4 / 73.2 / 79.1 |
| Fraction | 73.6 / 71.8 | 61.5 / 59.4 | 73.3 / 72.5 | 78.0 / 75.9 | 62.7 / 72.5 / 78.0 |
| Untrimmed | 63.3 / 59.8 | 51.1 / 46.8 | 61.0 / 56.5 | 67.6 / 63.9 | 56.8 / 62.7 / 67.6 |
| L2 | 69.8 / 66.1 | 52.6 / 49.5 | 61.6 / 58.6 | 69.0 / 66.0 | 56.1 / 62.4 / 69.0 |
| 3-NN | 62.8 / 58.7 | 51.4 / 47.8 | 60.1 / 56.9 | 66.6 / 63.9 | 55.7 / 61.3 / 66.6 |
| Cosine | 71.0 / 69.0 | 58.0 / 55.8 | 65.7 / 64.7 | 72.1 / 68.7 | 59.2 / 64.5 / 72.1 |
| Diagonal | 81.8 / 79.7 | 63.5 / 58.8 | 76.5 / 73.6 | 82.9 / 79.6 | 69.3 / 77.4 / 82.9 |
| Full | 81.5 / 79.0 | 66.1 / 63.5 | 79.5 / 77.4 | 83.6 / 81.6 | 69.0 / 80.5 / 83.6 |
| Band | 82.4 / 80.7 | 67.0 / 64.6 | 78.6 / 76.8 | 82.2 / 81.0 | 70.0 / 79.4 / 82.2 |
| Penalty | 82.4 / 80.5 | 66.4 / 63.8 | 78.0 / 76.2 | 82.9 / 81.6 | 69.3 / 78.7 / 82.9 |
| Velocity | 81.2 / 78.9 | 62.9 / 61.0 | 77.4 / 75.9 | 82.6 / 82.1 | 65.2 / 78.0 / 82.6 |
| Middle | 82.1 / 79.9 | 64.9 / 62.0 | 78.6 / 76.4 | 84.3 / 82.1 | 67.6 / 79.8 / 84.3 |
| Bend | 76.0 / 74.0 | 59.8 / 56.0 | 73.3 / 72.0 | 79.8 / 78.2 | 64.1 / 74.2 / 79.8 |
| Rotation | 86.5 / 84.9 | 68.7 / 66.1 | 81.2 / 79.2 | 87.8 / 87.4 | 71.4 / 82.6 / 87.8 |
| Accel | 82.4 / 80.5 | 63.8 / 61.8 | 78.9 / 78.3 | 83.3 / 82.8 | 65.5 / 78.7 / 83.3 |
| NoAccel | 70.7 / 68.5 | 61.8 / 57.5 | 69.5 / 66.7 | 74.9 / 74.7 | 66.9 / 71.4 / 74.9 |
| L2-med | 57.5 / 56.6 | 45.4 / 42.4 | 58.1 / 55.9 | 59.6 / 57.4 | 49.5 / 58.5 / 59.6 |
| Band-med | 76.0 / 74.8 | 58.0 / 54.8 | 77.1 / 76.2 | 78.0 / 76.4 | 62.4 / 77.7 / 78.0 |
| Rot-ratio | 86.5 / 84.9 | 68.7 / 66.1 | 81.2 / 79.2 | 87.8 / 87.4 | 71.4 / 82.6 / 87.8 |
| Rot-med | 80.9 / 78.9 | 62.1 / 58.5 | 80.9 / 79.8 | 82.6 / 80.9 | 65.9 / 81.9 / 82.6 |
| DiagBand | 87.7 / 85.0 | 69.0 / 64.6 | 82.1 / 80.0 | 88.9 / 87.2 | 73.9 / 83.6 / 88.9 |

## Directional top-1 accuracy (%)

Same-signer counts are 194 / 147. Fuat → Furkan uses 152 / 147 / 122 queries,
and Furkan → Fuat uses 196 / 194 / 165. Each direction's columns use
the exact-quota subset.

| Method | Same Fuat / Furkan | Fuat → Furkan 0 / 1 / 2 | Furkan → Fuat 0 / 1 / 2 |
|---|---:|---:|---:|
| Open | 76.8 / 61.9 | 68.4 / 76.2 / 78.7 | 59.7 / 71.1 / 79.4 |
| Fraction | 84.0 / 59.9 | 71.1 / 75.5 / 77.0 | 54.1 / 71.6 / 78.8 |
| Untrimmed | 73.2 / 50.3 | 54.6 / 62.6 / 63.9 | 48.5 / 59.8 / 70.3 |
| L2 | 82.5 / 53.1 | 55.9 / 59.2 / 64.8 | 50.0 / 63.4 / 72.1 |
| 3-NN | 70.6 / 52.4 | 55.9 / 60.5 / 63.9 | 48.0 / 59.8 / 68.5 |
| Cosine | 83.5 / 54.4 | 61.2 / 64.6 / 65.6 | 55.6 / 66.5 / 77.0 |
| Diagonal | 90.7 / 70.1 | 63.2 / 72.8 / 75.4 | 63.8 / 79.4 / 88.5 |
| Full | 90.7 / 69.4 | 67.1 / 74.8 / 77.0 | 65.3 / 83.0 / 88.5 |
| Band | 91.2 / 70.7 | 67.1 / 73.5 / 77.0 | 66.8 / 82.5 / 86.1 |
| Penalty | 91.8 / 70.1 | 65.8 / 72.1 / 76.2 | 66.8 / 82.5 / 87.9 |
| Velocity | 92.8 / 66.0 | 65.8 / 72.8 / 77.9 | 60.7 / 80.9 / 86.1 |
| Middle | 92.3 / 68.7 | 65.1 / 71.4 / 74.6 | 64.8 / 84.0 / 91.5 |
| Bend | 85.1 / 63.9 | 61.8 / 70.7 / 74.6 | 58.2 / 75.3 / 83.6 |
| Rotation | 93.3 / 77.6 | 67.8 / 75.5 / 82.8 | 69.4 / 85.6 / 91.5 |
| Accel | 93.3 / 68.0 | 66.4 / 74.2 / 75.4 | 61.7 / 82.5 / 89.1 |
| NoAccel | 79.9 / 58.5 | 60.5 / 68.0 / 73.0 | 62.8 / 70.6 / 76.4 |
| L2-med | 68.0 / 43.5 | 46.1 / 55.8 / 59.0 | 44.9 / 59.8 / 60.0 |
| Band-med | 88.1 / 59.9 | 60.5 / 72.8 / 75.4 | 56.1 / 80.4 / 80.0 |
| Rot-ratio | 93.3 / 77.6 | 67.8 / 75.5 / 82.8 | 69.4 / 85.6 / 91.5 |
| Rot-med | 90.7 / 68.0 | 63.8 / 77.6 / 79.5 | 60.7 / 83.5 / 84.8 |
| DiagBand | 93.3 / 80.3 | 66.4 / 78.2 / 83.6 | 70.9 / 85.1 / 92.7 |

## Open-set results

| Method | False accepts | FAR % | Kept % | ID+kept % |
|---|---:|---:|---:|---:|
| Open | 329 | 94.5 | 95.8 | 75.1 |
| Fraction | 322 | 92.5 | 94.6 | 75.9 |
| Untrimmed | 332 | 95.4 | 96.3 | 65.0 |
| L2 | 323 | 92.8 | 95.0 | 68.3 |
| 3-NN | 323 | 92.8 | 95.0 | 65.5 |
| Cosine | 322 | 92.5 | 96.8 | 73.6 |
| Diagonal | 310 | 89.1 | 95.2 | 76.7 |
| Full | 312 | 89.7 | 95.5 | 81.3 |
| Band | 313 | 89.9 | 95.8 | 81.4 |
| Penalty | 314 | 90.2 | 95.6 | 81.6 |
| Velocity | 321 | 92.2 | 96.7 | 82.3 |
| Middle | 315 | 90.5 | 95.8 | 81.4 |
| Bend | 315 | 90.5 | 94.8 | 76.1 |
| Rotation | 310 | 89.1 | 96.0 | 83.1 |
| Accel | 324 | 93.1 | 96.8 | 82.5 |
| NoAccel | 314 | 90.2 | 94.8 | 74.1 |
| L2-med | 331 | 95.1 | 95.8 | 64.0 |
| Band-med | 311 | 89.4 | 94.6 | 79.1 |
| Rot-ratio | 267 | 76.7 | 91.6 | 82.8 |
| Rot-med | 304 | 87.4 | 94.8 | 82.3 |
| DiagBand | 272 | 78.2 | 95.2 | 83.1 |

## Error analysis on real takes

For each DiagBand error, compare the selected wrong template to the closest
correct-label template in the same gallery. Values below are **wrong / correct**.
Each value is the median over the indicated errors of the root mean square
difference along that template's DTW path. Bend uses five normalized channels
in calibration spans, angle uses the relative 3D rotation in degrees, and
acceleration uses the three aligned axes in m/s². Each path was independently
recomputed and checked against the inference distance. These are conditional
diagnostics restricted to misclassifications.

| Protocol | A / B | A→B / B→A errors | Bend | Angle | Acceleration |
|---|---|---:|---:|---:|---:|
| Same | `best` / `better` | 3 / 3 | 0.39 / 0.61 | 15.8 / 17.5 | 1.35 / 1.16 |
| Same | `dont_like` / `hot` | 3 / 1 | 0.57 / 0.46 | 30.5 / 31.8 | 2.16 / 2.80 |
| Same | `let_me_see` / `see` | 1 / 1 | 0.26 / 0.39 | 22.8 / 26.1 | 1.58 / 1.46 |
| Zero | `best` / `better` | 4 / 1 | 0.40 / 0.45 | 25.7 / 26.9 | 1.60 / 1.73 |
| Zero | `my` / `please` | 2 / 3 | 0.27 / 0.28 | 11.8 / 24.4 | 1.40 / 1.34 |
| Zero | `I_love_you` / `oh_I_see` | 0 / 4 | 0.44 / 0.63 | 31.7 / 32.6 | 2.90 / 2.46 |
| Zero | `everyday` / `who` | 4 / 0 | 0.42 / 0.56 | 28.4 / 26.8 | 2.22 / 2.68 |
| Zero | `light_2` / `thank_you` | 3 / 0 | 0.38 / 0.37 | 17.2 / 17.1 | 1.30 / 1.93 |

- **Bend and orientation can both favor the wrong word.** For `best` and
  `better`, the median zero-shot distances to wrong and true references were
  0.645 and 0.651. Both words had similar orientation errors. The glove has
  no direct measurement of exact body-relative position.
- **Motion can carry the main distinction.** For `my` and `please`, bend
  differences were nearly identical, and the wrong template matched the
  orientation more closely. For `light_2` and `thank_you`, bend and angle
  were similar while acceleration favored the wrong template. The sensors
  provide linear acceleration but no stable absolute hand path or touch.
- **Some errors are directional.** All four zero-shot `oh_I_see` →
  `I_love_you` errors were on Fuat. The wrong references matched bends
  better even with larger acceleration errors. The glove measures joint
  bending indirectly and cannot resolve finger spacing or contact.
  The measurements cannot establish the role of those cues.
- **Rare labels matter.** DiagBand had zero correct zero-shot predictions for
  `eat_1` (0/5), `something` (0/4), `understand` (0/4) and `we` (0/6).
  Same-signer accuracy was 181/194 for Fuat and 118/147 for Furkan.
  The fist-start `yes` was misclassified as `this_it` in the same-signer
  fold and correctly labeled in zero-shot and one-shot folds.
- **Removing a neighbor changes the rejection task.** When untaught, all
  nine `let_me_see` takes were accepted as `see`, all nine `thank_you` as
  `soon_1`, and all nine `hello` as `will`. The closest known template can
  remain inside the learned distance limit even when the true label is absent.

## PC timing and ESP32-S3 estimates

PC times are single-query wall times on an Intel Core i5-12450H, Python 3.12.10
and GCC 16.2 C++17 at `-O3`. The method order rotates for each query. Each
method has 348 timed calls in both zero-shot directions combined, with 152 or
196 references (50 for medoids). Timing starts with the in-memory raw signal.
It includes filtering, resampling, matching and label selection, excluding disk
I/O, recording time, gallery construction and threshold calibration. P95 uses
one-based rank ceil(0.95 n). OS scheduling and CPU clock can affect this measurement.

The board scenario stores the whole two-signer development gallery or its 100
medoids in Flash. It differs in size from the PC timing galleries. These are
**incremental estimates** for a native float32 implementation at 240 MHz on
one core. No physical glove, board build, streaming contention or firmware
latency test was performed.

- Flash in bytes is `N × (32 × D × 4 + 2) + 4 × D + 4` for templates, label
  IDs, weights and one threshold. D is 14, or 28 for Velocity. Program code,
  filesystem overhead and the existing firmware are excluded. The physical
  8 MB chip may have a smaller application partition.
- Working RAM budgets 420 frames × 13 float-sized values (including time),
  one query sequence, 2 KiB for filtering and neighbor selection, and two
  rows of 33 floats for DTW. The gallery stays in Flash. No full cost matrix
  or PSRAM is assumed. This excludes task stacks, heap overhead, BLE and
  firmware. A longer live capture would require a separate buffer policy.
- The S3 latency columns give two hypothetical cycle budgets. Assume
  1–5 million preprocessing cycles plus 100 cycles per template and the cell
  costs below. L2 uses 32 cells at `4D+8` to `12D+32` cycles each, cosine 32
  at `8D+8` to `20D+32`, and DTW 268 banded or 1,024 full at `4D+20` to
  `12D+60`. Divide cycles by 240,000 for ms. These assumptions need a native
  timing check, especially for Flash stalls. Time starts after capture.

| Method | PC median / P95 ms | Board N | Flash KiB | RAM KiB | S3 estimate ms |
|---|---:|---:|---:|---:|---:|
| Open | 1.064 / 1.437 | 348 | 609.7 | 25.1 | 7.28–30.26 |
| Fraction | 1.067 / 1.601 | 348 | 609.7 | 25.1 | 7.28–30.26 |
| Untrimmed | 1.065 / 1.486 | 348 | 609.7 | 25.1 | 7.28–30.26 |
| L2 | 1.056 / 1.355 | 348 | 609.7 | 25.1 | 7.28–30.26 |
| 3-NN | 1.085 / 1.407 | 348 | 609.7 | 25.1 | 7.28–30.26 |
| Cosine | 1.080 / 1.381 | 348 | 609.7 | 25.1 | 9.88–35.46 |
| Diagonal | 1.051 / 1.332 | 348 | 609.7 | 25.1 | 7.28–30.26 |
| Full | 1.911 / 2.377 | 348 | 609.7 | 25.3 | 117.16–359.51 |
| Band | 1.246 / 1.788 | 348 | 609.7 | 25.3 | 33.85–109.58 |
| Penalty | 1.240 / 1.695 | 348 | 609.7 | 25.3 | 33.85–109.58 |
| Velocity | 1.502 / 1.882 | 348 | 1218.8 | 27.1 | 55.61–174.86 |
| Middle | 1.257 / 1.654 | 348 | 609.7 | 25.3 | 33.85–109.58 |
| Bend | 1.234 / 1.635 | 348 | 609.7 | 25.3 | 33.85–109.58 |
| Rotation | 1.242 / 1.721 | 348 | 609.7 | 25.3 | 33.85–109.58 |
| Accel | 1.254 / 1.706 | 348 | 609.7 | 25.3 | 33.85–109.58 |
| NoAccel | 1.257 / 1.699 | 348 | 609.7 | 25.3 | 33.85–109.58 |
| L2-med | 1.030 / 1.453 | 100 | 175.3 | 25.1 | 5.06–23.54 |
| Band-med | 1.069 / 1.492 | 100 | 175.3 | 25.3 | 12.7–46.34 |
| Rot-ratio | 1.273 / 1.632 | 348 | 609.7 | 25.3 | 33.85–109.58 |
| Rot-med | 1.076 / 1.386 | 100 | 175.3 | 25.3 | 12.7–46.34 |
| DiagBand | 1.235 / 1.621 | 348 | 609.7 | 25.3 | 33.85–109.58 |

## Reproduction

The run used Python 3.12 with the standard library and a C++17 compiler
(`g++` on PATH, overridable with `CXX`). The working directory was the
repository root.

```powershell
python tools/audit_recordings.py
python tools/phase1/protocols.py
python -m unittest discover -s tools/phase1 -v
python tools/phase1/benchmark.py
python tools/phase1/confusions.py
```

The development-only benchmark verifies manifest membership and content
hashes. The output directory `build/phase1/` contains `folds.csv`,
`windows.csv`, `trials.csv`, `metrics.csv`, `costs.csv`, `confusions.csv`
and `pair_diagnostics.csv`. The initial 18 rows reproduced exactly in the
extended run. All 21 rows reproduced after interleaving timing. In total,
21 methods × 3,057 query decisions = 64,197 decisions, with repeated
measurements on 348 real takes. Counts and rates are in
[the saved metrics](phase1_metrics.csv) and pair comparisons in
[the saved diagnostics](phase1_pairs.csv). PC timing varies between runs.
