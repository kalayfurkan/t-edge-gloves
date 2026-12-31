# Phase 2 — lightweight ASL classification and verification

## Findings

**Calibrated fusion produced the largest zero-shot gain.** Combining DBA-Scale with the inner-selected ridge classifier increased cross-signer top-1 from 256/348 to 293/348 (73.56% to 84.20%). Fusion fixed 40 errors and introduced three. It also improved same-signer accuracy to 92.67%, one-shot to 92.38% and two-shot to 96.17%. Fuse-I led one-shot by one query. The additional top-five pairwise judge did not improve Fusion overall.

**No method reached pooled FAR below 30% while keeping at least 95% of taught trials.** Neighbor-J came closest on the matched-retention curve at 35.20% FAR95. Its separate calibration cutoff accepted 103/348 untaught queries (29.60%) but retained only 1,282/1,392 taught trials (92.10%). Only DBA-Scale met 95% pooled retention under the primary cutoff policy. The identification gains do not resolve rejection.

Keep **Fusion** as the Phase 2 identification reference on development data. Its projected model data and working buffers are 482.05 KiB Flash and 41.44 KiB RAM. For an open-set application, keep the operating-point limitation explicit. There is no evidence yet for reliable background-motion rejection, and no final or embedded evaluation was performed.

## Frozen data and fit boundaries

The [official Phase 1 baseline](PHASE1_BASELINE.json) is **DBA-Scale + Joint**. Its source, split, fold serialization and historical tables are pinned by SHA-256 with line endings normalized. [Phase 1A](PHASE1_RESULTS.md) and [Phase 1B](PHASE1B_RESULTS.md) were preserved. All 8,233 baseline predictions and acceptance decisions agreed with the historical trial log. The 80 locked takes and 19 post-freeze Fuat takes remained sealed. The only measurements read were the 348 allowlisted development takes from 27 wearings.

The harness reproduced all 647 [Phase 1B folds](PHASE1B_RESULTS.md), including gallery ordering, calibration and query IDs, and untaught word blocks. Identical galleries share one fit. The 327 distinct gallery fits had 53–292 examples. A fit receives only its reference vectors, reference metadata and inner roles. Prediction receives one unlabeled vector. The code never passes the evaluation word, signer ID, session time or filename into the decision function. The threshold stage sees separate taught calibration scores only.

Each gallery has four inner partitions. Assign whole (signer, calibration time) groups in descending size to the least populated partition, breaking ties deterministically. Partition j holds out its wearings and excludes every fourth gallery word starting at index j in local sorted order. Refit all three base models, scalers, prototypes, spread and cohorts on the remainder. Every outer-gallery take is an inner probe exactly once. An inner probe whose class has no reference is a pseudo-unknown, including cases of naturally unavailable support. All such negatives are real takes of outer-gallery words. Actual outer untaught words never reach a trainer.

Out-of-wearing predictions supply the temperature estimates, classifier selection, judge pairs and verifier examples. Refit the base models on the entire outer gallery for evaluation. The four-way scheme uses grouped out-of-wearing predictions, with no random frame or take split. The 1,308 inner partitions, 8,100 calibration cutoffs and 123,495 method-query decisions passed role, coverage and consistency checks. Two signers, repeated probes and shared wearings limit generalization. All comparisons are exploratory development results.

## Closed-set identification

Same holds out one complete wearing and uses other wearings of that signer. Seven unsupported takes are excluded. Cross 0 uses only the other signer's gallery. Cross 1/2 add one take per label from each of the first one/two other target wearings when the full quota is available. Unsupported labels remain source-only competitors. The query's own glove calibration and rest are available in all regimes. Zero-shot means zero labeled target examples. Exact-quota cross columns cover 50/50/41 pooled labels, with all 50 competing.

Entries are correct counts (top-1 %) before rejection. Paired hits compare identical queries on the 287-take two-shot subset. Verify and Neighbor variants all use the Fusion label. Their closed-set results equal Fusion by construction and were checked on every decision.

| Identity method | Same /341 | Cross 0 /348 | Cross 1 /341 | Cross 2 /287 | Paired hits 0 / 1 / 2 |
|---|---:|---:|---:|---:|---:|
| DBA-Scale | 312 (91.50) | 256 (73.56) | 298 (87.39) | 266 (92.68) | 215 / 248 / 266 |
| Rocket | 295 (86.51) | 282 (81.03) | 306 (89.74) | 273 (95.12) | 247 / 263 / 273 |
| Interval | 285 (83.58) | 253 (72.70) | 285 (83.58) | 264 (91.99) | 222 / 247 / 264 |
| Judge | 312 (91.50) | 258 (74.14) | 299 (87.68) | 268 (93.38) | 218 / 249 / 268 |
| Fuse-R | 316 (92.67) | 293 (84.20) | 315 (92.38) | 276 (96.17) | 252 / 265 / 276 |
| Fuse-I | 315 (92.38) | 286 (82.18) | 316 (92.67) | 274 (95.47) | 246 / 266 / 274 |
| Fusion | 316 (92.67) | 293 (84.20) | 315 (92.38) | 276 (96.17) | 252 / 265 / 276 |
| Hybrid | 316 (92.67) | 290 (83.33) | 314 (92.08) | 276 (96.17) | 249 / 265 / 276 |

On the common 287 queries, Fusion gave 87.80%, 92.33% and 96.17%. The first target example added 13 correct decisions net, the second 11. Same-signer Fusion corrected eight baseline errors and lost four. Its one-shot changes were +21/−4, and two-shot +10/−0. Rocket alone improved zero-shot by 26 net but lost 17 same-signer queries. The result supports complementary evidence from convolutional pooling. It does not isolate shift invariance from amplitude, kernel or classifier effects.

### Direction and class balance

All values are percentages. Same uses 194 Fuat and 147 Furkan probes. Cross counts are 152/147/122 toward Furkan and 196/194/165 toward Fuat. Macro is unweighted mean recall over labels with eligible queries in that column.

| Method | Fuat / Furkan same | Fuat → Furkan 0 / 1 / 2 | Furkan → Fuat 0 / 1 / 2 | Macro same / 0 / 1 / 2 |
|---|---:|---:|---:|---:|
| DBA-Scale | 95.36 / 86.39 | 76.97 / 85.03 / 88.52 | 70.92 / 89.18 / 95.76 | 90.29 / 71.15 / 87.78 / 92.51 |
| Rocket | 91.24 / 80.27 | 78.29 / 85.71 / 90.98 | 83.16 / 92.78 / 98.18 | 82.54 / 75.96 / 86.38 / 92.35 |
| Interval | 87.11 / 78.91 | 66.45 / 74.15 / 87.70 | 77.55 / 90.72 / 95.15 | 78.22 / 67.87 / 79.10 / 89.80 |
| Judge | 95.36 / 86.39 | 76.32 / 85.03 / 89.34 | 72.45 / 89.69 / 96.36 | 90.29 / 71.55 / 87.89 / 93.03 |
| Fuse-R | 95.36 / 89.12 | 80.92 / 89.12 / 95.08 | 86.73 / 94.85 / 96.97 | 91.01 / 80.13 / 92.09 / 95.91 |
| Fuse-I | 95.88 / 87.76 | 82.24 / 90.48 / 94.26 | 82.14 / 94.33 / 96.36 | 90.38 / 78.58 / 92.73 / 94.72 |
| Fusion | 95.36 / 89.12 | 80.92 / 89.12 / 95.08 | 86.73 / 94.85 / 96.97 | 91.01 / 80.13 / 92.09 / 95.91 |
| Hybrid | 95.36 / 89.12 | 80.92 / 90.48 / 95.08 | 85.20 / 93.30 / 96.97 | 91.01 / 79.32 / 91.72 / 95.91 |

Furkan → Fuat accounted for 31 of the 37 net zero-shot gains (139 to 170 correct). Fuat → Furkan improved from 117 to 123. The zero-shot macro result of 80.13% remains below pooled accuracy, reflecting unequal support and harder low-count words.

### Confusions

Entries count errors in either direction within the listed set, in **DBA-Scale / Judge / Fusion** order. The four-word row counts only substitutions within that group.

| Unordered pair or group | Same | Cross 0 | Cross 1 | Cross 2 |
|---|---:|---:|---:|---:|
| `best` / `better` | 3 / 3 / 3 | 7 / 7 / 6 | 4 / 4 / 4 | 3 / 3 / 3 |
| `let_me_see` / `see` | 3 / 3 / 1 | 0 / 0 / 0 | 1 / 1 / 0 | 1 / 1 / 0 |
| `soon_1` / `friday` / `thank_you` / `light_2` | 0 / 0 / 0 | 7 / 7 / 5 | 4 / 4 / 2 | 1 / 0 / 0 |
| `I_love_you` / `oh_I_see` | 0 / 0 / 0 | 0 / 1 / 1 | 0 / 0 / 0 | 0 / 0 / 0 |
| `everyday` / `who` | 0 / 0 / 0 | 5 / 4 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| `oh_I_see` / `where` | 0 / 0 / 0 | 4 / 3 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| `hello` / `will` | 0 / 0 / 0 | 4 / 4 / 1 | 0 / 0 / 0 | 1 / 1 / 0 |
| `my` / `please` | 2 / 2 / 0 | 4 / 4 / 1 | 2 / 2 / 1 | 1 / 1 / 0 |
| `dont_like` / `hot` | 3 / 3 / 4 | 3 / 3 / 1 | 3 / 3 / 3 | 2 / 2 / 2 |

The top-five shortlist contained the true label in 336/341 same-signer, 332/348 zero-shot, 336/341 one-shot and 285/287 two-shot queries. Judge gained only two net zero-shot decisions and did not change same-signer correctness. It cannot recover an excluded label. Fusion reduced zero-shot errors on the [predefined confusing pairs](PHASE1B_RESULTS.md) from 25 to 15, including fewer `hello` / `will` and `my` / `please` exchanges. It introduced an `I_love_you` / `oh_I_see` exchange and increased same-signer `dont_like` / `hot` errors. `best` / `better` remained difficult. Bend and motion overlap, unobserved contact and missing body-relative position are plausible constraints. The errors alone cannot establish physical indistinguishability.

## Open-set rejection

Each regime uses 135 folds from 27 query wearings and five disjoint ten-word blocks. Every take is untaught once and taught up to four times. Exclude untaught words from the gallery and calibration before any fitted operation. All roles use entire disjoint wearings. Exact membership and time substitutions are unchanged from the [Phase 1B protocol](PHASE1B_RESULTS.md).

| Regime | References | Taught calibration | Calibration n | Taught queries | Untaught queries |
|---|---|---|---:|---:|---:|
| Pool | Both signers | Two reserved wearings | 34–47 | 1,392 | 348 |
| Same | Query signer | Other reserved wearing(s) of that signer | 20–29 | 1,348 | 348 |
| Cross-source | Opposite signer | Source only, zero target samples | 24–29 | 1,392 | 348 |
| Cross-target | Opposite signer | Independent target wearing(s) | 20–29 | 1,392 | 348 |

Same has 35–40 taught classes after withholding calibration wearings. It omits 44 unsupported taught trials. The other regimes have 40. Cross-target has labeled target calibration and no target templates.

**Each cell is FAR95 / applied FAR / applied kept, in percent.** FAR95 describes ranking at exactly 95% known retention. As in Phase 1B, interpolate the adjacent ROC steps within each target signer and untaught block, keep ties together and weight by unknown count. Query labels are used only for this retrospective statistic and evaluation. No ROC cutoff enters prediction.

Applied FAR is accepted untaught / 348. Applied kept is accepted taught / eligible taught, regardless of classification. For each method and fold, independently accept scores ≤ the one-based rank `ceil(0.95 n)` among the n taught calibration scores. A low FAR caused by rejecting many taught queries does not meet the objective.

| Method | Pool | Same | Cross-source | Cross-target |
|---|---:|---:|---:|---:|
| DBA-Scale | 45.20 / 52.87 / 95.40 | 45.36 / 29.02 / 81.82 | 76.55 / 28.74 / 52.44 | 71.26 / 66.38 / 91.81 |
| Rocket | 63.32 / 42.24 / 86.85 | 73.07 / 41.95 / 79.15 | 80.37 / 27.01 / 59.05 | 82.30 / 56.03 / 84.48 |
| Interval | 72.51 / 50.86 / 87.36 | 75.43 / 50.29 / 82.64 | 81.42 / 48.85 / 73.20 | 79.83 / 69.83 / 88.29 |
| Judge | 57.70 / 39.66 / 87.43 | 60.14 / 33.91 / 83.09 | 83.20 / 19.83 / 47.13 | 82.18 / 72.41 / 89.22 |
| Fuse-R | 54.11 / 31.90 / 86.78 | 52.96 / 30.17 / 81.01 | 69.77 / 24.14 / 54.38 | 70.57 / 49.43 / 84.27 |
| Fuse-I | 63.26 / 42.24 / 86.78 | 56.91 / 31.90 / 81.53 | 73.65 / 24.43 / 53.81 | 79.57 / 61.21 / 86.71 |
| Fusion | 54.11 / 31.90 / 86.78 | 52.89 / 30.46 / 81.31 | 70.92 / 24.43 / 54.81 | 73.16 / 50.57 / 84.20 |
| Hybrid | 57.89 / 30.17 / 84.70 | 59.87 / 33.33 / 81.60 | 76.02 / 25.57 / 54.17 | 80.79 / 60.06 / 86.28 |
| Verify-A | 41.71 / 31.03 / 89.80 | 46.11 / 26.72 / 79.08 | 68.65 / 21.26 / 48.56 | 66.71 / 49.71 / 87.50 |
| Verify-R | 45.52 / 30.75 / 86.78 | 54.43 / 29.89 / 79.60 | 69.27 / 18.10 / 48.06 | 72.96 / 52.87 / 86.28 |
| Verify | 42.37 / 31.90 / 89.51 | 47.56 / 27.87 / 80.79 | 67.43 / 21.26 / 50.93 | 67.05 / 52.87 / 88.07 |
| Verify-J | 39.04 / 35.06 / 92.10 | 42.84 / 26.72 / 80.42 | 68.15 / 23.28 / 51.08 | 68.35 / 57.76 / 90.30 |
| Neighbor | 36.75 / 31.03 / 90.45 | 43.81 / 26.72 / 83.23 | 66.41 / 15.80 / 46.77 | 62.26 / 47.41 / 86.42 |
| Neighbor-J | 35.20 / 29.60 / 92.10 | 40.11 / 23.85 / 82.20 | 66.21 / 15.23 / 44.32 | 61.39 / 52.59 / 89.22 |
| Verify-Q | 43.16 / 31.90 / 88.29 | 53.65 / 33.05 / 78.04 | 72.76 / 20.11 / 49.71 | 73.55 / 46.84 / 83.48 |

### Retention and error composition

Pair and other counts partition the pooled false accepts using the fixed Phase 1B pair list. Kept and correct-and-kept counts use 1,392 taught trials. The last column is a separate sensitivity check using the largest taught calibration score per fold as cutoff, determined without query scores.

| Method | FA pair + other | Kept | Correct & kept | Max-cutoff FAR / kept % |
|---|---:|---:|---:|---:|
| DBA-Scale | 70 + 114 | 1328 | 1256 | 78.74 / 98.92 |
| Fusion | 51 + 60 | 1208 | 1192 | 48.85 / 92.24 |
| Verify-A | 58 + 50 | 1250 | 1212 | 49.71 / 95.04 |
| Verify | 57 + 54 | 1246 | 1210 | 50.57 / 95.33 |
| Verify-J | 59 + 63 | 1282 | 1234 | 56.61 / 96.34 |
| Neighbor | 55 + 53 | 1259 | 1219 | 42.53 / 94.61 |
| Neighbor-J | 50 + 53 | 1282 | 1235 | 51.72 / 95.91 |
| Verify-Q | 46 + 65 | 1229 | 1193 | 49.43 / 93.68 |

Neighbor-J accepted 81 fewer untaught queries than DBA-Scale at the primary cutoff, but also rejected 46 more taught trials. Its 103 false accepts included 10 `better → best`, five `best → better` and five `let_me_see → see`. It correctly accepted 1,235 taught trials, versus 1,256 for the baseline. With the maximum calibration cutoff, Neighbor-J reached 95.91% retention at 51.72% FAR. In that sensitivity check Verify-A achieved 49.71% FAR at 95.04% retention. The matched-retention curve and applied operating points answer different questions.

**Source-only rejection still fails to transfer.** Fuat → Furkan / Furkan → Fuat taught retention was 10.69% / 84.82% for DBA-Scale, 15.13% / 66.96% for Neighbor-J and 21.38% / 71.68% for Verify-Q. Query-wise standardization did not preserve the operating point. Neighbor-J improved cross-source FAR95 by 10.34 percentage points versus the baseline but still accepted about two thirds of unknowns at that retention. The data contain no non-sign background motion. These results cannot estimate continuous false triggers per hour.

## Methods and fixed settings

All signals use the frozen 32 × 14 DBA-Scale input, with start-pose conjugation, IMU trimming, soft-clipped normalized finger bends, six orientation values and three aligned acceleration values. Class and feature statistics use a fresh fit for each gallery. Every template uses the original diagonal weights, five DBA passes, ±4 step band and two-pass affine comparison.

### Deterministic features and classifiers

- **Rocket** is a MiniRocket-style variant. A fixed xorshift32 seed `0x6f43ba21` defines 384 length-nine kernels. Each kernel sums one to three channels selected without replacement from 14 levels and 14 first differences. The latter use next minus previous sample with one-sided endpoints. Each kernel has three +2 taps and six −1 taps. Dilations cycle from one to four. Padding is zero or valid, with zero padding for dilation four. Divide responses by three times the channel count. Pool fractions exceeding −0.15, 0 and +0.15 plus the maximum, giving 1,536 features. Only the zero-threshold fraction is invariant to positive response scaling. Padding and nonzero thresholds limit invariance.
- **Interval** uses the entire take, both halves, four quarters and the final four steps. For each channel/window compute P10, median, P90, mean, fitted end-to-end slope change, mean square and mean absolute first difference. Append 14 final values and 90 mean finger × orientation products over the full, second-half and final-four windows. Total 888 features.
- Both models use one-hot ridge regression. Center each feature using training rows and divide by `sqrt(feature_count × (variance + 0.0025))`. Center targets by class frequency. Solve the dual system with diagonal penalty 0.15 by Cholesky on the PC and fold the scaling and intercept into float32 class weights for inference.

### Alignment, judging and fusion

- **Judge** shortlists the five nearest distinct words and retains each word's closest signer prototype. Recompute the bounded per-finger affine transformation on the first DTW path and align again. Verify that the reconstructed score matches the frozen comparison. On the prototype timeline take RMS residuals over aligned query frames per step and channel. Append three modality RMS values, RMS gain deviation and offset, paid penalty per step and final distance, yielding 455 features.
- Form true-minus-rival feature differences for the four rivals when an inner taught probe has its true label in the shortlist. Fit a shared L2 pairwise logistic judge. Add its candidate score to calibrated DBA evidence and restrict the choice to those five words. **Hybrid** adds the same judge to Fusion evidence on the same shortlist.
- Fit one inverse temperature per model by minimizing inner out-of-wearing multiclass log loss on supported probes. Use 18 derivative bisection steps in [0.05, 100]. DBA evidence is negative log distance. Ridge evidence is the linear output. **Fuse-R** and **Fuse-I** sum 55% calibrated DBA and 45% calibrated Rocket or Interval logits, equivalent for a given query to combining log probabilities up to an additive constant. **Fusion** selects the lower inner log-loss ridge model, Rocket in 311/327 fits and Interval in 16. Weights 55/45 were fixed. No outer query selects a model. Standalone classifiers, fusions, Judge and Hybrid use one minus the maximum softmax probability as their default rejection score.

### Trainable verification

Known versus pseudo-unknown is the verifier target even for misclassified taught probes. All verifiers preserve Fusion's identity. The logistic models use equal positive and negative class weight, scaled inputs, 55 full-batch steps at step size 2 and L2 gradient coefficient 0.025. Pairwise training uses the same settings on positive preference differences with RMS scaling and no intercept. Verifier rejection uses the negative acceptance logit. Let d be the smallest DBA distance and r the nearest other-word distance.

- **DBA-Scale** uses the original Joint score `(d / σ) × (d / r)`. Gallery spread σ pools nearest same-word distances across different wearings and shrinks toward the global median with three prior votes.
- **Verify-A** uses d, spread-normalized distance, Joint, three aligned modality residuals for the nearest template, gain, offset and square root of the paid penalty per step. Shared cues include d/r, margin, model agreement, individual and cross-model posterior values, posterior gaps, normalized entropies and posterior overlap.
- **Verify-R** uses those shared cues plus class-impostor Z, within-query T and their average, distance relative to the rival median, an interquartile-range standardized distance, standardized gap and residuals relative to d. **Verify** combines both feature sets. **Verify-J** adds log Joint to half the Verify rejection logit.
- **Neighbor** adds the distance, spread, agreement and relative score of unit-normalized Rocket features against one normalized centroid per taught word, plus raw and standardized ridge responses. Centroid spread uses cross-wearing nearest neighbors with two unit-distance prior votes. **Neighbor-J** applies the same Joint combination. **Verify-Q** instead standardizes the DBA and selected ridge evidence separately within each query using mean/SD and median/IQR, then uses relative gaps, normalized posterior entropy, agreement, overlap and DBA cohort cues.
- Neighbor, Neighbor-J and Verify-Q were exploratory follow-ups after the initial 12 rows. The original 98,796 decisions were unchanged on rerun. The final 15 rows are development comparisons, with no locked-set confirmation.

## PC timing and ESP32-S3 budgets

Measured on an Intel Core i5-12450H with Python 3.12.10 and GCC 16.2 C++17, `-O3 -ffp-contract=off`. Each method ran independently on the 348 cross0 probes. The order rotates by take. Each timed call starts with raw in-memory channels and includes fresh preprocessing, feature extraction and its own matching, classification and rejection score. Exclude recording, disk I/O, fitting and threshold selection. Each standalone result matched the batched evaluation. P95 uses one-based rank ceil(0.95 n). Timing varies with system load.

| Method | PC median / P95 ms | Flash KiB | RAM KiB | S3 ms |
|---|---:|---:|---:|---:|
| DBA-Scale | 3.132 / 4.276 | 175.84 | 31.69 | 23.33–80.46 |
| Rocket | 2.745 / 3.689 | 306.21 | 38.83 | 9.72–41.97 |
| Interval | 2.652 / 3.620 | 173.65 | 32.67 | 6.26–29.93 |
| Judge | 3.225 / 4.658 | 177.63 | 42.55 | 24.43–84.24 |
| Fuse-R | 3.247 / 4.619 | 482.05 | 41.44 | 28.82–101.26 |
| Fuse-I | 3.174 / 4.261 | 349.48 | 35.28 | 25.36–89.22 |
| Fusion | 3.255 / 4.314 | 482.05 | 41.44 | 28.82–101.26 |
| Hybrid | 3.330 / 4.420 | 483.83 | 52.30 | 29.88–104.75 |
| Verify-A | 3.240 / 4.523 | 482.14 | 45.21 | 29.07–102.25 |
| Verify-R | 3.263 / 4.546 | 482.15 | 45.21 | 29.07–102.25 |
| Verify | 3.269 / 4.413 | 482.18 | 45.21 | 29.07–102.25 |
| Verify-J | 3.243 / 4.436 | 482.18 | 45.21 | 29.07–102.25 |
| Neighbor | 3.318 / 4.550 | 968.07 | 54.80 | 32.40–114.71 |
| Neighbor-J | 3.278 / 4.532 | 968.07 | 54.80 | 32.40–114.71 |
| Verify-Q | 3.271 / 4.487 | 482.12 | 41.44 | 28.86–101.55 |

**Hardware estimates are incremental planning budgets.** No board build, physical glove, BLE contention measurement or live inference test was performed. The PC trainer uses dynamic storage. A device port must keep weights and prototypes in Flash, use bounded scratch buffers and fit on the PC. The estimates assume 50 words, two signers, 100 DBA templates if needed, single-precision inference, one 240 MHz core and no PSRAM. The PC cross0 galleries need only 50 DBA prototypes. All modeled scenarios are below one second after capture and below 55 KiB working RAM. Actual availability depends on firmware, the Flash partition map and BLE use.

- Flash includes a threshold, required per-class parameters and model data. DBA uses 100 × (32 × 14 × 4 + 2) bytes plus 14 float weights and 50 triples of spread, cohort mean and SD. Each ridge uses 50 × (feature count + 1) floats. Budget 16 bytes per kernel and three inverse temperatures for trainable rows. Judge adds 456 floats. Each verifier stores one coefficient per cue and an intercept. Neighbor additionally budgets 50 centroids and two scaling vectors in Rocket space, 50 spread values and, conservatively, both ridge models. Fusion and Hybrid allow the larger of the two ridge choices.
- RAM includes 420 × 13 float-sized input values, a query sequence, 2 KiB for preprocessing and a 4 KiB allowance for class scores and intermediate arrays. DBA uses two DTW rows, band backpointers and an adjusted template. Include per-method feature buffers and residuals. This accounting adds 4 KiB to the historical DBA RAM estimate. Its single cutoff uses 36 fewer Flash bytes than the Phase 1B ten-cutoff budget. The frozen historical figures remain 175.88 KiB Flash and 27.69 KiB RAM. Program code, firmware, BLE, stacks and heap overhead are separate.
- S3 time uses 1.016–5.08 million preprocessing cycles. Each DBA comparison or shortlisted replay costs two passes × 268 cells × 76–228 cycles plus 5,100–20,100 cycles. Add 5,000–25,000 cycles per residual view. Rocket extraction assumes 1–4 million cycles and Interval 0.3–1.5 million. Linear projections use 4–12 cycles per coefficient. Allow 10,000–70,000 cycles each for calibration/fusion and verification, plus centroid comparisons where applicable. Divide by 240,000 for ms. These assumed cycle costs require hardware validation.

## Reproduction

The [harness](../tools/phase2/harness.py) uses Python standard library and a C++17 compiler (`g++` or `CXX`). The [native engine](../tools/phase2/engine.cpp) links the frozen Phase 1B DTW implementation directly. It uses no deep-learning framework. Commands run from the project root are

```powershell
python -m unittest discover -s tools/phase1 -v
python -m unittest discover -s tools/phase2 -v
python tools/phase2/run.py
python tools/phase2/assess.py
python tools/phase2/costs.py
```

[The tests](../tools/phase2/test_phase2.py) check outer and inner roles, class and wearing exclusion, unlisted-file rejection before access, poisoned non-gallery inputs, historical scores, shortlist confinement and method-specific inference. The runtime audit reconciles every fold, pseudo-label count, model choice, prediction, threshold and decision. The study writes only to `build/phase2/`, including the fit and split logs, calibration scores and per-query decisions.

Saved data include [closed-set metrics](phase2_closed.csv), [open-set metrics by signer and regime](phase2_open.csv), [directed confusion counts](phase2_confusions.csv) and [cost estimates](phase2_costs.csv).
