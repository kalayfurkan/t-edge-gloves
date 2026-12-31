# Phase 1B — template matching on the frozen development set

**Use DBA-Scale as the compact development reference.** It stored one template per signer and word and scored 312/341 same-signer, 256/348 zero-shot, 298/341 one-shot and 266/287 two-shot. The best same-signer full gallery, BothScale, gained one correct query. DBA-Scale matched or exceeded its full-gallery counterpart SoftAffine on all four protocols.

**Rejection is still the limiting factor.** On the original pooled protocol, DBA-Scale with the joint score accepted 184/348 untaught queries (52.87%) and kept 1,328/1,392 taught trials (95.40%). Phase 1A DiagBand accepted 272/348 (78.16%) and kept 1,325/1,392 (95.19%). That is 88 fewer false accepts at slightly higher retention. Correctly identified and retained taught trials rose from 1,157 to 1,256. The source-only cutoff transferred poorly across signers.

## Scope and verification

Only the 348 development takes from 27 wearings in the [frozen manifest](phase1_split.csv) were eligible. The loader checks membership before opening a measurement, then verifies its content hash. The 80 locked takes and 19 later Fuat takes remained sealed. The [21 historical rows](phase1_metrics.csv) reproduced byte for byte, SHA-256 `9d258e35518830a410a5c318f435848c726461d81635fb6a71fc8d3d8b04eda3`. Timing is measured separately. No classifier was trained.

The main study checked 647 folds, 115,262 method-query rows and 27,000 independently calibrated score cutoffs. A row is a decision under a specific protocol. Repeated evaluations of one take and takes from one wearing are correlated. All findings are exploratory on two signers. The corpus contains isolated signs, with no background or non-sign negatives.

## Identification

The [Phase 1A split rules](PHASE1_PLAN.md) are unchanged. Each fold withholds one entire (signer, calibration time) group. Same-signer galleries use the other wearings of that signer. Seven unsupported queries cannot be scored there. Cross-signer galleries contain all opposite-signer development takes. For each label add one example from each of the earliest one or two distinct non-query target wearings when the full quota is available. Otherwise that label stays source-only. Only exact-quota queries enter the 1/2-shot columns. Zero-shot uses no target examples and still uses the query's own glove calibration.

Entries are correct counts (top-1 %) before rejection. The last column is correct counts on the identical 287 two-shot-eligible queries for 0 / 1 / 2 shots. The 0/1/2 columns cover 50/50/41 pooled labels respectively.

| Method | Same 341 | Cross 0 · 348 | Cross 1 · 341 | Cross 2 · 287 | Paired 0 / 1 / 2 |
|---|---:|---:|---:|---:|---:|
| DiagBand | 299 (87.68) | 240 (68.97) | 280 (82.11) | 255 (88.85) | 212 / 240 / 255 |
| Yaw | 304 (89.15) | 238 (68.39) | 283 (82.99) | 255 (88.85) | 212 / 243 / 255 |
| Fingers | 300 (87.98) | 240 (68.97) | 277 (81.23) | 256 (89.20) | 211 / 238 / 256 |
| Both | 302 (88.56) | 233 (66.95) | 280 (82.11) | 255 (88.85) | 207 / 241 / 255 |
| Soft | 309 (90.62) | 252 (72.41) | 290 (85.04) | 262 (91.29) | 219 / 247 / 262 |
| Affine | 308 (90.32) | 255 (73.28) | 289 (84.75) | 264 (91.99) | 217 / 241 / 264 |
| SoftAffine | 309 (90.62) | 254 (72.99) | 293 (85.92) | 265 (92.33) | 214 / 244 / 265 |
| BothScale | 313 (91.79) | 249 (71.55) | 295 (86.51) | 262 (91.29) | 211 / 247 / 262 |
| Rot-med | 276 (80.94) | 216 (62.07) | 276 (80.94) | 237 (82.58) | 189 / 235 / 237 |
| Rot-DBA | 294 (86.22) | 249 (71.55) | 285 (83.58) | 260 (90.59) | 211 / 242 / 260 |
| Diag-med | 287 (84.16) | 223 (64.08) | 282 (82.70) | 245 (85.37) | 200 / 242 / 245 |
| DBA | 298 (87.39) | 256 (73.56) | 289 (84.75) | 261 (90.94) | 225 / 247 / 261 |
| DBA-Scale | 312 (91.50) | 256 (73.56) | 298 (87.39) | 266 (92.68) | 215 / 248 / 266 |
| DBA-All | 309 (90.62) | 242 (69.54) | 296 (86.80) | 264 (91.99) | 208 / 249 / 264 |

DBA-Scale gained 20 and lost 7 same-signer decisions relative to DiagBand. Its zero-shot gains/losses were 36/20. The paired improvement with support was 215 → 248 → 266 correct (74.91% → 86.41% → 92.68%). Plain DBA tied DBA-Scale on all zero-shot queries and scored 225/287 on the paired subset. These data do not establish a universal best method.

### Geometry and scale ablations

All rows retain the 32-step, 14-channel sequence and ±4-step band from [Phase 1A](PHASE1_RESULTS.md). DiagBand estimates diagonal channel weights from gallery-only within-word residual variance with 20% shrinkage. Changes are optional and off by default in the historical path.

- **Yaw** replaces full start-frame removal with the inverse of the initial sensor X heading projected on the horizontal plane. Near vertical X, use projected Y minus 90°. Both orientation and linear acceleration use this same world-Z rotation. Rotate the rest acceleration bias into that frame as well. Preserve quaternion sign continuity, unit length and initial pitch/roll, including on fallback starts. A moving start can still bias heading. Yaw fixed five same-signer errors with no new ones. It gained six and lost eight zero-shot queries.
- **Fingers** adds a bend condition to both forward and backward motion searches. Compare seven-frame voltage medians to the corresponding seven-frame edge median, scaled by max(open minus closed, 80 mV). Trigger on one absolute change above 0.35 spans or two above 0.20. The combined IMU-or-finger departure must persist for 40 ms. Use the earlier onset for rest estimation. Starts moved earlier in 260 takes (median 39 ms among changes), ends later in 20 (91 ms), and 53 rest windows shortened. Fallback starts rose from 8 to 15. Six same-signer corrections and five regressions produced a net gain of one. These window changes do not prove that every newly detected movement was intentional.
- **Both** enables Yaw and Fingers together. It lost seven net zero-shot queries versus DiagBand. Preserve full start removal and IMU trimming for the compact reference.
- **Soft** applies `2 tanh(x/2)` to each rest-normalized bend before fitting weights and matching. **Affine** uses per-comparison correction, without estimating a new wearing transform from query labels. For the ordinary DTW path of length L, solve per finger for gain a and offset b minimizing `Σ(a x_template + b − x_query)² + L[0.35(a−1)² + 2b²]`. Clamp gain to 0.7–1.3, recompute the conditional offset and clamp to ±0.15. Realign once using the adjusted template and add the channel-weighted penalty before taking the square root of cost / 32. This is a bounded two-pass approximation, directional from template to query.
- **SoftAffine** uses both scale changes. **BothScale** also enables both geometry changes. **DBA-Scale** and **DBA-All** compress those respective galleries.

### Signer and calibration breakdown

Counts below are correct queries. Standard and Separate partition Furkan's same-signer trials by the query wearing's thumb calibration. The direction columns are 0 / 1 / 2 shots, with denominators 152 / 147 / 122 for Fuat → Furkan and 196 / 194 / 165 for Furkan → Fuat.

| Method | Fuat /194 | Furkan /147 | Standard /81 | Separate /66 | Fuat → Furkan 0 / 1 / 2 | Furkan → Fuat 0 / 1 / 2 |
|---|---:|---:|---:|---:|---:|---:|
| DiagBand | 181 | 118 | 70 | 48 | 101 / 115 / 102 | 139 / 165 / 153 |
| Yaw | 183 | 121 | 71 | 50 | 100 / 116 / 104 | 138 / 167 / 151 |
| Fingers | 178 | 122 | 71 | 51 | 102 / 117 / 105 | 138 / 160 / 151 |
| Both | 179 | 123 | 72 | 51 | 99 / 117 / 104 | 134 / 163 / 151 |
| Soft | 183 | 126 | 72 | 54 | 105 / 118 / 105 | 147 / 172 / 157 |
| Affine | 183 | 125 | 70 | 55 | 115 / 120 / 107 | 140 / 169 / 157 |
| SoftAffine | 184 | 125 | 70 | 55 | 117 / 121 / 107 | 137 / 172 / 158 |
| BothScale | 183 | 130 | 71 | 59 | 113 / 121 / 106 | 136 / 174 / 156 |
| Rot-med | 176 | 100 | 57 | 43 | 97 / 114 / 97 | 119 / 162 / 140 |
| Rot-DBA | 179 | 115 | 66 | 49 | 106 / 117 / 103 | 143 / 168 / 157 |
| Diag-med | 176 | 111 | 65 | 46 | 97 / 119 / 100 | 126 / 163 / 145 |
| DBA | 181 | 117 | 70 | 47 | 110 / 121 / 105 | 146 / 168 / 156 |
| DBA-Scale | 185 | 127 | 72 | 55 | 117 / 125 / 108 | 139 / 173 / 158 |
| DBA-All | 182 | 127 | 72 | 55 | 106 / 120 / 109 | 136 / 176 / 155 |

Furkan’s two separate-thumb wearings had thumb spans of 122 and 157 mV versus 56–132 mV across his six other wearings. Their ring spans were 103 and 121 mV versus 140–243 mV. The change extends beyond the thumb. Affine alone improved the separate-thumb subset from 48/66 to 55/66 while the standard subset stayed at 70/81. Six of the seven net gains came from the 30 December wearing (9/18 → 15/18). Restricting to the 40 labels present in both subsets gave 38/49 → 42/49 for separate-thumb queries. Fit, date, vocabulary and calibration procedure vary together. The evidence supports a scale mismatch contribution but cannot isolate a causal thumb effect.

### Compression and target support

Rot-med and Rot-DBA use fixed double orientation weight. Diag-med and DBA use gallery-only diagonal weights. Select the minimum total distance medoid per signer and word, breaking ties by take ID. DBA starts there, aligns each member to the current prototype and averages all matched frames for each step for five passes. Re-orthonormalize the two rotation columns after each update. A singleton is unchanged. Prototype construction uses unadjusted DTW on the selected representation. The affine fit runs only at comparison time. No local variance tensor is stored.

With identical Rotation weights DBA improved on medoids by 18 / 33 / 9 / 23 correct across same / 0 / 1 / 2. With diagonal weights the gains were 11 / 33 / 7 / 16. For DBA-Scale, nearest selects the better of the source and target prototypes. Target uses the target prototype alone when available. Blend uses 70% target and 30% source distance. Both alternatives retain the source for unsupported labels. All 50 labels compete throughout.

| Prototype | 1 nearest | 1 target | 1 blend | 2 nearest | 2 target | 2 blend |
|---|---:|---:|---:|---:|---:|---:|
| Rot-DBA | 285 (83.58) | 256 (75.07) | 273 (80.06) | 260 (90.59) | 250 (87.11) | 250 (87.11) |
| DBA | 289 (84.75) | 264 (77.42) | 274 (80.35) | 261 (90.94) | 250 (87.11) | 255 (88.85) |
| DBA-Scale | 298 (87.39) | 278 (81.52) | 292 (85.63) | 266 (92.68) | 260 (90.59) | 264 (91.99) |
| DBA-All | 296 (86.80) | 282 (82.70) | 293 (85.92) | 264 (91.99) | 259 (90.24) | 263 (91.64) |

The nearest prototype from either signer won all eight support comparisons. Target priority discarded useful source examples. With one prototype per signer, reference count no longer favors the source.

## Untaught-word rejection

Each residue of the case-sensitive sorted word index modulo 5 supplies ten untaught labels. Exclude those labels from all references, variance estimates, cohorts, prototypes and threshold calibration. Each regime uses 135 folds. All 348 takes serve once as unknown. Taught queries occur in up to four other label splits. Target enrollment for the closed-set few-shot study is separate from the rejection protocols.

| Regime | Gallery | Taught-only cutoff data | Calibration n per fold | Taught trials |
|---|---|---|---:|---:|
| Pool | Both signers, original Phase 1A | Original two whole calibration wearings | 34–47 | 1,392 |
| Same | Query signer only | Other reserved wearing(s) of that signer | 20–29 | 1,348 |
| Cross-source | Opposite signer only | Reserved source wearings, zero target samples | 24–29 | 1,392 |
| Cross-target | All opposite-signer taught references | Other reserved target wearing(s), no target templates | 20–29 | 1,392 |

All roles are disjoint by wearing. Pool uses the exact [Phase 1A reservations](PHASE1_PLAN.md). For the other regimes reserve the first applicable time in each following pair, substituting the second only on a query conflict. Fuat uses 22 Dec 22:18:06.258Z / 22:02:11.315Z and 24 Dec 18:27:31.878Z / 19:35:04.666Z. Furkan uses 28 Dec 12:23:38.806Z / 26 Dec 11:53:49.697Z. Same has 35–40 taught classes. Reserving whole sessions removes the last reference for 44 taught trials. Those trials are excluded, never relabeled as unknown. The other regimes have 40 taught classes. Their gallery sizes and compositions differ, so differences across regimes cannot be attributed to the cutoff alone.

**Two different measurements.** Each table cell below is **FAR95 / applied FAR / applied kept**, in percent. Lower false acceptance is better.

1. **FAR95** is a descriptive ROC comparison at matched 95% taught retention. Within each target signer and held-out ten-word block, rank the out-of-fold scores and linearly interpolate the adjacent known-retention steps bracketing 95%, treating ties as one step. Weight the ten strata by unknown count. This uses evaluation labels for a curve statistic only. No ROC cutoff is fed to the recognizer. The statistic can differ substantially from performance under a fixed calibration policy.
2. **Applied FAR** is the number of accepted untaught trials divided by 348. **Applied kept** is the number of accepted taught trials divided by the applicable taught total. In each fold accept scores ≤ the one-based rank `ceil(0.95 n)` of separate taught calibration scores, including misclassified examples. This is the honest operating point and the comparison with Phase 1A. A low applied FAR with poor retention does not meet the 95% objective.

### Raw nearest distance

| Method | Pool | Same | Cross-source | Cross-target |
|---|---:|---:|---:|---:|
| DiagBand | 73.13 / 78.16 / 95.19 | 68.56 / 58.05 / 85.98 | 86.90 / 59.20 / 72.27 | 85.07 / 71.84 / 88.22 |
| Yaw | 72.83 / 80.17 / 95.33 | 67.21 / 58.62 / 86.50 | 86.51 / 57.47 / 70.62 | 85.26 / 75.57 / 90.45 |
| Fingers | 73.53 / 79.89 / 95.40 | 69.96 / 58.33 / 85.98 | 86.95 / 58.05 / 71.34 | 84.78 / 77.87 / 91.59 |
| Both | 73.49 / 83.33 / 96.19 | 69.70 / 60.06 / 86.57 | 86.95 / 58.05 / 70.26 | 85.26 / 80.17 / 92.31 |
| Soft | 64.71 / 78.16 / 94.97 | 61.82 / 50.29 / 89.61 | 79.99 / 49.71 / 67.31 | 74.48 / 70.98 / 92.24 |
| Affine | 68.98 / 79.89 / 96.05 | 60.50 / 49.14 / 89.47 | 84.07 / 54.02 / 68.75 | 80.30 / 69.54 / 88.36 |
| SoftAffine | 60.30 / 78.45 / 96.05 | 54.68 / 41.09 / 88.87 | 79.07 / 48.85 / 63.36 | 74.51 / 70.40 / 91.67 |
| BothScale | 61.51 / 79.89 / 96.62 | 57.83 / 40.80 / 88.20 | 76.36 / 45.69 / 61.85 | 74.17 / 72.70 / 94.47 |
| Rot-med | 77.20 / 87.36 / 94.76 | 76.15 / 67.53 / 87.91 | 90.27 / 68.10 / 79.38 | 89.37 / 83.05 / 90.95 |
| Rot-DBA | 73.86 / 88.79 / 95.55 | 75.06 / 66.09 / 88.28 | 88.81 / 68.10 / 80.68 | 87.39 / 83.62 / 92.03 |
| Diag-med | 73.39 / 80.17 / 94.25 | 70.68 / 67.82 / 90.80 | 89.67 / 70.11 / 80.46 | 87.73 / 78.74 / 89.80 |
| DBA | 70.56 / 82.47 / 94.97 | 65.85 / 60.06 / 88.50 | 90.30 / 64.66 / 76.65 | 86.26 / 77.30 / 90.23 |
| DBA-Scale | 59.64 / 80.17 / 95.98 | 54.22 / 38.22 / 85.16 | 79.63 / 54.31 / 62.00 | 73.99 / 72.70 / 93.89 |
| DBA-All | 60.17 / 84.48 / 97.49 | 52.69 / 37.93 / 85.24 | 80.55 / 52.59 / 60.49 | 73.42 / 77.30 / 95.11 |

### Rejection scores

Use the raw nearest word for identification throughout. Let d be its minimum distance over templates and r the minimum for a different word. Fit score statistics from the current taught gallery alone. Every rule receives its own calibration threshold.

- **Spread** is d / σ. Within each word, find each reference's nearest raw same-word take from a different wearing. Give each wearing one vote via its median distance. Shrink their mean toward the global median of all votes with three prior votes. A singleton uses the prior. Use raw gallery members for the spread even with DBA.
- **Z** standardizes d against distances to the selected class from gallery examples of all other labels. **T** standardizes d against the query's distances to the other taught classes, one minimum per class. Use population standard deviations with a 10⁻⁶ floor. **S** averages Z and T.
- **Ratio** is d / r. **Margin** is (d − r) / (d + r). They are monotone transformations and gave identical decisions. **Gap** is (d − r) / T-cohort standard deviation.
- **Joint** multiplies Spread and Ratio. **Sgap** adds S and Gap. All use lower-is-better scores. No learned mixing coefficients.

| Method | Rule | Pool | Same | Cross-source | Cross-target |
|---|---:|---:|---:|---:|---:|
| DiagBand | spread | 70.39 / 66.67 / 93.68 | 61.87 / 48.56 / 84.72 | 82.33 / 45.69 / 65.66 | 79.87 / 62.07 / 87.79 |
| DiagBand | Z | 70.16 / 71.55 / 93.82 | 67.11 / 54.89 / 88.35 | 84.14 / 48.28 / 68.39 | 82.17 / 64.08 / 86.93 |
| DiagBand | T | 71.35 / 58.62 / 86.42 | 66.48 / 50.00 / 85.01 | 85.89 / 47.41 / 69.90 | 86.19 / 57.18 / 80.32 |
| DiagBand | S | 67.93 / 54.89 / 87.57 | 64.77 / 47.99 / 85.68 | 83.25 / 37.64 / 65.37 | 78.86 / 56.61 / 83.91 |
| DiagBand | ratio | 76.38 / 62.64 / 88.72 | 80.13 / 55.46 / 87.31 | 88.86 / 39.94 / 65.52 | 86.16 / 76.72 / 90.88 |
| DiagBand | margin | 76.38 / 62.64 / 88.72 | 80.13 / 55.46 / 87.31 | 88.86 / 39.94 / 65.52 | 86.16 / 76.72 / 90.88 |
| DiagBand | gap | 80.88 / 70.98 / 88.86 | 83.30 / 62.07 / 87.61 | 88.97 / 53.16 / 69.61 | 88.86 / 79.31 / 90.30 |
| DiagBand | joint | 64.05 / 58.62 / 92.82 | 59.43 / 43.39 / 84.87 | 80.20 / 34.48 / 60.78 | 78.68 / 63.22 / 89.73 |
| DiagBand | Sgap | 71.41 / 58.33 / 86.93 | 68.88 / 46.55 / 85.16 | 82.61 / 35.34 / 63.22 | 79.14 / 58.05 / 83.19 |
| SoftAffine | spread | 48.06 / 68.39 / 95.83 | 51.42 / 36.21 / 88.35 | 71.97 / 40.80 / 59.63 | 68.65 / 62.64 / 90.88 |
| SoftAffine | Z | 56.71 / 64.94 / 94.47 | 55.14 / 46.55 / 89.69 | 77.89 / 33.91 / 63.07 | 77.28 / 63.51 / 89.08 |
| SoftAffine | T | 63.56 / 54.31 / 88.29 | 62.01 / 49.43 / 85.09 | 82.51 / 45.40 / 69.25 | 83.51 / 60.63 / 82.61 |
| SoftAffine | S | 54.87 / 58.33 / 93.68 | 52.23 / 44.54 / 86.80 | 72.93 / 35.06 / 66.24 | 74.38 / 63.22 / 87.00 |
| SoftAffine | ratio | 59.08 / 64.37 / 92.46 | 62.92 / 37.64 / 85.91 | 84.43 / 40.23 / 60.20 | 80.75 / 75.29 / 91.38 |
| SoftAffine | margin | 59.08 / 64.37 / 92.46 | 62.92 / 37.64 / 85.91 | 84.43 / 40.23 / 60.20 | 80.75 / 75.29 / 91.38 |
| SoftAffine | gap | 72.54 / 65.52 / 90.80 | 72.77 / 52.59 / 86.42 | 85.79 / 49.43 / 70.26 | 82.60 / 79.02 / 91.88 |
| SoftAffine | joint | 39.04 / 50.86 / 93.61 | 46.02 / 31.61 / 86.65 | 73.39 / 33.91 / 56.90 | 68.66 / 61.49 / 90.80 |
| SoftAffine | Sgap | 56.05 / 57.47 / 93.39 | 53.48 / 42.24 / 85.61 | 73.13 / 37.07 / 62.79 | 74.20 / 58.05 / 84.27 |
| DBA | spread | 67.86 / 75.00 / 95.76 | 60.27 / 46.55 / 86.57 | 88.19 / 55.75 / 67.74 | 82.57 / 64.37 / 88.72 |
| DBA | Z | 69.45 / 71.55 / 93.82 | 67.01 / 55.75 / 88.72 | 85.11 / 55.17 / 73.49 | 83.76 / 70.98 / 89.66 |
| DBA | T | 68.39 / 46.26 / 84.63 | 67.21 / 48.56 / 85.98 | 85.07 / 40.80 / 68.03 | 86.49 / 63.22 / 83.26 |
| DBA | S | 65.82 / 57.18 / 89.44 | 63.55 / 47.41 / 87.09 | 84.54 / 41.95 / 69.40 | 83.62 / 64.94 / 86.28 |
| DBA | ratio | 70.36 / 46.26 / 84.91 | 77.01 / 53.16 / 84.87 | 87.95 / 32.18 / 56.32 | 85.14 / 79.31 / 89.22 |
| DBA | margin | 70.36 / 46.26 / 84.91 | 77.01 / 53.16 / 84.87 | 87.95 / 32.18 / 56.32 | 85.14 / 79.31 / 89.22 |
| DBA | gap | 75.70 / 54.02 / 84.27 | 82.57 / 58.33 / 85.09 | 89.27 / 38.51 / 59.99 | 88.22 / 81.61 / 89.66 |
| DBA | joint | 60.63 / 56.90 / 92.10 | 59.55 / 46.26 / 85.46 | 88.58 / 46.55 / 65.23 | 80.34 / 60.92 / 88.51 |
| DBA | Sgap | 59.70 / 46.26 / 85.42 | 64.70 / 47.41 / 85.53 | 84.44 / 36.49 / 64.87 | 81.32 / 54.02 / 79.67 |
| DBA-Scale | spread | 46.51 / 72.99 / 96.77 | 50.78 / 35.92 / 87.24 | 74.99 / 48.28 / 60.42 | 69.86 / 63.22 / 91.52 |
| DBA-Scale | Z | 59.71 / 66.67 / 94.83 | 57.43 / 48.56 / 89.17 | 76.55 / 48.28 / 72.13 | 77.93 / 66.95 / 91.02 |
| DBA-Scale | T | 61.61 / 48.56 / 86.93 | 61.25 / 47.41 / 86.05 | 79.94 / 41.38 / 69.47 | 80.40 / 58.91 / 82.04 |
| DBA-Scale | S | 54.67 / 55.17 / 92.60 | 54.45 / 43.39 / 86.80 | 76.74 / 35.92 / 67.46 | 78.86 / 59.48 / 86.71 |
| DBA-Scale | ratio | 62.11 / 40.80 / 88.43 | 64.93 / 35.06 / 82.27 | 87.24 / 16.67 / 45.04 | 89.67 / 77.87 / 89.08 |
| DBA-Scale | margin | 62.11 / 40.80 / 88.43 | 64.93 / 35.06 / 82.27 | 87.24 / 16.67 / 45.04 | 89.67 / 77.87 / 89.08 |
| DBA-Scale | gap | 72.76 / 41.67 / 83.12 | 75.13 / 46.55 / 83.01 | 90.92 / 32.76 / 56.90 | 91.34 / 84.20 / 88.51 |
| DBA-Scale | joint | 45.20 / 52.87 / 95.40 | 45.36 / 29.02 / 81.82 | 76.55 / 28.74 / 52.44 | 71.26 / 66.38 / 91.81 |
| DBA-Scale | Sgap | 56.16 / 51.72 / 91.67 | 56.15 / 42.82 / 85.46 | 79.97 / 28.74 / 59.63 | 78.35 / 56.03 / 84.34 |

SoftAffine Joint had the lowest matched pooled FAR95 (39.04%), while its applied cutoff retained only 93.61% of taught trials. DBA-Scale Joint reached 95.40% pooled retention. With zero target data it accepted just 28.74% of untaught probes but kept only 52.44% of taught probes. In particular Fuat → Furkan kept 10.69% and Furkan → Fuat kept 84.82%. This is a calibration failure. The pooled operating point does not describe an unseen signer.

### Sensitivity to broader calibration

This additional DBA-Scale study changes enrollment requirements and stays outside the main comparison. For Same, reserve the largest development wearing of the signer (42 or 49 takes), falling back to the original Same reservation if it is queried. Remove unsupported known trials. For Cross-target, reserve every other target wearing for taught-only calibration with unchanged source references.

| Regime and score | Calibration n | False accepts / 348 | Taught kept | FAR % | Kept % |
|---|---:|---:|---:|---:|---:|
| Same Joint, main | 20–29 | 101 | 1,103/1,348 | 29.02 | 81.82 |
| Same Joint, broader | 24–39 | 168 | 1,112/1,236 | 48.28 | 89.97 |
| Same Z, broader | 24–39 | 211 | 1,173/1,236 | 60.63 | 94.90 |
| Cross-target Joint, main | 20–29 | 231 | 1,278/1,392 | 66.38 | 91.81 |
| Cross-target Joint, broader | 81–159 | 245 | 1,312/1,392 | 70.40 | 94.25 |

Broader target calibration recovered 34 taught trials at the cost of 14 more false accepts. Even this high enrollment burden did not resolve cross-signer rejection.

### Pair collisions and other errors

The fixed unordered list covers `let_me_see / see`, `best / better`, `I_love_you / oh_I_see`, `my / please`, `hello / will`, `dont_like / hot` and every pair in { `friday`, `soon_1`, `thank_you`, `light_2` }. These are sensor-confusable pairs selected from the project notes and historical errors. They are not verified linguistic synonyms.

Pair counts require that the accepted prediction is the listed partner. Other counts include every remaining false accept. The no-pair column is the subset with no listed partner available in the gallery, reported as accepted / total in that subset. Final columns split the descriptive FAR95 into additive percentage points. Counts use the applied cutoffs.

| Method | Rule | Regime | False accepts | Pair | Other | No pair available | Paired / other FAR95 points |
|---|---:|---:|---:|---:|---:|---:|---:|
| DiagBand | distance | pool | 272 | 95 | 177 | 160/217 | 27.26 / 45.88 |
| DiagBand | distance | own | 202 | 81 | 121 | 106/218 | 25.29 / 43.28 |
| DiagBand | distance | xsrc | 206 | 62 | 144 | 114/217 | 24.43 / 62.47 |
| DiagBand | distance | xtgt | 250 | 77 | 173 | 141/217 | 23.94 / 61.14 |
| DBA-Scale | distance | pool | 279 | 84 | 195 | 165/217 | 21.06 / 38.58 |
| DBA-Scale | joint | pool | 184 | 70 | 114 | 91/217 | 18.45 / 26.75 |
| DBA-Scale | distance | own | 133 | 39 | 94 | 70/218 | 18.39 / 35.83 |
| DBA-Scale | joint | own | 101 | 33 | 68 | 51/218 | 18.62 / 26.74 |
| DBA-Scale | distance | xsrc | 189 | 43 | 146 | 108/217 | 19.80 / 59.83 |
| DBA-Scale | joint | xsrc | 100 | 33 | 67 | 40/217 | 21.21 / 55.34 |
| DBA-Scale | distance | xtgt | 253 | 71 | 182 | 138/217 | 20.11 / 53.88 |
| DBA-Scale | joint | xtgt | 231 | 72 | 159 | 122/217 | 21.55 / 49.71 |

For pooled DBA-Scale Joint, 70/184 false accepts (38.0%) were listed collisions, including 10 `better → best`, 8 `let_me_see → see` and 6 `thank_you → soon_1`. Other errors included five each for `where → I_love_you` and `boy → think_ponder`. Even if every listed error disappeared with all other decisions unchanged, 114/348 (32.76%) would still be false accepts. These counts describe the observed errors. They do not establish an irreducible physical floor. The glove has no direct measurement of contact, finger spacing or position relative to the body. These observations cannot prove which errors are unavoidable. No false alarms per hour can be inferred from these takes.

## Inference cost

Times in ms are wall measurements on the Intel Core i5-12450H using Python 3.12.10 and GCC 16.2 C++17 at `-O3 -ffp-contract=off`. Nearest measures preprocessing from raw in-memory signals, matching and label choice over 348 zero-shot queries. The PC galleries have 152 or 196 takes, or 50 prototypes. Scores additionally computes all ten rejection scores together. Each rule can use that same pass, with a scalar cutoff comparison. Method order rotates by query. Support measures both alternative prototype policies together on all 628 one- and two-shot trials. Timing excludes file I/O, recording time, gallery setup, threshold calibration and offline DBA.

| Method | Path | PC median / P95 | Templates | Flash KiB | RAM KiB | S3 ms |
|---|---:|---:|---:|---:|---:|---:|
| DiagBand | nearest | 1.397 / 1.928 | 348 | 609.74 | 25.53 | 33.845–109.579 |
| DiagBand | scores | 1.424 / 1.865 | 348 | 610.36 | 25.53 | 33.866–109.683 |
| Yaw | nearest | 1.403 / 1.809 | 348 | 609.74 | 25.53 | 33.845–109.579 |
| Fingers | nearest | 1.620 / 2.266 | 348 | 609.74 | 25.53 | 34.262–112.079 |
| Both | nearest | 1.615 / 2.203 | 348 | 609.74 | 25.53 | 34.262–112.079 |
| Soft | nearest | 1.420 / 1.992 | 348 | 609.74 | 25.53 | 33.912–109.912 |
| Affine | nearest | 1.735 / 2.330 | 348 | 609.74 | 27.69 | 70.629–227.18 |
| SoftAffine | nearest | 1.754 / 2.300 | 348 | 609.74 | 27.69 | 70.696–227.513 |
| SoftAffine | scores | 1.790 / 2.457 | 348 | 610.36 | 27.69 | 70.716–227.617 |
| BothScale | nearest | 1.998 / 2.633 | 348 | 609.74 | 27.69 | 71.112–230.013 |
| Rot-med | nearest | 1.181 / 1.702 | 100 | 175.25 | 25.53 | 12.695–46.335 |
| Rot-DBA | nearest | 1.149 / 1.631 | 100 | 175.25 | 25.53 | 12.695–46.335 |
| Diag-med | nearest | 1.149 / 1.548 | 100 | 175.25 | 25.53 | 12.695–46.335 |
| DBA | nearest | 1.155 / 1.635 | 100 | 175.25 | 25.53 | 12.695–46.335 |
| DBA | scores | 1.171 / 1.554 | 100 | 175.88 | 25.53 | 12.716–46.439 |
| DBA-Scale | nearest | 1.282 / 1.730 | 100 | 175.25 | 27.69 | 23.332–80.462 |
| DBA-Scale | scores | 1.298 / 1.834 | 100 | 175.88 | 27.69 | 23.352–80.566 |
| DBA-All | nearest | 1.529 / 2.159 | 100 | 175.25 | 27.69 | 23.748–82.962 |
| Rot-DBA | support | 1.303 / 1.860 | 100 | 175.25 | 25.73 | 12.695–46.335 |
| DBA | support | 1.294 / 1.968 | 100 | 175.25 | 25.73 | 12.695–46.335 |
| DBA-Scale | support | 1.502 / 2.428 | 100 | 175.25 | 27.88 | 23.332–80.462 |
| DBA-All | support | 1.753 / 2.479 | 100 | 175.25 | 27.88 | 23.748–82.962 |

**S3 estimates** assume a two-signer development gallery in memory-mapped Flash and processing on one 240 MHz core after capture. Flash covers N × (32 × 14 × 4 + 2) bytes for float32 templates and IDs, 56 bytes for weights and 4 bytes for one cutoff. All ten scores add 600 bytes for class statistics and 36 bytes for extra cutoffs. DBA-Scale with every score fits in 180,096 bytes (175.88 KiB) of model data. Keeping only the Joint score needs 50 spread values and one cutoff, or 179,660 bytes including templates and weights.

Working RAM includes 420 × 13 × 4 input bytes, one query sequence, two 33-float DTW rows, 2 KiB scratch and 50 class minima. Affine adds 288 path bytes, 1,792 bytes for one adjusted template and 128 bytes for sums. Support adds 200 bytes. A firmware implementation must stream minima, keep the gallery in Flash and build prototypes off device. These figures exclude program code, firmware, task stacks, BLE buffers and heap overhead.

Cycle scenarios use 1–5 million preprocessing cycles plus 100 per template and 268 DTW cells at 76–228 cycles each. Affine adds another pass and 5,000–20,000 cycles per template. Finger trimming adds 100,000–600,000 cycles per query, soft clipping 16,000–80,000 and all scores 5,000–25,000. Divide by 240,000 for ms. Actual Flash stalls, task contention and device latency remain unmeasured. No glove or ESP32 test was performed.

## Reproduction and supporting files

Python standard library and a C++17 compiler are sufficient. The scripts use `g++` by default or the compiler specified in `CXX`. From the repository root the verification and study commands are

```powershell
python -m unittest discover -s tools/phase1 -v
python tools/phase1/benchmark.py
python tools/phase1/study.py
python tools/phase1/study_check.py
python tools/phase1/study_calibration.py
python tools/phase1/study_costs.py
```

The historical and new outputs use separate paths. The Phase 1B files under `build/phase1/1b/` include fold assignments, per-take windows, trial scores, acceptance decisions, calibration cutoffs, paired changes, directed collisions and timing. Integer take indices follow the original manifest order after filtering to development. Score and acceptance vectors follow the order distance, spread, Z, T, S, ratio, margin, gap, joint, Sgap. Only the four score-study configurations compute the full vector.

Saved tables include [closed-set counts](phase1b_closed.csv), [open-set counts and matched-retention comparisons by target](phase1b_open.csv), [broader calibration](phase1b_broader.csv) and [timing and model sizes](phase1b_costs.csv).
