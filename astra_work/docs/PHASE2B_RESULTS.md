# Phase 2B — compact Fuse-R and open-set calibration

## Decision

**Freeze Fuse-R int16 + Relative16** for the next evaluation. The [champion manifest](PHASE2_CHAMPION.json) fixes the code, split, preprocessing, training recipe, one score function, enrollment-specific cutoff rules and development decision digest. [Champion inference](../tools/phase2b/champion.py) has no sealed-data reader. Neither the 80 locked takes nor the 19 post-freeze Fuat takes were opened. This is an algorithm freeze. Each authorized gallery still needs its own fit and calibration.

The packed model preserved every closed-set label. Estimated model storage fell from 991,304 bytes for Phase 2 Neighbor-J to **292,964 bytes (286.10 KiB)**, a 70.45% reduction. The working-buffer budget is **45,760 bytes (44.69 KiB)**. Estimated computation after capture is **30.962–108.449 ms**. No board measurement was made.

**Coverage improved at substantial cost in false accepts.** With the frozen rule, both signers exceeded 95% taught retention in Pool and Same. Source-only calibration reached 93.09% and 94.52% in the two transfer directions. Pool accepted 190/348 untaught gestures. The goal of <30% FAR at ≥95% retention remains unmet. At matched retention the original Neighbor-J separates taught from untaught words better than the champion. These results support an identification benchmark and do not establish reliable unknown-gesture rejection.

## Scope and scoring

All measurements came through the SHA-checked 348-take development allowlist (27 wearings, Fuat 196, Furkan 152). The [Phase 1 freeze](PHASE1_BASELINE.json), [Phase 1B](PHASE1B_RESULTS.md) and [Phase 2](PHASE2_RESULTS.md) remain unchanged. The same 647 outer folds gave 327 distinct gallery fits. Each (signer, cal_time) is confined to one role within a fold. All outer untaught words are absent from both gallery and calibration.

- **Same** identification holds out a complete wearing with same-signer references. Seven queries lack support. **Cross 0** uses only the other person. **Cross 1/2** add the earliest example from each of one/two different eligible target wearings per word. Score only queries with full support. Other words remain competitors.
- Open tests remove ten words per block, five blocks, 135 folds per regime. Each take is unknown once per regime. Taught trials repeat across blocks. **Pool** uses mixed references and calibration. **Same** uses only the target signer and excludes 44 unsupported taught queries. **Cross-source** uses only opposite-signer references and calibration. **Cross-target** uses opposite-signer references with separate taught target calibration. No query wearing participates in either role.
- Applied FAR = accepted untaught / all untaught. Kept = accepted taught / all taught, including wrong predictions. Identified counts accepted and correct taught trials. FAR95 is the [historical retrospective ROC](../tools/phase1/study_check.py) at 95% taught retention, interpolated within target signer and word block, weighted by unknown count. No ROC cutoff enters inference. Applied cutoffs use only enrollment information. Numbers are development estimates on real takes. Repeated trials, correlated wearings and only two signers preclude a coverage guarantee.

## Closed-set identification

All verifier ablations share the Fuse-R identity. The historical Fuse-R and new float32 labels matched on all 8,233 queries, including open trials. Float32 and int16 labels also matched throughout. There were no changed closed-set confusions.

| Protocol | Float32 correct | Int16 correct | Both top-1 % | Fuat target | Furkan target |
|---|---:|---:|---:|---:|---:|
| Same | 316/341 | 316/341 | 92.67 | 185/194 | 131/147 |
| Cross 0 | 293/348 | 293/348 | 84.20 | 170/196 | 123/152 |
| Cross 1 | 315/341 | 315/341 | 92.38 | 184/194 | 131/147 |
| Cross 2 | 276/287 | 276/287 | 96.17 | 160/165 | 116/122 |

## Frozen operating points

The decision criterion was unchanged identification, ≤300 KiB model storage, then low applied FAR subject to **each signer** keeping ≥95% in Pool and Same and each Cross-source direction keeping ≥90%. I used per-signer coverage to avoid hiding under-retention in the aggregate. Among tested in-budget configurations meeting those constraints, Relative16 gave the lowest applied FAR on Pool, Same and Cross-source. I retained this single verifier for Cross-target and required ≥95% for both directions there too. The calibration policy is selected once from the known enrollment regime. It never branches on signer name, a predicted word or a query outcome.

| Regime | Policy | FAR95 % | Applied FAR % | Kept % | Identified | Listed pair / other FA | Pair / other FAR points |
|---|---|---:|---:|---:|---:|---:|---:|
| Pool | Quarter | 44.44 | 190/348 (54.60) | 1343/1392 (96.48) | 1285 | 80 / 110 | 22.99 / 31.61 |
| Same | Mid | 51.65 | 196/348 (56.32) | 1288/1348 (95.55) | 1214 | 79 / 117 | 22.70 / 33.62 |
| Cross-source | Floor99 | 73.48 | 240/348 (68.97) | 1307/1392 (93.89) | 1135 | 70 / 170 | 20.11 / 48.85 |
| Cross-target | Pad0.25 | 72.77 | 286/348 (82.18) | 1346/1392 (96.70) | 1188 | 72 / 214 | 20.69 / 61.49 |

| Regime | Fuat target FAR / kept % | Furkan target FAR / kept % |
|---|---:|---:|
| Pool | 54.08 / 97.45 | 55.26 / 95.23 |
| Same | 49.49 / 95.62 | 65.13 / 95.45 |
| Cross-source | 69.90 / 94.52 | 67.76 / 93.09 |
| Cross-target | 78.06 / 97.19 | 87.50 / 96.05 |

**Why this costs so much FAR.** Compact16 with Shrink95 reached 48.85% pooled FAR at 95.55% kept overall but retained only 93.75% for Furkan. Relative16 with Shrink99 reached 58.33% Cross-source FAR at 90.37% kept, with Fuat → Furkan still at 87.66%. Relative16 with the rank alone kept only 55.43% in that direction. The source-only recovery relies heavily on the training anchor. A relative score alone did not eliminate the shift. Cross-target's high cutoff and weak ranking accepted 214 non-listed impostors. Target calibration did not improve rejection here.

**Error categories.** The [12 predefined unordered pairs](../tools/phase1/study_folds.py) are a sensor-confusion proxy. A false accept counts as a listed pair only when the true untaught word and predicted taught word form one of those pairs. Both contributions use all 348 unknown trials as denominator. Pooled examples include better → best (10), let_me_see → see (8), hello → will (8), oh_I_see → I_love_you (7) and hot → dont_like (7). Similar trajectories, unobserved body position, finger splay and contact can leave few distinguishing cues. Other errors included I_love_you → where (8), me → point_index (7), where → I_love_you (7) and boy → think_ponder (6). The count of listed collisions is descriptive. It does not identify an irreducible physical floor. Even removing those 80 pooled false accepts leaves 31.61 FAR points. The data contain no separate background-motion test.

## Architecture and ablations

[Training and inference](../tools/phase2b/engine.cpp) keep the frozen 32 × 14 DBA-Scale input and the 384-kernel Rocket ridge. The Interval branch, model selector and pairwise judge are absent. Four greedy balanced whole-wearing inner groups omit every fourth sorted local word, offset by group. All gallery takes serve as inner probes once. Fit scalers, prototypes, ridge and centroids from that inner training subset. Probes with support supply inverse temperatures. Unsupported probes supply pseudo-unknown examples for the balanced logistic verifier. Fit final representations on the full outer gallery. Fuse 55% calibrated negative log DBA distance with 45% calibrated ridge logits. The manifest records the exact coefficients and solver settings.

[Flash packing](../tools/phase2b/packing.hpp) uses a symmetric scale per prototype, ridge class row and centroid. Divide the absolute maximum by 32,767, round to nearest with half away from zero and saturate at ±32,767. The zero row uses scale 1. Inner training stays float. Outer calibration and evaluation use the same packed path. Decode one template at a time and multiply decoded ridge and centroid coefficients directly into float32 accumulators. Scale and bias remain float32. The host keeps both alternatives for comparisons.

- **Full** uses all 1,536 features for both ridge and unit centroids, plus the original Neighbor-J cues and Joint term. Direct int16 packing alone needs 396,800 bytes for the three large arrays. Full16 still totals 407.71 KiB.
- **Compact** pools each kernel's three positive fractions and peak by arithmetic mean before centroid standardization, giving 384 dimensions. Ridge keeps all 1,536 features. Full16 → Compact16 changes pooled FAR95 from 35.20% to 38.46%. This is the cost of pooling.
- **Size** adjusts Compact's per-class odds to 39 mean rivals, removes chance overlap 1/C, divides extreme cohort Z scores by k = √(log C / log 40) and multiplies standardized gaps by k. Entropy already used H/log C. These are heuristic class-count corrections. They barely affected performance.
- **Sim** adds two source-to-other-signer inner passes per mixed open gallery to Size verifier training. Each excludes one quarter of local labels from the source. Temperatures and calibration anchors use the original four partitions. There are 248 additional partitions in 124 mixed galleries. Cross-source never has a second training signer, so this variant is identical to Size there. Extra transfer examples worsened pooled FAR95.
- **Relative** uses 19 within-query cues in [scores.hpp](../tools/phase2b/scores.hpp). DBA nearest/rival and nearest/median ratios, cohort and robust standardized distances and gaps, unit-centroid chord ratios and standardized gaps, top agreements, normalized cross-ranks, Spearman correlation and standardized ridge gaps. It omits raw distances, class spread, raw logits, calibrated probabilities and the absolute Joint score. **FullRel** uses full centroids for these same cues. **Ratio** is the untrained product of nearest/rival ratios for DBA and centroid chord distance.
- The [complete grid](phase2b_open.csv) covers seven variants × two precisions × 18 cutoffs × four regimes × three target summaries, including identified, pair/other, ROC contributions and decision flips. Across the 16,424 calibration entries and 8,233 queries the largest absolute Relative score change was 0.02930. **No applied decision changed between precisions** across the grid. The maximum absolute FAR95 change across signer and regime summaries was 0.0329 percentage points. ROC ordering can change even when the applied cutoff decisions agree.

### Effect of dropping Interval and packing the tables

Applied FAR / kept (%) under the original Phase 2 cutoff. The first row uses the historical classifier selector. Full32 isolates replacing it with Fuse-R. Small changes outside Pool show why equal closed-set top-1 does not imply equal open scores.

| Method | Pool | Same | Cross-source | Cross-target |
|---|---:|---:|---:|---:|
| Phase 2 Neighbor-J | 29.60 / 92.10 | 23.85 / 82.20 | 15.23 / 44.32 | 52.59 / 89.22 |
| Full32 | 29.60 / 92.10 | 23.56 / 82.34 | 13.51 / 42.39 | 52.30 / 89.15 |
| Full16 | 29.60 / 92.10 | 23.56 / 82.34 | 13.51 / 42.39 | 52.30 / 89.15 |
| Compact32 | 30.17 / 92.24 | 23.85 / 82.57 | 14.37 / 42.60 | 52.87 / 88.07 |
| Compact16 | 30.17 / 92.24 | 23.85 / 82.57 | 14.37 / 42.60 | 52.87 / 88.07 |

In Pool the champion retained 61 more taught trials than the historical 1,282, including 50 more correct identifications, and admitted 87 additional unknowns. In Cross-source the historical Fuat → Furkan retention was 15.13% and Furkan → Fuat was 66.96%.

### Matched FAR95 (%)

| Method | Pool | Same | Cross-source | Cross-target |
|---|---:|---:|---:|---:|
| Full16 | 35.20 | 39.89 | 65.36 | 61.36 |
| Compact16 | 38.46 | 41.42 | 65.95 | 62.97 |
| Size16 | 38.76 | 41.36 | 66.22 | 63.18 |
| Relative16 | 44.44 | 51.65 | 73.48 | 72.77 |
| FullRel16 | 41.52 | 48.51 | 70.16 | 71.02 |
| Sim16 | 39.51 | 41.36 | 66.22 | 63.18 |
| Ratio16 | 59.94 | 58.13 | 80.29 | 83.97 |

### Applied FAR / kept (%) using Rank alone

| Method | Pool | Same | Cross-source | Cross-target |
|---|---:|---:|---:|---:|
| Full16 | 38.79 / 93.89 | 39.94 / 87.98 | 45.40 / 60.49 | 61.78 / 94.47 |
| Compact16 | 40.52 / 94.04 | 41.09 / 87.61 | 44.83 / 60.70 | 62.07 / 93.68 |
| Size16 | 41.09 / 94.04 | 40.80 / 87.69 | 45.11 / 60.63 | 62.07 / 93.75 |
| Relative16 | 42.53 / 92.60 | 47.41 / 91.69 | 32.76 / 68.61 | 71.26 / 93.32 |
| FullRel16 | 43.10 / 92.74 | 46.26 / 92.51 | 33.05 / 72.92 | 70.40 / 95.04 |
| Sim16 | 43.39 / 94.18 | 40.80 / 87.69 | 45.11 / 60.63 | 62.07 / 93.75 |
| Ratio16 | 54.60 / 92.96 | 45.69 / 89.39 | 34.20 / 60.85 | 80.75 / 92.46 |

## Threshold study

[Calibration](../tools/phase2b/calibrate.py) accepts scores ≤ the float32 cutoff. Let x be the ascending reserved taught scores and Qp their one-based nearest-rank quantile. Pool has n = 34–47, Same 20–29, Cross-source 24–29 and Cross-target 20–29. Legacy is Q95. Rank is R = x[min(n, ceil(0.95(n+1)))]. Half moves halfway to the next score if available. Pad adds the stated multiple of Q75 − Q25 to R. At n = 20–29, R is already the maximum, so Half cannot help.

A90, A95 and A99 are nearest-rank percentiles of the gallery's supported out-of-wearing training scores, using the fitted verifier. These probes helped fit the verifier, so the anchors lack independence. Blend uses equal weights for R and the indicated anchor. Shrink uses 25% R and 75% anchor. Floor takes the larger of R and the indicated anchor. Quarter and Mid use 25% R and 75% of a mixture of A95 and A99 with 25% and 50% weight on A99 respectively. The adjustments were explored on development. Group dependence, transfer shift and modifications to Rank invalidate any claim of exact split-conformal coverage.

### Compact16, applied FAR / kept (%)

| Policy | Pool | Same | Cross-source | Cross-target |
|---|---:|---:|---:|---:|
| Legacy | 30.17 / 92.24 | 23.85 / 82.57 | 14.37 / 42.60 | 52.87 / 88.07 |
| Rank | 40.52 / 94.04 | 41.09 / 87.61 | 44.83 / 60.70 | 62.07 / 93.68 |
| Half | 47.41 / 94.83 | 41.09 / 87.61 | 44.83 / 60.70 | 62.07 / 93.68 |
| Pad0.10 | 49.71 / 94.97 | 43.68 / 88.65 | 47.70 / 62.14 | 67.53 / 95.40 |
| Pad0.25 | 60.06 / 96.48 | 47.70 / 90.73 | 50.00 / 64.87 | 76.72 / 97.63 |
| Pad0.50 | 77.01 / 98.56 | 52.87 / 93.62 | 53.16 / 69.47 | 90.80 / 99.57 |
| Pad0.75 | 86.49 / 99.64 | 58.91 / 94.88 | 54.89 / 72.99 | 96.26 / 99.93 |
| Pad1.00 | 94.25 / 99.78 | 63.51 / 96.44 | 59.77 / 78.38 | 99.14 / 100.00 |
| Pad1.50 | 99.43 / 100.00 | 72.70 / 98.22 | 66.38 / 87.57 | 100.00 / 100.00 |
| Blend95 | 47.70 / 94.83 | 40.52 / 91.99 | 40.80 / 69.04 | 49.14 / 87.86 |
| Blend99 | 60.92 / 97.27 | 54.31 / 95.85 | 50.00 / 80.17 | 70.11 / 95.55 |
| Floor90 | 42.53 / 94.40 | 46.55 / 91.47 | 52.59 / 73.06 | 62.07 / 93.68 |
| Floor95 | 54.89 / 96.34 | 54.89 / 94.73 | 58.91 / 81.90 | 63.79 / 94.04 |
| Floor99 | 80.75 / 99.07 | 75.00 / 98.07 | 75.86 / 96.12 | 83.33 / 97.70 |
| Shrink95 | 48.85 / 95.55 | 41.09 / 93.55 | 36.21 / 72.84 | 43.68 / 83.55 |
| Shrink99 | 71.55 / 98.28 | 62.64 / 96.81 | 53.16 / 87.36 | 75.86 / 94.68 |
| Quarter | 53.74 / 96.41 | 47.13 / 94.36 | 42.53 / 76.94 | 50.57 / 87.00 |
| Mid | 58.91 / 96.98 | 52.30 / 95.33 | 45.69 / 81.39 | 59.48 / 89.80 |

### Relative16, applied FAR / kept (%)

| Policy | Pool | Same | Cross-source | Cross-target |
|---|---:|---:|---:|---:|
| Legacy | 36.21 / 90.30 | 29.60 / 82.49 | 20.69 / 52.44 | 47.13 / 85.06 |
| Rank | 42.53 / 92.60 | 47.41 / 91.69 | 32.76 / 68.61 | 71.26 / 93.32 |
| Half | 44.25 / 93.10 | 47.41 / 91.69 | 32.76 / 68.61 | 71.26 / 93.32 |
| Pad0.10 | 46.84 / 93.39 | 51.15 / 92.80 | 35.06 / 71.62 | 75.00 / 94.68 |
| Pad0.25 | 54.89 / 95.11 | 55.17 / 94.07 | 38.79 / 74.35 | 82.18 / 96.70 |
| Pad0.50 | 66.95 / 97.05 | 61.49 / 95.70 | 45.98 / 79.45 | 89.08 / 98.85 |
| Pad0.75 | 80.46 / 98.42 | 67.24 / 96.66 | 51.15 / 84.77 | 94.54 / 99.71 |
| Pad1.00 | 90.52 / 99.64 | 71.26 / 97.77 | 55.75 / 87.72 | 97.70 / 100.00 |
| Pad1.50 | 98.56 / 100.00 | 79.31 / 98.52 | 73.28 / 92.53 | 100.00 / 100.00 |
| Blend95 | 46.55 / 94.90 | 49.43 / 93.03 | 39.66 / 75.07 | 58.05 / 89.94 |
| Blend99 | 60.92 / 96.84 | 58.91 / 95.99 | 48.85 / 85.49 | 70.40 / 94.11 |
| Floor90 | 45.11 / 93.97 | 48.56 / 92.36 | 35.34 / 72.13 | 71.26 / 93.32 |
| Floor95 | 56.32 / 96.70 | 55.46 / 94.96 | 44.54 / 82.26 | 73.85 / 94.90 |
| Floor99 | 84.77 / 99.35 | 76.72 / 97.85 | 68.97 / 93.89 | 83.91 / 96.91 |
| Shrink95 | 49.71 / 95.69 | 49.71 / 93.18 | 42.53 / 78.66 | 52.30 / 87.57 |
| Shrink99 | 73.56 / 97.92 | 66.38 / 96.96 | 58.33 / 90.37 | 71.55 / 94.54 |
| Quarter | 54.60 / 96.48 | 52.01 / 94.29 | 45.11 / 82.97 | 55.46 / 89.51 |
| Mid | 59.48 / 97.20 | 56.32 / 95.55 | 48.28 / 86.28 | 59.48 / 91.24 |

## Device budget and PC timing

| Method | PC median / p95 ms | Flash bytes | RAM bytes | S3 estimated ms |
|---|---:|---:|---:|---:|
| Full32 | 1.38785 / 1.9118 | 813500 | 54232 | 30.405–106.242 |
| Compact32 | 1.34675 / 1.8672 | 573884 | 49624 | 29.414–103.279 |
| Size32 | 1.3152 / 1.9979 | 573884 | 49624 | 29.414–103.279 |
| Relative32 | 1.32815 / 1.9708 | 573764 | 45760 | 29.202–102.582 |
| FullRel32 | 1.3559 / 1.9772 | 813380 | 50368 | 30.193–105.545 |
| Sim32 | 1.34845 / 2.0109 | 573884 | 49624 | 29.414–103.279 |
| Ratio32 | 1.3249 / 2.0818 | 573684 | 45760 | 29.202–102.582 |
| Full16 | 1.3669 / 1.9722 | 417500 | 54232 | 32.89–114.528 |
| Compact16 | 1.33045 / 2.0665 | 293084 | 49624 | 31.18–109.165 |
| Size16 | 1.32785 / 2.0132 | 293084 | 49624 | 31.18–109.165 |
| Relative16 | 1.3218 / 1.9573 | 292964 | 45760 | 30.962–108.449 |
| FullRel16 | 1.3609 / 2.0214 | 417380 | 50368 | 32.673–113.812 |
| Sim16 | 1.3399 / 1.8757 | 293084 | 49624 | 31.18–109.165 |
| Ratio16 | 1.31455 / 1.8298 | 292884 | 45760 | 30.962–108.449 |

[PC timing](../tools/phase2b/cost_b.py) covers 348 cross0 queries per path, fresh preprocessing from decoded signals, standalone inference and return to Python. Timed outputs matched batch predictions. Excludes disk, fitting and capture. PC galleries use 50 prototypes. PC timings are run-specific.

S3 figures are exact counts for the stated array plan and cycle model, **not measured firmware usage**. For a 50-word, 100-prototype image, the champion includes 89,600 prototype bytes, 153,600 ridge bytes, 38,400 centroid bytes and 800 scale bytes. The remainder is 200 class-ID bytes, 56 channel weights in bytes, 1,000 bytes for class statistics and biases, 3,072 centroid scaler bytes, a 6,144-byte kernel allowance, 12 temperature/cutoff bytes and 80 verifier bytes. This retains some unused spread/cohort metadata for a common layout. Program code, label strings, packing headers and alignment are outside this array count.

The RAM plan uses 420 × 13 float-sized inputs, 448 query floats, 2 KiB preprocessing, 4 KiB score scratch, two 33-float DTW rows, 288 backpointers, adjusted and decoded 448-float templates, 128 scratch bytes and 50 distances. Add 1,536 Rocket floats, 28 × 32 channel samples, a 64-float projection and 384 centroid workspace floats. Full centroids use 1,536. Absolute-score rows add 3,864 bytes for residual replay. The PC trainer and multi-ablation harness allocate dynamically. A device port must place constant tables in Flash and bound buffers. Firmware, BLE, stacks and allocator overhead are separate.

The cycle model inherits [Phase 2](PHASE2_RESULTS.md) preprocessing, paired DTW, Rocket and projection assumptions. Add 3–10 cycles per decoded coefficient and 5–20 per compact kernel pool. Relative16 totals 7,430,992–26,027,696 cycles on one 240 MHz core. Flash cache stalls, BLE contention and real stack peaks remain unmeasured. No PSRAM is assumed.

## Reproduction and integrity

The [development study](../tools/phase2b/study_b.py) uses Python standard library and GCC C++17. The [audit](../tools/phase2b/report_b.py) reconciles gallery roles, supported counts, packed array sizes, trial coverage and calibration inputs. The frozen replay verifies 30 input/code/result hashes, the exact fold serialization and all 8,233 champion label/accept decisions. Intermediate logs under `build/phase2b/` include fold roles, 1,556 inner partitions, model metadata, scores and 136,080 cutoff records. [Closed-set results](phase2b_closed.csv), [all open results](phase2b_open.csv) and [timing and byte counts](phase2b_costs.csv) are saved separately.

```powershell
python tools/phase2b/study_b.py
python tools/phase2b/report_b.py
python tools/phase2b/cost_b.py
python tools/phase2b/champion.py
python -m unittest discover -s tools/phase1 -v
python -m unittest discover -s tools/phase2 -v
python -m unittest discover -s tools/phase2b -v
```

The [six new tests](../tools/phase2b/test_phase2b.py) and 21 historical tests passed offline. No physical glove, embedded build or sealed evaluation was used.
