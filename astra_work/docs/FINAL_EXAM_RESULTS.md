# Phase 3 — one-time final examination

P1 is **DBA-Scale + Joint**. P2 is **Fuse-R int16 + Relative16**. Both models and all decision policies were frozen before opening either benchmark. The [audit](final_exam_audit.csv) records verification, enrollment and scoring in that order. No test take entered any fit, support set, calibration or threshold. Recorder enrollment is separate.

## Findings

- With pooled references, P2 improved from P1's 77 to **79 correct out of 80** on A and from 78 to **83 out of 86** on B. Its only pooled error on A was point_index → deaf_1. On B, always → one, tomorrow → water and wrong_1 → light_2 accounted for one error each. A covers 49 labels and B covers 30.

- On the same 76 prospective queries eligible for two shots, P2 got **62, 74 and 75** correct at zero, one and two shots. The full two-shot result drops to 76/86 because always and something have only one Fuat development wearing each. The frozen quota rule removes their support entirely at two shots. Only one of those ten queries was correct. On A the paired counts were 66, 75 and 77 of 79. One you query lacked two-shot support.

- P2 retained 97.81% and 95.64% of pooled taught trials. It accepted 45.00% and 47.67% of unknown words. **Neither benchmark met the applied target of less than 30% FAR at ≥95% retention.** The 19.38% matched FAR95 on A is retrospective. The pooled decision used the original cutoff. No background motions were tested.

- In B, P2 confused best with better on three of four zero-shot examples and one of four one-shot examples. It recognized all four we takes in each closed protocol. There were no prospective examples of oh_I_see, thank_you or light_2. Those directions remain untested.

## Protocols

The 348 development takes supplied all references. Same uses 196 Fuat or 152 Furkan takes. Pooled uses all 348. Cross 0 uses the opposite signer. Cross 1 and 2 add the earliest development take per word in each of the first one or two distinct target wearings. Words below quota stay source-only. Closed columns show full-set correct / total (percent). Exact 2 restricts Cross 2 to full support, as in development. All words qualify for Cross 1.

Open tests exclude every fifth sorted label in five blocks of ten. Each take is untaught once and taught four times. Pool reserves the two primary development calibration wearings. Same uses the target signer, Cross-source uses the other signer, and Cross-target uses the other signer with target calibration. These use the frozen signer-specific reservations. P1 uses nearest-rank 95%. P2 uses Quarter, Mid, Floor99 and Pad0.25 respectively. See the [frozen recipes](PHASE2_CHAMPION.json).

FAR is accepted untaught / untaught. Kept and ID+Kept divide all accepted taught and correctly identified accepted taught by all taught trials respectively. Pair / other partitions false accepts using the 12 frozen unordered pairs. FAR95 interpolates retrospective ROC steps within target and block, weighted by unknown count. It does not set the applied threshold. Repeated trials and shared wearings limit independence.

## A — 80 locked takes · 31 Fuat and 49 Furkan · two wearings

### Closed-set top-1

| Target | Model | Same | Pooled | Cross 0 | Cross 1 | Cross 2 | Exact 2 |
|---|---|---:|---:|---:|---:|---:|---:|
| all | P1 | 77/80 (96.25) | 77/80 (96.25) | 64/80 (80.00) | 71/80 (88.75) | 75/80 (93.75) | 74/79 (93.67) |
| all | P2 | 79/80 (98.75) | 79/80 (98.75) | 67/80 (83.75) | 76/80 (95.00) | 78/80 (97.50) | 77/79 (97.47) |
| fuat | P1 | 31/31 (100.00) | 31/31 (100.00) | 26/31 (83.87) | 29/31 (93.55) | 31/31 (100.00) | 31/31 (100.00) |
| fuat | P2 | 31/31 (100.00) | 31/31 (100.00) | 29/31 (93.55) | 31/31 (100.00) | 31/31 (100.00) | 31/31 (100.00) |
| furkan | P1 | 46/49 (93.88) | 46/49 (93.88) | 38/49 (77.55) | 42/49 (85.71) | 44/49 (89.80) | 43/48 (89.58) |
| furkan | P2 | 48/49 (97.96) | 48/49 (97.96) | 38/49 (77.55) | 45/49 (91.84) | 47/49 (95.92) | 46/48 (95.83) |

### Open-set operating points

| Target | Model | Regime | FAR % | Kept % | ID+Kept % | FAR95 % | Pair / other FA |
|---|---|---|---:|---:|---:|---:|---:|
| all | P1 | Pool | 37/80 (46.25) | 312/320 (97.50) | 303/320 (94.69) | 20.25 | 13 / 24 |
| all | P2 | Pool | 36/80 (45.00) | 313/320 (97.81) | 310/320 (96.88) | 19.38 | 16 / 20 |
| all | P1 | Same | 29/80 (36.25) | 304/320 (95.00) | 294/320 (91.88) | 23.62 | 10 / 19 |
| all | P2 | Same | 45/80 (56.25) | 320/320 (100.00) | 312/320 (97.50) | 22.50 | 16 / 29 |
| all | P1 | Cross-source | 17/80 (21.25) | 146/320 (45.62) | 130/320 (40.62) | 56.19 | 4 / 13 |
| all | P2 | Cross-source | 53/80 (66.25) | 299/320 (93.44) | 265/320 (82.81) | 68.75 | 19 / 34 |
| all | P1 | Cross-target | 63/80 (78.75) | 312/320 (97.50) | 257/320 (80.31) | 57.62 | 15 / 48 |
| all | P2 | Cross-target | 68/80 (85.00) | 312/320 (97.50) | 273/320 (85.31) | 69.44 | 18 / 50 |
| fuat | P1 | Pool | 16/31 (51.61) | 124/124 (100.00) | 124/124 (100.00) | 6.45 | 7 / 9 |
| fuat | P2 | Pool | 13/31 (41.94) | 124/124 (100.00) | 124/124 (100.00) | 9.68 | 8 / 5 |
| fuat | P1 | Same | 3/31 (9.68) | 112/124 (90.32) | 112/124 (90.32) | 11.94 | 3 / 0 |
| fuat | P2 | Same | 12/31 (38.71) | 124/124 (100.00) | 124/124 (100.00) | 9.68 | 8 / 4 |
| fuat | P1 | Cross-source | 17/31 (54.84) | 111/124 (89.52) | 95/124 (76.61) | 66.29 | 4 / 13 |
| fuat | P2 | Cross-source | 19/31 (61.29) | 118/124 (95.16) | 110/124 (88.71) | 57.10 | 7 / 12 |
| fuat | P1 | Cross-target | 21/31 (67.74) | 116/124 (93.55) | 104/124 (83.87) | 64.03 | 5 / 16 |
| fuat | P2 | Cross-target | 26/31 (83.87) | 122/124 (98.39) | 117/124 (94.35) | 59.19 | 6 / 20 |
| furkan | P1 | Pool | 21/49 (42.86) | 188/196 (95.92) | 179/196 (91.33) | 28.98 | 6 / 15 |
| furkan | P2 | Pool | 23/49 (46.94) | 189/196 (96.43) | 186/196 (94.90) | 25.51 | 8 / 15 |
| furkan | P1 | Same | 26/49 (53.06) | 192/196 (97.96) | 182/196 (92.86) | 31.02 | 7 / 19 |
| furkan | P2 | Same | 33/49 (67.35) | 196/196 (100.00) | 188/196 (95.92) | 30.61 | 8 / 25 |
| furkan | P1 | Cross-source | 0/49 (0.00) | 35/196 (17.86) | 35/196 (17.86) | 49.80 | 0 / 0 |
| furkan | P2 | Cross-source | 34/49 (69.39) | 181/196 (92.35) | 155/196 (79.08) | 76.12 | 12 / 22 |
| furkan | P1 | Cross-target | 42/49 (85.71) | 196/196 (100.00) | 153/196 (78.06) | 53.57 | 10 / 32 |
| furkan | P2 | Cross-target | 42/49 (85.71) | 190/196 (96.94) | 156/196 (79.59) | 75.92 | 12 / 30 |

## B — 86 prospective Fuat takes · five additional wearings

### Closed-set top-1

| Target | Model | Same | Pooled | Cross 0 | Cross 1 | Cross 2 | Exact 2 |
|---|---|---:|---:|---:|---:|---:|---:|
| fuat | P1 | 78/86 (90.70) | 78/86 (90.70) | 57/86 (66.28) | 78/86 (90.70) | 75/86 (87.21) | 72/76 (94.74) |
| fuat | P2 | 81/86 (94.19) | 83/86 (96.51) | 64/86 (74.42) | 84/86 (97.67) | 76/86 (88.37) | 75/76 (98.68) |

### Open-set operating points

| Target | Model | Regime | FAR % | Kept % | ID+Kept % | FAR95 % | Pair / other FA |
|---|---|---|---:|---:|---:|---:|---:|
| fuat | P1 | Pool | 58/86 (67.44) | 328/344 (95.35) | 307/344 (89.24) | 51.05 | 13 / 45 |
| fuat | P2 | Pool | 41/86 (47.67) | 329/344 (95.64) | 322/344 (93.60) | 48.14 | 14 / 27 |
| fuat | P1 | Same | 6/86 (6.98) | 227/344 (65.99) | 227/344 (65.99) | 69.30 | 4 / 2 |
| fuat | P2 | Same | 49/86 (56.98) | 332/344 (96.51) | 328/344 (95.35) | 50.23 | 14 / 35 |
| fuat | P1 | Cross-source | 54/86 (62.79) | 286/344 (83.14) | 213/344 (61.92) | 84.88 | 13 / 41 |
| fuat | P2 | Cross-source | 62/86 (72.09) | 327/344 (95.06) | 273/344 (79.36) | 70.35 | 14 / 48 |
| fuat | P1 | Cross-target | 58/86 (67.44) | 299/344 (86.92) | 218/344 (63.37) | 85.58 | 12 / 46 |
| fuat | P2 | Cross-target | 58/86 (67.44) | 315/344 (91.57) | 256/344 (74.42) | 75.70 | 14 / 44 |

### Prospective pair errors

Each cell gives A → B / B → A counts on all prospective queries. Support gives A / B truth counts. Zero support means that direction was untested.

| A / B | Support | Model | Same | Pooled | Cross 0 | Cross 1 | Cross 2 |
|---|---:|---|---:|---:|---:|---:|---:|
| let_me_see / see | 1 / 1 | P1 | 1 / 0 | 1 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| let_me_see / see | 1 / 1 | P2 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| best / better | 4 / 1 | P1 | 0 / 0 | 0 / 0 | 3 / 0 | 2 / 0 | 0 / 0 |
| best / better | 4 / 1 | P2 | 0 / 0 | 0 / 0 | 3 / 0 | 1 / 0 | 0 / 0 |
| I_love_you / oh_I_see | 1 / 0 | P1 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| I_love_you / oh_I_see | 1 / 0 | P2 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| friday / soon_1 | 1 / 1 | P1 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| friday / soon_1 | 1 / 1 | P2 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| friday / thank_you | 1 / 0 | P1 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| friday / thank_you | 1 / 0 | P2 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| friday / light_2 | 1 / 0 | P1 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| friday / light_2 | 1 / 0 | P2 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| soon_1 / thank_you | 1 / 0 | P1 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| soon_1 / thank_you | 1 / 0 | P2 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| soon_1 / light_2 | 1 / 0 | P1 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| soon_1 / light_2 | 1 / 0 | P2 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| thank_you / light_2 | 0 / 0 | P1 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| thank_you / light_2 | 0 / 0 | P2 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

### Prospective we (4 takes)

| Model | Protocol | Correct | we predicted as | Other words predicted as we |
|---|---|---:|---|---|
| P1 | Same | 4/4 | — | — |
| P1 | Pooled | 4/4 | — | — |
| P1 | Cross 0 | 3/4 | eat_1 × 1 | — |
| P1 | Cross 1 | 4/4 | — | — |
| P1 | Cross 2 | 4/4 | — | — |
| P2 | Same | 4/4 | — | — |
| P2 | Pooled | 4/4 | — | — |
| P2 | Cross 0 | 4/4 | — | — |
| P2 | Cross 1 | 4/4 | — | — |
| P2 | Cross 2 | 4/4 | — | — |

[Inventory and file hashes](final_exam_inventory.csv) · [Enrollment and cutoffs](final_exam_enrollment.csv) · [All 8,300 decisions](final_exam_trials.csv) · [Closed](final_exam_closed.csv) · [Open](final_exam_open.csv) · [Pair counts](final_exam_pairs.csv) · [All substitutions](final_exam_confusions.csv)

Gallery and calibration IDs are zero-based indices into development rows in manifest order. The 19 prospective examples mentioned at freeze are included in the 86. The [exam](../tools/phase3/final_exam.py) refuses to overwrite the audit. The [report generator](../tools/phase3/report.py) uses logged predictions only.
