# Team benchmark · 50 last takes

**Pooled Fuse-R scored 50/50 on the team split and 49/50 after removing each query’s wearing.** The one change was Furkan’s `hot` → `dont_like`. Each error moves overall accuracy by two percentage points.

Run `python tools/phase3/team_benchmark.py` from the repository root with Python 3.12 and a C++17 compiler. The [script](../tools/phase3/team_benchmark.py) verifies the frozen [P1 DBA-Scale + Joint](PHASE1_BASELINE.json) and [P2 Fuse-R int16 + Relative16](PHASE2_CHAMPION.json) files and refits the unchanged recipes. No tuning or historical exam replay.

## Identification

The [split](team_benchmark_split.csv) takes the latest filename timestamp strictly before `20261231_000000` per word across signers. Training has 463 takes (283 Fuat, 180 Furkan). The literal split shares a wearing with training for 44/50 queries (24 Fuat, 20 Furkan), including same-word examples for `always` and `something`. The control removes that query’s entire (signer, calibration time) group before fitting and calibration. Neither split trains on any of the 50 test files. **19 queries previously appeared in development**, so this comparison cannot replace the one-time [final exam](FINAL_EXAM_RESULTS.md).

Top-1 before rejection. Each model column gives total correct (%) and each signer column gives correct counts on the same queries. [Full metrics](team_benchmark_closed.csv)

| Split | References | P1 /50 | Fuat /30 | Furkan /20 | P2 /50 | Fuat /30 | Furkan /20 |
|---|---|---:|---:|---:|---:|---:|---:|
| Literal | Pooled | 49 (98%) | 29 | 20 | 50 (100%) | 30 | 20 |
| Literal | Same signer | 48 (96%) | 29 | 19 | 48 (96%) | 30 | 18 |
| Disjoint | Pooled | 48 (96%) | 29 | 19 | 49 (98%) | 30 | 19 |
| Disjoint | Same signer | 47 (94%) | 29 | 18 | 48 (96%) | 30 | 18 |
| Disjoint | Cross 0 | 42 (84%) | 24 | 18 | 43 (86%) | 25 | 18 |
| Disjoint | Cross 1 | 45 (90%) | 29 | 16 | 46 (92%) | 30 | 16 |
| Disjoint | Cross 2 | 47 (94%) | 29 | 18 | 50 (100%) | 30 | 20 |

Cross 0 uses only the other signer. Cross 1/2 add the earliest take per word from each of the first one/two eligible target wearings. Furkan’s `yes` and `you` remain source-only in Cross 2 because they lack two training wearings. On the 48 exact-quota queries, P1 scored 45/48 and P2 scored 48/48.

### Every literal error

The first candidate is the prediction. Shared counts training takes from the query wearing. P2 uses fused softmax probabilities. P1 has no native probabilities. Its display percentages use the frozen P2 DBA branch’s gallery-only temperature applied to P1 distances, softmax(−β ln d). This conversion does not affect matching or rejection. The [error CSV](team_benchmark_errors.csv) includes every closed-set error across both splits, full probabilities and P1 distances.

| Model / gallery | Filename | Truth | Top three (%) | Shared |
|---|---|---|---|---:|
| P1 pooled | `let_me_see_fuat_20261230_211509.csv` | let_me_see | see 51.38, let_me_see 48.57, light_2 0.02 | 0 |
| P1 same | `let_me_see_fuat_20261230_211509.csv` | let_me_see | see 52.84, let_me_see 47.03, light_2 0.06 | 0 |
| P1 same | `yes_furkan_20261229_204217.csv` | yes | where 46.17, should 20.93, yes 11.36 | 48 |
| P2 same | `yes_furkan_20261229_204217.csv` | yes | where 50.92, should 10.62, oh_I_see 7.17 | 48 |
| P2 same | `hot_furkan_20261229_222733.csv` | hot | dont_like 60.22, hot 37.74, three 0.23 | 29 |

## Wearing-disjoint rejection

Five blocks each withhold ten words (every fifth sorted label) from both fitting and calibration. The frozen Pool and Same reservations supply taught cutoffs. Each query is untaught once and otherwise taught where supported. Same excludes four unsupported taught trials for `yes` because its only eligible Furkan reference is in calibration.

| Model | Regime | False accepts (FAR) | Taught kept | Correct and kept | Matched FAR95 | Pair / other FA |
|---|---|---:|---:|---:|---:|---:|
| P1 | Pool | 22/50 (44%) | 194/200 (97%) | 191/200 | 15.8% | 9 / 13 |
| P2 | Pool | 25/50 (50%) | 198/200 (99%) | 195/200 | 14.3% | 9 / 16 |
| P1 | Same | 6/50 (12%) | 170/196 (86.73%) | 170/196 | 19.7% | 3 / 3 |
| P2 | Same | 27/50 (54%) | 196/196 (100%) | 193/196 | 14.8% | 10 / 17 |

Kept includes wrong accepted labels. Pair counts use the 12 predefined confusable pairs. FAR95 interpolates retrospective scores at 95% taught retention within signer and block. It is sensitive to small samples and supplies no operating threshold. At the frozen cutoffs, neither model achieved <30% FAR with ≥95% kept.

[Open metrics by signer](team_benchmark_open.csv) · [All decisions](team_benchmark_trials.csv) · [Gallery and calibration IDs, scores and thresholds](team_benchmark_folds.csv). IDs refer to the cleaned split CSV.
