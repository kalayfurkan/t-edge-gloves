# Sign-glove word classifier: report

## Result in short

- On 68 recordings from three glove sessions that were set aside before I looked at any signal, the model named the right word in **65 (95.6 %)**. With only 68 recordings the true rate is somewhere between about 88 % and 98.5 % (95 % interval). Guessing would give 2 %.
- **Person 1: 31 of 31. Person 2: 34 of 37 (91.9 %).**
- All three mistakes are person 2 signing a word that the model had only ever seen from person 1 (6 of 9 right in that situation). When person 2 had contributed even one earlier recording of the word, it was 28 of 28.
- **14 of the 50 words were never tested**, because they have a single recording. The model can output them, but nothing is known about how well.

## What the data looks like

Found on the development recordings only (see "How it was tested").

| Finding | Consequence |
|---|---|
| About one flex sample in five is pulled down by 5 to 60 mV for a single sample, on all fingers at once, in every recording. The spikes only go down. | A running upper quantile (75 %, 9 samples) removes them. Raw noise is not used as a feature. |
| The flat-hand voltage differs a lot between sessions (thumb 1.33 to 1.60 V). | Each recording is measured against its own still start: fractional voltage drop from the flat hand. A battery sag cancels out exactly in this ratio. |
| Heading is arbitrary. | The orientation is turned so that the fingers point "forward" at the start. Tilt (the direction of "up" seen from the hand) needs no such fix. |
| The still start lasts 0 to 0.7 s; the movement 0.9 to 2.5 s. | The movement is found from rotation and acceleration, then cut into 8 equal time slices, so speed matters less. |
| Almost every word was recorded once per calibration session. | Leaving out a whole session is a natural test. |
| 2 of 183 development recordings start while the hand is already moving. | The method assumes a still, flat start. These two were still classified correctly, but it is a risk. |
| In about half of the recordings the motion sensor reports itself as not fully calibrated. | Not handled. I did not study its effect. |

## How it was tested

**Test set, fixed first, from `metadata.csv` only.** Three whole sessions were set aside: person 1's `cal_11` (31 recordings, 24 December) and person 2's `cal_20` + `cal_21` (37 recordings, 28 December). That is 68 recordings, 36 words. The other 183 recordings are the development set.

- Whole sessions were held out so that every test recording comes from a glove session the model has never seen.
- For person 1, 20 test words were seen in training only on another day, 11 also on the same evening.
- For person 2, training holds only their 26 December session: one recording each for 27 words, none for 9 words.
- Session id and person were used to make the split and to break down the results. They are never model inputs. The model sees the sensor columns of the file and nothing else.

**All choices were made on the development set**, by leaving out one session at a time. Leaving out person 1's sessions gives "known person, new session" (140 scored recordings). Leaving out person 2's development recordings gives "person never seen" (27 recordings).

**The recipe was then frozen** (`out/PLAN_BEFORE_TEST.md`, including which breakdowns and comparisons would be reported) and the test set was run once. Nothing was changed afterwards.

Labels shuffled at random give 1 to 2 % in the same procedure, so the pipeline has no leak.

## What I tried (development set)

Accuracy as "person 1, new session / person 2, never seen". One recording of person 2 is worth 3.7 points, so small differences in the second number mean nothing.

| Features (model: LDA unless noted) | Result |
|---|---|
| Final hand pose only (finger bend + tilt at the end) | 85 % / 52 % |
| Finger bend over time only | 66 % / 48 % |
| Tilt over time only | 81 % / 41 % |
| Finger bend + tilt over time | 94 % / 63 % |
| + heading-aligned direction of the hand | 97 % / 74 % |
| **+ movement statistics (amount of rotation, acceleration, finger travel, repeats) = chosen, 133 numbers** | **100 % / 89 %** |
| Everything I computed (250 numbers) | 98 % / 89 % |

| Model on the chosen features | Result |
|---|---|
| **LDA with automatic shrinkage (chosen)** | **100 % / 89 %** |
| Extra trees | 99 to 100 % / 85 to 89 % |
| Average of LDA and extra trees | 100 % / 89 % |
| Linear SVM | 100 % / 85 % |
| Logistic regression, nearest neighbour, RBF SVM | 99 to 100 % / 81 % |
| Random forest | 96 % / 78 % |
| Nearest neighbour with dynamic time warping on the raw curves | 94 % / 63 % |

Things that made no difference or made it worse:
- Scaling the finger signal with the open-hand-to-fist range from `calibrations.csv`: 99 % / 85 %, no gain. It is not used, so prediction needs only the recording file.
- Expressing the flex signal as voltage drop, fractional drop or log resistance; using 4, 8 or 12 time slices: no consistent difference.
- Adding rotation-rate curves, the end pose, the duration or more summary statistics to the chosen set: no gain. Acceleration curves helped less than the movement statistics did.
- Not tried: neural networks (no deep-learning library here, and 183 recordings is very little for one).

**Choice.** LDA on the 133 features. It was at least as good as everything else on both measures, and it is the simplest of the candidates that tied. It suits this data: it estimates one shared spread for all words, which works even with one or two examples of a word.

## Test results

Model trained on the 183 development recordings (`model_tested.joblib`).

| Group | Right | Accuracy | 95 % interval |
|---|---|---|---|
| All test recordings | 65 / 68 | 95.6 % | 87.8 to 98.5 % |
| Person 1 | 31 / 31 | 100 % | 89 to 100 % |
| – word seen in training only on another day | 20 / 20 | | |
| – word also recorded the same evening | 11 / 11 | | |
| Person 2 | 34 / 37 | 91.9 % | 79 to 97 % |
| – word seen once from person 2 (two days earlier) | 28 / 28 | | |
| – word seen only from person 1 | 6 / 9 | 67 % | 35 to 88 % |
| Right word among the top three guesses | 68 / 68 | | |
| Person transfer: trained on person 1 only, tested on person 2 | 31 / 37 | 83.8 % | 69 to 92 % |
| Not chosen: extra trees | 63 / 68 | 92.6 % | |
| Not chosen: average of LDA and extra trees | 65 / 68 | 95.6 % | |

**Per word** (full table: `out/test_per_word.csv`). Each word has one to three test recordings, so these are single observations, not rates.

- Right for both people (29 words): I_love_you, better, deaf_1, dog, drink, everyday, friday, hello, hold, hot, let_me_see, light_2, like, me, milk, must, my, oh_I_see, see, soon_1, thank_you, this_it, tomorrow, water, where, who. Also will, woman_2, yes, although person 2 had no training recording of them.
- Right for person 1, wrong for person 2: **why** (called hello), **you** (called tell).
- Tested for person 2 only: bed, boy, one, please right; **think_ponder** wrong (called boy).
- Not tested (14): always, best, dont_like, eat_1, money_2, point_index, should, something, tell, three, toothbrush-ca, understand, we, wrong_1.

**Which words get mixed up**

| Where | Signed → predicted |
|---|---|
| Test (person 2, word never seen from them) | think_ponder → boy, why → hello, you → tell |
| Test, model trained on person 1 only | the same three, plus hold → something, must → point_index, tomorrow → deaf_1 |
| Development, person 2 never seen | better → best, must → point_index, tomorrow → better |

Several of these wrong answers land on a single-recording word (tell, something, point_index, best). In the main test the correct word was always among the top three guesses.

## Words with few recordings

**14 words with one recording** (all by person 1 on 28 December). A recording cannot be both learned from and tested on, so I kept them in training. Otherwise the model could never say them.
- No accuracy can be stated for them, for either person. Person 2 never signed them.
- They do affect the other words: 1 of 68 test recordings was wrongly given a single-recording word.
- A rough indication only: in the final model, *always* and *something* lie close together, and *eat_1* lies close to *see*, about as close as repeats of one word scatter around their own centre (`out/nearest_words_final_model.csv`). These are the likeliest to be confused. *dont_like* and *toothbrush-ca* lie far from everything.

**5 words with three recordings** (bed, boy, one, please, think_ponder). They were trained on two recordings and tested on one, by person 2 only. Four of five were right. boy, one, please and think_ponder were never tested for person 1.

## Weak points

1. **Small test.** 68 recordings; the interval is 88 to 98.5 %. The two "100 %" lines rest on 31 and 28 recordings.
2. **New people.** A word never seen from a person is right about two times in three to five times in six (6/9 and 31/37). One example from that person fixed it here, but that is one person, one glove, two days apart.
3. **No "don't know".** Every input gets one of the 50 words. The model's own confidence is useless: it reported 99 to 100 % on all three mistakes. `predict.py` therefore prints a ranking, not a probability.
4. **Depends on the recording protocol.** Flat, still start; stop at the end of the sign. Simulated on development data: cutting off the last 15 % of a recording cost about 3 points. A middle-finger contact fault, a turned heading, lower battery voltage, and a longer or shorter still start cost 0 to 1 point. These are simulations, not real faults.
5. **What the glove cannot see.** One hand, no hand position, no finger spread. Signs that differ only in those cannot be told apart by any model on this data.
6. **Narrow data.** Two people, one glove, seven days. Person 1's recordings of a word mostly come from one or two evenings.
7. **The delivered model is not the tested one.** `model.joblib` uses the same recipe but is trained on all 251 recordings, because every recording counts at this size. The figures above belong to `model_tested.joblib`.

## Files

| File | Purpose |
|---|---|
| `predict.py` | `python predict.py recording.csv` prints the word. `--top 3` adds the next guesses. `--model model_tested.joblib` uses the tested model. |
| `model.joblib` | Delivered model, trained on all recordings. |
| `model_tested.joblib` | The model the test figures were measured on. |
| `common.py` | Reading, cleaning, features, the frozen recipe. |
| `01_make_split.py` | Fixes the test sessions. |
| `02_dev_experiments.py`, `02b_robustness.py` | Comparisons and fault simulations, development set only. |
| `03_final_test.py` | The test. |
| `04_train_final.py` | Trains the delivered model. |
| `run_all.sh` | `sh run_all.sh /path/to/send_to_Fable` repeats everything (about 20 minutes). Without a path, the scripts expect `send_to_Fable` next to `work`. |
| `out/` | Split, all result tables, test predictions, the plan written before the test. |

Needs Python with numpy, pandas, scikit-learn and joblib (`requirements.txt`). The original files were not changed.
