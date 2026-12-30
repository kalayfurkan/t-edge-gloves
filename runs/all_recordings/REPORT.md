# Word classifier for the sign glove, trained on all recordings: report

30 December 2026. The classifier takes one recording of the glove and names one of 50 words. The data are 514 recordings by two people, person 1 (Fuat, 313)
and person 2 (Furkan, 201), made from 22 to 30 December 2026. This is the second training. The first one, by Fable with 251 recordings, is described in
[fable/REPORT.md](../../fable/REPORT.md); this report can be read without it.

- **Recording:** one signed word in one file. It starts with the palm flat and still on the table and stops at the end of the sign.
- **Session:** all recordings made with one calibration of the glove. There are 34.
- **Training recordings (464):** the tested model learned from them, and every choice was made on them.
- **Test recordings (50):** one per word, kept apart until the end.

## Result in short

Test recordings named right:

| The model learned from | All 50 | Person 1 (30) | Person 2 (20) |
|---|---|---|---|
| **All 464 training recordings: main result** | **48 (96 %)** | **29** | **19** |
| *Strict:* without the recordings of the test recording's own session | 48 (96 %) | 29 | 19 |
| *New day:* without all recordings made on the test recording's day | 47 (94 %) | 28 | 19 |
| *Other person only:* without all recordings of the person who signed it | 43 (86 %) | 24 | 19 |
| *Fable's first model:* 251 recordings up to 28 December | 44 (88 %) | 25 | 19 |

- With only 50 recordings, the true rate behind the main result lies between about 87 % and 99 % (95 % interval after Wilson). Guessing would give 2 %.
- **Both mistakes are faulty recordings**, not mix-ups of similar signs: one is saved as *tomorrow* but has the hand shape of *water*, the other (*yes*) has no start.
  They still count as mistakes.
- A larger check on the 464 training recordings, each named by a model that had not learned its session: 97.6 % right.
- The recipe is Fable's, unchanged. Of 258 alternatives none was clearly better.
- The delivered model learned all 514 recordings. **It has not been tried with the glove yet**, only with recorded signals played through the page.

## What the data looks like

Measured on the training recordings.

| Finding | Consequence |
|---|---|
| In every recording some of the flex samples (typically a quarter) lie 5 mV or more below the signal around them, mostly by 8 to 26 mV. Almost none lie above it. | A running upper quantile (75 %, 9 samples) removes these downward spikes. |
| The flat-hand voltage differs a lot between sessions (thumb 1.17 to 1.60 V). | Each recording is measured against its own still start. |
| The still start lasts 0 to 1.2 s (median 0.3 s), the movement 0.8 to 3.0 s (median 1.6 s). | The beginning of the movement is found from rotation and acceleration. The movement is cut into 8 equal time slices, so speed matters less. |
| 3 of the 464 start while the hand is already moving. None starts more than 15° from flat. | The method assumes a flat, still start. These three were still named right. |
| A third start with the motion sensor reporting that it is not fully calibrated. | No measurable effect: with their session left out, 150 of these 155 are named right, and 303 of the other 309. |
| Almost every word was recorded once per session. | Leaving out a whole session is a natural test. |

## The recipe

1. **Cleaning.** The spikes are removed. Finger bend is the voltage drop from the flat hand as a fraction of the flat-hand voltage. The orientation is turned
   so that the fingers point forward at the start, because the compass direction is different in every recording.
2. **133 numbers per recording.** For each of the 8 time slices: 5 finger bends, the tilt of the hand (3), and the directions of the fingers and of the back of the
   hand compared with the start (4). Plus 37 movement statistics: strength of rotation and acceleration, how far each finger travels, and how often
   rotation and fingers change direction in the second half.
3. **Model: linear discriminant analysis (LDA).** It estimates the average of the 133 numbers for every word and one spread shared by all words, and names the
   word whose average is nearest, measured in this spread. As there are few recordings per word, the spread is averaged with a simple one in which all numbers
   vary equally and independently of each other; the weight is calculated from the data (automatic shrinkage).

Person, date and session are never given to the model.

## How it was tested

**Test recordings, fixed first, from `metadata.csv` alone** (word, person, time, session): for every word the last recording made before midnight at the end of
30 December 2026, whoever signed it. No signal had been looked at. The recordings were taken over at 21:34 that evening.

**All choices were made on the training recordings.** They are left out in groups and named by a model that did not learn them:
- *known person, new session:* one session at a time is left out; the model learns from all others, of both people;
- *known person, new day:* the same with whole days (a day starts at 06:00, because some sessions run past midnight);
- *person never seen:* the model learns from the other person's recordings only.

**Rule for changing the recipe, written down before the comparisons.** An alternative must name at least as many recordings right for "known person, new session",
and over this and "person never seen" together it must be better by more than luck: exact sign test, p below 0.05 divided by the number of
alternatives. The sign test takes the recordings on which the two differ and gives the probability of such a split if both were equally good.

**Then the plan was written** ([PLAN_BEFORE_TEST.md](work/out/PLAN_BEFORE_TEST.md)) and the test was opened once. Nothing was changed afterwards.
Git holds split, rule, plan and test in this order.

- When the words of the recordings are exchanged at random, the same procedure names only 1 to 3 % right. So the procedure gives the model no information about
  the recordings that are left out.
- 44 of the 50 test recordings share their session with training recordings of other words, and for 40 the same person signed the same word on the same day in a
  training recording. The rows *strict* and *new day* show how little this helped.
- Fable's first model learned none of the test recordings (checked by time stamp). Its answers to recordings of 28 and 29 December had been on screen before this
  run; the 20 test recordings of person 2 may have been among them. Nothing was chosen from that.

## What was tried

All 464 training recordings, both people together. One recording is worth 0.2 points.

| Features (model: LDA; in brackets: how many numbers) | Known person, new session | Person never seen |
|---|---|---|
| Hand pose at the end only: finger bend and tilt (8) | 71.6 % | 45.3 % |
| Finger bend over time only (40) | 60.6 % | 34.3 % |
| Tilt over time only (24) | 67.0 % | 31.9 % |
| Finger bend + tilt over time (64) | 88.6 % | 70.7 % |
| + direction of the hand (96) | 93.8 % | 74.4 % |
| **+ movement statistics = the recipe (133)** | **97.6 %** | **81.7 %** |
| Everything computed (250) | 97.4 % | 81.0 % |

| Model on the recipe's 133 numbers | Known person, new session | Person never seen |
|---|---|---|
| **LDA with automatic shrinkage = the recipe** | **97.6 %** | **81.7 %** |
| Average of LDA and extra trees | 97.6 % | 81.7 % |
| Logistic regression | 97.2 to 97.4 % | 80.8 to 82.1 % |
| Linear SVM | 97.0 % | 78.0 % |
| RBF SVM | 97.0 % | 74.4 % |
| Extra trees | 96.8 to 97.4 % | 76.9 to 78.7 % |
| Nearest neighbour | 95.5 % | 70.3 % |
| Random forest | 94.6 % | 63.8 % |
| Nearest neighbour with dynamic time warping on the raw curves | 91.2 % | 70.7 % |

- No clear difference: finger bend as voltage drop, fractional drop or log resistance; 4, 8 or 12 time slices; adding the end pose, the duration, rotation curves or
  more summary statistics.
- Worse: finger bend scaled with the open-hand-to-fist range of the calibration (95.5 % / 79.5 %).
- Not tried: neural networks.

**Choice.** The recipe stays. The best alternative (12 time slices) names 838 right over both measures, the recipe 832 of 928. Luck alone gives such a difference often
(p = 0.12; needed: below 0.0002).

## Results

**Test** (table at the top). Right word among the first three guesses: 49 of 50. 95 % intervals of the main result: person 1 83 to 99 %, person 2 76 to 99 %. The two
people have different test words, so they cannot be compared with each other. Models that were not chosen: extra trees 48, average of LDA and extra trees 48.

**Training recordings, left out and named:**

| | Both (464) | Person 1 (283) | Person 2 (181) |
|---|---|---|---|
| Known person, new session | 97.6 % | 98.9 % | 95.6 % |
| Known person, new day | 94.0 % | 94.7 % | 92.8 % |
| Person never seen | 81.7 % | 78.1 % | 87.3 % |

**The two mistakes in the test:**

| Recording | Named | What is wrong with it |
|---|---|---|
| `tomorrow_fuat_20261230_203138` | water | Very probably *water*, saved under the wrong word. The hand shape is that of *water*: thumb and little finger bent, index and middle finger straight. Measured in the model's spread it is 8.8 from the average of *water* and 23.0 from *tomorrow*; 99 % of all recordings are within 18.7 of their own word. It was made between *tomorrow* and *where*, and *water* is missing from that session. All five models of the first table name it *water*. |
| `yes_furkan_20261229_215629` | oh_I_see | The start is missing. At the first sample all five finger voltages are already at the level of the closed fist, and the hand is moving. Without the flat hand the finger bend cannot be measured. |

A search for these two kinds of fault in all 514 recordings found no others. The delivered model learned both as they are. For the other 512 this makes no difference:
with their session left out, 502 are named right with or without the two.

**What the new recordings brought.** Recordings that neither model had learned, named right:

| | Fable's first model | Now |
|---|---|---|
| 50 test recordings | 44 | 48 |
| 216 newer training recordings (now: with their session left out) | 163 (75 %) | 210 (97 %) |
| – the 14 words the first model had learned from one recording | 55 of 107 | 101 of 107 |
| – the other 36 words | 108 of 109 | 109 of 109 |

The gain is in the 14 words that had one recording. The 4 additional right answers in the test are too few to prove a difference (sign test p = 0.13); the 216 recordings
do (right only now 48, only before 1, p < 0.0001).

## Per word

**Test:** one recording per word; 48 words right, *tomorrow* and *yes* wrong for the reasons above.

**Training recordings** (7 to 12 per word), known person, new session. 40 words are always right: I_love_you, bed, boy, deaf_1, dog, dont_like, drink, everyday, friday, hello,
hot, light_2, like, me, milk, money_2, must, my, oh_I_see, one, please, see, should, something, soon_1, thank_you, think_ponder, this_it, three, toothbrush-ca,
understand, water, where, who, why, will, woman_2, wrong_1, yes, you. The other ten:

| Word | Person 1 | Person 2 | Named instead |
|---|---|---|---|
| best | 5 of 5 | 2 of 4 | better (twice) |
| always | 5 of 5 | 3 of 4 | something |
| better | 4 of 5 | 7 of 7 | best |
| eat_1 | 4 of 5 | 4 of 4 | three |
| hold | 6 of 6 | 3 of 4 | eat_1 |
| let_me_see | 7 of 7 | 3 of 4 | see |
| point_index | 5 of 5 | 2 of 3 | deaf_1 |
| tell | 4 of 5 | 3 of 3 | you |
| tomorrow | 6 of 6 | 3 of 4 | better |
| we | 5 of 5 | 3 of 4 | me |

**Person never seen:** the mistakes sit in certain words. Learned from person 2 only, 28 words of person 1 are always right and four never (*boy, eat_1, money_2, why*).
Learned from person 1 only, 35 words of person 2 are always right and one never (*always*).

All words: `work/out/per_word.csv`.

## Which words get mixed up

| Training recordings, left out and named | Signed → named |
|---|---|
| Known person, new session: 11 mistakes | best → better 2×; once each: better → best, always → something, eat_1 → three, hold → eat_1, let_me_see → see, point_index → deaf_1, tell → you, tomorrow → better, we → me |
| Known person, new day: 28 mistakes | better → best 5×, always → something 3×, best → better 3×, eat_1 → three 2×; 15 others once each |
| Person never seen: 85 mistakes | always → something 6×, why → thank_you 6×, friday → thank_you 5×, money_2 → three 5×, best → better 4×, boy → water 4×, oh_I_see → where 4×; all others 3× or less |

The pairs most often mixed up are **best / better** and **always / something**.

## Weak points

1. **Small test.** One recording per word. It says little about a single word and gives a wide interval overall.
2. **New people.** About one word in five is wrong for a person the model has never seen, and for some words every recording is.
3. **No "don't know".** Every input gets one of the 50 words, also a movement that is none of them. The model's own confidence does not help: in the test it was 98 to 100 % on
   right answers and 100 % on both wrong ones.
4. **It needs the whole sign with a flat, still start.** The *yes* recording shows what happens without the start. A calculation on the training recordings (not a real fault)
   shows the same for the end: with the last 15 % of each recording removed, "known person, new session" falls from 98.9 to 92.9 % for person 1 and from 95.6 to 85.1 % for
   person 2.
5. **What the glove cannot measure.** The other hand, where the hand is relative to the body, and whether fingers are spread or crossed. Signs that differ only in this cannot be
   told apart.
6. **Narrow data.** Two people, one glove, recordings from seven dates.
7. **The delivered model is not the tested one.** It has the same recipe and 50 more recordings. The test figures belong to `model_tested.joblib`. The two give the same answer to
   513 of the 514 recordings.

## Files and commands

| | |
|---|---|
| `python tools\fable_guess.py <recording.csv>` | Prints the word for one recording of the glove recorder; `--top 3` prints the three best guesses. |
| `Try Fable model.bat` | The page: make a sign with the glove, or replay a recording, and see the model's answer. |
| `python tools\fable_run.py all_recordings --steps split dev choose test final` | Repeats everything from the same 514 recordings (about 22 minutes). It only reads the recordings. |
| `work/model.joblib` | The delivered model, used by the first two. |
| `work/model_tested.joblib` | The model of the main result. |
| `work/common.py` | Cleaning, the 133 numbers and the model; identical to Fable's. |
| `work/01_make_split.py` | Picks the test recordings. |
| `work/01b_data_facts.py` | "What the data looks like". |
| `work/02_dev_experiments.py`, `02b_robustness.py` | All comparisons; the calculated faults. |
| `work/02c_apply_rule.py`, `02d_mistakes.py` | Applies the rule for changing the recipe; where the mistakes sit. |
| `work/03_final_test.py` | The test. |
| `work/04_train_final.py` | Trains the delivered model. |
| `work/05_check_recordings.py` | Searches for faulty recordings (written after the test). |
| `work/out/` | All result tables and the printed output (`log_*.txt`). |

The columns of a result table are explained at the top of the script that writes it. Those of the two most useful ones:
- `test_predictions.csv`, one line per test recording. `pred`, `pred2`, `pred3`: the first three guesses of the main model. `pred_strict`, `pred_new_day`, `pred_other_person`, `pred_old`:
  the first guess of the other models in the first table, in the same order.
- `per_word.csv`, one line per word. `train_person_1`, `train_person_2`: number of training recordings. `test_person`: who signed the test recording. `test`, `test_strict`, `test_new_day`,
  `test_old_model`: right or wrong in the test. `test_named`: the answer of the main model. `cv_new_session`, `cv_never_seen`: training recordings named right when left out, and the
  words named instead.

Python 3.12.7 with the package versions in `work/requirements.txt`. The recordings were only read.
