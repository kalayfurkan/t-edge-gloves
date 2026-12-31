# Word classifier for the sign glove, trained on all recordings: report

31 December 2026. The classifier takes one recording of the glove and names one of 50 words. The data are 513 recordings by two people, person 1 (Fuat, 313)
and person 2 (Furkan, 200), made from 22 to 30 December 2026. This is the second training. The first one, by Fable with 251 recordings, is described in
[fable/REPORT.md](../../fable/REPORT.md); this report can be read without it.

- **Recording:** one signed word in one file. It starts with the palm flat and still on the table and stops at the end of the sign.
- **Session:** all recordings made with one calibration of the glove. There are 34.
- **Training recordings (463):** the tested model learned from them, and every choice was made on them.
- **Test recordings (50):** one per word, kept apart until the end.

## Result in short

Test recordings named right:

| The model learned from | All 50 | Person 1 (30) | Person 2 (20) |
|---|---|---|---|
| **All 463 training recordings: main result** | **50 (100 %)** | **30** | **20** |
| *Strict:* without the recordings of the test recording's own session | 50 (100 %) | 30 | 20 |
| *New day:* without all recordings made on the test recording's day | 50 (100 %) | 30 | 20 |
| *Other person only:* without all recordings of the person who signed it | 45 (90 %) | 26 | 19 |
| *Fable's first model:* 251 recordings up to 28 December | 46 (92 %) | 26 | 20 |

- 50 of 50 does not mean that the classifier makes no mistakes. With only 50 recordings, the true rate lies between about 93 % and 100 % (95 % interval after Wilson).
  Guessing would give 2 %.
- A larger check on the 463 training recordings, each named by a model that had not learned its session: **97.4 % right**. This is what to expect in a new session.
- This is the second run of the test. In the first run two test recordings were found to be faulty and were corrected (see "How it was tested").
- The recipe is Fable's, unchanged. Of 258 alternatives none was clearly better.
- The delivered model learned all 513 recordings. **It has not been tried with the glove yet**, only with recorded signals played through the page.

## What the data looks like

Measured on the training recordings.

| Finding | Consequence |
|---|---|
| In every recording some of the flex samples (typically a quarter) lie 5 mV or more below the signal around them, mostly by 8 to 26 mV. Almost none lie above it. | A running upper quantile (75 %, 9 samples) removes these downward spikes. |
| The flat-hand voltage differs a lot between sessions (thumb 1.17 to 1.60 V). | Each recording is measured against its own still start. |
| The still start lasts 0 to 1.2 s (median 0.3 s), the movement 0.8 to 3.0 s (median 1.6 s). | The beginning of the movement is found from rotation and acceleration. The movement is cut into 8 equal time slices, so speed matters less. |
| 3 of the 463 start while the hand is already moving. None starts more than 15° from flat. | The method assumes a flat, still start. With their session left out, two of these three are named right. |
| A third start with the motion sensor reporting that it is not fully calibrated. | No measurable effect: with their session left out, 150 of these 155 are named right, and 301 of the other 308. |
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
30 December 2026, whoever signed it. The rule was fixed before any signal was looked at.

**All choices were made on the training recordings.** They are left out in groups and named by a model that did not learn them:
- *known person, new session:* one session at a time is left out; the model learns from all others, of both people;
- *known person, new day:* the same with whole days (a day starts at 06:00, because some sessions run past midnight);
- *person never seen:* the model learns from the other person's recordings only.

**Rule for changing the recipe, written down before the comparisons.** An alternative must name at least as many recordings right for "known person, new session",
and over this and "person never seen" together it must be better by more than luck: exact sign test, p below 0.05 divided by the number of
alternatives. The sign test takes the recordings on which the two differ and gives the probability of such a split if both were equally good.

**Then the plan was written** ([PLAN_BEFORE_TEST.md](work/out/PLAN_BEFORE_TEST.md)), and after that the test was run. Recipe and rules were not changed afterwards.
Git holds split, rule, plan and test in this order.

**The test was run twice.** In the first run 48 of 50 were right. Both mistakes were faulty recordings: one *water* had been saved as *tomorrow*, and one *yes* had no
flat start. The first was renamed, the second deleted, and everything was repeated from the split on with the same rules. *tomorrow* and *yes* now have other
test recordings, which had been training recordings in the first run. The other 48 are the same and were named right both times. So 50 of 50 is the result for the
corrected data, not a second blind test. A search of all 513 recordings for these two kinds of fault finds no others.

- When the words of the recordings are exchanged at random, the same procedure names only 2 to 3 % right. So the procedure gives the model no information about
  the recordings that are left out.
- 44 of the 50 test recordings share their session with training recordings of other words, and for 39 the same person signed the same word on the same day in a
  training recording. The rows *strict* and *new day* show how little this helped.
- Fable's first model learned none of the test recordings (checked by time stamp). Its answers to recordings of 28 and 29 December had been on screen before the
  first run; the 20 test recordings of person 2 may have been among them. Nothing was chosen from that.

## What was tried

All 463 training recordings, both people together. One recording is worth 0.2 points.

| Features (model: LDA; in brackets: how many numbers) | Known person, new session | Person never seen |
|---|---|---|
| Hand pose at the end only: finger bend and tilt (8) | 72.4 % | 45.1 % |
| Finger bend over time only (40) | 60.3 % | 33.7 % |
| Tilt over time only (24) | 66.7 % | 32.4 % |
| Finger bend + tilt over time (64) | 88.3 % | 68.9 % |
| + direction of the hand (96) | 94.0 % | 73.0 % |
| **+ movement statistics = the recipe (133)** | **97.4 %** | **81.2 %** |
| Everything computed (250) | 97.4 % | 79.9 % |

| Model on the recipe's 133 numbers | Known person, new session | Person never seen |
|---|---|---|
| **LDA with automatic shrinkage = the recipe** | **97.4 %** | **81.2 %** |
| Average of LDA and extra trees | 97.4 % | 81.2 % |
| Logistic regression | 97.4 to 97.8 % | 79.7 to 81.0 % |
| Linear SVM | 97.2 % | 77.1 % |
| RBF SVM | 97.0 % | 73.4 % |
| Extra trees | 96.8 to 97.0 % | 74.3 to 76.9 % |
| Nearest neighbour | 95.7 % | 69.3 % |
| Random forest | 94.8 % | 62.4 % |
| Nearest neighbour with dynamic time warping on the raw curves | 90.9 % | 70.0 % |

- No clear difference: finger bend as voltage drop, fractional drop or log resistance; 4, 8 or 12 time slices; adding the end pose, the duration, rotation curves or
  more summary statistics.
- Worse: finger bend scaled with the open-hand-to-fist range of the calibration (95.5 % / 79.0 %).
- Not tried: neural networks.

**Choice.** The recipe stays. The best alternatives name 830 right over both measures, the recipe 827 of 926. Luck alone gives such a difference often
(smallest p = 0.25; needed: below 0.0002).

## Results

**Test** (table at the top). 95 % intervals of the main result: person 1 89 to 100 %, person 2 84 to 100 %. The two people have different test words, so they cannot be compared
with each other. Models that were not chosen: extra trees 49, average of LDA and extra trees 50.

**Training recordings, left out and named:**

| | Both (463) | Person 1 (283) | Person 2 (180) |
|---|---|---|---|
| Known person, new session | 97.4 % | 98.9 % | 95.0 % |
| Known person, new day | 94.2 % | 95.1 % | 92.8 % |
| Person never seen | 81.2 % | 77.0 % | 87.8 % |

**What the new recordings brought.** Recordings that neither model had learned, named right:

| | Fable's first model | Now |
|---|---|---|
| 50 test recordings | 46 | 50 |
| 215 newer training recordings (now: with their session left out) | 162 (75 %) | 209 (97 %) |
| – the 14 words the first model had learned from one recording | 55 of 107 | 101 of 107 |
| – the other 36 words | 107 of 108 | 108 of 108 |

The gain is in the 14 words that had one recording. The 4 additional right answers in the test are too few to prove a difference (sign test p = 0.13); the 215 recordings
do (right only now 48, only before 1, p < 0.0001).

## Per word

**Test:** one recording per word, all right.

**Training recordings** (7 to 12 per word), known person, new session. 39 words are always right: I_love_you, bed, boy, dog, dont_like, drink, everyday, friday, hello, hot,
light_2, like, me, milk, money_2, must, my, oh_I_see, one, please, see, should, something, soon_1, thank_you, think_ponder, this_it, three, toothbrush-ca, understand,
water, where, who, why, will, woman_2, wrong_1, yes, you. The other eleven:

| Word | Person 1 | Person 2 | Named instead |
|---|---|---|---|
| best | 5 of 5 | 2 of 4 | better (twice) |
| always | 5 of 5 | 3 of 4 | something |
| better | 4 of 5 | 7 of 7 | best |
| deaf_1 | 6 of 6 | 3 of 4 | point_index |
| eat_1 | 4 of 5 | 4 of 4 | three |
| hold | 6 of 6 | 3 of 4 | eat_1 |
| let_me_see | 7 of 7 | 3 of 4 | see |
| point_index | 5 of 5 | 2 of 3 | deaf_1 |
| tell | 4 of 5 | 3 of 3 | you |
| tomorrow | 5 of 5 | 3 of 4 | better |
| we | 5 of 5 | 3 of 4 | me |

**Person never seen:** the mistakes sit in certain words. Learned from person 2 only, 27 words of person 1 are always right and four never (*boy, eat_1, money_2, why*).
Learned from person 1 only, 34 words of person 2 are always right and one never (*always*).

All words: `work/out/per_word.csv`.

## Which words get mixed up

| Training recordings, left out and named | Signed → named |
|---|---|
| Known person, new session: 12 mistakes | best → better 2×; once each: better → best, always → something, deaf_1 → point_index, point_index → deaf_1, eat_1 → three, hold → eat_1, let_me_see → see, tell → you, tomorrow → better, we → me |
| Known person, new day: 27 mistakes | better → best 5×, always → something 3×, best → better 3×, eat_1 → three 2×; 14 others once each |
| Person never seen: 87 mistakes | why → thank_you 6×, always → something 5×, friday → thank_you 5×, money_2 → three 5×, best → better 4×, yes → must 4×; all others 3× or less |

The pairs most often mixed up are **best / better** and **always / something**.

## Weak points

1. **Small test.** One recording per word. It cannot show how often a single word goes wrong; the training recordings still have 12 mistakes in 463.
2. **New people.** About one word in five is wrong for a person the model has never seen, and for some words every recording is.
3. **No "don't know".** Every input gets one of the 50 words, also a movement that is none of them. The model's own confidence is no safe warning: for "known person, new session"
   7 of the 12 wrong answers had 99 % or more.
4. **It needs the whole sign with a flat, still start.** Finger bend is measured against the flat hand at the start, so a recording without it cannot be read. The end matters
   too: in a calculation on the training recordings (not a real fault), with the last 15 % of each recording removed, "known person, new session" falls from 98.9 to 92.9 % for
   person 1 and from 95.0 to 85.6 % for person 2.
5. **What the glove cannot measure.** The other hand, where the hand is relative to the body, and whether fingers are spread or crossed. Signs that differ only in this cannot be
   told apart.
6. **Narrow data.** Two people, one glove, recordings from seven dates.
7. **The delivered model is not the tested one.** It has the same recipe and 50 more recordings. The test figures belong to `model_tested.joblib`. The two give the same answer to
   all 513 recordings.

## Files and commands

The commands are run in the folder `work done by fable`.

| | |
|---|---|
| `python tools\fable_guess.py <recording.csv>` | Prints the word for one recording of the glove recorder; `--top 3` prints the three best guesses. |
| `Try Fable model.bat` | The page: make a sign with the glove, or replay a recording, and see the model's answer. |
| `python tools\fable_run.py all_recordings --steps split dev choose test final` | Repeats everything from the same 513 recordings (about 22 minutes). It only reads the recordings. |
| `work/model.joblib` | The delivered model, used by the first two. |
| `work/model_tested.joblib` | The model of the main result. |
| `work/common.py` | Cleaning, the 133 numbers and the model; identical to Fable's. |
| `work/01_make_split.py` | Picks the test recordings. |
| `work/01b_data_facts.py` | "What the data looks like". |
| `work/02_dev_experiments.py`, `02b_robustness.py` | All comparisons; the calculated faults. |
| `work/02c_apply_rule.py`, `02d_mistakes.py` | Applies the rule for changing the recipe; where the mistakes sit. |
| `work/03_final_test.py` | The test. |
| `work/04_train_final.py` | Trains the delivered model. |
| `work/05_check_recordings.py` | Searches for faulty recordings. |
| `work/out/` | All result tables and the printed output (`log_*.txt`). |

The columns of a result table are explained at the top of the script that writes it. Those of the two most useful ones:
- `test_predictions.csv`, one line per test recording. `pred`, `pred2`, `pred3`: the first three guesses of the main model. `pred_strict`, `pred_new_day`, `pred_other_person`, `pred_old`:
  the first guess of the other models in the first table, in the same order.
- `per_word.csv`, one line per word. `train_person_1`, `train_person_2`: number of training recordings. `test_person`: who signed the test recording. `test`, `test_strict`, `test_new_day`,
  `test_old_model`: right or wrong in the test. `test_named`: the answer of the main model. `cv_new_session`, `cv_never_seen`: training recordings named right when left out, and the
  words named instead.

Python 3.12.7 with the package versions in `work/requirements.txt`. The recordings were only read.
