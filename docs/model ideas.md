# Model ideas beyond DTW

Research and brainstorm, 22 December 2026, then tested on our own takes from 23 December on. In this file:
1. **50 words, two people**, 30 December: the present state. Short version: `docs/report/index.html`.
2. **Earlier test on 31 words**, 24 December. Short version: `docs/report/31-words.html`.
3. **Fused models** on 20 words, rounds 1–4. Short version: `docs/report/20-words.html`.
4. **First sweep** of 89 models on rounds 1–3.
5. **The idea list**, written before testing. Where a result changed our mind, it says so.

Labels: **[paper]** = shown to work somewhere else, **[ours]** = our own idea, no outside proof.

**Since 31 December** nine models (six from here, Fable's, two of Astra's) are trained and tested again and again on new splits: [models/README.md](../models/README.md).

## 50 words, two people, 30 December 2026

513 takes: Fuat 313, Furkan 200. **Test:** each word's last take before midnight at the end of 30 December, whoever signed it (50: 30 Fuat, 20 Furkan).
**Training:** all others (463: Fuat 283, Furkan 180). All models were trained from scratch on the same 463 takes and tested on the same 50. **No model is chosen**
(Fuat, 31 December). Scripts: `tools/word_lab/` (guide: top of `data.py`). Results: `tools/word_lab/results_50/exam.json`. Short version: `docs/report/index.html`.

**Results.** First the nine models of the 31 words with the settings they had there, then more versions

| | Words right | Fuat | Furkan | Without the same wearing | Old calibration | Untaught let in |
|---|---|---|---|---|---|---|
| Convolution | 49/50 | 30/30 | 19/20 | 50/50 | 44/50 | 24/50 |
| DTW and convolution, averaged | 49/50 | 30/30 | 19/20 | 49/50 | 49/50 | 15/50 |
| Fused DTW and convolution, averaged | 49/50 | 30/30 | 19/20 | 49/50 | 49/50 | 14/50 |
| Trees | 49/50 | 30/30 | 19/20 | 49/50 | 31/50 | 27/50 |
| DTW, finger values limited to 0-1 | 47/50 | 28/30 | 19/20 | 46/50 | 15/50 | 33/50 |
| Fused DTW, changing parts count less | 47/50 | 28/30 | 19/20 | 47/50 | 10/50 | 35/50 |
| Fused DTW | 46/50 | 28/30 | 18/20 | 46/50 | 36/50 | 29/50 |
| The recorder's first DTW | 46/50 | 28/30 | 18/20 | 46/50 | 14/50 | 41/50 |
| Fused DTW, no correction per word | 45/50 | 26/30 | 19/20 | 44/50 | 12/50 | 30/50 |
| Extra mix: six convolution models (70%) + fused DTW, template per person (30%) | 49/50 | 30/30 | 19/20 | 50/50 | 50/50 | 16/50 |
| Fused DTW and convolution, averaged, template per person | 49/50 | 30/30 | 19/20 | 49/50 | 49/50 | 14/50 |
| Fused DTW, no correction per word, template per person | 48/50 | 29/30 | 19/20 | 49/50 | 12/50 | 28/50 |
| Fused DTW, changing parts count less, template per person | 47/50 | 29/30 | 18/20 | 47/50 | 9/50 | 25/50 |
| Fused DTW, template per person | 47/50 | 29/30 | 18/20 | 47/50 | 34/50 | 30/50 |

- Every model misreads Furkan's *hot* as *dont_like*. The fused DTWs without convolution also read *better* as *best*. 42 of the 50 words are read right by all 14.
- One or two words do not separate models: for 49/50 the true share is above 91% with 95% certainty, for 46/50 above 82%.
- An old calibration does separate them: only the averages with convolution keep 49-50.
- The extra mix is not one of the earlier models. Its settings were searched on the training takes of the first split (below), which still held today's test takes of
  *tomorrow* and *yes*. So its result is less strict than the others.

**The split was made twice.** After a first test (its files: `results_50/first_test/`) Fuat corrected two takes: a *water* saved as *tomorrow*, and a *yes* without a flat
start, deleted. The split was then made again from scratch with the same rule, and every model was trained and tested again.

### Experiments on the training takes

Made on the 464 training takes of the first split. "Normal use" is the average of "fresh" and "added"; the seven tests are explained at the top of `tests.py`.
Both people count the same, and so does every word of a person.

**All models with their settings from the 31 words, training takes** (% wrong)

| | Fresh | Added | **Normal use** | Old calibration | One take | Two takes | New person | Untaught let in | **Average** |
|---|---|---|---|---|---|---|---|---|---|
| DTW and convolution, averaged | 2.5 | 1.8 | **2.1** | 4.0 | 5.1 | 3.1 | 13.9 | 26.6 | **8.1** |
| Fused DTW and convolution, averaged, template per person | 3.1 | 2.0 | **2.6** | 3.1 | 6.6 | 3.9 | 14.5 | 25.4 | **8.4** |
| Fused DTW and convolution, averaged | 3.3 | 2.5 | **2.9** | 3.1 | 6.9 | 3.7 | 14.5 | 27.8 | **8.8** |
| Convolution | 3.1 | 2.6 | **2.9** | 8.3 | 6.1 | 3.8 | 13.2 | 40.5 | **11.1** |
| DTW lines up, convolution decides | 3.7 | 2.9 | **3.3** | 26.8 | 8.0 | 4.6 | 15.8 | 36.4 | **14.0** |
| Trees | 5.4 | 5.8 | **5.6** | 23.4 | 8.0 | 4.8 | 21.5 | 43.3 | **16.0** |
| Fused DTW, template per person | 6.2 | 5.5 | **5.8** | 17.7 | 14.6 | 6.9 | 22.9 | 54.2 | **18.3** |
| Fused DTW | 11.4 | 10.5 | **11.0** | 23.0 | 13.3 | 8.4 | 22.9 | 55.7 | **20.7** |
| Fused DTW, changing parts count less, template per person | 9.1 | 8.7 | **8.9** | 41.7 | 17.0 | 8.1 | 23.5 | 44.1 | **21.7** |
| Fused DTW, no correction per word, template per person | 8.5 | 8.7 | **8.6** | 43.4 | 17.0 | 8.8 | 22.9 | 45.5 | **22.1** |
| DTW, finger values limited to 0-1 | 7.6 | 8.1 | **7.8** | 42.4 | 14.5 | 10.0 | 24.6 | 58.4 | **23.7** |
| Fused DTW, changing parts count less | 10.0 | 9.5 | **9.7** | 48.0 | 13.8 | 8.9 | 23.5 | 54.4 | **24.0** |
| Fused DTW, no correction per word | 11.8 | 11.1 | **11.4** | 47.3 | 15.2 | 9.9 | 22.9 | 50.9 | **24.1** |
| The recorder's first DTW | 8.4 | 9.4 | **8.9** | 50.9 | 22.8 | 15.8 | 26.1 | 73.5 | **29.5** |

**Tuned and mixed, training takes** (% wrong). 339 versions of the parts, then 984 mixes

| | Fresh | Added | **Normal use** | Old calibration | One take | Two takes | New person | Untaught let in | **Average** |
|---|---|---|---|---|---|---|---|---|---|
| Best DTW against every take (own range) | 5.9 | 5.5 | **5.7** | 5.4 | 11.8 | 9.0 | 28.1 | 61.8 | **18.2** |
| Best fused DTW, template per person | 4.4 | 3.9 | **4.2** | 5.7 | 10.6 | 3.6 | 23.4 | 45.1 | **13.8** |
| One convolution model (the six of the extra mix) | 2.0-2.5 | 1.7-2.6 | **2.0-2.5** | 2.1-5.6 | 5.5-7.5 | 3.1-3.8 | 13.0-16.2 | 30.8-39.3 | **9.1-10.4** |
| Six convolution models | 1.7 | 1.7 | **1.7** | 3.3 | 6.2 | 3.4 | 13.0 | 25.3 | **7.8** |
| Six convolution models + best DTW, 60 : 40 | 2.2 | 2.0 | **2.1** | 1.9 | 5.4 | 2.8 | 13.7 | 22.5 | **7.2** |
| Six convolution models + fused DTW, 70 : 30 (the extra mix) | 1.8 | 1.7 | **1.8** | 3.3 | 5.3 | 3.2 | 12.8 | 21.9 | **7.1** |

The extra mix is six convolution models + the fused DTW with a template per person, 70 : 30. The six are two ways of reading the fingers (limited to
-0.5..2, and measured from the flat hand) times three sets of random filters. About 80 ms per sign on one core. Against the best model of the table above it (8.1%)
the chance of luck is 8%.

**What we learned**
- **The order of the models turned around.** The fused DTW, ahead on 20 and 31 words, makes 11% mistakes in normal use, convolution 2.9%. Two
  people and 7-12 training takes per word help convolution much more than DTW. In "fresh" convolution misreads 12 of 464 signs, DTW (0-1) 28, both together
  only 7. That is why averaging them helps.
- **One template per word and person beats one per word:** fused DTW 5.8% instead of 11.0% in normal use (0.4% chance of luck). It repairs the
  words the two sign differently: *always* 3 to 0 mistakes, *eat_1* 3 to 0, *oh_I_see* 4 to 0, *money_2* 2 to 0. Next to convolution it hardly matters.
- **Rejecting untaught words is no longer a strength of DTW.** Its distance lets in 44-74% of them, convolution 31-41%, the extra mix 22%.
- **Fake re-wearing works (idea C1).** Two altered copies of every training take (finger scale and zero off by 20%, hand turned by 6 degrees)
  bring a convolution model from 10.5% to 9.4% average error. Four copies or stronger changes bring nothing more.
- **The longer cut does not help** (lead from the 31 words): 0.2 s more on both sides 10.6%, the whole take 12.1%, instead of 9.4%. `cut.py` says the same.
- **Finger speed as input (Fuat's idea): again no gain.** Convolution 9.4% to 10.9-11.3%, DTW 18.6% to 21.8-25.3%.
- **DTW lines up, convolution decides** between the 5 closest words, the closest thing we have to Fuat's two-step idea: 3.3% in normal use and
  14.0% on average, worse than convolution alone (2.9% and 11.1%, both with old settings).
- **Part of a search's gain is luck.** With other random filters the same settings give 9.3-10.4% average error instead of 9.1%. So the extra mix averages three
  sets of filters.
- Points per sign (25-100) make no difference; points placed by movement are worse. Giving both people the same weight in training changes nothing.

| Setting of the convolution model (normal use / average error) | Best | Others | Chance |
|---|---|---|---|
| Altered copies of every training take ("fake re-wearing", idea C1) | 2 copies: 1.7 / 9.4% | none 2.8 / 10.5, four 1.9 / 9.8 | 2% (none) |
| Finger input | limited to -0.5..2: 1.7 / 9.4 | from the flat hand 1.5 / 9.7, 0-1 2.7 / 10.6, own range 3.0 / 10.8 | 41%, 2%, 2% |
| Fingers against rotation | half: 1.7 / 9.4 | equal 1.6 / 10.6, double 1.8 / 11.1 | <1% |
| Median window | 100-250 ms: 9.3-9.4 | 50 ms 10.0, none 3.2 / 12.2 | 2%, <1% |
| Longer cut of the sign | usual: 1.7 / 9.4 | +0.2 s 2.1 / 10.6, whole take 2.9 / 12.1 | 1%, <1% |
| Points per sign | 25, 50, 75, 100: 9.1-9.4 | | 37-70% |
| Filter length | 7 points: 1.7 / 9.4 | 5: 10.2, 9: 10.2, 13: 12.0 | 15%, 11%, <1% |
| Responses summed over | the whole sign: 1.7 / 9.4 | also each third 3.1 / 12.6 | <1% |

**How far to trust this**
- Saved takes only, nothing was tried live with the glove. Two people; for a third one expect about the "new person" error (13%).
- One test take per word: one sign more or less is 2%, and the true share is above 91% with 95% certainty.
- **A new day is harder.** With all takes of a whole day left out, mistakes on the training takes rise from 1.8% to 4.4%. The test takes come from the
  evenings of 29 and 30 December, on which training takes were made too, with other calibrations.
- **The glove drifts.** The open-hand voltage fell by 0.25-0.42 V from 22 to 30 December, more than a whole bend (0.04-0.24 V). "Old calibration" is
  therefore a much harder test than on 31 words.
- The training numbers are a little too good, because more than 1,300 versions were compared on the same takes. The final test is not affected by that.
- **Weakest words:** *best* / *better* (Furkan signs them almost the same: 40 of the 140 mix-ups on the training takes), then *dog* / *money_2*,
  *dont_like* / *hot*, *deaf_1* / *point_index*, *hot* / *light_2*.

## 31 words, 24 December 2026

Earlier test, Fuat only, with another test rule: models and settings were compared on takes 1–4, one model was frozen, then take 5 was asked once. The
scripts in `tools/word_lab/` have changed since. Every answer of every model is in `tools/word_lab/results/`.
No made-up words were used.

**Rule, set before testing:** the pick changes only for a lower average error over the six tests AND less than 1% chance of luck (p < 0.01).
About 100 versions were compared. None passed, so the pick stayed **fused DTW** = "fused + excuses" from the section below.

| | Take 5: fresh | old calibration | untaught let in | taught let in | Takes 1–4: fresh | old calibration | untaught let in | average error | p |
|---|---|---|---|---|---|---|---|---|---|
| **Fused DTW** | 30/31 | 30/31 | 2/31 | 28/31 | 124/124 | 123/124 | 9/124 | 2.7% | |
| DTW + convolution, averaged | 31/31 | 31/31 | 7/31 | 30/31 | 122/124 | 122/124 | 27/124 | 5.1% | 0.07 |
| DTW, fingers cut to 0–1 | 31/31 | 31/31 | 3/31 | 26/31 | 121/124 | 112/124 | 12/124 | 5.1% | 0.001 |
| Convolution | 31/31 | 31/31 | 15/31 | 30/31 | 123/124 | 119/124 | 49/124 | 8.5% | 0.001 |
| Trees | 31/31 | 31/31 | 10/31 | 30/31 | 122/124 | 117/124 | 25/124 | 6.4% | 0.006 |
| DTW in the recorder | 29/31 | 30/31 | 6/31 | 23/31 | 123/124 | 108/124 | 19/124 | 7.1% | <0.001 |

**What we learned**
- **Naming signs: a tie.** 30 and 31 of 31 cannot be told apart. The fused DTW's own advantage is rejecting untaught words, and against the
  recorder's DTW also an old calibration. That second one showed on takes 1–4 only; in the final test an old calibration cost nobody a sign.
- **The 20 older words were tested on another day** than they were learned: fused DTW 20/20, recorder's DTW 18/20.
- **Samplings (Fuat's idea):** 75, 100 and 150 points give the fused DTW exactly the same answers as 50; 25 is slightly worse (3.3%).
  Placing more points where the hand moves makes every model worse. The DTW + convolution average is better with 25 points (4.0%, p = 0.008
  against its own 50), but still behind the fused DTW.
- **Median windows (Fuat's idea):** 50–350 ms brings nothing. No median looks best (fused 2.2%, p = 0.19; average 3.5%, p = 0.04).
  `cut.py` shows why: without the median the cut keeps 1.9 s per sign instead of 1.5 s, and **the longer cut does most of it** (170 ms values
  with the longer cut: fused 2.4%, average 3.2%). Found after looking, so it is a lead, not a result.
- **Finger speed (Fuat's idea, `speed.py`):** no gain in any of five models (average error, takes 1–4; speed = smoothed slope of the bend signal, 100 ms):

  | | values only | speed instead | both | both, speed counts half |
  |---|---|---|---|---|
  | Fused DTW | **2.7%** | 6.4% | 3.2% | 3.2% |
  | DTW + convolution, averaged | 5.1% | 6.3% | 4.9% | 4.7% (p = 0.43) |
  | DTW, fingers cut to 0–1 | 5.1% | 7.1% | 5.9% | 5.2% |
  | Convolution | 8.5% | 9.7% | 9.1% | 8.6% |
  | Trees | 6.4% | 8.8% | 6.4% | 6.4% |
  | Fused DTW, fingers only | 30.9% | 47.7% | 34.2% | – |

  Speed alone loses the held hand shape. It does survive an old calibration (DTW 0–1: 112 → 123 of 124), but the fused DTW already corrects
  that, and speed lets in more untaught words. On take 5 the best speed versions got 30 or 31 of 31; the fused DTW with speed got 31. That is
  one sign and does not change the pick. Other random filters (seeds) for the convolution model give the same picture.
- **DTW lines up, convolution decides** is the closest rival: 2.9%, fewer naming mistakes from one take (360 against 352 of 368), but lets in
  16 of 124 and needs 50 ms per sign.
- The older ideas (stable parts, small DTWs that vote, attention, trees on corrected fingers) are worse on 31 words too.
- Best setting: acceleration counts double (2.4%, p = 0.37). Not adopted.

## Fused models, 23 December 2026

80 takes, Fuat, 20 words × 4 rounds, one evening. Scripts: `tools/fusion_lab/` (the top of `core.py` says what is where).
Settings were chosen on rounds 1–3, then round 4 was tested once.

**The model to use now: fused + excuses** (`Excuse(.05, .05, table=.5)` in `excuse.py`). Instead of averaging finished answers, the
parts correct each other's input before anything is compared:
1. **Templates.** One average per word. The training rounds are first brought to the same finger scale.
2. **Table.** Every take starts flat on the table, so that pose shows where "straight" is today.
3. **Wrist.** Rotation and movement guess the word without the fingers. That word's template says what the fingers should have
   read, which gives a gain and an offset per finger. It gets better with every sign heard. Nobody tells it the words.
4. **Excuses.** Each candidate word may claim a small gain and offset error per finger, but pays for it in its DTW cost. The
   price rises with every sign heard.
5. **DTW** compares what is left.

The real-word scores judge every sign alone, so step 3 is off there. It only works in the "later" columns (`listen()` in the code).

On the PC it learns all 80 takes in under half a second and needs about 7 ms per sign, so it can run live.

**The tests.** Real words no longer separate the models, so we made harder ones from our own takes:
- **50 words:** random 50-word vocabularies out of 288 made-up words (fingers of one word, movement of another, same round).
- **One finger:** 360 made-up words in groups that differ in a single finger. First = first sign after putting the glove on,
  later = after about 20 signs.
- **Spoiled calibration:** the one-finger test with open hand and fist off by about 60 mV.
- **Unknown words let in:** each word is left out of training once, then signed. The limit accepts 95% of the known signs.

**About the row "DTW as in the recorder":** in both tables it is a faster copy with 50 points per sign and its own start pose removed.
The real recorder code (100 points) on real signs: **80/80** with a fresh calibration (20/20 on round 4), **67/80** with an old one,
6 of 80 unknown words let in. `recorder_dtw.py` measures it.

**Every round against the other three** (% right)

| | Real words | 50 words | One finger, first → later | Spoiled calibration, first → later | Unknown words let in |
|---|---|---|---|---|---|
| DTW as in the recorder | 98.8 | 98.5 | 95.4 | 55.1 | 6 of 80 |
| DTW, fingers cut to 0–1 | 100 | 98.0 | 94.5 | 61.0 | 2 of 80 |
| Convolution | 100 | 98.3 | 93.4 | 65.5 | 20 of 80 |
| Trees | 98.8 | 98.8 | 95.2 | 64.1 | 7 of 80 |
| Average: DTW 0–1 + convolution (pick of the first sweep) | 100 | 98.2 | 94.4 | 90.9 | 5 of 80 |
| Fused (sat the exam) | 100 | 99.2 | 96.8 → 98.6 | 69.5 → 97.3 | 1 of 80 |
| **Fused + excuses** | 100 | 99.0 | 96.1 → 98.6 | 79.9 → 97.3 | 1 of 80 |
| Fused + tolerance map (Fuat's idea, gentle) | 100 | 98.4 | 96.2 → 98.8 | 68.6 → 96.9 | 4 of 80 |
| Fused + steady 75% by the moment, rest as a summary (Fuat's idea, literal) | 98.8 | 98.8 | 96.4 → 97.9 | 65.5 → 96.3 | 2 of 80 |
| Fused + trees that read after DTW lined the take up | 98.8 | 99.1 | 96.4 → 98.3 | 69.7 → 96.3 | 1 of 80 |
| Fused + small neural network inside the DTW | 98.8 | 98.8 | 96.1 → 97.2 | 74.0 → 92.6 | – |

**Exam: trained on rounds 1–3, round 4 tested once** (% right; 20 real signs, so one sign is 5%)

| | Real words | 50 words | One finger, first → later | Spoiled calibration, first → later | Unknown words let in |
|---|---|---|---|---|---|
| DTW as in the recorder | 95.0 | 98.0 | 92.8 | 49.7 | 2 of 20 |
| DTW, fingers cut to 0–1 | 100 | 98.1 | 95.3 | 57.5 | 0 of 20 |
| Convolution | 100 | 96.9 | 90.3 | 65.9 | 3 of 20 |
| Trees | 100 | 98.1 | 89.2 | 57.8 | 1 of 20 |
| Average: DTW 0–1 + convolution (pick of the first sweep) | 100 | 97.9 | 92.8 | 89.4 | 1 of 20 |
| Fused (sat the exam) | 100 | 99.1 | 95.3 → 97.8 | 70.8 → 96.5 | 0 of 20 |
| Fused + tolerance map (Fuat's idea, gentle) | 100 | 96.5 | 93.6 → 98.1 | 67.5 → 96.7 | 0 of 20 |
| Fused + steady 75% by the moment, rest as a summary (Fuat's idea, literal) | 100 | 97.9 | 95.0 → 96.9 | 66.2 → 96.0 | 0 of 20 |
| Fused + trees that read after DTW lined the take up | 100 | 98.2 | 91.4 → 96.1 | 70.5 → 94.5 | 0 of 20 |
| Fused + small neural network inside the DTW | 100 | 97.8 | 93.3 → 94.7 | 75.5 → 90.5 | – |

**What we learned**
- **Correcting the input beats averaging the answers, but only on made-up words.** On the 80 real takes both get 80/80, so this is
  not proven. On the one-finger test the old average makes 5.6 mistakes per 100, the
  fused model 1.4 once it has heard some signs. The old average still wins the first few signs after a badly spoiled calibration;
  the fused model passes it after about five.
- **The enemy is putting the glove on again.** It moves the finger signals about three quarters as much as changing the word does
  (final hand shape, raw mV). The open hand and fist readings cover only about half of the range the fingers use in real signs.
- **It may work without calibrating.** With the tested round's calibration replaced by older ones: recorder DTW 67/80, fused + excuses
  80/80. The old average also gets 80/80, but stays at 90% on the one-finger test, where the fused model goes from 90% to 98%.
- **One take per word is already as good as the recorder's DTW with three** (one-finger 95.2% against 95.4%).
- **Fuat's idea, important parts per word:** the pattern is real (some cells vary far more than others). Used gently (shaky cells count less)
  it ties with the best. Used strictly it loses (one-finger, rounds 1–3, no map: 97.9%): only the steadiest half
  79.4%, steadiest half plus a summary of the rest 95.3%, steadiest three quarters plus a summary 97.6%. Steady is not the same as
  important: the flat hand at the start is the steadiest part and says nothing. Try again with takes from other days.
- **Half a sign is enough.** After half of a take 77 of 80 are already right, after 80% all of them.
- **Cleverer models stopped helping.** Of about sixty versions, the twelve best kinds of mixture score 97.3–98.2% on the
  one-finger test (rounds 1–3), and three quarters of their mistakes are the same 22 of 1,080 signs. 17 of those 22 come from three
  finger readings that were only about half as bent as in the other two rounds: thumb in *deaf_1* (round 1), thumb in *milk*
  (round 3), index in *must* (round 3). Sign those one way, or record both ways on purpose. Among the twelve: attention
  instead of DTW, 400 small voting DTWs, trees or convolution that read the take after DTW lined it up, a duel between the two best words.
- **Correction:** cutting finger values to 0–1, our advice after the first sweep, was worse on rounds 1–3 with these harder tests and
  better on round 4. It is a coin toss. The fused model fixes the scale itself.

**How far to trust this**
- One person, one evening, saved takes only. Nothing was tried live with the glove.
- On the 80 real takes the fused model is not proven better than the average of DTW and convolution. Their gap comes from made-up words.
- The rounds are not one calibration each: round 1 has 2, round 2 has 3 (one take each for two of them), rounds 3 and 4 have 1.
  `session()` in `core.py` groups them.
- The excuses were added after the exam. Their settings come from rounds 1–3 as well.
- Made-up words are a stand-in. Real look-alikes may be harder. The "later" numbers are a little optimistic: the glove listened to
  the real signs of that round (without being told the words), and the made-up test words are built from those same signs.
- The table teacher needs every sign to start flat on the table. Signing without stopping needs something else.

## First sweep, 23 December 2026

60 takes, Fuat, 20 words × 3 rounds, recalibrated before each round. Scripts: `tools/model_sweep/`. Rounds 1 and 2 were for
exploring: train on **one** take per word, test on the other round (18 words both ways = 36 tests; *better* and *oh_I_see*
could not be tested). Settings were then fixed and round 3 was tested once, as an exam.

**Exam (train on rounds 1 + 2, test on round 3)**

| | All sensors | Fingers only | With made-up glove errors |
|---|---|---|---|
| DTW as in the recorder today | 21/21 | 17/21 | 163/168 |
| DTW, fingers cut to 0–1 | 21/21 | 15/21 | 168/168 |
| Convolution, each finger on its own range in the take | 21/21 | 14/21 | 166/168 |
| Trees (QUANT) | 21/21 | 15/21 | 168/168 |
| **Pick: DTW 0–1 + that convolution, averaged** | 21/21 | 17/21 | 168/168 |

**What we learned** (the fused models above replace this pick)
- **The model is not the bottleneck at 20 words.** 64 of 89 models and settings were perfect with all sensors, from one take per
  word. Each round against the other two: 60/60. Only new, more similar words can separate the models now.
- **Rotation does most of the work** (36/36 alone). Fingers alone 28/36, movement alone 28/36.
- **The open/fist calibration is the weak spot.** Changing only how finger values are scaled moved DTW between 16 and 36 of 36.
  Cutting to 0–1, or using each finger's own range in the take, both gave 36. *Not* cutting gave 34.
- **The last pose alone gives 36/36** with all sensors. All takes stop in the sign; none returns to the table.
- **Unknown words:** a distance limit that accepts every known word lets 5% of unknown words through. The limit was set on the
  same takes, so expect somewhat worse.

**How the ideas did** (round 1 against round 2; all sensors /36, fingers only /36; best of the two finger scales)

| Idea | All | Fingers | Verdict |
|---|---|---|---|
| DTW, window 5–25 or a stretch fee (A7) | 36 | 27–29 | Setting hardly matters |
| Learned sensor weights (A7) | 36 | 28 | No gain, lower safety margin |
| Learned moment weights, or cutting the first 25% (A6) | 36 | 28 | No harm, tiny gain at most |
| Direction DTW (A1) | 34 | 25 | **Worse. Was our top pick** |
| Order fingerprint (B1) | 35 | 23–24 | Worse |
| Trees: QUANT + copies / raw frames + copies (B7) | 36 | 29 / 31 | Good. Best fingers-only score, but see luck below |
| "Same word or not" trees (B7) | 36 | 28 | Works, no gain |
| Boosted trees | 21 | 24 | Too few takes |
| Random filters (convolution) | 36 | 26–28 | Good, and makes other mistakes than DTW |
| Hyperdimensional code (B6), Gaussian process, small neural net | 36 | 28–29 | Good |
| Echo network (B5), shapelets, sensor-pair map | 36 | 26–27 | Good |
| Take written as letters, edit distance | 36 | 28 | Surprisingly good, makes exactly DTW's mistakes |
| Hidden Markov model | 36 | 25 | Right, but unsure of itself |
| Zip file size, take compared with itself | 13–20 | 10–17 | Fails |

**How far to trust this**
- One person, one evening. Another day, another person and signing without stopping are all untested.
- Fingers only: 60 model versions are statistically tied, so do not read the order as a ranking. In the exam the pick did no
  better than today's DTW there (17/21 both). Its gain shows only with made-up glove errors.
- One take of round 3 slipped into an early run that was thrown away.
- Not tested: ideas that need a download (B3, B4), more takes per word (A2, A4, C2) or new hardware or a camera (D1–D3).

## My pick (before testing)

| | Idea | Why it is worth trying |
|---|---|---|
| 1 | **Direction DTW** (A1) | Looks at how sensors move, not at their level. A level shift is what re-wearing the glove causes |
| 2 | **Templates with tolerance** (A2) | Uses 4–6 takes properly: strict where your takes agree, relaxed where they differ |
| 3 | **Order fingerprint** (B1) | Works very differently from DTW, so it should make different mistakes. Small enough for the ESP32 |
| 4 | **Fake re-wearing** (C1) | Trains the models on the glove errors we have already measured |
| 5 | **Frankenstein takes** (C2) | 4 real takes give 12 new combinations |
| Big bet | **Signs from parts** (D4) | Every take teaches several words at once |

**Decided 22 December 2026: only our own recordings.** No public sign or glove data sets, not for training and not for
practice.

## What the recordings must allow

With one person, the hard question is no longer "another person" but **"the same person after putting the glove on again"**.
Takes made back to back in one wearing look almost the same, so every model scores near 100% and nothing can be compared.

- Record in rounds: all words once, then all words again.
- Take the glove off and recalibrate at least once, halfway. Then we train on one wearing and test on the other.

## A. Make DTW itself better

**A1. Direction DTW [paper].** Today DTW compares sensor levels. This version compares the direction in which all sensors
are changing at each moment. In the Jackknife study, with 25 motion-controller gestures and the user's own templates [1]:

| Templates per gesture | Comparing levels | Comparing directions |
|---|---|---|
| 1 | 79–80% | 93% |
| 2 | 86% | 96% |

The direction version also got its acceleration turned into positions first, so part of the gain may come from that.
Weak spot: while the hand holds still, direction is only noise. So use it next to today's DTW, not instead of it.

**A2. Templates with tolerance [paper].** When takes are averaged into a template, also store how much they differ at each
moment, per sensor. A difference then counts more where your takes always agree. The middle finger's contact fault would
get a low weight by itself. Known as statistical DTW; it was reported to beat hidden Markov models [2]. The handwriting
study had 30–80 samples per pattern and we have 4–6, so the tolerance must be mixed with an average over all words.

**A3. Separate votes [paper].** One DTW for the fingers, one for rotation, one for movement, instead of one mixed score.
Neither way of handling many sensors wins everywhere [3]. Separate scores also show why a guess was wrong.

**A4. Push templates apart [paper].** Adjust each template slightly away from the word it gets confused with. This beat
other ways of building templates for DTW [4]. Needs at least 4 takes per word and a check against overfitting.

**A5. Size check [paper].** Multiply the DTW score by a penalty when a sensor's total travel or range does not match. It
barely changed accuracy on the motion-controller set but clearly helped on full-body moves, and it pushes non-signs
further away [1]. Very cheap.

**A6. Count the shared lift less [ours, Fuat's observation].** Every take starts with the same move, from flat on the table
up to the sign. (Takes do not end with the way back: all 60 stop in the sign.) Today's trimming only removes the still hand, so
the lift is compared for every word and waters down the differences. Test three versions: keep the lift, cut it, or give each moment a weight by how much it
differs between words compared with between takes of one word. Cutting may hurt: how the hand lifts is a hint of where it is
going (head or chest), which the glove cannot sense directly.

**A7. Tune DTW's inside [paper].** Three settings are fixed or out of date today:
- **Finger weights.** All five fingers count the same. Give each its own weight: how much it differs between words, divided
  by how much it differs between takes of one word. Similar weighting helped in camera gesture studies [18, 19].
- **Finger / rotation / movement weights** (1 / 1 / 0.5). Picked on the first 20 old takes, so pick them again
  (`dtw_sign.py search` tries a grid, but tests across all takes; it must test on the other wearing).
- **Stretching.** Free up to 15 of 100 frames, forbidden after that. Instead, charge a small fee for every stretch. This beat
  the fixed limit on 112 public data sets [20].

Use one set of weights for all words, not one per word: 4 takes are too few for that. An earlier try at weighting steady
sensors more gave no gain (`50 word target.md`), but it was on the old takes and did not look at differences between words.

## B. Second opinions that think differently

A second model only helps if it fails on **different** takes than DTW.

**B1. Order fingerprint (path signature) [paper].** Turns a whole take into a short fixed list of numbers saying in which
order things happened: the index closed before the thumb, the circle went clockwise. Speed drops out by definition, so
nothing needs lining up. With our 11 channels the basic version is 66 numbers. It was developed for movement data sets
too small for deep learning [5], and a version for rotations exists [6]. We found no direct comparison with DTW.

**B2. Bigger convolution model [paper].** Our version is a small home-made MiniRocket. MultiRocket + Hydra was one of the
two best methods in a large comparison on public data sets [7]. We found no results for 4 takes per word.

**B3. TabPFN as the final judge [paper].** A model already trained on huge numbers of made-up small tables, so it needs no
training on ours. With MultiRocket features it matched the best known method (86.3% against 86.7% on average) [8].
Version 2.5 handles only 10 classes without a workaround; version 3 is described as handling up to 160 [9]. PC only.
Check its licence first.

**B4. Turn a take into a picture [paper].** Draw the curves as an image and let a ready-made image model describe it. On
the 10 smallest public sets (16–20 training samples) this scored 89.8%, against 86.6% for a model made for sensor
curves [10]. Strange, but little work to try. PC only.

**B5. Echo network [paper].** A fixed random network that "rings" as data comes in; only the last step is trained. It runs
live, frame by frame, so it suits the ESP32. Its authors say the simplest version is less accurate than the best
methods [11]. Later.

**B6. Hyperdimensional computing [paper].** Stores each word as one very long random-looking code. It learned 13 muscle
gestures from one try each, 97% right, but with only two people [12]. Worth a look when we move to the ESP32.

**B7. Trees.** Trees normally want many examples per word and we have 4, so a plain forest on raw sensor values will probably
be weak. Three versions that suit few takes better:
- **Forest of DTW questions [paper].** Each tree asks "is this take closer to *milk* or to *yes*?", with a random distance
  type and setting each time (Proximity Forest). Version 2 beat the other distance-based methods on public sets [21]. It was
  built for large data; we found no results for 4 takes per word.
- **Same word or not? [ours].** Compare two takes and give the tree the separate differences: each finger, rotation, movement,
  length. 80 takes make 3,160 pairs, though only 120 are "same word". A simpler judge like this scored 31–33/40 on 10 words.
- **Trees on simple facts [paper idea, our facts].** How far each finger bent, how long, how many repeats, total twist. Fast,
  fits the ESP32, and shows which facts matter.

## C. Get more out of few takes

Our earlier attempt, random stretching, made the convolution model worse (35/40 instead of 39). These are more careful.

**C1. Fake re-wearing [ours].** Copy each take with the errors a new wearing really causes. We have measured them: the
open level moved 26–85 mV and the fist level 18–127 mV over 15 repeats, and the middle finger dips 20–100 mV for about
0.2–0.3 s (`FINDINGS.md`). Add a small twist of the sensor on the hand.

**C2. Frankenstein takes [ours].** Line up the takes of one word with DTW, then combine the fingers of take 1 with the hand
movement of take 3. 4 real takes give 12 new combinations. Rotation and acceleration must stay together.

**C3. Uneven resampling [paper].** Pick uneven points along a take and even them out again. For drawn gestures this cut
errors by more than 70% in some cases [13]. The same trick can set the "not one of my words" limit without recording
non-signs [1].

## D. The weird shelf

**D1. Webcam as a teacher [ours, related work exists].** A webcam watches while you record and is never needed again. It
knows where the hand is and how far each finger bends. The glove model learns to guess that from its own sensors, for
example "near the head". That is the one thing the glove cannot sense. Similar camera-to-sensor teaching exists for other
wearables [14].

**D2. A magnet on the collar or glasses [ours, related work exists].** The BNO055 already contains a compass chip. A small
magnet near the face would tell it how close the hand is. µTouch told 8 face-touch cases apart, 93% right, with a range of
about 11 cm, but with the sensors on the glasses and the magnet on the finger [15]. A magnet also disturbs our heading, so
the sensor mode in the firmware would have to change.

**D3. Tap detector [ours].** Touching the chin or chest gives a small shock. That could separate a sign that touches from
one that does not. 50 readings a second may be too slow; the firmware would have to read faster.

**D4. Signs from parts [paper].** Also learn finger shape, movement type, repeats and twist, which many words share. With
**4 examples per sign**, about what we have, this raised accuracy from 62% to 68% in video [16]. Bonus: it could
recognise a word nobody recorded, from its description alone.

**D5. Sentence sense [paper, video only].** Keep the top 3 guesses for each word and let a language model pick the ones that
make a sensible sentence [17]. It makes the glove feel far better in a demo, but must be reported separately from the
word score.

**D6. Self-calibration [ours].** After 10–20 signs, compare the spread of each finger's values with the usual spread and
correct it. The open/fist calibration could become a backup.

## How to combine them

1. Every model gives a probability per word, scaled on takes it did not see. Adding raw scores failed before because DTW's
   mistakes were too loud.
2. Start with a plain average. A learned combiner needs more takes than we have.
3. Keep a model only if it **fixes DTW's mistakes** without adding new ones. A good score alone is not enough.
4. DTW distance keeps its job of saying "not one of my words". All models agreeing = "sure".

## Next

**Direction:** the 50 words of Fuat and Furkan. CNNs are set aside for now (Fuat, 25 December).

1. **Try it live.** The recorder uses Astra Fuse-R since 31 December (`tools/live_model.py`), trained on all takes of Fuat and Furkan, only for showing it live. It never counts
   for reports or decisions. Still missing: show the closest existing word when a new word is recorded and warn below 2.5×, and "not one of my
   words" (the model gives a number for it, the page does not use it).
2. **Repeated tests (Fuat, 31 December):** `python models\run.py N`. In every round each word has one test take that was never a test before, all other takes are training,
   and all nine models get the same lists. Round 1 is the split of 30 December (each word's last take before midnight). Settings are never changed because of a test
   result. A later model (a CNN, say) is a new folder in `models/`; it then also runs on the old rounds. Still to discuss: the settings were tuned on takes that are
   now test takes.
3. **More takes, and clearer words.** Furkan has 1–7 training takes per word, Fuat 5–7; the extra mix misreads 2.9% of Furkan's signs in normal use and 0.7% of Fuat's.
   Agree on forms of *best* and *better* that differ more. For new words keep the 2.5× rule: the distance to the nearest word (`closest_words` in `compare.py`),
   divided by the usual distance between two takes of one word. 142 pairs of the 50 words are closer than that.
4. **To do, when a CNN is trained: finger speed as input** (Fuat's idea). Tried on the present models on 25 December: no gain (see "31 words"). Fuat
   expects it to help a CNN, so keep it for then: give the CNN values, speed, and both. `finger_speed()` and `add()` in `tools/word_lab/speed.py` make
   the input. On 50 words speed made convolution and DTW worse as well. **Not now.** The convolution models are the CNN's
   opponents. A small trained network in front of the DTW brought
   nothing on 20 words (59 of 60).
5. **To do: two steps, DTW first, then a specialist** (Fuat's idea, 25 December). DTW does the broad separation and shrinks the options to
   the 2, 3 or 4 most similar words. A second model then decides between only those: a type of neural network, or a different model for each
   group of similar words. Things to know before starting:
   - Measure first how often the right word is among DTW's best 2, 3 and 4. The second step cannot fix a word that DTW already dropped.
   - A simpler version did not help: comparing the two closest words only where they differ (10.5% average error against 2.7%). The second
     step was not a trained model there. "DTW lines up, convolution decides" got 2.9%, but it chose between all words.
   - A neural network probably needs many takes per word.
   - On 50 words "DTW lines up, convolution decides" (between DTW's 5 closest words) is worse than convolution alone: 14.0% against 11.1% average error.
   - Rejecting untaught words cannot stay with DTW's distance: with 50 words it lets in 44–74% of them, the extra mix 22%.
6. **Longer cut of the sign: tried on 50 words, no gain** (see "50 words").
7. **Clustering: not tried.** All takes have labels, so it is not expected to beat the present models at naming signs. Possible uses: find groups of
   similar words for item 5, find two ways of signing one word (needs about 10 takes per word), spot odd takes.
8. **How many takes would other models need?** Estimates from experience, not measured; one signer, several calibrations. The fused DTW is already a
   nearest class mean: one averaged template per word.

   | Model | Takes per word worth trying | Comfortable |
   |---|---|---|
   | Nearest class mean | 3–5 | 5–10 |
   | Gaussian, one spread for all words | 5–10 | 15–20 |
   | Gaussian, own spread per word | 20–30 | 50+ |
   | Simple 1D CNN | 15–20 plus altered copies | 50+ |
   | Multi-head 1D CNN | 30 | 100 |

   Different calibrations matter more than the count.
9. **Check three odd finger readings** (finger or sensor?). Held value after scale correction, 0 = straight, 1 = fist. The fused model
   recognises all three takes, so do not delete them.

| | Round 1 | Round 2 | Round 3 | Round 4 |
|---|---|---|---|---|
| Thumb in *deaf_1* | **0.30** | 0.89 | 0.80 | 0.51 |
| Thumb in *milk* | 1.01 | 1.00 | **0.42** | 0.70 |
| Index in *must* | 0.91 | 0.78 | **0.53** | 0.33 |

## Suggested order (written before testing; steps 1–4 are done)

1. Baseline on the new takes: DTW and convolution, trained on one wearing, tested on the other. `model_lab.py` needs a small
   change first, because its "other person" test fails with only one person.
2. **Lock the last round of takes away.** Compare all ideas on the other rounds only. We have few takes and many ideas, so the
   best score there will partly be luck.
3. Tune the inside of DTW first (A7), because every other DTW idea builds on it. Then try A1–A6, B1–B3, B7 and C1–C3 and
   keep the best three or four.
4. Freeze the settings, then test **once** on the locked round. That is the number to report.
5. Then signs from parts (D4), and the webcam teacher (D1) if sensing where the hand is turns out to be the real problem.

## Sources

Read in full or in large part: 1, 8, 15, 16. For 10 and 16 some numbers come from an automatic summary of the page. The
rest come from abstracts and search results; check them before quoting in the thesis.

1. Taranta et al., [*Jackknife: A Reliable Recognizer with Few Samples and Many Modalities*](https://par.nsf.gov/servlets/purl/10026269), CHI 2017; [code](https://github.com/ISUE/Jackknife)
2. Bahlmann, Burkhardt, [*Cluster generative statistical DTW*](https://lmb.informatik.uni-freiburg.de/people/bahlmann/data/ba_bu_tpami04.pdf), TPAMI 2004; [sample counts, ICDAR 2001](https://lmb.informatik.uni-freiburg.de/people/bahlmann/data/ba_bu_icdar01.pdf); [the comparison with hidden Markov models](https://repository.tudelft.nl/file/File_7fd491c3-86da-445c-9a0d-07be414d2190)
3. Shokoohi-Yekta et al., [*Generalizing DTW to the multi-dimensional case requires an adaptive approach*](https://pmc.ncbi.nlm.nih.gov/articles/PMC5668684)
4. Jain, Schultz, [*Asymmetric Learning Vector Quantization in DTW Spaces*](https://arxiv.org/pdf/1703.08403), 2018
5. Yang et al., [*Developing the Path Signature Methodology*](https://arxiv.org/pdf/1707.03993)
6. [*Path Signatures on Lie Groups*](https://arxiv.org/pdf/2007.06633)
7. Middlehurst et al., [*Bake off redux*](https://arxiv.org/pdf/2304.13029)
8. Merlin, Silva, [*TS2TabPFN*](https://arxiv.org/pdf/2608.04174), 2026
9. [*TabPFN-3 technical report*](https://arxiv.org/pdf/2605.13986); 10-class limit of 2.5: [RamanBench](https://arxiv.org/pdf/2605.02003)
10. Roschmann et al., [*TiViT*](https://arxiv.org/html/2506.08641v2), 2025
11. Bianchi et al., [*Reservoir computing for multivariate time series*](https://arxiv.org/pdf/1803.07870)
12. Ting et al., [in-sensor adaptive gesture recognition](https://arias.studentorg.berkeley.edu/assets/files/Ting2021emg.pdf), 2021
13. Taranta et al., [*A Rapid Prototyping Approach to Synthetic Data Generation*](https://www.cs.ucf.edu/~jjl/pubs/uist2016-taranta.pdf), UIST 2016
14. [*COMODO*](https://arxiv.org/html/2503.07259v1), video to motion sensor; [*ViMoWear*](https://arxiv.org/pdf/2609.27595), hand pose to muscle and motion sensors
15. [*µTouch*](https://arxiv.org/html/2601.22864), 2026
16. Kezar et al., [*The Sem-Lex Benchmark*](https://arxiv.org/html/2310.00196v1), 2023
17. [*Sign Spotting Disambiguation using Large Language Models*](https://arxiv.org/html/2507.03703v1), 2025
18. Celebi et al., [*Gesture Recognition using Skeleton Data with Weighted Dynamic Time Warping*](https://www.scitepress.org/Papers/2013/42176/42176.pdf), 2013
19. Reyes, Dominguez, Escalera, [*Feature weighting in dynamic time warping for gesture recognition*](https://typeset.io/pdf/featureweighting-in-dynamic-timewarping-for-gesture-5gkv72y3ux.pdf), 2011
20. Herrmann, Webb, [*Amercing: An Intuitive, Elegant and Effective Constraint for Dynamic Time Warping*](https://arxiv.org/pdf/2111.13314), 2021; the 112-set result as reported in [21]
21. Herrmann et al., [*Proximity Forest 2.0*](https://arxiv.org/pdf/2304.05800), 2023
