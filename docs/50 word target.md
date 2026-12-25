# 50-word target

Goal: recognise about 50 one-handed ASL words on the PC, for Furkan and Fuat, and as well as possible for a new
person. Moving to the ESP32 comes after this works.

Written 22 December 2026, based on 40 takes: 10 words, Furkan 3 takes each, Fuat 1 take each.

**Update, 23 December 2026:** on 80 new takes from Fuat, one fused model beat DTW plus a second opinion. See
[model ideas.md](<model ideas.md>). The goal and the test rules below still hold.

**Update, 24 December 2026:** 31 words × 5 takes from Fuat. The fused model got 30/31 on the final test; 19 words are left to the goal.
The current plan and the confused words are in [model ideas.md](<model ideas.md>), "Next"; the stages and counts below are from 22 December.

## Where we are

| Situation | 10 words, measured | 50 words, projected (DTW) |
|---|---|---|
| Your own recordings are the templates | 27/27 from another session | about 99% |
| Only the other person's recordings | 35/40 | about 75–77% |

**Main risks at 50 words**
1. Words that feel the same to the glove. It cannot sense where on the body a sign is made, or whether fingers are
   spread or crossed.
2. People who sign differently (Fuat's *milk* and *you* cause every cross-person DTW mistake).
3. The model always answers with a word, even when no sign was made.

## The approach: DTW plus a second opinion

No single method covers all three risks, so each part does one job:

| Part | Job | Status |
|---|---|---|
| **DTW** | Works from 1 take per word. Its distance says "this is none of my words" | Built (`tools/dtw_core.py`) |
| **Convolution model** | Second opinion that handles differences between people better | Experiment in `tools/model_lab.py`, very promising |
| **Style translator** | Converts a new person's finger bends into the template owner's style | Experiment in `tools/model_lab.py`, small gain for DTW, none on top of the convolution model |

**How a guess is made**
1. Clean the take as today: calibrate, remove the starting heading, trim, 100 frames.
2. Optional, new person only: pass the fingers through their translator.
3. DTW and the convolution model each pick a word.
4. They agree: show the word. They disagree: show both and ask to repeat.
5. DTW distance over the limit: show "not one of my words".

**What the parts are**
- **Convolution model:** about 1,200 random short filters slide over the sensor curves, and a simple linear model
  learns which filter responses belong to which word. This is the idea behind MiniRocket. Training takes seconds, a
  guess takes about 1 ms, and the time barely grows with more words. It needs numpy.
- **Style translator:** one straight line per finger (`new = a × old + b`), learned from words both people recorded.
  Example from our data: Furkan's index = 1.32 × Fuat's + 0.10, thumb = 0.48 × Fuat's − 0.05.

## What we tried on the 40 takes

Cross-person test: Fuat against Furkan's recordings and the reverse, 40 tests. Baseline for this table is DTW with
rotation measured from the rest pose: **35/40**, projected 77% at 50 words. The rows marked ✓ can be repeated with
`python tools\model_lab.py`; the others came from throwaway scripts that no longer exist.

| Idea | Cross-person | At 50 words | Verdict |
|---|---|---|---|
| ✓ Convolution model | **39.4/40** (12 random versions, 37–40) | ~87% | **Build it** |
| ✓ Average of 12 convolution versions | **40/40** | ~94% | **Build it** |
| ✓ Translator + DTW | 36/40 | – | Small gain. Keep as an option for new users |
| ✓ Translator + convolution | 39.3/40 (38–40) | – | No gain over convolution alone |
| ✓ Translator + DTW + convolution | 39.1/40 (38–40) | – | No gain over convolution alone |
| DTW + convolution scores added up | 36/40 | ~92% | Adding scores lets DTW's mistakes win; use agreement |
| ✓ Both agree = "sure" | right 35 of 35 times | – | **Use as the confidence signal** |
| Both agree, to catch unknown signs | fooled 29 of 40 times | – | No. Use the DTW distance limit |
| Different weight for steady and shaky sensors | 35–36/40 | ~74% | No gain |
| "How strongly does the sign repeat" as a clue | 35/40 | ~79% | Tells repeated signs apart, small gain. Later |
| Learned "same word or not?" judge | 31–33/40 | 66–74% | Too few words to learn from. Retry at 30 words |
| Special judge for the two closest words | Fuat 7/10 instead of 9/10 | – | Worse. Retry with more takes |
| SVM on DTW distances | 33/40 | – | No gain |
| Made-up extra recordings for the convolution model | 35/40 instead of 39 | – | Our simple version hurts |
| Hand travel from acceleration (to get location) | 30–33/40 | 64–72% | Error 11–14 cm, as big as the differences between words |

**How far to trust this**
- Fuat has one take per word, so the 40 tests are not independent. About 20 variations were tried on the same takes.
  Treat every number as a hint until new recordings confirm it.
- Projections assume new words are as different from each other as the current 10. For the convolution model the
  projection has been too low so far (5 words projected 90% at 10 words; measured 99%).
- With a person's own templates every method scores 100%, so only the cross-person test and new words can separate them.
- The translator rows are lower than first reported (37 and 40): that test had translated all of one person's takes.
  These numbers translate only the new person, which is how it would be used.

## Choosing the words

Words are still chosen while recording. The rules:

1. **At least 2.5× apart.** Compare the distance to the nearest other word with the usual distance between two takes
   of the same word. Closest pair on the first 10 words: *me / you* at 2.8×. On 31 words, 8 pairs are below 2.5×.

   | Apart | Chance of mixing the two up |
   |---|---|
   | 1.5× | 17% |
   | 2× | 5% |
   | 2.5× | under 1% |

2. **Watch for pairs that feel the same on paper.** In the
   [ASL-Sign-Browser](https://github.com/FuatKarakaya/ASL-Sign-Browser) list, 118 of the 200 most frequent one-handed
   signs share finger shape and movement with another one: *mother / father*, *like / delicious*,
   *better / best / mad*, *you / he / there / this*. This is a warning, not a ban: *me / you* is on the list and still
   works, because the palm turns differently.
3. **Agree on one form of each sign before recording it.** For *you*, Furkan points with the thumb up and Fuat with
   the palm down, 83° apart.

## Recording plan

- **3 takes per word per person**, in at least 2 sessions, taking the glove off and recalibrating in between. Two takes
  build the template, one is the test.
- 50 words × 3 takes × 2 people = 300 takes, 260 still to go. At the pace so far: about 70 minutes for Furkan and
  2 hours 10 minutes for Fuat, plus calibration.
- Start and stop each take with a still hand in the rest pose, palm down.
- Also record a small **"not a sign"** set per person: resting, scratching, reaching, half-finished signs (about 20).

## Stages

Every stage ends with the same tests. Move on only when the gate is met.

| Stage | Work | Gate |
|---|---|---|
| **0. Tools** (10 words) | See the list below | New code gives the same DTW numbers as today |
| **1. Confirm** (10 words) | Fuat's takes 2 and 3 in a new session, over Bluetooth. Run `model_lab.py` **once** | The convolution model still beats DTW across people |
| **2. 20 words** | Record 10 more words, check every new word for closeness | Own ≥ 97%, cross-person ≥ 90% |
| **3. 30–35 words** | Retry the judge, try the shared sign parts (idea 2) | Own ≥ 96%, cross-person ≥ 87% |
| **4. 50 words** | Full test, then test with a third person | Final targets below |
| **5. ESP32** | Port the winner; `firmware/DTWFitCheck/` is the earlier C++ DTW | Same answers as the PC, under 1 s |

**Stage 0 list**
1. Recorder: after the first take of a new word, show the closest existing word and warn below 2.5×.
2. Templates: one average per person per word. Never drop or merge takes across people. (Today's outlier rule throws
   out Fuat's take in 4 of 10 words.)
3. Compare only against the wearer's own templates once they have some.
4. Turn the convolution model from `tools/model_lab.py` into the live second opinion in the recorder (needs numpy on
   both computers), with the agree / disagree rule.
5. Write the candidate settings down and freeze them before Fuat's new takes arrive.

**Final targets at 50 words** (proposed)

| Test | Target |
|---|---|
| Own templates, different session | ≥ 95% |
| New person, no recordings of their own | ≥ 80% |
| New person, after recording 1 take per word | ≥ 90% |
| Movements that are not signs, shown as a word | ≤ 5% |
| Real signs rejected | ≤ 5% |
| Time per guess on the PC | ≤ 0.5 s |

**Testing rules**
- Known user: leave out a whole session. New user: leave out the whole person.
- Decide the candidates before looking at new takes. Anything tuned on a set of takes must be confirmed on other takes.
- Report results per word as well. If one word causes most of the mistakes, change the word, not the model.

## Ideas to try next

1. **DTW as the clock, convolution as the judge.** Line a take up with each word's template first, then let the
   classifier decide on the lined-up curves. A study with 120 Dutch signs and 75 people, tested on unseen people, found
   that using DTW only for timing and a separate classifier for the decision beat DTW-style scoring [1]. *Stage 1.*
2. **Shared sign parts.** Instead of learning 50 separate words, also learn parts that many words share: finger shape,
   repeated or not, movement type, wrist twist. The labels already exist for our words in ASL-LEX, through
   ASL-Sign-Browser. Every recording then teaches several words at once. In video recognition, adding such labels raised
   accuracy by almost 9 points [2]. Needs about 30 words. *Stage 3.*
3. **Translator from normal use.** Update a person's translator each time they confirm a guess, so a new user starts
   with nothing and improves while using the glove. uWave, a similar DTW system, went from 93.5% to 98.6% by updating
   its templates this way [3]. *Stage 4.*
4. **Height sensor.** A small air-pressure sensor on the same I2C bus could tell forehead from chin, which nothing else
   on the glove can. The BMP581 lists noise of about 1 cm [4], but one user saw jumps of 44 cm on a desk, so test it
   loose first: raise the hand to chin and forehead 20 times. Worth fitting only if the error stays under 4 cm.
   *Any time, separate from the model.*
5. **Limit chosen with synthetic data.** The "not one of my words" limit can be chosen with synthetic recordings and
   then adjusted to the number of real takes, for when recordings are few [5]. Compare it with our recorded
   "not a sign" set. *Stage 2.*
6. **Better made-up recordings.** Blend real takes of one word with DTW averaging instead of random stretching. This
   helped on 56 of 85 public data sets and hurt on 22 [6]. *Stage 2, only if the convolution model needs more data.*
7. **Let the data pick the words.** With 60–70 recorded words, let a script choose the 50 that are furthest apart.
   *Stage 4.*

## Speed and memory at 50 words

| Method | Templates | PC (current Python) | ESP32 (estimate) |
|---|---|---|---|
| DTW, every take of both people | 300 | 3.6 s | 3 s |
| DTW, one average per person | 100 | 1.2 s | 1 s |
| **DTW, wearer's own averages only** | 50 | 0.6 s | 0.5 s |
| Convolution model | – | about 1 ms with numpy | about 3 million multiplications, not measured |

The ESP32 estimates use the 10 ms per comparison measured on our board with `firmware/DTWFitCheck/`. If DTW is still too slow, a rough first pass
(25 frames, no warping) can shortlist the words: it always kept the right word in the top 4 of 10.

## Sources

1. Lichtenauer, Hendriks, Reinders, *Sign Language Recognition by Combining Statistical DTW and Independent
   Classification*, IEEE TPAMI 2008: [paper](https://repository.tudelft.nl/file/File_7fd491c3-86da-445c-9a0d-07be414d2190),
   [2-page summary](https://repository.tudelft.nl/file/File_b24ad5b1-715e-4b2b-a96e-1c69c9312876)
2. Kezar, Thomason, Sehyr, [*Improving Sign Recognition with Phonology*](https://arxiv.org/abs/2302.05759), EACL 2023
3. Liu et al., [*uWave: Accelerometer-based personalized gesture recognition*](https://www.bohrium.com/en/paper-details/uwave-accelerometer-based-personalized-gesture-recognition-and-its-applications/811843299097706498-2652), 2009
4. [Adafruit BMP58x guide](https://learn.adafruit.com/adafruit-bmp580-bmp581-and-bmp585-temperature-and-pressure-sensor/overview);
   [SparkFun forum: 44 cm spread on a desk](https://community.sparkfun.com/t/bmp581-pressure-sensor-variance/44888)
5. Taranta et al., [*The Voight-Kampff Machine for Automatic Custom Gesture Rejection Threshold Selection*](https://www.eecs.ucf.edu/~jjl/pubs/Taranta2022.pdf), CHI 2022
6. Forestier et al., [*Generating Synthetic Time Series to Augment Sparse Datasets*](https://ieeexplore.ieee.org/document/8215569), ICDM 2017
7. Dempster et al., [*MiniRocket*](https://arxiv.org/abs/2012.08791), the convolution idea
8. Petitjean et al., [*DTW averaging allows faster and more accurate classification*](https://www.cs.ucr.edu/~eamonn/ICDM_2014_DTW_average.pdf), ICDM 2014, the template averages
