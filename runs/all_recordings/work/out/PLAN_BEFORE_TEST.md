# Plan written before the test recordings were opened

Written 30 December 2026, after all comparisons on the training recordings. Until now the test recordings were only converted to the
scripts' file format. In this run none of them was looked at, measured or named by a model.

**Test recordings (50).** The last recording of each word before midnight at the end of 30 December 2026, chosen from `metadata.csv` alone:
30 by person 1, 20 by person 2. List: `test_recordings.csv`. All other recordings (464) are training recordings.

**Recipe (will not be changed after the test): Fable's, unchanged**
- Cleaning: running upper quantile on the flex voltages; finger bend as the fractional voltage drop from the recording's own flat-hand start;
  orientation turned so that the fingers point forward at the start.
- Features (133): the movement, from its beginning to the end of the recording, is cut into 8 time slices. Per slice the 5 finger bends, the tilt (3)
  and the heading-aligned directions of the fingers and of the back of the hand (4); plus 37 movement statistics.
- Model: standardise, then linear discriminant analysis with automatic shrinkage.

Why it stays: the rule for changing it was written into `02_dev_experiments.py` before the first comparison. 258 alternatives were compared, none
passes. The best one names 838 right over both measures, the recipe 832 (of 928; p = 0.12, needed: below 0.0002).

**Main result:** the share of the 50 test recordings whose first guess is the right word, when the model has learned all 464 training recordings.
With a 95 % Wilson interval.

**Extra results with the same recipe, fixed in advance. They are information only and cannot change the choice.**
1. *Strict:* for each test recording the model learns without the recordings of the same glove session (same calibration id).
2. *New day:* for each test recording the model learns without all recordings, of both people, from the same day. Reason: the sessions of one evening are
   minutes to hours apart, so the strict test still has the same person's recordings of the same evening in training.
3. *Other person only:* the model learns only from the person who did not sign the test recording.
4. *Fable's first model* (`fable/model.joblib`) on the same test recordings, and how many recordings only one of the two models names right. The script first
   checks that this model never learned any of them.
5. *Not chosen:* extra trees, and the average of LDA and extra trees.

**Breakdowns:** per person; per word; right word among the first three guesses; the 14 words Fable's first model had learned from one recording and the
other 36; which word was named instead.

**Also fixed:** a test recording that cannot be processed counts as wrong.

**Known before the test**
- 44 of the 50 test recordings share their session with training recordings of other words, three of them (*always, something, tomorrow*) also with a
  training recording of the same word. For 40 of the 50, the same person signed the same word on the same day in a training recording. The main result
  is therefore about sessions and days the model knows. Results 1 and 2 show how much this helps.
- The two people have different test words, so their results cannot be compared with each other directly.
- On the training recordings the recipe names 97.6 % right for a known person in a new session, 94.0 % on a new day, and 81.7 % for a person
  never seen. The main and strict results should be near the first figure.
- The test script was tried once on a stand-in test of 50 training recordings (the last one of each word that is newer than Fable's first model): 50 of 50.
- On 30 December, before this run, Fable's first model was run over recordings of 28 and 29 December while the tools were checked, and its answers were on
  screen. The 20 test recordings of person 2 (29 December, `cal_28`) may have been among them. Nothing was counted or chosen from it.
