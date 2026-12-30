All recordings are finished. Train Fable's classifier again with all of them, the same way Fable did it the first time.

**Task:** build and train a classifier that takes one recording and says which of the words was signed. It should work for both people in the data.

Read `AGENTS.md`, `fable/REPORT.md` and `fable/out/PLAN_BEFORE_TEST.md` first. Then follow the steps under "Next" in `AGENTS.md`:

1. **Test set.** Every word has exactly one test recording: the last one recorded before midnight at the end of 30 December 2026 (time stamp earlier than 20261231_000000), no matter who signed it. All other recordings are for training, including Fable's old test sessions and anything recorded later. Pick the test recordings from `metadata.csv` alone, before you look at any signal or any answer of a model. Start a new run with `tools\fable_run.py` and change the split script in the run's copy, because Fable's holds out whole sessions. Save the list of test recordings, tell me how many are from each person, then go on.
2. **Choose on the training recordings only**, leaving out one glove session at a time. Repeat Fable's comparisons. Measure "known person, new session" and "person never seen" for both people. Start from Fable's recipe (133 features, LDA) and keep it unless something else is clearly better.
3. **Write the plan down before the test:** the recipe, the main result and the breakdowns. The main result is the share of test recordings named right, with the model trained on all training recordings. Include two extra results:
   - **Strict:** the same test, but for each test recording the model learns without the recordings of the same glove session (same calibration id).
   - **Fable's old model** (`fable/model.joblib`) on the same test recordings, to show what the new recordings brought. Check first that it never learned any of them.
4. **Open the test once.** Change nothing afterwards.
5. **Train the final model on all recordings**, and make `Try Fable model.bat` and `tools\fable_guess.py` use it.

When you are done, give me:
1. The trained model, and a script that takes one recording file and prints the predicted word.
2. The code to repeat the training and the tests.
3. A short report: what you tried, what you chose and why, how you tested it, the results overall, per person and per word, which words get mixed up, and what the weak points are.

The recordings are read only. Do not change `fable/`, and do not use plans, models or results from the `t-edge-gloves` folder. Commit locally, do not push to GitHub.
