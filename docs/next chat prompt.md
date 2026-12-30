All recordings are finished. Train Fable's classifier again with all of them, the same way Fable did it the first time.

**Task:** build and train a classifier that takes one recording and says which of the words was signed. It should work for both people in the data.

Read `AGENTS.md`, `fable/REPORT.md` and `fable/out/PLAN_BEFORE_TEST.md` first. Then follow the steps under "Next" in `AGENTS.md`:

1. **Split.** Start a new run with `tools\fable_run.py`. Choose the test set from `metadata.csv` alone, before you look at any signal or any answer of a model. Hold out whole glove sessions, for both people, that together cover as many words as possible. Every word must keep training recordings from both people. Use sessions recorded after 29 December 2026 if they allow this. Fable's old test sessions (cal_11, cal_20, cal_21) go to training. Tell me which sessions you chose and which words stay untested, then go on.
2. **Choose on the development recordings only**, leaving out one session at a time. Repeat Fable's comparisons. Measure "known person, new session" and "person never seen" for both people. Start from Fable's recipe (133 features, LDA) and keep it unless something else is clearly better.
3. **Write the plan down before the test:** the recipe, the main result and the breakdowns. Include one extra comparison: Fable's old model (`fable/model.joblib`) on the same test recordings, to show what the new recordings brought.
4. **Open the test once.** Change nothing afterwards.
5. **Train the final model on all recordings**, and make `Try Fable model.bat` and `tools\fable_guess.py` use it.

When you are done, give me:
1. The trained model, and a script that takes one recording file and prints the predicted word.
2. The code to repeat the training and the tests.
3. A short report: what you tried, what you chose and why, how you tested it, the results overall, per person and per word, which words get mixed up, and what the weak points are.

The recordings are read only. Do not change `fable/`, and do not use plans, models or results from the `t-edge-gloves` folder. Commit locally, do not push to GitHub.
