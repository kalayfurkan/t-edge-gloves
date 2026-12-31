# The models

Nine models that read one recording and say which word was signed. One command trains and tests all of them on the same recordings, as many times as you
want.

```powershell
python models\run.py 4      # 4 new rounds
python models\run.py        # finishes what was interrupted, shows the results
```

A round takes about 5 seconds, the very first one longer. The scores are in [results/summary.md](results/summary.md), every single answer is in `results/answers.csv`.

## What one round does

1. **Split.** One test recording per word, picked at random among those that were never a test before. All other recordings are training.
2. **Clean.** New recordings are cleaned, all others are read from the saved files.
3. **Train.** Every model learns from scratch from the training recordings. Nothing is kept from earlier rounds.
4. **Test.** Every model names the word of every test recording. It gets only the cleaned readings: no word, no person, no file name. They are opened after
   the training.
5. **Log.** Every answer is saved, with the model's score for every word.

## The folders

| Folder | Model | Clean-up |
|---|---|---|
| `1_fused_dtw` | Fused DTW | `points_50` |
| `2_dtw_and_convolution` | DTW and convolution, averaged | `points_50` |
| `3_dtw_0_1` | DTW, finger values limited to 0-1 | `points_50` |
| `4_convolution` | Convolution | `points_50` |
| `5_trees` | Trees | `points_50` |
| `6_first_dtw` | The recorder's first DTW | `first_dtw_100` |
| `7_fable` | Fable's model | `fable` |
| `8_astra_fuse_r` | Astra Fuse-R ("Fuse-R int16 + Relative16") | `astra` |
| `9_astra_dba_scale` | Astra DBA-Scale ("DBA-Scale + Joint") | `astra` |
| `cleaned` | the four clean-ups and the cleaned recordings | |
| `results` | the log | |
| `system` | split, cleaning, running and logging | |

A model folder holds everything of that model: `model.py` and `notes.md`. No model uses the code of another one. The code was copied from `tools/word_lab`,
`fable_work` and `astra_work`. Checked on two splits: all answers are the same as with the original code. The originals are not touched by a change
here. The recorder's live guess uses `8_astra_fuse_r` and `cleaned/astra` directly (`tools/live_model.py`), so a change there changes the recorder too.

## Test recordings

- Every word has exactly one test recording in every round.
- A recording that was a test once is never a test again. It goes back to training.
- Round 1 is the split everything was tested on before: each word's last recording before midnight at the end of 30 December 2026.
- The random pick depends only on the round, the word and the word's unused recordings. It cannot be repeated until the result looks good, and new
  recordings of one word change nothing for the other words.
- A recording is recognised by its readings, not by its name. After a correction in the recorder (another word or person) it still counts as used.
- `results/test_history.csv` lists every test recording there ever was. Deleting a round's folder does not free its recordings.
- When a word has no unused recording left, the rounds stop and the word is named. `--go-on` continues: such a word is then learned but not tested.

## New recordings

Nothing has to be done. The recorder cleans a new recording right after it is saved, and `run.py` does it at the start as well. The next round uses it, also
when it is a new word or a new person. Earlier rounds do not change.

- A word with only one recording is learned but not tested.
- A recording that cannot be used (no calibration, damaged file, a copy of another one) is left out for all models, and the reason is shown.
- A clean-up sees one recording at a time: its readings and its own calibration. Whatever is learned from many recordings belongs to the training.

## The log

| File in `results` | What it holds |
|---|---|
| `summary.md` | right answers per model and round, and which recordings were misread as what |
| `answers.csv` | one line per answer: round, model, recording, word, person, answer, right (1 or 0), second and third choice, place of the right word, how sure the model was |
| `round_02/split.json` | the test and training recordings of round 2 |
| `round_02/5_trees.json` | all answers of one model in round 2, with its score for every word, training time and package versions |
| `test_history.csv` | every recording that was ever a test, and in which round |

`sure` and the scores have another scale in every model: compare them only within one model.

**Start all over**, for example after a correction: delete the folder `models\results` and run the rounds again. With the same recordings they get the same
test recordings as before.

## Your own lists

```powershell
python models\run.py --split my_lists.json
python models\run.py --split my_lists.json --models 5 7
```

`my_lists.json`: `{"train": ["milk/milk_fuat_20261229_113933", ...], "test": ["dog/dog_furkan_20261229_223311", ...]}`. The answers go into the folder
`my_lists_results` next to the file. The rounds and the list of used test recordings do not change.

## Add a model

Make a folder `10_name` with a `model.py`:

```python
NAME = "My model"
CLEANED = "points_50"            # a folder in models/cleaned

def train(r):                    # r["word"], r["who"], r["cal_time"], r["stamp"] and the arrays of the clean-up, one row per training recording
    ...
    return model

def test(model, r):              # r: only the arrays of the clean-up, one row per test recording
    ...
    return words, scores         # scores[recording, word], higher = more likely. Optional third: how sure it is, one number per recording
```

The next `python models\run.py` also runs it on all earlier rounds, with the same lists. A new clean-up is a folder in `cleaned` with a `clean.py`: see the four
that are there.

**Changing a model.** Old answers stay, and `run.py` says which rounds were run with the old code. Delete the model's `.json` in these round folders and
it runs there again.

## Needs

numpy and pandas for the clean-ups, scipy, numba and scikit-learn for the models, and the C++ compiler `g++` for models 8 and 9. When a model cannot run, it says
why, the others go on, and the next run tries it again.
