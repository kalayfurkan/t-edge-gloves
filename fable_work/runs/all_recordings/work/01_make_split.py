"""Step 1 - fix the test set BEFORE looking at any sensor signal.

The split is decided from metadata.csv alone (which word, who, when, which glove session).
Rule (Fuat, 30 December 2026): every word has exactly one test recording, the last one recorded
before midnight at the end of 30 December 2026 (time stamp earlier than 20261231_000000), whoever
signed it.  Every other recording is for training ("train"), also the recordings of the test
sessions Fable held out the first time, and anything recorded later.

Session = calibration id: the recordings made with the same calibration of the glove.
All exploration, comparison and tuning use the training recordings only.  The test recordings are
read after that, by 03_final_test.py.  Person, date and session are never model inputs.

Writes  out/split.csv            all recordings, with the column "split" (train / test)
        out/test_recordings.csv  the test recordings only
Columns that describe a recording by the training recordings around it (it never counts itself):
  n_train_word                 training recordings of the same word
  n_train_word_person          ... by the same person
  n_train_word_session         ... in the same session
  n_train_word_other_sessions  ... in all other sessions (what the strict test can learn this word from)
  n_train_session              training recordings of any word in the same session
"""
import sys, os
import pandas as pd

DATA = sys.argv[1] if len(sys.argv) > 1 else "../send_to_Fable"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
MIDNIGHT = pd.Timestamp("2026-12-31 00:00:00")

m = pd.read_csv(os.path.join(DATA, "metadata.csv"), parse_dates=["recorded_at"])
assert (m.file.str[-19:-4] == m.recorded_at.dt.strftime("%Y%m%d_%H%M%S")).all()      # recorded_at is the time stamp of the file name
assert not m.recorded_at.duplicated().any()                                          # so "the last one" is always one recording

before = m[m.recorded_at < MIDNIGHT]
m["split"] = "train"
m.loc[before.groupby("word").recorded_at.idxmax(), "split"] = "test"
assert (m[m.split == "test"].word.value_counts() == 1).all() and set(m[m.split == "test"].word) == set(m.word)

train = (m.split == "train").values
n = {"n_train_word": ["word"], "n_train_word_person": ["word", "person"], "n_train_word_session": ["word", "calibration_id"],
     "n_train_session": ["calibration_id"]}
for col, by in n.items():
    m[col] = pd.Series(train, index=m.index).groupby([m[b] for b in by]).transform("sum").astype(int) - train
m["n_train_word_other_sessions"] = m.n_train_word - m.n_train_word_session
m.to_csv(os.path.join(OUT, "split.csv"), index=False)

t = m[m.split == "test"]
t.drop(columns="split").to_csv(os.path.join(OUT, "test_recordings.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
print(m.groupby(["split", "person"]).size().unstack(fill_value=0))
print("recordings after midnight:", int((m.recorded_at >= MIDNIGHT).sum()))
print("\ntest recordings (%d), oldest first:" % len(t))
print(t.sort_values("recorded_at").drop(columns=["file", "split", "samples"]).to_string(index=False))
