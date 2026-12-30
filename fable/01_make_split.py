"""Step 1 - fix the test set BEFORE looking at any sensor signal.

The split is decided from metadata.csv alone (which word, who, which calibration
session).  It holds out WHOLE calibration sessions, so that every test recording
comes from a glove session the model has never seen:

  person_1 : cal_11            (31 recordings, the only person_1 session that
                                contains all 31 frequently recorded words)
  person_2 : cal_20 + cal_21   (37 recordings, the whole 28 December session,
                                contains all 36 words person_2 ever signed)

Everything else is the development set ("dev").  All exploration, feature design,
model comparison and tuning use dev only.  The test set is read once, by
04_final_test.py.

The calibration id is used here only to define the split.  It is never a model input.
"""
import sys, os
import pandas as pd

DATA = sys.argv[1] if len(sys.argv) > 1 else "../send_to_Fable"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
TEST_CALS = {"cal_11", "cal_20", "cal_21"}

m = pd.read_csv(os.path.join(DATA, "metadata.csv"))
m["split"] = m.calibration_id.map(lambda c: "test" if c in TEST_CALS else "dev")

dev_words = m[m.split == "dev"].word.value_counts()
m["n_dev_same_word"] = m.word.map(dev_words).fillna(0).astype(int)
dev_p = m[m.split == "dev"].groupby(["word", "person"]).size()
m["n_dev_same_word_same_person"] = [int(dev_p.get((w, p), 0)) for w, p in zip(m.word, m.person)]
m.to_csv(os.path.join(OUT, "split.csv"), index=False)

print(m.groupby(["split", "person"]).size().unstack(fill_value=0))
t = m[m.split == "test"]
print("test recordings:", len(t), "| test words:", t.word.nunique())
print("test recordings whose word is absent from dev:", int((t.n_dev_same_word == 0).sum()))
print("test recordings (by person) whose word was never recorded by the same person in dev:")
print(t[t.n_dev_same_word_same_person == 0].groupby("person").word.apply(lambda s: sorted(s)).to_string())
allw = set(m.word); tw = set(t.word)
print("words with NO test recording (%d):" % len(allw - tw), sorted(allw - tw))
