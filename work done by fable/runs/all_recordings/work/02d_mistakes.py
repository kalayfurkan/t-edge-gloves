"""Step 2d - where do the recipe's mistakes on the TRAINING recordings sit?  Information for the report; nothing is chosen from it.

Reads out/dev_cv_predictions.csv (02_dev_experiments.py C: every training recording named once per measure by a model that did not learn it) and
out/data_facts.csv (01b_data_facts.py).  Then compares with fable/model.joblib, Fable's first model, on the training recordings that are newer than it.
"""
import os, sys, warnings
import joblib
import pandas as pd
from scipy.stats import binomtest, fisher_exact
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common import recipe_features, make_model, RECIPE

warnings.filterwarnings("ignore")
DATA = sys.argv[1] if len(sys.argv) > 1 else "../send_to_Fable"
FABLE = os.path.join(HERE, "..", "..", "..", "fable")
OUT = os.path.join(HERE, "out")
d = pd.read_csv(os.path.join(OUT, "dev_cv_predictions.csv"))
d = d.merge(pd.read_csv(os.path.join(OUT, "data_facts.csv"), dtype={"sgam": str})[["file", "sgam"]], on="file", validate="one_to_one")
d["calibrated"] = d.sgam.str.zfill(4) == "3333"
names = {"new_session": "known person, new session", "new_day": "known person, new day", "never_seen": "person never seen"}

for m, text in names.items():
    d["ok"] = d["pred_" + m] == d.word
    print("== %s: %d of %d right" % (text, d.ok.sum(), len(d)))
    for p, e in d.groupby("person"):
        w = e.groupby("word").ok.agg(["sum", "count"]); bad = w[w["sum"] < w["count"]]
        print("  %s: %d of %d right; %d of %d words without a mistake; the others:" % (p, e.ok.sum(), len(e), len(w) - len(bad), len(w)),
              ", ".join("%s %d/%d" % (k, r["sum"], r["count"]) for k, r in bad.iterrows()))
    c = d.groupby("calibrated").ok.agg(["sum", "count"])
    print("  motion sensor fully calibrated at the start (sgam 3333): %d/%d right; not: %d/%d; Fisher's exact test p = %.2f"
          % (*c.loc[True], *c.loc[False], fisher_exact(pd.crosstab(d.calibrated, d.ok))[1]))
    e = d[~d.ok].groupby(["word", "pred_" + m]).person.agg(lambda s: "person " + "+".join(sorted({x[-1] for x in s}))).to_frame("who")
    e["times"] = d[~d.ok].groupby(["word", "pred_" + m]).size()
    print("  signed -> named:", "; ".join("%s -> %s x%d (%s)" % (*k, r.times, r.who) for k, r in e.sort_values("times", ascending=False).iterrows()), "\n")

# Does the model's own confidence (the probability it gives to its first guess) show when it is wrong?  Known person, new session.
X = recipe_features(d.file, DATA); conf = pd.Series(0.0, index=d.index)
for c in d.calibration_id.unique():
    te = (d.calibration_id == c).values; m = make_model().fit(X[~te], d.word[~te]); conf[te] = m.predict_proba(X[te]).max(1)
    assert (m.predict(X[te]) == d.pred_new_session[te]).all()
wrong = d.pred_new_session != d.word
print("== confidence in the first guess, known person, new session")
print("  0.99 or higher: %d of %d right answers and %d of %d wrong answers; lowest: right %.2f, wrong %.2f\n"
      % ((conf[~wrong] >= .99).sum(), (~wrong).sum(), (conf[wrong] >= .99).sum(), wrong.sum(), conf[~wrong].min(), conf[wrong].min()))

# What the new recordings brought: Fable's first model on the training recordings it never learned, against the recipe with the recordings there are now
learned = pd.read_csv(os.path.join(FABLE, "out", "split.csv"))
old = joblib.load(os.path.join(FABLE, "model.joblib")); assert old["recipe"] == RECIPE
n = d[~d.file.str[-19:-4].isin(learned.file.str[-19:-4])].copy()
n["old"] = old["model"].predict(recipe_features(n.file, DATA)) == n.word
n["one"] = n.word.map(learned.word.value_counts()) == 1
print("== the %d training recordings newer than Fable's first model (%s to %s)" % (len(n), n.calibration_id.min(), n.calibration_id.max()))
for m in ["new_session", "new_day"]:
    n["now"] = n["pred_" + m] == n.word
    b, w = int((n.now & ~n.old).sum()), int((n.old & ~n.now).sum())
    print("  Fable's first model %d right, now (%s) %d right of %d; right only now %d, right only with the first model %d, exact sign test p = %.2g"
          % (n.old.sum(), names[m], n.now.sum(), len(n), b, w, binomtest(b, b + w).pvalue if b + w else 1))
    for text, g in [("person_1", n[n.person == "person_1"]), ("person_2", n[n.person == "person_2"]), ("14 words the first model knew from one recording", n[n.one]), ("the other 36 words", n[~n.one])]:
        print("    %s: first model %d, now %d of %d" % (text, g.old.sum(), g.now.sum(), len(g)))
