"""Step 2d - where do the recipe's mistakes on the TRAINING recordings sit?  Information for the report; nothing is chosen from it.

Reads out/dev_cv_predictions.csv (02_dev_experiments.py C: every training recording named once per measure by a model that did not learn it) and
out/data_facts.csv (01b_data_facts.py).
"""
import os
import pandas as pd
from scipy.stats import fisher_exact

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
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
