"""Step 3 - the one and only evaluation on the test recordings (one per word).

What is computed here was fixed before in out/PLAN_BEFORE_TEST.md.  Every result is the share of test recordings
whose first guess is the right word.  They differ in what the model learned from:
  main         all training recordings
  strict       the same without the recordings of the test recording's own glove session (calibration id)
  new day      the same without every recording, of either person, of the test recording's day
  other person only the recordings of the person who did NOT sign the test recording
  old          fable/model.joblib: Fable's first model, 251 recordings up to 28 December
  extra trees, LDA + extra trees: other models, all training recordings (not chosen, for comparison)

Writes to out/
  test_summary.csv      the results above for groups of test recordings, with 95 % Wilson intervals
  test_predictions.csv  one line per test recording with the answer of every model
  test_errors.csv       the mistakes of the main model
  per_word.csv          one line per word: test and cross-validation on the training recordings (02_dev_experiments.py)
  confusions.csv        which word was named instead of which, and how often
and model_tested.joblib, the model of the main result.
"""
import sys, os, json, warnings, hashlib
import numpy as np, pandas as pd, joblib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common import recipe_features, make_model, RECIPE
from scipy.stats import binomtest
from sklearn.ensemble import ExtraTreesClassifier

warnings.filterwarnings("ignore")
DATA = sys.argv[1] if len(sys.argv) > 1 else "../send_to_Fable"
FABLE = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "..", "..", "fable")
OUT = os.path.join(HERE, "out")


def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


rows = []
def line(model, group, ok):
    k, n = int(np.sum(ok)), len(ok); lo, hi = wilson(k, n)
    rows.append(dict(model=model, group=group, right=k, n=n, accuracy=round(k / n, 3) if n else np.nan, ci95_low=round(lo, 3), ci95_high=round(hi, 3)))


split = pd.read_csv(os.path.join(OUT, "split.csv"), parse_dates=["recorded_at"])
split["day"] = (split.recorded_at - pd.Timedelta(hours=6)).dt.strftime("%Y-%m-%d")       # a day starts at 06:00
dev = split[split.split == "train"].reset_index(drop=True)
test = split[split.split == "test"].reset_index(drop=True)
y = dev.word.values

# ---- checks before any test recording is named
stamp = lambda s: set(s.file.str[-19:-4])
learned_by_fable = pd.read_csv(os.path.join(FABLE, "out", "split.csv"))
old = joblib.load(os.path.join(FABLE, "model.joblib"))
assert old["trained_on"] == "all %d recordings" % len(learned_by_fable) and old["recipe"] == RECIPE
assert not stamp(test) & stamp(learned_by_fable), "Fable's old model learned a test recording"
assert not stamp(test) & stamp(dev)
digest = lambda f: hashlib.md5(open(os.path.join(DATA, f), "rb").read()).hexdigest()
assert not set(map(digest, test.file)) & set(map(digest, dev.file)), "a test recording is also in the training recordings under another name"
print("checked: no test recording was learned by Fable's old model, none is among the training recordings (time stamps and contents)")

Xd = recipe_features(dev.file, DATA); Xt = recipe_features(test.file, DATA)

# ---- main result
model = make_model().fit(Xd, y)
proba = model.predict_proba(Xt); classes = model.classes_
order = np.argsort(-model.decision_function(Xt), axis=1)
for i, c in enumerate(["pred", "pred2", "pred3"]): test[c] = classes[order[:, i]]
test["p_pred"] = proba[np.arange(len(test)), order[:, 0]].round(3)


# ---- the same recipe, learning from less
def named(keep, te):
    """Answers for the test recordings te, learned from the training recordings keep."""
    return make_model().fit(Xd[keep], y[keep]).predict(Xt[te])

for col, by in [("pred_strict", "calibration_id"), ("pred_new_day", "day")]:
    test[col] = ""; test[col.replace("pred", "n_train")] = 0; test[col.replace("pred", "n_train_word")] = 0
    for v in test[by].unique():
        te, keep = (test[by] == v).values, (dev[by] != v).values
        test.loc[te, col] = named(keep, te)
        test.loc[te, col.replace("pred", "n_train")] = int(keep.sum())
        test.loc[te, col.replace("pred", "n_train_word")] = [int((y[keep] == w).sum()) for w in test.word[te]]
assert (test.n_train_word_strict == test.n_train_word_other_sessions).all()                # the same count as from the metadata in step 1
test["pred_other_person"] = ""
for p in test.person.unique():
    te = (test.person == p).values
    test.loc[te, "pred_other_person"] = named((dev.person != p).values, te)

# ---- Fable's old model.  Computed by hand too, because it was saved with a newer scikit-learn.
s, l = old["model"][0], old["model"][-1]
test["pred_old"] = l.classes_[((Xt - s.mean_) / s.scale_ @ l.coef_.T + l.intercept_).argmax(1)]
assert (test.pred_old.values == old["model"].predict(Xt)).all()

# ---- models that were not chosen
et = ExtraTreesClassifier(500, random_state=0, n_jobs=4).fit(Xd, y); pe = et.predict_proba(Xt)
assert (et.classes_ == classes).all()
test["pred_extratrees"] = classes[pe.argmax(1)]; test["pred_lda_plus_et"] = classes[((pe + proba) / 2).argmax(1)]

# ---- groups fixed in the plan
P = {"person_1": (test.person == "person_1").values, "person_2": (test.person == "person_2").values}
ok = {c: (test[c] == test.word).values for c in test.columns if c.startswith("pred") and c not in ("pred2", "pred3")}
test["right"] = ok["pred"]
top3 = np.array([w in (a, b, c) for w, a, b, c in zip(test.word, test.pred, test.pred2, test.pred3)])
n_old = test.word.map(learned_by_fable.word.value_counts()).values
for name, c in [("main", "pred"), ("strict", "pred_strict"), ("new day", "pred_new_day"), ("other person", "pred_other_person"), ("old", "pred_old"),
                ("extra trees", "pred_extratrees"), ("LDA + extra trees", "pred_lda_plus_et")]:
    line(name, "all test recordings", ok[c])
    for p, m in P.items(): line(name, p, ok[c][m])
    if name in ("main", "old"):
        line(name, "words the old model had learned from one recording", ok[c][n_old == 1])
        line(name, "words the old model had learned from 3 to 9 recordings", ok[c][n_old > 1])
    if name == "main": line(name, "right word among the first three guesses", top3)
summary = pd.DataFrame(rows)

b, w = int((ok["pred"] & ~ok["pred_old"]).sum()), int((~ok["pred"] & ok["pred_old"]).sum())
extra = dict(n_train=len(dev), n_test=len(test), right_only_with_new_model=b, right_only_with_old_model=w, sign_test_p=round(binomtest(b, b + w).pvalue, 4) if b + w else 1.0,
             lowest_confidence_when_right=float(test.p_pred[test.right].min()), confidence_when_wrong=[float(v) for v in test.p_pred[~test.right]])

# ---- per word, with the cross-validation on the training recordings
cv = pd.read_csv(os.path.join(OUT, "dev_cv_predictions.csv"))
frac = lambda d, c: "%d/%d" % ((d[c] == d.word).sum(), len(d))
def wrong(d, c): return ", ".join("%s%s" % (v, " x%d" % n if n > 1 else "") for v, n in d[d[c] != d.word][c].value_counts().items())
yes = lambda v: "right" if v else "wrong"
pw = []
for i, t in enumerate(test.itertuples()):
    d = cv[cv.word == t.word]
    pw.append(dict(word=t.word, train_person_1=int((d.person == "person_1").sum()), train_person_2=int((d.person == "person_2").sum()),
                   test_person=t.person, test=yes(t.right), test_named=t.pred, test_strict=yes(ok["pred_strict"][i]), test_new_day=yes(ok["pred_new_day"][i]),
                   test_old_model=yes(ok["pred_old"][i]), cv_new_session=frac(d, "pred_new_session"), cv_new_session_named_instead=wrong(d, "pred_new_session"),
                   cv_never_seen=frac(d, "pred_never_seen"), cv_never_seen_named_instead=wrong(d, "pred_never_seen")))
per_word = pd.DataFrame(pw).sort_values("word")

pairs = {}
for src, d, c in [("test", test, "pred"), ("test_strict", test, "pred_strict"), ("cv_new_session", cv, "pred_new_session"), ("cv_never_seen", cv, "pred_never_seen")]:
    for r in d[d[c] != d.word].itertuples(): pairs.setdefault((r.word, getattr(r, c)), {}).setdefault(src, []).append(r.person[-1])
conf = pd.DataFrame([dict(signed=a, named=b, **{s: len(v.get(s, [])) for s in ["test", "test_strict", "cv_new_session", "cv_never_seen"]}) for (a, b), v in pairs.items()],
                    columns=["signed", "named", "test", "test_strict", "cv_new_session", "cv_never_seen"]).sort_values(["test", "cv_new_session", "cv_never_seen"], ascending=False)

errors = test[~test.right][["word", "pred", "pred2", "pred3", "p_pred", "person", "calibration_id", "n_train_word", "n_train_word_person", "pred_strict", "pred_new_day", "pred_other_person", "pred_old"]]
test.to_csv(os.path.join(OUT, "test_predictions.csv"), index=False)
summary.to_csv(os.path.join(OUT, "test_summary.csv"), index=False)
errors.to_csv(os.path.join(OUT, "test_errors.csv"), index=False)
per_word.to_csv(os.path.join(OUT, "per_word.csv"), index=False)
conf.to_csv(os.path.join(OUT, "confusions.csv"), index=False)
json.dump(extra, open(os.path.join(OUT, "test_extra.json"), "w"), indent=1)
joblib.dump(dict(model=model, recipe=RECIPE, trained_on="training recordings only (%d)" % len(dev), classes=list(classes)), os.path.join(HERE, "model_tested.joblib"))

pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 50); pd.set_option("display.max_colwidth", 80)
print(summary.to_string(index=False))
print("\n", extra)
print("\nmistakes of the main model:\n", errors.to_string(index=False))
print("\nmistakes of the other models:")
for c in ["pred_strict", "pred_new_day", "pred_other_person", "pred_old"]:
    print(" ", c, "|", ", ".join("%s -> %s (%s)" % (r.word, getattr(r, c), r.person[-1]) for r in test[~ok[c]].itertuples()))
print("\nper word:\n", per_word.to_string(index=False))
print("\nconfusions:\n", conf.to_string(index=False))
