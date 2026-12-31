"""Step 3 - the one and only evaluation on the held-out test sessions.

Trains the frozen recipe on the development recordings and predicts the 68 test
recordings.  Writes predictions, tables and the tested model to out/.
"""
import sys, os, json, warnings
import numpy as np, pandas as pd, joblib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common import recipe_features, make_model, RECIPE
from sklearn.ensemble import ExtraTreesClassifier

warnings.filterwarnings("ignore")
DATA = sys.argv[1] if len(sys.argv) > 1 else "../send_to_Fable"
OUT = os.path.join(HERE, "out")


def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def line(name, ok):
    k, n = int(ok.sum()), len(ok); lo, hi = wilson(k, n)
    return dict(group=name, correct=k, n=n, accuracy=round(k / n, 3) if n else np.nan, ci95_low=round(lo, 3), ci95_high=round(hi, 3))


split = pd.read_csv(os.path.join(OUT, "split.csv"), parse_dates=["recorded_at"])
dev = split[split.split == "dev"].reset_index(drop=True)
test = split[split.split == "test"].reset_index(drop=True)
Xd = recipe_features(dev.file, DATA); Xt = recipe_features(test.file, DATA)

model = make_model().fit(Xd, dev.word.values)
proba = model.predict_proba(Xt); classes = model.classes_
order = np.argsort(-proba, axis=1)
test["pred"] = classes[order[:, 0]]
test["pred2"] = classes[order[:, 1]]; test["pred3"] = classes[order[:, 2]]
test["p_pred"] = proba[np.arange(len(test)), order[:, 0]].round(3)
test["correct"] = test.pred == test.word
test["in_top3"] = [w in classes[o[:3]] for w, o in zip(test.word, order)]

# context of each test recording (for the pre-planned breakdowns; none of this is a model input)
dev_days = dev.assign(day=dev.recorded_at.dt.date).groupby(["word", "person"]).day.agg(set)
def same_person_dev_days(r): return dev_days.get((r.word, r.person), set())
test["same_day_dev_recording"] = [r.recorded_at.date() in same_person_dev_days(r) for r in test.itertuples()]

rows = [line("all test recordings", test.correct.values)]
p1 = test.person == "person_1"; p2 = ~p1
rows += [line("person_1 (new session)", test.correct[p1].values),
         line("  person_1, word only seen on other days", test.correct[p1 & ~test.same_day_dev_recording].values),
         line("  person_1, word also recorded the same evening", test.correct[p1 & test.same_day_dev_recording].values),
         line("person_2 (new session, 2 days after their dev session)", test.correct[p2].values),
         line("  person_2, word seen once from person_2 in dev", test.correct[p2 & (test.n_dev_same_word_same_person > 0)].values),
         line("  person_2, word seen only from person_1 in dev", test.correct[p2 & (test.n_dev_same_word_same_person == 0)].values),
         line("top-3 contains the right word, all", test.in_top3.values),
         line("top-3, person_1", test.in_top3[p1].values), line("top-3, person_2", test.in_top3[p2].values)]

# secondary 3: person transfer
m1 = make_model().fit(Xd[(dev.person == "person_1").values], dev.word[dev.person == "person_1"].values)
test["pred_trained_on_person_1_only"] = m1.predict(Xt)
rows.append(line("person transfer: trained on person_1 dev only -> person_2 test", (test.pred_trained_on_person_1_only == test.word)[p2].values))
# secondary 4: models that were not chosen
et = ExtraTreesClassifier(500, random_state=0, n_jobs=2).fit(Xd, dev.word.values)
pe = et.predict_proba(Xt)
assert (et.classes_ == classes).all()
test["pred_extratrees"] = classes[pe.argmax(1)]; test["pred_lda_plus_et"] = classes[((pe + proba) / 2).argmax(1)]
rows += [line("NOT CHOSEN: extra trees, all", (test.pred_extratrees == test.word).values),
         line("NOT CHOSEN: extra trees, person_1", (test.pred_extratrees == test.word)[p1].values),
         line("NOT CHOSEN: extra trees, person_2", (test.pred_extratrees == test.word)[p2].values),
         line("NOT CHOSEN: LDA + extra trees average, all", (test.pred_lda_plus_et == test.word).values),
         line("NOT CHOSEN: LDA + extra trees average, person_1", (test.pred_lda_plus_et == test.word)[p1].values),
         line("NOT CHOSEN: LDA + extra trees average, person_2", (test.pred_lda_plus_et == test.word)[p2].values)]
summary = pd.DataFrame(rows)

# per word
all_words = sorted(split.word.unique())
pw = []
for w in all_words:
    t = test[test.word == w]
    pw.append(dict(word=w, recordings_total=int((split.word == w).sum()),
                   dev_person_1=int(((dev.word == w) & (dev.person == "person_1")).sum()),
                   dev_person_2=int(((dev.word == w) & (dev.person == "person_2")).sum()),
                   test_person_1="%d/%d" % (t.correct[t.person == "person_1"].sum(), (t.person == "person_1").sum()) if (t.person == "person_1").any() else "-",
                   test_person_2="%d/%d" % (t.correct[t.person == "person_2"].sum(), (t.person == "person_2").sum()) if (t.person == "person_2").any() else "-",
                   test_correct=int(t.correct.sum()), test_n=len(t),
                   mistaken_for=", ".join("%s (%s)" % (r.pred, r.person[-1]) for r in t[~t.correct].itertuples()),
                   times_wrongly_predicted=int(((test.pred == w) & (test.word != w)).sum())))
per_word = pd.DataFrame(pw)

errors = test[~test.correct][["word", "pred", "pred2", "pred3", "p_pred", "person", "calibration_id", "n_dev_same_word", "n_dev_same_word_same_person", "in_top3"]]
singles = sorted(per_word[per_word.recordings_total == 1].word)
n_to_single = int(test.pred.isin(singles).sum())

test.drop(columns=["recorded_at"]).to_csv(os.path.join(OUT, "test_predictions.csv"), index=False)
summary.to_csv(os.path.join(OUT, "test_summary.csv"), index=False)
per_word.to_csv(os.path.join(OUT, "test_per_word.csv"), index=False)
errors.to_csv(os.path.join(OUT, "test_errors.csv"), index=False)
joblib.dump(dict(model=model, recipe=RECIPE, trained_on="development recordings only (183)", classes=list(classes)),
            os.path.join(HERE, "model_tested.joblib"))
json.dump(dict(test_predicted_as_single_recording_word=n_to_single, n_test=len(test)), open(os.path.join(OUT, "test_extra.json"), "w"))

pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_colwidth", 80)
print(summary.to_string(index=False))
print("\nerrors:\n", errors.to_string(index=False))
print("\ntest recordings predicted as a single-recording word:", n_to_single)
print("\nper word:\n", per_word.to_string(index=False))
