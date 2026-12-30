"""Step 2 - compare features and models.  Uses the TRAINING recordings only.

Two measures, each for both people:
  new_session  leave one glove session (calibration id) out at a time.  The model learns from all other
               sessions of both people and names the recordings of the left-out one
               -> "known person, new session"
  never_seen   the model learns from the other person's recordings only -> "person never seen"
Every training recording is therefore named once per measure, by a model that did not learn it.

What is compared is Fable's list (stages A, B, C).  Differences from Fable's script: both people instead of
one per measure; stage A expresses the finger bend as in the recipe ("ratio"), so that each line of stage A
differs from the recipe in its features or its model only; the folds run in parallel.

Rule for changing Fable's recipe, written down before the first run of this script.  An alternative
replaces the recipe only if both hold:
  1. known person, new session: it names at least as many recordings right as the recipe;
  2. over both measures together it is right more often, and this is more than luck.  Each recording gets
     0, 1 or 2 points (named right in how many of the two measures).  Of the recordings on which the
     alternative and the recipe have different points, "better" counts those where the alternative has more,
     "worse" those where it has fewer.  The exact sign test on these two counts must give p < 0.05 / number of
     alternatives compared (with many alternatives, the best one looks good by luck alone).
If several alternatives pass, the one with the most right for "known person, new session" is taken, then the one
with the most right over both measures.
"""
import sys, os, warnings
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")       # the folds run in parallel, not the arithmetic
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.stats import binomtest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import block_table, sequence, make_model, FLEX, RECIPE

warnings.filterwarnings("ignore")
DATA = sys.argv[1] if len(sys.argv) > 1 else "../send_to_Fable"
STAGES = sys.argv[2:] or ["A", "B", "C"]
OUT = os.path.join(HERE, "out")
WORKERS = 5 if {"A", "B"} & set(STAGES) else 1          # processes; A+B, C and 02b run side by side: 7 together

split = pd.read_csv(os.path.join(OUT, "split.csv"), parse_dates=["recorded_at"])
dev = split[split.split == "train"].reset_index(drop=True)
y = dev.word.values
who = dev.person.values
cal = dev.calibration_id.values
day = (dev.recorded_at - pd.Timedelta(hours=6)).dt.strftime("%Y-%m-%d").values     # a day starts at 06:00: sessions run past midnight
MEASURES = ["new_session", "never_seen"]
FOLDS = [(cal != c, cal == c, 0) for c in np.unique(cal)] + [(who != p, who == p, 1) for p in np.unique(who)]
assert all(set(y[te]) <= set(y[tr]) for tr, te, _ in FOLDS)                         # every left-out word can be named


def evaluate(mk, X, y, folds, rows=2):
    """Names of the left-out recordings, (measure, recording)."""
    warnings.filterwarnings("ignore")
    pred = np.empty((rows, len(y)), dtype=object)
    for tr, te, i in folds:
        pred[i, te] = mk().fit(X[tr], y[tr]).predict(X[te])
    return pred


def score(pred, base):
    ok = pred == y
    r = {"%s_%s" % (p.replace("person_", "p"), m): round(ok[i, who == p].mean(), 3) for i, m in enumerate(MEASURES) for p in np.unique(who)}
    r.update({"right_" + m: int(ok[i].sum()) for i, m in enumerate(MEASURES)})
    points, points0 = ok.sum(0), (base == y).sum(0)
    b, w = int((points > points0).sum()), int((points < points0).sum())
    r.update(better=b, worse=w, p_value=binomtest(b, b + w).pvalue if b + w else 1.0)
    return r


MODELS = {
    "logreg_C1":  lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)),
    "logreg_C0.1": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)),
    "logreg_C10": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=10.0, max_iter=3000)),
    "lda_shrink": lambda: make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
    "knn1":       lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(1)),
    "svm_rbf_C10": lambda: make_pipeline(StandardScaler(), SVC(C=10, gamma="scale")),
    "svm_lin_C0.1": lambda: make_pipeline(StandardScaler(), SVC(C=0.1, kernel="linear")),
    "extratrees": lambda: ExtraTreesClassifier(500, random_state=0),
    "randforest": lambda: RandomForestClassifier(500, random_state=0),
}

FEATURE_SETS = {
    "end pose only (flex+tilt)":            ["end_flex", "end_up"],
    "end pose + heading":                   ["end_flex", "end_up", "end_head"],
    "flex trajectory only":                 ["traj_flex"],
    "tilt trajectory only":                 ["traj_up"],
    "flex+tilt trajectory":                 ["traj_flex", "traj_up"],
    "flex+tilt+heading trajectory":         ["traj_flex", "traj_up", "traj_head"],
    "flex+tilt traj + gyro traj":           ["traj_flex", "traj_up", "traj_gyr"],
    "flex+tilt traj + acc traj":            ["traj_flex", "traj_up", "traj_acc"],
    "flex+tilt traj + world acc traj":      ["traj_flex", "traj_up", "traj_accw"],
    "flex+tilt traj + movement stats":      ["traj_flex", "traj_up", "stat_dyn"],
    "flex+tilt traj + stats + duration":    ["traj_flex", "traj_up", "stat_dyn", "dur"],
    "flex+tilt traj + all stats":           ["traj_flex", "traj_up", "stat_flex", "stat_up", "stat_dyn"],
    "flex+tilt+heading traj + stats":       ["traj_flex", "traj_up", "traj_head", "stat_dyn"],
    "flex+tilt+gyro traj + stats":          ["traj_flex", "traj_up", "traj_gyr", "stat_dyn"],
    "summary stats only":                   ["stat_flex", "stat_up", "stat_dyn"],
    "everything":                           ["end_flex", "end_up", "end_head", "traj_flex", "traj_up", "traj_head", "traj_gyr",
                                             "traj_acc", "traj_accw", "stat_flex", "stat_up", "stat_dyn", "dur"],
}


def cat(T, blocks):
    return np.hstack([T[b] for b in blocks])


class Ensemble:
    """Average of the class probabilities of several models."""
    def __init__(self, makers): self.makers = makers
    def fit(self, X, y):
        self.models = [m().fit(X, y) for m in self.makers]; self.classes_ = self.models[0].classes_; return self
    def predict_proba(self, X): return np.mean([m.predict_proba(X) for m in self.models], axis=0)
    def predict(self, X): return self.classes_[self.predict_proba(X).argmax(1)]


def lda(shrink="auto"):
    return lambda: make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage=shrink))


def et(seed=0, n=500):
    return lambda: ExtraTreesClassifier(n, random_state=seed)


def dtw_all(a, B, band=6):
    """DTW distance from one sequence a (n,c) to every sequence in B (m,n,c)."""
    n = a.shape[0]; m = B.shape[0]
    cost = ((a[None, :, None, :] - B[:, None, :, :]) ** 2).sum(-1)      # (m, n, n)
    D = np.full((m, n + 1, n + 1), np.inf); D[:, 0, 0] = 0
    for i in range(1, n + 1):
        for j in range(max(1, i - band), min(n, i + band) + 1):
            D[:, i, j] = cost[:, i - 1, j - 1] + np.minimum(np.minimum(D[:, i - 1, j], D[:, i, j - 1]), D[:, i - 1, j - 1])
    return D[:, n, n]


def run(jobs, rows):
    """jobs: [(labels for the table, model maker, X)] -> appends one row each, in this order."""
    cost = {"randforest": 0, "extratrees": 1}                            # the slow ones first, so that no process waits at the end
    order = sorted(range(len(jobs)), key=lambda i: min([v for k, v in cost.items() if k in jobs[i][0]["model"]], default=2))
    done = {}
    for i, pred in zip(order, Parallel(n_jobs=WORKERS, batch_size=1, return_as="generator")(
            delayed(evaluate)(jobs[i][1], jobs[i][2], y, FOLDS) for i in order)):
        done[i] = dict(score(pred, BASE), **jobs[i][0], n_features=jobs[i][2].shape[1])
        print(done[i], flush=True)
    rows += [done[i] for i in range(len(jobs))]


def stage_A(rows):
    """Feature sets x model families (finger bend as in the recipe, 8 time slices)."""
    T = block_table(dev.file, DATA, k=8, flex_mode="ratio")
    run([(dict(stage="A", features=fs, model=mn, flex_mode="ratio", k=8), mk, cat(T, blocks))
         for fs, blocks in FEATURE_SETS.items() for mn, mk in MODELS.items()], rows)


def stage_B(rows):
    """Does the way the flex signal is expressed, or the number of time slices, matter?"""
    jobs = []
    for flex_mode in ["logr", "delta", "ratio"]:
        for k in [4, 8, 12]:
            T = block_table(dev.file, DATA, k=k, flex_mode=flex_mode)
            jobs += [(dict(stage="B", features=fs, model=mn, flex_mode=flex_mode, k=k), MODELS[mn], cat(T, FEATURE_SETS[fs]))
                     for fs in ["flex+tilt trajectory", "flex+tilt traj + movement stats", "flex+tilt+heading traj + stats"]
                     for mn in ["logreg_C1", "lda_shrink", "extratrees", "svm_rbf_C10"]]
    run(jobs, rows)


def stage_C(rows):
    """Refinements around the recipe."""
    base = RECIPE["blocks"]
    T = block_table(dev.file, DATA, k=8, flex_mode="ratio")
    X = cat(T, base)
    jobs = []
    def add(name, feats, mk, Xm): jobs.append((dict(stage="C", features=feats, model=name, flex_mode="ratio", k=8), mk, Xm))
    add("lda_shrink", "base", lda(), X)
    for sh in [0.05, 0.2, 0.5]: add("lda_shrink=%s" % sh, "base", lda(sh), X)
    for seed in [0, 1, 2]: add("extratrees seed %d" % seed, "base", et(seed), X)
    for seed in [0, 1, 2]: add("lda+extratrees seed %d" % seed, "base", lambda seed=seed: Ensemble([lda(), et(seed)]), X)
    # extra blocks
    for extra in [["end_flex", "end_up", "end_head"], ["dur"], ["traj_gyr"], ["stat_flex", "stat_up"]]:
        Xe = cat(T, base + extra)
        add("lda_shrink", "base + " + "+".join(extra), lda(), Xe)
        add("lda+extratrees seed 0", "base + " + "+".join(extra), lambda: Ensemble([lda(), et(0)]), Xe)
    # flex scaled with the calibration's open-hand-to-fist range instead of the recording's own start level
    c = pd.read_csv(os.path.join(DATA, "calibrations.csv"))
    med = c.groupby(["calibration_id", "pose"])[FLEX].median()
    rng = np.array([(med.loc[(i, "open_hand")] - med.loc[(i, "fist")]).values for i in dev.calibration_id])
    Xc = cat(block_table(dev.file, DATA, k=8, flex_mode="calrange", flex_ranges=rng), base)
    add("lda_shrink", "base, flex / calibration range", lda(), Xc)
    add("lda+extratrees seed 0", "base, flex / calibration range", lambda: Ensemble([lda(), et(0)]), Xc)
    run(jobs, rows)
    # nearest neighbour with dynamic time warping on the raw trajectories
    S = np.stack([sequence(os.path.join(DATA, f)) for f in dev.file])
    pred = np.empty((2, len(y)), dtype=object)
    for tr, te, i in FOLDS:
        mu = S[tr].reshape(-1, S.shape[2]).mean(0); sd = S[tr].reshape(-1, S.shape[2]).std(0)
        Z = (S - mu) / sd
        for j in np.where(te)[0]: pred[i, j] = y[tr][np.argmin(dtw_all(Z[j], Z[tr]))]
    rows.append(dict(score(pred, BASE), stage="C", features="raw trajectories (flex, tilt, heading), 40 points", model="DTW nearest neighbour",
                     flex_mode="ratio", k=40, n_features=S.shape[1] * S.shape[2]))
    print(rows[-1], flush=True)


def recipe_details():
    """The recipe itself: names per recording, a stricter measure (nothing from the same day learned), and shuffled labels."""
    d = dev.assign(pred_new_session=BASE[0], pred_never_seen=BASE[1])
    by_day = [(day != x, day == x, 0) for x in np.unique(day)]
    d["day"] = day
    d["pred_new_day"] = evaluate(make_model, X0, y, by_day, rows=1)[0]
    d["word_left_new_day"] = [int(((day != a) & (y == w)).sum()) for a, w in zip(day, y)]
    d.to_csv(os.path.join(OUT, "dev_cv_predictions.csv"), index=False)
    rows = [dict(measure=m, person=p, right=int(ok[who == p].sum()), n=int((who == p).sum()), accuracy=round(ok[who == p].mean(), 3))
            for m, ok in [("new_session", BASE[0] == y), ("never_seen", BASE[1] == y), ("new_day", d.pred_new_day.values == y)] for p in np.unique(who)]
    for seed in range(5):                                                 # labels shuffled at random: must fall to guessing level, else something leaks
        ys = np.random.default_rng(seed).permutation(y)
        ok = evaluate(make_model, X0, ys, FOLDS) == ys
        rows += [dict(measure="%s, labels shuffled (seed %d)" % (m, seed), person="both", right=int(ok[i].sum()), n=len(y), accuracy=round(ok[i].mean(), 3))
                 for i, m in enumerate(MEASURES)]
    r = pd.DataFrame(rows); r.to_csv(os.path.join(OUT, "dev_recipe.csv"), index=False)
    print(r.to_string(index=False), flush=True)


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_colwidth", 60)
    X0 = cat(block_table(dev.file, DATA, k=RECIPE["k"], flex_mode=RECIPE["flex_mode"]), RECIPE["blocks"])
    BASE = evaluate(make_model, X0, y, FOLDS)                             # the recipe's names: what the others are compared with
    COLS = ["p1_new_session", "p2_new_session", "p1_never_seen", "p2_never_seen"]
    if "A" in STAGES or "B" in STAGES:
        rows = []
        if "A" in STAGES: stage_A(rows)
        if "B" in STAGES: stage_B(rows)
        R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "dev_experiments_AB.csv"), index=False)
        A = R[R.stage == "A"]
        for c in COLS if len(A) else []:
            print("\nA. %s (rows: features, columns: model)" % c)
            print(A.pivot(index="features", columns="model", values=c).loc[list(FEATURE_SETS)].to_string())
        B = R[R.stage == "B"]
        if len(B):
            print("\nB. preprocessing variants (recordings named right, both measures together, of %d)" % (2 * len(y)))
            print(B.assign(right=B.right_new_session + B.right_never_seen).pivot_table(index=["features", "model"], columns=["flex_mode", "k"], values="right").to_string())
    if "C" in STAGES:
        recipe_details()
        rows = []; stage_C(rows)
        R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "dev_experiments_C.csv"), index=False)
        print(R[["features", "model", "n_features"] + COLS + ["better", "worse", "p_value"]].to_string())
