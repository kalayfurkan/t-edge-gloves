"""Step 2 - compare features and models.  Uses the DEVELOPMENT recordings only.

Validation inside dev: leave one calibration session out.  For each session, a model
is trained on all other dev sessions and predicts the recordings of the left-out one.
  * person_1 sessions -> "new session of a known person"
  * person_2's dev recordings (cal_18 + cal_19, left out together) -> the model has
    then seen person_2 never at all, i.e. "new person"
A left-out recording is scored only if its word still has at least one training
recording in that fold (the 14 single-recording words can never be scored).
"""
import sys, os, warnings
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import block_table, sequence, FLEX

warnings.filterwarnings("ignore")
DATA = sys.argv[1] if len(sys.argv) > 1 else "../send_to_Fable"
STAGES = sys.argv[2:] or ["A", "B", "C"]
OUT = os.path.join(HERE, "out")

split = pd.read_csv(os.path.join(OUT, "split.csv"))
dev = split[split.split == "dev"].reset_index(drop=True)
y = dev.word.values
groups = np.where(dev.person == "person_2", "person_2_dev", dev.calibration_id)   # validation groups only
is_p1 = (dev.person == "person_1").values


def loso(make_model, X):
    """Leave-one-session-out predictions.  Returns (pred, scored_mask)."""
    pred = np.empty(len(y), dtype=object); scored = np.zeros(len(y), bool)
    for g in np.unique(groups):
        te = groups == g; tr = ~te
        m = make_model().fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
        scored[te] = np.isin(y[te], y[tr])
    return pred, scored


def score(pred, scored):
    ok = pred == y
    a1 = ok[scored & is_p1].mean(); a2 = ok[scored & ~is_p1].mean()
    return dict(p1_new_session=round(a1, 3), n1=int((scored & is_p1).sum()),
                p2_new_person=round(a2, 3), n2=int((scored & ~is_p1).sum()),
                mean=round((a1 + a2) / 2, 3))


MODELS = {
    "logreg_C1":  lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)),
    "logreg_C0.1": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)),
    "logreg_C10": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=10.0, max_iter=3000)),
    "lda_shrink": lambda: make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
    "knn1":       lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(1)),
    "svm_rbf_C10": lambda: make_pipeline(StandardScaler(), SVC(C=10, gamma="scale")),
    "svm_lin_C0.1": lambda: make_pipeline(StandardScaler(), SVC(C=0.1, kernel="linear")),
    "extratrees": lambda: ExtraTreesClassifier(500, random_state=0, n_jobs=2),
    "randforest": lambda: RandomForestClassifier(500, random_state=0, n_jobs=2),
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
    return lambda: ExtraTreesClassifier(n, random_state=seed, n_jobs=2)


def dtw_all(a, B, band=6):
    """DTW distance from one sequence a (n,c) to every sequence in B (m,n,c)."""
    n = a.shape[0]; m = B.shape[0]
    cost = ((a[None, :, None, :] - B[:, None, :, :]) ** 2).sum(-1)      # (m, n, n)
    D = np.full((m, n + 1, n + 1), np.inf); D[:, 0, 0] = 0
    for i in range(1, n + 1):
        for j in range(max(1, i - band), min(n, i + band) + 1):
            D[:, i, j] = cost[:, i - 1, j - 1] + np.minimum(np.minimum(D[:, i - 1, j], D[:, i, j - 1]), D[:, i - 1, j - 1])
    return D[:, n, n]


def stage_A(rows):
    """Feature sets x model families (flex as log-resistance, 8 time slices)."""
    T = block_table(dev.file, DATA, k=8, flex_mode="logr")
    for fs, blocks in FEATURE_SETS.items():
        X = cat(T, blocks)
        for mn, mk in MODELS.items():
            r = score(*loso(mk, X)); r.update(stage="A", features=fs, model=mn, flex_mode="logr", k=8, n_features=X.shape[1])
            rows.append(r)
        print(fs, "done", flush=True)


def stage_B(rows):
    """Does the way the flex signal is expressed, or the number of time slices, matter?"""
    for flex_mode in ["logr", "delta", "ratio"]:
        for k in [4, 8, 12]:
            T = block_table(dev.file, DATA, k=k, flex_mode=flex_mode)
            for fs in ["flex+tilt trajectory", "flex+tilt traj + movement stats", "flex+tilt+heading traj + stats"]:
                X = cat(T, FEATURE_SETS[fs])
                for mn in ["logreg_C1", "lda_shrink", "extratrees", "svm_rbf_C10"]:
                    r = score(*loso(MODELS[mn], X)); r.update(stage="B", features=fs, model=mn, flex_mode=flex_mode, k=k, n_features=X.shape[1])
                    rows.append(r)


def stage_C(rows):
    """Refinements around the leading recipe."""
    base = ["traj_flex", "traj_up", "traj_head", "stat_dyn"]
    T = block_table(dev.file, DATA, k=8, flex_mode="ratio")
    X = cat(T, base)
    def add(name, feats, mk, Xm):
        pred, sc = loso(mk, Xm); r = score(pred, sc); r.update(stage="C", features=feats, model=name, flex_mode="ratio", k=8, n_features=Xm.shape[1]); rows.append(r)
        print(feats, "|", name, r["p1_new_session"], r["p2_new_person"], flush=True); return pred, sc
    add("lda_shrink", "base", lda(), X)
    for sh in [0.05, 0.2, 0.5]: add("lda_shrink=%s" % sh, "base", lda(sh), X)
    for seed in [0, 1, 2]: add("extratrees seed %d" % seed, "base", et(seed), X)
    for seed in [0, 1, 2]:
        pred, sc = add("lda+extratrees seed %d" % seed, "base", lambda: Ensemble([lda(), et(seed)]), X)
        if seed == 0:
            d = dev.assign(pred=pred, scored=sc); d.to_csv(os.path.join(OUT, "dev_cv_predictions.csv"), index=False)
    # extra blocks
    for extra in [["end_flex", "end_up", "end_head"], ["dur"], ["traj_gyr"], ["stat_flex", "stat_up"]]:
        Xe = cat(T, base + extra)
        add("lda_shrink", "base + " + "+".join(extra), lda(), Xe)
        add("lda+extratrees seed 0", "base + " + "+".join(extra), lambda: Ensemble([lda(), et(0)]), Xe)
    # flex scaled with the calibration's open-hand-to-fist range instead of the recording's own start level
    cal = pd.read_csv(os.path.join(DATA, "calibrations.csv"))
    med = cal.groupby(["calibration_id", "pose"])[FLEX].median()
    rng = np.array([(med.loc[(c, "open_hand")] - med.loc[(c, "fist")]).values for c in dev.calibration_id])
    Tc = block_table(dev.file, DATA, k=8, flex_mode="calrange", flex_ranges=rng)
    Xc = cat(Tc, base)
    add("lda_shrink", "base, flex / calibration range", lda(), Xc)
    add("lda+extratrees seed 0", "base, flex / calibration range", lambda: Ensemble([lda(), et(0)]), Xc)
    # nearest neighbour with dynamic time warping on the raw trajectories
    S = np.stack([sequence(os.path.join(DATA, f)) for f in dev.file])
    pred = np.empty(len(y), dtype=object); sc = np.zeros(len(y), bool)
    for g in np.unique(groups):
        te = np.where(groups == g)[0]; tr = np.where(groups != g)[0]
        mu = S[tr].reshape(-1, S.shape[2]).mean(0); sd = S[tr].reshape(-1, S.shape[2]).std(0)
        Z = (S - mu) / sd
        for i in te:
            pred[i] = y[tr][np.argmin(dtw_all(Z[i], Z[tr]))]
        sc[te] = np.isin(y[te], y[tr])
    r = score(pred, sc); r.update(stage="C", features="raw trajectories (flex, tilt, heading), 40 points", model="DTW nearest neighbour", flex_mode="ratio", k=40, n_features=S.shape[1] * S.shape[2]); rows.append(r)
    print("DTW", r, flush=True)


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_colwidth", 60)
    if "A" in STAGES or "B" in STAGES:
        rows = []
        if "A" in STAGES: stage_A(rows)
        if "B" in STAGES: stage_B(rows)
        R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "dev_experiments_AB.csv"), index=False)
        A = R[R.stage == "A"]
        if len(A):
            print("\nA. new-session accuracy for person_1 (rows: features, columns: model)")
            print(A.pivot(index="features", columns="model", values="p1_new_session").loc[list(FEATURE_SETS)].to_string())
            print("\nA. new-person accuracy for person_2 (model never saw person_2)")
            print(A.pivot(index="features", columns="model", values="p2_new_person").loc[list(FEATURE_SETS)].to_string())
        B = R[R.stage == "B"]
        if len(B):
            print("\nB. preprocessing variants (mean of the two accuracies)")
            print(B.pivot_table(index=["features", "model"], columns=["flex_mode", "k"], values="mean").to_string())
    if "C" in STAGES:
        rows = []; stage_C(rows)
        R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "dev_experiments_C.csv"), index=False)
        print(R[["features", "model", "n_features", "p1_new_session", "p2_new_person", "mean"]].to_string())
