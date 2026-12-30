"""Step 2b - how sensitive is the chosen recipe to known problems of the glove?  TRAINING recordings only.

Same measures as 02_dev_experiments.py (known person, new session; person never seen).  The models learn from the
untouched recordings; the left-out recordings are disturbed by calculation before they are named.  These are
simulated faults on real recordings, not real faults.
"""
import sys, os, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common import read_recording, featurize, make_model, RECIPE, FLEX, QUAT

warnings.filterwarnings("ignore")
DATA = sys.argv[1] if len(sys.argv) > 1 else "../send_to_Fable"
OUT = os.path.join(HERE, "out")


def feat(d):
    return featurize(d, RECIPE["blocks"], k=RECIPE["k"], flex_mode=RECIPE["flex_mode"])


def untouched(d, rng):
    return d

def middle_glitch(d, rng, drop=0.06, dur=0.25):
    d = d.copy(); t = d.t_ms.values / 1000
    t0 = rng.uniform(0.3 * t[-1], max(0.3 * t[-1] + 1e-3, t[-1] - dur))
    d.loc[(t >= t0) & (t < t0 + dur), "flex_middle_v"] -= drop
    return d

def middle_glitch_start(d, rng, drop=0.06, dur=0.25):
    d = d.copy(); t = d.t_ms.values / 1000
    d.loc[t < dur, "flex_middle_v"] -= drop          # fault during the still start -> wrong flat-hand reference
    return d

def turn_heading(d, rng):
    d = d.copy(); a = rng.uniform(0, 2 * np.pi); cw, sw = np.cos(a / 2), np.sin(a / 2)   # rotation about world z
    w, x, yq, z = (d[c].values for c in QUAT)
    d["quat_w"] = cw * w - sw * z; d["quat_x"] = cw * x - sw * yq; d["quat_y"] = cw * yq + sw * x; d["quat_z"] = cw * z + sw * w
    return d

def battery_drop(d, rng):
    d = d.copy(); d[FLEX] = d[FLEX] * 0.88; return d

def longer_still(d, rng, extra=0.6):
    # repeat the first 0.1 s (still hand, with its real noise) to lengthen the still start.
    # Recordings that start while the hand is already moving are left as they are.
    if np.linalg.norm(d[["acc_x", "acc_y", "acc_z"]].values[:12], axis=1).mean() > 1.0: return d
    n = int(extra * 125); head = d.iloc[np.arange(n) % 12].reset_index(drop=True).copy()
    head["t_ms"] = np.arange(n) * 8; d2 = d.copy(); d2["t_ms"] = d2.t_ms + n * 8
    return pd.concat([head, d2], ignore_index=True)

def no_still(d, rng, keep=0.05):
    # cut the still start down to ~50 ms before the first clear movement
    a = np.linalg.norm(d[["acc_x", "acc_y", "acc_z"]].values, axis=1); mv = np.where(a > 0.8)[0]
    i0 = max((mv[0] if len(mv) else 0) - int(keep * 125) - 6, 0)
    d2 = d.iloc[i0:].reset_index(drop=True).copy(); d2["t_ms"] = d2.t_ms - d2.t_ms.iloc[0]; return d2

def cut_end(d, rng, frac=0.15):
    n = int(len(d) * (1 - frac)); return d.iloc[:n].copy()

PERT = {                                             # how often each is repeated: 3 times where it is random
    "none (reference)": (untouched, 1),
    "middle finger fault: -0.06 V for 0.25 s during the sign": (middle_glitch, 3),
    "middle finger fault during the still start": (middle_glitch_start, 1),
    "heading turned by a random angle": (turn_heading, 3),
    "all flex voltages x 0.88 (battery sag)": (battery_drop, 1),
    "0.6 s more stillness before the sign": (longer_still, 1),
    "still start cut down to about 0.1 s": (no_still, 1),
    "last 15 % of the recording cut off (stopped early)": (cut_end, 1),
}


def disturbed(fn, rep, raw):
    rng = np.random.default_rng(rep)
    return np.vstack([feat(fn(d, rng)) for d in raw])


if __name__ == "__main__":
    split = pd.read_csv(os.path.join(OUT, "split.csv"))
    dev = split[split.split == "train"].reset_index(drop=True)
    y, who, cal = dev.word.values, dev.person.values, dev.calibration_id.values
    raw = [read_recording(os.path.join(DATA, f)) for f in dev.file]
    jobs = [(name, fn, rep) for name, (fn, n) in PERT.items() for rep in range(n)]
    Xs = Parallel(n_jobs=2, batch_size=1)(delayed(disturbed)(fn, rep, raw) for _, fn, rep in jobs)
    X = Xs[0]                                        # the untouched recordings
    folds = [("new_session", cal != c, cal == c) for c in np.unique(cal)] + [("never_seen", who != p, who == p) for p in np.unique(who)]
    models = [make_model().fit(X[tr], y[tr]) for _, tr, _ in folds]
    res = {}
    for (name, _, _), Xp in zip(jobs, Xs):
        ok = {m: np.zeros(len(y), bool) for m in ("new_session", "never_seen")}
        for (measure, _, te), m in zip(folds, models): ok[measure][te] = m.predict(Xp[te]) == y[te]
        res.setdefault(name, []).append([ok[m][who == p].mean() for m in ok for p in np.unique(who)])
    rows = [dict(disturbance=name, **{c: round(v, 3) for c, v in zip(["p1_new_session", "p2_new_session", "p1_never_seen", "p2_never_seen"], np.mean(r, axis=0))})
            for name, r in res.items()]
    R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "dev_robustness.csv"), index=False)
    print(R.to_string(index=False))
