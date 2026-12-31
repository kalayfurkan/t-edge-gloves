"""Step 2b - how sensitive is the chosen recipe to known problems of the glove?  DEVELOPMENT recordings only.

Same leave-one-session-out scheme as 02_dev_experiments.py.  The model is trained on the
untouched recordings; the left-out recordings are disturbed before they are classified.
"""
import sys, os, warnings
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common import read_recording, featurize, make_model, RECIPE, FLEX, QUAT

warnings.filterwarnings("ignore")
DATA = sys.argv[1] if len(sys.argv) > 1 else "../send_to_Fable"
OUT = os.path.join(HERE, "out")
split = pd.read_csv(os.path.join(OUT, "split.csv"))
dev = split[split.split == "dev"].reset_index(drop=True)
y = dev.word.values
groups = np.where(dev.person == "person_2", "person_2_dev", dev.calibration_id)
raw = [read_recording(os.path.join(DATA, f)) for f in dev.file]
feat = lambda d: featurize(d, RECIPE["blocks"], k=RECIPE["k"], flex_mode=RECIPE["flex_mode"])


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
    # Two dev recordings start while the hand is already moving; they are left as they are.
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

PERT = {
    "none (reference)": lambda d, r: d,
    "middle finger fault: -0.06 V for 0.25 s during the sign": middle_glitch,
    "middle finger fault during the still start": middle_glitch_start,
    "heading turned by a random angle": turn_heading,
    "all flex voltages x 0.88 (battery sag)": battery_drop,
    "0.6 s more stillness before the sign": longer_still,
    "still start cut down to about 0.1 s": no_still,
    "last 15 % of the recording cut off (stopped early)": cut_end,
}

X = np.vstack([feat(d) for d in raw])
rows = []
for name, fn in PERT.items():
    accs1, accs2 = [], []
    for rep in range(1 if fn.__name__ in ("<lambda>", "battery_drop", "longer_still", "no_still", "cut_end", "middle_glitch_start") else 3):
        rng = np.random.default_rng(rep)
        Xp = np.vstack([feat(fn(d, rng)) for d in raw])
        ok = np.zeros(len(y), bool); sc = np.zeros(len(y), bool)
        for g in np.unique(groups):
            te = groups == g; tr = ~te
            m = make_model().fit(X[tr], y[tr])
            ok[te] = m.predict(Xp[te]) == y[te]; sc[te] = np.isin(y[te], y[tr])
        p1 = (dev.person == "person_1").values
        accs1.append(ok[sc & p1].mean()); accs2.append(ok[sc & ~p1].mean())
    rows.append(dict(disturbance=name, person_1_new_session=round(float(np.mean(accs1)), 3), person_2_new_person=round(float(np.mean(accs2)), 3)))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "dev_robustness.csv"), index=False)
