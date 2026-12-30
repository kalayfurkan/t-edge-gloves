"""Step 5 - are there faulty recordings among all recordings?  For information: nothing in the recipe, the test or the models depends on it.

Looks for two kinds of fault that have happened with this glove:
  start not flat     the recording must begin with the palm flat and still.  Listed when at least 3 of the 5 fingers are, at the start, more than halfway
                     from the open-hand voltage to the fist voltage of the session's calibration, or when the hand is tilted more than 20 degrees
  other word?        listed when a model that did not learn the recording's session names another word AND the recording is further from the centre of the
                     word it is saved as than 99 % of the recordings are, but no further from the centre of the named word than 95 % are.
                     Distance: Mahalanobis distance with the shared spread that the model (linear discriminant analysis) estimates.
Writes out/suspect_recordings.csv.  Then leaves out every session once, lets the recipe learn from all other recordings (training + test) and counts how many
recordings it names right.  If recordings are listed, this is done with and without them, to show how much they matter for the delivered model.
"""
import sys, os, warnings
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common import read_recording, preprocess, recipe_features, make_model, FLEX

warnings.filterwarnings("ignore")
DATA = sys.argv[1] if len(sys.argv) > 1 else "../send_to_Fable"
OUT = os.path.join(HERE, "out")
s = pd.read_csv(os.path.join(OUT, "split.csv"))
y, cal = s.word.values, s.calibration_id.values
X = recipe_features(s.file, DATA)

# ---- start not flat
c = pd.read_csv(os.path.join(DATA, "calibrations.csv")).groupby(["calibration_id", "pose"])[FLEX].median()
start = [preprocess(read_recording(os.path.join(DATA, f))) for f in s.file]
bent = np.array([(c.loc[(k, "open_hand")].values - p["base"]) / (c.loc[(k, "open_hand")].values - c.loc[(k, "fist")].values) for k, p in zip(cal, start)])
s["fingers_bent_at_start"] = (bent > 0.5).sum(1)
s["start_tilt_deg"] = [np.degrees(np.arccos(np.clip(p["up"][:5, 2].mean(), -1, 1))) for p in start]

# ---- other word?
s["named"] = ""; s["distance_own_word"] = 0.0; s["distance_named_word"] = 0.0
for k in np.unique(cal):
    te = cal == k; m = make_model().fit(X[~te], y[~te]); lda = m[-1]
    Sinv = np.linalg.pinv(lda.covariance_); mu = dict(zip(lda.classes_, lda.means_))
    dist = lambda z, w: float(np.sqrt((z - mu[w]) @ Sinv @ (z - mu[w])))
    for i, z, w in zip(np.where(te)[0], m[0].transform(X[te]), m.predict(X[te])):
        s.loc[i, ["named", "distance_own_word", "distance_named_word"]] = [w, dist(z, y[i]), dist(z, w)]
q95, q99 = np.percentile(s.distance_own_word, [95, 99])
s["start_not_flat"] = (s.fingers_bent_at_start >= 3) | (s.start_tilt_deg > 20)
s["other_word"] = (s.named != s.word) & (s.distance_own_word > q99) & (s.distance_named_word <= q95)
bad = (s.start_not_flat | s.other_word).values

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 80)
cols = ["file", "split", "named", "distance_own_word", "distance_named_word", "fingers_bent_at_start", "start_tilt_deg", "start_not_flat", "other_word"]
s[bad][cols].round(1).to_csv(os.path.join(OUT, "suspect_recordings.csv"), index=False)
print("distance to the own word: median %.1f, 95 %% %.1f, 99 %% %.1f" % (s.distance_own_word.median(), q95, q99))
print("listed: %d of %d recordings" % (bad.sum(), len(s)))
if bad.any(): print(s[bad][cols].round(1).to_string(index=False))
print("furthest from flat at the start: %.0f degrees; most fingers more than halfway bent at the start: %d" % (s.start_tilt_deg[~bad].max(), s.fingers_bent_at_start[~bad].max()))
print("\nnot listed, but named as another word by a model that did not learn the session:"); print(s[~bad & (s.named != s.word)][cols[:7]].round(1).to_string(index=False))

# ---- how much do the listed recordings matter?
def right(learn):
    ok = np.zeros(len(s), bool)
    for k in np.unique(cal): ok[cal == k] = make_model().fit(X[(cal != k) & learn], y[(cal != k) & learn]).predict(X[cal == k]) == y[cal == k]
    return ok
a = right(np.ones(len(s), bool))
print("\nnamed right with their session left out, learned from all other recordings: %d of %d" % (a.sum(), len(s)))
if bad.any():
    b = right(~bad)
    print("recordings that are not listed (%d): %d right when the listed ones are learned, %d when not; right/wrong differs for %d"
          % ((~bad).sum(), a[~bad].sum(), b[~bad].sum(), (a != b)[~bad].sum()))
