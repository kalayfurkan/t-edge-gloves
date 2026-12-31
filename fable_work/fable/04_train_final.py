"""Step 4 - train the delivered model.

Same frozen recipe as the tested model, but trained on ALL 251 recordings (development
+ test), because with 1 to 9 recordings per word every recording counts.  The test
figures in the report were measured on model_tested.joblib (development recordings only);
no measured figure exists for model.joblib itself.
"""
import sys, os, warnings
import numpy as np, pandas as pd, joblib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common import recipe_features, make_model, RECIPE

warnings.filterwarnings("ignore")
DATA = sys.argv[1] if len(sys.argv) > 1 else "../send_to_Fable"
meta = pd.read_csv(os.path.join(DATA, "metadata.csv"))
X = recipe_features(meta.file, DATA)
model = make_model().fit(X, meta.word.values)
joblib.dump(dict(model=model, recipe=RECIPE, trained_on="all 251 recordings", classes=list(model.classes_)),
            os.path.join(HERE, "model.joblib"))
print("trained on", len(meta), "recordings,", len(model.classes_), "words ->", os.path.join(HERE, "model.joblib"))
print("training-set agreement (not a performance figure): %.3f" % (model.predict(X) == meta.word.values).mean())

# How close is each single-recording word to its nearest other word?  (indication only)
lda = model[-1]; Z = model[0].transform(X)
Sinv = np.linalg.pinv(lda.covariance_)
mu = {c: m for c, m in zip(lda.classes_, lda.means_)}
def dist(a, b):
    d = a - b; return float(np.sqrt(d @ Sinv @ d))
counts = meta.word.value_counts()
rows = []
for w in lda.classes_:
    others = [(dist(mu[w], mu[v]), v) for v in lda.classes_ if v != w]
    d, v = min(others)
    rows.append(dict(word=w, recordings=int(counts[w]), nearest_other_word=v, distance=round(d, 1)))
nn = pd.DataFrame(rows).sort_values("distance")
nn.to_csv(os.path.join(HERE, "out", "nearest_words_final_model.csv"), index=False)
own = np.array([dist(z, mu[w]) for z, w in zip(Z, meta.word.values)])
multi = meta.word.map(counts).values >= 5
print("typical distance of a recording to its own word centre (words with >=5 recordings): median %.1f, 90th pct %.1f"
      % (np.median(own[multi]), np.percentile(own[multi], 90)))
print("distance between word centres: median of nearest-neighbour distances %.1f" % nn.distance.median())
print(nn[nn.recordings == 1].to_string(index=False))
