"""Step 4 - train the delivered model.

Same recipe as the tested model, but trained on ALL recordings (training + test), so that nothing recorded is
wasted.  The figures in the report were measured on model_tested.joblib (training recordings only); no measured
figure exists for model.joblib itself.
"""
import sys, os, warnings
import pandas as pd, joblib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common import recipe_features, make_model, RECIPE

warnings.filterwarnings("ignore")
DATA = sys.argv[1] if len(sys.argv) > 1 else "../send_to_Fable"
split = pd.read_csv(os.path.join(HERE, "out", "split.csv"))
X = recipe_features(split.file, DATA); y = split.word.values
model = make_model().fit(X, y)
joblib.dump(dict(model=model, recipe=RECIPE, trained_on="all %d recordings" % len(y), classes=list(model.classes_)), os.path.join(HERE, "model.joblib"))
print("trained on", len(y), "recordings,", len(model.classes_), "words ->", os.path.join(HERE, "model.joblib"))
print("names of the recordings it learned that are right (not a performance figure): %d of %d" % ((model.predict(X) == y).sum(), len(y)))

# The tested model on the same recordings: how often do the two give the same answer?
tested = joblib.load(os.path.join(HERE, "model_tested.joblib"))["model"]
print("same answer as model_tested.joblib: %d of %d" % ((model.predict(X) == tested.predict(X)).sum(), len(y)))
