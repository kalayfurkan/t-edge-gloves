"""Prints the word that one recording of the glove recorder shows. The model is Fable's recipe, trained on all recordings (runs/all_recordings/REPORT.md).

    python tools\\fable_guess.py C:\\Users\\fuatk\\Desktop\\t-edge-gloves\\recordings\\bed\\bed_furkan_20261228_225634.csv
    python tools\\fable_guess.py <recording.csv> --top 3

The model always answers with one of its words, also for a movement that is none of them. The order of the guesses means something;
its confidence is no safe warning (often 99 % or more for wrong answers too, see the report), so no percentages are shown.
"""
import argparse
import pathlib
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fable_data  # noqa: E402

MODEL_DIR = fable_data.ROOT / "runs" / "all_recordings" / "work"      # the folder with model.joblib, common.py and out/split.csv; the first model: fable_data.FABLE
sys.path.insert(0, str(MODEL_DIR))
from common import featurize  # noqa: E402


class FableModel:
    def __init__(self, folder=MODEL_DIR):
        with warnings.catch_warnings():                 # about another scikit-learn version (Fable's first model); checked: same answers here
            warnings.simplefilter("ignore")
            b = joblib.load(pathlib.Path(folder) / "model.joblib")
        self.model, self.recipe = b["model"], b["recipe"]
        self.learned = {f[-19:-4] for f in pd.read_csv(pathlib.Path(folder) / "out" / "split.csv").file}      # time stamps of its recordings

    def guess(self, source):
        """The words, best first. source: path or open file in the recorder's format."""
        r = self.recipe
        x = featurize(fable_data.convert(source), r["blocks"], k=r["k"], flex_mode=r["flex_mode"])[None]
        return [str(w) for w in self.model.classes_[np.argsort(-self.model.decision_function(x)[0])]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording", type=pathlib.Path)
    ap.add_argument("--top", type=int, default=1, help="print this many guesses, best first")
    a = ap.parse_args()
    m = FableModel()
    print("\n".join(m.guess(a.recording)[:a.top]))
    if a.recording.stem[-15:] in m.learned:
        print("(the model learned this recording: not a test)", file=sys.stderr)
