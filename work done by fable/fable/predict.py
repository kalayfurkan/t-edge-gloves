#!/usr/bin/env python3
"""Predict the signed word for one recording file.

    python predict.py path/to/recording.csv            # prints the word
    python predict.py path/to/recording.csv --top 3    # also the next-best guesses
    python predict.py rec.csv --model model_tested.joblib   # the exact model that was tested

Only the sensor columns inside the file are used; the file name is ignored.
The recording must follow the protocol of the data set: left hand, starting flat and
still on the table, recording stopped at the end of the sign.
"""
import sys, os, argparse, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, joblib
from common import featurize

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording")
    ap.add_argument("--model", default=os.path.join(HERE, "model.joblib"))
    ap.add_argument("--top", type=int, default=1, help="print this many guesses, best first")
    a = ap.parse_args()
    bundle = joblib.load(a.model)
    r = bundle["recipe"]
    x = featurize(a.recording, r["blocks"], k=r["k"], flex_mode=r["flex_mode"])[None]
    score = bundle["model"].decision_function(x)[0]
    order = np.argsort(-score)
    classes = bundle["model"].classes_
    print(classes[order[0]])
    for i in order[1:a.top]:
        print(classes[i])


if __name__ == "__main__":
    main()
