"""Trains one model and asks it about the test recordings, in a process of its own: models cannot disturb each other, and one that fails stops nobody.

    worker.py MODEL_FOLDER TRAIN.npz TEST.npz OUT.json        (started by run.py)

TRAIN.npz holds the cleaned training recordings with word, who, cal_time and stamp. TEST.npz holds only the cleaned test recordings: no word, no person,
no name. It is opened after the training. Who was right is decided by run.py."""
import json
import pathlib
import sys
import time


def load(file):
    import numpy as np
    with np.load(file) as z:
        return {k: z[k] for k in z.files}


def main(folder, train_file, test_file, out):
    sys.path.insert(0, folder)
    import numpy as np
    import model
    t0 = time.time()
    trained = model.train(load(train_file))
    t1 = time.time()
    asked = load(test_file)
    words, scores, *sure = model.test(trained, asked)
    t2 = time.time()
    words, scores = [str(w) for w in words], np.asarray(scores, float)
    sure = np.asarray(sure[0], float) if sure else scores.max(1)
    n = len(next(iter(asked.values())))
    if scores.shape != (n, len(words)) or sure.shape != (n,):
        raise ValueError(f"expected one score per recording and word ({n} x {len(words)}), got {scores.shape}")
    if not np.isfinite(scores).all() or not np.isfinite(sure).all():
        raise ValueError("a score is not a number")
    versions = {k: sys.modules[k].__version__ for k in ("numpy", "scipy", "numba", "sklearn", "pandas") if k in sys.modules}
    pathlib.Path(out).write_text(json.dumps(dict(words=words, scores=scores.tolist(), sure=sure.tolist(), train_seconds=round(t1 - t0, 1), test_seconds=round(t2 - t1, 1),
                                                 versions={"python": sys.version.split()[0], **versions})), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
