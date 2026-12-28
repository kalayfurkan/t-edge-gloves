"""The model behind the recorder page: the fused DTW, trained on ALL takes of one signer, take 5 included.

For live use only (Fuat, 25 December 2026). Reports and decisions keep using tools/word_lab/, where take 5 is never trained on; the
scores of this model on saved takes are not test results. The model itself is word_lab's, imported and not copied.

  LiveModel(folder).guess(take)   take: a dtw_core.Take. If it is one of the saved takes, it is left out of the training first.
Learns again by itself when recordings were added, changed or removed. Needs numpy, scipy and numba."""
import pathlib
import sys
import threading
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE / "word_lab"))
import dtw_core as dc  # noqa: E402
from data import Clean, Rec, Set  # noqa: E402
import numpy as np  # noqa: E402
import models  # noqa: E402

SIGNER = "fuat"                                         # one signer: two people's takes are not merged into one template
POINTS = 50


def points(take):
    """One take as the model's input."""
    if not take.meta.get("cal_time"):                   # only used to group training takes
        take.meta["cal_time"] = "9999 " + take.name
    c = Clean(Rec(take.word, take.person, take.stamp, 0, pathlib.Path(take.path or take.name)), take)
    return c.wearing, c.points(POINTS)


class LiveModel:
    name = "Fused DTW"

    def __init__(s, folder):
        s.folder, s.lock = pathlib.Path(folder), threading.RLock()        # one at a time: numba's threads are not made for several callers
        s.rows, s.key, s.skipped = {}, None, []

    def _files(s):
        return {str(f): f.stat().st_mtime for f in s.folder.glob("*/*.csv")}

    def refresh(s):
        """Learns the recordings if they changed since the last time."""
        with s.lock:
            files = s._files()
            if files == s.key:
                return
            rows, s.skipped = {}, []
            for f, changed in files.items():
                if f in s.rows and s.rows[f][0] == changed:
                    rows[f] = s.rows[f]
                    continue
                p = pathlib.Path(f)
                try:
                    t = dc.load_take(p, word=p.parent.name)
                    rows[f] = (changed, t.word, *points(t)) if t.person.lower() == SIGNER and t.meta.get("link") != "demo" else (changed, None)
                except Exception as e:                  # e.g. no calibration in the .json
                    s.skipped.append(f"{p.name}: {e}")
            s.rows = rows
            use = [r for _, r in sorted(rows.items()) if r[1]]
            if not use:
                raise ValueError(f"no takes of {SIGNER} to learn from")
            s.paths = [f for f, r in sorted(rows.items()) if r[1]]
            s.words = sorted({r[1] for r in use})
            wearings = sorted({r[2] for r in use})
            a = {k: np.array([r[3][k] for r in use]) for k in use[0][3]}
            a["y"], a["wear"] = np.array([s.words.index(r[1]) for r in use]), np.array([wearings.index(r[2]) for r in use])
            s.S = Set(a)
            s.model = s._fit(np.ones(len(use), bool))
            s.key = files

    def _fit(s, keep):
        return models.make(models.SPECS["Fused DTW"]).fit(s.S.take(keep), len(s.words))

    def guess(s, take):
        with s.lock:
            s.refresh()
            path = str(pathlib.Path(take.path)) if take.path else ""
            own = np.array([pathlib.Path(p) == pathlib.Path(path) for p in s.paths]) if path else np.zeros(len(s.paths), bool)
            model = s._fit(~own) if own.any() else s.model
            _, x = points(take)
            score = model.score(Set({k: np.array([v]) for k, v in x.items()}))[0]
            order = [int(k) for k in np.argsort(-score) if np.isfinite(score[k])]
            d = [-float(score[k]) for k in order]
            return {"model": s.name, "pred": s.words[order[0]],
                    "margin": d[1] / d[0] if len(d) > 1 and d[0] > 0 else None,
                    "ranked": [{"word": s.words[k], "score": round(z, 5)} for k, z in zip(order, d)],
                    "templates": int((~own).sum()), "words": len(s.words), "skipped": s.skipped}


if __name__ == "__main__":
    m, t0 = LiveModel(HERE.parent / "recordings"), time.time()
    m.refresh()
    print(f"{len(m.paths)} takes of {len(m.words)} words learned in {time.time() - t0:.1f} s")
