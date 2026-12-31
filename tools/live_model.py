"""The model behind the recorder page and predict.py: MODEL below, trained on ALL takes of both people, test takes included.

For live use only. The results to quote are in docs/report/index.html, where the test takes were never trained on; the scores of this model on
saved takes are not test results. Fuat, 31 December 2026: of the models with 49 of 50 words right, the recorder uses the one that is best at
rejecting unknown words. This is no choice for the report. The model itself is word_lab's, imported and not copied. It is not told who is signing.

  LiveModel(folder).guess(take)   take: a dtw_core.Take. If it is one of the saved takes, the answer comes from a model that did not learn it.
refresh() learns again when recordings were added, changed or removed. Prepared takes are kept in the temp folder, so the next start is quicker.
Needs numpy, scipy and numba.

    python tools\\live_model.py       learns all recordings once and says how long it takes"""
import json
import os
import pathlib
import pickle
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE / "word_lab"))
import dtw_core as dc  # noqa: E402
from data import Clean, Rec, Set, fingerprint  # noqa: E402
import numpy as np  # noqa: E402
import models  # noqa: E402

MODEL = "Fused DTW and convolution, averaged, template per person"      # a name from models.SPECS or models.PEOPLE
KINDS = {"plain": "DTW", "fused": "fused DTW", "conv": "convolution", "trees": "trees", "recorder": "DTW"}


def _one_at_a_time(f, lock=threading.Lock()):
    """numba's parallel loops must not be entered by two threads at once: a guess may arrive while the recordings are being learned."""
    def g(*a):
        with lock:
            return f(*a)
    return g


for _name in ("_dtw", "_align", "_within", "_priced", "_recorder"):
    setattr(models, _name, _one_at_a_time(getattr(models, _name)))


def short(spec):
    """A name for the page: "convolution + DTW"."""
    parts = spec.get("models") or ([spec["model"]] if "model" in spec else [])
    return " + ".join(dict.fromkeys(map(short, parts))) if parts else KINDS[spec["kind"]]


def prepare(take, spec):
    """One take as the model's input, and its wearing."""
    if not take.meta.get("cal_time"):                   # only used to group training takes
        take.meta["cal_time"] = "9999 " + take.name
    c = Clean(Rec(take.word, take.person, take.stamp, 0, pathlib.Path(take.path or take.name)), take)
    n, recorder, *how = models.sampling(spec)
    x = c.points(n, None, None, *how)
    if recorder:
        x["recorder"] = c.recorder(n, None, None, how[0])
    return c.wearing, x


class LiveModel:
    def __init__(s, folder):
        s.spec = (models.SPECS | models.PEOPLE)[MODEL]
        s.name, s.folder, s.learning = short(s.spec), pathlib.Path(folder).resolve(), threading.Lock()
        s.now = None                                    # what is learned: files, paths, words, people, S (all takes), model
        s.store = pathlib.Path(tempfile.gettempdir()) / "word_lab" / "live.pickle"
        s.made_by = fingerprint("data.py", "../dtw_core.py", "../model_lab.py") + json.dumps(models.sampling(s.spec))
        try:
            made_by, s.rows = pickle.loads(s.store.read_bytes())
            s.rows = s.rows if made_by == s.made_by else {}
        except Exception:                               # not there yet, or from another version of the code
            s.rows = {}

    def _files(s):
        """Every saved take and what tells that it changed."""
        return {str(f): (f.stat().st_mtime_ns, f.stat().st_size, j.stat().st_mtime_ns if j.exists() else 0) for f in s.folder.glob("*/*.csv") for j in [f.with_suffix(".json")]}

    def refresh(s, without=None):
        """Learns the recordings if they changed since the last time. Until it is done, guess() uses what was learned before.
        without: a take that is left out."""
        with s.learning:
            files = {f: x for f, x in s._files().items() if f != without}
            if s.now and files == s.now.files:
                return
            skipped, new = [], False
            for f, changed in files.items():
                if f in s.rows and s.rows[f][0] == changed:
                    continue
                p, new = pathlib.Path(f), True
                try:
                    t = dc.load_take(p, word=p.parent.name)
                    s.rows[f] = (changed, t.word, t.person.lower(), *prepare(t, s.spec)) if t.meta.get("link") != "demo" else (changed, None)
                except Exception as e:                  # e.g. no calibration in the .json
                    s.rows.pop(f, None)
                    skipped.append(f"{p.name}: {e}")
            order = sorted(files, key=lambda f: (pathlib.Path(f).parent.name, f[-19:-4]))     # by word and time, as in word_lab
            paths = [f for f in order if f in s.rows and s.rows[f][1]]
            if not paths:
                raise ValueError("no takes to learn from")
            use = [s.rows[f] for f in paths]
            words, people, wearings = (sorted({r[i] for r in use}) for i in (1, 2, 3))
            a = {k: np.array([r[4][k] for r in use]) for k in use[0][4]}
            a |= {"y": np.array([words.index(r[1]) for r in use]), "who": np.array([people.index(r[2]) for r in use]),
                  "wear": np.array([wearings.index(r[3]) for r in use]), "id": np.arange(len(use))}
            S, m = Set(a), models.make(s.spec)
            for part in getattr(m, "models", [m]):
                if not isinstance(part, models.Nearest):               # the distances between all takes are only needed by the tests
                    part.prepare(S)
            now = SimpleNamespace(files=files, paths=paths, words=words, people=people, S=S, skipped=skipped)
            now.model = s._learn(now, np.ones(len(use), bool))
            s.now = now
            if new:
                s._save()

    def _save(s):
        try:
            s.store.parent.mkdir(exist_ok=True)
            part = s.store.with_suffix(f".{os.getpid()}")
            part.write_bytes(pickle.dumps((s.made_by, s.rows)))
            part.replace(s.store)
        except OSError:                                 # only the next start is slower
            pass

    def _learn(s, now, keep):
        return models.make(s.spec).fit(now.S.take(keep), len(now.words))

    def guess(s, take):
        path = str(pathlib.Path(take.path).resolve()) if take.path else None
        if s.now is None:
            s.refresh(without=path)
        now = s.now
        out = np.array([f == path or not os.path.exists(f) for f in now.paths])       # the asked take itself, and takes that were deleted or renamed
        model = s._learn(now, ~out) if out.any() else now.model
        _, x = prepare(take, s.spec)
        hidden = dict.fromkeys(("y", "who", "wear", "id"), -1)         # the model does not see the word, the person or the calibration's group
        score = model.score(Set({k: np.array([v]) for k, v in (x | hidden).items()}))[0]
        order = [int(k) for k in np.argsort(-score) if np.isfinite(score[k])]
        return {"model": s.name, "pred": now.words[order[0]], "margin": None, "ranked": [{"word": now.words[k], "score": round(float(score[k]), 4)} for k in order],
                "templates": int((~out).sum()), "words": len(now.words), "skipped": now.skipped}


if __name__ == "__main__":
    t0, m = time.time(), LiveModel(HERE.parent / "recordings")
    m.refresh()
    print(f"{m.name}: {len(m.now.paths)} takes of {len(m.now.words)} words by {' and '.join(m.now.people)} learned in {time.time() - t0:.1f} s")
