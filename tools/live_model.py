"""The model behind the recorder page and predict.py: Astra Fuse-R (models/8_astra_fuse_r), trained on ALL takes of both people, test takes included.

For live use only. The results to quote are in models/results/summary.md, where a test take was never trained on; the scores of this model on saved
takes are not test results. Fuat chose it for the recorder on 31 December 2026; this is no choice for the report. The model and its clean-up are used
where they are, not copied. The model is not told who is signing.

  LiveModel().guess(file)   file: a .csv of the recorder with its .json next to it. If it is one of the saved takes, the answer comes from a model that
                            did not learn it, also when the file got another name.
refresh() learns again when recordings were added, changed or removed.
Needs numpy and the C++ compiler g++, which compiles the engine at the first start.

    python tools\\live_model.py       learns all recordings once and says how long it takes"""
import ctypes
import importlib.util
import json
import os
import pathlib
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
FOLDER = ROOT / "models" / "8_astra_fuse_r"
sys.path.insert(0, str(ROOT / "models" / "system"))
import clean  # noqa: E402

_spec = importlib.util.spec_from_file_location("astra_fuse_r", FOLDER / "model.py")
astra = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(astra)
CLEANED = clean.CLEANED / astra.CLEANED


class Trained:
    """One trained model. The engine keeps it outside Python's memory, so it has to be given back."""
    def __init__(s, takes):
        r = {k: np.stack([t.cleaned[k] for t in takes]) for k in takes[0].cleaned}
        r |= {k: np.array([getattr(t, k) for t in takes]) for k in ("word", "who", "cal_time", "stamp")}
        s.model, s.count, s.words = astra.train(r), len(takes), len({t.word for t in takes})

    def scores(s, arrays):
        words, scores, _ = astra.test(s.model, {k: v[None] for k, v in arrays.items()})
        return dict(zip(words, scores[0].tolist()))

    def __del__(s):
        if hasattr(s, "model"):
            _, lib, ptr = s.model
            lib.free_model.argtypes, lib.free_model.restype = [ctypes.c_void_p], None
            lib.free_model(ptr)


class LiveModel:
    def __init__(s):
        s.name, s.folder, s.learning = astra.NAME, clean.RECORDINGS, threading.Lock()
        s.clean = clean.load_code(CLEANED)
        s.now = None                                    # what is learned: files, takes, people, skipped, model

    def _files(s):
        """Every saved take and what tells that it changed."""
        found = {}
        for f in s.folder.glob("*/*.csv"):
            j = f.with_suffix(".json")
            try:
                found[str(f)] = (f.stat().st_mtime_ns, f.stat().st_size, j.stat().st_mtime_ns if j.exists() else 0)
            except OSError:                             # deleted or renamed just now
                pass
        return found

    def _takes(s):
        """The usable takes with their clean-up: the saved one of models/, made here if it is not there yet."""
        takes, skipped = clean.find()
        version, (names, saved), rows = clean.code(CLEANED), clean.opened(CLEANED / "saved.npz"), []
        for t in takes:
            made_from = clean.fingerprint(version, t.id, t.calibration)
            arrays = saved.get(made_from)
            if arrays is None:
                try:
                    arrays = s.clean(t.text, *t.calibration)
                except Exception as e:
                    skipped[t.name] = str(e) or type(e).__name__
                    continue
            t.cleaned = arrays
            rows.append((t.name, made_from, arrays))
        if rows and ([r[0] for r in rows], [r[1] for r in rows]) != (names, list(saved)):
            clean.save(CLEANED / "saved.npz", rows)
        return [t for t in takes if t.cleaned], skipped

    def refresh(s):
        """Learns the recordings if they changed since the last time. Until it is done, guess() uses what was learned before."""
        with s.learning:
            files = s._files()
            if s.now and files == s.now.files:
                return
            takes, skipped = s._takes()
            if not takes:
                raise ValueError("no takes to learn from")
            s.now = SimpleNamespace(files=files, takes=takes, people=sorted({t.who for t in takes}), words=sorted({t.word for t in takes}),
                                    skipped=[f"{n}: {why}" for n, why in skipped.items()], model=Trained(takes))

    def guess(s, file):
        file = pathlib.Path(file).resolve()
        text, about = clean.read_text(file), json.loads(clean.read_text(file.with_suffix(".json")))
        if not about.get("v_open") or not about.get("v_closed"):
            raise ValueError("its .json has no calibration")
        arrays = s.clean(text, about["v_open"], about["v_closed"])
        if s.now is None:
            s.refresh()
        now, asked = s.now, clean.fingerprint(text.strip())
        # learned without the asked take itself, and without takes that were deleted, renamed or corrected since
        others = [t for t in now.takes if t.id != asked and os.path.exists(s.folder / f"{t.name}.csv")]
        model = now.model if len(others) == len(now.takes) else Trained(others)
        ranked = sorted(model.scores(arrays).items(), key=lambda x: -x[1])
        return {"model": s.name, "pred": ranked[0][0], "margin": None, "ranked": [{"word": w, "score": round(p, 4)} for w, p in ranked],
                "templates": model.count, "words": model.words, "skipped": now.skipped}


if __name__ == "__main__":
    t0, m = time.time(), LiveModel()
    m.refresh()
    print(f"{m.name}: {len(m.now.takes)} takes of {len(m.now.words)} words by {' and '.join(m.now.people)} learned in {time.time() - t0:.1f} s")
