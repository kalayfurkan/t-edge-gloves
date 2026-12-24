"""Word lab: 31 words x 5 takes (Fuat, 22-24 December 2026). This file finds the takes and turns them into arrays.

Take number = the word's 1st, 2nd, ... take in recording order.
  takes 1-4   training, and choosing the model and its settings
  take 5      LOCKED test. Only exam.py opens it, once, after one model has been frozen

Wearing = the takes made with one calibration. A take is never tested against a take of the same word from its own wearing.

Order (all from the repo folder, e.g. python tools\\word_lab\\check.py)
  check.py       are all takes there and healthy? Run it while the glove is still at hand
  compare.py     every model on takes 1-4, six tests
  tune.py        settings, samplings and median windows, takes 1-4
  old_ideas.py   the ideas that did not help on 20 words, again on 31 (optional)
  exam.py        freeze one model, then test it on take 5
Every script also takes --practice: only the 80 takes of 22-23 December (20 words x 4), to check the scripts against known results.
It opens nothing newer. In exam.py take 4 then plays the locked one.
Results are saved in tools/word_lab/results/. Needs numpy, scipy, numba and scikit-learn. LAB_JOBS=3 keeps the PC usable meanwhile."""
import argparse
import hashlib
import math
import os
import pathlib
import sys
import tempfile
from dataclasses import dataclass, replace

JOBS = int(os.environ.get("LAB_JOBS", os.cpu_count()))
THREADS = ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
for _k in THREADS:
    os.environ.setdefault(_k, str(JOBS))
import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import dtw_core as dc  # noqa: E402
from model_lab import qconj, qmul, qrot  # noqa: E402

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
MEDIAN = 170.                           # ms, the window of the recorder and of every model so far


# ------------------------------------------------------------------------------------- which recordings
@dataclass
class Plan:
    root: pathlib.Path = ROOT / "recordings"
    out: pathlib.Path = HERE / "results"
    words: int = 31
    takes: int = 5                      # per word
    test: int = 5                       # number of the locked take
    until: str = "9"                    # files recorded after this stamp do not exist for us
    as_is: bool = False                 # go on although words or takes are missing


def arguments(description):
    """Parser with the options every script shares; plan(args) turns them into a Plan."""
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--practice", action="store_true", help="use the 80 takes of 22-23 December (20 words x 4) to check the scripts")
    ap.add_argument("--as-is", action="store_true", help="go on although words or takes are missing")
    ap.add_argument("--root", type=pathlib.Path, help="another recordings folder")
    ap.add_argument("--out", type=pathlib.Path, help="another results folder")
    return ap


def plan(a):
    p = Plan(as_is=a.as_is)
    if a.practice:
        p = replace(p, words=20, takes=4, until="20261223_020000", out=pathlib.Path(tempfile.gettempdir()) / "word_lab_practice")
    p = replace(p, root=a.root or p.root, out=a.out or p.out)
    p.out.mkdir(parents=True, exist_ok=True)
    return p


@dataclass(frozen=True)
class Rec:
    word: str
    who: str
    stamp: str
    number: int                         # 1 = the word's first take
    path: pathlib.Path

    @property
    def name(self):
        return f"{self.word} {self.number}"


def scan(p):
    """All takes, from the file names alone: nothing is opened."""
    out = []
    for d in sorted((x for x in p.root.iterdir() if x.is_dir()), key=lambda x: x.name):      # by name: Windows paths ignore upper case
        files = sorted((f for f in d.glob("*.csv") if f.stem[-15:] < p.until), key=lambda f: f.stem[-15:])
        out += [Rec(d.name, f.stem[len(d.name) + 1:-16], f.stem[-15:], i + 1, f) for i, f in enumerate(files)]
    return out


def incomplete(p, recs):
    """What is missing or too much, in words."""
    n = {}
    for r in recs:
        n[r.word] = n.get(r.word, 0) + 1
    out = [f"{w}: {k} takes instead of {p.takes}" for w, k in n.items() if k != p.takes]
    return out + ([f"{len(n)} words instead of {p.words}"] if len(n) != p.words else [])


def load(p, locked=False):
    """[(Rec, Take)] of takes 1-4. locked=True gives take 5 instead; only exam.py asks for it."""
    recs = scan(p)
    bad = incomplete(p, recs)
    if bad and not p.as_is:
        sys.exit("The recordings are not complete:\n  " + "\n  ".join(bad) + "\nRecord what is missing, or add --as-is to go on without it.")
    if locked and not (p.out / "frozen.json").exists():
        sys.exit(f"Take {p.test} stays locked until a model is frozen: python tools\\word_lab\\exam.py --freeze \"...\"")
    out, broken = [], []
    for r in recs:
        if r.number == p.test if locked else r.number < p.test:
            try:
                out.append((r, dc.load_take(r.path, word=r.word)))
            except (ValueError, KeyError) as e:                    # e.g. no calibration in the .json
                broken.append(f"{r.name}: {e}")
    if broken:
        print("Unreadable takes:\n  " + "\n  ".join(broken))
        if not p.as_is:
            sys.exit("Record them again, or add --as-is to go on without them.")
    return out


def wearing(meta):
    """Takes with the same calibration belong together. The first four rounds keep the grouping of the earlier experiments."""
    c = meta["cal_time"]
    if c < "2026-12-22T22:19":
        return "round 1" if c < "2026-12-22T21:00" else "round 2" if c < "2026-12-22T21:42" else "round 3" if c < "2026-12-22T22:03" else "round 4"
    return c


def fingerprint(*files):
    """Changes as soon as one of the files that decide a result changes."""
    h = hashlib.sha256()
    for f in files or ("data.py", "models.py", "tests.py", "../dtw_core.py", "../model_lab.py"):
        h.update((HERE / f).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


# ------------------------------------------------------------------------------------- one take -> points
def resample_evenly(x, n):
    """Even spacing, neighbouring readings averaged into each point (the recorder's triangular filter)."""
    m = len(x)
    step = (m - 1) / (n - 1)
    w = np.maximum(0, 1 - np.abs(np.arange(n)[:, None] * step - np.arange(m)[None]) / max(1.0, step))
    w[0], w[-1] = 0, 0
    w[0, 0] = w[-1, -1] = 1
    return (w / w.sum(1, keepdims=True)) @ x


def places(speed, n, share):
    """n places along a sign, as reading numbers. share 0 = evenly in time, 1 = evenly in movement: many points where the hand
    moves, few where it rests. speed: movement at every reading."""
    m = len(speed)
    way = np.cumsum(speed) - speed[0]
    along = (1 - share) * np.linspace(0, 1, m) + share * way / max(way[-1], 1e-9)
    return np.interp(np.linspace(0, 1, n), along, np.arange(m))


def resample_at(x, at):
    """Like resample_evenly(), at any places: each point averages the readings up to the neighbouring points."""
    gap = np.maximum(1., np.gradient(at))
    w = np.maximum(0, 1 - np.abs(at[:, None] - np.arange(len(x))[None]) / gap[:, None])
    w[0], w[-1] = 0, 0
    w[0, 0] = w[-1, -1] = 1
    return (w / w.sum(1, keepdims=True)) @ x


def rotation_matrix(q):
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z),
                     2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)


class Clean:
    """One take at its original 125 readings per second: medians taken, rotation measured from the start pose."""

    def __init__(c, rec, t):
        c.rec, c.t, c.wearing = rec, t, wearing(t.meta)
        c.open, c.fist = np.array(t.v_open), np.array(t.v_closed)
        n = len(t.t)
        c.rate = (n - 1) / t.t[-1]
        k0 = max(3, min(n // 4, round(.1 * c.rate)))                              # the still hand at the start
        q, c.acc = np.array(t.q), np.array(t.acc) / dc.G
        f = qrot(q[:k0], [1., 0, 0]).sum(0)
        psi = math.atan2(f[1], f[0])
        qa = qmul([math.cos(-psi / 2), 0, 0, math.sin(-psi / 2)], q)              # start heading removed
        r = qa[:k0] * np.sign(qa[:k0] @ qa[0])[:, None]
        r = r.mean(0) / np.linalg.norm(r.mean(0))
        c.rot, c.room = qmul(qa, qconj(r)), qrot(qa, c.acc)
        for i in range(1, n):
            if c.rot[i] @ c.rot[i - 1] < 0:
                c.rot[i] *= -1
        c.down = qrot(qconj(q), [0, 0, -1.])                                       # gravity seen from the hand

    def volts(c, ms=MEDIAN):
        """Finger volts; every reading is the median of the ms around it. ms = 0: as measured."""
        n = max(1, round(ms / 1000 * c.rate))
        return np.stack([dc.centred_median([r[f] for r in c.t.v], n) for f in range(5)], 1)

    @property
    def v(c):
        return c.volts()

    def trim(c, vo, vc, v=None):
        """First and last reading of the sign itself, without the still hand around it."""
        u = np.clip((vo - (c.v if v is None else v)) / (vo - vc), -.5, 2.)
        return dc._trim_range(u.tolist(), c.down.tolist(), c.acc.tolist(), c.rate)

    def points(c, n, vo=None, vc=None, median=MEDIAN, by_movement=0.):
        """The sign as n points. vo, vc: another calibration than the take's own. by_movement: see places()."""
        vo, vc = (c.open, c.fist) if vo is None else (vo, vc)
        v = c.volts(median)
        s, e = c.trim(vo, vc, v)
        u = (vo - v) / (vo - vc)
        resample = resample_evenly
        if by_movement:                                                            # fingers and rotation weighted as in the DTW, smoothed over 0.1 s
            x = np.hstack([np.clip(u, -.5, 2)[s:e] / math.sqrt(5), rotation_matrix(c.rot[s:e]) / math.sqrt(8)])
            speed = np.convolve(np.linalg.norm(np.gradient(x, axis=0), axis=1), np.ones(13) / 13, "same")
            at = places(speed, n, by_movement)
            resample = lambda x, n: resample_at(x, at)
        q = resample(c.rot[s:e], n)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        still = max(6, min(s, int(.35 * c.rate)))
        return {"lin": resample(u[s:e], n),                                        # finger values, no limits
                "cut": resample(np.clip(u, -.5, 2)[s:e], n),                       # limited as in the recorder
                "01": resample(np.clip(u, 0, 1)[s:e], n),
                "own": resample(((v.max(0) - v) / (np.ptp(v, 0) + .03))[s:e], n),       # each finger on its own range in this take
                "rest": np.median(u[:still], 0),                                   # finger values of the flat hand at the start
                "motion": np.hstack([rotation_matrix(q) / math.sqrt(8), resample(c.room[s:e], n) / math.sqrt(3)]),
                "seconds": (e - s) / c.rate}

    def recorder(c, n, vo=None, vc=None, median=MEDIAN):
        """Exactly what tools/dtw_core.py compares: 5 fingers, quaternion, acceleration."""
        t = c.t if vo is None else replace(c.t, v_open=list(vo), v_closed=list(vc), feats={})
        f = np.array(dc.features(t, dc.Config(frames=n, radius=max(1, round(.15 * n)), median_ms=median))["frames"])
        t.feats.clear()
        return f[:, [0, 1, 2, 3, 4, 8, 9, 10, 11, 12, 13, 14]]


# ------------------------------------------------------------------------------------- many takes -> arrays
class Set:
    """A batch of takes: s["lin"] [n, points, 5], s["motion"] [n, points, 12], s["y"] word index, s["number"], s["wear"], ..."""

    def __init__(s, arrays):
        s.a = arrays

    def __getitem__(s, k):
        return s.a[k]

    def __len__(s):
        return len(s.a["y"])

    def take(s, ix):
        ix = np.where(ix)[0] if np.asarray(ix).dtype == bool else np.asarray(ix, int)
        return Set({k: v[ix] for k, v in s.a.items()})

    def add(s, key, make):
        """Per-take features that a model needs; made once, then cut out by take()."""
        if key not in s.a:
            s.a[key] = make(s)
        return s.a[key]


def batch(clean, words, wearings, n, calibration=None, recorder=False, median=MEDIAN, by_movement=0.):
    """calibration: function Clean -> (open, fist) that replaces the take's own one."""
    rows = []
    for c in clean:
        cal = calibration(c) if calibration else (None, None)
        d = c.points(n, *cal, median, by_movement)
        if recorder:
            d["recorder"] = c.recorder(n, *cal, median)
        rows.append(d)
    a = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    a["y"] = np.array([words.index(c.rec.word) for c in clean])
    a["number"] = np.array([c.rec.number for c in clean])
    a["wear"] = np.array([wearings.index(c.wearing) for c in clean])
    a["id"] = np.arange(len(clean))
    return Set(a)


class Data:
    """Training takes at n points per sign. S: as recorded. old: the wearing's calibration replaced by the average of all others."""

    def __init__(d, clean, n=50, recorder=False, median=MEDIAN, by_movement=0.):
        d.clean, d.n, how = clean, n, (recorder, median, by_movement)
        d.words = sorted({c.rec.word for c in clean})
        d.wearings = sorted({c.wearing for c in clean}, key=lambda w: min(c.rec.stamp for c in clean if c.wearing == w))
        first = {w: next(c for c in clean if c.wearing == w) for w in d.wearings}
        d.levels = {w: (c.open, c.fist) for w, c in first.items()}                 # open and fist volts of each wearing
        d.S = batch(clean, d.words, d.wearings, n, None, *how)
        d.old = batch(clean, d.words, d.wearings, n, d.other_calibration, *how)

    def other_calibration(d, c):
        """Open and fist volts averaged over the wearings this take does not belong to."""
        o = [v for w, v in d.levels.items() if w != c.wearing]
        return np.mean([v[0] for v in o], 0), np.mean([v[1] for v in o], 0)


def label(w, clean=()):
    """A readable name for a wearing."""
    if w.startswith("round"):
        return "22-23 Dec, " + w
    s = min((c.rec.stamp for c in clean if c.wearing == w), default="")
    return f"{int(s[6:8])} Dec from {s[9:11]}:{s[11:13]}" if s else w
