"""Shared base of the fused-model experiments, 23 December 2026 (Fuat, 20 words, 4 rounds). Findings: docs/model ideas.md and docs/report/.
Needs numpy, scipy, numba, scikit-learn. Reads recordings/ directly and is fixed to these four rounds, so later recordings change nothing.

  models   single (convolution, trees) | tol (tolerance map, Fuat's idea) | unified (wrist teaches the fingers) | teach (three teachers)
           excuse (FINAL MODEL: three teachers + a word pays for blaming the glove) | wild, duel, judge, neural, ontop, clock (other mixtures)
  tests    suite (made-up words), hands (words that differ in one finger), arena (all tests in one line), extra (unknown words, half signs), nocal (no calibration)
  results  recorder_dtw (the recorder's real DTW, any number of points per sign)
           exam4 (trained on rounds 1-3, asked round 4 once), nocal4, cv4 (each round against the others), final_numbers
  python tools\\fusion_lab\\exam4.py takes about 12 minutes, nocal4 5, cv4 16, final_numbers 6. excuse, nocal, teach ... run their own comparison on rounds 1-3.

Saved results: cv4.json (80 takes, each round against the others), nocal4.json (old calibration), final_numbers.json (unknown words, half signs),
  exam4.json + exam4_extra.json (round 4, once), practice_rounds123.json (59 versions on rounds 1-3). In them: real = real signs; dict, fresh, warm,
  bfresh, bwarm = made-up words, never quote these as accuracy.

Rounds 1-3 were for exploring; round 4 was opened by exam4.py alone, after every setting was fixed.
A take = L frames x 17 numbers: 5 fingers | 9 rotation-matrix entries | 3 room acceleration. GROUPS = 5 fingers, rotation, movement."""
import os, sys, math, pathlib, warnings, time
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")
import numpy as np
from numba import njit, prange
from scipy.stats import norm
warnings.filterwarnings("ignore")
HERE = pathlib.Path(__file__).resolve().parent
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import dtw_core as dc, model_lab as ml
L = 50
GI = np.array([0, 1, 2, 3, 4] + [5] * 9 + [6] * 3)          # channel -> group
DIM = np.array([1, 1, 1, 1, 1, 3, 3.])                      # real degrees of freedom of each group
FING = np.arange(5)

def rs(x, n=None):
    n = n or L; m = len(x); step = (m - 1) / (n - 1)
    w = np.maximum(0, 1 - np.abs(np.arange(n)[:, None] * step - np.arange(m)[None]) / max(1.0, step))
    w[0] = 0; w[0, 0] = 1; w[-1] = 0; w[-1, -1] = 1
    return (w / w.sum(1, keepdims=True)) @ x
def rmat(q):
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y), 2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x), 2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], -1)
def prep(t):
    n = len(t.t); rate = (n - 1) / t.t[-1]; k0 = max(3, min(n // 4, round(.1 * rate))); nm = max(1, round(.17 * rate))
    v = np.stack([dc.centred_median([r[f] for r in t.v], nm) for f in range(5)], 1)
    vo, vc = np.array(t.v_open), np.array(t.v_closed); q, acc = np.array(t.q), np.array(t.acc) / dc.G
    f = ml.qrot(q[:k0], [1., 0, 0]).sum(0); psi = math.atan2(f[1], f[0]); qa = ml.qmul([math.cos(-psi/2), 0, 0, math.sin(-psi/2)], q)
    r = qa[:k0] * np.sign(qa[:k0] @ qa[0])[:, None]; r = r.mean(0) / np.linalg.norm(r.mean(0))
    rot, room = ml.qmul(qa, ml.qconj(r)), ml.qrot(qa, acc)
    for i in range(1, n):
        if rot[i] @ rot[i-1] < 0: rot[i] *= -1
    g = ml.qrot(ml.qconj(q), [0, 0, -1.]); u = np.clip((vo - v) / (vo - vc), -.5, 2.)
    s, e = dc._trim_range(u.tolist(), g.tolist(), acc.tolist(), rate)
    return dict(n=n, rate=rate, s=s, e=e, v=v, vo=vo, vc=vc, rot=rot, room=room, dur=(e - s) / rate, k0=k0, raw=np.array(t.v), name=t.name, word=t.word)
def flex(p, kind="01"):
    s, e = p["s"], p["e"]; v = p["v"]
    if kind == "01": u = np.clip((p["vo"] - v) / (p["vo"] - p["vc"]), 0, 1)
    elif kind == "cut": u = np.clip((p["vo"] - v) / (p["vo"] - p["vc"]), -.5, 2)
    elif kind == "own": u = (v.max(0) - v) / (np.ptp(v, 0) + .03)
    elif kind == "volt": u = (p["vo"] - v) / .12
    elif kind == "lin": u = (p["vo"] - v) / (p["vo"] - p["vc"])
    elif kind == "rest": return np.repeat(np.median((p["vo"] - v[:max(6, min(s, int(.35 * p["rate"])))]) / (p["vo"] - p["vc"]), 0)[None], L, 0)
    return rs(u[s:e])
def motion(p):
    s, e = p["s"], p["e"]; q = rs(p["rot"][s:e]); q /= np.linalg.norm(q, axis=1, keepdims=True)
    return np.hstack([rmat(q) / math.sqrt(8), rs(p["room"][s:e]) / math.sqrt(3)])       # squared distance = today's rotation / movement cost
def corrupt(p, rg, sev=1.):
    """A copy of a take with glove errors: calibration off, middle finger drop-outs, hand lay differently on the table, uneven speed."""
    p = dict(p); n = p["n"]; v = p["v"].copy()
    p["vo"] = p["vo"] + rg.normal(0, .025 * sev, 5); p["vc"] = np.minimum(p["vc"] + rg.normal(0, .025 * sev, 5), p["vo"] - .04)
    for _ in range(rg.integers(0, 3)): a = rg.integers(0, n); v[a:a + int(rg.uniform(.2, .3) * p["rate"]), 2] -= rg.uniform(.02, .10) * sev
    ax = rg.normal(size=3); ax /= np.linalg.norm(ax); th = abs(rg.normal(0, math.radians(8 * sev))); tw = np.r_[math.cos(th/2), math.sin(th/2) * ax]; rot = ml.qmul(p["rot"], tw)
    s, e = p["s"], p["e"]; j = min(.8, .4 * sev); k = np.cumsum(np.r_[0, rg.uniform(1 - j, 1 + j, 5)]); k = k / k[-1]; m = int((e - s) * rg.uniform(.85, 1.15))
    g = np.interp(np.interp(np.linspace(0, 1, m), np.linspace(0, 1, 6), k), np.linspace(0, 1, e - s), np.arange(s, e))
    f = lambda x: np.stack([np.interp(g, np.arange(n), x[:, c]) for c in range(x.shape[1])], 1)
    v, rot, room = f(v), f(rot), f(p["room"]); rot /= np.linalg.norm(rot, axis=1, keepdims=True)
    p.update(v=v, rot=rot, room=room, n=m, s=0, e=m, dur=m / p["rate"]); return p

LAST = "2026-12-22T22:19"                                       # calibration of round 4; anything later is a new recording
def load(*dirs):
    """"snap" = rounds 1 and 2, "snap3" = round 3, "snap4" = round 4"""
    want = {r for d in dirs for r in {"snap": (1, 2), "snap3": (3,), "snap4": (4,)}[d]}
    old = [dc.load_take(f, word=f.parent.name) for f in (ROOT / "recordings").glob("*/*.csv") if f.stem[-15:] < "20261223_02"]       # newer files are not even opened
    return sorted((t for t in old if t.meta["cal_time"] <= LAST and session(t) in want), key=lambda t: (t.word, t.stamp))
def session(t):
    c = t.meta["cal_time"]; return 1 if c < "2026-12-22T21:00" else 2 if c < "2026-12-22T21:42" else 3 if c < "2026-12-22T22:03" else 4

class Set:
    """A batch of takes. X[kind] = [n, L, 17]; y = word index; ses = round; dur = seconds."""
    def __init__(s, F, M, y, ses, dur, kinds=("01", "own", "cut")):
        s.F, s.M, s.y, s.ses, s.dur = F, M, np.asarray(y), np.asarray(ses), np.asarray(dur); s.X = {k: np.concatenate([F[k], M], 2) for k in kinds if k in F}
    def take(s, ix): return Set({k: v[ix] for k, v in s.F.items()}, s.M[ix], s.y[ix], s.ses[ix], s.dur[ix])
KINDS = ("01", "own", "cut", "volt", "lin", "rest")
def mkset(P, y, ses): return Set({k: np.array([flex(p, k) for p in P]) for k in KINDS}, np.array([motion(p) for p in P]), y, ses, [p["dur"] for p in P])

T3 = load("snap", "snap3"); words = np.unique([t.word for t in T3]); W = {w: i for i, w in enumerate(words)}; NW = len(words)
P3 = [prep(t) for t in T3]; y3 = np.array([W[t.word] for t in T3]); s3 = np.array([session(t) for t in T3])
REAL = mkset(P3, y3, s3)
def folds(ses, y, rounds=(1, 2, 3)):
    """test one round, train on the others; words without a training take are skipped"""
    out = []
    for r in rounds:
        tr = np.where(ses != r)[0]; te = np.where((ses == r) & np.isin(y, y[tr]))[0]; out.append((tr, te))
    return out
# ---- imaginary words: fingers of word a + movement of word b, both from the same round
GOOD = [c for c in range(NW) if all(((y3 == c) & (s3 == r)).sum() == 1 for r in (1, 2, 3))]; NG = len(GOOD)
def imagine(S, rounds, good=GOOD):
    ix = {(c, r): np.where((S.y == c) & (S.ses == r))[0][0] for c in good for r in rounds}
    a = [(ix[c, r], ix[d, r], i * len(good) + j, r) for r in rounds for i, c in enumerate(good) for j, d in enumerate(good)]; A = np.array(a)
    return Set({k: v[A[:, 0]] for k, v in S.F.items()}, S.M[A[:, 1]], A[:, 2], A[:, 3], (S.dur[A[:, 0]] + S.dur[A[:, 1]]) / 2)
IMG = imagine(REAL, (1, 2, 3)); NI = NG * NG

# ---------------------------------------------------------------- one general DTW
@njit(parallel=True, fastmath=True, cache=True)
def gdtw(X, T, Wt, Bi, cap, rad, pen):
    """X [n,L,C] against templates T [m,L,C]. Frame cost = sum over groups of Wt[m,j,g] * soft-capped squared distance + Bi[m,j]."""
    n, Lx, C = X.shape; m, Lt, _ = T.shape; G = Wt.shape[2]; out = np.empty((n, m)); gi = GI_
    for k in prange(n * m):
        a, b = k // m, k % m; prev = np.full(Lt + 1, np.inf); prev[0] = 0.; d = np.empty(G)
        for i in range(Lx):
            cur = np.full(Lt + 1, np.inf)
            for j in range(max(0, i - rad), min(Lt, i + rad + 1)):
                d[:] = 0.
                for c in range(C): e = X[a, i, c] - T[b, j, c]; d[gi[c]] += e * e
                s = Bi[b, j]
                for g in range(G):
                    q = d[g]
                    if cap[g] > 0: q = q * cap[g] / (q + cap[g])
                    s += Wt[b, j, g] * q
                cur[j + 1] = s + min(prev[j], prev[j + 1] + pen, cur[j] + pen)
            prev = cur
        out[a, b] = prev[Lt] / Lx
    return out
GI_ = GI.copy()
W0 = np.array([.2] * 5 + [1, .5]) / 2.5                     # today's weights
def dtw(X, T, w=None, B=None, cap=None, rad=8, pen=0.):
    m = len(T); w = W0 if w is None else np.asarray(w, float); w = np.broadcast_to(w, (m, T.shape[1], len(w) if w.ndim == 1 else w.shape[-1])) if w.ndim < 3 else w
    return gdtw(np.ascontiguousarray(X), np.ascontiguousarray(T), np.ascontiguousarray(w), np.zeros((m, T.shape[1])) if B is None else np.ascontiguousarray(B), np.zeros(7) if cap is None else np.asarray(cap, float), rad, pen)
def byword(D, ytr, nw, how="min"):
    S = np.full((len(D), nw), -np.inf)
    for c in np.unique(ytr):
        d = D[:, ytr == c]; S[:, c] = -np.log(np.maximum(d.min(1) if how == "min" else d.mean(1), 1e-12))
    return S
def z(S): f = np.where(np.isfinite(S), S, np.nan); return np.where(np.isfinite(S), (S - np.nanmean(f, 1, keepdims=True)) / np.nanstd(f, 1, keepdims=True), -np.inf)
# ---------------------------------------------------------------- the tests
_rg = np.random.default_rng(5); NC = 6
def errset(sev, P=P3, y=y3, s=s3, n=NC, seed=5):
    rg = np.random.default_rng(seed); return mkset([corrupt(p, rg, sev) for p in P for _ in range(n)], np.repeat(y, n), np.repeat(s, n))
ERR = {sev: errset(sev) for sev in (1.5, 2.5)}
VOC = [np.random.default_rng(100 + v).choice(NI, 50, replace=False) for v in range(20)]     # twenty imaginary 50-word dictionaries
def nofingers(S): return S
def only(S, what):
    Z = Set({k: v.copy() for k, v in S.F.items()}, S.M.copy(), S.y, S.ses, S.dur)
    if what == "fingers": Z.M[:] = 0
    if what == "movement":
        for k in Z.F: Z.F[k][:] = 0
    Z.X = {k: np.concatenate([Z.F[k], Z.M], 2) for k in Z.X}; return Z
REAL_F = only(REAL, "fingers")
def eer(kn, un): t = np.sort(np.r_[kn, un]); fr = np.array([(kn < x).mean() for x in t]); fa = np.array([(un >= x).mean() for x in t]); i = np.argmin(abs(fr - fa)); return (fr[i] + fa[i]) / 2
RES = {}
def evaluate(name, m, retrain=False, tracks=("real", "fingers", "e1", "e2", "dict", "all"), show=True, keep=True):
    """m(train Set, test Set, number of words) -> scores [test, words]"""
    r = {}; t0 = time.time()
    if "real" in tracks:
        ok, kn, un = [], [], []
        for tr, te in folds(s3, y3):
            S = m(REAL.take(tr), REAL.take(te), NW); Y = y3[te]; ok += list(S.argmax(1) == Y); i = np.arange(len(Y)); kn += list(S[i, Y]); U = S.copy(); U[i, Y] = -np.inf; un += list(U.max(1))
        r["real"] = np.mean(ok); r["n"] = len(ok); r["gap"] = eer(np.array(kn), np.array(un))
    if "fingers" in tracks: r["fingers"] = np.mean(np.concatenate([m(REAL_F.take(tr), REAL_F.take(te), NW).argmax(1) == y3[te] for tr, te in folds(s3, y3)]))
    for k, sev in (("e1", 1.5), ("e2", 2.5)):
        if k in tracks:
            o = []
            for tr, te in folds(s3, y3): e = ERR[sev].take((te[:, None] * NC + np.arange(NC)).ravel()); o += list(m(REAL.take(tr), e, NW).argmax(1) == e.y)
            r[k] = np.mean(o)
    if "dict" in tracks or "all" in tracks:
        full = None
        if not retrain or "all" in tracks: full = [(m(IMG.take(tr), IMG.take(te), NI), IMG.y[te]) for tr, te in folds(IMG.ses, IMG.y)]; r["all"] = np.mean(np.concatenate([S.argmax(1) == Y for S, Y in full])); r["Sall"] = full
        if "dict" in tracks:
            o, kn, un = [], [], []
            for v in VOC:
                for f, (tr, te) in enumerate(folds(IMG.ses, IMG.y)):
                    lut = np.full(NI, -1); lut[v] = np.arange(50)
                    if retrain:
                        a, b = IMG.take(tr[np.isin(IMG.y[tr], v)]), IMG.take(te[np.isin(IMG.y[te], v)]); a.y, b.y = lut[a.y], lut[b.y]; S, Y = m(a, b, 50), b.y
                    else: S, Y = full[f]; k = np.isin(Y, v); S, Y = S[k][:, v], lut[Y[k]]
                    o.append((S.argmax(1) == Y).mean()); i = np.arange(len(Y)); kn += list(S[i, Y]); U = S.copy(); U[i, Y] = -np.inf; un += list(U.max(1))
            r["dict"] = np.mean(o); r["dgap"] = eer(np.array(kn), np.array(un))
    if keep: RES[name] = r
    if show:
        f = lambda k: f"{r[k]*100:5.1f}" if k in r else "    -"
        print(f"{name:50} real {f('real')} | fingers {f('fingers')} | errors {f('e1')} {f('e2')} | 50 imaginary {f('dict')} | 324 {f('all')} | strangers slip in {f('gap')} {f('dgap')}  [{time.time()-t0:.0f}s]", flush=True)
    return r
