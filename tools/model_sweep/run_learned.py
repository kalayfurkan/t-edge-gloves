"""Learned settings. Everything learned uses word pairs round1-round2 of OTHER words only (tested word left out completely)."""
from lab import *
import pickle, itertools
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
head()
GR = {"all": [[i] for i in range(5)] + [list(range(5, 14)), [14, 15, 16]], "fingers": [[i] for i in range(5)]}
_c = {}
def groups(te, tr, name):                                               # cost per sensor group, kept
    k = (id(te), id(tr))
    if k not in _c: _c[k] = [costs(np.ascontiguousarray(te.X[:, :, g]), np.ascontiguousarray(tr.X[:, :, g])).astype(np.float32) for g in GR["all" if tr.X.shape[2] > 5 else "fingers"]]
    return _c[k]
def ref(tr):                                                            # the clean opposite-round batch, used for learning on other words
    for f in TR:
        for t in TR[f]:
            for q, (a, b) in enumerate(TR[f][t]):
                if a is tr: return next(x for x in [TR[f]["all" if t == "errors" else t][q][1]])
def lwo(learn, score):
    """learn(tr, clean opposite takes, keep mask) -> params; score(tr, te subset, params) -> S"""
    def m(tr, te):
        o = ref(tr); S = np.full((len(te.X), NW), -np.inf)
        for w in np.unique(te.y):
            ix = te.y == w; prm = learn(tr, o, w); S[ix] = score(tr, te, prm)[ix]
        return S
    return m
def gdtw(te, tr, w, rad=15): return shp(warp(sum(a * c for a, c in zip(w, groups(te, tr, ""))).astype(float), rad, 0., 1.), te, tr)
base = lambda tr, te: byword(gdtw(te, tr, [1] * (7 if tr.X.shape[2] > 5 else 5)), tr.y)
run("reference", "DTW window 15", base)
# 1 finger / group weights from "differs between words / differs between takes of one word"
_g = {}
def gd(o, tr):
    k = (id(o), id(tr))
    if k not in _g: _g[k] = np.array([shp(warp(c.astype(float), 15, 0., 1.), o, tr) for c in groups(o, tr, "")])
    return _g[k]
def lw(pw):
    def learn(tr, o, w):
        D = gd(o, tr); k1, k2 = o.y != w, tr.y != w; same = o.y[k1][:, None] == tr.y[k2][None]; d = D[:, k1][:, :, k2]
        r = np.median(d[:, ~same], 1) / (d[:, same].mean(1) + 1e-4); v = r ** pw; return v / v.mean()
    return learn
_s = {}
def sw(tr, te, v):
    k = (id(tr), id(te), tuple(np.round(v, 3)))
    if k not in _s: _s[k] = byword(gdtw(te, tr, np.asarray(v, float)), tr.y)
    return _s[k]
run("weights", "learned sensor weights (A7)", lwo(lw(1.), sw)); run("weights", "learned sensor weights, stronger", lwo(lw(2.), sw))
print("   weights thumb index middle ring pinky rotation movement:", np.round(lw(1.)(TR["01"]["all"][0][0], TR["01"]["all"][0][1], -1), 2), np.round(lw(1.)(TR["own"]["all"][0][0], TR["own"]["all"][0][1], -1), 2))
for a, b in ((.5, 1), (2, 1), (1, .5), (1, 2), (1, 4), (.25, 1), (0, 1)): run("weights", f"rotation x{a}, movement x{b}", lambda tr, te: sw(tr, te, [1]*5 + [a, b]), ("01", "own"))
# 2 which moments count
def tw(fn):
    def m(tr, te): return byword(shp(warp(cost(te, tr) * fn[None, :, None], 15, 0., 1.), te, tr), tr.y)
    return m
t = np.linspace(0, 1, N)
run("moments", "cut first 25%", tw((t > .25) + 1e-3)); run("moments", "cut first 40%", tw((t > .4) + 1e-3)); run("moments", "only first 40%", tw((t < .4) + 1e-3)); run("moments", "end counts more", tw(.3 + 1.4 * t))
def lm(tr, o, w):
    C = cost(o, tr); k = np.arange(N); dg = C[:, k, k].reshape(len(o.y), len(tr.y), N); k1, k2 = o.y != w, tr.y != w; same = o.y[k1][:, None] == tr.y[k2][None]; d = dg[k1][:, k2]
    r = np.median(d[~same], 0) / (d[same].mean(0) + 5e-3); r = np.convolve(np.pad(r, 7, "edge"), np.ones(15) / 15, "valid"); return r / r.mean()
run("moments", "learned moment weights (A6)", lwo(lm, lambda tr, te, v: tw(v)(tr, te)))
print("   moment weights at 0,10..90%:", np.round(lm(TR["01"]["all"][0][0], TR["01"]["all"][0][1], -1)[::10], 2))
# 3 fairness between templates: some templates are "close to everything"
def cohort(tr, te, mode):
    n = 7 if tr.X.shape[2] > 5 else 5; D = np.log(gdtw(te, tr, [1] * n) + 1e-6); T = np.log(gdtw(tr, tr, [1] * n) + 1e-6); np.fill_diagonal(T, np.nan)
    near = lambda M: np.nanmean(np.sort(M, 1)[:, :5], 1); Z = D - near(T)[None] if mode == 1 else (D - np.nanmean(T, 1)) / np.nanstd(T, 1)
    return -np.log(np.maximum(1e-12, np.exp(-byword(np.exp(Z), tr.y))))
run("fairness", "minus distance to its 5 neighbours", lambda a, b: cohort(a, b, 1)); run("fairness", "scaled by template's own spread", lambda a, b: cohort(a, b, 2))
# 4 same word or not? judges on separate differences
def pf(te, tr):
    D = np.log(gd(te, tr) + 1e-4); E = np.log(np.array([shp(warp(c.astype(float), 0, 0., 1.), te, tr) for c in groups(te, tr, "")]) + 1e-4)
    d = np.abs(np.log(te.dur[:, None] / tr.dur[None])); t2 = np.log(gdtw(te, tr, [1] * len(D)) + 1e-4); return np.concatenate([D, E - D, d[None], t2[None]]).transpose(1, 2, 0)
_p = {}
def PF(te, tr):
    k = (id(te), id(tr)); 
    if k not in _p: _p[k] = pf(te, tr)
    return _p[k]
def judge(mk):
    def learn(tr, o, w): k1, k2 = o.y != w, tr.y != w; X = PF(o, tr)[k1][:, k2]; same = o.y[k1][:, None] == tr.y[k2][None]; return mk().fit(X.reshape(-1, X.shape[2]), same.ravel())
    def score(tr, te, c): X = PF(te, tr); p = c.predict_proba(X.reshape(-1, X.shape[2]))[:, 1].reshape(X.shape[:2]); return byword(1.0001 - p if False else np.exp(-np.log(p + 1e-4) + 0 * p) , tr.y)
    return lwo(learn, score)
from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler
run("judge", "same word? trees", judge(lambda: ExtraTreesClassifier(300, min_samples_leaf=3, class_weight="balanced", n_jobs=-1, random_state=0))); run("judge", "same word? straight-line rule", judge(lambda: make_pipeline(StandardScaler(), LogisticRegression(C=.05, class_weight="balanced"))))
# 5 learned map: shrink directions in which takes of ONE word differ
M = np.cos(np.pi * (np.arange(N)[:, None] + .5) * np.arange(10) / N); dc_ = lambda b: np.einsum("ntc,tk->nkc", b.X, M).reshape(len(b.X), -1)
def lmap(sh):
    def learn(tr, o, w):
        A, Bt = dc_(tr), dc_(o); d = np.array([Bt[i] - A[j] for i in range(len(o.y)) for j in range(len(tr.y)) if o.y[i] == tr.y[j] != w]); S = d.T @ d / len(d); S = (1 - sh) * S + sh * np.trace(S) / len(S) * np.eye(len(S)); e, V = np.linalg.eigh(S); return V / np.sqrt(e)
    def score(tr, te, L): a, b = dc_(tr) @ L, dc_(te) @ L; return byword(((b[:, None] - a) ** 2).sum(-1), tr.y)
    return lwo(learn, score)
run("learned map", "ignore what varies in one word (.1)", lmap(.1)); run("learned map", "same, softer (.4)", lmap(.4))
pickle.dump(OUT, open(pathlib.Path(__import__("tempfile").gettempdir()) / "sweep_o3.pkl", "wb"))
