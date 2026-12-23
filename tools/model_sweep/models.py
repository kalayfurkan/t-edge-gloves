"""Building blocks: descriptions of a take, classifiers, trees, filters, letters, probability models."""
from lab import *
import zlib, pickle
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import RidgeClassifier, LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.gaussian_process import GaussianProcessClassifier

NA = 30
_ac = {}
def aug(tr, seed=0, n=NA):                                               # training takes + copies with simulated glove errors
    key = (id(tr), seed, n)
    if key not in _ac:
        rg = np.random.default_rng(100 + seed); fx = next(f for f in TR for t in TR[f] for a, _ in TR[f][t] if a is tr)
        ps = tr.ps + [corrupt(p, rg) for p in tr.ps for _ in range(n)]
        _ac[key] = B(ps, np.r_[tr.y, np.repeat(tr.y, n)], fx, "fingers" if tr.X.shape[2] == 5 else "all")
    return _ac[key]
def clf(make, f, a=True, std=True):
    def m(tr, te):
        t = aug(tr) if a else tr; A, Bt = f(t), f(te)
        if std: mu, sd = A.mean(0), A.std(0); sd = sd + .1 * np.median(sd) + 1e-9; A, Bt = (A - mu) / sd, (Bt - mu) / sd
        c = make().fit(A, t.y); S = np.full((len(Bt), NW), -np.inf)
        S[:, c.classes_] = c.decision_function(Bt) if hasattr(c, "decision_function") and not isinstance(c, HistGradientBoostingClassifier) else np.log(c.predict_proba(Bt) + 1e-3)
        return S
    return m
flat = lambda b: b.X[:, ::4].reshape(len(b.X), -1)
# ---- descriptions
def stats(b):
    x = b.X; d = np.diff(x, axis=1); zc = lambda v: (np.diff(np.sign(v - v.mean(1, keepdims=True)), axis=1) != 0).sum(1)
    return np.hstack([x.mean(1), x.std(1), x.max(1), x.min(1), np.abs(d).sum(1), x[:, -10:].mean(1), x.argmax(1) / N, x.argmin(1) / N, np.log1p(zc(x)), d.max(1), d.min(1), b.dur[:, None]])
def quant(b):                                                            # QUANT: sorted values inside halves, quarters, eighths
    o = []
    for x in (b.X, np.diff(b.X, axis=1)):
        for k in (1, 2, 4, 8):
            for s in np.array_split(np.arange(x.shape[1]), k): o.append(np.quantile(x[:, s], np.linspace(0, 1, max(2, len(s) // 8 + 1)), axis=1).transpose(1, 0, 2).reshape(len(x), -1))
    return np.hstack(o)
def dct(k): 
    M = np.cos(np.pi * (np.arange(N)[:, None] + .5) * np.arange(k) / N); return lambda b: np.einsum("ntc,tk->nkc", b.X, M).reshape(len(b.X), -1)
def haar(b):
    o, x = [], b.X[:, np.linspace(0, N - 1, 64).astype(int)]
    while x.shape[1] > 1: o.append(((x[:, ::2] - x[:, 1::2]) / 2 ** .5).reshape(len(x), -1)); x = (x[:, ::2] + x[:, 1::2]) / 2 ** .5
    return np.hstack(o + [x[:, 0]])
def sig(level, time=True):
    def f(b):
        x = b.X - b.X[:, :1]
        if time: x = np.concatenate([x, np.broadcast_to(np.linspace(0, .5, N)[None, :, None], x.shape[:2] + (1,))], 2)
        x = np.concatenate([np.zeros_like(x[:, :1]), b.X[:, :1] @ np.eye(b.X.shape[2], x.shape[2]), x + b.X[:, :1] @ np.eye(b.X.shape[2], x.shape[2])], 1)   # start point counts too
        d = np.diff(x, axis=1); n, T, c = d.shape; s1 = np.zeros((n, c)); s2 = np.zeros((n, c, c)); s3 = np.zeros((n, c, c, c))
        for t in range(T):
            e = d[:, t]; ee = np.einsum("ni,nj->nij", e, e)
            if level > 2: s3 += np.einsum("nij,nk->nijk", s2, e) + np.einsum("ni,njk->nijk", s1, ee) / 2 + np.einsum("nij,nk->nijk", ee, e) / 6
            s2 += np.einsum("ni,nj->nij", s1, e) + ee / 2; s1 += e
        return np.hstack([s1] + [np.sign(q) * np.abs(q) ** (1 / p) for p, q in ((2, s2.reshape(n, -1)), (3, s3.reshape(n, -1)))[:level - 1]])
    return f
def cov(b):
    x = np.concatenate([b.X, np.broadcast_to(np.linspace(-.3, .3, N)[None, :, None], b.X.shape[:2] + (1,))], 2); x = x - x.mean(1, keepdims=True)
    C = np.einsum("nti,ntj->nij", x, x) / N + 1e-3 * np.eye(x.shape[2]); w, V = np.linalg.eigh(C); L = np.einsum("nij,nj,nkj->nik", V, np.log(w), V); i, j = np.triu_indices(L.shape[1])
    return np.hstack([L[:, i, j] * np.where(i == j, 1, 2 ** .5), b.X.mean(1) * 3])
def linsys(b):                                                           # x[t+4] = A x[t] + c, the matrix describes the sign
    o = []
    for x in b.X:
        Z = np.hstack([x[:-4], np.full((N - 4, 1), .3)]); o.append(np.linalg.solve(Z.T @ Z + .05 * np.eye(Z.shape[1]), Z.T @ x[4:]).ravel())
    return np.array(o)
def reservoir(seed, n=300, read="model"):
    def f(b):
        rg = np.random.default_rng(seed); Wi = rg.uniform(-1, 1, (b.X.shape[2], n)) * 1.5; Wr = rg.normal(size=(n, n)) * (rg.random((n, n)) < .1); Wr *= .9 / np.abs(np.linalg.eigvals(Wr)).max()
        h = np.zeros((len(b.X), n)); H = []
        for t in range(N): h = .7 * h + .3 * np.tanh(b.X[:, t] @ Wi + h @ Wr); H.append(h)
        H = np.array(H).transpose(1, 0, 2); return np.hstack([H[:, 24::25].reshape(len(H), -1), H.mean(1)])
    return f
def hyper(b, D=8000):
    rg = np.random.default_rng(3); c = b.X.shape[2]; Wp = rg.normal(size=(c, D)) * 6; ph = rg.uniform(0, 6.28, D); tm = rg.normal(size=D) * 4
    return np.sign(np.cos(np.einsum("ntc,cd->ntd", b.X[:, ::4], Wp) + ph + np.linspace(0, 1, 25)[None, :, None] * tm).sum(1))
endp = lambda b: b.X[:, -10:].mean(1); 
def rocket(seed, k=2000):
    def f(b):
        rg = np.random.default_rng(seed); o = []; c = b.X.shape[2]; X = b.X * 3
        for d in (1, 2, 4, 8):
            K = rg.normal(size=(9, c, k // 4)); K -= K.mean(0) * (rg.random(k // 4) < .5); K *= rg.random((1, c, k // 4)) < max(.35, 1.5 / c)
            y_ = np.einsum("nltc,tck->nlk", X[:, np.arange(N - 8 * d)[:, None] + np.arange(9) * d], K, optimize=True); bi = rg.normal(size=k // 4) * .6
            o += [(y_ > bi).mean(1), y_.max(1) * .3]
        return np.hstack(o)
    return f
def hydra(seed, g=48, k=8):                                              # filters compete, count the winners
    def f(b):
        rg = np.random.default_rng(seed); o = []; c = b.X.shape[2]
        for x in (b.X, np.diff(b.X, axis=1, append=b.X[:, -1:]) * 8):
            for d in (1, 2, 4, 8):
                K = rg.normal(size=(9, c, g * k)); K -= K.mean(0); K *= np.repeat(rg.random((1, c, g)) < max(.35, 1.5 / c), k, 2)
                y_ = np.einsum("nltc,tck->nlk", x[:, np.arange(N - 8 * d)[:, None] + np.arange(9) * d], K, optimize=True).reshape(len(x), -1, g, k)
                o.append(np.sqrt((y_ * (y_ == y_.max(3, keepdims=True)) * (y_ > 0)).sum(1)).reshape(len(x), -1))
        return np.hstack(o)
    return f
def shapelets(tr, te, seed=0, k=1500, cl=None):                         # random pieces of training takes: how close does each come, and when
    rg = np.random.default_rng(seed); c = tr.X.shape[2]; F = {0: [], 1: []}
    for _ in range(k):
        i, L, d = rg.integers(len(tr.X)), 11, rg.choice([1, 2, 4]); s = rg.integers(N - (L - 1) * d); ch = rg.random(c) < max(.4, 1.5 / c); ch[rg.integers(c)] = True
        S = tr.X[i, s + np.arange(L) * d][:, ch]
        for q, b in enumerate((tr, te)):
            w = b.X[:, np.arange(N - (L - 1) * d)[:, None] + np.arange(L) * d][:, :, :, ch]; D = ((w - S) ** 2).sum((2, 3)); F[q] += [np.sqrt(D.min(1)), D.argmin(1) / N * .3]
    return np.array(F[0]).T, np.array(F[1]).T
def shp_m(tr, te):
    a, b = shapelets(tr, te); mu, sd = a.mean(0), a.std(0) + 1e-3; a, b = (a - mu) / sd, (b - mu) / sd; c = RidgeClassifier(alpha=300).fit(a, tr.y); S = np.full((len(b), NW), -np.inf); S[:, c.classes_] = c.decision_function(b); return S
# ---- letters
from sklearn.cluster import KMeans
def letters(tr, te, k=24):
    km = KMeans(k, n_init=4, random_state=0).fit(tr.X[:, ::2].reshape(-1, tr.X.shape[2])); f = lambda b: km.predict(b.X[:, ::2].reshape(-1, b.X.shape[2])).reshape(len(b.X), -1); return f(tr), f(te), km.cluster_centers_
def edit(tr, te):
    a, b, C = letters(tr, te); G = np.sqrt(((C[:, None] - C) ** 2).sum(-1)); return byword(shp(dtw(G[b[:, None, :, None], a[None, :, None, :]].reshape(-1, 50, 50).astype(float) ** 2, 8, .002) + 1e-6, te, tr), tr.y)
def bag(tr, te):
    a, b, C = letters(tr, te); k = len(C); f = lambda s: np.hstack([np.stack([(s == q).mean(1) for q in range(k)], 1), np.stack([((s[:, :-3] * k + s[:, 3:]) == q).mean(1) for q in range(k * k)], 1)]); A, Bt = np.sqrt(f(a)), np.sqrt(f(b)); return byword(2.001 - Bt @ A.T, tr.y)
def zipd(tr, te):
    f = lambda b: [bytes(np.clip(np.round(x[::3].T * 24 + 64), 1, 127).astype(np.uint8)) for x in b.X]; a, b = f(tr), f(te); z = lambda s: len(zlib.compress(s, 9)); za, zb = [z(s) for s in a], [z(s) for s in b]
    return byword(np.array([[(z(s + t) - min(u, v)) / max(u, v) for t, u in zip(a, za)] for s, v in zip(b, zb)]) + .01, tr.y)
# ---- probability
def hmm(tr, te, K=12, stay=.75):                                        # left-to-right states, tolerance shared by all words
    sg = None; T = []
    seg = np.array_split(np.arange(N), K); mu = np.stack([tr.X[:, s].mean(1) for s in seg], 1); r = np.stack([tr.X[:, s] - tr.X[:, s].mean(1, keepdims=True) for s in seg[:-1] if len(s) == len(seg[-1])], 1)
    va = r.reshape(-1, tr.X.shape[2]).var(0) + tr.X.reshape(-1, tr.X.shape[2]).var(0) * .15
    E_ = -.5 * (((te.X[:, None, :, None] - mu[None, :, None]) ** 2) / va).sum(-1)         # te, tr, t, state
    lp = np.full(E_.shape[:2] + (K,), -np.inf); lp[:, :, 0] = E_[:, :, 0, 0]
    for t in range(1, N): mv = np.concatenate([np.full(lp.shape[:2] + (1,), -np.inf), lp[:, :, :-1]], 2); lp = np.maximum(lp + math.log(stay), mv + math.log(1 - stay)) + E_[:, :, t]
    S = np.full((len(te.X), NW), -np.inf)
    for c in np.unique(tr.y): S[:, c] = lp[:, tr.y == c, -1].max(1) / N
    return S
