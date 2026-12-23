"""Single models, each on its own: random filters (convolution), trees, small neural net, Gaussian process, order fingerprint."""
from core import *
from sklearn.linear_model import RidgeClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
SC = np.sqrt(np.r_[[.2] * 5, [1.] * 9, [.5] * 3] / 2.5)          # channels scaled like today's DTW cost
def sx(S, kind): return S.X[kind] * SC
def filt(X, seed=0, k=1500, dil=(1, 2, 4), wl=7):                # random filters: how often and how strongly each fires
    rg = np.random.default_rng(seed); o = []; c = X.shape[2]; kk = k // len(dil); T_ = X.shape[1]
    for d in dil:
        K = rg.normal(size=(wl, c, kk)); K -= K.mean(0) * (rg.random(kk) < .5); K *= rg.random((1, c, kk)) < .35
        y = np.einsum("nltc,tck->nlk", 3 * X[:, np.arange(T_ - (wl - 1) * d)[:, None] + np.arange(wl) * d], K, optimize=True); b = rg.normal(size=kk) * .6
        o += [(y > b).mean(1), y.max(1) * .3]
    return np.hstack(o)
def std(A, B): mu, sd = A.mean(0), A.std(0); sd = sd + .1 * np.median(sd) + 1e-9; return (A - mu) / sd, (B - mu) / sd
def ridge(A, y, B, nw, alpha=300.):                               # one-vs-rest ridge in the dual, fast for few takes
    A, B = std(A, B); u = np.unique(y); Y = np.where(y[:, None] == u, 1., -1.); m = Y.mean(0); K = A @ A.T; al = np.linalg.solve(K + alpha * np.eye(len(K)), Y - m); S = np.full((len(B), nw), -np.inf); S[:, u] = B @ (A.T @ al) + m; return S
def conv(kinds=("own",), seed=0, alpha=300.): return lambda tr, te, nw: ridge(np.hstack([filt(sx(tr, k), seed) for k in kinds]), tr.y, np.hstack([filt(sx(te, k), seed) for k in kinds]), nw, alpha)
def quant(X):
    o = []
    for x in (X, np.diff(X, axis=1)):
        for k in (1, 2, 4, 8):
            for s in np.array_split(np.arange(x.shape[1]), k): o.append(np.quantile(x[:, s], np.linspace(0, 1, max(2, len(s) // 6 + 1)), axis=1).transpose(1, 0, 2).reshape(len(x), -1))
    return np.hstack(o)
def trees(kind="01", n=400):
    def m(tr, te, nw): c = ExtraTreesClassifier(n, max_features="sqrt", n_jobs=8, random_state=0).fit(quant(sx(tr, kind)), tr.y); S = np.full((len(te.y), nw), -np.inf); S[:, c.classes_] = np.log(c.predict_proba(quant(sx(te, kind))) + 1e-3); return S
    return m
def dct(X, k=8): M = np.cos(np.pi * (np.arange(L)[:, None] + .5) * np.arange(k) / L) / math.sqrt(L); return np.einsum("ntc,tk->nkc", X, M).reshape(len(X), -1)
def nearest(f, kind="01"): return lambda tr, te, nw: byword(((f(sx(te, kind))[:, None] - f(sx(tr, kind))[None]) ** 2).sum(-1), tr.y, nw)
def net(kind="own"):
    def m(tr, te, nw):
        A, B = std(dct(sx(tr, kind), 12), dct(sx(te, kind), 12)); c = MLPClassifier((128,), alpha=1e-1, max_iter=200, random_state=0).fit(A, tr.y); S = np.full((len(B), nw), -np.inf); S[:, c.classes_] = np.log(c.predict_proba(B) + 1e-4); return S
    return m
def dtwm(kind="01", **k): return lambda tr, te, nw: byword(dtw(te.X[kind], tr.X[kind], **k), tr.y, nw)
def avg(*ms): return lambda tr, te, nw: sum(z(m(tr, te, nw)) for m in ms)
if __name__ == "__main__":
    evaluate("convolution, own range", conv(), True); evaluate("convolution, 0-1", conv(("01",)), True); evaluate("convolution, both scales", conv(("01", "own")), True)
    evaluate("trees (QUANT) 0-1", trees(), True, ("real", "fingers", "e1", "e2", "dict")); evaluate("trees (QUANT) own", trees("own"), True, ("real", "fingers", "e1", "e2", "dict"))
    evaluate("nearest on slow waves", nearest(dct)); evaluate("small neural net, own", net(), True, ("real", "fingers", "e1", "e2", "dict"))
    evaluate("AVERAGE: DTW 0-1 + convolution (last pick)", avg(dtwm("01"), conv()), True); evaluate("AVERAGE: DTW 0-1 + DTW own", avg(dtwm("01"), dtwm("own")))
