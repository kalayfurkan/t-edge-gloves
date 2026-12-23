"""Fuat's idea: find what stays the same in a word and what wanders. All takes of a word are rewritten on one shared clock (DTW average),
then every moment x sensor cell gets its own tolerance = how much the takes disagree there."""
from core import *
from single import *
@njit(cache=True, fastmath=True)
def _align1(x, t, w, rad, pen, out, cnt):
    Lx, C = x.shape; Lt = t.shape[0]; D = np.full((Lx + 1, Lt + 1), np.inf); D[0, 0] = 0.; d = np.empty(7)
    for i in range(Lx):
        for j in range(max(0, i - rad), min(Lt, i + rad + 1)):
            d[:] = 0.
            for c in range(C): e = x[i, c] - t[j, c]; d[GI_[c]] += e * e
            s = 0.
            for g in range(7): s += w[j, g] * d[g]
            D[i+1, j+1] = s + min(D[i, j], D[i, j+1] + pen, D[i+1, j] + pen)
    i, j = Lx, Lt; out[:] = 0.; cnt[:] = 0.
    while i > 0 and j > 0:
        for c in range(C): out[j-1, c] += x[i-1, c]
        cnt[j-1] += 1
        a, b, e = D[i-1, j-1], D[i-1, j] + pen, D[i, j-1] + pen
        if a <= b and a <= e: i -= 1; j -= 1
        elif b <= e: i -= 1
        else: j -= 1
    for j in range(Lt):
        for c in range(C): out[j, c] /= max(cnt[j], 1.)
@njit(parallel=True, cache=True, fastmath=True)
def align(X, T, w, rad=8, pen=0.):
    """take p rewritten on the clock of template p"""
    n = len(X); O = np.empty((n, T.shape[1], X.shape[2])); 
    for p in prange(n): c = np.empty(T.shape[1]); _align1(X[p], T[p], w[p], rad, pen, O[p], c)
    return O
def smooth(x, sg, ax):
    if sg <= 0: return x
    r = int(3 * sg + 1); k = np.exp(-.5 * (np.arange(-r, r + 1) / sg) ** 2); n = x.shape[ax]; M = np.array([[k[a - b + r] if abs(a - b) <= r else 0 for b in range(n)] for a in range(n)]); M /= M.sum(1, keepdims=True); return np.moveaxis(np.tensordot(M, np.moveaxis(x, ax, 0), 1), 0, ax)
def grp(d2): return np.stack([d2[..., GI == g].sum(-1) for g in range(7)], -1)
def average(X, y, w=W0, it=6, rad=8):
    """-> words u, templates M [w,L,17], takes on the word's clock A [n,L,17], own index"""
    u, inv = np.unique(y, return_inverse=True); ww = np.broadcast_to(w, (len(X), L, 7)).copy()
    M = np.array([X[inv == k][0] for k in range(len(u))])
    if len(X) > len(u):                                         # start from the most typical take
        for k in range(len(u)):
            q = np.where(inv == k)[0]
            if len(q) > 2: D = dtw(X[q], X[q], w=w, rad=rad); M[k] = X[q[D.sum(1).argmin()]]
    n = np.bincount(inv)[:, None, None]
    for _ in range(it): A = align(np.ascontiguousarray(X), M[inv].copy(), ww, rad); M = np.zeros_like(M); np.add.at(M, inv, A); M /= n
    A = align(np.ascontiguousarray(X), M[inv].copy(), ww, rad); return u, M, A, inv
def spread(M, A, inv, sg=2.):
    """mean squared disagreement per word, moment, group and degree of freedom (unbiased), plus number of takes"""
    K = np.bincount(inv); R = np.zeros((len(M), L, 7)); np.add.at(R, inv, grp((A - M[inv]) ** 2)); R = smooth(R, sg, 1) / DIM; return R / np.maximum(K - 1, 1)[:, None, None], K
def tolerance(tr_X, y, nu=4., sg=2., prior="sensor", w=W0, floor=.15):
    u, M, A, inv = average(tr_X, y, w); V, K = spread(M, A, inv, sg); ok = K > 1; v0 = V[ok].mean((0, 1)) if prior == "sensor" else smooth(V[ok].mean(0), 2, 0)
    v = ((K - 1)[:, None, None] * V + nu * v0) / ((K - 1)[:, None, None] + nu) if np.isfinite(nu) else np.broadcast_to(v0, V.shape).copy()
    return u, M, np.maximum(v, floor * v0), v0
def tolm(kind="01", nu=4., sg=2., prior="sensor", beta=1., cap=0., rad=8):
    def m(tr, te, nw):
        u, M, v, v0 = tolerance(tr.X[kind], tr.y, nu, sg, prior); w = 1 / (2 * v); B = beta * (DIM / 2 * np.log(v / v0)).sum(-1)
        D = dtw(te.X[kind], M, w=w, B=B, rad=rad, cap=None if not cap else cap * 2 * v0 * DIM); S = np.full((len(te.y), nw), -np.inf); S[:, u] = -D; return S
    return m
def avgm(kind="01"):
    def m(tr, te, nw): u, M, A, i = average(tr.X[kind], tr.y); S = np.full((len(te.y), nw), -np.inf); S[:, u] = -np.log(dtw(te.X[kind], M)); return S
    return m
