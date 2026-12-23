"""The detective. DTW dresses a take up as every candidate word; a judge looks at the leftover map (moment x sensor) and decides whether it is that word.
The judge is trained on imaginary words made from the TRAINING rounds only: templates from some rounds, takes from another."""
from hands import *
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from scipy.optimize import minimize
@njit(parallel=True, fastmath=True, cache=True)
def leftovers(X, T, w, rad, NB):
    """for all pairs: squared leftover per time bin and group, signed finger leftover per bin, stretch per bin. Bins follow the template's clock."""
    n, Lx, C = X.shape; m, Lt, _ = T.shape; R2 = np.zeros((n, m, NB, 7), np.float32); R1 = np.zeros((n, m, NB, 5), np.float32); ST = np.zeros((n, m, NB), np.float32); DD = np.empty((n, m))
    for k in prange(n * m):
        a, b = k // m, k % m; D = np.full((Lx + 1, Lt + 1), np.inf); D[0, 0] = 0.; d = np.empty(7)
        for i in range(Lx):
            for j in range(max(0, i - rad), min(Lt, i + rad + 1)):
                d[:] = 0.
                for c in range(C): e = X[a, i, c] - T[b, j, c]; d[GI_[c]] += e * e
                s = 0.
                for g in range(7): s += w[g] * d[g]
                D[i+1, j+1] = s + min(D[i, j], D[i, j+1], D[i+1, j])
        DD[a, b] = D[Lx, Lt] / Lx; i, j = Lx, Lt; cnt = np.zeros(NB)
        while i > 0 and j > 0:
            q = (j - 1) * NB // Lt; cnt[q] += 1
            for c in range(C):
                e = X[a, i-1, c] - T[b, j-1, c]; R2[a, b, q, GI_[c]] += e * e
                if c < 5: R1[a, b, q, c] += e
            u, v, z_ = D[i-1, j-1], D[i-1, j], D[i, j-1]
            if u <= v and u <= z_: i -= 1; j -= 1
            else:
                ST[a, b, q] += 1
                if v <= z_: i -= 1
                else: j -= 1
        for q in range(NB):
            if cnt[q] > 0:
                for g in range(7): R2[a, b, q, g] /= cnt[q]
                for g in range(5): R1[a, b, q, g] /= cnt[q]
                ST[a, b, q] /= cnt[q]
    return R2, R1, ST, DD
SG = np.r_[[.12] * 5, .1, .1]                                    # typical leftover size per group, only for scaling
def feats(X, T, NB=10, what="full"):
    R2, R1, ST, DD = leftovers(np.ascontiguousarray(X), np.ascontiguousarray(T), W0, 8, NB); n, m = DD.shape; r = R2 / SG ** 2
    if what == "sq": return r.reshape(n, m, -1), DD
    r = np.sqrt(r); a = [r.reshape(n, m, -1)]                     # size of the misfit per bin and sensor
    mean = np.sqrt((R2 / SG ** 2).mean(2)); top = r.max(2); sg = R1.mean(2) / .12
    a += [mean, top, sg, np.abs(sg), ST, ST.mean(2, keepdims=True), np.sqrt(DD)[..., None] * 5, np.sort(mean[..., :5], -1)[..., ::-1], (R1 / .12).std(2)]
    return np.concatenate(a, 2).astype(np.float32), DD
class Gym:                                                       # imaginary training pairs
    def __init__(g, S, rounds, NB, what, fr=None, mr=None, base=None, warm=.5, nneg=40, seed=0):
        fr, mr = fr or FROLE, mr or MROLE; rg = np.random.default_rng(seed); g.F, g.Y, g.D, g.id, g.w = [], [], [], [], []; ix = {(c, r): np.where((S.y == c) & (S.ses == r))[0][0] for c in set(fr) | set(mr) for r in rounds}; t = 0
        for r in rounds:
            oth = np.where(np.isin(S.ses, [q for q in rounds if q != r]))[0]; m = (base or One)().fit(S.take(oth), NW); pos = {c: i for i, c in enumerate(m.u)}; st = m.listen(S.take(np.where(S.ses == r)[0]))
            A = np.array([(ix[c, r], ix[d, r]) for c in fr for d in mr]); TT = np.concatenate([m.T[[pos[c] for c in fr for d in mr]][:, :, :5], m.T[[pos[d] for c in fr for d in mr]][:, :, 5:]], 2); nf, nm = len(fr), len(mr)
            for state in (None, st):
                U = S.F[m.kind][A[:, 0]] if state is None else app(S.F[m.kind][A[:, 0]], state); X = m.X(U, S.M[A[:, 1]]); Ft, DD = feats(X, TT, NB, what)
                for i in range(len(X)):
                    a, b = i // nm, i % nm; hard = np.r_[np.arange(nf) * nm + b, a * nm + np.arange(nm)]; near = np.argsort(DD[i])[:15]; c = np.unique(np.r_[hard, near, rg.choice(len(TT), nneg, replace=False)])
                    g.F.append(Ft[i, c]); g.Y.append(c == i); g.id.append(np.full(len(c), t)); g.w.append(np.stack([c // nm, c % nm], 1)); t += 1
        g.F, g.Y, g.id, g.w = np.concatenate(g.F), np.concatenate(g.Y), np.concatenate(g.id), np.concatenate(g.w); g.n = t
def listwise(g, l2=1e-3, nonneg=True, x0=None):                 # importance of every moment x sensor cell, learned so that the right word wins
    F, id_, y = g.F.astype(np.float64), g.id, g.Y; mu = F.mean(0) * 0; sd = F.std(0) + 1e-6; F = F / sd; k = F.shape[1]
    def f(w):
        s = -F @ w; mx = np.full(g.n, -np.inf); np.maximum.at(mx, id_, s); e = np.exp(s - mx[id_]); Z = np.bincount(id_, e, g.n); p = e / Z[id_]; loss = -np.log(p[y] + 1e-300).mean() + l2 * ((w - w.mean()) ** 2).sum(); G = -(F.T @ (p - y)) / g.n * 1.0; return loss, G + 2 * l2 * (w - w.mean())
    r = minimize(f, np.full(k, .3), jac=True, method="L-BFGS-B", bounds=[(0, None)] * k if nonneg else None, options=dict(maxiter=300)); return r.x / sd
_J = {}
class Detective(One):
    """judge: 'map' = one learned importance map, 'linear' = signed evidence too, 'boost' / 'trees' = trees read the leftover map"""
    def __init__(s, judge="map", NB=10, l2=1e-2, base=None, gym=None, mixd=0., key="", **k): super().__init__(**k); s.judge, s.NB, s.l2, s.base, s.gymk, s.mixd, s.key = judge, NB, l2, base, gym or {}, mixd, key; s.what = "sq" if judge == "map" else "full"
    def fit(s, tr, nw):
        super().fit(tr, nw); R = tuple(sorted(set(tr.ses))); k = (R, s.judge, s.NB, s.l2, s.fingers_only, s.key, str(s.gymk))
        if k not in _J:
            src = GYMSRC[0]; g = Gym(src, R, s.NB, s.what, base=s.base, **s.gymk); F = g.F
            if s.fingers_only: F = F.copy(); F[:, s.mask()] = 0; g.F = F
            if s.judge in ("map", "linear"): _J[k] = listwise(g, s.l2, s.judge == "map")
            else:
                c = HistGradientBoostingClassifier(max_iter=200, learning_rate=.08, max_leaf_nodes=15, l2_regularization=5., random_state=0) if s.judge == "boost" else ExtraTreesClassifier(300, min_samples_leaf=5, max_features=.3, n_jobs=8, random_state=0, class_weight="balanced_subsample"); _J[k] = c.fit(F, g.Y)
        s.j = _J[k]; return s
    def mask(s):                                                 # columns that use rotation or movement (for the fingers-only test)
        n = s.NB; c = np.zeros(n * 7, bool).reshape(n, 7); c[:, 5:] = True; c = c.ravel()
        if s.what == "sq": return c
        g7 = np.r_[np.zeros(5, bool), True, True]; return np.concatenate([c, g7, g7, np.zeros(10, bool), np.zeros(n + 1, bool), [True], np.zeros(5, bool), np.zeros(5, bool)])
    def score(s, te, st=None):
        F_ = te.F[s.kind] if st is None else app(te.F[s.kind], st); X = s.X(F_, te.M); S = np.full((len(X), s.nw), -np.inf)
        for q in np.array_split(np.arange(len(X)), max(1, len(X) // 60)):
            if len(q) == 0: continue
            f, DD = feats(X[q], s.T, s.NB, s.what); sh = f.shape
            if s.fingers_only: f[:, :, s.mask()] = 0
            if s.judge in ("map", "linear"): v = -(f @ s.j)
            else: p = s.j.predict_proba(f.reshape(-1, sh[2]))[:, 1].reshape(sh[:2]); v = np.log(p + 1e-6) - np.log(1 - p + 1e-6)
            S[np.ix_(q, s.u)] = v - s.mixd * DD * 100
        return S
GYMSRC = [REAL]
if __name__ == "__main__":
    from t3 import both
    both("fused (reference)", lambda: One())
    for l in (1e-3, 1e-2, 1e-1): both(f"detective: one importance map, l2 {l}", lambda: Detective("map", l2=l))
    both("detective: signed evidence, l2 1e-2", lambda: Detective("linear", l2=1e-2)); both("detective: signed evidence, l2 1e-1", lambda: Detective("linear", l2=1e-1))
    both("detective: boosted trees read the misfit", lambda: Detective("boost")); both("detective: extra trees read the misfit", lambda: Detective("trees"))
