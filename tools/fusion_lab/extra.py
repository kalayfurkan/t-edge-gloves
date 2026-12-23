"""Side questions for the report, rounds 1-3 only: how fast does the glove tune itself, how early is a word known, do strangers slip in."""
from wild import *
from ontop import *
import json
F_ = lambda: Teach(table=.25, la=.2, lb=.2)
def curve(mk, ks, sev, S=REAL, P=P3, H=H3, rounds=(1, 2, 3), test=(1, 2, 3), rep=6, nbad=3, last=None):
    """one-finger words after hearing k random signs of this wearing"""
    o = {k: [] for k in ks}
    for r in test:
        trr = [q for q in rounds if (q != r if last is None else q < r)]; tr = cat([H.make(S, q)[0] for q in trr]); m = mk().fit(tr, H.n); mr = mk().fit(S.take(np.where(np.isin(S.ses, trr))[0]), NW); rq = np.where(S.ses == r)[0]; rg = np.random.default_rng(r)
        for b in range(nbad if sev else 1):
            full = S
            if sev:
                Bq = badcal(S, P, r, np.random.default_rng(1000 * r + b), sev); full = Set({k: v.copy() for k, v in S.F.items()}, S.M, S.y, S.ses, S.dur)
                for k in full.F: full.F[k][rq] = Bq.F[k]
            te = H.make(full, r)[0]
            for k in ks:
                for _ in range(1 if k in (0, len(rq)) else rep): st = None if k == 0 else mr.listen(full.take(rg.choice(rq, min(k, len(rq)), replace=False))); o[k].append((m.score(te, st).argmax(1) == te.y).mean())
    return {k: float(np.mean(v)) for k, v in o.items()}
@njit(parallel=True, cache=True, fastmath=True)
def openend(X, nx, T, w, rad):
    """distance of the first nx frames to the best-matching beginning of every template"""
    n, m = len(X), len(T); O = np.empty((n, m)); Lt = T.shape[1]
    for k in prange(n * m):
        a, b = k // m, k % m; prev = np.full(Lt + 1, np.inf); prev[0] = 0.; d = np.empty(7)
        for i in range(nx[a]):
            cur = np.full(Lt + 1, np.inf)
            for j in range(max(0, i - rad), min(Lt, i + rad + 1)):
                d[:] = 0.
                for c in range(17): e = X[a, i, c] - T[b, j, c]; d[GI_[c]] += e * e
                s = 0.
                for g in range(7): s += w[g] * d[g]
                cur[j+1] = s + min(prev[j], prev[j+1], cur[j])
            prev = cur
        O[a, b] = prev[1:].min() / nx[a]
    return O
def early(S=REAL, rounds=(1, 2, 3), test=(1, 2, 3), last=None):
    fr = np.arange(.1, 1.01, .05); R = []
    for r in test:
        trr = [q for q in rounds if (q != r if last is None else q < r)]; m = F_().fit(S.take(np.where(np.isin(S.ses, trr))[0]), NW); te = S.take(np.where((S.ses == r) & np.isin(S.y, m.u))[0]); X = np.ascontiguousarray(m.X(m.start(te.F["lin"], te.F["rest"][:, 0]), te.M))
        for f in fr: p = m.u[openend(X, np.full(len(X), max(2, int(round(f * L)))), np.ascontiguousarray(m.T), W0, 8).argmin(1)]; R += [(f, words[a], a == b, float(du)) for a, b, du in zip(te.y, p, te.dur)]
    return R
def strangers(name, mk, S=REAL, rounds=(1, 2, 3), test=(1, 2, 3), last=None, quiet=False):
    """every word is a stranger once: it is removed from the training set, then signed. Known signs and strangers get a confidence = best score."""
    kn, un = [], []
    for r in test:
        trr = [q for q in rounds if (q != r if last is None else q < r)]
        for g in np.array_split(np.random.default_rng(3).permutation(NW), 5):
            tr = S.take(np.where(np.isin(S.ses, trr) & ~np.isin(S.y, g))[0]); te = S.take(np.where(S.ses == r)[0]); s = mk().fit(tr, NW).score(te); s[~np.isfinite(s)] = -np.inf; b = s.max(1); ok = np.isin(te.y, tr.y); kn += list(b[ok]); un += list(b[np.isin(te.y, g)])
    kn, un = np.array(kn), np.array(un); e = eer(kn, un); th = np.percentile(kn, 5)
    if not quiet: print(f"   {name:40} strangers slip in {100*(un >= th).mean():5.1f}% when 95% of known signs are accepted; equal-error {100*e:4.1f}%", flush=True)
    return e, kn, un
if __name__ == "__main__":
    out = {}
    print("one-finger words after hearing k signs"); ks = (0, 1, 2, 3, 5, 8, 12, 18)
    for sev in (0, 2.5): c = curve(F_, ks, sev); out[f"curve{sev}"] = c; print("  calibration", "normal" if not sev else "bad", {k: round(v * 100, 1) for k, v in c.items()}, flush=True)
    E_ = early(); fr = sorted({round(e[0], 2) for e in E_}); print("known after x% of the sign:", {f: round(100 * np.mean([e[2] for e in E_ if round(e[0], 2) == f])) for f in fr}); out["early"] = [(float(a), b, bool(c), d) for a, b, c, d in E_]
    print("strangers"); 
    for n, mk in (("DTW as in the recorder", plain("cut")), ("convolution", lambda: M0(conv(("cut",)))), ("trees", lambda: M0(trees("cut", 300))), ("vote: DTW + convolution", lambda: M0(avg(dtwm("cut"), conv(("cut",))))), ("FUSED", F_), ("FUSED + tolerance map", lambda: Teach(table=.25, la=.2, lb=.2, tol=True, nu=4))): out["str " + n] = strangers(n, mk)[0]
    json.dump(out, open("extra.json", "w"))
