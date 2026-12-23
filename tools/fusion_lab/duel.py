"""Important = constant within the word AND different from its look-alike. After DTW, the best few candidates fight duels: two words are put on one clock,
everything they share cancels out exactly, and only the cells where they really differ (relative to the tolerance there) decide."""
from teach import *
from tol import _align1
@njit(parallel=True, cache=True, fastmath=True)
def duel_scores(X, T, W, cand, rad, power):
    """X [n,L,17], T [w,L,17], W [w,L,7], cand [n,k]. -> wins [n,k] : summed evidence of each candidate against the others"""
    n, k = cand.shape; Lt = T.shape[1]; C = X.shape[2]; out = np.zeros((n, k))
    for a in prange(n):
        Xa = np.empty((k, Lt, C)); cnt = np.empty(Lt)
        for u in range(k): _align1(X[a], T[cand[a, u]], W[cand[a, u]], rad, 0., Xa[u], cnt)      # the take on every candidate's clock
        Tb = np.empty((Lt, C)); e = np.empty(7)
        for u in range(k):
            for v in range(k):
                if u == v: continue
                p, q = cand[a, u], cand[a, v]; _align1(T[q], T[p], W[p], rad, 0., Tb, cnt)          # rival on u's clock
                s = 0.; nrm = 0.
                for j in range(Lt):
                    for g in range(7):
                        w = .5 * (W[p, j, g] + W[q, j, g]); dd = 0.; ru = 0.; rv = 0.
                        for c in range(C):
                            if GI_[c] == g: dd += (Tb[j, c] - T[p, j, c]) ** 2; ru += (Xa[u, j, c] - T[p, j, c]) ** 2; rv += (Xa[u, j, c] - Tb[j, c]) ** 2
                        f = dd ** power                             # power > 0: look harder where the two words differ most
                        s += w * f * (rv - ru); nrm += w * f * dd
                s /= nrm + 1e-9                                  # +1 = exactly u, -1 = exactly the rival
                out[a, u] += s; out[a, v] -= s
    return out
class Duel(Teach):
    def __init__(s, K=4, power=0., mix=0., **k): super().__init__(**k); s.K, s.power, s.mix = K, power, mix
    def score(s, te, st=None):
        S = super().score(te, st); X = np.ascontiguousarray(s.X(s.start(te.F["lin"], te.F["rest"][:, 0]) if st is None else app(te.F["lin"], st), te.M)); c = np.argsort(-S[:, s.u], 1)[:, :s.K]; w = duel_scores(X, np.ascontiguousarray(s.T), np.ascontiguousarray(s.W), c, s.rad, s.power)
        O = S - 1e3; i = np.arange(len(X))[:, None]; O[i, s.u[c]] = w + s.mix * (-S[i, s.u[c]]) * -1; return O
if __name__ == "__main__":
    import collections
    # who is to blame in the one-finger words?
    m = lambda: Teach(table=.25); bl, tk, tot = collections.Counter(), collections.Counter(), 0; nm = ["thumb", "index", "middle", "ring", "pinky"]
    for r in (1, 2, 3):
        trr = [q for q in (1, 2, 3) if q != r]; tr = cat([H3.make(REAL, q)[0] for q in trr]); te, A = H3.make(REAL, r); M_ = m().fit(tr, H3.n); mr = m().fit(REAL.take(np.where(s3 != r)[0]), NW); st = mr.listen(REAL.take(np.where(s3 == r)[0])); p = M_.score(te, st).argmax(1)
        for y_, g in zip(te.y[p != te.y], p[p != te.y]):
            d = [f for f in range(5) if H3.w[y_][f] != H3.w[g][f]]; tot += 1
            if len(d) == 1 and H3.fam[y_] == H3.fam[g]: f = d[0]; bl[nm[f]] += 1; tk[(f"round {r}", nm[f], words[H3.w[y_][f]] + ">" + words[H3.w[g][f]])] += 1
            elif len(d) == 2: bl[" + ".join(nm[f] for f in d)] += 1
    print("mistakes:", tot, "of", 3 * H3.n, dict(bl)); print(tk.most_common(12))
    arena("three teachers, table .25 (reference)", lambda: Teach(table=.25))
    for pw in (0., .5, 1.): arena(f"duel of the best 4, focus {pw}", lambda: Duel(power=pw, table=.25))
    arena("duel of the best 4 + tolerance map (your idea, sharpened)", lambda: Duel(power=0., table=.25, tol=True, nu=4)); arena("duel focus .5 + tolerance map", lambda: Duel(power=.5, table=.25, tol=True, nu=4)); arena("duel of the best 2", lambda: Duel(K=2, table=.25))
