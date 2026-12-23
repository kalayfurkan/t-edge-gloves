"""Word and glove error are guessed TOGETHER: every candidate word may claim 'this glove reads the finger a bit off' (gain a, offset b per finger),
but pays for the excuse:  cost = DTW mismatch after the correction + lam * (size of the correction).  The more signs the glove has heard, the dearer excuses get."""
from teach import *
@njit(parallel=True, cache=True, fastmath=True)
def excuse(X, Xr, T, w, la, lb, lo, hi, rad=8, its=3, c0=.35):
    """X clipped features, Xr the same fingers unclipped; T templates. returns D [n, m]"""
    n, m, Lx, Lt = len(X), len(T), X.shape[1], T.shape[1]; out = np.empty((n, m))
    for k in prange(n * m):
        p, b_ = k // m, k % m; x, t, xr = X[p], T[b_], Xr[p]; D = np.full((Lx + 1, Lt + 1), np.inf); D[0, 0] = 0.; d = np.empty(7)
        for i in range(Lx):
            for j in range(max(0, i - rad), min(Lt, i + rad + 1)):
                d[:] = 0.
                for c in range(17): e = x[i, c] - t[j, c]; d[GI_[c]] += e * e
                s = 0.
                for g in range(7): s += w[g] * d[g]
                D[i+1, j+1] = s + min(D[i, j], D[i, j+1], D[i+1, j])
        i, j, P = Lx, Lt, 0; I = np.empty(Lx + Lt, np.int64); J = np.empty(Lx + Lt, np.int64)
        while i > 0 and j > 0:
            I[P], J[P] = i - 1, j - 1; P += 1; a_, b2, e = D[i-1, j-1], D[i-1, j], D[i, j-1]
            if a_ <= b2 and a_ <= e: i -= 1; j -= 1
            elif b2 <= e: i -= 1
            else: j -= 1
        tot = D[Lx, Lt] / Lx
        for f in range(5):
            old = 0.
            for q in range(P): e = x[I[q], f] - t[J[q], f]; old += w[f] * e * e
            old /= Lx; a, b = 1., 0.
            for it in range(its):
                sxx, sx, s1, sxt, st = 0., 0., 0., 0., 0.
                for q in range(P):
                    xx, tt = xr[I[q], f], t[J[q], f]; r = a * xx + b - tt; v = 1. / (1. + (r / c0) ** 2) if it else 1.
                    if tt <= lo + .02 or tt >= hi - .02: v *= .3
                    sxx += v * xx * xx; sx += v * xx; s1 += v; sxt += v * xx * tt; st += v * tt
                A, B, C, E1, E2 = w[f] * sxx / Lx + la, w[f] * sx / Lx, w[f] * s1 / Lx + lb, w[f] * sxt / Lx + la, w[f] * st / Lx; det = A * C - B * B; a = (E1 * C - B * E2) / det; b = (A * E2 - B * E1) / det
                if a < .3: a = .3
            new = 0.
            for q in range(P): e = min(max(a * xr[I[q], f] + b, lo), hi) - t[J[q], f]; new += w[f] * e * e
            new = new / Lx + la * (a - 1) ** 2 + lb * b * b
            if new < old: tot += new - old
        out[p, b_] = tot
    return out
class Excuse(Teach):
    def __init__(s, l0=.05, grow=.05, ra=1., **k): k.setdefault("table", .25); k.setdefault("la", .2); k.setdefault("lb", .2); super().__init__(**k); s.l0, s.grow, s.ra = l0, grow, ra
    def listen(s, ctx): return super().listen(ctx), len(ctx.y)
    def score(s, te, st=None):
        F = s.start(te.F["lin"], te.F["rest"][:, 0]) if st is None else app(te.F["lin"], st[0]); l = s.l0 + (0 if st is None else s.grow * st[1]); X = s.X(F, te.M); w = W0.copy()
        if s.fingers_only: w[5:] = 0
        S = np.full((len(X), s.nw), -np.inf); S[:, s.u] = -excuse(np.ascontiguousarray(X), np.ascontiguousarray(np.clip(F, -1.5, 3.)), np.ascontiguousarray(s.T), w, l * s.ra, l, *s.clip); return S
if __name__ == "__main__":
    for l0, g in ((.02, .02), (.05, .05), (.1, .1), (.2, .2)): arena(f"excuse price {l0}, +{g} per sign", lambda: Excuse(l0, g))
    arena("excuse price .05, table .5", lambda: Excuse(.05, .05, table=.5)); arena("excuse price .05, no table", lambda: Excuse(.05, .05, table=0))
