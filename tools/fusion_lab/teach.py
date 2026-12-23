"""Three teachers for the finger scale, solved in one robust least-squares problem per finger:  u' = a*u + b
  calibration (open hand / fist): a = 1, b = 0 up to its known error        table: every take starts flat on the table
  wrist: the word is guessed from rotation and movement, its template says what the fingers should read"""
from arena import *
def solve(U, Tm, Wt, lam_a, lam_b, it=5, c=.35):
    """per finger: minimise sum w (a u + b - t)^2 / L  + lam_a (a-1)^2 + lam_b b^2, frames that do not fit count less"""
    ab = np.tile([1., 0.], (5, 1))
    for f in range(5):
        x, t, w0 = U[:, f], Tm[:, f], Wt[:, f]; w = w0.copy()
        for _ in range(it):
            H = np.array([[(w * x * x).sum(), (w * x).sum()], [(w * x).sum(), w.sum()]]) / L + np.diag([lam_a, lam_b]); ab[f] = np.linalg.solve(H, np.array([(w * x * t).sum(), (w * t).sum()]) / L + [lam_a, 0.]); r = ab[f, 0] * x + ab[f, 1] - t; w = w0 / (1 + (r / c) ** 2)
        ab[f, 0] = max(ab[f, 0], .2)
    return ab
class Teach(One):
    def __init__(s, la=1., lb=1., table=.5, tw=6., first="wrist", rounds=3, clip=(-.25, 1.25), it=4, **k):
        super().__init__(la=la, clip=clip, kind="lin", it=it, **k); s.lb, s.table, s.tw, s.first, s.rounds = lb, table, tw, first, rounds
    def start(s, F, Rst):                                        # fresh glove: calibration corrected by the table pose of this very take
        return F + s.table * (s.rest - Rst)[:, None] if s.table else F
    def fit(s, tr, nw):
        s.nw = nw; F, M, y, ses, Rr = tr.F["lin"], tr.M, tr.y, tr.ses, tr.F["rest"][:, 0]; R = np.unique(ses); s.ab = {r: np.tile([1., 0.], (5, 1)) for r in R}; W1 = np.broadcast_to(W0, (len(F), L, 7)).copy()
        for it in range(s.it):
            G = np.stack([app(F[i], s.ab[ses[i]]) for i in range(len(F))]); s.rest = np.median(np.stack([app(Rr[i], s.ab[ses[i]]) for i in range(len(F))]), 0); s.u, s.T, A, inv = average(s.X(G, M), y, it=3)
            if len(R) < 2 or not s.h: break
            Au = align(np.ascontiguousarray(np.concatenate([F, M], 2)), s.T[inv].copy(), W1); many = np.bincount(inv)[inv] > 1
            for r in R:
                q = (ses == r) & many
                if q.sum() > 1: s.ab[r] = s.fitab(Au[q][:, :, :5], s.T[inv[q]][:, :, :5], Rr[ses == r])
            m = np.mean([s.ab[r] for r in R], 0)
            for r in R: s.ab[r] = np.stack([s.ab[r][:, 0] / m[:, 0], (s.ab[r][:, 1] - m[:, 1]) / m[:, 0]], 1)
        s.finish(s.X(G, M), y, A, inv); return s
    def finish(s, X, y, A, inv):
        s.tx, s.ty = X, y; s.W, s.B = np.broadcast_to(W0, (len(s.T), L, 7)).copy(), np.zeros((len(s.T), L)); s.capv = None if not s.cap else s.cap * np.r_[[1.] * 5, .2, .2]
        if s.tol:
            V, K = spread(s.T, A, inv, s.sg); ok = K > 1; v0 = V[ok].mean((0, 1)) + 1e-6; n = (K - 1)[:, None, None]; v = (n * V + s.nu * v0) / (n + s.nu) if np.isfinite(s.nu) else np.broadcast_to(v0, V.shape); v = np.maximum(v, .15 * v0); s.W = np.ascontiguousarray(1 / (2 * v)); s.B = (DIM / 2 * np.log(v / v0)).sum(-1); s.capv = None if not s.cap else s.cap * 2 * v0 * DIM
        if s.fingers_only: s.W = s.W.copy(); s.W[:, :, 5:] = 0
    def fitab(s, U, Tm, Rst):
        """U, Tm [n, L, 5] on the word clock; Rst [n, 5] table pose. The clipped ends of the template cannot teach a slope, so they count little."""
        w = np.where((Tm <= s.clip[0] + .02) | (Tm >= s.clip[1] - .02), .3, 1.); U_, T_, w_ = U.reshape(-1, 5), Tm.reshape(-1, 5), w.reshape(-1, 5)
        if s.tw: U_ = np.concatenate([U_, Rst]); T_ = np.concatenate([T_, np.repeat(s.rest[None], len(Rst), 0)]); w_ = np.concatenate([w_, np.full(Rst.shape, s.tw)])
        return solve(U_, T_, w_, s.la, s.lb)
    def listen(s, ctx):
        F, M, Rst = ctx.F["lin"], ctx.M, ctx.F["rest"][:, 0]; raw = np.ascontiguousarray(np.concatenate([F, M], 2)); ab = None; W1 = np.broadcast_to(W0, (len(F), L, 7)).copy()
        for k in range(s.rounds):
            w = W0.copy(); X = s.X(s.start(F, Rst) if ab is None else app(F, ab), M)
            if k == 0 and s.first == "wrist": w[:5] *= .15
            g = dtw(X, s.T, w=w).argmin(1); w1 = W1.copy(); w1[:, :, :5] *= .15 if k == 0 else 1.
            # path from the corrected signal, values from the raw one
            both = np.ascontiguousarray(np.concatenate([X, raw[:, :, :5]], 2)); A = align_carry(both, s.T[g].copy(), w1); ab = s.fitab(A[:, :, 17:], s.T[g][:, :, :5], Rst)
        return ab
    def score(s, te, st=None):
        X = s.X(s.start(te.F["lin"], te.F["rest"][:, 0]) if st is None else app(te.F["lin"], st), te.M); S = np.full((len(X), s.nw), -np.inf); S[:, s.u] = -dtw(X, s.T, w=s.W, B=s.B, cap=s.capv, rad=s.rad); return S
@njit(parallel=True, cache=True, fastmath=True)
def align_carry(X, T, w, rad=8):
    """X has 5 extra raw channels that are carried along the path of the first 17"""
    n = len(X); O = np.empty((n, T.shape[1], X.shape[2])); 
    for p in prange(n):
        x, t = X[p], T[p]; Lx, Lt = x.shape[0], t.shape[0]; D = np.full((Lx + 1, Lt + 1), np.inf); D[0, 0] = 0.; d = np.empty(7)
        for i in range(Lx):
            for j in range(max(0, i - rad), min(Lt, i + rad + 1)):
                d[:] = 0.
                for c in range(17): e = x[i, c] - t[j, c]; d[GI_[c]] += e * e
                q = 0.
                for g in range(7): q += w[p, j, g] * d[g]
                D[i+1, j+1] = q + min(D[i, j], D[i, j+1], D[i+1, j])
        i, j = Lx, Lt; out = np.zeros((Lt, X.shape[2])); cnt = np.zeros(Lt)
        while i > 0 and j > 0:
            out[j-1] += x[i-1]; cnt[j-1] += 1; a, b, e = D[i-1, j-1], D[i-1, j], D[i, j-1]
            if a <= b and a <= e: i -= 1; j -= 1
            elif b <= e: i -= 1
            else: j -= 1
        for j in range(Lt): O[p, j] = out[j] / max(cnt[j], 1.)
    return O
if __name__ == "__main__":
    arena("teachers: calibration + wrist (no table)", lambda: Teach(table=0, tw=0)); arena("teachers: calibration + table", lambda: Teach(table=.5, rounds=0) if 0 else Teach(table=.5, tw=0))
    arena("teachers: all three", lambda: Teach())
    for t in (.25, .75): arena(f"all three, table counts {t}", lambda: Teach(table=t))
    for l in (.2, 4.): arena(f"all three, calibration pull {l}", lambda: Teach(la=l, lb=l))
    arena("all three, first guess with all sensors", lambda: Teach(first="all")); arena("all three + your tolerance map (nu 4)", lambda: Teach(tol=True, nu=4)); arena("all three + tolerance map, capped", lambda: Teach(tol=True, nu=4, cap=6)); arena("all three + capped votes", lambda: Teach(cap=.3))
