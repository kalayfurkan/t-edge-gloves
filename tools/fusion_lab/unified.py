"""One model instead of several: glove (gain + offset per finger, learned while signing)  x  word (template)  x  tolerance map (Fuat's idea)  x  clock (DTW)."""
from suite import *
from selfcal import robust_ab, app
class One:
    native_fingers = True; fingers_only = False
    def __init__(s, la=2., clip=(-.25, 1.25), kind="cut", it=4, harmonise=True, nu=np.inf, sg=2., tol=False, cap=0., rad=8, each=False, soft=0.):
        s.la, s.clip, s.kind, s.it, s.h, s.nu, s.sg, s.tol, s.cap, s.rad, s.each, s.soft = la, clip, kind, it, harmonise, nu, sg, tol, cap, rad, each, soft
    def X(s, F, M): return np.concatenate([np.clip(F, *s.clip), M], -1)
    def fit(s, tr, nw):
        s.nw = nw; F, M, y, ses = tr.F[s.kind], tr.M, tr.y, tr.ses; R = np.unique(ses); s.ab = {r: np.tile([1., 0.], (5, 1)) for r in R}
        W1 = np.broadcast_to(W0, (len(F), L, 7)).copy()
        for it in range(s.it if s.h else 1):
            G = np.stack([app(F[i], s.ab[ses[i]]) for i in range(len(F))]); s.u, s.T, A, inv = average(s.X(G, M), y, it=3 if s.h else 6)
            if not s.h or len(R) < 2: break
            Au = align(np.ascontiguousarray(np.concatenate([F, M], 2)), s.T[inv].copy(), W1); many = np.bincount(inv)[inv] > 1
            for r in R:
                q = (ses == r) & many
                if q.sum() > 1: s.ab[r] = robust_ab(Au[q][:, :, :5].reshape(-1, 5), s.T[inv[q]][:, :, :5].reshape(-1, 5), s.la, s.la)
            m = np.mean([s.ab[r] for r in R], 0)
            for r in R: s.ab[r] = np.stack([s.ab[r][:, 0] / m[:, 0], (s.ab[r][:, 1] - m[:, 1]) / m[:, 0]], 1)
        s.tx, s.ty = s.X(G, M), y; s.W, s.B = np.broadcast_to(W0, (len(s.T), L, 7)).copy(), np.zeros((len(s.T), L)); s.capv = None if not s.cap else s.cap * np.r_[[1.] * 5, .2, .2]
        if s.tol:
            V, K = spread(s.T, A, inv, s.sg); ok = K > 1; v0 = V[ok].mean((0, 1)) + 1e-6; n = (K - 1)[:, None, None]
            v = (n * V + s.nu * v0) / (n + s.nu) if np.isfinite(s.nu) else np.broadcast_to(v0, V.shape); v = np.maximum(v, .15 * v0); s.W = np.ascontiguousarray(1 / (2 * v)); s.B = (DIM / 2 * np.log(v / v0)).sum(-1); s.capv = None if not s.cap else s.cap * 2 * v0 * DIM
        if s.fingers_only: s.W = s.W.copy(); s.W[:, :, 5:] = 0
        s.capv = None if s.capv is None else s.capv
        return s
    def listen(s, ctx):
        F, M = ctx.F[s.kind], ctx.M; T = s.T; D = dtw(s.X(F, M), T); k = D.argmin(1); A = align(np.ascontiguousarray(np.concatenate([F, M], 2)), T[k].copy(), np.broadcast_to(W0, (len(F), L, 7)).copy())
        return robust_ab(A[:, :, :5].reshape(-1, 5), T[k][:, :, :5].reshape(-1, 5), s.la, s.la)
    def score(s, te, st=None):
        F = te.F[s.kind] if st is None else app(te.F[s.kind], st); X = s.X(F, te.M); S = np.full((len(X), s.nw), -np.inf)
        if s.each:
            w = W0.copy(); w[5:] *= 0 if s.fingers_only else 1; return byword(dtw(X, s.tx, w=w, cap=s.capv, rad=s.rad), s.ty, s.nw)
        S[:, s.u] = -dtw(X, s.T, w=s.W, B=s.B, cap=s.capv, rad=s.rad); return S
if __name__ == "__main__":
    print("numbers are  fresh glove / after hearing 17 other signs")
    run("DTW 0-1 (last report)", plain("01"), B3); run("DTW as in the recorder", plain("cut"), B3) if False else None
    run("wrist teaches fingers", lambda: One(), B3); run("  + capped votes", lambda: One(cap=.3), B3); run("  + every take kept as template", lambda: One(each=True), B3)
    run("  + tolerance per sensor", lambda: One(tol=True), B3)
    for nu in (2, 6): run(f"  + your idea: tolerance per word, nu {nu}", lambda: One(tol=True, nu=nu), B3)
    run("  + your idea, nu 4, capped", lambda: One(tol=True, nu=4, cap=6), B3)
