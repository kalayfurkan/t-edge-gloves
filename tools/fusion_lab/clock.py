"""Trees / convolution that read a take only after DTW has put it on the candidate word's clock.
Training: every take is shown dressed as its own word AND dressed as its look-alikes (label stays the true word), so the forest learns what a costume looks like."""
from ontop import *
class OnClock(Teach):
    def __init__(s, what="trees", K=5, imp=4, add_dtw=0., n=300, **k): k.setdefault("table", .25); k.setdefault("la", .2); k.setdefault("lb", .2); super().__init__(**k); s.what, s.K, s.imp, s.add, s.n = what, K, imp, add_dtw, n
    def dress(s, X, ti): return align(np.ascontiguousarray(X), np.ascontiguousarray(s.T[ti]), np.broadcast_to(W0, (len(X), L, 7)).copy())
    def fit(s, tr, nw):
        super().fit(tr, nw); X, y = s.tx, s.ty; pos = np.searchsorted(s.u, y); D = dtw(X, s.T); D[np.arange(len(X)), pos] = np.inf; near = np.argsort(D, 1)[:, :s.imp]; A = [s.dress(X, pos)] + [s.dress(X, near[:, k]) for k in range(min(s.imp, near.shape[1]))]; Y = np.tile(y, len(A)); A = np.concatenate(A) * SC
        if s.what == "trees": s.t = ExtraTreesClassifier(s.n, max_features="sqrt", n_jobs=8, random_state=0).fit(quant(A), Y)
        else:
            F = filt(A); s.mu, s.sd = F.mean(0), F.std(0); s.sd = s.sd + .1 * np.median(s.sd) + 1e-9; F = (F - s.mu) / s.sd; s.c = np.unique(Y); Z = np.where(Y[:, None] == s.c, 1., -1.); s.m0 = Z.mean(0); s.co = np.linalg.solve(F.T @ F + 600 * np.eye(F.shape[1]), F.T @ (Z - s.m0)) if len(F) > F.shape[1] else F.T @ np.linalg.solve(F @ F.T + 600 * np.eye(len(F)), Z - s.m0)
        return s
    def score(s, te, st=None):
        X = s.X(s.start(te.F["lin"], te.F["rest"][:, 0]) if st is None else app(te.F["lin"], st), te.M); D = dtw(X, s.T, w=s.W, B=s.B); K = min(s.K, len(s.T)); c = np.argsort(D, 1)[:, :K]; S = np.full((len(X), s.nw), -np.inf); S[:, s.u] = -1e3 - D
        for k in range(K):
            A = s.dress(X, c[:, k]) * SC; w = s.u[c[:, k]]; i = np.arange(len(X))
            if s.what == "trees": P = np.log(s.t.predict_proba(quant(A)) + 1e-3); p = P[i, np.searchsorted(s.t.classes_, w)]
            else: p = ((filt(A) - s.mu) / s.sd @ s.co + s.m0)[i, np.searchsorted(s.c, w)] * 3
            S[i, w] = p - s.add * D[i, c[:, k]]
        return S
if __name__ == "__main__":
    arena("trees that read on the word's clock", lambda: OnClock()); arena("trees on the clock + DTW cost inside", lambda: OnClock(add_dtw=30.)); arena("trees on the clock, more look-alikes", lambda: OnClock(imp=8, add_dtw=30.))
    arena("convolution on the clock", lambda: OnClock("conv")); arena("convolution on the clock + DTW cost inside", lambda: OnClock("conv", add_dtw=30.))
