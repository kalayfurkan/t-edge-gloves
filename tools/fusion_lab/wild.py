from arena import *
class CovLens(One):
    """the ruler learns how the glove usually lies: finger errors that go together count once"""
    def __init__(s, sh=.3, **k): super().__init__(**k); s.sh = sh
    def fit(s, tr, nw):
        super().fit(tr, nw); u, T, A, inv = average(s.tx, s.ty, it=2); K = np.bincount(inv)[inv] > 1; r = (A - T[inv])[K][:, :, :5].reshape(-1, 5); C = r.T @ r / len(r) * 2; C = (1 - s.sh) * C + s.sh * np.diag(np.diag(C)) + .002 * np.eye(5); e, V = np.linalg.eigh(C); w = V / np.sqrt(e) @ V.T; s.Lm = np.eye(17); s.Lm[:5, :5] = w * math.sqrt(5 / np.trace(w @ w)); s.T0 = s.T; s.T = s.T @ s.Lm; return s
    def listen(s, ctx): T = s.T; s.T = s.T0; r = One.listen(s, ctx); s.T = T; return r
    def score(s, te, st=None): F = te.F[s.kind] if st is None else app(te.F[s.kind], st); S = np.full((len(F), s.nw), -np.inf); S[:, s.u] = -dtw(s.X(F, te.M) @ s.Lm, s.T, w=s.W); return S
class Jury(One):
    """400 jurors, each sees only a few sensors and a slice of the time (forest idea) and votes on the DTW-dressed take"""
    def __init__(s, K=400, NB=10, vote="hard", seed=0, **k): super().__init__(**k); s.K, s.NB, s.vote, s.seed = K, NB, vote, seed
    def score(s, te, st=None):
        F = te.F[s.kind] if st is None else app(te.F[s.kind], st); X = s.X(F, te.M); rg = np.random.default_rng(s.seed); M = np.zeros((s.K, s.NB, 7))
        for k in range(s.K): g = rg.choice(7, rg.integers(2, 6), replace=False); a = rg.integers(0, s.NB - 2); b = rg.integers(a + 3, s.NB + 1); M[k][a:b, g] = W0[g]
        S = np.full((len(X), s.nw), -np.inf)
        for q in np.array_split(np.arange(len(X)), max(1, len(X) // 60)):
            R2 = leftovers(np.ascontiguousarray(X[q]), np.ascontiguousarray(s.T), W0, 8, s.NB)[0].astype(float); D = np.tensordot(R2.reshape(len(q), len(s.T), -1), M.reshape(s.K, -1).T, 1)      # take, word, juror
            if s.vote == "hard": V = (D == D.min(1, keepdims=True)).mean(2) - 1e-3 * D.mean(2)
            else: E_ = D / (np.sort(D, 1)[:, :10].mean(1, keepdims=True) + 1e-4); V = -np.minimum(E_, 1.5).mean(2)
            S[np.ix_(q, s.u)] = V
        return S
class CoreRest(One):
    """Fuat's idea, literally. Per word: cells where the takes agree = core (strict, moment by moment). The rest is only compared as a summary (average level, highest, lowest), order ignored."""
    def __init__(s, share=.6, rest="summary", lam=1., nu=2., **k): super().__init__(**k); s.share, s.rest, s.lam, s.nu = share, rest, lam, nu
    def fit(s, tr, nw):
        super().fit(tr, nw); u, T, A, inv = average(s.tx, s.ty, it=2); V, K = spread(T, A, inv, 2.); v0 = V.mean((0, 1)) + 1e-6; n = (K - 1)[:, None, None]; v = (n * V / v0 + s.nu) / (n + s.nu); s.core = v <= np.quantile(v, s.share, axis=(1, 2), keepdims=True); s.Wc = np.ascontiguousarray(np.where(s.core, W0, 0.)); s.T = T; return s
    def score(s, te, st=None):
        F = te.F[s.kind] if st is None else app(te.F[s.kind], st); X = np.ascontiguousarray(s.X(F, te.M)); D = dtw(X, s.T, w=s.Wc) / (s.Wc.sum((1, 2)) / L)
        if s.rest != "ignore":                                   # dress the take up as the word, then summarise the wandering cells
            R = np.zeros_like(D); re = ~s.core
            for k in range(len(s.T)):
                A = align(X, np.repeat(s.T[k][None], len(X), 0), np.broadcast_to(W0, (len(X), L, 7)).copy())
                for g in range(7):
                    c = re[k, :, g]
                    if c.sum() < 3: continue
                    a, t = A[:, c][:, :, GI == g], s.T[k][c][:, GI == g]; f = lambda x: np.concatenate([x.mean(-2), x.max(-2), x.min(-2)], -1); R[:, k] += W0[g] * ((f(a) - f(t)) ** 2).sum(-1) / 3 * c.mean()
            D = D * (s.Wc.sum((1, 2)) / L) + s.lam * R
        S = np.full((len(X), s.nw), -np.inf); S[:, s.u] = -D; return S
class SoftClock(One):
    """attention instead of DTW: every moment of the word looks for its best match nearby, no strict order"""
    def __init__(s, tau=.01, lam=3., **k): super().__init__(**k); s.tau, s.lam = tau, lam
    def score(s, te, st=None):
        F = te.F[s.kind] if st is None else app(te.F[s.kind], st); X = s.X(F, te.M) * np.sqrt(W0[GI]); T = s.T * np.sqrt(W0[GI]); S = np.full((len(X), s.nw), -np.inf); t = np.arange(L) / L; Pn = s.lam * (t[:, None] - t) ** 2
        for q in np.array_split(np.arange(len(X)), max(1, len(X) // 12)):
            a = X[q]; d = (a ** 2).sum(-1)[:, None, :, None] + (T ** 2).sum(-1)[None, :, None, :] - 2 * np.einsum("nic,mjc->nmij", a, T, optimize=True); e = -(d + Pn) / s.tau; m1 = e.max(2, keepdims=True); m2 = e.max(3, keepdims=True); p = np.exp(e - m1); p /= p.sum(2, keepdims=True); p2 = np.exp(e - m2); p2 /= p2.sum(3, keepdims=True); S[np.ix_(q, s.u)] = -((p * d).sum(2).mean(2) + (p2 * d).sum(3).mean(2))
        return S
class ConvDetective(Detective):
    """convolution reads the misfit: random filters slide over (dressed take - word)"""
    def __init__(s, K=240, l2=1e-1, **k): super().__init__(judge="linear", l2=l2, key="conv%d" % K, **k); s.Kf = K
if __name__ == "__main__":
    arena("plain DTW as in the recorder", plain("cut")); arena("plain DTW 0-1 (my last pick's DTW)", plain("01"))
    arena("FUSED: wrist teaches fingers", lambda: One()); arena("FUSED + capped votes .3", lambda: One(cap=.3)); arena("FUSED, softer cut -.5..2", lambda: One(clip=(-.5, 2))); arena("FUSED + tolerance per sensor", lambda: One(tol=True))
    arena("your idea, soft: tolerance per word (nu 2)", lambda: One(tol=True, nu=2)); arena("your idea, soft + capped", lambda: One(tol=True, nu=4, cap=6))
    for sh in (.5, .75): arena(f"your idea, literal: core {sh:.0%} strict, rest ignored", lambda: CoreRest(sh, "ignore")); arena(f"your idea, literal: core {sh:.0%} strict, rest as summary", lambda: CoreRest(sh))
    arena("ruler that knows how the glove lies .3", lambda: CovLens(.3)); arena("ruler that knows how the glove lies .7", lambda: CovLens(.7))
    arena("jury of 400 small DTWs, one vote each", lambda: Jury()); arena("jury of 400 small DTWs, soft votes", lambda: Jury(vote="soft"))
    arena("soft clock (attention)", lambda: SoftClock()); arena("soft clock, looser", lambda: SoftClock(.03, 1.))
