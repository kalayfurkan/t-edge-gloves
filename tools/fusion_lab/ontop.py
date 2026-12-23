"""The three teachers as a first layer for ANY model, and the neural DTW on top of them."""
from teach import *
import neural
from neural import Lens, train_lens, fwd_bwd, ctx
class OnTop(Teach):
    """convolution / trees read the corrected signal instead of the raw one; optionally averaged with the fused DTW"""
    def __init__(s, what="conv", mix=False, **k): k.setdefault("table", .25); super().__init__(**k); s.what, s.mix = what, mix
    def fit(s, tr, nw):
        super().fit(tr, nw); X = s.tx * SC
        if s.what == "conv": F = filt(X); s.mu, s.sd = F.mean(0), F.std(0); s.sd = s.sd + .1 * np.median(s.sd) + 1e-9; s.A = (F - s.mu) / s.sd; s.c = np.unique(s.ty); Y = np.where(s.ty[:, None] == s.c, 1., -1.); s.m0 = Y.mean(0); s.co = s.A.T @ np.linalg.solve(s.A @ s.A.T + 300 * np.eye(len(X)), Y - s.m0)
        else: s.t = ExtraTreesClassifier(300, max_features="sqrt", n_jobs=8, random_state=0).fit(quant(X), s.ty)
        return s
    def score(s, te, st=None):
        X = s.X(s.start(te.F["lin"], te.F["rest"][:, 0]) if st is None else app(te.F["lin"], st), te.M) * SC; S = np.full((len(X), s.nw), -np.inf)
        if s.what == "conv": S[:, s.c] = (filt(X) - s.mu) / s.sd @ s.co + s.m0
        else: S[:, s.t.classes_] = np.log(s.t.predict_proba(quant(X)) + 1e-3)
        return z(S) + z(-np.log(-super().score(te, st) + 1e-9)) if s.mix else S
_NT = {}
class NeuralT(Teach):
    """network inside the DTW, trained end to end on imaginary words of the training rounds"""
    def __init__(s, key="a", nens=1, blend=0., gym=None, **kw): super().__init__(table=.25); s.key, s.kw, s.nens, s.blend, s.gym = key, kw, nens, blend, gym or {}
    def fit(s, tr, nw):
        super().fit(tr, nw); R = tuple(sorted(set(tr.ses))); k = (R, s.key)
        if k not in _NT: _NT[k] = [train_lens(neural.NSRC[0], R, seed=q, base=None, **s.kw) for q in range(s.nens)]
        s.lens = _NT[k]; return s
    def score(s, te, st=None):
        X = s.X(s.start(te.F["lin"], te.F["rest"][:, 0]) if st is None else app(te.F["lin"], st), te.M); cand = np.arange(len(s.T))[None].repeat(len(X), 0); D = 0
        for ln in s.lens: D = D + fwd_bwd(ln.f(X), ln.f(s.T), cand, 8, False)[0]
        S = np.full((len(X), s.nw), -np.inf); S[:, s.u] = -D / len(s.lens) + (s.blend * super().score(te, st)[:, s.u] if s.blend else 0); return S
if __name__ == "__main__":
    arena("convolution on the raw signal", lambda: M0(conv(("cut",)))); arena("trees on the raw signal", lambda: M0(trees("cut", 300)))
    arena("teachers -> convolution", lambda: OnTop("conv")); arena("teachers -> trees", lambda: OnTop("trees")); arena("teachers -> DTW + convolution averaged", lambda: OnTop("conv", True)); arena("teachers -> DTW + trees averaged", lambda: OnTop("trees", True))
    arena("three teachers, table .25, pull .2", lambda: Teach(table=.25, la=.2, lb=.2)); arena("  + tolerance map nu 4", lambda: Teach(table=.25, la=.2, lb=.2, tol=True, nu=4)); arena("  + tolerance map nu 1", lambda: Teach(table=.25, la=.2, lb=.2, tol=True, nu=1))
    arena("neural network inside DTW", lambda: NeuralT(steps=400)); arena("neural network inside DTW, 3 averaged", lambda: NeuralT("e", 3, steps=400)); arena("neural DTW + fused DTW", lambda: NeuralT("a", 1, 1., steps=400))
