"""The wrist teaches the fingers. Each time the glove is put on, every finger gets a gain a and an offset b (u' = a*u + b).
Training: rounds are pulled onto one common finger scale using the words they share.
Use: signs are recognised with all sensors, the recognised word's template then corrects a and b for this wearing."""
from tol import *
KIND = "cut"
def fit_ab(U, Tm, la=2., lb=2., wt=None):
    """ridge regression template = a*u + b per finger, pulled towards a=1, b=0. U, Tm: [frames, 5]"""
    out = np.empty((5, 2)); wt = np.ones(len(U)) if wt is None else wt
    for f in range(5):
        x, t = U[:, f], Tm[:, f]; A = np.stack([x, np.ones_like(x)], 1); H = (A * wt[:, None]).T @ A / L + np.diag([la, lb]); out[f] = np.linalg.solve(H, (A * wt[:, None]).T @ t / L + np.array([la, 0.]))
    return out
def robust_ab(U, Tm, la, lb, it=4, c=.35):                       # a finger that jumps for a moment should not decide
    w = np.ones(U.shape); ab = None
    for _ in range(it):
        ab = np.stack([fit_ab(U, Tm, la, lb, w[:, f])[f] for f in range(5)]); r = U * ab[:, 0] + ab[:, 1] - Tm; w = 1 / (1 + (r / c) ** 2)
    return ab
def app(F, ab): return F * ab[..., 0] + ab[..., 1]
class SelfCal:
    def __init__(s, la=2., lb=2., clip=(-.25, 1.25), it=5, harmonise=True, kind=KIND): s.la, s.lb, s.clip, s.it, s.h, s.kind = la, lb, clip, it, harmonise, kind
    def X(s, F, M): return np.concatenate([np.clip(F, *s.clip), M], -1)
    def fit(s, tr):
        F, M, y, ses = tr.F[s.kind], tr.M, tr.y, tr.ses; R = np.unique(ses); s.ab = {r: np.tile([1., 0.], (5, 1)) for r in R}
        for _ in range(s.it if s.h else 1):
            G = np.stack([app(F[i], s.ab[ses[i]]) for i in range(len(F))]); s.u, s.T, A, inv = average(s.X(G, M), y); s.Tx = s.T; s.G = G
            if not s.h: break
            Au = align(np.ascontiguousarray(np.concatenate([F, M], 2)), s.T[inv].copy(), np.broadcast_to(W0, (len(F), L, 7)).copy())      # raw fingers on the word clock
            many = np.bincount(inv)[inv] > 1
            for r in R:
                q = (ses == r) & many
                if q.sum() > 1: s.ab[r] = robust_ab(Au[q][:, :, :5].reshape(-1, 5), s.T[inv[q]][:, :, :5].reshape(-1, 5), s.la, s.lb)
            m = np.mean([s.ab[r] for r in R], 0)                # keep the common scale fixed
            for r in R: s.ab[r] = np.stack([s.ab[r][:, 0] / m[:, 0], (s.ab[r][:, 1] - m[:, 1]) / m[:, 0]], 1)
        s.train = s.X(s.G, M); s.ytr = y; return s
    def guess(s, F, M, ab): D = dtw(s.X(app(F, ab), M), s.T); return D.argmin(1), D
    def adapt(s, F, M, rounds=3, labels=None):
        """F, M: takes of ONE wearing, unlabelled. Returns a, b per finger."""
        ab = np.tile([1., 0.], (5, 1))
        if len(F) == 0: return ab
        for _ in range(rounds):
            k = s.guess(F, M, ab)[0] if labels is None else labels; A = align(np.ascontiguousarray(np.concatenate([F, M], 2)), s.T[k].copy(), np.broadcast_to(W0, (len(F), L, 7)).copy())
            ab = robust_ab(A[:, :, :5].reshape(-1, 5), s.T[k][:, :, :5].reshape(-1, 5), s.la, s.lb)
        return ab
def study(name, mk, ks=(0, 1, 3, 6, 17), seeds=6, sessions=None, final=None, verbose=True):
    """Per tested word: the glove may first listen to k OTHER signs of the same wearing (their words are not told).
    Final decision: averaged templates + DTW, on fingers only (18 real words) and on the 324 imaginary words."""
    out = {}; per = {}
    for k in ks:
        fo, im = [], []
        for r in (1, 2, 3):
            q = np.isin(y3, GOOD); tr = REAL.take(np.where((s3 != r))[0]); te = np.where(q & (s3 == r))[0]; mdl = mk().fit(tr); pos = {c: i for i, c in enumerate(mdl.u)}
            FT = REAL.F[mdl.kind][te] if sessions is None else sessions[r][te]; MT = REAL.M[te]; yt = y3[te]; Tg = mdl.T[[pos[c] for c in GOOD]]
            for sd in range(1 if k in (0, 17) else seeds):
                rg = np.random.default_rng(sd * 10 + r); Uc = []
                for i in range(len(te)):
                    o = np.delete(np.arange(len(te)), i); o = o if k == 17 else rg.choice(o, k, replace=False); ab = mdl.adapt(FT[o], MT[o]); Uc.append(app(FT[i], ab))
                Uc = np.clip(np.array(Uc), *mdl.clip)
                w5 = W0.copy(); w5[5:] = 0; D = dtw(np.concatenate([Uc, MT * 0], 2), Tg, w=w5); fo.append((np.array(GOOD)[D.argmin(1)] == yt).mean())
                # imaginary words: fingers of i, movement of j
                a, b = np.meshgrid(np.arange(NG), np.arange(NG), indexing="ij"); a, b = a.ravel(), b.ravel(); pt = [int(np.where(yt == c)[0][0]) for c in GOOD]; pt = np.array(pt)
                Xi = np.concatenate([Uc[pt[a]], MT[pt[b]]], 2)
                if final is None: Ti = np.concatenate([Tg[a][:, :, :5], Tg[b][:, :, 5:]], 2); D = dtw(Xi, Ti); im.append((D.argmin(1) == np.arange(NI)).mean())
                else: im.append(final(mdl, Xi, a, b))
        out[k] = (np.mean(fo), np.mean(im))
    if verbose: print(f"{name:52}" + "  ".join(f"k={k}: {a*100:4.1f}/{b*100:4.1f}" for k, (a, b) in out.items()), flush=True)
    return out
if __name__ == "__main__":
    print("fingers only (18 real words) / 324 imaginary words, after the glove has listened to k other signs (word not told)")
    study("no harmonising, cut 0..1", lambda: SelfCal(harmonise=False, clip=(0, 1)), ks=(0,))
    study("harmonised training only, cut 0..1", lambda: SelfCal(clip=(0, 1)), ks=(0,))
    for la in (.3, 1, 3, 10): study(f"wrist teaches fingers, pull {la}", lambda: SelfCal(la, la))
    for cl in ((0, 1), (-.5, 2), (-.1, 1.1)): study(f"wrist teaches fingers, pull 1, cut {cl}", lambda: SelfCal(1, 1, cl))
