"""Neural DTW: a small network turns every moment (with its surroundings) into a short code, DTW compares the codes, and the error of the final
word decision flows back THROUGH the DTW path into the network. Written by hand (no deep-learning library)."""
from hands import *
CTX = (-6, -3, 0, 3, 6)
def ctx(X): i = np.clip(np.arange(L)[:, None] + np.array(CTX), 0, L - 1); return X[:, i].reshape(len(X), L, -1)
@njit(parallel=True, fastmath=True, cache=True)
def fwd_bwd(X, T, cand, rad, want):
    """X [n,L,d], T [m,L,d], cand [n,c] template indices. -> D [n,c]; if want: gradients gX, gT for weights P given later need paths, so paths are stored"""
    n, Lx, d = X.shape; c = cand.shape[1]; Lt = T.shape[1]; D_ = np.empty((n, c)); PI = np.zeros((n, c, Lx + Lt, 2), np.int16); PL = np.zeros((n, c), np.int32)
    for k in prange(n * c):
        a, q = k // c, k % c; b = cand[a, q]; D = np.full((Lx + 1, Lt + 1), np.inf); D[0, 0] = 0.
        for i in range(Lx):
            for j in range(max(0, i - rad), min(Lt, i + rad + 1)):
                s = 0.
                for z_ in range(d): e = X[a, i, z_] - T[b, j, z_]; s += e * e
                D[i+1, j+1] = s + min(D[i, j], D[i, j+1], D[i+1, j])
        D_[a, q] = D[Lx, Lt] / Lx
        if want:
            i, j, p = Lx, Lt, 0
            while i > 0 and j > 0:
                PI[a, q, p, 0] = i - 1; PI[a, q, p, 1] = j - 1; p += 1; u, v, y = D[i-1, j-1], D[i-1, j], D[i, j-1]
                if u <= v and u <= y: i -= 1; j -= 1
                elif v <= y: i -= 1
                else: j -= 1
            PL[a, q] = p
    return D_, PI, PL
@njit(parallel=True, fastmath=True, cache=True)
def back(X, T, cand, PI, PL, G):
    """parallel over takes: in training every take has its own candidate templates, so nothing is written twice"""
    gX, gT = np.zeros_like(X), np.zeros_like(T); Lx = X.shape[1]
    for a in prange(cand.shape[0]):
        for q in range(cand.shape[1]):
            g = 2 * G[a, q] / Lx
            if abs(g) < 1e-9: continue
            b = cand[a, q]
            for p in range(PL[a, q]):
                i, j = PI[a, q, p, 0], PI[a, q, p, 1]
                for z_ in range(X.shape[2]): e = g * (X[a, i, z_] - T[b, j, z_]); gX[a, i, z_] += e; gT[b, j, z_] -= e
    return gX, gT
class Lens:
    """code = x*scale (today's DTW, straight through)  +  small network(tanh) on the surroundings"""
    def __init__(s, d=12, h=32, seed=0):
        rg = np.random.default_rng(seed); c = 17 * len(CTX); s.p = dict(s=np.sqrt(W0[GI].copy()), A=rg.normal(size=(c, h)) * .5 / math.sqrt(c), b=rg.normal(size=h) * .1, B=rg.normal(size=(h, d)) * .02); s.p0 = {k: v.copy() for k, v in s.p.items()}; s.sc = np.tile(np.sqrt(W0[GI]) * 3, len(CTX))
    def f(s, X, keep=False):
        c = ctx(X) * s.sc; H = np.tanh(c @ s.p["A"] + s.p["b"]); Z = np.concatenate([X * s.p["s"], H @ s.p["B"]], 2)
        if keep: s.m = getattr(s, "m", []) + [(X, c, H)]
        return Z
    def grads(s, gs):
        G = {k: np.zeros_like(v) for k, v in s.p.items()}
        for (X, c, H), g in zip(s.m, gs):
            G["s"] += (g[:, :, :17] * X).sum((0, 1)); gb = g[:, :, 17:]; G["B"] += np.einsum("nth,ntd->hd", H, gb); gh = (gb @ s.p["B"].T) * (1 - H * H); G["A"] += np.einsum("ntc,nth->ch", c, gh); G["b"] += gh.sum((0, 1))
        s.m = []; return G
def train_lens(S, R, steps=500, d=12, h=32, lr=3e-3, l2=1e-3, seed=0, noise=1., tau=None, base=None, bs=48, fr=None, mr=None, verbose=False):
    """gym: imaginary words + one-finger families from the TRAINING rounds R only; templates from the other training rounds"""
    fr, mr = fr or FROLE, mr or MROLE; rg = np.random.default_rng(seed); lens = Lens(d, h, seed); packs = []; ix = {(c, r): np.where((S.y == c) & (S.ses == r))[0][0] for c in set(fr) | set(mr) for r in R}
    for r in R:
        m = (base or One)().fit(S.take(np.where(np.isin(S.ses, [q for q in R if q != r]))[0]), NW); packs.append((r, m, {c: i for i, c in enumerate(m.u)}))
    al = 12.; mo = {k: np.zeros_like(v) for k, v in lens.p.items()}; ve = {k: np.zeros_like(v) for k, v in lens.p.items()}; hist = []; fr, mr = np.array(fr), np.array(mr); nf = len(fr)
    for t in range(1, steps + 1):
        r, m, pos = packs[rg.integers(len(packs))]
        # a batch: hands put together from up to five words, candidates = same movement with 1 finger / all fingers changed, or other movement
        n = bs; k0 = rg.random(n) < .5; src = np.where(k0[:, None], fr[rg.integers(nf, size=(n, 1))].repeat(5, 1), fr[rg.integers(nf, size=(n, 5))]); mv = mr[rg.integers(len(mr), size=n)]
        F = np.stack([S.F[m.kind][[ix[c, r] for c in src[:, f]], :, f] for f in range(5)], 2); M = S.M[[ix[c, r] for c in mv]]
        ab = np.stack([1 + rg.normal(0, .12 * noise, (n, 5)), rg.normal(0, .10 * noise, (n, 5))], -1); F = F * ab[:, None, :, 0] + ab[:, None, :, 1]; X = m.X(F, M)
        C = [(src, mv)]
        for f in range(5): q = src.copy(); q[:, f] = fr[rg.integers(nf, size=n)]; C.append((q, mv))
        for _ in range(10): C.append((fr[rg.integers(nf, size=(n, 1))].repeat(5, 1), mv))
        for _ in range(4): C.append((src, mr[rg.integers(len(mr), size=n)]))
        lut = np.full(64, -1); lut[list(pos)] = list(pos.values()); P = lambda q: lut[q]; Ts = np.concatenate([np.concatenate([np.stack([m.T[P(q[:, f]), :, f] for f in range(5)], 2), m.T[P(v)][:, :, 5:]], 2) for q, v in C]); nc = len(C); cand = np.arange(n * nc).reshape(nc, n).T
        same = np.array([[(C[j][0][i] == src[i]).all() and C[j][1][i] == mv[i] for j in range(nc)] for i in range(n)]); same[:, 0] = False       # accidental copies of the right answer do not count
        Zx, Zt = lens.f(X, True), lens.f(Ts, True); D, PI, PL = fwd_bwd(Zx, Zt, cand, 8, True); s = -al * D * 10; s[same] = -np.inf; p = np.exp(s - s.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); hist.append(-np.log(p[:, 0] + 1e-30).mean())
        G = p.copy(); G[:, 0] -= 1; G = -G * al * 10 / n; g = lens.grads(back(Zx, Zt, cand, PI, PL, G))
        for k in g:
            e = g[k] + 2 * l2 * (lens.p[k] - lens.p0[k]) * (20 if k == "s" else 1); mo[k] = .9 * mo[k] + .1 * e; ve[k] = .99 * ve[k] + .01 * e * e; lens.p[k] = lens.p[k] - lr * (mo[k] / (1 - .9 ** t)) / (np.sqrt(ve[k] / (1 - .99 ** t)) + 1e-8)
        if verbose and t % 100 == 0: print("      step", t, "loss %.3f" % np.mean(hist[-100:]), "scale", np.round(lens.p["s"][[0, 1, 2, 3, 4, 5, 14]] ** 2, 2), flush=True)
    return lens
_N = {}
NSRC = [REAL]
class Neural(One):
    def __init__(s, key="a", nens=1, **k): super().__init__(); s.key, s.kw, s.nens = key, k, nens
    def fit(s, tr, nw):
        super().fit(tr, nw); R = tuple(sorted(set(tr.ses))); k = (R, s.key)
        if k not in _N: _N[k] = [train_lens(NSRC[0], R, seed=q, **s.kw) for q in range(s.nens)]
        s.lens = _N[k]; return s
    def score(s, te, st=None):
        F = te.F[s.kind] if st is None else app(te.F[s.kind], st); X, T = s.X(F, te.M), s.T; D = 0
        if s.fingers_only: X, T = X.copy(), T.copy(); X[:, :, 5:] = 0; T[:, :, 5:] = 0
        cand = np.arange(len(T))[None].repeat(len(X), 0)
        for ln in s.lens: D = D + fwd_bwd(ln.f(X), ln.f(T), cand, 8, False)[0]
        S = np.full((len(X), s.nw), -np.inf); S[:, s.u] = -D; return S
if __name__ == "__main__":
    from t3 import both
    t0 = time.time(); train_lens(REAL, (1, 2), steps=400, verbose=True); print("one training: %.0f s" % (time.time() - t0))
