"""DTW variants and other ways of lining two takes up."""
from lab import *
head()
# ---------- lining-up distances
D_ = lambda x: np.gradient(x, axis=1) * 8
z = lambda te, tr: 0
run("no lining", "plain distance, frame to frame", lambda tr, te: byword(shp(dtw(cost(te, tr), 0), te, tr), tr.y))
for r in (5, 10, 15, 25, 100): run("DTW", f"DTW, window {r}", lambda tr, te: byword(shp(dtw(cost(te, tr), r), te, tr), tr.y))
for p in (.003, .01, .03, .1): run("DTW", f"fee per stretch {p} (ADTW)", lambda tr, te: byword(shp(dtw(cost(te, tr), 100, p), te, tr), tr.y))
def wd(g):
    k = np.abs(np.arange(N)[:, None] - np.arange(N)); w = 1 / (1 + np.exp(-g * (k - N / 2)))
    return lambda tr, te: byword(shp(dtw(cost(te, tr) * w, 100), te, tr), tr.y)
run("DTW", "soft window (WDTW)", wd(.05))
def indep(tr, te):
    g = [slice(i, i+1) for i in range(5)] + ([slice(5, 14), slice(14, 17)] if tr.X.shape[2] > 5 else [])
    return byword(sum(shp(dtw(costs(np.ascontiguousarray(te.X[:, :, s]), np.ascontiguousarray(tr.X[:, :, s]))), te, tr) for s in g), tr.y)
run("DTW", "each sensor lined up alone", indep)
run("DTW", "speed only (derivative DTW)", lambda tr, te: byword(shp(dtw(cost(te, tr, D_)), te, tr), tr.y))
run("DTW", "level + speed", lambda tr, te: byword(shp(dtw(cost(te, tr) + cost(te, tr, D_)), te, tr), tr.y))
def shape(w):
    def f(x): xp = np.pad(x, ((0, 0), (w, w), (0, 0)), "edge"); return np.concatenate([xp[:, i:i + N] for i in range(0, 2*w+1, 2)], 2)
    return lambda tr, te: byword(shp(dtw(cost(te, tr, f)), te, tr), tr.y)
run("DTW", "compare 0.1 pieces, not frames (shapeDTW)", shape(5))
def direc(x): 
    d = np.gradient(ml_sm(x), axis=1); return d / (np.linalg.norm(d, axis=2, keepdims=True) + np.median(np.linalg.norm(d, axis=2)) * .3)
def ml_sm(x, w=5): k = np.ones(w) / w; return np.apply_along_axis(lambda v: np.convolve(np.pad(v, w//2, "edge"), k, "valid"), 1, x)
run("DTW", "Direction DTW (A1)", lambda tr, te: byword(shp(dtw(cost(te, tr, direc)), te, tr), tr.y))
run("DTW", "Direction + level", lambda tr, te: byword(shp(dtw(cost(te, tr, direc) * .1 + cost(te, tr)), te, tr), tr.y))
def srvf(x): d = np.gradient(ml_sm(x), axis=1); return d / np.sqrt(np.linalg.norm(d, axis=2, keepdims=True) + 1e-3)
run("shape", "elastic shape (SRVF)", lambda tr, te: byword(shp(dtw(cost(te, tr, srvf)), te, tr), tr.y))
def arc(x):
    o = []
    for a in x:
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ml_sm(a[None])[0], axis=0), axis=1) + 2e-4)]; g = np.linspace(0, s[-1], N); o.append(np.stack([np.interp(g, s, a[:, c]) for c in range(a.shape[1])], 1))
    return np.array(o)
run("shape", "path only, speed removed", lambda tr, te: byword(shp(dtw(cost(te, tr, arc)), te, tr), tr.y))
@njit(parallel=True, cache=True)
def frechet(C):
    n, L, M = C.shape; o = np.empty(n)
    for k in prange(n):
        d = np.empty((L, M))
        for i in range(L):
            for j in range(M):
                if i == 0 and j == 0: b = 0.
                elif i == 0: b = d[0, j-1]
                elif j == 0: b = d[i-1, 0]
                else: b = min(d[i-1, j-1], d[i-1, j], d[i, j-1])
                d[i, j] = max(b, C[k, i, j])
        o[k] = d[-1, -1]
    return o
run("shape", "worst moment only (Frechet)", lambda tr, te: byword(shp(frechet(cost(te, tr)), te, tr), tr.y))
@njit(parallel=True, cache=True)
def lcss(C, eps, rad):
    n, L, M = C.shape; o = np.empty(n)
    for k in prange(n):
        d = np.zeros((L+1, M+1))
        for i in range(1, L+1):
            for j in range(1, M+1):
                d[i, j] = max(d[i-1, j], d[i, j-1])
                if abs(i-j) <= rad: d[i, j] = max(d[i, j], d[i-1, j-1] + max(0., 1 - C[k, i-1, j-1] / eps))
        o[k] = 1.0001 - d[L, M] / L
    return o
for e in (.05, .15): run("other", f"count matching moments (LCSS {e})", lambda tr, te: byword(shp(lcss(cost(te, tr), e, 15), te, tr), tr.y))
@njit(parallel=True, cache=True)
def msm_twe(A, Bm, nu, lam):
    n, L, c = A.shape; m = Bm.shape[0]; o = np.empty(n * m)
    for k in prange(n * m):
        a, b = A[k // m], Bm[k % m]; d = np.full((L+1, L+1), np.inf); d[0, 0] = 0
        for i in range(1, L+1):
            for j in range(1, L+1):
                s = 0.; sa = 0.; sb = 0.; sp = 0.
                for q in range(c):
                    s += (a[i-1, q]-b[j-1, q])**2
                    if i > 1: sa += (a[i-1, q]-a[i-2, q])**2
                    if j > 1: sb += (b[j-1, q]-b[j-2, q])**2
                    if i > 1 and j > 1: sp += (a[i-2, q]-b[j-2, q])**2
                d[i, j] = min(d[i-1, j-1] + math.sqrt(s) + math.sqrt(sp) + 2*nu*abs(i-j), d[i-1, j] + math.sqrt(sa) + nu + lam, d[i, j-1] + math.sqrt(sb) + nu + lam)
        o[k] = d[L, L]
    return o
for l in (.02, .1): run("other", f"edit distance with time (TWE {l})", lambda tr, te: byword(shp(msm_twe(np.ascontiguousarray(te.X), np.ascontiguousarray(tr.X), .001, l), te, tr), tr.y))
@njit(parallel=True, cache=True)
def gak(C, sg, rad):
    n, L, M = C.shape; o = np.empty(n)
    for k in prange(n):
        d = np.full((L+1, M+1), -np.inf); d[0, 0] = 0
        for i in range(1, L+1):
            for j in range(max(1, i-rad), min(M, i+rad)+1):
                a, b, c = d[i-1, j-1], d[i-1, j], d[i, j-1]; h = max(a, b, c)
                d[i, j] = h + math.log(math.exp(a-h)+math.exp(b-h)+math.exp(c-h)) - C[k, i-1, j-1] / sg
        o[k] = -d[L, M]
    return o
for sg in (.02, .1):
    run("kernel", f"all line-ups at once (GAK {sg})", lambda tr, te: np.where(np.isfinite(byword(np.ones((len(te.X), len(tr.X))), tr.y)), -np.nan_to_num(np.stack([shp(gak(cost(te, tr), sg, 15), te, tr)[:, tr.y == c].min(1) if (tr.y == c).any() else np.zeros(len(te.X)) for c in range(NW)], 1)), -np.inf))
from scipy.optimize import linear_sum_assignment
def cloud(tw):
    def f(x): return np.concatenate([x[:, ::4], np.broadcast_to(np.linspace(0, tw, 25)[None, :, None], (len(x), 25, 1))], 2)
    def m(tr, te):
        C = cost(te, tr, f); return byword(shp(np.array([c[linear_sum_assignment(c)].mean() for c in C]), te, tr), tr.y)
    return m
run("cloud", "cloud of points, no order ($P)", cloud(0)); run("cloud", "cloud of points + time (transport)", cloud(.8))
run("shape", "nearest point both ways (Hausdorff)", lambda tr, te: byword(shp((lambda C: C.min(1).mean(1) + C.min(2).mean(1))(cost(te, tr)), te, tr), tr.y))
def ssm(b):
    x = b.X[:, ::4]; d = np.sqrt(((x[:, :, None] - x[:, None]) ** 2).sum(-1)); i, j = np.triu_indices(25, 1); return d[:, i, j]
run("shape", "take compared with itself (SSM)", vec(ssm, std=False))
import pickle; pickle.dump(OUT, open(pathlib.Path(__import__("tempfile").gettempdir()) / "sweep_o1.pkl", "wb"))
