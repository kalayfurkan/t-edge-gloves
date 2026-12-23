"""Which models make different mistakes, which combinations help, how much is luck."""
import pickle, numpy as np, itertools
from scipy.stats import norm
from base import FOLDS, y, words
import pathlib, tempfile
TMP = pathlib.Path(tempfile.gettempdir()); O = {}
for f in ("o1.pkl", "o2.pkl", "o3.pkl"): O.update(pickle.load(open(TMP / ("sweep_" + f), "rb")))
Y = np.concatenate([y[te] for _, te in FOLDS]); Yh = np.concatenate([np.repeat(y[te], 8) for _, te in FOLDS]); uw = np.unique(Y)
def z(S): f = np.where(np.isfinite(S), S, np.nan); return np.where(np.isfinite(S), (S - np.nanmean(f, 1, keepdims=True)) / np.nanstd(f, 1, keepdims=True), -np.inf)
def met(S, Y):
    ok = S.argmax(1) == Y; p = []
    for i in range(len(S)): o = np.delete(S[i], Y[i]); o = o[np.isfinite(o)]; p.append(norm.cdf((S[i, Y[i]] - o.mean()) / o.std(ddof=1)) ** 49)
    return ok, np.array(p)
A = [(n, fx) for n in O for fx in ("01", "own") if (fx, "fingers") in O[n]]
ok = {a: met(O[a[0]][a[1], "fingers"][2], Y)[0] for a in A}; p5 = {a: met(O[a[0]][a[1], "fingers"][2], Y)[1] for a in A}
print(len(O), "models,", len(A), "versions"); al = [O[a[0]][a[1], "all"][0] == 1 for a in A]; print("perfect with all sensors:", sum(al), "versions,", len({a[0] for a, q in zip(A, al) if q}), "models")
best = max(A, key=lambda a: ok[a].sum()); print("best on fingers:", best, ok[best].sum())
rg = np.random.default_rng(0); bs = [np.concatenate([np.where(Y == w)[0] for w in rg.choice(uw, len(uw))]) for _ in range(4000)]
ref = ("DTW window 15", "01")
print("DTW reference 90% range:", np.percentile([ok[ref][b].mean() * 36 for b in bs], [5, 95]).round(1))
tied = [a for a in A if np.mean([ok[best][b].sum() <= ok[a][b].sum() for b in bs]) > .05]; print("versions not clearly worse than the best:", len(tied))
print("\nhard takes (share of versions wrong, fingers only):"); m = np.mean([~ok[a] for a in A], 0)
for i in np.argsort(-m)[:10]: 
    w = np.array([O[a[0]][a[1], "fingers"][2][i].argmax() for a in A]); w = w[w != Y[i]]; c = np.bincount(w, minlength=len(words)); print(f"   {words[Y[i]]:11} {'1->2' if i < 18 else '2->1'}  {m[i]*100:3.0f}%  mostly taken for {words[c.argmax()]}")
print("\nfixes DTW's mistakes / adds new ones (fingers only, DTW 28/36):"); base = ok[ref]
sel = [("DTW window 15","own"),("random filters + ridge","own"),("random filters + ridge","01"),("random filters + nearest","own"),("hyperdimensional code","01"),("count matching moments (LCSS 0.05)","01"),("extra trees, QUANT +copies","01"),("random forest, raw frames +copies","01"),("extra trees, simple facts","01"),("QUANT + nearest","own"),("sensor-pair map (covariance)","own"),("shapelets + ridge","own"),("echo network + nearest","own"),("Gaussian process +copies","01"),("small neural net, raw +copies","own"),("small neural net, raw +copies","01"),("order fingerprint, level 2 (B1)","01"),("Direction DTW (A1)","01"),("take as word, edit distance","01"),("each sensor lined up alone","01")]
for a in sel: print(f"   {a[0]:38}{a[1]:4} {ok[a].sum():3}/36  fixes {(ok[a]&~base).sum()} adds {(~ok[a]&base).sum()}")
def fuse(L, t): return sum(z(O[n][f, t][2]) for n, f in L)
print("\ncombinations (plain average)          fingers   proj | errors-test  proj | all proj")
D1, D2 = ("DTW window 15", "01"), ("DTW window 15", "own"); C1, C2 = ("random filters + ridge", "01"), ("random filters + ridge", "own"); H = ("hyperdimensional code", "01"); T = ("extra trees, QUANT +copies", "01"); NN = ("small neural net, raw +copies", "own"); L_ = ("count matching moments (LCSS 0.05)", "01"); K = ("sensor-pair map (covariance)", "own"); F = ("random forest, raw frames +copies", "01")
for nm, L in {"DTW": [D1], "DTW both scales": [D1, D2], "conv both scales": [C1, C2], "DTW + conv(own)": [D1, C2], "DTW + conv, both scales": [D1, D2, C1, C2], "DTW + conv(own) + trees": [D1, C2, T], "DTW + conv(own) + neural": [D1, C2, NN], "DTW + conv(own) + cov": [D1, C2, K], "DTW + conv(own) + hyper": [D1, C2, H], "LCSS + conv(own) + trees": [L_, C2, T], "DTW+conv+trees+neural+cov": [D1, C2, T, NN, K], "all 20 selected": sel}.items():
    a, p = met(fuse(L, "fingers"), Y); b, q = met(fuse(L, "errors"), Yh); c, r = met(fuse(L, "all"), Y); print(f"   {nm:34}{a.sum():3}/36  {p.mean()*100:3.0f}% | {b.mean()*100:5.1f}%  {q.mean()*100:3.0f}% | {c.sum()}/36 {r.mean()*100:3.0f}%")
import random; random.seed(1); r3 = [met(fuse(random.sample(sel, 3), "fingers"), Y)[0].sum() for _ in range(300)]; print("random trios from the list: median", np.median(r3), "range", min(r3), max(r3)); s1 = [ok[a].sum() for a in sel]; print("singles from the list: median", np.median(s1))
