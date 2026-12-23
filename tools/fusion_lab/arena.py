"""One table for all fused models. fresh / warm = before / after the glove has heard other signs of this wearing (words not told)."""
from judge import *
import json
def arena(name, mk, S=REAL, P=P3, H=H3, rounds=(1, 2, 3), test=None, sev=2.5, nbad=3, dic=True, quiet=False, save=True):
    t0 = time.time(); o = {k: [] for k in ("fresh", "warm", "bfresh", "bwarm", "real", "dict", "dictw")}; ids = []
    for r in test or rounds:
        trr = [q for q in rounds if (q != r if len(test or rounds) > 1 else q < r)]; trix = np.where(np.isin(S.ses, trr))[0]; tr = cat([H.make(S, q)[0] for q in trr]); te, A = H.make(S, r); m = mk().fit(tr, H.n); mr = mk().fit(S.take(trix), NW); q = np.where((S.ses == r) & np.isin(S.y, S.y[trix]))[0]
        st = mr.listen(S.take(q)); a = m.score(te).argmax(1) == te.y; b = m.score(te, st).argmax(1) == te.y if st is not None else a; o["fresh"].append(a); o["warm"].append(b); o["real"].append(mr.score(S.take(q)).argmax(1) == S.y[q]); ids.append((r, A))
        rg = np.random.default_rng(70 + r)
        for _ in range(nbad):
            sd = rg.integers(1 << 30); Bq = badcal(S, P, r, np.random.default_rng(sd), sev); full = S.take(np.arange(len(S.y))); full = Set({k: v.copy() for k, v in S.F.items()}, S.M, S.y, S.ses, S.dur); rq = np.where(S.ses == r)[0]
            for k in full.F: full.F[k][rq] = Bq.F[k]
            tb = H.make(full, r)[0]; sb = mr.listen(full.take(q)); a = m.score(tb).argmax(1) == te.y; o["bfresh"].append(a); o["bwarm"].append(m.score(tb, sb).argmax(1) == te.y if sb is not None else a)
        if dic:
            b_ = Bench(S, rounds, P=P); tI = cat([b_.imagine(S, q_)[0] for q_ in trr]); eI, AI = b_.imagine(S, r); mi = mk().fit(tI, NV); f = mi.score(eI); o["dict"].append(np.mean([(f[np.isin(eI.y, v)][:, v].argmax(1) == np.argsort(np.argsort(np.arange(50))) [[list(v).index(y_) for y_ in eI.y[np.isin(eI.y, v)]]]).mean() for v in b_.VOC], keepdims=True))
    r = {k: float(np.mean(np.concatenate(v))) for k, v in o.items() if v}; r["raw"] = {k: [x.astype(int).tolist() for x in o[k]] for k in ("fresh", "warm", "bfresh", "bwarm")}; LOG[name] = r
    if not quiet: print(f"{name:58} real {r['real']*100:5.1f} | 50 words {r.get('dict', np.nan)*100:5.1f} | one finger {r['fresh']*100:5.1f} -> {r['warm']*100:5.1f} | badly put on {r['bfresh']*100:5.1f} -> {r['bwarm']*100:5.1f}  [{time.time()-t0:.0f}s]", flush=True)
    if save: p = HERE / "arena.json"; d = json.load(open(p)) if p.exists() else {}; d[name] = r; json.dump(d, open(p, "w"))
    return r
