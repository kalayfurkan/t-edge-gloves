"""What if today's open/fist calibration is thrown away? The glove uses the average calibration of EARLIER wearings, the flat hand at the start of each sign, and the wrist."""
from excuse import *
def forget(S, P, r, trr, how="hist"):
    q = np.where(S.ses == r)[0]; H = [(P[np.where(S.ses == k)[0][0]]["vo"], P[np.where(S.ses == k)[0][0]]["vc"]) for k in trr]; vo, vc = np.mean([h[0] for h in H], 0), np.mean([h[1] for h in H], 0); o = []
    for i in q:
        p = dict(P[i])
        if how == "hist": p["vo"], p["vc"] = vo, vc
        elif how == "span": p["vc"] = p["vo"] - (vo - vc)                    # today's open hand, earlier span
        o.append(p)
    return mkset(o, S.y[q], S.ses[q])
def nocal(name, mk, how="hist", S=REAL, P=P3, H=H3, rounds=(1, 2, 3), test=None):
    A = {k: [] for k in ("real", "realw", "one", "onew", "k3")}
    for r in test or rounds:
        trr = [k for k in rounds if k != r]; tr = np.where(np.isin(S.ses, trr))[0]; Bq = forget(S, P, r, trr, how); full = Set({k: v.copy() for k, v in S.F.items()}, S.M, S.y, S.ses, S.dur); rq = np.where(S.ses == r)[0]
        for k in full.F: full.F[k][rq] = Bq.F[k]
        q = np.where((S.ses == r) & np.isin(S.y, S.y[tr]))[0]; m = mk().fit(cat([H.make(S, k)[0] for k in trr]), H.n); mr = mk().fit(S.take(tr), NW); te = H.make(full, r)[0]; st = mr.listen(full.take(q)); A["real"].append(mr.score(full.take(q)).argmax(1) == S.y[q]); A["one"].append(m.score(te).argmax(1) == te.y)
        if st is not None:
            A["onew"].append(m.score(te, st).argmax(1) == te.y); A["realw"].append(np.array([mr.score(full.take([i]), mr.listen(full.take(q[q != i]))).argmax() == S.y[i] for i in q])); rg = np.random.default_rng(r)
            for _ in range(5): A["k3"].append(m.score(te, mr.listen(full.take(rg.choice(q, 3, replace=False)))).argmax(1) == te.y)
    f = lambda k: f"{100*np.mean(np.concatenate(A[k])):5.1f}" if A[k] else "    -"; print(f"{name:46} real words first sign {f('real')}, later {f('realw')} | one-finger words first sign {f('one')}, after 3 signs {f('k3')}, later {f('onew')}", flush=True); return {k: float(np.mean(np.concatenate(v))) for k, v in A.items() if v}
if __name__ == "__main__":
    for how, t in (("today", "with today's calibration"), ("hist", "NO calibration today")):
        print(t); nocal("  recorder DTW", plain("cut"), how); nocal("  vote", lambda: M0(avg(dtwm("01"), conv())), how)
        for tb in (0, .25, .5, 1.): nocal(f"  fused, table {tb}", lambda: Teach(table=tb, la=.2, lb=.2), how)
        for tb in (.25, .5, 1.): nocal(f"  excuse .05, table {tb}", lambda: Excuse(.05, .05, table=tb), how)
    print("today's open hand, no fist (span from earlier wearings)"); nocal("  fused, table .25", lambda: Teach(table=.25, la=.2, lb=.2), "span"); nocal("  excuse .05, table .25", lambda: Excuse(.05, .05), "span")
