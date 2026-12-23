"""Last numbers for the report. Final model = three teachers + paid excuses (settings chosen on rounds 1-3). Same random draws as arena()."""
from nocal import *
from exam4 import MODELS
from extra import strangers, early
import json
T4 = load("snap", "snap3", "snap4"); P4 = [prep(t) for t in T4]; y4 = np.array([W[t.word] for t in T4]); s4 = np.array([session(t) for t in T4]); S4 = mkset(P4, y4, s4); RR = (1, 2, 3, 4); H5 = Hands(S4, RR); out = {}; save = lambda: json.dump(out, open(HERE / "final_numbers.json", "w"))
E_ = lambda: Excuse(.05, .05, table=.5); MODELS["FUSED + excuses"] = E_
def copy(S): return Set({k: v.copy() for k, v in S.F.items()}, S.M, S.y, S.ses, S.dur)
# 1. learning curve inside one wearing, three kinds of start
ks = (0, 1, 2, 3, 5, 8, 12, 99); C = {c: {k: [] for k in ks} for c in ("calibrated", "badly calibrated", "never calibrated")}
for r in RR:
    trr = [q for q in RR if q != r]; rq = np.where(s4 == r)[0]; m = E_().fit(cat([H5.make(S4, q)[0] for q in trr]), H5.n); mr = E_().fit(S4.take(np.where(s4 != r)[0]), NW); rg = np.random.default_rng(70 + r); W_ = [("calibrated", S4)]
    for _ in range(3): B_ = badcal(S4, P4, r, np.random.default_rng(rg.integers(1 << 30)), 2.5); f = copy(S4); [f.F[k].__setitem__(rq, B_.F[k]) for k in f.F]; W_.append(("badly calibrated", f))
    B_ = forget(S4, P4, r, trr); f = copy(S4); [f.F[k].__setitem__(rq, B_.F[k]) for k in f.F]; W_.append(("never calibrated", f)); g = np.random.default_rng(r)
    for n, full in W_:
        te = H5.make(full, r)[0]
        for k in ks:
            for _ in range(1 if k in (0, 99) else 4): C[n][k].append((m.score(te, None if k == 0 else mr.listen(full.take(g.choice(rq, min(k, len(rq)), replace=False)))).argmax(1) == te.y).mean())
out["curve"] = {n: {str(k): float(np.mean(v)) for k, v in d.items()} for n, d in C.items()}; print("mistakes per 100 after k signs", {n: {k: round(100 - 100 * v, 1) for k, v in d.items()} for n, d in out["curve"].items()}, flush=True); save()
# 2. how early is a word known, all four rounds
EA = early(S4, RR, RR); fr = sorted({round(e[0], 2) for e in EA}); out["early"] = {str(f): float(np.mean([e[2] for e in EA if round(e[0], 2) == f])) for f in fr}; print("early", out["early"], flush=True); save()
# 3. unknown words
out["strangers"] = {}
for n, mk in MODELS.items(): e, kn, un = strangers(n, mk, S4, RR, RR); th = np.percentile(kn, 5); out["strangers"][n] = [int((un >= th).sum()), len(un), float(e)]; save()
# 4. the mixer and the game: trained on rounds 1-3, asked about round 4
B4 = Bench(S4, RR, (4,), P4); tI = cat([B4.imagine(S4, q)[0] for q in (1, 2, 3)]); eI, A = B4.imagine(S4, 4); mi = E_().fit(tI, NV); p0 = mi.score(eI).argmax(1); mr = E_().fit(S4.take(np.where(s4 < 4)[0]), NW); q = np.where(s4 == 4)[0]; st = mr.listen(S4.take(q)); p1 = mi.score(eI, st).argmax(1); out["mix"] = dict(f=[int(c) for c in FROLE], m=[int(c) for c in MROLE], first=p0.tolist(), later=p1.tolist(), y=eI.y.tolist()); print("mixes right: first", (p0 == eI.y).sum(), "later", (p1 == eI.y).sum(), "of", len(p0))
s = mr.score(S4.take(q)); out["game"] = {str(words[y4[i]]): str(words[s[j].argmax()]) for j, i in enumerate(q)}; d = plain("cut")().fit(S4.take(np.where(s4 < 4)[0]), NW).score(S4.take(q)).argmax(1); print("recorder DTW on round 4 wrong:", [(words[y4[i]], words[d[j]]) for j, i in enumerate(q) if d[j] != y4[i]], "| fused wrong:", [(a, b) for a, b in out["game"].items() if a != b]); save()
# 5. which of the 80 takes does each model miss when the calibration is thrown away (for the dot picture)
for n, mk in (("recorder", plain("cut")), ("fused", E_)):
    ok = np.zeros(len(y4), int)
    for r in RR:
        trr = [q for q in RR if q != r]; f = forget(S4, P4, r, trr); q = np.where(s4 == r)[0]; ok[q] = mk().fit(S4.take(np.where(s4 != r)[0]), NW).score(f).argmax(1) == y4[q]
    out["dots_" + n] = ok.tolist(); print(n, "without calibration:", ok.sum(), "of", len(ok))
save()
