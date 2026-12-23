"""After the exam: every round against the others (all 80 takes), and what each extra training round is worth."""
from nocal import *
from exam4 import MODELS, LiteralT
from ontop import NeuralT
import neural
import json, itertools
T4 = load("snap", "snap3", "snap4"); P4 = [prep(t) for t in T4]; y4 = np.array([W[t.word] for t in T4]); s4 = np.array([session(t) for t in T4]); S4 = mkset(P4, y4, s4); RR = (1, 2, 3, 4); H5 = Hands(S4, RR); out = {}
E_ = lambda: Excuse(.05, .05, table=.5)
print("what each extra training round is worth (real words | one-finger words, later signs)")
for n, mk in (("recorder DTW", plain("cut")), ("FUSED + excuses", E_), ("FUSED + your tolerance map", MODELS["FUSED + your tolerance map"])):
    for k in (1, 2, 3):
        a, b = [], []
        for r in RR:
            for trr in itertools.combinations([q for q in RR if q != r], k):
                tr = np.where(np.isin(S4.ses, trr))[0]; q = np.where((s4 == r) & np.isin(y4, y4[tr]))[0]; m = mk().fit(cat([H5.make(S4, j)[0] for j in trr]), H5.n); mr = mk().fit(S4.take(tr), NW); te = H5.make(S4, r)[0]; st = mr.listen(S4.take(q)); a.append((mr.score(S4.take(q)).argmax(1) == y4[q]).mean()); b.append((m.score(te, st).argmax(1) == te.y).mean())
        out[f"rounds|{n}|{k}"] = [float(np.mean(a)), float(np.mean(b))]; print(f"   {n:30} {k} training round(s): real {100*np.mean(a):5.1f} | one-finger {100*np.mean(b):5.1f}", flush=True); json.dump(out, open(HERE / "cv4.json", "w"))
MODELS["FUSED + excuses"] = E_; neural.NSRC[0] = S4; MODELS["neural network inside DTW"] = lambda: NeuralT("cv", steps=300, bs=32)
print("every round against the other three")
for n, mk in MODELS.items():
    if n == "FUSED + convolution on the clock": continue
    out["cv|" + n] = {k: v for k, v in arena(n, mk, S4, P4, H5, RR, nbad=3, save=False).items() if k != "raw"}; json.dump(out, open(HERE / "cv4.json", "w"))
