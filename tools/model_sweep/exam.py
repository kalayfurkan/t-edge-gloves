"""FROZEN before round 3 was read. Train: rounds 1+2 (39 takes). Test: round 3 (21 takes). Main pick = DTW(0..1) + conv(own range), plain average of z-scores."""
from lab import *
import lab
from models import *
t3 = round3; P3 = [prep(t) for t in t3]; y3 = np.array([W[t.word] for t in t3]); rg = np.random.default_rng(11)
P3c = [corrupt(p, rg) for p in P3 for _ in range(8)]
fold = {}
for fx in ("cut", "01", "own"):
    for ch in ("all", "fingers"): fold[fx, ch] = (B(P, y, fx, ch), B(P3, y3, fx, ch))
    fold[fx, "errors"] = (B(P, y, fx, "all"), B(P3c, np.repeat(y3, 8), fx, "all"))
lab.TR.clear(); TR.update({fx: {t: [fold[fx, t]] for t in ("all", "fingers", "errors")} for fx in ("cut", "01", "own")})
D = lambda tr, te: byword(shp(dtw(cost(te, tr), 15), te, tr), tr.y); C = clf(lambda: RidgeClassifier(alpha=300), rocket(0), False); T = clf(lambda: ExtraTreesClassifier(600, max_features="sqrt", n_jobs=-1, random_state=0), quant)
zz = lambda S: (S - S.mean(1, keepdims=True)) / S.std(1, keepdims=True)
print(f"train {len(P)} takes, exam {len(P3)} takes, {len(set(y3))} words")
for t in ("all", "fingers", "errors"):
    Sd0, Sd, Sdo, Sc, St = D(*fold["cut", t]), D(*fold["01", t]), D(*fold["own", t]), C(*fold["own", t]), T(*fold["01", t]); Y = fold["01", t][1].y
    print("\n" + {"all": "ALL SENSORS", "fingers": "FINGERS ONLY", "errors": "ALL SENSORS + simulated glove errors"}[t])
    for n, S in (("DTW as today (cut -0.5..2)", Sd0), ("DTW, fingers cut 0..1", Sd), ("DTW, both finger scales", zz(Sd) + zz(Sdo)), ("convolution, own range", Sc), ("trees (QUANT)", St), ("MAIN PICK: DTW 0..1 + convolution", zz(Sd) + zz(Sc))):
        a, p, ok = met(S, Y); bad = {} 
        for i in np.where(~ok)[0]: k = f"{words[Y[i]]}>{words[S[i].argmax()]}"; bad[k] = bad.get(k, 0) + 1
        print(f"   {n:36}{ok.sum():4}/{len(Y)}  projected at 50 words {p*100:3.0f}%   {', '.join(k + (f' x{v}' if v > 1 else '') for k, v in list(bad.items())[:7])}")
