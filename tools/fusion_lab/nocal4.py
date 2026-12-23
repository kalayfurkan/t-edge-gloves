"""No-calibration check on round 4, settings chosen on rounds 1-3: table .5, pull .2, excuse price .05."""
from nocal import *
import json
T4 = load("snap", "snap3", "snap4"); P4 = [prep(t) for t in T4]; y4 = np.array([W[t.word] for t in T4]); s4 = np.array([session(t) for t in T4]); S4 = mkset(P4, y4, s4)
H4 = Hands(S4, (1, 2, 3)); H4.ix.update({(c, 4): np.where((y4 == c) & (s4 == 4))[0][0] for c in GOOD}); out = {}
M_ = {"recorder DTW": plain("cut"), "DTW 0-1": plain("01"), "convolution": lambda: M0(conv(("cut",))), "trees": lambda: M0(trees("cut", 300)), "vote": lambda: M0(avg(dtwm("01"), conv())), "fused, table .25 (exam pick)": lambda: Teach(table=.25, la=.2, lb=.2), "fused, table .5": lambda: Teach(table=.5, la=.2, lb=.2), "fused + excuse .05, table .5": lambda: Excuse(.05, .05, table=.5)}
for how, t in (("today", "round 4 with its calibration"), ("hist", "round 4, calibration thrown away")):
    print(t)
    for n, mk in M_.items(): out[how + "|" + n] = nocal("  " + n, mk, how, S4, P4, H4, (1, 2, 3, 4), (4,))
print("every round against the other three, calibration of the tested round thrown away")
H5 = Hands(S4, (1, 2, 3, 4))
for n in ("recorder DTW", "vote", "fused, table .5", "fused + excuse .05, table .5"): out["all|" + n] = nocal("  " + n, M_[n], "hist", S4, P4, H5, (1, 2, 3, 4))
print("no round ever calibrated: one fixed open/fist voltage for all four wearings")
vo, vc = np.mean([P4[np.where(s4 == r)[0][0]]["vo"] for r in (1, 2, 3, 4)], 0), np.mean([P4[np.where(s4 == r)[0][0]]["vc"] for r in (1, 2, 3, 4)], 0); PV = []
for p in P4: p = dict(p); p["vo"], p["vc"] = vo, vc; PV.append(p)
SV = mkset(PV, y4, s4)
for n in ("recorder DTW", "vote", "fused, table .5", "fused + excuse .05, table .5"): out["never|" + n] = nocal("  " + n, M_[n], "today", SV, PV, H5, (1, 2, 3, 4))
json.dump(out, open(HERE / "nocal4.json", "w"))
