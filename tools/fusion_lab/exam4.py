"""FROZEN before round 4 was read. Train on rounds 1-3, test on round 4, once.
Main pick: FUSED = three teachers (calibration, table .25, wrist; pull .2) + DTW on averaged words.
Challengers: FUSED + tolerance map (Fuat's idea, nu 4), literal core 75% + summary, trees on the word's clock, neural DTW, and the plain models."""
import json, os, sys
HERE_ = os.path.dirname(os.path.abspath(__file__))
from clock import *
from wild import CoreRest
import neural
class LiteralT(Teach):                                           # Fuat's idea, literally, on top of the three teachers
    def __init__(s, share=.75, **k): k.setdefault("table", .25); k.setdefault("la", .2); k.setdefault("lb", .2); super().__init__(**k); s.share = share
    def fit(s, tr, nw):
        super().fit(tr, nw); u, T, A, inv = average(s.tx, s.ty, it=2); V, K = spread(T, A, inv, 2.); v0 = V.mean((0, 1)) + 1e-6; n = (K - 1)[:, None, None]; v = (n * V / v0 + 2.) / (n + 2.); s.core = v <= np.quantile(v, s.share, axis=(1, 2), keepdims=True); s.Wc = np.ascontiguousarray(np.where(s.core, W0, 0.)); s.T = T; return s
    def score(s, te, st=None):
        X = np.ascontiguousarray(s.X(s.start(te.F["lin"], te.F["rest"][:, 0]) if st is None else app(te.F["lin"], st), te.M)); D = dtw(X, s.T, w=s.Wc); R = np.zeros_like(D); re = ~s.core; f = lambda x: np.concatenate([x.mean(-2), x.max(-2), x.min(-2)], -1)
        for k in range(len(s.T)):
            A = align(X, np.repeat(s.T[k][None], len(X), 0), np.broadcast_to(W0, (len(X), L, 7)).copy())
            for g in range(7):
                c = re[k, :, g]
                if c.sum() >= 3: a, t = A[:, c][:, :, GI == g], s.T[k][c][:, GI == g]; R[:, k] += W0[g] * ((f(a) - f(t)) ** 2).sum(-1) / 3 * c.mean()
        S = np.full((len(X), s.nw), -np.inf); S[:, s.u] = -(D + R); return S
FUSED = lambda **k: Teach(table=.25, la=.2, lb=.2, **k)
MODELS = {"DTW, as in the recorder": plain("cut"), "DTW, fingers cut to 0-1 (my last advice)": plain("01"), "convolution": lambda: M0(conv(("cut",))), "trees": lambda: M0(trees("cut", 300)), "vote: DTW + convolution (last pick)": lambda: M0(avg(dtwm("01"), conv())),
          "FUSED (main pick)": lambda: FUSED(), "FUSED + your tolerance map": lambda: FUSED(tol=True, nu=4), "FUSED, your idea literally": lambda: LiteralT(), "FUSED + trees on the word's clock": lambda: OnClock(add_dtw=30.), "FUSED + convolution on the clock": lambda: OnClock("conv", add_dtw=30.)}
if __name__ == "__main__":
    T4 = load("snap", "snap3", "snap4"); P4 = [prep(t) for t in T4]; y4 = np.array([W[t.word] for t in T4]); s4 = np.array([session(t) for t in T4]); S4 = mkset(P4, y4, s4); print(len(T4), "takes;", "round 4:", (s4 == 4).sum())
    H4 = Hands(S4, (1, 2, 3)); H4.ix.update({(c, 4): np.where((y4 == c) & (s4 == 4))[0][0] for c in GOOD}); B4 = Bench(S4, (1, 2, 3, 4), (4,), P4); neural.NSRC[0] = S4; out = {}
    MODELS["neural network inside DTW"] = lambda: NeuralT("exam", steps=300, bs=32)
    print("settings locked, exam starts", time.strftime("%H:%M:%S"), flush=True)
    for n, mk in MODELS.items():
        r = arena(n, mk, S4, P4, H4, (1, 2, 3, 4), (4,), nbad=6, save=False); q = run(n, mk, B4, parts=("fing",), quiet=True); r["fing"], r["fing_w"] = float(q["fing"]), float(q.get("fing_w", q["fing"])); print(f"{'':58} fingers only (real words) {r['fing']*100:5.1f} -> {r['fing_w']*100:5.1f}", flush=True); out[n] = r
        json.dump(out, open(os.path.join(HERE_, "exam4.json"), "w"))
    from extra import curve, early, strangers
    print("strangers: every word is unknown once"); ST = {}
    for n in list(MODELS)[:-1]: e, kn, un = strangers(n, MODELS[n], S4, (1, 2, 3, 4), (4,)); ST[n] = dict(eer=e, known=np.array(kn).tolist(), unknown=np.array(un).tolist())
    ks = (0, 1, 2, 3, 5, 8, 12, 18); CU = {str(sv): curve(FUSED, ks, sv, S4, P4, H4, (1, 2, 3, 4), (4,), nbad=6) for sv in (0, 2.5)}; print("one-finger words after k heard signs:", {a: {k: round(100 * v, 1) for k, v in b.items()} for a, b in CU.items()}, flush=True)
    EA = early(S4, (1, 2, 3, 4), (4,)); fr = sorted({round(e[0], 2) for e in EA}); print("known after x of the sign:", {f: round(100 * np.mean([e[2] for e in EA if round(e[0], 2) == f])) for f in fr})
    json.dump(dict(strangers=ST, curve=CU, early=[(float(a), b, bool(c), d) for a, b, c, d in EA]), open(os.path.join(HERE_, "exam4_extra.json"), "w"))
