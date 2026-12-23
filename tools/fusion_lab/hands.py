"""Words that differ in ONE finger: 60 families. Each family = a hand put together from five words' fingers + one movement, and five copies with one finger swapped."""
from unified import *
def lev(S, P=None): U = S.F["cut"]; return U[:, 25:].mean(1)              # held level, only used to make sure that the swapped finger really differs
class Hands:
    def __init__(h, S, rounds, nfam=60, seed=9, gap=.45):
        rg = np.random.default_rng(seed); ix = {(c, r): np.where((S.y == c) & (S.ses == r))[0][0] for c in GOOD for r in rounds}; h.ix = ix; lv = lev(S); m = {c: np.mean([lv[ix[c, r]] for r in rounds], 0) for c in GOOD}; h.w = []
        for k in range(nfam):
            while True:
                base = list(rg.choice(GOOD, 6)); fam = [tuple(base)]
                for f in range(5):
                    o = [c for c in GOOD if abs(m[c][f] - m[base[f]][f]) > gap]
                    if o: v = list(base); v[f] = rg.choice(o); fam.append(tuple(v))
                if len(fam) == 6: break
            h.w += fam
        h.n = len(h.w); h.fam = np.repeat(np.arange(nfam), 6)
    def make(h, S, r):
        A = np.array([[h.ix[c, r] for c in w] for w in h.w]); F = {k: np.stack([v[A[:, f], :, f] for f in range(5)], 2) for k, v in S.F.items()}; return Set(F, S.M[A[:, 5]], np.arange(h.n), np.full(h.n, r), S.dur[A[:, 5]]), A
def hands(name, mk, H, S=REAL, rounds=(1, 2, 3), test=None, warm=True, quiet=False):
    t0 = time.time(); fr, wa, det = [], [], []
    for r in test or rounds:
        trr = [q for q in rounds if q != r]; tr = cat([H.make(S, q)[0] for q in trr]); te, A = H.make(S, r); m = mk().fit(tr, H.n); s = m.score(te); fr.append(s.argmax(1) == te.y); det.append((s, te.y, r))
        if warm:                                                 # the glove has heard the real signs of this wearing (five fingers come from five takes, so all are heard; it never hears a made-up hand)
            tx = np.where((S.ses != r) if len(test or rounds) > 1 else (S.ses < r))[0]; mr = mk().fit(S.take(tx), NW); q = np.where((S.ses == r) & np.isin(S.y, S.y[tx]))[0]; st = mr.listen(S.take(q)); 
            if st is not None: wa.append(m.score(te, st).argmax(1) == te.y)
    a, b = np.mean(np.concatenate(fr)), np.mean(np.concatenate(wa)) if wa else np.nan; LOG.setdefault(name, {}).update(hand=a, hand_w=b, hdet=det)
    if not quiet: print(f"{name:52} one-finger words: fresh {a*100:5.1f}  warm {b*100:5.1f}   [{time.time()-t0:.0f}s]", flush=True)
    return a, b
H3 = Hands(REAL, (1, 2, 3))
if __name__ == "__main__":
    print(H3.n, "made-up words in", H3.n // 6, "families")
    hands("DTW 0-1 (last report)", plain("01"), H3); hands("DTW as in the recorder", plain("cut"), H3) if 0 else None
    for n, k in {"wrist teaches fingers": {}, "  capped": dict(cap=.3), "  no harmonising": dict(harmonise=False), "  no harmonising, every take": dict(harmonise=False, each=True), "  every take kept": dict(each=True), "  tolerance per sensor": dict(tol=True), "  tolerance per word nu 1": dict(tol=True, nu=1), "  tolerance per word nu 2": dict(tol=True, nu=2), "  tolerance per word nu 6": dict(tol=True, nu=6), "  tolerance per word nu 4 capped": dict(tol=True, nu=4, cap=6)}.items(): hands(n, lambda: One(**k), H3)
