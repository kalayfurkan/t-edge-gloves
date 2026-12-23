"""Closest word pairs and unknown-word check on rounds 1-3."""
from models import *
t3 = round3; PA = P + [prep(t) for t in t3]; ya = np.r_[y, [W[t.word] for t in t3]]; ses = np.r_[rnd, np.full(len(t3), 3)]
b1, b2 = B(PA, ya, "01"), B(PA, ya, "own"); D = shp(dtw(cost(b1, b1), 15), b1, b1)
diff = ses[:, None] != ses[None]; same = ya[:, None] == ya[None]
within = np.array([np.sqrt(D[same & diff & (ya[:, None] == c)]).mean() for c in range(NW)]); print("typical distance between two takes of one word (sqrt cost): %.3f" % np.median(within)); print("least repeatable:", [(words[i], round(within[i] / np.median(within), 2)) for i in np.argsort(-within)[:4]])
R = []
for a in range(NW):
    for b in range(a + 1, NW): R.append((np.sqrt(D[np.ix_(ya == a, ya == b)]).mean() / ((within[a] + within[b]) / 2), words[a], words[b]))
R.sort(); print("closest pairs, distance / own spread:"); [print(f"   {r:.1f}x  {a} / {b}") for r, a, b in R[:8]]; print("pairs under 2.5x:", sum(r < 2.5 for r, *_ in R), "of", len(R))
def known_unknown(Sfun):
    kn, un, ok = [], [], []
    for s in (1, 2, 3):
        for i in np.where(ses == s)[0]:
            tr = np.where(ses != s)[0]
            if (ya[tr] == ya[i]).sum() == 0: continue
            k = D[i, tr]; kn.append(k.min()); un.append(k[ya[tr] != ya[i]].min()); ok.append(ya[tr][k.argmin()] == ya[i])
    return np.array(kn), np.array(un), np.array(ok)
kn, un, ok = known_unknown(None); print(f"\neach round against the other two: {ok.sum()}/{len(ok)} right")
for q in (100, 95): th = np.percentile(kn, q); print(f"limit that accepts {q}% of known words: lets {100*(un<=th).mean():.0f}% of unknown words through")
