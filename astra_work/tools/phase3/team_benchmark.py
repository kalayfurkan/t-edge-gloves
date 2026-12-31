"""Shared last-take benchmark. No historical recording loader or exam replay."""
import ctypes as ct
import json
import math
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phase3.live import library
from phase3.runtime import BASE, MODE, ROOT, Champion, decode
from champion import verify
from harness import digest, table
from matching import cutoff
from protocols import CALIBRATION, Take, cross_fold
from study_check import roc95
from study_folds import TWINS, reserve
from study_match import Gallery, SCORES, native, score_rules

CUTOFF = "20261231_000000"
OPEN = ("pool", "own")
P1, P2 = "DBA-Scale + Joint", "Fuse-R int16 + Relative16"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def snapshot():
    root = ROOT/"recordings" if (ROOT/"recordings").is_dir() else ROOT.parent/"recordings"
    takes, vectors, latest = [], [], {}
    for path in sorted(root.glob("*/*.csv"), key=lambda p:p.as_posix()):
        word = path.parent.name
        match = re.fullmatch(re.escape(word)+r"_(.+)_(\d{8}_\d{6})", path.stem)
        if not match or match[2] >= CUTOFF:
            continue
        who, stamp = match.groups()
        raw, js = path.read_bytes(), path.with_suffix(".json").read_bytes()
        meta = json.loads(js)
        require((meta["word"],meta["who"]) == (word,who) and meta["cal_time"], str(path))
        t = Take(len(takes), word+"/"+path.stem, who, meta["cal_time"], word, digest(raw), digest(js))
        takes.append(t)
        vectors.append(BASE.vector(decode(raw, meta)))
        if word not in latest or stamp > latest[word].take[-15:]:
            latest[word] = t
    test = tuple(latest[w] for w in sorted(latest))
    train = tuple(t for t in takes if t != latest[t.word])
    require(all(t.take[-15:] < latest[t.word].take[-15:] for t in train), "Tied last timestamp")
    require(Counter(t.who for t in test) == {"fuat":30,"furkan":20}, "Test inventory changed")
    require(Counter(t.who for t in train) == {"fuat":283,"furkan":180}, "Train inventory changed")
    require(len({t.csv_sha256 for t in takes}) == 513, "Duplicate recording")
    return train, test, vectors


def plans(train, test):
    words = sorted(t.word for t in test)
    for group in sorted({t.group for t in test}):
        who = group[0]
        queries = tuple(t for t in test if t.group == group)
        clean = tuple(t for t in train if t.group != group)
        for split, rows in (("literal",train), ("disjoint",clean)):
            yield split,"pooled",rows,(),queries,()
            yield split,"same",tuple(t for t in rows if t.who == who),(),queries,()
        for k in range(3):
            f = cross_fold(clean,group,queries,k)
            # Keep all 50. Also report the historical exact-quota subset.
            yield "disjoint",f.protocol,f.gallery,(),queries,()
        for j in range(5):
            unknown = tuple(words[j::5])
            for p in OPEN:
                held = reserve(who,group) if p=="own" else {b if a==group else a for a,b in CALIBRATION}
                allowed = [t for t in clean if t.word not in unknown and (p=="pool" or t.who==who)]
                refs = tuple(t for t in allowed if t.group not in held)
                taught = {t.word for t in refs}
                cal = tuple(t for t in allowed if t.group in held and t.word in taught)
                yield "disjoint",p,refs,cal,queries,unknown


def validate(train, test, jobs):
    require(not set(train) & set(test), "Test take in training")
    for split,p,g,cal,q,u in jobs:
        require(set(g+cal)<=set(train) and set(q)<=set(test), "Role mismatch")
        require(not {r.group for r in g} & {r.group for r in cal}, "Calibration leakage")
        if split!="literal":
            require(not {r.group for r in q} & {r.group for r in g+cal}, "Wearing leakage")
        require(not set(u) & {r.word for r in g+cal}, "Untaught word leakage")
        require((p in OPEN)==bool(cal)==bool(u), "Calibration role")
        if p in ("own","same"):
            require(all(t.who==q[0].who for t in g+cal), "Wrong signer")
        if p.startswith("cross"):
            source = {t for t in train if t.who!=q[0].who}
            require(source <= set(g), "Incomplete source gallery")
            support = [t for t in g if t.who==q[0].who]
            require(all(n==int(p[-1]) for n in Counter(t.word for t in support).values())
                    and len({(t.word,t.group) for t in support})==len(support), "Bad support")


def rank_dba(base, x, beta):
    costs = base.costs(x)
    top = sorted(costs, key=costs.get)[:3]
    joint = score_rules(costs, top[0], base.params)[SCORES.index("joint")]
    # Display only. Phase 1 has distances, no intrinsic posterior. Use the
    # already fitted DBA temperature of the same gallery's frozen P2 branch.
    d = max(costs[top[0]],1e-6)
    weights = {w:(d/max(v,1e-6))**beta for w,v in costs.items()}
    return top, [weights[w]/sum(weights.values()) for w in top], joint, [costs[w] for w in top]


def rank_fuse(model, x):
    n = len(model.words)
    probs, score = (ct.c_float*n)(), ct.c_float()
    if model.lib.rank_champion(model.ptr,x,MODE,n,probs,ct.byref(score)):
        raise ValueError(model.lib.failure().decode())
    top = sorted(range(n),key=lambda i:-probs[i])[:3]
    labels = [model.words[i] for i in top]
    require((labels[0],score.value)==model.score(x) and abs(sum(probs)-1)<1e-5, "Ranking mismatch")
    return labels, [probs[i] for i in top], score.value, []


def evaluate(cases, vectors):
    gallery = cases[0][1][2]
    base = Gallery(BASE,gallery,vectors)
    base.cohorts(vectors)
    groups = Counter(t.group for t in gallery)
    words = {t.word for t in gallery}
    trials, folds = [], []
    with Champion(gallery,vectors,library()) as model:
        beta = model.info["beta_dba"]
        for no,(split,p,_,cal,queries,u) in cases:
            for name in (P1,P2):
                def rank(t):
                    x = vectors[t.index]
                    return rank_dba(base,x,beta) if name==P1 else rank_fuse(model,x)
                scores = [rank(t)[2] for t in cal]
                limit = (cutoff(scores) if name==P1 else model.limit(p,scores)) if cal else None
                info = dict(fold=no,split=split,protocol=p,model=name)
                folds.append(dict(**info, gallery=" ".join(str(t.index) for t in gallery),
                    calibration=" ".join(str(t.index) for t in cal), unknown_words=" ".join(u),
                    calibration_scores=" ".join(map(str,scores)), threshold=limit,beta_dba=beta))
                for t in queries:
                    top, probs, score, dist = rank(t)
                    require(math.isfinite(score) and set(top)<=words, "Invalid output")
                    shots = sum(r.who==t.who and r.word==t.word for r in gallery)
                    exact = not p.startswith("cross") or shots==int(p[-1])
                    unknown = t.word in u
                    trials.append(dict(**info, take=t.take+".csv", target=t.who, cal_time=t.cal_time,
                        word=t.word, pred=top[0], correct=int(t.word==top[0]), gallery_n=len(gallery),
                        shared_wearing=int(bool(groups[t.group])), same_wearing_n=groups[t.group],
                        shared_word_wearing=int(any(r.group==t.group and r.word==t.word for r in gallery)),
                        exact_quota=int(exact), taught=int(t.word in words), unknown=int(unknown),
                        block=" ".join(u), score=score, threshold=limit,
                        accepted=int(score<=limit) if cal else "", twin=int(frozenset((t.word,top[0])) in TWINS),
                        **{f"rank{i}":w for i,w in enumerate(top,1)},
                        **{f"p{i}":v for i,v in enumerate(probs,1)},
                        **{f"distance{i}":dist[i-1] if dist else "" for i in range(1,4)}))
    return trials,folds


def summaries(trials):
    groups = defaultdict(list)
    for r in trials:
        for target in ("all",r["target"]):
            groups[r["split"],r["protocol"],r["model"],target].append(r)
    closed, opened = [], []
    for (split,p,model,target),rows in groups.items():
        info = dict(split=split,protocol=p,model=model,target=target)
        n = {"all":50,"fuat":30,"furkan":20}[target]
        if p not in OPEN:
            require(len(rows)==len({r["take"] for r in rows})==n, "Incomplete closed set")
            hits = sum(r["correct"] for r in rows)
            eligible = [r for r in rows if r["exact_quota"] and r["taught"]]
            closed.append(dict(**info,correct=hits,n=n,accuracy=100*hits/n,
                shared=sum(r["shared_wearing"] for r in rows),eligible_n=len(eligible),
                eligible_correct=sum(r["correct"] for r in eligible)))
        else:
            u = [r for r in rows if r["unknown"]]
            k = [r for r in rows if r["taught"]]
            require(len(rows)==5*n and len(u)==len({r["take"] for r in u})==n, "Incomplete open set")
            fa = [r for r in u if r["accepted"]]
            kept = [r for r in k if r["accepted"]]
            identified = sum(r["correct"] for r in kept)
            roc = roc95([dict(r,values=[r["score"]]) for r in u+k],0)[0]
            opened.append(dict(**info,unknown=n,known=len(k),unsupported=4*n-len(k),
                false_accepts=len(fa),twin=sum(r["twin"] for r in fa),kept=len(kept),identified=identified,
                far=100*len(fa)/n,retention=100*len(kept)/len(k),id_kept=100*identified/len(k),far95=roc))
    return closed,opened


def main():
    verify()  # Pinned code, manifests and folds only. No historical signal reads.
    train,test,vectors = snapshot()
    jobs = list(plans(train,test))
    validate(train,test,jobs)
    grouped = defaultdict(list)
    for i,job in enumerate(jobs):
        grouped[job[2]].append((i,job))
    print(len(jobs),"folds,",len(grouped),"unique galleries",flush=True)
    library()
    native()
    trials,folds = [],[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for a,b in pool.map(lambda cases:evaluate(cases,vectors),grouped.values()):
            trials.extend(a)
            folds.extend(b)
    trials.sort(key=lambda r:(r["fold"],r["model"],r["take"]))
    folds.sort(key=lambda r:(r["fold"],r["model"]))
    closed,opened = summaries(trials)
    split = [dict(**vars(t),role="test" if t in test else "train") for t in sorted(train+test,key=lambda t:t.index)]
    errors = [r for r in trials if r["protocol"] not in OPEN and not r["correct"]]
    for key,rows in dict(split=split,folds=folds,closed=closed,open=opened,trials=trials,errors=errors).items():
        (ROOT/"docs"/f"team_benchmark_{key}.csv").write_bytes(table(rows))
    for r in closed:
        if r["target"]=="all":
            print(r["split"],r["protocol"],r["model"],f'{r["correct"]}/{r["n"]}')
    for r in opened:
        if r["target"]=="all":
            print(r["protocol"],r["model"],f'FAR {r["far"]:.2f}% kept {r["retention"]:.2f}%')


if __name__=="__main__":
    main()
