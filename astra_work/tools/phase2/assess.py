"""Reconcile every decision against the frozen roles before computing metrics."""
import csv
import math
from collections import Counter, defaultdict
from statistics import mean

from harness import METHODS, OUT, REGIMES, ROOT, inventory, save, table, inner_roles
from matching import cutoff
from study import gallery_groups
from study_check import roc95
from study_folds import TWINS


def read(name):
    with (OUT/name).open(encoding="utf-8") as f:
        yield from csv.DictReader(f)


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def pct(n,d):
    return round(100*n/d,4)


def validate():
    dev,folds,records=inventory()
    require((OUT/"folds.csv").read_bytes()==table(records),"Outer fold changes")
    groups=list(gallery_groups(folds))
    lookup={no:i for i,cases in enumerate(groups) for no,_ in cases}
    trained=list(read("fits.csv"))
    split=list(read("inner.csv"))
    require(len(split)==4*len(groups) and len(trained)==len(groups),"Missing fit")
    for j,cases in enumerate(groups):
        gallery=cases[0][1].gallery
        yes=0
        for part,roles in enumerate(inner_roles(gallery)):
            row=split[4*j+part]
            require((int(row["fit"]),int(row["part"]))==(j,part),"Inner fit order")
            for i,k in enumerate(("excluded","train","query")):
                require([int(t) for t in row[k].split()]==[t.index for t,r in zip(gallery,roles) if r==i],
                        "Incorrect training provenance")
            known={t.word for t,r in zip(gallery,roles) if r==1}
            yes+=sum(t.word in known for t,r in zip(gallery,roles) if r==2)
        fit=trained[j]
        require(yes==int(float(fit["inner_known"])) and 0<yes<len(gallery),"Wrong verifier labels")
        require(int(float(fit["chosen"]))==(1 if float(fit["nll_rocket"])<=float(fit["nll_interval"]) else 2),
                "Non-nested model selection")
    limits,maximum={},{}
    for r in read("cutoffs.csv"):
        no,m=int(r["fold"]),r["method"]
        values=list(map(float,r["scores"].split()))
        require(len(folds[no].calibration)==len(values)>0,"Incorrect threshold sample count")
        require(cutoff(values)==float(r["threshold"]),"Threshold mismatch")
        require(sum(x<=cutoff(values) for x in values)==int(r["retained"]),"Wrong calibration count")
        limits[no,m]=float(r["threshold"])
        maximum[no,m]=max(values)
    require(len(limits)==len(METHODS)*sum(bool(f.calibration) for f in folds),"Missing thresholds")
    expected={(i,r.index) for i,f in enumerate(folds) for r in f.queries}
    taught=[{r.word for r in f.gallery} for f in folds]
    data=defaultdict(dict)
    for row in read("trials.csv"):
        no,m,t=int(row["fold"]),row["method"],int(row["index"])
        q,f=dev[t],folds[no]
        key=no,t
        require(m in METHODS and key in expected and key not in data[m],"Duplicate or stray prediction")
        require((int(row["fit"]),row["regime"],row["target"],row["word"])==
                (lookup[no],f.protocol,q.who,q.word),"Incorrect query")
        top=row["top5"].split()
        require(len(set(top))==5 and set(top)<=taught[no] and row["pred"] in taught[no],
                "Untaught class used")
        if m in ("Judge","Hybrid"):
            require(row["pred"] in top,"Prediction outside shortlist")
        if m=="DBA-Scale":
            require(row["pred"]==top[0],"Shortlist not ranked")
        if m.startswith(("Verify","Neighbor")):
            require(row["pred"]==data["Fusion"][key]["pred"],"Verifier changed identity")
        score=float(row["score"])
        accept=score<=limits.get((no,m),math.inf)
        require(math.isfinite(score) and int(row["accepted"])==accept,"Wrong decision")
        require(int(row["unknown"])==(q.word in f.unknown),"Wrong unknown status")
        row.update(index=t,block=tuple(sorted(f.unknown)),values=[score],accepted=accept,
                   relaxed=score<=maximum.get((no,m),math.inf),
                   unknown=q.word in f.unknown,twin=frozenset((q.word,row["pred"])) in TWINS,
                   correct=row["pred"]==q.word,hit=q.word in top)
        data[m][key]=row
    for m in METHODS:
        require(set(data[m])==expected,"Incomplete evaluation")
    print("Verified",len(groups),"fits,",len(split),"inner splits,",len(limits),"cutoffs,",
          len(expected)*len(METHODS),"decisions")
    return data


def assess(data):
    reference=data["DBA-Scale"]
    paired={r["index"] for r in reference.values() if r["regime"]=="cross2"}
    closed,opened,confusions=[],[],[]
    for method in METHODS:
        by_protocol=defaultdict(list)
        for key,row in data[method].items():
            by_protocol[row["regime"]].append((row,reference[key]))
        for regime,queries in by_protocol.items():
            if regime not in REGIMES:
                counts=Counter((x["word"],x["pred"]) for x,_ in queries if not x["correct"])
                for (truth,pred),n in counts.most_common():
                    confusions.append(dict(method=method,protocol=regime,truth=truth,prediction=pred,count=n))
            for who in ("all","fuat","furkan"):
                pairs=[(x,b) for x,b in queries if who in ("all",x["target"])]
                rows=[x for x,_ in pairs]
                if regime not in REGIMES:
                    total=Counter(x["word"] for x in rows)
                    right=Counter(x["word"] for x in rows if x["correct"])
                    hits=sum(right.values())
                    subset=[x for x in rows if x["index"] in paired]
                    closed.append(dict(method=method,protocol=regime,target=who,n=len(rows),words=len(total),
                        correct=hits,top1=pct(hits,len(rows)),macro=round(100*mean(right[w]/total[w] for w in total),4),
                        gained=sum(x["correct"] and not b["correct"] for x,b in pairs),
                        lost=sum(b["correct"] and not x["correct"] for x,b in pairs),
                        paired_n=len(subset) if regime!="same" else "",
                        paired_correct=sum(x["correct"] for x in subset) if regime!="same" else "",
                        shortlist_hits=sum(x["hit"] for x in rows),twin_errors=sum(x["twin"] for x in rows)))
                else:
                    u=[r for r in rows if r["unknown"]]
                    k=[r for r in rows if not r["unknown"]]
                    fa=[r for r in u if r["accepted"]]
                    kept=[r for r in k if r["accepted"]]
                    curve,twin,other=roc95(rows,0)
                    opened.append(dict(method=method,regime=regime,target=who,unknown=len(u),known=len(k),
                        false_accepts=len(fa),kept=len(kept),identified=sum(x["correct"] for x in kept),
                        twin=sum(x["twin"] for x in fa),other=sum(not x["twin"] for x in fa),
                        far95=curve,far=pct(len(fa),len(u)),retention=pct(len(kept),len(k)),
                        max_cal_fa=sum(x["relaxed"] for x in u),max_cal_kept=sum(x["relaxed"] for x in k),
                        max_cal_identified=sum(x["relaxed"] and x["correct"] for x in k)))
    with (ROOT/"docs"/"phase1b_open.csv").open() as f:
        old={(r["regime"],r["target"]):r for r in csv.DictReader(f)
             if r["method"]=="DBA-Scale" and r["rule"]=="joint"}
    for row in opened:
        if row["method"]=="DBA-Scale":
            prior=old[row["regime"],row["target"]]
            for k in ("unknown","known","false_accepts","kept","identified","twin","other"):
                require(int(prior[k])==row[k],f"Frozen {k} mismatch: {row}")
            require(float(prior["roc95"])==row["far95"],"Frozen ROC mismatch")
    with (ROOT/"docs"/"phase1b_closed.csv").open() as f:
        old=next(r for r in csv.DictReader(f) if r["method"]=="DBA-Scale")
    for row in closed:
        if row["method"]=="DBA-Scale":
            require(int(old[row["protocol"]+"_"+row["target"]+"_pred"])==row["correct"],
                    "Frozen closed-set mismatch")
    save("closed.csv",closed)
    save("open.csv",opened)
    save("confusions.csv",confusions)
    for m in METHODS:
        print(m,[x["correct"] for x in closed if x["method"]==m and x["target"]=="all"],
              [(x["far95"],x["far"],x["retention"]) for x in opened if x["method"]==m
               and x["target"]=="all" and x["regime"]=="pool"])


if __name__=="__main__":
    assess(validate())
