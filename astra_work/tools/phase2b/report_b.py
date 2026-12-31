"""Audit scores and report retrospective ROC separately from applied acceptance."""
import csv
import math
from collections import Counter,defaultdict

from study_b import (METHODS, NAMES, OUT, ROOT, gallery_groups, guard, inventory,
                     roles_for, save, table)
from calibrate import cutoff,POLICIES
from study_check import roc95
from study_folds import TWINS,REGIMES


def read(name):
    with (OUT/name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def check(ok):
    if not ok:
        raise ValueError("Phase 2B provenance or score mismatch")


def validate():
    dev,folds,records=inventory()
    check((OUT/"folds.csv").read_bytes()==table(records))
    groups=list(gallery_groups(folds))
    fits=read("fits.csv")
    parts=iter(read("inner.csv"))
    scores=iter(read("scores.csv"))
    check(len(fits)==len(groups))
    data=[]
    for j,cases in enumerate(groups):
        g=cases[0][1].gallery
        known=extra=0
        for part,roles in enumerate(roles_for(g)):
            record=next(parts)
            check(int(record["fit"])==j and int(record["part"])==part)
            for k,name in enumerate(("excluded","train","query")):
                check(list(map(int,record[name].split()))==[t.index for t,r in zip(g,roles) if r==k])
            train=[t for t,r in zip(g,roles) if r==1]
            probes=[t for t,r in zip(g,roles) if r==2]
            check(not {t.group for t in train}&{t.group for t in probes})
            if part>=4:
                check(not {t.who for t in train}&{t.who for t in probes})
                extra+=len(probes)
            else:
                taught={t.word for t in train}
                known+=sum(t.word in taught for t in probes)
        info=fits[j]
        check(known==float(info["inner_known"]) and extra==float(info["extra"]))
        classes=len({r.word for r in g})
        protos=len({(r.who,r.word) for r in g})
        for bits in (16,32):
            for size,d in (("small",384),("full",1536)):
                check(float(info[size+str(bits)])==storage(bits,classes,protos,d))
        for i,f in cases:
            guard(f)
            check(f.gallery==g)
            taught={t.word for t in g}
            for role,rows in (("cal",f.calibration),("query",f.queries)):
                for t in rows:
                    r=next(scores)
                    check((int(r["fit"]),int(r["fold"]),r["role"],int(r["index"]))==(j,i,role,t.index))
                    check({r["pred16"],r["pred32"]}<=taught)
                    values=[float(r[m]) for m in METHODS]
                    check(all(map(math.isfinite,values)))
                    if not extra:
                        check(values[2]==values[5] and values[9]==values[12])
                    data.append(dict(fold=i,fit=j,role=role,index=t.index,regime=f.protocol,
                        word=t.word,target=t.who,block=tuple(sorted(f.unknown)),
                        unknown=t.word in f.unknown,values=values,pred16=r["pred16"],pred32=r["pred32"]))
    check(next(parts,None) is None and next(scores,None) is None)
    print("Verified",len(fits),"fits and",len(data),"vectors")
    return data


def storage(bits,c,p,d):
    # Flash arrays excluding kernel bank, temperatures, verifier and cutoff.
    return (bits//8*(448*p+c*(1536+d))+(4*(p+2*c) if bits==16 else 0)
            +2*p+56+20*c+8*d)


def pct(n,d):
    return round(100*n/d,4)


def summarize(data):
    cal=defaultdict(list)
    fits=read("fits.csv")
    anchors={}
    groups=defaultdict(list)
    for r in data:
        if r["role"]=="cal":
            check(not r["unknown"])
            cal[r["fold"]].append(r["values"])
            anchors[r["fold"]]=fits[r["fit"]]
        else:
            groups[r["regime"]].append(r)
    closed,opened,limits=[],[],[]
    for regime,queries in groups.items():
        for target in ("all","fuat","furkan"):
            rows=[r for r in queries if target in ("all",r["target"])]
            if regime not in REGIMES:
                for bits in ("32","16"):
                    hits=sum(r["pred"+bits]==r["word"] for r in rows)
                    closed.append(dict(bits=bits,regime=regime,target=target,n=len(rows),
                        correct=hits,accuracy=pct(hits,len(rows)),
                        flips=sum(r["pred16"]!=r["pred32"] for r in rows)))
                continue
            for i,method in enumerate(METHODS):
                for r in rows:
                    r["pred"]=r["pred"+method[-2:]]
                    r["twin"]=frozenset((r["pred"],r["word"])) in TWINS
                curve,twin95,other95=roc95(rows,i)
                u=[r for r in rows if r["unknown"]]
                k=[r for r in rows if not r["unknown"]]
                nfolds=sorted({r["fold"] for r in rows})
                for policy in POLICIES:
                    def thresholds(j):
                        return {f:cutoff([s[j] for s in cal[f]],policy,
                                  {k:float(anchors[f][method[:-2]+str(k)]) for k in (90,95,99)})
                                for f in nfolds}
                    ts=thresholds(i)
                    ref=thresholds(i%len(NAMES))
                    if target=="all":
                        limits.extend(dict(method=method,policy=policy,fold=f,n=len(cal[f]),limit=t)
                                      for f,t in ts.items())
                    def accepted(r):
                        return r["values"][i]<=ts[r["fold"]]
                    fa=[r for r in u if accepted(r)]
                    kept=[r for r in k if accepted(r)]
                    opened.append(dict(method=method,policy=policy,regime=regime,target=target,
                        unknown=len(u),known=len(k),false_accepts=len(fa),kept=len(kept),
                        identified=sum(r["pred"]==r["word"] for r in kept),
                        twin=sum(r["twin"] for r in fa),other=sum(not r["twin"] for r in fa),
                        far95=curve,twin95=twin95,other95=other95,far=pct(len(fa),len(u)),
                        retention=pct(len(kept),len(k)),
                        flips=sum(accepted(r)!=(r["values"][i%len(NAMES)]<=ref[r["fold"]]) for r in rows),
                        label_flips=sum(r["pred"]!=r["pred32"] for r in rows)))
    save("closed.csv",closed)
    save("open.csv",opened)
    save("cutoffs.csv",limits)
    print("Thresholds",len(limits))
    print([r for r in closed if r["target"]=="all"])
    for m in METHODS:
        if m.endswith("32"):
            continue
        print(m,"   Pool / Same / Xsrc / Xtgt, FAR and retention")
        for policy in POLICIES:
            cases=[r for r in opened if r["method"]==m and r["policy"]==policy and r["target"]=="all"]
            print(policy," ".join(f"{r['far']:.1f}/{r['retention']:.1f}" for r in cases))


if __name__=="__main__":
    summarize(validate())
