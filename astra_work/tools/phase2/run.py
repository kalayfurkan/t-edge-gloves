"""Run all outer assessments with deterministic inner training and no test mode."""
from concurrent.futures import ThreadPoolExecutor

from harness import (BASE, Fit, METHODS, OUT, engine, inventory, load_signal, save,
                     guard)
from matching import cutoff
from study import gallery_groups


def evaluate(job,vectors):
    number,cases=job
    fold=cases[0][1]
    for _,f in cases:
        guard(f)
        if f.gallery!=fold.gallery:
            raise ValueError("Different galleries cannot reuse a fit")
    rows,calibration,inner=[],[],[]
    with Fit(fold,vectors) as model:
        info=dict(fit=number, gallery=len(fold.gallery), words=len(model.words), **model.info)
        for part,roles in enumerate(model.roles):
            inner.append(dict(fit=number,part=part,
                         **{name:" ".join(str(t.index) for k,t in zip(roles,fold.gallery) if k==role)
                            for role,name in enumerate(("excluded","train","query"))}))
        cache={}
        def infer(t):
            if t.index not in cache:
                cache[t.index]=model.predict(vectors[t.index])
            return cache[t.index]
        for no,f in cases:
            limits={}
            for i,m in enumerate(METHODS):
                if not f.calibration:
                    break
                values=[infer(t)[0][i][1] for t in f.calibration]
                limits[m]=cutoff(values)
                calibration.append(dict(fold=no,method=m,threshold=limits[m],
                    retained=sum(x<=limits[m] for x in values),scores=" ".join(map(str,values))))
            for t in f.queries:
                predictions,top=infer(t)
                for m,(label,score) in zip(METHODS,predictions):
                    accept=m not in limits or score<=limits[m]
                    rows.append(dict(fit=number,fold=no,method=m,index=t.index,regime=f.protocol,
                                     target=t.who,word=t.word,unknown=int(t.word in f.unknown),
                                     pred=label,score=score,accepted=int(accept),top5=" ".join(top)))
    return rows,calibration,inner,info


def main():
    dev,folds,records=inventory()
    groups=list(gallery_groups(folds))
    print(f"Verified {len(folds)} outer folds, {len(groups)} galleries",flush=True)
    save("folds.csv",records)
    engine()
    vectors=[BASE.vector(load_signal(t)) for t in dev]
    rows,limits,inner,models=[],[],[],[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,(trials,cals,nested,meta) in enumerate(pool.map(lambda x:evaluate(x,vectors),enumerate(groups))):
            rows.extend(trials)
            limits.extend(cals)
            inner.extend(nested)
            models.append(meta)
            if i%25==0:
                print(f"Fitted {i+1}/{len(groups)}",flush=True)
    save("fits.csv",models)
    save("inner.csv",inner)
    save("cutoffs.csv",limits)
    save("trials.csv",rows)
    print("Saved",len(rows),"decisions to",OUT)


if __name__=="__main__":
    main()
