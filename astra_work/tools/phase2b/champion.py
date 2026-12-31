"""One fixed decision path. This module has no sealed-data reader or fit on query inputs."""
import json
from collections import Counter

from study_b import METHODS,ROOT,inventory
from harness import digest,table
from calibrate import cutoff

MANIFEST=ROOT/"docs/PHASE2_CHAMPION.json"
MODEL="Relative16"
MODE=METHODS.index(MODEL)
POLICY={"pool":"Quarter","own":"Mid","xsrc":"Floor99","xtgt":"Pad0.25"}


def decide(model,regime,cal_vectors,query_vectors):
    """Vectors only. Select policy once at enrollment, before scoring any queries."""
    def predict(x):
        return model.predict(x,MODE)[0]
    if regime in POLICY:
        scores=[predict(v)[1] for v in cal_vectors]
        anchors={k:model.info["Relative"+str(k)] for k in (90,95,99)}
        limit=cutoff(scores,POLICY[regime],anchors)
    elif regime in ("same","cross0","cross1","cross2"):
        limit=float("inf")
    else:
        raise ValueError("Unknown enrollment protocol")
    return [(y,s,s<=limit) for y,s in map(predict,query_vectors)]


def verify():
    frozen=json.loads(MANIFEST.read_text("utf8"))
    if frozen["status"]!="frozen" or frozen["model"]!=MODEL or frozen["policies"]!=POLICY:
        raise ValueError("Configuration mismatch")
    for name,sha in frozen["files"].items():
        if digest((ROOT/name).read_bytes())!=sha:
            raise ValueError(f"Frozen file changed: {name}")
    _,_,folds=inventory()
    if digest(table(folds))!=frozen["folds_sha256"]:
        raise ValueError("Fold mismatch")
    return frozen


def replay():
    """Verify the frozen operating points against the original development log."""
    from report_b import validate,read
    from study_folds import TWINS
    frozen=verify()
    fits=read("fits.csv")
    samples=validate()
    cal={}
    counts=Counter()
    decisions=[]
    for r in samples:
        i=r["fold"]
        score=r["values"][MODE]
        if r["role"]=="cal":
            cal.setdefault(i,[]).append(score)
            continue
        g=r["regime"]
        if g in POLICY:
            anchors={k:float(fits[r["fit"]]["Relative"+str(k)]) for k in (90,95,99)}
            accepted=score<=cutoff(cal[i],POLICY[g],anchors)
        else:
            accepted=True
        pred=r["pred16"]
        decisions.append(dict(fold=i,index=r["index"],label=pred,accepted=int(accepted)))
        if r["unknown"] and accepted:
            counts[g,"twin" if frozenset((pred,r["word"])) in TWINS else "other"]+=1
        if not r["unknown"] and accepted:
            counts[g,"kept"]+=1
            counts[g,"identified"]+=pred==r["word"]
    if digest(table(decisions))!=frozen["development_decisions_sha256"]:
        raise ValueError("Decision mismatch")
    print(len(decisions),"decisions verified",dict(counts))


if __name__=="__main__":
    replay()
