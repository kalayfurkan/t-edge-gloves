"""One-shot scoring. Reporting can be rebuilt independently from logged decisions."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone

from runtime import ROOT, BASE, Champion, decode
import champion
from harness import digest, table, inventory, load_signal
from protocols import CALIBRATION, MANIFEST, LOCKED, Take, cross_fold, matches_digest
from study_folds import REGIMES, TWINS, reserve
from study_match import Gallery, SCORES
from matching import cutoff

DOCS = ROOT/"docs"
AUDIT_LOG = DOCS/"final_exam_audit.csv"
P1, P2 = "DBA-Scale + Joint", "Fuse-R int16 + Relative16"


def require(value, message):
    if not value:
        raise ValueError(message)


def verify():
    frozen = champion.verify()
    require(digest(MANIFEST.read_bytes()) == frozen["data"]["split_sha256"], "Split hash")
    champion.replay()
    dev, _, _ = inventory()
    require(len(dev)==348, "Development count")
    return dev


def plans(dev):
    """All enrollment choices depend only on the frozen development inventory."""
    words = sorted({t.word for t in dev})
    for who in ("fuat", "furkan"):
        group = (who, "unseen")
        source = "furkan" if who=="fuat" else "fuat"
        yield who, "same", "", tuple(t for t in dev if t.who==who), (), ()
        yield who, "pooled", "", dev, (), ()
        for k in range(3):
            f = cross_fold(dev, group, (), k)
            yield who, f.protocol, "", f.gallery, (), ()
        for j in range(5):
            unknown = tuple(words[j::5])
            allowed = [t for t in dev if t.word not in unknown]
            for regime in REGIMES:
                if regime=="pool":
                    reserved = {a for a,b in CALIBRATION}
                    ref = None
                else:
                    ref = who if regime=="own" else source
                    reserved = reserve(source if regime=="xsrc" else who, group)
                gallery = tuple(t for t in allowed if t.group not in reserved and
                                (ref is None or t.who==ref))
                taught = {t.word for t in gallery}
                cal = tuple(t for t in allowed if t.group in reserved and t.word in taught)
                yield who, regime, j, gallery, cal, unknown


def enroll(dev, stack):
    vectors = [BASE.vector(load_signal(t)) for t in dev]
    bank, cases, log = {}, [], []
    for who, regime, block, gallery, cal, unknown in plans(dev):
        require(set(gallery+cal)<=set(dev), "Non-development input")
        require(not {t.group for t in gallery} & {t.group for t in cal}, "Calibration overlap")
        require(not set(unknown) & {t.word for t in gallery+cal}, "Unknown in fit")
        require(len({t.word for t in gallery})==50-len(unknown), "Missing taught class")
        if unknown:
            require(len(cal)>=20, "Insufficient calibration")
        if regime in ("xsrc","cross0"):
            require(all(t.who!=who for t in gallery+cal), "Target leakage")
        if gallery not in bank:
            base = Gallery(BASE, gallery, vectors)
            base.cohorts(vectors)
            model = stack.enter_context(Champion(gallery, vectors))
            bank[gallery] = base, model
        base, model = bank[gallery]
        support = Counter(t.word for t in gallery if t.who==who)
        for name in (P1,P2):
            def score(x, model=model, base=base, name=name):
                if name==P2:
                    return model.score(x)
                word, values = base.infer(x)
                return word, values[SCORES.index("joint")]
            scores = [score(vectors[t.index])[1] for t in cal]
            limit = (cutoff(scores) if name==P1 else model.limit(regime,scores)) if cal else None
            row = dict(case=len(log), model=name, target=who, protocol=regime, block=block,
                       unknown_words=" ".join(unknown), gallery=" ".join(str(t.index) for t in gallery),
                       calibration=" ".join(str(t.index) for t in cal),
                       calibration_scores=" ".join(map(str,scores)), threshold=limit)
            log.append(row)
            cases.append((row, score, support))
    require(len(log)==100, "Missing cases")
    print(len(bank), "distinct development galleries fitted", flush=True)
    return cases, log


def sealed(dev):
    root = ROOT/"recordings"
    with MANIFEST.open(encoding="utf8") as f:
        manifest = {r["take"]:r for r in csv.DictReader(f)}
    def keys(suffix):
        return {p.relative_to(root).with_suffix("").as_posix() for p in root.glob("*/*."+suffix)}
    files = keys("csv")
    require(files==keys("json") and len(files)==514 and set(manifest)<=files, "Snapshot changed")
    entries, vectors = [], {}
    for key in sorted(files-{t.take for t in dev}):
        raw, metadata = ((root/key).with_suffix(ext).read_bytes() for ext in (".csv",".json"))
        meta = json.loads(metadata)
        bench = "A" if key in manifest else "B"
        who, word, stamp = meta["who"], meta["word"], meta["cal_time"]
        require(word==key.split("/")[0] and word in {t.word for t in dev}, "Label mismatch")
        if bench=="A":
            m = manifest[key]
            require(m["split"]=="locked" and (who,word,stamp)==(m["who"],m["word"],m["cal_time"]),
                    "Locked metadata mismatch")
            require(matches_digest(raw,m["csv_sha256"]) and matches_digest(metadata,m["json_sha256"]),
                    "Locked bytes changed")
        else:
            require(who=="fuat" and "_20261230_" in key, "Unexpected prospective take")
        entries.append(dict(benchmark=bench,take=key,who=who,word=word,cal_time=stamp,
                            csv_sha256=hashlib.sha256(raw).hexdigest(),
                            json_sha256=hashlib.sha256(metadata).hexdigest()))
        vectors[key] = BASE.vector(decode(raw,meta))
    require(Counter((r["benchmark"],r["who"]) for r in entries)==
            {("A","fuat"):31,("A","furkan"):49,("B","fuat"):86}, "Unexpected population")
    a,b = ({(r["who"],r["cal_time"]) for r in entries if r["benchmark"]==bench} for bench in "AB")
    require(a==LOCKED and len(b)==5 and not a&b and not (a|b)&{t.group for t in dev},
            "Wearing overlap")
    return entries, vectors


def score_once(entries, vectors, cases):
    results = []
    for case, score, support in cases:
        protocol, limit = case["protocol"], case["threshold"]
        for t in entries:
            if t["who"]!=case["target"]:
                continue
            pred, value = score(vectors[t["take"]])
            require(math.isfinite(value) and pred not in case["unknown_words"].split(), "Prediction")
            truth = t["word"]
            exact = protocol not in ("cross1","cross2") or support[truth]==int(protocol[-1])
            results.append(dict(case=case["case"], benchmark=t["benchmark"], take=t["take"],
                target=t["who"], model=case["model"], protocol=protocol, block=case["block"],
                word=truth, pred=pred, correct=int(pred==truth), exact_quota=int(exact),
                unknown=int(truth in case["unknown_words"].split()),
                twin=int(frozenset((truth,pred)) in TWINS), score=value, threshold=limit,
                accepted=int(limit is None or value<=limit)))
    require(len(results)==8300, "Incomplete predictions")
    return results


def run():
    require(not AUDIT_LOG.exists(), "Exam logged. Use report.py for read-only analysis.")
    dev = verify()
    with ExitStack() as stack:
        cases, log = enroll(dev,stack)
        with AUDIT_LOG.open("x",encoding="utf8",newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["utc","event","sha256_lf"])
            def record(event,path):
                writer.writerow([datetime.now(timezone.utc).isoformat(),event,digest(path.read_bytes())])
                f.flush()
            def save(name,rows):
                path = DOCS/f"final_exam_{name}.csv"
                with path.open("xb") as out:
                    out.write(table(rows))
                record(path.name,path)
            for name in ("PHASE1_BASELINE.json","PHASE2_CHAMPION.json","phase1_split.csv"):
                record("verified "+name,DOCS/name)
            record("verified development replay",ROOT/"tools/phase2b/champion.py")
            save("enrollment",log)
            entries, vectors = sealed(dev)
            save("inventory",entries)
            save("trials",score_once(entries,vectors,cases))
    from report import main
    main()


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute-once",action="store_true")
    if parser.parse_args().execute_once:
        run()
    else:
        print("Development verification only")
        verify()
