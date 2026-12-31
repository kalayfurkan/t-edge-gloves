"""Rebuild summaries from logged decisions without opening measurements or fitting."""
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
import sys

DOCS = Path(__file__).resolve().parents[2]/"docs"
sys.path.insert(0,str(DOCS.parent/"tools/phase1"))
from study_check import roc95
from study_folds import PAIRS, REGIMES

CLOSED = ("same","pooled","cross0","cross1","cross2")
NAMES = dict(same="Same",pooled="Pooled",cross0="Cross 0",cross1="Cross 1",cross2="Cross 2",
             pool="Pool",own="Same",xsrc="Cross-source",xtgt="Cross-target")


def read(name):
    with (DOCS/f"final_exam_{name}.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (DOCS/f"final_exam_{name}.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def pct(a,b):
    return round(100*a/b,4) if b else None


def summarize():
    audit = read("audit")
    for name in ("enrollment","inventory","trials"):
        file = f"final_exam_{name}.csv"
        expected = next(r["sha256_lf"] for r in audit if r["event"]==file)
        if hashlib.sha256((DOCS/file).read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=expected:
            raise ValueError("Exam log changed")
    groups=defaultdict(list)
    trials=read("trials")
    paired={r["take"] for r in trials if r["protocol"]=="cross2" and r["exact_quota"]=="1"}
    for r in trials:
        for k in ("unknown","correct","accepted","twin","exact_quota"):
            r[k]=int(r[k])
        r["values"]=[float(r["score"])]
        if r["threshold"] and r["accepted"]!=(r["values"][0]<=float(r["threshold"])):
            raise ValueError("Acceptance mismatch")
        for target in ("all",r["target"]):
            groups[r["benchmark"],target,r["model"],r["protocol"]].append(r)
    closed,opened,pairs,confusions=[],[],[],[]
    for (bench,target,model,protocol),rows in groups.items():
        info=dict(benchmark=bench,target=target,model=model,protocol=protocol)
        if protocol in CLOSED:
            exact=[r for r in rows if r["exact_quota"]]
            hits=sum(r["correct"] for r in rows)
            right=sum(r["correct"] for r in exact)
            same_queries=[r for r in rows if r["take"] in paired]
            closed.append(dict(**info,n=len(rows),correct=hits,accuracy=pct(hits,len(rows)),
                               paired_n=len(same_queries),paired_correct=sum(r["correct"] for r in same_queries),
                               exact_n=len(exact),exact_correct=right,exact_accuracy=pct(right,len(exact))))
            if target=="all":
                errors=Counter((r["word"],r["pred"]) for r in rows if not r["correct"])
                for (word,pred),n in errors.most_common():
                    confusions.append(dict(**info,truth=word,pred=pred,n=n))
                total=Counter(r["word"] for r in rows)
                for a,b in PAIRS:
                    pairs.append(dict(**info,a=a,b=b,n_a=total[a],n_b=total[b],
                                      a_to_b=errors[a,b],b_to_a=errors[b,a]))
        else:
            u=[r for r in rows if r["unknown"]]
            k=[r for r in rows if not r["unknown"]]
            if len(u)*4!=len(k) or len(set(r["take"] for r in u))!=len(u):
                raise ValueError("Incomplete unknown blocks")
            fa=[r for r in u if r["accepted"]]
            kept=[r for r in k if r["accepted"]]
            good=sum(r["correct"] for r in kept)
            twin=sum(r["twin"] for r in fa)
            far95,t95,o95=roc95(rows,0)
            opened.append(dict(**info,unknown=len(u),taught=len(k),fa=len(fa),kept=len(kept),
                identified=good,twin=twin,other=len(fa)-twin,far=pct(len(fa),len(u)),
                retention=pct(len(kept),len(k)),id_kept=pct(good,len(k)),
                far95=far95,twin95=t95,other95=o95))
    for name,rows in zip(("closed","open","pairs","confusions"),(closed,opened,pairs,confusions)):
        write(name,rows)
    return closed,opened,pairs,confusions


def main():
    closed,opened,pairs,confusions=summarize()
    models=list(dict.fromkeys(r["model"] for r in closed))
    doc=["# Phase 3 — one-time final examination","",
         "P1 is **DBA-Scale + Joint**. P2 is **Fuse-R int16 + Relative16**. Both models and all decision policies were frozen before opening either benchmark. The [audit](final_exam_audit.csv) records verification, enrollment and scoring in that order. No test take entered any fit, support set, calibration or threshold. Recorder enrollment is separate.","",
         "## Findings","",
         "- With pooled references, P2 improved from P1's 77 to **79 correct out of 80** on A and from 78 to **83 out of 86** on B. Its only pooled error on A was point_index → deaf_1. On B, always → one, tomorrow → water and wrong_1 → light_2 accounted for one error each. A covers 49 labels and B covers 30.","",
         "- On the same 76 prospective queries eligible for two shots, P2 got **62, 74 and 75** correct at zero, one and two shots. The full two-shot result drops to 76/86 because always and something have only one Fuat development wearing each. The frozen quota rule removes their support entirely at two shots. Only one of those ten queries was correct. On A the paired counts were 66, 75 and 77 of 79. One you query lacked two-shot support.","",
         "- P2 retained 97.81% and 95.64% of pooled taught trials. It accepted 45.00% and 47.67% of unknown words. **Neither benchmark met the applied target of less than 30% FAR at ≥95% retention.** The 19.38% matched FAR95 on A is retrospective. The pooled decision used the original cutoff. No background motions were tested.","",
         "- In B, P2 confused best with better on three of four zero-shot examples and one of four one-shot examples. It recognized all four we takes in each closed protocol. There were no prospective examples of oh_I_see, thank_you or light_2. Those directions remain untested.","",
         "## Protocols","",
         "The 348 development takes supplied all references. Same uses 196 Fuat or 152 Furkan takes. Pooled uses all 348. Cross 0 uses the opposite signer. Cross 1 and 2 add the earliest development take per word in each of the first one or two distinct target wearings. Words below quota stay source-only. Closed columns show full-set correct / total (percent). Exact 2 restricts Cross 2 to full support, as in development. All words qualify for Cross 1.","",
         "Open tests exclude every fifth sorted label in five blocks of ten. Each take is untaught once and taught four times. Pool reserves the two primary development calibration wearings. Same uses the target signer, Cross-source uses the other signer, and Cross-target uses the other signer with target calibration. These use the frozen signer-specific reservations. P1 uses nearest-rank 95%. P2 uses Quarter, Mid, Floor99 and Pad0.25 respectively. See the [frozen recipes](PHASE2_CHAMPION.json).","",
         "FAR is accepted untaught / untaught. Kept and ID+Kept divide all accepted taught and correctly identified accepted taught by all taught trials respectively. Pair / other partitions false accepts using the 12 frozen unordered pairs. FAR95 interpolates retrospective ROC steps within target and block, weighted by unknown count. It does not set the applied threshold. Repeated trials and shared wearings limit independence.",""]
    def cell(n,d):
        return f"{n}/{d} ({100*n/d:.2f})" if d else "—"
    for bench,title in (("A","80 locked takes · 31 Fuat and 49 Furkan · two wearings"),
                        ("B","86 prospective Fuat takes · five additional wearings")):
        doc.extend([f"## {bench} — {title}","","### Closed-set top-1","",
                    "| Target | Model | Same | Pooled | Cross 0 | Cross 1 | Cross 2 | Exact 2 |",
                    "|---|---|---:|---:|---:|---:|---:|---:|"])
        targets=("all","fuat","furkan") if bench=="A" else ("fuat",)
        for target in targets:
            for i,m in enumerate(models,1):
                rs={r["protocol"]:r for r in closed if (r["benchmark"],r["target"],r["model"])==(bench,target,m)}
                cols=[cell(rs[p]["correct"],rs[p]["n"]) for p in CLOSED]
                r=rs["cross2"]
                cols.append(cell(r["exact_correct"],r["exact_n"]))
                doc.append(f"| {target} | P{i} | "+" | ".join(cols)+" |")
        doc.extend(["","### Open-set operating points","","| Target | Model | Regime | FAR % | Kept % | ID+Kept % | FAR95 % | Pair / other FA |",
                    "|---|---|---|---:|---:|---:|---:|---:|"])
        for target in targets:
            for p in REGIMES:
                for i,m in enumerate(models,1):
                    r=next(x for x in opened if (x["benchmark"],x["target"],x["model"],x["protocol"])==(bench,target,m,p))
                    doc.append(f"| {target} | P{i} | {NAMES[p]} | {cell(r['fa'],r['unknown'])} | "
                               f"{cell(r['kept'],r['taught'])} | {cell(r['identified'],r['taught'])} | "
                               f"{r['far95']:.2f} | {r['twin']} / {r['other']} |")
        doc.append("")
    doc.extend(["### Prospective pair errors","","Each cell gives A → B / B → A counts on all prospective queries. Support gives A / B truth counts. Zero support means that direction was untested.","",
                "| A / B | Support | Model | Same | Pooled | Cross 0 | Cross 1 | Cross 2 |",
                "|---|---:|---|---:|---:|---:|---:|---:|"])
    for a,b in PAIRS[:3]+PAIRS[6:]:
        for i,m in enumerate(models,1):
            rs={r["protocol"]:r for r in pairs if r["benchmark"]=="B" and r["model"]==m and (r["a"],r["b"])==(a,b)}
            vals=[f"{rs[p]['a_to_b']} / {rs[p]['b_to_a']}" for p in CLOSED]
            doc.append(f"| {a} / {b} | {rs['same']['n_a']} / {rs['same']['n_b']} | P{i} | "+" | ".join(vals)+" |")
    n=sum(r["word"]=="we" and r["benchmark"]=="B" for r in read("inventory"))
    doc.extend(["",f"### Prospective we ({n} takes)","","| Model | Protocol | Correct | we predicted as | Other words predicted as we |","|---|---|---:|---|---|"])
    for i,m in enumerate(models,1):
        for p in CLOSED:
            err=[r for r in confusions if r["benchmark"]=="B" and r["protocol"]==p and r["model"]==m]
            misses=[r for r in err if r["truth"]=="we"]
            def detail(rows,key):
                return ", ".join(f"{x[key]} × {x['n']}" for x in rows) or "—"
            doc.append(f"| P{i} | {NAMES[p]} | {n-sum(x['n'] for x in misses)}/{n} | "
                       f"{detail(misses,'pred')} | {detail([x for x in err if x['pred']=='we'],'truth')} |")
    doc.extend(["","[Inventory and file hashes](final_exam_inventory.csv) · [Enrollment and cutoffs](final_exam_enrollment.csv) · [All 8,300 decisions](final_exam_trials.csv) · [Closed](final_exam_closed.csv) · [Open](final_exam_open.csv) · [Pair counts](final_exam_pairs.csv) · [All substitutions](final_exam_confusions.csv)","",
                "Gallery and calibration IDs are zero-based indices into development rows in manifest order. The 19 prospective examples mentioned at freeze are included in the 86. The [exam](../tools/phase3/final_exam.py) refuses to overwrite the audit. The [report generator](../tools/phase3/report.py) uses logged predictions only."])
    (DOCS/"FINAL_EXAM_RESULTS.md").write_text("\n".join(doc)+"\n",encoding="utf8")
    print("Summary rebuilt from logged decisions")


if __name__=="__main__":
    main()
