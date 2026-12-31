"""Measure one inference path at a time. Model an MCU port with Flash-resident weights."""
import math
import statistics
from collections import defaultdict
from contextlib import ExitStack
from time import perf_counter_ns

from harness import BASE, METHODS, Fit, inventory, load_signal, save


def estimate(name,times):
    # Upper envelope over either ridge choice for the selected fusions.
    # Neighbor may require Rocket in addition to a selected interval ridge.
    neighbor=name.startswith("Neighbor")
    verifier=name.startswith("Verify") or neighbor
    explain=5 if name in ("Judge","Hybrid") else int(verifier and name!="Verify-Q")
    dba=name not in ("Rocket","Interval")
    rocket=name not in ("Interval","Fuse-I","DBA-Scale","Judge")
    quant=name in ("Interval","Fuse-I") or neighbor
    flash=4                  # scalar rejection cutoff
    ram=420*13*4+32*14*4+2048+4096  # input, encoding, filter and score scratch
    lo,hi=1016000,5080000     # baseline soft preprocessing
    if dba:
        flash+=100*(32*14*4+2)+14*4+50*12
        ram+=2*33*4+32*9+32*14*4+128+50*4
        lo+=(100+explain)*(2*268*76+5100)
        hi+=(100+explain)*(2*268*228+20100)
        # A complete residual view for each shortlisted template, plus scratch.
        if explain:
            ram+=explain*(32*14+6)*4+2048
            lo+=explain*5000
            hi+=explain*25000
    if rocket:
        flash+=384*16+50*1537*4
        ram+=1536*4+28*32*4+64*4
        lo+=1000000+4*50*1536
        hi+=4000000+12*50*1536
    if quant:
        flash+=50*889*4
        ram+=888*4+32*4
        lo+=300000+4*50*888
        hi+=1500000+12*50*888
    if name!="DBA-Scale":
        flash+=12            # reserve three inverse temperatures
        lo+=10000
        hi+=70000
    if name in ("Judge","Hybrid"):
        flash+=456*4
    if verifier:
        n={"Verify-A":24,"Verify-R":25,"Verify":34,"Verify-J":34,
           "Neighbor":49,"Neighbor-J":49,"Verify-Q":17}[name]
        flash+=4*(n+1)
        lo+=10000
        hi+=70000
    if neighbor:
        flash+=(52*1536+50)*4
        ram+=1536*4
        lo+=4*52*1536
        hi+=12*52*1536
    return dict(method=name,n=len(times),median_ms=round(statistics.median(times),5),
                p95_ms=round(sorted(times)[math.ceil(.95*len(times))-1],5),
                flash_B=flash,ram_B=ram,low_ms=round(lo/240000,3),high_ms=round(hi/240000,3))


def main():
    dev,folds,_=inventory()
    signals=[load_signal(t) for t in dev]
    vectors=[BASE.vector(s) for s in signals]
    times=defaultdict(list)
    with ExitStack() as stack:
        models={}
        for who in ("fuat","furkan"):
            fold=next(f for f in folds if f.protocol=="cross0" and f.queries[0].who==who)
            models[who]=stack.enter_context(Fit(fold,vectors))
        for t in dev:
            m=models[t.who]
            expected,_=m.predict(vectors[t.index])
            for i in range(len(METHODS)):
                j=(t.index+i)%len(METHODS)
                start=perf_counter_ns()
                value=m.predict(BASE.vector(signals[t.index]),j)[0][0]
                dt=(perf_counter_ns()-start)/1e6
                if value!=expected[j]:
                    raise ValueError(f"Standalone {METHODS[j]} inference changed")
                times[METHODS[j]].append(dt)
    rows=[estimate(m,times[m]) for m in METHODS]
    save("costs.csv",rows)
    for r in rows:
        print(*r.values())


if __name__=="__main__":
    main()
