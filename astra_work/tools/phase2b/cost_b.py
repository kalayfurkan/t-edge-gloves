"""Time one path at a time and count the device-side arrays."""
from collections import defaultdict
from contextlib import ExitStack
from statistics import median
from time import perf_counter_ns

from study_b import BASE,Fit,METHODS,inventory,load_signal,save
from report_b import storage


def estimate(method,times):
    name=method[:-2]
    bits=int(method[-2:])
    rel=name in ("Relative","FullRel")
    replay=int(not rel and name!="Ratio")
    d=1536 if name.startswith("Full") else 384
    flash=storage(bits,50,100,d)+384*16+12
    if name!="Ratio":
        flash+=4*(20 if rel else 50)
    ram=420*13*4+32*14*4+2048+4096
    ram+=2*33*4+32*9+32*14*4+128+50*4
    ram+=replay*((32*14+6)*4+2048)
    ram+=1536*4+28*32*4+64*4+d*4+32*14*4
    projections=50*1536+52*d
    unpack=(50*(1536+d)+(100+replay)*448) if bits==16 else 0
    lo=1016000+1000000+20000+(100+replay)*(2*268*76+5100)+replay*5000
    hi=5080000+4000000+140000+(100+replay)*(2*268*228+20100)+replay*25000
    lo+=4*projections+3*unpack
    hi+=12*projections+10*unpack
    if d==384:
        lo+=384*5
        hi+=384*20
    return dict(method=method,n=len(times),median_ms=round(median(times),5),
                p95_ms=round(sorted(times)[(19*len(times)-1)//20],5),
                flash_B=flash,ram_B=ram,cycles_low=lo,cycles_high=hi,
                low_ms=round(lo/240000,3),high_ms=round(hi/240000,3))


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
            expected=m.predict(vectors[t.index])
            for i in range(len(METHODS)):
                j=(t.index+i)%len(METHODS)
                start=perf_counter_ns()
                value=m.predict(BASE.vector(signals[t.index]),j)[0]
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
