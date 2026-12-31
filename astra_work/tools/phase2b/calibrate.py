"""Only reserved taught scores and optional gallery-side taught anchors."""
import math
import struct

POLICIES=("Legacy","Rank","Half","Pad0.10","Pad0.25","Pad0.50","Pad0.75","Pad1.00","Pad1.50")
POLICIES+=("Blend95","Blend99","Floor90","Floor95","Floor99","Shrink95","Shrink99")
POLICIES+=("Quarter","Mid")


def cutoff(values,policy,anchors=None):
    x=sorted(values)
    n=len(x)
    if not n or not all(map(math.isfinite,x)) or policy not in POLICIES:
        raise ValueError("Invalid calibration")
    # Exact integer arithmetic for ceil(19/20 * (n + 1)).
    k=min(n,(19*(n+int(policy!="Legacy"))+19)//20)
    t=x[k-1]
    if policy=="Half" and k<n:
        t+=(x[k]-t)/2
    if policy.startswith("Pad"):
        t+=float(policy[3:])*(x[(3*n-1)//4]-x[(n-1)//4])
    if policy in ("Quarter","Mid"):
        a=.25 if policy=="Quarter" else .5
        t=.25*t+.75*((1-a)*anchors[95]+a*anchors[99])
    if policy.startswith(("Blend","Floor","Shrink")):
        a=anchors[int(policy[-2:])]
        if not math.isfinite(a):
            raise ValueError("Invalid gallery anchor")
        if policy.startswith("Floor"):
            t=max(t,a)
        else:
            weight=.5 if policy.startswith("Blend") else .75
            t=t*(1-weight)+a*weight
    return struct.unpack("<f",struct.pack("<f",t))[0]
