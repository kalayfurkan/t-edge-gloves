#pragma once
#include "packing.hpp"

namespace { namespace p2 {
Vec scale(Vec v,float b) { for (auto& x:v) x*=b; return v; }

float temperature(const std::vector<Probe>& oof,bool ridge) {
    double lo=.05,hi=100;
    for (int it=0;it<18;++it) {
        double grad=0;
        for (auto& e:oof) if (e.truth>=0) {
            const Vec& x=ridge ? e.logits : e.m.evidence;
            Vec p=probability(scale(x,float((lo+hi)/2)));
            grad+=inner(p,x)-x[e.truth];
        }
        if (grad>0) hi=(lo+hi)/2; else lo=(lo+hi)/2;
    }
    return float((lo+hi)/2);
}

struct Fusion {
    float dba,rocket;
    Vec logits(const Probe& e) const {
        Vec s=scale(e.m.evidence,dba);
        for (int c=0;c<int(s.size());++c) s[c]=.55f*s[c]+.45f*(rocket*e.logits[c]);
        return s;
    }
};

Ids ranks(const Vec& v) {
    Ids order(v.size()), r(v.size());
    std::iota(order.begin(),order.end(),0);
    std::sort(order.begin(),order.end(),[&](int a,int b){
        return v[a]>v[b] || (v[a]==v[b] && a<b);
    });
    for (int i=0;i<int(v.size());++i) r[order[i]]=i;
    return r;
}

// No distance scales from the gallery, no absolute probabilities or logit sizes.
Vec relative(const Probe& e,const Vec& x) {
    const Match& m=e.m;
    int y=m.top[0], z=winner(e.logits);
    Ids a=ranks(m.evidence), b=ranks(e.logits);
    float n=float(a.size()), delta=0;
    for (int j=0;j<int(n);++j) delta+=(a[j]-b[j])*(a[j]-b[j]);
    float rho=1-6*delta/(n*(n*n-1));
    Moments scores;
    for (float v:e.logits) scores.add(v);
    float g=margin(e.logits)/scores.sd();
    float k=std::sqrt(std::log(n)/std::log(40.f));
    return {m.ratio,m.relative,m.t/k,m.robust/k,m.gap*k,x[1],x[15],x[14],
            x[16]*k,x[3]/k,x[6]/k,x[7],x[8],float(y==z),rho,
            a[z]/(n-1),b[y]/(n-1),g*k,(e.logits[z]-e.logits[y])/scores.sd()};
}

Vec neighbor(const Probe& e,const Vec& extra,const Fusion& cal,bool normalize) {
    const Match& m=e.m;
    const Detail& a=m.detail[0];
    int y=m.top[0];
    float d=std::max(m.distance[y],1.e-5f), n=float(e.logits.size());
    // Approximate the effect of extremes over different numbers of competitors.
    float k=normalize ? std::sqrt(std::log(n)/std::log(40.f)) : 1.f;
    Vec f={m.distance[y],m.spread,m.joint(),a.bend,a.rotation,a.acceleration,
           a.gain,a.offset,std::sqrt(a.penalty),m.z,m.t/k,.5f*(m.z+m.t/k),
           m.relative,m.robust/k,m.gap*k,a.bend/d,a.rotation/d,a.acceleration/d,
           std::sqrt(a.penalty)/d};
    Vec p=probability(scale(m.evidence,cal.dba)), q=probability(scale(e.logits,cal.rocket));
    Vec h=probability(cal.logits(e));
    int z=winner(q), c=winner(h);
    // Express each class's odds against 39 average rivals. Entropy already
    // uses H/log(C). Dot-product agreement removes the 1/C chance level.
    auto adjusted=[&](float v) {
        return normalize ? v*(n-1)/(v*(n-1)+39*(1-v)) : v;
    };
    auto gap=[&](const Vec& v,int top) {
        return normalize ? adjusted(v[top])-adjusted(v[top]-margin(v)) : margin(v);
    };
    float overlap=inner(p,q);
    f.insert(f.end(),{m.ratio,1-m.ratio,float(y==z),adjusted(p[y]),adjusted(q[z]),
        adjusted(q[y]),adjusted(p[z]),adjusted(h[c]),gap(p,y),gap(q,z),gap(h,c),
        entropy(p),entropy(q),entropy(h),normalize ? (n*overlap-1)/(n-1) : overlap});
    for (int j=0;j<15;++j)
        f.push_back((j==3 || j==6 || j==9 || j==10) ? extra[j]/k : extra[j]);
    return f;
}

enum Rule { LEGACY, SIZE, REL, SIM, RATIO };
struct Verifier {
    Logit model;
    int compact=0, rule=0;
    Vec features(const Probe& e,const Fusion& cal) const {
        const auto& x=e.extra[compact];
        return rule==REL ? relative(e,x) : neighbor(e,x,cal,rule!=LEGACY);
    }
    void fit(const std::vector<Probe>& rows,const Fusion& cal,int mode,int small) {
        rule=mode; compact=small;
        Mat x;
        Ids y;
        for (const auto& e:rows) {
            x.push_back(features(e,cal));
            y.push_back(e.truth>=0);
        }
        if (mode!=RATIO) model.fit(std::move(x),y,false);
    }
    float score(const Probe& e,const Fusion& cal) const {
        if (rule==RATIO) return e.m.ratio*e.extra[compact][1];
        float s=-model(features(e,cal));
        return rule==REL ? s : .5f*s+std::log(std::max(1.e-8f,e.m.joint()));
    }
};
}}
