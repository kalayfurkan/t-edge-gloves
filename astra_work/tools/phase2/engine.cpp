// Build as a single translation unit so alignment and frozen DBA use one DTW kernel.
#include "../phase1/study_dtw.cpp"
#include "alignment.hpp"
#include "neighborhood.hpp"
#include <string>
#include <memory>

namespace { namespace p2 {
enum Method { BASE, ROCKET, INTERVAL, JUDGE, FUSE_R, FUSE_I, SELECT, HYBRID,
              ABSOLUTE, RELATIVE, VERIFY, COMBINE, NEIGHBOR, NEIGHBOR_J, QUANTILE, METHODS };

struct Example {
    Match m;
    Vec rocket, quant, extra;
    int truth=-1;
    const Vec& evidence(int k) const {
        if (!k) return m.evidence;
        return k==1 ? rocket : quant;
    }
};
struct Training {
    const Series* series;
    const int *labels, *signer, *group, *take;
    Mat rocket_x, quant_x;
    Training(const Series* s, int n, const int* meta)
      : series(s), labels(meta), signer(meta+n), group(meta+2*n), take(meta+3*n) {
        for (int i=0;i<n;++i) {
            rocket_x.push_back(rocket(s[i]));
            quant_x.push_back(intervals(s[i]));
        }
    }
};

struct Models {
    Templates dba;
    Ridge conv, tab;
    Neighborhood neighbors;
    Ids labels;
    void fit(const Training& data, const Ids& train) {
        Ids known;
        for (int i:train) known.push_back(data.labels[i]);
        std::sort(known.begin(),known.end());
        known.erase(std::unique(known.begin(),known.end()),known.end());
        if (known.size()<K) throw std::runtime_error("Not enough taught words");
        labels.assign(data.rocket_x.size(),-1);
        for (int i:train)
            labels[i]=int(std::lower_bound(known.begin(),known.end(),data.labels[i])-known.begin());
        dba.fit(data.series,train,labels,int(known.size()),data.signer,data.group,data.take);
        conv.fit(data.rocket_x,train,labels,int(known.size()));
        tab.fit(data.quant_x,train,labels,int(known.size()));
        neighbors.fit(data.rocket_x,train,labels,int(known.size()),data.group);
        // Label lookup for OOF supervision only, after fitting all three models.
        for (int i=0;i<int(labels.size());++i) if (labels[i]<0) {
            auto it=std::lower_bound(known.begin(),known.end(),data.labels[i]);
            if (it!=known.end() && *it==data.labels[i]) labels[i]=int(it-known.begin());
        }
    }
    Example predict(const Series& q,bool d,bool r,bool t,int details,bool extended=true) const {
        Example out;
        if (d) out.m=dba.match(q,details);
        if (r) {
            Vec x=rocket(q);
            out.rocket=conv(x);
            if (extended) out.extra=neighbors.cues(x,out.rocket,out.m.top[0]);
        }
        if (t) out.quant=tab(intervals(q));
        return out;
    }
};

inline Vec scaled(Vec x,float gain) {
    for (auto& v:x) v*=gain;
    return x;
}

struct Calibration {
    float beta[3]{}, nll[3]{};
    int selected=1;
    void fit(const std::vector<Example>& oof) {
        for (int model=0;model<3;++model) {
            double lo=.05,hi=100;
            for (int it=0;it<18;++it) {
                double scale=(lo+hi)/2, grad=0;
                for (const auto& e:oof) if (e.truth>=0) {
                    const auto& x=e.evidence(model);
                    Vec p=probability(scaled(x,float(scale)));
                    grad+=inner(p,x)-x[e.truth];
                }
                if (grad>0) hi=scale; else lo=scale;
            }
            beta[model]=float((lo+hi)/2);
            double loss=0;
            int known=0;
            for (const auto& e:oof) if (e.truth>=0) {
                auto p=probability(scaled(e.evidence(model),beta[model]));
                loss-=std::log(std::max(1.e-30f,p[e.truth]));
                ++known;
            }
            if (!known) throw std::runtime_error("No taught inner queries");
            nll[model]=float(loss/known);
        }
        selected=nll[1]<=nll[2] ? 1 : 2;
    }
    Vec logits(const Example& e,int model) const { return scaled(e.evidence(model),beta[model]); }
    Vec fusion(const Example& e,int model) const {
        Vec a=logits(e,0), b=logits(e,model);
        for (int j=0;j<int(a.size());++j) a[j]=.55f*a[j]+.45f*b[j];
        return a;
    }
};

Vec judge_features(const Match& m,int rank) {
    const auto& a=m.detail[rank];
    Vec x=a.error;
    x.insert(x.end(),{a.bend,a.rotation,a.acceleration,a.gain,a.offset,
                      a.penalty,m.distance[m.top[rank]]});
    return x;
}

Vec verification(const Example& e,const Calibration& cal,int version) {
    const Match& m=e.m;
    const Detail& a=m.detail[0];
    int y=m.top[0];
    Vec f;
    if (version==4) {
        // Completely remove per-query logit location and scale. Compare
        // two different query-wise cohort normalizations and their agreement.
        Vec p[2];
        for (int b=0;b<2;++b) {
            Vec x=e.evidence(b==0 ? 0 : cal.selected), sorted=x;
            std::sort(sorted.begin(),sorted.end());
            int n=int(x.size());
            float med=median(sorted), iqr=std::max(1.e-6f,sorted[3*n/4]-sorted[n/4]);
            Moments stats;
            for (float v:x) stats.add(v);
            float a=sorted[n-1], gap=a-sorted[n-2];
            f.insert(f.end(),{stats.z(a),gap/stats.sd(),(a-med)/iqr,gap/iqr,stats.z(x[y])});
            for (float& v:x) v=stats.z(v);
            p[b]=probability(x);
            f.push_back(entropy(p[b]));
        }
        f.insert(f.end(),{float(winner(p[0])==winner(p[1])),inner(p[0],p[1]),
                          m.t,m.robust,m.gap});
        return f;
    }
    if (version!=1) {
        f={m.distance[y],m.spread,m.joint(),a.bend,a.rotation,a.acceleration,
           a.gain,a.offset,std::sqrt(a.penalty)};
    }
    if (version!=0) {
        float d=std::max(m.distance[y],1.e-5f);
        f.insert(f.end(),{m.z,m.t,.5f*(m.z+m.t),m.relative,m.robust,m.gap,
                         a.bend/d,a.rotation/d,a.acceleration/d,std::sqrt(a.penalty)/d});
    }
    Vec p=probability(cal.logits(e,0)), q=probability(cal.logits(e,cal.selected));
    Vec h=probability(cal.fusion(e,cal.selected));
    int z=winner(q), c=winner(h);
    f.insert(f.end(),{m.ratio,1-m.ratio,float(y==z),p[y],q[z],q[y],p[z],h[c],
                      margin(p),margin(q),margin(h),entropy(p),entropy(q),entropy(h),inner(p,q)});
    if (version==3) f.insert(f.end(),e.extra.begin(),e.extra.end());
    return f;
}

struct Result { int label; float score; };
struct Pipeline {
    Models base;
    Calibration cal;
    Logit judge, verifier[5];
    // Each role is determined by the outer gallery alone.
    void fit(const Series* train,int n,const int* meta,const int* roles,float* audit) {
        Training data(train,n,meta);
        std::vector<Example> oof;
        Ids all(n);
        std::iota(all.begin(),all.end(),0);
        for (int fold=0;fold<4;++fold) {
            Ids inner,check;
            for (int i:all) {
                int role=roles[n*fold+i];
                if (role==1) inner.push_back(i);
                else if (role==2) check.push_back(i);
                else if (role!=0) throw std::runtime_error("Bad inner role");
            }
            if (inner.empty() || check.empty()) throw std::runtime_error("Empty inner split");
            for (int i:check) for (int j:inner) if (data.group[i]==data.group[j])
                throw std::runtime_error("Wearing leakage");
            Models tmp;
            tmp.fit(data,inner);
            for (int i:check) {
                auto e=tmp.predict(train[i],true,true,true,K);
                e.truth=tmp.labels[i];
                oof.push_back(std::move(e));
            }
        }
        if (int(oof.size())!=n) throw std::runtime_error("Bad OOF coverage");
        cal.fit(oof);
        Mat pairs;
        Ids known;
        for (const auto& e:oof) {
            known.push_back(e.truth>=0);
            auto it=std::find(e.m.top.begin(),e.m.top.end(),e.truth);
            if (it==e.m.top.end()) continue;
            int correct=int(it-e.m.top.begin());
            Vec good=judge_features(e.m,correct);
            for (int j=0;j<K;++j) if (j!=correct) {
                Vec diff=judge_features(e.m,j);
                for (size_t k=0;k<diff.size();++k) diff[k]=good[k]-diff[k];
                pairs.push_back(std::move(diff));
            }
        }
        int pair_count=int(pairs.size());
        judge.fit(std::move(pairs),Ids(pair_count,1),true);
        for (int j=0;j<5;++j) {
            Mat x;
            for (const auto& e:oof) x.push_back(verification(e,cal,j));
            verifier[j].fit(std::move(x),known,false);
        }
        base.fit(data,all);
        for (int k=0;k<3;++k) { audit[k]=cal.beta[k]; audit[k+3]=cal.nll[k]; }
        audit[6]=float(cal.selected);
        audit[7]=float(std::count(known.begin(),known.end(),1));
        audit[8]=float(pair_count);
    }
    Vec rerank(const Example& e,int model) const {
        Vec scores=model==JUDGE ? cal.logits(e,0) : cal.fusion(e,cal.selected);
        Vec out(scores.size(),-1.e10f);
        for (int k=0;k<K;++k) {
            int c=e.m.top[k];
            out[c]=scores[c]+judge(judge_features(e.m,k));
        }
        return out;
    }
    Result decision(const Example& e,int model) const {
        if (model==BASE) return {e.m.top[0],e.m.joint()};
        Vec s;
        if (model==ROCKET || model==INTERVAL) s=cal.logits(e,model);
        else if (model==JUDGE || model==HYBRID) s=rerank(e,model);
        else s=cal.fusion(e,model==FUSE_R ? 1 : model==FUSE_I ? 2 : cal.selected);
        int c=winner(s);
        if (model>=ABSOLUTE) {
            int k=model==QUANTILE ? 4 : model>=NEIGHBOR ? 3 : std::min(2,model-ABSOLUTE);
            float rejection=-verifier[k](verification(e,cal,k));
            if (model==COMBINE || model==NEIGHBOR_J)
                rejection=.5f*rejection+std::log(std::max(1.e-8f,e.m.joint()));
            return {c,rejection};
        }
        return {c,1-probability(s)[c]};
    }
    Result one(const Series& q,int model) const {
        bool selected=model>=SELECT;
        bool extended=model==NEIGHBOR || model==NEIGHBOR_J;
        bool r=model==ROCKET || model==FUSE_R || (selected && cal.selected==1) || extended;
        bool t=model==INTERVAL || model==FUSE_I || (selected && cal.selected==2);
        int details=(model==JUDGE || model==HYBRID) ? K : (model>=ABSOLUTE && model<QUANTILE ? 1 : 0);
        return decision(base.predict(q,model!=ROCKET && model!=INTERVAL,r,t,details,extended),model);
    }
};
}} // private p2 implementation

static thread_local std::string error;
extern "C" EXPORT int method_count() { return p2::METHODS; }
extern "C" EXPORT const char* failure() { return error.c_str(); }
extern "C" EXPORT void* fit_model(const Series* train,int n,const int* meta,const int* roles,float* audit) {
    try {
        auto p=std::make_unique<p2::Pipeline>();
        p->fit(train,n,meta,roles,audit);
        return p.release();
    } catch (const std::exception& ex) { error=ex.what(); return nullptr; }
}
extern "C" EXPORT int predict_model(const p2::Pipeline* p,const Series* q,int mode,
                                    p2::Result* results,int* top) {
    try {
        if (mode>=0) *results=p->one(*q,mode);
        else {
            auto e=p->base.predict(*q,true,true,true,p2::K);
            std::copy(e.m.top.begin(),e.m.top.end(),top);
            for (int i=0;i<p2::METHODS;++i) results[i]=p->decision(e,i);
        }
        return 0;
    } catch (const std::exception& ex) { error=ex.what(); return -1; }
}
extern "C" EXPORT void free_model(p2::Pipeline* p) { delete p; }
