#pragma once
#include <map>
#include "learning.hpp"

namespace { namespace p2 {
constexpr int K=5;
struct Detail {
    Vec error; // 32 x 14 RMS residuals on the prototype time axis
    float bend, rotation, acceleration, penalty, gain, offset;
};

// Replay the frozen affine solve for shortlisted templates only. The second
// path maps each query frame to its adjusted prototype step, including repeats.
inline Detail explain(const Series& q, const Series& t, const float* w, float expected) {
    Path path;
    dtw(q,t,w,&path);
    float xx[5]{},sx[5]{},xr[5]{},sr[5]{},n=0;
    path.walk([&](int i,int j) {
        ++n;
        for (int d=0;d<5;++d) {
            float x=t.x[j][d], r=q.x[i][d]-x;
            xx[d]+=x*x; sx[d]+=x; xr[d]+=x*r; sr[d]+=r;
        }
    });
    Series adjusted=t;
    float penalty=0, gain=0, shift=0;
    for (int d=0;d<5;++d) {
        float a=xx[d]+.35f*n, b=sx[d], c=3.f*n;
        float dg=std::clamp((xr[d]*c-sr[d]*b)/(a*c-b*b),-.30f,.30f);
        float offset=std::clamp((sr[d]-dg*b)/c,-.15f,.15f);
        gain+=dg*dg; shift+=offset*offset;
        penalty+=n*w[d]*(.35f*dg*dg+2*offset*offset);
        for (int j=0;j<N;++j) adjusted.x[j][d]=(1+dg)*t.x[j][d]+offset;
    }
    float cost=dtw(q,adjusted,w,&path);
    if (std::abs(std::sqrt((cost+penalty)/N)-expected)>1.e-5f)
        throw std::runtime_error("Affine path differs from frozen score");
    Vec errors(N*D);
    int hits[N]{};
    float energy[3]{}, count=0;
    path.walk([&](int i,int j) {
        ++hits[j]; ++count;
        for (int d=0;d<D;++d) {
            float r=q.x[i][d]-adjusted.x[j][d];
            errors[j*D+d]+=r*r;
            energy[d<5 ? 0 : d<11 ? 1 : 2]+=r*r;
        }
    });
    for (int j=0;j<N;++j) for (int d=0;d<D;++d)
        errors[j*D+d]=std::sqrt(errors[j*D+d]/hits[j]);
    return {std::move(errors),std::sqrt(energy[0]/(5*count)),std::sqrt(energy[1]/(6*count)),
            std::sqrt(energy[2]/(3*count)),penalty/N,std::sqrt(gain/5),std::sqrt(shift/5)};
}

inline float median(Vec x) {
    if (x.empty()) throw std::runtime_error("Empty cohort");
    std::sort(x.begin(),x.end());
    return .5f*(x[x.size()/2]+x[(x.size()-1)/2]);
}
struct Moments {
    double sum=0, sum2=0;
    int n=0;
    void add(double x) { sum+=x; sum2+=x*x; ++n; }
    float mean() const { return float(sum/n); }
    float sd() const { return float(std::sqrt(std::max(1.e-12,sum2/n-(sum/n)*(sum/n)))); }
    float z(float x) const { return (x-mean())/sd(); }
};

struct Match {
    Vec distance, evidence;
    Ids top;
    std::array<Detail,K> detail;
    float spread=0,z=0,t=0,relative=0,gap=0,ratio=0,robust=0;
    float joint() const { return spread*ratio; }
};

struct Templates {
    float w[D];
    std::vector<Series> protos;
    Ids words;
    Vec spread;
    std::vector<Moments> cohort;

    Vec distances(const Series& q, Ids* index=nullptr) const {
        Vec out(spread.size(),1.e20f);
        for (int i=0;i<int(protos.size());++i) {
            float d=compare(q,protos[i],w,true);
            int c=words[i];
            if (d<out[c]) {
                out[c]=d;
                if (index) (*index)[c]=i;
            }
        }
        return out;
    }

    void fit(const Series* series, const Ids& train, const Ids& labels, int classes,
             const int* signer, const int* group, const int* take) {
        std::vector<Ids> byWord(classes);
        std::map<std::pair<int,int>,Ids> sets;
        for (int i:train) {
            byWord[labels[i]].push_back(i);
            sets[{signer[i],labels[i]}].push_back(i);
        }
        Ids counts;
        std::vector<Series> sorted;
        for (auto& ids:byWord) {
            counts.push_back(int(ids.size()));
            for (int i:ids) sorted.push_back(series[i]);
        }
        fit_diagonal(sorted.data(),counts.data(),classes,w);
        for (auto& item:sets) {
            auto& ids=item.second;
            std::sort(ids.begin(),ids.end(),[&](int i,int j){return take[i]<take[j];});
            std::vector<Series> rows;
            for (int i:ids) rows.push_back(series[i]);
            protos.emplace_back();
            prototype(rows.data(),int(rows.size()),w,5,&protos.back());
            words.push_back(item.first.second);
        }
        spread.resize(classes);
        cohort.resize(classes);
        for (int i:train) {
            Vec costs=distances(series[i]);
            for (int c=0;c<classes;++c) if (c!=labels[i]) cohort[c].add(costs[c]);
        }
        Vec all;
        Mat scales(classes);
        for (int c=0;c<classes;++c) {
            std::map<int,Vec> votes;
            for (int i:byWord[c]) {
                float best=1.e20f;
                for (int j:byWord[c]) if (group[i]!=group[j])
                    best=std::min(best,compare(series[i],series[j],w,true));
                if (best<1.e20f) votes[group[i]].push_back(best);
            }
            for (auto& item:votes) {
                scales[c].push_back(median(item.second));
                all.push_back(scales[c].back());
            }
        }
        float prior=median(all);
        for (int c=0;c<classes;++c) {
            double sum=std::accumulate(scales[c].begin(),scales[c].end(),0.);
            spread[c]=float((sum+3*prior)/(scales[c].size()+3));
        }
    }

    Match match(const Series& q,int details) const {
        Match m;
        int n=int(spread.size());
        Ids indices(n);
        m.distance=distances(q,&indices);
        m.evidence.resize(n);
        m.top.resize(n);
        std::iota(m.top.begin(),m.top.end(),0);
        std::partial_sort(m.top.begin(),m.top.begin()+K,m.top.end(),[&](int a,int b){
            return m.distance[a]<m.distance[b] || (m.distance[a]==m.distance[b] && a<b);
        });
        m.top.resize(K);
        for (int j=0;j<details;++j) {
            int c=m.top[j];
            m.detail[j]=explain(q,protos[indices[c]],w,m.distance[c]);
        }
        int first=m.top[0];
        float d=m.distance[first], rival=m.distance[m.top[1]];
        Moments impostors;
        Vec other;
        for (int j=0;j<n;++j) {
            float v=m.distance[j];
            m.evidence[j]=-std::log(std::max(1.e-6f,v));
            if (j!=first) { impostors.add(v); other.push_back(v); }
        }
        std::sort(other.begin(),other.end());
        float med=median(other);
        m.spread=d/spread[first]; m.z=cohort[first].z(d); m.t=impostors.z(d);
        m.relative=d/med; m.gap=(rival-d)/impostors.sd(); m.ratio=d/rival;
        m.robust=(d-med)/std::max(1.e-5f,other[3*other.size()/4]-other[other.size()/4]);
        return m;
    }
};
}} // private p2 implementation
