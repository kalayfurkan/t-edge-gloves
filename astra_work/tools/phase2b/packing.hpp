#pragma once
#include "../phase1/study_dtw.cpp"
#include "../phase2/alignment.hpp"
#include "../phase2/neighborhood.hpp"
#include <memory>
#include <string>
#include <type_traits>

namespace { namespace p2 {
// The same row order and dot product are used by both storage paths.
// One scale per complete template, output class or class centroid.
template<class T> struct Rows {
    std::vector<T> codes;
    Vec scales;
    void append(Vec x) {
        float peak=0;
        for (float v:x) peak=std::max(peak,std::abs(v));
        float factor=peak>0 ? peak/32767.f : 1;
        if constexpr (std::is_same_v<T,int16_t>) scales.push_back(factor);
        for (float v:x) {
            if constexpr (std::is_same_v<T,int16_t>)
                codes.push_back(int16_t(std::clamp(std::round(v/factor),-32767.f,32767.f)));
            else codes.push_back(v);
        }
    }
    float at(int row, int width, int col) const {
        float x=codes[row*width+col];
        if constexpr (std::is_same_v<T,int16_t>) x*=scales[row];
        return x;
    }
    float dot(int row,const Vec& x) const {
        float sums[8]{};
        int n=int(x.size());
        for (int j=0;j<n;++j) sums[j%8]+=at(row,n,j)*x[j];
        return std::accumulate(sums,sums+8,0.f);
    }
    Series unpack(int row) const {
        Series t;
        for (int i=0;i<N;++i) for (int j=0;j<D;++j)
            t.x[i][j]=at(row,N*D,i*D+j);
        return t;
    }
    size_t bytes() const { return sizeof(T)*codes.size()+4*scales.size(); }
};

inline Vec pool(const Vec& f) {
    Vec out(kernels);
    for (int j=0;j<kernels;++j) {
        const float* x=&f[4*j];
        out[j]=.25f*(x[0]+x[1]+x[2]+x[3]);
    }
    return out;
}

struct Probe {
    Match m;
    Vec logits;
    Vec extra[2];
    int truth=-1;
};

template<class T> struct Centers {
    Rows<T> table;
    Vec mu,inv,spread;
    void load(const Neighborhood& a) {
        mu=a.mu; inv=a.inv; spread=a.spread;
        for (const auto& row:a.center) table.append(row);
    }
    Vec cues(Vec z,const Vec& ridge,int first) const {
        for (int i=0;i<int(z.size());++i) z[i]=(z[i]-mu[i])*inv[i];
        float norm=std::sqrt(std::max(1.e-12f,inner(z,z)));
        for (auto& x:z) x/=norm;
        Vec dist;
        Moments cohort, scores;
        float best=10, rival=10;
        int pred=-1;
        for (int c=0;c<int(ridge.size());++c) {
            float d=std::sqrt(std::max(1.e-10f,2-2*table.dot(c,z)));
            dist.push_back(d);
            if (d<best) { rival=best; best=d; pred=c; }
            else rival=std::min(rival,d);
            cohort.add(d); scores.add(ridge[c]);
        }
        int top=winner(ridge);
        float d=dist[first];
        return {best,best/rival,best/spread[pred],cohort.z(best),d,d/spread[first],cohort.z(d),
                float(pred==first),float(pred==top),scores.z(ridge[top]),scores.z(ridge[first]),
                ridge[first],ridge[top],scores.sd(),d/median(dist),best/median(dist),
                (rival-best)/cohort.sd()};
    }
    size_t bytes() const { return table.bytes()+4*(mu.size()+inv.size()+spread.size()); }
};

template<class T> struct Image {
    Rows<T> templates, ridge;
    std::vector<uint16_t> ids;
    float weights[D];
    Vec bias,spread,mu,sd;
    Centers<T> centers[2]; // two alternatives during evaluation only
    void load(const Templates& model,const Ridge& r,const Neighborhood* neighbors) {
        for (const auto& t:model.protos) {
            Vec x;
            for (const auto& row:t.x) x.insert(x.end(),row,row+D);
            templates.append(std::move(x));
        }
        ids.assign(model.words.begin(),model.words.end());
        std::copy_n(model.w,D,weights);
        spread=model.spread;
        for (auto& s:model.cohort) { mu.push_back(s.mean()); sd.push_back(s.sd()); }
        for (auto& row:r.w) ridge.append(row);
        bias=r.bias;
        for (int j=0;j<2;++j) centers[j].load(neighbors[j]);
    }
    size_t bytes(int compact) const {
        return templates.bytes()+ridge.bytes()+2*ids.size()+sizeof(weights)
               +16*bias.size()+centers[compact].bytes();
    }
    Match match(const Series& q,bool details) const {
        Match m;
        int n=int(bias.size()), best=-1;
        float low=1.e20f;
        m.distance.assign(n,low);
        for (int i=0;i<int(ids.size());++i) {
            float v=compare(q,templates.unpack(i),weights,true);
            int c=ids[i];
            m.distance[c]=std::min(v,m.distance[c]);
            if (v<low || (v==low && ids[i]<ids[best])) { low=v; best=i; }
        }
        int first=ids[best];
        m.top={first};
        if (details) m.detail[0]=explain(q,templates.unpack(best),weights,low);
        Vec other;
        Moments cohort;
        for (int j=0;j<n;++j) {
            float v=m.distance[j];
            m.evidence.push_back(-std::log(std::max(1.e-6f,v)));
            if (j!=first) { cohort.add(v); other.push_back(v); }
        }
        std::sort(other.begin(),other.end());
        float med=median(other);
        m.spread=low/spread[first]; m.z=(low-mu[first])/sd[first]; m.t=cohort.z(low);
        m.relative=low/med; m.gap=(other[0]-low)/cohort.sd(); m.ratio=low/other[0];
        m.robust=(low-med)/std::max(1.e-5f,other[3*other.size()/4]-other[other.size()/4]);
        return m;
    }
    Probe predict(const Series& q,int compact=-1,bool details=true) const {
        Probe e;
        e.m=match(q,details);
        Vec x=rocket(q);
        e.logits=bias;
        for (int c=0;c<int(bias.size());++c) e.logits[c]+=ridge.dot(c,x);
        for (int j=0;j<2;++j) if (compact<0 || compact==j)
            e.extra[j]=centers[j].cues(j ? pool(x) : x,e.logits,e.m.top[0]);
        return e;
    }
};
}}
