#pragma once
// Additional verifier cues from the neighborhood of a query in feature space.
// Normalize per feature from the inner gallery, then normalize each observation.
namespace { namespace p2 {
struct Neighborhood {
    Vec mu, inv, spread;
    Mat center;
    Vec point(const Vec& x) const {
        Vec z(x.size());
        for (size_t j=0;j<x.size();++j) z[j]=(x[j]-mu[j])*inv[j];
        float norm=std::sqrt(std::max(1.e-12f,inner(z,z)));
        for (auto& v:z) v/=norm;
        return z;
    }
    static float dist(const Vec& a,const Vec& b) {
        return std::sqrt(std::max(1.e-10f,2-2*inner(a,b)));
    }
    void fit(const Mat& features,const Ids& train,const Ids& labels,int classes,const int* groups) {
        Mat raw;
        for (int i:train) raw.push_back(features[i]);
        inv=standardized(raw,true,mu);
        center.assign(classes,Vec(mu.size()));
        std::vector<Ids> byclass(classes);
        Mat projected(features.size());
        for (int i:train) {
            int c=labels[i];
            byclass[c].push_back(i);
            projected[i]=point(features[i]);
            for (size_t j=0;j<mu.size();++j) center[c][j]+=projected[i][j];
        }
        spread.resize(classes);
        for (int c=0;c<classes;++c) {
            auto& v=center[c];
            float norm=std::sqrt(std::max(1.e-12f,inner(v,v)));
            for (auto& x:v) x/=norm;
            // Fixed unit-chord prior, two equivalent samples.
            float sum=2, count=2;
            for (int i:byclass[c]) {
                float near=10;
                for (int j:byclass[c]) if (groups[i]!=groups[j])
                    near=std::min(near,dist(projected[i],projected[j]));
                if (near<10) { sum+=near; count+=1; }
            }
            spread[c]=sum/count;
        }
    }
    Vec cues(const Vec& features,const Vec& ridge,int first) const {
        Vec z=point(features), distances;
        Moments cohort, scores;
        float best=10, rival=10;
        int pred=-1;
        for (int c=0;c<int(center.size());++c) {
            float d=dist(z,center[c]);
            distances.push_back(d);
            if (d<best) { rival=best; best=d; pred=c; }
            else rival=std::min(rival,d);
            cohort.add(d);
            scores.add(ridge[c]);
        }
        int top=winner(ridge);
        float d=distances[first];
        return {best,best/rival,best/spread[pred],cohort.z(best),d,d/spread[first],cohort.z(d),
                float(pred==first),float(pred==top),scores.z(ridge[top]),scores.z(ridge[first]),
                ridge[first],ridge[top],scores.sd(),d/median(distances)};
    }
};
}} // private p2 implementation
