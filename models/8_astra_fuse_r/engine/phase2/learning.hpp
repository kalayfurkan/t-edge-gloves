#pragma once
#include <numeric>
#include <stdexcept>
#include "features.hpp"

namespace { namespace p2 {
using Ids = std::vector<int>;
inline float inner(const Vec& a, const Vec& b) {
    float part[8]{};
    size_t k=0;
    for (; k+8<=a.size(); k+=8)
        for (int j=0;j<8;++j) part[j] += a[k+j]*b[k+j];
    float sum = std::accumulate(part,part+8,0.f);
    for (; k<a.size(); ++k) sum += a[k]*b[k];
    return sum;
}

inline Vec standardized(Mat& x, bool center, Vec& mean) {
    int d = int(x[0].size());
    mean.assign(d,0);
    Vec scale(d);
    for (auto& row : x) for (int j=0;j<d;++j) {
        mean[j] += row[j]; scale[j] += row[j]*row[j];
    }
    for (int j=0;j<d;++j) {
        mean[j] = center ? mean[j]/x.size() : 0;
        float var = std::max(0.f,scale[j]/x.size()-mean[j]*mean[j]);
        scale[j] = 1/std::sqrt(d*(var+.0025f));
    }
    for (auto& row : x) for (int j=0;j<d;++j) row[j] = (row[j]-mean[j])*scale[j];
    return scale;
}

// Dual ridge for PC fitting. Fold feature scaling into float32 primal
// coefficients, so inference only needs a matrix-vector product.
struct Ridge {
    Mat w;
    Vec bias;
    void fit(const Mat& features, const Ids& train, const Ids& labels, int classes) {
        const int n = int(train.size()), d = int(features[0].size());
        Mat x;
        bias.assign(classes,0);
        for (int i: train) { x.push_back(features[i]); bias[labels[i]] += 1; }
        for (auto& b:bias) b /= n;
        Vec mean;
        Vec scale = standardized(x,true,mean);
        std::vector<double> L(n*n);
        for (int i=0;i<n;++i) for (int j=0;j<=i;++j) {
            double v = inner(x[i],x[j]) + (i==j ? .15 : 0.);
            for (int k=0;k<j;++k) v -= L[i*n+k]*L[j*n+k];
            if (i==j && v<=0) throw std::runtime_error("Cholesky failed");
            L[i*n+j] = i==j ? std::sqrt(v) : v/L[j*n+j];
        }
        w.assign(classes,Vec(d));
        for (int c=0;c<classes;++c) {
            std::vector<double> a(n);
            for (int i=0;i<n;++i) {
                double v = (labels[train[i]]==c)-bias[c];
                for (int j=0;j<i;++j) v -= a[j]*L[i*n+j];
                a[i] = v/L[i*n+i];
            }
            for (int i=n-1;i>=0;--i) {
                for (int j=i+1;j<n;++j) a[i] -= a[j]*L[j*n+i];
                a[i] /= L[i*n+i];
                float gain = float(a[i]);
                for (int j=0;j<d;++j) w[c][j] += gain*x[i][j];
            }
            for (int j=0;j<d;++j) w[c][j] *= scale[j];
            bias[c] -= inner(w[c],mean);
        }
    }
    Vec operator()(const Vec& x) const {
        Vec y = bias;
        for (int c=0;c<int(y.size());++c) y[c] += inner(w[c],x);
        return y;
    }
};

// L2 logistic on signed margins. For pairwise learning each observation
// is the difference between the true candidate and one rival; no bias.
struct Logit {
    Vec w;
    float bias = 0;
    void fit(Mat x, const Ids& y, bool pair) {
        if (x.empty()) throw std::runtime_error("Empty logistic problem");
        Vec mean;
        Vec scale = standardized(x,!pair,mean);
        w.assign(scale.size(),0);
        int pos = std::count(y.begin(),y.end(),1), neg = int(y.size())-pos;
        if (!pos || (!pair && !neg)) throw std::runtime_error("Missing training role");
        for (int it=0;it<55;++it) {
            Vec grad(w.size(),0);
            float db=0;
            for (int i=0;i<int(x.size());++i) {
                float sign = y[i] ? 1.f : -1.f;
                float freq = pair ? 1.f/pos : .5f/(y[i] ? pos : neg);
                float u = sign*(inner(x[i],w)+bias);
                float g = freq*sign/(1+std::exp(std::clamp(u,-35.f,35.f)));
                for (int j=0;j<int(w.size());++j) grad[j] += x[i][j]*g;
                db += g;
            }
            for (int j=0;j<int(w.size());++j) w[j] += 2*(grad[j]-.025f*w[j]);
            if (!pair) bias += 2*db;
        }
        for (int j=0;j<int(w.size());++j) w[j] *= scale[j];
        bias -= inner(w,mean);
    }
    float operator()(const Vec& x) const { return inner(x,w)+bias; }
};

inline Vec probability(const Vec& x) {
    Vec p(x);
    float mx=*std::max_element(x.begin(),x.end()), denom=0;
    for (float& v:p) { v=std::exp(v-mx); denom+=v; }
    for (float& v:p) v/=denom;
    return p;
}

inline int winner(const Vec& x) {
    return int(std::max_element(x.begin(),x.end())-x.begin());
}

inline float entropy(const Vec& p) {
    float h=0;
    for (float v:p) if (v>0) h-=v*std::log(v);
    return h/std::log(float(p.size()));
}

inline float margin(const Vec& p) {
    int c=winner(p);
    float next=0;
    for (int i=0;i<int(p.size());++i) if (i!=c) next=std::max(next,p[i]);
    return p[c]-next;
}
}} // private p2 implementation
