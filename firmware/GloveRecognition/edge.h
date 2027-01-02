#pragma once
#include "encode.h"
namespace edge {
constexpr int C=50, K=384;
struct Kernel { int8_t taps[9], channels[3], dilation, count, pad; };
#include "model.h"
constexpr int P=sizeof(ids)/sizeof(*ids);
static_assert(sizeof(proto)==P*N*D*2 && sizeof(ridge)==C*K*8 && sizeof(centroid)==C*K*2);
struct EdgeWorkspace {
    Series query, decoded;
    float data[2*D][N], features[K*4], pooled[K];
    float dist[C], evidence[C], logits[C], neighbor[C], other[C];
    int a[C], b[C];
};
struct Result { float prob[C],score; int top[5]; };

struct Moments {
    double s=0,s2=0;
    int n=0;
    void add(double x){ s+=x; s2+=x*x; n++; }
    float sd() const { return std::sqrt(std::max(1.e-12,s2/n-(s/n)*(s/n))); }
    float z(float x) const { return (x-float(s/n))/sd(); }
};
inline int ranks(const float* v,int* r){
    int order[C];
    for(int i=0;i<C;i++) order[i]=i;
    std::sort(order,order+C,[&](int a,int b){return v[a]>v[b] || (v[a]==v[b] && a<b);});
    for(int i=0;i<C;i++) r[order[i]]=i;
    return order[0];
}
template<int L> float product(const float* x,const int16_t* code,float scale){
    float part[8]{},sum=0;
    for(int j=0;j<L;j++) part[j%8]+=float(code[j])*scale*x[j];
    for(float v:part) sum+=v;
    return sum;
}
inline void rocket(EdgeWorkspace& w){
    auto& s=w.query;
    for(int d=0;d<D;d++) for(int i=0;i<N;i++){
        w.data[d][i]=s.x[i][d];
        w.data[D+d][i]=s.x[std::min(i+1,N-1)][d]-s.x[std::max(i-1,0)][d];
    }
    float squares[8]{};
    for(int k=0;k<K;k++){
        const auto& h=bank[k];
        float projection[64]{};
        for(int j=0;j<h.count;j++) for(int i=0;i<N;i++)
            projection[16+i]+=w.data[h.channels[j]][i];
        int border=h.pad?0:4*h.dilation;
        float peak=-1.e20f;
        int below=0,pos=0,above=0;
        for(int i=border;i<N-border;i++){
            float x=0;
            for(int j=0;j<9;j++) x+=h.taps[j]*projection[16+i+(j-4)*h.dilation];
            x/=3.f*h.count;
            below+=x>-.15f; pos+=x>0; above+=x>.15f;
            peak=std::max(peak,x);
        }
        float* f=w.features+4*k;
        float n=N-2*border;
        f[0]=below/n; f[1]=pos/n; f[2]=above/n; f[3]=peak;
        float u=(.25f*(f[0]+f[1]+f[2]+f[3])-mu[k])*inv[k];
        w.pooled[k]=u;
        squares[k%8]+=u*u;
    }
    float norm=0;
    for(auto x:squares) norm+=x;
    norm=std::sqrt(std::max(1.e-12f,norm));
    for(auto& x:w.pooled) x/=norm;
    for(int c=0;c<C;c++){
        w.logits[c]=bias[c]+product<4*K>(w.features,ridge+4*K*c,rs[c]);
        float dot=product<K>(w.pooled,centroid+c*K,cs[c]);
        w.neighbor[c]=std::sqrt(std::max(1.e-10f,2-2*dot));
    }
}
inline float verify(EdgeWorkspace& w){
    int y=ranks(w.evidence,w.a), z=ranks(w.logits,w.b);
    Moments dt,cn,lr;
    int m=0, pred=0;
    float delta=0,next=0;
    for(int c=0;c<C;c++){
        if(c!=y){ dt.add(w.dist[c]); w.other[m++]=w.dist[c]; }
        if(c!=z) next=std::max(next,w.logits[c]);
        cn.add(w.neighbor[c]); lr.add(w.logits[c]);
        if(w.neighbor[c]<w.neighbor[pred]) pred=c;
        int diff=w.a[c]-w.b[c];
        delta+=diff*diff;
    }
    std::sort(w.other,w.other+m);
    float d=w.dist[y], r=w.other[0], med=w.other[m/2];
    float robust=(d-med)/std::max(1.e-5f,w.other[3*m/4]-w.other[m/4]);
    float local=w.neighbor[y];
    std::sort(w.neighbor,w.neighbor+C);
    float best=w.neighbor[0], rival=w.neighbor[1], mid=.5f*(w.neighbor[C/2]+w.neighbor[C/2-1]);
    float k=std::sqrt(std::log(float(C))/std::log(40.f));
    float features[]={d/r,d/med,dt.z(d)/k,robust/k,(r-d)/dt.sd()*k,
        best/rival,best/mid,local/mid,(rival-best)/cn.sd()*k,cn.z(best)/k,cn.z(local)/k,
        float(pred==y),float(pred==z),float(y==z),1-6*delta/(C*(C*C-1)),
        w.a[z]/float(C-1),w.b[y]/float(C-1),(w.logits[z]-next)/lr.sd()*k,
        (w.logits[z]-w.logits[y])/lr.sd()};
    float sum=0;
    for(int j=0;j<8;j++) sum+=features[j]*verifier[j]+features[j+8]*verifier[j+8];
    for(int j=16;j<19;j++) sum+=features[j]*verifier[j];
    return -(sum+params[2]);
}
inline void predict(EdgeWorkspace& w,Result& out){
    std::fill_n(w.dist,C,1.e20f);
    for(int p=0;p<P;p++){
        for(int i=0;i<N;i++) for(int j=0;j<D;j++)
            w.decoded.x[i][j]=proto[(p*N+i)*D+j]*ps[p];
        auto& d=w.dist[ids[p]];
        d=std::min(d,compare(w.query,w.decoded,weights,true));
    }
    rocket(w);
    for(int c=0;c<C;c++){
        w.evidence[c]=-std::log(std::max(1.e-6f,w.dist[c]));
        out.prob[c]=.55f*(w.evidence[c]*params[0])+.45f*(params[1]*w.logits[c]);
    }
    out.score=verify(w);
    float high=*std::max_element(out.prob,out.prob+C),sum=0;
    for(auto& v:out.prob){ v=std::exp(v-high); sum+=v; }
    for(auto& v:out.prob) v/=sum;
    ranks(out.prob,w.a);
    for(int c=0;c<C;c++) if(w.a[c]<5) out.top[w.a[c]]=c;
}
inline bool infer(EdgeWorkspace& w,const Frame* f,int n,const Calibration& cal,Result& out){
    if(!encode(f,n,cal,w.query)) return false;
    predict(w,out);
    return std::isfinite(out.score) && std::isfinite(out.prob[out.top[0]]);
}
} // edge
