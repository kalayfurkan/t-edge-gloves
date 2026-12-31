#include "scores.hpp"

namespace { namespace p2 {
struct Training {
    const Series* series;
    const int *labels,*signer,*group,*take;
    Mat features[2];
    Training(const Series* s,int n,const int* meta)
      :series(s),labels(meta),signer(meta+n),group(meta+2*n),take(meta+3*n) {
        for (int i=0;i<n;++i) {
            features[0].push_back(rocket(s[i]));
            features[1].push_back(pool(features[0].back()));
        }
    }
    void fit(const Ids& train,Image<float>& fp,Image<int16_t>* packed,
             const Ids& check,std::vector<Probe>& oof) const {
        Ids known;
        for (int i:train) known.push_back(labels[i]);
        std::sort(known.begin(),known.end());
        known.erase(std::unique(known.begin(),known.end()),known.end());
        int n=int(known.size());
        if (n<K) throw std::runtime_error("Insufficient classes");
        auto index=[&](int i) {
            auto it=std::lower_bound(known.begin(),known.end(),labels[i]);
            return it!=known.end() && *it==labels[i] ? int(it-known.begin()) : -1;
        };
        Ids local(features[0].size(),-1);
        for (int i:train) local[i]=index(i);
        Templates dba;
        Ridge ridge;
        Neighborhood centers[2];
        dba.fit(series,train,local,n,signer,group,take);
        ridge.fit(features[0],train,local,n);
        for (int j=0;j<2;++j) centers[j].fit(features[j],train,local,n,group);
        fp.load(dba,ridge,centers);
        if (packed) packed->load(dba,ridge,centers);
        for (int i:check) {
            auto e=fp.predict(series[i]);
            e.truth=index(i);
            oof.push_back(std::move(e));
        }
    }
};

struct Result { int label; float score; };
constexpr int variants=7;
struct Pipeline {
    Image<float> fp;
    Image<int16_t> packed;
    Fusion cal;
    Verifier ver[variants];
    void fit(const Series* s,int n,const int* meta,const int* roles,int parts,float* audit) {
        Training data(s,n,meta);
        Ids all(n);
        std::iota(all.begin(),all.end(),0);
        std::vector<Probe> oof;
        for (int fold=0;fold<parts;++fold) {
            Ids train,check;
            for (int i:all) {
                int r=roles[n*fold+i];
                if (r==1) train.push_back(i);
                else if (r==2) check.push_back(i);
                else if (r!=0) throw std::runtime_error("Unknown role");
            }
            if (train.empty() || check.empty()) throw std::runtime_error("Empty partition");
            for (int i:check) for (int j:train)
                if (data.group[i]==data.group[j] || (fold>=4 && data.signer[i]==data.signer[j]))
                    throw std::runtime_error("Contaminated inner partition");
            Image<float> sub;
            data.fit(train,sub,nullptr,check,oof);
            if (fold==3) {
                if (int(oof.size())!=n) throw std::runtime_error("Incomplete OOF set");
                cal={temperature(oof,false),temperature(oof,true)};
                ver[0].fit(oof,cal,LEGACY,0);
                ver[1].fit(oof,cal,LEGACY,1);
                ver[2].fit(oof,cal,SIZE,1);
                ver[3].fit(oof,cal,REL,1);
                ver[4].fit(oof,cal,REL,0);
                ver[6].fit(oof,cal,RATIO,1);
                audit[2]=float(std::count_if(oof.begin(),oof.end(),[](auto& e){return e.truth>=0;}));
            }
        }
        ver[5].fit(oof,cal,SIM,1);
        audit[0]=cal.dba; audit[1]=cal.rocket;
        audit[3]=float(oof.size()-n);
        data.fit(all,fp,&packed,{},oof);
        audit[4]=float(packed.ids.size());
        audit[5]=float(packed.bytes(0)); audit[6]=float(packed.bytes(1));
        audit[7]=float(fp.bytes(0)); audit[8]=float(fp.bytes(1));
        // Training-side reference only. No pseudo-unknown or extra signer
        // probes enter this location estimate, even for the Sim scorer.
        for (int j=0;j<variants;++j) {
            Vec x;
            for (int i=0;i<n;++i) if (oof[i].truth>=0) x.push_back(ver[j].score(oof[i],cal));
            std::sort(x.begin(),x.end());
            int k=9+3*j;
            audit[k]=x[(90*x.size()-1)/100];
            audit[k+1]=x[(95*x.size()-1)/100];
            audit[k+2]=x[(99*x.size()-1)/100];
        }
    }
    template<class T> void infer(const Image<T>& image,const Series& q,int mode,Result* output) const {
        auto e=image.predict(q,mode<0 ? -1 : ver[mode].compact,
                             mode<0 || (ver[mode].rule!=REL && ver[mode].rule!=RATIO));
        int y=winner(cal.logits(e));
        for (int i=0;i<variants;++i) if (mode<0 || mode==i)
            *output++={y,ver[i].score(e,cal)};
    }
};
}}
static thread_local std::string error;
extern "C" EXPORT const char* failure() { return error.c_str(); }
extern "C" EXPORT void* fit_model(const Series* train,int n,const int* meta,const int* roles,
                                  int parts,float* audit) {
    try {
        auto p=std::make_unique<p2::Pipeline>();
        p->fit(train,n,meta,roles,parts,audit);
        return p.release();
    } catch (const std::exception& ex) { error=ex.what(); return nullptr; }
}
extern "C" EXPORT int predict_model(const p2::Pipeline* p,const Series* q,int mode,p2::Result* out) {
    try {
        if (mode<0 || mode<p2::variants) p->infer(p->fp,*q,mode,out);
        if (mode<0 || mode>=p2::variants)
            p->infer(p->packed,*q,mode<0 ? -1 : mode-p2::variants,mode<0 ? out+p2::variants : out);
        return 0;
    } catch (const std::exception& ex) { error=ex.what(); return -1; }
}
extern "C" EXPORT void free_model(p2::Pipeline* p) { delete p; }
