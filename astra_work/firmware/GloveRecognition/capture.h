#pragma once
#include "encode.h"
namespace edge {
enum State { IDLE, READY, CAPTURING, RECOGNIZING, WAIT_FOR_RETURN };
constexpr const char *names[]={"IDLE","READY","CAPTURING","RECOGNIZING","WAIT_FOR_RETURN"};
// Sensor-side FSM only. No filtering or mutation of the raw stream stored in samples[].
struct Capture {
    Frame samples[capacity], ring[44], hist[5], home{}, anchor{};
    int n=0, head=0, used=0, hn=0, hpos=0, still=0, moving=0;
    uint32_t first=0, start=0, checksum=0;
    bool automatic=false, haveHome=false;
    State state=IDLE;

    static float qdot(const Frame& a,const Frame& b){
        float s=0,x=0,y=0;
        for(int j=0;j<4;j++){
            float p=a.q[j],q=b.q[j]; s+=p*q; x+=p*p; y+=q*q;
        }
        return std::abs(s)/std::sqrt(std::max(1.f,x*y));
    }
    static bool close(const Frame& a,const Frame& b,const Calibration& c,float angle,float flex,double floorUv=160000.){
        if(qdot(a,b)<angle) return false;
        for(int j=0;j<5;j++)
            if(std::abs(a.uv[j]-b.uv[j])>flex*std::max(floorUv,1e6*(c.open[j]-c.closed[j]))) return false;
        return true;
    }
    static bool quiet(const Frame& a,float limit){
        float s=0;
        for(int v:a.a){ float fv=float(v); s+=fv*fv; }
        return s<limit*limit;
    }
    static bool accClose(const Frame& a,const Frame& b,float limit){
        float s=0;
        for(int j=0;j<3;j++){ float d=float(a.a[j]-b.a[j]); s+=d*d; }
        return s<limit*limit;
    }
    Frame smooth(const Frame& f){
        hist[hpos]=f;
        hpos=(hpos+1)%5;
        if(hn<5) ++hn;
        Frame out=f;
        for(int j=0;j<5;j++){
            int32_t v[5];
            for(int i=0;i<hn;i++) v[i]=hist[i].uv[j];
            std::sort(v,v+hn);
            out.uv[j]=v[hn/2];
        }
        for(int j=0;j<3;j++){
            int32_t v[5];
            for(int i=0;i<hn;i++) v[i]=hist[i].a[j];
            std::sort(v,v+hn);
            out.a[j]=v[hn/2];
        }
        return out;
    }
    void reset(bool automaticMode){
        automatic=automaticMode;
        haveHome=false;
        state=automatic?WAIT_FOR_RETURN:IDLE;
        hn=hpos=still=moving=used=head=n=0;
    }
    void begin(){
        n=still=0;
        state=CAPTURING;
    }
    void finish(){
        state=automatic?WAIT_FOR_RETURN:IDLE;
        hn=hpos=used=head=still=moving=0;
    }
    void append(Frame f,uint32_t seq){
        if(!n){first=seq;start=f.t; checksum=2166136261u;}
        f.t=uint32_t(f.t)-start;
        auto add=[&](int32_t x){checksum=(checksum^uint32_t(x))*16777619u;};
        add(f.t);
        for(int x:f.uv) add(x);
        for(int x:f.a) add(x);
        for(int x:f.q) add(x);
        samples[n++]=f;
    }
    // Caller sends invalid/overflow events and owns samples until recognition completes.
    bool tick(const Frame& f,uint32_t seq,const Calibration& cal){
        if(state==IDLE || state==RECOGNIZING) return true;
        Frame sm=smooth(f);
        if(state==WAIT_FOR_RETURN){
            int open=0;
            for(int j=0;j<5;j++)
                open+=cal.open[j]-sm.uv[j]/1e6<.60*std::max(.08,cal.open[j]-cal.closed[j]);
            bool flat=open>=4 && quiet(sm,1450) && (!haveHome || close(sm,home,cal,.985f,.48f,180000.));
            if(!flat){still=used=0; return true;}
            if(!still || !accClose(sm,anchor,650) || !close(sm,anchor,cal,.9975f,.36f,160000.)){anchor=sm; still=used=0;}
            if(++still>=46){
                home=sm; haveHome=true; state=READY; moving=0;
            }
        }
        if(state==WAIT_FOR_RETURN || state==READY){
            ring[head]=f; head=(head+1)%44; used=std::min(44,used+1);
            if(state==READY){
                moving=(!accClose(f,home,800) || !close(f,home,cal,.9975f,.40f,160000.))?moving+1:0;
                if(moving>=6){
                    begin();
                    for(int i=used;i>0;i--) append(ring[(head+44-i)%44],seq-i+1);
                }
            }
            return true;
        }
        if(n>=capacity) return false;
        append(f,seq);
        if(automatic){
            if(!quiet(sm,1550) || !accClose(sm,anchor,650) || !still || !close(sm,anchor,cal,.9960f,.36f,160000.)){
                anchor=sm;
                still=quiet(sm,1550)?1:0;
            } else ++still;
            if(n>=88 && still>=38) state=RECOGNIZING;
        }
        return true;
    }
};
} // edge
