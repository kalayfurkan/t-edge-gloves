#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace edge {
#include "distance.h"
constexpr int capacity=512;
// Wire-independent integers: elapsed ms, microvolts, milli-m/s², 1e-5 quaternion.
struct Frame { int32_t t, uv[5], a[3], q[4]; };
struct Calibration { double open[5], closed[5]; };
struct Quat {
    double w,x,y,z;
    double dot(Quat b) const { return w*b.w+x*b.x+y*b.y+z*b.z; }
    Quat scale(double a) const { return {w*a,x*a,y*a,z*a}; }
    Quat add(Quat b) const { return {w+b.w,x+b.x,y+b.y,z+b.z}; }
    Quat unit() const { double r=std::sqrt(dot(*this)); return {w/r,x/r,y/r,z/r}; }
    Quat relative(Quat b) const {
        return {w*b.w+x*b.x+y*b.y+z*b.z, w*b.x-x*b.w-y*b.z+z*b.y,
                w*b.y+x*b.z-y*b.w-z*b.x, w*b.z-x*b.y+y*b.x-z*b.w};
    }
};
inline Quat rotation(const Frame& f){
    return Quat{f.q[0]/1e5,f.q[1]/1e5,f.q[2]/1e5,f.q[3]/1e5}.unit();
}
inline int departure(const Frame* f,int n,int step){
    int anchor=step>0?0:n-1, start=-1;
    auto ref=rotation(f[anchor]);
    for(int i=anchor;i>=0 && i<n;i+=step){
        double d2=0;
        for(int j=0;j<3;j++){
            double d=f[i].a[j]/1000.-f[anchor].a[j]/1000.;
            d2+=d*d;
        }
        if(d2>.75*.75 || std::abs(ref.dot(rotation(f[i])))<0.9996573249755573){
            if(start<0) start=f[i].t;
            if(std::abs(f[i].t-start)>=40) return start;
        } else start=-1;
    }
    return -1;
}
inline double middle(double* x,int n){
    std::sort(x,x+n);
    return .5*(x[n/2]+x[(n-1)/2]);
}
inline bool encode(const Frame* f,int n,const Calibration& cal,Series& out){
    if(n<20 || n>capacity || f[0].t!=0) return false;
    for(int i=0;i<n;i++){
        if(i && f[i].t<=f[i-1].t) return false;
        if(!(f[i].q[0]|f[i].q[1]|f[i].q[2]|f[i].q[3])) return false;
    }
    int end=f[n-1].t, onset=departure(f,n,1), last=departure(f,n,-1);
    int lo=std::max(0,onset-48), hi=last<0?end:std::min(end,last+120);
    if(hi-lo<240){ lo=0; hi=end; }
    int width=int(.5+170.*(n-1)/end);
    if(width<1 || width>64) return false;
    int m=1;
    while(m<n && f[m].t<std::min(160,onset<0?160:onset)) ++m;
    if(m>64) return false;
    // Python 3.12 sum uses compensated addition. Near-constant poses can
    // otherwise change the sign of an almost-zero Rocket response.
    Quat ref=rotation(f[0]), prev=ref, carry{};
    auto add=[](double& a,double b,double& error){
        double t=a+b;
        error+=std::abs(a)>=std::abs(b)?(a-t)+b:(b-t)+a;
        a=t;
    };
    for(int i=1;i<m;i++){
        auto r=rotation(f[i]);
        if(r.dot(prev)<0) r=r.scale(-1);
        add(ref.w,r.w,carry.w); add(ref.x,r.x,carry.x);
        add(ref.y,r.y,carry.y); add(ref.z,r.z,carry.z);
        prev=r;
    }
    ref=ref.add(carry).unit();
    double origin[5], span[5], bias[3], bend[5], temp[64];
    auto medianV=[&](int j,int begin,int len){
        for(int r=0;r<len;r++) temp[r]=f[begin+r].uv[j]/1e6;
        return middle(temp,len);
    };
    for(int j=0;j<5;j++){
        origin[j]=medianV(j,0,m);
        span[j]=std::max(.05,cal.open[j]-cal.closed[j]);
        bend[j]=(cal.open[j]-origin[j])/span[j];
    }
    bool bad=f[m-1].t<64 || middle(bend,5)>=.75;
    if(bad) std::copy_n(cal.open,5,origin);
    for(int j=0;j<3;j++){
        for(int i=0;i<m;i++) temp[i]=f[i].a[j]/1000.;
        bias[j]=bad?0:middle(temp,m);
    }
    auto filtered=[&](int i,int j){
        if(j<5){
            int begin=std::max(0,i-width/2);
            return medianV(j,begin,std::min(i-width/2+width,n)-begin);
        }
        int l=std::max(0,i-2), h=std::min(n,i+3);
        double sum=0;
        for(int r=l;r<h;r++) sum+=f[r].a[j-5]/1000.;
        return sum/(h-l);
    };
    int i=0;
    for(int k=0;k<N;k++){
        double at=k==N-1?end:lo+(hi-lo)*double(k)/(N-1);
        while(i<n-2 && f[i+1].t<=at) ++i;
        double u=(at-f[i].t)/(f[i+1].t-f[i].t);
        double x[8];
        for(int j=0;j<8;j++){
            double a=filtered(i,j), b=filtered(i+1,j);
            x[j]=a+u*(b-a);
        }
        auto p=rotation(f[i]), r=rotation(f[i+1]);
        if(p.dot(r)<0) r=r.scale(-1);
        auto [w,a,b,c]=ref.relative(p.add(r.add(p.scale(-1)).scale(u)).unit());
        double cols[3][3]={{1-2*(b*b+c*c),2*(a*b+w*c),2*(a*c-w*b)},
                           {2*(a*b-w*c),1-2*(a*a+c*c),2*(b*c+w*a)},
                           {2*(a*c+w*b),2*(b*c-w*a),1-2*(a*a+b*b)}};
        auto row=out.x[k];
        for(int j=0;j<5;j++) row[j]=2*std::tanh((origin[j]-x[j])/span[j]/2);
        for(int j=0;j<6;j++) row[5+j]=cols[j/3][j%3]-(j==0 || j==4);
        for(int j=0;j<3;j++)
            row[11+j]=(cols[0][j]*x[5]+cols[1][j]*x[6]+cols[2][j]*x[7]-bias[j])/4;
    }
    return true;
}
} // edge


