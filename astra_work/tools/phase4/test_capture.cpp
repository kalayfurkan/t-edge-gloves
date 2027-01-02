// Deterministic state-transition tests. These are not word accuracy trials.
#include "../../firmware/GloveRecognition/capture.h"
#include <cassert>
#include <cstdio>
using namespace edge;
int main(){
    Capture s{};
    Calibration c{};
    Frame base{};
    base.q[0]=100000;
    for(int j=0;j<5;j++){ c.open[j]=1.5; c.closed[j]=1; base.uv[j]=1500000; }
    int seq=0;
    auto feed=[&](Frame f,int count){
        while(count--){
            f.t=++seq*8;
            assert(s.tick(f,seq,c));
        }
    };
    s.reset(true);
    feed(base,80);
    assert(s.state==READY);
    auto bent=base;
    bent.uv[1]=1000000;
    feed(bent,3); feed(base,50);
    assert(s.state==READY);
    feed(bent,6);
    assert(s.state==CAPTURING && s.n==44 && s.first==seq-43 && s.samples[0].t==0);
    feed(bent,55);
    assert(s.state==RECOGNIZING);
    s.finish();
    auto returning=bent;
    returning.a[0]=2100;
    feed(returning,90); feed(bent,70);
    assert(s.state==WAIT_FOR_RETURN);
    feed(base,47);
    assert(s.state==WAIT_FOR_RETURN);
    feed(base,2);
    assert(s.state==READY);
    returning=base;
    returning.q[0]=-100000;
    feed(returning,60);
    assert(s.state==READY);
    returning.q[0]=94000; returning.q[1]=34200;
    feed(returning,6);
    assert(s.state==CAPTURING);
    s.reset(false);
    s.begin(); feed(base,capacity);
    assert(!s.tick(base,seq,c) && s.n==capacity);
    printf("FSM passed. Capture bytes %zu\n",sizeof(s));
}
