#include "../../firmware/GloveRecognition/edge.h"
#include <cstdio>
using namespace edge;
static EdgeWorkspace ws;
static Frame f[capacity];
int main(){
    auto in=fopen("build/phase4/cases.bin","rb");
    if(!in) return 2;
    float maxScore=0,maxProb=0,maxInput=0;
    int n,count=0,labels=0,accept=0,top5=0;
    while(fread(&n,4,1,in)==1){
        Calibration cal;
        Series ref;
        Result output;
        float p[C],score;
        if(n>capacity || fread(&cal,sizeof cal,1,in)!=1 || fread(f,sizeof(Frame),n,in)!=size_t(n)
           || fread(&ref,sizeof ref,1,in)!=1 || fread(p,sizeof p,1,in)!=1 || fread(&score,4,1,in)!=1
           || !infer(ws,f,n,cal,output)) {printf("Invalid case %d\n",count);return 2;}
        for(int i=0;i<N;i++) for(int j=0;j<D;j++)
            maxInput=std::max(maxInput,std::abs(ref.x[i][j]-ws.query.x[i][j]));
        int order[C];
        labels+=ranks(p,order)!=output.top[0];
        accept+=(score<=cutoff)!=(output.score<=cutoff);
        for(int j=0;j<5;j++) if(order[output.top[j]]!=j){ top5++; break; }
        maxScore=std::max(maxScore,std::abs(output.score-score));
        for(int c=0;c<C;c++) maxProb=std::max(maxProb,std::abs(output.prob[c]-p[c]));
        count++;
    }
    printf("%s cases=%d mismatches: label=%d top5=%d acceptance=%d max abs: encoded=%.9g probabilities=%.9g score=%.9g workspace=%zu\n",
           snapshot,count,labels,top5,accept,maxInput,maxProb,maxScore,sizeof(ws));
    return count!=545 || labels || accept || top5 || maxProb>1e-5 || maxScore>1e-4;
}
