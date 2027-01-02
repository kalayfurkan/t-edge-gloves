#pragma once
#include <Preferences.h>
#include "edge.h"
#include "capture.h"
namespace edge {
#include "demo.h"
static Capture take;
static EdgeWorkspace work;
static Calibration cal;
// USB transport diagnostic only. Never write a fabricated user's calibration to NVS.
static bool probing=false;
constexpr Calibration probeCal={{1.5,1.5,1.5,1.5,1.5},{1.2,1.2,1.2,1.2,1.2}};
static bool calibrated=false, pc=false, wireless=false;
static BLECharacteristic* events;
static TaskHandle_t worker;
static QueueHandle_t commands, replies;
struct Command {char text[144]; bool ble;};
enum Job { CLASSIFY=1, TEST, PERSIST };
struct Reply {char line[384]; int job; bool ok;};
static int busy=0;
static uint32_t token=0;
static void send(const char* text){
    usbWrite(text,strlen(text));
    if(g_bleConnected && events){
        size_t n=strlen(text);
        for(size_t i=0;i<n;i+=120){
            events->setValue((uint8_t*)text+i,std::min(size_t(120),n-i));
            events->notify();
        }
    }
}
static void state(){
    char line[104];
    snprintf(line,sizeof line,"E,STATE,%s,%u,%s,%d\n",names[take.state],token,snapshot,calibrated);
    send(line);
}
static void fail(const char* why){
    char line[96];
    snprintf(line,sizeof line,"E,ERROR,%s,%u\n",why,token);
    send(line);
}
static bool valid(const Calibration& c){
    for(int i=0;i<5;i++) if(!(c.open[i]>.01 && c.open[i]<4.096 && c.closed[i]>.01 && c.closed[i]<4.096)) return false;
    return true;
}
static void run(void*){
    for(;;){
        auto job=ulTaskNotifyTake(pdTRUE,portMAX_DELAY);
        Reply r{};
        r.job=job;
        if(job==PERSIST){
            Preferences nv;
            r.ok=nv.begin("glove",false) && nv.putBytes("cal",&cal,sizeof cal)==sizeof cal;
            nv.end();
        } else {
            const bool test=job==TEST;
            const Frame* frames=test?demo:take.samples;
            int n=test?sizeof(demo)/sizeof(Frame):take.n;
            uint32_t t=micros();
            Result res{};
            r.ok=infer(work,frames,n,test?demoCal:probing?probeCal:cal,res);
            uint32_t us=micros()-t;
            if(test){
                snprintf(r.line,sizeof r.line,"E,TEST,%s,%u,%u,%u,%u,%s,%.8g,%s\n",snapshot,us,
                    ESP.getFreeHeap(),ESP.getMinFreeHeap(),unsigned(uxTaskGetStackHighWaterMark(nullptr)),
                    words[res.top[0]],res.score,r.ok && res.top[0]==expected && fabsf(res.score-expectedScore)<1e-4f?"PASS":"FAIL");
            } else if(r.ok){
                int len=snprintf(r.line,sizeof r.line,"E,RESULT,%u,%u,%d,%d,%u,%u,%d,%.9g,%.9g",
                    token,take.first,n,frames[n-1].t,take.checksum,us,int(res.score<=cutoff),res.score,cutoff);
                for(int j:res.top) len+=snprintf(r.line+len,sizeof(r.line)-len,",%s,%.9g",words[j],res.prob[j]);
                strcpy(r.line+len,"\n");
            }
        }
        xQueueSend(replies,&r,portMAX_DELAY);
    }
}
static void schedule(int job){
    busy=job;
    xTaskNotify(worker,job,eSetValueWithOverwrite);
}
class Receiver:public BLECharacteristicCallbacks {
    void onWrite(BLECharacteristic* ch) override {
        size_t n=ch->getLength();
        if(n && n<sizeof(Command::text)){
            Command c{}; c.ble=true;
            memcpy(c.text,ch->getData(),n);
            xQueueSend(commands,&c,0);
        }
    }
};
static void setupControl(BLEService* svc){
    commands=xQueueCreate(6,sizeof(Command));
    replies=xQueueCreate(1,sizeof(Reply));
    Preferences nv;
    if(nv.begin("glove",true)){
        calibrated=nv.getBytesLength("cal")==sizeof cal && nv.getBytes("cal",&cal,sizeof cal)==sizeof cal && valid(cal);
        nv.end();
    }
    if(xTaskCreatePinnedToCore(run,"FuseR",12288,nullptr,2,&worker,0)!=pdPASS) abort();
    auto ctl=svc->createCharacteristic("7e0a0004-5c1b-4d8e-9a57-74656467650a",BLECharacteristic::PROPERTY_WRITE);
    static Receiver rx;
    ctl->setCallbacks(&rx);
    events=svc->createCharacteristic("7e0a0005-5c1b-4d8e-9a57-74656467650a",BLECharacteristic::PROPERTY_NOTIFY);
#if defined(CONFIG_BLUEDROID_ENABLED)
    events->addDescriptor(new BLE2902());
#endif
}
static void complete(){
    if(take.n<20){fail("Too short");take.finish();state();return;}
    take.state=RECOGNIZING;
    state();
    if(pc){
        char line[100];
        snprintf(line,sizeof line,"E,PC,%u,%u,%d,%d,%u\n",token,take.first,take.n,take.samples[take.n-1].t,take.checksum);
        send(line);
        take.finish(); state();
    } else schedule(CLASSIFY);
}
static void command(Command cmd){
    char *ctx=nullptr;
    char *op=strtok_r(cmd.text,",\r\n",&ctx);
    if(!op) return;
    if(!strcmp(op,"STATUS")){state();return;}
    if(busy){fail("Busy");return;}
    if(!strcmp(op,"CANCEL")){take.reset(false);state();return;}
    if(!strcmp(op,"STOP") && take.state==CAPTURING && !take.automatic){complete();return;}
    if(take.state!=IDLE){fail("Stop current session");return;}
    if(!strcmp(op,"TEST")){schedule(TEST);return;}
    if(!cmd.ble && !strcmp(op,"PROBE")){
        probing=true; wireless=pc=false; token=0;
        take.reset(false); take.begin(); state(); return;
    }
    if(!strcmp(op,"CAL")){
        Calibration c{};
        for(int j=0;j<10;j++){
            char* p=strtok_r(nullptr,",\r\n",&ctx);
            if(!p){fail("Invalid calibration");return;}
            (j<5?c.open[j]:c.closed[j-5])=atof(p)/1e6;
        }
        if(!valid(c)){fail("Invalid calibration");return;}
        if(calibrated && !memcmp(&cal,&c,sizeof c)){send("E,CAL,OK\n");return;}
        cal=c; calibrated=false; schedule(PERSIST); return;
    }
    if(!strcmp(op,"START") || !strcmp(op,"AUTO")){
        probing=false;
        if(!calibrated){fail("Calibrate first");return;}
        char* id=strtok_r(nullptr,",\r\n",&ctx);
        token=id?strtoul(id,nullptr,10):token+1;
        char* mode=strtok_r(nullptr,",\r\n",&ctx);
        pc=mode && !strcmp(mode,"PC");
        wireless=cmd.ble;
        take.reset(!strcmp(op,"AUTO"));
        if(!take.automatic) take.begin();
        state(); return;
    }
    fail("Unknown command");
}
static void poll(){
    Reply reply;
    if(xQueueReceive(replies,&reply,0)){
        busy=0;
        if(reply.job==PERSIST){
            calibrated=reply.ok;
            if(calibrated) send("E,CAL,OK\n"); else fail("NVS write failed");
        } else {
            if(reply.line[0]) send(reply.line); else fail("Invalid capture");
            if(reply.job==CLASSIFY){take.finish();state();}
        }
    }
    if(!busy && take.state!=IDLE && (wireless?!g_bleConnected:!Serial)) take.reset(false);
    Command cmd;
    if(xQueueReceive(commands,&cmd,0)) command(cmd);
    static Command serial{};
    static size_t n=0;
    while(Serial.available()>0){
        char c=Serial.read();
        if(!n && (c=='i'||c=='I')){printInfo();continue;}
        if(c=='\n'||c=='\r'){
            serial.text[n]=0;
            if(n) command(serial);
            n=0;
        } else if(n<sizeof(serial.text)-1) serial.text[n++]=c;
    }
}
static void sample(uint32_t seq,uint32_t ms,const int32_t* a,int32_t thumb,const float* acc,const float* q,uint16_t flags){
    if(busy || take.state==IDLE) return;
    if(flags&23){fail("Sensor fault");take.reset(false);state();return;}
    Frame f{int32_t(ms),{thumb,a[1],a[0],a[2],a[3]},{},{}};
    for(int j=0;j<3;j++) f.a[j]=lroundf(acc[j]*1000);
    for(int j=0;j<4;j++) f.q[j]=wireless?lround(double(q[j])*1e5):int32_t(nearbyint(double(q[j])*1e4))*10;
    auto old=take.state;
    if(!take.tick(f,seq,cal)){fail("Capture too long");take.finish();}
    if(take.state==RECOGNIZING) complete();
    else if(old!=take.state) state();
}
} // edge
