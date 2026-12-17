#pragma once
#include "driver.hpp"
namespace walk::annulus {
struct Thermometer {
    Library nv;
    int (*read)(void*,int,unsigned*)=nullptr;
    int (*shutdown)()=nullptr;
    void* device=nullptr;
    bool initialized=false;
    int target=0,maximum=0,peak=0,low=100,high=0;
    double last=0,next=0,slow=0,active=0,elapsed=0;
    Thermometer()=default;
    Thermometer(const Thermometer&)=delete;
    Thermometer& operator=(const Thermometer&)=delete;
    ~Thermometer(){if(initialized)shutdown();}
    unsigned sample(){
        unsigned t=0;
        need(read(device,0,&t)==0&&0<t&&t<120,"cannot read board temperature");
        peak=std::max(peak,int(t));return t;
    }
    void setup(Device& g,int degrees,int& duty){
        if(!degrees)return;
#ifdef _WIN32
        nv.h=LoadLibraryExW(L"nvml.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
        need(nv.h!=nullptr,"NVML not installed");
#else
        need(nv.open("libnvidia-ml.so.1"),"NVML not installed");
#endif
        auto pci=g.d.drv.get<int(*)(char*,int,int)>("cuDeviceGetPCIBusId");
        auto init=nv.get<int(*)()>("nvmlInit_v2");
        shutdown=nv.get<int(*)()>("nvmlShutdown");
        auto handle=nv.get<int(*)(const char*,void**)>("nvmlDeviceGetHandleByPciBusId_v2");
        read=nv.get<int(*)(void*,int,unsigned*)>("nvmlDeviceGetTemperature");
        need(init()==0,"NVML initialization failed");
        initialized=true;
        char bus[64]{};
        need(!pci(bus,sizeof(bus),g.id)&&!handle(bus,&device),"cannot identify GPU for telemetry");
        target=degrees;maximum=duty;
        duty=std::min(40,duty);
        low=high=duty;
        slow=sample();last=now();next=last+8;
        std::cerr<<"thermal_target="<<target<<" max_duty="<<maximum<<" initial_C="<<slow<<"\n";
    }
    void adjust(double stamp,int& duty){
        if(!target||stamp<last+.75)return;
        int t=int(sample());
        double dt=stamp-last;last=stamp;
        slow+=std::min(1.,dt/5.)*(t-slow);
        if(t>=target+3){
            duty=std::max(1,duty-6);
            next=stamp+10;
            while(t>=target+3){
                std::this_thread::sleep_for(std::chrono::milliseconds(800));
                t=int(sample());
            }
        }else if(stamp>=next){
            if(slow>target+.65||t>=target+2)duty=std::max(1,duty-2);
            else if(slow<target-.7&&t<=target)duty=std::min(duty+(slow<target-4?2:1),maximum);
            next=stamp+7;
        }
        high=std::max(high,duty);low=std::min(low,duty);
    }
};
}
