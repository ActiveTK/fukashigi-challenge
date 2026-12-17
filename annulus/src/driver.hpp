#pragma once
#include "links.hpp"
#include <filesystem>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace walk {
using ptr=u64;
static_assert(sizeof(void*)==8);
struct Library {
#ifdef _WIN32
    HMODULE h{};
    bool open(const string& path) {
        if(std::filesystem::path(path).is_absolute())
            h=LoadLibraryExA(path.c_str(),nullptr,LOAD_WITH_ALTERED_SEARCH_PATH);
        else h=LoadLibraryA(path.c_str());
        return h!=nullptr;
    }
    void* sym(const char* name) {return reinterpret_cast<void*>(GetProcAddress(h,name));}
    ~Library(){if(h)FreeLibrary(h);}
#else
    void* h{};
    bool open(const string& path) {h=dlopen(path.c_str(),RTLD_NOW|RTLD_LOCAL);return h!=nullptr;}
    void* sym(const char* name) {return dlsym(h,name);}
    ~Library(){if(h)dlclose(h);}
#endif
    template<class F> F get(const char* name){
        auto x=sym(name); if(!x)throw std::runtime_error(string("missing library symbol ")+name);
        return reinterpret_cast<F>(x);
    }
};
struct Cuda {
    Library drv,nv;
#define CU(name,...) int (*name)(__VA_ARGS__) = nullptr
    CU(cuInit,unsigned);
    CU(cuDeviceGetCount,int*);
    CU(cuDeviceGet,int*,int);
    CU(cuDeviceGetAttribute,int*,int,int);
    CU(cuDevicePrimaryCtxRetain,void**,int);
    CU(cuDevicePrimaryCtxRelease_v2,int);
    CU(cuCtxSetCurrent,void*);
    CU(cuMemGetInfo_v2,size_t*,size_t*);
    CU(cuDeviceCanAccessPeer,int*,int,int);
    CU(cuCtxEnablePeerAccess,void*,unsigned);
    CU(cuCtxSynchronize);
    CU(cuMemAlloc_v2,ptr*,size_t);
    CU(cuMemFree_v2,ptr);
    CU(cuMemHostAlloc,void**,size_t,unsigned);
    CU(cuMemHostGetDevicePointer_v2,ptr*,void*,unsigned);
    CU(cuMemFreeHost,void*);
    CU(cuMemcpyHtoD_v2,ptr,const void*,size_t);
    CU(cuMemcpyDtoH_v2,void*,ptr,size_t);
    CU(cuMemsetD8Raw,ptr,unsigned char,size_t);
    CU(cuModuleLoadData,void**,const void*);
    CU(cuModuleGetFunction,void**,void*,const char*);
    CU(cuModuleUnload,void*);
    CU(cuLaunchKernelRaw,void*,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void*,void**,void**);
    CU(cuGraphCreate,void**,unsigned);
    CU(cuGraphAddKernelNode,void**,void*,void* const*,size_t,const void*);
    CU(cuGraphAddMemsetNode,void**,void*,void* const*,size_t,const void*,void*);
    CU(cuGraphInstantiateWithFlags,void**,void*,unsigned long long);
    CU(cuGraphLaunch,void*,void*);
    CU(cuGraphExecDestroy,void*);
    CU(cuGraphDestroy,void*);
    CU(cuCtxGetCurrent,void**);
    struct KernelNode {void* func;unsigned gx,gy,gz,bx,by,bz,shared;void** params;void** extra;};
    struct MemsetNode {ptr dst;size_t pitch;unsigned value,elementSize;size_t width,height;};
    void* graph=nullptr;
    void* tail=nullptr;
    u64 nodes=0;
    int cuLaunchKernel(void* f,unsigned gx,unsigned gy,unsigned gz,unsigned bx,unsigned by,unsigned bz,
                       unsigned shared,void* stream,void** params,void** extra){
        if(!graph)return cuLaunchKernelRaw(f,gx,gy,gz,bx,by,bz,shared,stream,params,extra);
        KernelNode k{f,gx,gy,gz,bx,by,bz,shared,params,extra};
        void* node=nullptr;
        int rc=cuGraphAddKernelNode(&node,graph,&tail,tail?1:0,&k);
        tail=node;++nodes;return rc;
    }
    int cuMemsetD8_v2(ptr dst,unsigned char value,size_t bytes){
        if(!graph)return cuMemsetD8Raw(dst,value,bytes);
        MemsetNode m{dst,0,value,1,bytes,1};
        void* ctx=nullptr;cuCtxGetCurrent(&ctx);
        void* node=nullptr;
        int rc=cuGraphAddMemsetNode(&node,graph,&tail,tail?1:0,&m,ctx);
        tail=node;++nodes;return rc;
    }
    void record(){check(cuGraphCreate(&graph,0));tail=nullptr;nodes=0;}
    void* finish(){
        void* exec=nullptr;
        check(cuGraphInstantiateWithFlags(&exec,graph,0));
        check(cuGraphDestroy(graph));graph=nullptr;tail=nullptr;
        return exec;
    }
    CU(cuGetErrorString,int,const char**);
    CU(nvrtcCreateProgram,void**,const char*,const char*,int,const char* const*,const char* const*);
    CU(nvrtcCompileProgram,void*,int,const char* const*);
    CU(nvrtcGetPTXSize,void*,size_t*);
    CU(nvrtcGetPTX,void*,char*);
    CU(nvrtcGetProgramLogSize,void*,size_t*);
    CU(nvrtcGetProgramLog,void*,char*);
    CU(nvrtcGetNumSupportedArchs,int*);
    CU(nvrtcGetSupportedArchs,int*);
    CU(nvrtcDestroyProgram,void**);
#undef CU
    int count=0;
    explicit Cuda(const string& path){
#ifdef _WIN32
        need(drv.open("nvcuda.dll"),"NVIDIA driver not found");
        vector<string> names={"nvrtc64_130_0.dll","nvrtc64_120_0.dll","nvrtc64_112_0.dll"};
        if(auto u=std::getenv("LOCALAPPDATA")){
            auto root=std::filesystem::path(u)/"Programs"/"Python";
            if(std::filesystem::is_directory(root))for(auto& d:std::filesystem::directory_iterator(root)) {
                auto dir=d.path()/"Lib"/"site-packages";
                for(string sub:{"torch/lib","nvidia/cuda_nvrtc/bin","nvidia/cu13/bin"})
                    for(string nm:{"nvrtc64_130_0.dll","nvrtc64_120_0.dll","nvrtc64_112_0.dll"})
                        names.push_back((dir/sub/nm).string());
            }
        }
#else
        need(drv.open("libcuda.so.1"),"NVIDIA driver not found");
        vector<string> names={"libnvrtc.so","libnvrtc.so.13","libnvrtc.so.12","libnvrtc.so.11.2"};
#endif
        if(!path.empty())names={path};
        for(auto& s:names)if(nv.open(s)){
#ifdef _WIN32
            std::array<char,32768> loc{};
            if(GetModuleFileNameA(nv.h,loc.data(),DWORD(loc.size())))
                SetDllDirectoryA(std::filesystem::path(loc.data()).parent_path().string().c_str());
#endif
            break;
        }
        need(nv.h!=nullptr,"NVRTC not found. Specify --nvrtc ABSOLUTE_PATH");
#define D(name) name=drv.get<decltype(name)>(#name)
        D(cuInit);D(cuDeviceGetCount);D(cuDeviceGet);D(cuDeviceGetAttribute);
        D(cuDevicePrimaryCtxRetain);D(cuDevicePrimaryCtxRelease_v2);D(cuCtxSetCurrent);
        D(cuMemGetInfo_v2);D(cuDeviceCanAccessPeer);D(cuCtxEnablePeerAccess);D(cuCtxSynchronize);
        D(cuMemAlloc_v2);D(cuMemFree_v2);D(cuMemHostAlloc);D(cuMemHostGetDevicePointer_v2);
        D(cuMemFreeHost);D(cuMemcpyHtoD_v2);D(cuMemcpyDtoH_v2);
        D(cuModuleLoadData);D(cuModuleGetFunction);D(cuModuleUnload);D(cuGetErrorString);
        cuMemsetD8Raw=drv.get<decltype(cuMemsetD8Raw)>("cuMemsetD8_v2");
        cuLaunchKernelRaw=drv.get<decltype(cuLaunchKernelRaw)>("cuLaunchKernel");
        D(cuGraphCreate);D(cuGraphAddKernelNode);D(cuGraphAddMemsetNode);D(cuGraphInstantiateWithFlags);
        D(cuGraphLaunch);D(cuGraphExecDestroy);D(cuGraphDestroy);D(cuCtxGetCurrent);
#undef D
#define D(name) name=nv.get<decltype(name)>(#name)
        D(nvrtcCreateProgram);D(nvrtcCompileProgram);D(nvrtcGetPTXSize);D(nvrtcGetPTX);
        D(nvrtcGetProgramLogSize);D(nvrtcGetProgramLog);D(nvrtcDestroyProgram);
        D(nvrtcGetNumSupportedArchs);D(nvrtcGetSupportedArchs);
#undef D
        check(cuInit(0));check(cuDeviceGetCount(&count));
    }
    void check(int err) const{
        if(err){
            const char* s=nullptr;cuGetErrorString(err,&s);
            throw std::runtime_error("CUDA "+std::to_string(err)+" "+(s?s:"unknown error"));
        }
    }
    int attr(int dev,int key){int v=0;check(cuDeviceGetAttribute(&v,key,dev));return v;}
    vector<char> compile(const string& file,int arch,int bits,bool fold=false,bool half=false,bool local=false,
                         bool prune=false,int armRows=0,const string& extra="",int slabWidth=0) {
        std::ifstream in(file,std::ios::binary);
        need(bool(in),"cannot open "+file+" (set --kernel)");
        string code((std::istreambuf_iterator<char>(in)),std::istreambuf_iterator<char>());
        auto include=[&](const char* name) {
            auto path=std::filesystem::path(file).parent_path()/name;
            std::ifstream more(path,std::ios::binary);
            need(bool(more),"cannot open "+path.string());
            code+="\n";
            code.append(std::istreambuf_iterator<char>(more),std::istreambuf_iterator<char>());
        };
        if(fold)include("fold.cuh");
        if(half)include("join.cuh");
        if(armRows){
            include("arm_core.cuh");
            include("arm_kernel.cuh");
            include("panel_kernel.cuh");
            code+="\n"+extra;
            code="#define ARM_HEIGHT "+std::to_string(armRows)+"\n"+code;
            if(slabWidth)code="#define PANEL_SLAB "+std::to_string(slabWidth)+"\n"+code;
        }
        if(prune){
            string prefix="#define CUT_ROWS 1\n__constant__ unsigned cut[16][16]={";
            for(auto& row:depthCounts.limit){
                prefix+="{";
                for(u32 n:row)prefix+=std::to_string(n)+",";
                prefix+="},";
            }
            code=prefix+"};\n"+code;
        }
        if(auto dump=std::getenv("ANNULUS_DUMP"))std::ofstream(string(dump)+".cu",std::ios::binary)<<code;
        void* prog=nullptr;
        need(!nvrtcCreateProgram(&prog,code.c_str(),"kernel.cu",0,nullptr,nullptr),"NVRTC create failed");
        int n=0;
        need(!nvrtcGetNumSupportedArchs(&n)&&n>0,"cannot read NVRTC architecture list");
        vector<int> cc(n); need(!nvrtcGetSupportedArchs(cc.data()),"cannot read NVRTC architectures");
        int target=0;for(int a:cc)if(a<=arch)target=std::max(a,target);
        need(target>=60,"NVRTC or device architecture is unsupported");
        string ar="--gpu-architecture=compute_"+std::to_string(target);
        string fmt="-DBITS="+std::to_string(bits);
        const char* args[]={"--std=c++17",ar.c_str(),fmt.c_str(),local?"-DLOCAL_STORE=1":"-DLOCAL_STORE=0"};
        int rc=nvrtcCompileProgram(prog,4,args);
        size_t bytes=0;
        nvrtcGetProgramLogSize(prog,&bytes);
        if(bytes>1){vector<char> log(bytes);nvrtcGetProgramLog(prog,log.data());std::cerr<<log.data();}
        need(!rc && !nvrtcGetPTXSize(prog,&bytes),"NVRTC compilation failed");
        vector<char> ptx(bytes);
        need(!nvrtcGetPTX(prog,ptx.data()),"NVRTC output failed");nvrtcDestroyProgram(&prog);
        if(auto dump=std::getenv("ANNULUS_DUMP")){
            std::ofstream(string(dump)+".ptx",std::ios::binary).write(ptx.data(),std::streamsize(ptx.size()));
            std::ofstream(string(dump)+".arg")<<args[0]<<" "<<args[1]<<" "<<args[2]<<" "<<args[3]<<"\n";
        }
        return ptx;
    }
};
struct Prof {
    bool on=std::getenv("ANNULUS_PROF")!=nullptr;
    double t[24]{},last=0;
    u64 n[24]{};
    int phase=0;
    Cuda* d=nullptr;
    static double clock(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
    void tick(int k){
        if(!on||d->graph)return;
        ++n[k];
        d->check(d->cuCtxSynchronize());
        double x=clock();t[k]+=x-last;last=x;
    }
    void report(std::ostream& o){
        if(!on)return;
        static const char* name[24]={"turn-warp0","turn-warp1","turn-warp2","turn-warp3","turn-warp4","turn-warp5",
            "col-warp0","col-warp1","col-warp2","col-warp3","col-warp4","col-warp5","input","product","copy","clear",
            "step","retain","join","host","graph","","",""};
        o<<"prof";
        for(int k=0;k<21;k++)if(n[k]){o<<" "<<name[k]<<" "<<n[k]<<"/"<<t[k];t[k]=0;n[k]=0;}
        o<<"\n";
    }
};
inline Prof prof;
struct Device {
    Cuda& d;
    int id,arch;
    void* ctx=nullptr;
    void* module=nullptr;
    void* step=nullptr;
    void* load=nullptr;
    void* save=nullptr;
    void* take=nullptr;
    void* seed=nullptr;
    void* digest=nullptr;
    u64 budget,used=0,peak=0;
    Device(Cuda& driver,int i,u64 max):d(driver),budget(max) {
        d.check(d.cuDeviceGet(&id,i)); d.check(d.cuDevicePrimaryCtxRetain(&ctx,id));
        select();
        arch=10*d.attr(id,75)+d.attr(id,76);
    }
    void select(){d.check(d.cuCtxSetCurrent(ctx));}
    void setup(const vector<char>& ptx){
        select();
        d.check(d.cuModuleLoadData(&module,ptx.data()));
        d.check(d.cuModuleGetFunction(&step,module,"advance"));
        d.check(d.cuModuleGetFunction(&load,module,"unpack"));
        d.check(d.cuModuleGetFunction(&save,module,"pack"));
        d.check(d.cuModuleGetFunction(&take,module,"answer"));
        d.check(d.cuModuleGetFunction(&seed,module,"seed"));
        d.check(d.cuModuleGetFunction(&digest,module,"digest"));
        size_t free=0,total=0;
        d.check(d.cuMemGetInfo_v2(&free,&total));
        budget=std::min<u64>(budget,free>256ull<<20?free-(256ull<<20):0);
    }
    void sync(){d.check(d.cuCtxSynchronize());}
    template<class... Args> void launch(void* fn,u32 blocks,u32 threads,Args... args){
        void* param[]={reinterpret_cast<void*>(&args)...};
        d.check(d.cuLaunchKernel(fn,blocks,1,1,threads,1,1,0,nullptr,param,nullptr));
    }
    template<class T> void launch2(void* fn,u32 nx,u32 ny,u32 threads,T arg){
        void* param[]={reinterpret_cast<void*>(&arg)};
        d.check(d.cuLaunchKernel(fn,nx,ny,1,threads,1,1,0,nullptr,param,nullptr));
    }
    ~Device() {
        if(ctx){ d.cuCtxSetCurrent(ctx); if(module)d.cuModuleUnload(module);d.cuDevicePrimaryCtxRelease_v2(id); }
    }
};
struct Buffer {
    Device& dev;
    ptr x=0;
    size_t n=0;
    explicit Buffer(Device& g):dev(g){}
    Buffer(Device& g,size_t bytes):dev(g){resize(bytes);}
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    void release(){if(x){dev.d.cuMemFree_v2(x);dev.used-=n;x=0;n=0;}}
    void resize(size_t bytes) {
        if(bytes<=n)return;
        release();
        need(bytes<=dev.budget-dev.used,"VRAM budget exceeded: need "+std::to_string(dev.used+bytes)+" bytes, budget "+std::to_string(dev.budget));
        dev.d.check(dev.d.cuMemAlloc_v2(&x,bytes));
        n=bytes;dev.used+=n;dev.peak=std::max(dev.peak,dev.used);
    }
    void zero(){if(n)dev.d.check(dev.d.cuMemsetD8_v2(x,0,n));}
    void put(const void* a,size_t bytes) {
        resize(bytes);
        if(bytes)dev.d.check(dev.d.cuMemcpyHtoD_v2(x,a,bytes));
    }
    template<class T> void put(const vector<T>& a){put(a.data(),a.size()*sizeof(T));}
    template<class T> void set(size_t index,T v){
        need((index+1)*sizeof(T)<=n,"device write out of bounds");
        dev.d.check(dev.d.cuMemcpyHtoD_v2(x+index*sizeof(T),&v,sizeof(T)));
    }
    template<class T> vector<T> get(size_t count) {
        vector<T> out(count);
        need(sizeof(T)*count<=n,"device read out of bounds");
        dev.d.check(dev.d.cuMemcpyDtoH_v2(out.data(),x,sizeof(T)*count));
        return out;
    }
    ~Buffer(){release();}
};
}
