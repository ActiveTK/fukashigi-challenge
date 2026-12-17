#pragma once
#include "arm_tiles.hpp"
#include <map>
namespace walk {
struct WarpTask {u32 id,begin;};
struct WarpLaunch {u32 base,count,kind,rowBase=0;};
struct WarpWork {
    ptr x,y,task,rows,group;
    u32 begin,groups,pitch;
    FusionRing op;
};
static_assert(sizeof(WarpWork)==96);
struct WarpProgram {
    u32 vectorBins=0;
    Bundle code;
    ArmTiles tiles;
    vector<WarpTask> tasks;
    vector<u32> rows;
    bool relative=false;
    bool grouped=false;
    bool paired=false;
    bool narrow=false;
    bool compact=false;
    vector<u32> latest;
    u64 encoded=0,taskCount=0;
    u32 largest=0;
    u32 shift=10;
    u32 low()const{return (1u<<shift)-1;}
    u32 reach()const{return 1u<<(32-shift);}
    u32 window()const{return 1u<<(2*shift);}
    WarpTask get(const WarpLaunch& launch,u32 i)const{
        if(!compact)return tasks.at(launch.base+i);
        u32 j=launch.base+3*(i>>4);
        u32 k=rows.at(j+2)+2*(i&15);
        return {rows.at(j)+rows.at(k),rows.at(j+1)+rows.at(k+1)};
    }
    void commit(vector<WarpLaunch>& list,u32 first,u32 kind,u32 rowBase){
        u32 count=u32(tasks.size())-first;
        if(!count)return;
        taskCount+=count;
        largest=std::max(largest,count);
        if(!compact){
            list.push_back({first,count,kind,rowBase});
            return;
        }
        auto base=u32(rows.size());
        list.push_back({base,count,kind,rowBase});
        if(latest.empty())latest.assign(1u<<18,absent);
        need(rows.size()+35ull*((count+15ull)/16)<absent,"arm translation table overflow");
        rows.resize(rows.size()+3*((count+15ull)/16));
        u32 j=base;
        for(u32 i=0;i<count;i+=16,j+=3){
            u32 d[32]{};
            auto a=tasks[first+i];
            u32 hash=123456789u;
            for(u32 k=1;k<std::min(16u,count-i);k++){
                auto b=tasks[first+i+k];
                d[2*k]=b.id-a.id;d[2*k+1]=b.begin-a.begin;
                hash=(hash^d[2*k])*16777619u;
                hash=(hash^d[2*k+1])*16777619u;
            }
            auto& slot=latest[hash>>14];
            if(slot==absent||!std::equal(d,d+32,rows.data()+slot)){
                slot=u32(rows.size());
                rows.insert(rows.end(),d,d+32);
            }
            rows[j]=a.id;rows[j+1]=a.begin;rows[j+2]=slot;
        }
        encoded+=rows.size()-base;
        tasks.resize(first);
    }
    u64 taskBytes()const{return tasks.size()*sizeof(WarpTask)+4*encoded;}
    u64 rowBytes()const{return 4*(rows.size()-encoded);}
    vector<u32> recent;
    u64 rawRows=0;
    vector<WarpLaunch> seq[8][2];
    u64 ops=0,access=0;
    u32 kind(const ArmShape& s)const{
        if(!vectorBins)return s.n<=32?0:(s.n<=56?1:(s.n<=88?2:3));
        return s.n<=16?0:s.n<=32?1:s.n<=48?2:s.n<=64?3:s.n<=88?4:5;
    }
    void pattern(const ArmShape& q,const u32* r,u32 rowBase){
        if(recent.empty())recent.assign(1u<<16,absent);
        auto n=q.n,m=q.main;
        u32 x=m?*std::min_element(r,r+m):0,y=m<n?*std::min_element(r+m,r+n):0;
        need(x<reach()&&y<reach(),"relative arm address overflow");
        auto delta=[&](u32 i){return r[i]-(i<m?x:y);};
        u32 h=0x9747b28cu^q.id;
        for(u32 i=0;i<n;i++)h=(h^delta(i))*16777619u;
        auto& pos=recent[h>>16];
        bool hit=pos!=absent&&pos>=rowBase&&rows[pos]==q.id;
        if(hit)for(u32 i=0;i<n;++i)if(rows[pos+1+i]!=delta(i)){hit=false;break;}
        if(!hit){
            need(rows.size()+1+n<absent,"relative arm table too long");
            pos=u32(rows.size());
            rows.push_back(q.id);
            for(u32 i=0;i<n;++i)rows.push_back(delta(i));
        }
        auto ref=pos-rowBase;
        need(ref<window(),"relative sweep dictionary overflow");
        tasks.push_back({(x<<shift)|(ref&low()),(y<<shift)|(ref>>shift)});
    }
    void append(const Arm& arm,int i,int len,bool finish=false,bool reverse=false,
                const vector<u32>* rank=nullptr){
        if(relative&&rank){
            need(arm.size<=reach()&&arm.total-arm.size<=reach(),"sweep origin too large");
            tiles.visit(code,arm,i,len,finish,reverse,[&](auto set,auto groups,int end){
                for(u32 k=0;k<6;++k){
                    auto first=u32(tasks.size()),base=u32(rows.size());
                    auto submit=[&](){
                        commit(seq[arm.a][!arm.odd],first,k,base);
                        first=u32(tasks.size());base=u32(rows.size());
                    };
                    for(int f=0;f<=end;++f)if(set[f])for(auto& s:*set[f]){
                        auto& q=code.shapes[s.id];
                        if(kind(q)!=k)continue;
                        auto copies=u64(s.mult)*groups[f].size();
                        rawRows+=q.n*copies;
                        ops+=q.ops.size()*copies;
                        need(copies+tasks.size()<absent,"too many arm tasks");
                        if(rows.size()-base>=window())submit();
                        pattern(q,s.rows.data(),base);
                        auto term=tasks.back();tasks.pop_back();
                        for(auto pos:groups[f]){
                            auto x=term.id+(pos.x<<shift),y=term.begin+(pos.y<<shift);
                            for(u32 t=0;t<s.mult;++t)tasks.push_back({x+(t<<shift),y+(t<<shift)});
                        }
                    }
                    submit();
                }
            });
            return;
        }
        code.build(arm,i,len,finish,reverse,rank);
        for(u32 k=0;k<6;k++){
            auto first=u32(tasks.size()),base=u32(rows.size());
            auto submit=[&](){
                commit(seq[arm.a][!arm.odd],first,k,base);
                first=u32(tasks.size());
                if(relative)base=u32(rows.size());
            };
            if(!relative)base=0;
            for(auto& q:code.shapes)if(kind(q)==k&&!q.rows.empty()){
                Formula cost(q);
                access+=(cost.loads+cost.stores)*(q.rows.size()/q.n);
                ops+=q.ops.size()*(q.rows.size()/q.n);
                rawRows+=q.rows.size();
                if(relative){
                    for(u32 j=0;j<q.rows.size();j+=q.n){
                        if(rows.size()-base>=window())submit();
                        pattern(q,q.rows.data()+j,base);
                    }
                }else{
                    for(u32 j=0;j<q.rows.size();j+=q.n)tasks.push_back({q.id,u32(rows.size())+j});
                    rows.insert(rows.end(),q.rows.begin(),q.rows.end());
                }
                q.rows.clear();
            }
            submit();
        }
    }
    WarpProgram()=default;
    WarpProgram(const Arm& a,int step){
        int p=a.n-1,t=(p+step-1)/step;
        rows.reserve(u64(t)*a.total);
        for(int i=0;i<t;i++)append(a,(p*i)/t,(p*(i+1))/t-(p*i)/t);
    }
    WarpProgram(const Arms& t,int step,const ProgramSize& z){
        rows.reserve(z.ids);
        tasks.reserve(z.components);
        arm_ranges(t,step,[&](const Arm& a,int i,int n){append(a,i,n);});
        need(rows.size()==z.ids && tasks.size()==z.components && ops==z.ops,"specialization size");
    }
    bool used(u32 k)const{
        for(auto& s:code.shapes)if(kind(s)==k)return true;
        return false;
    }
    string source()const{
        std::ostringstream out;
        out<<R"(
struct WarpTask {U id,begin;};
struct WarpWork {
    V *x,*y;
    const WarpTask* task;
    const U* rows;
    const U* group;
    U begin,groups,pitch;
    FusionRing op;
};
)";
        if(paired||vectorBins)out<<R"(
struct PairArithmetic {
    FusionRing op;
    U mod,threshold;
    __device__ __forceinline__ U get(const V* x)const{
#if BITS==8
        return __byte_perm(*reinterpret_cast<const H*>(x),0,0x4140);
#else
        return *reinterpret_cast<const U*>(x);
#endif
    }
    __device__ __forceinline__ void put(V* x,U t)const{
#if BITS==8
        *reinterpret_cast<H*>(x)=__byte_perm(t,0,0x4420);
#else
        *reinterpret_cast<U*>(x)=t;
#endif
    }
    __device__ __forceinline__ U add(U x,U y)const{
#if BITS>9
        return (x+y)-__vsetgeu2(x,mod-y)*op.p;
#else
        U t=x+y;
        U bits=((t+threshold)>>15)&0x10001u;
        return t-bits*op.p;
#endif
    }
    __device__ __forceinline__ U sub(U x,U y)const{
#if BITS>9
        return (x-y)+__vsetltu2(x,y)*op.p;
#else
        U t=x-y;
        U bits=((t+0x80008000u)>>15)&0x10001u;
        return t+mod-bits*op.p;
#endif
    }
    __device__ __forceinline__ U sign(U x,bool neg)const{return neg?sub(0,x):x;}
    __device__ __forceinline__ U t(U x,U a)const{
        return op.t(x&65535,a)|(op.t(x>>16,a)<<16);
    }
    __device__ __forceinline__ U u(U x,U a)const{
        return op.u(x&65535,a)|(op.u(x>>16,a)<<16);
    }
};
)";
        vector<string> calls(code.shapes.size());
        if(code.shapes.size()>=32){
            out<<"struct ShapeWork {U pitch;FusionRing op;};\n";
            std::map<string,u32> functions;
            for(auto& q:code.shapes)if(q.n>=6){
                Formula math(q);
                const bool vectorized=paired||kind(q)<vectorBins;
                u32 count=0,slots[8]={};
                std::ostringstream body,args;
                body<<"(V* x,V* y,const U* __restrict__ list,U pitch,U p";
                args<<"(x,y,list,f.pitch,f.op.p";
                for(u32 i=0;i<math.nodes.size();++i)if(math.used[i]){
                    auto& v=math.nodes[i];
                    if(v.kind!=Formula::T&&v.kind!=Formula::U)continue;
                    need(v.b<8,"arm coefficient out of range");
                    if(!slots[v.b]){
                        if(!count){body<<",U recip";args<<",f.op.recip";}
                        body<<",U inv"<<count;
                        args<<",f.op.inv["<<v.b<<"]";
                        slots[v.b]=++count;
                    }
                    v.b=slots[v.b]-1;
                }
                body<<"){\nShapeWork f{}; f.pitch=pitch; f.op.p=p;\n";
                if(count)body<<"f.op.recip=recip;\n";
                for(u32 i=0;i<count;++i)body<<"f.op.inv["<<i<<"]=inv"<<i<<";\n";
                if(vectorized)body<<"U pp=0x10001u*p;PairArithmetic pair{f.op,pp,0x80008000u-pp};\n";
                math.emit(body,q.main,vectorized);
                body<<"}\n";
                auto [it,fresh]=functions.emplace(body.str(),q.id);
                string name="arm_shape"+std::to_string(it->second);
                if(fresh)out<<"__device__ __noinline__ void "<<name<<it->first;
                calls[q.id]=name+args.str()+");\n";
            }
        }
        for(u32 k=0;k<6;k++){
            if(!used(k))continue;
            out<<"extern \"C\" __global__ void warp"<<k<<"(GRID_ARGS WarpWork f,U count){\n";
            out<<"    U slot=blockIdx.x*(blockDim.x>>5)+(threadIdx.x>>5);\n";
            if(narrow)out<<"    if(f.pitch<32)slot=slot*32+(threadIdx.x&31);\n";
            out<<R"(
    U index=slot/f.groups;
    if(index>=count)return;
)";
            if(compact)out<<R"(
    const U* table=reinterpret_cast<const U*>(f.task);
    U j=f.begin+3*(index>>4);
    U z=table[j+2]+2*(index&15);
    const WarpTask q={table[j]+table[z],table[j+1]+table[z+1]};
)";
            else out<<"    const WarpTask q=f.task[f.begin+index];\n";
            out<<R"(
    V* x=f.x;
    V* y=f.y;
)";
            if(grouped)out<<R"(
    if(f.group){
        auto a=f.group+blockIdx.z*4;
        x=(a[0]>>31?f.y:f.x)+L(a[0]&0x7fffffffu)*f.pitch;
        y+=L(a[2])*f.pitch;
    }
)";
            if(narrow)out<<"    U column=slot-index*f.groups; if(f.pitch>=32)column=column*32+(threadIdx.x&31);\n";
            else out<<"    U column=(slot-index*f.groups)*32+(threadIdx.x&31);\n";
            if(paired||k<vectorBins)out<<R"(
    column*=2;
    if(column>=f.pitch)return;
    U pp=0x10001u*f.op.p;
    PairArithmetic pair{f.op,pp,0x80008000u-pp};
)";
            out<<"    x+=column;y+=column;\n";
            if(relative)out<<"\n    x+=L(q.id>>"<<shift<<")*f.pitch;\n    y+=L(q.begin>>"<<shift<<")*f.pitch;\n"
                <<"    const U* __restrict__ list=f.rows+(q.id&"<<low()<<")+((q.begin&"<<low()<<")<<"<<shift<<")+1;\n"
                <<"    switch(list[-1]){\n";
            else out<<"    const U* __restrict__ list=f.rows+q.begin;\n    switch(q.id){\n";
            for(auto& q:code.shapes)if(kind(q)==k){
                out<<"case "<<q.id<<":{\n";
                if(calls[q.id].empty())Formula(q).emit(out,q.main,paired||k<vectorBins);
                else out<<calls[q.id];
                out<<"return;}\n";
            }
            out<<"}}\n";
        }
        return out.str();
    }
};
struct WarpCode {
    Device& g;
    const WarpProgram& p;
    Buffer tasks,ids;
    void* kernel[6]{};
    WarpCode(Device& dev,const WarpProgram& pr):g(dev),p(pr),tasks(g),ids(g){
        tasks.put(p.tasks);ids.put(p.rows);
        for(int k=0;k<6;k++)if(p.used(k))
            g.d.check(g.d.cuModuleGetFunction(&kernel[k],g.module,("warp"+std::to_string(k)).c_str()));
    }
    void execute(const vector<WarpLaunch>& seq,ptr x,u32 pitch,const FusionRing& op,u32 threads=128,
                 ptr selected=0,ptr blocked=0,ptr group=0,u32 copies=1){
        need(!group||p.grouped,"unexpected packed sweep");
        for(auto& task:seq){
            need(u64(task.count)*(pitch/32)<0x7fffffffu,"specialized grid too large");
            bool vectorized=p.paired||task.kind<p.vectorBins;
            if(vectorized)need(!(pitch&1) && (!p.vectorBins||((x|blocked)&3)==0),"unaligned sweep columns");
            u32 groups=vectorized?(pitch+63)/64:pitch/32;
            if(pitch<32){
                need(p.narrow,"unexpected short prefix");
                need(!vectorized||pitch%2==0,"misaligned pair of columns");
                groups=vectorized?pitch/2:pitch;
                need(u64(task.count)*groups<=0xfffffe00u,"prefix grid too large");
            }
            need(!p.compact||!selected,"cannot replace compressed tasks");
            ptr active=p.compact?ids.x:(selected?selected:tasks.x);
            WarpWork f{x,blocked?blocked:x,active,ids.x+4ull*task.rowBase,group,task.base,groups,pitch,op};
            u32 grid=u32(updiv(u64(task.count)*groups*(pitch<32?1:32),threads));
            u32 count=task.count;
            void* args[]={&f,&count};
            g.d.check(g.d.cuLaunchKernel(kernel[task.kind],grid,1,copies,threads,1,1,0,nullptr,args,nullptr));
            prof.tick(6*prof.phase+task.kind);
        }
    }
    void run(int h,bool even,ptr x,u32 pitch,const FusionRing& op,u32 threads=128){
        execute(p.seq[h][even],x,pitch,op,threads);
    }
};
}
