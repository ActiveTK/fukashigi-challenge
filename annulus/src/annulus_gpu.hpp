#pragma once
#include "annulus_plan.hpp"
#include "annulus_rate.hpp"

namespace walk::annulus {
struct AnnularStep {
    ptr dst,prev[5],map[5],parents;
    u32 stride[5],size,clear,pitch,count,h,seed,dual,span;
    FusionRing op;
};
static_assert(sizeof(AnnularStep)==192);
inline string source(const string& kernel,const Plan& p){
    string src=p.trie?"\n#define TRIE_ANNULUS\n":"";
    for(auto name:{"corner_kernel.cuh","annulus_kernel.cuh"}){
        auto path=std::filesystem::path(kernel).parent_path()/name;
        std::ifstream f(path,std::ios::binary);
        need(bool(f),"cannot open "+path.string());
        src+="\n";src.append(std::istreambuf_iterator<char>(f),std::istreambuf_iterator<char>());
    }
    return src+"\n"+p.warp.source();
}
struct Gpu {
    Device& g;
    const Plan& c;
    WarpCode program;
    Buffer data,bank,index,total;
    Buffer parent,weights,lane,cache;
    void *change{},*unit{},*trace{},*matrix{},*input{},*product{},*tiled{},*slow{};
    void *step{},*join{},*retain{},*startUnit{};
    FusionRing op{};
    int duty,threads;
    bool basic,verbose;
    Thermometer thermal;
    double balance=0,mark=0;
    bool graphs=std::getenv("ANNULUS_GRAPH")!=nullptr;
    std::map<std::pair<u32,u32>,void*> graphExec;
    Gpu(Device& g,const Plan& c,int duty,int threads,bool basic,bool verbose):
        g(g),c(c),program(g,c.warp),data(g,c.scratch),bank(g,c.dense),
        index(g),total(g,8*(c.mirror?65:1)),parent(g,4*c.maxLinks),weights(g,4*c.maxTarget),lane(g,4*(c.columns?c.batch:c.maxPitch)),
        cache(g,c.saved),
        duty(duty),threads(threads),basic(basic||g.arch<80),verbose(verbose){
        index.put(c.index);
        need(g.used==c.bytes,"actual annular allocations differ from plan");
        auto get=[&](void*& f,const char* name){
            g.d.check(g.d.cuModuleGetFunction(&f,g.module,name));
        };
        get(change,"corner_copy");get(unit,"corner_unit");get(trace,"annular_trace");
        get(matrix,"annular_matrix");get(input,"corner_input");get(product,"corner_product");
        get(slow,"corner_basic");get(tiled,"corner_tiled");
        get(step,"annular_step");get(join,c.mirror?"annular_mirror":"annular_join");
        get(retain,"annular_retain");
        get(startUnit,"annular_start");
    }
    void pace(bool force=false){
        if(!force&&((duty==100&&!thermal.target)||now()-mark<.001))return;
        g.sync();double stamp=now();
        thermal.active+=stamp-mark;
        thermal.adjust(stamp,duty);
        if(duty!=100){
            balance+=(stamp-mark)*(100-duty)/duty;
            if(balance>.003){
                std::this_thread::sleep_for(std::chrono::duration<double>(balance));
                balance=std::max(-.025,balance-(now()-stamp));
            }
        }
        double end=now();
        thermal.elapsed+=end-mark;mark=end;
    }
    void check(ptr end)const{need(end<=data.x+data.n,"annular scratch exceeded");}
    static u32 grid(u64 n){return u32(std::min<u64>(65535,(n+255)/256));}
    ptr offset(ptr src,u64 rows,u32 pitch)const{return src+rows*pitch*c.unit;}
    void sweep(const Ray& a,ptr v,u32 pitch){
        check(offset(v,a.total,pitch));
        program.execute(c.code.at(&a).seq,v,pitch,op,threads,0,c.trie?offset(v,a.size,pitch):0);
    }
    void clear(ptr dest,u32 rows,u32 pitch){
        if(!rows)return;
        check(offset(dest,rows,pitch));
        g.d.check(g.d.cuMemsetD8_v2(dest,0,u64(rows)*pitch*c.unit));
        prof.tick(15);
    }
    void copy(ptr v,ptr w,u32 count,u32 pitch,u32 mode,ptr rank=0){
        u64 n=u64(count)*pitch;
        if(!n)return;
        check(offset(w,count,pitch));check(offset(v,count,pitch));
        need(n<absent,"too many annular copy entries");
        g.launch(change,grid(n),256,v,w,rank,pitch,u32(n),mode,op.p);
        prof.tick(14);
    }
    void part(const Ray& a,int z,ptr v,ptr tmp,u32 pitch,u32 mode){
        ptr rank=0;
        if(z>=0){
            if(a.odd)v=offset(v,a.clear,pitch);
            else rank=index.x+4ull*c.code.at(&a).index[z];
        }
        copy(v,tmp,a.length(z),pitch,mode,rank);
    }
    void multiply(const Turn& x,ptr v,u32 pitch){
        u32 d=x.from->size,n=x.to->size,w=round32(d);
        auto temp=offset(v,std::max(d,n),pitch);
        auto mat=bank.x+c.desc[x.id].matrix;
        check(offset(temp,w,pitch));
        diagonal::multiply(*this,mat,v,v,temp,d,n,pitch);
    }
    void strip(const Turn& x,ptr src,ptr dst,ptr tmp,u32 pitch,bool build=false){
        auto& l=c.desc[x.id];
        if(x.square()){
            need(!build,"use the appropriate square builder");
            diagonal::sweep(*this,pitch,c.unit).apply(l.node,src,dst,tmp);
            return;
        }
        if(!build&&l.dense){
            diagonal::multiply(*this,bank.x+l.matrix,src,dst,tmp,x.from->size,x.to->size,pitch);
            return;
        }
        auto& a=*x.v;auto& b=*x.u;
        auto& va=c.order.faces.at(&a);auto& vb=c.order.faces.at(&b);
        auto v=x.right()?src:tmp;
        auto u=x.right()?tmp:dst;
        auto aux=offset(tmp,(x.right()?b:a).total,pitch);
        if(!x.right()){
            copy(src,v,x.from->size,pitch,0);
            clear(offset(v,x.from->size,pitch),a.size-x.from->size,pitch);
            sweep(a,v,pitch);
        }
        for(int k=0;k<5;k++){
            auto y=offset(u,vb.start[k],pitch);
            if(auto s=x.sub[k])strip(*s,offset(v,va.start[k],pitch),y,aux,pitch);
            else clear(y,vb.length(k),pitch);
        }
        if(x.right()){
            sweep(b,u,pitch);
            copy(u,dst,x.to->size,pitch,0);
        }
    }
    void apply(const Turn& x,ptr v,u32 pitch,bool build=false){
        auto& l=c.desc[x.id];
        check(offset(v,build?l.raw:l.work,pitch));
        if(c.trie&&x.square()){
            need(!build,"use the internally ordered identity for a diagonal turn");
            auto task=diagonal::sweep(*this,pitch,c.unit);
            need(l.node.overwrite(),"direct turn needs overlapping storage");
            task.apply(l.node,v,v,offset(v,l.node.main(),pitch));
            return;
        }
        if(!build&&l.dense){multiply(x,v,pitch);return;}
        if(x.single()){
            if(x.from->outer==x.to->outer||x.from->odd||x.from->outer)return;
            copy(v,offset(v,1,pitch),1,pitch,0);
            clear(v,1,pitch);
            return;
        }
        auto& a=*x.v;auto& b=*x.u;
        if(c.trie&&a.n==b.n){
            if(!x.right()){
                clear(offset(v,x.from->size,pitch),a.size-x.from->size,pitch);
                sweep(a,v,pitch);
            }
            auto& q=l.node;
            diagonal::sweep(*this,pitch,c.unit).apply(q,v,v,offset(v,q.main(),pitch),false,true);
            if(x.right())sweep(b,v,pitch);
            return;
        }
        if(c.trie){
            strip(x,v,v,offset(v,std::max(x.from->size,x.to->size),pitch),pitch,build);
            return;
        }
        auto extra=offset(v,l.base,pitch),tmp=offset(v,l.temp,pitch);
        if(x.correct()){
            auto& s=*x.sub[0]->v;
            copy(v,extra,s.size,pitch,0);sweep(s,extra,pitch);
        }
        if(!x.right()){
            clear(offset(v,x.from->size,pitch),a.size-x.from->size,pitch);
            sweep(a,v,pitch);
        }
        if(x.correct())copy(v,extra,a.clear,pitch,3);
        auto out=&a==&b?v:offset(v,l.output,pitch);
        if(out!=v)clear(out,b.size,pitch);
        for(int k=0;k<5;k++)if(auto s=x.sub[k]){
            part(a,k-1,v,tmp,pitch,0);
            apply(*s,tmp,pitch);
            part(b,k-1,out,tmp,pitch,1);
        }
        if(out!=v)copy(v,out,b.size,pitch,1);
        if(x.square()||x.right())sweep(b,v,pitch);
        if(x.correct()){
            auto& s=*x.sub[0];
            apply(s,extra,pitch);sweep(*s.u,extra,pitch);
            copy(v,extra,b.clear,pitch,2);
        }
    }
    void prepare(){
        for(auto x:c.t.order)if(c.desc[x->id].dense){
            auto dest=bank.x+c.desc[x->id].matrix;
            u32 d=x->from->size,n=x->to->size,w=round32(d);
            for(u32 j=0;j<w;j+=c.batch){
                u32 p=std::min(c.batch,w-j);
                g.launch(unit,grid(u64(p)*d),256,data.x,p,j,p*d);
                ptr output=data.x;
                if(c.diagonal&&x->square())
                    output=diagonal::sweep(*this,p,c.unit).build(c.desc[x->id].node,data.x);
                else apply(*x,data.x,p,true);
                g.launch(matrix,grid(u64(p)*round32(n)),256,dest,output,n,d,w,j,p);
                pace();
            }
        }
    }
    void generate(const Stem& s,const ArmSet& a,int ext,bool dual,ptr base,ptr end,
                  int low,int high,Column tail,ptr target=0,u32 pitch=0,u32 span=0){
        Level old,layer;
        ptr prev=0;
        auto slot=[&](int i,const Ray& r){
            auto v=c.retained[dual][i];
            need(v+u64(r.total)*c.unit<=cache.n,"column cache overflow");
            return cache.x+v;
        };
        if(low>=0){
            int f=prefixField(tail,ext,low);
            if(a.ray[f]&&a.ray[f]->size){
                old.pitch[f]=1;
                prev=slot(low,*a.ray[f]);
            }
        }
        for(u32 i=u32(low+1);i<s.layers.size();i++){
            auto l=s.layers[i];
            bool last=i+1==s.layers.size();
            layer.assign(a,s,l);
            if(last&&target){
                need(l.end==l.begin+1&&s.groups[l.begin].size<=span&&span<=pitch,
                     "invalid terminal width");
                layer.size=0;
            }
            need(base+(old.size+layer.size)*c.unit<=end,"annular columns exceed scratch");
            ptr dest=last&&target?target:((s.layers.size()-i)&1)?base:end-layer.size*c.unit;
            for(u32 j=l.begin;j<l.end;j++){
                auto& z=s.groups[j];
                int f=z.f;
                if(!layer.pitch[f])continue;
                auto& r=*a.ray[f];
                auto& q=c.code.at(&r);
                AnnularStep v{};
                v.dst=dest+layer.start[f]*c.unit;
                v.pitch=last&&target?pitch:layer.pitch[f];
                v.span=last&&target?span:v.pitch;
                v.count=z.size;v.size=r.size;
                if(last&&target)
                    need(v.dst+(u64(v.size-1)*pitch+span)*c.unit<=base,"overlapping generated columns");
                v.clear=r.n==1?0:r.clear;v.h=r.a;v.op=op;v.dual=dual;
                if(!i)v.seed=c.rank(r,seed(r,ext));
                else{
                    v.parents=parent.x+4ull*z.first;
                    for(u32 k=0;k<5;k++){
                        if(k&&q.cap[k]==absent)continue;
                        int g=fromField(f,k);
                        if(g<0||g>15||!old.pitch[g])continue;
                        v.prev[k]=prev+old.start[g]*c.unit;
                        v.stride[k]=old.pitch[g];
                        if(k)v.map[k]=index.x+4ull*q.cap[k];
                    }
                }
                g.launch2(step,round32(v.span)/32,std::min(65535u,(v.size+7)/8),256,v);
                prof.tick(16);
                prof.phase=1;
                if(!last)program.execute(q.held,v.dst,v.pitch,op,threads,0,
                                         c.trie?offset(v.dst,r.size,v.pitch):0);
                prof.phase=0;
                if(int(i)<=high&&f==prefixField(tail,ext,int(i))){
                    g.launch(retain,grid(r.total),256,v.dst,slot(i,r),v.pitch,z.size-1,r.total);
                    prof.tick(17);
                }
                pace();
            }
            prev=dest;old=layer;
        }
        need(target?prev==target:prev==base&&old.size,"missing final column block");
    }
    void meet(const Range& job,const Branches& b,u64& jobs,double start){
        auto& r=*job.cycle;
        auto& inputRay=*r.edge[0]->from;
        auto& target=*r.edge[c.columnBlock?2:1]->to;
        auto perm=index.x+4ull*b.dual;
        vector<u32> w(target.size);
        target.visit([&](u32 mask,u32 word,int,u32 k){w[c.rank(target,k)]=norm(target,{mask,word},op);});
        if(c.mirror){
            const auto& label=c.mirrorTag.at(&target);
            for(u32 k=0;k<target.size;k++)w[k]|=label[k]<<16;
        }
        weights.put(w);
        u32 scale=op.sign(op.red(std::abs(r.factor)),r.factor<0);
        Stem s;
        for(u32 j=0;j<b.keys.size();j+=c.batch){
            prof.tick(19);
            u32 n=std::min(c.batch,u32(b.keys.size())-j),pitch=round32(n);
            auto stem=[&](u32 start,u32 len){
                s.build(inputRay,b.keys.data()+start,len);
                need(s.previous.size()<=c.maxLinks,"annular column link overflow");
                parent.put(s.previous);
            };
            w.resize(n);
            for(u32 i=0;i<n;i++){
                u32 d=norm(inputRay,b.keys[j+i],op);
                w[i]=op.red(scale*reciprocal(d,op.p));
            }
            lane.put(w);
            ptr end=data.x+data.n,save=end-u64(target.size)*pitch*c.unit;
            ptr output=data.x;
            auto depth=[&](u32 i,u32 width){return c.cache?b.reuse(inputRay,i,width):-1;};
            if(c.columnBlock){
                save=data.x;
                output=offset(save,target.size,pitch);
                for(int k=0;k<2;k++){
                    auto& a=b.side[k];
                    auto dest=k?output:data.x;
                    ptr base=offset(dest,k?target.size:a.second->from->size,pitch);
                    check(base);
                    u32 block=c.columnBlock;
                    for(u32 q=0;q<n;q+=block){
                        u32 m=std::min(n-q,block);
                        stem(j+q,m);
                        prof.tick(19);
                        generate(s,a,inputRay.outer,k,base,end,depth(j+q,block),depth(j+q+block,block),
                                 b.keys[j+q+m-1],dest+q*c.unit,pitch,q+m==n?pitch-q:m);
                    }
                    if(!k&&graphs){
                        auto& exec=graphExec[{pitch,op.p}];
                        if(!exec){
                            double t0=now();
                            g.d.record();
                            for(auto& side:b.side)apply(*side.second,data.x,pitch);
                            u64 count=g.d.nodes;
                            exec=g.d.finish();
                            if(verbose||prof.on)std::cerr<<"graph pitch "<<pitch<<" nodes "<<count<<" seconds "<<now()-t0<<"\n";
                        }
                        g.d.check(g.d.cuGraphLaunch(exec,nullptr));
                        prof.tick(20);
                        pace();
                    }else if(!k)for(auto& side:b.side){apply(*side.second,data.x,pitch);pace();}
                }
            }else{
                stem(j,n);
                for(int k=0;k<2;k++){
                    auto& a=b.side[k];
                    ptr top=k?save:end;
                    generate(s,a,inputRay.outer,k,data.x,top,depth(j,c.batch),depth(j+c.batch,c.batch),b.keys[j+n-1]);
                    need(offset(data.x,c.desc[a.second->id].work,pitch)<=top,"annular turn overflow");
                    apply(*a.second,data.x,pitch);
                    if(!k)copy(output,save,target.size,pitch,0);
                    pace();
                }
            }
            g.launch(join,c.mirror?std::min<u32>(target.size,65535):grid(u64(target.size)*pitch),
                     c.mirror?128:256,save,output,perm,weights.x,lane.x,
                     target.size,pitch,n,op,total.x);
            prof.tick(18);
            ++jobs;
            if(verbose&&(j+n==b.keys.size()||jobs%64==0)){
                pace(true);
                std::cerr<<"batch "<<jobs<<"/"<<c.blocks<<" arc "<<r.closure<<" level "<<r.level
                         <<" columns "<<j+n<<" elapsed "<<now()-start<<"\n";
            }
        }
    }
    template<class Output>
    void solve(u32 p,bool separate,const Output& emit){
        op=c.t.ring(p);double start=mark=now();
        prof.d=&g.d;
        total.zero();prepare();pace(true);
        prof.tick(19);prof.report(std::cerr);
        if(verbose)std::cerr<<"turn preparation "<<now()-start<<" s\n";
        u64 jobs=0;
        auto ordinary=[&](const Range& z){
            auto& r=*z.cycle;
            u32 k=op.sign(op.red(std::abs(r.factor)),r.factor<0);
            auto& startRay=*r.edge[0]->from;
            Dictionary dict(startRay);
            vector<u32> positions;
            for(u32 j=z.first;j<z.last;j+=c.batch){
                u32 n=std::min(c.batch,z.last-j),pitch=round32(n);
                positions.clear();
                if(z.ordered)for(auto key:dict.range(j,j+n))
                    positions.push_back(c.rank(startRay,key.id(startRay)));
                else for(u32 i=0;i<n;i++)positions.push_back(c.rank(startRay,j+i));
                lane.put(positions);
                g.launch(startUnit,grid(u64(pitch)*r.count()),256,data.x,pitch,r.count(),n,lane.x);
                for(auto a:r.edge){
                    apply(*a,data.x,pitch);pace();
                }
                g.launch(trace,grid(n),256,data.x,pitch,lane.x,n,k,op,total.x);
                ++jobs;
                if(verbose&&(j+n==z.last||jobs%64==0)){
                    pace(true);
                    std::cerr<<"batch "<<jobs<<"/"<<c.blocks<<" arc "<<r.closure<<" level "<<r.level
                             <<" end "<<j+n<<" elapsed "<<now()-start<<"\n";
                }
            }
        };
        for(u32 i=0;i<c.jobs.size();++i){
            auto& z=c.jobs[i];
            if(c.columns)meet(z,c.branch[i],jobs,start);
            else ordinary(z);
            if(separate||i+1==c.jobs.size()){
                pace(true);
                if(thermal.target&&verbose)std::cerr<<"pacing nominal="<<duty<<" min="<<thermal.low<<" max="<<thermal.high
                    <<" peak_C="<<thermal.peak<<" mean_C="<<thermal.slow<<" rate="<<100*thermal.active/thermal.elapsed<<"\n";
                if(c.mirror){
                    u32 n=c.bins(*z.cycle->edge[0]->from);
                    auto raw=total.get<u64>(1+n);
                    vector<u32> bin(n);
                    for(u32 j=0;j<n;j++)bin[j]=u32(raw[j+1]%p);
                    emit(i,u32(raw[0]%p),bin);
                }else emit(separate?i:0,u32(total.get<u64>(1)[0]%p));
                if(i+1<c.jobs.size())total.zero();
                prof.report(std::cerr);
            }
        }
    }
};
}
