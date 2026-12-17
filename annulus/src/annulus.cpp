#include "annulus_plan.hpp"
#include "annulus_cpu.hpp"
#ifndef NO_GPU
#include "annulus_gpu.hpp"
#endif
using namespace walk;
using namespace walk::annulus;

struct Options {
    Job j;
    vector<annulus::Slice> slices;
    int cut=8,edges=3,threads=128,col=0,row=0,grouped=0;
    int target=0;
    bool mirror=false;
    u32 leaf=4096,batch=0,columnBlock=0;
    bool both=false,basic=false,columns=false,direct=false,diagonal=false,cache=true;
    int cpuThreads=1,skew=-1;
    u32 cpuLanes=0;
    u64 hostLimit=2ull<<30;
    bool vectors=false,leafSet=false,hostSet=false,paired=false;
    Options(int argc,char** argv){
        j.bits=9;
        for(int i=1;i<argc;i++){
            string name=argv[i];
            auto next=[&](){need(++i<argc,"missing argument for "+name);return string(argv[i]);};
            auto parse=[&](string s,u32 low,u32 high){
                need(!s.empty()&&s.find_first_not_of("0123456789")==string::npos,"invalid number for "+name);
                u64 x=std::stoull(s);
                need(x>=low&&x<=high,"out of range for "+name);return u32(x);
            };
            auto get=[&](u32 high,u32 low=1){return int(parse(next(),low,high));};
            if(name=="--width")j.n=get(32,2);
            else if(name=="--height")j.h=get(32,2);
            else if(name=="--face"){col=get(31);row=get(31);}
            else if(name=="--both")both=true;
            else if(name=="--columns")columns=true;
            else if(name=="--column-block"){columnBlock=get(2048);columns=true;}
            else if(name=="--direct")direct=true;
            else if(name=="--diagonal")diagonal=true;
            else if(name=="--group-turns"){grouped=get(15,2);diagonal=true;}
            else if(name=="--no-cache")cache=false;
            else if(name=="--slice"){
                auto& slice=slices.emplace_back();
                slice.arc=get(3,0);slice.level=get(7,0);
                slice.first=get(1<<25,0);slice.last=get(1<<25);
            }
            else if(name=="--gpu")j.gpu=true;
            else if(name=="--mirror")mirror=true;
            else if(name=="--simd")vectors=true;
            else if(name=="--pair-columns")paired=true;
            else if(name=="--threads")cpuThreads=get(1024);
            else if(name=="--cpu-lanes")cpuLanes=get(32,8);
            else if(name=="--skew")skew=get(2,0);
            else if(name=="--memory-mib"){hostLimit=u64(get(1<<30))<<20;hostSet=true;}
            else if(name=="--verbose")j.verbose=true;
            else if(name=="--plan")j.plan=true;
            else if(name=="--basic")basic=true;
            else if(name=="--leaf"){leaf=get(16384,0);leafSet=true;}
            else if(name=="--bits")j.bits=get(16,8);
            else if(name=="--cut")cut=get(10,0);
            else if(name=="--batch")batch=get(2048,32);
            else if(name=="--edges")edges=get(4);
            else if(name=="--block-threads")threads=get(256,32);
            else if(name=="--duty")j.duty=get(100);
            else if(name=="--target-temp")target=get(80,55);
            else if(name=="--vram-mib")j.deviceLimit=u64(get(1<<30))<<20;
            else if(name=="--nvrtc")j.nvrtc=next();
            else if(name=="--kernel")j.kernel=next();
            else if(name=="--record")j.record=next();
            else if(name=="--mod"){
                auto s=next();
                need(!s.empty()&&s.back()!=',',"empty modulus");
                for(size_t k=0;k<s.size();){
                    auto end=s.find(',',k);
                    j.mod.push_back(parse(s.substr(k,end-k),3,65535));
                    if(end==string::npos)break;
                    k=end+1;
                }
            }else if(name=="--help"){
                std::cout<<
                    "annulus --width W [--height H] --mod P[,Q,...] [--gpu] [--bits 8..16]\n"
                    "  W,H in 2..32 vertices. Default H=W. Output P W H residue.\n"
                    "  --face X Y  1-based marked face. Each of the four rays must have 1..16 sites.\n"
                    "    With --slice the explicit X Y precede the four slice fields in each record.\n"
                    "  --both      explicitly calculate both exterior arcs even when symmetric\n"
                    "  --simd      CPU trace with up to 32 simultaneous columns, four direct turns\n"
                    "  --cpu-lanes 8|16|32   fix CPU columns per thread, auto by memory budget\n"
                    "  --skew 0|1|2   rectangular CPU turns: one-site, choose by cost, force 2 by 1\n"
                    "  --threads N --memory-mib M CPU SIMD arrays, default 1 thread and 2048 MiB\n"
                    "    --simd uses --leaf (default 192). Other GPU layout flags do not affect it.\n"
                    "  --mirror   output reflected contributions by interval (canonical GPU slices, arc 2, even squares)\n"
                    "  --columns   feed the first ray from both directions and meet at the opposite ray\n"
                    "  --direct    four successive turns even for prefix-ordered intervals\n"
                    "  --pair-columns  pack two GPU columns per thread (wide moduli: up to 32 local rows)\n"
                    "  --no-cache  repeat shared column prefixes at batch boundaries\n"
                    "  --diagonal  keep both vacant channels and work in place inside nested GPU turns\n"
                    "  --group-turns K  batch independent subturns under a K-site turn (implies --diagonal)\n"
                    "  --slice A H I J  arc 0 (NE) or 1 (SW), level H, half-open diagonal range [I,J)\n"
                    "    Add 2 to the arc for prefix order (--columns unless --direct). Repeat for more.\n"
                    "    Output P W H arc level first last partial_residue, including the trace multiplier.\n"
                    "  --plan --verbose   show RAM costs, cycle dimensions and factors, without GPU\n"
                    "  --batch 32..2048 --edges 1..4 --block-threads 32..256 --duty 1..100\n"
                    "  --edges 4  allow four edges at the ends to eliminate a sweep pass\n"
                    "  --target-temp C  adapt pauses to NVML readings (55..80), --duty sets ceiling\n"
                    "  --column-block N  generate shorter blocks, combine three turns with one (N divides batch)\n"
                    "  --cut 0..10 --leaf 0..16384   store small turns as dense operators\n"
                    "  --basic   force scalar GPU dot products instead of unsigned integer MMA\n"
                    "  --vram-mib MiB --record FILE --kernel FILE --nvrtc LIB --verbose\n";
                std::exit(0);
            }else throw std::runtime_error("unknown option "+name);
        }
        need(j.n>=2,"supply --width in 2..32");
        need(!direct||!columns,"choose one of --direct and --columns");
        if(!direct)for(auto slice:slices)if(slice.arc>=2)columns=true;
        need(!(vectors&&j.gpu),"--simd is a CPU option");
        need(!paired||((j.gpu||j.plan)&&!vectors),"--pair-columns requires GPU sweeps");
        need(!target||j.gpu||j.plan,"--target-temp requires --gpu");
        need(vectors||(cpuThreads==1&&!hostSet&&!cpuLanes&&skew<0),"CPU array settings require --simd");
        if(skew<0)skew=1;
        if(vectors&&!leafSet)leaf=192;
        need(!grouped||cut>=2,"use --cut 2 or higher with --group-turns");
        if(!j.h)j.h=j.n;
        if(!batch)batch=std::max(j.n,j.h)<=21?128:(std::max(j.n,j.h)<=28?512:256);
        need(batch%32==0&&threads%32==0,"batch and block threads must be multiples of 32");
        need(!columnBlock||batch%columnBlock==0,"column block must divide batch");
        need(slices.empty()||!both,"slices require the default symmetry");
        need(j.plan||!j.mod.empty(),"supply --mod or --plan");
        for(auto p:j.mod)need((p&1)&&p<(1u<<j.bits),"odd modulus >=3 must fit --bits");
#ifdef NO_GPU
        need(!j.gpu||j.plan,"this binary was built without GPU support");
#endif
        if(j.kernel=="kernel.cu"&&!std::filesystem::exists(j.kernel))
            j.kernel=(std::filesystem::path(argv[0]).parent_path()/"kernel.cu").string();
    }
};

int main(int argc,char** argv)try{
    Options a(argc,argv);
    auto& j=a.j;
    double start=now();
    Network t(j.n,j.h,a.col,a.row,a.both);
    for(u32 p:j.mod)t.ring(p);
    auto calls=intervals(t,a.slices);
    bool separate=!a.slices.empty();
    if(a.mirror){
        need((j.gpu||j.plan)&&separate&&a.columnBlock&&!a.col&&!a.row&&
             !a.vectors&&j.n==j.h&&!(j.n&1),"--mirror needs --gpu or --plan, even square, --column-block and ordered slices");
        for(auto z:a.slices)need(z.arc==2,"--mirror requires ordered arc 2");
    }
    for(auto z:a.slices){auto& out=j.plan?std::cout:std::cerr;out<<"slice ";z.print(out);out<<"\n";}
    std::unique_ptr<Plan> plan;
    std::unique_ptr<simd::Layout> vectorLayout;
    if(a.vectors){
        vectorLayout=std::make_unique<simd::Layout>(t,calls,a.leaf,a.cpuThreads,a.hostLimit,a.cpuLanes,a.skew);
        vectorLayout->print(j.plan?std::cout:std::cerr,a.hostLimit);
    }else if(j.plan||j.gpu){
        plan=std::make_unique<Plan>(t,calls,j.bits,a.cut,a.edges,a.leaf,a.batch,a.columns,a.diagonal,a.cache,a.grouped,a.columnBlock,a.paired,a.mirror);
        plan->print(j.plan?std::cout:std::cerr,j.deviceLimit,j.verbose);
    }
    if(j.plan)return 0;
    std::ofstream file;
    if(!j.record.empty()){file.open(j.record,std::ios::app);need(bool(file),"record open failed");}
    auto passes=[&](auto&& solve){
        std::cerr<<"ready "<<now()-start<<" s\n";
        for(u32 p:j.mod){
            double begin=now();
            size_t count=0;
            solve(p,[&](u32 i,u32 value,const vector<u32>& bin=vector<u32>()){
                need(i==count&&value<p,"invalid annular output");
                ++count;
                auto write=[&](std::ostream& out){
                    need(bin.empty()!=a.mirror,"mirror output protocol mismatch");
                    if(a.mirror)out<<"M1 ";
                    out<<p<<" "<<j.n<<" "<<j.h<<" ";
                    if(separate){
                        if(a.col)out<<a.col<<" "<<a.row<<" ";
                        a.slices.at(i).print(out);out<<" ";
                    }
                    out<<value;
                    for(auto x:bin)out<<" "<<x;
                    out<<"\n";out.flush();need(bool(out),"record write failed");
                };
                write(std::cout);
                if(file.is_open())write(file);
            });
            double sec=now()-begin;
            need(count==(separate?a.slices.size():1),"incomplete annular output");
            std::cerr<<"pass "<<p<<" "<<std::fixed<<std::setprecision(6)<<sec<<" s\n";
        }
    };
    if(a.vectors){
        need(vectorLayout->bytes()<=a.hostLimit,"CPU vector buffers exceed --memory-mib");
        auto trace=[&]<bool wide,u32 lanes>(u32 p,auto emit){
            simd::Solver<wide,lanes> s(*vectorLayout,p);
            s.prepare();
            u32 sum=0;
            for(u32 i=0;i<calls.size();++i){
                auto& z=calls[i];
                auto& r=*z.cycle;
                u32 v=s.trace(z);
                auto value=s.op.sign(s.op.red(v*std::abs(r.factor)),r.factor<0);
                if(j.verbose)std::cerr<<"arc="<<r.closure<<" level="<<r.level<<" size="<<r.count()
                    <<" trace="<<v<<" factor="<<r.factor<<"\n";
                if(separate)emit(i,value);
                else sum=s.op.add(sum,value);
            }
            if(!separate)emit(0,sum);
        };
        passes([&](u32 p,auto emit){
            auto run=[&]<u32 lanes>(){
                if(p>32768)trace.template operator()<true,lanes>(p,emit);
                else trace.template operator()<false,lanes>(p,emit);
            };
            if(vectorLayout->width==32)run.template operator()<32>();
            else if(vectorLayout->width==16)run.template operator()<16>();
            else run.template operator()<8>();
        });
        return 0;
    }
    if(!j.gpu){
        passes([&](u32 p,auto emit){
            Scalar s(t,p);
            if(!a.columns&&!separate){emit(0,s.solve(j.verbose));return;}
            u32 sum=0;
            for(u32 i=0;i<calls.size();i++){
                auto& z=calls[i];
                auto& r=*z.cycle;
                u32 v=0;
                if(a.columns)v=columnTrace(t,r,z.first,z.last,s,z.ordered,a.columnBlock!=0);
                else if(z.ordered){
                    auto& a=*r.edge[0]->from;
                    for(auto key:Dictionary(a).range(z.first,z.last)){
                        auto k=key.id(a);
                        v=s.op.add(v,s.trace(r,k,k+1));
                    }
                }else v=s.trace(r,z.first,z.last);
                auto value=s.op.sign(s.op.red(v*std::abs(r.factor)),r.factor<0);
                if(separate)emit(i,value);
                else sum=s.op.add(sum,value);
            }
            if(!separate)emit(0,sum);
        });
        return 0;
    }
#ifndef NO_GPU
    need(plan->bytes<=j.deviceLimit,"annular buffers exceed --vram-mib");
    need(plan->indexFits,"ray times batch exceeds 32-bit kernel indices; lower --batch");
    need(plan->gridFits,"sweep launch exceeds the grid limit; lower --batch");
    Cuda d(j.nvrtc);
    Device g(d,0,j.deviceLimit);
    auto code=d.compile(j.kernel,g.arch,j.bits,false,false,true,false,128,source(j.kernel,*plan));
    g.setup(code);
    need(plan->bytes<=g.budget,"not enough free VRAM; use a smaller batch, leaf or cut");
    Gpu runner(g,*plan,j.duty,a.threads,a.basic,j.verbose);
    runner.thermal.setup(g,a.target,runner.duty);
    passes([&](u32 p,auto emit){runner.solve(p,separate,emit);});
    need(g.peak==plan->bytes,"actual peak allocation differs from plan");
    std::cerr<<"device="<<g.id<<" peak_alloc_bytes="<<g.peak<<"\n";
#endif
    return 0;
}catch(const std::exception& e){std::cerr<<"error: "<<e.what()<<"\n";return 1;}
