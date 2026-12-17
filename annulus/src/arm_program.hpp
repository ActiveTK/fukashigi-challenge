#pragma once
#include "arms.hpp"
#include "sizing.hpp"
#include "driver.hpp"
namespace walk {
struct SmallOp {u16 i[10],sig,pad;};
struct ArmBatch {u32 ids,rows,begin[8];};
struct ArmWork {
    ptr x,blocks,index,ops;
    u32 start,ntiles,pitch,nstep,flags,right;
    FusionRing op;
};
static_assert(sizeof(ArmWork)==96);
struct UnionFind {
    vector<int> parent;
    explicit UnionFind(int n):parent(n,-1){}
    int root(int i){return parent[i]<0?i:parent[i]=root(parent[i]);}
    void join(int a,int b){
        a=root(a);b=root(b);
        if(a==b)return;
        if(parent[a]>parent[b])std::swap(a,b);
        parent[a]+=parent[b];parent[b]=a;
    }
};
inline u32 arity(const SideOp& s){
    return std::array<u32,4>{3,4,6,(s.sig&65535)>>4?10u:9u}[s.sig&3];
}
struct ArmRange {u32 start,n,steps,flags;};
struct ProgramSize {
    u64 blocks=0,ids=0,ops=0,components=0;
    u32 largest=0;
    u64 bytes(bool warp=false)const{
        if(warp)return ids*4+components*8;
        return blocks*sizeof(ArmBatch)+ids*4+ops*sizeof(SmallOp);
    }
};
template<class F>
inline void arm_ranges(const Arms& table,int maxstep,F&& visit){
    need(maxstep>0 && maxstep<=5,"edge group must be 1..5");
    for(auto& g:table.group)for(auto a:{&g.l,&g.r}){
        int p=a->n-1,t=int(updiv(p,maxstep));
        for(int j=0;j<t;j++)visit(*a,(p*j)/t,(p*(j+1))/t-(p*j)/t);
    }
}
inline ProgramSize measure_program(const Arms& table,int height,int maxstep){
    ProgramSize z;
    arm_ranges(table,maxstep,[&](const Arm& a,int first,int length){
        UnionFind u(a.total);
        for(int e=0;e<length;e++)a.compile(first+e,false,[&](const SideOp& ins){
            ++z.ops;
            for(u32 j=1;j<arity(ins);j++)u.join(ins.i[0],ins.i[j]);
        });
        vector<u32> size(height+1);
        for(int q:u.parent)if(q<-1){
            need(-q<=height,"arm component exceeds row budget");
            z.largest=std::max(z.largest,u32(-q));
            ++size[-q];z.ids+=u32(-q);++z.components;
        }
        int used=height;
        for(int s=height;s>=2;s--)for(u32 k=0;k<size[s];k++){
            if(used+s>height){++z.blocks;used=0;}
            used+=s;
        }
    });
    need(std::max({z.blocks,z.ids,z.ops})<absent,"arm program too long");
    return z;
}
struct ArmProgram {
    vector<ArmBatch> blocks;
    vector<u32> ids;
    vector<SmallOp> ops;
    vector<ArmRange> seq[8][2];
    int maxrows;
    static u32 extent(u32 x){return (x+31)&~31u;}
    void build(const Arm& a,int j0,int b){
        auto edge=[&](int j,auto&& func){a.compile(j0+j,false,func);};
        UnionFind u(a.total);
        for(int i=0;i<b;i++)edge(i,[&](const SideOp& ins){
            for(u32 j=1;j<arity(ins);j++)u.join(ins.i[0],ins.i[j]);
        });
        vector<u32> batch(a.total),local(a.total),start;
        vector<u32> bucket(maxrows+1);
        vector<int> queue(a.total,-1);
        for(u32 i=0;i<a.total;i++)if(u.parent[i]<-1){
            int s=-u.parent[i];need(s<=maxrows,"arm component exceeds row budget");
            queue[i]=int(bucket[s])-1;bucket[s]=i+1;
        }
        u32 begin=u32(blocks.size()),prev=u32(ids.size());
        for(int s=maxrows;s>=2;s--)for(int i=int(bucket[s])-1;i>=0;i=queue[i]){
            if(blocks.size()==begin || int(blocks.back().rows)+s>maxrows){
                blocks.push_back({prev,0,{}});
            }
            auto& block=blocks.back();
            batch[i]=u32(blocks.size()-1);
            block.rows+=s;prev+=s;
        }
        start.resize(blocks.size()-begin);
        ids.resize(prev);
        for(u32 i=0;i<a.total;i++){
            auto p=u.root(i);if(u.parent[p]==-1)continue;
            u32 z=batch[p];batch[i]=z;
            u32 off=start[z-begin]++;
            ids[blocks[z].ids+off]=i;local[i]=off;
        }
        for(int e=0;e<b;e++)edge(e,[&](const SideOp& ins){
            ++blocks[batch[ins.i[0]]].begin[e+1];
        });
        u32 off=u32(ops.size());
        for(size_t k=begin;k<blocks.size();k++){
            auto& q=blocks[k];q.begin[0]=off;
            for(int e=1;e<=b;e++){off+=q.begin[e];q.begin[e]=off;}
        }
        ops.resize(off);
        for(int e=0;e<b;e++){
            for(size_t k=begin;k<blocks.size();k++)start[k-begin]=blocks[k].begin[e];
            edge(e,[&](const SideOp& ins){
                auto& op=ops[start[batch[ins.i[0]]-begin]++];
                op.sig=u16(ins.sig);
                for(u32 i=0;i<arity(ins);i++)op.i[i]=u16(local[ins.i[i]]);
            });
        }
        if(blocks.size()>begin)seq[a.a][!a.odd].push_back(
            {begin,u32(blocks.size()-begin),u32(b),u32(!j0)});
    }
    ArmProgram(const Arms& table,int height,int maxstep,const ProgramSize& z):maxrows(height){
        blocks.reserve(z.blocks);ids.reserve(z.ids);ops.reserve(z.ops);
        arm_ranges(table,maxstep,[&](const Arm& a,int start,int n){build(a,start,n);});
        need(blocks.size()==z.blocks && ids.size()==z.ids && ops.size()==z.ops,"arm program size");
    }
    ArmProgram(const Arms& t,int h,int edges):ArmProgram(t,h,edges,measure_program(t,h,edges)){}
    ArmProgram(const Arm& arm,int height,int edges):maxrows(height){
        int p=arm.n-1,t=int(updiv(p,edges));
        ids.reserve(u64(arm.total)*t);
        ops.reserve(u64(arm.total-arm.size)*p);
        for(int j=0;j<t;j++)build(arm,(p*j)/t,(p*(j+1))/t-(p*j)/t);
    }
};
}
