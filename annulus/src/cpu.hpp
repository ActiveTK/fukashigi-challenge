#pragma once
#include "store.hpp"

namespace walk {
struct Job {
    int n=0,h=0,c=0,bits=16,devices=1,threads=0,pilot=-1;
    int duty=100;
    bool gpu=false,sliced=false,fold=false,snake=true,plan=false,verbose=false;
    bool compact=false,simulate=false,half=false,serialWindow=false,simd=false,prune=false;
    bool single=false;
    bool middle()const{return half&&(h&1);}
    bool edge_middle()const{return middle()&&!(n&1);}
    u64 dense_steps()const{return u64(n-1)*steps()+(middle()?n/2:0);}
    int steps()const{return half?h/2:h;}
    int results()const{return steps()+int(half);}
    int rim=0;
    u64 limit=4096ull<<20, deviceLimit=4096ull<<20,keep=0,batch=0,window=0,join=0;
    vector<u32> mod;
    string kernel="kernel.cu",nvrtc,record;
};
inline u32 modsum(u32 x,u32 p,u32 recip) {
    u32 r=x-u32((u64(x)*recip)>>32)*p;
    return r>=p?r-p:r;
}
inline u32 subp(u32 x,u32 p){return x>=p ? x-p : x;}

template<class V,bool First,bool Last>
inline void group_cpu(const Slice& s,const Maps& maps,V* x,u32 p,u32 recip,int i,bool rev,u32 idx,int depth,int pivot=0){
    u32 t=s.mask(idx);
    u32 m=insert_zero(t,i);
    int k=pop(t)+s.l+s.r;
    u32 count=active_links(k,depth);
    V* __restrict__ d=x+s.blk[idx];
    if(t&(1u<<i)) {
        V* __restrict__ a=x+s.off[(m^(3u<<i))>>1];
        V* __restrict__ b=x+s.off[m>>1];
        if(rev)std::swap(a,b);
        if constexpr(Last)if(pivot==2){
            for(u32 q=0;q<count;q++){
                u32 av=a[q],bv=b[q],bd=First?bv:subp(bv+d[q],p);
                a[q]=V(bv);b[q]=V(subp(av+bd,p));d[q]=V(bd);
            }
            return;
        }
        for(u32 q=0;q<count;q++) {
            u32 av=a[q],bv=b[q];
            u32 y=subp(av+bv,p);
            b[q]=V(First?y:subp(y+d[q],p));
            if constexpr(Last) a[q]=V(y);
            if(!Last||pivot)d[q]=V(bv);
        }
    } else {
        V* __restrict__ a=x+s.off[m>>1];
        V* __restrict__ b=x+s.off[(m|(3u<<i))>>1];
        int pos=pop(t&((1u<<i)-1))+s.l;
        auto ptr=maps.data.data()+maps.base[k*Maps::stride+pos];
        auto tab=ptr+ways(k)+1;
        if constexpr(Last)if(pivot==2){
            for(u32 q=0;q<count;q++){
                u32 cup=tab[ptr[q]],v=a[q];
                b[cup]=V(subp(b[cup]+v,p));
                if constexpr(!First)a[q]=V(subp(v+d[q],p));
                d[q]=0;
            }
            return;
        }
        for(u32 q=0;q<count;q++) {
            u32 from=ptr[q],end=ptr[q+1];
            u32 cup=tab[from];
            u32 sum=0;
            for(u32 j=from+1;j<end;j++) sum+=b[tab[j]];
            u32 v=a[q];
            b[cup]=V(subp(b[cup]+v,p));
            u32 y=First?v:subp(v+d[q],p);
            if constexpr(Last){
                a[q]=V(modsum(y+sum,p,recip));
                if(pivot)d[q]=V(modsum(sum,p,recip));
            }
            else {
                if constexpr(!First) a[q]=V(y);
                d[q]=V(modsum(sum,p,recip));
            }
        }
    }
}
template<class V>
void update_cpu(const Slice& s,const Maps& maps,V* x,u32 p,const Step& step,bool parallel) {
    const u32 recip=0xffffffffu/p;
    const int n=int(s.blk.size());
    #pragma omp parallel for if(parallel && s.aux>=32768) schedule(dynamic,16)
    for(int j=0;j<n;j++) {
        if(step.first){
            if(step.last)group_cpu<V,true,true>(s,maps,x,p,recip,step.i,step.rev,j,step.depth,step.pivot);
            else group_cpu<V,true,false>(s,maps,x,p,recip,step.i,step.rev,j,step.depth);
        } else {
            if(step.last)group_cpu<V,false,true>(s,maps,x,p,recip,step.i,step.rev,j,step.depth,step.pivot);
            else group_cpu<V,false,false>(s,maps,x,p,recip,step.i,step.rev,j,step.depth);
        }
    }
}
#include "paired.hpp"
template<class V>
vector<u32> direct_cpu(const Job& J,const Maps& M,u32 p){
    Slice sl(J.n,0,0);
    need(sl.total*sizeof(V)+8ull*(3ull<<(J.n-2))+4*M.data.size()<=J.limit,"CPU memory budget exceeded");
    sl.index();
    vector<V> x(sl.total);
    vector<u32> out;
    x[sl.src()]=1;
    cpu_rows(J,sl,M,x.data(),p,out);
    return out;
}
template<class V>
inline vector<u32> stream_cpu(const Job& J,const Maps& M,const Layout& L,u32 p) {
    auto jobs=phases(J.n,J.c,J.h);
    u64 peak=0;
    for(auto& ph:jobs){
        auto sl=L.slice(ph,L.fixed(ph));
        peak=std::max<u64>(peak,sizeof(V)*sl.total+8ull*(3ull<<(sl.w-2)));
    }
    need(L.bytes()+peak+M.data.size()*4<=J.limit,"CPU streamed memory budget exceeded");
    vector<u32> store(L.groups*L.bits);
    vector<u32> rows(J.h);
    for(auto& ph:jobs) {
        auto start=now();
        int f=L.fixed(ph);
        for(int s=0;s<=f;s++){
            Slice sl=L.slice(ph,s);
            sl.index();
            vector<V> x(sl.total);
            for(u32 m:masks(f,s)) {
                if(ph.row==0){
                    if(m!=0) continue;
                    x[sl.src()]=1;
                } else transfer_cpu(L,sl,ph.left,m,store.data(),x.data(),false);
                visit_steps(ph.steps,!J.single,[&](const Step& st,bool two){
                    if(two)update_pair(sl,M,x.data(),ScalarArith(p),st);
                    else update_cpu(sl,M,x.data(),p,st,true);
                    if(st.row && (ph.left ? m==(1u<<(f-1)) : m==0))
                        rows[st.row-1]=x[ph.left?sl.src():sl.dst()];
                });
                if(ph.row<J.h) transfer_cpu(L,sl,ph.left,m,store.data(),x.data(),true);
            }
        }
        if(J.verbose)std::cerr<<"phase "<<ph.row<<"/"<<J.h<<" "<<now()-start<<" s\n";
    }
    return rows;
}
}
