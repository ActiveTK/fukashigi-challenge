#pragma once
#include "fold.hpp"

namespace walk {
constexpr u32 workChunk=256,ioChunk=2048;
constexpr u64 pageGroups=1ull<<20;
inline u64 updiv(u64 a,u64 b){return a/b+(a%b!=0);}
inline u64 tables(int n){return 4*Maps::entries(n);}
inline u64 mirror_size(int n){
    u64 s=0;for(int i=1;i<=n;i+=2)s+=ways(i);return s*4;
}
inline u64 map_build_memory(int n){
    if(n<3)return 0;
    int t=1;
#ifdef _OPENMP
    t=omp_get_max_threads();
#endif
    int k=(n-1)|1;
    return tables(n)+4ull*ways(k)*(1+std::min(t,k-1));
}
inline u64 index_bytes(int w){return 24ull<<(w-2);}
inline u64 cpu_arrays(const Job& j){
    int n=j.n;
    if(n<=1)return 4ull*j.h;
    u64 a=tables(n)+4ull*j.h;
    if(j.half){
        JoinPlans t(n);
        u64 temp=j.simd?48*t.cpu_peak():8*t.cpu_peak()+4ull*link_count(t.z.maxK);
        a+=t.bytes+temp*(join_threads()+1)+4ull*(1<<20);
        if(!j.fold)a+=mirror_size(n);
        for(int s=1;s<=t.z.maxK;s++)a+=4ull*link_count(s);
    }
    if(j.fold){
        FoldLayout l(n,j.rim,j.bits);
        u64 stage=0;
        for(bool inner:{false,true}){
            int fixed=l.fixed(inner),w=n-fixed;
            stage=std::max<u64>(stage,FoldSlice(l,inner,fixed).total*(j.bits==8?1:2)+index_bytes(w)+
                index_bytes(w-1)+(4ull<<fixed));
        }
        a+=mirror_size(n)+l.bytes()+stage+8*(l.a0.size()+l.b0.size())+
            4*(l.ra.size()+l.rb.size()+l.z0.size())+8ull*j.h;
    } else if(j.sliced){
        Layout l(n,j.c,j.bits);
        u64 stage=0;
        for(int f:{l.c,l.right}){
            int w=n-f;
            stage=std::max<u64>(stage,(j.bits==8?1:2)*Slice(w,0,f).total+index_bytes(w)+(4ull<<f));
        }
        a+=stage+l.bytes()+8*(l.a0.size()+l.b0.size());
    } else {
        u64 unit=j.simd?16:j.bits==32?4:j.bits==8?1:2;
        if(j.simd)a+=16ull*j.results();
        a+=sizeof(Step)*j.dense_steps();
        a+=index_bytes(n)+unit*(states(n)+states(n-1));
    }
    return std::max(a,map_build_memory(n))+(j.prune?mirror_size(n):0);
}
inline u64 frozen_count(int f,int weight){
    u64 pal=((f&1)||!(weight&1))?choose(f/2,weight/2):0;
    return (choose(f,weight)+pal)/2;
}
inline vector<u64> fold_stages(const FoldLayout& l,const Job& j){
    u64 desired=j.batch?j.batch:std::min<u64>(512ull<<20,l.bytes());
    vector<u64> sizes(j.devices,desired);
    for(bool inner:{false,true}){
        int f=l.fixed(inner);
        vector<u64> work(f+1);
        u64 total=0;
        for(int k=0;k<=f;k++){
            work[k]=FoldSlice(l,inner,k).total;
            total+=work[k]*frozen_count(f,k);
        }
        u64 prefix=0;
        for(int k=f;k>=0;k--){
            prefix+=frozen_count(f,k)*work[k];
            for(int i=0;i<j.devices;i++){
                if(prefix*(5*j.devices)<=total*(4*i))break;
                sizes[i]=std::max(sizes[i],work[k]*(j.bits==8?1:2));
            }
        }
    }
    return sizes;
}
inline vector<u64> page_counts(const Job& j,u64 pages,u64 page){
    vector<u64> counts(j.devices);
    if(!j.compact){
        for(int i=0;i<j.devices;i++){
            counts[i]=updiv(pages,j.devices-i);
            pages-=counts[i];
        }
        return counts;
    }
    auto stage=fold_stages(FoldLayout(j.n,j.rim,j.bits),j);
    u64 lo=0,hi=stage.front()+updiv(pages,stage.size())*page;
    while(lo<hi){
        u64 mid=lo+(hi-lo)/2,cap=0;
        for(u64 bytes:stage)if(mid>bytes)cap+=(mid-bytes)/page;
        if(cap>=pages)hi=mid;else lo=mid+1;
    }
    for(int i=0;i<j.devices;i++)if(hi>stage[i]){
        counts[i]=std::min(pages,(hi-stage[i])/page);
        pages-=counts[i];
    }
    need(!pages,"backing page distribution failed");
    return counts;
}
struct Sizing {
    u64 host=0,resident=0,per_device=0,stage=0,metadata=0,temp_host=0;
    u64 window=0,templates=0,host_estimate=0;
    vector<u64> stages,residents;
    u64 gpu_bytes(int i)const{
        if(stages.empty())return per_device+stage+metadata;
        return residents.at(i)+stages.at(i)+metadata;
    }
    u64 total()const{
        u64 z=gpu_bytes(0);
        for(int i=1;i<int(stages.size());i++)z=std::max(z,gpu_bytes(i));
        return z;
    }
    template<class T> void backing(const T& l,const Job& j) {
        u64 page=pageGroups*l.bits*4;
        u64 n=updiv(l.groups,pageGroups);
        u64 count=j.keep>=l.bytes()?n:std::min(n,j.keep/page);
        auto p=page_counts(j,count,page);
        resident=count*page;per_device=p[0]*page;
        if(j.compact)for(u64 v:p)residents.push_back(v*page);
        host=(n-count)*page;
        if(!count)host=l.bytes();
        else if(j.devices==1)resident=per_device=resident-(n*page-l.bytes());
        metadata+=n*8+8*(l.a0.size()+l.b0.size());
    }
    void tasks(int w,int k){
        u64 nj=0;
        for(int x=0;x<w;x++) nj+=choose(w-1,x)*updiv(ways(k+x),workChunk);
        metadata+=8*nj+8ull*(3ull<<(w-2));
        temp_host=std::max<u64>(temp_host,8*(nj+(1ull<<(w-2)))+8ull*(3ull<<(w-2)));
    }
    void set_stage(u64 peak,u64 desired,const Job& j){
        stage=std::max(peak,std::min<u64>(j.batch?j.batch:desired,
            j.deviceLimit>total()?j.deviceLimit-total():0));
    }
    Sizing(const Job& j) {
        int n=j.n;
        const int unit=j.bits==32?4:j.bits==8?1:2;
        metadata=tables(n)+4096+4*j.h;
        u64 peak=0;
        if(j.half){
            JoinPlans jp(n);
            metadata+=jp.bytes+jp.jump_bytes+31*24+8+jp.workspace(j.join,j.bits);
            templates+=jp.bytes+4ull*(1<<20);
            templates+=jp.jump_bytes;
            for(int s=1;s<=jp.z.maxK;s++)templates+=4ull*link_count(s);
            if(!j.fold){
                metadata+=4*(pair_slots(n,j.edge_middle())+(j.middle()?pair_slots(n-1,j.edge_middle()):0))+mirror_size(n);
                templates+=4*pair_slots(n,j.edge_middle())+mirror_size(n);
            }
        }
        if(j.fold) {
            FoldLayout l(n,j.rim,j.bits);backing(l,j);
            metadata+=4*(l.ra.size()+l.rb.size()+l.z0.size())+mirror_size(n)+128;
            if(j.half){
                int fixed=l.fixed(j.steps()&1);
                metadata+=4ull*(fixed+1)*(1ull<<(n-fixed-1));
            }
            if(j.window && host){
                window=j.window*j.devices;
                for(int f:{2*l.r,l.middle()})templates+=24ull*(f+1)*13*(1ull<<(n-f-4));
            }
            for(bool inner:{false,true}){
                int f=l.fixed(inner),w=n-f;
                for(int k=0;k<=f;k++){
                    tasks(w,k);tasks(w-1,k);
                    u64 nt=0;
                    for(int v=0;v<=w-4;v++)
                        for(int a:seamK)for(int b:seamK)
                            nt+=choose(w-4,v)*updiv(ways(k+v+a+b),ioChunk);
                    metadata+=nt*24+4*l.frozen(inner,k).size();
                    auto fs=FoldSlice(l,inner,k);
                    peak=std::max<u64>(peak,fs.total*unit);
                    temp_host=std::max<u64>(temp_host,24*(nt+(13ull<<(w-4)))+(48ull<<w));
                }
            }
            if(j.compact){
                stages=fold_stages(l,j);
                stage=stages[0];
            } else set_stage(peak,std::min<u64>(512ull<<20,l.bytes()),j);
        } else if(j.sliced) {
            Layout l(n,j.c,j.bits);backing(l,j);
            for(int f:{l.c,l.right}){
                int w=n-f;
                for(int k=0;k<=f;k++){
                    tasks(w,k);
                    u64 nt=0;
                    for(int v=0;v<=w-1;v++)nt+=choose(w-1,v)*updiv(Layout::size(v+k),ioChunk);
                    metadata+=nt*32+4*choose(f,k);
                    Slice sl(w,k,0);
                    peak=std::max<u64>(peak,sl.total*unit);
                    temp_host=std::max<u64>(temp_host,32*(nt+(1ull<<(w-1)))+
                        8*(sl.aux/workChunk+(1ull<<(w-2)))+(8ull<<w));
                }
            }
            set_stage(peak,std::min<u64>(1024ull<<20,l.bytes()),j);
        } else {
            if(n>1)tasks(n,0);
            if(n>1)templates+=sizeof(Step)*j.dense_steps();
            stage=(states(n)+states(n-1))*unit;
        }
        host_estimate=std::max(map_build_memory(n),host+tables(n)+temp_host+templates+
                      window+window/8+(j.fold?mirror_size(n):0));
        if(j.prune)host_estimate+=mirror_size(n);
    }
    void print()const{
        std::cout<<"gpu_host_pinned="<<(window?window:host)<<" host_pageable="<<(window?host:0)
            <<" gpu_resident_all="<<resident
            <<" resident_gpu0="<<per_device<<" metadata_per_gpu="<<metadata
            <<" workspace_gpu0="<<stage<<" max_gpu_alloc="<<total()
            <<" host_plan_scratch_estimate="<<temp_host<<" host_arrays_estimate="<<host_estimate<<"\n";
        for(size_t i=1;i<stages.size();i++)std::cout<<"resident_gpu"<<i<<"="<<residents[i]
            <<" workspace_gpu"<<i<<"="<<stages[i]<<"\n";
    }
};
}
