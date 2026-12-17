#pragma once
#include "links.hpp"

namespace walk {
struct Layout {
    int n,c,right,bits;
    u32 na,nb;
    u64 groups=0;
    vector<u64> a0,b0;
    Layout(int width,int center,int b):n(width),c(center),right(n-1-c),bits(b),na(1u<<c),nb(1u<<right) {
        need(c>=1 && right>=1 && c<=22 && right<=22,"bad exterior width");
        need(bits>=8 && bits<=16,"store bits must be 8..16");
        a0.resize(na);
        b0.resize(u64(c+1)*nb);
        vector<u64> row(c+1);
        for(int s=0;s<=c;s++) for(u32 j=0;j<nb;j++) {
            b0[u64(s)*nb+j]=row[s];
            row[s]+=ngroup(s+pop(j));
        }
        for(u32 i=0;i<na;i++) { a0[i]=groups; groups+=row[pop(i)]; }
    }
    u64 bytes() const {return groups*bits*4;}
    static u32 size(int k) { return ways(k|1)*(1+(k&1)); }
    static u32 ngroup(int k) { return (size(k)+31)/32; }
    u64 addr(u32 a,u32 b) const {return a0[a]+b0[u64(pop(a))*nb+b];}
    int fixed(const Phase& p) const {return p.left?right:c;}
    Slice slice(const Phase& p,int s) const {return Slice(n-fixed(p),p.left?0:s,p.left?s:0);}
    struct Tile {u64 m,d; u32 count,groups;};
    static Tile tile(const Slice& sl,bool left,int s,u32 var) {
        int k=s+pop(var);
        u32 m=left ? (var|(((k+1)&1)<<(sl.w-1))) : (var<<1)|((k+1)&1);
        return {sl.off[m>>1],(k&1)?sl.blk[var>>1]:0,ways(k|1),ngroup(k)};
    }
};

inline void put32(u32* z,int bits,const u16* v) {
    if(bits==16){std::memcpy(z,v,64);return;}
    auto* b=reinterpret_cast<u8*>(z);
    for(int i=0;i<32;i++) b[i]=u8(v[i]);
    for(int p=8;p<bits;p++){
        u32 x=0;
        for(int i=0;i<32;i++) x|=u32((v[i]>>p)&1)<<i;
        z[p]=x;
    }
}
inline void get32(const u32* z,int bits,u16* v) {
    if(bits==16){std::memcpy(v,z,64);return;}
    const auto* b=reinterpret_cast<const u8*>(z);
    for(int i=0;i<32;i++) v[i]=b[i];
    for(int p=8;p<bits;p++) for(int i=0;i<32;i++) v[i]|=u16(((z[p]>>i)&1)<<p);
}
template<class V>
inline void transfer_cpu(const Layout& L,const Slice& sl,bool left,u32 fixed,u32* store,V* x,bool save) {
    const int s=pop(fixed);
    for(u32 j=0;j<(1u<<(sl.w-1));j++){
        auto t=Layout::tile(sl,left,s,j);
        u32* ptr=store+L.bits*(left?L.addr(j,fixed):L.addr(fixed,j));
        u32 len=t.count*(t.d?2:1);
        for(u32 q=0;q<len;q+=32,ptr+=L.bits){
            u16 v[32]{};
            if(!save)get32(ptr,L.bits,v);
            for(u32 i=0;i<32 && q+i<len;i++) {
                u64 idx=(q+i<t.count)? t.m+q+i : t.d+(q+i-t.count);
                if(save) v[i]=x[idx]; else x[idx]=V(v[i]);
            }
            if(save)put32(ptr,L.bits,v);
        }
    }
}

inline vector<u32> masks(int w,int s){
    vector<u32> a;
    for(u32 i=0;i<(1u<<w);i++) if(pop(i)==s) a.push_back(i);
    return a;
}
}
