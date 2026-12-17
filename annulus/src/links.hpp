#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace walk {
using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using std::vector;
using std::string;
inline void need(bool ok, const string& msg) { if (!ok) throw std::runtime_error(msg); }
inline double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
constexpr int NMAX = 30;
inline int pop(u32 m) { return std::popcount(m); }
constexpr u32 cat[] = {1,1,2,5,14,42,132,429,1430,4862,16796,58786,208012,742900,2674440,9694845,35357670};
inline u32 ways(int k) { return (k & 1) ? cat[(k+1)/2] : 0; }
inline u64 choose(int a,int b) {
    if (b<0 || b>a) return 0;
    u64 x=1;
    for(int i=1;i<=b;i++) x=x*(a-i+1)/i;
    return x;
}
inline u64 states(int w,int fixed=0) {
    u64 s=0;
    for(int i=0;i<=w;i++) s+=choose(w,i)*ways(i+fixed);
    return s;
}
inline u32 insert_zero(u32 mask, int i) {
    u32 lo=(1u<<i)-1;
    return (mask&lo)|((mask&~lo)<<1);
}

struct Ballot {
    u32 f[33][35]{};
    Ballot() {
        f[0][0]=1;
        for(int n=1;n<=31;n++)
            for(int h=0;h<=n;h++) f[n][h]=f[n-1][h+1]+(h?f[n-1][h-1]:0);
    }
    inline u32 unrank(int k, u32 v) const {
        u32 bits=0;
        for(int i=0,h=1;i<k;i++){
            u32 a=h ? f[k-i-1][h-1] : 0;
            if(v<a) --h;
            else { v-=a; bits|=1u<<i; ++h; }
        }
        return bits;
    }
    inline u32 rank(int k, u32 bits) const {
        u32 v=0;
        for(int i=0,h=1;i<k;i++) {
            if((bits>>i)&1) { if(h) v+=f[k-i-1][h-1]; ++h; }
            else --h;
        }
        return v;
    }
    inline u32 reduce(int k,u32 bits,int i) const {
        u32 pair=(bits>>i)&3;
        if(pair==3) {
            int d=1,j=i+2;
            for(;d;j++) d+=((bits>>j)&1)?1:-1;
            bits^=1u<<(j-1);
        } else if(pair==0) {
            int d=1,j=i-1;
            for(;d;j--) d+=((bits>>j)&1)?-1:1;
            bits^=1u<<(j+1);
        }
        u32 low=(1u<<i)-1;
        return rank(k,(bits&low)|((bits>>2)&~low));
    }
};

constexpr int fullDepth=15;
struct DepthCounts {
    u32 limit[16][16]{};
    constexpr DepthCounts(){
        u64 d[16][16]{};
        for(int h=0;h<=15;h++)d[h][0]=1;
        for(int h=1;h<=15;h++)for(int n=1;n<=15;n++)
            for(int i=0;i<n;i++)d[h][n]+=d[h-1][i]*d[h][n-1-i];
        for(int h=1;h<=15;h++)for(int n=1;n<=15;n++){
            u64 value=0;
            for(int a=0;a<n;a++){
                int b=n-1-a;
                value+=d[h-1][a]*d[h][b]+(d[h][a]-d[h-1][a])*d[h-1][b];
            }
            limit[h][n]=u32(value);
        }
    }
};
inline constexpr DepthCounts depthCounts{};
inline u32 active_links(int k,int depth){
    return (k&1)?depthCounts.limit[depth][(k+1)>>1]:0;
}
inline int row_depth(int row,bool prune){
    return prune?std::min(fullDepth,row):fullDepth;
}
inline u64 active_states(int w,int fixed,int depth){
    u64 result=0;
    for(int j=0;j<=w;j++)result+=choose(w,j)*active_links(j+fixed,depth);
    return result;
}
struct DepthOrder {
    vector<u32> index[31];
    static int depth(u32 bits,int k){
        int level=1,l=1,r=0;
        bool left=true;
        for(int i=0;i<k;i++){
            level+=((bits>>i)&1)?1:-1;
            if(!level)left=false;
            if(left)l=std::max(l,level);
            else r=std::max(r,level);
        }
        return std::min(std::max(l,r),std::max(l-1,r+1));
    }
    void build(int n){
        Ballot B;
        for(int k=1;k<=n;k+=2){
            int m=int(ways(k));
            auto& v=index[k];
            v.resize(m);
            #pragma omp parallel for schedule(static) if(m>=50000)
            for(int j=0;j<m;j++)v[j]=u32(depth(B.unrank(k,j),k));
            u32 start[16]{};
            for(int h=1;h<=15;h++)start[h]=active_links(k,h-1);
            for(u32& q:v)q=start[q]++;
            for(int h=1;h<=15;h++)need(start[h]==active_links(k,h),"inconsistent depth histogram");
            need(active_links(k,15)==ways(k),"incomplete depth order");
        }
    }
    u32 rank(int k,u32 q)const{return index[k].empty()?q:index[k][q];}
};
struct Maps {
    DepthOrder order;
    static constexpr u32 stride=32;
    u32 base[stride*stride]{};
    vector<u32> data;
    static u64 entries(int n) {
        u64 s=0;
        for(int k=1;k+2<=n;k+=2) s+=u64(k+1)*(ways(k)+1+ways(k+2));
        return s;
    }
    void build(int n,bool prune=false) {
        Ballot B;
        need(n>=1 && n<=NMAX,"bad table width");
        if(prune)order.build(n);
        data.resize(entries(n));
        u64 offset=0;
        for(int k=1;k+2<=n;k+=2) {
            const u32 small=ways(k),big=ways(k+2);
            const u32 len=small+1+big;
            for(int i=0;i<=k;i++) base[k*stride+i]=u32(offset)+i*len;
            vector<u32> all(big);
            #pragma omp parallel for schedule(static) if(big>=200000)
            for(int q=0;q<int(big);q++) all[q]=B.unrank(k+2,q);
            #pragma omp parallel for schedule(dynamic,1) if(big>=5000)
            for(int i=0;i<=k;i++) {
                u32* a=data.data()+base[k*stride+i];
                u32* z=a+small+1;
                vector<u32> loc(big);
                for(u32 q=0;q<big;q++) {
                    u32 y=order.rank(k,B.reduce(k,all[q],i));
                    loc[q]=y;
                    ++a[y+1];
                }
                for(u32 q=0;q<small;q++) a[q+1]+=a[q];
                for(u32 q=0;q<big;q++) {
                    u32 y=loc[q];
                    if(((all[q]>>i)&3)==1) z[a[y]]=order.rank(k+2,q);
                }
                for(u32 q=0;q<big;q++) {
                    u32 y=loc[q];
                    if(((all[q]>>i)&3)!=1) z[--a[y+1]]=order.rank(k+2,q);
                }
                for(u32 q=1;q<small;q++) a[q]=a[q+1]-1;
                a[small]=big;
            }
            offset+=u64(k+1)*len;
        }
    }
};

struct Slice {
    int w,l,r;
    u64 main,aux,total;
    vector<u64> off,blk;
    Slice(int width,int left,int right):w(width),l(left),r(right),
        main(states(w,l+r)),aux(states(w-1,l+r)),total(main+aux) {}
    void index() {
        need(w>=2 && w<=26,"slice width out of range");
        off.resize(1u<<(w-1)); blk.resize(1u<<(w-2));
        u64 a=0,b=main;
        for(u32 i=0;i<off.size();i++) {
            int k=pop(i)+l+r;
            u32 count=ways(k|1);
            off[i]=a; a+=count;
            if(i<blk.size()) { blk[i]=b; b+=count; }
        }
        need(a==main && b==total,"slice index inconsistent");
    }
    u32 mask(u32 i) const { return (i<<1)|((pop(i)+l+r+1)&1); }
    u64 src() const {return off[0];}
    u64 dst() const {return off[1u<<(w-2)];}
};

struct Step {
    int i;
    bool rev;
    bool first;
    bool last;
    int row;
    int depth=fullDepth;
    int pivot=0;
};
template<class F> inline void visit_steps(const vector<Step>& v,bool paired,F&& apply){
    for(size_t i=0;i<v.size();i++){
        const auto& a=v[i];
        bool two=paired && !a.last && i+1<v.size() && !v[i+1].last &&
                 !v[i+1].first && a.rev==v[i+1].rev && a.depth==v[i+1].depth &&
                 v[i+1].i==a.i+(a.rev?-1:1);
        apply(a,two);
        if(two)++i;
    }
}
inline vector<Step> direct_steps(int w,int rows,bool snake,bool prune=false,bool middle=false) {
    vector<Step> v;
    v.reserve(u64(w-1)*rows+(middle?w/2:0));
    for(int row=1;row<=rows;row++) {
        bool rev=snake && !(row&1);
        for(int j=0;j<w-1;j++) {
            bool last=j==w-2;
            v.push_back({rev?w-2-j:j,rev,j==0,last,last?row:0,row_depth(row,prune)});
        }
    }
    if(middle)for(int i=0;i<w/2;i++){
        bool pivot=i+1==w/2;
        v.push_back({i,false,i==0,pivot,0,row_depth(rows+1,prune),pivot?((w&1)?1:2):0});
    }
    return v;
}

struct Phase { bool left; int row; vector<Step> steps; };
inline vector<Phase> phases(int n,int c,int height) {
    need(c>=1 && c<=n-2,"central vertex must be internal");
    vector<Phase> v;
    for(int q=0;q<=height;q++) {
        bool left=!(q&1);
        int len=left?c:n-1-c;
        Phase p{left,q,{}};
        if(q>0) for(int j=0;j<len;j++) {
            bool last=j==len-1;
            p.steps.push_back({left?len-1-j:j,left,false,last,last?q:0});
        }
        if(q<height) for(int j=0;j<len;j++)
            p.steps.push_back({left?j:len-1-j,!left,j==0,false,0});
        v.push_back(std::move(p));
    }
    return v;
}
}
