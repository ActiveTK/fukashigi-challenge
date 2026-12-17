#pragma once
#include "cpu.hpp"
#include "join.hpp"
#include <memory>

namespace walk {
inline u32 reverse_bits(u32 x,int w) {
    u32 y=0;
    for(int i=0;i<w;i++) y=(y<<1)|((x>>i)&1);
    return y;
}
inline u32 join_reverse(u32 mask,int w,bool edge){
    u32 r=reverse_bits(mask,w);
    if(edge){
        const u32 pair=3u<<(w/2-1);
        r=(r&~pair)|(mask&pair);
    }
    return r;
}
struct Reflection {
    vector<u32> data;
    u32 base[32]{};
    void build(int n,const DepthOrder* order=nullptr) {
        Ballot B;
        for(int k=1;k<=n;k+=2){
            u32 count=ways(k);
            base[k]=u32(data.size());
            data.resize(data.size()+count);
            u32* tab=data.data()+base[k];
            #pragma omp parallel for schedule(static) if(count>=100000)
            for(int j=0;j<int(count);j++){
                u32 b=B.unrank(k,j);
                int h=1,t=0;
                for(;h;t++) h+=((b>>t)&1)?1:-1;
                u32 rev=reverse_bits(~(b^(1u<<(t-1))),k);
                u32 q=B.rank(k,rev);
                if(order)tab[order->rank(k,j)]=order->rank(k,q);
                else tab[j]=q;
            }
            for(u32 j=0;j<count;j++)
                if(tab[j]>=count || tab[tab[j]]!=j)throw std::logic_error("invalid reflection");
        }
    }
};
constexpr int seamK[5]={0,1,1,2,1};
inline u32 reverse2(u32 x){ return ((x&1)<<1)|(x>>1); }
struct FoldLayout {
    int n,r,s,bits;
    u32 na,nb;
    u64 groups=0,raw=0;
    vector<u64> a0,b0;
    vector<u32> ra,rb;
    vector<u32> z0;
    static int outer(int n){return (n-3)/4;}
    int middle()const{return n-4-2*r;}
    int fixed(bool inner)const{return inner?2*r:middle();}
    u64 symmetric(bool padded)const{
        if(!(n&1))return 0;
        u64 t=0;
        for(int i=0;i<=r+s;i++)for(int c:seamK){
            u64 z=ways(2*i+1+2*c);
            t+=choose(r+s,i)*(padded?(z+31)/32:z);
        }
        return t;
    }
    static u32 zkey(int k,bool same,int x,int y){return ((k*2+int(same))*5+x)*5+y;}
    FoldLayout(int width,int rim,int depth):n(width),r(rim),s(n/2-r-2),bits(depth),
        na(1u<<(2*r)),nb(1u<<(n-4-2*r)){
        need(r>=1 && s>=1 && r<=9 && s<=9,"invalid fold geometry");
        need(bits>=8 && bits<=16,"invalid fold precision");
        a0.resize(na);b0.resize(u64(2*r+1)*2*nb);
        ra.resize(na);rb.resize(nb);
        for(u32 a=0;a<na;a++)ra[a]=reverse_bits(a,2*r);
        for(u32 b=0;b<nb;b++)rb[b]=reverse_bits(b,middle());
        z0.resize((n-3)*2*25);
        vector<u64> lens((n-3)*2),unpacked((n-3)*2);
        for(int k=0;k<=n-4;k++)for(int same=0;same<=1;same++) {
            for(int i=0;i<5;i++)for(int j=0;j<5;j++){
                if(same && i>j)continue;
                u32 z=ways(k+seamK[i]+seamK[j]);
                int slot=2*k+same;
                z0[zkey(k,same,i,j)]=u32(lens[slot]);
                lens[slot]+=(z+31)/32;unpacked[slot]+=z;
            }
        }
        vector<u64> span(2*(2*r+1)),num(span.size());
        for(int i=0;i<=2*r;i++)for(int pa=0;pa<=1;pa++){
            unsigned u=2*i+pa;
            for(u32 b=0;b<nb;b++){
                if(pa && b>rb[b]) continue;
                int t=2*(i+pop(b))+(pa && b==rb[b]);
                b0[u64(u)*nb+b]=span[u];span[u]+=lens[t];num[u]+=unpacked[t];
            }
        }
        for(u32 a=0;a<na;a++)if(a<=ra[a]){
            unsigned u=2*pop(a)+(a==ra[a]);
            a0[a]=groups; groups+=span[u]; raw+=num[u];
        }
        need(raw*2==states(n)+2*states(n-2,1)+states(n-4,2)+symmetric(false),"folded length mismatch");
    }
    u64 bytes() const {return groups*bits*4;}
    u64 live_bytes(int depth)const{
        auto chunks=[depth](int k){return (active_links(k,depth)+31)/32;};
        u64 sum=0;
        for(int k=0;k<=n-4;k++)for(int x:seamK)for(int y:seamK)
            sum+=choose(n-4,k)*chunks(k+x+y);
        if(n&1)for(int i=0;i<=r+s;i++)for(int x:seamK)
            sum+=choose(r+s,i)*chunks(2*i+1+2*x);
        need(!(sum&1) && sum/2<=groups,"invalid live depth");
        return (sum/2)*bits*4;
    }
    struct Key {u64 offset;bool reflect;};
    Key address(u32 a,u32 b,int x,int y) const {
        bool eq=a==ra[a],same=eq && b==rb[b];
        bool rev=a>ra[a] || (eq && b>rb[b]) || (same && x>y);
        if(rev){a=ra[a];b=rb[b];std::swap(x,y);}
        int k=pop(a)+pop(b);
        return {a0[a]+b0[(u64(2*pop(a)+eq)<<middle())+b]+z0[zkey(k,same,x,y)],rev};
    }
    vector<u32> frozen(bool inner,int weight) const {
        vector<u32> z;
        auto& rev=inner?ra:rb;
        for(u32 m=0;m<rev.size();m++) if(m<=rev[m] && pop(m)==weight) z.push_back(m);
        return z;
    }
};

enum Special : unsigned { NORMAL=0, RESTORE=8, MEET=16, CENTRE_TURN=48, END_TURN=64 };
struct Operation {
    int i=0;
    u32 flags=0;
    bool shorter=false,right=false;
};
struct FoldPhase {
    bool inner;
    int row;
    vector<Operation> seq;
    int sample=-1;
    int depth(int step,bool prune)const {
        if(!prune)return fullDepth;
        bool newRow=step+1>sample||(seq[step].flags&248u)==CENTRE_TURN||
                    (seq[step].flags&248u)==END_TURN;
        return row_depth(row+int(newRow),true);
    }
    int pair_stride(int k)const{
        const auto& a=seq[k];
        if(a.shorter || (a.flags&250u))return 0;
        int d=(!a.right || inner)?2:1;
        if(k+2*d>int(seq.size()) || (k<sample && k+2*d>=sample))return 0;
        for(int u=0;u<d;u++){
            const auto& x=seq[k+u];
            const auto& y=seq[k+u+d];
            if(x.shorter!=bool(u) || y.shorter!=bool(u) ||
               x.right!=a.right || y.right!=a.right ||
               (x.flags&255u)!=(a.flags&255u) || y.flags!=(x.flags&~1u) ||
               y.i!=x.i+((x.flags&4)?-1:1))return 0;
            u32 check=x.flags>>8;
            if(check && check<u32(std::min(x.i,y.i)+3))return 0;
        }
        return d;
    }
    template<class F> void each(bool paired,F&& apply)const{
        for(int k=0;k<int(seq.size());){
            int d=paired?pair_stride(k):0;
            if(d){
                for(int i=0;i<d;i++)apply(k+i,true);
                k+=2*d;
            }else apply(k++,false);
        }
    }
    FoldPhase(const FoldLayout& l,int t,int height):inner(t&1),row(t){
        int half=(inner?l.s:l.r)+2;
        int w=l.n-l.fixed(inner);
        auto left=[&](int i,bool rev,u32 flags){
            u32 z=flags+(rev?4:0);
            seq.push_back({i,z,false,false});
            int check=inner?w-3:half-1;
            seq.push_back({i,z+(u32(check+1)<<8),true,false});
        };
        auto right=[&](int i,bool rev,u32 flags){
            int pos=w-2-i;
            u32 z=flags+(rev?0:4);
            seq.push_back({pos,z,false,true});
            if(inner)seq.push_back({pos-1,z,true,true});
        };
        if(t>0){
            if(inner){
                left(0,false,RESTORE);
                for(int i=1;i<half-1+(w&1);i++)left(i,false,NORMAL);
                right(0,false,RESTORE);
                for(int i=1;i<half-1;i++)right(i,false,NORMAL);
                seq.push_back({w-half-1,t==height?MEET:CENTRE_TURN,false,false});
            } else {
                left(half-2,true,RESTORE);
                for(int i=half-3;i>=0;i--)left(i,true,i==0?2:0);
                right(half-2,true,RESTORE);
                for(int i=half-3;i>0;i--)right(i,true,NORMAL);
                right(0,true,t==height?2u:END_TURN);
            }
            sample=int(seq.size());
        }
        if(t<height){
            if(inner){
                for(int i=half-2;i>=0;i--)right(i,true,NORMAL);
                for(int i=half-2+(w&1);i>=0;i--)left(i,true,NORMAL);
            } else {
                for(int i=t?1:0;i<=half-2;i++)right(i,false,i==0?1:0);
                for(int i=0;i<=half-2;i++)left(i,false,i==0?1:0);
            }
        }
    }
};

struct FoldSlice {
    bool inner;
    int fixed,weight,w;
    Slice full,shorter;
    u64 total;
    FoldSlice(const FoldLayout& l,bool direction,int k):
        inner(direction),fixed(l.fixed(direction)),weight(k),w(l.n-fixed),
        full(w,0,k),shorter(w-1,0,k),
        total(full.main+2*full.aux+shorter.aux) {}
    void index(){full.index();shorter.index();}
    u64 head(bool x,bool y) const {
        if(!x&&!y)return 0;
        return full.main+(x?(y?2:0):1)*full.aux;
    }
    u64 local(u32 var,int x,int y,bool save) const {
        (void)save;
        int a=(w-4)/2;
        int i=inner?0:a, j=w-2-i;
        u32 mask=inner?(var<<2):((var&((1u<<a)-1))|((var>>a)<<(a+4)));
        u32 left=(x==4)?2u:u32(x);
        u32 right=(y==4)?2u:reverse2(y);
        mask|=(left<<i)|(right<<j);
        if(y==4)mask=(mask&((1u<<j)-1))|((mask>>(j+1))<<j);
        if(x==4)mask=(mask&((1u<<i)-1))|((mask>>(i+1))<<i);
        u64 start=head(x==4,y==4);
        if(x==4 && y==4)return start+shorter.blk[mask>>1]-shorter.main;
        return start+(x==4||y==4?shorter:full).off[mask>>1];
    }
    int prefix(const FoldLayout& l,bool right,u32 frozen) const {
        return inner?pop(frozen&((1u<<l.r)-1)):(right?weight:0);
    }
    u64 answer_index()const{return inner?full.src():full.dst();}
    u64 source_index()const{return full.src();}
};

template<class V>
inline void fold_transfer(const FoldLayout& l,const Reflection& ref,const FoldSlice& f,
        u32 fixed,u32* store,V* x,bool save,int sign,u32 p,bool initial=false,int depth=fullDepth) {
    int w=f.w-4;
    for(u32 var=0;var<(1u<<w);var++){
        u32 a=f.inner?fixed:var,b=f.inner?var:fixed;
        int ext=pop(a)+pop(b);
        for(int i=0;i<5;i++)for(int j=0;j<5;j++){
            int k=ext+seamK[i]+seamK[j];
            u32 len=active_links(k,depth);
            if(!len)continue;
            auto key=l.address(a,b,i,j);
            if(save && key.reflect && (f.inner?a==l.ra[a]:b==l.rb[b]))continue;
            u32* data=store+key.offset*l.bits;
            V* dst=x+f.local(var,i,j,save);
            for(u32 q=0;q<len;q+=32,data+=l.bits){
                u16 v[32]{};
                if(!save && (!initial || b==0))get32(data,l.bits,v);
                for(u32 z=0;z<32 && q+z<len;z++){
                    u32 y=key.reflect?ref.data[ref.base[k]+q+z]:q+z;
                    u32 val=save?dst[y]:v[z];
                    if(key.reflect && sign<0 && val)val=p-val;
                    if(save)v[z]=V(val);else dst[y]=V(val);
                }
                if(save)put32(data,l.bits,v);
            }
        }
    }
}

template<class V>
inline void fold_step(const FoldLayout& l,const Maps& maps,const FoldSlice& f,u32 fixed,
        const Operation& z,V* x,u32 p,int depth=fullDepth,bool two=false) {
    const Slice& s=z.shorter?f.shorter:f.full;
    V* xx=x+(z.shorter?f.head(z.right,!z.right):0);
    const auto offD=z.right?f.full.aux:0;
    int i=z.i,prefix=f.prefix(l,z.right,fixed);
    bool rev=z.flags&4,first=z.flags&1,last=z.flags&2;
    auto mode=z.flags&248u,check=z.flags>>8;
    if(two){
        update_pair(s,maps,xx,ScalarArith(p),Step{i,rev,first,false,0,depth},offD,prefix,check);
        return;
    }
    int size=int(s.blk.size());
    #pragma omp parallel for schedule(dynamic,16) if(s.aux>250000)
    for(int idx=0;idx<size;idx++){
        u32 t=s.mask(idx),m=insert_zero(t,i);
        if(check && !((t>>(check-1))&1))continue;
        int k=pop(t)+f.weight;
        u32 count=active_links(k,depth);
        V* d=xx+s.blk[idx]+offD;
        bool mid=mode==MEET || mode==CENTRE_TURN;
        V* dr=mid?d+f.full.aux:nullptr;
        if(t&(1u<<i)){
            if(mode==RESTORE)continue;
            V* a=xx+s.off[(m^(3u<<i))>>1];
            V* b=xx+s.off[m>>1];
            if(rev)std::swap(a,b);
            for(u32 q=0;q<count;q++){
                u32 av=a[q],bv=b[q],y=av+bv;
                if(mid){
                    a[q]=V((y+dr[q])%p);b[q]=V((y+d[q])%p);
                    if(mode==CENTRE_TURN){d[q]=a[q];dr[q]=b[q];}
                }else if(mode==END_TURN){
                    b[q]=V((y+d[q])%p);a[q]=V((y+b[q])%p);d[q]=V(y%p);
                }
                else {
                    b[q]=V((y+(first?0:d[q]))%p);
                    if(last)a[q]=V(y%p);else d[q]=V(bv);
                }
            }
        } else {
            V* a=xx+s.off[m>>1];
            V* b=xx+s.off[(m|(3u<<i))>>1];
            u32 low=(1u<<i)-1,shortMask=(t&low)|((t>>1)&~low);
            V* both=mid?x+f.head(false,true)+f.shorter.blk[shortMask>>1]:nullptr;
            auto ptr=maps.data.data()+maps.base[k*32+prefix+pop(t&low)];
            auto tab=ptr+ways(k)+1;
            for(u32 q=0;q<count;q++){
                u32 v=a[q],sum=0;
                for(u32 j=ptr[q]+1;j<ptr[q+1];j++)sum+=b[tab[j]];
                if(mode==RESTORE){d[q]=V(sum%p);continue;}
                u32 cup=tab[ptr[q]];
                u32 inserted=b[cup]+v;
                if(mid){
                    a[q]=V((v+d[q]+dr[q]+both[q]+sum)%p);
                    if(mode==CENTRE_TURN){
                        inserted+=a[q];
                        d[q]=dr[q]=0;both[q]=V(sum%p);
                    }
                }else if(mode==END_TURN){
                    a[q]=V((v+d[q]+sum)%p);inserted+=a[q];d[q]=V(sum%p);
                }else {
                    a[q]=V((v+(first?0:d[q])+(last?sum:0))%p);
                    if(!last)d[q]=V(sum%p);
                }
                b[cup]=V(inserted%p);
            }
        }
    }
}

inline vector<u32> combine(const vector<u32>& plus,const vector<u32>& minus,u32 p) {
    need((p&1) && plus.size()==minus.size(),"reflection requires an odd modulus");
    vector<u32> out;
    for(size_t i=0;i<plus.size();i++){
        u32 v=(plus[i]+minus[i])%p;
        out.push_back((v+(v&1)*p)/2);
    }
    return out;
}

template<class V>
inline u32 form_cpu(const FoldLayout& l,const JoinData& data,const FoldSlice& f,u32 fixed,const V* x,u32 p,
        vector<u16>& a,vector<u16>& b){
    u64 total=0;
    if(f.full.main<100000){
        for(u32 i=0;i<f.full.off.size();i++)
            total+=data.quadratic((pop(i)+f.weight)|1,x+f.full.off[i],a,b,p);
    } else {
        #pragma omp parallel reduction(+:total)
        {
            vector<u16> c,d;
            #pragma omp for schedule(dynamic,8)
            for(int i=0;i<int(f.full.off.size());i++)
                total+=data.quadratic((pop(i)+f.weight)|1,x+f.full.off[i],c,d,p);
        }
    }
    bool same=fixed==(f.inner?l.ra[fixed]:l.rb[fixed]);
    return u32((same?total:2*total)%p);
}
template<class V>
inline vector<u32> direct_join_cpu(const Job& j,const Maps& maps,const Reflection& ref,
        const JoinData& join,u32 p) {
    Slice sl(j.n,0,0);
    sl.index();
    vector<V> x(sl.total);
    x[sl.src()]=1;
    vector<u32> out;
    cpu_rows(j,sl,maps,x.data(),p,out);
    auto pairform=[&](const vector<u64>& off,int width){
        u64 plus=0,minus=0;
        #pragma omp parallel reduction(+:plus,minus) if(sl.main>=100000)
        {
            vector<u16> input,a,b;
            #pragma omp for schedule(dynamic,8)
            for(int i=0;i<int(off.size());i++){
                u32 m=sl.mask(i);
                if(j.edge_middle()&&width!=j.n&&!(m&(1u<<(width/2))))continue;
                u32 r=join_reverse(m,width,j.edge_middle()&&width==j.n);
                if(m>r)continue;
                int k=pop(m);
                input.resize(ways(k));
                auto left=x.data()+off[i],right=x.data()+off[r>>1];
                auto rev=ref.data.data()+ref.base[k];
                u32 weight=m==r?1:2;
                for(u32 q=0;q<input.size();q++)input[q]=u16(subp(left[q]+right[rev[q]],p));
                plus+=weight*join.quadratic(k,input.data(),a,b,p);
                for(u32 q=0;q<input.size();q++)input[q]=u16(subp(left[q]+p-right[rev[q]],p));
                minus+=weight*join.quadratic(k,input.data(),a,b,p);
            }
        }
        return quarter(u32(plus%p),u32(minus%p),p);
    };
    u32 value=pairform(sl.off,j.n);
    if(j.middle())value=subp(value+p-pairform(sl.blk,j.n-1),p);
    out.push_back(value);
    return out;
}
template<class V>
inline vector<u32> fold_cpu(const Job& j,const Maps& maps,const FoldLayout& l,const Reflection& ref,
        u32 p,const JoinData* join=nullptr) {
    u64 peak=0;
    for(bool in:{false,true})peak=std::max(peak,FoldSlice(l,in,l.fixed(in)).total*sizeof(V));
    need(l.bytes()+peak+(maps.data.size()+ref.data.size())*4<=j.limit,"folded CPU memory budget exceeded");
    vector<u32> store(l.groups*l.bits);
    int height=j.steps();
    vector<u32> res[2]={vector<u32>(height),vector<u32>(height)};
    u32 form[2]{};
    vector<u16> a,b;
    for(int e=0;e<2;e++){
        int sign=1-2*e;
        for(int t=0;t<=height;t++){
            FoldPhase ph(l,t,height);
            double start=now();
            int fixed=l.fixed(ph.inner);
            for(int weight=0;weight<=fixed;weight++){
                if(t==0 && weight!=0)continue;
                if(t==height && !join && weight!=int(ph.inner))continue;
                FoldSlice f(l,ph.inner,weight);
                f.index();
                vector<V> x(f.total);
                for(u32 m:l.frozen(ph.inner,weight)) {
                    if(t==height && !join && m!=u32(ph.inner))continue;
                    if(t==0){
                        x[f.full.src()]=1;
                        x[f.full.dst()]=V(e?p-1:1);
                    } else {
                        int depth=row_depth(t,j.prune);
                        if(depth<(j.n-1)/2)std::fill(x.begin(),x.end(),0);
                        fold_transfer(l,ref,f,m,store.data(),x.data(),false,sign,p,t==1,depth);
                    }
                    ph.each(!j.single,[&](int k,bool two){
                        fold_step(l,maps,f,m,ph.seq[k],x.data(),p,ph.depth(k,j.prune),two);
                        if(k+1==ph.sample && m==u32(ph.inner)){
                            u32 y=x[f.answer_index()];
                            res[e][t-1]=ph.inner && e && y?p-y:y;
                        }
                    });
                    if(t<height)fold_transfer(l,ref,f,m,store.data(),x.data(),true,sign,p,false,row_depth(t+1,j.prune));
                    else if(join)form[e]=(form[e]+form_cpu(l,*join,f,m,x.data(),p,a,b))%p;
                }
            }
            if(j.verbose)std::cerr<<"sign "<<sign<<" phase "<<t<<" "<<now()-start<<" s\n";
        }
    }
    auto out=combine(res[0],res[1],p);
    if(join)out.push_back(quarter(form[0],form[1],p));
    return out;
}
}
