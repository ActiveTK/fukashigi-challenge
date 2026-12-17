#pragma once
#include "fold.hpp"

namespace walk {
#include "arm_core.cuh"
inline FusionRing fusion_ring(u32 p,int n) {
    FusionRing op{p,0xffffffffu/p,{}};
    for(u32 d=1;d<=u32((n-2)/4);d++){
        need(std::gcd(d,p)==1,"fusion requires an invertible denominator "+std::to_string(d));
        for(u32 i=1;i<=d;i++)if((i*p+1)%d==0){op.inv[d-1]=((i*p+1)/d)%p;break;}
    }
    return op;
}
inline u32 dual_word(u32 word){
    return ((word&0x55555555u)<<1)|((word&0xaaaaaaaau)>>1);
}
constexpr u32 absent=0xffffffffu;
struct ArmWords {
    vector<u32> all[9][9];
    vector<u32> rank[9];
    explicit ArmWords(bool extended=false){
        for(int m=0;m<8+int(extended);m++){
            rank[m].resize(1u<<(2*m),absent);
            for(u32 q=0;q<rank[m].size();q++){
                int a=0;
                for(int i=0;i<m && a>=0;i++)a+=1-pop((q>>(2*i))&3);
                if(a<0)continue;
                rank[m][q]=u32(all[m][a].size());
                all[m][a].push_back(q);
            }
        }
    }
    static u32 append(u32 word,int m,u32 z){return word|(z<<(2*m));}
    static u32 insert(u32 word,int pos,u32 z){
        u32 lo=(1u<<(2*pos))-1;
        return (word&lo)|(z<<(2*pos))|((word&~lo)<<2);
    }
    static u32 replace(u32 word,int j,u32 x,u32 y){
        u32 lo=(1u<<(2*j))-1;
        return (word&lo)|((x+4*y)<<(2*j))|((word>>(2*j+2))<<(2*j+4));
    }
};
struct Arm {
    int n,a;
    bool odd,regular;
    int outer;
    const ArmWords& w;
    vector<u32> main,blocked;
    u32 size=0,total=0;
    Arm(int width,int height,bool isOdd,const ArmWords& words,bool plain=false,bool strand=false):
                n(width),a(height),odd(isOdd),regular(plain),outer(int(strand)),w(words){
        need(n>0 && n<=16 && (n+outer<=15||(odd&&n+outer<=16)||!w.rank[8].empty()),"arm length out of range");
        auto build=[&](vector<u32>& tab,int d){
            tab.resize(1u<<d,absent);
            for(u32 mask=0;mask<tab.size();mask++)if(((pop(mask)+outer)&1)==odd){
                tab[mask]=total;
                total+=u32(w.all[(pop(mask)+outer)/2][a].size());
            }
        };
        build(main,n);size=total;build(blocked,n-1);
    }
    u32 id(u32 mask,u32 word,bool d=false)const{
        auto off=(d?blocked:main)[mask];
        u32 r=w.rank[(pop(mask)+outer)/2][word];
#ifndef NDEBUG
        need(off!=absent && r!=absent && int((pop(mask)+outer)/2-pop(word))==a,"invalid arm key");
#endif
        return off+r;
    }
    template<class F> void visit(F&& f)const{
        for(u32 mask=0;mask<main.size();mask++)if(main[mask]!=absent){
            int m=(pop(mask)+outer)/2;
            for(u32 word:w.all[m][a])f(mask,word,m,id(mask,word));
        }
    }
    template<class F>void compile_mask(int i,bool rev,u32 t,F&& emit)const{
        u32 bit=1u<<i;
        int nocc=pop(t)+outer,m=nocc/2;
        u32 mask=insert_zero(t,i);
        u32 k=0;
        if(t&bit){
            u32 l=main[mask^(3*bit)],r=main[mask];
            if(rev)std::swap(l,r);
            for(u32 q=0;q<w.all[m][a].size();q++)
                emit(SideOp{{l+q,r+q,blocked[t]+q},0});
            return;
        }
        int s=pop(t&(bit-1))+outer;
        for(u32 word:w.all[m][a]){
            u32 big=mask|3*bit;
            u32 x=main[mask]+k,d=blocked[t]+k;
            ++k;
            if(!s || (s&1)){
                auto at=[&](u32 z){return id(big,w.insert(word,s/2,z));};
                emit(SideOp{{x,d,at(s?2:1),at(s?1:2)},1});
                continue;
            }
            int j=s/2-1;
            u32 z=(word>>(2*j))&3;
            if(z==2)continue;
            u32 h=j-pop(word&((1u<<(2*j))-1));
            auto at=[&](u32 l,u32 r){return id(big,w.replace(word,j,l,r));};
            bool bridge=!regular && s==nocc;
            if(z==0 || z==3){
                u32 sign=(bridge && !(h&1))?(z==3?8:4):0;
                emit(SideOp{{x,d,at(z,1),at(1,z),at(z,2),at(2,z)},2+sign});
            }else {
                u32 other=word^(3u<<(2*j));
                u32 y=id(mask,other),e=id(t,other,true);
                emit(SideOp{{x,d,at(1,1),at(2,2),y,e,at(1,2),at(2,1),at(0,3),h?at(3,0):0},
                           3+4*unsigned(bridge&&(h&1))+16*h});
            }
        }
    }
    template<class F>void compile(int i,bool rev,F&& emit)const{
        for(u32 t=0;t<blocked.size();t++){
            if(blocked[t]!=absent)compile_mask(i,rev,t,emit);
        }
    }
};
struct ArmGroup {
    ArmType type;
    vector<ArmPort> nodes;
    vector<u8> occupied;
};
struct ArmSector {
    Arm l,r;
    u64 begin;
    ArmSector(int width,int a,const ArmWords& w,u64 start):
        l(width,a,true,w),r(width,a,false,w),begin(start){}
    u64 entries()const{return u64(l.total)*r.total;}
    u64 main()const{return u64(l.size)*r.size;}
    u64 loc(u32 i,u32 j)const{return begin+u64(i)*r.total+j;}
};
struct Arms {
    int n;
    ArmWords words;
    vector<ArmSector> group;
    vector<ArmGroup> ports;
    u64 count=0,main=0;
    explicit Arms(int width):n(width/2){
        need(width>=4 && width<=30 && !(width&1),"arms needs even width 4..30");
        for(int a=0;a<=(n-1)/2;a++){
            auto& g=group.emplace_back(n,a,words,count);
            count+=g.entries();main+=g.main();
        }
        need(main*2==states(width),"bad arm dimension");
        need(count*2==states(width)+2*states(width-1)+states(width-2),"bad arm extension");
        ports.resize(17);
        for(u32 m=1u<<(n-1);m-->0;){
            int s=pop(m),len=s?(s-1)/2:0;
            u32 cls=!s?0:(s&1)?1:2;
            for(u32 a=0;a<=u32(len);a++)for(u32 p:words.all[len][a]){
                auto& s0=ports[2*a+cls];
                s0.type={cls,a};
                s0.occupied.push_back((m>>(n-2))&1);
                auto& r=s0.nodes.emplace_back();
                for(auto& y:r.row)for(auto& t:y)t=absent;
                if(cls==1){
                    auto& g=group[a];
                    r.row[0][0]=g.l.id(m,p);
                    r.row[1][0]=g.l.id(m,p,true);
                }
                for(u32 z=0;z<4;z++){
                    if(!s0.type.allows(z))continue;
                    u32 h=s0.type.next(z);
                    if(h>=group.size())continue;
                    auto& g=group[h];
                    u32 full=s?words.append(p,len,z):0;
                    if(cls!=1){
                        r.row[0][z]=g.r.id(m,full);
                        r.row[1][z]=g.r.id(m,full,true);
                    }
                    r.row[2][z]=(cls==1?g.r:g.l).id(m|(1u<<(n-1)),full);
                }
            }
        }
    }
    u64 source()const{return group[0].loc(group[0].l.id(1,0),group[0].r.id(0,0));}
    u64 loc(ArmCell c)const{
#ifndef NDEBUG
        need(c.h<group.size()&&c.row<group[c.h].l.total&&c.col<group[c.h].r.total,"invalid hub location");
#endif
        return group[c.h].loc(c.row,c.col);
    }
};
template<class X>
struct SideRef {
    const SideOp& ins;
    X* x;u64 stride;const FusionRing& op;
    u32 get(u32 k)const{return x[stride*ins.i[k]];}
    void put(u32 k,u32 v){x[stride*ins.i[k]]=X(v);}
    void inc(u32 k,u32 v){put(k,op.add(get(k),v));}
};
template<class X>
struct ArmRef {
    const Arms& table;
    X* x;
    const FusionRing& op;
    u32 get(ArmCell c)const{return x[table.loc(c)];}
    void put(ArmCell c,u32 v){x[table.loc(c)]=X(v);}
    void inc(ArmCell c,u32 v){put(c,op.add(get(c),v));}
};
template<class X>
void arm_pass(const Arms& table,X* x,const FusionRing& op,bool outward){
    for(auto& g:table.group){
        for(bool right:{false,true}){
            const auto& a=right?g.r:g.l;
            u32 step=right?1:g.r.total;
            u32 height=right?g.r.total:1;
            u32 outer=right?(outward?g.l.size:g.l.total):(outward?g.r.total:g.r.size);
            for(int j=0;j<a.n-1;j++){
                int i=outward?a.n-2-j:j;
                a.compile(i,outward,[&](const SideOp& ins){
                    for(u32 k=0;k<outer;k++){
                        SideRef<X> v{ins,x+g.begin+u64(k)*height,step,op};
                        side_apply(ins,v,op,!outward && j==0,outward && i==0);
                    }
                });
            }
        }
    }
}
template<class F>
void for_pair(const Arms& t,F&& f){
    for(int i=0;i<int(t.ports.size());i++)for(int j=0;j<=i;j++){
        auto& u=t.ports[i];auto& v=t.ports[j];
        if(u.nodes.empty()||v.nodes.empty())continue;
        if(u.type.a+2<v.type.a||v.type.a+2<u.type.a)continue;
        f(u,v,i==j);
    }
}
template<class X>
void arm_center(const Arms& t,X* x,const FusionRing& op,bool turn,bool minus){
    ArmRef<X> ref{t,x,op};
    for_pair(t,[&](const ArmGroup& u,const ArmGroup& v,bool tie){
        for(size_t a=0;a<u.nodes.size();a++)
            for(size_t b=0;b<(tie?a+1:v.nodes.size());b++)
                arm_hub(ref,{u.nodes[a],u.type},{v.nodes[b],v.type},tie&&a==b,turn,minus,op);
    });
}
inline u32 arm_code(int m,u32 word,bool even,int a,const FusionRing& ring){
    u32 p=1;
    int h=0;
    for(int j=0;j<m;j++){
        u32 z=(word>>(2*j))&3;
        if(z==3)p=ring.sign(ring.t(p,h-1),true);
        h+=1-pop(z);
    }
    if(even){
        bool flat=m && pop((word>>(2*m-2))&3)==1;
        p=ring.sign(ring.red(p*(a+1)),(a&1)&&!flat);
    }
    return p;
}
template<class X>
u32 arm_form(const Arms& t,const X* x,const FusionRing& op){
    u64 total=0;
    for(auto& g:t.group){
        vector<u32> ri(g.r.size),rw(ri.size());
        g.r.visit([&](u32 mask,u32 word,int m,u32 j){
            ri[j]=g.r.id(mask,dual_word(word));
            rw[j]=arm_code(m,word,true,g.r.a,op);
        });
        g.l.visit([&](u32 mask,u32 word,int m,u32 i){
            u32 dual=g.l.id(mask,dual_word(word));
            u32 weight=arm_code(m,word,false,g.l.a,op);
            u64 sum=0;
            for(u32 j=0;j<g.r.size;j++)sum+=op.red(x[g.loc(i,j)]*u32(x[g.loc(dual,ri[j])]))*rw[j];
            total+=weight*(sum%op.p);
        });
    }
    return u32((2*total)%op.p);
}
template<class X>
vector<u32> arm_cpu(int n,int h,bool half,u32 p){
    Arms t(n);
    auto op=fusion_ring(p,n);
    vector<X> x(t.count);
    int top=half?h/2:h;
    vector<u32> answer[2];u32 form[2]{};
    for(int minus:{0,1}){
        std::fill(x.begin(),x.end(),X(0));
        x[t.source()]=1;
        for(int i=1;i<=top;i++){
            arm_pass(t,x.data(),op,!(i&1));
            if(i&1)arm_center(t,x.data(),op,i<top,minus);
            answer[minus].push_back(op.sign(x[t.source()],minus));
        }
        if(half)form[minus]=arm_form(t,x.data(),op);
    }
    auto result=combine(answer[0],answer[1],p);
    if(half)result.push_back(quarter(form[0],form[1],p));
    return result;
}
}
