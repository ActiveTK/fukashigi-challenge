#pragma once
#include "annulus_plan.hpp"

namespace walk::annulus::simd {
struct Skew {
    struct Strip {
        const Ray *from=nullptr,*to=nullptr;
        const Turn *child[5]{};
    };
    Strip edge[5];
    explicit Skew(Network& t,const Turn& x){
        auto& a=*x.v;auto& b=*x.u;
        need(!x.square()&&std::min(a.n,b.n)>=3,"invalid 2 by 1 step");
        t.ray(x.from->n,a.a,a.odd,a.outer).partition();
        t.ray(x.to->n,b.a,b.odd,b.outer).partition();
        auto shorter=[&](const Ray& r,int i)->const Ray*{
            if((r.odd&&i>1)||!r.length(i-1))return nullptr;
            int h=r.a;
            if(!r.odd&&i)h+=int(pop(i-1))-1;
            auto& w=t.ray(r.n-1,h,r.odd!=bool(i),r.outer);
            w.partition();
            need(w.size==r.length(i-1),"bad penultimate channel");
            return &w;
        };
        for(int i=0;i<5;++i){
            auto& z=edge[i];
            z.from=shorter(a,i);
            z.to=shorter(b,i);
            if(!z.from||!z.to)continue;
            for(int j=0;j<5;++j){
                auto f=shorter(*z.from,j),q=shorter(*z.to,j);
                if(!f||!q)continue;
                auto sub=t.turn(f->outer,q->outer,f->n,q->n,f->a,f->odd);
                need(sub&&sub->from==f&&sub->to==q,"bad 2 by 1 subturn");
                z.child[j]=sub;
            }
        }
    }
    template<class F> void children(F take)const{
        for(int i=0;i<5;++i)for(int j=0;j<5;++j)if(auto s=edge[i].child[j]){
            take(*s);
            if(!i&&j)take(*s);
        }
    }
    template<class F> void strip(const Turn& x,F process)const{
        auto& r=x.right()?*x.to:*x.from;
        for(int i=0;i<5;++i){
            auto z=x.right()?edge[i].to:edge[i].from;
            if(!z||!r.length(i-1))continue;
            need(z->clear==r.length(i-1),"bad strip projection");
            process(*z,i-1,false);
            if(!i)process(*z,i-1,true);
        }
    }

    template<class Cell> static void corner(const auto& programs,const Ray& r,
                                             Cell* cells,const auto& op,bool restore){
        u32 tip=1u<<(r.n-2);
        for(u32 code:programs.occupied[r.n][r.outer][r.odd][r.a]){
            if(code&tip)continue;
            u32 t=code&65535,n=code>>16;
            auto lo=cells+r.main[t],aux=cells+r.blocked[t],hi=cells+r.main[t|3*tip];
            for(auto& z:programs.table[r.a][n][n].code){
                auto j=z.x;
                auto kind=z.tag&3,h=z.tag>>4;
                if(restore){
                    auto val=hi[j[2]];
                    if(kind==2)val=op.add(val,hi[j[3]]);
                    if(kind==3){
                        auto ad=hi[j[8]];
                        auto w=h?op.add(ad,op.frac(ad,h)):op.add(ad,ad);
                        auto cap=op.add(hi[j[6]],op.sub(hi[j[7]],w));
                        aux[j[5]]=h?op.add(cap,hi[j[9]]):cap;
                    }
                    aux[j[1]]=val;
                }else{
                    auto update=[&](int k){
                        auto v=aux[j[k+1]];
                        lo[j[k]]=op.add(lo[j[k]],v);
                        aux[j[k+1]]={};
                        return v;
                    };
                    auto v=update(0);
                    if(kind==1)hi[j[3]]=op.sub(hi[j[3]],v);
                    else if(kind==2){
                        hi[j[4]]=op.sub(hi[j[4]],v);
                        hi[j[5]]=op.sub(hi[j[5]],v);
                    }else{
                        hi[j[3]]=op.sub(hi[j[3]],update(4));
                        for(int k=6;k<=8;++k)hi[j[k]]=op.sub(hi[j[k]],v);
                        if(h)hi[j[9]]=op.add(hi[j[9]],op.sub(v,op.frac(v,h)));
                    }
                }
            }
        }
    }
    template<class Cell> void apply(const auto& solver,const Turn& x,Cell* v,
                                    Cell* other,Cell* tmp)const{
        auto& programs=solver.config.programs;
        auto& op=solver.ar;
        bool shrink=x.right();
        auto& a=*x.v;auto& b=*x.u;
        auto left=shrink?v:other;
        auto right=shrink?other:v;
        programs.enter(*x.from,v,op,false);
        if(!shrink){
            std::fill_n(left,a.total,Cell{});
            auto& p=*x.from;
            strip(x,[&](const Ray& z,int k,bool held){
                for(u32 i=0;i<z.clear;++i)tmp[i]=v[(held?p.size:0)+p.rank(k,i)];
                std::fill(tmp+z.clear,tmp+z.size,Cell{});
                programs.enter(z,tmp,op,true);
                for(u32 i=0;i<z.size;++i)left[(held?a.size:0)+a.rank(k,i)]=tmp[i];
            });
            corner(programs,a,left,op,false);
        }
        std::fill_n(right,b.total,Cell{});
        for(int i=0;i<5;++i){
            auto& s=edge[i];
            for(int j=0;j<5;++j)if(auto child=s.child[j]){
                auto turn=[&](bool held){
                    auto src=left+(held?a.size:0),dst=right+(held?b.size:0);
                    for(u32 l=0;l<child->from->size;++l)tmp[l]=src[a.rank(i-1,s.from->rank(j-1,l))];
                    solver.apply(*child,tmp);
                    for(u32 l=0;l<child->to->size;++l)dst[b.rank(i-1,s.to->rank(j-1,l))]=tmp[l];
                };
                turn(false);
                if(!i&&j)turn(true);
            }
        }
        if(shrink){
            corner(programs,b,right,op,true);
            auto& q=*x.to;
            std::fill_n(v,q.total,Cell{});
            strip(x,[&](const Ray& z,int k,bool held){
                for(u32 i=0;i<z.size;++i)tmp[i]=right[(held?b.size:0)+b.rank(k,i)];
                programs.enter(z,tmp,op,true);
                for(u32 i=0;i<z.clear;++i)v[(held?q.size:0)+q.rank(k,i)]=tmp[i];
            });
        }
        programs.leave(*x.to,v,op);
    }
};
}
