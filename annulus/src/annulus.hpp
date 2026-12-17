#pragma once
#include "arms.hpp"
#include <map>
#include <tuple>

namespace walk::annulus {
struct Ray:Arm {
    u32 clear;
    vector<u32> part[4];
    bool split=false;
    Ray(int n,int h,bool odd,int extra,const ArmWords& w):
        Arm(n,h,odd,w,true,extra),clear(total-size){}
    void partition(){
        if(odd||split||n<2)return;
        split=true;
        visit([&](u32 mask,u32 word,int m,u32 i){
            if(i<clear)return;
            need(m && (mask>>(n-1)),"missing last letter");
            u32 z=word>>(2*m-2);
            part[z].push_back(i);
        });
    }
    u32 rank(int z,u32 i)const{return z<0?i:odd?clear+i:part[z][i];}
    u32 length(int z)const{return z<0?clear:odd?size-clear:u32(part[z].size());}
};
struct Turn {
    const Ray *from,*to,*v,*u;
    const Turn* sub[5]{};
    bool square()const{return from->n==to->n;}
    bool single()const{return square()&&from->n==1;}
    bool right()const{return from->n>to->n;}
    bool correct()const{return square()&&sub[0]&&v->size>v->clear&&u->size>u->clear;}
    bool zero()const{return !from->size || !to->size;}
    u32 id=absent;
};
struct Network {
    const int w,h;
    ArmWords words;
    using R=std::tuple<int,int,bool,int>;
    using T=std::tuple<int,int,int,int,int,bool>;
    std::map<R,Ray> rays;
    std::map<T,Turn> turns;
    vector<const Turn*> order;
    struct Cycle {
        const Turn* edge[4]{};
        int closure,level,factor;
        u32 count()const{return edge[0]->from->size;}
    };
    vector<Cycle> cycles;
    Ray& ray(int n,int d,bool odd,int extra){
        return rays.try_emplace({n,d,odd,extra},n,d,odd,extra,words).first->second;
    }
    const Turn* turn(int a,int b,int n,int m,int d,bool odd){
        auto [it,fresh]=turns.try_emplace({a,b,n,m,d,odd});
        Turn& x=it->second;
        if(!fresh)return x.zero()?nullptr:&x;
        x.from=&ray(n,d,odd,a);x.to=&ray(m,d,odd,b);
        if(x.zero())return nullptr;
        int i=n+int(m>n),j=m+int(n>m);
        auto& v=ray(i,d,odd,a);
        auto& u=ray(j,d,odd,b);
        x.v=&v;x.u=&u;
        if(!x.single()){
            v.partition();u.partition();
            for(int z=-1;z<(odd?1:4);z++){
                u32 p=v.length(z),q=u.length(z);
                if(!p||!q)continue;
                int g=d;
                if(!odd&&z>=0)g+=int(pop(unsigned(z)))-1;
                need(0<=g&&g<=7,"invalid subchannel");
                auto y=turn(a,b,i-1,j-1,g,z<0?odd:!odd);
                need(y&&y->from->size==p&&y->to->size==q,"annular lift mismatch");
                x.sub[z+1]=y;
            }
        }
        x.id=u32(order.size());order.push_back(&x);
        return &x;
    }
    Network(int width,int height,int col=0,int row=0,bool both=false):w(width),h(height),words(true){
        need(2<=w&&w<=32&&2<=h&&h<=32,"annular sizes must be 2..32");
        if(!col)col=w/2;
        if(!row)row=h/2;
        need(1<=col&&col<w&&1<=row&&row<h,"invalid central face");
        int n[]={col,row,w-col,h-row};
        for(int i:n)need(i<=16,"a ray exceeds 16 sites");
        bool symmetric=(2*col==w&&2*row==h)||(w==h&&col==row);
        int orientations=!both&&symmetric?1:2;
        for(int closure=0;closure<orientations;closure++){
            int e[]={closure,1-closure,1-closure,closure};
            for(int d=7;d>=0;d--){
                u32 count=absent;
                int start=0;
                for(int j=0;j<4;j++){
                    u32 m=ray(n[j],d,true,e[j]).size;
                    if(m<count){count=m;start=j;}
                }
                if(!count)continue;
                Cycle c{};
                c.closure=closure;c.level=d;
                c.factor=(2/orientations)*(d&1?-1:1)*(d+1);
                for(int k=0;k<4;k++){
                    int i=(start+k)%4,j=(i+1)%4;
                    auto t=turn(e[i],e[j],n[i],n[j],d,true);
                    need(t&&t->from->size>=count,"bad annular cycle");
                    c.edge[k]=t;
                }
                cycles.push_back(c);
            }
        }
    }
    FusionRing ring(u32 p)const{
        int n=std::max(w,h);
        for(auto& [key,r]:rays)n=std::max(n,2*r.n);
        return fusion_ring(p,4*(n/4)+2);
    }
};
struct Scalar {
    using Vec=vector<u32>;
    const Network& t;
    const FusionRing op;
    Scalar(const Network& t,u32 p):t(t),op(t.ring(p)){}
    void sweep(const Ray& a,Vec& v)const{
        v.resize(a.total);
        for(int i=0;i<a.n-1;i++)a.compile(i,false,[&](const SideOp& ins){
            SideRef<u32> x{ins,v.data(),1,op};
            side_apply(ins,x,op,!i,i==a.n-2);
        });
        v.resize(a.size);
    }
    Vec lifted(const Turn& x,const Vec& v,bool blank=false)const{
        Vec y(x.u->size);
        for(int k=0;k<(blank?1:5);k++)if(auto g=x.sub[k]){
            Vec a(g->from->size);
            for(u32 j=0;j<a.size();j++)a[j]=v[x.v->rank(k-1,j)];
            auto b=apply(*g,std::move(a));
            for(u32 j=0;j<b.size();j++)y[x.u->rank(k-1,j)]=b[j];
        }
        return y;
    }
    Vec apply(const Turn& x,Vec v)const{
        need(v.size()==x.from->size,"annular input size");
        if(x.single()){
            if(x.from->outer==x.to->outer||x.from->odd)return v;
            if(x.from->outer)return {v.at(0)};
            return {0,v.at(0)};
        }
        if(!x.square()){
            v.resize(x.v->size);
            if(!x.right())sweep(*x.v,v);
            auto u=lifted(x,v);
            if(x.right())sweep(*x.u,u);
            u.resize(x.to->size);
            return u;
        }
        Vec saved=v;
        sweep(*x.v,v);
        auto u=lifted(x,v);
        sweep(*x.u,u);
        if(x.correct()){
            std::fill(saved.begin(),saved.begin()+x.v->clear,0);
            sweep(*x.v,saved);
            auto q=lifted(x,saved,true);
            sweep(*x.u,q);
            for(u32 i=x.u->clear;i<u.size();i++)u[i]=op.sub(u[i],q[i]);
        }
        return u;
    }
    u32 trace(const Network::Cycle& c,u32 begin,u32 end)const{
        u32 result=0;
        for(u32 i=begin;i<end;i++){
            Vec v(c.count());v[i]=1;
            for(auto a:c.edge)v=apply(*a,std::move(v));
            result=op.add(result,v.at(i));
        }
        return result;
    }
    u32 solve(bool dump=false)const{
        u32 value=0;
        for(auto& c:t.cycles){
            u32 r=trace(c,0,c.count());
            if(dump)std::cerr<<"arc="<<c.closure<<" level="<<c.level<<" size="<<c.count()
                             <<" trace="<<r<<" factor="<<c.factor<<"\n";
            value=op.add(value,op.sign(op.red(r*std::abs(c.factor)),c.factor<0));
        }
        return value;
    }
};
}
