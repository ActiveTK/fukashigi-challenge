#pragma once
#include "arm_codegen.hpp"
#include <map>

namespace walk::diagonal {
struct EdgeCuts {
    int n,d,extra;
    bool rev;
    EdgeCuts(const Arm& a,int edges,bool reverse=false):n(a.n-1),d(0),extra(0),rev(reverse){
        need(edges>=1&&edges<=4,"invalid sweep edge count");
        int width=std::min(edges,3);
        d=(n+width-1)/width;
        if(edges==4&&n>=10&&(n%3==1||(n%3==2&&a.odd))){
            extra=n%3;
            d=n/3;
        }
    }
    int split(int k)const{
        if(!d)return 0;
        if(!extra)return k*n/d;
        return 3*k+(k>0&&(!rev||extra==2))+(k==d&&(rev||extra==2));
    }
};
struct Face {
    const Arm* arm=nullptr;
    u32 start[6]{},index=absent;
    vector<u32> rank;
    vector<WarpLaunch> enter,leave;
    u32 size()const{return arm->size;}
    u32 vacant()const{return arm->total-arm->size;}
    u32 length(int k)const{return start[k+1]-start[k];}
    void init(const Arm& a){
        arm=&a;
        need(a.size>0 && a.regular,"empty or non-regular diagonal face");
        rank.assign(a.size,absent);
        u32 count=0;
        auto visit=[&](auto&& self,int n,bool odd,int h,u32 mask,u32 word)->void{
            if(h<0||n+a.outer<2*h+int(odd))return;
            if(!n){
                if(!h&&int(odd)==a.outer){
                    u32 i=a.id(mask,word);
                    need(i<a.size&&rank[i]==absent,"non-bijective diagonal order");
                    rank[i]=count++;
                }
                return;
            }
            self(self,n-1,odd,h,mask,word);
            if(n==a.n)start[1]=count;
            mask|=1u<<(n-1);
            if(odd){
                self(self,n-1,false,h,mask,word);
                if(n==a.n)for(int k=2;k<=5;++k)start[k]=count;
            }else for(u32 z=0;z<4;z++){
                self(self,n-1,true,h+int(pop(z))-1,mask,(word<<2)|z);
                if(n==a.n)start[z+2]=count;
            }
        };
        visit(visit,a.n,a.odd,a.a,0,0);
        need(count==a.size&&start[1]==vacant()&&start[5]==count,"bad diagonal dimension");
    }
    void compile(WarpProgram& p,int edges,bool reverse){
        const auto& a=*arm;
        auto& q=reverse?leave:enter;
        if(!q.empty()||a.n==1)return;
        auto& v=p.seq[a.a][!a.odd];
        need(v.empty(),"ambiguous diagonal instruction list");
        EdgeCuts spans(a,edges,reverse);
        for(int i=0;i<spans.d;i++){
            int begin=spans.split(i);
            p.append(a,begin,spans.split(i+1)-begin,reverse,reverse,&rank);
        }
        q.swap(v);
    }
    void publish(vector<u32>& list){
        if(index!=absent)return;
        need(list.size()+rank.size()<absent,"diagonal map too large");
        index=u32(list.size());
        list.insert(list.end(),rank.begin(),rank.end());
    }
};
struct Node {
    Face *in=nullptr,*out=nullptr;
    const Node* sub[5]{};
    struct Group {const Node* x;u32 index,count;};
    struct Missing {u32 offset,rows;};
    vector<Group> groups;
    vector<Missing> zeros;
    static constexpr u32 auxFlag=1u<<31;
    bool dense=false;
    bool slide=false;
    u64 matrix=0;
    u32 extra=0,inner=0;
    bool same()const{return in==out;}
    bool single()const{return in->arm->n==1;}
    u32 padded()const{return (in->size()+31)&~31u;}
    bool overwrite()const{return slide||same();}
    int child(int i)const{return slide&&!in->arm->outer?4-i:i;}
    u32 main()const{return overwrite()?std::max(in->size(),out->size()):in->size()+out->size();}
    u32 tail()const{return dense?padded():extra;}
    u32 raw()const{return main()+extra;}
    u32 work(bool lifted=false)const{
        u32 outer=std::max(in->size(),out->size());
        return main()+std::max(outer,lifted?inner:tail());
    }
    void publish(vector<u32>& list){in->publish(list);out->publish(list);}
    void batch(vector<u32>& list,WarpProgram& p){
        if(dense||single())return;
        struct Pair {u32 v,u,h,k;};
        std::map<const Node*,vector<Pair>> calls;
        u64 allocated=0;
        auto hold=[&](u32 rows){
            auto r=allocated;
            allocated+=rows;
            need(allocated<auxFlag,"too many grouped rows");
            return auxFlag|u32(r);
        };
        auto collect=[&](auto&& self,const Node& x,u32 v,u32 u)->void{
            auto& a=*x.in;auto& b=*x.out;
            auto& set=calls[&x];
            need(set.size()<65535,"too many simultaneous turns; lower --group-turns");
            if(x.dense){
                set.push_back({v,u,0,0});
                return;
            }
            need(!x.single(),"grouped turns need a dense base");
            auto h=hold(a.vacant()),k=x.same()?h:hold(b.vacant());
            set.push_back({v,u,h^auxFlag,k^auxFlag});
            for(int i=0;i<6;i++){
                auto z=i%5;
                auto src=i==5?h:v+a.start[i],dst=i==5?k:u+b.start[i];
                if(auto y=x.sub[z])self(self,*y,src,dst);
                else if(b.length(z))zeros.push_back({dst,b.length(z)});
            }
        };
        collect(collect,*this,0,0);
        u64 peak=allocated;
        for(auto& [x,set]:calls){
            need(list.size()+4*set.size()<absent,"turn offsets too large");
            groups.push_back({x,u32(list.size()),u32(set.size())});
            u64 cursor=allocated;
            for(auto z:set){
                if(x->dense){
                    z.h=u32(cursor);
                    cursor+=x->padded();
                    need(cursor<auxFlag,"fragment offset overflow");
                }
                list.push_back(z.v);list.push_back(z.u);
                list.push_back(z.h);list.push_back(z.k);
            }
            peak=std::max(peak,cursor);
        }
        std::stable_sort(groups.begin(),groups.end(),[](const Group& a,const Group& b){
            return a.x->in->arm->n>b.x->in->arm->n;
        });
        p.grouped=true;
        if(slide)peak+=in->size();
        need(peak<auxFlag,"too many combined rows");
        extra=std::max(extra,u32(peak));
    }
};
struct Order {
    std::map<const Arm*,Face> faces;
    Face* face(const Arm& a){
        auto [it,fresh]=faces.try_emplace(&a);
        auto& p=it->second;
        if(fresh)p.init(a);
        return &p;
    }
    void bind(Node& x,const Arm& a,const Arm& b,bool dense,u64 matrix,
              WarpProgram& p,int edges,bool liftOnly=false){
        need(a.n==b.n&&a.a==b.a&&a.odd==b.odd,"incompatible diagonal arms");
        x.in=face(a);x.out=face(b);x.dense=dense;x.matrix=matrix;
        if(x.single())return;
        for(int k=0;k<5;k++){
            auto y=x.sub[k];
            u32 d=x.in->length(k),n=x.out->length(k);
            need(bool(y)==bool(d&&n),"missing diagonal subproblem");
            if(!y)continue;
            need(d==y->in->size()&&n==y->out->size()&&x.same()==y->same(),"bad diagonal child");
            x.inner=std::max(x.inner,y->tail());
        }
        if(x.slide)for(int i=0;i<=5;i++)
            need(a.outer?x.in->start[i]>=x.out->start[i]:x.in->start[i]<=x.out->start[i],
                 "nonmonotone slide");
        x.extra=(x.overwrite()?std::max(x.in->vacant(),x.out->vacant()):
                 x.in->vacant()+x.out->vacant())+x.inner;
        if(!liftOnly){
            x.in->compile(p,edges,false);
            x.out->compile(p,edges,true);
        }
    }
};

template<class Runner>
void multiply(Runner& r,ptr mat,ptr src,ptr dst,ptr tmp,u32 d,u32 n,u32 pitch,ptr group=0,u32 copies=1){
    auto& g=r.g;
    auto op=r.op;
    u32 w=(d+31)&~31u;
    need(w<=16384,"dense dot product too long");
    void* args[]={&tmp,&src,&d,&w,&pitch,&group};
    g.d.check(g.d.cuLaunchKernel(r.input,w/32,pitch/32,copies,256,1,1,0,nullptr,args,nullptr));
    prof.tick(12);
    void* params[]={&mat,&tmp,&dst,&n,&w,&pitch,&op,&group};
    if(r.basic)g.d.check(g.d.cuLaunchKernel(r.slow,r.grid(u64(n)*pitch),1,copies,256,1,1,0,nullptr,params,nullptr));
    else if(w>=1024&&pitch%(r.c.bits>9?64:128)==0){
        u32 columns=r.c.bits>9?64:128;
        g.d.check(g.d.cuLaunchKernel(r.tiled,u32(updiv(n,64)),pitch/columns,copies,128,1,1,0,nullptr,params,nullptr));
    }else g.d.check(g.d.cuLaunchKernel(r.product,u32(updiv(u64(updiv(n,32))*(pitch/32),4)),
                                       1,copies,128,1,1,0,nullptr,params,nullptr));
    prof.tick(13);
}

template<class Runner> struct Sweep {
    Runner& r;
    u32 pitch;
    u64 stride;
    ptr at(ptr v,u32 row)const{return v+row*stride;}
    void clear(ptr v,u32 n){
        if(n){r.g.d.check(r.g.d.cuMemsetD8_v2(v,0,u64(n)*stride));prof.tick(15);}
    }
    void batch(const Node& x,ptr v,ptr u,ptr tmp){
        auto index=[&](const Node::Group& q){return r.index.x+4ull*q.index;};
        for(auto& z:x.groups)if(!z.x->dense)
            r.program.execute(z.x->in->enter,v,pitch,r.op,r.threads,0,tmp,index(z),z.count);
        for(auto z:x.zeros)
            clear(at(z.offset&Node::auxFlag?tmp:u,z.offset&~Node::auxFlag),z.rows);
        for(auto& z:x.groups)if(z.x->dense)
            multiply(r,r.bank.x+z.x->matrix,v,u,tmp,z.x->in->size(),z.x->out->size(),pitch,index(z),z.count);
        for(auto it=x.groups.rbegin();it!=x.groups.rend();++it)if(!it->x->dense)
            r.program.execute(it->x->out->leave,u,pitch,r.op,r.threads,0,tmp,index(*it)+4,it->count);
    }
    void apply(const Node& x,ptr v,ptr u,ptr tmp,bool raw=false,bool lift=false){
        auto& a=*x.in;auto& b=*x.out;
        if(!raw&&!lift&&x.dense){
            multiply(r,r.bank.x+x.matrix,v,u,tmp,a.size(),b.size(),pitch);
            return;
        }
        if(!lift&&!x.groups.empty()){
            if(x.slide&&v<at(u,b.size())&&u<at(v,a.size())){
                auto hold=at(tmp,x.extra-a.size());
                r.copy(v,hold,a.size(),pitch,0);
                v=hold;
            }
            batch(x,v,u,tmp);
            if constexpr(requires{r.thermal.target;})
                if(r.thermal.target&&now()-r.mark>=.0004)r.pace(true);
            return;
        }
        if(x.single()){
            if(x.same()){
                if(v!=u)r.copy(v,u,a.size(),pitch,0);
                return;
            }
            auto dest=b.size()==2?at(u,1):u;
            if(v!=dest)r.copy(v,dest,1,pitch,0);
            if(b.size()==2)clear(u,1);
            return;
        }
        auto aux=tmp;
        ptr h=tmp,k=x.overwrite()?tmp:at(tmp,a.vacant());
        if(!lift){
            aux=at(tmp,x.extra-x.inner);
            r.program.execute(a.enter,v,pitch,r.op,r.threads,0,h);
        }
        for(int block=0;block<5;block++){
            int z=x.child(block);
            if(auto y=x.sub[z])apply(*y,at(v,a.start[z]),at(u,b.start[z]),aux);
            else if(!x.same())clear(at(u,b.start[z]),b.length(z));
        }
        if(lift)return;
        if(x.sub[0])apply(*x.sub[0],h,k,aux);
        else if(!x.same())clear(k,b.vacant());
        r.program.execute(b.leave,u,pitch,r.op,r.threads,0,k);
    }
    void run(const Node& x,ptr v,bool lift=false){
        r.check(at(v,x.work(lift)));
        auto perm=[&](const Face* p){
            need(p->index!=absent,"unpublished diagonal order");
            return r.index.x+4ull*p->index;
        };
        ptr src=at(v,x.work(lift)-x.main()),dst=x.same()?src:at(src,x.in->size());
        r.copy(src,v,x.in->size(),pitch,1,perm(x.in));
        apply(x,src,dst,v,false,lift);
        r.copy(dst,v,x.out->size(),pitch,0,perm(x.out));
    }
    ptr build(const Node& x,ptr v){
        r.check(at(v,x.raw()));
        ptr u=x.overwrite()?v:at(v,x.in->size());
        apply(x,v,u,at(v,x.main()),true);
        return u;
    }
};
template<class Runner>
Sweep<Runner> sweep(Runner& r,u32 pitch,u32 unit){return {r,pitch,u64(pitch)*unit};}
}
