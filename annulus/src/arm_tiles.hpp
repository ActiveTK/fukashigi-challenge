#pragma once
#include "arm_formula.hpp"
#include <map>
#include <tuple>

namespace walk {
struct ArmCounts {
    u32 count[2][17][18]{};
    static int lower(int f,int z){
        if(f&1)return f-1;
        return f+2*pop(u32(z))-1;
    }
    ArmCounts(){
        for(int e=0;e<2;++e){
            count[e][0][e]=1;
            for(int n=1;n<=16;++n)for(int f=0;f<=n+e;++f){
                auto& x=count[e][n][f];
                x=count[e][n-1][f];
                for(int z=0;z<(f&1?1:4);++z)x+=size(n-1,lower(f,z),e);
            }
        }
    }
    u32 size(int n,int f,int e)const{
        return f<0||f>n+e?0:count[e][n][f];
    }
    u32 rank(const Arm& a,u32 mask,u32 word)const{
        int e=a.outer,s=pop(mask)+e,f=2*a.a+int(a.odd);
        u32 result=0;
        for(int i=a.n-1;i>=0;--i)if(mask&(1u<<i)){
            result+=size(i,f,e);
            int z=f&1?0:int(word>>(s-2))&3;
            for(int c=0;c<z;++c)result+=size(i,lower(f,c),e);
            f=lower(f,z);--s;
        }
        need(f==e&&s==e&&result<a.size,"invalid recursive rank");
        return result;
    }
};
struct ArmTiles {
    struct Origin {u32 x,y;};
    struct Sample {u32 id,mult;vector<u32> rows;};
    using Key=std::tuple<int,int,int,int,bool,bool>;
    std::map<Key,vector<Sample>> cache;
    ArmCounts dim;

    void representative(Bundle& code,vector<Sample>& out,const Arm& a,
                        int steps,bool reverse,bool finish,u32 prefix,int h,u32 repeat){
        if(!repeat)return;
        int i=a.n-steps-1;
        vector<u32> ids,positions;
        auto enumerate=[&](bool aux){
            auto& bases=aux?a.blocked:a.main;
            for(u32 k=0;k<(1u<<(steps+1-aux));++k){
                u32 mask=prefix|(k<<i);
                if(bases[mask]==absent)continue;
                int m=(pop(mask)+a.outer)/2;
                for(auto word:a.w.all[m][a.a])if(!(word&((1u<<(2*h))-1))){
                    u32 id=a.id(mask,word,aux);
                    need(ids.empty()||id>ids.back(),"unsorted local states");
                    ids.push_back(id);
                    positions.push_back(dim.rank(a,mask,word));
                }
            }
        };
        enumerate(false);
        u32 main=u32(ids.size());
        enumerate(true);
        if(ids.size()==main)return;
        vector<vector<SideOp>> commands(steps);
        auto local=[&](u32 id)->u32{
            auto q=std::lower_bound(ids.begin(),ids.end(),id);
            return q==ids.end()||*q!=id?absent:u32(q-ids.begin());
        };
        for(int j=0;j<steps;++j){
            int slot=reverse?a.n-2-j:i+j;
            for(u32 k=0;k<(1u<<steps);++k){
                u32 t=prefix|(k<<i);
                if(a.blocked[t]==absent)continue;
                a.compile_mask(slot,reverse,t,[&](const SideOp& ins){
                    auto pos=local(ins.i[0]);
                    if(pos==absent)return;
                    auto z=ins;z.i[0]=pos;
                    for(u32 m=1;m<arity(ins);++m){
                        z.i[m]=local(ins.i[m]);
                        need(z.i[m]!=absent,"term escapes local template");
                    }
                    commands[j].push_back(z);
                });
            }
        }
        auto edge=[&](int j,auto&& emit){
            for(auto& z:commands[j])emit(z);
        };
        auto address=[&](u32 j){return positions[j];};
        code.collect(u32(ids.size()),main,a.n,reverse?0:i,steps,finish,reverse,edge,address);
        for(auto& q:code.shapes)if(!q.rows.empty()){
            for(u32 j=0;j<q.rows.size();j+=q.n){
                auto it=q.rows.begin()+j;
                out.push_back({q.id,repeat,vector<u32>(it,it+q.n)});
            }
            q.rows.clear();
        }
    }
    const vector<Sample>& samples(Bundle& code,const ArmWords& w,
                                  int n,int e,int f,int steps,bool rev,bool finish){
        auto [it,newKey]=cache.try_emplace({n,e,f,steps,rev,finish});
        auto& out=it->second;
        if(!newKey)return out;
        Arm a(n,f/2,f&1,w,true,e);
        int i=n-steps-1;
        if(!e)representative(code,out,a,steps,rev,finish,0,0,1);
        for(int h=0;2*h+1<=i+e;++h){
            int d=2*h+1;
            u32 mask=(1u<<(d-e))-1;
            representative(code,out,a,steps,rev,finish,mask,h,dim.size(i,d,e));
            for(int last=d-e;last<i;++last)
                representative(code,out,a,steps,rev,finish,mask|(1u<<last),h,dim.size(last,d,e));
        }
        return out;
    }

    template<class Visit>
    void visit(Bundle& code,const Arm& a,int first,int steps,bool finish,bool reverse,Visit visit){
        int e=a.outer,k=reverse?a.n-first:first+steps+1;
        vector<Origin> groups[18];
        auto suffix=[&](auto&& self,int n,int f,u32 x,u32 y)->void{
            if(!dim.size(n-1,f,e))return;
            if(n==k){groups[f].push_back({x,y});return;}
            u32 start=x,begin=y;
            auto child=[&](int g){
                auto l=dim.size(n-1,g,e),r=dim.size(n-2,g,e);
                if(r)self(self,n-1,g,x,y);
                x+=l;y+=r;
            };
            child(f);
            for(int z=0;z<(f&1?1:4);++z)child(ArmCounts::lower(f,z));
            if(x-start!=dim.size(n,f,e)||y-begin!=dim.size(n-1,f,e))
                throw std::runtime_error("bad inner arm partition");
        };
        auto f=2*a.a+int(a.odd);
        need(a.size==dim.size(a.n,f,e)&&a.total-a.size==dim.size(a.n-1,f,e),"wrong ray length");
        suffix(suffix,a.n,f,0,0);
        const vector<Sample>* work[18]{};
        for(int q=0;q<=k+e;++q)if(!groups[q].empty())
            work[q]=&samples(code,a.w,k,e,q,steps,reverse,finish&&first+steps==a.n-1);
        visit(work,groups,k+e);
    }
};
}
