#pragma once
#include "arm_program.hpp"
#include <unordered_map>
#include <sstream>
namespace walk {
struct Component {
    vector<SideOp> ops;
    vector<u32> idx;
};
struct ArmShape {
    u32 n=0,id=0,count=0;
    vector<SideOp> ops;
    vector<u32> rows;
    u32 main=0;
};
struct Bundle {
    std::unordered_map<string,u32> index;
    vector<ArmShape> shapes;
    void build(const Arm& a,int first,int steps,bool finish=false,bool reverse=false,
               const vector<u32>* rank=nullptr){
        auto edge=[&](int j,auto&& f){
            int i=first+j;
            a.compile(reverse?a.n-2-i:i,reverse,f);
        };
        auto address=[&](u32 i){return rank?(*rank)[i<a.size?i:i-a.size]:i;};
        collect(a.total,a.size,a.n,first,steps,finish,reverse,edge,address);
    }
    template<class Edges,class Address>
    void collect(u32 total,u32 size,int n,int first,int steps,bool finish,bool reverse,
                 Edges edge,Address address){
        UnionFind u(total);
        for(int j=0;j<steps;j++)edge(j,[&](const SideOp& ins){
            for(u32 k=1;k<arity(ins);k++)u.join(ins.i[0],ins.i[k]);
        });
        vector<u32> ids(total,absent),local(total);
        vector<Component> c;
        for(u32 i=0;i<total;i++){
            int p=u.root(i);
            if(u.parent[p]==-1)continue;
            if(ids[p]==absent){
                ids[p]=u32(c.size());c.emplace_back();
                c.back().idx.reserve(-u.parent[p]);c.back().ops.reserve(-u.parent[p]);
            }
            ids[i]=ids[p];auto& q=c[ids[i]];
            local[i]=u32(q.idx.size());q.idx.push_back(i);
        }
        for(int j=0;j<steps;j++)edge(j,[&](const SideOp& z){
            auto t=z;t.sig|=u32(!reverse&&!first&&!j)<<16;
            if(finish && first+j==n-2)t.sig|=2u<<16;
            for(u32 k=0;k<arity(z);k++)t.i[k]=local[z.i[k]];
            c[ids[z.i[0]]].ops.push_back(t);
        });
        for(auto& p:c){
            u32 main=u32(std::lower_bound(p.idx.begin(),p.idx.end(),size)-p.idx.begin());
            string key;
            key.reserve(p.ops.size()*6+3);
            key.push_back(char(p.idx.size()));
            key.push_back(char(p.idx.size()>>8));
            key.push_back(char(main));
            key.push_back(char(main>>8));
            for(auto& z:p.ops){
                u32 tag=z.sig&0xffff;
                need(tag<128,"edge code overflow");
                key.push_back(char(tag));
                key.push_back(char(z.sig>>16));
                for(u32 k=0;k<arity(z);k++){
                    key.push_back(char(z.i[k]));
                    if(p.idx.size()>255)key.push_back(char(z.i[k]>>8));
                }
            }
            auto [pos,fresh]=index.emplace(key,u32(shapes.size()));
            if(fresh)shapes.push_back({u32(p.idx.size()),pos->second,0,std::move(p.ops),{},main});
            auto& q=shapes[pos->second];
            ++q.count;
            for(u32& i:p.idx)i=address(i);
            q.rows.insert(q.rows.end(),p.idx.begin(),p.idx.end());
        }
    }
};
struct Formula {
    enum Op {ZERO,INPUT,ADD,SUB,NEG,T,U};
    struct Node {Op kind;u32 a,b;};
    vector<Node> nodes;
    vector<u32> value;
    vector<u8> used;
    u32 loads=0,stores=0;
    struct Ring {
        Formula& f;
        u32 make(Op op,u32 a,u32 b=0)const{
            f.nodes.push_back({op,a,b});
            return u32(f.nodes.size()-1);
        }
        u32 add(u32 x,u32 y)const{return x&&y?make(ADD,x,y):x+y;}
        u32 sub(u32 x,u32 y)const{return x==y?0:(y?make(SUB,x,y):x);}
        u32 sign(u32 x,bool neg)const{return x&&neg?make(NEG,x):x;}
        u32 t(u32 x,u32 h)const{return h?make(T,x,h):add(x,x);}
        u32 u(u32 x,u32 h)const{return h?make(U,x,h):0;}
    };
    struct Slots {
        const SideOp& op;
        const Ring& ring;
        vector<u32>& ids;
        u32 get(u32 i)const{return ids[op.i[i]];}
        void put(u32 i,u32 v){ids[op.i[i]]=v;}
        void inc(u32 i,u32 v){put(i,ring.add(get(i),v));}
    };
    explicit Formula(const ArmShape& q){
        Ring ring{*this};
        nodes.push_back({ZERO,0,0});
        for(u32 k=0;k<q.n;k++)value.push_back(ring.make(INPUT,k));
        for(auto op:q.ops){
            bool first=op.sig&(1u<<16),last=op.sig&(2u<<16);
            op.sig&=65535;
            Slots v{op,ring,value};
            side_apply(op,v,ring,first,last);
        }
        used.resize(nodes.size());
        for(u32 k=0;k<q.n;k++)if(value[k]!=k+1){
            used[value[k]]=1;++stores;
        }
        for(size_t i=nodes.size();i-->1;)if(used[i]){
            auto& z=nodes[i];
            if(z.kind==INPUT){++loads;continue;}
            used[z.a]=1;
            if(z.kind==ADD || z.kind==SUB)used[z.b]=1;
        }
    }
    void emit(std::ostream& o,u32 main,bool paired=false)const{
        auto ring=paired?"pair.":"f.op.";
        if(used[0])o<<"const U v0=0;\n";
        for(u32 i=1;i<nodes.size();i++)if(used[i]){
            auto x=nodes[i];
            o<<"const U v"<<i<<"=";
            switch(x.kind){
                case INPUT:
                    if(paired)o<<"pair.get("<<(x.a<main?"x":"y")<<"+L(list["<<x.a<<"])*f.pitch)";
                    else o<<(x.a<main?"x":"y")<<"[L(list["<<x.a<<"])*f.pitch]";
                    break;
                case ADD:o<<ring<<"add(v"<<x.a<<",v"<<x.b<<")";break;
                case SUB:o<<ring<<"sub(v"<<x.a<<",v"<<x.b<<")";break;
                case NEG:o<<ring<<"sign(v"<<x.a<<",true)";break;
                case T:o<<ring<<"t(v"<<x.a<<","<<x.b<<")";break;
                case U:o<<ring<<"u(v"<<x.a<<","<<x.b<<")";break;
                default:throw std::runtime_error("invalid expression");
            }
            o<<";\n";
        }
        for(u32 i=0;i<value.size();i++)if(value[i]!=i+1){
            if(paired)o<<"pair.put("<<(i<main?"x":"y")<<"+L(list["<<i<<"])*f.pitch,v"<<value[i]<<");\n";
            else o<<(i<main?"x":"y")<<"[L(list["<<i<<"])*f.pitch]=v"<<value[i]<<";\n";
        }
    }
};
}
