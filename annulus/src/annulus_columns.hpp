#pragma once
#include "annulus.hpp"
namespace walk::annulus {
struct ColumnStep {
    static constexpr int blank=-1;
    int site;
    const Ray* to;
};
struct Column {
    u32 mask,word;
    Column dual()const{return {mask,dual_word(word)};}
    int last(int ext)const{
        int m=pop(mask)+ext;
        return m&1?0:int(word>>(m-2));
    }
    int level(int ext)const{return int((pop(mask)+ext)/2)-int(pop(word));}
    int strip(int pos,int ext){
        u32 b=1u<<pos;
        if(!(mask&b))return ColumnStep::blank;
        int z=last(ext);
        mask^=b;
        if((pop(mask)+ext)&1)word&=(1u<<(pop(mask)+ext-1))-1;
        return z;
    }
    u32 id(const Ray& r)const{return r.id(mask,word);}
};
inline bool mirrorB(const Ray& a,Column q){
    int n=pop(q.mask);
    return n>=3 && (q.mask>>(a.n-1)) && (q.word>>(n-3))==1;
}
inline const Ray& prefixRay(Network& t,const Ray& out,int ext,Column v){
    return t.ray(out.n,v.level(ext),(pop(v.mask)+ext)&1,out.outer);
}
inline u32 seed(const Ray& r,int ext){
    if(r.outer==ext)return r.id(0,0);
    return r.id(1,r.outer?2:0);
}
struct LastColumn {
    static constexpr u32 scale=1u<<31;
    static constexpr u32 mask=scale-1;
    static vector<u32> gather(const Ray& a,const Ray& r,int z){
        need(a.n==r.n&&a.odd!=r.odd&&a.outer==r.outer&&z>=0,"invalid column gather");
        vector<u32> m(r.size,absent);
        u32 tip=1u<<(r.n-1);
        if(!a.size)return m;
        r.visit([&](u32 set,u32 word,int len,u32 i){
            u32 f=set^tip;
            int s=pop(set)+r.outer;
            if(r.odd){
                if(!(set&tip))word|=2u<<(s-1);
            }else if(set&tip){
                if(int(word>>(s-2))!=z)return;
                word&=(1u<<(s-2))-1;
            }else if(!len){
                if(z!=1)return;
            }else{
                u32 t=word>>(s-2);
                u32 v=word&((1u<<(s-2))-1);
                if(t==0||t==3){
                    if(z==int(t))word=v|(1u<<(s-2));
                    else if(z!=1)return;
                }else if(t==1){
                    if(z!=1)return;
                }else{
                    if(z==3){m[i]=scale|a.id(f,v);return;}
                    if(!z&&!r.a)return;
                    word=v|((3u-z)<<(s-2));
                }
            }
            m[i]=a.id(f,word);
        });
        for(auto v:m)need(v==absent||(v&mask)<a.size,"column source out of range");
        return m;
    }
};
struct TestColumn {
    Network& t;
    const Scalar& ref;
    using Vec=Scalar::Vec;
    Vec apply(const Ray& input,const Ray& output,Column key)const{
        vector<ColumnStep> steps;
        for(int i=input.n-1;i>=0;i--){
            auto& r=prefixRay(t,output,input.outer,key);
            int z=key.strip(i,input.outer);
            steps.push_back({z,&r});
        }
        auto a=&prefixRay(t,output,input.outer,key);
        Vec v(a->total);
        v[seed(*a,input.outer)]=1;
        for(auto it=steps.rbegin();it!=steps.rend();++it){
            int z=it->site;
            auto& r=*it->to;
            v.resize(a->total);
            for(int i=0;i<a->n-1;i++)a->compile(i,false,[&](const SideOp& ins){
                SideRef<u32> x{ins,v.data(),1,ref.op};
                side_apply(ins,x,ref.op,!i,z<0&&i==a->n-2);
            });
            if(z>=0){
                auto m=LastColumn::gather(*a,r,z);
                Vec u(r.size);
                for(u32 i=0;i<r.size;i++)if(m[i]!=absent){
                    u[i]=v[m[i]&LastColumn::mask];
                    if(m[i]&LastColumn::scale)u[i]=ref.op.sign(ref.op.t(u[i],r.a),true);
                }
                v.swap(u);
            }else need(&r==a,"vacant column changed levels");
            a=&r;
        }
        v.resize(output.size);
        need(a==&output,"incorrect terminal column");
        return v;
    }
};
}

namespace walk::annulus {
struct OrderedColumn {
    u64 key;
    Column value;
    static u64 code(const Ray& input,Column q){
        int s=input.outer;
        u64 result=0;
        for(int i=0;i<input.n;i++){
            result<<=3;
            if((q.mask>>i)&1){
                result|=1+((s&1)?((q.word>>(s-1))&3):0);
                ++s;
            }
        }
        return result;
    }
};
struct Dictionary {
    const Ray& a;
    u32 ways[17][20]{};
    explicit Dictionary(const Ray& a):a(a){
        ways[a.n][2*a.a+int(a.odd)]=1;
        for(int i=a.n-1;i>=0;i--)for(int f=0;f<=i+a.outer;f++){
            auto row=ways[i+1];
            ways[i][f]=row[f]+row[f+1];
            if(f&1)ways[i][f]+=2*row[f-1]+(f>=3?row[f-3]:0);
        }
        need(ways[0][a.outer]==a.size,"annular prefix count mismatch");
    }
    template<class F> void each(u32 first,u32 last,F emit)const{
        need(first<=last&&last<=a.size,"invalid ordered interval");
        u32 count=0;
        auto visit=[&](auto&& self,int i,u32 begin,int f,int s,Column q)->void{
            if(last<=begin||begin+ways[i][f]<=first||!ways[i][f])return;
            if(i==a.n){emit(q);++count;return;}
            auto child=[&](int g,Column u){
                self(self,i+1,begin,g,s+int(q.mask!=u.mask),u);
                begin+=ways[i+1][g];
            };
            child(f,q);
            auto mask=q.mask|(1u<<i);
            if(!(f&1))child(f+1,{mask,q.word});
            else for(u32 z=0;z<4;z++){
                int g=f+1-2*int(pop(z));
                if(g>=0)child(g,{mask,q.word|(z<<(s-1))});
            }
        };
        visit(visit,0,0,a.outer,a.outer,{0,0});
        need(count==last-first,"ordered interval coverage");
    }
    vector<Column> range(u32 first,u32 last)const{
        need(first<=last&&last<=a.size,"invalid ordered interval");
        vector<Column> v;v.reserve(last-first);
        each(first,last,[&](Column q){v.push_back(q);});
        return v;
    }
};
inline vector<Column> in_order(const Ray& a,u32 first,u32 last,bool ordered=false){
    if(ordered||(!first&&last==a.size))return Dictionary(a).range(first,last);
    vector<OrderedColumn> v;v.reserve(last-first);
    a.visit([&](u32 mask,u32 word,int,u32 i){
        if(i<first||i>=last)return;
        Column u{mask,word};
        v.push_back({OrderedColumn::code(a,u),u});
    });
    need(v.size()==last-first,"annular interval outside the ray");
    std::sort(v.begin(),v.end(),[](auto& l,auto& r){return l.key<r.key;});
    vector<Column> keys;keys.reserve(v.size());
    for(auto& q:v)keys.push_back(q.value);
    return keys;
}
inline int field(int h,bool odd){return 2*h+int(odd);}
inline int field(Column key,int ext){
    return field(key.level(ext),(pop(key.mask)+ext)&1);
}
inline int prefixField(Column q,int ext,int length){
    q.mask&=(1u<<length)-1;
    q.word&=(1u<<((pop(q.mask)+ext)&~1))-1;
    return field(q,ext);
}
inline int common(const Ray& a,Column x,Column y){
    u64 d=OrderedColumn::code(a,x)^OrderedColumn::code(a,y);
    return a.n-int((std::bit_width(d)+2)/3);
}
inline int fromField(int f,u32 tag){
    if(!tag)return f;
    int h=f/2;
    if(!(f&1))h+=int(pop(tag-1))-1;
    return field(h,!(f&1));
}
struct Stem {
    struct Group {
        int f;
        u32 size,first;
    };
    struct Layer {u32 begin,end;};
    vector<u32> previous;
    vector<Group> groups;
    vector<Layer> layers;
    void build(const Ray& a,const Column* key,u32 n){
        previous.clear();groups.clear();layers.clear();
        u32 keep[16]{};
        vector<u32> old(n),now(n);
        for(int i=0;i<=a.n;i++){
            auto m=1u<<i;
            int last=-1;
            u32 first=u32(groups.size());
            u32 count[16]{},prior=0;
            for(u32 j=0;j<n;j++){
                u32 mask=key[j].mask&(m-1);
                int s=pop(mask)+a.outer;
                u32 word=key[j].word&((1u<<(s&~1))-1);
                u32 current=mask|(word<<16);
                if(j&&current==prior){
                    now[j]=now[j-1];
                    continue;
                }
                prior=current;
                Column q{mask,word};
                int f=field(q,a.outer);
                need(f>=0&&f<16,"prefix field out of range");
                if(last!=f&&!count[f]){
                    keep[f]=u32(groups.size());
                    groups.push_back({f,0,0});
                }
                last=f;now[j]=count[f]++;
            }
            u32 end=u32(groups.size());
            layers.push_back({first,end});
            for(u32 u=first;u<end;u++){
                auto& g=groups[u];g.size=count[g.f];g.first=u32(previous.size());
                if(i)previous.resize(previous.size()+g.size);
            }
            if(i)for(u32 j=0;j<n;j++){
                u32 mask=key[j].mask&(m-1);
                int s=pop(mask)+a.outer;
                u32 word=key[j].word&((1u<<(s&~1))-1);
                u32 current=mask|(word<<16);
                if(j&&current==prior)continue;
                prior=current;
                Column q{mask,word};
                int f=field(q,a.outer),z=q.strip(i-1,a.outer);
                need(fromField(f,z+1)==field(q,a.outer),"bad annular predecessor");
                previous[groups[keep[f]].first+now[j]]=old[j]|(u32(z+1)<<28);
            }
            old.swap(now);
        }
        need(layers.back().end==layers.back().begin+1&&groups.back().size==n,"column count");
    }
};
inline const Turn* reversed(Network& t,const Turn& x){
    return t.turn(x.to->outer,x.from->outer,x.to->n,x.from->n,x.to->a,x.to->odd);
}
inline u32 reciprocal(u32 n,u32 p){
    int a=int(n),b=int(p),u=1,v=0;
    while(b){
        int q=a/b;
        a-=q*b;std::swap(a,b);u-=q*v;std::swap(u,v);
    }
    need(a==1,"non-unit annular weight");
    return u<0?u32(u+int(p)):u32(u);
}
inline u32 norm(const Ray& a,Column k,const FusionRing& op){
    return arm_code((pop(k.mask)+a.outer)/2,k.word,false,a.a,op);
}
inline u32 columnTrace(Network& t,const Network::Cycle& c,u32 first,u32 last,const Scalar& ref,
                       bool ordered=false,bool shifted=false){
    auto& input=*c.edge[0]->from;
    auto& target=*c.edge[shifted?2:1]->to;
    auto& op=ref.op;
    auto back=shifted?nullptr:reversed(t,*c.edge[2]);
    TestColumn q{t,ref};
    u32 result=0;
    for(auto x:in_order(input,first,last,ordered)){
        auto a=q.apply(input,*c.edge[0]->to,x);
        auto b=q.apply(input,*c.edge[3]->from,x.dual());
        auto y=ref.apply(*c.edge[1],std::move(a));
        if(shifted)y=ref.apply(*c.edge[2],std::move(y));
        auto z=shifted?std::move(b):ref.apply(*back,std::move(b));
        u32 total=0;
        target.visit([&](u32 m,u32 w,int,u32 i){
            Column k{m,w};
            auto f=norm(target,k,op);
            total=op.add(total,op.red(op.red(y[i]*z[k.dual().id(target)])*f));
        });
        result=op.add(result,op.red(total*reciprocal(norm(input,x,op),op.p)));
    }
    return result;
}
}
