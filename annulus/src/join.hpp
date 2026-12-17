#pragma once
#include "links.hpp"

namespace walk {
constexpr int joinLeaf=11;
constexpr u32 negative=1u<<31;
constexpr u32 maskIndex=negative-1;

inline u32 link_count(int s){return cat[(s+1)/2];}
inline u32 spins(int s){return u32(choose(s,s/2));}
inline int join_threads(){
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}
inline u64 pair_slots(int n,bool edge=false){
    int reduced=(edge&&(n&1)&&n>1)?1:0;
    return (1ull<<(n-1-reduced))+(((n&1)||edge)?(1ull<<(n/2)):0);
}

struct Split {
    int j,a,b;
    bool swap;
    u32 offset;
    int first()const{return swap?b:a;}
    int second()const{return swap?a:b;}
    u32 index(u32 x,u32 y)const{return offset+(swap?x*spins(b)+y:y*spins(a)+x);}
};
struct Shape {
    int depth=0;
    u32 inputs=0,edges=0;
    u64 reads=0;
    vector<Split> splits;
};
struct Shapes {
    int maxK;
    Shape q[31];
    explicit Shapes(int n):maxK((n-1)|1){
        need(maxK>=1 && maxK<=29,"invalid join width");
        for(int s=0;s<=maxK;s++){
            auto& r=q[s];
            if(s>=2){
                for(int j=s%2?0:2;j<=s;j+=2){
                    int a=j?j-2:s-1,b=j?s-j:0;
                    auto x=q[a].reads*link_count(b)+q[b].reads*spins(a);
                    auto y=q[b].reads*link_count(a)+q[a].reads*spins(b);
                    r.splits.push_back({j,a,b,y<x,r.inputs});
                    r.depth=std::max(r.depth,1+q[a].depth+q[b].depth);
                    r.inputs+=spins(a)*spins(b);
                    r.edges+=spins(a)*spins(b)*(j?2:1);
                    r.reads+=std::min(x,y);
                }
            }
            if(s<=joinLeaf){
                r.depth=int(s>1);
                r.inputs=link_count(s);
                r.edges=r.inputs<<(s/2);
                r.reads=0;
            }
            if(s>=2)r.reads+=r.edges;
            need(r.inputs<negative && r.edges<negative,"join index overflow");
        }
    }
    u64 csr_bytes()const{
        u64 b=0;
        for(int s=1;s<=maxK;s++){
            b+=4ull*(spins(s)+1+q[s].edges);
            if(s&1)b+=4ull*link_count(s);
        }
        return b;
    }
};

struct JRun {u32 src,dst,reps,inner,s,inv;};
struct JLayer {
    u32 src=0,dst=0;
    vector<JRun> runs;
    u32 jump_length()const{return runs.size()<16?0:(dst+511)/512;}
    vector<u32> jumps()const{
        vector<u32> z(jump_length());
        u32 r=0;
        for(u32 i=0;i<z.size();i++){
            while(r+1<runs.size()&&runs[r+1].dst<=i*512)++r;
            z[i]=r;
        }
        return z;
    }
    void add(const Shapes& z,int s,u32 reps,u32 inner){
        need(reps && inner && reps%inner==0,"invalid join tensor dimensions");
        if(!s && !runs.empty() && !runs.back().s){
            auto& r=runs.back();
            r.reps+=reps;r.inner+=inner;
        } else runs.push_back({src,dst,reps,inner,u32(s),0xffffffffu/inner});
        u64 a=src+u64(z.q[s].inputs)*reps,b=dst+u64(spins(s))*reps;
        need(a<negative && b<negative,"join layer too wide");
        src=u32(a);dst=u32(b);
    }
};
struct JPlan {
    int k=0;
    u32 peak=0;
    vector<JLayer> layers;
    void emit(const Shapes& z,int s,int last,u32 reps,u32 inner){
        if(s<2)return;
        if(s>joinLeaf)for(auto& d:z.q[s].splits){
            int a=d.first(),b=d.second();
            int start=last-z.q[s].depth;
            int first=last-1-z.q[b].depth-z.q[a].depth;
            for(int i=start;i<first;i++)layers[i].add(z,0,link_count(a)*link_count(b)*reps,1);
            emit(z,a,first+z.q[a].depth,reps*link_count(b),reps);
            emit(z,b,last-1,reps*spins(a),reps*spins(a));
        }
        layers[last-1].add(z,s,reps,inner);
    }
    void build(const Shapes& z,int size){
        k=size;
        layers.resize(std::max(1,z.q[k].depth));
        if(k==1)layers[0].add(z,1,1,1);
        else emit(z,k,z.q[k].depth,1,1);
        u32 curr=link_count(k);
        for(auto& l:layers){
            need(curr==l.src,"join layer length mismatch");
            curr=l.dst;
            peak=std::max(peak,l.src);
        }
        need(curr==spins(k) && layers.back().runs.size()==1,"join output shape mismatch");
    }
    u64 bytes()const{u64 b=0;for(auto& l:layers)b+=l.runs.size()*sizeof(JRun);return b;}
};

struct JoinPlans {
    Shapes z;
    JPlan plan[31];
    u64 peak=0,bytes=0,jump_bytes=0;
    explicit JoinPlans(int n):z(n) {
        for(int s=1;s<=z.maxK;s+=2){
            plan[s].build(z,s);
            peak=std::max<u64>(peak,plan[s].peak);
            bytes+=plan[s].bytes();
            for(const auto& l:plan[s].layers)jump_bytes+=4ull*l.jump_length();
        }
        bytes+=z.csr_bytes();
    }
    u64 cpu_peak()const{return std::max<u64>(peak,spins(z.maxK));}
    u64 workspace(u64 requested,int bits=16)const {
        u64 low=(bits==8?2:4)*peak;
        if(requested){need(requested>=low,"--join-mib below required single vector: "+std::to_string(low));return requested;}
        return std::max<u64>(low,std::min<u64>(1024ull<<20,4*peak*64));
    }
};

struct Subsets {
    static constexpr u32 alt=0x55555555u;
    u32 bin[32][32]{};
    vector<u32> low,high;
    Subsets():low(1<<15),high(16<<14) {
        for(int n=0;n<=30;n++)for(int i=0;i<=n;i++)bin[n][i]=u32(choose(n,i));
        for(u32 v=1;v<low.size();v++){
            int i=31-std::countl_zero(v);
            low[v]=low[v^(1u<<i)]+bin[i][pop(v)];
        }
        for(int j=0;j<=15;j++)for(u32 v=1;v<(1u<<14);v++){
            int i=31-std::countl_zero(v);
            high[(j<<14)|v]=high[(j<<14)|(v^(1u<<i))]+bin[i+15][j+pop(v)];
        }
    }
    u32 rank(int s,u32 m)const{
        u32 v=m^(alt&((1u<<s)-1)),a=v&32767u;
        return low[a]+high[(pop(a)<<14)|(v>>15)];
    }
    u32 unrank(int s,u32 n)const {
        u32 m=0;
        int k=(s+1)/2;
        for(int i=s-1;k;i--)if(bin[i][k]<=n){
            n-=bin[i][k--];m|=1u<<i;
        }
        return m;
    }
    static u32 next(u32 v){
        u32 bit=v&-v,w=v+bit;
        return w|((v^w)>>(2+std::countr_zero(bit)));
    }
};
struct JMatrix {
    vector<u32> row,col,permutation;
    void leaf(const Shapes& z,const Subsets& sets,const vector<u32>& words,int s){
        vector<vector<u32>> rows(spins(s));
        for(u32 q=0;q<words.size();q++){
            u32 stack[16],pairs[16],interior[16];
            int top=0,count=0;
            for(int i=0;i<s;i++){
                if((words[q]>>i)&1u)stack[top++]=i;
                else if(top){
                    u32 j=stack[--top];
                    pairs[count]=(1u<<i)|(1u<<j);
                    interior[count++]=(1u<<i)-(2u<<j);
                }
            }
            need(!top && count==s/2,"invalid leaf");
            for(u32 v=0;v<(1u<<count);v++){
                u32 select=0,inv=0;
                for(int j=0;j<count;j++)if((v>>j)&1u){
                    inv+=pop(select&interior[j])/2;
                    select|=pairs[j];
                }
                rows[sets.rank(s,select)].push_back(q|((inv&1)*negative));
            }
        }
        col.reserve(z.q[s].edges);
        for(u32 m=0;m<rows.size();m++){
            u32 subset=sets.unrank(s,m)^(Subsets::alt&((1u<<s)-1));
            row.push_back(u32(col.size())|((pop(subset)&2)?negative:0));
            col.insert(col.end(),rows[m].begin(),rows[m].end());
        }
        row.push_back(u32(col.size()));
        need(col.size()==z.q[s].edges,"invalid leaf dimensions");
    }
    void combine(const Shapes& z,const Subsets& sets,int s){
        auto& sh=z.q[s];
        const u32 count=spins(s),flip=Subsets::alt&((1u<<s)-1);
        row.resize(u64(count)+1);
        col.resize(sh.edges);
        constexpr int chunk=16384;
        vector<u32> kinds(s+1);
        for(int i=0;i<=s;i++)kinds[i]=spins(i);
        for(int pass=0;pass<2;pass++){
            #pragma omp parallel for schedule(static) if(count>100000)
            for(int first=0;first<int(count);first+=chunk){
                u32 u=sets.unrank(s,first);
                u32 end=std::min(count,u32(first+chunk));
                for(u32 i=first;i<end;i++,u=Subsets::next(u)){
                    u32 m=u^flip,w=pass?(row[i]&maskIndex):0;
                    for(auto& d:sh.splits){
                        if(!d.j){
                            if(m&1)continue;
                            if(pass)col[w]=d.offset+sets.rank(d.a,m>>1);
                        } else {
                            if((m^(m>>(d.j-1)))&1)continue;
                            u32 r=(m>>1)&((1u<<d.a)-1);
                            if(pop((r^Subsets::alt)&((1u<<d.a)-1))!=d.a/2)continue;
                            if(pass){
                                u32 a=sets.rank(d.a,r),b=sets.rank(d.b,m>>d.j);
                                u32 idx=d.offset+(d.swap?a*kinds[d.b]+b:b*kinds[d.a]+a);
                                bool neg=(m&1) && (pop(r)&2);
                                col[w]=idx|(neg?negative:0);
                            }
                        }
                        ++w;
                    }
                    if(!pass)row[i]=w|((pop(m)&2)?negative:0);
                }
            }
            if(!pass){
                u32 sum=0;
                for(u32 i=0;i<count;i++){
                    u32 x=row[i];row[i]=(x&negative)|sum;sum+=x&maskIndex;
                }
                row[count]=sum;
                need(sum==sh.edges,"invalid merge dimensions");
            }
        }
    }
};
struct JoinData {
    JoinPlans plans;
    JMatrix mat[31];
    explicit JoinData(int n,const DepthOrder* order=nullptr):plans(n) {
        const auto& z=plans.z;
        Subsets sets;
        Ballot b;
        vector<u32> words[31];
        words[0]={0};
        for(int s=1;s<=z.maxK;s++){
            auto& d=words[s];
            d.resize(link_count(s));
            u32 head=0;
            for(auto& t:z.q[s].splits){
                u32 na=link_count(t.a),nb=link_count(t.b);
                for(u32 i=0;i<na;i++)for(u32 j=0;j<nb;j++){
                    u32 m=words[t.a][i]<<1;
                    if(t.j)m|=1u|(words[t.b][j]<<t.j);
                    d[head+(t.swap?j*na+i:i*nb+j)]=m;
                }
                head+=na*nb;
            }
            need(s==1 || head==d.size(),"bad link order");
            auto& a=mat[s];
            if(s&1){
                a.permutation.resize(d.size());
                #pragma omp parallel for schedule(static) if(d.size()>=100000)
                for(int i=0;i<int(d.size());i++){
                    u32 v=b.rank(s,d[i]);
                    a.permutation[i]=order?order->rank(s,v):v;
                }
            }
            if(s<=joinLeaf)a.leaf(z,sets,d,s);
            else a.combine(z,sets,s);
        }
    }
    template<class V>
    void transform(int k,const V* input,vector<u16>& x,vector<u16>& y,u32 p)const {
        const auto& plan=plans.plan[k];
        x.resize(link_count(k));
        for(u32 i=0;i<x.size();i++)x[i]=input[mat[k].permutation[i]];
        for(auto& l:plan.layers){
            y.resize(l.dst);
            for(auto& a:l.runs){
                if(!a.s){std::copy_n(x.data()+a.src,a.reps,y.data()+a.dst);continue;}
                auto& m=mat[a.s];
                u32 length=u32(m.row.size())-1;
                for(u32 i=0;i<length;i++)for(u32 j=0;j<a.reps;j++){
                    int sum=0;
                    for(u32 q=m.row[i]&maskIndex;q<(m.row[i+1]&maskIndex);q++){
                        u32 idx=m.col[q];
                        int value=x[a.src+(idx&maskIndex)*a.reps+j];
                        sum+=(idx&negative)?-value:value;
                    }
                    u32 dst=a.dst+(j/a.inner*length+i)*a.inner+j%a.inner;
                    int v=sum%int(p);
                    y[dst]=u16(v<0?v+int(p):v);
                }
            }
            x.swap(y);
        }
    }
    template<class V>
    u32 quadratic(int k,const V* input,vector<u16>& x,vector<u16>& y,u32 p)const{
        transform(k,input,x,y,p);
        int64_t sum=0;
        for(u32 i=0;i<x.size();i++){
            int64_t v=x[i];
            sum+=((mat[k].row[i]&negative)?-v:v)*v;
        }
        auto r=sum%int64_t(p);
        return u32(r<0?r+p:r);
    }
};
inline u32 quarter(u32 plus,u32 minus,u32 p){
    u32 x=(plus+p-minus)%p;
    for(int i=0;i<2;i++)x=(x+(x&1)*p)/2;
    return x;
}
}
