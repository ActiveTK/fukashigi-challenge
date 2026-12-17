#include "links.hpp"
#include <cmath>
#include <type_traits>

namespace {
using namespace walk;
struct Wide {
    u64 a[7]{};
    void add(const Wide& b) {
        u64 c=0;
        for(int i=0;i<7;i++){
            u64 v=a[i]+b.a[i];
            u64 next=(v<a[i]) | (v+c<v);
            a[i]=v+c;c=next;
        }
        if(c){std::fputs("strip bound overflow\n",stderr);std::abort();}
    }
    void show()const{
        std::cout<<std::hex;
        for(int i=6;i>=0;i--)std::cout<<std::setw(16)<<std::setfill('0')<<a[i];
        std::cout<<std::dec;
    }
};

struct Norm {
    u64 a[8]{};
    void add(const Norm& b){
        for(int i=0;i<8;i++){
            u64 z=a[i]+b.a[i];
            if(z<a[i]){std::fputs("norm overflow\n",stderr);std::abort();}
            a[i]=z;
        }
    }
    static u64 length(u64 x,u64 y){
        if(!x||!y)return x|y;
        if((x|y)>>62){std::fputs("norm square overflow\n",stderr);std::abort();}
        using U128=unsigned __int128;
        U128 z=U128(x)*x+U128(y)*y;
        u64 v=u64(std::sqrt(double(x)*double(x)+double(y)*double(y)));
        while(U128(v)*v<z)++v;
        while(v && U128(v-1)*(v-1)>=z)--v;
        return v;
    }
    static Norm concatenate(const Norm& zero,const Norm& one){
        Norm b;
        for(int i=0;i<4;i++){
            b.a[i]=length(zero.a[2*i],zero.a[2*i+1]);
            b.a[i+4]=length(one.a[2*i],one.a[2*i+1]);
        }
        return b;
    }
    void show()const{
        for(int i=0;i<8;i++){if(i)std::cout<<" ";std::cout<<a[i];}
    }
};

struct Prefix {
    u32 f[17][34]{};
    Prefix() {
        for(int h=0;h<34;h++)f[0][h]=1;
        for(int n=1;n<=16;n++)
            for(int h=0;h<=32-n;h++)f[n][h]=f[n-1][h+1]+(h?f[n-1][h-1]:0);
    }
    u32 size(int k) const {return f[k][0];}
    u32 decode(int k,u32 q)const{
        u32 b=0;
        for(int h=0,i=0;i<k;i++){
            u32 cnt=h?f[k-i-1][h-1]:0;
            if(q<cnt)--h;
            else {++h;q-=cnt;b|=1u<<i;}
        }
        return b;
    }
    u32 code(int k,u32 b)const{
        u32 v=0;
        for(int h=0,i=0;i<k;i++){
            if(b&(1u<<i)){if(h)v+=f[k-i-1][h-1];++h;}
            else --h;
        }
        return v;
    }
    u32 erase(int k,u32 bits,int i) const {
        u32 pair=(bits>>i)&3;
        if(pair==3){
            int h=1;
            for(int j=i+2;j<k+2;j++){
                h+=((bits>>j)&1)?1:-1;
                if(h==0){bits|=1u<<j;break;}
            }
        }else if(pair==0){
            int h=1;
            for(int j=i-1;j>=0;j--){
                h+=((bits>>j)&1)?-1:1;
                if(h==0){bits^=1u<<j;break;}
            }
        }
        u32 mask=(1u<<i)-1;
        return code(k,(bits&mask)|((bits>>2)&~mask));
    }
};
struct Arcs {
    vector<u32> reduce,insert;
};
template<class Value> struct Strip {
    int w;
    Prefix b;
    Arcs tab[16][16];
    vector<u32> offset;
    vector<Value> m,d;
    vector<vector<u32>> term[16];
    explicit Strip(int width):w(width){
        offset.resize(1u<<w);
        u32 n=0;
        for(u32 i=0;i<offset.size();i++){
            offset[i]=n;
            n+=b.size(pop(i));
        }
        m.resize(n);d.resize(offset[1u<<(w-1)]);
        m[offset[1]].a[0]=1;
        for(int k=0;k<=w-2;k++)for(int i=0;i<=k;i++){
            auto& t=tab[k][i];
            t.reduce.resize(b.size(k+2));
            t.insert.resize(b.size(k));
            for(u32 q=0;q<t.reduce.size();q++){
                auto code=b.decode(k+2,q);
                u32 y=b.erase(k,code,i);
                if(((code>>i)&3)==1){
                    t.insert[y]=q;
                    t.reduce[q]=0xffffffffu;
                }else t.reduce[q]=y;
            }
        }
        for(int k=0;k<w;k++){
            auto& tt=term[k];
            tt.resize(b.size(k));
            for(u32 q=0;q<b.size(k+1);q++){
                auto bits=b.decode(k+1,q);
                u32 y=b.code(k,bits);
                tt[y].push_back(q);
            }
        }
    }
    void row(){
        int half=1<<(w-1);
        for(int i=0;i<w-1;i++){
            #pragma omp parallel for schedule(dynamic,32) if(w>=12)
            for(int t=0;t<half;t++){
                int k=pop(t);
                u32 x=insert_zero(t,i);
                Value* a=m.data()+offset[x];
                Value* c=m.data()+offset[x^(3u<<i)];
                Value* z=d.data()+offset[t];
                if(t&(1u<<i)){
                    for(u32 j=0;j<b.size(k);j++){
                        Value v=a[j];
                        a[j].add(c[j]);a[j].add(z[j]);z[j]=v;
                    }
                }else{
                    auto& g=tab[k][pop(t&((1u<<i)-1))];
                    for(u32 j=0;j<g.insert.size();j++){
                        c[g.insert[j]].add(a[j]);a[j].add(z[j]);z[j]={};
                    }
                    for(u32 j=0;j<g.reduce.size();j++){
                        u32 v=g.reduce[j];
                        if(v!=0xffffffffu)z[v].add(c[j]);
                    }
                }
            }
        }
        #pragma omp parallel for schedule(dynamic,32) if(w>=12)
        for(int t=0;t<half;t++){
            int k=pop(t);
            Value* a=m.data()+offset[t];
            Value* c=m.data()+offset[t+half];
            Value* z=d.data()+offset[t];
            for(u32 q=0;q<b.size(k);q++){
                Value v=a[q];a[q].add(z[q]);z[q]={};
                if constexpr(std::is_same_v<Value,Wide>){
                    for(u32 j:term[k][q]) a[q].add(c[j]);
                    c[term[k][q].back()].add(v);
                }else{
                    Norm one;
                    for(u32 j:term[k][q]){
                        one.add(c[j]);
                        c[j]=Norm::concatenate(c[j],j==term[k][q].back()?v:Norm{});
                    }
                    a[q]=Norm::concatenate(a[q],one);
                }
            }
        }
    }
    int rescale(){
        u64 hi=0;
        #pragma omp parallel for reduction(max:hi) if(w>=12)
        for(int i=0;i<int(m.size());i++)for(u64 x:m[i].a)hi=std::max(hi,x);
        int t=std::max(0,int(std::bit_width(hi))-38);
        if(t){
            const u64 low=(1ull<<t)-1;
            #pragma omp parallel for if(w>=12)
            for(int i=0;i<int(m.size());i++)for(u64& x:m[i].a)x=(x>>t)+bool(x&low);
        }
        return t;
    }
};
template<class Value> void solve(int width,int height){
    auto t=now();
    Strip<Value> s(width);
    int shift=0;
    for(int i=1;i<=height;i++){
        s.row();
        std::cout<<width<<" "<<i<<" ";
        if constexpr(std::is_same_v<Value,Norm>){
            shift+=s.rescale();
            std::cout<<shift<<" ";
        }
        s.m.front().show();std::cout<<"\n";
    }
    std::cerr<<"states="<<s.m.size()+s.d.size()<<" seconds="<<now()-t<<"\n";
}
}
int main(int argc,char** argv) try {
    int width=argc>1?std::stoi(argv[1]):15;
    int height=argc>2?std::stoi(argv[2]):30;
    need(width>0 && width<=16 && height>0 && height<=32,"strip WIDTH 1..16 HEIGHT 1..32");
    if(argc==3 || argc==2 || argc==1)solve<Wide>(width,height);
    else if(argc==4 && string(argv[3])=="--norm")solve<Norm>(width,height);
    else throw std::runtime_error("usage: strip WIDTH HEIGHT [--norm]");
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
