#pragma once
#include "annulus_skew.hpp"
#include <array>
#include <cstring>
#if defined(__SSE2__)
#include <immintrin.h>
#endif

namespace walk::annulus::simd {
template<u32 lanes> struct alignas(2*lanes) Block {
    static_assert(lanes==8||lanes==16||lanes==32);
    u16 x[lanes];
};
template<bool wide,u32 lanes> struct Arithmetic {
    using Cell=Block<lanes>;
    u16 p;
    struct Weight {u16 w,hi;};
    Weight div[8]{};
    explicit Arithmetic(const FusionRing& r):p(u16(r.p)){
        for(int i=0;i<8;++i){
            u32 x=r.inv[i];
            div[i]={u16(x),u16((x<<16)/p)};
        }
    }
#if defined(__SSE2__)
    static __m128i get(const Cell& a,int j){
        return _mm_load_si128(reinterpret_cast<const __m128i*>(a.x)+j);
    }
    static void put(Cell& a,int j,__m128i x){
        _mm_store_si128(reinterpret_cast<__m128i*>(a.x)+j,x);
    }
    static __m128i borrow(__m128i x,__m128i y){
        auto z=_mm_cmpeq_epi16(_mm_subs_epu16(y,x),_mm_setzero_si128());
        return _mm_xor_si128(z,_mm_set1_epi16(-1));
    }
    static __m128i diff(__m128i x,__m128i y,__m128i mod){
        if constexpr(wide){
            auto z=_mm_cmpeq_epi16(_mm_subs_epu16(y,x),_mm_setzero_si128());
            return _mm_add_epi16(_mm_sub_epi16(x,y),_mm_andnot_si128(z,mod));
        }else{
            auto t=_mm_sub_epi16(x,y);
            return _mm_add_epi16(t,_mm_and_si128(_mm_srai_epi16(t,15),mod));
        }
    }
    static constexpr bool explicitSse=wide&&lanes<32;
#endif
    Cell add(const Cell& a,const Cell& b)const{
        Cell c;
#if defined(__AVX512BW__)
        if constexpr(lanes==32){
            auto x=_mm512_loadu_si512(&a),y=_mm512_loadu_si512(&b);
            auto m=_mm512_set1_epi16(short(p));
            auto s=_mm512_add_epi16(x,y);
            if constexpr(wide){
                auto room=_mm512_sub_epi16(m,y);
                auto reduce=_mm512_cmpge_epu16_mask(x,room);
                s=_mm512_mask_sub_epi16(s,reduce,s,m);
            }else s=_mm512_min_epu16(s,_mm512_sub_epi16(s,m));
            _mm512_storeu_si512(&c,s);
            return c;
        }
#endif
#if defined(__SSE2__)
        if constexpr(explicitSse){
            auto m=_mm_set1_epi16(short(p));
            for(int j=0;j<int(lanes/8);j++)
                put(c,j,diff(get(a,j),_mm_sub_epi16(m,get(b,j)),m));
            return c;
        }
#endif
        for(u32 i=0;i<lanes;++i){
            u16 t=u16(a.x[i]+b.x[i]);
            if constexpr(wide)c.x[i]=(t<a.x[i]||t>=p)?u16(t-p):t;
            else c.x[i]=std::min(t,u16(t-p));
        }
        return c;
    }
    Cell sub(const Cell& a,const Cell& b)const{
        Cell c;
#if defined(__AVX512BW__)
        if constexpr(lanes==32){
            auto x=_mm512_loadu_si512(&a),y=_mm512_loadu_si512(&b);
            auto m=_mm512_set1_epi16(short(p));
            auto d=_mm512_sub_epi16(x,y);
            if constexpr(wide)
                d=_mm512_mask_add_epi16(d,_mm512_cmplt_epu16_mask(x,y),d,m);
            else d=_mm512_min_epu16(d,_mm512_add_epi16(d,m));
            _mm512_storeu_si512(&c,d);
            return c;
        }
#endif
#if defined(__SSE2__)
        if constexpr(explicitSse){
            auto m=_mm_set1_epi16(short(p));
            for(int j=0;j<int(lanes/8);j++)put(c,j,diff(get(a,j),get(b,j),m));
            return c;
        }
#endif
        for(u32 i=0;i<lanes;++i){
            u16 t=u16(a.x[i]-b.x[i]);
            if constexpr(wide)c.x[i]=a.x[i]<b.x[i]?u16(t+p):t;
            else c.x[i]=std::min(t,u16(t+p));
        }
        return c;
    }
    Cell frac(const Cell& a,u32 h)const{
        Cell c;
        auto f=div[h];
#if defined(__AVX512BW__)
        if constexpr(lanes==32){
            auto x=_mm512_loadu_si512(&a);
            auto m=_mm512_set1_epi16(short(p));
            auto z=_mm512_set1_epi16(short(f.hi)),w=_mm512_set1_epi16(short(f.w));
            auto q=_mm512_mulhi_epu16(x,z);
            __m512i val;
            if constexpr(wide){
                q=_mm512_add_epi16(q,_mm512_set1_epi16(1));
                auto low=_mm512_mullo_epi16(x,w),loq=_mm512_mullo_epi16(q,m);
                auto t=_mm512_sub_epi16(low,loq);
                auto hi=_mm512_sub_epi16(_mm512_mulhi_epu16(x,w),_mm512_mulhi_epu16(q,m));
                hi=_mm512_mask_sub_epi16(hi,_mm512_cmplt_epu16_mask(low,loq),hi,_mm512_set1_epi16(1));
                val=_mm512_add_epi16(t,_mm512_and_si512(m,hi));
            }else{
                auto t=_mm512_sub_epi16(_mm512_mullo_epi16(x,w),_mm512_mullo_epi16(q,m));
                val=_mm512_min_epu16(t,_mm512_sub_epi16(t,m));
            }
            _mm512_storeu_si512(&c,val);
            return c;
        }
#endif
#if defined(__SSE2__)
        if constexpr(explicitSse){
            auto m=_mm_set1_epi16(short(p));
            auto z=_mm_set1_epi16(short(f.hi)),w=_mm_set1_epi16(short(f.w));
            for(int j=0;j<int(lanes/8);j++){
                auto x=get(a,j);
                auto q=_mm_add_epi16(_mm_mulhi_epu16(x,z),_mm_set1_epi16(1));
                auto a0=_mm_mullo_epi16(x,w),b0=_mm_mullo_epi16(q,m);
                auto t=_mm_sub_epi16(a0,b0);
                auto sign=_mm_srai_epi16(t,15);
                if constexpr(wide){
                    auto h=_mm_sub_epi16(_mm_mulhi_epu16(x,w),_mm_mulhi_epu16(q,m));
                    sign=_mm_add_epi16(h,borrow(a0,b0));
                }
                put(c,j,_mm_add_epi16(t,_mm_and_si128(m,sign)));
            }
            return c;
        }
#endif
        for(u32 i=0;i<lanes;++i){
            u32 x=a.x[i],q=(x*f.hi)>>16;
            u32 t=x*f.w-q*p;
            if constexpr(wide)c.x[i]=u16(t>=p?t-p:t);
            else c.x[i]=std::min(u16(t),u16(t-p));
        }
        return c;
    }
};

struct Pattern {
    struct Ins { u16 x[10],tag; };
    vector<Ins> code;
    void build(const Ray& a,int n,int s){
        int i=s-a.outer;
        u32 t=((1u<<(n-a.outer+1))-1)^(1u<<i);
        u32 mask=insert_zero(t,i);
        u32 lo=a.main[mask],hi=a.main[mask|(3u<<i)],aux=a.blocked[t];
        a.compile_mask(i,false,t,[&](const SideOp& z){
            Ins ins{};
            ins.tag=u16(z.sig);
            u32 kind=z.sig&3;
            need(kind&&!(z.sig&12),"non-regular CPU arm");
            u32 end=kind==1?4:kind==2?6:(z.sig>>4)?10:9;
            for(u32 k=0;k<end;++k){
                bool blank=k<2||(kind==3&&(k==4||k==5));
                u32 base=blank?(k&1?aux:lo):hi;
                u32 q=z.i[k]-base;
                need(q<65536&&q<a.w.all[n/2+int(!blank)][a.a].size(),"invalid mask offset");
                ins.x[k]=u16(q);
            }
            code.push_back(ins);
        });
    }
    template<bool first,bool last,class Cell>
    void apply(Cell* l,Cell* d,Cell* r,const auto& op)const{
        for(const auto& z:code){
            auto j=z.x;
            Cell a=l[j[0]],y=first?a:op.add(a,d[j[1]]),sum=r[j[2]];
            switch(z.tag&3){
            case 1:
                r[j[3]]=op.add(r[j[3]],a);
                break;
            case 2:
                sum=op.add(sum,r[j[3]]);
                r[j[4]]=op.add(r[j[4]],a);
                r[j[5]]=op.add(r[j[5]],a);
                break;
            default:{
                auto h=z.tag>>4;
                Cell av=l[j[4]],y2=first?av:op.add(av,d[j[5]]);
                Cell bc=r[j[6]],cb=r[j[7]],ad=r[j[8]];
                auto t=h?op.add(ad,op.frac(ad,h)):op.add(ad,ad);
                Cell cap=op.add(bc,op.sub(cb,t));
                if(h){
                    Cell da=r[j[9]];
                    cap=op.add(cap,da);
                    r[j[9]]=op.sub(da,op.sub(a,op.frac(a,h)));
                }
                r[j[3]]=op.add(r[j[3]],av);
                r[j[6]]=op.add(bc,a);
                r[j[7]]=op.add(cb,a);
                r[j[8]]=op.add(ad,a);
                if(last)l[j[4]]=op.add(y2,cap);
                else {if(!first)l[j[4]]=y2;d[j[5]]=cap;}
            }}
            if(last)l[j[0]]=op.add(y,sum);
            else {if(!first)l[j[0]]=y;d[j[1]]=sum;}
        }
    }
};
struct Programs {
    Pattern table[8][17][17];
    vector<u32> occupied[17][2][2][8];
    bool have[8][17][17]{};
    u64 bytes=0,instructions=0;
    void use(const Ray& a){
        auto& v=occupied[a.n][a.outer][a.odd][a.a];
        if(!v.empty() || a.total==a.size)return;
        for(u32 t=0;t<a.blocked.size();++t)if(a.blocked[t]!=absent){
            u32 n=pop(t)+a.outer;
            if(!a.w.all[n/2][a.a].empty())v.push_back(t|(n<<16));
        }
        bytes+=v.capacity()*sizeof(u32);
        for(int n=a.outer;n<=a.n-2+a.outer;++n){
            if((n&1)!=int(a.odd)||a.w.all[n/2][a.a].empty())continue;
            for(int s=a.outer;s<=n;++s)if(!have[a.a][n][s]){
                have[a.a][n][s]=true;
                auto& p=table[a.a][n][s];
                p.build(a,n,s);
                bytes+=p.code.capacity()*sizeof(Pattern::Ins);
                instructions+=p.code.size();
            }
        }
    }
    template<bool first,bool last,class Cell>
    void edge(const Ray& a,int i,bool rev,Cell* x,const auto& op,Cell* aux)const{
        u32 bit=1u<<i;
        for(u32 code:occupied[a.n][a.outer][a.odd][a.a]){
            u32 t=code&65535;
            int n=code>>16;
            Cell* d=aux+(a.blocked[t]-a.size);
            u32 mask=insert_zero(t,i);
            if(t&bit){
                auto m=a.w.all[n/2][a.a].size();
                Cell *l=x+a.main[mask^(3u<<i)],*r=x+a.main[mask];
                if(rev)std::swap(l,r);
                for(u32 k=0;k<m;++k){
                    Cell b=r[k],y=op.add(l[k],b);
                    r[k]=first?y:op.add(y,d[k]);
                    if(last)l[k]=y;else d[k]=b;
                }
            }else{
                int s=pop(t&(bit-1))+a.outer;
                auto& p=table[a.a][n][s];
                p.apply<first,last>(x+a.main[mask],d,x+a.main[mask|(3u<<i)],op);
            }
        }
    }
    template<class Cell> void enter(const Ray& a,Cell* x,const auto& op,bool finish,Cell* aux=nullptr)const{
        if(!aux)aux=x+a.size;
        if(a.n==2&&finish){edge<true,true>(a,0,false,x,op,aux);return;}
        edge<true,false>(a,0,false,x,op,aux);
        for(int i=1;i<a.n-1-int(finish);++i)edge<false,false>(a,i,false,x,op,aux);
        if(finish)edge<false,true>(a,a.n-2,false,x,op,aux);
    }
    template<class Cell> void leave(const Ray& a,Cell* x,const auto& op,Cell* aux=nullptr)const{
        if(!aux)aux=x+a.size;
        for(int i=a.n-2;i>0;--i)edge<false,false>(a,i,true,x,op,aux);
        edge<false,true>(a,0,true,x,op,aux);
    }
};

struct Shape {
    bool used=false,dense=false;
    enum Mode { Same, Shrink, Grow, Disjoint } mode=Same;
    u32 buffer=0;
    u32 wide=0,count=0,aux=0;
    bool share=false;
    bool borrow(int k,bool odd)const{return share&&(k==0||k==5||odd);}
    u64 offset=0;
    u64 cost=0;
    std::unique_ptr<Skew> skew;
};
struct Layout {
    const Network& t;
    Programs programs;
    vector<Shape> shape;
    vector<const Turn*> order;
    u32 tilted=0;
    u64 rows=0,words=0;
    u32 width=32;
    int threads;
    void mark(const Turn& x){
        auto& l=shape[x.id];
        if(l.used)return;
        l.used=true;
        if(l.skew)l.skew->children([&](const Turn& y){mark(y);});
        else for(auto g:x.sub)if(g)mark(*g);
    }
    void select(Network& t,const vector<Range>& todo,u32 leaf,int mode){
        vector<const Turn*> all;
        auto offer=[&](auto&& self,const Turn& x)->void{
            if(shape.size()<=x.id)shape.resize(x.id+1);
            if(shape[x.id].used)return;
            shape[x.id].used=true;
            bool dense=std::max(x.from->size,x.to->size)<=leaf;
            if(mode&&!dense&&!x.square()&&std::min(x.v->n,x.u->n)>=3){
                shape[x.id].skew=std::make_unique<Skew>(t,x);
                shape[x.id].skew->children([&](const Turn& y){self(self,y);});
            }
            for(auto y:x.sub)if(y)self(self,*y);
            all.push_back(&x);
        };
        for(auto z:todo)for(auto p:z.cycle->edge)offer(offer,*p);
        shape.resize(t.order.size());
        auto edge=[](const Ray& a){return 64ull*(a.n-1)*a.size;};
        for(auto p:all){
            auto& x=*p;
            auto& l=shape[x.id];
            l.used=false;
            if(x.single())continue;
            if(std::max(x.from->size,x.to->size)<=leaf){
                l.cost=u64(x.from->size)*x.to->size;
                continue;
            }
            if(x.square()||!x.right())l.cost+=edge(*x.v);
            if(x.square()||x.right())l.cost+=edge(*x.u);
            for(auto s:x.sub)if(s)l.cost+=shape[s->id].cost;
            if(x.correct())l.cost+=shape[x.sub[0]->id].cost;
            if(l.skew){
                u64 cost=edge(*x.from)+edge(*x.to);
                l.skew->strip(x,[&](const Ray& z,int,bool){cost+=edge(z);});
                l.skew->children([&](const Turn& y){cost+=shape[y.id].cost;});
                if(mode==2||cost<l.cost)l.cost=cost;
                else l.skew.reset();
            }
        }
        for(auto z:todo)for(auto p:z.cycle->edge)mark(*p);
        for(auto x:all)if(shape[x->id].used)order.push_back(x);
    }
    Layout(Network& t,const vector<Range>& todo,u32 leaf,int threads,
           u64 limit=~0ull,u32 lanes=0,int mode=1):
        t(t),shape(t.order.size()),threads(threads){
        need(!lanes||lanes==8||lanes==16||lanes==32,"CPU lanes must be 8, 16 or 32");
        select(t,todo,leaf,mode);
        u32 maxRange=1;
        for(auto z:todo){
            maxRange=std::max(maxRange,z.last-z.first);
        }
        for(auto g:order){
            auto& x=*g;
            auto& l=shape[g->id];
            if(!l.used)continue;
            auto& a=*x.v;auto& b=*x.u;
            l.wide=std::max(a.total,b.total);
            l.count=l.wide;
            if(l.skew){
                ++tilted;
                programs.use(a);programs.use(b);
                programs.use(*x.from);programs.use(*x.to);
                l.buffer=(x.right()?b:a).total;
                u32 inner=0;
                l.skew->strip(x,[&](const Ray& z,int,bool){
                    programs.use(z);
                    inner=std::max(inner,z.total);
                });
                l.skew->children([&](const Turn& y){inner=std::max(inner,shape[y.id].count);});
                l.count+=l.buffer+inner;
            }else if(!x.single()){
                programs.use(a);programs.use(b);
                if(&a!=&b){
                    if(a.clear<=b.clear&&a.size<=b.size){
                        l.mode=Shape::Grow;
                        if(!a.odd)l.buffer=a.size-a.clear;
                    }else if(a.clear>=b.clear&&a.size>=b.size){
                        l.mode=Shape::Shrink;
                        if(!a.odd)l.buffer=b.size-b.clear;
                    }else{
                        l.mode=Shape::Disjoint;
                        l.buffer=b.total;
                    }
                    l.count+=l.buffer;
                }
                l.share=x.square()&&l.mode!=Shape::Disjoint;
                if(l.share){
                    l.wide=std::max(a.size,b.size);
                    l.aux=std::max(a.clear,b.clear);
                    l.count=l.wide+l.aux+l.buffer;
                }
                u32 temp=0;
                for(int k=0;k<5;++k)if(auto y=x.sub[k]){
                    const auto& child=shape[y->id];
                    u32 reuse=l.borrow(k,a.odd)&&child.share?child.wide:0;
                    temp=std::max(temp,child.count-reuse);
                }
                l.count+=temp;
                if(std::max(x.from->size,x.to->size)<=leaf){
                    l.dense=true;
                    l.offset=words;
                    u32 w=(x.from->size+1)&~1u;
                    need(w<=16384,"CPU inner dimension too large");
                    words+=u64(w)*x.to->size;
                    l.count=std::max(l.count,l.wide+w);
                }
            }
            rows=std::max(rows,u64(l.count));
        }
        for(width=lanes?lanes:32;;width/=2){
            this->threads=std::min(threads,int((maxRange+width-1)/width));
            if(lanes||width==8||bytes()<=limit)break;
        }
#ifndef _OPENMP
        need(this->threads==1,"multiple CPU threads require OpenMP");
#endif
    }
    u64 workspace()const{return rows*threads*width*sizeof(u16);}
    u64 bytes()const{return workspace()+words*sizeof(u16)+programs.bytes;}
    void print(std::ostream& out,u64 limit)const{
        out<<"cpu_lanes="<<width<<" threads="<<threads<<" cpu_buffer_bytes="<<bytes()
           <<" workspace_bytes="<<workspace()<<" dense_bytes="<<words*sizeof(u16)
           <<" mask_program_bytes="<<programs.bytes<<" mask_instructions="<<programs.instructions
           <<" key_bytes=0 skew_turns="<<tilted
           <<" fits_cpu="<<(bytes()<=limit)<<"\n";
    }
};
template<bool wide,u32 lanes> struct Solver {
    using Cell=Block<lanes>;
    static_assert(sizeof(Cell)==2*lanes);
    const Layout& config;
    FusionRing op;
    Arithmetic<wide,lanes> ar;
    vector<Cell> work;
    vector<u16> dense;
    const int step;
    const u32 base;
    static int residue(int p){
        int t=65536%p;
        return t>p/2?t-p:t;
    }
    Solver(const Layout& c,u32 p):config(c),op(c.t.ring(p)),ar(op),
        work(c.rows*c.threads),dense(c.words),step(residue(p)),
        base(0x80000000u-op.red(0x80000000u)){
        need(c.width==lanes,"CPU lane mismatch");
    }
    bool folding(u32 w)const{
#if defined(__SSE2__)
        if(!wide && u64(op.p-1)*(op.p-1)*w<=0xffffffffu)return false;
        return u64(w/2)*(32768+32767ull*std::abs(step))<=(1ull<<31)-op.p;
#else
        (void)w;return false;
#endif
    }
    u16 centre(u16 x)const{return x>=32768?u16(x-op.p):x;}
    void multiply(u32 d,u32 n,const Shape& l,Cell* v,Cell* extra=nullptr)const{
        u32 w=(d+1)&~1u;
        Cell* src=extra?extra:v+l.wide;
        const u16* a=dense.data()+l.offset;
        if(folding(w))return packed<true>(v,src,a,d,n,w);
        if(wide||u64(op.p-1)*(op.p-1)*w>0xffffffffu){
            u32 radix=u32((1ull<<32)%op.p);
            std::copy_n(v,d,src);
            for(u32 i=0;i<n;++i,a+=w){
                u64 sum[lanes]{};
                for(u32 j=0;j<d;++j)for(u32 k=0;k<lanes;++k)
                    sum[k]+=u32(a[j])*src[j].x[k];
                for(u32 k=0;k<lanes;++k)
                    v[i].x[k]=u16(op.red(op.red(u32(sum[k]))+u32(sum[k]>>32)*radix));
            }
            return;
        }
        packed<false>(v,src,a,d,n,w);
    }
    template<bool fold>
    void packed(Cell* v,Cell* src,const u16* a,u32 d,u32 n,u32 w)const{
        [[maybe_unused]] u32 weights=fold?(u32(step)<<16)|1u:0;
        u32 bias=fold?base:0;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
        if constexpr(lanes==32){
            vnni<fold>(v,src,a,d,n,w,weights,bias);
            return;
        }
#endif
#if defined(__SSE2__)
        sse<fold>(v,src,a,d,n,w,weights,bias);
#else
        std::copy_n(v,d,src);
        for(u32 i=0;i<n;++i,a+=w){
            u32 tmp[lanes]{};
            for(u32 j=0;j<d;++j)for(u32 k=0;k<lanes;++k)tmp[k]+=u32(a[j])*src[j].x[k];
            for(u32 k=0;k<lanes;++k)v[i].x[k]=u16(op.red(tmp[k]+bias));
        }
#endif
    }
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    template<bool fold>
    void vnni(Cell* v,Cell* src,const u16* a,u32 d,u32 n,u32 w,u32 weights,u32 bias)const{
        static_assert(lanes==32);
        auto value=[&](u32 i){
            auto x=_mm512_load_si512(v+i);
            if constexpr(fold)x=_mm512_sub_epi16(x,_mm512_and_si512(
                _mm512_srai_epi16(x,15),_mm512_set1_epi16(short(op.p))));
            return x;
        };
        auto mac=[&](__m512i sum,__m512i x,__m512i y){
            if constexpr(fold){
                auto h=_mm512_set1_epi32(32768);
                auto z=_mm512_xor_si512(h,_mm512_dpwssd_epi32(h,x,y));
                return _mm512_dpwssd_epi32(sum,z,_mm512_set1_epi32(int(weights)));
            }else return _mm512_dpwssd_epi32(sum,x,y);
        };
        for(u32 i=0;i<d;i+=2){
            auto t=value(i);
            auto s=i+1<d?value(i+1):_mm512_setzero_si512();
            _mm512_store_si512(src+i,_mm512_unpacklo_epi16(t,s));
            _mm512_store_si512(src+i+1,_mm512_unpackhi_epi16(t,s));
        }
        for(u32 i=0;i<n;i+=4){
            auto b=std::min(4u,n-i);
            __m512i lo[4]{},hi[4]{};
            for(u32 j=0;j<d;j+=2){
                auto x0=_mm512_load_si512(src+j),x1=_mm512_load_si512(src+j+1);
                for(u32 k=0;k<b;++k){
                    auto r=a+u64(i+k)*w+j;
                    auto z=_mm512_set1_epi32(int(r[0]|(u32(r[1])<<16)));
                    lo[k]=mac(lo[k],x0,z);
                    hi[k]=mac(hi[k],x1,z);
                }
            }
            for(u32 k=0;k<b;++k){
                alignas(64) u32 t0[16],t1[16];
                _mm512_store_si512(t0,lo[k]);_mm512_store_si512(t1,hi[k]);
                for(u32 j=0;j<16;++j){
                    u32 q=2*(j&~3u)+(j&3);
                    v[i+k].x[q]=u16(op.red(t0[j]+bias));
                    v[i+k].x[q+4]=u16(op.red(t1[j]+bias));
                }
            }
        }
    }
#endif
#if defined(__SSE2__)
    template<bool fold>
    void sse(Cell* v,Cell* src,const u16* a,u32 d,u32 n,u32 w,u32 weights,u32 bias)const{
        constexpr int vectors=lanes/4;
        auto value=[&](u32 i,int j){
            auto x=_mm_load_si128(reinterpret_cast<const __m128i*>(v[i].x)+j);
            if constexpr(fold)x=_mm_sub_epi16(x,_mm_and_si128(
                _mm_srai_epi16(x,15),_mm_set1_epi16(short(op.p))));
            return x;
        };
        auto mac=[&](__m128i sum,__m128i x,__m128i y){
            auto z=_mm_madd_epi16(x,y);
            if constexpr(fold){
                auto h=_mm_set1_epi32(32768);
                z=_mm_xor_si128(h,_mm_add_epi32(z,h));
                z=_mm_madd_epi16(z,_mm_set1_epi32(int(weights)));
            }
            return _mm_add_epi32(sum,z);
        };
        for(u32 i=0;i<d;i+=2){
            auto out=reinterpret_cast<__m128i*>(src+i);
            for(int j=0;j<vectors/2;++j){
                auto t=value(i,j);
                auto s=i+1<d?value(i+1,j):_mm_setzero_si128();
                _mm_store_si128(out+2*j,_mm_unpacklo_epi16(t,s));
                _mm_store_si128(out+2*j+1,_mm_unpackhi_epi16(t,s));
            }
        }
        for(u32 i=0;i<n;++i,a+=w){
            __m128i acc[vectors]{};
            for(u32 j=0;j<d;j+=2){
                auto z=_mm_set1_epi32(int(a[j]|(u32(a[j+1])<<16)));
                auto row=reinterpret_cast<const __m128i*>(src+j);
                for(int k=0;k<vectors;++k)acc[k]=mac(acc[k],z,_mm_load_si128(row+k));
            }
            alignas(64) u32 tmp[lanes];
            for(int k=0;k<vectors;++k)_mm_store_si128(reinterpret_cast<__m128i*>(tmp)+k,acc[k]);
            for(u32 k=0;k<lanes;++k)v[i].x[k]=u16(op.red(tmp[k]+bias));
        }
    }
#endif
    void apply(const Turn& x,Cell* v,bool building=false,Cell* extra=nullptr)const{
        auto& l=config.shape[x.id];
        if(l.dense&&!building){multiply(x.from->size,x.to->size,l,v,extra);return;}
        if(x.single()){
            if(!x.from->odd&&!x.from->outer&&x.to->outer){
                v[1]=v[0];v[0]={};
            }
            return;
        }
        auto& a=*x.v;auto& b=*x.u;
        Cell *aux=extra?extra:v+l.wide,*buf=aux+l.aux,*tmp=buf+l.buffer;
        if(l.skew)return l.skew->apply(*this,x,v,buf,tmp);
        Cell *u=l.mode==Shape::Disjoint?buf:v;
        if(!x.right()){
            std::fill(v+x.from->size,v+a.size,Cell{});
            config.programs.enter(a,v,ar,!x.square(),l.share?aux:v+a.size);
        }
        bool grow=l.mode==Shape::Grow,shrink=l.mode==Shape::Shrink;
        if(grow&&l.buffer)std::copy_n(v+a.clear,l.buffer,buf);
        auto part=[&](int k){
            int z=k%5-1;
            auto g=x.sub[z+1];
            bool occupied=k>0&&k<5;
            bool staged=occupied&&!a.odd;
            auto read=[&](u32 i){return staged&&grow?buf[i-a.clear]:v[i];};
            auto store=[&](u32 i, const Cell& c){
                if(staged&&shrink)buf[i-b.clear]=c;
                else u[i]=c;
            };
            if(!g){
                if(k==5)std::fill_n(l.share?aux:u+b.size,b.clear,Cell{});
                else for(u32 j=0;j<b.length(z);++j)store(b.rank(z,j),Cell{});
                return;
            }
            if(l.borrow(k,a.odd)&&config.shape[g->id].share){
                Cell* from=k==5?aux:occupied?v+a.clear:v;
                Cell* to=k==5?aux:occupied?v+b.clear:v;
                if(from!=to&&shrink)std::memmove(to,from,sizeof(Cell)*g->from->size);
                apply(*g,shrink?to:from,false,tmp);
                if(from!=to&&grow)std::memmove(to,from,sizeof(Cell)*g->to->size);
                return;
            }
            if(k==5)std::copy_n(l.share?aux:v+a.size,a.clear,tmp);
            else for(u32 j=0;j<g->from->size;++j)tmp[j]=read(a.rank(z,j));
            apply(*g,tmp);
            if(k==5)std::copy_n(tmp,b.clear,l.share?aux:u+b.size);
            else for(u32 j=0;j<g->to->size;++j)store(b.rank(z,j),tmp[j]);
        };
        if(grow){if(x.square())part(5);}
        else part(0);
        for(int k=1;k<=(a.odd?1:4);++k)part(k);
        if(shrink&&l.buffer)std::copy_n(buf,l.buffer,u+b.clear);
        if(grow)part(0);
        else if(x.square())part(5);
        if(x.square())config.programs.leave(b,u,ar,l.share?aux:u+b.size);
        else if(x.right())config.programs.enter(b,u,ar,true);
        if(u!=v)std::copy_n(u,x.to->size,v);
    }
    void prepare(){
        for(auto x:config.order){
            auto& l=config.shape[x->id];
            if(!l.dense)continue;
            auto w=(x->from->size+1)&~1u;
            for(u32 j=0;j<x->from->size;j+=lanes){
                u32 n=std::min(lanes,x->from->size-j);
                std::fill_n(work.data(),x->from->size,Cell{});
                for(u32 k=0;k<n;++k)work[j+k].x[k]=1;
                apply(*x,work.data(),true);
                for(u32 i=0;i<x->to->size;++i)
                    std::copy_n(work[i].x,n,dense.data()+l.offset+u64(i)*w+j);
            }
            if(folding(w)){
                auto p=dense.data()+l.offset;
                for(u64 k=0;k<u64(w)*x->to->size;++k)p[k]=centre(p[k]);
            }
        }
    }
    u32 trace(const Range& z){
        auto& c=*z.cycle;
        auto& a=*c.edge[0]->from;
        const Dictionary keys(a);
        u64 total=0;
        #pragma omp parallel for schedule(dynamic,1) num_threads(config.threads) if(config.threads>1) reduction(+:total)
        for(int t=int(z.first);t<int(z.last);t+=int(lanes)){
            u32 j=u32(t),n=std::min(lanes,z.last-j);
            auto v=work.data();
#ifdef _OPENMP
            v+=config.rows*omp_get_thread_num();
#endif
            std::fill_n(v,a.size,Cell{});
            u32 row[lanes];
            if(z.ordered){
                u32 used=0;
                keys.each(j,j+n,[&](Column q){row[used++]=q.id(a);});
            }else for(u32 k=0;k<n;++k)row[k]=j+k;
            for(u32 k=0;k<n;++k)v[row[k]].x[k]=1;
            for(auto g:c.edge)apply(*g,v);
            for(u32 k=0;k<n;++k)total+=v[row[k]].x[k];
        }
        return u32(total%op.p);
    }
};
}
