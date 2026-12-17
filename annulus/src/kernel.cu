typedef unsigned int U;
typedef unsigned long long L;
typedef unsigned short H;
typedef unsigned char B;
#if BITS==32
typedef U V;
#elif BITS==8
typedef B V;
#else
typedef H V;
#endif
__device__ __forceinline__ U sub(U x,U p) {return x>=p?x-p:x;}
__device__ __forceinline__ U mod(U x,U p,U recip) {return sub(x-__umulhi(x,recip)*p,p);}
__constant__ U count[16]={1,1,2,5,14,42,132,429,1430,4862,16796,58786,208012,742900,2674440,9694845};
struct Task {U tag,q;};
__device__ __forceinline__ U allowed(U n,U k,U level){
#ifdef CUT_ROWS
    return cut[level][(k+1)>>1];
#else
    return n;
#endif
}

extern "C" __global__ void advance(
        V* values, L pitch, const L* __restrict__ off,const L* __restrict__ blk,
        const U* __restrict__ maps,const U* __restrict__ base,
        const Task* __restrict__ jobs,U nj,U batch,U chunk,
        U left,U fixed,U i,U flags,U p,U recip) {
    U id=blockIdx.x*(blockDim.x>>5)+(threadIdx.x>>5);
    if(id>=nj*batch)return;
    U plane=batch==1?0:id/nj;
    Task job=jobs[id-plane*nj];
    U t=job.tag,bit=1u<<i,lo=t&(bit-1);
    U m=(t<<1)-lo;
    U k=__popc(t)+fixed;
    U len=count[(k+1)>>1];
    U end=min(job.q+chunk,allowed(len,k,flags>>16));
    if(job.q>=end)return;
    U start=job.q+(threadIdx.x&31);
    bool first=flags&1,last=flags&2,rev=flags&4,pivot=flags&8,edge=flags&16;
    V* x=values+L(plane)*pitch;
    V* d=x+blk[t>>1];
    if(t&bit) {
        U ma=(m^(3u<<i))>>1,mb=m>>1;
        V* a=x+off[rev?mb:ma];
        V* b=x+off[rev?ma:mb];
        if(edge){
            for(U q=start;q<end;q+=32){
                U av=a[q],bv=b[q],bd=first?bv:sub(bv+d[q],p);
                a[q]=bv;b[q]=sub(av+bd,p);d[q]=bd;
            }
            return;
        }
        for(U q=start;q<end;q+=32) {
            U av=a[q],bv=b[q];
            U y=sub(av+bv,p);
            b[q]=first?y:sub(y+d[q],p);
            if(last)a[q]=y;
            if(!last || pivot)d[q]=bv;
        }
    } else {
        V* a=x+off[m>>1];
        V* b=x+off[(m|(3u<<i))>>1];
        const U* idx=maps+base[32*k+left+__popc(lo)];
        const U* list=idx+len+1;
        if(edge){
            for(U q=start;q<end;q+=32){
                U v=a[q],cup=list[idx[q]];
                b[cup]=sub(b[cup]+v,p);
                if(!first)a[q]=sub(v+d[q],p);
                d[q]=0;
            }
            return;
        }
        for(U q=start;q<end;q+=32) {
            U j=idx[q],until=idx[q+1],cup=list[j];
            U acc=0;
            for(++j;j<until;j++)acc+=b[list[j]];
            U av=a[q];
            b[cup]=sub(b[cup]+av,p);
            U y=first?av:sub(av+d[q],p);
            if(last){a[q]=mod(y+acc,p,recip);if(pivot)d[q]=mod(acc,p,recip);}
            else {if(!first)a[q]=y;d[q]=mod(acc,p,recip);}
        }
    }
}
extern "C" __global__ void answer(const V* x,L idx,U* dest,U row){
    if(!threadIdx.x)dest[row]=x[idx];
}
extern "C" __global__ void seed(V* x,L size,U p) {
    for(L i=L(blockDim.x)*blockIdx.x+threadIdx.x;i<size;i+=L(blockDim.x)*gridDim.x){
        U a=U(i)^(U(i>>32)*0x9e3779b9u);
        a^=a>>16;a*=0x7feb352du;a^=a>>15;a*=0x846ca68bu;a^=a>>16;
        x[i]=a%p;
    }
}
extern "C" __global__ void digest(const V* x,L size,L* dest) {
    L a=0,b=0;
    for(L i=L(blockDim.x)*blockIdx.x+threadIdx.x;i<size;i+=L(blockDim.x)*gridDim.x){
        L v=x[i];a+=v;b+=v*(i+1);
    }
    for(int j=16;j;j>>=1) {
        a+=__shfl_down_sync(0xffffffffu,a,j);
        b+=__shfl_down_sync(0xffffffffu,b,j);
    }
    if(!(threadIdx.x&31)){atomicAdd(dest,a);atomicAdd(dest+1,b);}
}

__device__ __forceinline__ void store32(U* buf,U tid,U y) {
#if BITS==16
    reinterpret_cast<H*>(buf)[tid]=y;
#elif BITS==8
    reinterpret_cast<B*>(buf)[tid]=y;
#elif LOCAL_STORE
    reinterpret_cast<B*>(buf)[tid]=y;
    #pragma unroll
    for(int h=8;h<BITS;h++){
        U w=__ballot_sync(0xffffffffu,(y>>h)&1);
        if(!tid)buf[h]=w;
    }
#else
    U w=0;
    #pragma unroll
    for(int i=0;i<4;i++)w|=__shfl_sync(0xffffffffu,y&255u,(tid&7)*4+i)<<(i*8);
    #pragma unroll
    for(int h=8;h<BITS;h++){
        U a=__ballot_sync(0xffffffffu,(y>>h)&1);
        if(tid==h)w=a;
    }
    if(tid<BITS)buf[tid]=w;
#endif
}
__device__ __forceinline__ U load32(const U* buf,U tid) {
#if BITS==16
    return reinterpret_cast<const H*>(buf)[tid];
#elif BITS==8
    return reinterpret_cast<const B*>(buf)[tid];
#elif LOCAL_STORE
    U y=reinterpret_cast<const B*>(buf)[tid];
    #pragma unroll
    for(int h=8;h<BITS;h++)y|=((buf[h]>>tid)&1)<<h;
    return y;
#else
    U w=tid<BITS?buf[tid]:0;
    U y=(__shfl_sync(0xffffffffu,w,tid>>2)>>((tid&3)*8))&255;
    #pragma unroll
    for(int h=8;h<BITS;h++)y|=((__shfl_sync(0xffffffffu,w,h)>>tid)&1)<<h;
    return y;
#endif
}

struct TileTask { L a,d; U tag,len,q,n; };
struct IO {
    V* x;
    L pitch;
    U** pages;
    const L* a0;
    const L* b0;
    const U* masks;
    const TileTask* jobs;
    U nj,batch,shift,left,initial,chunk;
};
template<bool save> __device__ __forceinline__ void move_tiles(IO f) {
    U id=blockIdx.x*(blockDim.x>>5)+(threadIdx.x>>5);
    if(id>=f.nj*f.batch)return;
    U plane=f.batch==1?0:id/f.nj;
    TileTask j=f.jobs[id-plane*f.nj];
    V* x=f.x+L(plane)*f.pitch;
    U fixed=f.masks[plane];
    U a=f.left?j.tag:fixed,b=f.left?fixed:j.tag;
    L base=f.a0[a]+f.b0[(__popc(a)<<f.shift)+b];
    U tid=threadIdx.x&31;
    U end=min(j.n,j.q+f.chunk);
    for(U q=j.q;q<end;q+=32) {
        L gid=base+(q>>5);
        U* buf=f.pages[gid>>20]+(U(gid)&0xfffffu)*BITS;
        U t=q+tid;
        L k=(t<j.len)?j.a+t:j.d+(t-j.len);
        U v=0;
        if(save) {
            if(t<j.n)v=x[k];
            store32(buf,tid,v);
        } else {
            if(!f.initial || !b) {
                v=load32(buf,tid);
            }
            if(t<j.n)x[k]=v;
        }
    }
}
extern "C" __global__ void pack(IO f){move_tiles<true>(f);}
extern "C" __global__ void unpack(IO f){move_tiles<false>(f);}

__device__ __forceinline__ void pair_core(
   V* x, V* dx,const L* off,const L* blk,const U* maps,const U* base,
   U left,U k,U t,U q0,U end,U len,U i,U flags,U p,U recip){
    bool rev=flags&4,first=flags&1;
    const U bit=1u<<i,l=rev?(bit<<2):bit,r=rev?bit:(bit<<2),c=bit<<1;
    const U b1=rev?c:bit,b2=rev?bit:c;
    U lo=t&(bit-1),pos=__popc(lo)+left;
    U z=lo|((t&~(c-1))<<1),m=lo|((t&~(c-1))<<2);
    U start=q0+(threadIdx.x&31);
    if(t&bit){
        V* a=x+off[(m|l)>>1];
        V* b=x+off[(m|c)>>1];
        V* e=x+off[(m|r)>>1];
        V* all=x+off[(m|l|c|r)>>1];
        V* d=dx+blk[(z|b1)>>1];
        V* f=dx+blk[(z|b2)>>1];
        const U* u=maps+base[k*32+pos+U(rev)];
        const U* v=maps+base[k*32+pos+U(!rev)];
        const U* ju=u+len+1;
        const U* jv=v+len+1;
        for(U q=start;q<end;q+=32){
            U av=a[q],bv=b[q],ev=e[q],dv=first?0:d[q],fv=first?0:f[q];
            U begin1=u[q],end1=u[q+1],begin2=v[q],end2=v[q+1];
            U g=ju[begin1],h=jv[begin2];
            U one=0,two=0;
            for(U j=begin1+1;j<end1;j++)one+=all[ju[j]];
            for(U j=begin2+1;j<end2;j++)two+=all[jv[j]];
            all[g]=sub(all[g]+ev,p);
            all[h]=sub(all[h]+av,p);
            U y=sub(av+bv,p),w=sub(y+dv,p),ef=sub(ev+fv,p);
            a[q]=y;b[q]=w;e[q]=mod(one+sub(w+ef,p),p,recip);
            d[q]=mod(two+ev,p,recip);f[q]=ef;
        }
    }else{
        V* a=x+off[m>>1];
        V* b=x+off[(m|l|c)>>1];
        V* e=x+off[(m|r|c)>>1];
        V* middle=x+off[(m|l|r)>>1];
        V* d=dx+blk[z>>1];
        V* f=dx+blk[(z|c|bit)>>1];
        const U* u=maps+base[k*32+pos];
        const U* ju=u+len+1;
#ifdef CUT_ROWS
        U live=cut[flags>>16][(k+3)>>1];
#endif
        for(U q=start;q<end;q+=32){
            U y=a[q],yy=first?y:sub(y+d[q],p),s1=0,s2=0;
            U begin=u[q],stop=u[q+1];
            for(U j=begin;j<stop;j++){
                U h=ju[j];
                U bv=b[h],cv=middle[h],ev=e[h],fv=first?0:f[h];
#ifdef CUT_ROWS
                if(h>=live){
                    if(j==begin){b[h]=sub(bv+y,p);e[h]=sub(ev+yy,p);}
                    else{s1+=bv;s2+=ev;}
                    continue;
                }
#endif
                U z0=sub(cv+ev,p),z1=sub(z0+fv,p);
                if(j==begin){
                    bv=sub(bv+y,p);b[h]=bv;
                    z1=sub(z1+yy,p);
                }else{s1+=bv;s2+=z1;}
                middle[h]=sub(bv+z0,p);
                f[h]=cv;
                e[h]=z1;
            }
            a[q]=mod(s1+yy,p,recip);
            d[q]=mod(s2,p,recip);
        }
    }
}
extern "C" __global__ void paired(
        V* values, L pitch, const L* __restrict__ off,const L* __restrict__ blk,
        const U* __restrict__ maps,const U* __restrict__ base,
        const Task* __restrict__ jobs,U nj,U batch,U chunk,
        U left,U fixed,U i,U flags,U p,U recip){
    U id=blockIdx.x*(blockDim.x>>5)+(threadIdx.x>>5);
    if(id>=nj*batch)return;
    U plane=batch==1?0:id/nj;
    Task job=jobs[id-plane*nj];
    U k=__popc(job.tag)+fixed;
    U len=count[(k+1)>>1];
    U end=min(job.q+chunk,allowed(len,k,flags>>16));
    if(job.q>=end)return;
    V* x=values+L(plane)*pitch;
    pair_core(x,x,off,blk,maps,base,left,k,job.tag,job.q,end,len,i-((flags>>2)&1),flags,p,recip);
}
