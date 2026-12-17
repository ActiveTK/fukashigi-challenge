#ifdef __CUDACC__
#define CPTR(x) x*
#else
#define CPTR(x) ptr
using U=u32;
using L=u64;
#endif
struct CornerInit {
    CPTR(const U) old;
    CPTR(V) data;
    CPTR(const U) even;
    CPTR(const U) odd[4];
    L base[8];
    U width[8];
    U h,left,l0,r0,first,rows,cols,pitch;
    FusionRing op;
};
struct CornerCache {
    CPTR(V) v;
    CPTR(U) cache;
    CPTR(const U) ranks;
    U pitch,step,first,count,cols;
};
struct CornerBlock {
    CPTR(V) v;
    CPTR(U) cache;
    CPTR(V) z;
    U step,pitch,start,rows,cols,clear;
};
struct CornerTransfer {
    CPTR(const V) v;
    CPTR(U) store;
    CPTR(const U) cols;
    CPTR(const U) wl;
    CPTR(const U) wr;
    CPTR(const U) commands;
    CPTR(L) total;
    U b,pitch,rows,n;
    FusionRing op;
    U base,stride,first,count;
};
struct CornerRows {
    CPTR(V) to;
    CPTR(const V) from[5];
    CPTR(const U) rows;
    CPTR(const U) cols;
    U stride[5],size,clear,count,pitch,h,seed;
    FusionRing op;
};
#undef CPTR
#ifdef __CUDACC__
__device__ __forceinline__ U* ctptr(U* store,L address){
    return store+(address>>5)*BITS;
}
__device__ __forceinline__ U ctget(const U* store,L address){
    const U* base=store+(address>>5)*BITS;
    U lane=U(address)&31;
#if BITS==8
    return reinterpret_cast<const B*>(base)[lane];
#elif BITS==16
    return reinterpret_cast<const H*>(base)[lane];
#else
    U x=reinterpret_cast<const B*>(base)[lane];
#pragma unroll
    for(U k=8;k<BITS;k++)x|=((base[k]>>lane)&1)<<k;
    return x;
#endif
}
__device__ __forceinline__ U ctinit(const CornerInit& f,U r,U c){
    if(r>=f.rows||c>=f.cols)return 0;
    U i=f.left?r:c,j=f.left?c:r;
    if(i<f.l0||j<f.r0){
        if(i>=f.l0||j>=f.r0)return 0;
        return ctget(f.old,f.base[f.h]+L(i)*f.width[f.h]+j);
    }
    U even=f.even[j-f.r0],x=even>>28;
    U odd=f.odd[x][i-f.l0];
    if(odd==0xffffffffu)return 0;
    U h=f.h+__popc(x)-1;
    L pos=f.base[h]+L(even&0xfffffffu)*f.width[h]+(odd&0xfffffffu);
    U val=ctget(f.old,pos),flag=odd>>28;
    if(flag==2)val=f.op.u(val,h);
    return f.op.sign(val,(flag!=0)^bool(h&1));
}
extern "C" __global__ void corner_init(GRID_ARGS CornerInit f){
    __shared__ U a[32][33];
    U i=threadIdx.x>>5,j=threadIdx.x&31;
    U r0=32*blockIdx.x,c0=32*blockIdx.y;
    bool turn=f.left?(f.first+c0>=f.r0):(f.first+c0<f.l0);
    if(turn){
#pragma unroll
        for(U k=0;k<32;k+=8)a[i+k][j]=ctinit(f,r0+j,f.first+c0+i+k);
        __syncthreads();
    }
#pragma unroll
    for(U k=0;k<32;k+=8){
        U r=r0+i+k;
        if(r<f.rows)f.data[L(r)*f.pitch+c0+j]=turn?a[j][i+k]:ctinit(f,r,f.first+c0+j);
    }
}
extern "C" __global__ void corner_cache(GRID_ARGS CornerCache f){
    __shared__ U a[32][33];
    U i=threadIdx.x>>5,j=threadIdx.x&31;
    U r0=32*blockIdx.x,c0=32*blockIdx.y;
#pragma unroll
    for(U k=0;k<32;k+=8){
        U r=r0+i+k;
        U idx=r<f.count?f.ranks[r]:0xffffffffu;
        a[i+k][j]=idx==0xffffffffu?0:f.v[L(idx)*f.pitch+c0+j];
    }
    __syncthreads();
#pragma unroll
    for(U k=0;k<32;k+=8){
        U c=f.first+c0+i+k;
        if(c<f.cols)store32(ctptr(f.cache,L(c)*f.step+r0+j),j,a[j][i+k]);
    }
}
extern "C" __global__ void corner_read(GRID_ARGS CornerBlock f){
    U lane=threadIdx.x&31;
    for(U q=blockIdx.x*blockDim.x+threadIdx.x;q<f.cols*f.pitch;q+=blockDim.x*gridDim.x){
        U i=q/f.pitch,j=q-i*f.pitch;
        U a=load32(ctptr(f.cache,L(i)*f.step+f.start+j),lane);
        if(i<f.clear){f.z[q]=a;a=0;}
        f.v[q]=a;
    }
}
extern "C" __global__ void corner_write(GRID_ARGS CornerBlock f){
    __shared__ U a[32][33];
    U i=threadIdx.x>>5,j=threadIdx.x&31;
    U r0=32*blockIdx.x,c0=32*blockIdx.y;
#pragma unroll
    for(U k=0;k<32;k+=8){
        U c=c0+i+k;
        a[i+k][j]=c<f.cols?f.v[L(c)*f.pitch+r0+j]:0;
    }
    __syncthreads();
#pragma unroll
    for(U k=0;k<32;k+=8){
        U r=r0+i+k;
        if(r<f.rows)store32(ctptr(f.cache,L(f.start+r)*f.step+c0+j),j,a[j][i+k]);
    }
}
extern "C" __global__ void corner_copy(V* a,V* b,const U* rank,U pitch,U count,U mode,U p){
    for(U q=blockIdx.x*blockDim.x+threadIdx.x;q<count;q+=blockDim.x*gridDim.x){
        U r=q/pitch;
        U k=rank?(rank[r]*pitch+q-r*pitch):q;
        if(mode==0)b[q]=a[k];
        else if(mode==1)a[k]=b[q];
        else if(mode==2)a[k]=sub(a[k]+b[q],p);
        else {U x=a[k],y=b[q];if(mode==3)a[k]=y;b[q]=sub(x+p-y,p);}
    }
}
extern "C" __global__ void corner_unit(V* a,U pitch,U first,U count){
    for(U q=blockIdx.x*blockDim.x+threadIdx.x;q<count;q+=blockDim.x*gridDim.x){
        U i=q/pitch;a[q]=U(q-i*pitch+first==i);
    }
}
extern "C" __global__ void corner_rows(GRID_ARGS CornerRows f){
    U j=blockIdx.x*32+(threadIdx.x&31);
    for(U k=blockIdx.y*8+(threadIdx.x>>5);k<f.size;k+=gridDim.y*8){
        U z=0;
        if(!j&&f.seed)z=U(!k);
        if(j<f.count&&!f.seed){
            auto r=f.rows+4*j;
            if((r[0]>>30)==2){
                U v=r[0]&0xfffffffu;
                auto a=f.from[4]+v;
                z=a[L(k)*f.stride[4]];
                if(k<f.clear)z=f.op.add(z,a[L(k+f.size)*f.stride[4]]);
            }else{
#pragma unroll
                for(U x=0;x<4;x++){
                    U u=r[x],v=f.cols[4*k+x];
                    if(u==0xffffffffu||v==0xffffffffu)continue;
                    U a=f.from[x][L(v&0xfffffffu)*f.stride[x]+(u&0xfffffffu)];
                    U tag=((u|v)>>28)&3;
                    U g=f.h+__popc(x)-1;
                    if(tag==2)a=f.op.u(a,g);
                    a=f.op.sign(a,bool(tag)^bool(g&1));
                    if(v&(1u<<30))a=f.op.sign(f.op.t(a,f.h),true);
                    z=f.op.add(z,a);
                }
            }
        }
        f.to[L(k)*f.pitch+j]=z;
    }
}
struct CTExchange {U address,offset,rows,twice;};
__device__ __forceinline__ CTExchange ctcommand(const CornerTransfer& f,U k){
    if(f.commands)return reinterpret_cast<const CTExchange*>(f.commands)[k];
    U left=f.count-k*f.b;
    return {f.base+f.stride*k,f.first+k*f.b,left<f.b?left:f.b,1};
}
__device__ __forceinline__ U ctvalue(const CornerTransfer& f,U col,U row){
    U code=f.cols[col];
    if(code==0xffffffffu)return 0;
    U v=f.v[L(code&0xfffffffu)*f.pitch+row];
    if((code>>28)==1)return f.op.add(v,f.v[L((code&0xfffffffu)+f.stride)*f.pitch+row]);
    return code>>31?f.op.sign(f.op.u(v,(code>>28)&7),true):v;
}
extern "C" __global__ void corner_save(GRID_ARGS CornerTransfer f){
    __shared__ U tile[32][33];
    U i=threadIdx.x>>5,j=threadIdx.x&31;
    U top=32*blockIdx.x;
    for(U k=blockIdx.y;k<f.n;k+=gridDim.y){
        auto x=ctcommand(f,k);
        U l=top+j;
        U weight=l<f.rows?f.wl[l]:0;
        if(x.twice)weight=f.op.add(weight,weight);
        L pos=L(x.address)*f.b*f.b;
        for(U off=0;off<x.rows;off+=32){
#pragma unroll
            for(U t=0;t<32;t+=8){
                U u=off+i+t;
                U z=0;
                if(u<x.rows){
                    U q=x.offset+u;
                    U v=ctvalue(f,q,l);
                    z=x.twice&2u?f.op.add(v,v):f.op.red(f.op.red(weight*f.wr[q])*v);
                }
                tile[i+t][j]=z;
            }
            __syncthreads();
#pragma unroll
            for(U t=0;t<32;t+=8){
                U u=top+i+t;
                if(u<f.rows)store32(ctptr(f.store,pos+L(u)*f.b+off+j),j,tile[j][i+t]);
            }
            __syncthreads();
        }
    }
}
extern "C" __global__ void corner_trace(GRID_ARGS CornerTransfer f){
    U tid=threadIdx.x&31;
    L sum=0;
    for(U k=blockIdx.y;k<f.n;k+=gridDim.y){
        auto x=ctcommand(f,k);
        L pos=L(x.address)*f.b*f.b;
        for(U q=blockDim.x*blockIdx.x+threadIdx.x;q<x.rows*f.pitch;q+=gridDim.x*blockDim.x){
            U i=q/f.pitch,j=q-i*f.pitch;
            U a=load32(ctptr(f.store,pos+L(i)*f.b+j),tid);
            U y=ctvalue(f,x.offset+i,j);
            if(j<f.rows){
                if(x.twice&2u)y=f.op.red(f.op.red(f.wl[j]*f.wr[x.offset+i])*y);
                sum+=f.op.red(a*y);
            }
        }
    }
    for(U d=16;d;d>>=1)sum+=__shfl_down_sync(0xffffffffu,sum,d);
    if(!tid&&sum)atomicAdd(f.total,sum);
}
#endif

#ifdef __CUDACC__
#if BITS==8
using CTWord=uint2;
#else
using CTWord=uint4;
#endif
__device__ __forceinline__ U ctfrag(U row,U col,U width){
    return ((row>>3)*(width>>5)+(col>>5))*32+(row&7)*4+((col>>2)&3);
}
__device__ __forceinline__ void ctval(CTWord* base,U r,U c,U w,U value){
    CTWord* item=base+ctfrag(r,c,w);
    U sub=(c>>4)&1;
    B* dst=(B*)item+4*sub+(c&3);
#if BITS==8
    *dst=B(value);
#elif BITS==9
    dst[0]=B(value>>1);dst[8]=B((value+1)>>1);
#else
    dst[0]=B(value);dst[8]=B(value>>8);
#endif
}
__device__ __forceinline__ U ctelement(const CTWord* base,U r,U c,U w){
    const B* addr=(const B*)(base+ctfrag(r,c,w))+4*((c>>4)&1)+(c&3);
#if BITS==8
    return addr[0];
#elif BITS==9
    return addr[0]+addr[8];
#else
    return addr[0]+256u*addr[8];
#endif
}
extern "C" __global__ void corner_matrix(CTWord* dst,const V* x,U n,U w,U first,U pitch){
    for(U q=blockIdx.x*blockDim.x+threadIdx.x;q<w*pitch;q+=blockDim.x*gridDim.x){
        U row=q/pitch,col=q-row*pitch+first;
        ctval(dst,row,col,w,row<n&&col<n?x[q]:0);
    }
}
extern "C" __global__ void corner_input(CTWord* dst,const V* x,U n,U w,U pitch,const U* group){
    if(group){
        auto t=group+blockIdx.z*4;
        x=(t[0]>>31?reinterpret_cast<const V*>(dst):x)+L(t[0]&0x7fffffffu)*pitch;
        dst+=L(t[2])*(pitch/8);
    }
    __shared__ U tmp[32][33];
    U i=threadIdx.x>>5,j=threadIdx.x&31;
    U a=blockIdx.x*32,b=blockIdx.y*32;
#pragma unroll
    for(U k=0;k<32;k+=8)tmp[i+k][j]=a+i+k<n?x[(a+i+k)*pitch+b+j]:0;
    __syncthreads();
    U row=threadIdx.x>>2,c=(threadIdx.x&3)*4;
    if(row<32){
        CTWord words{};
        U low[2]={0,0};
#if BITS!=8
        U high[2]={0,0};
#endif
#pragma unroll
        for(U p=0;p<2;p++){
#pragma unroll
            for(U s=0;s<4;s++){
                U v=tmp[p*16+c+s][row];
#if BITS==8
                low[p]|=v<<(8*s);
#elif BITS==9
                low[p]|=(v>>1)<<(8*s);high[p]|=((v+1)>>1)<<(8*s);
#else
                low[p]|=(v&255u)<<(8*s);high[p]|=(v>>8)<<(8*s);
#endif
            }
        }
        words.x=low[0];words.y=low[1];
#if BITS!=8
        words.z=high[0];words.w=high[1];
#endif
        dst[ctfrag(b+row,a+c,w)]=words;
    }
}
__device__ __forceinline__ void ctgroup(CTWord*& b,V*& v,U pitch,const U* group){
    if(!group)return;
    auto t=group+blockIdx.z*4;
    v=(t[1]>>31?reinterpret_cast<V*>(b):v)+L(t[1]&0x7fffffffu)*pitch;
    b+=L(t[2])*(pitch/8);
}
extern "C" __global__ void corner_basic(const CTWord* a,CTWord* b,V* v,U n,U w,U pitch,FusionRing op,const U* group){
    ctgroup(b,v,pitch,group);
    for(U q=blockIdx.x*blockDim.x+threadIdx.x;q<n*pitch;q+=blockDim.x*gridDim.x){
        U row=q/pitch,col=q-row*pitch;
#if BITS>9
        L sum=0;
        for(U k=0;k<w;k++)sum+=L(ctelement(a,row,k,w))*ctelement(b,col,k,w);
        v[q]=U(sum%op.p);
#else
        U sum=0;
        for(U k=0;k<w;k++)sum+=ctelement(a,row,k,w)*ctelement(b,col,k,w);
        v[q]=op.red(sum);
#endif
    }
}
#if __CUDA_ARCH__ >= 800
struct CTAcc {U v[4];};
__device__ __forceinline__ void ctmma(CTAcc& t,U a,U b,U c,U d,U e,U f){
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(t.v[0]),"+r"(t.v[1]),"+r"(t.v[2]),"+r"(t.v[3])
                 : "r"(a),"r"(b),"r"(c),"r"(d),"r"(e),"r"(f));
}
struct CTDot {
    CTAcc a;
#if BITS!=8
    CTAcc b;
#endif
#if BITS>9
    CTAcc c;
#endif
    __device__ __forceinline__ void add(CTWord x,CTWord y,CTWord z){
        ctmma(a,x.x,y.x,x.y,y.y,z.x,z.y);
#if BITS==9
        ctmma(a,x.z,y.z,x.w,y.w,z.z,z.w);
        ctmma(b,x.z-x.x,y.z-y.x,x.w-x.y,y.w-y.y,z.z-z.x,z.w-z.y);
#elif BITS>9
        ctmma(b,x.x,y.x,x.y,y.y,z.z,z.w);
        ctmma(b,x.z,y.z,x.w,y.w,z.x,z.y);
        ctmma(c,x.z,y.z,x.w,y.w,z.z,z.w);
#endif
    }
    __device__ __forceinline__ U value(U k,const FusionRing& op)const{
#if BITS==8
        return op.red(a.v[k]);
#elif BITS==9
        return op.red(2*a.v[k]-b.v[k]);
#else
        U mid=op.red(256u*op.red(c.v[k])+b.v[k]);
        return op.red(256u*mid+a.v[k]);
#endif
    }
};
#endif
extern "C" __global__ void corner_product(const CTWord* a,CTWord* b,V* v,U n,U w,U pitch,FusionRing op,const U* group){
#if __CUDA_ARCH__ >= 800
    ctgroup(b,v,pitch,group);
    U lane=threadIdx.x&31,warp=(blockDim.x*blockIdx.x+threadIdx.x)>>5;
    U row=(warp/(pitch>>5))*32,col=warp*32%pitch;
    if(row>=n)return;
    CTDot c[2][4]={};
    U depth=w>>5;
    a+=row/8*depth*32+lane;
    b+=col/8*depth*32+lane;
#pragma unroll 2
    for(U k=0;k<depth;k++){
        CTWord x[4],y[4];
#pragma unroll
        for(U j=0;j<4;j++){
            x[j]=a[(j*depth+k)*32];y[j]=b[(j*depth+k)*32];
        }
#pragma unroll
        for(U i=0;i<2;i++){
            auto p=x[2*i],q=x[2*i+1];
#pragma unroll
            for(U j=0;j<4;j++)c[i][j].add(p,q,y[j]);
        }
    }
#pragma unroll
    for(U i=0;i<2;i++){
#pragma unroll
        for(U j=0;j<4;j++){
#pragma unroll
            for(U q=0;q<4;q++){
                U r=row+16*i+8*(q>>1)+(lane>>2);
                U y=col+8*j+2*(lane&3)+(q&1);
                if(r<n)v[r*pitch+y]=c[i][j].value(q,op);
            }
        }
    }
#endif
}
#endif

#ifdef __CUDACC__
#if __CUDA_ARCH__ >= 800
template<int M,int N,int DEPTH,int THREADS>
__device__ __forceinline__ void ctIssueNext(CTWord* stage,const CTWord* a,const CTWord* b,
              U row,U col,U n,U w,U pitch,U k){
    constexpr U nr=M/8,nc=N/8;
    constexpr U GROUPS=(nr+nc)*DEPTH;
    constexpr U STEP=THREADS/32;
    U depth=w>>5;
#pragma unroll
    for(U off=0;off<GROUPS;off+=STEP){
        U index=off+(threadIdx.x>>5);
        if(index<GROUPS){
            U side=index% (nr+nc),chunk=index/(nr+nc)+k;
            bool isA=side<nr;
            U r=isA?row+side*8:col+(side-nr)*8;
            bool valid=r<(isA?n:pitch)&&chunk<depth;
            U lane=threadIdx.x&31;
            const CTWord* src=(isA?a:b)+(valid?((r/8)*depth+chunk)*32:0)+lane;
            U dst=U(__cvta_generic_to_shared(stage+index*32+lane));
            U len=valid?sizeof(CTWord):0;
#if BITS==8
            asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;"::"r"(dst),"l"(src),"r"(len));
#else
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"::"r"(dst),"l"(src),"r"(len));
#endif
        }
    }
    asm volatile("cp.async.commit_group;");
}
template<int RM,int CN,int WM,int WN,int D>
__device__ __forceinline__ void ctTiledBlock(const CTWord* a,const CTWord* b,V* v,U n,U w,U pitch,FusionRing op){
    constexpr U M=RM*WM,N=CN*WN,THREADS=WM*WN*32;
    constexpr U STRIDE=(M+N)/8*32,SIZE=STRIDE*D;
    __shared__ CTWord table[2][SIZE];
    U warp=threadIdx.x>>5,lane=threadIdx.x&31;
    U X=blockIdx.x*M,Y=blockIdx.y*N;
    U row=RM*(warp/WN),col=CN*(warp%WN);
    CTDot c[RM/16][CN/8]={};
    ctIssueNext<M,N,D,THREADS>(table[0],a,b,X,Y,n,w,pitch,0);
    U depth=w>>5;
    for(U k=0,t=0;k<depth;k+=D,t^=1){
        ctIssueNext<M,N,D,THREADS>(table[1-t],a,b,X,Y,n,w,pitch,k+D);
        asm volatile("cp.async.wait_group 1;");
        __syncthreads();
#pragma unroll
        for(U q=0;q<D;q++){
            const auto* sm=table[t]+q*STRIDE+lane;
            CTWord x[RM/8],y[CN/8];
#pragma unroll
            for(U j=0;j<RM/8;j++)x[j]=sm[(row/8+j)*32];
#pragma unroll
            for(U j=0;j<CN/8;j++)y[j]=sm[(M/8+col/8+j)*32];
#pragma unroll
            for(U i=0;i<RM/16;i++){
                auto l=x[2*i],r=x[2*i+1];
#pragma unroll
                for(U j=0;j<CN/8;j++)c[i][j].add(l,r,y[j]);
            }
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_all;");
#pragma unroll
    for(U i=0;i<RM/16;i++){
#pragma unroll
        for(U j=0;j<CN/8;j++){
#pragma unroll
            for(U q=0;q<4;q++){
                U r=X+row+16*i+8*(q>>1)+(lane>>2);
                U y=Y+col+8*j+2*(lane&3)+(q&1);
                if(r<n&&y<pitch)v[r*pitch+y]=c[i][j].value(q,op);
            }
        }
    }
}
#endif
extern "C" __global__ void corner_tiled(const CTWord* a,CTWord* b,V* v,U n,U w,U pitch,FusionRing op,const U* group){
#if __CUDA_ARCH__ >= 800
    ctgroup(b,v,pitch,group);
#if BITS>9
    ctTiledBlock<32,32,2,2,1>(a,b,v,n,w,pitch,op);
#else
    ctTiledBlock<32,64,2,2,1>(a,b,v,n,w,pitch,op);
#endif
#endif
}
#endif
