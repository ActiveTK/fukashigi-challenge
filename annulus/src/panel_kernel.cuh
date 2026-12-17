struct FixArm {U pos[4],sig;};
struct PanelOut {L dest;U stride,rows,src,link;};
struct PanelIn {U dest,rows,n,tile[4],depth;};
struct PanelArgs {
    U** pages;
    V* z;
    const U *row,*col,*blocked,*held;
    const FixArm* restore;
    L start,arena;
    U b,width,height,nshort,band,rows,pitch,offset;
    FusionRing op;
};
struct PanelPush {
    PanelArgs f;
    const PanelOut* out;
    const U* value;
    U num;
};
struct PanelPull {
    PanelArgs f;
    const PanelIn* in;
    const U* map;
    U depth,channel;
    L previous,*extra;
};
__device__ __forceinline__ U* panel_slot(U** pages,L slot){
#ifdef PANEL_SLAB
    return pages[slot>>32]+(U(slot)>>5)*BITS;
#else
    return pages[slot>>25]+((U(slot)>>5)&0xfffffu)*BITS;
#endif
}
__device__ __forceinline__ L panel_offset(U i,U j,U width){
#ifdef PANEL_SLAB
    return (L(j/PANEL_SLAB)<<32)+L(i)*PANEL_SLAB+j%PANEL_SLAB;
#else
    return L(i)*width+j;
#endif
}
__device__ __forceinline__ L panel_tile(U i,U r,U c,U b){
#ifdef PANEL_SLAB
    return (L(i)<<32)+L(r)*PANEL_SLAB+c;
#else
    return (L(i)*b+r)*b+c;
#endif
}
__device__ __forceinline__ U panel_at(U** pages,L slot) {
    const U* buf=panel_slot(pages,slot);
    U i=U(slot)&31;
#if BITS==16
    return reinterpret_cast<const H*>(buf)[i];
#else
    U x=reinterpret_cast<const B*>(buf)[i];
#pragma unroll
    for(U k=8;k<BITS;k++)x|=((buf[k]>>i)&1)<<k;
    return x;
#endif
}
struct InitPanel {
    U** pages;
    L start;
    const U *a,*b;
    U cols,first,n,minus,p;
};
extern "C" __global__ void panel_init(InitPanel f){
    U lane=threadIdx.x&31;
    L total=L(f.cols)*f.n;
    for(L q=blockIdx.x*blockDim.x+threadIdx.x;q<total;q+=blockDim.x*gridDim.x){
        U v=0;
        U i=U(q/f.cols),j=U(q-L(i)*f.cols);
        if(f.a){
            U mask=f.a[i+f.first]&f.b[j];
            v=sub((mask&1)+((mask&2)?(f.minus?f.p-1:1):0),f.p);
        }
        store32(panel_slot(f.pages,f.start+panel_offset(f.first+i,j,f.cols)),lane,v);
    }
}
__device__ __forceinline__ L drow(const PanelArgs& f,U row,U col){
    U b=f.b;
    U i=f.held[(row/b)*(f.width/b)+col/b];
    return f.arena+panel_tile(i,row%b,col%b,b);
}
template<bool save>
__device__ __forceinline__ void panel_first(const PanelArgs& f){
    U lane=threadIdx.x&31;
    U n=f.height+(save?f.nshort:0);
    for(L q=blockIdx.x*blockDim.x+threadIdx.x;q<L(n)*f.b;q+=blockDim.x*gridDim.x){
        U i=U(q/f.b),j=U(q-L(i)*f.b);
        L a=L(f.row[i])*f.b+j;
        L at=i<f.height?f.start+panel_offset(i,j+f.offset,f.width):drow(f,i-f.height,f.offset+j);
        if(save)store32(panel_slot(f.pages,at),lane,f.z[a]);
        else f.z[a]=load32(panel_slot(f.pages,at),lane);
    }
}
extern "C" __global__ void panel_left_in(GRID_ARGS PanelArgs f){panel_first<false>(f);}
extern "C" __global__ void panel_left_out(GRID_ARGS PanelArgs f){panel_first<true>(f);}

__device__ __forceinline__ U panel_read(const PanelArgs& f,U i,U j,U lane){
    return load32(panel_slot(f.pages,f.start+panel_offset(i,j,f.width)),lane);
}
__device__ __forceinline__ U panel_cap(const PanelArgs& f,U i,U j,U lane){
    if(i<f.nshort)return load32(panel_slot(f.pages,drow(f,i,j)),lane);
    FixArm r=f.restore[i];
    U v=panel_read(f,r.pos[0],j,lane);
    if((r.sig&3)==1)return v;
    U w=panel_read(f,r.pos[1],j,lane);
    if((r.sig&3)==2)return f.op.add(f.op.sign(v,r.sig&4),w);
    U h=r.sig>>4;
    U z=panel_read(f,r.pos[2],j,lane);
    U y=h?panel_read(f,r.pos[3],j,lane):0;
    return f.op.add(f.op.add(v,y),f.op.sign(f.op.sub(w,f.op.t(z,h)),r.sig&4));
}
extern "C" __global__ void panel_right_in(GRID_ARGS PanelArgs f){
    __shared__ U a[32][33];
    U i=threadIdx.x>>5,j=threadIdx.x&31;
    U top=blockIdx.y*32;
    bool parked=top>=f.offset;
    if(parked)top-=f.offset;
    for(U u=blockIdx.x*32;u<f.width;u+=gridDim.x*32){
#pragma unroll
        for(U k=0;k<32;k+=8){
            U r=top+i+k,t=f.band+r;
            U v=0;
            if(r<f.rows)v=parked?panel_cap(f,t,u+j,j):panel_read(f,t,u+j,j);
            a[i+k][j]=v;
        }
        __syncthreads();
#pragma unroll
        for(U k=0;k<32;k+=8){
            U l=f.col[u+i+k];
            if(l!=0xffffffffu)f.z[L(l)*f.pitch+blockIdx.y*32+j]=a[j][i+k];
        }
        __syncthreads();
    }
}
extern "C" __global__ void panel_send(GRID_ARGS PanelPush g){
    const PanelArgs& f=g.f;
    U lane=threadIdx.x&31;
    U groups=f.offset>>5;
    for(U k=blockIdx.y;k<g.num;k+=gridDim.y){
        PanelOut q=g.out[k];
        U factor=g.value[q.link];
        U pitch=q.stride?q.stride:f.b;
        for(U w=blockIdx.x*(blockDim.x>>5)+(threadIdx.x>>5);w<groups*q.rows;w+=gridDim.x*(blockDim.x>>5)){
            U j=w/groups,i=(w-j*groups)*32+lane;
            U src=f.col[q.src+j];
            U v=i<f.rows?f.op.red(factor*f.z[L(src)*f.pitch+i]):0;
            U* dst=panel_slot(f.pages,q.dest+L(j)*pitch+i);
            if(q.stride)v=f.op.add(v,load32(dst,lane));
            store32(dst,lane,v);
        }
    }
}
extern "C" __global__ void panel_right_out(GRID_ARGS PanelPull g){
    const PanelArgs& f=g.f;
    __shared__ U a[32][33];
    U i=threadIdx.x>>5,j=threadIdx.x&31;
    U top=blockIdx.y*32;
    L extra=0;
    for(U u=blockIdx.x*32;u<f.width;u+=gridDim.x*32){
#pragma unroll
        for(U k=0;k<32;k+=8){
            U l=f.col[u+i+k],v=0;
            if(l!=0xffffffffu){
                U d=f.blocked[l];
                const V* x=f.z+L(l)*f.pitch+top+j;
                v=x[0]+(f.offset<f.pitch?x[f.offset]:0);
                if(d!=0xffffffffu){
                    const V* y=f.z+L(d)*f.pitch+top+j;
                    v+=y[0]+(f.offset<f.pitch?y[f.offset]:0);
                }
            }
            a[i+k][j]=v;
        }
        __syncthreads();
        U id=g.map[u>>5];
#pragma unroll
        for(U k=0;k<32;k+=8){
            U r=top+i+k;
            if(r>=f.rows)continue;
            U v=a[j][i+k],cross=0;
            bool incoming=false;
            if(id){
                const PanelIn& z=g.in[id-1];
                U col=u+j-z.dest;
                for(U t=0;t<z.n;t++){
                    U level=(z.depth>>(4*t))&15;
                    if(level>g.depth)continue;
                    L off=f.arena+panel_tile(z.tile[t],r,col,f.b);
                    U add=load32(panel_slot(f.pages,off),j);
                    v+=add;
                    if(level>g.channel){cross+=add;incoming=true;}
                }
            }
            L at=f.start+panel_offset(f.band+r,u+j,f.width);
            store32(panel_slot(f.pages,at),j,f.op.red(v));
            if(g.extra && incoming){
                U old=load32(panel_slot(f.pages,g.previous+at-f.start),j);
                extra+=f.op.red(old*f.op.red(cross));
            }
        }
        __syncthreads();
    }
    if(g.extra){
        for(U d=16;d;d>>=1)extra+=__shfl_down_sync(0xffffffffu,extra,d);
        if(!j && extra)atomicAdd(g.extra,extra);
    }
}
struct PanelDot {
    U** pages;
    L* total;
    const U *dr,*dc,*wr,*wc;
    L base,previous;
    U width,first,n;
    FusionRing op;
};
template<int mode> __device__ __forceinline__ void form_panel(const PanelDot& f){
    U lane=threadIdx.x&31;
    L num=L(f.n)*f.width;
    L sum=0;
    for(L q=blockIdx.x*blockDim.x+threadIdx.x;q<num;q+=blockDim.x*gridDim.x){
        U m=U(q/f.width),k=U(q-L(m)*f.width),r=m+f.first;
        L off=panel_offset(r,k,f.width);
        U w=0;
        if(mode==2)w=load32(panel_slot(f.pages,f.previous+off),lane);
        else {
            U z=f.dc[k];
            if(z!=0xffffffffu){
                U t=panel_at(f.pages,f.base+panel_offset(f.dr[r],z,f.width));
                w=f.op.red(t*f.op.red(f.wr[r]*f.wc[k]));
            }
        }
        if(mode==1)store32(panel_slot(f.pages,f.previous+off),lane,w);
        else {
            U y=load32(panel_slot(f.pages,f.base+off),lane);
            sum+=f.op.red(w*y);
        }
    }
    for(U d=16;d;d>>=1)sum+=__shfl_down_sync(0xffffffffu,sum,d);
    if(!lane && sum)atomicAdd(f.total,sum);
}
extern "C" __global__ void panel_dot(GRID_ARGS PanelDot f){form_panel<0>(f);}
extern "C" __global__ void panel_snapshot(GRID_ARGS PanelDot f){form_panel<1>(f);}
extern "C" __global__ void panel_cross(GRID_ARGS PanelDot f){form_panel<2>(f);}
extern "C" __global__ void panel_result(U** pages,L at,U* dst,U row){
    if(!threadIdx.x)dst[row]=panel_at(pages,at);
}
