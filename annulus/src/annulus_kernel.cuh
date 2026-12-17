extern "C" __global__ void annular_matrix(CTWord* dst,const V* x,U n,U d,U w,U first,U pitch){
    U count=((n+31)&~31u)*pitch;
    for(U q=blockIdx.x*blockDim.x+threadIdx.x;q<count;q+=blockDim.x*gridDim.x){
        U row=q/pitch,col=q-row*pitch+first;
        ctval(dst,row,col,w,row<n&&col<d?x[q]:0);
    }
}
extern "C" __global__ void annular_start(V* x,U pitch,U rows,U count,const U* ids){
    for(L q=blockIdx.x*blockDim.x+threadIdx.x;q<L(pitch)*rows;q+=blockDim.x*gridDim.x){
        U row=U(q/pitch),j=U(q)-row*pitch;
        x[q]=U(j<count&&ids[j]==row);
    }
}
extern "C" __global__ void annular_trace(const V* x,U pitch,const U* ids,U count,U scale,FusionRing op,L* total){
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    U a=i<count?op.red(scale*x[L(ids[i])*pitch+i]):0;
    for(U d=16;d;d>>=1)a+=__shfl_down_sync(0xffffffffu,a,d);
    if(!(threadIdx.x&31)&&a)atomicAdd(total,L(a));
}
extern "C" __global__ void annular_retain(const V* x,V* y,U pitch,U last,U rows){
    for(U i=blockIdx.x*blockDim.x+threadIdx.x;i<rows;i+=blockDim.x*gridDim.x)
        y[i]=x[L(i)*pitch+last];
}

struct AnnularStep {
    V* dst;
    const V* prev[5];
    const U* map[5];
    const U* parents;
    U stride[5];
    U size,clear,pitch,count,h,seed,dual,span;
    FusionRing op;
};
extern "C" __global__ void annular_step(AnnularStep a){
    U j=32*blockIdx.x+(threadIdx.x&31);
    if(j>=a.span)return;
    U link=j<a.count&&a.parents?a.parents[j]:0;
    U tag=link>>28;
    if(a.dual&&tag>=2&&tag<=3)tag=5-tag;
    U column=link&0xfffffffu;
    auto v=a.prev[tag];
    for(U i=8*blockIdx.y+(threadIdx.x>>5);i<a.size;i+=8*gridDim.y){
        U z=0;
        if(!a.parents)z=U(!j&&i==a.seed);
        else if(j<a.count&&v){
            if(!tag){
                z=v[L(i)*a.stride[0]+column];
                if(i<a.clear)z=a.op.add(z,v[L(i+a.size)*a.stride[0]+column]);
            }else{
#ifdef TRIE_ANNULUS
                U q=a.map[tag][i>>5];
                if(q!=0xffffffffu)
                    q=q&0x40000000u?a.map[tag][(q^0x40000000u)+(i&31)]:q+(i&31);
#else
                U q=a.map[tag][i];
#endif
                if(q!=0xffffffffu){
                    z=v[L(q&0x7fffffffu)*a.stride[tag]+column];
                    if(q>>31)z=a.op.sign(a.op.t(z,a.h),true);
                }
            }
        }
        a.dst[L(i)*a.pitch+j]=z;
    }
}
extern "C" __global__ void annular_join(const V* x,const V* y,const U* dual,
     const U* weights,const U* lane,U size,U pitch,U count,FusionRing op,L* total){
    L sum=0;
    for(L i=blockIdx.x*blockDim.x+threadIdx.x;i<L(size)*pitch;i+=blockDim.x*gridDim.x){
        U k=U(i)/pitch,j=U(i)-k*pitch;
        if(j<count){
            U pair=op.red(U(x[i])*y[L(dual[k])*pitch+j]);
            sum+=op.red(op.red(pair*weights[k])*lane[j]);
        }
    }
    for(U d=16;d;d>>=1)sum+=__shfl_down_sync(0xffffffffu,sum,d);
    if(!(threadIdx.x&31)&&sum)atomicAdd(total,sum);
}

extern "C" __global__ void annular_mirror(const V* x,const V* y,const U* dual,
     const U* weights,const U* lane,U size,U pitch,U count,FusionRing op,L* total){
    L sum=0;
    for(U k=blockIdx.x;k<size;k+=gridDim.x){
        U tag=weights[k]>>16,weight=weights[k]&65535;
        U v=0;
        for(U j=threadIdx.x;j<count;j+=blockDim.x){
            U pair=op.red(U(x[L(k)*pitch+j])*y[L(dual[k])*pitch+j]);
            v+=op.red(op.red(pair*weight)*lane[j]);
        }
        sum+=v;
        if(tag){
            for(U d=16;d;d>>=1)v+=__shfl_down_sync(0xffffffffu,v,d);
            if(!(threadIdx.x&31)&&v)atomicAdd(total+tag,L(v));
        }
    }
    for(U d=16;d;d>>=1)sum+=__shfl_down_sync(0xffffffffu,sum,d);
    if(!(threadIdx.x&31)&&sum)atomicAdd(total,sum);
}
