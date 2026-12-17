#if __CUDACC_VER_MAJOR__ >= 12 && __CUDA_ARCH__ >= 700
#define GRID_ARGS __grid_constant__ const
#else
#define GRID_ARGS const
#endif
struct SmallOp {H i[10],sig,pad;};
struct ArmBatch {U ids,rows,begin[8];};
struct ArmWork {
    V* x;
    const ArmBatch* blocks;
    const U* index;
    const SmallOp* ops;
    U start,ntiles,pitch,nstep,flags,right;
    FusionRing op;
};
struct Scratch {
    const SmallOp& ins;
    V* x;
    const FusionRing& op;
    __device__ __forceinline__ U get(U k)const{return x[32*ins.i[k]];}
    __device__ __forceinline__ void put(U k,U v){x[32*ins.i[k]]=v;}
    __device__ __forceinline__ void inc(U k,U v){put(k,op.add(get(k),v));}
};
extern "C" __global__ void arm_kernel(GRID_ARGS ArmWork f){
    __shared__ V pool[ARM_HEIGHT*32];
    U id=blockIdx.x/f.ntiles,b=blockIdx.x-id*f.ntiles;
    const ArmBatch& job=f.blocks[f.start+id];
    U w=threadIdx.x>>5,lane=threadIdx.x&31,nw=blockDim.x>>5;
    L base=L(b)*32;
    V* x=f.x+base+lane;
    V* s=pool+lane;
    const U* idx=f.index+job.ids;
    for(U j=w;j<job.rows;j+=nw){
        U m=idx[j];
        s[32*j]=x[L(m)*f.pitch];
    }
    __syncthreads();
    for(U j=0;j<f.nstep;j++){
        bool first=(f.flags&1)&&!j,last=(f.flags&2)&&j+1==f.nstep;
        U end=job.begin[j+1];
        for(U q=job.begin[j]+w;q<end;q+=nw){
            const SmallOp& ins=f.ops[q];
            Scratch v{ins,s,f.op};
            side_apply(ins,v,f.op,first,last);
        }
        __syncthreads();
    }
    for(U j=w;j<job.rows;j+=nw){
        U m=idx[j];
        x[L(m)*f.pitch]=s[32*j];
    }
}

extern "C" __global__ void arm_fill(V* x,L count,U p){
    for(L i=blockIdx.x*blockDim.x+threadIdx.x;i<count;i+=blockDim.x*gridDim.x){
        U z=U(i)+0x5e2da91bu;
        z=(z^(z>>16))*0x7feb352du;
        z=(z^(z>>15))*0x846ca68bu;
        x[i]=V((z^(z>>16))%p);
    }
}
extern "C" __global__ void arm_read(V* dst,const V* x,U pitch,U start,U count,L cells){
    for(L i=blockIdx.x*blockDim.x+threadIdx.x;i<cells;i+=blockDim.x*gridDim.x)
        dst[i]=x[i/count*pitch+start+i%count];
}
