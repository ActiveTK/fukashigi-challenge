#ifdef __CUDACC__
#define FT __device__ __forceinline__
#else
#define FT inline
#endif
using FU=unsigned;
struct FusionRing {
    FU p,recip,inv[8];
    FT FU red(FU z)const{
#ifdef __CUDACC__
        FU x=z-__umulhi(z,recip)*p;
#else
        FU x=z-FU((static_cast<unsigned long long>(z)*recip)>>32)*p;
#endif
        return x>=p?x-p:x;
    }
    FT FU add(FU x,FU y)const{FU a=x+y;return a>=p?a-p:a;}
    FT FU sign(FU v,bool neg)const{return neg && v?p-v:v;}
    FT FU sub(FU x,FU y)const{return x>=y?x-y:x+p-y;}
    FT FU t(FU x,FU a)const{return add(x,red(inv[a]*x));}
    FT FU u(FU x,FU a)const{return sub(x,red(inv[a]*x));}
};
FT FU fpop(FU x){
#ifdef __CUDACC__
    return __popc(x);
#else
    return std::popcount(x);
#endif
}
struct FusionChange {
    FU a,pair,index[4],n;
    template<class X>
    FT void transform(X* v,const FusionRing& op,bool toLeft)const{
        if(n==1)return;
        FU x=v[index[0]],y=v[index[1]];
        bool odd=a&1;
        if(pair==6){
            FU z=v[index[2]],w=a?v[index[3]]:0;
            v[index[0]]=X(op.add(op.sign(x,!odd),y));
            v[index[1]]=X(op.sign(y,odd));
            v[index[2]]=X(op.add(op.add(y,w),op.sign(op.sub(z,op.t(x,a)),odd)));
            if(a)v[index[3]]=X(op.sign(op.add(op.u(y,a),w),!odd));
        }else if(pair==1 || pair==11){
            bool sign=odd^(pair==1);
            v[index[0]]=X(op.add(op.sign(x,sign),y));
            v[index[1]]=X(op.sign(y,!sign));
        }else v[index[1]]=X(op.add(y,op.sign(x,toLeft^(pair==2))));
    }
};

template<class X>
FT void fusion_mix(const FusionRing& op,FU flags,X* a,X* b,X* d,X* dr,FU q){
    FU mode=flags&248;
    FU av=a[q],bv=b[q],y=op.add(av,bv);
    if(mode==16 || mode==48){
        FU a1=op.add(y,dr[q]),b1=op.add(y,d[q]);
        a[q]=X(a1);b[q]=X(b1);
        if(mode==48){d[q]=X(a1);dr[q]=X(b1);}
    }else if(mode==64){
        FU b1=op.add(y,d[q]);
        a[q]=X(op.add(y,b1));b[q]=X(b1);d[q]=X(y);
    }else {
        b[q]=X((flags&1)?y:op.add(y,d[q]));
        if(flags&2)a[q]=X(y);else d[q]=X(bv);
    }
}
#undef FT

#ifdef __CUDACC__
#define AF __device__ __forceinline__
#else
#define AF inline
#endif
struct SideOp {
    FU i[10],sig;
};
struct ArmPort {
    FU row[3][4];
};
struct ArmType {
    FU kind,a;
    AF bool odd()const{return kind==1;}
    AF bool hasWord()const{return kind!=0;}
    AF bool allows(FU z)const{return kind?(a || z!=3):!z;}
    AF FU next(FU z)const{return kind?a+1-fpop(z):0;}
};

template<class R,class I,class O>
AF void side_apply(const I& ins,R& v,const O& op,bool first,bool last){
    FU type=ins.sig&3;
    FU a=v.get(0);
    if(!type){
        FU b=v.get(1),y=op.add(a,b);
        v.put(1,first?y:op.add(y,v.get(2)));
        if(last)v.put(0,y);else v.put(2,b);
        return;
    }
    FU y=first?a:op.add(a,v.get(1));
    FU sum=v.get(2);
    if(type==1){
        v.inc(3,a);
    }else if(type==2){
        sum=op.add(op.sign(sum,ins.sig&4),v.get(3));
        v.inc(4,op.sign(a,ins.sig&8));
        v.inc(5,a);
    }else {
        FU level=ins.sig>>4;
        bool neg=ins.sig&4;
        FU av=v.get(4),yy=first?av:op.add(av,v.get(5));
        FU bc=v.get(6),cb=v.get(7),ad=v.get(8),da=level?v.get(9):0;
        FU cap=op.add(op.add(bc,da),op.sign(op.sub(cb,op.t(ad,level)),neg));
        v.inc(3,av);
        v.put(6,op.add(bc,op.sign(a,neg)));v.put(7,op.add(cb,a));
        v.put(8,op.add(ad,a));
        if(level)v.put(9,op.add(da,op.sign(op.u(a,level),!neg)));
        if(last)v.put(4,op.add(yy,cap));
        else {if(!first)v.put(4,yy);v.put(5,cap);}
    }
    if(last)v.put(0,op.add(y,sum));
    else {if(!first)v.put(0,y);v.put(1,sum);}
}

struct ArmCell {
    FU row,col,h;
};
struct ArmNode {
    const ArmPort& v;
    ArmType t;
    AF FU zero(FU z=0)const{return v.row[0][z];}
    AF FU blocked(FU z=0)const{return v.row[1][z];}
    AF FU occupied(FU z=0)const{return v.row[2][z];}
};

template<class R>
AF void arm_single(R& buf,ArmCell a,ArmCell b,ArmCell d,ArmCell dr,bool turn,
               bool minus,const FusionRing& op){
    FU av=buf.get(a),bv=buf.get(b);
    FU x=op.add(av,op.sign(bv,minus)),y=op.sign(x,minus);
    FU aa=op.add(x,buf.get(dr)),bb=op.add(y,buf.get(d));
    buf.put(a,aa);buf.put(b,bb);
    if(turn){buf.put(d,op.sign(aa,minus));buf.put(dr,op.sign(bb,minus));}
}

template<class R>
AF void arm_change(R& buf,const ArmNode& u,const ArmNode& v,FU pair,
                        bool turn,bool minus,const FusionRing& op){
    FusionChange t;
    t.pair=pair;t.a=u.t.a;t.n=1;
    FU list[4];list[0]=pair;
    if(pair==6){list[1]=6;list[0]=3;list[2]=9;list[3]=12;t.n=t.a?4:3;}
    else if(pair==1 || pair==2 || pair==7 || pair==11){
        list[1]=(pair>>2)+4*(pair&3);t.n=2;
    }
    FU a[4],b[4],d[4],r[4];
    for(FU j=0;j<t.n;j++){
        t.index[j]=j;
        FU x=list[j]>>2,y=3-(list[j]&3),h=u.t.next(x);
        a[j]=buf.get({u.occupied(x),v.zero(y),h});
        b[j]=op.sign(buf.get({v.occupied(y),u.zero(x),h}),minus);
        d[j]=op.sign(buf.get({v.occupied(y),u.blocked(x),h}),minus);
        r[j]=buf.get({u.occupied(x),v.blocked(y),h});
    }
    t.transform(b,op,true);t.transform(d,op,true);
    for(FU j=0;j<t.n;j++)fusion_mix(op,turn?48:16,a,b,d,r,j);
    t.transform(b,op,false);
    if(turn)t.transform(d,op,false);
    for(FU j=0;j<t.n;j++){
        FU x=list[j]>>2,y=3-(list[j]&3),h=u.t.next(x);
        buf.put({u.occupied(x),v.zero(y),h},a[j]);
        buf.put({v.occupied(y),u.zero(x),h},op.sign(b[j],minus));
        if(turn){
            buf.put({v.occupied(y),u.blocked(x),h},op.sign(d[j],minus));
            buf.put({u.occupied(x),v.blocked(y),h},r[j]);
        }
    }
}

template<class R>
AF FU arm_empty(R& buf,const ArmNode& u,const ArmNode& v,FU z,FU cap,
                bool turn,bool minus,const FusionRing& op){
    FU h=u.t.a;
    ArmCell a{u.zero(),v.zero(z),h},d{u.blocked(),v.zero(z),h};
    ArmCell r{u.zero(),v.blocked(z),h},both{u.blocked(),v.blocked(z),h};
    FU x=buf.get(a);
    cap=op.sign(cap,minus);
    FU y=op.red(x+buf.get(d)+buf.get(r)+buf.get(both)+cap);
    buf.put(a,y);
    if(turn){
        buf.put(d,0);buf.put(r,0);buf.put(both,cap);
    }
    return op.sign(turn?op.add(x,y):x,minus);
}
AF ArmCell arm_big(const ArmNode& u,const ArmNode& v,FU x,FU y){
    return {v.occupied(x),u.occupied(3-y),v.t.next(x)};
}
template<class R>
AF void arm_two(R& buf,const ArmNode& u,const ArmNode& v,bool turn,bool minus,
                const FusionRing& op){
    FU i=u.t.a,j=v.t.a;
    if(!v.t.hasWord()){
        if(i)return;
        auto a=arm_big(u,v,0,1),b=arm_big(u,v,0,2);
        buf.inc(b,arm_empty(buf,u,v,0,buf.get(a),turn,minus,op));return;
    }
    if(i+1==j || i==j+1){
        FU z=i>j?0:3;
        bool neg=!(j&1);
        FU g=buf.get(arm_big(u,v,z,1)),h=buf.get(arm_big(u,v,1,z));
        FU cap=op.add(op.sign(g,z==0&&neg),h);
        FU y=arm_empty(buf,u,v,z,cap,turn,minus,op);
        buf.inc(arm_big(u,v,z,2),op.sign(y,z==3&&neg));
        buf.inc(arm_big(u,v,2,z),y);
    }else if(i==j){
        bool neg=j&1;
        auto bb=arm_big(u,v,1,1),cc=arm_big(u,v,2,2),bc=arm_big(u,v,1,2);
        auto cb=arm_big(u,v,2,1),ad=arm_big(u,v,0,3);
        FU x=buf.get(bc),y=buf.get(cb),z=buf.get(ad),w=j?buf.get(arm_big(u,v,3,0)):0;
        FU cap=op.add(op.add(x,w),op.sign(op.sub(y,op.t(z,j)),neg));
        FU a=arm_empty(buf,u,v,1,buf.get(bb),turn,minus,op);
        FU b=arm_empty(buf,u,v,2,cap,turn,minus,op);
        buf.inc(cc,b);buf.inc(bc,op.sign(a,neg));buf.inc(cb,a);buf.inc(ad,a);
        if(j)buf.inc(arm_big(u,v,3,0),op.sign(op.u(a,j),!neg));
    }
}
template<class R>
AF void arm_hub(R& buf,const ArmNode& u,const ArmNode& v,
                bool same,bool turn,bool minus,const FusionRing& op){
    if(u.t.odd()!=v.t.odd()){
        if(u.t.odd())arm_two(buf,u,v,turn,minus,op);
        else arm_two(buf,v,u,turn,minus,op);
    }else if(u.t.odd()){
        for(FU z=0;z<4;z++)if(v.t.allows(z)&&v.t.next(z)==u.t.a&&(!same||z==1)){
            FU x=3-z;
            ArmCell a{v.zero(),u.occupied(x),v.t.a},b{u.zero(),v.occupied(z),u.t.a};
            ArmCell d{u.blocked(),v.occupied(z),u.t.a},r{v.blocked(),u.occupied(x),v.t.a};
            arm_single(buf,b,a,r,d,turn,minus,op);
        }
    }else if(!u.t.hasWord() || !v.t.hasWord()){
        for(FU x=0;x<4;x++)if(u.t.allows(x) && u.t.next(x)==0)
            for(FU y=0;y<4;y++)if(v.t.allows(y)&&v.t.next(y)==0)
                arm_single(buf,{u.occupied(x),v.zero(y),0},{v.occupied(y),u.zero(x),0},
                    {v.occupied(y),u.blocked(x),0},{u.occupied(x),v.blocked(y),0},turn,minus,op);
    }else {
        for(FU p=0;p<16;p++){
            if(p==3 || p==4 || p==8 || p==9 || p==12 || p==13 || p==14)continue;
            if(same && p==10)continue;
            FU x=p>>2,y=3-(p&3);
            if(u.t.allows(x) && v.t.allows(y) && u.t.next(x)==v.t.next(y))
                arm_change(buf,u,v,p,turn,minus,op);
        }
    }
}
#undef AF
