#pragma once
struct ScalarArith {
    using Word=u32;
    u32 p,inv;
    explicit ScalarArith(u32 modulus):p(modulus),inv(0xffffffffu/p){}
    u32 add(u32 x,u32 y)const{return subp(x+y,p);}
    u32 term(u32 x,u32 y)const{return x+y;}
    u32 reduce(u32 x)const{return modsum(x,p,inv);}
};

template<class V,class Op>
inline void pair_at(const Slice& s,const Maps& maps,V* x,const Op& op,const Step& st,
                    u32 mask,V* dx,int prefix){
    using W=typename Op::Word;
    const int i=st.i-int(st.rev);
    const u32 bit=1u<<i,l=st.rev?(bit<<2):bit,r=st.rev?bit:(bit<<2),c=bit<<1;
    const u32 b1=st.rev?c:bit,b2=st.rev?bit:c;
    {
        u32 t=insert_zero(mask,i+1);
        u32 z=t&~bit,m=insert_zero(z,i);
        int k=pop(t)+s.l+s.r, pos=pop(t&(bit-1))+prefix;
        u32 len=ways(k),n=active_links(k,st.depth);
        if(t&bit){
            auto a=x+s.off[(m|l)>>1],b=x+s.off[(m|c)>>1],e=x+s.off[(m|r)>>1];
            auto all=x+s.off[(m|l|c|r)>>1];
            auto d=dx+s.blk[(z|b1)>>1],f=dx+s.blk[(z|b2)>>1];
            const u32* u=maps.data.data()+maps.base[k*Maps::stride+pos+int(st.rev)];
            const u32* v=maps.data.data()+maps.base[k*Maps::stride+pos+int(!st.rev)];
            auto ju=u+len+1,jv=v+len+1;
            for(u32 q=0;q<n;q++){
                W av=a[q],bv=b[q],ev=e[q],dv=st.first?V{}:d[q],fv=st.first?V{}:f[q];
                W one{},two{};
                for(u32 j0=u[q]+1;j0<u[q+1];j0++)one=op.term(one,all[ju[j0]]);
                for(u32 j0=v[q]+1;j0<v[q+1];j0++)two=op.term(two,all[jv[j0]]);
                const u32 g=ju[u[q]],h=jv[v[q]];
                all[g]=V(op.add(all[g],ev));
                all[h]=V(op.add(all[h],av));
                W y=op.add(av,bv),w=op.add(y,dv),ef=op.add(ev,fv);
                a[q]=V(y);b[q]=V(w);
                e[q]=V(op.reduce(op.term(one,op.add(w,ef))));
                d[q]=V(op.reduce(op.term(two,ev)));f[q]=V(ef);
            }
        }else{
            auto a=x+s.off[m>>1],b=x+s.off[(m|l|c)>>1],e=x+s.off[(m|r|c)>>1];
            auto middle=x+s.off[(m|l|r)>>1];
            auto d=dx+s.blk[z>>1],f=dx+s.blk[(z|c|bit)>>1];
            const auto live=active_links(k+2,st.depth);
            const u32* u=maps.data.data()+maps.base[k*Maps::stride+pos];
            auto ju=u+len+1;
            for(u32 q=0;q<n;q++){
                W y=a[q],yy=st.first?y:op.add(y,d[q]),s1{},s2{};
                for(u32 j0=u[q];j0<u[q+1];j0++){
                    u32 h=ju[j0];
                    W bv=b[h],cv=middle[h],ev=e[h],fv=st.first?V{}:f[h];
                    if(h>=live){
                        if(j0==u[q]){b[h]=V(op.add(bv,y));e[h]=V(op.add(ev,yy));}
                        else{s1=op.term(s1,bv);s2=op.term(s2,ev);}
                        continue;
                    }
                    W z0=op.add(cv,ev),z1=op.add(z0,fv);
                    if(j0==u[q]){
                        bv=op.add(bv,y);b[h]=V(bv);
                        z1=op.add(z1,yy);
                    } else{s1=op.term(s1,bv);s2=op.term(s2,z1);}
                    middle[h]=V(op.add(bv,z0));
                    f[h]=V(cv);
                    e[h]=V(z1);
                }
                a[q]=V(op.reduce(op.term(s1,yy)));
                d[q]=V(op.reduce(s2));
            }
        }
    }
}

template<class V,class Op>
inline void update_pair(const Slice& s,const Maps& maps,V* x,const Op& op,const Step& st,
                        u64 dOffset=0,int prefix=-1,u32 check=0){
    int num=int(s.blk.size()/2);
    if(prefix<0)prefix=s.l;
    #pragma omp parallel for schedule(dynamic,8) if(s.aux>=32768)
    for(int j=0;j<num;j++){
        u32 mask=s.mask(j);
        if(check && !((mask>>(check-2))&1))continue;
        pair_at(s,maps,x,op,st,mask,x+dOffset,prefix);
    }
}
template<class V,class Op>
inline void block_pairs(const Slice& s,const Maps& maps,V* x,const Op& op,const Step* st,int count){
    int i=st->rev?st->i-count+1:st->i;
    const u32 low=(1u<<i)-1;
    int num=1<<(s.w-count-1);
    int chunk=count>=6?1:2;
    #pragma omp parallel for schedule(dynamic,chunk) if(s.aux>=32768)
    for(int j=0;j<num;j++){
        u32 base=(j&low)|((j&~low)<<(count-1));
        u32 phase=(pop(j)+s.l+s.r+1)&1;
        for(int a=0;a<count;a+=2){
            for(int m=0;m<(1<<(count-2));m++){
                u32 mask=base|(((m<<1)|((pop(m)&1)^phase))<<i);
                pair_at(s,maps,x,op,st[a],mask,x,s.l);
            }
        }
    }
}

template<class V,class Op,class One,class Save>
inline void dense_rows(const Job& j,const Slice& s,const Maps& maps,V* x,const Op& op,
                       One&& single,Save&& save){
    auto v=direct_steps(j.n,j.steps(),j.snake,j.prune,j.middle());
    const int maxcount=sizeof(V)>=4 && j.n>=12 ? 6 : 2;
    for(size_t t=0;t<v.size();){
        const auto& st=v[t];
        int count=0;
        if(!j.single){
            while(count<maxcount && t+count<v.size() && !v[t+count].last)++count;
        }
        count&=~1;
        if(count){
            if(count==2)update_pair(s,maps,x,op,st);
            else block_pairs(s,maps,x,op,&st,count);
            t+=count;
        }else{
            single(st);
            if(st.row)save(x[s.dst()]);
            t++;
        }
    }
}

template<class V>
inline void cpu_rows(const Job& j,const Slice& s,const Maps& maps,V* x,u32 p,vector<u32>& out){
    dense_rows(j,s,maps,x,ScalarArith(p),[&](const Step& st){update_cpu(s,maps,x,p,st,true);},
               [&](V x){out.push_back(x);});
}
