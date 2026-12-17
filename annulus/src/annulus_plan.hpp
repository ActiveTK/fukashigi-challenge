#pragma once
#if defined(__MINGW64__) && defined(__GNUC__) && !defined(__clang__) && defined(__AVX__)
#pragma GCC target("prefer-vector-width=128")
#endif
#include "annulus_columns.hpp"
#include "diagonal.hpp"
#include <set>
namespace walk::annulus {
inline u32 round32(u32 n){return (n+31)&~31u;}
struct Slice {
    int arc=-1,level=-1;
    u32 first=0,last=0;
    explicit operator bool()const{return arc>=0;}
    void print(std::ostream& out)const{out<<arc<<" "<<level<<" "<<first<<" "<<last;}
};
struct Range {
    const Network::Cycle* cycle;
    u32 first,last;
    bool ordered=false;
};
inline vector<Range> ranges(const Network& t,Slice z){
    vector<Range> v;
    for(auto& c:t.cycles){
        if(!z)v.push_back({&c,0,c.count()});
        else if((z.arc&1)==c.closure&&z.level==c.level){
            need(z.first<z.last&&z.last<=c.count(),"invalid ray interval");
            v.push_back({&c,z.first,z.last,z.arc>=2});
        }
    }
    need(!v.empty(),"missing arc or level");
    return v;
}
inline vector<Range> intervals(const Network& t,const vector<Slice>& slices){
    if(slices.empty())return ranges(t,{});
    vector<Range> jobs;
    for(auto z:slices)jobs.push_back(ranges(t,z).at(0));
    return jobs;
}
struct Cost {
    u64 dot=0,swept=0,products=0,calls=0;
    void add(const Cost& b,u64 k=1){
        dot+=k*b.dot;swept+=k*b.swept;products+=k*b.products;calls+=k*b.calls;
    }
    void sweep(const Ray& r){if(r.n>1){swept+=r.size;++calls;}}
};
struct Layout {
    bool used=false,dense=false;
    diagonal::Node node;
    u64 matrix=0,work=0,base=0,temp=0,output=0,raw=0,tail=0;
    Cost cost;
};
struct RayCode {
    vector<WarpLaunch> seq;
    u32 index[4]{};
    bool built=false;
    u32 tail=0,dual=absent;
    vector<WarpLaunch> held;
    u32 cap[5]{absent,absent,absent,absent,absent};
};
struct RunMap {
    static constexpr u32 literal=1u<<30;
    static u32 get(const u32* v,u32 i){
        u32 a=v[i>>5];
        if(a==absent)return absent;
        return a&literal?v[(a^literal)+(i&31)]:a+(i&31);
    }
    static u32 append(vector<u32>& bank,const vector<u32>& v){
        u32 d=round32(u32(v.size()))/32;
        need(bank.size()+v.size()+d<absent,"inverse column map too large");
        u32 pos=u32(bank.size());
        bank.resize(bank.size()+d);
        for(u32 i=0;i<v.size();i+=32){
            auto len=std::min(32u,u32(v.size())-i);
            auto base=v[i];
            bool same=true;
            for(u32 k=0;k<len;++k){
                if(v[i+k]!=absent&&(v[i+k]&literal))throw std::runtime_error("column entry too wide");
                if(v[i+k]!=(base==absent?base:base+k))same=false;
            }
            if(!same){
                need(bank.size()-pos<literal,"column map offset overflow");
                base=literal|u32(bank.size()-pos);
                bank.insert(bank.end(),v.begin()+i,v.begin()+i+len);
            }
            bank[pos+(i>>5)]=base;
        }
        for(u32 i=0;i<v.size();++i)
            if(get(bank.data()+pos,i)!=v[i])throw std::runtime_error("column map compression failed");
        return pos;
    }
};
struct ArmSet {
    const Ray* ray[16]{};
    const Turn* second=nullptr;
    void init(Network& t,const Ray& a,const Turn* end){
        second=end;
        int highest=std::min(7,(a.n+a.outer)/2);
        for(int i=0;i<2*(highest+1);i++)ray[i]=&t.ray(a.n,i/2,i&1,a.outer);
    }
};
struct Branches {
    ArmSet side[2];
    vector<Column> keys;
    u32 dual;
    int reuse(const Ray& a,u32 j,u32 batch)const{
        if(!j||j>=keys.size())return -1;
        u32 last=std::min(u32(keys.size()),j+batch);
        return common(a,keys[j-1],keys[last-1]);
    }
};
struct Level {
    u64 size=0,start[16]{};
    u32 pitch[16]{};
    void assign(const ArmSet& a,const Stem& s,Stem::Layer l){
        size=0;
        std::fill(pitch,pitch+16,0);
        for(u32 j=l.begin;j<l.end;j++){
            auto& z=s.groups[j];
            int f=z.f;
            start[f]=size;
            if(a.ray[f]&&a.ray[f]->size){
                u32 n=z.size;
                if(n>=32||l.end==s.layers.back().end)pitch[f]=round32(n);
                else pitch[f]=n>16?32:n>8?16:n>4?8:n>2?4:2;
                size+=u64(pitch[f])*(l.end==s.layers.back().end?a.ray[f]->size:a.ray[f]->total);
            }
        }
    }
};
struct Plan {
    Network& t;
    vector<Range> jobs;
    int bits,cut,edges;
    u32 leaf,batch,unit,columnBlock;
    vector<Layout> desc;
    std::map<const Ray*,RayCode> code;
    vector<u32> index;
    WarpProgram warp;
    bool columns,diagonal,cache,trie=false;
    bool mirror=false;
    u32 intervalWidth=0;
    std::map<const Ray*,vector<u32>> mirrorTag;
    u32 bins(const Ray& r)const{return u32(updiv(r.size,intervalWidth));}
    bool standardInterval(const Ray& r,u32 lo,u32 hi)const{
        u32 n=bins(r);
        if(!n||n>64||lo>=hi||hi>r.size)return false;
        u32 b=u32((u64(lo+1)*n-1)/r.size);
        return lo==u64(b)*r.size/n && hi==u64(b+1)*r.size/n;
    }
    void label(const Ray& r){
        if(mirrorTag.count(&r))return;
        auto& tag=mirrorTag[&r];
        tag.resize(r.size);
        u32 n=bins(r),idx=0;
        need(n>0&&n<=64,"invalid mirror bin count");
        Dictionary(r).each(0,r.size,[&](Column q){
            if(mirrorB(r,q)){
                u32 k=rank(r,q.dual().id(r));
                tag[k]=1+u32((u64(idx+1)*n-1)/r.size);
            }
            ++idx;
        });
    }
    int grouped;
    diagonal::Order order;
    vector<Branches> branch;
    u64 maxLinks=0,maxTarget=0;
    u64 columnCells=0;
    u64 turnPeak=0,genPeak=0;
    u64 retained[2][16]{},saved=0,cacheWrites=0;
    u64 dense=0,meta=0,scratch=0,bytes=0,blocks=0,rows=0,maxPitch=0;
    u64 widest=0;
    bool indexFits=true,gridFits=true;
    Cost prep,pass;
    u32 rank(const Ray& r,u32 i)const{return trie?order.faces.at(&r).rank[i]:i;}
    void mark(const Turn& x){
        auto& l=desc[x.id];
        if(l.used)return;
        l.used=true;
        for(auto s:x.sub)if(s)mark(*s);
    }
    void compile(const Ray& r){
        auto& q=code[&r];
        if(q.built)return;
        q.built=true;
        if(!trie&&!r.odd&&r.split){
            for(int z=0;z<4;z++){
                need(index.size()+r.part[z].size()<absent,"ray index too large");
                q.index[z]=u32(index.size());
                index.insert(index.end(),r.part[z].begin(),r.part[z].end());
            }
        }
        auto& v=warp.seq[r.a][!r.odd];
        diagonal::EdgeCuts spans(r,edges);
        int d=spans.d;
        for(int k=0;k<d;k++){
            int i=spans.split(k);
            if(k+1==d)q.tail=u32(v.size());
            warp.append(r,i,spans.split(k+1)-i,true,false,trie?&order.face(r)->rank:nullptr);
        }
        q.seq.swap(v);
    }
    void held(const Ray& r){
        auto& q=code[&r];
        if(!q.held.empty()||r.n==1)return;
        auto& v=warp.seq[r.a][!r.odd];
        diagonal::EdgeCuts spans(r,edges);
        int d=spans.d;
        if(q.built)v.assign(q.seq.begin(),q.seq.begin()+q.tail);
        for(int k=q.built?d-1:0;k<d;k++){
            int i=spans.split(k);
            warp.append(r,i,spans.split(k+1)-i,false,false,trie?&order.face(r)->rank:nullptr);
        }
        q.held.swap(v);
    }
    void track(const ArmSet& a,const Stem& s,bool dual,u64 reserve,u32 width,int low,int high,
               Column last,int ext){
        auto& x=*a.second;
        u64 turn=desc[x.id].work*width+(columnBlock?0:reserve);
        turnPeak=std::max(turnPeak,turn);
        scratch=std::max(scratch,turn);
        u64 prev=0,temp=0;
        for(u32 i=u32(low+1);i<s.layers.size();i++){
            Level layer;
            auto l=s.layers[i];
            layer.assign(a,s,l);
            if(columnBlock&&i+1==s.layers.size())layer.size=0;
            temp=std::max(temp,layer.size+prev);
            genPeak=std::max(genPeak,layer.size+prev+reserve);
            prev=layer.size;
            for(u32 j=l.begin;j<l.end;j++){
                auto& z=s.groups[j];
                int f=z.f;
                if(!layer.pitch[f])continue;
                auto& r=*a.ray[f];
                auto& q=code[&r];
                if(i+1<s.layers.size()){
                    held(r);
                    columnCells+=u64(layer.pitch[f])*r.size;
                }
                if(int(i)<=high&&f==prefixField(last,ext,int(i))){
                    auto& k=retained[dual][i];
                    k=std::max(k,u64(r.total));
                    cacheWrites+=r.total;
                }
                if(i)for(u32 k=z.first;k<z.first+z.size;k++){
                    u32 tag=s.previous[k]>>28;
                    if(dual&&(tag==2||tag==3))tag=5-tag;
                    if(!tag||q.cap[tag]!=absent)continue;
                    int id=fromField(f,tag);
                    if(!a.ray[id]||!a.ray[id]->size)continue;
                    auto map=LastColumn::gather(*a.ray[id],r,tag-1);
                    need(index.size()+map.size()<absent,"column map too large");
                    if(trie){
                        vector<u32> sorted(map.size());
                        const auto& src=order.face(*a.ray[id])->rank;
                        const auto& dst=order.face(r)->rank;
                        for(u32 k=0;k<map.size();++k){
                            auto v=map[k];
                            if(v!=absent)v=src.at(v&LastColumn::mask)|(v&LastColumn::scale);
                            sorted[dst[k]]=v;
                        }
                        q.cap[tag]=RunMap::append(index,sorted);
                    }else{
                        q.cap[tag]=u32(index.size());
                        index.insert(index.end(),map.begin(),map.end());
                    }
                }
            }
        }
        scratch=std::max(scratch,reserve+temp);
    }
    Plan(Network& t,vector<Range> todo,int bits,int cut,int edges,u32 leaf,u32 batch,
         bool columns=false,bool diagonal=false,bool cache=true,int grouped=0,u32 columnBlock=0,bool pairColumns=false,bool reflected=false):
        t(t),jobs(std::move(todo)),bits(bits),cut(cut),edges(edges),leaf(leaf),
        batch(batch),unit(bits==8?1:2),columnBlock(columnBlock),columns(columns),diagonal(diagonal),cache(cache),grouped(grouped){
        need(!columnBlock||(columns&&batch%columnBlock==0),"the column block must divide the batch");
        mirror=reflected;
        if(mirror){
            need(columns&&columnBlock&&t.w==t.h&&!(t.w&1),"invalid mirror plan");
            for(auto& r:t.cycles)intervalWidth=std::max(intervalWidth,u32(updiv(r.count(),64)));
        }
        warp.relative=true;
        warp.paired=pairColumns&&bits<=9;
        warp.vectorBins=pairColumns&&bits>9?2:0;
        warp.narrow=columns;
        if(columns)for(auto& job:jobs){
            auto& b=branch.emplace_back();
            auto& r=*job.cycle;
            b.side[0].init(t,*r.edge[0]->to,r.edge[1]);
            b.side[1].init(t,*r.edge[3]->from,columnBlock?r.edge[2]:reversed(t,*r.edge[2]));
            auto& a=*r.edge[0]->from;
            b.keys=in_order(a,job.first,job.last,job.ordered);
            if(mirror){
                need(!r.closure&&!a.outer&&a.odd&&job.ordered&&r.edge[3]->from==&a&&
                     r.edge[3]->to==&a&&r.edge[1]->from==r.edge[1]->to,
                     "the rays are not reflection partners");
                need(standardInterval(a,job.first,job.last),
                     "--mirror expects an entire interval from verify.partition()");
                b.keys.erase(std::remove_if(b.keys.begin(),b.keys.end(),
                               [&](Column q){return mirrorB(a,q);}),b.keys.end());
            }
        }
        auto wide=[&](const Ray* r){return r&&std::max(r->size,r->total-r->size)>(1u<<22);};
        bool large=false;
        for(auto& b:branch)for(auto& s:b.side)for(auto r:s.ray)large|=wide(r);
        for(auto p:t.order)for(auto r:{p->from,p->to,p->v,p->u})large|=wide(r);
        if(large)warp.shift=9;
        desc.resize(t.order.size());
        trie=diagonal;
        if(columns){
            for(auto& b:branch)for(auto& q:b.side){
                mark(*q.second);
            }
        }else for(auto& job:jobs)for(auto x:job.cycle->edge){
            mark(*x);
        }
        warp.compact=columns||trie;
        for(auto p:t.order){
            auto& x=*p;
            auto& v=*x.v;auto& u=*x.u;
            auto& l=desc[x.id];
            if(!l.used)continue;
            bool packed=diagonal&&x.square();
            if(!packed){
                if(trie){
                    order.face(*x.from);order.face(*x.to);order.face(v);order.face(u);
                    compile(x.right()?u:v);
                }else{compile(v);compile(u);}
            }
            l.base=std::max(v.total,u.total);
            l.output=l.base;
            if(x.correct())l.output+=x.sub[0]->v->total;
            l.temp=l.output+(&u==&v?0:u.size);
            l.work=l.temp;
            if(!x.single()){
                for(auto g:x.sub)if(g){
                    auto& y=desc[g->id];
                    l.cost.add(y.cost);
                    l.work=std::max(l.work,l.temp+y.work);
                }
                if(x.square()||!x.right())l.cost.sweep(v);
                if(x.square()||x.right())l.cost.sweep(u);
                if(x.correct()){
                    auto& h=*x.sub[0];auto& y=desc[h.id];
                    if(!packed){l.cost.sweep(*h.v);l.cost.sweep(*h.u);}
                    l.cost.add(y.cost);
                    l.work=std::max(l.work,l.base+std::max<u64>(h.u->total,y.work));
                }
            }
            l.raw=l.work;
            u32 w=round32(x.from->size),n=round32(x.to->size);
            if(!x.single()&&(std::max(v.n,u.n)<=cut||
                              std::max(x.from->size,x.to->size)<=leaf)){
                need(w<=16384,"dense dot product exceeds the accumulator limit; lower --cut or --leaf");
                l.dense=true;l.matrix=dense;
                dense+=u64(w)*n*unit;
                prep.add(l.cost,w);
                l.cost={u64(x.from->size)*x.to->size,0,1,0};
                l.work=u64(w)+std::max(x.from->size,x.to->size);
            }
            if(trie&&!packed){
                u64 inner=0;
                for(auto s:x.sub)if(s)inner=std::max(inner,desc[s->id].tail);
                l.tail=(x.right()?u:v).total+inner;
                l.raw=std::max(x.from->size,x.to->size)+l.tail;
                if(l.dense)l.tail=w;
                else l.work=l.raw;
            }
            if(trie&&v.n==u.n){
                auto& q=l.node;
                q.slide=(&v!=&u);
                for(int i=0;i<5;i++)if(x.sub[i])q.sub[i]=&desc[x.sub[i]->id].node;
                order.bind(q,v,u,l.dense,l.matrix,warp,edges,!packed);
                if(packed){
                    if(v.n==grouped)q.batch(index,warp);
                    l.tail=q.tail();l.raw=q.raw();l.work=q.main()+l.tail;
                }else{
                    l.raw=q.main()+std::max(q.inner,x.right()?q.out->vacant():q.in->vacant());
                    if(!l.dense)l.work=l.raw;
                }
            }
            if(l.dense)scratch=std::max(scratch,l.raw*std::min(batch,w));
        }
        Stem stem;
        for(auto& job:jobs){
            u32 count=mirror?u32(branch[&job-jobs.data()].keys.size()):job.last-job.first;
            u32 pitch=std::min(round32(count),batch);
            if(columns){
                auto& b=branch[&job-jobs.data()];
                auto& a=*job.cycle->edge[0]->from;
                auto& target=*b.side[!!columnBlock].second->to;
                if(trie)for(auto& side:b.side)for(auto a:side.ray)
                    if(a&&a->size)order.face(*a);
                need(b.side[0].second->to==(columnBlock?b.side[1].second->from:b.side[1].second->to),
                     "mismatched opposite ray");
                maxTarget=std::max(maxTarget,u64(target.size));
                auto& dual=code[&target].dual;
                if(dual==absent){
                    need(index.size()+target.size<absent,"dual index too large");
                    dual=u32(index.size());
                    index.resize(index.size()+target.size);
                    target.visit([&](u32 mask,u32 word,int,u32 i){
                        index[dual+rank(target,i)]=rank(target,target.id(mask,dual_word(word)));
                    });
                }
                b.dual=dual;
                if(mirror)label(target);
                for(auto& q:b.side)pass.add(desc[q.second->id].cost,round32(count));
                u32 step=columnBlock?columnBlock:batch;
                for(u32 i=0;i<count;i+=step){
                    u32 n=std::min(count-i,step);
                    u32 width=std::min(batch,round32(count-i+i%batch));
                    stem.build(a,b.keys.data()+i,n);
                    maxLinks=std::max(maxLinks,u64(stem.previous.size()));
                    int low=cache?b.reuse(a,i,step):-1;
                    int high=cache?b.reuse(a,i+step,step):-1;
                    auto z=b.keys[i+n-1];
                    if(low>=0){
                        auto l=stem.layers.at(low);
                        need(l.end==l.begin+1&&stem.groups[l.begin].size==1&&
                             stem.groups[l.begin].f==prefixField(z,a.outer,low),
                             "cached prefix does not cover the whole block");
                    }
                    u64 begin=columnBlock?u64(b.side[0].second->from->size)*width:0;
                    u64 end=(columnBlock?2ull:1ull)*target.size*width;
                    track(b.side[0],stem,false,begin,width,low,high,z,a.outer);
                    track(b.side[1],stem,true,end,width,low,high,z,a.outer);
                }
            }else for(auto x:job.cycle->edge){
                auto& l=desc[x->id];
                turnPeak=std::max(turnPeak,l.work*pitch);
                scratch=std::max(scratch,l.work*pitch);
                pass.add(l.cost,round32(count));
            }
            maxPitch=std::max(maxPitch,u64(pitch));
            blocks+=updiv(count,batch);
            rows+=count;
        }
        for(auto p:t.order)if(desc[p->id].used&&!desc[p->id].dense)
            for(auto r:{p->from,p->to,p->v,p->u})widest=std::max(widest,u64(r->size));
        widest=std::max(widest,maxTarget);
        indexFits=widest*std::max<u64>(batch,maxPitch)<absent;
        gridFits=u64(warp.largest)*(std::max<u64>(batch,maxPitch)/32)<0x7fffffffu;
        scratch*=unit;
        meta=4*index.size()+warp.taskBytes()+warp.rowBytes()+8*(mirror?65:1);
        meta+=4*(columns?maxLinks+maxTarget+batch:maxPitch);
        for(auto& side:retained)for(auto& top:side){
            auto rows=top;top=saved;saved+=rows*unit;
        }
        bytes=meta+scratch+dense+saved;
    }
    void print(std::ostream& out,u64 budget,bool detail=false)const{
        out<<"width="<<t.w<<" height="<<t.h<<" bits="<<bits<<" cut="<<cut
           <<" leaf="<<leaf<<" batch="<<batch<<" edges="<<edges<<" blocks="<<blocks
           <<" rows="<<rows<<" cycles="<<jobs.size()<<" layouts="<<warp.code.shapes.size()
           <<" columns="<<columns<<" column_block="<<columnBlock
           <<(mirror?" mirror=1":"")<<" diagonal="<<diagonal<<" group_turns="<<grouped<<" trie="<<trie<<"\n";
        out<<"device_bytes="<<bytes<<" metadata="<<meta<<" dense_bytes="<<dense<<" scratch_bytes="<<scratch
           <<" prefix_bytes="<<saved<<" fits_device="<<(bytes<=budget)<<"\n";
        out<<"turn_peak="<<turnPeak*unit<<" gen_peak="<<genPeak*unit<<"\n";
        out<<"widest_ray="<<widest<<" launch_tasks_max="<<warp.largest<<" index_entries="<<index.size()
           <<" row_entries="<<warp.rows.size()
           <<" origin_shift="<<warp.shift<<" index_fits="<<indexFits<<" grid_fits="<<gridFits<<"\n";
        out<<"sweep_cells="<<pass.swept+columnCells<<" multiply_add="<<pass.dot
           <<" column_cells="<<columnCells<<" prefix_writes="<<cacheWrites
           <<" prep_cells="<<prep.swept<<" prep_multiply_add="<<prep.dot
           <<" sweeps="<<pass.calls<<" dense_vectors="<<pass.products<<"\n";
        out<<"absolute_row_bytes="<<4*warp.rawRows<<" relative_row_bytes="<<warp.rowBytes()
           <<" task_bytes="<<warp.taskBytes()<<" original_task_bytes="<<warp.taskCount*sizeof(WarpTask)
           <<" index_bytes="<<4*index.size()<<"\n";
        if(detail)for(auto& job:jobs){
            auto& c=*job.cycle;
            out<<"arc="<<c.closure<<" level="<<c.level<<" factor="<<c.factor<<" count="<<c.count()
               <<" first="<<job.first<<" last="<<job.last<<" cycle=";
            for(auto x:c.edge)out<<x->from->n<<"+"<<x->from->outer<<"("<<x->from->size<<") ";
            out<<"\n";
        }
    }
};
}
