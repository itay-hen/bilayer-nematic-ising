#pragma once
// Directed worm for the triangular dimer input of this repository only.
// Work with the original physical matrix elements, in integer units of 1/6000.
#include "graph.hpp"
#include <stdexcept>
#include <utility>
namespace directed {
using std::vector;
using std::array;
using loops::Word;
using loops::Random;
using U=uint64_t;
constexpr int scale=6000, largest=19718;
static_assert(loops::jd==-8.359);
inline int col(int v,int i){return (v>>(2*i))&3;}
inline int pack(int a,int b,int c,int d){return a+4*b+16*c+64*d;}
inline int mask(int i,int g){return g<<(2*i);}
inline int weight(int v){
    int a=col(v,0),b=col(v,1),c=col(v,2),d=col(v,3);
    if(a==c && b==d)return 8359*((a!=0)+(b!=0))+3000*(a==b);
    if(a==d && b==c)return (a&&b)?900:8100;
    if(a==b && c==d)return (a&&c)?2100:5100;
    return 0;
}
inline int draw(Random& gen,int n){
    return std::uniform_int_distribution<int>(0,n-1)(gen.gen);
}
// Given a defect tensor D, the ith admissible vertex is D xor mask(i,g).
// Opposite intervals yield symmetric integer flows with row sum 2*w[i].
// Average the three distinct circular orders. Add 1/16 heat bath.
struct Row {
    U mass[4]{},total=0;
    int choose(Random& r)const{
        assert(total);
        U z=std::uniform_int_distribution<U>(0,total-1)(r.gen);
        for(int i=0;i<4;i++){if(z<mass[i])return i;z-=mass[i];}
        throw std::logic_error("bad flow");
    }
};
struct Tables {
    Row row[4][256][4]{};
    Tables(){
        const int ord[3][4]={{0,1,2,3},{0,1,3,2},{0,2,1,3}};
        for(int g=1;g<=3;g++)for(int D=0;D<256;D++){
            int w[4],s=0,overlap[4][4]{};
            for(int i=0;i<4;i++){w[i]=weight(D^mask(i,g));s+=w[i];}
            if(!s)continue;
            for(auto& order:ord){
                int l[4],r[4],cursor=0;
                for(int i:order){l[i]=cursor;cursor+=2*w[i];r[i]=cursor;}
                for(int i=0;i<4;i++)for(int j=0;j<4;j++)for(int a:{-s,s})
                    overlap[i][j]+=std::max(0,std::min(r[i],r[j]+a)-std::max(l[i],l[j]+a));
            }
            for(int i=0;i<4;i++){
                auto& P=row[g][D][i];
                for(int j=0;j<4;j++){
                    P.mass[j]=15ULL*s*overlap[i][j]+6ULL*w[i]*w[j];P.total+=P.mass[j];
                    assert(overlap[i][j]==overlap[j][i]);
                }
                assert(P.total==96ULL*w[i]*s);
            }
        }
    }
};
inline const Tables& table(){static const Tables data;return data;}
struct Stats {
    U lifts=0,worms=0,visits=0,bounces=0,changed=0,caps=0,overflow=0,vertices=0;
};
struct Step {int in,out;};
struct Path { int g,anchor;vector<Step> visits; };
// M seam markers have two legs each. All other vertices have four.
// A link joins one outgoing to one incoming leg along imaginary time.
struct Skeleton {
    int M;
    vector<int> edge,v,link,last;
    explicit Skeleton(int m):M(m),edge(m,-1),v(m),link(4*m,-1),last(m){}
    void init(const Word& w){
        assert(M==w.M);
        for(int i=0;i<M;i++){
            v[i]=5*w.root[i];last[i]=4*i+1;
        }
    }
    void join(int i,int j){link[i]=j;link[j]=i;}
    void add(const Word& w,int e,int value){
        assert(weight(value)>0);
        int k=4*v.size(),i=w.left(e),j=w.right(e);
        v.push_back(value);edge.push_back(e);link.resize(k+4,-1);
        join(last[i],k);join(last[j],k+1);
        last[i]=k+2;last[j]=k+3;
    }
    void finish(){for(int i=0;i<M;i++)join(last[i],4*i);}
    void restore(const Word& w,Random& gen){
        init(w);
        vector<double> dt;gen.spacings(w,dt);
        auto x=w.root;
        double rate=w.B*double(largest)/scale;
        for(int t=0;t<=w.n;t++){
            for(double u=gen.ex();u<rate*dt[t];u+=gen.ex()){
                int e=draw(gen,w.B),a=x[w.left(e)],b=x[w.right(e)];
                int val=pack(a,b,a,b);
                if(draw(gen,largest)<weight(val))add(w,e,val);
            }
            if(t==w.n)break;
            int k=w.op[t],e=k%w.B,i=w.left(e),j=w.right(e),f=1+k/w.B;
            int a=x[i],b=x[j];x[i]^=f;x[j]^=f;
            add(w,e,pack(a,b,x[i],x[j]));
        }
        assert(x==w.root);
        finish();
    }
    int endpoints()const{return 4*int(v.size())-2*M;}
    int endpoint(int u)const{return u<2*M?4*(u/2)+u%2:u+2*M;}
    bool valid()const{
        for(int u=0;u<endpoints();u++){
            int a=endpoint(u),b=link[a];
            if(b<0||link[b]!=a||col(v[a/4],a%4)!=col(v[b/4],b%4))return false;
            if(a/4<M ? col(v[a/4],0)!=col(v[a/4],1) : !weight(v[a/4]))return false;
        }
        return true;
    }
    // Stop on the first attempted traversal of the marked link, in either
    // direction. On timeout the caller discards the entire auxiliary draw.
    bool worm(Random& gen,Stats& s,int limit,Path* path=nullptr){
        int a=endpoint(draw(gen,endpoints())),b=link[a],g=1+draw(gen,3);
        if(path){path->g=g;path->anchor=a;path->visits.clear();}
        int head=a;
        ++s.worms;
        for(int steps_taken=0;steps_taken<limit;steps_taken++){
            int h=head/4,i=head%4;
            int D=v[h]^mask(i,g);
            int j=h<M ? 1-i : table().row[g][D][i].choose(gen);
            v[h]=D^mask(j,g);
            int out=4*h+j;
            if(path)path->visits.push_back({head,out});
            s.visits++;s.bounces+=(i==j);
            if(out==a||out==b)return true;
            head=link[out];
        }
        s.caps++;return false;
    }
    void project(Word& next)const{
        assert(valid());
        next.op.clear();next.energy.clear();
        for(int i=0;i<M;i++)next.root[i]=col(v[i],0);
        auto x=next.root;
        for(int h=M;h<int(v.size());h++){
            int e=edge[h],i=next.left(e),j=next.right(e);
            assert(x[i]==col(v[h],0)&&x[j]==col(v[h],1));
            int f=x[i]^col(v[h],2);
            if(f)next.op.push_back(e+(f-1)*next.B);
            x[i]^=f;x[j]^=f;
            assert(x[j]==col(v[h],3));
        }
        assert(x==next.root);
        next.n=next.op.size();
    }
};
inline bool propose(const Word& current,Word& next,Random& gen,Stats& stats,int batch,int maxq){
    Skeleton sk(current.M);
    sk.restore(current,gen);++stats.lifts;stats.vertices+=sk.v.size()-current.M;
    int limit=100*sk.endpoints();
    for(int i=0;i<batch;i++)if(!sk.worm(gen,stats,limit))return false;
    sk.project(next);
    if(next.n>=maxq){++stats.overflow;return false;}
    if(next.root==current.root&&next.op==current.op)return false;
    ++stats.changed;return true;
}
}
