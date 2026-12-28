#pragma once
// Offline, read-only four-color graph reconstruction. No PMR sampler dependency.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <random>
#include <vector>

namespace loops {
using namespace std;
constexpr double jd=-8.359;
const double lp=log(9.), lk=log(17./7.), l3=log(3.);
struct Word {
    int L,M,B,n;
    double beta;
    vector<unsigned char> root;
    vector<int> op;
    vector<double> energy;
    int sx=0,sy=0,to=0,flux=0,wind=0,par=0;
    explicit Word(int l):L(l),M(l*l),B(3*M),n(0),beta(l/3.),root(M) {}
    int left(int e)const{return e/3;}
    int right(int e)const{
        int i=e/3;
        return ((i/L+(e%3!=1))%L)*L+(i%L+(e%3!=0))%L;
    }
    void read(istream& in){
        in.read((char*)&n,4);assert(n>=0&&n<1024);
        op.resize(n);energy.resize(n+1);
        in.read((char*)root.data(),M);
        in.read((char*)op.data(),4*n);
        in.read((char*)energy.data(),8*(n+1));
        for(auto& e:energy)e/=1.25;
        identify();
    }
    void identify(){
        auto x=root;wind=par=flux=0;
        for(int a:x)par^=1<<a;
        for(int k:op){
            int e=k%B,f=1+k/B,i=left(e),j=right(e),a=x[i],b=x[j];
            assert(k>=0&&k<3*B&&(a==b||(a^b)==f));
            int cross=(i/L>j/L)+2*(i%L>j%L);
            flux^=f*((cross&1)+4*(cross>>1));
            wind^=((1<<a)^(1<<(a^f)))*((cross&1)+16*(cross>>1));
            x[i]^=f;x[j]^=f;
        }
        assert(x==root);
        sx=wind&1;sy=(wind>>4)&1;to=par&1;
    }
};
struct Random {
    mt19937_64 gen;
    explicit Random(uint64_t seed):gen(seed){}
    double u(){return generate_canonical<double,53>(gen);}
    double ex(){return -log1p(-u());}
    // Conditional simplex law. Draw all except one lowest-energy interval.
    void spacings(const Word& w,vector<double>& dt) {
        dt.resize(w.n+1);
        if(w.n==0){dt[0]=w.beta;return;}
        const auto& E=w.energy;
        int m=min_element(E.begin(),E.end())-E.begin();
        double lo=1./w.beta,hi=(w.n+1)/w.beta;
        for(int a=0;a<22;a++){
            double c=.5*(lo+hi),total=0;
            for(double e:E)total+=1./(e-E[m]+c);
            if(total>w.beta)lo=c;else hi=c;
        }
        for(;;){
            double s=0;
            for(int t=0;t<=w.n;t++)if(t!=m){dt[t]=ex()/(E[t]-E[m]+hi);s+=dt[t];}
            if(s<=w.beta && ex()>=hi*(w.beta-s)){dt[m]=w.beta-s;return;}
        }
    }
};
struct Loop {
    int color,xy,temporal;
    double length;
    int norm3=0; // 3 times the three-cut mean squared spatial winding
    int np=0,nk=0; // triplet neighbors minus singlet neighbors, with multiplicities
    double oddslog()const{return jd*length-l3+lp*np+lk*nk;}
};
struct Edge {int a,b;bool cross;};
struct Leg {
    int dx,dy,color,partner=-1,id=-1;
    double time,span=0;
    int wrap=0;
};
struct Graph {
    const Word& w;
    vector<int> first,last;
    vector<Leg> legs;
    vector<char> types;
    vector<Loop> comp;
    vector<Edge> edges;
    explicit Graph(const Word& wr):w(wr),first(w.M,-1),last(w.M,-1){}
    void connect(int a,int b,bool wrap){
        auto& A=legs[a];auto& D=legs[b];
        assert(A.partner<0&&D.partner<0&&A.color==D.color);
        A.partner=b;D.partner=a;A.wrap=D.wrap=wrap;
        A.span=D.span=D.time-A.time+(wrap?w.beta:0);
        assert(A.span>=-1.e-12);
    }
    void vertex(int e,bool cross,int a,int b,double at){
        int o=legs.size(),dx=e%3!=1,dy=e%3!=0;
        types.push_back(cross);
        for(int c:{a,b}){
            legs.push_back({dx,dy,c,-1,-1,at});
            legs.push_back({-dx,-dy,c,-1,-1,at});
        }
        // Each consecutive pair is one horizontal contraction. The time
        // links connect a site's outgoing slot to its next incoming slot.
        for(int h=0;h<=1;h++){
            int i=h?w.right(e):w.left(e);
            int in=o+(cross?3*h:h), out=o+(cross?2-h:2+h);
            if(last[i]<0)first[i]=in;
            else connect(last[i],in,false);
            last[i]=out;
        }
    }
    void trace(){
        for(int i=0;i<w.M;i++){
            if(last[i]<0) comp.push_back({w.root[i],0,1,w.beta});
            else connect(last[i],first[i],true);
        }
        for(int i=0;i<int(legs.size());i++)if(legs[i].id<0){
            int x=0,y=0,odd=0,j=i;double length=0;
            do{
                auto& a=legs[j];auto& b=legs[j^1];
                assert(a.color==legs[i].color&&a.id<0&&b.id<0&&b.partner>=0);
                a.id=b.id=comp.size();
                x+=a.dx;y+=a.dy;length+=b.span;odd^=b.wrap;j=b.partner;
            }while(j!=i);
            assert(x%w.L==0 && y%w.L==0);
            comp.push_back({legs[i].color,(abs(x/w.L)%2)+2*(abs(y/w.L)%2),odd,length});
            comp.back().norm3=(x*x+y*y+(x-y)*(x-y))/(w.L*w.L);
        }
        for(int h=0;h<int(types.size());h++){
            int i=legs[4*h].id,j=legs[4*h+2].id;
            if(i==j)continue; // self-contact always gives the same coefficient
            edges.push_back({i,j,bool(types[h])});
            auto &a=comp[i],&b=comp[j];
            (types[h]?a.np:a.nk)+=b.color?1:-1;
            (types[h]?b.np:b.nk)+=a.color?1:-1;
        }
        double total=0;int flux=0,wind=0,par=0;
        for(auto a:comp){
            total+=a.length;
            if(a.temporal)par^=1<<a.color;
            flux^=a.color*((a.xy&1)+4*(a.xy>>1));
            wind^=(1<<a.color)*((a.xy&1)+16*(a.xy>>1));
        }
        assert(abs(total-w.M*w.beta)<1.e-8);
        assert(par==w.par&&flux==w.flux&&wind==w.wind);
    }
    void restore(Random& rng){
        vector<double> dt;rng.spacings(w,dt);
        auto x=w.root;
        double time=0,sing=0;
        for(int t=0;t<=w.n;t++){
            sing+=count(x.begin(),x.end(),0)*dt[t];
            // Equal singlets as well as equal triplets have rate 1/2.
            double rate=w.B*.5;
            for(double u=rng.ex();u<dt[t]*rate;u+=rng.ex()){
                int e=int(rng.u()*w.B),a=x[w.left(e)],b=x[w.right(e)];
                if(a==b)vertex(e,rng.u()<.3,a,b,time+u/rate);
            }
            time+=dt[t];
            if(t==w.n)break;
            int k=w.op[t],e=k%w.B,f=1+k/w.B,i=w.left(e),j=w.right(e);
            int a=x[i],b=x[j];
            vertex(e,a!=b,a,a^f,time);
            x[i]^=f;x[j]^=f;
        }
        trace();
        double st=0;for(auto& a:comp)if(!a.color)st+=a.length;
        assert(abs(st-sing)<1.e-8 && abs(time-w.beta)<1.e-10);
    }
};
}
