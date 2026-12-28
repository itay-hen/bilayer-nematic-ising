// Continuous-time auxiliary-variable PMR sampler for the triangular HMM model.
// State 0 is s, 1..3 = x,y,z. Xor of the two colors on both sites gives a PMR move.
#include <array>
#include <vector>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <cassert>
#include <cstdint>
#include <string>
using namespace std;
struct RNG{
 uint64_t x;
 uint64_t next(){
    uint64_t z=(x+=0x9e3779b97f4a7c15ULL);
    z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
    z=(z^(z>>27))*0x94d049bb133111ebULL;
    return z^(z>>31);
 }
 double u(){return ((next()>>12)+0.5)*0x1p-52;}
 int pick(int n){return int(((next()>>32)*n)>>32);}
};
int col(int v,int l){return (v>>(2*l))&3;}
struct Event{double time;int bond,v;};
struct Scatter{double a,b,c;};
struct Simulation{
 int L,N,z,B,steps=0;double beta,Jd,x,maj,shift,base;
 RNG g;
 vector<array<int,2>> bonds;
 vector<Event> events,tmp;
 vector<int> link,first,last,spin,cut;
 vector<double> cq,ck;
 double W[256]={};
 Scatter sc[4][256][4];
 Simulation(int l,double b,double d,double j,uint64_t seed,int init):L(l),N(l==0?4:l*l),z(l==0?2:6),beta(b),Jd(d),x(j),g{seed}{
    assert(L==0||L>=3);assert(Jd<=0 && x>=.5 && x<=1.5);
    first.resize(N);last.resize(N);spin.resize(N);
    for(int i=0;i<N;i++){
        spin[i]=init==0?1:(init==1?1+g.pick(3):(g.u()<0.05?0:1));
        if(!L)bonds.push_back({i,(i+1)%N});
        else for(int dir=0;dir<3;dir++) bonds.push_back({i,((i/L+(dir!=1))%L)*L+(i%L+(dir!=0))%L});
    }
    B=bonds.size();
    // H_diag= -3 Jd/4 per site +1/8 per bond + Jd * n_trip - (1/2) delta_equal per bond
    base=0.125;
    maj=base+.5-2*Jd/z;
    shift=-.75*Jd*N+(.125+base)*B;
    for(int a=0;a<4;a++) for(int b=0;b<4;b++){
       int in=a+4*b;
       W[in*17]=base-Jd/z*((a!=0)+(b!=0))+.5*(a==b);
       if(a!=b){
          W[in+16*(b+4*a)]=(a*b==0)?.75+x*.5:.75-x*.5;
          W[5*a+80*b]=(a*b==0)?.25+x*.5:x*.5-.25;
       }
    }
    // At a broken vertex q, allowed repairs flip a or b on one leg.
    // Mix a reversible half-circle shift with 4% heat bath.
    for(int f=1;f<4;f++)for(int q=0;q<256;q++)for(int k=0;k<4;k++){
       int a=col(q,k), b=a^f;
       double w[4],s[5]={};
       for(int j=0;j<4;j++){
          int c=col(q,j);
          w[j]=(c==a||c==b)?W[q^(f<<(2*j))]:0;
          s[j+1]=s[j]+w[j];
       }
       if(!w[k])continue;
       double p[4]={};
       for(int j=0;j<4;j++){
           double overlap=0;
           for(double t:{s[4]*.5,-s[4]*.5})
             overlap+=max(0.,min(s[k+1]+t,s[j+1])-max(s[k]+t,s[j]));
           p[j]=.96*overlap/w[k]+.04*w[j]/s[4];
       }
       assert(abs(p[0]+p[1]+p[2]+p[3]-1)<1e-10);
       double r=0,acc[4];for(int j=3;j>=0;j--){acc[j]=r;r+=p[j];}
       sc[f][q][k]={acc[0],acc[1],acc[2]};
    }
 }
 void refresh(){
    // Draw null (diagonal) events conditionally by Poisson thinning.
    tmp.clear(); fill(first.begin(),first.end(),-1);
    link.clear();cut.clear();
    auto put=[&](double t,int e,int v){
       int a=bonds[e][0],b=bonds[e][1];
       assert((v&15)==spin[a]+4*spin[b]&&W[v]>0);
       int p=4*tmp.size();tmp.push_back({t,e,v});
       for(int side=0;side<2;side++){
          int i=bonds[e][side],k=p+side;
          if(first[i]<0){first[i]=k;link.push_back(-1);}
          else {link.push_back(last[i]);link[last[i]]=k;}
          last[i]=k+2;spin[i]=col(v,side+2);
       }
       link.push_back(-1);link.push_back(-1);
    };
    double rate=1/(maj*B),time=-log(g.u())*rate;
    for(int k=0;k<=(int)events.size();k++){
       if(k<(int)events.size()&&((events[k].v&15)==(events[k].v>>4)))continue;
       double stop=k==(int)events.size()?beta:events[k].time;
       while(time<stop){
          int e=g.pick(B),v=17*(spin[bonds[e][0]]+4*spin[bonds[e][1]]);
          if(g.u()*maj<W[v])put(time,e,v);
          time-=log(g.u())*rate;
       }
       if(k<(int)events.size())put(stop,events[k].bond,events[k].v);
    }
    events.swap(tmp);cut.resize(link.size(),-1);
    for(int i=0;i<N;i++){
       if(first[i]<0){spin[i]=g.pick(4);continue;}
       assert(spin[i]==col(events[first[i]/4].v,first[i]%4));
       link[first[i]]=last[i];link[last[i]]=first[i];
       cut[first[i]]=cut[last[i]]=i;
    }
 }
 long long hops=0;
 void move(){
    if(link.empty())return;
    int p=g.pick(link.size()), end=link[p], f=1+g.pick(3);
    int a=col(events[p/4].v,p%4);
    if(a && a!=f)return; // only a singlet and one chosen Cartesian color
    for(;;){
       hops++;
       Event &e=events[p/4];int k=p%4,q=e.v^(f<<(2*k));
       const auto &h=sc[f][q][k];double r=g.u();
       int j=(r<h.a)+(r<h.b)+(r<h.c);
       e.v=q^(f<<(2*j));assert(W[e.v]>0);
       int u=(p&~3)+j;p=link[u];
       if(p==end || u==end)break;
    }
 }
 // Conditional triplet loop heat bath. This samples Q and total-spin structure
 // factors without worm visit noise, for any singlet path and diagonal augmentation.
 vector<unsigned char> route,done;
 double qc,tc,tKc;
 void colors(){
    route.resize(events.size());done.assign(link.size(),0);
    qc=tc=tKc=0;
    for(int k=0;k<(int)events.size();k++){
       int v=events[k].v,a=col(v,0),b=col(v,1);
       if((v&15)==(v>>4)){
          route[k]=2;
          if(a==b&&a){
             double r=g.u()*W[v];
             if(r<.5)route[k]=r<x*.5-.25?1:3;
          }
       }else route[k]=(a==b)?1:3;
    }
    auto set=[&](int p,int c){
       done[p]=1;
       int &v=events[p/4].v;
       v^=(c^col(v,p%4))<<(2*(p%4));
    };
    for(int i=0;i<N;i++)if(first[i]<0&&spin[i]){
        spin[i]=g.pick(3)+1;qc++;tc++;tKc++;
    }
    for(int u=0;u<(int)link.size();u++)if(!done[u]&&col(events[u/4].v,u%4)){
       int p=u,c=g.pick(3)+1;double num=0,net=0,re=0,im=0;
       do{
          int q=p^route[p/4];
          assert(!done[p]&&!done[q]);
          set(p,c);set(q,c);
          int i=cut[q];
          if(i>=0){
             double s=(q%4>=2)?1:-1;
             double phi=2*M_PI*(L?i/L+i%L:i)/3;
             num++;net+=s;re+=s*cos(phi);im+=s*sin(phi);
          }
          p=link[q];
       }while(p!=u);
       qc+=num*num;tc+=net*net;tKc+=re*re+im*im;
    }
    qc*=2./(9*N*N);tc*=2./(3*N*N);tKc*=2./(3*N*N);
 }

 // Insert D_f on the time cut. It is the exchange of s and f on their
 // two-state subspace and vanishes on the other two states.
 double area,s2,s4,r2,r4,peak; int attempts; double split;
 int state(int i){int p=first[i];return p<0?spin[i]:col(events[p/4].v,p%4);}

 int advance(int &p,int f){
       int s=-1;
       do{
          hops++;
          Event &e=events[p/4];int k=p%4,q=e.v^(f<<(2*k));
          auto &h=sc[f][q][k];double r=g.u();
          int j=(r<h.a)+(r<h.b)+(r<h.c);
          // area = sum t (ns_in - ns_out) + beta ns(last)
          double w=e.time;
          int delta=(col(e.v,k)?1:-1)*(k<2?1:-1)+(col(q,j)?1:-1)*(j<2?1:-1);
          area+=delta*w;
          if(k>=2 && cut[p]>=0)area+=(col(e.v,k)?beta:-beta);
          if(j>=2 && cut[4*(p/4)+j]>=0)area+=(col(q,j)?beta:-beta);
          e.v=q^(f<<(2*j));assert(W[e.v]>0);
          int u=(p&~3)+j;p=link[u];s=cut[u];
       }while(s<0);

    return s;
 }
 int leg(int i){return (g.pick(2)||first[i]<0)?first[i]:last[i];}
 // On three distinct tails, terminate on *any* tail. Each distinct
 // four-point configuration is visited with 1/3 the ordered multiplicity.
 void insert(int f,int &i,int &j,int &p){
    int k=g.pick(N),a=state(k);
    if(k==i||k==j||(a&&a!=f))return;
    int u=leg(k);
    if(u<0){area+=spin[k]?beta:-beta;spin[k]^=f;return;}
    int n=0;
    for(;;){
       int l=advance(u,f);
       if(l==k)break;
       if(l==i){i=k;break;}
       if(l==j){j=k;break;}
       ++n;s4++;r4+=area;
    }
    peak=max(peak,double(n));
    if(g.pick(2))swap(i,j);
    p=leg(j);
 }
 void trace(int f){
    int i=g.pick(N),a=state(i);
    if(a&&a!=f)return;
    int p=leg(i);
    if(p<0){area+=spin[i]?beta:-beta;spin[i]^=f;return;}
    int n=0;
    for(;;){
       int j=advance(p,f);
       if(j==i)break;
       ++n;s2++;r2+=area;
       if(g.u()<split)insert(f,i,j,p);
    }
    peak=max(peak,double(n));
 }
 double projected[21];
 void measure(){
    area=0;
    for(int i=0;i<N;i++)area+=(!state(i))*beta;
    for(auto &e:events)area+=e.time*((!col(e.v,0))+(!col(e.v,1))-(!col(e.v,2))-(!col(e.v,3)));
    peak=0;
    int start=g.pick(3);
    for(int l=0;l<3;l++){
       int f=1+(start+l)%3;
       s2=s4=r2=r4=0;
       int K=0;
       for(int i=0;i<N;i++){int a=state(i);K+=(!a||a==f);}
       auto out=projected+7*l;
       out[0]=double(K)/N;out[1]=area/(beta*N);
       for(int k=0;k<attempts;k++)trace(f);
       double c=K*(3.*K-2),b=6.*K-8;
       out[2]=(K+s2*N/attempts)/(N*N);
       out[3]=(c+b*s2*N/attempts+3*s4*N*N/(attempts*split))/(double(N)*N*N*N);
       out[4]=(K*out[1]+r2/attempts/beta)/(N*N);
       out[5]=(c*out[1]+b*r2/attempts/beta+3*r4*N/(attempts*split*beta))/(double(N)*N*N*N);
       out[6]=peak;
    }
 }
 void sweep(int worms,double* out){
    // Uniform random imaginary-time origin. Filter to the PMR path before augmentation.
    double t=g.u()*beta;
    tmp.clear();
    for(auto e:events)if((e.v&15)!=(e.v>>4)){
       if(e.time<t){spin[bonds[e.bond][0]]=col(e.v,2);spin[bonds[e.bond][1]]=col(e.v,3);}
       e.time-=t;tmp.push_back(e);
    }
    auto it=lower_bound(tmp.begin(),tmp.end(),0.,[](const Event& e,double a){return e.time<a;});
    for(auto j=tmp.begin();j!=it;j++)j->time+=beta;
    rotate(tmp.begin(),it,tmp.end());tmp.swap(events);
    refresh();
    hops=0;
    for(int k=0;k<worms;k++)move();
    measure();
    colors();
    double q[3]={},re[3]={},im[3]={},ns=0;
    for(int i=0;i<N;i++){
       int u=first[i];
       if(u>=0)spin[i]=col(events[u/4].v,u%4);
       int a=spin[i];if(!a){ns++;continue;}
       double phase=2*M_PI*(L?i/L:i)/(L?L:3);
       for(int j=0;j<3;j++){
          double y=1./3-(a==j+1);
          q[j]+=y;re[j]+=y*cos(phase);im[j]+=y*sin(phase);
       }
    }
    double Q=0,F=0;for(int j=0;j<3;j++){Q+=q[j]*q[j];F+=re[j]*re[j]+im[j]*im[j];}
    double m=3.*N*N;
    int order=0,wind=0; double diag=shift,st=ns; int check=0;
    for(auto b:bonds)diag-=W[(spin[b[0]]+4*spin[b[1]])*17];
    for(auto &e:events)if((e.v&15)!=(e.v>>4)){
       order++;
       int change=(!col(e.v,2))+(!col(e.v,3))-(!col(e.v,0))-(!col(e.v,1));
       st-=change*(e.time/beta);check+=change;
       if(!L&&e.bond==N-1&&(!col(e.v,0)!=!col(e.v,2)))wind^=1;
       if(L&&(!col(e.v,0)!=!col(e.v,2))){
           int i=bonds[e.bond][0],j=bonds[e.bond][1];
           if(i/L>j/L)wind^=1;
           if(i%L>j%L)wind^=2;
       }
    }
    assert(!check && st>=-1e-7 && st<=N+1e-7);
    assert(abs(st*beta-area)<1e-5);
    double obs[]={(diag-order/beta)/N,ns/N,Q/m,F/m,st/N,fmod(ns,2.),wind?(L?2./3:1.):0.,qc,tc,tKc,double(hops),order/(beta*N)};
    for(int k=0;k<12;k++)out[k]+=obs[k];
 }
};
int main(int argc,char** argv){
 if(argc!=12){cerr<<"L beta Jd Jcross seed init worms warmup samples attempts split\n";return 1;}
 int L=stoi(argv[1]),nw=stoi(argv[7]),burn=stoi(argv[8]),n=stoi(argv[9]);
 Simulation s(L,stod(argv[2]),stod(argv[3]),stod(argv[4]),stoull(argv[5]),stoi(argv[6]));
 s.attempts=stoi(argv[10]);s.split=stod(argv[11]);
 cout<<"sweep,E,ps,Q,Qk,rho,odd,W,Qc,Tc,TKc,hops,order,A0,r0,M20,M40,r20,r40,max0,A1,r1,M21,M41,r21,r41,max1,A2,r2,M22,M42,r22,r42,max2\n"<<setprecision(12);
 double w[12]={};
 for(int k=0;k<burn;k++)s.sweep(nw,w);
 for(int k=1;k<=n;k++){
    double x[12]={};s.sweep(nw,x);
    if(k%1==0){cout<<k;for(double a:x)cout<<','<<a;for(double a:s.projected)cout<<','<<a;cout<<'\n';}
 }
}
