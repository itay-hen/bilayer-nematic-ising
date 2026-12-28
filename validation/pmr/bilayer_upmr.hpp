#pragma once
#include <cassert>
#include <chrono>
#include <set>
#include <climits>
#include <iomanip>
#ifndef BILAYER_STOCK_DD
#include "tilted_dd.hpp"
// Scope the long-word override to the scalar DD calls in the pinned sampler.
#define log_dd bilayer_log_dd
#endif
#include "upmr/sampler.hpp"
#undef log_dd
#include "directed.hpp"
namespace bilayer_upmr {
using namespace std;
struct Input {
 int l,m,b;
 double scale,beta;
 int right(int k)const{int i=k/3;return ((i/l+(k%3!=1))%l)*l+(i%l+(k%3!=0))%l;}
 Model model;
 vector<int> labels,inv;
 Input(int side): l(side),m(l*l),b(3*m),scale(l>=10?1.875:1.25),beta(l/(3*scale)), labels(3*b),inv(3*b) {
   model.comps.assign(2*m,Comp{'S',2,0,.5});
   auto zs=[&](double a,initializer_list<int> js){RawStr term;term.coef=a*scale;for(int j:js) term.ops.push_back({O_Z,j});model.rawH.push_back(term);};
   for(int i=0;i<m;i++){double d=-8.359/4;zs(d,{i});zs(d,{i+m});zs(-d,{i,i+m});}
   for(int k=0;k<b;k++){
     int i=k/3,j=right(k);
     zs(-.125,{i,j});zs(-.125,{i+m,j+m});zs(-.125,{i,j,i+m,j+m});
     for(int g=1;g<4;g++)for(int a=0;a<4;a++)for(int c=0;c<4;c++){
       if(a!=c && (a^c)!=g)continue;
       int v=a==c?((!a||a==g)?17:7):((!a||!c)?27:3);
       RawStr r;r.coef=-v*scale/20;
       for(int h=0;h<2;h++){
         r.ops.push_back({O_KET,i+h*m,((a^g)>>h)&1,(a>>h)&1});
         r.ops.push_back({O_KET,j+h*m,((c^g)>>h)&1,(c>>h)&1});
       }
       model.rawH.push_back(r);
     }
   }
   model.finalize();assert(model.labels.size()==labels.size());
   for(int p=0;p<3*b;p++){
     map<int,int> d;int k=p%b,g=p/b+1;
     for(int h=0;h<2;h++)if((g>>h)&1)d[k/3+m*h]=d[right(k)+m*h]=1;
     labels[p]=model.lab_of.at(model.dnorm(d));inv[labels[p]]=p;
   }
 }
 // Install only a closed projected PMR state. Invalidate proposal caches.
 void install(Sampler& s,const loops::Word& w) const {
   assert(w.L==l && w.n==int(w.op.size()) && s.closed);
   for(int i=0;i<m;i++){s.root[i]=w.root[i]&1;s.root[i+m]=w.root[i]>>1;}
   s.word.resize(w.n);
   for(int j=0;j<w.n;j++)s.word[j]=labels.at(w.op[j]);
   if(!s.trace(s.root,s.word,s.S,s.En,s.A)||!s.closed_of(s.S,s.q()))
       throw runtime_error("illegal projection");
   s.closed=true;s.dft=0;s.refresh_kernel();s.kmode=0;s.s_mode=0;s.amp_ready=false;
   s.qmax=std::max<long>(s.qmax,s.q());
 }
 loops::Word snapshot(const Sampler& s) const {
   assert(s.closed && s.dft==0 && s.closed_of(s.S,s.q()));
   loops::Word w(l);w.n=s.q();
   for(int i=0;i<m;i++)w.root[i]=s.root[i]+2*s.root[i+m];
   for(int a:s.word)w.op.push_back(inv.at(a));
   for(double e:s.En)w.energy.push_back(e/scale);
   w.identify();return w;
 }
 bool step(Sampler& s,loops::Random& rng,directed::Stats& stats,int batch) const {
   assert(s.closed && batch>0);
   if(rng.u()>=.5){s.step();return false;}
   loops::Word y(l);
   if(directed::propose(snapshot(s),y,rng,stats,batch,INT_MAX))install(s,y);
   return true;
 }
};
}
