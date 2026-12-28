#pragma once
#include "upmr/edd.h"
#include <stdexcept>
// Long-word scalar evaluator for the bilayer. No changes to proposals.
// For y_i=beta*(max E-E_i), choose lambda > max y with sum 1/(lambda-y_i)=1.
// Let K be a sum of independent geometrics with P(K_i=k)=(1-p_i)p_i^k,
// p_i=y_i/lambda. Then exp[y_0,...,y_q] =
//    exp(lambda) * lambda / prod(lambda-y_i) * E[P(Pois(lambda)=q+K)].
// Both distributions are centered together. Compute the expectation in
// probability space, summing the logarithmic prefactor separately.
namespace tilted {
inline double evaluate(const double* E,int n,double beta,OpitzScratch& W){
    const int q=n-1;
    auto bounds=std::minmax_element(E,E+n);
    const double low=*bounds.first,high=*bounds.second,width=beta*(high-low);
    auto& y=W.a;y.resize(n);
    for(int i=0;i<n;i++)y[i]=beta*(high-E[i]);
    double lo=1.,hi=n;
    for(int j=0;j<36;j++){
        double mid=(lo+hi)/2,mean=0;
        for(double z:y)mean+=1/(mid+(width-z));
        if(mean>1)lo=mid;else hi=mid;
    }
    double lambda=width+hi;
    if(!(lambda>=q && lambda<1.e7))throw std::runtime_error("tilted DD range");
    int mode=int(lambda),end=int(std::ceil(lambda+15*std::sqrt(lambda)+64)),K=end-q;
    auto& pois=W.t;pois.assign(end+1,0.);pois[mode]=1.;
    double norm=1.;
    for(int j=mode;j>0;j--){
        pois[j-1]=pois[j]*(j/lambda);norm+=pois[j-1];
        if(pois[j-1]<1.e-40)break;
    }
    for(int j=mode+1;j<=end;j++){pois[j]=pois[j-1]*(lambda/j);norm+=pois[j];}
    auto& h=W.v;h.assign(K+1,0.);h[0]=1;
    double logs=0,correction=0;
    for(double z:y){
        double a=std::log(hi+(width-z))-correction,b=logs+a;
        correction=(b-logs)-a;logs=b;
        if(!z)continue;
        const double p=z/lambda,r=1-p;
        h[0]*=r;
        for(int j=1;j<=K;j++)h[j]=r*h[j]+p*h[j-1];
    }
    double dot=0;for(int j=0;j<=K;j++)dot+=h[j]*pois[q+j];
    // The omitted upper-tail contribution to dot is at most pois[end].
    if(!(dot>0 && pois[end]<1.e-22*dot))throw std::runtime_error("tilted DD tail");
    const double ans=q*std::log(beta)-beta*low+hi-logs+std::log(lambda*dot/norm);
    if(!std::isfinite(ans))throw std::runtime_error("nonfinite tilted DD");
    return ans;
}
}
inline double bilayer_log_dd(const double* E,int n,double beta,OpitzScratch& W){
    // Even q=2403 can fail on a warm-up word. Keep only the exact q=0 shortcut.
    if(n==1)return -beta*E[0];
    if(W.nodes.size()==size_t(n) && W.scale==beta && !std::memcmp(W.nodes.data(),E,n*sizeof(double)))
        return W.value;
    double z=tilted::evaluate(E,n,beta,W);
    W.nodes.assign(E,E+n);W.scale=beta;W.value=z;
    return z;
}
