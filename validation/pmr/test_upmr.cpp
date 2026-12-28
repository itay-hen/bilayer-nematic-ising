#include <iostream>
#include "bilayer_upmr.hpp"
#ifdef NDEBUG
#error Enable assertions
#endif
// Exercise both the four-color tensors and the actual UPMR state conversion.
int main(){
    divdiff_init();
    bilayer_upmr::Input in(3);
    Sampler s(in.model,in.beta,17007);s.make_menu();
    const auto& m=in.model;
    assert((s.menu==std::vector<int>{0,1,2,3,4,6}));
    int pairs=0,nonzero=0;
    for(int e=0;e<in.b;e++)for(int a=0;a<4;a++)for(int b=0;b<4;b++){
        int i=e/3,j=in.right(e);
        loops::Word w(3);w.root[i]=a;w.root[j]=b;
        in.install(s,w);
        auto diag=[&](int k){
            return directed::weight(directed::pack(w.root[k/3],w.root[w.right(k)],w.root[k/3],w.root[w.right(k)]))/6000.;
        };
        double energy=-.75*loops::jd*in.m+in.b/8.;
        for(int k=0;k<in.b;k++)energy-=diag(k);
        assert(std::abs(m.E(s.root.data())/in.scale-energy)<1.e-10);
        for(int g=1;g<=3;g++){
            int t=in.labels[e+(g-1)*in.b];
            auto z=s.root;
            int mass=directed::weight(directed::pack(a,b,a^g,b^g));
            auto v=m.amp(t,z.data());
            assert(std::abs(v/in.scale+mass/6000.)<1.e-14);
            m.apply(t,z.data());
            assert(z[i]+2*z[i+in.m]==(a^g) && z[j]+2*z[j+in.m]==(b^g));
            assert(m.labels[t].inv==t && m.amp(t,z.data())==v);
            m.apply(t,z.data());assert(z==s.root);pairs++;nonzero+=mass!=0;
        }
    }
    loops::Random rng(265);
    double err=0,delta=0;int changed=0,native=0,order=0;
    for(int k=0;k<10000;k++){
        directed::Stats h;int q=s.q();
        bool worm=in.step(s,rng,h,18);
        native+=!worm;changed+=h.changed;order+=worm&&(q!=s.q());
        auto w=in.snapshot(s);
        auto lw=s.logW;auto states=s.S;auto amps=s.A;
        in.install(s,w);auto z=in.snapshot(s);
        assert(s.S==states && s.A==amps && z.op==w.op && z.root==w.root && s.phase()==1.);
        delta=std::max(delta,std::abs(lw-s.logW));
        OpitzScratch temp;
        double fresh=s.logAmp+tilted::evaluate(s.En.data(),s.q()+1,s.beta,temp);
        err=std::max(err,std::abs(lw-fresh));
    }
    assert(delta<1.e-9&&err<1.e-9&&changed>100&&order>100&&native>100);
    std::cout<<"local cases "<<pairs<<" nonzero "<<nonzero<<" round trips 10000 native "<<native
             <<" changed batches "<<changed<<" order changes "<<order
             <<" install discrepancy "<<delta<<" tilted discrepancy "<<err<<std::endl;
}
