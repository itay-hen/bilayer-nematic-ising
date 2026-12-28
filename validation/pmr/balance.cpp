// Independent finite-state flux and path-reversal checks for the directed kernel.
#include "directed.hpp"
#include <iostream>
#include <iomanip>
#include <map>
#include <numeric>
using namespace directed;
using Real=long double;
using std::cout;
void local(){
    int rows=0,pairs=0,vertices=0;
    for(int code=0;code<256;code++)vertices+=weight(code)>0;
    assert(vertices==40);
    for(int g=1;g<=3;g++)for(int D=0;D<256;D++)for(int i=0;i<4;i++){
        const auto& A=table().row[g][D][i];
        int a=weight(D^mask(i,g));
        assert(bool(A.total)==bool(a));
        assert(std::accumulate(A.mass,A.mass+4,U(0))==A.total);
        if(!a)continue;
        rows++;
        for(int j=0;j<4;j++){
            const auto& R=table().row[g][D][j];
            int b=weight(D^mask(j,g));
            assert(bool(A.mass[j])==bool(b));
            if(!b)continue;
            ++pairs;
            assert(A.mass[j]==R.mass[i] && a*R.total==b*A.total);
        }
    }
    cout<<"Legal local vertices "<<vertices<<", entrance rows "<<rows<<", directed channels "<<pairs<<"\n";
}
// Fix two successive identical bonds on two sites. Their 40 possible
// consistent labelings are (v,transpose(v)). Enumerate all first returns
// up to the cap by propagating open-state probabilities, with timeout rejection.
int transpose(int v){return (v>>4)|((v&15)<<4);}
void finite(int cap){
    std::vector<int> vs;
    for(int v=0;v<256;v++)if(weight(v))vs.push_back(v);
    const int link[]={6,7,4,5,2,3,0,1};
    Real T[256][256]={},off=0,maxerr=0,rowsum=0,reject=0;
    for(int v:vs)for(int g=1;g<=3;g++)for(int start=0;start<8;start++){
        std::map<int,Real> active;
        active[start+8*(v+256*transpose(v))]=1.L/24;
        for(int step=0;step<cap;step++){
            std::map<int,Real> next;
            for(auto [code,prob]:active){
                int head=code%8,x=code/8,i=head%4,shift=head/4*8;
                int D=((x>>shift)&255)^mask(i,g);
                auto& row=table().row[g][D][i];assert(row.total);
                for(int j=0;j<4;j++)if(row.mass[j]){
                    int out=head/4*4+j;
                    int y=x^((mask(i,g)^mask(j,g))<<shift);
                    Real p=prob*row.mass[j]/row.total;
                    if(out==start||out==link[start]){
                        assert((y>>8)==transpose(y&255));
                        T[v][y&255]+=p;
                    }else next[link[out]+8*y]+=p;
                }
            }
            active.swap(next);
        }
        for(auto [state,p]:active){(void)state;T[v][v]+=p;reject+=p;}
    }
    for(int x:vs){
        Real sum=0;
        for(int y:vs){
            Real a=Real(weight(x))*weight(transpose(x))*T[x][y];
            Real b=Real(weight(y))*weight(transpose(y))*T[y][x];
            if(a||b)maxerr=std::max(maxerr,std::abs(a-b)/(a+b));
            if(x!=y)off+=T[x][y];
            sum+=T[x][y];
        }
        rowsum=std::max(rowsum,std::abs(sum-1));
    }
    cout<<"Finite kernel cap "<<cap<<" row residual "<<rowsum<<" flux relative residual "<<maxerr
        <<" mean change "<<off/40<<" timeout "<<reject/40<<"\n";
    assert(maxerr<1.e-12 && rowsum<1.e-12 && off>0 && reject>0);
}
int type(int v){
    if((v&15)==(v>>4))return 0;
    return col(v,0)==col(v,1)?1:2;
}
void paths(){
    Word w(3);Random gen(49777000);
    Stats s;U flips=0,turns=0,changes=0,revisits=0,logical=0;
    Real worst=0;
    for(int k=0;k<100;k++){
        for(auto& c:w.root)c=draw(gen,4);
        w.n=0;w.op.clear();w.energy.assign(1,0);
        Skeleton sk(9);sk.restore(w,gen);
        assert(sk.valid());
        for(int n=0;n<100;n++){
            auto before=sk.v;
            Path trace;bool ok=sk.worm(gen,s,100*sk.endpoints(),&trace);
            assert(ok&&sk.valid());
            auto after=sk.v;
            flips+=before!=after;
            int g=trace.g,start=trace.visits.back().out,head=start;
            Real logs=0;
            vector<int> hits(before.size());
            for(auto it=trace.visits.rbegin();it!=trace.visits.rend();++it){
                assert(it->out==head&&it->in/4==head/4);
                int h=head/4,i=head%4,j=it->in%4;
                revisits+=hits[h]++>0;
                int cur=sk.v[h],D=cur^mask(i,g),prior=D^mask(j,g);
                if(h>=sk.M){
                    auto &A=table().row[g][D][j],&B0=table().row[g][D][i];
                    assert(A.mass[i]&&B0.mass[j]);
                    logs+=logl(Real(A.mass[i])/A.total)-logl(Real(B0.mass[j])/B0.total);
                    turns+=type(cur)!=type(prior);
                    changes+=type(cur)*type(prior)==2;
                }else assert(i+j==1);
                sk.v[h]=prior;
                bool stop=it->in==start||it->in==sk.link[start];
                assert(stop==(it+1==trace.visits.rend()));
                head=sk.link[it->in];
            }
            assert(sk.v==before&&sk.valid());
            for(int h=sk.M;h<int(before.size());h++)logs-=logl(Real(weight(after[h]))/weight(before[h]));
            worst=std::max(worst,std::abs(logs));
            sk.v=after;
            if(n%10==0){
                Word y(3);sk.project(y);
                y.identify();logical++;
            }
        }
    }
    cout<<"Reversed "<<s.worms<<" paths with "<<s.visits<<" scatterings, "<<revisits
        <<" revisits, "<<flips<<" changed labelings, "<<turns<<" tensor-type changes, "
        <<changes<<" direct pair/exchange changes, "<<logical<<" projected checks, max log residual "<<worst<<"\n";
    assert(worst<1.e-9&&turns&&flips&&revisits);
}
int main(){
    cout<<std::setprecision(10);
    local();finite(4);finite(17);paths();
}
