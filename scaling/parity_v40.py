import numpy as np, csv,sys,os
from sample_v40 import *
from scipy.optimize import least_squares
from scipy.stats import chi2
from collections import defaultdict
from functools import lru_cache
import math
B=800
d0={1.2:-8.363,.5:-5.105,.75:-6.36,1.:-7.50,1.5:-9.6}
def read(s):
 with np.load(f'old/{s}.npz') as z:
    for k in z.files:
        L,b,d,x=k.split(',');yield int(L),float(b),float(d),float(x),z[k].astype(float)
def sem(a):return a.std(0,ddof=1)/np.sqrt(len(a))
def csvwrite(name,a):
 with open(name+'_v39.csv','w') as f:
    w=csv.DictWriter(f,list(a[0].keys()));w.writeheader();w.writerows(a)
def fitmat(a,target,dsim,V,bs,rng,nboot):
 # Joint contiguous-block resampling. Both R and its derivative come from the same moments.
 n,m,_=a.shape
 z=a[:,:,4]*V;z-=z.mean()
 weight=np.exp((target-dsim)*z)
 eff=weight.mean()**2/(weight**2).mean()
 k=next(r for r in range(bs,m+1) if m%r==0)
 # coefficients for ratios of Taylor expansions, keeping exponential weights exact at target
 X=a[:,:,[6,5]]
 f=np.concatenate((np.ones((n,m,1)),X),axis=2)
 v=np.stack([((weight*z**j/math.factorial(j))[:,:,None]*f).reshape(-1,k,3).mean(1) for j in range(7)],axis=1)
 def coeff(u):
    out=np.zeros_like(u[:,:,1:])
    for j in range(7):
        s=u[:,j,1:].copy()
        for l in range(j):s-=out[:,l,:]*u[:,j-l,:1]
        out[:,j,:]=s/u[:,0,:1]
    return out
 w=rng.multinomial(len(v),np.ones(len(v))/len(v),size=nboot)
 sampled=np.vstack([v.reshape(len(v),-1).mean(0),w@v.reshape(len(v),-1)/len(v)]).reshape(-1,7,3)
 return coeff(sampled),eff,k
def evalpoly(c,delta):
    # shape n x 7 x 2
    value=c[:,6,:];deriv=0.
    for j in range(5,-1,-1):
        deriv=deriv*delta+value
        value=value*delta+c[:,j,:]
    return np.hstack((value,deriv))
def select(g,x=1.2,a=3,lmin=6,lmax=42):
    sel=[(k[-1],v) for k,v in g.items() if k[0]==x and k[1]==a and lmin<=k[2]<=lmax]
    return np.array([l for l,v in sel],float),np.array([v for l,v in sel])
def frame(g,x=1.2,a=3,lmin=6,lmax=42,channels='both',ref=0):
    L,c=select(g,x,a,lmin,lmax);idx={'both':[0,1,2,3],'W':[0,2],'P':[1,3]}[channels]
    u=L/12
    mats=evalpoly(c[:,0],ref)[:,idx]
    cov=np.array([np.cov(evalpoly(r[1:],ref)[:,idx].T) for r in c])
    whiten=np.linalg.inv(np.linalg.cholesky(cov))
    return L,c,u,idx,whiten
def solve(fr,boot=0,fix=None,om=0,cor=0,guess=None):
    L,c,u,idx,whiten=fr
    k=len(idx)//2
    # free parameters are critical offset, optional y, and k amplitudes for each term
    def residual(co):
        h=co[0];y=co[1] if fix is None else fix
        m=co[1+int(fix is None):].reshape(-1,k)
        r=evalpoly(c[:,boot],h)[:,idx]
        f=m[0]+np.zeros((len(u),k));b=m[1]*u[:,None]**y
        if cor:f+=m[2]*u[:,None]**(-om)
        if cor==2:b+=m[3]*u[:,None]**(y-om)
        return np.einsum('nij,nj->ni',whiten,r-np.hstack((f,b))).ravel()
    if guess is None:
        val=evalpoly(c[:,0],0)[:,idx]
        guess=np.r_[0.,([1.58] if fix is None else []),val[:,:k].mean(0),(val[:,k:]/u[:,None]**1.58).mean(0),np.zeros(k*cor)]
    p=least_squares(residual,guess,bounds=(np.r_[-.012,np.full(len(guess)-1,-np.inf)],np.r_[.012,np.full(len(guess)-1,np.inf)]),max_nfev=80)
    return p.x,p.fun@p.fun,len(p.fun)-len(p.x),np.sqrt(np.diag(np.linalg.pinv(p.jac.T@p.jac)))
def tables(bs=200,side=True,old=True):
 rng=np.random.default_rng(407000+bs)
 g=defaultdict(list);info=[]
 def use(s,l,b,d,x,a):
    V=l*l*b
    y,eff,k=fitmat(a,d0[x],d,V,bs,rng,B)
    g[x,3,l].append((y,len(a)*a.shape[1]))
    info.append(dict(series=s,L=l,d=d,weight_fraction=eff,bs=k))
 if old:
    for s in (1,2,6,9,10):
        for l,b,d,x,a in read(s):use('old'+str(s),l,b,d,x,a)
 for s in ([1,2,3] if side else [1,3]):
    for (l,b,d,x),a in load(s):use(s,l,b,d,x,a)
 res={}
 for key,ls in sorted(g.items()):res[key]=sum(v*w for v,w in ls)/sum(w for v,w in ls)
 return res,info
def output(g):
 rows=[]
 for (x,t,l),v in g.items():
    a=evalpoly(v,0)
    row=dict(L=l)
    for j,k in enumerate(['W','P','dW','dP']):
        row[k]=a[0,j];row[k+'se']=np.std(a[1:,j],ddof=1)
    rows.append(row)
 save('Parity',rows)
def fits(g,subset,boots=0):
 rows=[]
 for lm in (6,9,12,15,18):
    fr=frame(g,lmin=lm)
    if len(fr[0])<5:continue
    for co,om in [(0,0),(2,.83),(2,1.),(2,.789),(2,.759)]:
        for fixed in [None,1/.62998,1/.67169,1/.71164,3.]:
            p,t,df,e=solve(fr,fix=fixed,om=om,cor=co)
            j=1+int(fixed is None)
            r=dict(subset=subset,Lmin=lm,Lmax=int(max(fr[0])),omega=om,fixed=fixed is not None,dc=d0[1.2]+p[0],dse=e[0],y=fixed or p[1],yse=0 if fixed else e[1],chi2=t,df=df,W=p[j],Wse=e[j],P=p[j+1],Pse=e[j+1],d16='',d84='',nu16='',nu84='',bound=abs(p[0])>.01199)
            if boots and not fixed and (lm,om) in [(6,.83),(9,.83),(12,0),(12,.83)]:
                pp=np.array([solve(fr,i,None,om,co,p)[0] for i in range(1,boots+1)])
                r['d16'],r['d84']=np.percentile(d0[1.2]+pp[:,0],[16,84])
                r['nu16'],r['nu84']=np.percentile(1/pp[:,1],[16,84])
            rows.append(r)
 return rows
if __name__=='__main__':
 g,info=tables();output(g);save('Overlap',info)
 rows=fits(g,'all',400 if 'boots' in sys.argv else 0)
 if 'checks' in sys.argv:
    for label,opt in [('omitSides',dict(side=False)),('onlyNew',dict(old=False)),('400',dict(bs=400))]:
        rows+=fits(tables(**opt)[0],label)
 save('ParityFits',rows)
 for r in rows:
    if r["subset"]=="all" and r["omega"] in (0,.83) and not r['fixed']:print('Lmin %d om %.2f dc %.5f(%.4f) y %.3f(%.3f) %.2f/%d W %.4f P %.4f'%tuple(r[k] for k in 'Lmin omega dc dse y yse chi2 df W P'.split()))
