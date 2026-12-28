from run_v40 import schedule,Path
from collections import defaultdict
import csv,numpy as np
def save(name,rows):
 with open(name+'_v40.csv','w') as f:
    w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def load(s):
 groups=defaultdict(list)
 for l,b,d,x,seed,init,nw,burn,n,nt,pp in schedule(s):
    key=(l,b,d,x)
    data=Path('data');data.mkdir(exist_ok=True)
    f=data/f'{seed}.npy'
    if not f.exists():
        path=Path('runs')/str(s)/f'{seed}.csv'
        if not path.exists():continue
        a=np.loadtxt(path,skiprows=1,delimiter=',')[:,1:]
        assert a.shape==(n,33) and np.isfinite(a).all()
        np.save(f,a.astype('f4'))
    groups[key].append(np.load(f).astype(float))
 for key,m in groups.items():
    if len(m)==4:yield key,np.stack(m)
def periodic_groups():
 # Pair independent L=42 batches by replica index. Both lengths are
 # multiples of the default block size and no 200-block spans a restart.
 extra=dict(load(3))
 for s in [1,2]:
    for key,a in load(s):
        if key in extra:a=np.concatenate([a,extra[key]],axis=1)
        yield key,a
def moments(a,k):
 b=a.reshape(-1,33)[:,12:].reshape(*a.shape[:2],3,7)
 w=b[...,0]**k
 return np.stack([(w*v).mean(2) for v in [1,b[...,2],b[...,3],b[...,1],b[...,4],b[...,5]]],-1)
def calc(x,V):
 z,m,q,r,t,h=np.moveaxis(x,-1,0)
 ratio=z*q/m**2/3
 return np.stack([m/z,q/z,1-ratio,V*(t/m-r/z)*m/z,-V*ratio*(r/z+h/q-2*t/m)],-1)
def est(v,fn,bs=200):
 r,n=v.shape[:2]
 full=fn(v.mean((0,1)))
 es=[]
 for k in {bs,n,2*bs,4*bs}:
    if n%k:continue
    t=v.reshape(r*n//k,k,-1).mean(1)
    jk=fn(t.mean(0)+(t.mean(0)-t)/(len(t)-1))
    es.append(jk.std(0)*np.sqrt(len(t)-1))
 return full,np.max(es,axis=0)
def ed():
 from ed_v40 import exact
 rows=[]
 for (l,b,d,x),a in load(0):
    for k in [0,2,6,12]:
        v=moments(a,k)
        y,e=est(v,lambda m:calc(m,b*4))
        def truth(u):
            z,m,q=exact(b,u,x,k)
            return np.array([m/z,q/z,1-z*q/m**2/3])
        u=truth(d)
        grad=(truth(d+.0001)-truth(d-.0001))/.0002
        for name,exact_value,value,se in zip(['m2','m4','U','dm2','dU'],np.r_[u,grad[0],grad[2]],y,e):
            rows.append(dict(beta=b,d=d,x=x,k=k,obs=name,exact=exact_value,qmc=value,se=se,z=(value-exact_value)/se))
 save('ED',rows)
 print('z range',min(r['z'] for r in rows),max(r['z'] for r in rows))
 for r in rows:
    if abs(r['z'])>2.5:print(r)
if __name__=='__main__':ed()
