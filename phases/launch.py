import subprocess,sys,csv,os
from concurrent.futures import ThreadPoolExecutor
jobs=[]
def add(L,d,warm,n,tag):
    for j in range(4):
        jobs.append(dict(L=L,beta=L/3,Jd=d,Jcross=1.2,seed=700000000+tag*100000+L*100+j,init=j%2,worms=3*L,warmup=warm,samples=n,attempts=18,split=4/L))
for L,n in ((24,6000),(36,5000),(48,4000),(60,3000),(72,2500)): add(L,-9.6,1000,n,1)
for L,n in ((12,6000),(18,4000),(24,3000),(30,2000),(36,1500)): add(L,-7.2,600,n,2)
jobs.sort(key=lambda r:-(r['L']**4*(40 if r['Jd']>-8 else 1)*r['samples']))
os.makedirs('runs',exist_ok=True)
with open('manifest.csv','w') as f:
    w=csv.DictWriter(f,list(jobs[0]));w.writeheader();w.writerows(jobs)
def one(r):
    f=f"runs/{r['seed']}.csv"
    if os.path.exists(f):return
    with open(f+'.tmp','w') as o: subprocess.run(['./binder']+[str(v) for v in r.values()],stdout=o,check=True)
    os.rename(f+'.tmp',f);print(r['L'],r['Jd'],r['seed'],flush=True)
with ThreadPoolExecutor(int(sys.argv[1])) as p:list(p.map(one,jobs))
print('phase runs done')
