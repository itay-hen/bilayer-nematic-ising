import subprocess,csv
jobs=[]
for L,ns in ((72,2500),(60,3000)):
    for j in range(4):
        seed=700000000+3*100000+L*100+j
        jobs.append(dict(L=L,beta=L/3,Jd=-9.6,Jcross=1.2,seed=seed,init=j%2,worms=30*L,warmup=1500,samples=ns,attempts=18,split=4/L))
w=csv.DictWriter(open('manifest2.csv','w'),fieldnames=list(jobs[0]));w.writeheader();w.writerows(jobs)
ps=[]
for r in jobs:
    f=open(f"runs2/{r['seed']}.tmp",'w')
    ps.append((r,subprocess.Popen(['./binder']+[str(r[k]) for k in ('L','beta','Jd','Jcross','seed','init','worms','warmup','samples','attempts','split')],stdout=f)))
import os
for r,p in ps:
    p.wait(); os.rename(f"runs2/{r['seed']}.tmp",f"runs2/{r['seed']}.csv")
print('rerun done')
