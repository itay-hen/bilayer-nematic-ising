from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess,sys,time,csv
def schedule(s):
 jobs=[]
 def add(l,d,n,r=4,x=1.2,b=None,tries=24,split=None):
    for i in range(r):
        jobs.append([l,l/3 if b==None else b,d,x,400000000+s*100000+len(jobs),i%2,3*l if l else 16,1000 if l>18 else 700,n,tries,split or min(.7,4/max(1,l))])
 if s==0:
    for b,d,x in [(2,-2,1.5),(1,0,1.2),(2,-4,.5),(1,-3,1.2)]:add(0,d,25000,4,x,b,10,.6)
 if s==1:
    for l,n in [(42,3600),(36,4800),(30,6400),(24,8200),(18,12000),(15,14400),(12,18000),(9,24000),(6,30000)]:
        add(l,-8.363,n,tries=18 if l>24 else 24)
 if s==2:
    for l,n in [(12,6000),(18,4400),(24,3600),(9,9000),(30,3000),(36,2200)]:
        for a in (-1,1):
            add(l,round(-8.363+a*0.125*(12/l)**1.55,7),n,tries=18 if l>24 else 24)
 if s==3:add(42,-8.363,2600,tries=18)
 return jobs
def one(row):
 s,*args=row
 path=Path('runs')/str(s);path.mkdir(exist_ok=True,parents=True)
 file=path/(str(args[4])+'.csv')
 if file.exists():return
 start=time.time()
 tmp=file.with_suffix('.tmp')
 with tmp.open('w') as f: subprocess.run(['./binder']+list(map(str,args)),stdout=f,check=True)
 tmp.rename(file);print(s,*args,round(time.time()-start,2),flush=True)
if __name__=='__main__':
 with ThreadPoolExecutor(int(sys.argv[1])) as pool:list(pool.map(one,[[int(s)]+r for s in sys.argv[2:] for r in schedule(int(s))]))
