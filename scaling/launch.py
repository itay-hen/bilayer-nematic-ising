# Step 2 launcher: v40 sampler (binder_v40.cpp, unmodified), center d0=-8.363 and flanks d0 +- 0.125 (12/L)^1.55
import sys, subprocess, time, csv
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
L=int(sys.argv[1]); workers=int(sys.argv[2])
plan={48:(1500,8000),60:(1500,6000),72:(1500,5000)}
warm,n=plan[L]; d0=-8.363; delta=0.125*(12/L)**1.55
jobs=[]
for a,d in enumerate((d0, round(d0-delta,7), round(d0+delta,7))):
    for j in range(8):
        seed=600000000+L*1000+a*100+j
        jobs.append((L,d,seed,j%2,warm,n))
Path("runs").mkdir(exist_ok=True)
with open(f"manifest_L{L}.csv","w",newline="") as f:
    w=csv.writer(f); w.writerow("L,beta,Jd,Jcross,seed,init,worms,warmup,samples,attempts,split".split(","))
    for (L_,d,seed,init,warm_,n_) in jobs: w.writerow([L_,L_/3,d,1.2,seed,init,3*L_,warm_,n_,18,4/L_])
def one(job):
    L_,d,seed,init,warm_,n_=job
    out=Path("runs")/f"{seed}.csv"
    if out.exists(): return
    t=time.time(); tmp=out.with_suffix(".tmp")
    with tmp.open("w") as f:
        subprocess.run(["./binder",str(L_),repr(L_/3),repr(d),"1.2",str(seed),str(init),str(3*L_),str(warm_),str(n_),"18",repr(4/L_)],stdout=f,check=True)
    tmp.rename(out); print(seed,d,round(time.time()-t),flush=True)
with ThreadPoolExecutor(workers) as pool: list(pool.map(one,jobs))
print("stage done",L,flush=True)
