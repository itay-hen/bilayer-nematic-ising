# Combine the L<=42 runs with the L=48,60,72 runs, using the reweighting/bootstrap pipeline of parity_v40.py.
import sys, os, glob, csv, numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,HERE); os.chdir(HERE)
import parity_v40 as pv
def new_runs(sizes):
    out=[]
    for L in sizes:
        mf=os.path.join(HERE,f"manifest_L{L}.csv")
        if not os.path.exists(mf): continue
        rows=list(csv.DictReader(open(mf))); byd={}; z=np.load(os.path.join(HERE,f"runs_L{L}.npz"))
        for r in rows:
            if r["seed"] in z.files: byd.setdefault(float(r["Jd"]),[]).append(z[r["seed"]][:,:12].astype(float))
        for d,ch in byd.items():
            n=min(len(c) for c in ch); out.append((L,L/3,d,np.array([c[:n] for c in ch])))
    return out
def build(sizes=(48,60,72),bs=200,verbose=True):
    g,info=pv.tables(bs=bs)          # old + v40 data, averaged per L
    rng=np.random.default_rng(777000+bs); acc={}
    for L,b,d,a in new_runs(sizes):
        y,eff,k=pv.fitmat(a,pv.d0[1.2],d,L*L*b,bs,rng,pv.B)
        acc.setdefault(L,[]).append((y,a.shape[0]*a.shape[1]))
        if verbose: print(f"new L={L} d={d} chains={a.shape[0]} sweeps={a.shape[1]} reweight eff={eff:.3f} block={k}  raw W={a[:,:,6].mean():.4f} P={a[:,:,5].mean():.4f} rho={a[:,:,4].mean():.5f} E={a[:,:,0].mean():.5f}")
    for L,ls in acc.items(): g[1.2,3,L]=sum(v*w for v,w in ls)/sum(w for v,w in ls)
    return g
def table(g):
    for (x,t,l),v in sorted(g.items()):
        if x!=1.2: continue
        a=pv.evalpoly(v,0); s=a[1:].std(0,ddof=1)
        print(f"L={l:3d}  W={a[0,0]:.4f}({s[0]:.4f})  P={a[0,1]:.4f}({s[1]:.4f})  dW={a[0,2]:.3f}({s[2]:.3f})  dP={a[0,3]:.3f}({s[3]:.3f})")
def fits(g,lmax):
    print(f"-- fits, Lmax={lmax}:  Lmin omega | dc  y | chi2/df | chi2 with y fixed Ising, XY, O(3)")
    for lm in (6,9,12,15,18,24):
        fr=pv.frame(g,lmin=lm,lmax=lmax)
        if len(fr[0])<5: continue
        for co,om in ((0,0),(2,.83)):
            try:
                p,t,df,e=pv.solve(fr,om=om,cor=co)
                fx=[pv.solve(fr,fix=f,om=om,cor=co)[1] for f in (1/.62998,1/.67169,1/.71164)]
                print(f"   {lm:2d} {om:4.2f} | {pv.d0[1.2]+p[0]:.5f}({e[0]:.5f}) y={p[1]:.3f}({e[1]:.3f}) nu={1/p[1]:.4f} | {t:.1f}/{df} | {fx[0]:.1f} {fx[1]:.1f} {fx[2]:.1f} | W*={p[2]:.4f}({e[2]:.4f}) P*={p[3]:.4f}({e[3]:.4f})")
            except Exception as ex: print("   fit failed",lm,om,ex)
if __name__=="__main__":
    g=build(); table(g)
    Ls=sorted(l for (x,t,l) in g if x==1.2)
    fits(g,42)
    if max(Ls)>42: fits(g,max(Ls))
