# 18-spin torus (L=3, beta=1): sampler against exact thermal traces (validation/exact).
# small_runs.npz holds, per coupling, means over blocks of 1000 sweeps: array [chain, block, (E, odd, W, order)].
import numpy as np
ref={"8.359":dict(E=-3.546411,odd=0.069841,W=0.297899),"8.600":dict(E=-3.587730,odd=0.055089,W=0.279003)}
Z=np.load("small_runs.npz")
for d in ref:
    A=Z[d]; print(f"d=-{d}: chains {A.shape[0]} sweeps/chain {A.shape[1]*1000}")
    for j,ob in enumerate(("E","odd","W")):
        cm=A[:,:,j].mean(1); se=cm.std(ddof=1)/np.sqrt(len(cm)); bm=A[:,:,j].ravel(); bse=bm.std(ddof=1)/np.sqrt(bm.size)
        print(f"  {ob:4s} exact {ref[d][ob]:.6f}  QMC {bm.mean():.6f}  se(chains) {se:.6f}  se(blocks) {bse:.6f}  z {(bm.mean()-ref[d][ob])/max(se,bse):+.2f}")
