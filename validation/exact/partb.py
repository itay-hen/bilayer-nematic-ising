import numpy as np, time, sys, indep
from indep import *
_orig = indep.spectrum
def spectrum_half(H, gens):
    # use Sz -> -Sz: sectors nup>=9 only, multiplicity 2 for nup>9
    els = group(gens); orders = [o for _, o in gens]
    s_all = np.arange(1 << n); pop = np.zeros(1 << n, int)
    for i in range(n): pop += (s_all >> i) & 1
    imgs = np.array([p for p, _ in els]); rep = imgs.min(axis=0); out = []; tot = 0
    for nup in range(9, n + 1):
        sec = np.nonzero(pop == nup)[0]; loc = -np.ones(1 << n, int); loc[sec] = np.arange(sec.size)
        Hs = H[sec][:, sec]; reps = sec[rep[sec] == sec]; mult = 1 if nup == 9 else 2
        for chars in itertools.product(*[range(o) for o in orders]):
            ph = np.array([np.exp(-2j * np.pi * sum(c * e / o for c, e, o in zip(chars, ex, orders))) for _, ex in els])
            Vm = sp.csr_matrix((np.repeat(ph, reps.size), (loc[imgs[:, reps]].ravel(), np.tile(np.arange(reps.size), len(els)))), shape=(sec.size, reps.size))
            nrm = np.sqrt(np.asarray(abs(Vm).power(2).sum(axis=0)).ravel()); keep = nrm > 1e-9
            if not keep.any(): continue
            Vm = Vm[:, keep] @ sp.diags(1 / nrm[keep])
            Hb = (Vm.conj().T @ (Hs @ Vm)).toarray()
            assert abs(Hb - Hb.conj().T).max() < 1e-10
            ev = np.linalg.eigvalsh(Hb); out.append((mult, chars, ev)); tot += mult * ev.size
        print("  sector nup", nup, "dim", sec.size, "done", flush=True)
    assert tot == 1 << n, tot
    return out
d, beta = -8.359, 1.0; t = time.time()
H = bilayer_H(M, bonds, -1, 1.2, -2, d); print("H built", H.nnz, flush=True)
T1, T2 = gen_T(1, 0), gen_T(0, 1); assert commutes(H, T1) and commutes(H, T2) and commutes(H, SW)
spec = spectrum_half(H, [(T1, 3), (T2, 3), (SW, 2)])
E0 = min(e.min() for _, _, e in spec)
Z = sum(m * np.exp(-beta * (e - E0)).sum() for m, _, e in spec)
Zodd = sum(m * np.exp(-beta * (e - E0)).sum() for m, c, e in spec if c[2] == 1)
en = sum(m * (e * np.exp(-beta * (e - E0))).sum() for m, _, e in spec) / Z / M
print(f"RESULT d={d}: P_odd={Zodd/Z:.6f} e/dimer={en:.6f} E0/M={E0/M:.6f} ({time.time()-t:.0f}s)", flush=True)
Hc = bilayer_H(M, bonds, -1, 1.2, -2, d, swapped_j=crossing); T1t = None
for col in range(L):
    g = gen_T(1, 0, swapcol=col)
    if commutes(Hc, g): T1t = g; break
assert T1t is not None and commutes(Hc, T2) and not commutes(Hc, T1)
spec2 = spectrum_half(Hc, [(T1t, 6), (T2, 3)])
Zc = sum(m * np.exp(-beta * (e - E0)).sum() for m, _, e in spec2)
print(f"RESULT d={d}: W={(1-Zc/Z)/2:.6f} ({time.time()-t:.0f}s)", flush=True)
