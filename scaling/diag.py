import sys, csv, numpy as np
L = int(sys.argv[1])
rows = list(csv.DictReader(open(f'manifest_L{L}.csv')))
cols = {'E': 1, 'rho': 5, 'P': 6, 'W': 7}
by = {}
Z = np.load(f'runs_L{L}.npz')
for r in rows:
    a = Z[r['seed']][:, [0, 4, 5, 6]].astype(float)
    by.setdefault(float(r['Jd']), []).append((int(r['init']), a))

def tau(x):
    x = x - x.mean(); v = x.var()
    if v == 0: return 0.5
    t = 0.5
    for k in range(1, len(x) // 4):
        c = (x[:-k] * x[k:]).mean() / v
        t += c
        if k > 6 * t: break
    return t

for d in sorted(by):
    ch = by[d]
    print(f"\nL={L} d={d}  chains={len(ch)} sweeps={[len(a) for _, a in ch][0]}")
    for j, n in enumerate(['E', 'rho', 'P', 'W']):
        m = np.array([a[:, j].mean() for _, a in ch])
        h1 = np.mean([a[:len(a)//2, j].mean() for _, a in ch]); h2 = np.mean([a[len(a)//2:, j].mean() for _, a in ch])
        i0 = m[[i == 0 for i, _ in ch]]; i1 = m[[i == 1 for i, _ in ch]]
        se = m.std(ddof=1) / np.sqrt(len(m))
        di = i0.mean() - i1.mean(); sdi = np.sqrt(i0.var(ddof=1)/len(i0) + i1.var(ddof=1)/len(i1))
        t = np.mean([tau(a[:, j]) for _, a in ch])
        print(f"  {n:4s} {m.mean():.6f} +- {se:.6f}  tau={t:5.1f}  half1-half2={h1-h2:+.5f} ({(h1-h2)/se/np.sqrt(2):+.1f})  init0-init1={di:+.5f} ({di/sdi:+.1f})")
    r = np.concatenate([a[:, 1] for _, a in ch])
    z = (r - r.mean()) / r.std()
    h, e = np.histogram(r, bins=25)
    # bimodality: count interior local minima deeper than 3 sigma poisson
    pk = [i for i in range(1, 24) if h[i] < h[:i].max() - 3*np.sqrt(h[:i].max()) and h[i] < h[i+1:].max() - 3*np.sqrt(h[i+1:].max())]
    print(f"  rho hist: sd={r.std():.6f} skew={np.mean(z**3):+.3f} exkurt={np.mean(z**4)-3:+.3f} dips={len(pk)}  N*var={L*L*r.var():.5f}")
    print("   ", ' '.join(str(x) for x in h))
