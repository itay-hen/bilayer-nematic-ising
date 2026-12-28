"""Independent checks written from the manuscript equations only (spin-1/2 basis).
A: Proposition 1 (VGP region of Bell/Cartesian basis) on a triangle of dimers, random couplings.
B: L=3 torus, exact P, W, energy at beta=1 from symmetry-resolved full diagonalization.
"""
import numpy as np, scipy.sparse as sp, itertools, sys, time
from collections import deque

# ---------- generic spin-1/2 machinery on n spins (bit i of state = spin i) ----------
def SS(n, i, j):
    N = 1 << n; s = np.arange(N)
    bi = (s >> i) & 1; bj = (s >> j) & 1
    diag = np.where(bi == bj, 0.25, -0.25)
    M = sp.diags(diag).tocsr()
    m = bi != bj
    rows = s[m]; cols = rows ^ ((1 << i) | (1 << j))
    return M + sp.csr_matrix((np.full(rows.size, 0.5), (rows, cols)), shape=(N, N))

def bilayer_H(n_dimers, bonds, Jp, Jx, J4, d, swapped_j=()):
    """spin (layer l, dimer i) -> bit 2*i+l. bonds: list of (i,j). swapped_j: bond indices whose j dimer has layers exchanged."""
    n = 2 * n_dimers; N = 1 << n
    H = sp.csr_matrix((N, N))
    for i in range(n_dimers):
        H = H + d * SS(n, 2 * i, 2 * i + 1)
    for b, (i, j) in enumerate(bonds):
        j1, j2 = (2 * j, 2 * j + 1) if b not in swapped_j else (2 * j + 1, 2 * j)
        A = SS(n, 2 * i, j1); B = SS(n, 2 * i + 1, j2)
        C = SS(n, 2 * i, j2) + SS(n, 2 * i + 1, j1)
        H = H + Jp * (A + B) + Jx * C + J4 * (A @ B)
    return H.tocsr()

# ---------- Part A ----------
def cartesian_basis(n_dimers):
    # per dimer: |s>=(|01>-|10>)/sqrt2, |a>=(sigma^a x I)|s>; bit0 = spin 1, bit1 = spin 2
    s = np.zeros(4, complex); s[0b10] = 1; s[0b01] = -1; s /= np.sqrt(2)   # index = b1 + 2*b2 ; |01> means spin1=0, spin2=1
    sx = np.array([[0, 1], [1, 0]], complex); sy = np.array([[0, -1j], [1j, 0]]); sz = np.diag([1, -1]).astype(complex)
    I2 = np.eye(2)
    cols = [s] + [np.kron(I2, p) @ s for p in (sx, sy, sz)]   # kron(spin2, spin1): spin1 is low bit
    V1 = np.array(cols).T
    V = np.array([[1.0 + 0j]])
    for _ in range(n_dimers):
        V = np.kron(V1, V)
    return V

def is_vgp(Hd, tol=1e-9):
    N = Hd.shape[0]; theta = np.full(N, np.nan)
    for root in range(N):
        if not np.isnan(theta[root]): continue
        theta[root] = 0; dq = deque([root])
        while dq:
            x = dq.popleft()
            for y in np.nonzero(np.abs(Hd[:, x]) > tol)[0]:
                if y == x: continue
                ph = theta[x] + np.angle(-Hd[y, x])
                if np.isnan(theta[y]):
                    theta[y] = ph; dq.append(y)
                elif abs(np.exp(1j * (ph - theta[y])) - 1) > 1e-6:
                    return False
    return True

def partA():
    rng = np.random.default_rng(1)
    tri = [(0, 1), (1, 2), (0, 2)]
    V = cartesian_basis(3)
    assert np.allclose(V.conj().T @ V, np.eye(64))
    bad = 0; n_in = 0; tested = 0
    pts = [(-1, 1.2, -2, -8.359), (1.2, -1, -2, -8.359), (-1, 0.5, -2, -3), (-1, 1.5, -2, 2.0), (-1, 1.0, 0.0, -1), (-1, 1.51, -2, -8), (-1, .49, -2, -8)]
    for k in range(400):
        if k < len(pts): Jp, Jx, J4, d = pts[k]
        else:
            Jp, Jx = rng.uniform(-2, 2, 2); J4 = rng.uniform(-12, 4); d = rng.uniform(-10, 10)
        bound = 4 * min(-abs(Jp + Jx), Jx - Jp)
        if abs(J4 - bound) < 1e-3: continue
        pred = J4 <= bound
        H = bilayer_H(3, tri, Jp, Jx, J4, d).toarray()
        Hd = V.conj().T @ H @ V
        got = is_vgp(Hd)
        tested += 1; n_in += pred
        if got != pred:
            bad += 1; print("MISMATCH", Jp, Jx, J4, d, pred, got)
        if k < len(pts): print("  point", pts[k], "predicted", pred, "graph test", got)
    print(f"Part A: {tested} couplings on the dimer triangle, {n_in} inside region, mismatches {bad}")
    # amplitude table at the test point from a single bond
    V2 = cartesian_basis(2)
    H2 = V2.conj().T @ bilayer_H(2, [(0, 1)], -1, 1.2, -2, -8.359).toarray() @ V2
    idx = lambda a, b: a + 4 * b
    print("  |ss<->xx|, |sx<->xs|, |xx<->yy|, |xy<->yx| =", *[round(abs(H2[idx(*p), idx(*q)]), 6) for p, q in [((0, 0), (1, 1)), ((0, 1), (1, 0)), ((1, 1), (2, 2)), ((1, 2), (2, 1))]])
    print("  diag ss, xx, xy, sx (minus rung):", *[round((H2[idx(*p), idx(*p)]).real - (-8.359) * sum(0.25 if c else -0.75 for c in p), 6) for p in [(0, 0), (1, 1), (1, 2), (0, 1)]])

# ---------- Part B ----------
L = 3; M = L * L; n = 2 * M
def did(x, y): return (x % L) + L * (y % L)
bonds = []; crossing = set()
for x in range(L):
    for y in range(L):
        for dx, dy in ((1, 0), (0, 1), (1, 1)):
            if dx and x == L - 1: crossing.add(len(bonds))
            bonds.append((did(x, y), did(x + dx, y + dy)))
assert len(bonds) == 27 and len(set(map(frozenset, bonds))) == 27

def bitperm(spinmap):
    """state permutation induced by spin relabeling spinmap[old]=new"""
    s = np.arange(1 << n); out = np.zeros_like(s)
    for o, nw in enumerate(spinmap):
        out |= ((s >> o) & 1) << nw
    return out

def gen_T(dx, dy, swapcol=None):
    m = [0] * n
    for x in range(L):
        for y in range(L):
            for l in range(2):
                ll = l ^ 1 if (swapcol is not None and x == swapcol) else l
                m[2 * did(x, y) + l] = 2 * did(x + dx, y + dy) + ll
    return bitperm(m)
SW = bitperm([i ^ 1 for i in range(n)])

def commutes(H, perm):
    Pm = sp.csr_matrix((np.ones(perm.size), (perm, np.arange(perm.size))), shape=H.shape)
    return abs(Pm @ H - H @ Pm).max() < 1e-12

def group(gens):
    """abelian group generated by (perm, order); returns list of (perm, exponents)"""
    els = [(np.arange(1 << n), ())]
    for g, o in gens:
        new = []
        for p, e in els:
            q = p
            for k in range(o):
                new.append((q, e + (k,)))
                q = g[q]
            assert np.array_equal(q, p), "wrong order"
        els = new
    return els

def spectrum(H, gens):
    """all eigenvalues with labels (chars); gens list of (perm, order)"""
    els = group(gens); orders = [o for _, o in gens]
    s_all = np.arange(1 << n)
    pop = np.zeros(1 << n, int)
    for i in range(n): pop += (s_all >> i) & 1
    imgs = np.array([p for p, _ in els])            # |G| x N
    rep = imgs.min(axis=0)
    out = []
    for nup in range(n + 1):
        sec = np.nonzero(pop == nup)[0]
        loc = -np.ones(1 << n, int); loc[sec] = np.arange(sec.size)
        Hs = H[sec][:, sec]
        reps = sec[rep[sec] == sec]
        for chars in itertools.product(*[range(o) for o in orders]):
            ph = np.array([np.exp(-2j * np.pi * sum(c * e / o for c, e, o in zip(chars, ex, orders))) for _, ex in els])
            rows = loc[imgs[:, reps]].ravel()                       # image g r
            cols = np.tile(np.arange(reps.size), len(els))
            vals = np.repeat(ph, reps.size)
            Vm = sp.csr_matrix((vals, (rows, cols)), shape=(sec.size, reps.size))   # duplicates summed
            nrm = np.sqrt(np.asarray(abs(Vm).power(2).sum(axis=0)).ravel())
            keep = nrm > 1e-9
            if not keep.any(): continue
            Vm = Vm[:, keep] @ sp.diags(1 / nrm[keep])
            Hb = (Vm.conj().T @ (Hs @ Vm)).toarray()
            assert abs(Hb - Hb.conj().T).max() < 1e-10
            ev = np.linalg.eigvalsh(Hb)
            out.append((nup, chars, ev))
    tot = sum(e.size for _, _, e in out)
    assert tot == 1 << n, tot
    return out

def partB(d, beta=1.0):
    t = time.time()
    Jp, Jx, J4 = -1, 1.2, -2
    H = bilayer_H(M, bonds, Jp, Jx, J4, d)
    T1, T2 = gen_T(1, 0), gen_T(0, 1)
    assert commutes(H, T1) and commutes(H, T2) and commutes(H, SW)
    spec = spectrum(H, [(T1, 3), (T2, 3), (SW, 2)])
    allE = np.concatenate([e for _, _, e in spec]); E0 = allE.min()
    Z = np.exp(-beta * (allE - E0)).sum()
    Zodd = sum(np.exp(-beta * (e - E0)).sum() for _, c, e in spec if c[2] == 1)
    en = (allE * np.exp(-beta * (allE - E0))).sum() / Z / M
    # cut-twisted trace
    Hc = bilayer_H(M, bonds, Jp, Jx, J4, d, swapped_j=crossing)
    T1t = None
    for col in range(L):
        g = gen_T(1, 0, swapcol=col)
        if commutes(Hc, g): T1t = g; break
    assert T1t is not None and commutes(Hc, T2) and not commutes(Hc, T1)
    spec2 = spectrum(Hc, [(T1t, 6), (T2, 3)])
    E2 = np.concatenate([e for _, _, e in spec2])
    Zc = np.exp(-beta * (E2 - E0)).sum()
    print(f"Part B d={d}: P_odd={Zodd / Z:.6f}  W={(1 - Zc / Z) / 2:.6f}  e/dimer={en:.6f}  E0/M={E0 / M:.6f}  ({time.time() - t:.0f}s)")

if __name__ == "__main__":
    partA()
    partB(-8.359)
    partB(-8.600)
