# bilayer-nematic-ising

Code and data for the paper

> I. Hen, *Ising transition from a spin nematic to a layer antiferromagnet in a frustrated triangular bilayer* (2026).

The model is the spin-1/2 triangular bilayer with two- and four-spin exchange,
H = d Σ_i S_1i·S_2i + Σ_<ij> [J_par (A+B) + J_x C + J_4 A·B], at J_par = −1, J_x = 1.2, J_4 = −2,
simulated without a sign problem in the rotated Bell basis on each rung. All periodic runs use β = L/3.

## Contents

| Folder | What it holds |
|---|---|
| `sampler/` | `binder_v40.cpp`, the continuous-time quantum Monte Carlo sampler used for all production data. |
| `scaling/` | Runs near the transition (L = 6 to 72), the finite-size-scaling analysis and the scripts for Figs. 3 and 4. |
| `phases/` | Runs at d = −9.6 and d = −7.2 and the script for Fig. 2. |
| `validation/` | Exact 18-spin thermal traces, the comparison of the sampler with them, and the balance tests of the independent PMR directed-worm implementation. |

## Requirements

A C++20 compiler and Python 3 with the packages in `requirements.txt`.

## Sampler

    clang++ -std=c++20 -O3 sampler/binder_v40.cpp -o binder
    ./binder L beta d Jx seed init worms warmup samples attempts split

`init` is 0 (all rungs in one triplet state) or 1 (random triplet states). One line is written per sweep:
`sweep, E, ps, Q, Qk, rho, odd, W, Qc, Tc, TKc, hops, order`, followed by seven worm-estimator columns for each of three
time slices. `E` is the energy per rung, `rho` the singlet density, `odd` the indicator of an odd singlet number (its
mean is P), `W` the three-cut mean of the spatial singlet-parity winding, `Qc` the improved estimator of the squared
quadrupolar moment, and columns `M2*`, `M4*` the second and fourth moments of one component of the layer-antisymmetric
moment (m_D² = 3⟨M2⟩).

Stored run files (`.npy`, `.npz`) hold these columns without the sweep index, one array per chain, keyed or named by seed.

## Reproducing the results

Scaling analysis (critical coupling, exponent, Figs. 3 and 4):

    cd scaling
    python3 analyze.py            # table of W, P and slopes per size, and the fits
    python3 figs.py OUTDIR        # crossing.pdf, exponent.pdf, scaling_numbers.json
    python3 diag.py 72            # per-coupling diagnostics and singlet-density histogram (48, 60 or 72)

The headline fit (W only, L = 12 to 72, no correction term) gives d_c = −8.35821(30), 1/ν = 1.586(10), χ² = 16.8 for
20 degrees of freedom; with the exponent fixed to the Ising, XY and O(3) values χ² = 16.8, 105.3 and 307.8.

- `data/` and `old/`: runs at L ≤ 42 (`run_v40.py` gives the schedule and seeds of `data/`; `old/` holds earlier series
  at the same couplings, keyed by `L,beta,d,Jx`).
- `runs_L48.npz`, `runs_L60.npz`, `runs_L72.npz` with `manifest_L*.csv`: eight chains at the centre coupling and at each
  flank. `launch.py L WORKERS` regenerates them (it expects `./binder` in the working directory).
- `parity_v40.py`, `sample_v40.py`: reweighting, Taylor expansion about d = −8.363, block bootstrap and fits.

Phases (Fig. 2):

    cd phases
    python3 ana.py OUTDIR         # phases.pdf, phase_numbers.json

- `manifest_final.csv` lists the chains used. `runs_first.npz` are the original runs (`launch.py`); `runs_rerun.npz`
  repeats d = −9.6 at L = 60 and 72 with ten times as many worms per sweep (`launch2.py`).
- The original d = −9.6 chains at L = 60 and 72 are kept in `runs_first.npz` but are **not equilibrated** (singlet
  density and energy drift through the run) and are not used.

Validation:

    cd validation
    python3 small_check.py        # sampler against exact 18-spin traces at beta = 1
    cd exact && python3 partb.py  # recomputes the exact traces (full spectrum of the 18-spin torus; several minutes)
    cd ../pmr
    clang++ -std=c++17 -O3 balance.cpp -o balance && ./balance
    clang++ -std=c++17 -O1 test_upmr.cpp -o test_upmr && ./test_upmr

- `small_runs.npz` holds means over blocks of 1000 sweeps of the 18-spin sampler runs.
- `exact/indep.py` also tests the sign criterion (Proposition 1) on random couplings.
- `pmr/` contains the model definition and directed-worm kernel of the independent implementation built on
  [UPMR-QMC](https://github.com/itay-hen/upmr-qmc) (headers under `pmr/upmr/`, unmodified), with its detailed-balance
  and consistency tests. The production driver of that implementation is not included here.

## Licence

MIT (see `LICENSE`). `validation/pmr/upmr/divdiff.hpp` carries its own attribution notice.
