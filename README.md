# Code and machine-checked proofs for *Beyond the Relative Convex Hull*

This repository holds the computations and the Lean sources behind

> Dau The Phiet and Phan Thanh An,
> *Beyond the Relative Convex Hull: Diffraction Arrivals and the Hidden Part of a Crack*,
> [arXiv:2612.15098](https://arxiv.org/abs/2612.15098).

Everything the paper reports as computed is produced by the scripts here, and
everything it reports as machine-checked is in `lean/`.

## Requirements

Python 3 with `numpy` and `scipy`; the two figure scripts also use
`matplotlib`. No other dependency. The Lean part needs Lean 4.23.0 and no
library beyond the Lean core — in particular, no mathlib.

## Layout

| path | contents |
|---|---|
| `*.py` | the pipeline: forward solver, arrival spectrum, branch separation, reconstruction, experiments |
| `data/` | the configurations and the precomputed fields the experiments read |
| `lean/` | `CrackLemmas.lean`, the machine-checked finite claims |

The entry points worth knowing:

- `crack_spiral.py`, `make_crack_spiral.py`, `make_crack_blind.py` — the two
  test cracks: the spiral with buried vertices, and the pair sharing a
  relative convex hull.
- `solver_dijkstra.py`, `sectors_exact.py`, `sectors_fast.py` — admissible
  distance and the diffractive sectors.
- `diffraction.py`, `branches.py` — the arrival spectrum and its branches.
- `reconstruct.py` — the reconstruction of Section 5.2.
- `rigid1_candidates.py` … `rigid5_perturb.py` — the framework step, from
  candidate enumeration to the perturbation study.
- `wave_*.py`, `exp_wave_*.py`, `fit_orders.py` — the scattering computation
  of Section 5.3 and the fit of the orders.

## Reproducing what the paper states

**Table 1, the noise study.**

```
python3 make_table_noise.py
```

Twelve realizations at each of four noise levels, in three regimes. The first
block, with the branch labels supplied, is the table printed in the paper:

```
   sigma    exact%    pin max%    bur med%    bur max%       ok
  0.0005    100.0%       0.148       0.021       0.124    12/12
  0.0010    100.0%       0.296       0.042       0.248    12/12
  0.0020     91.7%       0.593       0.083       0.494    12/12
  0.0050     83.3%       1.484       0.608      57.377     6/12
```

The third block repeats it with the free-chord test disabled, which is the
sentence about the threshold dropping to sigma = 0.002.

**Condition (b) and the stability constant.**

```
python3 rigid4_closure.py
```

ends with the rank of the Jacobian of the record equations and its singular
values:

```
equations of condition (b): 6   (G-F, G-H, G-D, H-E, H-G, H-F)
   r = 6 > 2k = 4
   singular values 2.1934  1.2048  1.0128  0.8437
   rank 4, so condition (b) holds with margin 0.8437
```

The last number is the sigma_min of the Lipschitz bound in Section 4.4.

**The index-perturbation study.**

```
python3 flip_study.py
```

Forty-two perturbations of the integer labels, classified against the
unperturbed run. Slow: each perturbation runs the reconstruction and the
candidate enumeration under a time limit.

**The figures.**

```
python3 fig_hull_blindness.py
python3 fig_wave_grading.py
```

## The Lean part

`lean/CrackLemmas.lean` contains 22 theorems: the arithmetic of the
non-diffractive condition, the sector and vertex counts, the label condition
that excludes the reversed record, and the finite case analysis that certifies
the reconstruction at the test configuration.

```
lean -DmaxRecDepth=10000 CrackLemmas.lean         type-check everything
lean -DmaxRecDepth=10000 --run CrackLemmas.lean   also print the counts
```

Nothing trusts the compiler. The computational theorems use `decide +kernel`,
never `native_decide`, so the Lean kernel does the reduction itself; the file
contains no `sorry`. `#print axioms` reports nothing beyond `propext` and
`Quot.sound`, and the computational theorems depend on no axiom at all.

What the Lean file does **not** certify, and the paper says so: three bounds
that the case analysis takes from the data — the number of records realizable
between two placed positions, the largest number of records sharing one
length, and the largest number a new point can realize to placed positions —
are measured rather than proved, the record lengths being sums of square roots.

## Licence

MIT, see `LICENSE`.
