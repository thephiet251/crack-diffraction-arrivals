# Code for *Beyond the Relative Convex Hull*

This repository holds the computations behind

> Dau The Phiet and Phan Thanh An,
> *Beyond the Relative Convex Hull: Diffraction Arrivals and the Hidden Part of a Crack*,
> [arXiv:2612.15098](https://arxiv.org/abs/2612.15098).

The paper was rewritten after its first arXiv version. **Section, table and
figure numbers in this file refer to the revised manuscript.** What belongs only
to version 1 is kept and listed at the end.

## Requirements

Python 3 with `numpy`, `scipy` and `matplotlib`. The scripts in `independent/`
that enumerate placements need a C compiler. Run each script from its own
directory.

## The computations of the revised manuscript

**Section 6.1, blindness of the first arrival** (top directory and `independent/`)

| script | what it gives |
|---|---|
| `independent/check_distances.py` | the 496 equal first arrivals and pivot counts, the hull area, the depth of E and F |
| `independent/check_blindness_and_paths.py` | the two areas, the singular values and condition numbers of the Jacobians |
| `check_hull_coefficient.py` | the ratio 1.12 of Keller's coefficients at D |
| `fig_hull_blindness.py` | Figure 1 |

**Section 6.2, reconstruction from the signal** (`signal/`)

| script | what it gives |
|---|---|
| `recon.py` | the signal of a crack as a list of (P, P', c, n); a module |
| `front.py` | the advancing front and the final comparison on C_N and C_E, and on a third spiral, C_R, that is not in the paper |
| `random_reconstructions.py SEED SECONDS rnd 8` | the same on random arcs; `amb 9` in place of `rnd 8` takes the arcs of `ambiguous_arcs.txt` |
| `forests.py SEED SECONDS` | rank of the visible lengths on random forests |
| `propagation_of_errors.py` | margins of the two cracks, errors against the bounds of Proposition 4.6 |
| `with_reflections.py` | the front when a leg may reflect once; it does **not** find the crack, as the paper says |
| `fig_tri.py` | Figure 2 |

**Section 6.3, a crack that its shortest arrivals do not determine** (`signal/`)

| script | what it gives |
|---|---|
| `ambiguous_cracks.py` | the seven last legs of C_N, the rank of J, the deformation and the comparison of the data |
| `ambiguous_cracks.py SEED SECONDS` | the rank of J on random arcs |
| `check_stratum.py` | evidence that C_N lies in a stratum, twenty displacements at each of two sizes; and that the data change like \|Jw\| under a displacement w |
| `visible_pairs.py` | rank with all visible pairs, on C_N and on the arcs of `ambiguous_arcs.txt` |
| `propagation_of_errors.py` | the count of branches at three turns, 29 and 24 in common |
| `fig_ambiguous_arc.py` | Figure 3 |

**Section 6.4, arrivals from a wave computation**

| script | what it gives |
|---|---|
| `signal/twoslit.py` | solver for two sound-hard slits; run alone, a self-check |
| `signal/check_accuracy.py` | refinement and reciprocity at k = 60 and 250 |
| `signal/sweep.py` | the field for 24 <= k <= 260, some minutes; writes `u4.npy`, which is included |
| `signal/measure.py` | Table 1, and the position of the hidden tip B |
| `signal/check_close_arrivals.py` | the arrival C,B,C, which Table 1 leaves out, separated from its two neighbours; C,A,D fitted with the reflected arrival that follows it |
| `signal/fig_two.py` | Figure 4 |
| `fig_wave_grading.py`, `fit_orders.py` | Figure 5 and the four fitted orders on one hard slit |
| `independent/fit_third_order.py` | the order of the two arrivals with three turns on one hard slit |
| `fit_grazing_soft.py` | the order 5/2 on one soft slit |
| `exp_wave_slit_hard.py`, `exp_wave_slit_soft.py` | the fields these fits read, in `data/` |

`measure.py` prints seven arrivals and Table 1 has six. The seventh, C,B,C, has
two neighbours closer than the windows of the table can separate, and its ratio
oscillates between 0.90 and 1.11 there; `check_close_arrivals.py` treats it.

The runs with a time limit (`SEED SECONDS`) stop by the clock, so their counts
depend on the machine. The rank statistics of J in the paper are seeds 11 and
12, 480 seconds each. All of these are samples, not proofs.

## A second implementation

`independent/solver.py` computes the admissible distances from the definitions
and shares no code with the top directory; `signal/` is built on a copy of it.
`independent/check_distances.py` compares it with `data/data_E.npz`, computed by
the first implementation.

## Version 1 of the paper

Version 1 reconstructed the crack from the shortest arrivals alone, and the
revised manuscript replaces that part. The following belong to version 1 only:

- in the top directory, `reconstruct.py`, `rigid1_candidates.py` to
  `rigid5_perturb.py`, `make_table_noise.py`, `exp_noise*.py`, `flip_study.py`,
  `check_records.py`, `check_separation.py`;
- in `independent/`, `rigidity.py` with `enumerate.c`
  (`gcc -O3 enumerate.c -o enumerate -lm`), `compatible.py`, `random_cracks.py`,
  `perturbation_table.py`, `check_nonrigid_spiral.py`, `misread_orders.py`,
  `check_last_pivot_arcs.py`, `check_joining_and_deadend.py`,
  `check_separation_random.py`;
- `lean/`, described next.

### The Lean part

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

What the Lean file does **not** certify: three bounds
that the case analysis takes from the data — the number of records realizable
between two placed positions, the largest number of records sharing one
length, and the largest number a new point can realize to placed positions —
are measured rather than proved, the record lengths being sums of square roots.

The revised manuscript does not rely on the Lean file.

## Licence

MIT, see `LICENSE`.
