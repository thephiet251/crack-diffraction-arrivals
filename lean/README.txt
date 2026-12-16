LEAN CERTIFICATION OF THE FINITE CLAIMS
=======================================

CrackLemmas.lean holds machine-checked proofs of the arithmetic and the finite
combinatorics that the paper rests on.  It needs no library: Lean 4 core only.

    lean -DmaxRecDepth=10000 CrackLemmas.lean         type-check everything
    lean -DmaxRecDepth=10000 --run CrackLemmas.lean   also print the counts

Tested with Lean 4.23.0.  Nothing trusts the compiler: the computational
theorems use "decide +kernel", not "native_decide", so the Lean kernel checks
them.  #print axioms reports, for all twenty-two theorems, nothing beyond
propext and Quot.sound, and the computational ones depend on no axiom at all.

WHAT IS PROVED

  nondiffractive_triple     The claim behind the lemma on which vertices can
                            be wholly non-diffractive.  A junction of degree k
                            all of whose sectors have angle pi/N_i needs
                            sum 1/N_i = 2; for k = 3 the only solution, with
                            the integers in order, is (1,2,2), the angles
                            pi, pi/2, pi/2.  The paper first said this needs
                            k >= 4, which was wrong, and this is the proof of
                            the corrected statement.
  nondiffractive_quad       (2,2,2,2) solves the k = 4 case: the right-angle
                            cross.
  nondiffractive_pair       A junction of degree two cannot have both of its
                            sectors non-diffractive: 1/a + 1/b = 2 forces
                            a = b = 1, two straight angles, which is not a
                            vertex.  NOTE this is NOT the first half of the
                            paper's lemma, which says every tip and every
                            degree-two junction CARRIES a diffractive sector
                            and is proved geometrically, from theta > pi; it
                            is the arithmetic statement adjacent to it.
  sector_count              2c + 2(N - 2c) = 2N - 2c.
  vertex_count_from_data    and the count inverts: N = S/2 + c.
  spiral_sector_count       the instance for the spiral: 14 sectors.
  label_excludes_reverse    the line the paper was missing in Section 4.1:
                            mV = mP + 1 and mP = mV + 1 + j are incompatible,
                            which removes the second alternative of the
                            trichotomy.
  records_touching          a placement scoring at least rho, with at most
                            rho_0 records between placed positions, has at
                            least rho - rho_0 touching a buried point.
  spiral_overdetermined     on the spiral r = 6 > 4 = 2k.
  closure_cases             with rho = 7, pp <= 1 and t <= 2, one new point
                            carries at least two records to placed positions,
                            so it is one of the enumerated candidates.
  closure_leftover          the case the enumeration leaves out would need
                            sX >= 4;
  closure_leftover_empty    and the measured bound is 3, so it is empty.
  blind_counts              the two cracks of the blindness experiment carry
                            6 and 10 points of Chat_d, so their spectra differ
                            at every receiver pair by cardinality alone.
  count_orderings           720 orderings carry the right degree sequence.
  count_simple              exactly 64 are free of self-crossings.  The
                            vertices carry four decimals, so scaling by 10^4
                            makes every coordinate an integer and every
                            orientation test an exact integer determinant:
                            this replaces the floating-point test with a
                            tolerance of 1e-9 that the Python enumeration
                            used.
  truth_is_simple           the true ordering is among them.
  orderings_perm            every ordering is a permutation of the eight
                            vertices;
  orderings_pinned          every one is pinned at the two tips, which is what
                            keeps an ordering and its reverse from both being
                            counted;
  simpleOrderings_distinct  and the 64 survivors are pairwise distinct, so 64
                            is a count of cracks and not of labellings.

  triples_count,            Assumption "collinear" for C_E, exactly: all 56
  no_three_collinear,       orientation determinants are nonzero, and the sine
  collinear_margin          at the first vertex of every triple is at least
                            508/10000.  The exact minimum is 0.0508873..., so
                            the 0.051 the paper reports is the rounded truth.
                            This matters for count_simple: the crossing test
                            only detects PROPER crossings, so it certifies
                            simplicity of the path only because no three
                            vertices are collinear, which is now certified too.

WHAT IS STILL ASSUMED INSIDE THE ENUMERATION

That the degree sequence 1,2,2,2,2,2,2,1 together with disjointness forces a
single path with endpoints A and H.  That step is a graph-theoretic fact (a
forest of maximum degree two is a disjoint union of paths, and two vertices of
degree one make one path), and formalizing it needs a graph library.  The Lean
file takes it as given and enumerates the orderings of a path with those two
ends pinned; the 720 is a count of those.

WHY THE INTEGER SCALING IS EXACT AND NOT AN APPROXIMATION

crack_spiral.py stores the eight vertices rounded to four decimals, and every
experiment in the paper loads them from there, so the crack actually used IS
the four-decimal one.  (make_crack_spiral.py also writes the unrounded doubles
to crack_spiral.npy; nothing reads that file.)  Scaling by 10^4 therefore
loses nothing: the integers are the vertices, not a rounding of them.

CROSS-CHECK AGAINST THE PYTHON

The 64 orderings were dumped from both and compared element by element: the
two sets are identical.  So the tolerance in the Python orientation test was
harmless here, and that is now certified rather than assumed.

WHAT IS NOT PROVED, AND WHY NOT

The geometric statements are absent: the blindness theorem, the remark that a
minimizer never pivots at a sector of angle at most pi, the edge proposition,
and the stability of the rigidity assumption.  They quantify over curves,
sectors and visibility arcs in the plane, and stating them needs a library of
plane geometry and of the geodesic structure of a slit domain.  mathlib has
neither the slit domain nor minimizing trajectories in it, and its cache is
not reachable from the machine this was built on, so there was no way to make
a start on them here.  What is above is the part that could be made certain;
the rest rests on the proofs in the paper and on the numerics.
