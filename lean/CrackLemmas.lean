/-
  Machine-checked kernel of the combinatorial claims in the crack-diffraction
  paper.  No dependency beyond Lean 4 core: every proof below uses only
  `Nat.mul_le_mul`, `omega` and `decide`.  Nothing here trusts the compiler:
  every theorem below is checked by the Lean kernel, and `#print axioms` shows
  that none depends on more than `propext` and `Quot.sound`.

  What is proved here is the arithmetic and the finite combinatorics that the
  paper's statements rest on.  The geometric statements -- the blindness
  theorem, the pivot remark, the edge proposition, the stability proposition --
  are not here: they quantify over curves and sectors in the plane, which
  cannot be stated without a library of plane geometry.

    lean -DmaxRecDepth=10000 CrackLemmas.lean      type-checks everything
    lean -DmaxRecDepth=10000 --run CrackLemmas.lean  also runs the counts
-/

namespace Crack

/-! ## 1.  Which junctions can be wholly non-diffractive

A sector of angle `π/N` is non-diffractive.  A junction of degree `k` all of
whose sectors are non-diffractive has angles `π/N₁, …, π/N_k` adding up to
`2π`, that is `∑ 1/Nᵢ = 2`.  Cleared of denominators this reads, for `k = 3`,
`b*c + a*c + a*b = 2*(a*b*c)`.

The paper first claimed this needs `k ≥ 4`.  It does not. -/

/-- With the three integers taken in order, the only solution is `(1,2,2)`,
the angles `π, π/2, π/2`: a straight line through the vertex with a
perpendicular segment attached. -/
theorem nondiffractive_triple
    (a b c : Nat) (ha : 1 ≤ a) (hab : a ≤ b) (hbc : b ≤ c)
    (h : b * c + a * c + a * b = 2 * (a * b * c)) :
    a = 1 ∧ b = 2 ∧ c = 2 := by
  have hb : 1 ≤ b := Nat.le_trans ha hab
  have hc : 1 ≤ c := Nat.le_trans hb hbc
  have hbc_pos : 0 < b * c := Nat.mul_pos hb hc
  have hassoc : a * b * c = a * (b * c) := Nat.mul_assoc a b c
  -- `a = 1`: with `a ≥ 2` the left side is at most `3*(b*c)` and the right
  -- side at least `4*(b*c)`
  have ha1 : a = 1 := by
    rcases Nat.lt_or_ge a 2 with hlt | hge
    · omega
    · exfalso
      have e1 : a * c ≤ b * c := Nat.mul_le_mul hab (Nat.le_refl c)
      have e2 : a * b ≤ b * c := Nat.mul_le_mul hab hbc
      have e3 : 2 * (b * c) ≤ a * (b * c) :=
        Nat.mul_le_mul hge (Nat.le_refl (b * c))
      omega
  subst ha1
  simp only [Nat.one_mul] at h
  -- now `b + c = b * c`
  have h2 : b + c = b * c := by omega
  have hb2 : 2 ≤ b := by
    rcases Nat.lt_or_ge b 2 with hlt | hge
    · exfalso
      have hb1 : b = 1 := by omega
      subst hb1
      simp only [Nat.one_mul] at h2
      omega
    · exact hge
  have hble : b ≤ 2 := by
    rcases Nat.lt_or_ge b 3 with hlt | hge
    · omega
    · exfalso
      have : 3 * c ≤ b * c := Nat.mul_le_mul hge (Nat.le_refl c)
      omega
  have hb' : b = 2 := by omega
  subst hb'
  have : c = 2 := by omega
  exact ⟨rfl, rfl, this⟩

/-- Four right angles are a solution for `k = 4`: `∑ 1/2 = 2`. -/
theorem nondiffractive_quad :
    2 * 2 * 2 + 2 * 2 * 2 + 2 * 2 * 2 + 2 * 2 * 2 = 2 * (2 * 2 * 2 * 2) := by
  decide

/-- A junction of degree two cannot have both sectors non-diffractive:
`1/a + 1/b = 2` forces `a = b = 1`, two straight angles, which is not a
vertex.  This is the first half of the lemma in the paper. -/
theorem nondiffractive_pair
    (a b : Nat) (ha : 1 ≤ a) (hb : 1 ≤ b) (h : b + a = 2 * (a * b)) :
    a = 1 ∧ b = 1 := by
  have hab_pos : 0 < a * b := Nat.mul_pos ha hb
  have ha1 : a = 1 := by
    rcases Nat.lt_or_ge a 2 with hlt | hge
    · omega
    · exfalso
      have h2b : 2 * b ≤ a * b := Nat.mul_le_mul hge (Nat.le_refl b)
      have hbx : 1 * b ≤ a * b := Nat.mul_le_mul ha (Nat.le_refl b)
      have hax : a * 1 ≤ a * b := Nat.mul_le_mul (Nat.le_refl a) hb
      simp only [Nat.one_mul, Nat.mul_one] at hbx hax
      omega
  subst ha1
  simp only [Nat.one_mul] at h
  exact ⟨rfl, by omega⟩

/-! ## 2.  The vertex count

`c` disjoint arcs on `N` vertices have `2c` tips, each carrying one sector,
and `N - 2c` junctions of degree two, each carrying two. -/

theorem sector_count (N c : Nat) (h : 2 * c ≤ N) :
    2 * c + 2 * (N - 2 * c) = 2 * N - 2 * c := by omega

/-- and the count inverts, which is the lemma that reads `N` off the data. -/
theorem vertex_count_from_data (N c S : Nat) (h : 2 * c ≤ N)
    (hS : S = 2 * N - 2 * c) : N = S / 2 + c := by omega

/-! ## 3.  The label condition excludes the reversed alternative

On an arc carrying a record the labels satisfy `mV = mP + 1`.  Were `V` a
pivot of the minimizer to `P`, the restriction lemma would give
`mP = mV + 1 + j`, with `j` the number of pivots after `V`.  The two are
incompatible, which is the line the paper was missing. -/

theorem label_excludes_reverse (mV mP j : Nat)
    (hrec : mV = mP + 1) (hrev : mP = mV + 1 + j) : False := by omega

/-! ## 4.  The counting behind the rigidity assumption

A placement scores `pinned + touching`, `pinned` counting the records it
realizes between two already placed positions.  Off the exceptional set
`pinned ≤ ρ₀`, so a placement scoring at least `ρ` has `touching ≥ ρ - ρ₀`. -/

theorem records_touching (rho rho0 pinned touching : Nat)
    (hp : pinned ≤ rho0) (h : rho ≤ pinned + touching) :
    rho - rho0 ≤ touching := by omega

/-- On the spiral `ρ = 7`, `ρ₀ = 1` and `k = 2`, so the system a competitor
would have to satisfy is over-determined: `r = 6 > 4 = 2k`. -/
theorem spiral_overdetermined : 7 - 1 = 6 ∧ 2 * 2 < 7 - 1 := by decide

/-! ## 5.  The two cracks of the blindness experiment

`C_A` is an open polyline on four vertices, two tips and two junctions.
`C_B` prolongs it by two segments: the former tip becomes a junction, and a
junction and a tip are added.  Every sector of either is diffractive, so the
two spectra are families of that many entries and cannot agree. -/

def sectorsOfDegrees (degs : List Nat) : Nat :=
  degs.foldl (fun acc d => acc + (if d = 1 then 1 else d)) 0

theorem blind_counts :
    sectorsOfDegrees [1, 2, 2, 1] = 6 ∧
    sectorsOfDegrees [1, 2, 2, 2, 2, 1] = 10 ∧
    sectorsOfDegrees [1, 2, 2, 1] ≠ sectorsOfDegrees [1, 2, 2, 2, 2, 1] := by
  decide

/-- The concrete instance for the spiral: eight vertices, one arc, so two tips
and six junctions of degree two, giving fourteen sectors. -/
theorem spiral_sector_count :
    sectorsOfDegrees [1, 2, 2, 2, 2, 2, 2, 1] = 14 ∧ 14 = 2 * 8 - 2 * 1 := by
  decide

/-! ## 4a.  The case analysis that closes the rigidity enumeration

A placement scores `pp + t + sX + sY`: records between two placed positions,
records between the two new points, and records from each new point to a
placed position.  The data bounds the first two by `1` and `2`. -/

/-- With `ρ = 7`, at least one new point carries two records to placed
positions, so it is one of the enumerated candidates. -/
theorem closure_cases (pp t sX sY : Nat)
    (hpp : pp ≤ 1) (ht : t ≤ 2) (hscore : 7 ≤ pp + t + sX + sY) :
    2 ≤ sX ∨ 2 ≤ sY := by omega

/-- In the case the enumeration leaves out, where the second new point carries
no record at all to a placed position, the first would have to carry four.
The bound computed over the candidates is three, so the case is empty. -/
theorem closure_leftover (pp t sX : Nat)
    (hpp : pp ≤ 1) (ht : t ≤ 2) (hscore : 7 ≤ pp + t + sX) :
    4 ≤ sX := by omega

theorem closure_leftover_empty (sX : Nat) (hmeasured : sX ≤ 3) :
    ¬ (4 ≤ sX) := by omega

end Crack

/-! ## 6.  The spiral, in exact integer arithmetic

The vertices of `C_E` carry four decimals, so scaling by `10^4` makes every
coordinate an integer and every orientation test an exact integer determinant.
This replaces the floating-point test with a tolerance that the enumeration in
the paper used. -/

namespace Spiral

abbrev Pt := Int × Int

/-- The eight vertices of `C_E`, scaled by `10^4`. -/
def V : List Pt :=
  [ (4408, 2542), (54245, 9380), (55409, 55498), (8290, 50437),
    (4138, 12576), (39068, 15297), (44547, 40183), (12051, 41745) ]

def get (i : Nat) : Pt := V.getD i (0, 0)

/-- Twice the signed area of the triangle `a b c`, exactly. -/
def orient (a b c : Pt) : Int :=
  (b.1 - a.1) * (c.2 - a.2) - (b.2 - a.2) * (c.1 - a.1)

/-- Two segments sharing no endpoint cross properly. -/
def crosses (p1 p2 p3 p4 : Pt) : Bool :=
  let d1 := orient p3 p4 p1
  let d2 := orient p3 p4 p2
  let d3 := orient p1 p2 p3
  let d4 := orient p1 p2 p4
  (decide (d1 > 0) && decide (d2 < 0) || decide (d1 < 0) && decide (d2 > 0)) &&
  (decide (d3 > 0) && decide (d4 < 0) || decide (d3 < 0) && decide (d4 > 0))

/-- An ordering of the eight vertices is simple when no two of its
non-adjacent segments cross. -/
def simple (o : List Nat) : Bool :=
  let n := o.length
  (List.range (n - 1)).all fun a =>
    (List.range (n - 1)).all fun b =>
      if b ≥ a + 2 then
        !crosses (get (o.getD a 0)) (get (o.getD (a + 1) 0))
                 (get (o.getD b 0)) (get (o.getD (b + 1) 0))
      else true

/-- Permutations, by insertion, so that the recursion is structural. -/
def insertEverywhere (x : Nat) : List Nat → List (List Nat)
  | [] => [[x]]
  | y :: ys => (x :: y :: ys) :: (insertEverywhere x ys).map (y :: ·)

def permsOf : List Nat → List (List Nat)
  | [] => [[]]
  | x :: xs => (permsOf xs).flatMap (insertEverywhere x)

/-- The degree sequence read off the branch count makes the crack a single
path with endpoints `A` and `H`; fixing their order kills the reversal, and
the six middle vertices are permuted freely. -/
def orderings : List (List Nat) :=
  (permsOf [1, 2, 3, 4, 5, 6]).map fun p => 0 :: (p ++ [7])

def simpleOrderings : List (List Nat) := orderings.filter simple

/-- `6! = 720` orderings carry the right degrees. -/
theorem count_orderings : orderings.length = 720 := by decide +kernel

/-- Exactly `64` of them are free of self-crossings, by exact integer
arithmetic and not by a floating-point test with a tolerance. -/
theorem count_simple : simpleOrderings.length = 64 := by decide +kernel

/-- and the true ordering is one of them. -/
theorem truth_is_simple : simple [0, 1, 2, 3, 4, 5, 6, 7] = true := by
  decide +kernel

/-! The enumeration is complete and carries no duplicate: every ordering is a
permutation of the eight vertices, pinned at `A` and `H` so that an ordering
and its reverse are not both present, and the survivors are pairwise
distinct. -/

def isPerm8 (o : List Nat) : Bool :=
  o.length == 8 && (List.range 8).all fun v => o.count v == 1

def allDistinct (l : List (List Nat)) : Bool :=
  (List.range l.length).all fun i =>
    (List.range l.length).all fun j =>
      if i < j then l.getD i [] != l.getD j [] else true

/-- Each ordering is a permutation of the eight vertices. -/
theorem orderings_perm : orderings.all isPerm8 = true := by decide +kernel

/-- Each is pinned at the two tips, which is what removes the reversal. -/
theorem orderings_pinned :
    orderings.all (fun o => o.getD 0 1 == 0 && o.getD 7 0 == 7) = true := by
  decide +kernel

/-- The survivors are pairwise distinct, so `64` is a count of cracks. -/
theorem simpleOrderings_distinct : allDistinct simpleOrderings = true := by
  decide +kernel

/-! ## 7.  Assumption "collinear", exactly

The enumeration above tests only for a proper crossing, so it certifies
simplicity of the path only when no two non-adjacent segments can overlap or
meet at a point without crossing.  For this vertex set both are excluded by
Assumption "collinear", that no three vertices are collinear, and that
assumption is itself a finite statement about the integers: every orientation
determinant is nonzero.  The paper reports the smallest sine over the fifty-six
triples as a floating-point number; here is the exact version. -/

def d2 (a b : Pt) : Int := (b.1 - a.1) * (b.1 - a.1) + (b.2 - a.2) * (b.2 - a.2)

def triples : List (Nat × Nat × Nat) :=
  (List.range 8).flatMap fun i =>
    (List.range 8).flatMap fun j =>
      (List.range 8).filterMap fun k =>
        if i < j && j < k then some (i, j, k) else none

theorem triples_count : triples.length = 56 := by decide +kernel

/-- No three of the eight vertices are collinear. -/
theorem no_three_collinear :
    triples.all (fun t => orient (get t.1) (get t.2.1) (get t.2.2) != 0)
      = true := by
  decide +kernel

/-- and quantitatively: the sine of the angle at the first vertex of every
triple is at least `508/10000`, since
`det^2 * 10000^2 >= 508^2 * |ij|^2 * |ik|^2`.  The exact minimum is
`0.0508873...`, which the paper rounds to `0.051`. -/
theorem collinear_margin :
    triples.all (fun t =>
      let a := get t.1; let b := get t.2.1; let c := get t.2.2
      decide (508 * 508 * (d2 a b * d2 a c)
                ≤ 10000 * 10000 * (orient a b c * orient a b c)))
      = true := by
  decide +kernel

end Spiral

def main : IO Unit := do
  IO.println s!"orderings with the right degrees : {Spiral.orderings.length}"
  IO.println s!"of those, not self-crossing      : {Spiral.simpleOrderings.length}"
  IO.println s!"the true ordering is simple      : {Spiral.simple [0,1,2,3,4,5,6,7]}"
