/-
Copyright (c) 2026 Katsutoshi Hashimoto. All rights reserved.
Released under MIT license.

Pure-Kernel Zero-Dependency Lean 4 Soundness Library for ExactSDP Certificates:
  1. Structural Binary-Splitting Range Quantifier (`allRangeFuel`, `allRangeFuel_iff`)
  2. Weighted Integer LDL^T / SOS Quadratic-Form Positivity (`intSOS_quadForm_nonneg`)
  3. Universal Conic-Semidefinite Weak-Duality Upper-Bound Theorem (`conicDualCert_sound`)

Zero external dependencies (pure Lean 4 `Init`), zero `sorry`, zero `native_decide`.
-/

namespace ExactSDPCert

/-- Sum `f 0 + f 1 + ... + f (n - 1)` over `Int`. -/
def sumRange : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumRange n f + f n

/-- Safe indexing into an `Array Int` with default `0`. -/
def getVec (v : Array Int) (i : Nat) : Int :=
  v.getD i 0

/-- Safe indexing into a 2D `Array (Array Int)` with default `0`. -/
def getMat (M : Array (Array Int)) (i j : Nat) : Int :=
  (M.getD i #[]).getD j 0

/-- Dot product `sum_{i=0}^{d-1} l[i] * v(i)`. -/
def dotVec (l : Array Int) (v : Nat → Int) (d : Nat) : Int :=
  sumRange d (fun i => getVec l i * v i)

/-- Quadratic form `sum_{i=0}^{d-1} sum_{j=0}^{d-1} M[i][j] * v(i) * v(j)`. -/
def quadForm (M : Array (Array Int)) (v : Nat → Int) (d : Nat) : Int :=
  sumRange d (fun i => sumRange d (fun j => getMat M i j * v i * v j))

/-- Weighted outer-product entry `sum_{(w, l) in cols} w * l[i] * l[j]`. -/
def sosEntry (cols : List (Int × Array Int)) (i j : Nat) : Int :=
  cols.foldr (fun wl acc => wl.1 * getVec wl.2 i * getVec wl.2 j + acc) 0

/-- Weighted sum of squares `sum_{(w, l) in cols} w * (dotVec l v d)^2`. -/
def sosQuad (cols : List (Int × Array Int)) (v : Nat → Int) (d : Nat) : Int :=
  cols.foldr (fun wl acc => wl.1 * (dotVec wl.2 v d * dotVec wl.2 v d) + acc) 0

/-- Structural logarithmic-depth binary-split range quantifier (`fuel >= log2(len) + 1`).
    Uses structural recursion on `fuel` (no `WellFounded.fix`) so the Lean 4 kernel reduces
    `allRangeFuel 32 0 len p = true` via `rfl` in milliseconds with recursion depth `<= 32`! -/
def allRangeFuel : Nat → Nat → Nat → (Nat → Bool) → Bool
  | 0, lo, len, p => (List.range len).all (fun i => p (lo + i))
  | fuel + 1, lo, len, p =>
    if len = 0 then
      true
    else if len = 1 then
      p lo
    else
      let half := len / 2
      allRangeFuel fuel lo half p && allRangeFuel fuel (lo + half) (len - half) p

theorem allRangeFuel_iff :
    ∀ (fuel lo len : Nat) (p : Nat → Bool),
      allRangeFuel fuel lo len p = true ↔ ∀ k, lo ≤ k → k < lo + len → p k = true
  | 0, lo, len, p => by
    unfold allRangeFuel
    rw [List.all_eq_true]
    constructor
    · intro h k hk1 hk2
      have hmem : k - lo ∈ List.range len := List.mem_range.mpr (by omega)
      have hp := h (k - lo) hmem
      have heq : lo + (k - lo) = k := by omega
      rw [heq] at hp
      exact hp
    · intro hall i hi
      have hlt : i < len := List.mem_range.mp hi
      exact hall (lo + i) (by omega) (by omega)
  | fuel + 1, lo, len, p => by
    unfold allRangeFuel
    split
    · next h0 =>
      subst h0
      simp only [Nat.add_zero, true_iff]
      intro k h1 h2
      omega
    · split
      · next h0 h1 =>
        subst h1
        constructor
        · intro hp k hk1 hk2
          have hkeq : k = lo := by omega
          subst hkeq
          exact hp
        · intro hall
          exact hall lo (Nat.le_refl lo) (by omega)
      · next h0 h1 =>
        rw [Bool.and_eq_true, allRangeFuel_iff fuel lo (len / 2) p,
            allRangeFuel_iff fuel (lo + len / 2) (len - len / 2) p]
        constructor
        · rintro ⟨hL, hR⟩ k hk1 hk2
          by_cases hmid : k < lo + len / 2
          · exact hL k hk1 hmid
          · exact hR k (by omega) (by omega)
        · intro hall
          exact ⟨fun k hk1 hk2 => hall k hk1 (by omega), fun k hk1 hk2 => hall k (by omega) (by omega)⟩

/-- Executable boolean checker for an integer-cleared `LDL^T` / SOS certificate `delta * S == sum w_r l_r l_r^T`. -/
def checkIntSOS (d : Nat) (delta : Int) (S : Array (Array Int)) (cols : List (Int × Array Int)) : Bool :=
  decide (0 < delta) &&
  cols.all (fun wl => decide (0 ≤ wl.1)) &&
  allRangeFuel 24 0 d (fun i =>
    allRangeFuel 24 0 d (fun j =>
      decide (delta * getMat S i j = sosEntry cols i j)))

theorem sq_nonneg (a : Int) : 0 ≤ a * a := by
  cases Int.le_total 0 a with
  | inl h => exact Int.mul_nonneg h h
  | inr h =>
    have hneg : 0 ≤ -a := by omega
    have heq : (-a) * (-a) = a * a := by
      rw [Int.neg_mul_neg]
    rw [← heq]
    exact Int.mul_nonneg hneg hneg

theorem sumRange_congr {f g : Nat → Int} :
    ∀ n : Nat, (∀ k, k < n → f k = g k) → sumRange n f = sumRange n g
  | 0, _ => rfl
  | n + 1, h => by
    simp only [sumRange]
    rw [sumRange_congr n (fun k hk => h k (Nat.lt_trans hk (Nat.lt_succ_self n)))]
    rw [h n (Nat.lt_succ_self n)]

theorem sumRange_add (n : Nat) (f g : Nat → Int) :
    sumRange n (fun i => f i + g i) = sumRange n f + sumRange n g := by
  induction n with
  | zero => simp [sumRange]
  | succ n ih =>
    simp only [sumRange, ih]
    omega

theorem sumRange_mul_left (n : Nat) (c : Int) (f : Nat → Int) :
    sumRange n (fun i => c * f i) = c * sumRange n f := by
  induction n with
  | zero => simp [sumRange]
  | succ n ih =>
    simp only [sumRange, ih, Int.mul_add]

theorem sumRange_mul_right (n : Nat) (f : Nat → Int) (c : Int) :
    sumRange n (fun i => f i * c) = sumRange n f * c := by
  induction n with
  | zero => simp [sumRange]
  | succ n ih =>
    simp only [sumRange, ih, Int.add_mul]

theorem sumRange_nonneg {f : Nat → Int} :
    ∀ n : Nat, (∀ k, k < n → 0 ≤ f k) → 0 ≤ sumRange n f
  | 0, _ => Int.le_refl 0
  | n + 1, h => by
    simp only [sumRange]
    have h1 : 0 ≤ sumRange n f := sumRange_nonneg n (fun k hk => h k (Nat.lt_trans hk (Nat.lt_succ_self n)))
    have h2 : 0 ≤ f n := h n (Nat.lt_succ_self n)
    omega

theorem rank1_quad_eq_dot_sq (l : Array Int) (v : Nat → Int) (d : Nat) :
    sumRange d (fun i => sumRange d (fun j => (getVec l i * getVec l j) * v i * v j)) =
      dotVec l v d * dotVec l v d := by
  unfold dotVec
  have hinner : ∀ i, sumRange d (fun j => (getVec l i * getVec l j) * v i * v j) =
      (getVec l i * v i) * sumRange d (fun j => getVec l j * v j) := by
    intro i
    have h1 : ∀ j, (getVec l i * getVec l j) * v i * v j = (getVec l i * v i) * (getVec l j * v j) := by
      intro j
      simp only [Int.mul_left_comm, Int.mul_comm]
    rw [sumRange_congr d (fun j _ => h1 j)]
    exact sumRange_mul_left d (getVec l i * v i) (fun j => getVec l j * v j)
  rw [sumRange_congr d (fun i _ => hinner i)]
  exact sumRange_mul_right d (fun i => getVec l i * v i) (sumRange d (fun j => getVec l j * v j))

theorem sosEntry_quad_eq_sosQuad (cols : List (Int × Array Int)) (v : Nat → Int) (d : Nat) :
    sumRange d (fun i => sumRange d (fun j => sosEntry cols i j * v i * v j)) = sosQuad cols v d := by
  induction cols with
  | nil =>
    unfold sosEntry sosQuad
    simp only [List.foldr]
    have hzero : ∀ m : Nat, sumRange m (fun _ => (0 : Int)) = 0 := by
      intro m
      induction m with
      | zero => rfl
      | succ k ihk => simp [sumRange, ihk]
    have hinner0 : ∀ i : Nat, sumRange d (fun j => (0 : Int) * v i * v j) = 0 := by
      intro i
      have h0 : ∀ j, (0 : Int) * v i * v j = 0 := fun _ => by simp
      rw [sumRange_congr d (fun j _ => h0 j)]
      exact hzero d
    rw [sumRange_congr d (fun i _ => hinner0 i)]
    exact hzero d
  | cons hd tl ih =>
    have hsplit : ∀ i j, sosEntry (hd :: tl) i j * v i * v j =
        hd.1 * ((getVec hd.2 i * getVec hd.2 j) * v i * v j) + sosEntry tl i j * v i * v j := by
      intro i j
      unfold sosEntry
      simp only [List.foldr, Int.add_mul, Int.mul_assoc]
    have hrow : ∀ i, sumRange d (fun j => sosEntry (hd :: tl) i j * v i * v j) =
        hd.1 * sumRange d (fun j => (getVec hd.2 i * getVec hd.2 j) * v i * v j) +
        sumRange d (fun j => sosEntry tl i j * v i * v j) := by
      intro i
      rw [sumRange_congr d (fun j _ => hsplit i j), sumRange_add, sumRange_mul_left]
    rw [sumRange_congr d (fun i _ => hrow i), sumRange_add, sumRange_mul_left, rank1_quad_eq_dot_sq, ih]
    rfl

theorem sosQuad_nonneg (cols : List (Int × Array Int)) (v : Nat → Int) (d : Nat)
    (hw : cols.all (fun wl => decide (0 ≤ wl.1)) = true) :
    0 ≤ sosQuad cols v d := by
  induction cols with
  | nil => simp [sosQuad]
  | cons hd tl ih =>
    simp only [List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at hw
    unfold sosQuad
    simp only [List.foldr]
    have h1 : 0 ≤ hd.1 * (dotVec hd.2 v d * dotVec hd.2 v d) :=
      Int.mul_nonneg hw.1 (sq_nonneg _)
    have h2 : 0 ≤ sosQuad tl v d := ih hw.2
    unfold sosQuad at h2
    omega

theorem nonneg_of_pos_mul_nonneg {delta q : Int} (hpos : 0 < delta) (hmul : 0 ≤ delta * q) :
    0 ≤ q := by
  cases Int.lt_trichotomy q 0 with
  | inl hneg =>
    have h1 : 0 < -q := by omega
    have h2 : 0 < delta * (-q) := Int.mul_pos hpos h1
    rw [Int.mul_neg] at h2
    omega
  | inr hge =>
    cases hge with
    | inl hz => omega
    | inr hp => omega

/-- **Theorem 1 (Exact Integer SOS / Pivoted `LDL^T` Positivity)**:
    If `checkIntSOS d delta S cols = true`, then `quadForm S v d ≥ 0` for every integer vector `v`. -/
theorem intSOS_quadForm_nonneg {d : Nat} {delta : Int} {S : Array (Array Int)}
    {cols : List (Int × Array Int)}
    (hcert : checkIntSOS d delta S cols = true) (v : Nat → Int) :
    0 ≤ quadForm S v d := by
  unfold checkIntSOS at hcert
  simp only [Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at hcert
  rcases hcert with ⟨⟨hdelta, hw⟩, hentry_raw⟩
  rw [allRangeFuel_iff] at hentry_raw
  have hentry : ∀ i, i < d → ∀ j, j < d → delta * getMat S i j = sosEntry cols i j := by
    intro i hi j hj
    have hi' := hentry_raw i (Nat.zero_le i) (by omega)
    rw [allRangeFuel_iff] at hi'
    have hj' := hi' j (Nat.zero_le j) (by omega)
    exact of_decide_eq_true hj'
  have hscale : delta * quadForm S v d = sosQuad cols v d := by
    unfold quadForm
    rw [← sumRange_mul_left]
    have hrow : ∀ i, i < d →
        delta * sumRange d (fun j => getMat S i j * v i * v j) =
        sumRange d (fun j => sosEntry cols i j * v i * v j) := by
      intro i hi
      rw [← sumRange_mul_left]
      apply sumRange_congr d
      intro j hj
      have hij : delta * getMat S i j = sosEntry cols i j := hentry i hi j hj
      calc
        delta * (getMat S i j * v i * v j) = (delta * getMat S i j) * v i * v j := by
          simp only [Int.mul_assoc]
        _ = sosEntry cols i j * v i * v j := by rw [hij]
    rw [sumRange_congr d hrow]
    exact sosEntry_quad_eq_sosQuad cols v d
  have hsos : 0 ≤ sosQuad cols v d := by
    apply sosQuad_nonneg
    rw [List.all_eq_true]
    intro x hx
    exact decide_eq_true (hw x hx)
  rw [← hscale] at hsos
  exact nonneg_of_pos_mul_nonneg hdelta hsos

/-- Linear combination `sum_{k=0}^{cs.length - 1} cs[k] * x(idx + k)` in O(N) kernel steps. -/
def linComb : List Int → (Nat → Int) → Nat → Int
  | [], _, _ => 0
  | c :: cs, x, idx => c * x idx + linComb cs x (idx + 1)

/-- O(N) pure-kernel defect checker `r[v] + lamObj * c[v] ≤ 0` across paired `List Int` vectors. -/
def checkDefectList : List Int → List Int → Int → Bool
  | [], [], _ => true
  | c :: cs, r :: rs, lamObj => decide (r + lamObj * c ≤ 0) && checkDefectList cs rs lamObj
  | _, _, _ => false

/-- Executable boolean checker for universal conic dual certificate over scaled integers. -/
def checkConicDualBound
    (numVars : Nat)
    (cList rList : List Int)
    (dualConst lamObj objOffsetNum objScaleNum commonDen boundNum boundDen : Int) : Bool :=
  decide (cList.length = numVars) &&
  decide (rList.length = numVars) &&
  decide (0 < lamObj) &&
  decide (0 < commonDen) &&
  decide (0 < boundDen) &&
  decide (0 ≤ objScaleNum) &&
  checkDefectList cList rList lamObj &&
  decide ((objOffsetNum * lamObj + objScaleNum * dualConst) * boundDen ≤ boundNum * commonDen * lamObj)

theorem dual_defect_linComb_nonpos :
    ∀ (cList rList : List Int) (lamObj : Int) (x : Nat → Int) (idx : Nat),
      (∀ v, idx ≤ v → v < idx + cList.length → 0 ≤ x v) →
      checkDefectList cList rList lamObj = true →
      linComb rList x idx + lamObj * linComb cList x idx ≤ 0
  | [], [], _, _, _, _, _ => by
    simp [linComb]
  | [], _ :: _, _, _, _, _, hchk => by
    simp [checkDefectList] at hchk
  | _ :: _, [], _, _, _, _, hchk => by
    simp [checkDefectList] at hchk
  | c :: cs, r :: rs, lamObj, x, idx, hx, hchk => by
    simp only [checkDefectList, Bool.and_eq_true, decide_eq_true_eq] at hchk
    rcases hchk with ⟨hhead, htail⟩
    have hx0 : 0 ≤ x idx := hx idx (Nat.le_refl idx) (by simp)
    have hneg_head : 0 ≤ (-(r + lamObj * c)) * x idx :=
      Int.mul_nonneg (by omega) hx0
    have hhead_prod : r * x idx + lamObj * (c * x idx) ≤ 0 := by
      have heq : (-(r + lamObj * c)) * x idx = -(r * x idx + lamObj * (c * x idx)) := by
        rw [Int.neg_mul, Int.add_mul, Int.mul_assoc]
      omega
    have htail_ih := dual_defect_linComb_nonpos cs rs lamObj x (idx + 1)
      (fun v hv1 hv2 => hx v (by omega) (by simp; omega)) htail
    simp only [linComb, Int.mul_add]
    omega

/-- **Theorem 2 (Universal Conic-Semidefinite Dual Upper-Bound Soundness)**:
    Whenever `checkConicDualBound = true`, every nonnegative vector `x` (`scale Dx > 0`)
    satisfying the aggregated conic dual inequality `0 ≤ dualConst * Dx + linComb rList x 0`
    obeys the exact rational upper bound:
      `(objOffsetNum * Dx + objScaleNum * linComb cList x 0) / (commonDen * Dx) ≤ boundNum / boundDen`. -/
theorem conicDualCert_sound
    {numVars : Nat}
    {cList rList : List Int}
    {dualConst lamObj objOffsetNum objScaleNum commonDen boundNum boundDen : Int}
    (hcert : checkConicDualBound numVars cList rList dualConst lamObj objOffsetNum objScaleNum commonDen boundNum boundDen = true)
    (x : Nat → Int) (Dx : Int)
    (hDx : 0 < Dx)
    (hx_nonneg : ∀ v, v < numVars → 0 ≤ x v)
    (hdual_ineq : 0 ≤ dualConst * Dx + linComb rList x 0) :
    boundDen * (objOffsetNum * Dx + objScaleNum * linComb cList x 0) ≤
      boundNum * commonDen * Dx := by
  unfold checkConicDualBound at hcert
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hcert
  rcases hcert with ⟨⟨⟨⟨⟨⟨⟨hclen, _hrlen⟩, hlam⟩, _hcden⟩, hbden⟩, hoscale⟩, hdef⟩, hbound⟩
  have hsum := dual_defect_linComb_nonpos cList rList lamObj x 0
    (fun v _ hv2 => hx_nonneg v (by omega)) hdef
  have hcx_le : lamObj * linComb cList x 0 ≤ dualConst * Dx := by
    omega
  have hscale_cx : objScaleNum * (lamObj * linComb cList x 0) ≤
      objScaleNum * (dualConst * Dx) :=
    Int.mul_le_mul_of_nonneg_left hcx_le hoscale
  have hlhs1 : lamObj * (objOffsetNum * Dx + objScaleNum * linComb cList x 0) ≤
      (objOffsetNum * lamObj + objScaleNum * dualConst) * Dx := by
    have ha : lamObj * (objOffsetNum * Dx + objScaleNum * linComb cList x 0) =
        (objOffsetNum * lamObj) * Dx + objScaleNum * (lamObj * linComb cList x 0) := by
      rw [Int.mul_add]
      have t1 : lamObj * (objOffsetNum * Dx) = (objOffsetNum * lamObj) * Dx := by
        simp only [Int.mul_comm, Int.mul_left_comm]
      have t2 : lamObj * (objScaleNum * linComb cList x 0) =
          objScaleNum * (lamObj * linComb cList x 0) := by
        simp only [Int.mul_left_comm]
      rw [t1, t2]
    have hb : (objOffsetNum * lamObj + objScaleNum * dualConst) * Dx =
        (objOffsetNum * lamObj) * Dx + objScaleNum * (dualConst * Dx) := by
      rw [Int.add_mul, Int.mul_assoc objScaleNum dualConst Dx]
    omega
  have hbden_nonneg : 0 ≤ boundDen := by omega
  have hDx_nonneg : 0 ≤ Dx := by omega
  have hstep1 : boundDen * (lamObj * (objOffsetNum * Dx + objScaleNum * linComb cList x 0)) ≤
      ((objOffsetNum * lamObj + objScaleNum * dualConst) * boundDen) * Dx := by
    have hmul := Int.mul_le_mul_of_nonneg_left hlhs1 hbden_nonneg
    have heq : boundDen * ((objOffsetNum * lamObj + objScaleNum * dualConst) * Dx) =
        ((objOffsetNum * lamObj + objScaleNum * dualConst) * boundDen) * Dx := by
      simp only [Int.mul_comm, Int.mul_left_comm]
    omega
  have hstep2 : ((objOffsetNum * lamObj + objScaleNum * dualConst) * boundDen) * Dx ≤
      (boundNum * commonDen * lamObj) * Dx :=
    Int.mul_le_mul_of_nonneg_right hbound hDx_nonneg
  have hcomb : lamObj * (boundDen * (objOffsetNum * Dx + objScaleNum * linComb cList x 0)) ≤
      lamObj * (boundNum * commonDen * Dx) := by
    have e1 : boundDen * (lamObj * (objOffsetNum * Dx + objScaleNum * linComb cList x 0)) =
        lamObj * (boundDen * (objOffsetNum * Dx + objScaleNum * linComb cList x 0)) := by
      simp only [Int.mul_left_comm]
    have e2 : (boundNum * commonDen * lamObj) * Dx = lamObj * (boundNum * commonDen * Dx) := by
      simp only [Int.mul_comm, Int.mul_left_comm]
    omega
  have hdiff : 0 ≤ lamObj * ((boundNum * commonDen * Dx) -
      (boundDen * (objOffsetNum * Dx + objScaleNum * linComb cList x 0))) := by
    rw [Int.mul_sub]
    omega
  have hnonneg := nonneg_of_pos_mul_nonneg hlam hdiff
  omega

end ExactSDPCert
