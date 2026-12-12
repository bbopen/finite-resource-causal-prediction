import CausalCore
import AgeLadder
import RCMinimax
import RCFull
import PowerLawFilter

/-!
# Computable rational decoders and finite-precision resource accounting

Eliminates `noncomputable` `sSup` and exact real dot-product readouts in favor
of executable `ℚ`-valued checkpoint machines, proves a `4 / (1 - h)` Lipschitz
bound for the RC envelope curve, establishes a general dyadic table compression
theorem (`p + 1 = ⌈log₂(1 / δ)⌉ + 2` bits per entry), and constructs a
computable `O_{a,b}(log H · log log H)`-bit dyadic decoder table for the
transported power-law histogram.
-/

namespace ComputableDecoders

/-! ## Computable rational RC predictor (no `noncomputable`) -/

def bitQ (b : Bool) : ℚ := if b then 1 else 0

def rcUpdateQ (a x : ℚ) (b : Bool) : ℚ := a * x + (1 - a) * bitQ b

def rcEvalQ (a : ℚ) (w : List Bool) : ℚ := w.foldl (rcUpdateQ a) 0

def tailBandQ (U P n H : ℕ) [NeZero P] (q : RCFull.PeriodicMesh.Label n) (z : ℚ) : ℚ × ℚ :=
  match q with
  | none => (0, z ^ (H + 1))
  | some (i, _) =>
    let p := (RCFull.PeriodicMesh.rows U P n).p i
    ((1 - z) * z ^ (p + p / U + 2), z ^ (p + 1))

def maxTailQ {B : ℕ} (U P n H : ℕ) [NeZero P] (s : RCFull.Memory B n) (z : ℚ) : ℚ :=
  let band := tailBandQ U P n H s.2.2 z
  if s.2.1 then 1 - band.1 else band.2

def upperCurveQ (B U P n H : ℕ) [NeZero P] (s : RCFull.Memory B n) (z : ℚ) : ℚ :=
  rcEvalQ z (RCFull.buffer s.1) + z ^ (B + 1) * maxTailQ U P n H s z

def gridPtQ (l h : ℚ) (G i : ℕ) : ℚ :=
  l + (i : ℚ) * (h - l) / (G : ℚ)

def gridMaxAuxQ (f : ℚ → ℚ) (l h : ℚ) (G : ℕ) : ℕ → ℚ
  | 0 => f l
  | i + 1 => max (gridMaxAuxQ f l h G i) (f (gridPtQ l h G (i + 1)))

/-- Kernel-evaluated check that `gridMaxAuxQ` computes concretely in `ℚ` without `noncomputable`. -/
example : gridMaxAuxQ (fun z => z + 1) (1 / 4) (1 / 2) 4 4 = 3 / 2 := by
  norm_num [gridMaxAuxQ, gridPtQ]

def rcReadoutQ (B U P H k : ℕ) [NeZero P] (l h : ℚ) (G : ℕ)
    (s : RCFull.Memory B (RCFull.PeriodicMesh.rowCount U P H)) : ℚ :=
  gridMaxAuxQ (upperCurveQ B U P (RCFull.PeriodicMesh.rowCount U P H) H s) l h G G -
    (h ^ k - l ^ k) / 2

def rcMachineQ (B U P H k : ℕ) [NeZero P] (l h : ℚ) (G : ℕ) :
    Checkpoint.Periodic P (RCFull.Memory B (RCFull.PeriodicMesh.rowCount U P H)) Bool ℚ where
  start := RCFull.initial B _
  step := RCFull.memStep (RCFull.PeriodicMesh.rows U P _)
  read _ s := rcReadoutQ B U P H k l h G s

theorem gridMaxAuxQ_le (f : ℚ → ℚ) (l h : ℚ) (G : ℕ) :
    ∀ i j, j ≤ i → f (gridPtQ l h G j) ≤ gridMaxAuxQ f l h G i
  | 0, 0, _ => by simp [gridMaxAuxQ, gridPtQ]
  | i + 1, j, hj => by
    rcases Nat.eq_or_lt_of_le hj with rfl | hlt
    · exact le_max_right _ _
    · exact (gridMaxAuxQ_le f l h G i j (by omega)).trans (le_max_left _ _)

theorem gridMaxAuxQ_mem (f : ℚ → ℚ) (l h : ℚ) (G : ℕ) :
    ∀ i, ∃ j ≤ i, gridMaxAuxQ f l h G i = f (gridPtQ l h G j)
  | 0 => ⟨0, le_rfl, by simp [gridMaxAuxQ, gridPtQ]⟩
  | i + 1 => by
    rcases le_total (gridMaxAuxQ f l h G i) (f (gridPtQ l h G (i + 1))) with hle | hge
    · refine ⟨i + 1, le_rfl, ?_⟩
      simp only [gridMaxAuxQ, max_eq_right hle]
    · obtain ⟨j, hj, eq⟩ := gridMaxAuxQ_mem f l h G i
      refine ⟨j, by omega, ?_⟩
      rw [gridMaxAuxQ, max_eq_left hge, eq]

theorem gridPtQ_mem_Icc {l h : ℚ} (lh : l ≤ h) {G i : ℕ} (hG : 0 < G) (hi : i ≤ G) :
    (gridPtQ l h G i : ℝ) ∈ Set.Icc (l : ℝ) (h : ℝ) := by
  have hGr : (0 : ℝ) < G := by exact_mod_cast hG
  have hlh : (0 : ℝ) ≤ (h : ℝ) - (l : ℝ) := sub_nonneg.mpr (by exact_mod_cast lh)
  have hiG : (i : ℝ) / (G : ℝ) ∈ Set.Icc (0 : ℝ) 1 :=
    ⟨by positivity, (div_le_one hGr).mpr (by exact_mod_cast hi)⟩
  unfold gridPtQ
  push_cast
  constructor
  · have : 0 ≤ (i : ℝ) * ((h : ℝ) - (l : ℝ)) / (G : ℝ) := by positivity
    linarith
  · have : (i : ℝ) * ((h : ℝ) - (l : ℝ)) / (G : ℝ) ≤ (h : ℝ) - (l : ℝ) := by
      calc
        (i : ℝ) * ((h : ℝ) - (l : ℝ)) / (G : ℝ)
            = ((i : ℝ) / (G : ℝ)) * ((h : ℝ) - (l : ℝ)) := by ring
        _ ≤ 1 * ((h : ℝ) - (l : ℝ)) := mul_le_mul_of_nonneg_right hiG.2 hlh
        _ = (h : ℝ) - (l : ℝ) := one_mul _
    linarith

/-! ## Computable rational power-law histogram & dyadic values (no `noncomputable`) -/

def dyadicValue (p : ℕ) (m : ℤ) : ℚ := (m : ℚ) / (2 : ℚ) ^ p

abbrev PLRegisters {P n : ℕ} (L : AgeLadder.Schedule P n) :=
  (i : Fin n) → Bool → Bool → Fin (2 * L.w i + 1)

def plEncodeCounts {P n : ℕ} (L : AgeLadder.Schedule P n) (xs : List (PowerLaw.Atom n)) :
    PLRegisters L :=
  fun i s h => ⟨min (xs.count (some (i, s), h)) (2 * L.w i), by omega⟩

def plPushCounts {P n : ℕ} [NeZero P] (L : AgeLadder.Schedule P n) (p : Fin P)
    (r : PLRegisters L) (event : Bool) : PLRegisters L := fun i s h =>
  let added := if (L.enter 0 p.val, event) = (some (i, s), h) then 1 else 0
  let carried := ∑ j : Fin n × Bool, if L.advance p.val (some j) = some (i, s) then (r j.1 j.2 h).val else 0
  ⟨min (added + carried) (2 * L.w i), by omega⟩

def plDotQ {P n : ℕ} (L : AgeLadder.Schedule P n) (weight : Fin n → ℚ)
    (r : PLRegisters L) (h : Bool) : ℚ :=
  ∑ j : Fin n × Bool, weight j.1 * ((r j.1 j.2 h).val : ℚ)

def plReflectQ (bit : Bool) (x : ℚ) : ℚ := if bit then 1 - x else x

def plMachineQ {P n : ℕ} [NeZero P] (L : AgeLadder.Schedule P n)
    (initRegs : PLRegisters L) (mQ : ℚ) (wQ : Fin n → ℚ) :
    Checkpoint.Periodic P (Bool × PLRegisters L) Bool ℚ where
  start := (false, initRegs)
  step p q u := (u, plPushCounts L (p + 1) q.2 q.1)
  read _ q := plReflectQ q.1 (mQ - plDotQ L wQ q.2 q.1)

def toySched : AgeLadder.Schedule 1 1 where
  p := id
  w := fun _ => 1
  start := rfl
  positive _ := Nat.one_pos
  next _ := rfl
  nested _ := dvd_refl 1
  period _ := dvd_refl 1

def toyZeroRegs : PLRegisters toySched := fun _ _ _ => ⟨0, by simp [toySched]⟩

/-- Kernel-evaluated check that `plMachineQ` executes directly in `ℚ` without `noncomputable`. -/
example :
    plReflectQ false (1 / 8 - plDotQ toySched (fun _ => 1 / 16) toyZeroRegs false) = 1 / 8 := by
  norm_num [plReflectQ, plDotQ, toyZeroRegs]

/-! ## Real-valued correctness, Lipschitz envelope, and dyadic table bounds -/

section RealProofs

@[simp] theorem rcEvalQ_snoc (a : ℚ) (w : List Bool) (b : Bool) :
    rcEvalQ a (w ++ [b]) = rcUpdateQ a (rcEvalQ a w) b := by
  simp [rcEvalQ]

theorem rcEvalQ_cast (a : ℚ) (w : List Bool) :
    ((rcEvalQ a w : ℚ) : ℝ) = RCFull.rcEval (a : ℝ) w := by
  induction w using List.reverseRecOn with
  | nil => simp [rcEvalQ, RCFull.rcEval]
  | append_singleton w b ih =>
    rw [rcEvalQ_snoc, RCFull.rcEval_snoc]
    unfold rcUpdateQ RCFull.update bitQ RCFull.bit
    cases b <;> simp [← ih]

theorem upperCurveQ_cast {l h : ℝ} {k : ℕ} (C : RCFull.Calibration l h k)
    (P n H : ℕ) [NeZero P] (s : RCFull.Memory C.B n) (z : ℚ) :
    ((upperCurveQ C.B C.U P n H s z : ℚ) : ℝ) = RCFull.upperCurve C P n H s (z : ℝ) := by
  unfold upperCurveQ RCFull.upperCurve maxTailQ RCFull.maxTail tailBandQ RCFull.tailBand
  push_cast
  rw [rcEvalQ_cast]
  cases s.2.2 <;> cases s.2.1 <;> simp

private theorem pow_lip_div {a b h : ℝ} (ha : 0 ≤ a) (ab : a ≤ b) (bh : b ≤ h) (hh : h < 1) :
    ∀ m : ℕ, b ^ m - a ^ m ≤ (b - a) / (1 - h)
  | 0 => by
    simp only [pow_zero, sub_self]
    exact div_nonneg (sub_nonneg.mpr ab) (sub_nonneg.mpr hh.le)
  | m + 1 => by
    have ih := pow_lip_div ha ab bh hh m
    have hmul := mul_le_mul_of_nonneg_left ih (ha.trans ab)
    have ham : a ^ m ≤ 1 := pow_le_one₀ ha (ab.trans (bh.trans hh.le))
    have hpow := mul_le_mul_of_nonneg_left ham (sub_nonneg.mpr ab)
    have hd : (1 - h) * ((b - a) / (1 - h)) = b - a :=
      mul_div_cancel₀ _ (sub_ne_zero.mpr hh.ne')
    rw [pow_succ, pow_succ]
    nlinarith [mul_le_mul_of_nonneg_right bh (div_nonneg (sub_nonneg.mpr ab) (sub_nonneg.mpr hh.le))]

theorem rcEval_lip {l h : ℝ} (hl : 0 < l) (hh : h < 1) (w : List Bool)
    {a b : ℝ} (ha : a ∈ Set.Icc l h) (hb : b ∈ Set.Icc l h) :
    |RCFull.rcEval b w - RCFull.rcEval a w| ≤ |b - a| / (1 - h) := by
  have ordered {x y : ℝ} (hx : x ∈ Set.Icc l h) (hy : y ∈ Set.Icc l h) (xy : x ≤ y) :
      |RCFull.rcEval y w - RCFull.rcEval x w| ≤ (y - x) / (1 - h) := by
    induction w using List.reverseRecOn with
    | nil =>
      simp only [RCFull.rcEval_nil, sub_self, abs_zero]
      exact div_nonneg (sub_nonneg.mpr xy) (sub_nonneg.mpr hh.le)
    | append_singleton w u ih =>
      rw [RCFull.rcEval_snoc, RCFull.rcEval_snoc, RCFull.update, RCFull.update]
      have hdiff :
          (y * RCFull.rcEval y w + (1 - y) * RCFull.bit u) -
          (x * RCFull.rcEval x w + (1 - x) * RCFull.bit u) =
          y * (RCFull.rcEval y w - RCFull.rcEval x w) +
          (y - x) * (RCFull.rcEval x w - RCFull.bit u) := by ring
      rw [hdiff]
      have hxb := RCFull.rcEval_bounds ⟨hl.le.trans hx.1, hx.2.trans hh.le⟩ w
      have hub : RCFull.bit u ∈ Set.Icc (0 : ℝ) 1 := by cases u <;> simp [RCFull.bit]
      have hres : |RCFull.rcEval x w - RCFull.bit u| ≤ 1 :=
        abs_le.mpr ⟨by linarith [hxb.1, hub.2], by linarith [hxb.2, hub.1]⟩
      have hy0 : 0 ≤ y := hl.le.trans hy.1
      calc
        |y * (RCFull.rcEval y w - RCFull.rcEval x w) + (y - x) * (RCFull.rcEval x w - RCFull.bit u)|
            ≤ |y * (RCFull.rcEval y w - RCFull.rcEval x w)| +
              |(y - x) * (RCFull.rcEval x w - RCFull.bit u)| := abs_add_le _ _
        _ = y * |RCFull.rcEval y w - RCFull.rcEval x w| +
            (y - x) * |RCFull.rcEval x w - RCFull.bit u| := by
              rw [abs_mul, abs_of_nonneg hy0, abs_mul, abs_of_nonneg (sub_nonneg.mpr xy)]
        _ ≤ h * ((y - x) / (1 - h)) + (y - x) * 1 := by
              refine add_le_add ?_ ?_
              · exact mul_le_mul hy.2 ih (abs_nonneg _) (hl.le.trans (hy.1.trans hy.2))
              · exact mul_le_mul_of_nonneg_left hres (sub_nonneg.mpr xy)
        _ = (y - x) / (1 - h) := by
              have hne : 1 - h ≠ 0 := sub_ne_zero.mpr hh.ne'
              field_simp [hne]
              ring
  rcases le_total a b with ab | ba
  · rw [abs_of_nonneg (sub_nonneg.mpr ab)]
    exact ordered ha hb ab
  · rw [abs_sub_comm (RCFull.rcEval b w), abs_sub_comm b a, abs_of_nonneg (sub_nonneg.mpr ba)]
    exact ordered hb ha ba

private theorem maxTail_bounds {l h : ℝ} {k : ℕ} (C : RCFull.Calibration l h k)
    (hl : 0 < l) (hh : h < 1) (P n H : ℕ) [NeZero P] (s : RCFull.Memory C.B n)
    {z : ℝ} (hz : z ∈ Set.Icc l h) :
    RCFull.maxTail C P n H s z ∈ Set.Icc (0 : ℝ) 1 := by
  have hz0 : 0 ≤ z := hl.le.trans hz.1
  have hz1 : z ≤ 1 := hz.2.trans hh.le
  unfold RCFull.maxTail RCFull.tailBand
  cases s.2.2 with
  | none =>
    cases s.2.1 <;> simp [pow_nonneg hz0, pow_le_one₀ hz0 hz1]
  | some pair =>
    cases s.2.1
    · simp only [Bool.false_eq_true, ↓reduceIte]
      exact ⟨pow_nonneg hz0 _, pow_le_one₀ hz0 hz1⟩
    · simp only [↓reduceIte]
      let q := (RCFull.PeriodicMesh.rows C.U P n).p pair.1 +
        (RCFull.PeriodicMesh.rows C.U P n).p pair.1 / C.U + 2
      have h0 : 0 ≤ (1 - z) * z ^ q := mul_nonneg (sub_nonneg.mpr hz1) (pow_nonneg hz0 q)
      have h1 : (1 - z) * z ^ q ≤ 1 := by
        nlinarith [pow_le_one₀ hz0 hz1 (n := q), pow_nonneg hz0 q]
      exact ⟨by linarith, by linarith⟩

private theorem maxTail_lip {l h : ℝ} {k : ℕ} (C : RCFull.Calibration l h k)
    (hl : 0 < l) (hh : h < 1) (P n H : ℕ) [NeZero P] (s : RCFull.Memory C.B n)
    {a b : ℝ} (ha : a ∈ Set.Icc l h) (hb : b ∈ Set.Icc l h) :
    |RCFull.maxTail C P n H s b - RCFull.maxTail C P n H s a| ≤ 2 * |b - a| / (1 - h) := by
  have ordered {x y : ℝ} (hx : x ∈ Set.Icc l h) (hy : y ∈ Set.Icc l h) (xy : x ≤ y) :
      |RCFull.maxTail C P n H s y - RCFull.maxTail C P n H s x| ≤ 2 * (y - x) / (1 - h) := by
    have hx0 : 0 ≤ x := hl.le.trans hx.1
    have h1h : 0 < 1 - h := sub_pos.mpr hh
    have hyx : 0 ≤ y - x := sub_nonneg.mpr xy
    have htwo : (y - x) / (1 - h) ≤ 2 * (y - x) / (1 - h) := by
      have hn : 0 ≤ (y - x) / (1 - h) := div_nonneg hyx h1h.le
      calc
        (y - x) / (1 - h) ≤ 2 * ((y - x) / (1 - h)) := by linarith
        _ = 2 * (y - x) / (1 - h) := by ring
    unfold RCFull.maxTail RCFull.tailBand
    cases s.2.2 with
    | none =>
      cases s.2.1
      · simp only [Bool.false_eq_true, ↓reduceIte]
        have hp := pow_lip_div hx0 xy hy.2 hh (H + 1)
        rw [abs_of_nonneg (sub_nonneg.mpr (pow_le_pow_left₀ hx0 xy _))]
        exact hp.trans htwo
      · simp only [↓reduceIte, sub_self, abs_zero]
        positivity
    | some pair =>
      cases s.2.1
      · simp only [Bool.false_eq_true, ↓reduceIte]
        have hp := pow_lip_div hx0 xy hy.2 hh ((RCFull.PeriodicMesh.rows C.U P n).p pair.1 + 1)
        rw [abs_of_nonneg (sub_nonneg.mpr (pow_le_pow_left₀ hx0 xy _))]
        exact hp.trans htwo
      · simp only [↓reduceIte]
        let q := (RCFull.PeriodicMesh.rows C.U P n).p pair.1 +
          (RCFull.PeriodicMesh.rows C.U P n).p pair.1 / C.U + 2
        have hrew : (1 - (1 - y) * y ^ q) - (1 - (1 - x) * x ^ q) =
            (y ^ (q + 1) - x ^ (q + 1)) - (y ^ q - x ^ q) := by
          rw [pow_succ y q, pow_succ x q]; ring
        rw [hrew]
        have hp1 := pow_lip_div hx0 xy hy.2 hh (q + 1)
        have hp2 := pow_lip_div hx0 xy hy.2 hh q
        have hnn1 : 0 ≤ y ^ (q + 1) - x ^ (q + 1) := sub_nonneg.mpr (pow_le_pow_left₀ hx0 xy _)
        have hnn2 : 0 ≤ y ^ q - x ^ q := sub_nonneg.mpr (pow_le_pow_left₀ hx0 xy _)
        calc
          |(y ^ (q + 1) - x ^ (q + 1)) - (y ^ q - x ^ q)|
              ≤ |y ^ (q + 1) - x ^ (q + 1)| + |y ^ q - x ^ q| := abs_sub _ _
          _ = (y ^ (q + 1) - x ^ (q + 1)) + (y ^ q - x ^ q) := by
              rw [abs_of_nonneg hnn1, abs_of_nonneg hnn2]
          _ ≤ (y - x) / (1 - h) + (y - x) / (1 - h) := add_le_add hp1 hp2
          _ = 2 * (y - x) / (1 - h) := by ring
  rcases le_total a b with ab | ba
  · rw [abs_of_nonneg (sub_nonneg.mpr ab)]
    exact ordered ha hb ab
  · rw [abs_sub_comm (RCFull.maxTail ..), abs_sub_comm b a, abs_of_nonneg (sub_nonneg.mpr ba)]
    exact ordered hb ha ba

/-- The interval upper curve is globally Lipschitz on `[l, h]` with constant `4 / (1 - h)`,
independent of `B`, `H`, and `P`. -/
theorem upperCurve_lipschitz {l h : ℝ} (hl : 0 < l) (hh : h < 1) {k : ℕ}
    (C : RCFull.Calibration l h k) (P n H : ℕ) [NeZero P] (s : RCFull.Memory C.B n)
    {a b : ℝ} (ha : a ∈ Set.Icc l h) (hb : b ∈ Set.Icc l h) :
    |RCFull.upperCurve C P n H s b - RCFull.upperCurve C P n H s a| ≤
      (4 / (1 - h)) * |b - a| := by
  have hb0 : 0 ≤ b := hl.le.trans hb.1
  have hb1 : b ≤ 1 := hb.2.trans hh.le
  have h1h : 0 < 1 - h := sub_pos.mpr hh
  have hpow : |b ^ (C.B + 1) - a ^ (C.B + 1)| ≤ |b - a| / (1 - h) := by
    rcases le_total a b with ab | ba
    · rw [abs_of_nonneg (sub_nonneg.mpr (pow_le_pow_left₀ (hl.le.trans ha.1) ab _)),
        abs_of_nonneg (sub_nonneg.mpr ab)]
      exact pow_lip_div (hl.le.trans ha.1) ab hb.2 hh (C.B + 1)
    · rw [abs_sub_comm (b ^ _) (a ^ _), abs_sub_comm b a,
        abs_of_nonneg (sub_nonneg.mpr (pow_le_pow_left₀ hb0 ba _)),
        abs_of_nonneg (sub_nonneg.mpr ba)]
      exact pow_lip_div hb0 ba ha.2 hh (C.B + 1)
  have hmt := maxTail_bounds C hl hh P n H s ha
  have hmt_lip := maxTail_lip C hl hh P n H s ha hb
  have hrc := rcEval_lip hl hh (RCFull.buffer s.1) ha hb
  have hsplit :
      RCFull.upperCurve C P n H s b - RCFull.upperCurve C P n H s a =
      (RCFull.rcEval b (RCFull.buffer s.1) - RCFull.rcEval a (RCFull.buffer s.1)) +
      (b ^ (C.B + 1) * (RCFull.maxTail C P n H s b - RCFull.maxTail C P n H s a) +
       (b ^ (C.B + 1) - a ^ (C.B + 1)) * RCFull.maxTail C P n H s a) := by
    unfold RCFull.upperCurve
    ring
  rw [hsplit]
  have hb_pow1 : b ^ (C.B + 1) ≤ 1 := pow_le_one₀ hb0 hb1
  have hmt_abs : |RCFull.maxTail C P n H s a| ≤ 1 :=
    abs_le.mpr ⟨by linarith [hmt.1], hmt.2⟩
  calc
    |(RCFull.rcEval b (RCFull.buffer s.1) - RCFull.rcEval a (RCFull.buffer s.1)) +
      (b ^ (C.B + 1) * (RCFull.maxTail C P n H s b - RCFull.maxTail C P n H s a) +
       (b ^ (C.B + 1) - a ^ (C.B + 1)) * RCFull.maxTail C P n H s a)|
        ≤ |RCFull.rcEval b (RCFull.buffer s.1) - RCFull.rcEval a (RCFull.buffer s.1)| +
          (|b ^ (C.B + 1) * (RCFull.maxTail C P n H s b - RCFull.maxTail C P n H s a)| +
           |(b ^ (C.B + 1) - a ^ (C.B + 1)) * RCFull.maxTail C P n H s a|) :=
      (abs_add_le _ _).trans (add_le_add_right (abs_add_le _ _) _)
    _ = |RCFull.rcEval b (RCFull.buffer s.1) - RCFull.rcEval a (RCFull.buffer s.1)| +
        (b ^ (C.B + 1) * |RCFull.maxTail C P n H s b - RCFull.maxTail C P n H s a| +
         |b ^ (C.B + 1) - a ^ (C.B + 1)| * |RCFull.maxTail C P n H s a|) := by
      rw [abs_mul, abs_of_nonneg (pow_nonneg hb0 _), abs_mul]
    _ ≤ |b - a| / (1 - h) + (1 * (2 * |b - a| / (1 - h)) + (|b - a| / (1 - h)) * 1) := by
      refine add_le_add hrc (add_le_add ?_ ?_)
      · exact mul_le_mul hb_pow1 hmt_lip (abs_nonneg _) zero_le_one
      · exact mul_le_mul hpow hmt_abs (abs_nonneg _) (by positivity)
    _ = (4 / (1 - h)) * |b - a| := by ring

theorem rcMachineQ_safe {l h δ : ℚ} (hl : (0 : ℝ) < l) (lh : (l : ℝ) < h) (hh : (h : ℝ) < 1)
    {k : ℕ} (pk : RCFull.Peak (l : ℝ) (h : ℝ) k) (C : RCFull.Calibration (l : ℝ) (h : ℝ) k)
    (P H G : ℕ) [NeZero P] (hδ : (0 : ℝ) < δ) (hG : 0 < G)
    (cut : C.r ^ H ≤ (δ : ℝ) / 2)
    (hlip : (4 / (1 - (h : ℝ))) * (((h : ℝ) - (l : ℝ)) / (G : ℝ)) ≤ (δ : ℝ) / 2) :
    ∀ w, RCFull.Valid (l : ℝ) (h : ℝ) (((h : ℝ) ^ k - (l : ℝ) ^ k) / 2 + (δ : ℝ)) w
      ((Checkpoint.output (rcMachineQ C.B C.U P H k l h G) (Checkpoint.phase P) w : ℚ) : ℝ) := by
  intro w a ha
  let n := RCFull.PeriodicMesh.rowCount C.U P H
  let R := RCFull.PeriodicMesh.rows C.U P n
  let s := RCFull.memRun (B := C.B) R w
  have hrun :
      Checkpoint.run (rcMachineQ C.B C.U P H k l h G) (Checkpoint.phase P) 0
        (rcMachineQ C.B C.U P H k l h G).start w = s := by
    have gen (v : List Bool) (t : ℕ) (q : RCFull.Memory C.B n) :
        Checkpoint.run (rcMachineQ C.B C.U P H k l h G) (Checkpoint.phase P) t q v =
        Checkpoint.run (RCFull.encoder R) (Checkpoint.phase P) t q v := by
      induction v generalizing t q with
      | nil => rfl
      | cons u v ih => exact ih (t + 1) _
    exact gen w 0 (RCFull.initial C.B n)
  have hrep := RCFull.represents (B := C.B) R w ⟨hl.le.trans ha.1, ha.2.trans hh.le⟩
  obtain ⟨x, hx, heval, hlatest, hold⟩ := hrep
  have hax : RCFull.Allowed C P n H s a x :=
    ⟨hx, hlatest, RCFull.tail_covered C (RCFull.PeriodicMesh.coverage C.U P H C.positive)
      ⟨hl.le.trans ha.1, ha.2.trans hh.le⟩ hold⟩
  have hlhQ : l ≤ h := by exact_mod_cast lh.le
  let gm : ℝ :=
    ((gridMaxAuxQ (upperCurveQ C.B C.U P n H s) l h G G : ℚ) : ℝ)
  have hcut' : C.r ^ H ≤ (δ : ℝ) := cut.trans (by linarith)
  have hout :
      ((Checkpoint.output (rcMachineQ C.B C.U P H k l h G) (Checkpoint.phase P) w : ℚ) : ℝ) =
      gm - ((h : ℝ) ^ k - (l : ℝ) ^ k) / 2 := by
    unfold Checkpoint.output
    rw [hrun]
    simp only [rcMachineQ, rcReadoutQ]
    push_cast
    rfl
  obtain ⟨jstar, hjstar, hj_eq⟩ :=
    gridMaxAuxQ_mem (upperCurveQ C.B C.U P n H s) l h G G
  have hj_mem : (gridPtQ l h G jstar : ℝ) ∈ Set.Icc (l : ℝ) (h : ℝ) :=
    gridPtQ_mem_Icc hlhQ hG hjstar
  have hgm_eq : gm = RCFull.upperCurve C P n H s (gridPtQ l h G jstar : ℝ) := by
    dsimp only [gm]
    rw [hj_eq, upperCurveQ_cast]
  have hub_gm : gm ≤ RCFull.rcEval a w + ((h : ℝ) ^ k - (l : ℝ) ^ k + (δ : ℝ)) := by
    rw [hgm_eq]
    have hmt := (RCFull.maxTail_spec C P n H s ⟨hl.le.trans hj_mem.1, hj_mem.2.trans hh.le⟩).1
    have hbuf := RCFull.envelope_width hl hh pk C hcut' s hj_mem ha hmt hax
    change RCFull.upperCurve C P n H s (gridPtQ l h G jstar : ℝ) -
      (RCFull.rcEval a (RCFull.buffer s.1) + a ^ (C.B + 1) * x) ≤
      (h : ℝ) ^ k - (l : ℝ) ^ k + (δ : ℝ) at hbuf
    rw [← heval] at hbuf
    linarith [hbuf]
  let j : ℕ := min G ⌊(G : ℝ) * (a - (l : ℝ)) / ((h : ℝ) - (l : ℝ))⌋₊
  have hj_le : j ≤ G := min_le_left _ _
  have hja_mem : (gridPtQ l h G j : ℝ) ∈ Set.Icc (l : ℝ) (h : ℝ) :=
    gridPtQ_mem_Icc hlhQ hG hj_le
  have hGr : (0 : ℝ) < G := by exact_mod_cast hG
  have hlhr : (0 : ℝ) < (h : ℝ) - (l : ℝ) := sub_pos.mpr lh
  have hdist : |a - (gridPtQ l h G j : ℝ)| ≤ ((h : ℝ) - (l : ℝ)) / (G : ℝ) := by
    have ha0 : 0 ≤ (G : ℝ) * (a - (l : ℝ)) / ((h : ℝ) - (l : ℝ)) :=
      div_nonneg (mul_nonneg hGr.le (sub_nonneg.mpr ha.1)) hlhr.le
    by_cases hlt : ⌊(G : ℝ) * (a - (l : ℝ)) / ((h : ℝ) - (l : ℝ))⌋₊ < G
    · have hj_eq' : j = ⌊(G : ℝ) * (a - (l : ℝ)) / ((h : ℝ) - (l : ℝ))⌋₊ := min_eq_right (by omega)
      have hfl := Nat.floor_le ha0
      have hfu := Nat.lt_floor_add_one ((G : ℝ) * (a - (l : ℝ)) / ((h : ℝ) - (l : ℝ)))
      have hdiff :
          a - (gridPtQ l h G j : ℝ) =
          (((G : ℝ) * (a - (l : ℝ)) / ((h : ℝ) - (l : ℝ))) - (j : ℝ)) *
            (((h : ℝ) - (l : ℝ)) / (G : ℝ)) := by
        unfold gridPtQ
        push_cast
        field_simp [hGr.ne', hlhr.ne']
        ring
      rw [hdiff, abs_mul, abs_of_pos (div_pos hlhr hGr)]
      have hunit : |((G : ℝ) * (a - (l : ℝ)) / ((h : ℝ) - (l : ℝ))) - (j : ℝ)| ≤ 1 := by
        rw [hj_eq']
        exact abs_le.mpr ⟨by linarith, by linarith⟩
      exact mul_le_of_le_one_left (div_pos hlhr hGr).le hunit
    · have hge : G ≤ ⌊(G : ℝ) * (a - (l : ℝ)) / ((h : ℝ) - (l : ℝ))⌋₊ := Nat.le_of_not_lt hlt
      have hj_eq' : j = G := min_eq_left hge
      have hfl : (G : ℝ) ≤ (G : ℝ) * (a - (l : ℝ)) / ((h : ℝ) - (l : ℝ)) :=
        le_trans (by exact_mod_cast hge) (Nat.floor_le ha0)
      have hle1 : (h : ℝ) - (l : ℝ) ≤ a - (l : ℝ) := by
        have h1 := (le_div_iff₀ hlhr).mp hfl
        nlinarith [mul_le_mul_of_nonneg_left ha.2 hGr.le]
      have ha_eq : a = (h : ℝ) := le_antisymm ha.2 (by linarith)
      have hpt : (gridPtQ l h G j : ℝ) = (h : ℝ) := by
        rw [hj_eq']
        unfold gridPtQ
        push_cast
        field_simp [hGr.ne']
        ring
      rw [ha_eq, hpt, sub_self, abs_zero]
      exact div_nonneg hlhr.le hGr.le
  have hup_lip :
      RCFull.upperCurve C P n H s a ≤
      RCFull.upperCurve C P n H s (gridPtQ l h G j : ℝ) + (δ : ℝ) / 2 := by
    have hl0 := upperCurve_lipschitz hl hh C P n H s hja_mem ha
    have h4 : (4 / (1 - (h : ℝ))) * |a - (gridPtQ l h G j : ℝ)| ≤ (δ : ℝ) / 2 := by
      have h0 : 0 ≤ 4 / (1 - (h : ℝ)) := by positivity [sub_pos.mpr hh]
      exact (mul_le_mul_of_nonneg_left hdist h0).trans hlip
    linarith [(abs_le.mp hl0).2]
  have hgrid_le : RCFull.upperCurve C P n H s (gridPtQ l h G j : ℝ) ≤ gm := by
    rw [← upperCurveQ_cast C P n H s (gridPtQ l h G j)]
    dsimp only [gm]
    exact_mod_cast gridMaxAuxQ_le (upperCurveQ C.B C.U P n H s) l h G G j hj_le
  have hrc_le : RCFull.rcEval a w ≤ RCFull.upperCurve C P n H s a := by
    unfold RCFull.upperCurve
    rw [heval]
    exact add_le_add le_rfl (mul_le_mul_of_nonneg_left
      ((RCFull.maxTail_spec C P n H s ⟨hl.le.trans ha.1, ha.2.trans hh.le⟩).2 x hax)
      (pow_nonneg (hl.le.trans ha.1) (C.B + 1)))
  rw [hout]
  exact abs_le.mpr ⟨by linarith, by linarith⟩

private theorem nat_log2_mono {a b : ℕ} (h : a ≤ b) : a.log2 ≤ b.log2 := by
  by_cases ha : a = 0
  · subst ha; simp
  · by_contra! hlt
    have h1 : 2 ^ a.log2 ≤ a := Nat.log2_self_le ha
    have h2 : b < 2 ^ (b.log2 + 1) := Nat.lt_log2_self
    have h3 : 2 ^ (b.log2 + 1) ≤ 2 ^ a.log2 := Nat.pow_le_pow_right (by decide) hlt
    omega

theorem rcMachineQ_exists {l h : ℚ} (hl : (0 : ℝ) < l) (lh : (l : ℝ) < h) (hh : (h : ℝ) < 1)
    {k : ℕ} (pk : RCFull.Peak (l : ℝ) (h : ℝ) k) :
    ∃ (c B U : ℕ) (ε : ℝ), 0 < ε ∧ ∀ δ : ℚ, (δ : ℝ) ∈ Set.Ioc 0 ε → ∀ P [NeZero P],
      ∃ (H G K : ℕ) (e : RCFull.Memory B (RCFull.PeriodicMesh.rowCount U P H) ≃ Fin K),
        K ≤ c * (RCFull.M (δ : ℝ) / P + RCFull.L (δ : ℝ)) ∧
        ∀ w, RCFull.Valid (l : ℝ) (h : ℝ) (((h : ℝ) ^ k - (l : ℝ) ^ k) / 2 + (δ : ℝ)) w
          ((Checkpoint.output (RCFull.relabel (rcMachineQ B U P H k l h G) e)
            (Checkpoint.phase P) w : ℚ) : ℝ) := by
  obtain ⟨C⟩ := RCFull.calibration_exists hl lh hh pk
  have hrp : 0 < C.r := hl.trans C.lr
  have hrh : C.r < 1 := C.rs.trans (C.sh.trans hh)
  obtain ⟨d, cut⟩ := Filter.eventually_atTop.mp
    ((tendsto_pow_atTop_nhds_zero_of_lt_one hrp.le hrh).eventually_lt_const (Real.exp_pos (-1)))
  have hcontr : ((2 ^ d : ℕ) : ℝ) * Real.log C.r ≤ -1 := by
    have hlt := (Real.log_lt_log (pow_pos hrp _) (cut (2 ^ d) Nat.lt_two_pow_self.le)).le
    rw [Real.log_pow, Real.log_exp] at hlt
    exact hlt
  have hpow_cut : ∀ η : ℝ, 0 < η → C.r ^ (2 ^ d * RCFull.M η) ≤ η := by
    intro η hη
    have lc : -Real.log η ≤ (RCFull.M η : ℝ) := (Nat.le_ceil _).trans
      (by exact_mod_cast le_max_right 1 ⌈-Real.log η⌉₊)
    apply (Real.log_le_log_iff (pow_pos hrp _) hη).mp
    rw [Real.log_pow, Nat.cast_mul]
    nlinarith [mul_le_mul_of_nonneg_right hcontr (Nat.cast_nonneg (RCFull.M η))]
  have hM_half : ∀ η : ℝ, 0 < η → RCFull.M (η / 2) ≤ RCFull.M η + 1 := by
    intro η hη
    have hlog2 : Real.log 2 ≤ 1 := by linarith [Real.log_two_lt_d9]
    have hneg : -Real.log (η / 2) ≤ (-Real.log η) + 1 := by
      rw [Real.log_div hη.ne' (by norm_num)]
      linarith
    unfold RCFull.M
    rw [max_le_iff]
    constructor
    · exact le_trans (Nat.le_succ 1) (Nat.succ_le_succ (Nat.le_max_left 1 _))
    · refine Nat.ceil_le.mpr ?_
      have hceil : -Real.log η ≤ (⌈-Real.log η⌉₊ : ℝ) := Nat.le_ceil _
      have hmax : (⌈-Real.log η⌉₊ : ℝ) ≤ ((max 1 ⌈-Real.log η⌉₊ : ℕ) : ℝ) := by
        exact_mod_cast le_max_right 1 ⌈-Real.log η⌉₊
      rw [Nat.cast_add, Nat.cast_one]
      linarith [hneg, hceil, hmax]
  let c₀ : ℕ := 2 ^ (C.B + 1) * 2 * (24 * C.U) * 16
  let D : ℕ := 2 ^ d
  refine ⟨c₀ * (2 * D + d + 4), C.B, C.U, 1, zero_lt_one, ?_⟩
  intro δ hδ P inst
  have hδp : 0 < (δ : ℝ) := hδ.1
  let H : ℕ := D * RCFull.M ((δ : ℝ) / 2)
  have hH_cut : C.r ^ H ≤ (δ : ℝ) / 2 := hpow_cut ((δ : ℝ) / 2) (by positivity)
  let G : ℕ := ⌈8 * ((h : ℝ) - (l : ℝ)) / ((1 - (h : ℝ)) * (δ : ℝ))⌉₊ + 1
  have hG : 0 < G := Nat.succ_pos _
  have h1h : 0 < 1 - (h : ℝ) := sub_pos.mpr hh
  have hlip : (4 / (1 - (h : ℝ))) * (((h : ℝ) - (l : ℝ)) / (G : ℝ)) ≤ (δ : ℝ) / 2 := by
    have hceil : 8 * ((h : ℝ) - (l : ℝ)) / ((1 - (h : ℝ)) * (δ : ℝ)) ≤ (G : ℝ) := by
      have hnat : ⌈8 * ((h : ℝ) - (l : ℝ)) / ((1 - (h : ℝ)) * (δ : ℝ))⌉₊ ≤ G := Nat.le_succ _
      exact (Nat.le_ceil _).trans (by exact_mod_cast hnat)
    have hden : 0 < (1 - (h : ℝ)) * (δ : ℝ) := mul_pos h1h hδp
    have hG_r : (0 : ℝ) < G := by exact_mod_cast hG
    have hmul : 8 * ((h : ℝ) - (l : ℝ)) ≤ (G : ℝ) * ((1 - (h : ℝ)) * (δ : ℝ)) :=
      (div_le_iff₀ hden).mp hceil
    have hrew : (4 / (1 - (h : ℝ))) * (((h : ℝ) - (l : ℝ)) / (G : ℝ)) =
        (4 * ((h : ℝ) - (l : ℝ))) / ((1 - (h : ℝ)) * (G : ℝ)) := by
      field_simp [h1h.ne', hG_r.ne']
    rw [hrew, div_le_div_iff₀ (mul_pos h1h hG_r) (by norm_num)]
    linarith [hmul]
  let n := RCFull.PeriodicMesh.rowCount C.U P H
  let S := RCFull.Memory C.B n
  let e : S ≃ Fin (Fintype.card S) := Fintype.equivFin S
  refine ⟨H, G, Fintype.card S, e, ?_, ?_⟩
  · have hS_card : Fintype.card S = 2 ^ (C.B + 1) * 2 * (6 * n + 1) :=
      RCFull.memory_card C.B n
    have hP : 0 < P := NeZero.pos P
    have hH_log : H.log2 ≤ (RCFull.M (δ : ℝ)).log2 + d + 1 := by
      have hm := hM_half (δ : ℝ) hδp
      have hpos : RCFull.M (δ : ℝ) ≠ 0 := (RCFull.M_pos (δ : ℝ)).ne'
      have hm2 : RCFull.M ((δ : ℝ) / 2) ≤ 2 * RCFull.M (δ : ℝ) := by
        have := RCFull.M_pos (δ : ℝ)
        omega
      have hH2 : H ≤ 2 ^ (d + 1) * RCFull.M (δ : ℝ) := by
        dsimp only [H, D]
        rw [pow_succ, mul_assoc]
        exact Nat.mul_le_mul_left (2 ^ d) hm2
      have hmono := nat_log2_mono hH2
      rw [RCFull.log2_dilate (RCFull.M (δ : ℝ)) hpos (d + 1)] at hmono
      omega
    have hH_div : H / P ≤ 2 * D * (RCFull.M (δ : ℝ) / P) + 2 * D := by
      have hm := hM_half (δ : ℝ) hδp
      have hm2 : RCFull.M ((δ : ℝ) / 2) ≤ 2 * RCFull.M (δ : ℝ) := by
        have := RCFull.M_pos (δ : ℝ)
        omega
      have hH2 : H ≤ 2 * D * RCFull.M (δ : ℝ) := by
        dsimp only [H]
        nlinarith
      have hdiv1 : H / P ≤ (2 * D * RCFull.M (δ : ℝ)) / P := Nat.div_le_div_right hH2
      have mlt : RCFull.M (δ : ℝ) < (RCFull.M (δ : ℝ) / P + 1) * P := by
        simpa [mul_comm] using Nat.lt_mul_div_succ (RCFull.M (δ : ℝ)) hP
      have hdiv2 : (2 * D * RCFull.M (δ : ℝ)) / P ≤ 2 * D * (RCFull.M (δ : ℝ) / P + 1) := by
        exact (Nat.div_lt_iff_lt_mul hP).mpr (by
          have := Nat.mul_lt_mul_of_pos_left mlt (show 0 < 2 * D by positivity [Nat.two_pow_pos d])
          linarith) |>.le
      exact hdiv1.trans (hdiv2.trans_eq (Nat.mul_succ _ _))
    have hn_le : 6 * n + 1 ≤ 24 * C.U * 16 * ((2 * D + d + 4) * (RCFull.M (δ : ℝ) / P + RCFull.L (δ : ℝ))) := by
      dsimp only [n, RCFull.PeriodicMesh.rowCount, RCFull.L]
      let A := RCFull.M (δ : ℝ) / P + ((RCFull.M (δ : ℝ)).log2 + 1)
      let B := 2 * D + d + 4
      have hA : 1 ≤ A := Nat.succ_le_succ (Nat.zero_le _)
      have hB : 4 ≤ B := by dsimp only [B]; omega
      have hm_A : RCFull.M (δ : ℝ) / P ≤ A := Nat.le_add_right _ _
      have hl_A : (RCFull.M (δ : ℝ)).log2 + 1 ≤ A := Nat.le_add_left _ _
      have hlog_part : H.log2 + 2 ≤ 2 * (B * A) := by
        have h1 : (RCFull.M (δ : ℝ)).log2 + 1 ≤ 1 * A := by omega
        have h2 : d + 2 ≤ B * 1 := by dsimp only [B]; omega
        calc
          H.log2 + 2 ≤ ((RCFull.M (δ : ℝ)).log2 + 1) + (d + 2) := by omega
          _ ≤ 1 * A + B * 1 := add_le_add h1 h2
          _ ≤ B * A + B * A := add_le_add (Nat.mul_le_mul_right A (by omega)) (Nat.mul_le_mul_left B hA)
          _ = 2 * (B * A) := by ring
      have hdiv_part : 2 * (H / P + 1) ≤ 6 * (B * A) := by
        have hm1 : 2 * D * (RCFull.M (δ : ℝ) / P) ≤ B * A :=
          Nat.mul_le_mul (by dsimp only [B]; omega) hm_A
        have hm2 : 2 * D ≤ B * A := by
          calc
            2 * D ≤ B * 1 := by dsimp only [B]; omega
            _ ≤ B * A := Nat.mul_le_mul_left B hA
        have h1 : 1 ≤ B * A := by
          calc
            1 ≤ 4 * 1 := by decide
            _ ≤ B * A := Nat.mul_le_mul hB hA
        omega
      have hinner : H.log2 + 2 + 2 * (H / P + 1) ≤ 8 * (B * A) := by omega
      have hcu : 1 ≤ C.U := C.positive
      have hba : 1 ≤ B * A := by
        calc
          1 ≤ 4 * 1 := by decide
          _ ≤ B * A := Nat.mul_le_mul hB hA
      have h24 : 6 * (4 * C.U * (H.log2 + 2 + 2 * (H / P + 1))) ≤ 24 * C.U * 8 * (B * A) := by
        calc
          6 * (4 * C.U * (H.log2 + 2 + 2 * (H / P + 1)))
              = 24 * C.U * (H.log2 + 2 + 2 * (H / P + 1)) := by ring
          _ ≤ 24 * C.U * (8 * (B * A)) := Nat.mul_le_mul_left (24 * C.U) hinner
          _ = 24 * C.U * 8 * (B * A) := by ring
      have hone : 1 ≤ 24 * C.U * 8 * (B * A) := by
        calc
          1 ≤ 24 * 1 * 8 * 1 := by decide
          _ ≤ 24 * C.U * 8 * (B * A) :=
            Nat.mul_le_mul (Nat.mul_le_mul_right 8 (Nat.mul_le_mul_left 24 hcu)) hba
      have hcomb : 6 * (4 * C.U * (H.log2 + 2 + 2 * (H / P + 1))) + 1 ≤
          24 * C.U * 16 * (B * A) := by
        calc
          6 * (4 * C.U * (H.log2 + 2 + 2 * (H / P + 1))) + 1
              ≤ 24 * C.U * 8 * (B * A) + 24 * C.U * 8 * (B * A) := add_le_add h24 hone
          _ = 24 * C.U * 16 * (B * A) := by ring
      exact hcomb
    calc
      Fintype.card S = 2 ^ (C.B + 1) * 2 * (6 * n + 1) := hS_card
      _ ≤ 2 ^ (C.B + 1) * 2 *
          (24 * C.U * 16 * ((2 * D + d + 4) * (RCFull.M (δ : ℝ) / P + RCFull.L (δ : ℝ)))) :=
        Nat.mul_le_mul_left _ hn_le
      _ = c₀ * (2 * D + d + 4) * (RCFull.M (δ : ℝ) / P + RCFull.L (δ : ℝ)) := by
        dsimp only [c₀]
        ring
  · intro w
    rw [RCFull.relabel_output]
    exact rcMachineQ_safe hl lh hh pk C P H G hδp hG hH_cut hlip w

/-- General finite-precision dyadic table quantization: any `K`-state predictor
with real readouts can be replaced by a computable `(p + 1)`-bit integer lookup table
at extra error `2^(-p) ≤ δ`. -/
theorem dyadic_table_compression {C U : Type} {K : ℕ}
    (A : Checkpoint.Machine C (Fin K) U ℝ) (clk : ℕ → C)
    (f : List U → ℝ) (e δ : ℝ) (_hδ : 0 < δ) (p : ℕ) (hp : (2 : ℝ) ^ (-(p : ℤ)) ≤ δ)
    (safe : ∀ w, |f w - Checkpoint.output A clk w| ≤ e) :
    ∃ tbl : C → Fin K → ℤ,
      ((∀ c s, A.read c s ∈ Set.Icc (0 : ℝ) 1) →
        ∀ c s, 0 ≤ tbl c s ∧ tbl c s ≤ 2 ^ p) ∧
      ∀ w, |f w - ((dyadicValue p (tbl (clk w.length)
        (Checkpoint.run A clk 0 A.start w)) : ℚ) : ℝ)| ≤ e + δ := by
  let tbl : C → Fin K → ℤ := fun c s => ⌊(2 : ℝ) ^ p * A.read c s⌋
  refine ⟨tbl, fun hunit c s => ?_, fun w => ?_⟩
  · have hr := hunit c s
    have h2p : (0 : ℝ) < (2 : ℝ) ^ p := by positivity
    constructor
    · exact Int.floor_nonneg.mpr (mul_nonneg h2p.le hr.1)
    · have hle : (tbl c s : ℝ) ≤ (2 : ℝ) ^ p :=
        (Int.floor_le _).trans (mul_le_of_le_one_right h2p.le hr.2)
      exact_mod_cast hle
  · have hs := safe w
    let c := clk w.length
    let s := Checkpoint.run A clk 0 A.start w
    have h2p : (0 : ℝ) < (2 : ℝ) ^ p := by positivity
    have hdy : ((dyadicValue p (tbl c s) : ℚ) : ℝ) = ((tbl c s : ℤ) : ℝ) / (2 : ℝ) ^ p := by
      unfold dyadicValue
      push_cast
      rfl
    have hfl : ((tbl c s : ℤ) : ℝ) ≤ (2 : ℝ) ^ p * A.read c s := Int.floor_le _
    have hfu : (2 : ℝ) ^ p * A.read c s < ((tbl c s : ℤ) : ℝ) + 1 := Int.lt_floor_add_one _
    have hdiff : A.read c s - ((dyadicValue p (tbl c s) : ℚ) : ℝ) =
        ((2 : ℝ) ^ p * A.read c s - ((tbl c s : ℤ) : ℝ)) / (2 : ℝ) ^ p := by
      rw [hdy]
      field_simp [h2p.ne']
    have herr : |A.read c s - ((dyadicValue p (tbl c s) : ℚ) : ℝ)| ≤ δ := by
      rw [hdiff, abs_div, abs_of_pos h2p]
      have hnum : |(2 : ℝ) ^ p * A.read c s - ((tbl c s : ℤ) : ℝ)| ≤ 1 :=
        abs_le.mpr ⟨by linarith, by linarith⟩
      calc
        |(2 : ℝ) ^ p * A.read c s - ((tbl c s : ℤ) : ℝ)| / (2 : ℝ) ^ p
            ≤ 1 / (2 : ℝ) ^ p := div_le_div_of_nonneg_right hnum h2p.le
        _ = (2 : ℝ) ^ (-(p : ℤ)) := by rw [zpow_neg, zpow_natCast, one_div]
        _ ≤ δ := hp
    change |f w - A.read c s| ≤ e at hs
    exact (abs_sub_le (f w) (A.read c s) _).trans (add_le_add hs herr)

/-! ## Correctness and dyadic complexity of computable power-law machine -/

private theorem plRegisters_sum_le {P n : ℕ} (L : AgeLadder.Schedule P n)
    (r : PLRegisters L) (h : Bool) :
    (∑ j : Fin n × Bool, ((r j.1 j.2 h).val : ℝ)) ≤ 4 * (L.p n : ℝ) := by
  have hle_per (i : Fin n) (s : Bool) : ((r i s h).val : ℝ) ≤ 2 * (L.w i : ℝ) := by
    exact_mod_cast Nat.lt_succ_iff.mp (r i s h).isLt
  have hsplit : (∑ j : Fin n × Bool, ((r j.1 j.2 h).val : ℝ)) =
      ∑ i : Fin n, (((r i false h).val : ℝ) + ((r i true h).val : ℝ)) := by
    rw [Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp [add_comm]
  have hsum_w : (∑ i : Fin n, L.w i) = L.p n := by
    induction n with
    | zero => simpa using L.start.symm
    | succ m _ =>
      have ht (k : ℕ) (hk : k ≤ m + 1) : (∑ i ∈ Finset.range k, L.w i) = L.p k := by
        induction k with
        | zero => simpa using L.start.symm
        | succ j ihj =>
          rw [Finset.sum_range_succ, ihj (by omega), L.next]
      simpa [Fin.sum_univ_eq_sum_range] using ht (m + 1) le_rfl
  calc
    (∑ j : Fin n × Bool, ((r j.1 j.2 h).val : ℝ))
        = ∑ i : Fin n, (((r i false h).val : ℝ) + ((r i true h).val : ℝ)) := hsplit
    _ ≤ ∑ i : Fin n, (2 * (L.w i : ℝ) + 2 * (L.w i : ℝ)) :=
        Finset.sum_le_sum fun i _ => add_le_add (hle_per i false) (hle_per i true)
    _ = 4 * ∑ i : Fin n, (L.w i : ℝ) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => by ring
    _ = 4 * (L.p n : ℝ) := by
        have hcast : (∑ i : Fin n, (L.w i : ℝ)) = (L.p n : ℝ) := by exact_mod_cast hsum_w
        rw [hcast]

private theorem plPush_exact {P n : ℕ} [NeZero P] (L : AgeLadder.Schedule P n) (p : Fin P)
    (xs : List Bool) (event : Bool) :
    plPushCounts L (p + 1) (plEncodeCounts L (PowerLaw.entries L p 0 xs)) event =
    plEncodeCounts L (PowerLaw.entries L (p + 1) 0 (event :: xs)) := by
  have heq : plPushCounts L (p + 1) (plEncodeCounts L (PowerLaw.entries L p 0 xs)) event =
      PowerLaw.pushCounts L (p + 1) (PowerLaw.encodeCounts L (PowerLaw.entries L p 0 xs)) event := rfl
  rw [heq, PowerLaw.push_exact]
  rfl

private theorem plMachineQ_run {P n : ℕ} [NeZero P] (L : AgeLadder.Schedule P n)
    (H : ℕ) (mQ : ℚ) (wQ : Fin n → ℚ) (w : List Bool) :
    let initRegs := plEncodeCounts L (PowerLaw.entries L 0 0 (List.replicate H false))
    let A := plMachineQ L initRegs mQ wQ
    Checkpoint.run A (Checkpoint.phase P) 0 A.start w =
      (PowerLaw.newest w,
       plEncodeCounts L (PowerLaw.entries L (Checkpoint.phase P w.length) 0 (PowerLaw.older H w))) := by
  let initRegs := plEncodeCounts L (PowerLaw.entries L 0 0 (List.replicate H false))
  let A := plMachineQ L initRegs mQ wQ
  change Checkpoint.run A _ 0 A.start w = _
  induction w using List.reverseRecOn with
  | nil =>
    have z : Checkpoint.phase P 0 = 0 := by apply Fin.ext; simp [Checkpoint.phase]
    simp [Checkpoint.run, A, plMachineQ, initRegs, PowerLaw.newest, PowerLaw.older, PowerLaw.past, z]
  | append_singleton w u ih =>
    rw [PowerLaw.run_append, ih]
    simp [Checkpoint.run, A, plMachineQ, plPush_exact, PowerLaw.phase_succ,
      PowerLaw.newest_snoc, PowerLaw.older, PowerLaw.past_snoc]

private theorem plDot_eq_powerDot {P n : ℕ} [NeZero P] (L : AgeLadder.Schedule P n)
    (weight : Fin n → ℝ) (xs : List (PowerLaw.Atom n)) (h : Bool)
    (hcap : ∀ i s, xs.count (some (i, s), h) ≤ 2 * L.w i) :
    ∑ j : Fin n × Bool, weight j.1 * ((plEncodeCounts L xs j.1 j.2 h).val : ℝ) =
      (xs.map (PowerLaw.valueAtom weight h)).sum := by
  have hleft :
      (∑ j : Fin n × Bool, weight j.1 * ((plEncodeCounts L xs j.1 j.2 h).val : ℝ)) =
      ∑ j : Fin n × Bool, weight j.1 * (xs.count (some j, h) : ℝ) := by
    refine Finset.sum_congr rfl fun j _ => ?_
    unfold plEncodeCounts
    dsimp only
    rw [min_eq_left (hcap j.1 j.2)]
  rw [hleft]
  exact PowerLaw.eval_counts weight h xs

theorem plMachineQ_safe {a b δ εw : ℝ} (ha : 2 ≤ a) (hab : a < b) {P n : ℕ} [NeZero P]
    (L : AgeLadder.Schedule P n) (H : ℕ) (reach : H ≤ L.p n)
    (slack : PowerLaw.tail b (H + 1) ≤ δ / 2)
    (weight : Fin n → ℝ)
    (weights : ∀ p j (i : Fin n) s, PowerLaw.bucket L j p = some (i, s) →
      PowerLaw.powerWeight b (j + 1) ≤ weight i ∧ weight i ≤ PowerLaw.powerWeight a (j + 1))
    (mQ : ℚ) (wQ : Fin n → ℚ)
    (hmQ : |(mQ : ℝ) - PowerLaw.middle a b| ≤ δ / 4)
    (hwQ : ∀ i : Fin n, |(wQ i : ℝ) - weight i| ≤ εw) (hεw : 0 ≤ εw)
    (hw_err : εw * (4 * (L.p n : ℝ)) ≤ δ / 4) :
    let initRegs := plEncodeCounts L (PowerLaw.entries L 0 0 (List.replicate H false))
    ∀ w, PowerLaw.Accurate a b δ w
      ((Checkpoint.output (plMachineQ L initRegs mQ wQ) (Checkpoint.phase P) w : ℚ) : ℝ) := by
  intro initRegs w
  unfold Checkpoint.output
  rw [plMachineQ_run]
  dsimp only [plMachineQ]
  let r := plEncodeCounts L (PowerLaw.entries L (Checkpoint.phase P w.length) 0 (PowerLaw.older H w))
  have hcast_out :
      ((plReflectQ (PowerLaw.newest w) (mQ - plDotQ L wQ r (PowerLaw.newest w)) : ℚ) : ℝ) =
      PowerLaw.reflect (PowerLaw.newest w)
        ((mQ : ℝ) - ((plDotQ L wQ r (PowerLaw.newest w) : ℚ) : ℝ)) := by
    unfold plReflectQ PowerLaw.reflect
    cases PowerLaw.newest w <;> simp
  rw [hcast_out]
  have hmid :
      (mQ : ℝ) - ((plDotQ L wQ r (PowerLaw.newest w) : ℚ) : ℝ) =
      PowerLaw.middle a b -
        (((plDotQ L wQ r (PowerLaw.newest w) : ℚ) : ℝ) + (PowerLaw.middle a b - (mQ : ℝ))) := by
    ring
  rw [hmid, PowerLaw.correction_iff ha hab.le]
  have hcap : ∀ i s, (PowerLaw.entries L (Checkpoint.phase P w.length) 0
      (PowerLaw.older H w)).count (some (i, s), PowerLaw.newest w) ≤ 2 * L.w i := by
    intro i s
    have := PowerLaw.count_capacity L (Checkpoint.phase P w.length) i s (PowerLaw.newest w)
      (PowerLaw.older H w) 0
    omega
  let dotR : ℝ :=
    ((PowerLaw.entries L (Checkpoint.phase P w.length) 0 (PowerLaw.older H w)).map
      (PowerLaw.valueAtom weight (PowerLaw.newest w))).sum
  have hdot_eq : dotR = ∑ j : Fin n × Bool, weight j.1 * ((r j.1 j.2 (PowerLaw.newest w)).val : ℝ) :=
    (plDot_eq_powerDot L weight _ (PowerLaw.newest w) hcap).symm
  have hdotQ_cast :
      ((plDotQ L wQ r (PowerLaw.newest w) : ℚ) : ℝ) =
      ∑ j : Fin n × Bool, (wQ j.1 : ℝ) * ((r j.1 j.2 (PowerLaw.newest w)).val : ℝ) := by
    unfold plDotQ
    push_cast
    rfl
  have hdot_diff : |((plDotQ L wQ r (PowerLaw.newest w) : ℚ) : ℝ) - dotR| ≤ δ / 4 := by
    rw [hdotQ_cast, hdot_eq, ← Finset.sum_sub_distrib]
    calc
      |∑ j : Fin n × Bool, ((wQ j.1 : ℝ) * ((r j.1 j.2 (PowerLaw.newest w)).val : ℝ) -
          weight j.1 * ((r j.1 j.2 (PowerLaw.newest w)).val : ℝ))|
          ≤ ∑ j : Fin n × Bool, |((wQ j.1 : ℝ) - weight j.1) *
              ((r j.1 j.2 (PowerLaw.newest w)).val : ℝ)| := by
            refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
            have : (wQ j.1 : ℝ) * ((r j.1 j.2 (PowerLaw.newest w)).val : ℝ) -
                weight j.1 * ((r j.1 j.2 (PowerLaw.newest w)).val : ℝ) =
                ((wQ j.1 : ℝ) - weight j.1) * ((r j.1 j.2 (PowerLaw.newest w)).val : ℝ) := by ring
            rw [this]
      _ = ∑ j : Fin n × Bool, |(wQ j.1 : ℝ) - weight j.1| *
            ((r j.1 j.2 (PowerLaw.newest w)).val : ℝ) := by
          refine Finset.sum_congr rfl fun j _ => ?_
          simp only [abs_mul, Nat.abs_cast]
      _ ≤ ∑ j : Fin n × Bool, εw * ((r j.1 j.2 (PowerLaw.newest w)).val : ℝ) :=
          Finset.sum_le_sum fun j _ =>
            mul_le_mul_of_nonneg_right (hwQ j.1) (Nat.cast_nonneg _)
      _ = εw * ∑ j : Fin n × Bool, ((r j.1 j.2 (PowerLaw.newest w)).val : ℝ) := by
          rw [Finset.mul_sum]
      _ ≤ εw * (4 * (L.p n : ℝ)) :=
          mul_le_mul_of_nonneg_left (plRegisters_sum_le L r (PowerLaw.newest w)) hεw
      _ ≤ δ / 4 := hw_err
  have hdata := PowerLaw.report_entries (by linarith : 0 < a) (by linarith : 0 < b) L H reach weight weights
    (Checkpoint.phase P w.length) 0 (PowerLaw.older H w) (PowerLaw.newest w) (by simp [PowerLaw.older])
  simp only [Nat.zero_add, PowerLaw.selected_older, Nat.zero_le, max_eq_left] at hdata
  have h1 := (abs_le.mp hdot_diff).1
  have h2 := (abs_le.mp hdot_diff).2
  have hm1 := (abs_le.mp hmQ).1
  have hm2 := (abs_le.mp hmQ).2
  constructor <;> linarith [hdata.1, hdata.2, slack]

private theorem dyadic_floor_err (p : ℕ) (x : ℝ) :
    |((dyadicValue p ⌊(2 : ℝ) ^ p * x⌋ : ℚ) : ℝ) - x| ≤ (2 : ℝ) ^ (-(p : ℤ)) := by
  have h2p : (0 : ℝ) < (2 : ℝ) ^ p := by positivity
  have hdy : ((dyadicValue p ⌊(2 : ℝ) ^ p * x⌋ : ℚ) : ℝ) =
      ((⌊(2 : ℝ) ^ p * x⌋ : ℤ) : ℝ) / (2 : ℝ) ^ p := by
    unfold dyadicValue; push_cast; rfl
  have hfl : ((⌊(2 : ℝ) ^ p * x⌋ : ℤ) : ℝ) ≤ (2 : ℝ) ^ p * x := Int.floor_le _
  have hfu : (2 : ℝ) ^ p * x < ((⌊(2 : ℝ) ^ p * x⌋ : ℤ) : ℝ) + 1 := Int.lt_floor_add_one _
  have hdiff : ((dyadicValue p ⌊(2 : ℝ) ^ p * x⌋ : ℚ) : ℝ) - x =
      (((⌊(2 : ℝ) ^ p * x⌋ : ℤ) : ℝ) - (2 : ℝ) ^ p * x) / (2 : ℝ) ^ p := by
    rw [hdy]; field_simp [h2p.ne']
  rw [hdiff, abs_div, abs_of_pos h2p]
  have hnum : |((⌊(2 : ℝ) ^ p * x⌋ : ℤ) : ℝ) - (2 : ℝ) ^ p * x| ≤ 1 :=
    abs_le.mpr ⟨by linarith, by linarith⟩
  calc
    |((⌊(2 : ℝ) ^ p * x⌋ : ℤ) : ℝ) - (2 : ℝ) ^ p * x| / (2 : ℝ) ^ p
        ≤ 1 / (2 : ℝ) ^ p := div_le_div_of_nonneg_right hnum h2p.le
    _ = (2 : ℝ) ^ (-(p : ℤ)) := by rw [zpow_neg, zpow_natCast, one_div]

private theorem floor_two_pow_le (p : ℕ) {x : ℝ} (hx : x ≤ 1) :
    ⌊(2 : ℝ) ^ p * x⌋ ≤ (2 ^ p : ℤ) := by
  have hf : ((⌊(2 : ℝ) ^ p * x⌋ : ℤ) : ℝ) ≤ (2 : ℝ) ^ p * x := Int.floor_le _
  have hm : (2 : ℝ) ^ p * x ≤ ((2 ^ p : ℕ) : ℝ) := by
    simpa [Nat.cast_pow] using mul_le_of_le_one_right (by positivity : (0 : ℝ) ≤ (2 : ℝ) ^ p) hx
  have hle : ((⌊(2 : ℝ) ^ p * x⌋ : ℤ) : ℝ) ≤ ((2 ^ p : ℤ) : ℝ) := by
    simpa [Nat.cast_pow] using hf.trans hm
  exact Int.cast_le.mp hle

/-- For every power-law interval `[a, b]` (`2 ≤ a < b`) and horizon `H ≥ 2` with
`tail b H ≤ δ / 2`, there exists a computable `ℚ`-valued autonomous machine obtained
from `plMachineQ` whose decoder table stores `n + 1 = O_{a,b}(log log H)` dyadic
rationals of `p + 1 = O_{a,b}(log H)` bits each (total decoder table `O_{a,b}(log H · log log H)` bits). -/
theorem plMachineQ_dyadic_exists {a b : ℝ} (ha : 2 ≤ a) (hab : a < b) :
    ∃ C : ℕ, ∀ (H : ℕ) (δ : ℝ), 2 ≤ H → PowerLaw.tail b H ≤ δ / 2 →
      ∃ (K n p : ℕ) (mZ : ℤ) (wZ : Fin n → ℤ) (A : Checkpoint.Autonomous (Fin K) Bool ℚ),
        K ≤ 2 ^ (C * (H.log2 + 1)) ∧
        n ≤ C * (Nat.log2 (H.log2 + 2) + 1) ∧
        p ≤ C * (H.log2 + 1) ∧
        0 ≤ mZ ∧ mZ ≤ 2 ^ p ∧
        (∀ i : Fin n, 0 ≤ wZ i ∧ wZ i ≤ 2 ^ p) ∧
        ∀ w, PowerLaw.Accurate a b δ w ((Checkpoint.output A (fun _ => ()) w : ℚ) : ℝ) := by
  have b0 : 0 < b := by linarith
  obtain ⟨r, hr, hb⟩ :=
    exists_between ((one_lt_div (by linarith : 0 < a + 1)).mpr (by linarith : a + 1 < b + 1))
  obtain ⟨N, assemble⟩ := PowerLaw.power_weights ha hab hr hb
  obtain ⟨C_k, hcard⟩ := PowerLaw.histogram_bit_budget hr N
  have lr_pos : 0 < Real.log r := Real.log_pos hr
  let B_b : ℕ := ⌈b⌉₊ + 1
  let N_bits : ℕ := Nat.log2 (N + 1) + 1
  let C_n : ℕ := N + ⌈Real.log 2 / Real.log r⌉₊ + 2
  let C_p : ℕ := B_b + N_bits + 2 * C_n + 9
  let C : ℕ := max C_k (max C_n C_p)
  refine ⟨C, fun H δ hH2 htail => ?_⟩
  have hH_pos : 0 < H := by omega
  have htail_nn : 0 < PowerLaw.tail b H := PowerLaw.tail_pos b H
  have hδ_pos : 0 < δ := by linarith
  let cap := H.log2 + 1
  have hcap_pos : 1 ≤ cap := Nat.succ_pos _
  let P := 2 ^ cap
  have : NeZero P := ⟨(Nat.two_pow_pos _).ne'⟩
  let G := PowerLaw.depth r H
  let n := N + (G + 1)
  let L := PowerLaw.shifted hr cap N n
  have hcutoff : H ≤ L.p n := by
    have h := PowerLaw.mesh_cutoff hr H cap (P := P) (Nat.two_pow_pos _) le_rfl
    have small : H < P := Nat.lt_log2_self
    simp only [Nat.div_eq_of_lt small, Nat.zero_add] at h
    change H ≤ min (N + (G + 1)) N + PowerLaw.meshStart r cap ((N + (G + 1)) - N)
    simpa [G] using h.trans (Nat.le_add_left _ N)
  obtain ⟨weight, weights⟩ := assemble cap n
  have localWeight (p : Fin P) (j : ℕ) (i : Fin n) (s : Bool)
      (eq : PowerLaw.bucket L j p = some (i, s)) :
      PowerLaw.powerWeight b (j + 1) ≤ weight i ∧ weight i ≤ PowerLaw.powerWeight a (j + 1) := by
    have spec := PowerLaw.bucket_spec L p j
    rw [eq] at spec
    exact weights i j spec.1 spec.2.1 spec.2.2
  have hn_loglog : n ≤ C_n * (Nat.log2 (H.log2 + 2) + 1) := by
    have hpow2 : (H.log2 + 1 : ℝ) ≤ (2 : ℝ) ^ (Nat.log2 (H.log2 + 2) + 1) := by
      have hm : H.log2 + 1 ≤ H.log2 + 2 := by omega
      have hlt : H.log2 + 2 < 2 ^ (Nat.log2 (H.log2 + 2) + 1) := Nat.lt_log2_self
      exact_mod_cast (hm.trans hlt.le)
    have hdiv : Real.log (H.log2 + 1 : ℝ) / Real.log r ≤
        ↑(Nat.log2 (H.log2 + 2) + 1) * (Real.log 2 / Real.log r) := by
      have hlog := Real.log_le_log (by positivity : (0 : ℝ) < H.log2 + 1) hpow2
      rw [Real.log_pow] at hlog
      rw [div_le_iff₀ lr_pos]
      calc
        Real.log (H.log2 + 1 : ℝ) ≤ ↑(Nat.log2 (H.log2 + 2) + 1) * Real.log 2 := hlog
        _ = (↑(Nat.log2 (H.log2 + 2) + 1) * (Real.log 2 / Real.log r)) * Real.log r := by
          field_simp [lr_pos.ne']
    have hG_bound : G ≤ ⌈Real.log 2 / Real.log r⌉₊ * (Nat.log2 (H.log2 + 2) + 1) + 1 := by
      dsimp only [G, PowerLaw.depth]
      have hceil : Real.log ((H.log2 : ℝ) + 1) / Real.log r ≤
          ((⌈Real.log 2 / Real.log r⌉₊ * (Nat.log2 (H.log2 + 2) + 1) : ℕ) : ℝ) := by
        have hlc : Real.log 2 / Real.log r ≤ (⌈Real.log 2 / Real.log r⌉₊ : ℝ) := Nat.le_ceil _
        have hm0 : (0 : ℝ) ≤ (Nat.log2 (H.log2 + 2) + 1 : ℕ) := Nat.cast_nonneg _
        have hprod := mul_le_mul_of_nonneg_left hlc hm0
        have hcast : ((⌈Real.log 2 / Real.log r⌉₊ * (Nat.log2 (H.log2 + 2) + 1) : ℕ) : ℝ) =
            ((Nat.log2 (H.log2 + 2) + 1 : ℕ) : ℝ) * (⌈Real.log 2 / Real.log r⌉₊ : ℝ) := by
          push_cast; ring
        rw [hcast]
        have hdiv' : Real.log ((H.log2 : ℝ) + 1) / Real.log r ≤
            ((Nat.log2 (H.log2 + 2) + 1 : ℕ) : ℝ) * (Real.log 2 / Real.log r) := by
          simpa [Nat.cast_add, Nat.cast_one] using hdiv
        exact hdiv'.trans hprod
      exact (Nat.ceil_le.mpr (by simpa [Nat.cast_add, Nat.cast_one] using hceil)).trans (Nat.le_succ _)
    have h1 : 1 ≤ Nat.log2 (H.log2 + 2) + 1 := Nat.succ_pos _
    dsimp only [n, C_n]
    nlinarith
  have hlog2_H : 1 ≤ H.log2 := by
    by_contra! hz
    have h0 : H.log2 = 0 := by omega
    have hlt : H < 2 ^ (H.log2 + 1) := Nat.lt_log2_self
    rw [h0] at hlt
    omega
  have hloglog_le : Nat.log2 (H.log2 + 2) + 1 ≤ 2 * (H.log2 + 1) := by
    have hm : 2 ^ (Nat.log2 (H.log2 + 2)) ≤ H.log2 + 2 :=
      Nat.log2_self_le (by omega)
    have hlin : Nat.log2 (H.log2 + 2) < 2 ^ (Nat.log2 (H.log2 + 2)) :=
      Nat.lt_two_pow_self
    omega
  have hn_le_logH : n ≤ 2 * C_n * cap := by
    dsimp only [cap]
    exact hn_loglog.trans ((Nat.mul_le_mul_left C_n hloglog_le).trans_eq (by ring))
  have hLp_bound : L.p n ≤ N + n * P := by
    have hm (m : ℕ) : PowerLaw.meshStart r cap m ≤ m * P := by
      induction m with
      | zero => simp [PowerLaw.meshStart]
      | succ m ihm =>
        rw [PowerLaw.meshStart, Finset.sum_range_succ]
        have hw : PowerLaw.meshWidth r cap m ≤ P := by
          unfold PowerLaw.meshWidth P
          exact Nat.pow_le_pow_right (by decide) (min_le_left _ _)
        dsimp only [PowerLaw.meshStart] at ihm
        nlinarith [Nat.succ_mul m P]
    change min n N + PowerLaw.meshStart r cap (n - N) ≤ N + n * P
    exact add_le_add (min_le_right _ _) ((hm (n - N)).trans (Nat.mul_le_mul_right P (Nat.sub_le n N)))
  have hn_le_pow : n ≤ 2 ^ ((2 * C_n + 1) * cap) := by
    have hlin : 2 * C_n * cap < 2 ^ (2 * C_n * cap) := Nat.lt_two_pow_self
    have hlt2 : 2 * C_n * cap ≤ (2 * C_n + 1) * cap := by nlinarith
    exact hn_le_logH.trans (hlin.le.trans (Nat.pow_le_pow_right (by decide) hlt2))
  have hN_le_pow : N + 1 ≤ 2 ^ (N_bits * cap) := by
    have h1 : N + 1 < 2 ^ N_bits := Nat.lt_log2_self
    have h2 : 2 ^ N_bits ≤ 2 ^ (N_bits * cap) :=
      Nat.pow_le_pow_right (by decide) (Nat.le_mul_of_pos_right N_bits hcap_pos)
    exact h1.le.trans h2
  let p : ℕ := C_p * cap
  have two_pow_le_real : ∀ {x y : ℕ}, x ≤ y → (2 : ℝ) ^ x ≤ (2 : ℝ) ^ y := by
    intro x y hxy
    exact pow_le_pow_right₀ (by norm_num : (1 : ℝ) ≤ 2) hxy
  have hp_big : 16 * (4 * (L.p n : ℝ) + 1) / δ ≤ (2 : ℝ) ^ p := by
    have hL_pow : L.p n + 1 ≤ 2 ^ ((N_bits + 2 * C_n + 3) * cap) := by
      have hmul : n * P ≤ 2 ^ ((2 * C_n + 1) * cap) * 2 ^ cap :=
        Nat.mul_le_mul_right P hn_le_pow
      rw [← pow_add] at hmul
      have ha1 : N + 1 ≤ 2 ^ ((N_bits + 2 * C_n + 2) * cap) := by
        refine hN_le_pow.trans (Nat.pow_le_pow_right (by decide) ?_)
        nlinarith
      have hb1 : n * P ≤ 2 ^ ((N_bits + 2 * C_n + 2) * cap) := by
        refine hmul.trans (Nat.pow_le_pow_right (by decide) ?_)
        nlinarith
      calc
        L.p n + 1 ≤ (N + 1) + n * P := by omega
        _ ≤ 2 ^ ((N_bits + 2 * C_n + 2) * cap) + 2 ^ ((N_bits + 2 * C_n + 2) * cap) :=
            add_le_add ha1 hb1
        _ = 2 ^ ((N_bits + 2 * C_n + 2) * cap + 1) := by rw [pow_succ']; ring
        _ ≤ 2 ^ ((N_bits + 2 * C_n + 3) * cap) := by
            apply Nat.pow_le_pow_right (by decide)
            nlinarith
    have hinv_delta : 1 / δ ≤ (2 : ℝ) ^ (B_b * cap) := by
      have hH_P : (H : ℝ) + 1 ≤ (P : ℝ) := by
        have hlt : H + 1 ≤ P := Nat.lt_log2_self
        exact_mod_cast hlt
      have hb_le : b ≤ (B_b : ℝ) := by
        dsimp only [B_b]
        exact (Nat.le_ceil b).trans (by exact_mod_cast Nat.le_succ _)
      have hinv1 : 1 / δ ≤ ((H : ℝ) + 1) ^ b := by
        have h2 : 2 * PowerLaw.tail b H ≤ δ := by linarith
        have hpos : (0 : ℝ) < ((H : ℝ) + 1) ^ b := by positivity
        have hrp : ((H : ℝ) + 1) ^ (-b) * ((H : ℝ) + 1) ^ b = 1 := by
          rw [← Real.rpow_add (by positivity), neg_add_cancel, Real.rpow_zero]
        have hle1 : 1 ≤ δ * ((H : ℝ) + 1) ^ b := by
          have hm : 2 ≤ δ * ((H : ℝ) + 1) ^ b := by
            calc
              (2 : ℝ) = (2 * ((H : ℝ) + 1) ^ (-b)) * ((H : ℝ) + 1) ^ b := by
                rw [mul_assoc, hrp, mul_one]
              _ ≤ δ * ((H : ℝ) + 1) ^ b :=
                mul_le_mul_of_nonneg_right h2 hpos.le
          exact le_trans one_le_two hm
        rw [div_le_iff₀ hδ_pos]
        linarith [hle1]
      have hpow_b : ((H : ℝ) + 1) ^ b ≤ (P : ℝ) ^ (B_b : ℝ) := by
        have hP1 : (1 : ℝ) ≤ (P : ℝ) := by exact_mod_cast Nat.one_le_pow _ 2 (by decide)
        calc
          ((H : ℝ) + 1) ^ b ≤ (P : ℝ) ^ b := Real.rpow_le_rpow (by positivity) hH_P b0.le
          _ ≤ (P : ℝ) ^ (B_b : ℝ) := Real.rpow_le_rpow_of_exponent_le hP1 hb_le
      have hP_eq : (P : ℝ) ^ (B_b : ℝ) = (2 : ℝ) ^ (B_b * cap) := by
        dsimp only [P]
        rw [Real.rpow_natCast, Nat.cast_pow, Nat.cast_ofNat, ← pow_mul, mul_comm]
      exact hinv1.trans (hpow_b.trans_eq hP_eq)
    have hL_r : 16 * (4 * (L.p n : ℝ) + 1) ≤ (2 : ℝ) ^ ((N_bits + 2 * C_n + 9) * cap) := by
      have h1 : 16 * (4 * (L.p n : ℝ) + 1) ≤ 64 * ((L.p n : ℝ) + 1) := by linarith
      have h2 : (L.p n : ℝ) + 1 ≤ (2 : ℝ) ^ ((N_bits + 2 * C_n + 3) * cap) := by
        have hcast : ((L.p n + 1 : ℕ) : ℝ) ≤ ((2 ^ ((N_bits + 2 * C_n + 3) * cap) : ℕ) : ℝ) :=
          Nat.cast_le.mpr hL_pow
        simpa [Nat.cast_add, Nat.cast_one, Nat.cast_pow] using hcast
      have h64 : (64 : ℝ) = (2 : ℝ) ^ 6 := by norm_num
      have h3 : (64 : ℝ) * ((L.p n : ℝ) + 1) ≤ (2 : ℝ) ^ (6 + (N_bits + 2 * C_n + 3) * cap) := by
        rw [h64]
        conv_rhs => rw [pow_add]
        exact mul_le_mul_of_nonneg_left h2 (by positivity)
      have hexp : 6 + (N_bits + 2 * C_n + 3) * cap ≤ (N_bits + 2 * C_n + 9) * cap := by
        have h6 : 6 ≤ 6 * cap := Nat.le_mul_of_pos_right 6 hcap_pos
        linarith
      exact h1.trans (h3.trans (two_pow_le_real hexp))
    have hmul : 16 * (4 * (L.p n : ℝ) + 1) / δ = 16 * (4 * (L.p n : ℝ) + 1) * (1 / δ) := by ring
    rw [hmul]
    calc
      16 * (4 * (L.p n : ℝ) + 1) * (1 / δ)
          ≤ (2 : ℝ) ^ ((N_bits + 2 * C_n + 9) * cap) * (2 : ℝ) ^ (B_b * cap) :=
        mul_le_mul hL_r hinv_delta (by positivity) (by positivity)
      _ = (2 : ℝ) ^ ((N_bits + 2 * C_n + 9) * cap + B_b * cap) := by rw [← pow_add]
      _ = (2 : ℝ) ^ p := by
        congr 1
        dsimp only [p, C_p]
        ring
  have hp_step : (2 : ℝ) ^ (-(p : ℤ)) ≤ δ / (16 * (4 * (L.p n : ℝ) + 1)) := by
    have h2p : (0 : ℝ) < (2 : ℝ) ^ p := by positivity
    have hden : 0 < 16 * (4 * (L.p n : ℝ) + 1) := by positivity
    rw [zpow_neg, zpow_natCast, inv_eq_one_div, div_le_div_iff₀ h2p hden]
    have hbig := (div_le_iff₀ hδ_pos).mp hp_big
    linarith [hbig]
  have hp_half : (2 : ℝ) ^ (-(p : ℤ)) ≤ δ / 4 := by
    have h1 : δ / (16 * (4 * (L.p n : ℝ) + 1)) ≤ δ / 4 := by
      rw [div_le_div_iff₀ (by positivity) (by norm_num)]
      have hnn : (0 : ℝ) ≤ (L.p n : ℝ) := Nat.cast_nonneg _
      nlinarith [hnn, hδ_pos]
    exact hp_step.trans h1
  let εw : ℝ := (2 : ℝ) ^ (-(p : ℤ))
  have hεw_err : εw * (4 * (L.p n : ℝ)) ≤ δ / 4 := by
    have h0 : 0 ≤ εw := by positivity
    have h1 : εw * (4 * (L.p n : ℝ)) ≤ εw * (4 * (L.p n : ℝ) + 1) := by
      exact mul_le_mul_of_nonneg_left (by linarith) h0
    have h2 : εw * (4 * (L.p n : ℝ) + 1) ≤ δ / 16 := by
      have hmul := mul_le_mul_of_nonneg_right hp_step (by positivity : 0 ≤ 4 * (L.p n : ℝ) + 1)
      have heq : δ / (16 * (4 * (L.p n : ℝ) + 1)) * (4 * (L.p n : ℝ) + 1) = δ / 16 := by
        have hne : (4 * (L.p n : ℝ) + 1 : ℝ) ≠ 0 := by positivity
        field_simp [hne]
      exact hmul.trans_eq heq
    exact h1.trans (h2.trans (by linarith))
  let mZ : ℤ := ⌊(2 : ℝ) ^ p * PowerLaw.middle a b⌋
  let wZ : Fin n → ℤ := fun i => ⌊(2 : ℝ) ^ p * weight i⌋
  let mQ : ℚ := dyadicValue p mZ
  let wQ : Fin n → ℚ := fun i => dyadicValue p (wZ i)
  have hmiddle_unit : PowerLaw.middle a b ∈ Set.Icc (0 : ℝ) 1 := by
    have h1 : PowerLaw.tail a 1 ∈ Set.Icc (0 : ℝ) 1 :=
      ⟨(PowerLaw.tail_pos a 1).le, by
        unfold PowerLaw.tail
        exact Real.rpow_le_one_of_one_le_of_nonpos (by norm_num) (by linarith)⟩
    have h2 : PowerLaw.tail b 1 ∈ Set.Icc (0 : ℝ) 1 :=
      ⟨(PowerLaw.tail_pos b 1).le, by
        unfold PowerLaw.tail
        exact Real.rpow_le_one_of_one_le_of_nonpos (by norm_num) (by linarith)⟩
    unfold PowerLaw.middle
    constructor
    · exact div_nonneg (add_nonneg h1.1 h2.1) (by norm_num)
    · rw [div_le_one (by norm_num : (0 : ℝ) < 2)]
      exact (add_le_add h1.2 h2.2).trans_eq (by norm_num)
  have hweight_unit (i : Fin n) : weight i ∈ Set.Icc (0 : ℝ) 1 := by
    have hlt : L.p i < L.p i + 2 * L.w i :=
      Nat.lt_add_of_pos_right (Nat.mul_pos (by decide : 0 < 2) (L.positive i))
    have hw := weights i (L.p i) le_rfl hlt (fun _ => rfl)
    have h0 : 0 ≤ PowerLaw.powerWeight b (L.p i + 1) := (PowerLaw.weight_pos b0 _).le
    have h1 : PowerLaw.powerWeight a (L.p i + 1) ≤ 1 := by
      have ha_t := (PowerLaw.tail_pos a (L.p i + 1 + 1)).le
      have htle : PowerLaw.tail a (L.p i + 1) ≤ 1 := by
        unfold PowerLaw.tail
        exact Real.rpow_le_one_of_one_le_of_nonpos (by linarith) (by linarith)
      unfold PowerLaw.powerWeight
      exact sub_le_iff_le_add.mpr (htle.trans (le_add_of_nonneg_right ha_t))
    exact ⟨h0.trans hw.1, hw.2.trans h1⟩
  let initRegs := plEncodeCounts L (PowerLaw.entries L 0 0 (List.replicate H false))
  let M := plMachineQ L initRegs mQ wQ
  let U := Checkpoint.internalize M
  let S := Fin P × (Bool × PLRegisters L)
  let E := Fintype.equivFin S
  let A := RCFull.relabel U E
  refine ⟨Fintype.card S, n, p, mZ, wZ, A, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · have hcard_eq : Fintype.card S = Fintype.card (Fin (2 ^ cap) × (Bool × PowerLaw.Registers L)) := rfl
    rw [hcard_eq]
    refine (hcard H).trans (Nat.pow_le_pow_right (by decide) ?_)
    exact Nat.mul_le_mul_right cap (le_max_left _ _)
  · exact hn_loglog.trans (Nat.mul_le_mul_right _ (le_trans (le_max_left _ _) (le_max_right _ _)))
  · exact Nat.mul_le_mul_right cap (le_trans (le_max_right _ _) (le_max_right _ _))
  · exact Int.floor_nonneg.mpr (mul_nonneg (by positivity) hmiddle_unit.1)
  · exact floor_two_pow_le p hmiddle_unit.2
  · intro i
    exact ⟨Int.floor_nonneg.mpr (mul_nonneg (by positivity) (hweight_unit i).1),
      floor_two_pow_le p (hweight_unit i).2⟩
  · intro w
    have hrel : Checkpoint.output A (fun _ => ()) w = Checkpoint.output M (Checkpoint.phase P) w := by
      dsimp only [A, U]
      rw [RCFull.relabel_output, RCFull.internal_output]
    rw [hrel]
    exact plMachineQ_safe ha hab L H hcutoff ((PowerLaw.tail_le b0.le (Nat.le_succ H)).trans htail)
      weight localWeight mQ wQ ((dyadic_floor_err p (PowerLaw.middle a b)).trans hp_half)
      (fun i => dyadic_floor_err p (weight i)) (by positivity) hεw_err w

end RealProofs

#print axioms gridMaxAuxQ_le
#print axioms gridMaxAuxQ_mem
#print axioms upperCurve_lipschitz
#print axioms rcMachineQ_safe
#print axioms rcMachineQ_exists
#print axioms dyadic_table_compression
#print axioms plMachineQ_safe
#print axioms plMachineQ_dyadic_exists

end ComputableDecoders
