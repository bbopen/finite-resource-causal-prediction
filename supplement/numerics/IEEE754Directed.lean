import FloatLib.Floats.Formats.BinaryInterchange.Format.Catalog
import FloatLib.Floats.Formats.BinaryInterchange.DirectedSemantics.Addition
import FloatLib.Floats.Formats.BinaryInterchange.DirectedSemantics.Subtraction
import FloatLib.Floats.Formats.BinaryInterchange.DirectedSemantics.Multiplication
import FloatLib.Floats.Formats.BinaryInterchange.DirectedSemantics.Division
import FloatLib.Floats.Formats.BinaryInterchange.DirectedSemantics.Exact
import FloatLib.Floats.Formats.BinaryInterchange.IntervalSemantics
import FloatLib.Floats.Formats.BinaryInterchange.Arithmetic.Constants

/-!
# IEEE-754 `binary64` Directed-Rounding Formalization via FloatLib

Formalizes the finite-precision IEEE-754 `binary64` arithmetic routines used across Part VI:
- Exact 53-bit integer representability (`mu_scaled < 2^52`, `biascheck.cpp` reaction rates)
- Hardware directed-rounding self-checks (`1 + 2^{-53}` and sub-half-ULP probes under `.up`/`.down`/`.nearest`)
- Exact rational matrix and initial-box bracket generation (`[lo, hi]` via `.down`/`.up` division)
- Outward-rounded `binary64` intervals, sequential and binary-tree CSR dot products, and matrix-vector enclosures
- Upward-rounded Horner polynomial evaluation and `p53` generator-row residuals
- Exponent-normalized `ScaledInterval64` multiplication, binary powering, and `denorm_min` underflow guard
-/

namespace IEEE754Directed

open FloatLib.Floats
open FloatLib.Floats.Formats.BinaryInterchange
open FloatLib.Floats.Formats.Flocq

abbrev Bin64 : FloatFormat := FloatFormat.binary64

lemma bin64_isIEEE : Bin64.isIEEE = true := FloatFormat.isIEEE_binary64

lemma bpow_eq_two_zpow (e : ℤ) :
    Model.bpow e = (2 : ℝ) ^ e := by
  change bpow FloatLib.Numerics.binaryRadix e = (2 : ℝ) ^ e
  simp [bpow, FloatLib.Numerics.binaryRadix, FloatLib.Numerics.Radix.toReal]

lemma flocq_bpow_eq_two_zpow (e : ℤ) :
    bpow FloatLib.Numerics.binaryRadix e = (2 : ℝ) ^ e :=
  bpow_eq_two_zpow e

lemma toReal_posMaxFinite_bin64_eq :
    Model.toReal (Model.posMaxFinite Bin64) =
      (((2 ^ 53 - 1 : ℕ) : ℝ)) * (2 : ℝ) ^ (971 : ℤ) := by
  exact Model.toReal_posMaxFinite_of_eq Bin64 (significand := 2 ^ 53 - 1) (exponent := 971)
    (by decide) (by decide)

lemma two_pow_53_le_toReal_posMaxFinite :
    ((2 ^ 53 : ℕ) : ℝ) ≤ Model.toReal (Model.posMaxFinite Bin64) := by
  rw [toReal_posMaxFinite_bin64_eq]
  have h1 : ((2 ^ 53 : ℕ) : ℝ) ≤ (((2 ^ 53 - 1 : ℕ) : ℝ)) * (2 : ℝ) := by norm_num
  have h2 : (2 : ℝ) ^ (1 : ℤ) ≤ (2 : ℝ) ^ (971 : ℤ) :=
    zpow_le_zpow_right₀ (by norm_num : (1 : ℝ) ≤ 2) (by omega)
  have h3 : (0 : ℝ) ≤ ((2 ^ 53 - 1 : ℕ) : ℝ) := by positivity
  calc
    ((2 ^ 53 : ℕ) : ℝ) ≤ (((2 ^ 53 - 1 : ℕ) : ℝ)) * (2 : ℝ) ^ (1 : ℤ) := by
      simpa using h1
    _ ≤ (((2 ^ 53 - 1 : ℕ) : ℝ)) * (2 : ℝ) ^ (971 : ℤ) :=
      mul_le_mul_of_nonneg_left h2 h3

/-! ## 1. Finite directed-operation real unwrap lemmas -/

section FiniteDirected

lemma isFinite_toReal_add_down_le
    {x y : Model Bin64}
    (hx : Model.isFinite x = true) (hy : Model.isFinite y = true)
    (hout : Model.isFinite (Model.add x y (mode := .down)) = true) :
    Model.toReal (Model.add x y (mode := .down)) ≤ Model.toReal x + Model.toReal y := by
  have h := Model.toEReal_add_down_le x y bin64_isIEEE hx hy
  rw [Model.toEReal_eq_coe_toReal_of_isFinite _ hout, EReal.coe_le_coe_iff] at h
  exact h

lemma isFinite_le_toReal_add_up
    {x y : Model Bin64}
    (hx : Model.isFinite x = true) (hy : Model.isFinite y = true)
    (hout : Model.isFinite (Model.add x y (mode := .up)) = true) :
    Model.toReal x + Model.toReal y ≤ Model.toReal (Model.add x y (mode := .up)) := by
  have h := Model.le_toEReal_add_up x y bin64_isIEEE hx hy
  rw [Model.toEReal_eq_coe_toReal_of_isFinite _ hout, EReal.coe_le_coe_iff] at h
  exact h

lemma isFinite_toReal_sub_down_le
    {x y : Model Bin64}
    (hx : Model.isFinite x = true) (hy : Model.isFinite y = true)
    (hout : Model.isFinite (Model.sub x y (mode := .down)) = true) :
    Model.toReal (Model.sub x y (mode := .down)) ≤ Model.toReal x - Model.toReal y := by
  have h := Model.toEReal_sub_down_le x y bin64_isIEEE hx hy
  rw [Model.toEReal_eq_coe_toReal_of_isFinite _ hout, EReal.coe_le_coe_iff] at h
  exact h

lemma isFinite_le_toReal_sub_up
    {x y : Model Bin64}
    (hx : Model.isFinite x = true) (hy : Model.isFinite y = true)
    (hout : Model.isFinite (Model.sub x y (mode := .up)) = true) :
    Model.toReal x - Model.toReal y ≤ Model.toReal (Model.sub x y (mode := .up)) := by
  have h := Model.le_toEReal_sub_up x y bin64_isIEEE hx hy
  rw [Model.toEReal_eq_coe_toReal_of_isFinite _ hout, EReal.coe_le_coe_iff] at h
  exact h

lemma isFinite_toReal_mul_down_le
    {x y : Model Bin64}
    (hx : Model.isFinite x = true) (hy : Model.isFinite y = true)
    (hout : Model.isFinite (Model.mul x y (mode := .down)) = true) :
    Model.toReal (Model.mul x y (mode := .down)) ≤ Model.toReal x * Model.toReal y := by
  have h := Model.toEReal_mul_down_le x y bin64_isIEEE hx hy
  rw [Model.toEReal_eq_coe_toReal_of_isFinite _ hout, EReal.coe_le_coe_iff] at h
  exact h

lemma isFinite_le_toReal_mul_up
    {x y : Model Bin64}
    (hx : Model.isFinite x = true) (hy : Model.isFinite y = true)
    (hout : Model.isFinite (Model.mul x y (mode := .up)) = true) :
    Model.toReal x * Model.toReal y ≤ Model.toReal (Model.mul x y (mode := .up)) := by
  have h := Model.le_toEReal_mul_up x y bin64_isIEEE hx hy
  rw [Model.toEReal_eq_coe_toReal_of_isFinite _ hout, EReal.coe_le_coe_iff] at h
  exact h

lemma isFinite_toReal_div_down_le
    {x y : Model Bin64}
    (hx : Model.isFinite x = true) (hy : Model.isFinite y = true)
    (hy0 : Model.isZero y = false)
    (hout : Model.isFinite (Model.div x y (mode := .down)) = true) :
    Model.toReal (Model.div x y (mode := .down)) ≤ Model.toReal x / Model.toReal y := by
  have h := Model.toEReal_div_down_le x y bin64_isIEEE hx hy hy0
  rw [Model.toEReal_eq_coe_toReal_of_isFinite _ hout, EReal.coe_le_coe_iff] at h
  exact h

lemma isFinite_le_toReal_div_up
    {x y : Model Bin64}
    (hx : Model.isFinite x = true) (hy : Model.isFinite y = true)
    (hy0 : Model.isZero y = false)
    (hout : Model.isFinite (Model.div x y (mode := .up)) = true) :
    Model.toReal x / Model.toReal y ≤ Model.toReal (Model.div x y (mode := .up)) := by
  have h := Model.le_toEReal_div_up x y bin64_isIEEE hx hy hy0
  rw [Model.toEReal_eq_coe_toReal_of_isFinite _ hout, EReal.coe_le_coe_iff] at h
  exact h

end FiniteDirected

/-! ## 2. Exact 53-bit natural integer representability -/

def natToBinary64 (n : ℕ) (mode : Model.IEEERoundingMode := .nearest) : Model Bin64 :=
  Model.Internal.Directed.roundDyadic Bin64 mode ⟨false, n, 0⟩

theorem binary64_ofNat_exact (n : ℕ) (hn : n < 2 ^ 53)
    (mode : Model.IEEERoundingMode := .nearest) :
    Model.isFinite (natToBinary64 n mode) = true ∧
      Model.toReal (natToBinary64 n mode) = (n : ℝ) := by
  have hsig : (⟨false, n, 0⟩ : FloatLib.Numerics.Dyadic).significand <
      2 ^ (Bin64.fracWidth + 1) := by
    change n < 2 ^ (52 + 1)
    omega
  have hexp : Bin64.minSubnormalExponent ≤ (⟨false, n, 0⟩ : FloatLib.Numerics.Dyadic).exponent := by
    change Bin64.minSubnormalExponent ≤ 0
    decide
  have hval : (⟨false, n, 0⟩ : FloatLib.Numerics.Dyadic).toReal = (n : ℝ) := by
    simp [FloatLib.Numerics.Dyadic.toReal, FloatLib.Numerics.Dyadic.signedSignificand]
  have hbound : |(⟨false, n, 0⟩ : FloatLib.Numerics.Dyadic).toReal| ≤
      Model.toReal (Model.posMaxFinite Bin64) := by
    rw [hval, abs_of_nonneg (Nat.cast_nonneg n)]
    exact le_trans (by exact_mod_cast hn.le) two_pow_53_le_toReal_posMaxFinite
  simpa [natToBinary64, hval] using
    Model.Internal.Directed.roundDyadic_of_representable Bin64 bin64_isIEEE mode
      ⟨false, n, 0⟩ hsig hexp hbound

theorem natToBinary64_mode_invariant (n : ℕ) (hn : n < 2 ^ 53)
    (m₁ m₂ : Model.IEEERoundingMode) :
    natToBinary64 n m₁ = natToBinary64 n m₂ := by
  have h1 := binary64_ofNat_exact n hn m₁
  have h2 := binary64_ofNat_exact n hn m₂
  by_cases hn0 : n = 0
  · subst hn0
    simp [natToBinary64, Model.Internal.Directed.roundDyadic_zero]
  · refine Model.eq_of_toReal_eq_of_nonzero (h1.2.trans h2.2.symm) ?_
    rw [h1.2]
    exact Nat.cast_ne_zero.mpr hn0

theorem binary64_mu_scaled_exact (mu_scaled : ℕ) (hmu : mu_scaled < 2 ^ 52)
    (mode : Model.IEEERoundingMode := .nearest) :
    Model.isFinite (natToBinary64 mu_scaled mode) = true ∧
      Model.toReal (natToBinary64 mu_scaled mode) = (mu_scaled : ℝ) :=
  binary64_ofNat_exact mu_scaled (lt_of_lt_of_le hmu (by decide)) mode

theorem binary64_p53_reaction_rates_exact (x y z : ℕ)
    (hx : x ≤ 400) (hy : y ≤ 400) (hz : z ≤ 400) :
    let v := 100 * x + 1
    let m := 1000 * v
    Model.toReal (natToBinary64 m) = (m : ℝ) ∧
    Model.toReal (natToBinary64 (90 * m)) = ((90 * m : ℕ) : ℝ) ∧
    Model.toReal (natToBinary64 (2 * x * v + 170000 * x * z)) =
      ((2 * x * v + 170000 * x * z : ℕ) : ℝ) ∧
    Model.toReal (natToBinary64 (1100 * x * v)) = ((1100 * x * v : ℕ) : ℝ) ∧
    Model.toReal (natToBinary64 (930 * y * v)) = ((930 * y * v : ℕ) : ℝ) ∧
    Model.toReal (natToBinary64 (960 * z * v)) = ((960 * z * v : ℕ) : ℝ) := by
  intro v m
  dsimp only [v, m]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact (binary64_ofNat_exact _ (by omega) .nearest).2
  · exact (binary64_ofNat_exact _ (by omega) .nearest).2
  · exact (binary64_ofNat_exact _ (by nlinarith) .nearest).2
  · exact (binary64_ofNat_exact _ (by nlinarith) .nearest).2
  · exact (binary64_ofNat_exact _ (by nlinarith) .nearest).2
  · exact (binary64_ofNat_exact _ (by nlinarith) .nearest).2

/-! ## 3. Hardware rounding-mode self-checks (`heat3d_common.hpp:83-100`, `biascheck.cpp:17-18`) -/

def halfUlp64 : Model Bin64 :=
  Model.ofFields Bin64 false (Bin64.exponentBias - 53) 0

def onePlusOneUlp64 : Model Bin64 :=
  Model.ofFields Bin64 false Bin64.exponentBias 1

def subHalfUlpEps64 : Model Bin64 :=
  Model.ofFields Bin64 false (Bin64.exponentBias - 57) 0

theorem selfcheck_half_ulp_up :
    Model.add (Model.posOne Bin64) halfUlp64 (mode := .up) = onePlusOneUlp64 ∧
      Model.isFinite (Model.add (Model.posOne Bin64) halfUlp64 (mode := .up)) = true ∧
      Model.toReal (Model.add (Model.posOne Bin64) halfUlp64 (mode := .up)) =
        1 + (2 : ℝ) ^ (-52 : ℤ) ∧
      1 < Model.toReal (Model.add (Model.posOne Bin64) halfUlp64 (mode := .up)) := by
  have heq : Model.add (Model.posOne Bin64) halfUlp64 (mode := .up) = onePlusOneUlp64 := by
    decide
  have hfin : Model.isFinite onePlusOneUlp64 = true := by decide
  have hval : Model.toReal onePlusOneUlp64 = 1 + (2 : ℝ) ^ (-52 : ℤ) := by
    have hexpNe : Bin64.exponentBias ≠ 0 := by decide
    have hexpLt : Bin64.exponentBias < 2 ^ Bin64.expWidth := by decide
    have hfracLt : 1 < 2 ^ Bin64.fracWidth := by decide
    have hdy := Model.toReal_ofFields_normal_of_isFinite Bin64 false Bin64.exponentBias 1
      hexpNe hexpLt hfracLt hfin
    rw [onePlusOneUlp64, hdy]
    have hexp52 : (Int.ofNat Bin64.exponentBias - Int.ofNat Bin64.exponentBias -
        Int.ofNat Bin64.fracWidth : ℤ) = (-52 : ℤ) := by decide
    have hfracVal : Bin64.fracWidth = 52 := by decide
    rw [hexp52, hfracVal]
    simp only [Bool.false_eq_true, ite_false, one_mul, Model.pow2_eq_two_pow,
      flocq_bpow_eq_two_zpow]
    norm_num
  have hgt : (1 : ℝ) < 1 + (2 : ℝ) ^ (-52 : ℤ) := by
    linarith [show (0 : ℝ) < (2 : ℝ) ^ (-52 : ℤ) by positivity]
  refine ⟨heq, heq ▸ hfin, heq ▸ hval, ?_⟩
  rw [heq, hval]
  exact hgt

theorem selfcheck_half_ulp_nearest_eq_one :
    Model.add (Model.posOne Bin64) halfUlp64 (mode := .nearest) = Model.posOne Bin64 := by
  decide

theorem selfcheck_subhalf_ulp_nearest_eq_one :
    Model.add (Model.posOne Bin64) subHalfUlpEps64 (mode := .nearest) = Model.posOne Bin64 ∧
      Model.sub (Model.posOne Bin64) subHalfUlpEps64 (mode := .nearest) = Model.posOne Bin64 := by
  constructor <;> decide

private lemma dyadic_negative_false_of_pos {d : FloatLib.Numerics.Dyadic} (hpos : 0 < d.toReal) :
    d.negative = false := by
  by_contra hnegTrue
  simp only [Bool.not_eq_false] at hnegTrue
  exact absurd (Model.Dyadic.toReal_nonpos_of_negative_eq_true hnegTrue) (not_le.mpr hpos)

private lemma positive_dyadic_add_up_finite
    {x y : Model Bin64}
    (hx : Model.isFinite x = true) (hy : Model.isFinite y = true)
    (hpos : 0 < Model.toReal x + Model.toReal y)
    (hle : Model.toReal x + Model.toReal y ≤ Model.toReal (Model.posMaxFinite Bin64)) :
    Model.isFinite (Model.add x y (mode := .up)) = true := by
  obtain ⟨dx, hdx⟩ := Model.exists_toDyadic?_of_isFinite hx
  obtain ⟨dy, hdy⟩ := Model.exists_toDyadic?_of_isFinite hy
  have hsum : (Model.addDyadic dx dy).toReal = Model.toReal x + Model.toReal y :=
    Model.toReal_addDyadic_of_toDyadic?_some hdx hdy
  have hsumPos : 0 < (Model.addDyadic dx dy).toReal := hsum ▸ hpos
  have hsig : (Model.addDyadic dx dy).significand ≠ 0 :=
    (Model.Dyadic.toReal_eq_zero_iff _).not.mp hsumPos.ne'
  have hneg : (Model.addDyadic dx dy).negative = false := dyadic_negative_false_of_pos hsumPos
  rw [Model.add_eq_of_toDyadic?_some .up (by decide) hdx hdy, ite_eq_right hsig]
  have hrnd : Model.Internal.Directed.roundDyadic Bin64 .up (Model.addDyadic dx dy) =
      Model.roundDyadicPosUp Bin64 (Model.addDyadic dx dy).significand
        (Model.addDyadic dx dy).exponent := by
    simp [Model.Internal.Directed.roundDyadic, Model.roundDyadicUp,
      Model.roundDyadicPosUp, hsig, hneg]
  rw [hrnd]
  have hbound : ((Model.addDyadic dx dy).significand : ℝ) *
      Model.bpow (Model.addDyadic dx dy).exponent ≤
      Model.toReal (Model.posMaxFinite Bin64) := by
    have hval := Model.Dyadic.toReal_mk false (Model.addDyadic dx dy).significand
      (Model.addDyadic dx dy).exponent
    have hd : ({ negative := false
                 significand := (Model.addDyadic dx dy).significand
                 exponent := (Model.addDyadic dx dy).exponent } : FloatLib.Numerics.Dyadic) =
        Model.addDyadic dx dy := by
      cases hh : Model.addDyadic dx dy
      simp [hh] at hneg
      subst hneg
      rfl
    have heq' : ((Model.addDyadic dx dy).significand : ℝ) *
        Model.bpow (Model.addDyadic dx dy).exponent =
        (Model.addDyadic dx dy).toReal := by
      have hk := congrArg FloatLib.Numerics.Dyadic.toReal hd
      rw [← hk]
      simp [Model.Dyadic.toReal_mk, bpow_eq_two_zpow]
    exact heq'.symm ▸ (hsum.symm ▸ hle)
  exact (Model.roundDyadicPosUp_finite_roundAt_of_le_posMaxFinite Bin64
    (Model.addDyadic dx dy).significand (Model.addDyadic dx dy).exponent
    bin64_isIEEE hsig hbound).1

private lemma positive_dyadic_add_down_finite
    {x y : Model Bin64}
    (hx : Model.isFinite x = true) (hy : Model.isFinite y = true)
    (hnonneg : 0 ≤ Model.toReal x + Model.toReal y) :
    Model.isFinite (Model.add x y (mode := .down)) = true := by
  obtain ⟨dx, hdx⟩ := Model.exists_toDyadic?_of_isFinite hx
  obtain ⟨dy, hdy⟩ := Model.exists_toDyadic?_of_isFinite hy
  have hsum : (Model.addDyadic dx dy).toReal = Model.toReal x + Model.toReal y :=
    Model.toReal_addDyadic_of_toDyadic?_some hdx hdy
  have hsumNn : 0 ≤ (Model.addDyadic dx dy).toReal := hsum ▸ hnonneg
  rw [Model.add_eq_of_toDyadic?_some .down (by decide) hdx hdy]
  split_ifs with hsig
  · simp only [Model.zeroForExactSum, Model.zero]
    split_ifs
    · exact Model.isFinite_negZero Bin64
        (FloatFormat.supportsSignedZero_eq_true_of_isIEEE Bin64 bin64_isIEEE)
    · exact Model.isFinite_posZero Bin64
  · have hpos : 0 < (Model.addDyadic dx dy).toReal :=
      lt_of_le_of_ne hsumNn (Ne.symm ((Model.Dyadic.toReal_eq_zero_iff _).not.mpr hsig))
    have hneg : (Model.addDyadic dx dy).negative = false := dyadic_negative_false_of_pos hpos
    have hrnd : Model.Internal.Directed.roundDyadic Bin64 .down (Model.addDyadic dx dy) =
        Model.roundDyadicPosDown Bin64 (Model.addDyadic dx dy).significand
          (Model.addDyadic dx dy).exponent := by
      simp [Model.Internal.Directed.roundDyadic, Model.roundDyadicDown,
        Model.roundDyadicPosDown, hsig, hneg]
    rw [hrnd]
    exact Model.isFinite_roundDyadicPosDown Bin64 _ _

theorem selfcheck_eps_up_gt_one (eps : Model Bin64)
    (hepsFin : Model.isFinite eps = true)
    (hepsPos : 0 < Model.toReal eps) (hepsLe : Model.toReal eps ≤ 1) :
    Model.isFinite (Model.add (Model.posOne Bin64) eps (mode := .up)) = true ∧
      1 < Model.toReal (Model.add (Model.posOne Bin64) eps (mode := .up)) := by
  have honeFin : Model.isFinite (Model.posOne Bin64) = true := Model.isFinite_posOne Bin64
  have honeVal : Model.toReal (Model.posOne Bin64) = 1 := Model.toReal_posOne Bin64
  have hpos : 0 < Model.toReal (Model.posOne Bin64) + Model.toReal eps := by
    rw [honeVal]; linarith
  have hleMax : Model.toReal (Model.posOne Bin64) + Model.toReal eps ≤
      Model.toReal (Model.posMaxFinite Bin64) := by
    rw [honeVal]
    have h2 : (2 : ℝ) ≤ ((2 ^ 53 : ℕ) : ℝ) := by norm_num
    exact le_trans (by linarith) (le_trans h2 two_pow_53_le_toReal_posMaxFinite)
  have hfin : Model.isFinite (Model.add (Model.posOne Bin64) eps (mode := .up)) = true :=
    positive_dyadic_add_up_finite honeFin hepsFin hpos hleMax
  refine ⟨hfin, ?_⟩
  have hreal := isFinite_le_toReal_add_up honeFin hepsFin hfin
  rw [honeVal] at hreal
  linarith

theorem selfcheck_eps_down_lt_one (eps : Model Bin64)
    (hepsFin : Model.isFinite eps = true)
    (hepsPos : 0 < Model.toReal eps) (hepsLe : Model.toReal eps ≤ 1 / 2) :
    Model.isFinite (Model.sub (Model.posOne Bin64) eps (mode := .down)) = true ∧
      Model.toReal (Model.sub (Model.posOne Bin64) eps (mode := .down)) < 1 := by
  have honeFin : Model.isFinite (Model.posOne Bin64) = true := Model.isFinite_posOne Bin64
  have honeVal : Model.toReal (Model.posOne Bin64) = 1 := Model.toReal_posOne Bin64
  have hnegFin : Model.isFinite (Model.neg eps) = true := by simpa using hepsFin
  have hnegVal : Model.toReal (Model.neg eps) = -Model.toReal eps := Model.toReal_neg eps hepsFin
  have hnn : 0 ≤ Model.toReal (Model.posOne Bin64) + Model.toReal (Model.neg eps) := by
    rw [honeVal, hnegVal]; linarith
  have hfinAdd : Model.isFinite (Model.add (Model.posOne Bin64) (Model.neg eps) (mode := .down)) = true :=
    positive_dyadic_add_down_finite honeFin hnegFin hnn
  have hsubEq : Model.sub (Model.posOne Bin64) eps (mode := .down) =
      Model.add (Model.posOne Bin64) (Model.neg eps) (mode := .down) := by
    rw [← Model.Internal.Directed.sub_eq]
    rfl
  have hfin : Model.isFinite (Model.sub (Model.posOne Bin64) eps (mode := .down)) = true :=
    hsubEq ▸ hfinAdd
  refine ⟨hfin, ?_⟩
  have hreal := isFinite_toReal_sub_down_le honeFin hepsFin hfin
  rw [honeVal] at hreal
  linarith

/-! ## 4. Exact rational transition discretization (`heat3d_common.hpp:495-509, 517`) -/

private lemma roundRatMagnitudeDirectedScaled_pos_up_finite_of_scaledRat_lt_pow53
    (a b : ℕ) (e : ℤ) (hb0 : b ≠ 0)
    (hscaledLt : Model.scaledRatToReal a b e < ((2 ^ 53 : ℕ) : ℝ)) :
    Model.isFinite (Model.roundRatMagnitudeDirectedScaled Bin64 true false a b e) = true := by
  by_cases ha0 : a = 0
  · subst ha0
    simp only [Model.roundRatMagnitudeDirectedScaled, beq_iff_eq, hb0, ite_false, ite_true,
      Model.zero, Bool.false_and, Bool.false_eq_true, Model.isFinite_posZero]
  · have hbounds := Model.scaledRatToReal_floorLog2_bounds a b e ha0 hb0
    have hpow53 : ((2 ^ 53 : ℕ) : ℝ) = Model.bpow (53 : ℤ) := by
      rw [bpow_eq_two_zpow]
      norm_num
    have hflLt : FloatLib.Numerics.RationalBinary.floorLog2 a b + e < 53 := by
      have hlt : Model.bpow (FloatLib.Numerics.RationalBinary.floorLog2 a b + e) <
          Model.bpow (53 : ℤ) := hbounds.1.trans_lt (hscaledLt.trans_eq hpow53)
      exact (bpow_lt_bpow_iff FloatLib.Numerics.binaryRadix _ _).mp hlt
    have hmaxVal : Bin64.maxNormalExponent = 1023 := by decide
    have hbiasVal : Int.ofNat Bin64.exponentBias = (1023 : ℤ) := by decide
    have hmaxExpField : Bin64.maxFiniteExpField = 2046 := by decide
    have hallOnes : Bin64.expAllOnesNat = 2047 := by decide
    have hmnVal : Bin64.minNormalExponent = (-1022 : ℤ) := by decide
    rw [Model.roundRatMagnitudeDirectedScaled_pos_eq Bin64 true a b e ha0 hb0]
    dsimp only
    have htotNot : ¬ Bin64.maxNormalExponent <
        FloatLib.Numerics.RationalBinary.floorLog2 a b + e := by omega
    simp only [htotNot, ↓reduceIte]
    by_cases hsubUnder : FloatLib.Numerics.RationalBinary.floorLog2 a b + e <
        Bin64.minSubnormalExponent
    · simp only [hsubUnder, ↓reduceIte]
      exact Model.isFinite_posMinSubnormal Bin64
    · simp only [hsubUnder, ↓reduceIte]
      by_cases hsubNorm : FloatLib.Numerics.RationalBinary.floorLog2 a b + e <
          Bin64.minNormalExponent
      · simp only [hsubNorm, ↓reduceIte]
        split_ifs
        · exact Model.isFinite_posZero Bin64
        · exact Model.isFinite_ofFields_ieee Bin64 bin64_isIEEE false 1 0 (by omega)
        · exact Model.isFinite_ofFields_ieee Bin64 bin64_isIEEE false 0 _ (by omega)
      · simp only [hsubNorm, ↓reduceIte]
        set scaled := FloatLib.Numerics.RationalBinary.scaleByPowerOfTwo a b
          (Int.ofNat Bin64.fracWidth - FloatLib.Numerics.RationalBinary.floorLog2 a b)
        set rounded := Model.roundQuotDirected true scaled.1 scaled.2
        set normExp := if rounded = Model.pow2 (Bin64.fracWidth + 1)
          then FloatLib.Numerics.RationalBinary.floorLog2 a b + e + 1
          else FloatLib.Numerics.RationalBinary.floorLog2 a b + e
        set normMant := if rounded = Model.pow2 (Bin64.fracWidth + 1)
          then Model.pow2 Bin64.fracWidth
          else rounded
        have hnormLo : (-1022 : ℤ) ≤ normExp := by
          dsimp only [normExp]; split_ifs <;> omega
        have hnormHi : normExp ≤ 53 := by
          dsimp only [normExp]; split_ifs <;> omega
        have hnormNot : ¬ Bin64.maxNormalExponent < normExp := by omega
        have hencLt2046 : Int.toNat (normExp + Int.ofNat Bin64.exponentBias) < 2046 := by
          omega
        have hguardNot : ¬ (decide (Int.toNat (normExp + Int.ofNat Bin64.exponentBias) >
            Bin64.maxFiniteExpField) ||
            (Int.toNat (normExp + Int.ofNat Bin64.exponentBias) == Bin64.maxFiniteExpField &&
              decide (normMant - Model.pow2 Bin64.fracWidth > Bin64.maxFiniteFracField))) = true := by
          simp only [hmaxExpField, decide_eq_true_eq, beq_iff_eq, Bool.or_eq_true, Bool.and_eq_true]
          omega
        simp only [hnormNot, hguardNot, ↓reduceIte]
        exact Model.isFinite_ofFields_ieee Bin64 bin64_isIEEE false
          (Int.toNat (normExp + Int.ofNat Bin64.exponentBias)) _ (by omega)

theorem rational_div_bracket (a b : ℕ) (ha : a < 2 ^ 53) (hbPos : 0 < b) (hb : b < 2 ^ 53) :
    let x := natToBinary64 a
    let y := natToBinary64 b
    let lo := Model.div x y (mode := .down)
    let hi := Model.div x y (mode := .up)
    Model.isFinite lo = true ∧
      Model.isFinite hi = true ∧
      0 ≤ Model.toReal lo ∧
      Model.toReal lo ≤ (a : ℝ) / (b : ℝ) ∧
      (a : ℝ) / (b : ℝ) ≤ Model.toReal hi := by
  intro x y lo hi
  have hx := binary64_ofNat_exact a ha .nearest
  have hy := binary64_ofNat_exact b hb .nearest
  have hyNz : Model.toReal y ≠ 0 := by
    rw [hy.2]
    exact Nat.cast_ne_zero.mpr hbPos.ne'
  have hy0 : Model.isZero y = false :=
    Bool.eq_false_iff.mpr (mt (Model.isZero_eq_true_iff_toReal_eq_zero y hy.1).mp hyNz)
  obtain ⟨dx, hdx⟩ := Model.exists_toDyadic?_of_isFinite hx.1
  obtain ⟨dy, hdy⟩ := Model.exists_toDyadic?_of_isFinite hy.1
  have hdxVal : dx.toReal = (a : ℝ) := by
    rw [← hx.2, Model.toReal_eq, hdx]
  have hdyVal : dy.toReal = (b : ℝ) := by
    rw [← hy.2, Model.toReal_eq, hdy]
  have hdxNeg : dx.negative = false := by
    by_cases ha0 : a = 0
    · have hzx : x = Model.zero Bin64 false := by
        dsimp only [x, natToBinary64]
        rw [ha0]
        exact Model.Internal.Directed.roundDyadic_zero Bin64 .nearest false 0
      have hsb : Model.signBit x = false := by
        rw [hzx, Model.signBit_zero Bin64 false]
        rfl
      exact (Model.sign_eq_signBit_of_toDyadic?_some hdx).trans hsb
    · exact dyadic_negative_false_of_pos (by
        rw [hdxVal]
        exact Nat.cast_pos.mpr (Nat.pos_of_ne_zero ha0))
  have hdyNeg : dy.negative = false := dyadic_negative_false_of_pos (by
    rw [hdyVal]
    exact Nat.cast_pos.mpr hbPos)
  have hxor : Bool.xor dx.negative dy.negative = false := by
    simp [hdxNeg, hdyNeg]
  have hdySig : dy.significand ≠ 0 :=
    Model.significand_ne_zero_of_toDyadic?_some_of_isZero_eq_false hdy hy0
  have hloEq : lo = Model.roundRatMagnitudeDirectedScaled Bin64 false false
      dx.significand dy.significand (dx.exponent - dy.exponent) := by
    simpa [lo, Model.Internal.Directed.roundRatScaled, hxor] using
      Model.div_eq_of_toDyadic?_some .down (by decide) hdx hdy hy0
  have hhiEq : hi = Model.roundRatMagnitudeDirectedScaled Bin64 true false
      dx.significand dy.significand (dx.exponent - dy.exponent) := by
    simpa [hi, Model.Internal.Directed.roundRatScaled, hxor] using
      Model.div_eq_of_toDyadic?_some .up (by decide) hdx hdy hy0
  have hloFin : Model.isFinite lo = true := by
    rw [hloEq]
    exact (Model.roundRatMagnitudeDirectedScaled_pos_down_finite_le Bin64
      dx.significand dy.significand (dx.exponent - dy.exponent) bin64_isIEEE hdySig).1
  have hloNonneg : 0 ≤ Model.toReal lo := by
    rw [hloEq]
    apply Model.toReal_nonneg_of_signBit_eq_false
    by_cases hdxSig : dx.significand = 0
    · simp only [Model.roundRatMagnitudeDirectedScaled, beq_iff_eq, hdxSig, hdySig, ite_false,
        ite_true, Model.signBit_zero Bin64 false, Bool.false_and]
    · rw [Model.roundRatMagnitudeDirectedScaled_pos_eq Bin64 false _ _ _ hdxSig hdySig]
      dsimp only
      split_ifs <;> simp [Model.directedOverflow, Model.maxFinite, Model.zero]
  have hscaledLt : Model.scaledRatToReal dx.significand dy.significand
      (dx.exponent - dy.exponent) < ((2 ^ 53 : ℕ) : ℝ) := by
    have hsEq := Model.signedScaledRatToReal_of_toDyadic?_some hdx hdy
    rw [hxor] at hsEq
    have hsVal : Model.scaledRatToReal dx.significand dy.significand (dx.exponent - dy.exponent) =
        (a : ℝ) / (b : ℝ) := by
      simpa [Model.signedScaledRatToReal, hx.2, hy.2] using hsEq
    rw [hsVal]
    have hb1 : (1 : ℝ) ≤ b := by exact_mod_cast hbPos
    exact lt_of_le_of_lt (div_le_self (Nat.cast_nonneg a) hb1) (by exact_mod_cast ha)
  have hhiFin : Model.isFinite hi = true := by
    rw [hhiEq]
    exact roundRatMagnitudeDirectedScaled_pos_up_finite_of_scaledRat_lt_pow53
      dx.significand dy.significand (dx.exponent - dy.exponent) hdySig hscaledLt
  have hloLe : Model.toReal lo ≤ (a : ℝ) / (b : ℝ) := by
    simpa [hx.2, hy.2] using isFinite_toReal_div_down_le hx.1 hy.1 hy0 hloFin
  have hleHi : (a : ℝ) / (b : ℝ) ≤ Model.toReal hi := by
    simpa [hx.2, hy.2] using isFinite_le_toReal_div_up hx.1 hy.1 hy0 hhiFin
  exact ⟨hloFin, hhiFin, hloNonneg, hloLe, hleHi⟩

theorem initial_box_eleven_tenths_bracket :
    let lo := Model.div (natToBinary64 11) (natToBinary64 10) (mode := .down)
    let hi := Model.div (natToBinary64 11) (natToBinary64 10) (mode := .up)
    Model.isFinite lo = true ∧
      Model.isFinite hi = true ∧
      0 ≤ Model.toReal lo ∧
      Model.toReal lo ≤ (11 : ℝ) / 10 ∧
      (11 : ℝ) / 10 ≤ Model.toReal hi := by
  simpa using rational_div_bracket 11 10 (by decide) (by decide) (by decide)

/-! ## 5. Outward-rounded `binary64` interval arithmetic & CSR / tree dot products -/

abbrev Interval64 : Type := Model.Interval Bin64

theorem interval64_add_sound
    {A B : Interval64} (hA : A.Valid) (hB : B.Valid)
    (hFinLo : Model.isFinite (A.add B).lo = true)
    (hFinHi : Model.isFinite (A.add B).hi = true)
    {x y : ℝ} (hx : A.RealMem x) (hy : B.RealMem y) :
    (A.add B).Valid ∧ (A.add B).RealMem (x + y) := by
  have hval : (A.add B).Valid :=
    (Model.Interval.add_validExtended A B).valid_of_isFinite hFinLo hFinHi
  have hemem := Model.Interval.add_sound A B bin64_isIEEE hA hB hx hy
  exact ⟨hval, (Model.Interval.eRealMem_coe_iff_of_valid hval (x + y)).1 hemem⟩

theorem interval64_sub_sound
    {A B : Interval64} (hA : A.Valid) (hB : B.Valid)
    (hFinLo : Model.isFinite (A.sub B).lo = true)
    (hFinHi : Model.isFinite (A.sub B).hi = true)
    {x y : ℝ} (hx : A.RealMem x) (hy : B.RealMem y) :
    (A.sub B).Valid ∧ (A.sub B).RealMem (x - y) := by
  have hval : (A.sub B).Valid :=
    (Model.Interval.sub_validExtended A B).valid_of_isFinite hFinLo hFinHi
  have hemem := Model.Interval.sub_sound A B bin64_isIEEE hA hB hx hy
  exact ⟨hval, (Model.Interval.eRealMem_coe_iff_of_valid hval (x - y)).1 hemem⟩

theorem interval64_mul_sound
    {A B : Interval64} (hA : A.Valid) (hB : B.Valid)
    (hFinLo : Model.isFinite (A.mul B).lo = true)
    (hFinHi : Model.isFinite (A.mul B).hi = true)
    {x y : ℝ} (hx : A.RealMem x) (hy : B.RealMem y) :
    (A.mul B).Valid ∧ (A.mul B).RealMem (x * y) := by
  have hval : (A.mul B).Valid :=
    (Model.Interval.mul_validExtended A B).valid_of_isFinite hFinLo hFinHi
  have hemem := Model.Interval.mul_sound A B bin64_isIEEE hA hB hx hy
  exact ⟨hval, (Model.Interval.eRealMem_coe_iff_of_valid hval (x * y)).1 hemem⟩

theorem interval64_div_sound
    {A B : Interval64} (hA : A.Valid) (hB : B.Valid)
    (hFinLo : Model.isFinite (A.div B).lo = true)
    (hFinHi : Model.isFinite (A.div B).hi = true)
    {x y : ℝ} (hx : A.RealMem x) (hy : B.RealMem y) :
    (A.div B).Valid ∧ (A.div B).RealMem (x / y) := by
  have hval : (A.div B).Valid :=
    (Model.Interval.div_validExtended A B).valid_of_isFinite hFinLo hFinHi
  have hemem := Model.Interval.div_sound A B bin64_isIEEE hA hB hx hy
  exact ⟨hval, (Model.Interval.eRealMem_coe_iff_of_valid hval (x / y)).1 hemem⟩

/-- Non-fused sequential downward dot product (`heat3d_gpu.cu:118-121`). -/
def dotAccDown (acc : Model Bin64) : List (Model Bin64 × Model Bin64) → Model Bin64
  | [] => acc
  | (p, v) :: rest =>
      dotAccDown (Model.add acc (Model.mul p v (mode := .down)) (mode := .down)) rest

/-- Non-fused sequential upward dot product (`heat3d_gpu.cu:90-93`). -/
def dotAccUp (acc : Model Bin64) : List (Model Bin64 × Model Bin64) → Model Bin64
  | [] => acc
  | (p, v) :: rest =>
      dotAccUp (Model.add acc (Model.mul p v (mode := .up)) (mode := .up)) rest

def exactDotReal : List (ℝ × ℝ) → ℝ
  | [] => 0
  | (p, v) :: rest => p * v + exactDotReal rest

def dotAccDownFinite : Model Bin64 → List (Model Bin64 × Model Bin64) → Prop
  | acc, [] => Model.isFinite acc = true
  | acc, (p, v) :: rest =>
      let prod := Model.mul p v (mode := .down)
      let nxt := Model.add acc prod (mode := .down)
      Model.isFinite acc = true ∧ Model.isFinite p = true ∧ Model.isFinite v = true ∧
        Model.isFinite prod = true ∧ dotAccDownFinite nxt rest

def dotAccUpFinite : Model Bin64 → List (Model Bin64 × Model Bin64) → Prop
  | acc, [] => Model.isFinite acc = true
  | acc, (p, v) :: rest =>
      let prod := Model.mul p v (mode := .up)
      let nxt := Model.add acc prod (mode := .up)
      Model.isFinite acc = true ∧ Model.isFinite p = true ∧ Model.isFinite v = true ∧
        Model.isFinite prod = true ∧ dotAccUpFinite nxt rest

private lemma dotAccDownFinite_head_nxt
    {acc p v : Model Bin64} {rest : List (Model Bin64 × Model Bin64)}
    (h : dotAccDownFinite acc ((p, v) :: rest)) :
    Model.isFinite (Model.add acc (Model.mul p v (mode := .down)) (mode := .down)) = true := by
  cases rest with
  | nil => exact h.2.2.2.2
  | cons hd tl => exact h.2.2.2.2.1

private lemma dotAccUpFinite_head_nxt
    {acc p v : Model Bin64} {rest : List (Model Bin64 × Model Bin64)}
    (h : dotAccUpFinite acc ((p, v) :: rest)) :
    Model.isFinite (Model.add acc (Model.mul p v (mode := .up)) (mode := .up)) = true := by
  cases rest with
  | nil => exact h.2.2.2.2
  | cons hd tl => exact h.2.2.2.2.1

theorem directed_list_fold_sound {α β : Type*}
    (fEval : Model Bin64 → List α → Model Bin64)
    (rEval : ℝ → List β → ℝ)
    (fStep : Model Bin64 → α → Model Bin64)
    (rStep : ℝ → β → ℝ)
    (Inv : Model Bin64 → ℝ → Prop)
    (FinPred : Model Bin64 → List α → Prop)
    (ElemRel : α → β → Prop)
    (hf_nil : ∀ acc, fEval acc [] = acc)
    (hf_cons : ∀ acc a as, fEval acc (a :: as) = fEval (fStep acc a) as)
    (hr_nil : ∀ accR, rEval accR [] = accR)
    (hr_cons : ∀ accR b bs, rEval accR (b :: bs) = rEval (rStep accR b) bs)
    (hstep : ∀ acc accR a b as,
      Inv acc accR → FinPred acc (a :: as) → ElemRel a b →
      Inv (fStep acc a) (rStep accR b) ∧ FinPred (fStep acc a) as) :
    ∀ (fs : List α) (rs : List β) (acc : Model Bin64) (accR : ℝ)
      (hlen : fs.length = rs.length),
      Inv acc accR →
      FinPred acc fs →
      (∀ i (hi : i < rs.length), ElemRel (fs[i]'(hlen ▸ hi)) (rs[i]'hi)) →
      Inv (fEval acc fs) (rEval accR rs) := by
  intro fs
  induction fs with
  | nil =>
      intro rs acc accR hlen hacc _ _
      cases rs with
      | nil => rw [hf_nil, hr_nil]; exact hacc
      | cons _ _ => simp at hlen
  | cons a frest ih =>
      intro rs acc accR hlen hacc hfin hmem
      cases rs with
      | nil => simp at hlen
      | cons b rrest =>
          have hlen' : frest.length = rrest.length := by simpa using hlen
          have h0 : ElemRel a b := by
            have := hmem 0 (by simp)
            simpa only [List.getElem_cons_zero] using this
          have ⟨hnxtInv, hnxtFin⟩ := hstep acc accR a b frest hacc hfin h0
          have hrestMem : ∀ i (hi : i < rrest.length),
              ElemRel (frest[i]'(hlen' ▸ hi)) (rrest[i]'hi) := by
            intro i hi
            simpa only [List.getElem_cons_succ] using hmem (i + 1) (Nat.succ_lt_succ hi)
          rw [hf_cons, hr_cons]
          exact ih rrest (fStep acc a) (rStep accR b) hlen' hnxtInv hnxtFin hrestMem

lemma dotAccDown_le_aux :
    ∀ (fxs : List (Model Bin64 × Model Bin64)) (rxs : List (ℝ × ℝ))
      (acc : Model Bin64) (accR : ℝ)
      (hlen : fxs.length = rxs.length),
      Model.toReal acc ≤ accR →
      dotAccDownFinite acc fxs →
      (∀ i (hi : i < rxs.length),
        let pLo := (fxs[i]'(hlen ▸ hi)).1
        let vLo := (fxs[i]'(hlen ▸ hi)).2
        let pR := (rxs[i]'hi).1
        let vR := (rxs[i]'hi).2
        0 ≤ Model.toReal pLo ∧ Model.toReal pLo ≤ pR ∧
        0 ≤ Model.toReal vLo ∧ Model.toReal vLo ≤ vR) →
      Model.toReal (dotAccDown acc fxs) ≤ accR + exactDotReal rxs := by
  intro fxs rxs acc accR hlen hacc hfin hmem
  exact directed_list_fold_sound
    dotAccDown
    (fun a rs => a + exactDotReal rs)
    (fun a hd => Model.add a (Model.mul hd.1 hd.2 (mode := .down)) (mode := .down))
    (fun a r => a + r.1 * r.2)
    (fun a aR => Model.toReal a ≤ aR)
    dotAccDownFinite
    (fun f r => 0 ≤ Model.toReal f.1 ∧ Model.toReal f.1 ≤ r.1 ∧
      0 ≤ Model.toReal f.2 ∧ Model.toReal f.2 ≤ r.2)
    (fun _ => rfl)
    (fun _ _ _ => rfl)
    (fun _ => by simp [exactDotReal])
    (fun _ _ _ => by simp [exactDotReal, add_assoc])
    (fun a aR ⟨pLo, vLo⟩ ⟨pR, vR⟩ _ hinv hf0 hrel => by
      have hnxtFin := dotAccDownFinite_head_nxt hf0
      have hmul := isFinite_toReal_mul_down_le hf0.2.1 hf0.2.2.1 hf0.2.2.2.1
      have hadd := isFinite_toReal_add_down_le hf0.1 hf0.2.2.2.1 hnxtFin
      have hpv : Model.toReal pLo * Model.toReal vLo ≤ pR * vR :=
        mul_le_mul hrel.2.1 hrel.2.2.2 hrel.2.2.1 (hrel.1.trans hrel.2.1)
      exact ⟨by linarith, hf0.2.2.2.2⟩)
    fxs rxs acc accR hlen hacc hfin hmem

lemma dotAccUp_ge_aux :
    ∀ (fxs : List (Model Bin64 × Model Bin64)) (rxs : List (ℝ × ℝ))
      (acc : Model Bin64) (accR : ℝ)
      (hlen : fxs.length = rxs.length),
      accR ≤ Model.toReal acc →
      dotAccUpFinite acc fxs →
      (∀ i (hi : i < rxs.length),
        let pHi := (fxs[i]'(hlen ▸ hi)).1
        let vHi := (fxs[i]'(hlen ▸ hi)).2
        let pR := (rxs[i]'hi).1
        let vR := (rxs[i]'hi).2
        0 ≤ pR ∧ pR ≤ Model.toReal pHi ∧ 0 ≤ vR ∧ vR ≤ Model.toReal vHi) →
      accR + exactDotReal rxs ≤ Model.toReal (dotAccUp acc fxs) := by
  intro fxs rxs acc accR hlen hacc hfin hmem
  exact directed_list_fold_sound
    dotAccUp
    (fun a rs => a + exactDotReal rs)
    (fun a hd => Model.add a (Model.mul hd.1 hd.2 (mode := .up)) (mode := .up))
    (fun a r => a + r.1 * r.2)
    (fun a aR => aR ≤ Model.toReal a)
    dotAccUpFinite
    (fun f r => 0 ≤ r.1 ∧ r.1 ≤ Model.toReal f.1 ∧ 0 ≤ r.2 ∧ r.2 ≤ Model.toReal f.2)
    (fun _ => rfl)
    (fun _ _ _ => rfl)
    (fun _ => by simp [exactDotReal])
    (fun _ _ _ => by simp [exactDotReal, add_assoc])
    (fun a aR ⟨pHi, vHi⟩ ⟨pR, vR⟩ _ hinv hf0 hrel => by
      have hnxtFin := dotAccUpFinite_head_nxt hf0
      have hmul := isFinite_le_toReal_mul_up hf0.2.1 hf0.2.2.1 hf0.2.2.2.1
      have hadd := isFinite_le_toReal_add_up hf0.1 hf0.2.2.2.1 hnxtFin
      have hpv : pR * vR ≤ Model.toReal pHi * Model.toReal vHi :=
        mul_le_mul hrel.2.1 hrel.2.2.2 hrel.2.2.1 (hrel.1.trans hrel.2.1)
      exact ⟨by linarith, hf0.2.2.2.2⟩)
    fxs rxs acc accR hlen hacc hfin hmem

theorem dot_down_le_sum
    (fxs : List (Model Bin64 × Model Bin64)) (rxs : List (ℝ × ℝ))
    (hlen : fxs.length = rxs.length)
    (hfin : dotAccDownFinite (Model.zero Bin64 false) fxs)
    (hmem : ∀ i (hi : i < rxs.length),
      let pLo := (fxs[i]'(hlen ▸ hi)).1
      let vLo := (fxs[i]'(hlen ▸ hi)).2
      let pR := (rxs[i]'hi).1
      let vR := (rxs[i]'hi).2
      0 ≤ Model.toReal pLo ∧ Model.toReal pLo ≤ pR ∧
      0 ≤ Model.toReal vLo ∧ Model.toReal vLo ≤ vR) :
    Model.toReal (dotAccDown (Model.zero Bin64 false) fxs) ≤ exactDotReal rxs := by
  simpa using dotAccDown_le_aux fxs rxs (Model.zero Bin64 false) 0 hlen
    (by simp) hfin hmem

theorem sum_le_dot_up
    (fxs : List (Model Bin64 × Model Bin64)) (rxs : List (ℝ × ℝ))
    (hlen : fxs.length = rxs.length)
    (hfin : dotAccUpFinite (Model.zero Bin64 false) fxs)
    (hmem : ∀ i (hi : i < rxs.length),
      let pHi := (fxs[i]'(hlen ▸ hi)).1
      let vHi := (fxs[i]'(hlen ▸ hi)).2
      let pR := (rxs[i]'hi).1
      let vR := (rxs[i]'hi).2
      0 ≤ pR ∧ pR ≤ Model.toReal pHi ∧ 0 ≤ vR ∧ vR ≤ Model.toReal vHi) :
    exactDotReal rxs ≤ Model.toReal (dotAccUp (Model.zero Bin64 false) fxs) := by
  simpa using dotAccUp_ge_aux fxs rxs (Model.zero Bin64 false) 0 hlen
    (by simp) hfin hmem

/-- Binary-tree reduction matching CUDA shared-memory block reductions and QVBS pairwise sums. -/
inductive SumTree (α : Type*) where
  | leaf (x : α)
  | node (l r : SumTree α)

def SumTree.evalReal : SumTree ℝ → ℝ
  | .leaf x => x
  | .node l r => l.evalReal + r.evalReal

def SumTree.evalDown : SumTree (Model Bin64) → Model Bin64
  | .leaf x => x
  | .node l r => Model.add l.evalDown r.evalDown (mode := .down)

def SumTree.evalUp : SumTree (Model Bin64) → Model Bin64
  | .leaf x => x
  | .node l r => Model.add l.evalUp r.evalUp (mode := .up)

def SumTree.FiniteDown : SumTree (Model Bin64) → Prop
  | .leaf x => Model.isFinite x = true
  | .node l r => l.FiniteDown ∧ r.FiniteDown ∧ Model.isFinite (SumTree.node l r).evalDown = true

def SumTree.FiniteUp : SumTree (Model Bin64) → Prop
  | .leaf x => Model.isFinite x = true
  | .node l r => l.FiniteUp ∧ r.FiniteUp ∧ Model.isFinite (SumTree.node l r).evalUp = true

private lemma SumTree.isFinite_evalDown {t : SumTree (Model Bin64)} (h : t.FiniteDown) :
    Model.isFinite t.evalDown = true := by
  cases t <;> [exact h; exact h.2.2]

private lemma SumTree.isFinite_evalUp {t : SumTree (Model Bin64)} (h : t.FiniteUp) :
    Model.isFinite t.evalUp = true := by
  cases t <;> [exact h; exact h.2.2]

inductive SumTree.PointwiseLe : SumTree (Model Bin64) → SumTree ℝ → Prop
  | leaf {x : Model Bin64} {r : ℝ} : Model.toReal x ≤ r → PointwiseLe (.leaf x) (.leaf r)
  | node {l₁ r₁} {l₂ r₂} : PointwiseLe l₁ l₂ → PointwiseLe r₁ r₂ →
      PointwiseLe (.node l₁ r₁) (.node l₂ r₂)

inductive SumTree.PointwiseGe : SumTree (Model Bin64) → SumTree ℝ → Prop
  | leaf {x : Model Bin64} {r : ℝ} : r ≤ Model.toReal x → PointwiseGe (.leaf x) (.leaf r)
  | node {l₁ r₁} {l₂ r₂} : PointwiseGe l₁ l₂ → PointwiseGe r₁ r₂ →
      PointwiseGe (.node l₁ r₁) (.node l₂ r₂)

theorem treeSum_down_le_sum {ft : SumTree (Model Bin64)} {rt : SumTree ℝ}
    (hfin : ft.FiniteDown) (hle : SumTree.PointwiseLe ft rt) :
    Model.toReal ft.evalDown ≤ rt.evalReal := by
  induction hle with
  | leaf h => exact h
  | node hl hr ihl ihr =>
      have hfl := SumTree.isFinite_evalDown hfin.1
      have hfr := SumTree.isFinite_evalDown hfin.2.1
      have hfn : Model.isFinite (Model.add _ _ (mode := .down)) = true := hfin.2.2
      have hadd := isFinite_toReal_add_down_le hfl hfr hfn
      exact hadd.trans (add_le_add (ihl hfin.1) (ihr hfin.2.1))

theorem sum_le_treeSum_up {ft : SumTree (Model Bin64)} {rt : SumTree ℝ}
    (hfin : ft.FiniteUp) (hge : SumTree.PointwiseGe ft rt) :
    rt.evalReal ≤ Model.toReal ft.evalUp := by
  induction hge with
  | leaf h => exact h
  | node hl hr ihl ihr =>
      have hfl := SumTree.isFinite_evalUp hfin.1
      have hfr := SumTree.isFinite_evalUp hfin.2.1
      have hfn : Model.isFinite (Model.add _ _ (mode := .up)) = true := hfin.2.2
      have hadd := isFinite_le_toReal_add_up hfl hfr hfn
      exact (add_le_add (ihl hfin.1) (ihr hfin.2.1)).trans hadd

theorem directed_matvec_brackets_exact {N : ℕ}
    (P : Fin N → Fin N → ℝ) (v : Fin N → ℝ)
    (rowLo rowHi : Fin N → List (Model Bin64 × Model Bin64))
    (rowReal : Fin N → List (ℝ × ℝ))
    (hrowSum : ∀ i : Fin N, exactDotReal (rowReal i) = ∑ j : Fin N, P i j * v j)
    (hlenLo : ∀ i : Fin N, (rowLo i).length = (rowReal i).length)
    (hlenHi : ∀ i : Fin N, (rowHi i).length = (rowReal i).length)
    (hfinLo : ∀ i : Fin N, dotAccDownFinite (Model.zero Bin64 false) (rowLo i))
    (hfinHi : ∀ i : Fin N, dotAccUpFinite (Model.zero Bin64 false) (rowHi i))
    (hmemLo : ∀ i : Fin N, ∀ k (hk : k < (rowReal i).length),
      let pLo := ((rowLo i)[k]'(by have := hlenLo i; omega)).1
      let vLo := ((rowLo i)[k]'(by have := hlenLo i; omega)).2
      let pR := ((rowReal i)[k]'hk).1
      let vR := ((rowReal i)[k]'hk).2
      0 ≤ Model.toReal pLo ∧ Model.toReal pLo ≤ pR ∧
      0 ≤ Model.toReal vLo ∧ Model.toReal vLo ≤ vR)
    (hmemHi : ∀ i : Fin N, ∀ k (hk : k < (rowReal i).length),
      let pHi := ((rowHi i)[k]'(by have := hlenHi i; omega)).1
      let vHi := ((rowHi i)[k]'(by have := hlenHi i; omega)).2
      let pR := ((rowReal i)[k]'hk).1
      let vR := ((rowReal i)[k]'hk).2
      0 ≤ pR ∧ pR ≤ Model.toReal pHi ∧ 0 ≤ vR ∧ vR ≤ Model.toReal vHi) :
    ∀ i : Fin N,
      Model.toReal (dotAccDown (Model.zero Bin64 false) (rowLo i)) ≤ (∑ j : Fin N, P i j * v j) ∧
      (∑ j : Fin N, P i j * v j) ≤ Model.toReal (dotAccUp (Model.zero Bin64 false) (rowHi i)) := by
  intro i
  rw [← hrowSum i]
  exact ⟨dot_down_le_sum (rowLo i) (rowReal i) (hlenLo i) (hfinLo i) (hmemLo i),
    sum_le_dot_up (rowHi i) (rowReal i) (hlenHi i) (hfinHi i) (hmemHi i)⟩

/-! ## 6. Upward-rounded Horner & `p53` generator row (`biascheck.cpp:12-53`) -/

def hornerAccUp (acc xHat : Model Bin64) : List (Model Bin64) → Model Bin64
  | [] => acc
  | cHat :: rest =>
      hornerAccUp (Model.add (Model.mul acc xHat (mode := .up)) cHat (mode := .up)) xHat rest

def exactHornerReal (acc x : ℝ) : List ℝ → ℝ
  | [] => acc
  | c :: rest => exactHornerReal (acc * x + c) x rest

def hornerUpFinite (acc xHat : Model Bin64) : List (Model Bin64) → Prop
  | [] => Model.isFinite acc = true
  | cHat :: rest =>
      let prod := Model.mul acc xHat (mode := .up)
      let nxt := Model.add prod cHat (mode := .up)
      Model.isFinite acc = true ∧ Model.isFinite xHat = true ∧
        Model.isFinite cHat = true ∧ Model.isFinite prod = true ∧
        hornerUpFinite nxt xHat rest

private lemma hornerUpFinite_head_nxt
    {acc xHat cHat : Model Bin64} {rest : List (Model Bin64)}
    (h : hornerUpFinite acc xHat (cHat :: rest)) :
    Model.isFinite (Model.add (Model.mul acc xHat (mode := .up)) cHat (mode := .up)) = true := by
  cases rest with
  | nil => exact h.2.2.2.2
  | cons _ _ => exact h.2.2.2.2.1

lemma hornerAccUp_ge_aux :
    ∀ (fcs : List (Model Bin64)) (rcs : List ℝ)
      (acc xHat : Model Bin64) (accR : ℝ)
      (hlen : fcs.length = rcs.length),
      0 ≤ Model.toReal xHat →
      accR ≤ Model.toReal acc →
      hornerUpFinite acc xHat fcs →
      (∀ i (hi : i < rcs.length),
        rcs[i]'hi ≤ Model.toReal (fcs[i]'(hlen ▸ hi))) →
      exactHornerReal accR (Model.toReal xHat) rcs ≤ Model.toReal (hornerAccUp acc xHat fcs) := by
  intro fcs rcs acc xHat accR hlen hxNn hacc hfin hcoeff
  exact directed_list_fold_sound
    (fun a xs => hornerAccUp a xHat xs)
    (fun a rs => exactHornerReal a (Model.toReal xHat) rs)
    (fun a cHat => Model.add (Model.mul a xHat (mode := .up)) cHat (mode := .up))
    (fun a cR => a * Model.toReal xHat + cR)
    (fun a aR => aR ≤ Model.toReal a)
    (fun a xs => hornerUpFinite a xHat xs)
    (fun cHat cR => cR ≤ Model.toReal cHat)
    (fun _ => rfl)
    (fun _ _ _ => rfl)
    (fun _ => rfl)
    (fun _ _ _ => rfl)
    (fun a aR cHat cR _ hinv hf0 hrel => by
      have hnxtFin := hornerUpFinite_head_nxt hf0
      have hmul := isFinite_le_toReal_mul_up hf0.1 hf0.2.1 hf0.2.2.2.1
      have hadd := isFinite_le_toReal_add_up hf0.2.2.2.1 hf0.2.2.1 hnxtFin
      have hax : aR * Model.toReal xHat ≤ Model.toReal a * Model.toReal xHat :=
        mul_le_mul_of_nonneg_right hinv hxNn
      exact ⟨by linarith, hf0.2.2.2.2⟩)
    fcs rcs acc accR hlen hacc hfin hcoeff

theorem horner_up_sound
    (fcs : List (Model Bin64)) (rcs : List ℝ) (xHat : Model Bin64)
    (hlen : fcs.length = rcs.length)
    (hxNn : 0 ≤ Model.toReal xHat)
    (hfin : hornerUpFinite (Model.zero Bin64 false) xHat fcs)
    (hcoeff : ∀ i (hi : i < rcs.length),
      rcs[i]'hi ≤ Model.toReal (fcs[i]'(hlen ▸ hi))) :
    exactHornerReal 0 (Model.toReal xHat) rcs ≤
      Model.toReal (hornerAccUp (Model.zero Bin64 false) xHat fcs) := by
  exact hornerAccUp_ge_aux fcs rcs (Model.zero Bin64 false) xHat 0 hlen hxNn
    (by simp) hfin hcoeff

structure GenJump64 where
  qHat : Model Bin64
  hNextHat : Model Bin64

def genRowSumUp (acc hCurHat : Model Bin64) : List GenJump64 → Model Bin64
  | [] => acc
  | j :: rest =>
      let diff := Model.sub j.hNextHat hCurHat (mode := .up)
      let term := Model.mul j.qHat diff (mode := .up)
      genRowSumUp (Model.add acc term (mode := .up)) hCurHat rest

def exactGenSum : ℝ → List (ℝ × ℝ) → ℝ
  | _, [] => 0
  | hCur, (qR, hNextR) :: rest => qR * (hNextR - hCur) + exactGenSum hCur rest

def genRowSumFinite (acc hCurHat : Model Bin64) : List GenJump64 → Prop
  | [] => Model.isFinite acc = true
  | j :: rest =>
      let diff := Model.sub j.hNextHat hCurHat (mode := .up)
      let term := Model.mul j.qHat diff (mode := .up)
      let nxt := Model.add acc term (mode := .up)
      Model.isFinite acc = true ∧ Model.isFinite hCurHat = true ∧
        Model.isFinite j.qHat = true ∧ Model.isFinite j.hNextHat = true ∧
        Model.isFinite diff = true ∧ Model.isFinite term = true ∧
        genRowSumFinite nxt hCurHat rest

private lemma genRowSumFinite_head_nxt
    {acc hCurHat : Model Bin64} {j : GenJump64} {rest : List GenJump64}
    (h : genRowSumFinite acc hCurHat (j :: rest)) :
    Model.isFinite (Model.add acc
      (Model.mul j.qHat (Model.sub j.hNextHat hCurHat (mode := .up)) (mode := .up))
      (mode := .up)) = true := by
  cases rest with
  | nil => exact h.2.2.2.2.2.2
  | cons _ _ => exact h.2.2.2.2.2.2.1

private lemma genRowSumFinite_isFinite_genRowSumUp :
    ∀ (fjs : List GenJump64) (acc hCurHat : Model Bin64),
      genRowSumFinite acc hCurHat fjs →
      Model.isFinite (genRowSumUp acc hCurHat fjs) = true
  | [], _, _, h => h
  | _ :: rest, _acc, hCurHat, h => genRowSumFinite_isFinite_genRowSumUp rest _ hCurHat h.2.2.2.2.2.2

lemma genRowSumUp_ge_aux :
    ∀ (fjs : List GenJump64) (rjs : List (ℝ × ℝ))
      (acc hCurHat : Model Bin64) (accR : ℝ)
      (hlen : fjs.length = rjs.length),
      accR ≤ Model.toReal acc →
      genRowSumFinite acc hCurHat fjs →
      (∀ i (hi : i < rjs.length),
        let j := fjs[i]'(hlen ▸ hi)
        let r := rjs[i]'hi
        0 ≤ r.1 ∧ r.1 = Model.toReal j.qHat ∧ r.2 = Model.toReal j.hNextHat) →
      accR + exactGenSum (Model.toReal hCurHat) rjs ≤
        Model.toReal (genRowSumUp acc hCurHat fjs) := by
  intro fjs rjs acc hCurHat accR hlen hacc hfin hrel
  exact directed_list_fold_sound
    (fun a xs => genRowSumUp a hCurHat xs)
    (fun a rs => a + exactGenSum (Model.toReal hCurHat) rs)
    (fun a j => Model.add a (Model.mul j.qHat (Model.sub j.hNextHat hCurHat (mode := .up)) (mode := .up)) (mode := .up))
    (fun a r => a + r.1 * (r.2 - Model.toReal hCurHat))
    (fun a aR => aR ≤ Model.toReal a)
    (fun a xs => genRowSumFinite a hCurHat xs)
    (fun j r => 0 ≤ r.1 ∧ r.1 = Model.toReal j.qHat ∧ r.2 = Model.toReal j.hNextHat)
    (fun _ => rfl)
    (fun _ _ _ => rfl)
    (fun _ => by simp [exactGenSum])
    (fun _ _ _ => by simp [exactGenSum, add_assoc])
    (fun a aR j r _ hinv hf0 hr => by
      have hnxtFin := genRowSumFinite_head_nxt hf0
      have hsub := isFinite_le_toReal_sub_up hf0.2.2.2.1 hf0.2.1 hf0.2.2.2.2.1
      have hmul := isFinite_le_toReal_mul_up hf0.2.2.1 hf0.2.2.2.2.1 hf0.2.2.2.2.2.1
      have hadd := isFinite_le_toReal_add_up hf0.1 hf0.2.2.2.2.2.1 hnxtFin
      have hqNn : 0 ≤ Model.toReal j.qHat := hr.2.1 ▸ hr.1
      have hterm : r.1 * (r.2 - Model.toReal hCurHat) ≤
          Model.toReal (Model.mul j.qHat (Model.sub j.hNextHat hCurHat (mode := .up)) (mode := .up)) := by
        rw [hr.2.1, hr.2.2]
        exact (mul_le_mul_of_nonneg_left hsub hqNn).trans hmul
      exact ⟨by linarith, hf0.2.2.2.2.2.2⟩)
    fjs rjs acc accR hlen hacc hfin hrel

theorem upward_generator_row_sound
    (fjs : List GenJump64) (rjs : List (ℝ × ℝ))
    (baseHat mHat hCurHat : Model Bin64) (baseReal : ℝ)
    (hlen : fjs.length = rjs.length)
    (hbase : baseReal ≤ Model.toReal baseHat)
    (hmFin : Model.isFinite mHat = true)
    (hmPos : 0 < Model.toReal mHat)
    (hmZero : Model.isZero mHat = false)
    (hbaseFin : Model.isFinite baseHat = true)
    (hsumFin : genRowSumFinite (Model.zero Bin64 false) hCurHat fjs)
    (hdivFin : Model.isFinite (Model.div (genRowSumUp (Model.zero Bin64 false) hCurHat fjs)
      mHat (mode := .up)) = true)
    (hresFin : Model.isFinite (Model.add baseHat
      (Model.div (genRowSumUp (Model.zero Bin64 false) hCurHat fjs) mHat (mode := .up))
      (mode := .up)) = true)
    (hrel : ∀ i (hi : i < rjs.length),
      let j := fjs[i]'(hlen ▸ hi)
      let r := rjs[i]'hi
      0 ≤ r.1 ∧ r.1 = Model.toReal j.qHat ∧ r.2 = Model.toReal j.hNextHat) :
    baseReal + exactGenSum (Model.toReal hCurHat) rjs / Model.toReal mHat ≤
      Model.toReal (Model.add baseHat
        (Model.div (genRowSumUp (Model.zero Bin64 false) hCurHat fjs) mHat (mode := .up))
        (mode := .up)) := by
  let qSumHat := genRowSumUp (Model.zero Bin64 false) hCurHat fjs
  have hqSumGe : exactGenSum (Model.toReal hCurHat) rjs ≤ Model.toReal qSumHat := by
    simpa [qSumHat] using
      genRowSumUp_ge_aux fjs rjs (Model.zero Bin64 false) hCurHat 0 hlen (by simp) hsumFin hrel
  have hqSumFin : Model.isFinite qSumHat = true :=
    genRowSumFinite_isFinite_genRowSumUp fjs (Model.zero Bin64 false) hCurHat hsumFin
  have hdivUp := isFinite_le_toReal_div_up hqSumFin hmFin hmZero hdivFin
  have haddUp := isFinite_le_toReal_add_up hbaseFin hdivFin hresFin
  have hquot : exactGenSum (Model.toReal hCurHat) rjs / Model.toReal mHat ≤
      Model.toReal qSumHat / Model.toReal mHat :=
    div_le_div_of_nonneg_right hqSumGe hmPos.le
  exact le_trans (add_le_add hbase (hquot.trans hdivUp)) haddUp

/-! ## 7. Exponent-normalized `ScaledInterval64` & `denorm_min` guard (`heat3d_common.hpp:30-34, 102-129, 213-220`) -/

structure ScaledInterval64 where
  lo : Model Bin64
  hi : Model Bin64
  exp2 : ℤ

def ScaledInterval64.ValidNonneg (s : ScaledInterval64) : Prop :=
  Model.isFinite s.lo = true ∧ Model.isFinite s.hi = true ∧
    0 ≤ Model.toReal s.lo ∧ Model.toReal s.lo ≤ Model.toReal s.hi

def ScaledInterval64.RealMem (s : ScaledInterval64) (x : ℝ) : Prop :=
  Model.toReal s.lo * (2 : ℝ) ^ s.exp2 ≤ x ∧ x ≤ Model.toReal s.hi * (2 : ℝ) ^ s.exp2

def scaledMul (a b : ScaledInterval64) : ScaledInterval64 :=
  { lo := Model.mul a.lo b.lo (mode := .down)
    hi := Model.mul a.hi b.hi (mode := .up)
    exp2 := a.exp2 + b.exp2 }

def scaledOne : ScaledInterval64 :=
  { lo := Model.posOne Bin64
    hi := Model.posOne Bin64
    exp2 := 0 }

lemma scaledOne_validNonneg : scaledOne.ValidNonneg := by
  simp [ScaledInterval64.ValidNonneg, scaledOne, Model.isFinite_posOne, Model.toReal_posOne]

lemma scaledOne_mem_one : scaledOne.RealMem 1 := by
  simp [ScaledInterval64.RealMem, scaledOne, Model.toReal_posOne]

theorem scaled_mul_sound
    {a b : ScaledInterval64}
    (ha : a.ValidNonneg) (hb : b.ValidNonneg)
    (hfinLo : Model.isFinite (scaledMul a b).lo = true)
    (hfinHi : Model.isFinite (scaledMul a b).hi = true)
    (hloNn : 0 ≤ Model.toReal (scaledMul a b).lo)
    {x y : ℝ} (hx : a.RealMem x) (hy : b.RealMem y) :
    (scaledMul a b).ValidNonneg ∧ (scaledMul a b).RealMem (x * y) := by
  have hxNn : 0 ≤ x :=
    le_trans (mul_nonneg ha.2.2.1 (by positivity)) hx.1
  have hyNn : 0 ≤ y :=
    le_trans (mul_nonneg hb.2.2.1 (by positivity)) hy.1
  have hmulDn := isFinite_toReal_mul_down_le ha.1 hb.1 hfinLo
  have hmulUp := isFinite_le_toReal_mul_up ha.2.1 hb.2.1 hfinHi
  have hpow : (2 : ℝ) ^ (a.exp2 + b.exp2) = (2 : ℝ) ^ a.exp2 * (2 : ℝ) ^ b.exp2 :=
    zpow_add₀ (by norm_num) _ _
  have hloScale : Model.toReal (scaledMul a b).lo * (2 : ℝ) ^ (a.exp2 + b.exp2) ≤ x * y := by
    calc
      Model.toReal (scaledMul a b).lo * (2 : ℝ) ^ (a.exp2 + b.exp2)
          ≤ (Model.toReal a.lo * Model.toReal b.lo) * ((2 : ℝ) ^ a.exp2 * (2 : ℝ) ^ b.exp2) := by
            rw [hpow]
            exact mul_le_mul_of_nonneg_right hmulDn (by positivity)
      _ = (Model.toReal a.lo * (2 : ℝ) ^ a.exp2) * (Model.toReal b.lo * (2 : ℝ) ^ b.exp2) := by
            ring
      _ ≤ x * y :=
            mul_le_mul hx.1 hy.1 (mul_nonneg hb.2.2.1 (by positivity)) hxNn
  have hhiScale : x * y ≤ Model.toReal (scaledMul a b).hi * (2 : ℝ) ^ (a.exp2 + b.exp2) := by
    calc
      x * y ≤ (Model.toReal a.hi * (2 : ℝ) ^ a.exp2) * (Model.toReal b.hi * (2 : ℝ) ^ b.exp2) :=
        mul_le_mul hx.2 hy.2 hyNn (mul_nonneg (ha.2.2.1.trans ha.2.2.2) (by positivity))
      _ = (Model.toReal a.hi * Model.toReal b.hi) * ((2 : ℝ) ^ a.exp2 * (2 : ℝ) ^ b.exp2) := by
        ring
      _ ≤ Model.toReal (scaledMul a b).hi * (2 : ℝ) ^ (a.exp2 + b.exp2) := by
        rw [← hpow]
        exact mul_le_mul_of_nonneg_right hmulUp (by positivity)
  have hloLeHi : Model.toReal (scaledMul a b).lo ≤ Model.toReal (scaledMul a b).hi := by
    have hmulMono : Model.toReal a.lo * Model.toReal b.lo ≤ Model.toReal a.hi * Model.toReal b.hi :=
      mul_le_mul ha.2.2.2 hb.2.2.2 hb.2.2.1 (ha.2.2.1.trans ha.2.2.2)
    exact hmulDn.trans (hmulMono.trans hmulUp)
  exact ⟨⟨hfinLo, hfinHi, hloNn, hloLeHi⟩, ⟨hloScale, hhiScale⟩⟩

def scaledPow (base : ScaledInterval64) : ℕ → ScaledInterval64
  | 0 => scaledOne
  | n + 1 => scaledMul (scaledPow base n) base

theorem scaled_pow_sound
    (base : ScaledInterval64) (hb : base.ValidNonneg)
    {n : ℕ} (hfin : ∀ k < n,
      Model.isFinite (scaledMul (scaledPow base k) base).lo = true ∧
      Model.isFinite (scaledMul (scaledPow base k) base).hi = true ∧
      0 ≤ Model.toReal (scaledMul (scaledPow base k) base).lo)
    {x : ℝ} (hx : base.RealMem x) :
    (scaledPow base n).ValidNonneg ∧ (scaledPow base n).RealMem (x ^ n) := by
  induction n with
  | zero => exact ⟨scaledOne_validNonneg, by simpa [scaledPow] using scaledOne_mem_one⟩
  | succ k ih =>
      have ihk := ih (fun j hj => hfin j (Nat.lt_succ_of_lt hj))
      have hfk := hfin k (Nat.lt_succ_self k)
      have hmul := scaled_mul_sound ihk.1 hb hfk.1 hfk.2.1 hfk.2.2 ihk.2 hx
      simpa [scaledPow, pow_succ] using hmul

/-- Multiplication expression tree over `ScaledInterval64` supporting arbitrary balanced or
binary-squaring evaluation schedules. -/
inductive MulTree (α : Type*) where
  | leaf (x : α)
  | mul (l r : MulTree α)

def MulTree.evalReal : MulTree ℝ → ℝ
  | .leaf x => x
  | .mul l r => l.evalReal * r.evalReal

def MulTree.evalScaled : MulTree ScaledInterval64 → ScaledInterval64
  | .leaf s => s
  | .mul l r => scaledMul l.evalScaled r.evalScaled

def MulTree.FiniteNonneg : MulTree ScaledInterval64 → Prop
  | .leaf s => s.ValidNonneg
  | .mul l r =>
      l.FiniteNonneg ∧ r.FiniteNonneg ∧
      Model.isFinite (scaledMul l.evalScaled r.evalScaled).lo = true ∧
      Model.isFinite (scaledMul l.evalScaled r.evalScaled).hi = true ∧
      0 ≤ Model.toReal (scaledMul l.evalScaled r.evalScaled).lo

inductive MulTree.PointwiseMem : MulTree ScaledInterval64 → MulTree ℝ → Prop
  | leaf {s : ScaledInterval64} {x : ℝ} : s.RealMem x → PointwiseMem (.leaf s) (.leaf x)
  | mul {l₁ r₁ : MulTree ScaledInterval64} {l₂ r₂ : MulTree ℝ} :
      PointwiseMem l₁ l₂ → PointwiseMem r₁ r₂ → PointwiseMem (.mul l₁ r₁) (.mul l₂ r₂)

theorem mulTree_scaled_sound {ft : MulTree ScaledInterval64} {rt : MulTree ℝ}
    (hfin : ft.FiniteNonneg) (hmem : MulTree.PointwiseMem ft rt) :
    ft.evalScaled.ValidNonneg ∧ ft.evalScaled.RealMem rt.evalReal := by
  induction hmem with
  | leaf hs => exact ⟨hfin, hs⟩
  | mul hl hr ihl ihr =>
      rcases ihl hfin.1 with ⟨hvl, hml⟩
      rcases ihr hfin.2.1 with ⟨hvr, hmr⟩
      exact scaled_mul_sound hvl hvr hfin.2.2.1 hfin.2.2.2.1 hfin.2.2.2.2 hml hmr

/-- Binary-squaring evaluation tree for `x ^ n` matching `heat3d_common.hpp:180-204`. -/
def scaledPowSqTree (base : ScaledInterval64) : ℕ → MulTree ScaledInterval64
  | 0 => .leaf scaledOne
  | n + 1 =>
      let k := (n + 1) / 2
      have hk : k < n + 1 := Nat.div_lt_self (Nat.succ_pos n) (by decide)
      let half := scaledPowSqTree base k
      if (n + 1) % 2 = 0 then .mul half half else .mul (.mul half half) (.leaf base)
termination_by n => n

def realPowSqTree (x : ℝ) : ℕ → MulTree ℝ
  | 0 => .leaf 1
  | n + 1 =>
      let k := (n + 1) / 2
      have hk : k < n + 1 := Nat.div_lt_self (Nat.succ_pos n) (by decide)
      let half := realPowSqTree x k
      if (n + 1) % 2 = 0 then .mul half half else .mul (.mul half half) (.leaf x)
termination_by n => n

lemma realPowSqTree_evalReal (x : ℝ) (n : ℕ) :
    (realPowSqTree x n).evalReal = x ^ n := by
  induction n using Nat.strong_induction_on with
  | ind m ih =>
      cases m with
      | zero => simp [realPowSqTree, MulTree.evalReal]
      | succ k =>
          have hdiv : (k + 1) / 2 < k + 1 := Nat.div_lt_self (Nat.succ_pos k) (by decide)
          have ihk := ih ((k + 1) / 2) hdiv
          unfold realPowSqTree
          dsimp only
          split_ifs with hev
          · have h2 : (k + 1) / 2 * 2 = k + 1 := Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero hev)
            simp only [MulTree.evalReal, ihk, ← pow_add]
            rw [show (k + 1) / 2 + (k + 1) / 2 = k + 1 by omega]
          · have hmod : (k + 1) % 2 = 1 := by omega
            have h2 : (k + 1) / 2 * 2 + 1 = k + 1 := by omega
            simp only [MulTree.evalReal, ihk]
            rw [← pow_add, ← pow_succ, show (k + 1) / 2 + (k + 1) / 2 + 1 = k + 1 by omega]

lemma scaledPowSqTree_pointwiseMem (base : ScaledInterval64) {x : ℝ}
    (hx : base.RealMem x) (n : ℕ) :
    MulTree.PointwiseMem (scaledPowSqTree base n) (realPowSqTree x n) := by
  induction n using Nat.strong_induction_on with
  | ind m ih =>
      cases m with
      | zero =>
          simp only [scaledPowSqTree, realPowSqTree]
          exact .leaf scaledOne_mem_one
      | succ k =>
          have hdiv : (k + 1) / 2 < k + 1 := Nat.div_lt_self (Nat.succ_pos k) (by decide)
          have ihk := ih ((k + 1) / 2) hdiv
          unfold scaledPowSqTree realPowSqTree
          dsimp only
          split_ifs with hev
          · exact .mul ihk ihk
          · exact .mul (.mul ihk ihk) (.leaf hx)

def scaledPowSq (base : ScaledInterval64) (n : ℕ) : ScaledInterval64 :=
  (scaledPowSqTree base n).evalScaled

theorem scaled_pow_sq_sound (base : ScaledInterval64) (n : ℕ)
    (hfin : (scaledPowSqTree base n).FiniteNonneg)
    {x : ℝ} (hx : base.RealMem x) :
    (scaledPowSq base n).ValidNonneg ∧ (scaledPowSq base n).RealMem (x ^ n) := by
  have h := mulTree_scaled_sound hfin (scaledPowSqTree_pointwiseMem base hx n)
  rw [realPowSqTree_evalReal] at h
  exact h

theorem scaled_denorm_min_guard {x : ℝ}
    (hxHi : x ≤ (2 : ℝ) ^ (-1074 : ℤ)) :
    x ≤ Model.toReal (Model.posMinSubnormal Bin64) := by
  have hExp : Bin64.minSubnormalExponent = (-1074 : ℤ) := by decide
  have hmin : Model.toReal (Model.posMinSubnormal Bin64) = (2 : ℝ) ^ (-1074 : ℤ) := by
    rw [Model.toReal_posMinSubnormal, bpow_eq_two_zpow, hExp]
  exact hmin ▸ hxHi

end IEEE754Directed
