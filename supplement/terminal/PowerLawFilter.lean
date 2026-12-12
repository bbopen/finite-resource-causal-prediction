import Terminal
import CausalCore
import AgeLadder
import FilterDiameter
import LayerCollision
import KernelCore
import Mathlib

/-! Normalized power-law filters on chronological binary words. All ages start
at zero, and the physical input before the beginning of a word is zero. -/

noncomputable section
open Real Set Filter
open scoped Topology
namespace PowerLaw

/-! ## Taps, chronological evaluation, and endpoint errors -/

def tail (z : ℝ) (j : ℕ) : ℝ := ((j : ℝ) + 1) ^ (-z)

def powerWeight (z : ℝ) (j : ℕ) : ℝ := tail z j - tail z (j+1)

theorem weight_pos {z : ℝ} (hz : 0 < z) (j : ℕ) : 0 < powerWeight z j := by
  apply sub_pos.mpr
  apply Real.rpow_lt_rpow_of_neg (by positivity) _ (by linarith)
  push_cast
  linarith

theorem telescoping (z : ℝ) (n : ℕ) :
    ∑ j ∈ Finset.range n, powerWeight z j = 1 - tail z n := by
  induction n with
  | zero => simp [tail]
  | succ n ih => rw [Finset.sum_range_succ, ih, powerWeight]; ring

theorem tail_pos (z : ℝ) (j : ℕ) : 0 < tail z j :=
  Real.rpow_pos_of_pos (by positivity) _

theorem tail_le {z : ℝ} (hz : 0 ≤ z) {i j : ℕ} (h : i ≤ j) :
    tail z j ≤ tail z i := Real.rpow_le_rpow_of_nonpos (by positivity)
      (by exact_mod_cast Nat.succ_le_succ h) (by linarith)

theorem tail_limit {z : ℝ} (hz : 0 < z) :
    Tendsto (tail z) atTop (𝓝 0) :=
  (tendsto_rpow_neg_atTop hz).comp (tendsto_atTop_add_const_right _ (1:ℝ)
    tendsto_natCast_atTop_atTop)

private theorem continuous_power (z x y : ℝ) (hx : 0 < x) :
    ContinuousOn (fun u : ℝ => u ^ (-z)) (Icc x y) :=
  fun _ hu => (Real.hasDerivAt_rpow_const (Or.inl (hx.trans_le hu.1).ne')).continuousAt.continuousWithinAt

theorem weight_bounds {z : ℝ} (hz : 0 < z) (j : ℕ) :
    z * ((j : ℝ)+2)^(-z-1) ≤ powerWeight z j ∧
    powerWeight z j ≤ z * ((j : ℝ)+1)^(-z-1) := by
  obtain ⟨x,hx,eq⟩ := exists_hasDerivAt_eq_slope (fun t : ℝ => t ^ (-z))
    (fun t : ℝ => -z * t ^ (-z-1)) (show (j : ℝ)+1 < j+2 by linarith)
    (continuous_power z _ _ (by positivity))
    (fun t ht => Real.hasDerivAt_rpow_const (Or.inl (by linarith [ht.1] : t ≠ 0)))
  have val : powerWeight z j = z * x ^ (-z-1) := by
    unfold powerWeight tail
    push_cast
    rw [show (j : ℝ)+1+1=j+2 by ring]
    rw [show (j : ℝ)+2-(j+1)=1 by ring, div_one] at eq
    linarith
  rw [val]
  constructor <;> apply mul_le_mul_of_nonneg_left _ hz.le
  · exact Real.rpow_le_rpow_of_nonpos (by linarith [hx.1]) hx.2.le (by linarith)
  · exact Real.rpow_le_rpow_of_nonpos (by positivity) hx.1.le (by linarith)

theorem weight_age_antitone {z : ℝ} (hz : 0 < z) : Antitone (powerWeight z) := by
  apply antitone_nat_of_succ_le
  intro j
  apply (weight_bounds hz (j+1)).2.trans
  simpa [show (j:ℝ)+1+1=j+2 by ring] using (weight_bounds hz j).1

def gain (a b : ℝ) : ℝ := a/b * 2^(b-a)

theorem gain_gt_one {a b : ℝ} (ha : 2 ≤ a) (hab : a < b) : 1 < gain a b := by
  have h : 1 < b/a := (one_lt_div (by linarith)).mpr hab
  have lg := Real.log_lt_sub_one_of_pos (by linarith : 0 < b/a) h.ne'
  have la : 1 < a * Real.log 2 := by
    nlinarith [Real.log_two_gt_d9,
      mul_nonneg (sub_nonneg.mpr ha) (Real.log_pos (by norm_num : (1 : ℝ) < 2)).le]
  have e : Real.log (b/a) < Real.log 2 * (b-a) := by
    have t := mul_lt_mul_of_pos_right lg (show 0 < a by linarith)
    rw [sub_mul, div_mul_cancel₀ _ (by linarith : a ≠ 0)] at t
    nlinarith [mul_lt_mul_of_pos_right la (sub_pos.mpr hab)]
  rw [gain, Real.rpow_def_of_pos (by norm_num : (0:ℝ)<2)]
  have u := Real.exp_lt_exp.mpr e
  rw [Real.exp_log (by linarith : 0 < b/a)] at u
  have u' := (div_lt_iff₀ (by linarith : 0 < a)).mp u
  rw [div_mul_eq_mul_div, one_lt_div (by linarith)]
  linarith

/-- A uniform gain strictly above one, including the first older age. -/
theorem weight_gain {a b : ℝ} (ha : 2 ≤ a) (hab : a < b) {j : ℕ} (hj : 1 ≤ j) :
    gain a b * powerWeight b j ≤ powerWeight a j := by
  let x := (j : ℝ)+1
  have hx : 2 ≤ x := by dsimp [x]; exact_mod_cast Nat.succ_le_succ hj
  let k := gain a b
  have deriv (u : ℝ) (hu : x ≤ u) :
      HasDerivAt (fun t : ℝ => t^(-a) - k*t^(-b))
        (-a*u^(-a-1) - k*(-b*u^(-b-1))) u :=
    (Real.hasDerivAt_rpow_const (Or.inl (by linarith : u ≠ 0))).sub
      ((Real.hasDerivAt_rpow_const (Or.inl (by linarith : u ≠ 0))).const_mul k)
  obtain ⟨u,hu,eq⟩ := exists_hasDerivAt_eq_slope _ _ (show x < x+1 by linarith)
    (fun t ht => (deriv t ht.1).continuousAt.continuousWithinAt)
    (fun t ht => deriv t ht.1.le)
  have pu : 0 < u := by linarith [hu.1]
  have cmp := Real.rpow_le_rpow (by norm_num : (0:ℝ) ≤ 2) (hx.trans hu.1.le) (sub_nonneg.mpr hab.le)
  have scale : u ^ (-a-1) = u ^ (b-a) * u ^ (-b-1) := by
    rw [← Real.rpow_add pu]; ring_nf
  have kb : k*b = a*2^(b-a) := by dsimp [k,gain]; field_simp [show b ≠ 0 by linarith]
  have neg : -a*u^(-a-1) - k*(-b*u^(-b-1)) ≤ 0 := by
    rw [scale]
    nlinarith [mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left cmp
      (by linarith : 0 ≤ a)) (Real.rpow_nonneg pu.le (-b-1)),
      congrArg (fun t : ℝ => t*u^(-b-1)) kb]
  rw [show x+1-x=1 by ring, div_one] at eq
  change k * (x^(-b) - ((j+1 : ℕ)+1 : ℝ)^(-b)) ≤ x^(-a) - ((j+1 : ℕ)+1 : ℝ)^(-a)
  push_cast
  change k*(x^(-b)-(x+1)^(-b)) ≤ x^(-a)-(x+1)^(-a)
  linarith

theorem weight_strictAnti {j : ℕ} (hj : 1 ≤ j) :
    StrictAntiOn (fun z : ℝ => powerWeight z j) (Ici 2) := by
  intro a ha b _ hab
  exact (lt_mul_left (weight_pos (by linarith [show 2 ≤ a from ha] : 0 < b) j) (gain_gt_one ha hab))
    |>.trans_le (weight_gain ha hab hj)

def theta (a b : ℝ) : ℝ := (a+1)/(b+1)
def subConstant (a b : ℝ) : ℝ := min 1 (a * 2^(-a-1) / b^(theta a b))

theorem theta_range {a b : ℝ} (ha : 2 ≤ a) (hab : a < b) :
    0 < theta a b ∧ theta a b < 1 := by
  unfold theta
  exact ⟨div_pos (by linarith) (by linarith), (div_lt_one (by linarith)).mpr (by linarith)⟩

theorem subConstant_pos {a b : ℝ} (ha : 2 ≤ a) (hab : a < b) :
    0 < subConstant a b := by
  have : 0 < a := by linarith
  have : 0 < b := by linarith
  unfold subConstant
  positivity

private theorem weight_sub {a b : ℝ} (ha : 2 ≤ a) (hab : a < b) (j : ℕ) :
    subConstant a b * (powerWeight b j)^(theta a b) ≤ powerWeight a j := by
  let x := (j : ℝ)+1
  have x0 : 0 < x := by dsimp [x]; positivity
  have a0 : 0 < a := by linarith
  have b0 : 0 < b := by linarith
  have th := (theta_range ha hab).1
  have iden : (-b-1)*theta a b = -a-1 := by
    unfold theta; field_simp; ring
  have up := Real.rpow_le_rpow (weight_pos b0 j).le (weight_bounds b0 j).2 th.le
  change powerWeight b j ^ theta a b ≤ (b*x^(-b-1))^theta a b at up
  rw [Real.mul_rpow b0.le (Real.rpow_nonneg x0.le _), ← Real.rpow_mul x0.le, iden] at up
  have lo := Real.rpow_le_rpow_of_nonpos (by positivity : 0 < (j:ℝ)+2)
    (show (j:ℝ)+2 ≤ 2*x by dsimp [x]; linarith) (by linarith : -a-1 ≤ 0)
  rw [Real.mul_rpow (by norm_num) x0.le] at lo
  have c := (le_div_iff₀ (Real.rpow_pos_of_pos b0 (theta a b))).mp
    (min_le_right 1 (a*2^(-a-1)/b^theta a b))
  change subConstant a b * b^theta a b ≤ _ at c
  calc
    _ ≤ subConstant a b * (b^theta a b * x^(-a-1)) :=
      mul_le_mul_of_nonneg_left up (subConstant_pos ha hab).le
    _ ≤ a * (2^(-a-1)*x^(-a-1)) := by
      linarith only [mul_le_mul_of_nonneg_right c (Real.rpow_nonneg x0.le (-a-1))]
    _ ≤ _ := (mul_le_mul_of_nonneg_left lo a0.le).trans (weight_bounds a0 j).1

/-- Mass of selected taps, starting at age j. The last argument represents
every bit beyond the finite list. -/
def mass (z : ℝ) (j : ℕ) (bits : List Bool) (pad : Bool) : ℝ :=
  match bits with
  | [] => if pad then tail z j else 0
  | h::t => (if h then powerWeight z j else 0) + mass z (j+1) t pad

def output (z : ℝ) (w : List Bool) : ℝ := mass z 0 w.reverse false

def newest (w : List Bool) := w.reverse.headD false

def deficit (z : ℝ) (w : List Bool) : ℝ :=
  mass z 1 (w.reverse.tail.map (fun u => u == newest w)) (!newest w)

def diameter (a b : ℝ) := tail a 1 - tail b 1
def middle (a b : ℝ) := (tail a 1 + tail b 1)/2
def reflect (bit : Bool) (x : ℝ) := if bit then 1-x else x

theorem mass_range {z : ℝ} (hz : 0 < z) (w : List Bool) (j : ℕ) (pad : Bool) :
    0 ≤ mass z j w pad ∧ mass z j w pad ≤ tail z j := by
  induction w generalizing j with
  | nil => cases pad <;> simp [mass,(tail_pos z j).le]
  | cons h t ih =>
    have H := ih (j+1)
    have p := weight_pos hz j
    cases h <;> simp only [mass, Bool.false_eq_true, ite_false, ite_true, zero_add] <;>
      unfold powerWeight at * <;> constructor <;> linarith [H.1,H.2]

private theorem mass_compl (z : ℝ) (w : List Bool) (j : ℕ) (pad : Bool) :
    mass z j (w.map (!·)) (!pad) + mass z j w pad = tail z j := by
  induction w generalizing j with
  | nil => cases pad <;> simp [mass]
  | cons h t ih =>
    have H := ih (j+1)
    cases h <;> simp [mass,powerWeight] <;> linarith

private theorem mass_gain {a b : ℝ} (ha : 2 ≤ a) (hab : a < b) (w : List Bool)
    {j : ℕ} (hj : 1 ≤ j) (pad : Bool) :
    gain a b * mass b j w pad ≤ mass a j w pad := by
  induction w generalizing j with
  | nil =>
    cases pad
    · simp [mass]
    · simp only [mass,ite_true,tail]
      have j2 : (2:ℝ) ≤ j+1 := by exact_mod_cast Nat.succ_le_succ hj
      have powle := Real.rpow_le_rpow (by norm_num : (0:ℝ) ≤ 2) j2 (sub_nonneg.mpr hab.le)
      have gainle : gain a b ≤ ((j:ℝ)+1)^(b-a) :=
        (mul_le_of_le_one_left (by positivity) ((div_le_one (by linarith)).mpr hab.le)).trans powle
      have := mul_le_mul_of_nonneg_right gainle (Real.rpow_nonneg (by positivity : 0 ≤ (j:ℝ)+1) (-b))
      rw [← Real.rpow_add (by positivity), show b-a+-b = -a by ring] at this
      exact this
  | cons h t ih =>
    have H := ih (j := j+1) (by omega)
    cases h <;> simp [mass, mul_add, H, add_le_add (weight_gain ha hab hj) H]

theorem mass_anti {a b : ℝ} (ha : 2 ≤ a) (hab : a ≤ b) (w : List Bool)
    {j : ℕ} (hj : 1 ≤ j) (pad : Bool) : mass b j w pad ≤ mass a j w pad := by
  rcases hab.eq_or_lt with rfl | h
  · rfl
  exact (le_mul_of_one_le_left (mass_range (by linarith : 0 < b) w j pad).1
    (gain_gt_one ha h).le).trans (mass_gain ha h w hj pad)

private theorem mass_sub {a b : ℝ} (ha : 2 ≤ a) (hab : a < b) (w : List Bool)
    (j : ℕ) (pad : Bool) :
    subConstant a b * (mass b j w pad)^theta a b ≤ mass a j w pad := by
  have th := theta_range ha hab
  have c := (subConstant_pos ha hab).le
  induction w generalizing j with
  | nil =>
    cases pad
    · simp [mass, Real.zero_rpow th.1.ne']
    · simp only [mass,ite_true,tail, ← Real.rpow_mul (by positivity : 0 ≤ (j:ℝ)+1)]
      apply (mul_le_of_le_one_left (by positivity) (min_le_left ..)).trans
      apply Real.rpow_le_rpow_of_exponent_le (by linarith)
      have h : a ≤ b*theta a b := by
        unfold theta
        rw [← mul_div_assoc, le_div_iff₀ (by linarith)]
        nlinarith
      linarith
  | cons h t ih =>
    have H := ih (j+1)
    cases h
    · simpa [mass] using H
    · simp only [mass,ite_true]
      have sub := Real.rpow_add_le_add_rpow (weight_pos (by linarith : 0 < b) j).le
        (mass_range (by linarith : 0 < b) t (j+1) pad).1 th.1.le th.2.le
      exact (mul_le_mul_of_nonneg_left sub c).trans (by
        rw [mul_add]; exact add_le_add (weight_sub ha hab j) H)

theorem deficit_subadditivity {a b : ℝ} (ha : 2 ≤ a) (hab : a < b) (w : List Bool) :
    subConstant a b * deficit b w ^ theta a b ≤ deficit a w :=
  mass_sub ha hab ..

theorem output_orientation (z : ℝ) (w : List Bool) :
    output z w = reflect (newest w) (tail z 1 - deficit z w) := by
  unfold output newest deficit
  cases hw : w.reverse with
  | nil => simp [mass,reflect,newest,hw]
  | cons h t =>
    cases h
    · have H := mass_compl z t 1 false
      simp [newest,hw,mass,reflect] at *
      linarith
    · simp [newest,hw,mass,reflect,powerWeight,tail]; ring

/-- The unreflected physical output is the mass of the older opposite bits. -/
private theorem opposite (z : ℝ) (w : List Bool) :
    tail z 1 - deficit z w =
    mass z 1 (w.reverse.tail.map (fun u => !(u == newest w))) (newest w) := by
  have H := mass_compl z (w.reverse.tail.map (fun u => u == newest w)) 1 (!newest w)
  simp only [Bool.not_not,List.map_map,Function.comp_def] at H
  unfold deficit
  linarith

def Accurate (a b δ : ℝ) (w : List Bool) (y : ℝ) :=
  ∀ z ∈ Icc a b, |output z w - y| ≤ diameter a b/2 + δ

theorem correction_iff {a b δ v : ℝ} (ha : 2 ≤ a) (hab : a ≤ b) (w : List Bool) :
    Accurate a b δ w (reflect (newest w) (middle a b-v)) ↔
      deficit b w-δ ≤ v ∧ v ≤ deficit a w+δ := by
  have eq (z : ℝ) : |output z w - reflect (newest w) (middle a b-v)| =
      |(tail z 1 - deficit z w) - (middle a b-v)| := by
    rw [output_orientation]
    cases newest w <;> simp [reflect, abs_sub_comm]
  constructor
  · intro h
    have ha' := h a ⟨le_rfl,hab⟩
    have hb' := h b ⟨hab,le_rfl⟩
    rw [eq,abs_le] at ha' hb'
    unfold middle diameter at *
    constructor <;> linarith [ha'.2,hb'.1]
  · intro hv z hz
    have mono (x y : ℝ) (h : 2 ≤ x) (le : x ≤ y) :
        tail y 1 - deficit y w ≤ tail x 1 - deficit x w := by
      rw [opposite,opposite]
      exact mass_anti h le _ (by decide) _
    have t := mono a z ha hz.1
    have u := mono z b (ha.trans hz.1) hz.2
    rw [eq,abs_le]
    unfold middle diameter
    constructor <;> linarith [hv.1,hv.2]

/-! ## The minimax floor and offline codebook -/

/-- Canonical `KernelFamily` view of the power-law filter on `[a, b]` (`2 ≤ a < b`). -/
def toKernelFamily {a b : ℝ} (ha : 2 ≤ a) (hab : a < b) : GeneralKernel.KernelFamily a b where
  k := 1
  hk := le_rfl
  hab := hab
  S z j := tail z j
  S_zero z _ := by simp [tail]
  S_antitone_age z hz _ _ hij := tail_le (by linarith [hz.1]) hij
  S_nonneg z _ j := (tail_pos z j).le
  S_tendsto z hz := tail_limit (by linarith [hz.1])
  below_cross j hj θ hθ := by
    have hj0 : j = 0 := by omega
    subst hj0
    have ht0 (z : ℝ) : tail z 0 - tail z 1 = 1 - (2 : ℝ) ^ (-z) := by
      simp [tail]; norm_num
    rw [ht0 a, ht0 θ, ht0 b]
    have h1 := Real.rpow_le_rpow_of_exponent_le (by norm_num : (1 : ℝ) ≤ 2) (by linarith [hθ.1] : -θ ≤ -a)
    have h2 := Real.rpow_le_rpow_of_exponent_le (by norm_num : (1 : ℝ) ≤ 2) (by linarith [hθ.2] : -b ≤ -θ)
    exact ⟨by linarith, by linarith⟩
  above_cross j hj θ hθ := by
    have hanti := (weight_strictAnti hj).antitoneOn
    exact ⟨hanti (ha.trans hθ.1) (ha.trans hab.le) hθ.2, hanti ha (ha.trans hθ.1) hθ.1⟩
  weight_antitone_a _ _ _ hij := weight_age_antitone (by linarith) hij
  weight_antitone_b _ _ _ hij := weight_age_antitone (by linarith) hij

@[simp] theorem toKernelFamily_k {a b : ℝ} (ha : 2 ≤ a) (hab : a < b) :
    (toKernelFamily ha hab).k = 1 := rfl

@[simp] theorem toKernelFamily_S {a b : ℝ} (ha : 2 ≤ a) (hab : a < b) (z : ℝ) (j : ℕ) :
    (toKernelFamily ha hab).S z j = tail z j := rfl

private lemma mass_eq_sum (z : ℝ) (xs : List Bool) (j : ℕ) :
    mass z j xs false =
      ∑ i ∈ Finset.range xs.length, if xs[i]?.getD false then powerWeight z (j + i) else 0 := by
  induction xs generalizing j with
  | nil => simp [mass]
  | cons h t ih =>
    rw [mass, List.length_cons, Finset.sum_range_succ', ih (j + 1)]
    have hc : ∀ x ∈ Finset.range t.length,
        (if (h :: t)[x + 1]?.getD false then powerWeight z (j + (x + 1)) else 0) =
        (if t[x]?.getD false then powerWeight z ((j + 1) + x) else 0) := by
      intro x _
      simp only [List.getElem?_cons_succ, Nat.add_assoc, Nat.add_comm 1]
    rw [Finset.sum_congr rfl hc]
    simp [add_comm]

theorem output_eq_kernelEval {a b : ℝ} (ha : 2 ≤ a) (hab : a < b) (z : ℝ) (w : List Bool) :
    output z w = (toKernelFamily ha hab).eval z w := by
  unfold output GeneralKernel.KernelFamily.eval Checkpoint.recentFirst
  rw [mass_eq_sum z w.reverse 0, List.length_reverse]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp [GeneralKernel.KernelFamily.weight, powerWeight]

private lemma accurate_iff_kernel {a b : ℝ} (ha : 2 ≤ a) (hab : a < b) (δ : ℝ) (w : List Bool) (y : ℝ) :
    Accurate a b δ w y ↔ (toKernelFamily ha hab).Accurate δ w y := by
  unfold Accurate GeneralKernel.KernelFamily.Accurate diameter GeneralKernel.KernelFamily.diam
  simp only [toKernelFamily_k, toKernelFamily_S, output_eq_kernelEval ha hab]

/-- The best possible uniform absolute error with the entire chronological history. -/
theorem intrinsic_error_floor {a b e : ℝ} (ha : 2 ≤ a) (hab : a < b) :
    (∃ decode : List Bool → ℝ, ∀ w z, z ∈ Icc a b → |output z w-decode w| ≤ e) ↔
    diameter a b/2 ≤ e := by
  have h := (toKernelFamily ha hab).intrinsic_floor e
  simpa [diameter, GeneralKernel.KernelFamily.diam, output_eq_kernelEval ha hab] using h

/-- Absorb the constant in the fractional-power inequality using strict linear gain. -/
theorem uniform_power {a b : ℝ} (ha : 2 ≤ a) (hab : a < b) :
    ∃ s ∈ Ioo (0:ℝ) 1, ∀ w, (deficit b w)^s ≤ deficit a w := by
  let k := gain a b
  let c := subConstant a b
  have hk : 0 < log k := log_pos (gain_gt_one ha hab)
  have hc : log c ≤ 0 := log_nonpos (subConstant_pos ha hab).le (min_le_left ..)
  let l := log k/(2*(log k-log c))
  have den : 0 < 2*(log k-log c) := by linarith
  have l0 : 0 < l := div_pos hk den
  have l1 : l < 1 := (div_lt_one den).mpr (by linarith)
  have pay : 0 ≤ (1-l)*log k+l*log c := by
    have eq : l*(2*(log k-log c))=log k := div_mul_cancel₀ _ den.ne'
    linarith
  have th := theta_range ha hab
  let s := 1-l+l*theta a b
  have s0 : 0 < s := by dsimp [s]; nlinarith [mul_pos l0 th.1]
  refine ⟨s,⟨s0,by dsimp [s]; nlinarith [mul_pos l0 (sub_pos.mpr th.2)]⟩,?_⟩
  intro w
  let x := deficit b w
  let y := deficit a w
  have xn : 0 ≤ x := (mass_range (by linarith : 0 < b) _ _ _).1
  have yn : 0 ≤ y := (mass_range (by linarith : 0 < a) _ _ _).1
  change x^s ≤ y
  rcases xn.eq_or_lt with hx | hx
  · rw [← hx, Real.zero_rpow s0.ne']; exact yn
  have h₁ : k*x ≤ y := mass_gain ha hab _ (by decide : 1 ≤ 1) _
  have h₂ : c*x^(theta a b) ≤ y := deficit_subadditivity ha hab w
  have kp := lt_trans zero_lt_one (gain_gt_one ha hab)
  have cp := subConstant_pos ha hab
  have yp : 0 < y := (mul_pos kp hx).trans_le h₁
  have g := Real.log_le_log (mul_pos kp hx) h₁
  have f := Real.log_le_log (mul_pos cp (Real.rpow_pos_of_pos hx _)) h₂
  change log (k*x) ≤ log y at g
  change log (c*x^theta a b) ≤ log y at f
  rw [Real.log_mul kp.ne' hx.ne'] at g
  rw [Real.log_mul cp.ne' (Real.rpow_pos_of_pos hx _).ne', Real.log_rpow hx] at f
  apply (Real.log_le_log_iff (Real.rpow_pos_of_pos hx _) yp).mp
  rw [Real.log_rpow hx]
  dsimp only [s]
  nlinarith only [pay,mul_le_mul_of_nonneg_left g (sub_nonneg.mpr l1.le),
    mul_le_mul_of_nonneg_left f l0.le]

def Offline (a b δ : ℝ) (K : ℕ) : Prop :=
  ∃ (encode : List Bool → Fin K) (decode : Fin K → ℝ),
    ∀ w, Accurate a b δ w (decode (encode w))

def level (r : ℝ) (i : ℕ) := exp (-(r^i))
def levels (r δ : ℝ) := ⌈log (-log δ)/log r⌉₊

private theorem level_last {r δ : ℝ} (hr : 1 < r) (hd : 0 < δ) (hd1 : δ < 1) :
    level r (levels r δ) ≤ δ := by
  have h := Nat.le_ceil (log (-log δ)/log r)
  have l := (div_le_iff₀ (log_pos hr)).mp h
  have p := Real.exp_le_exp.mpr l
  rw [exp_log (neg_pos.mpr (log_neg hd hd1)), mul_comm,Real.exp_mul,exp_log (by linarith),
    Real.rpow_natCast] at p
  unfold level
  apply le_trans _ (Real.exp_log hd).le
  apply Real.exp_le_exp.mpr
  change -(r^⌈log (-log δ)/log r⌉₊) ≤ log δ
  linarith only [p]

/-- The label n denotes zero. All other labels refer to the exponential grid.
Selection uses only the fast endpoint deficit and a bounded number of comparisons. -/
def locateLevel (r x : ℝ) : (n : ℕ) → Fin (n+1)
  | 0 => 0
  | n+1 => if x ≤ level r (n+1) then Fin.last (n+1) else (locateLevel r x n).castSucc

private theorem locate_spec (r x : ℝ) (n : ℕ) (base : x ≤ level r 0) :
    let i := locateLevel r x n
    if i.val=n then x ≤ level r n else x ≤ level r i ∧ level r (i.val+1) ≤ x := by
  induction n with
  | zero => exact base
  | succ n ih =>
    by_cases small : x ≤ level r (n+1)
    · simpa only [locateLevel,ite_eq_left small,Fin.val_last,ite_true] using small
    · simp only [locateLevel,ite_eq_right small,Fin.val_castSucc,
        ite_eq_right (locateLevel r x n).isLt.ne]
      by_cases last : (locateLevel r x n).val=n
      · simp only [last,ite_true] at ih ⊢
        exact ⟨ih,(le_of_not_ge small)⟩
      · simpa only [ite_eq_right last] using ih

/-- Two reflected copies of the corrections exp(-r^i), plus the zero correction. -/
theorem offline_codebook {a b : ℝ} (ha : 2 ≤ a) (hab : a < b) :
    ∃ r > (1:ℝ), ∀ δ, 0 < δ → δ < 1 → Offline a b δ (2*(levels r δ+1)) := by
  obtain ⟨s,hs,H⟩ := uniform_power ha hab
  let r := 1/s
  have hr : 1 < r := (one_lt_div hs.1).mpr hs.2
  refine ⟨r,hr,?_⟩
  intro δ hd hd'
  let n := levels r δ
  let v (i : Fin (n+1)) := if i.val = n then 0 else level r i
  let index (w : List Bool) := locateLevel r (deficit b w) n
  have cover (w : List Bool) :
      deficit b w-δ ≤ v (index w) ∧ v (index w) ≤ deficit a w+δ := by
    have bound := (mass_range (by linarith : 0 < b) (w.reverse.tail.map (fun u => u == newest w))
      1 (!newest w)).2
    change deficit b w ≤ tail b 1 at bound
    have base : tail b 1 ≤ level r 0 := by
      simp only [tail, Nat.cast_one,one_add_one_eq_two,level,pow_zero]
      rw [Real.rpow_def_of_pos (by norm_num),Real.exp_le_exp]
      nlinarith [Real.log_two_gt_d9,mul_nonneg (show 0 ≤ b-2 by linarith)
        (Real.log_pos (by norm_num : (1:ℝ)<2)).le]
    have hh := locate_spec r (deficit b w) n (bound.trans base)
    change (if (index w).val=n then _ else _) at hh
    by_cases last : (index w).val=n
    · simp only [ite_eq_left last] at hh
      have ge : 0 ≤ deficit a w := (mass_range (by linarith : 0 < a) _ _ _).1
      have cutoff := level_last hr hd hd'
      change level r n ≤ δ at cutoff
      simp only [v,ite_eq_left last]
      constructor <;> linarith
    · simp only [ite_eq_right last] at hh
      have pay : level r (index w) ≤ deficit a w := by
        have powle := (Real.rpow_le_rpow (exp_pos _).le hh.2 hs.1.le).trans (H w)
        have eq : (level r ((index w).val+1))^s = level r (index w) := by
          rw [level, ← Real.exp_mul,level,pow_succ]
          congr 1
          dsimp only [r]
          field_simp [hs.1.ne']
        change (level r ((index w).val+1))^s ≤ deficit a w at powle
        rwa [eq] at powle
      simp only [v,ite_eq_right last]
      constructor <;> linarith [hh.1]
  let e : (Bool × Fin (n+1)) ≃ Fin (2*(n+1)) := Fintype.equivFinOfCardEq (by simp)
  let enc := fun w => e (newest w,index w)
  let dec := fun i => reflect (e.symm i).1 (middle a b-v (e.symm i).2)
  refine ⟨enc,dec,fun w => ?_⟩
  simpa only [enc,dec,Equiv.symm_apply_apply] using
    (correction_iff ha hab.le w).mpr (cover w)

/-! ## Collisions at a common physical time -/

theorem mass_append (z : ℝ) (u v : List Bool) (j : ℕ) (pad : Bool) :
    mass z j (u++v) pad = mass z j u false + mass z (j+u.length) v pad := by
  induction u generalizing j with
  | nil => simp [mass]
  | cons h t ih => simp [mass,ih,add_assoc,Nat.add_comm 1]

private theorem mass_zeros (z : ℝ) (n j : ℕ) :
    mass z j (List.replicate n false) false = 0 := by
  induction n generalizing j with
  | zero => simp [mass]
  | succ n ih => simp [List.replicate_succ,mass,ih]

private theorem mass_shift (z : ℝ) (n j : ℕ) :
    mass z j (List.replicate n false) true = tail z (j+n) := by
  induction n generalizing j with
  | zero => simp [mass]
  | succ n ih => simp [List.replicate_succ,mass,ih,Nat.add_right_comm,Nat.add_assoc]

private theorem mass_block {F S z : ℝ} (u : List Bool) (j : ℕ)
    (bounds : ∀ i, j ≤ i → i < j+u.length → F ≤ powerWeight z i ∧ powerWeight z i ≤ S) :
    F * u.count true ≤ mass z j u false ∧ mass z j u false ≤ S * u.count true := by
  induction u generalizing j with
  | nil => simp [mass]
  | cons h t ih =>
    obtain ⟨lo,hi⟩ := ih (j+1) (fun i h₁ h₂ => bounds i (by omega) (by simp; omega))
    have now := bounds j le_rfl (by simp)
    cases h <;> simp [mass] <;> constructor <;> linarith [now.1,now.2]

theorem run_append {C Q U Y : Type} (A : Checkpoint.Machine C Q U Y) (c : ℕ → C)
    (t : ℕ) (q : Q) (u v : List U) :
    Checkpoint.run A c t q (u++v) =
      Checkpoint.run A c (t+u.length) (Checkpoint.run A c t q u) v :=
  Checkpoint.run_append A c t q u v

private def probe (n : ℕ) := List.replicate (n-1) false ++ [true]
private def experiment (T n : ℕ) (u : List Bool) :=
  List.replicate (T-2*n) false ++ u ++ probe n

private theorem experiment_deficit (T : ℕ) {n : ℕ} (hn : 0 < n) (u : List Bool) (z : ℝ) :
    deficit z (experiment T n u) = mass z n u.reverse false := by
  have eq : 1+(n-1) = n := by omega
  simp [deficit,experiment,probe,newest,List.reverse_append,List.map_append,
    mass_append,mass_zeros,eq]

def ClockSafe {K : ℕ} (a b δ : ℝ) (A : Checkpoint.Clocked (Fin K) Bool ℝ) :=
  ∀ w, Accurate a b δ w (Checkpoint.output A id w)

def bandConstant (b : ℝ) := b * (3:ℝ)^(-b-1)/2

/-- One common final label at time T covers both a dense and a sparse block.
The final one and zero padding eliminate any contribution outside the block. -/
theorem physical_forced_band_at {a b δ : ℝ} (ha : 2 ≤ a) (hab : a < b) (hd : 0 ≤ δ)
    {K : ℕ} (A : Checkpoint.Clocked (Fin K) Bool ℝ)
    {n T : ℕ} (hn : 0 < n) (hT : 2*n ≤ T)
    (safe : ∀ w : List Bool, w.length = T → Accurate a b δ w (Checkpoint.output A id w)) :
    ∃ q : Fin K, bandConstant b * (n:ℝ)^(-b)-δ ≤ A.read T q + middle a b-1 ∧
      A.read T q + middle a b-1 ≤ 2*a*K*(n:ℝ)^(-a-1)+2*δ := by
  let pre := List.replicate (T-2*n) false
  let t₀ := T-2*n
  let start := Checkpoint.run A id 0 A.start pre
  let R (t : ℕ) (q : Fin K) (k : ℕ) := ∃ u : List Bool, u.length = t ∧
    Checkpoint.run A id t₀ start u = q ∧ u.count true = k
  let after (q : Fin K) := Checkpoint.run A id (t₀+n) q (probe n)
  let v (q : Fin K) := A.read T (after q)+middle a b-1
  let F := b*((3:ℝ)*n)^(-b-1)
  let S := a*(n:ℝ)^(-a-1)
  have a0 : 0 < a := by linarith
  have b0 : 0 < b := by linarith
  have n0 : (0:ℝ) < n := by exact_mod_cast hn
  have step (t : ℕ) (q : Fin K) (h : Bool) :
      ∃ q', ∀ k, R t q k → R (t+1) q' (k+h.toNat) := by
    refine ⟨A.step (t₀+t) q h,?_⟩
    rintro k ⟨u,hu,run,count⟩
    refine ⟨u++[h],by simp [hu],by simp [run_append,Checkpoint.run,hu,run],?_⟩
    cases h <;> simp [count]
  have safeBand (q k) (reach : R n q k) : F*k-δ ≤ v q ∧ v q ≤ S*k+2*δ := by
    obtain ⟨u,hu,run,count⟩ := reach
    let w := experiment T n u
    have plen : pre.length = t₀ := List.length_replicate ..
    have elen : w.length = T := by simp [w,experiment,probe,hu]; omega
    have afterEq : Checkpoint.run A id 0 A.start w = after q := by
      change Checkpoint.run A id 0 A.start ((pre++u)++probe n) = _
      rw [run_append,run_append A id 0 A.start pre u]
      simp [after,hu,plen,show Checkpoint.run A id t₀ (Checkpoint.run A id 0 A.start pre) u = q from run]
    have orient : newest w = true := by simp [newest,w,experiment,probe]
    have pred : Checkpoint.output A id w = reflect (newest w) (middle a b-v q) := by
      simp [Checkpoint.output,elen,afterEq,orient,reflect,v]; ring
    have acc := safe w elen
    rw [pred] at acc
    obtain ⟨l,r⟩ := (correction_iff ha hab.le w).mp acc
    change deficit b (experiment T n u)-δ ≤ _ at l
    change _ ≤ deficit a (experiment T n u)+δ at r
    rw [experiment_deficit T hn] at l r
    have fb (i : ℕ) (_h₁ : n ≤ i) (h₂ : i < n+u.reverse.length) : F ≤ powerWeight b i := by
      apply le_trans _ (weight_bounds b0 i).1
      apply mul_le_mul_of_nonneg_left _ b0.le
      have h : i+2 ≤ 3*n := by simp [hu] at h₂; omega
      exact Real.rpow_le_rpow_of_nonpos (by positivity) (by exact_mod_cast h) (by linarith)
    have sa (i : ℕ) (h₁ : n ≤ i) : powerWeight a i ≤ S := by
      apply (weight_bounds a0 i).2.trans
      apply mul_le_mul_of_nonneg_left _ a0.le
      exact Real.rpow_le_rpow_of_nonpos n0 (by exact_mod_cast (show n ≤ i+1 by omega)) (by linarith)
    have fast := (mass_block (F := F) (S := 1) (z := b) u.reverse n (fun i i₁ i₂ =>
      ⟨fb i i₁ i₂,by
        have mm := tail_le b0.le (Nat.zero_le i)
        simp [tail] at mm
        have tp := (tail_pos b (i+1)).le
        unfold powerWeight tail
        unfold tail at tp
        linarith⟩)).1
    have slow := (mass_block (F := 0) (S := S) (z := a) u.reverse n (fun i i₁ _ =>
      ⟨(weight_pos a0 i).le,sa i i₁⟩)).2
    simp [count] at fast slow
    constructor <;> linarith
  obtain ⟨q,l,r⟩ := LayerCollision.forced_band K n (Nat.zero_lt_of_lt A.start.isLt) R
    ⟨start,[],rfl,rfl,rfl⟩ step v F S δ (by dsimp [F]; positivity) (by dsimp [S]; positivity) safeBand
  have fac : (n:ℝ)^(-b-1) * n = (n:ℝ)^(-b) := by
    rw [← Real.rpow_add_one n0.ne']; ring_nf
  have eq : F*n/2 = bandConstant b * (n:ℝ)^(-b) := by
    dsimp only [F,bandConstant]
    rw [Real.mul_rpow (by norm_num) n0.le,← fac]
    ring
  rw [eq] at l
  refine ⟨after q,l,?_⟩
  dsimp only [S,v] at r
  linarith only [r]

theorem physical_forced_band {a b δ : ℝ} (ha : 2 ≤ a) (hab : a < b) (hd : 0 ≤ δ)
    {K : ℕ} (A : Checkpoint.Clocked (Fin K) Bool ℝ) (safe : ClockSafe a b δ A)
    {n T : ℕ} (hn : 0 < n) (hT : 2*n ≤ T) :
    ∃ q : Fin K, bandConstant b * (n:ℝ)^(-b)-δ ≤ A.read T q + middle a b-1 ∧
      A.read T q + middle a b-1 ≤ 2*a*K*(n:ℝ)^(-a-1)+2*δ :=
  physical_forced_band_at ha hab hd A hn hT (fun w _ => safe w)

/-! ## Clocked lower bounds and offline-versus-online separation -/

private theorem band_pos {b : ℝ} (h : 0 < b) : 0 < bandConstant b := by
  unfold bandConstant; positivity

theorem narrow_spread_lower {a b : ℝ} (ha : 2 ≤ a) (hab : a < b) (hsub : b < a+1) :
    ∃ c > (0:ℝ), ∃ δ₀ > (0:ℝ), ∀ δ ∈ Ioo (0:ℝ) δ₀,
      ∀ {K : ℕ} (A : Checkpoint.Clocked (Fin K) Bool ℝ), ClockSafe a b δ A →
        c * δ^(-(1-(b-a))/b) ≤ K := by
  let η := bandConstant b/6
  let d := 1-(b-a)
  have a0 : 0 < a := by linarith
  have b0 : 0 < b := by linarith
  have d0 : 0 < d := by dsimp [d]; linarith
  have bc := band_pos b0
  have η0 : 0 < η := div_pos (band_pos b0) (by norm_num)
  refine ⟨(bandConstant b/(4*a)) * (1/2:ℝ)^d * η^(d/b),by positivity,
    η*2^(-b),by positivity,?_⟩
  intro δ hδ K A good
  have δp := hδ.1
  let x := (δ/η)^(-1/b)
  have q0 := div_pos δp η0
  have xp : 0 < x := Real.rpow_pos_of_pos q0 _
  have identity : x^(-b) = δ/η := by
    rw [show x^(-b) = (δ/η)^((-1/b)*(-b)) from (Real.rpow_mul q0.le ..).symm,
      show (-1/b)*(-b)=1 by field_simp,Real.rpow_one]
  have x2 : 2 ≤ x := (Real.rpow_le_rpow_iff_of_neg xp (by norm_num) (neg_neg_of_pos b0)).mp
    (identity.trans_le ((div_le_iff₀ η0).mpr (by linarith [hδ.2])))
  let n := ⌊x⌋₊
  have floorle : (n:ℝ) ≤ x := Nat.floor_le xp.le
  have small : x < (n:ℝ)+1 := Nat.lt_floor_add_one x
  have np : 0 < n := by exact_mod_cast (show (0:ℝ) < n by linarith)
  have nr : (0:ℝ) < n := by exact_mod_cast np
  obtain ⟨_,lo,hi⟩ := physical_forced_band ha hab δp.le A good np (le_refl (2*n))
  have pay := Real.rpow_le_rpow_of_nonpos nr floorle (neg_nonpos.mpr b0.le)
  rw [identity] at pay
  have pay' := (div_le_iff₀ η0).mp pay
  dsimp only [η] at pay'
  have weighted : bandConstant b/2 * (n:ℝ)^(-b) ≤ 2*a*K*(n:ℝ)^(-a-1) := by linarith
  have undo := mul_le_mul_of_nonneg_right weighted (Real.rpow_nonneg nr.le (a+1))
  have hmul (e f : ℝ) : (n:ℝ)^e*(n:ℝ)^f=(n:ℝ)^(e+f) := (Real.rpow_add nr ..).symm
  simp only [mul_assoc,hmul,show -a-1+(a+1)=0 by ring,Real.rpow_zero,mul_one,
    show -b+(a+1)=d by dsimp [d]; ring] at undo
  have Kbound : bandConstant b/(4*a)*(n:ℝ)^d ≤ K := by
    rw [div_mul_eq_mul_div,div_le_iff₀ (by positivity)]; linarith
  have near := Real.rpow_le_rpow (by positivity : 0 ≤ (1/2:ℝ)*x)
    (show (1/2:ℝ)*x ≤ n by linarith) d0.le
  rw [Real.mul_rpow (by norm_num) xp.le] at near
  have eq : x^d = δ^(-d/b)*η^(d/b) := by
    dsimp [x]
    rw [← Real.rpow_mul q0.le, show (-1/b)*d = -(d/b) by ring,
      Real.div_rpow δp.le η0.le,Real.rpow_neg η0.le,div_inv_eq_mul,neg_div]
  rw [eq] at near
  exact le_trans (by
    convert mul_le_mul_of_nonneg_left near (show 0 ≤ bandConstant b/(4*a) by positivity) using 1
    ring) Kbound

/-- For the same output function and error budget, an arbitrary terminal encoder
has a doubly logarithmic alphabet. Every causal encoder, even given the exact time
at every update and read, has a polynomial lower bound. -/
theorem offline_vs_online_separation {a b : ℝ} (ha : 2 ≤ a) (hab : a < b) (hsub : b < a+1) :
    ∃ C > (0:ℝ), ∃ c > (0:ℝ), ∃ δ₀ > (0:ℝ), ∀ δ ∈ Ioo (0:ℝ) δ₀,
      (∃ L : ℕ, (L:ℝ) ≤ C*(1+log (-log δ)) ∧ Offline a b δ L) ∧
      (∀ {K : ℕ} (A : Checkpoint.Clocked (Fin K) Bool ℝ), ClockSafe a b δ A →
        c * δ^(-(1-(b-a))/b) ≤ K) := by
  obtain ⟨r,hr,code⟩ := offline_codebook ha hab
  obtain ⟨c,hc,δ₁,hδ₁,lower⟩ := narrow_spread_lower ha hab hsub
  have lr := log_pos hr
  refine ⟨4+2/log r,by positivity,c,hc,min δ₁ (exp (-1)),lt_min hδ₁ (exp_pos _),?_⟩
  intro δ hd
  have small := hd.2.trans_le (min_le_right ..)
  have small' : δ < 1 := small.trans (Real.exp_lt_one_iff.mpr (by norm_num))
  have lδ : 1 ≤ -log δ := by
    have := Real.log_lt_log hd.1 small
    rw [log_exp] at this
    linarith
  have lg := Real.log_nonneg lδ
  refine ⟨⟨_,?_,code δ hd.1 small'⟩,lower δ ⟨hd.1,hd.2.trans_le (min_le_left ..)⟩⟩
  have h := Nat.ceil_lt_add_one (div_nonneg lg lr.le)
  dsimp only [levels]
  push_cast
  simp only [div_eq_mul_inv] at h ⊢
  linarith [inv_pos.mpr lr]

/-- On the critical line, B is a device constant. Every clocked machine
satisfies delta >= C/8 * (B(K+1))^(-bK). Taking logs gives K log(K+2) = Ω(log M). -/
theorem unit_spread_lower {a : ℝ} (ha : 2 ≤ a) :
    ∃ B : ℕ, 1 ≤ B ∧ ∀ {δ : ℝ}, 0 ≤ δ → ∀ {K : ℕ}
      (A : Checkpoint.Clocked (Fin K) Bool ℝ), ClockSafe a (a+1) δ A →
      bandConstant (a+1)/8 * ((B*(K+1):ℕ):ℝ)^(-(a+1)*(K:ℝ)) ≤ δ := by
  let b := a+1
  have b0 : 0 < b := by dsimp [b]; linarith
  let C := bandConstant b
  have Cp : 0 < C := band_pos b0
  let B := ⌈8*a/C⌉₊+1
  have bl : 8*a ≤ (B:ℝ)*C := (div_le_iff₀ Cp).mp
    ((Nat.le_ceil (8*a/C)).trans (by dsimp [B]; push_cast; linarith))
  refine ⟨B,by dsimp [B]; omega,?_⟩
  intro δ hd K A good
  let R := B*(K+1)
  have R1 : 1 ≤ R := Nat.one_le_iff_ne_zero.mpr (by dsimp [R,B]; positivity)
  have rp : (0:ℝ) < R := by exact_mod_cast (show 0 < R by omega)
  have Rr : 1 ≤ (R:ℝ) := by exact_mod_cast R1
  let n (i : ℕ) := R^i
  let z (i : ℕ) := ((n i:ℕ):ℝ)^(-b)
  have monoN : Monotone n := pow_right_mono₀ R1
  have nz (i : ℕ) : 0 < n i := pow_pos (by omega) i
  have zp (i : ℕ) : 0 < z i := Real.rpow_pos_of_pos (by exact_mod_cast nz i) _
  have anti : Antitone z := fun i j le => Real.rpow_le_rpow_of_nonpos
    (by exact_mod_cast nz i) (by exact_mod_cast monoN le) (neg_nonpos.mpr b0.le)
  have zK : z K = (R:ℝ)^(-b*(K:ℝ)) := by
    dsimp [z,n]
    push_cast
    rw [← Real.rpow_natCast_mul rp.le]; ring_nf
  change C/8*(R:ℝ)^(-b*(K:ℝ)) ≤ δ
  rw [← zK]
  by_contra! small
  let T := 2*n K
  have bands (i : Fin (K+1)) := physical_forced_band ha (show a < b by dsimp [b]; linarith)
    hd A good (nz i) (Nat.mul_le_mul_left 2 (monoN (show i.val ≤ K by omega)))
  choose q l u using bands
  obtain ⟨i,j,ne,eq⟩ := Fintype.exists_ne_map_eq_of_card_lt q (by simp)
  have pay : 2*a*K*(R:ℝ)^(-b) ≤ C/4 := by
    have cut := Real.rpow_le_rpow_of_exponent_le Rr (show -b ≤ (-1:ℝ) by dsimp [b]; linarith)
    rw [Real.rpow_neg_one] at cut
    apply (mul_le_mul_of_nonneg_left cut (show (0:ℝ) ≤ 2*a*K by positivity)).trans
    rw [← div_eq_mul_inv,div_le_iff₀ rp]
    have bc : (R:ℝ) = B*(K+1:ℝ) := by simp [R]
    rw [bc]
    nlinarith [mul_le_mul_of_nonneg_right bl (Nat.cast_nonneg K)]
  have disjoint (i j : Fin (K+1)) (lt : i < j) (same : q i = q j) : False := by
    have lb := l i
    have ub := u j
    change C*z i-δ ≤ _ at lb
    rw [show -a-1 = -b by dsimp [b]; ring] at ub
    change _ ≤ 2*a*K*z j+2*δ at ub
    rw [same] at lb
    have next : z (i.val+1) = (R:ℝ)^(-b)*z i := by
      dsimp [z,n]
      push_cast
      rw [pow_succ, Real.mul_rpow (by positivity) rp.le,mul_comm]
    have aj := anti (show i.val+1 ≤ j.val from lt)
    rw [next] at aj
    have ub' := mul_le_mul_of_nonneg_left aj (show 0 ≤ 2*a*(K:ℝ) by positivity)
    have cmp := mul_le_mul_of_nonneg_right pay (zp i).le
    have small' := mul_le_mul_of_nonneg_left (anti (show i.val ≤ K by omega)) (show 0 ≤ C/8 by positivity)
    linarith
  rcases lt_or_gt_of_ne ne with h | h
  · exact disjoint i j h eq
  · exact disjoint j i h eq.symm

/-! ## Exact suffix windows and the offline lower bound -/

private def onesProbe (n : ℕ) := List.replicate n true ++ [false]

private theorem probe_deficit (z : ℝ) (n : ℕ) :
    deficit z (onesProbe n) = tail z (n+1) := by
  simp [onesProbe,deficit,newest,mass_shift,Nat.add_comm]

private theorem probe_output (z : ℝ) (n : ℕ) :
    output z (onesProbe n) = tail z 1-tail z (n+1) := by
  rw [output_orientation,probe_deficit]
  simp [newest,onesProbe,reflect]

private theorem pad_output (z : ℝ) (n : ℕ) (w : List Bool) :
    output z (List.replicate n false ++ w) = output z w := by
  simp [output,mass_append,mass_zeros]

/-- A raw reporter can use the current time and the literal most recent m inputs. -/
def SlidingWindow (a b δ : ℝ) (m : ℕ) := ∃ dec : ℕ → List Bool → ℝ,
  ∀ w, Accurate a b δ w (dec w.length (w.reverse.take m))

theorem sliding_window_iff {a b δ : ℝ} (ha : 2 ≤ a) (hab : a < b) (m : ℕ) :
    SlidingWindow a b δ (m+1) ↔ tail b (m+1) ≤ 2*δ := by
  have hker := (toKernelFamily ha hab).sliding_window_exact (by simp : (toKernelFamily ha hab).k ≤ m + 1) δ
  simp only [toKernelFamily_S] at hker
  rw [← hker]
  constructor
  · rintro ⟨dec, good⟩
    refine ⟨fun t u => dec t (List.ofFn fun i : Fin (min (m + 1) t) => u i.val), fun w => ?_⟩
    have htake : (List.ofFn fun i : Fin (min (m + 1) w.length) =>
        Checkpoint.window (m + 1) w i.val) = w.reverse.take (m + 1) := by
      refine List.ext_getElem (by simp) fun i hi₁ hi₂ => ?_
      simp only [List.length_ofFn, lt_min_iff] at hi₁
      rw [List.getElem_ofFn, List.getElem_take]
      unfold Checkpoint.window Checkpoint.recentFirst
      simp only [hi₁.1, decide_true, Bool.true_and]
      rw [List.getElem?_eq_getElem (by simpa using hi₁.2), Option.getD_some]
    dsimp only
    rw [htake]
    exact (accurate_iff_kernel ha hab δ w _).mp (good w)
  · rintro ⟨dec, good⟩
    refine ⟨fun t u => dec t (fun j => decide (j < m + 1) && u[j]?.getD false), fun w => ?_⟩
    have hwin : (fun j => decide (j < m + 1) && (w.reverse.take (m + 1))[j]?.getD false) =
        Checkpoint.window (m + 1) w := by
      funext j
      by_cases hj : j < m + 1
      · simp [Checkpoint.window, Checkpoint.recentFirst, hj, List.getElem?_take_of_lt hj]
      · simp [Checkpoint.window, hj]
    dsimp only
    rw [hwin]
    exact (accurate_iff_kernel ha hab δ w _).mpr (good w)

/-- Time-dependent one-shot reports include every offline encoder and every clocked
machine. The witnesses for the chain have exactly the same length. -/
def TimedOffline (a b δ : ℝ) (K : ℕ) := ∃ (enc : List Bool → Fin K) (dec : ℕ → Fin K → ℝ),
    ∀ w, Accurate a b δ w (dec w.length (enc w))

theorem offline_lower {a b : ℝ} (ha : 2 ≤ a) (hab : a < b) :
    ∃ B : ℕ, 2 ≤ B ∧ ∀ {K : ℕ} {δ : ℝ}, TimedOffline a b δ K →
      (2:ℝ)^(-b*(B:ℝ)^K)/4 ≤ δ := by
  let B := ⌈(b+1)/a⌉₊+2
  have B2 : 2 ≤ B := by dsimp [B]; omega
  have a0 : 0 < a := by linarith
  have b0 : 0 < b := by linarith
  have Ba : b+1 ≤ (B:ℝ)*a := (div_le_iff₀ a0).mp
    ((Nat.le_ceil ((b+1)/a)).trans (by dsimp [B]; push_cast; linarith))
  refine ⟨B,B2,?_⟩
  rintro K δ ⟨enc,dec,good⟩
  let p (i : ℕ) := 2^(B^i)
  have bp (i : ℕ) : 1 ≤ B^i := Nat.one_le_pow _ _ (by omega)
  have p2 (i : ℕ) : 2 ≤ p i := by
    simpa [p] using Nat.pow_le_pow_right (by decide : 0 < 2) (bp i)
  have pm : Monotone p := fun _ _ le => Nat.pow_le_pow_right (by decide)
    (Nat.pow_le_pow_right (by omega) le)
  let w (i : ℕ) := List.replicate (p K-p i) false ++ onesProbe (p i-2)
  have time (i : ℕ) (h : i ≤ K) : (w i).length = p K-1 := by
    have := pm h; have := p2 i; simp [w,onesProbe]; omega
  have value (i : ℕ) (z : ℝ) : output z (w i) = tail z 1-(p i:ℝ)^(-z) := by
    dsimp only [w]
    rw [pad_output,probe_output]
    unfold tail
    congr 2
    exact_mod_cast (show p i-2+1+1=p i by have := p2 i; omega)
  let low := fun i => output b (w i)
  let high := fun i => output a (w i)
  let e := diameter a b/2+δ
  have hits : Terminal.Hits (Iic K) (fun i => high i-e) (fun i => low i+e) K := by
    refine ⟨dec (p K-1),fun i hi => ⟨enc (w i),?_⟩⟩
    have l := (abs_le.mp (good (w i) b ⟨hab.le,le_rfl⟩)).1
    have r := (abs_le.mp (good (w i) a ⟨le_rfl,hab.le⟩)).2
    rw [time i hi] at l r
    exact ⟨by dsimp [high,e]; linarith,by dsimp [low,e]; linarith⟩
  have no := (Terminal.chain_criterion (Iic K) low high K e
    (((Set.finite_Iic K).image _).bddBelow)).mp hits
  by_contra! small
  apply no
  refine ⟨id,fun _ h => h,fun i hi => ?_⟩
  have ppos : 0 < (p i:ℝ) := by exact_mod_cast (show 0 < p i by have := p2 i; omega)
  have p1 : 1 ≤ (p i:ℝ) := by exact_mod_cast (show 1 ≤ p i by have := p2 i; omega)
  have nxt : (p (i+1):ℝ)^(-a) ≤ (p i:ℝ)^(-b)/2 := by
    have eq : p (i+1) = (p i)^B := by dsimp [p]; rw [pow_succ B, pow_mul]
    rw [eq,Nat.cast_pow,← Real.rpow_natCast_mul ppos.le]
    have h := Real.rpow_le_rpow_of_exponent_le p1 (show (B:ℝ)*(-a) ≤ -b+(-1) by linarith)
    rw [Real.rpow_add ppos, Real.rpow_neg_one,← div_eq_mul_inv] at h
    exact h.trans (div_le_div_of_nonneg_left (by positivity) (by norm_num) (by exact_mod_cast p2 i))
  have cost : (2:ℝ)^(-b*(B:ℝ)^K) ≤ (p i:ℝ)^(-b) := by
    apply le_trans _ (Real.rpow_le_rpow_of_nonpos ppos (show (p i:ℝ) ≤ (p K:ℝ) by exact_mod_cast pm hi.le) (by linarith : -b ≤ 0))
    simp [p,← Real.rpow_natCast_mul (by norm_num : (0:ℝ) ≤ 2),mul_comm]
  dsimp only [id_eq,low,high,e,diameter]
  rw [value,value]
  linarith

/-! ## Autonomous lower bound -/

/-- A clock-free machine needs at least (2δ)^(-1/b)-2 states. -/
theorem autonomous_lower {a b δ : ℝ} (ha : 2 ≤ a) (hab : a < b) {K : ℕ}
    (A : Checkpoint.Autonomous (Fin K) Bool ℝ)
    (safe : ∀ w, Accurate a b δ w (Checkpoint.output A (fun _ => ()) w)) :
    tail b (K+1) ≤ 2*δ := by
  have h := (toKernelFamily ha hab).autonomous_pumping_lower A
    (fun w => (accurate_iff_kernel ha hab δ w _).mp (safe w))
  simpa [Nat.add_comm] using h

/-! ## Encoding matching ages on a clock -/

/-- Relative index in an infinite zero-padded recent-first list. -/
private def seek (v : Bool) : List Bool → Option ℕ
  | [] => if v then none else some 0
  | h::t => if h=v then some 0 else (seek v t).map Nat.succ

def selected (z : ℝ) (j : ℕ) (xs : List Bool) (v : Bool) :=
  mass z j (xs.map (fun h => h == v)) (!v)

private theorem seek_head (xs : List Bool) : seek (xs.headD false) xs = some 0 := by
  cases xs <;> simp [seek]

private theorem seek_bounds {z : ℝ} (hz : 0 < z) (v : Bool) (xs : List Bool) (j : ℕ) :
    match seek v xs with
    | none => selected z j xs v = 0
    | some d => powerWeight z (j+d) ≤ selected z j xs v ∧ selected z j xs v ≤ tail z (j+d) := by
  induction xs generalizing j with
  | nil =>
    cases v <;> simp [seek,selected,mass,powerWeight,(tail_pos z (j+1)).le]
  | cons h xs ih =>
    by_cases eq : h=v
    · subst h
      simp only [seek,ite_true,Nat.add_zero,selected,List.map_cons,beq_self_eq_true,mass]
      have hh := mass_range hz (xs.map (fun h => h == v)) (j+1) (!v)
      constructor <;> unfold powerWeight <;> linarith [hh.1,hh.2]
    · have hh := ih (j+1)
      cases e : seek v xs with
      | none => simpa [seek,eq,e,selected,mass] using (by simpa [e] using hh :
          selected z (j+1) xs v = 0)
      | some d =>
        simp only [e] at hh
        simpa [seek,eq,e,selected,mass,Nat.add_assoc,Nat.add_comm 1] using hh

private def buffer (W : ℕ) (xs : List Bool) (i : Fin W) := xs[i.val]?.getD false

private def push {W : ℕ} (v : Bool) (f : Fin W → Bool) (i : Fin W) :=
  if h : i.val=0 then v else f ⟨i.val-1,by omega⟩

private theorem buffer_push (W : ℕ) (v : Bool) (xs : List Bool) :
    buffer W (v::xs) = push v (buffer W xs) := by
  funext i
  obtain ⟨i,h⟩ := i
  cases i <;> simp [buffer,push]

private def partialMass {W : ℕ} (z : ℝ) (j : ℕ) (f : Fin W → Bool) (v : Bool) :=
  mass z j (List.ofFn (fun i => f i == v)) false

private theorem split_selected (W : ℕ) (xs : List Bool) (z : ℝ) (j : ℕ) (v : Bool) :
    selected z j xs v = partialMass z j (buffer W xs) v + selected z (j+W) (xs.drop W) v := by
  induction W generalizing j xs with
  | zero => simp [partialMass,mass]
  | succ W ih =>
    cases xs with
    | nil =>
      have h := ih [] (j+1)
      cases v <;> simp [selected,partialMass,List.ofFn_succ,mass,buffer,powerWeight] at h ⊢ <;>
        try simp only [Nat.add_right_comm j 1 W,← Nat.add_assoc] at h ⊢
      all_goals linarith
    | cons b xs =>
      have h := ih xs (j+1)
      simp only [selected,List.map_cons,mass,partialMass,List.ofFn_succ,
        buffer,Fin.val_zero,List.getElem?_cons_zero,Option.getD_some,Fin.val_succ,
        List.getElem?_cons_succ,List.drop_succ_cons] at h ⊢
      rw [Nat.add_right_comm j 1 W] at h
      rw [← Nat.add_assoc]
      linarith

def past (w : List Bool) := (w.reverse ++ [false]).tail

theorem head_past (w : List Bool) : newest w :: past w = w.reverse ++ [false] := by
  cases h : w.reverse <;> simp [newest,past,h]

theorem past_snoc (w : List Bool) (u : Bool) : past (w++[u]) = newest w::past w := by
  rw [head_past]; simp [past]
theorem newest_snoc (w : List Bool) (u : Bool) : newest (w++[u]) = u := by simp [newest]

theorem deficit_past (w : List Bool) (v : ℝ) :
    deficit v w = selected v 1 (past w) (newest w) := by
  cases h : w.reverse with
  | nil => simp [past,h,deficit,newest,selected]
  | cons b t =>
    cases b <;> simp [past,h,deficit,newest,selected,mass_append,mass,powerWeight]
    have e := mass_append v (t.map (!·)) [] 1 true
    simp [mass] at e
    linarith

/-- Embed a physical period in a longer dyadic period by taking one or two
virtual ticks per input. Reset, readout and the queue of recent inputs stay on
physical time. This also handles odd and prime periods. -/
private def slot (P D t : ℕ) := t%P + min (t%P) (D-P)
private def stride (P D t : ℕ) := if t%P < D-P then 2 else 1
private def virtual (P D : ℕ) : ℕ → ℕ
  | 0 => 0
  | t+1 => virtual P D t + stride P D t

private theorem virtual_phase {P D : ℕ} (hP : 0 < P) (lo : P ≤ D) (hi : D ≤ 2*P) (t : ℕ) :
    virtual P D t % D = slot P D t := by
  induction t with
  | zero => simp [virtual,slot]
  | succ t ih =>
    rw [virtual,← Nat.mod_add_mod,ih]
    have h := Nat.mod_lt t hP
    have sr : (t+1)%P = (t%P+1)%P := (Nat.mod_add_mod ..).symm
    dsimp only [slot,stride]
    rw [sr]
    by_cases endp : t%P+1=P
    · rw [endp,Nat.mod_self]
      by_cases extra : t%P < D-P
      · rw [ite_eq_left extra,min_eq_left extra.le,show t%P+t%P+2=D by omega,Nat.mod_self]
        simp
      · rw [ite_eq_right extra,min_eq_right (by omega),show t%P+(D-P)+1=D by omega,Nat.mod_self]
        simp
    · rw [Nat.mod_eq_of_lt (show t%P+1<P by omega)]
      by_cases extra : t%P < D-P
      · rw [ite_eq_left extra,min_eq_left extra.le,min_eq_left (by omega),
          Nat.mod_eq_of_lt (by omega)]; omega
      · rw [ite_eq_right extra,min_eq_right (by omega),min_eq_right (by omega),
          Nat.mod_eq_of_lt (by omega)]; omega

private theorem virtual_age (P D s j : ℕ) {speed : ℕ} (h : ∀ t, stride P D t ≤ speed) :
    virtual P D s+j ≤ virtual P D (s+j) ∧ virtual P D (s+j) ≤ virtual P D s+speed*j := by
  induction j with
  | zero => simp
  | succ j ih =>
    have up := h (s+j)
    have dn : 1 ≤ stride P D (s+j) := by unfold stride; split <;> decide
    change virtual P D s+(j+1) ≤ virtual P D (s+j)+stride P D (s+j) ∧
      virtual P D (s+j)+stride P D (s+j) ≤ virtual P D s+speed*(j+1)
    rw [Nat.mul_succ]; omega

private def Cert {D n : ℕ} (P : ℕ) (L : AgeLadder.Schedule D n) (t : ℕ)
    (age : Option ℕ) (q : AgeLadder.Label n) : Prop :=
  match age with
  | none => q=none
  | some j => ∃ s, s+j=t ∧ L.Valid (virtual P D s) (virtual P D t) q

private def advancePhysical {D n : ℕ} (P : ℕ) (L : AgeLadder.Schedule D n)
    (p : ℕ) (q : AgeLadder.Label n) :=
  let v := slot P D p
  let q' := L.advance ((v+1)%D) q
  if p%P < D-P then L.advance ((v+2)%D) q' else q'

private theorem cert_tick {D n P : ℕ} (hP : 0 < P) (lo : P ≤ D) (hi : D ≤ 2*P)
    (L : AgeLadder.Schedule D n) (t : ℕ)
    (age : Option ℕ) (q : AgeLadder.Label n) (h : Cert P L t age q) :
    Cert P L (t+1) (age.map Nat.succ) (advancePhysical P L (t%P) q) := by
  have eq := virtual_phase hP lo hi t
  cases age with
  | none =>
    change q=none at h
    subst q
    simp [Cert,advancePhysical,AgeLadder.Schedule.advance]
  | some j =>
    obtain ⟨s,st,good⟩ := h
    refine ⟨s,by omega,?_⟩
    have one := L.tick good
    have two := L.tick one
    simp only [Nat.add_assoc] at two
    simp only [virtual,stride,advancePhysical,slot,Nat.mod_mod]
    rw [slot] at eq
    rw [← eq,Nat.mod_add_mod]
    split <;> rename_i cond
    · simpa [Nat.mod_add_mod] using two
    · simpa only [Nat.mod_add_mod] using one

private abbrev SingleState (W n : ℕ) := Bool × Bool × AgeLadder.Label n × (Fin W → Bool)

private def single {D n : ℕ} (P W : ℕ) (L : AgeLadder.Schedule D n)
    (read : SingleState W n → ℝ) : Checkpoint.Periodic P (SingleState W n) Bool ℝ where
  start := (false,false,none,fun _ => false)
  step p
    | (prev,now,q,f), h =>
      (now,h,advancePhysical P L p.val (if now=prev then q else L.enter 0 (slot P D p.val)),push now f)
  read _ := read

private def SingleInv {D n : ℕ} (P W : ℕ) (L : AgeLadder.Schedule D n) (w : List Bool) :
    SingleState W n → Prop
  | (prev,now,q,f) => prev = (past w).headD false ∧ now = newest w ∧
    Cert P L w.length (seek (!prev) (past w)) q ∧ f=buffer W (past w)

private theorem single_inv {P D n : ℕ} [NeZero P] (lo : P ≤ D) (hi : D ≤ 2*P)
    (W : ℕ) (L : AgeLadder.Schedule D n) (read : SingleState W n → ℝ) (w : List Bool) :
    let A := single P W L read
    SingleInv P W L w (Checkpoint.run A (Checkpoint.phase P) 0 A.start w) := by
  let A := single P W L read
  change SingleInv P W L w (Checkpoint.run A (Checkpoint.phase P) 0 A.start w)
  induction w using List.reverseRecOn with
  | nil => exact ⟨rfl,rfl,rfl,by funext i; simp [A,single,past,buffer]⟩
  | append_singleton w h ih =>
    rw [run_append]
    generalize eqn : Checkpoint.run A (Checkpoint.phase P) 0 A.start w = st at *
    obtain ⟨prev,now,q,f⟩ := st
    obtain ⟨hp,hn,hq,hf⟩ := ih
    change SingleInv P W L (w++[h]) (A.step (Checkpoint.phase P (0+w.length)) (prev,now,q,f) h)
    have phase : (Checkpoint.phase P (0+w.length)).val = w.length%P := by simp [Checkpoint.phase]
    simp only [A,single,SingleInv,phase,past_snoc,newest_snoc,List.headD_cons,
      List.length_append,List.length_singleton,buffer_push,← hn,← hf,
      and_true,true_and]
    have neg (v : Bool) : v ≠ !v := by cases v <;> decide
    by_cases eq : now=prev
    · rw [eq]
      simpa only [seek,ite_eq_right (neg prev),ite_true] using
        cert_tick (NeZero.pos P) lo hi L w.length _ q hq
    · have flip : (!now)=prev := by cases now <;> cases prev <;> simp at eq ⊢
      have last : seek prev (past w) = some 0 := hp ▸ seek_head (past w)
      have phase' : slot P D (w.length%P) = virtual P D w.length % D := by
        rw [virtual_phase (NeZero.pos P) lo hi]
        simp [slot]
      have reset : Cert P L w.length (some 0) (L.enter 0 (virtual P D w.length%D)) :=
        ⟨w.length,by omega,L.reset _⟩
      simpa only [seek,ite_eq_right (neg now),flip,last,ite_eq_right eq,phase'] using
        cert_tick (NeZero.pos P) lo hi L w.length (some 0) _ reset

/-! ## Placing a dyadic schedule on any physical period -/

def PeriodicBound (a b δ : ℝ) (P : ℕ) [NeZero P] (budget : ℝ) : Prop :=
  ∃ (K : ℕ) (A : Checkpoint.Periodic P (Fin K) Bool ℝ),
    (K:ℝ) ≤ budget ∧ ∀ w, Accurate a b δ w (Checkpoint.output A (Checkpoint.phase P) w)

private abbrev recode {C S U Y S' : Type} (A : Checkpoint.Machine C S U Y) (e : S ≃ S') :
    Checkpoint.Machine C S' U Y :=
  Checkpoint.relabel A e

private theorem recode_output {C S U Y S' : Type} (A : Checkpoint.Machine C S U Y) (e : S ≃ S')
    (clock : ℕ → C) (w : List U) : Checkpoint.output (recode A e) clock w = Checkpoint.output A clock w :=
  Checkpoint.relabel_output A e clock w

private theorem near_window {a b : ℝ} (ha : 2 ≤ a) (hab : a < b) (J : ℕ) :
    ∃ W : ℕ, ∀ xs h d, seek h xs = some d → d ≤ J →
      selected b 1 xs h ≤ partialMass b 1 (buffer W xs) h + tail b (W+1) ∧
      partialMass b 1 (buffer W xs) h + tail b (W+1) ≤ selected a 1 xs h := by
  have b0 : 0 < b := by linarith
  let credit := (gain a b-1)*(b*((J:ℝ)+3)^(-b-1))
  have pos : 0 < credit := mul_pos (sub_pos.mpr (gain_gt_one ha hab)) (by positivity)
  obtain ⟨W,hw⟩ := eventually_atTop.mp ((tail_limit b0).eventually_lt_const pos)
  refine ⟨W,fun xs h d hd dJ => ?_⟩
  have split := split_selected W xs b 1 h
  rw [Nat.add_comm 1 W] at split
  have rem := mass_range b0 ((xs.drop W).map (fun u => u == h)) (W+1) (!h)
  change 0 ≤ selected b (W+1) (xs.drop W) h ∧ selected b (W+1) (xs.drop W) h ≤ tail b (W+1) at rem
  have lo := seek_bounds b0 h xs 1
  rw [hd] at lo
  have minTap : b*((J:ℝ)+3)^(-b-1) ≤ powerWeight b (1+d) := by
    apply le_trans _ (weight_bounds b0 (1+d)).1
    apply mul_le_mul_of_nonneg_left _ b0.le
    apply Real.rpow_le_rpow_of_nonpos (by positivity) _ (by linarith)
    exact_mod_cast (show 1+d+2 ≤ J+3 by omega)
  have ga := mass_gain ha hab (xs.map (fun u => u == h)) (by decide : 1 ≤ 1) (!h)
  change gain a b * selected b 1 xs h ≤ selected a 1 xs h at ga
  have margin := mul_le_mul_of_nonneg_left (minTap.trans lo.1) (sub_nonneg.mpr (gain_gt_one ha hab).le)
  have enough := hw (W+1) (by omega)
  dsimp only [credit] at enough
  constructor <;> linarith [rem.1,rem.2]

private theorem single_upper {a b : ℝ} (ha : 2 ≤ a) (hab : a < b) (J : ℕ) :
    ∃ S > (0:ℝ), ∀ {P D n speed : ℕ} [NeZero P] (L : AgeLadder.Schedule D n)
      (_lo : P ≤ D) (_hi : D ≤ 2*P) (_hs : 0 < speed) (_strideMax : ∀ t, stride P D t ≤ speed)
      (δ : ℝ) (_old : tail b (L.p n/speed+1) ≤ δ)
      (_rows : ∀ i : Fin n, L.p i+2*L.w i ≤ J ∨
        ∀ d, L.p i ≤ speed*d → d < L.p i+2*L.w i →
          tail b (L.p i/speed+1) ≤ powerWeight a (1+d)),
      PeriodicBound a b δ P (S*(n+1)) := by
  obtain ⟨W,near⟩ := near_window ha hab J
  refine ⟨8*(2:ℝ)^W,by positivity,?_⟩
  intro P D n speed hP L lo hi hs strideMax δ old rows
  let read : SingleState W n → ℝ
    | (prev,h,q,f) =>
      let v₀ := partialMass b 1 f h + tail b (W+1)
      let v := if h=prev then v₀ else
        match q with
        | none => 0
        | some (i,_) => if L.p i+2*L.w i ≤ J then v₀ else tail b (L.p i/speed+1)
      reflect h (middle a b-v)
  let A := single P W L read
  let e := Fintype.equivFin (SingleState W n)
  refine ⟨_,recode A e,?_,?_⟩
  · simp only [SingleState,Fintype.card_prod,Fintype.card_bool,AgeLadder.Schedule.states,
      Fintype.card_fun,Fintype.card_fin,Nat.cast_mul,Nat.cast_add,Nat.cast_pow,Nat.cast_one,Nat.cast_ofNat]
    nlinarith [show 0 ≤ (2:ℝ)^W by positivity]
  intro w
  rw [recode_output]
  have inv := single_inv lo hi W L read w
  change SingleInv P W L w (Checkpoint.run A (Checkpoint.phase P) 0 A.start w) at inv
  generalize eqn : Checkpoint.run A (Checkpoint.phase P) 0 A.start w = st at inv
  obtain ⟨prev,h,q,f⟩ := st
  obtain ⟨hp,hh,hq,hf⟩ := inv
  change Accurate a b δ w (read (Checkpoint.run A (Checkpoint.phase P) 0 A.start w))
  rw [eqn]
  simp only [read]
  rw [hh,correction_iff ha hab.le,deficit_past,deficit_past,← hh,hf]
  have hd : 0 ≤ δ := (tail_pos b _).le.trans old
  have nearOK (d : ℕ) (e : seek h (past w) = some d) (small : d ≤ J) := near _ _ _ e small
  by_cases eq : h=prev
  · have zero : seek h (past w) = some 0 := by rw [eq,hp]; exact seek_head _
    have ok := nearOK 0 zero (Nat.zero_le _)
    simp only [ite_eq_left eq]
    constructor <;> linarith [ok.1,ok.2]
  · rw [ite_eq_right eq]
    have other : (!prev)=h := by cases prev <;> cases h <;> simp at eq ⊢
    rw [other] at hq
    have b0 : 0 < b := by linarith
    have a0 : 0 < a := by linarith
    have lower := seek_bounds a0 h (past w) 1
    have upper := seek_bounds b0 h (past w) 1
    cases eAge : seek h (past w) with
    | none =>
      rw [eAge] at lower upper hq
      change q=none at hq
      subst q
      simp only [lower,upper]; constructor <;> linarith
    | some d =>
      rw [eAge] at lower upper hq
      obtain ⟨s,st,valid⟩ := hq
      have va := virtual_age P D s d strideMax
      rw [st] at va
      cases q with
      | none =>
        change virtual P D s+L.p n ≤ virtual P D w.length at valid
        have ds : L.p n ≤ speed*d := by omega
        have ag := Nat.div_le_of_le_mul ds
        have minAge : L.p n/speed+1 ≤ 1+d := by omega
        have eb := upper.2.trans ((tail_le b0.le minAge).trans old)
        constructor <;> linarith [(weight_pos a0 (1+d)),lower.1]
      | some pair =>
        obtain ⟨i,sealed⟩ := pair
        obtain ⟨r,_,_,rr,dt,en,_⟩ := valid
        have ds : L.p i ≤ speed*d := by omega
        have dd : d < L.p i+2*L.w i := by omega
        by_cases small : L.p i+2*L.w i ≤ J
        · simp only [ite_eq_left small]
          have ok := nearOK d eAge (by omega)
          constructor <;> linarith [ok.1,ok.2]
        · simp only [ite_eq_right small]
          have ag := Nat.div_le_of_le_mul ds
          have eb := upper.2.trans (tail_le b0.le (show L.p i/speed+1 ≤ 1+d by omega))
          have ea := ((rows i).resolve_left small d ds dd).trans lower.1
          constructor <;> linarith

/-! ## Power meshes and the wide-spread periodic machine -/

def exponentAt (r : ℝ) (i : ℕ) := ⌈r^i⌉₊
def meshWidth (r : ℝ) (cap i : ℕ) := 2^(min cap (exponentAt r i))
def meshStart (r : ℝ) (cap i : ℕ) := ∑ j ∈ Finset.range i, meshWidth r cap j

theorem mesh_mono {r : ℝ} (hr : 1 ≤ r) (cap : ℕ) : Monotone (meshWidth r cap) :=
  fun _ _ le => Nat.pow_le_pow_right (by decide) (min_le_min_left cap
    (Nat.ceil_mono (pow_le_pow_right₀ hr le)))

private def powerMesh {r : ℝ} (hr : 1 ≤ r) (cap n : ℕ) : AgeLadder.Schedule (2^cap) n where
  p := meshStart r cap
  w := meshWidth r cap
  start := by simp [meshStart]
  positive _ := Nat.two_pow_pos _
  next _ := Finset.sum_range_succ ..
  nested i := pow_dvd_pow 2 (min_le_min_left cap
    (Nat.ceil_mono (pow_le_pow_right₀ hr (Nat.le_succ i))))
  period _ := pow_dvd_pow 2 (min_le_left ..)

theorem mesh_envelope {r : ℝ} (hr : 1 < r) (cap i : ℕ) :
    (meshStart r cap i : ℝ)+2*meshWidth r cap i+3 ≤ 8*((meshStart r cap i:ℝ)+2)^r := by
  let p := meshStart r cap
  let w := meshWidth r cap
  have r0 := zero_lt_one.trans hr
  have px : (p i:ℝ)+2 ≤ ((p i:ℝ)+2)^r := by
    simpa using Real.rpow_le_rpow_of_exponent_le (show 1 ≤ (p i:ℝ)+2 by linarith) hr.le
  have wle : (w i:ℝ) ≤ 2*((p i:ℝ)+2)^r := by
    cases i with
    | zero =>
      have e : exponentAt r 0 = 1 := by simp [exponentAt]
      have le : w 0 ≤ 2 := by simpa [w,meshWidth,e] using
          Nat.pow_le_pow_right (n := 2) (by decide) (min_le_right cap 1)
      have le' : (w 0:ℝ) ≤ 2 := by exact_mod_cast le
      linarith
    | succ j =>
      let m (i : ℕ) := min cap (exponentAt r i)
      have prev : w j ≤ p (j+1) := by dsimp [w,p,meshStart]; rw [Finset.sum_range_succ]; omega
      have step : (m (j+1):ℝ) ≤ r*m j+1 := by
        by_cases large : cap ≤ exponentAt r j
        · have h : m (j+1) ≤ cap := min_le_left ..
          have h' : (m (j+1):ℝ) ≤ cap := by exact_mod_cast h
          rw [show m j = cap from min_eq_left large]
          nlinarith [mul_nonneg (sub_nonneg.mpr hr.le) (Nat.cast_nonneg cap)]
        · rw [show m j=exponentAt r j from min_eq_right (by omega)]
          have h₁ := Nat.ceil_lt_add_one (pow_nonneg r0.le (j+1))
          rw [pow_succ] at h₁
          have h₂ := mul_le_mul_of_nonneg_left (Nat.le_ceil (r^j)) r0.le
          have h₃ : (m (j+1):ℝ) ≤ exponentAt r (j+1) := by exact_mod_cast min_le_right cap (exponentAt r (j+1))
          dsimp only [exponentAt] at *
          rw [pow_succ] at h₃
          linarith
      have h := Real.rpow_le_rpow_of_exponent_le (by norm_num : 1 ≤ (2:ℝ)) step
      rw [Real.rpow_add_one (by norm_num),mul_comm r,Real.rpow_mul (by norm_num)] at h
      simp only [Real.rpow_natCast] at h
      have prev' : ((2:ℝ)^m j) ≤ (p (j+1):ℝ)+2 := by
        have : (w j:ℝ) ≤ p (j+1) := by exact_mod_cast prev
        change ((2^m j:ℕ):ℝ) ≤ _ at this
        push_cast at this; linarith
      have wh : (w (j+1):ℝ) = (2:ℝ)^m (j+1) := by simp [w,meshWidth,m]
      rw [wh]
      linarith [Real.rpow_le_rpow (by positivity) prev' r0.le]
  change (p i:ℝ)+2*w i+3 ≤ _
  change _ ≤ 8*((p i:ℝ)+2)^r
  linarith

/-- The number of uncapped rows is controlled by log of the binary logarithm. -/
def depth (r : ℝ) (H : ℕ) := ⌈log (H.log2+1:ℝ)/log r⌉₊

theorem pow_depth {r : ℝ} (hr : 1 < r) (X : ℝ) (hX : 1 ≤ X) :
    X ≤ r^⌈log X/log r⌉₊ ∧ r^⌈log X/log r⌉₊ ≤ r*X := by
  let m := ⌈log X/log r⌉₊
  have lr := log_pos hr
  have X0 := zero_lt_one.trans_le hX
  have r0 := zero_lt_one.trans hr
  have lo := (div_le_iff₀ lr).mp (Nat.le_ceil (log X/log r))
  have hi := Nat.ceil_lt_add_one (div_nonneg (log_nonneg hX) lr.le)
  change log X ≤ (m:ℝ)*log r at lo
  change (m:ℝ) < _ at hi
  have hi' := mul_lt_mul_of_pos_right hi lr
  rw [add_mul,div_mul_cancel₀ _ lr.ne',one_mul] at hi'
  change X ≤ r^m ∧ r^m ≤ r*X
  constructor
  · apply (Real.log_le_log_iff X0 (pow_pos r0 m)).mp
    rwa [log_pow]
  · apply (Real.log_le_log_iff (pow_pos r0 m) (mul_pos r0 X0)).mp
    rw [log_pow,log_mul r0.ne' X0.ne']
    linarith

theorem mesh_cutoff {r : ℝ} (hr : 1 < r) (H cap : ℕ) {P : ℕ}
    (hP : 0 < P) (D : P ≤ 2^cap) :
    H ≤ meshStart r cap (depth r H + (H/P+1)) := by
  let G := depth r H
  have last : H.log2+1 ≤ exponentAt r G := by
    have h := ((pow_depth hr (H.log2+1:ℝ) (by linarith)).1.trans (Nat.le_ceil _))
    change (H.log2:ℝ)+1 ≤ (exponentAt r G:ℝ) at h
    exact_mod_cast h
  have w : min (2^cap) H ≤ meshWidth r cap G := by
    unfold meshWidth
    rcases le_total cap (exponentAt r G) with le | le
    · rw [min_eq_left le]; exact min_le_left ..
    · rw [min_eq_right le]
      exact (min_le_right ..).trans (Nat.lt_log2_self.le.trans (Nat.pow_le_pow_right (by decide) last))
  have block (j : ℕ) : j*meshWidth r cap G ≤ meshStart r cap (G+j) := by
    induction j with
    | zero => simp
    | succ j ih =>
      change (j+1)*_ ≤ meshStart r cap ((G+j)+1)
      rw [meshStart,Finset.sum_range_succ,Nat.succ_mul]
      exact Nat.add_le_add ih (mesh_mono hr.le cap (Nat.le_add_right ..))
  apply le_trans _ (block (H/P+1))
  by_cases small : H ≤ 2^cap
  · rw [min_eq_right small] at w
    exact w.trans (Nat.le_mul_of_pos_left _ (Nat.succ_pos _))
  · rw [min_eq_left (by omega)] at w
    exact (Nat.lt_div_mul_add hP (a := H)).le.trans (by
      rw [← Nat.succ_mul]
      exact Nat.mul_le_mul_left _ (D.trans w))

theorem eventual_power_payment {u v X Y : ℝ} (huv : u < v) (Y0 : 0 < Y) :
    ∃ N : ℕ, ∀ p : ℕ, N ≤ p → X*((p:ℝ)+2)^u ≤ Y*((p:ℝ)+2)^v := by
  have lim := (tendsto_rpow_atTop (sub_pos.mpr huv)).comp
    (tendsto_atTop_add_const_right _ (2:ℝ) tendsto_natCast_atTop_atTop)
  obtain ⟨N,hN⟩ := eventually_atTop.mp (lim.eventually_ge_atTop (X/Y))
  refine ⟨N,fun p hp => ?_⟩
  have g := (div_le_iff₀ Y0).mp (hN p hp)
  change X ≤ ((p:ℝ)+2)^(v-u)*Y at g
  have h := mul_le_mul_of_nonneg_right g (Real.rpow_nonneg (by positivity : 0 ≤ (p:ℝ)+2) u)
  rw [mul_right_comm (((p:ℝ)+2)^(v-u)),← Real.rpow_add (by positivity),sub_add_cancel] at h
  linarith

theorem slow_envelope {a r : ℝ} (a0 : 0 < a) (_hr : 1 < r) {p d : ℕ}
    (bound : (d:ℝ)+3 ≤ 8*((p:ℝ)+2)^r) :
    a*8^(-a-1)*((p:ℝ)+2)^(r*(-a-1)) ≤ powerWeight a (1+d) := by
  apply le_trans _ (weight_bounds a0 (1+d)).1
  rw [mul_assoc,Real.rpow_mul (by positivity),← Real.mul_rpow (by norm_num) (by positivity)]
  apply mul_le_mul_of_nonneg_left _ a0.le
  apply Real.rpow_le_rpow_of_nonpos (by positivity) _ (by linarith)
  push_cast; linarith

theorem wide_spread_periodic {a b : ℝ} (ha : 2 ≤ a) (hgap : a+1 < b) :
    ∃ r > (1:ℝ), ∃ S > (0:ℝ), ∀ (H P : ℕ) [NeZero P] (δ : ℝ), tail b H ≤ δ →
      PeriodicBound a b δ P (S*(depth r (2*H)+(2*H)/P+2:ℕ)) := by
  have a0 : 0 < a := by linarith
  have b0 : 0 < b := by linarith
  obtain ⟨r,hr,rb⟩ := exists_between ((one_lt_div (by linarith : 0 < a+1)).mpr hgap)
  have gap := (lt_div_iff₀ (by linarith : 0 < a+1)).mp rb
  obtain ⟨N,good⟩ := eventual_power_payment (X := (2:ℝ)^b) (Y := a*8^(-a-1))
    (show -b < r*(-a-1) by linarith) (by positivity)
  let J := ⌈8*((N:ℝ)+2)^r⌉₊
  obtain ⟨S,S0,build⟩ := single_upper ha (by linarith : a < b) J
  refine ⟨r,hr,S,S0,?_⟩
  intro H P _ δ hd
  let cap := if P=1 then 0 else Nat.log2 (P-1)+1
  have hP := NeZero.pos P
  have lo : P ≤ 2^cap := by
    by_cases eq : P=1
    · simp [cap,eq]
    · have h := Nat.lt_log2_self (n := P-1)
      simp only [cap,ite_eq_right eq]; omega
  have hi : 2^cap ≤ 2*P := by
    by_cases eq : P=1
    · simp [cap,eq]
    · have h := Nat.log2_self_le (show P-1 ≠ 0 by omega)
      simp only [cap,ite_eq_right eq,pow_succ]; omega
  let n := depth r (2*H) + ((2*H)/P+1)
  let L := powerMesh hr.le cap n
  have reach : 2*H ≤ L.p n := mesh_cutoff hr (2*H) cap hP lo
  have budget : S*(n+1:ℝ) = S*(depth r (2*H)+(2*H)/P+2:ℕ) := by
    dsimp [n]; push_cast; ring
  rw [← budget]
  apply build (speed := 2) L lo hi (by decide) (fun t => by unfold stride; split <;> decide) δ
    ((tail_le b0.le (show H ≤ L.p n/2+1 by omega)).trans hd)
  intro i
  have env := mesh_envelope hr cap i
  change (L.p i:ℝ)+2*L.w i+3 ≤ 8*((L.p i:ℝ)+2)^r at env
  by_cases young : L.p i ≤ N
  · left
    have mono := Real.rpow_le_rpow (by positivity : 0 ≤ (L.p i:ℝ)+2)
      (show (L.p i:ℝ)+2 ≤ N+2 by exact_mod_cast Nat.add_le_add_right young 2) (zero_lt_one.trans hr).le
    have ceil := Nat.le_ceil (8*((N:ℝ)+2)^r)
    change _ ≤ (J:ℝ) at ceil
    exact_mod_cast (show (L.p i:ℝ)+2*L.w i ≤ J by linarith)
  · right
    intro d _ dd
    have p := good (L.p i) (by omega)
    have h : (((L.p i:ℕ)/2:ℕ):ℝ)+1+1 ≥ ((L.p i:ℝ)+2)/2 := by
      have : L.p i+2 ≤ 2*(L.p i/2+2) := by omega
      linarith [show (L.p i:ℝ)+2 ≤ 2*(((L.p i/2:ℕ):ℝ)+2) by exact_mod_cast this]
    have f := Real.rpow_le_rpow_of_nonpos (by positivity : 0 < ((L.p i:ℝ)+2)/2) h (neg_nonpos.mpr b0.le)
    rw [Real.div_rpow (by positivity) (by norm_num),Real.rpow_neg (by norm_num : (0:ℝ)≤2),div_inv_eq_mul] at f
    apply (show tail b (L.p i/2+1) ≤ (2:ℝ)^b*((L.p i:ℝ)+2)^(-b) by
      unfold tail; push_cast; linarith).trans
    apply p.trans (slow_envelope a0 hr ?_)
    have : (d:ℝ) < (L.p i:ℝ)+2*L.w i := by exact_mod_cast dd
    linarith

/-! ## Clocked machines and a shared autonomous clock -/

private theorem stream_lift {P : ℕ} [NeZero P] {Q U Y : Type} (A : Checkpoint.Periodic P Q U Y) :
    ∃ B : Checkpoint.Clocked Q U Y, ∀ w, Checkpoint.output B id w = Checkpoint.output A (Checkpoint.phase P) w := by
  let B : Checkpoint.Clocked Q U Y :=
    ⟨A.start,fun t => A.step (Checkpoint.phase P t),fun t => A.read (Checkpoint.phase P t)⟩
  have same (w : List U) (t : ℕ) (q : Q) :
      Checkpoint.run B id t q w = Checkpoint.run A (Checkpoint.phase P) t q w := by
    induction w generalizing t q with
    | nil => rfl
    | cons h xs ih => exact ih _ _
  exact ⟨B,fun w => congrArg (A.read (Checkpoint.phase P w.length)) (same w 0 A.start)⟩

theorem wide_spread_clocked {a b : ℝ} (ha : 2 ≤ a) (hgap : a+1 < b) :
    ∃ r > (1:ℝ), ∃ S > (0:ℝ), ∀ (H : ℕ) (δ : ℝ), tail b H ≤ δ →
      ∃ (K : ℕ) (A : Checkpoint.Clocked (Fin K) Bool ℝ), ClockSafe a b δ A ∧
        (K:ℝ) ≤ S*(depth r (2*H)+2:ℕ) := by
  obtain ⟨r,hr,S,hS,h⟩ := wide_spread_periodic ha hgap
  refine ⟨r,hr,S,hS,fun H δ hd => ?_⟩
  obtain ⟨K,A,le,safe⟩ := h H (2*H+1) δ hd
  obtain ⟨B,hB⟩ := stream_lift A
  refine ⟨K,B,fun w => (hB w).symm ▸ safe w,?_⟩
  simpa [Nat.div_eq_of_lt (show 2*H < 2*H+1 by omega)] using le

theorem unit_spread_clocked {a : ℝ} (ha : 2 ≤ a) :
    ∃ C > (0:ℝ), ∀ (H : ℕ) (δ : ℝ), tail (a+1) H ≤ δ →
      ∃ (K : ℕ) (A : Checkpoint.Clocked (Fin K) Bool ℝ), ClockSafe a (a+1) δ A ∧
        (K:ℝ) ≤ C*(1+log (H+1:ℝ)) := by
  let b := a+1
  have b0 : 0 < b := by dsimp [b]; linarith
  have a0 : 0 < a := by linarith
  let k := a^(1/b)
  have k1 : 1 < k := Real.one_lt_rpow (by linarith) (by positivity)
  have k0 := zero_lt_one.trans k1
  have pay : a*k^(-b) = 1 := by
    dsimp only [k]
    rw [← Real.rpow_mul a0.le,show 1/b * -b = -1 by field_simp,Real.rpow_neg_one,mul_inv_cancel₀ a0.ne']
  let ε := (k-1)/2
  have ε0 : 0 < ε := by dsimp [ε]; linarith
  let slack (p : ℕ) := max 1 ⌊ε*((p:ℝ)+1)⌋₊
  have pos (p : ℕ) : 1 ≤ slack p := le_max_left ..
  have mono : Monotone slack := fun i j le => max_le_max_left _ (Nat.floor_mono
    (mul_le_mul_of_nonneg_left (by exact_mod_cast Nat.succ_le_succ le) ε0.le))
  have slackUp (p : ℕ) : (slack p:ℝ) ≤ 1+ε*((p:ℝ)+1) := by
    dsimp [slack]; push_cast
    exact max_le (by linarith [show 0 ≤ ε*((p:ℝ)+1) by positivity])
      (by linarith [Nat.floor_le (show 0 ≤ ε*((p:ℝ)+1) by positivity)])
  let J₀ := ⌈2/ε⌉₊
  let J := J₀+slack J₀+1
  obtain ⟨S,S0,build⟩ := single_upper ha (by dsimp [b]; linarith : a < b) J
  let r := 1+ε
  have r1 : 1 < r := by dsimp [r]; linarith
  have lr := Real.log_pos r1
  refine ⟨S*(5+4/log r),by positivity,?_⟩
  intro H δ hd
  let G := ⌈log (H+1:ℝ)/log r⌉₊
  let cap := H.log2+1
  let P := 2^cap
  have : NeZero P := ⟨(Nat.two_pow_pos _).ne'⟩
  let L := AgeLadder.build mono pos cap (4*G)
  have grow (i : ℕ) : r^i ≤ (AgeLadder.greedy slack i:ℝ)+1 := by
    induction i with
    | zero => simp [AgeLadder.greedy]
    | succ i ih =>
      let p := AgeLadder.greedy slack i
      have low := Nat.lt_floor_add_one (ε*((p:ℝ)+1))
      have le : (⌊ε*((p:ℝ)+1)⌋₊:ℝ) ≤ slack p := by
        exact Nat.cast_le.mpr (le_max_right ..)
      change r^(i+1) ≤ ((p+slack p+1:ℕ):ℝ)+1
      rw [pow_succ]
      push_cast
      apply (mul_le_mul_of_nonneg_right ih (zero_lt_one.trans r1).le).trans
      change ((p:ℝ)+1)*(1+ε) ≤ _
      linarith
  have rc : H ≤ AgeLadder.greedy slack G := by
    have low := (pow_depth r1 (H+1:ℝ) (by linarith)).1
    exact_mod_cast (show (H:ℝ) ≤ AgeLadder.greedy slack G by linarith [grow G])
  have reach : H ≤ L.p (4*G) := by
    change H ≤ AgeLadder.row slack cap (4*G)
    simpa only [min_eq_left rc] using AgeLadder.greedy_comparison mono pos cap H Nat.lt_log2_self.le G
  have rows (i : Fin (4*G)) : L.p i+2*L.w i ≤ L.p i+slack (L.p i)+1 := by
    have h := AgeLadder.width_budget pos cap (L.p i)
    change L.p i+2*L.w i-1 ≤ _ at h
    omega
  obtain ⟨K,A,bud,safe⟩ := build (P := P) (speed := 1) L le_rfl (by omega) (by decide)
    (fun t => by simp [stride,P]) δ ((tail_le b0.le (by simpa using reach.trans (Nat.le_succ _))).trans hd)
    (fun i => by
      by_cases small : L.p i ≤ J₀
      · left
        have h := mono small
        have h' := rows i
        dsimp only [J]; omega
      · right
        intro d _ dd
        have bnd := rows i
        have pd : d ≤ L.p i+slack (L.p i) := by omega
        have pd' : (d:ℝ) ≤ L.p i+slack (L.p i) := by exact_mod_cast pd
        have hk : 2 ≤ (L.p i:ℝ)*ε := (div_le_iff₀ ε0).mp
          ((Nat.le_ceil (2/ε)).trans (by exact_mod_cast (show J₀ ≤ L.p i by omega)))
        have bound : (d:ℝ)+3 ≤ k*((L.p i:ℝ)+2) := by
          have hi := slackUp (L.p i)
          dsimp only [ε] at hi hk ε0
          linarith
        have hp := Real.rpow_le_rpow_of_nonpos (by positivity : 0 < (d:ℝ)+3) bound (neg_nonpos.mpr b0.le)
        rw [Real.mul_rpow k0.le (by positivity)] at hp
        have hpay := mul_le_mul_of_nonneg_left hp a0.le
        rw [← mul_assoc,pay,one_mul] at hpay
        apply le_trans _ (weight_bounds a0 (1+d)).1
        simp only [tail,Nat.div_one,Nat.cast_add,Nat.cast_one]
        dsimp only [b] at hpay ⊢
        convert hpay using 1 <;> ring_nf)
  obtain ⟨B,hB⟩ := stream_lift A
  refine ⟨K,B,fun w => (hB w).symm ▸ safe w,bud.trans ?_⟩
  have lg := log_nonneg (by linarith : 1 ≤ (H:ℝ)+1)
  have size : (G:ℝ) < log (H+1:ℝ)/log r+1 := Nat.ceil_lt_add_one (div_nonneg lg lr.le)
  push_cast
  rw [mul_assoc S]
  apply mul_le_mul_of_nonneg_left _ S0.le
  simp only [div_eq_mul_inv] at size ⊢
  linarith [inv_pos.mpr lr]

private theorem share_projects {P N : ℕ} [NeZero P] {Q U Y : Type} (A : Checkpoint.Periodic P Q U Y)
    (w : List (Fin N → U)) (i : Fin N) :
    Checkpoint.output (Checkpoint.share A) (fun _ => ()) w i =
      Checkpoint.output A (Checkpoint.phase P) (w.map (· i)) :=
  Checkpoint.share_output A w i

theorem wide_spread_shared {a b : ℝ} (ha : 2 ≤ a) (hgap : a+1 < b) :
    ∃ r > (1:ℝ), ∃ C > (0:ℝ), ∀ (H N : ℕ) (δ : ℝ), tail b H ≤ δ →
      ∃ (Q : Type) (_ : Fintype Q) (A : Checkpoint.Joint (N+1) Unit Q Bool ℝ),
        (Fintype.card Q:ℝ) ≤ C^(N+1)*(H+1)*(depth r (2*H)+2:ℝ)^N ∧
        ∀ w i, Accurate a b δ (w.map (· i)) (Checkpoint.output A (fun _ => ()) w i) := by
  obtain ⟨r,hr,S,S0,h⟩ := wide_spread_periodic ha hgap
  let B := 4+3/log r
  have lr := log_pos hr
  have B1 : 1 ≤ B := by dsimp [B]; linarith [show (0:ℝ) ≤ 3/log r by positivity]
  let C := (2*S)*(B+2)
  have C0 : 0 < C := mul_pos (by positivity) (by linarith)
  refine ⟨r,hr,C,C0,?_⟩
  intro H N δ hd
  let G := depth r (2*H)+2
  let P := 2*H/G+1
  have gp : 0 < G := Nat.succ_pos _
  have : NeZero P := ⟨Nat.succ_ne_zero _⟩
  have knee : 2*H/P ≤ G := Nat.div_le_of_le_mul (by
    have := Nat.lt_mul_div_succ (2*H) gp
    simpa [P,Nat.mul_comm] using this.le)
  obtain ⟨K,A,bud,safe⟩ := h H P δ hd
  have Kbound : (K:ℝ) ≤ (2*S)*G := by
    have h' : depth r (2*H)+2*H/P+2 ≤ 2*G := by dsimp [G] at *; omega
    exact bud.trans (by simpa [mul_assoc,mul_comm,mul_left_comm] using
      mul_le_mul_of_nonneg_left (show ((depth r (2*H)+2*H/P+2:ℕ):ℝ) ≤ 2*G by exact_mod_cast h') S0.le)
  have Gbound : (G:ℝ) ≤ B*((H:ℝ)+1) := by
    let x := ((2*H).log2:ℝ)+1
    have x1 : 1 ≤ x := by dsimp [x]; linarith
    have lg := Real.log_le_sub_one_of_pos (zero_lt_one.trans_le x1)
    have ceil := Nat.ceil_lt_add_one (div_nonneg (Real.log_nonneg x1) lr.le)
    have logle : ((2*H).log2:ℝ) ≤ 2*H := by exact_mod_cast Nat.log2_le_self (2*H)
    change _ ≤ _ at lg
    dsimp only [G,depth,B]
    push_cast
    change (⌈log x/log r⌉₊:ℝ)+2 ≤ _
    dsimp only [x] at lg
    have le : log x ≤ 2*H := by dsimp only [x]; linarith
    simp only [div_eq_mul_inv] at ceil ⊢
    nlinarith [mul_le_mul_of_nonneg_right le (inv_pos.mpr lr).le,
      mul_nonneg (Nat.cast_nonneg H : (0:ℝ) ≤ H) (inv_pos.mpr lr).le,inv_pos.mpr lr]
  have hpg : P*G ≤ 2*H+G := by
    dsimp [P]; rw [Nat.succ_mul]; exact Nat.add_le_add_right (Nat.div_mul_le_self ..) _
  have pg : (P:ℝ)*G ≤ (B+2)*((H:ℝ)+1) := by
    linarith [show (P:ℝ)*G ≤ 2*H+G by exact_mod_cast hpg]
  refine ⟨Fin P × (Fin (N+1) → Fin K),inferInstance,Checkpoint.share A,?_,?_⟩
  · simp only [Fintype.card_prod,Fintype.card_fin,Fintype.card_fun,Nat.cast_mul,Nat.cast_pow]
    have Geq : (G:ℝ) = (depth r (2*H):ℝ)+2 := by simp [G]
    rw [← Geq]
    have up := pow_le_pow_left₀ (Nat.cast_nonneg K : (0:ℝ) ≤ K) Kbound (N+1)
    have Sbound : (2*S)^N ≤ C^N := pow_le_pow_left₀ (by positivity)
      (le_mul_of_one_le_right (by positivity : 0 ≤ 2*S) (show 1 ≤ B+2 by linarith)) _
    calc
      _ ≤ (P:ℝ)*((2*S)*G)^(N+1) := mul_le_mul_of_nonneg_left up (Nat.cast_nonneg _)
      _ = ((P:ℝ)*G)*(2*S)*(2*S)^N*(G:ℝ)^N := by rw [mul_pow,pow_succ,pow_succ (G:ℝ)]; ring
      _ ≤ ((B+2)*((H:ℝ)+1))*(2*S)*C^N*(G:ℝ)^N := by gcongr
      _ = _ := by rw [pow_succ]; dsimp [C]; ring
  · intro w i
    rw [share_projects]
    exact safe _

/-! ## Transporting symbol counts through the schedule -/

theorem phase_succ (P : ℕ) [NeZero P] (t : ℕ) :
    Checkpoint.phase P (t+1) = Checkpoint.phase P t+1 := by
  apply Fin.ext; simp [Checkpoint.phase,Fin.val_add,Nat.add_mod]

def bucket {P n : ℕ} [NeZero P] (L : AgeLadder.Schedule P n) :
    ℕ → Fin P → AgeLadder.Label n
  | 0,p => L.enter 0 p.val
  | j+1,p => L.advance p.val (bucket L j (p-1))

private theorem bucket_valid {P n : ℕ} [NeZero P] (L : AgeLadder.Schedule P n) (s j : ℕ) :
    L.Valid s (s+j) (bucket L j (Checkpoint.phase P (s+j))) := by
  induction j with
  | zero => exact L.reset s
  | succ j ih =>
    change L.Valid s (s+j+1) (L.advance ((s+j+1)%P) (bucket L j (Checkpoint.phase P (s+j+1)-1)))
    rw [phase_succ,add_sub_cancel_right]
    exact L.tick ih

theorem bucket_spec {P n : ℕ} [NeZero P] (L : AgeLadder.Schedule P n) (p : Fin P) (j : ℕ) :
    match bucket L j p with
    | none => L.p n ≤ j
    | some (i,_) => L.p i ≤ j ∧ j < L.p i+2*L.w i ∧ (L.w i=1 → j=L.p i) := by
  let s : Fin P := p-Checkpoint.phase P j
  have eq : Checkpoint.phase P (s.val+j) = p := by
    change Fin.ofNat P (s.val+j) = p
    have add : Fin.ofNat P (s.val+j) = s+Checkpoint.phase P j := by
      apply Fin.ext; simp [Checkpoint.phase,Fin.val_add,Nat.add_mod]
    rw [add,show s=p-Checkpoint.phase P j by rfl,sub_add_cancel]
  have h := bucket_valid L s.val j
  rw [eq] at h
  cases he : bucket L j p with
  | none => rw [he] at h; change s.val+L.p n ≤ s.val+j at h; omega
  | some v =>
    obtain ⟨i,k⟩ := v
    rw [he] at h
    obtain ⟨r,_,sr,rs,st,te,_⟩ := h
    refine ⟨by omega,by omega,?_⟩
    intro one
    omega

abbrev Atom (n : ℕ) := AgeLadder.Label n × Bool

def entries {P n : ℕ} [NeZero P] (L : AgeLadder.Schedule P n) (p : Fin P) (j : ℕ) :
    List Bool → List (Atom n)
  | [] => []
  | h::t => (bucket L j p,h)::entries L p (j+1) t

theorem entries_tick {P n : ℕ} [NeZero P] (L : AgeLadder.Schedule P n) (p : Fin P)
    (j : ℕ) (xs : List Bool) :
    entries L (p+1) (j+1) xs = (entries L p j xs).map
      (fun x => (L.advance (p+1).val x.1,x.2)) := by
  induction xs generalizing j with
  | nil => rfl
  | cons h xs ih => simp [entries,bucket,ih]

theorem count_capacity {P n : ℕ} [NeZero P] (L : AgeLadder.Schedule P n) (p : Fin P)
    (i : Fin n) (s h : Bool) (xs : List Bool) (j : ℕ) :
    (entries L p j xs).count (some (i,s),h) ≤ L.p i+2*L.w i-max j (L.p i) := by
  induction xs generalizing j with
  | nil => simp [entries]
  | cons v xs ih =>
    have tailb := ih (j+1)
    by_cases eq : (bucket L j p,v)=(some (i,s),h)
    · have hit := congrArg Prod.fst eq
      change bucket L j p=some (i,s) at hit
      have spec := bucket_spec L p j
      rw [hit] at spec
      simp only [entries,List.count_cons,beq_iff_eq,eq,ite_true]
      omega
    · simp [entries,eq]
      omega

/-- Pushforward of the multiset of live events, forgetting the absorbing old label. -/
theorem transport_count {n : ℕ} (f : AgeLadder.Label n → AgeLadder.Label n)
    (absorbs : f none=none) (xs : List (Atom n)) (i : Fin n × Bool) (h : Bool) :
    ((xs.map (fun x => (f x.1,x.2))).count (some i,h)) =
      ∑ j : Fin n × Bool, if f (some j)=some i then xs.count (some j,h) else 0 := by
  classical
  induction xs with
  | nil => simp
  | cons x xs ih =>
    obtain ⟨q,v⟩ := x
    simp only [List.map_cons,List.count_cons,beq_iff_eq,ih]
    cases q with
    | none => simp [absorbs]
    | some k =>
      have each (j : Fin n × Bool) :
          (if f (some j)=some i then xs.count (some j,h)+(if (some k,v)=(some j,h) then 1 else 0) else 0) =
          (if j=k ∧ v=h ∧ f (some k)=some i then 1 else 0) +
          (if f (some j)=some i then xs.count (some j,h) else 0) := by
        by_cases same : j=k <;> by_cases vb : v=h <;> by_cases hit : f (some j)=some i <;>
          simp_all [eq_comm,add_comm]
      simp only [each,Finset.sum_add_distrib]
      by_cases vb : v=h <;> by_cases hit : f (some k)=some i <;> simp [vb,hit,add_comm]

abbrev Registers {P n : ℕ} (L : AgeLadder.Schedule P n) :=
  (i : Fin n) → Bool → Bool → Fin (2*L.w i+1)

def encodeCounts {P n : ℕ} (L : AgeLadder.Schedule P n) (xs : List (Atom n)) :
    Registers L := fun i s h => ⟨min (xs.count (some (i,s),h)) (2*L.w i),by omega⟩

theorem counts_val {P n : ℕ} [NeZero P] (L : AgeLadder.Schedule P n)
    (p : Fin P) (j : ℕ) (xs : List Bool) (i : Fin n) (s h : Bool) :
    (encodeCounts L (entries L p j xs) i s h).val = (entries L p j xs).count (some (i,s),h) := by
  apply min_eq_left
  have := count_capacity L p i s h xs j
  omega

def pushCounts {P n : ℕ} [NeZero P] (L : AgeLadder.Schedule P n) (p : Fin P)
    (r : Registers L) (event : Bool) : Registers L := fun i s h =>
  let added := if (L.enter 0 p.val,event)=(some (i,s),h) then 1 else 0
  let carried := ∑ j : Fin n × Bool, if L.advance p.val (some j)=some (i,s) then (r j.1 j.2 h).val else 0
  ⟨min (added+carried) (2*L.w i),by omega⟩

theorem push_exact {P n : ℕ} [NeZero P] (L : AgeLadder.Schedule P n) (p : Fin P)
    (xs : List Bool) (event : Bool) :
    pushCounts L (p+1) (encodeCounts L (entries L p 0 xs)) event =
    encodeCounts L (entries L (p+1) 0 (event::xs)) := by
  funext i s h
  apply Fin.ext
  unfold pushCounts
  simp only [counts_val]
  rw [← min_eq_left (show (entries L (p+1) 0 (event::xs)).count (some (i,s),h) ≤ 2*L.w i by
    have := count_capacity L (p+1) i s h (event::xs) 0; omega)]
  simp only [entries,bucket,entries_tick,List.count_cons,beq_iff_eq,transport_count (L.advance (p+1).val) rfl]
  rw [Nat.add_comm]

def dot {P n : ℕ} (L : AgeLadder.Schedule P n) (weight : Fin n → ℝ)
    (r : Registers L) (h : Bool) := ∑ j : Fin n × Bool, weight j.1*(r j.1 j.2 h).val

def valueAtom {n : ℕ} (weight : Fin n → ℝ) (h : Bool) (x : Atom n) :=
  if x.2=h then x.1.elim 0 (fun j => weight j.1) else 0

theorem eval_counts {n : ℕ} (weight : Fin n → ℝ) (h : Bool) (xs : List (Atom n)) :
    ∑ j : Fin n × Bool, weight j.1 * (xs.count (some j,h):ℝ) =
      (xs.map (valueAtom weight h)).sum := by
  classical
  induction xs with
  | nil => simp
  | cons x xs ih =>
    obtain ⟨q,v⟩ := x
    simp only [List.count_cons,beq_iff_eq,Nat.cast_add,mul_add,Finset.sum_add_distrib,
      ih,List.map_cons,List.sum_cons]
    rw [add_comm _ ((xs.map (valueAtom weight h)).sum)]
    apply congrArg (fun x => (xs.map (valueAtom weight h)).sum + x)
    cases q with
    | none => simp [valueAtom]
    | some j =>
      by_cases eq : v=h <;> simp [valueAtom,eq]

theorem dot_eq {P n : ℕ} [NeZero P] (L : AgeLadder.Schedule P n) (weight : Fin n → ℝ)
    (h : Bool) (p : Fin P) (j : ℕ) (xs : List Bool) :
    dot L weight (encodeCounts L (entries L p j xs)) h =
      ((entries L p j xs).map (valueAtom weight h)).sum := by
  simp only [dot,counts_val]
  exact eval_counts ..

/-! ## Reading a transported histogram -/

theorem mass_pad_same (z : ℝ) (j k : ℕ) (h : Bool) :
    mass z j (List.replicate k h) h = (if h then tail z j else 0) := by
  induction k generalizing j with
  | zero => rfl
  | succ n ih => cases h <;> simp [List.replicate_succ,mass,ih,powerWeight]

def older (H : ℕ) (w : List Bool) := past w ++ List.replicate H false

theorem selected_older (z : ℝ) (H : ℕ) (w : List Bool) :
    selected z 1 (older H w) (newest w) = deficit z w := by
  rw [deficit_past]
  simp only [older,selected,List.map_append,List.map_replicate,mass_append]
  have base := mass_append z ((past w).map (fun x => x == newest w)) [] 1 (!newest w)
  cases e : newest w <;> simp [e,mass_pad_same,mass] at base ⊢; linarith

theorem report_entries {a b : ℝ} (ha : 0 < a) (hb : 0 < b) {P n : ℕ} [NeZero P]
    (L : AgeLadder.Schedule P n) (H : ℕ) (reach : H ≤ L.p n) (weight : Fin n → ℝ)
    (localWeight : ∀ p j (i : Fin n) s, bucket L j p = some (i,s) →
      powerWeight b (j+1) ≤ weight i ∧ weight i ≤ powerWeight a (j+1))
    (p : Fin P) (j : ℕ) (xs : List Bool) (h : Bool) (long : H ≤ j+xs.length) :
    let v := ((entries L p j xs).map (valueAtom weight h)).sum
    selected b (j+1) xs h ≤ v+tail b (max H j+1) ∧ v ≤ selected a (j+1) xs h := by
  induction xs generalizing j with
  | nil =>
    have hj : H ≤ j := by simpa using long
    cases h <;> simp [max_eq_right hj,entries,selected,mass,(tail_pos a _).le,(tail_pos b _).le]
  | cons u xs ih =>
    obtain ⟨l,r⟩ := ih (j+1) (by simp at long; omega)
    have dec := tail_le hb.le (show max H j+1 ≤ max H (j+1)+1 by omega)
    change mass b _ _ _ ≤ _ at l
    simp only [selected,List.map_cons,mass,entries,List.sum_cons,valueAtom] at l r ⊢
    cases he : bucket L j p with
    | none =>
      have bound := bucket_spec L p j
      rw [he] at bound
      have old : H ≤ j := reach.trans bound
      rw [max_eq_right old]
      rw [max_eq_right (by omega : H ≤ j+1)] at l
      have pa := weight_pos ha (j+1)
      have pb := weight_pos hb (j+1)
      by_cases eq : u=h <;> simp [eq] <;> constructor <;> unfold powerWeight at * <;> linarith
    | some v =>
      obtain ⟨i,s⟩ := v
      have bounds := localWeight p j i s he
      by_cases eq : u=h <;> simp [eq] <;> constructor <;> linarith [bounds.1,bounds.2]

def histogram {P n : ℕ} [NeZero P] (a b : ℝ) (L : AgeLadder.Schedule P n)
    (H : ℕ) (weight : Fin n → ℝ) : Checkpoint.Periodic P (Bool × Registers L) Bool ℝ where
  start := (false,encodeCounts L (entries L 0 0 (List.replicate H false)))
  step p q u := (u,pushCounts L (p+1) q.2 q.1)
  read _ q := reflect q.1 (middle a b-dot L weight q.2 q.1)

theorem histogram_run {P n : ℕ} [NeZero P] (a b : ℝ) (L : AgeLadder.Schedule P n)
    (H : ℕ) (weight : Fin n → ℝ) (w : List Bool) :
    let A := histogram a b L H weight
    Checkpoint.run A (Checkpoint.phase P) 0 A.start w =
      (newest w,encodeCounts L (entries L (Checkpoint.phase P w.length) 0 (older H w))) := by
  let A := histogram a b L H weight
  change Checkpoint.run A _ 0 A.start w = _
  induction w using List.reverseRecOn with
  | nil =>
    have z : Checkpoint.phase P 0 = 0 := by apply Fin.ext; simp [Checkpoint.phase]
    simp [Checkpoint.run,A,histogram,newest,older,past,z]
  | append_singleton w u ih =>
    rw [run_append,ih]
    simp [Checkpoint.run,A,histogram,push_exact,phase_succ,newest_snoc,older,past_snoc]

theorem histogram_safe {a b δ : ℝ} (ha : 2 ≤ a) (hab : a < b) {P n : ℕ} [NeZero P]
    (L : AgeLadder.Schedule P n) (H : ℕ) (reach : H ≤ L.p n) (slack : tail b (H+1) ≤ δ)
    (weight : Fin n → ℝ) (weights : ∀ p j (i : Fin n) s, bucket L j p = some (i,s) →
      powerWeight b (j+1) ≤ weight i ∧ weight i ≤ powerWeight a (j+1)) :
    ∀ w, Accurate a b δ w (Checkpoint.output (histogram a b L H weight) (Checkpoint.phase P) w) := by
  intro w
  unfold Checkpoint.output
  rw [histogram_run]
  change Accurate a b δ w (reflect (newest w) (middle a b-dot L weight _ _))
  rw [correction_iff ha hab.le,dot_eq]
  have data := report_entries (by linarith : 0 < a) (by linarith : 0 < b) L H reach weight weights
    (Checkpoint.phase P w.length) 0 (older H w) (newest w) (by simp [older])
  simp only [Nat.zero_add,selected_older,Nat.zero_le,max_eq_left] at data
  have hd := (tail_pos b (H+1)).le.trans slack
  constructor <;> linarith [data.1,data.2]

/-! ## Power-mesh row weights and the histogram bit budget -/

/-- Keep the first N ages on unit meshes, then use the power mesh. -/
def shifted {r : ℝ} (hr : 1 < r) (cap N n : ℕ) : AgeLadder.Schedule (2^cap) n where
  p i := min i N + meshStart r cap (i-N)
  w i := if i<N then 1 else meshWidth r cap (i-N)
  start := by simp [meshStart]
  positive i := by split <;> first | decide | exact Nat.two_pow_pos _
  next i := by
    by_cases e : i<N
    · simp [e,min_eq_left e.le,
        Nat.sub_eq_zero_of_le e.le,Nat.sub_eq_zero_of_le (show i+1 ≤ N by omega),meshStart]
    · simp only [ite_eq_right e,min_eq_right (show N ≤ i by omega),min_eq_right (show N ≤ i+1 by omega),
        show i+1-N=(i-N)+1 by omega,meshStart,Finset.sum_range_succ,Nat.add_assoc]
  nested i := by
    by_cases e : i<N
    · simp [e]
    · simp only [ite_eq_right e,ite_eq_right (show ¬i+1<N by omega)]
      apply pow_dvd_pow 2 (min_le_min_left cap _)
      apply Nat.ceil_mono (pow_le_pow_right₀ hr.le (by omega))
  period i := by split <;> first | exact one_dvd _ | exact pow_dvd_pow 2 (min_le_left ..)

theorem histogram_bit_budget {r : ℝ} (hr : 1 < r) (N : ℕ) :
    ∃ C : ℕ, ∀ H : ℕ,
      let cap := H.log2+1
      let n := N+(depth r H+1)
      let L := shifted hr cap N n
      Fintype.card (Fin (2^cap) × (Bool × Registers L)) ≤ 2^(C*(H.log2+1)) := by
  have r0 := zero_lt_one.trans hr
  let D := 16*r^(N+2)/(r-1)
  refine ⟨⌈D⌉₊+2,?_⟩
  intro H
  let cap := H.log2+1
  let G := depth r H
  let n := N+(G+1)
  let L := shifted hr cap N n
  let bits (i : Fin n) := 4*(exponentAt r i+2)
  have each (i : Fin n) : 2*L.w i+1 ≤ 2^(exponentAt r i+2) := by
    have bound : L.w i ≤ 2^exponentAt r i := by
      change (if i.val<N then 1 else meshWidth r cap (i.val-N)) ≤ _
      split
      · exact Nat.one_le_pow _ _ (by decide)
      · apply Nat.pow_le_pow_right (by decide)
        apply (min_le_right ..).trans (Nat.ceil_mono (pow_le_pow_right₀ hr.le (Nat.sub_le ..)))
    have pos := Nat.two_pow_pos (exponentAt r i)
    rw [pow_add 2 (exponentAt r i) 2]
    norm_num; omega
  have localBits (i : Fin n) : ((2*L.w i+1)^2)^2 ≤ 2^bits i := by
    calc
      _ ≤ ((2^(exponentAt r i+2))^2)^2 := Nat.pow_le_pow_left (Nat.pow_le_pow_left (each i) 2) 2
      _ = 2^bits i := by rw [← pow_mul,← pow_mul]; congr 1; dsimp [bits]; ring
  have regBound : Fintype.card (Registers L) ≤ 2^(∑ i, bits i) := by
    change Fintype.card ((i : Fin n) → Bool → Bool → Fin (2*L.w i+1)) ≤ _
    rw [Fintype.card_pi]
    simp only [Fintype.card_fun,Fintype.card_bool,Fintype.card_fin]
    rw [← Finset.prod_pow_eq_pow_sum]
    exact Finset.prod_le_prod (fun i _ => localBits i)
  have eBound (i : Fin n) : (bits i:ℝ) ≤ 16*r^(i.val) := by
    dsimp [bits,exponentAt]
    push_cast
    have c := Nat.ceil_lt_add_one (pow_nonneg r0.le i.val)
    linarith [one_le_pow₀ hr.le (n := i.val)]
  have sumBound : ((∑ i, bits i : ℕ):ℝ) ≤ D*(cap:ℝ) := by
    push_cast
    apply (Finset.sum_le_sum (fun i _ => eBound i)).trans
    rw [← Finset.mul_sum,Fin.sum_univ_eq_sum_range]
    have geom := geom_sum_mul r n
    have gn : r^n ≤ r^(N+2)*(cap:ℝ) := by
      have hh := (pow_depth hr (H.log2+1:ℝ) (by linarith)).2
      change r^G ≤ _ at hh
      have capR : (cap:ℝ) = H.log2+1 := by simp [cap]
      rw [capR]
      dsimp only [n]
      rw [pow_add,pow_succ r G,pow_add r N 2]
      nlinarith only [mul_le_mul_of_nonneg_left hh (show 0 ≤ r^N*r by positivity)]
    dsimp only [D]
    rw [div_mul_eq_mul_div,le_div_iff₀ (sub_pos.mpr hr)]
    linarith
  have budget : (∑ i, bits i) ≤ ⌈D⌉₊*cap := by
    exact_mod_cast sumBound.trans (mul_le_mul_of_nonneg_right (Nat.le_ceil D) (Nat.cast_nonneg cap))
  change Fintype.card (Fin (2^cap) × (Bool × Registers L)) ≤ _
  simp only [Fintype.card_prod,Fintype.card_fin,Fintype.card_bool]
  calc
    _ ≤ 2^cap*(2*2^(∑ i, bits i)) := by gcongr
    _ = 2^(cap+(1+∑ i, bits i)) := by rw [pow_add 2 cap _,pow_add 2 1 _,pow_one]
    _ ≤ _ := by
      apply Nat.pow_le_pow_right (by decide)
      change cap+_ ≤ (⌈D⌉₊+2)*cap
      rw [Nat.add_mul]
      have : 0 < cap := Nat.succ_pos _
      omega

theorem power_weights {a b r : ℝ} (ha : 2 ≤ a) (hab : a < b)
    (hr : 1 < r) (mesh : r < (b+1)/(a+1)) : ∃ N : ℕ, ∀ cap n : ℕ,
      let L := shifted hr cap N n
      ∃ F : Fin n → ℝ, ∀ i : Fin n, ∀ j, L.p i ≤ j → j < L.p i+2*L.w i →
        (L.w i=1 → j=L.p i) → powerWeight b (j+1) ≤ F i ∧ F i ≤ powerWeight a (j+1) := by
  have a0 : 0 < a := by linarith
  have b0 : 0 < b := by linarith
  have gap := (lt_div_iff₀ (by linarith : 0 < a+1)).mp mesh
  obtain ⟨N,large⟩ := eventual_power_payment (X := b) (Y := a*8^(-a-1))
    (show -b-1 < r*(-a-1) by linarith) (by positivity)
  refine ⟨N,fun cap n => ?_⟩
  let L := shifted hr cap N n
  let weight (i : Fin n) :=
    if L.w i=1 then powerWeight b (L.p i+1) else b*((L.p i:ℝ)+2)^(-b-1)
  refine ⟨weight,?_⟩
  intro i j low high unit
  change L.p i ≤ j at low
  change j < L.p i+2*L.w i at high
  change L.w i=1 → j=L.p i at unit
  by_cases narrow : L.w i=1
  · simp only [weight,ite_eq_left narrow,unit narrow,le_refl,true_and]
    exact (weight_strictAnti (by omega : 1 ≤ L.p i+1) ha (by linarith : 2 ≤ b) hab).le
  · simp only [weight,ite_eq_right narrow]
    constructor
    · apply (weight_bounds b0 (j+1)).2.trans
      apply mul_le_mul_of_nonneg_left _ b0.le
      apply Real.rpow_le_rpow_of_nonpos (by positivity) _ (by linarith)
      exact_mod_cast (show L.p i+2 ≤ j+1+1 by omega)
    · have mature : N ≤ i.val := by
        by_contra! young; exact narrow (by simp [L,shifted,young])
      let x := meshStart r cap (i.val-N)
      have eqp : L.p i=N+x := by simp [L,shifted,min_eq_right mature,x]
      have eqw : L.w i=meshWidth r cap (i.val-N) := by simp [L,shifted,not_lt.mpr mature]
      apply (large (L.p i) (by omega)).trans
      rw [Nat.add_comm j 1]
      apply slow_envelope a0 hr
      have env := mesh_envelope hr cap (i.val-N)
      change (x:ℝ)+2*meshWidth r cap (i.val-N)+3 ≤ 8*((x:ℝ)+2)^r at env
      have xx : (x:ℝ) ≤ L.p i := by rw [eqp]; push_cast; linarith
      -- (p+2)^r grows at least linearly. The extra prefix N is absorbed
      -- using monotonicity of x^(r-1) and x^(r-1) >= 1.
      have add (u v : ℝ) (u1 : 1 ≤ u) (uv : u ≤ v) : u^r+(v-u) ≤ v^r := by
        have u0 := zero_lt_one.trans_le u1
        have v0 := u0.trans_le uv
        have up := Real.rpow_le_rpow u0.le uv (sub_nonneg.mpr hr.le)
        have one := Real.one_le_rpow u1 (sub_nonneg.mpr hr.le)
        have fact (w : ℝ) (w0 : 0 < w) : w^r = w^(r-1)*w := by
          rw [← Real.rpow_add_one w0.ne',sub_add_cancel]
        rw [fact _ u0,fact _ v0]
        nlinarith [mul_nonneg (sub_nonneg.mpr one) (sub_nonneg.mpr uv),
          mul_le_mul_of_nonneg_right up v0.le]
      have diff := add ((x:ℝ)+2) ((L.p i:ℝ)+2) (by linarith) (by linarith)
      have dj : (j:ℝ) < (L.p i:ℝ)+2*meshWidth r cap (i.val-N) := by rw [eqw] at high; exact_mod_cast high
      linarith

/-- Transported counts, including an internally stored phase. Thus the same
O(log H)-bit bound holds for the autonomous and exact-clock models. -/
theorem histogram_upper {a b : ℝ} (ha : 2 ≤ a) (hab : a < b) :
    ∃ C : ℕ, ∀ (H : ℕ) (δ : ℝ), tail b H ≤ δ →
      ∃ (K : ℕ) (A : Checkpoint.Autonomous (Fin K) Bool ℝ)
        (B : Checkpoint.Clocked (Fin K) Bool ℝ),
        K ≤ 2^(C*(H.log2+1)) ∧
        (∀ w, Accurate a b δ w (Checkpoint.output A (fun _ => ()) w)) ∧ ClockSafe a b δ B := by
  have a0 : 0 < a := by linarith
  have b0 : 0 < b := by linarith
  obtain ⟨r,hr,hb⟩ := exists_between ((one_lt_div (by linarith : 0 < a+1)).mpr (by linarith : a+1 < b+1))
  obtain ⟨N,assemble⟩ := power_weights ha hab hr hb
  obtain ⟨C,cardBound⟩ := histogram_bit_budget hr N
  refine ⟨C,fun H δ hd => ?_⟩
  let cap := H.log2+1
  let P := 2^cap
  let G := depth r H
  let n := N+(G+1)
  let L := shifted hr cap N n
  have : NeZero P := ⟨(Nat.two_pow_pos _).ne'⟩
  have cutoff : H ≤ L.p n := by
    have h := mesh_cutoff hr H cap (P := P) (Nat.two_pow_pos _) le_rfl
    have small : H < P := Nat.lt_log2_self
    simp only [Nat.div_eq_of_lt small,Nat.zero_add] at h
    change H ≤ min (N+(G+1)) N + meshStart r cap ((N+(G+1))-N)
    simpa [G] using h.trans (Nat.le_add_left _ N)
  obtain ⟨weight,weights⟩ := assemble cap n
  have localWeight (p : Fin P) (j : ℕ) (i : Fin n) (s : Bool) (eq : bucket L j p=some (i,s)) :
      powerWeight b (j+1) ≤ weight i ∧ weight i ≤ powerWeight a (j+1) := by
    have spec := bucket_spec L p j
    rw [eq] at spec
    exact weights i j spec.1 spec.2.1 spec.2.2
  let M := histogram a b L H weight
  have safe := histogram_safe ha hab L H cutoff ((tail_le b0.le (Nat.le_succ H)).trans hd) weight localWeight
  let U := Checkpoint.internalize M
  let E := Fintype.equivFin (Fin P × (Bool × Registers L))
  let A := recode U E
  let B : Checkpoint.Clocked _ Bool ℝ := ⟨A.start,fun _ => A.step (),fun _ => A.read ()⟩
  have autoSafe (w : List Bool) : Accurate a b δ w (Checkpoint.output A (fun _ => ()) w) := by
    change Accurate a b δ w (Checkpoint.output (recode U E) _ w)
    rw [recode_output]
    have sim := Checkpoint.simulation M 0 M.start w
    have z : Checkpoint.phase P 0 = 0 := by apply Fin.ext; simp [Checkpoint.phase]
    rw [z,Nat.zero_add] at sim
    change Accurate a b δ w (M.read (Checkpoint.run (Checkpoint.internalize M) (fun _ => ()) 0 (0,M.start) w).1 (Checkpoint.run (Checkpoint.internalize M) (fun _ => ()) 0 (0,M.start) w).2)
    rw [sim]
    exact safe w
  refine ⟨_,A,B,cardBound H,autoSafe,?_⟩
  · intro w
    have same (v : List Bool) (t : ℕ) (q) :
        Checkpoint.run B id t q v = Checkpoint.run A (fun _ => ()) t q v := by
      induction v generalizing t q with
      | nil => rfl
      | cons _ _ ih => exact ih _ _
    change Accurate a b δ w (A.read () (Checkpoint.run B id 0 A.start w))
    rw [same]
    exact autoSafe w

/-! ## Sharpness of first-match and clipped counters -/

/-- Physical age of the first older matching bit, including zero padding.
None means that the current one is the first one in the entire history. -/
def firstMatch (w : List Bool) : Option ℕ :=
  (seek (newest w) w.reverse.tail).map Nat.succ

private def ageWord (k d : ℕ) (old : Bool) :=
  List.replicate k old ++ [true] ++ List.replicate d false ++ [true]

private theorem seek_zeros_true (d : ℕ) (xs : List Bool) :
    seek true (List.replicate d false ++ true::xs) = some d := by
  induction d with
  | zero => simp [seek]
  | succ d ih => simp [List.replicate_succ,seek,ih]

private theorem age_word_first (k d : ℕ) (old : Bool) :
    firstMatch (ageWord k d old) = some (d+1) := by
  simp [firstMatch,ageWord,newest,seek_zeros_true,List.append_assoc]

private theorem mass_ones (z : ℝ) (j k : ℕ) :
    mass z j (List.replicate k true) false = tail z j-tail z (j+k) := by
  induction k generalizing j with
  | zero => simp [mass]
  | succ k ih =>
    rw [List.replicate_succ,mass,ih]
    simp [powerWeight,Nat.add_assoc,Nat.add_comm 1]

private theorem age_word_deficits (k d : ℕ) (z : ℝ) :
    deficit z (ageWord k d true) = tail z (d+1)-tail z (k+d+2) ∧
    deficit z (ageWord k d false) = powerWeight z (d+1) := by
  simp [ageWord,deficit,newest,mass_append,mass_ones,mass_zeros,mass,powerWeight,
    Nat.add_comm,Nat.add_left_comm,Nat.add_assoc]

/-- The entire older bit trace up through the requested number of matches.
On words ending in one, this reveals the exact positions of the first J older ones. -/
def matchTrace : ℕ → List Bool → List Bool
  | 0, _ => []
  | _+1, [] => []
  | k+1, h::t => h :: matchTrace (if h then k else k+1) t
termination_by structural _ xs => xs

private def matchWord (k J d : ℕ) (old : Bool) :=
  List.replicate k old ++ List.replicate J true ++ List.replicate d false ++ [true]

private theorem match_word_deficits (k J d : ℕ) (z : ℝ) :
    deficit z (matchWord k J d true) = tail z (d+1)-tail z (k+d+J+1) ∧
    deficit z (matchWord k J d false) = mass z (d+1) (List.replicate J true) false := by
  simp [matchWord,deficit,newest,mass_append,mass_ones,mass_zeros,
    Nat.add_comm,Nat.add_left_comm,Nat.add_assoc]

private theorem trace_ones (J : ℕ) (xs : List Bool) :
    matchTrace J (List.replicate J true ++ xs) = List.replicate J true := by
  induction J with
  | zero => simp [matchTrace]
  | succ k ih => simp [matchTrace,List.replicate_succ,ih]

private theorem trace_same (d J : ℕ) (pos : 0 < J) (xs : List Bool) :
    matchTrace J (List.replicate d false ++ (List.replicate J true ++ xs)) =
      List.replicate d false ++ List.replicate J true := by
  induction d with
  | zero => simpa using trace_ones J xs
  | succ d ih => cases J with
    | zero => omega
    | succ k =>
      rw [show List.replicate (d+1) false = false :: List.replicate d false from List.replicate_succ]
      exact congrArg (false :: ·) ih

/-- The geometric scale ratio for encoders retaining the first J matches. -/
def unitSpreadRatio (a : ℝ) (J : ℕ) := 3*(⌈4*((J:ℝ)*a)⌉₊+1)

private theorem unit_spread_block_barrier {a : ℝ} (ha : 2 ≤ a) (J : ℕ) {K : ℕ} {δ : ℝ}
    (enc : List Bool → Fin K) (read : ℕ → Fin K → ℝ)
    (twins : ∀ k d, enc (matchWord k J d true) = enc (matchWord k J d false))
    (safe : ∀ k d old, let w := matchWord k J d old
      Accurate a (a+1) δ w (read w.length (enc w))) :
    tail (a+1) ((unitSpreadRatio a J)^K+1)/4 ≤ δ := by
  let b := a+1
  let B := ⌈4*((J:ℝ)*a)⌉₊+1
  have Bpos : 0 < B := Nat.succ_pos _
  have Bpay : 4*((J:ℝ)*a) ≤ (B:ℝ) := (Nat.le_ceil (4*((J:ℝ)*a))).trans (by dsimp [B]; push_cast; linarith)
  let R := 3*B
  have R2 : 2 ≤ R := by dsimp [R]; omega
  let d (i : ℕ) := R^i
  have dp (i : ℕ) : 1 ≤ d i := Nat.one_le_pow _ _ (by omega)
  have dm : Monotone d := pow_right_mono₀ (by omega)
  have b0 : 0 < b := by dsimp [b]; linarith
  let Z := tail b (d K+1)
  have zp : 0 < Z := tail_pos ..
  obtain ⟨N,hN⟩ := eventually_atTop.mp ((tail_limit b0).eventually_lt_const (show 0 < Z/4 by positivity))
  let T := max N (d K+J+1)
  have remote : tail b T < Z/4 := hN T (le_max_left ..)
  let label (i : Fin (K+1)) := enc (matchWord (T-(d i+J+1)) J (d i) false)
  let corr (i : Fin (K+1)) := read T (label i)+middle a b-1
  have bands (i : Fin (K+1)) : tail b (d i+1)-tail b T-δ ≤ corr i ∧ corr i ≤ (J:ℝ)*powerWeight a (d i+1)+δ := by
    let k := T-(d i+J+1)
    have cutoff := dm (show i.val ≤ K by omega)
    have size : k+d i+J+1=T := by dsimp [k,T]; omega
    have necessary (old : Bool) : deficit b (matchWord k J (d i) old)-δ ≤ corr i ∧
        corr i ≤ deficit a (matchWord k J (d i) old)+δ := by
      let w := matchWord k J (d i) old
      have time : w.length = T := by simp [w,matchWord]; omega
      have now : newest w=true := by simp [w,matchWord,newest]
      have acc := safe k (d i) old
      change Accurate a (a+1) δ w (read w.length (enc w)) at acc
      have same : enc w = label i := by cases old <;> first | rfl | exact twins _ _
      rw [time,same] at acc
      apply (correction_iff ha (by dsimp [b]; linarith) w).mp
      simp only [now,reflect,ite_true,corr]
      convert acc using 1; ring
    have low := (necessary true).1
    have high := (necessary false).2
    rw [(match_word_deficits k J (d i) b).1,size] at low
    rw [(match_word_deficits k J (d i) a).2] at high
    have upper := (mass_block (F := 0) (S := powerWeight a (d i+1)) (z := a)
      (List.replicate J true) (d i+1) (fun t h _ =>
        ⟨(weight_pos (by linarith) t).le,weight_age_antitone (by linarith) h⟩)).2
    simp only [List.count_replicate_self] at upper
    exact ⟨low,by linarith⟩
  obtain ⟨i,j,ne,same⟩ := Fintype.exists_ne_map_eq_of_card_lt label (by simp)
  have disjoint (i j : Fin (K+1)) (lt : i < j) (eq : label i=label j) : Z/4 ≤ δ := by
    have small := (bands i).1
    have big := (bands j).2
    have share : corr i=corr j := by simp [corr,eq]
    have comp := dm (show i.val+1 ≤ j.val from lt)
    change R^(i.val+1) ≤ d j at comp
    rw [pow_succ] at comp
    change d i*R ≤ d j at comp
    have ages : (B:ℝ)*((d i:ℝ)+2) ≤ (d j:ℝ)+2 := by
      exact_mod_cast (show B*(d i+2) ≤ d j+2 by
        dsimp only [R] at comp
        nlinarith [Nat.mul_le_mul_left B (dp i)])
    have bound := (weight_bounds (show 0 < a by linarith) (d j+1)).2
    push_cast at bound
    rw [show (d j:ℝ)+1+1=d j+2 by ring,show -a-1= -b by dsimp [b]; ring] at bound
    have B0 : (0:ℝ)<B := by exact_mod_cast Bpos
    have lhs := Real.rpow_le_rpow_of_nonpos (by positivity) ages (neg_nonpos.mpr b0.le)
    rw [Real.mul_rpow B0.le (by positivity)] at lhs
    have coeff := Real.rpow_le_rpow_of_exponent_le (show 1 ≤ (B:ℝ) by exact_mod_cast Bpos)
      (show -b ≤ -1 by dsimp [b]; linarith)
    rw [Real.rpow_neg_one] at coeff
    have c : (J:ℝ)*a*(B:ℝ)^(-b) ≤ 1/4 := by
      apply (mul_le_mul_of_nonneg_left coeff (show 0 ≤ (J:ℝ)*a by positivity)).trans
      rw [← div_eq_mul_inv,div_le_iff₀ B0]; linarith
    have paid : (J:ℝ)*powerWeight a (d j+1) ≤ tail b (d i+1)/4 := by
      have h := mul_le_mul_of_nonneg_left lhs (show 0 ≤ (J:ℝ)*a by positivity)
      have tb := mul_le_mul_of_nonneg_left bound (Nat.cast_nonneg J)
      have l := mul_le_mul_of_nonneg_right c (Real.rpow_nonneg (by positivity : 0 ≤ (d i:ℝ)+2) (-b))
      unfold tail; push_cast
      rw [show (d i:ℝ)+1+1=d i+2 by ring]
      linarith only [h,l,tb]
    have monot := tail_le b0.le (Nat.succ_le_succ (dm (show i.val ≤ K by omega)))
    change Z ≤ _ at monot
    linarith
  rcases lt_or_gt_of_ne ne with h | h
  · exact disjoint i j h same
  · exact disjoint j i h same.symm

/-- Inspecting even the exact positions of J older matches, with a free clock,
forces a logarithmic label count for each fixed J. The explicit scale ratio grows
linearly with J. The encoder may inspect the whole trace before assigning its label. -/
theorem unit_spread_multi_match_barrier {a : ℝ} (ha : 2 ≤ a) {J K : ℕ} (pos : 0 < J) {δ : ℝ}
    (enc : ℕ → List Bool → Fin K) (read : ℕ → Fin K → ℝ)
    (safe : ∀ w : List Bool, newest w = true →
      Accurate a (a+1) δ w (read w.length (enc w.length (matchTrace J w.reverse.tail)))) :
    tail (a+1) ((unitSpreadRatio a J)^K+1)/4 ≤ δ := by
  apply unit_spread_block_barrier ha J (fun w => enc w.length (matchTrace J w.reverse.tail)) read
  · intro k d
    have trace (old : Bool) : matchTrace J (matchWord k J d old).reverse.tail =
        List.replicate d false ++ List.replicate J true := by
      simpa only [matchWord,List.reverse_append,List.reverse_replicate,List.reverse_singleton,
        List.singleton_append,List.cons_append,List.tail_cons,List.nil_append,List.append_assoc] using
        trace_same d J pos (List.replicate k old)
    simp only [trace]
    congr 1
    simp [matchWord,Nat.add_assoc]
  · intro k d old
    exact safe _ (by simp [matchWord,newest])

/-- Even a time-dependent, noncausal labeling of the *exact first-match age*
requires logarithmically many labels on the critical line. It is enough to
require correct answers on words ending in one with a finite matching age. -/
theorem unit_spread_first_match_barrier {a : ℝ} (ha : 2 ≤ a) :
    ∃ R : ℕ, 2 ≤ R ∧ ∀ {K : ℕ} {δ : ℝ} (encode : ℕ → ℕ → Fin K)
      (read : ℕ → Fin K → ℝ),
      (∀ w d, newest w = true → firstMatch w = some d →
        Accurate a (a+1) δ w (read w.length (encode w.length d))) →
      tail (a+1) (R^K+1)/4 ≤ δ := by
  refine ⟨unitSpreadRatio a 1,by unfold unitSpreadRatio; omega,?_⟩
  intro K δ enc read safe
  let label (w : List Bool) := enc w.length ((firstMatch w).getD 0)
  apply unit_spread_block_barrier ha 1 label read
  · intro k d
    change label (ageWord k d true) = label (ageWord k d false)
    simp only [label,age_word_first,Option.getD_some]
    congr 1
    simp [ageWord]
  · intro k d old
    change Accurate a (a+1) δ (ageWord k d old) (read (ageWord k d old).length (label (ageWord k d old)))
    have eq := age_word_first k d old
    simpa only [label,eq,Option.getD_some] using safe (ageWord k d old) (d+1)
      (by simp [newest,ageWord]) eq

/-- Counts may be clipped on *every* merge. The admissible loss factor must
cover all incoming factors; capacity bounds the true occupancy of the destination. -/
theorem clipped_transport {I : Type*} (rows : Finset I) (actual stored : I → ℕ)
    (R cap add : ℕ) (pos : 1 ≤ R) (lower : ∀ i ∈ rows, stored i ≤ actual i)
    (upper : ∀ i ∈ rows, actual i ≤ R*stored i)
    (capacity : add+∑ i ∈ rows, actual i ≤ R*cap) :
    let out := min cap (add+∑ i ∈ rows, stored i)
    out ≤ add+∑ i ∈ rows, actual i ∧ add+∑ i ∈ rows, actual i ≤ R*out := by
  dsimp only
  constructor
  · exact (min_le_right ..).trans (Nat.add_le_add_left (Finset.sum_le_sum lower) _)
  · rw [mul_min]
    apply le_min capacity
    rw [Nat.mul_add,Finset.mul_sum]
    exact Nat.add_le_add (by simpa using Nat.mul_le_mul_right add pos) (Finset.sum_le_sum upper)

/-- Sharp capacity for a saturated count certified by a uniform multiplicative ratio. -/
theorem sharp_clip_capacity (B R cap : ℕ) (pos : 1 ≤ R) :
    (∀ x ≤ B, x ≤ R * min cap x) ↔ B ≤ R*cap := by
  constructor
  · exact fun h => (h B le_rfl).trans (Nat.mul_le_mul_left _ (min_le_left ..))
  · intro bound x hx
    rw [mul_min]
    exact le_min (hx.trans bound) (by simpa using Nat.mul_le_mul_right x pos)

/-- Algebraic inequality comparing the endpoint limit (b+1)/(b-a) with
(c*(a+2)-(b+1))/(c-1) for 1 < c < (b+1)/(a+1). -/
theorem uniform_clip_exponent {a b c : ℝ} (ha : 2 ≤ a) (ab : a < b)
    (sub : b < a+1) (one : 1 < c) (mesh : c < (b+1)/(a+1)) :
    (b+1)/(b-a) < (c*(a+2)-(b+1))/(c-1) := by
  have h := (lt_div_iff₀ (by linarith : 0 < a+1)).mp mesh
  rw [div_lt_div_iff₀ (sub_pos.mpr ab) (sub_pos.mpr one)]
  nlinarith only [mul_pos (sub_pos.mpr sub) (sub_pos.mpr h)]

/-! ## Piercing one-scale bands and sharpness of the deficit exponent -/

/-- Geometric piercing of the continuously indexed, zero-slack critical scale bands
[Cx,C R x]. The finite-slack forced bands are wider. This converse applies
even when the experimenter can choose every real scale in the range. -/
theorem single_band_piercing {R C : ℝ} (hR : 1 < R) (hC : 0 < C) (k : ℕ) :
    ∃ out : Fin (k+1) → ℝ, ∀ x ∈ Icc ((R^(k+1))⁻¹) 1,
      ∃ i, C*x ≤ out i ∧ out i ≤ C*R*x := by
  have pos := zero_lt_one.trans hR
  refine ⟨fun i => C*(R^i.val)⁻¹,?_⟩
  intro x hx
  induction k with
  | zero =>
    refine ⟨0,by simpa using mul_le_mul_of_nonneg_left hx.2 hC.le,?_⟩
    have e := mul_le_mul_of_nonneg_left hx.1 pos.le
    simp [pos.ne'] at e
    simpa [mul_assoc] using mul_le_mul_of_nonneg_left e hC.le
  | succ k ih =>
    by_cases above : (R^(k+1))⁻¹ ≤ x
    · obtain ⟨i,hi⟩ := ih ⟨above,hx.2⟩
      exact ⟨i.castSucc,hi⟩
    · refine ⟨Fin.last (k+1),mul_le_mul_of_nonneg_left (le_of_not_ge above) hC.le,?_⟩
      have e := mul_le_mul_of_nonneg_left hx.1 pos.le
      change R*(R^((k+1)+1))⁻¹ ≤ _ at e
      rw [pow_succ R (k+1),mul_inv_rev,← mul_assoc,mul_inv_cancel₀ pos.ne',one_mul] at e
      simpa [mul_assoc] using mul_le_mul_of_nonneg_left e hC.le

/-- The exponent in the offline subadditivity bound is sharp: a single isolated
earlier one makes every smaller positive exponent fail with every positive constant. -/
theorem optimal_deficit_exponent {a b s c : ℝ} (ha : 2 ≤ a) (ab : a < b)
    (hs : 0 < s) (small : s < theta a b) (hc : 0 < c) :
    ∃ w : List Bool, newest w = true ∧ deficit a w < c*(deficit b w)^s := by
  have a0 : 0 < a := by linarith
  have b0 : 0 < b := by linarith
  have gap := (lt_div_iff₀ (by linarith : 0 < b+1)).mp small
  let D := b*2^(-b-1)
  have D0 : 0 < D := by dsimp [D]; positivity
  obtain ⟨d,h⟩ := eventual_power_payment (X := a) (Y := c/2*D^s)
    (show -a-1 < (-b-1)*s by linarith) (by positivity)
  let w := ageWord 0 d false
  refine ⟨w,by simp [w,newest,ageWord],?_⟩
  change deficit a (ageWord 0 d false) < c*(deficit b (ageWord 0 d false))^s
  rw [(age_word_deficits 0 d a).2,(age_word_deficits 0 d b).2]
  have up := (weight_bounds a0 (d+1)).2
  have dn := (weight_bounds b0 (d+1)).1
  push_cast at up dn
  rw [show (d:ℝ)+1+1=d+2 by ring] at up
  have slow := up.trans (h d le_rfl)
  have p := Real.rpow_le_rpow_of_nonpos (by positivity : 0 < (d:ℝ)+1+2)
    (show (d:ℝ)+1+2 ≤ 2*(d+2) by linarith) (by linarith : -b-1 ≤ 0)
  rw [Real.mul_rpow (by norm_num) (by positivity)] at p
  have hD : D*((d:ℝ)+2)^(-b-1) ≤ powerWeight b (d+1) := by dsimp only [D]; nlinarith [mul_le_mul_of_nonneg_left p b0.le]
  have pw := Real.rpow_le_rpow (mul_nonneg D0.le (by positivity)) hD hs.le
  rw [Real.mul_rpow D0.le (by positivity),← Real.rpow_mul (by positivity)] at pw
  linarith [mul_le_mul_of_nonneg_left pw hc.le,
    mul_pos (mul_pos hc (Real.rpow_pos_of_pos D0 s)) (Real.rpow_pos_of_pos (by positivity : 0 < (d:ℝ)+2) ((-b-1)*s))]

/-- Exact destination counts cannot be restored after a smaller source cap
has identified two possible counts, even for a deterministic one-source move. -/
theorem tail_cap_cannot_recover {B C C' : ℕ} (hB : C < B) (hC : C < C') :
    ¬ ∃ f : ℕ → ℕ, ∀ x ≤ B, f (min C x) = min C' x := by
  rintro ⟨f,h⟩
  have e₁ := h C hB.le
  have e₂ := h (C+1) hB
  simp [min_eq_right hC.le] at e₁
  rw [min_eq_left (Nat.le_succ _),min_eq_right hC] at e₂
  omega

/-! ## Rates in the precision parameter -/

/-- Conversion between the natural age horizon and absolute error. -/
theorem tail_threshold {b e : ℝ} (hb : 0 < b) (he : 0 < e) (m : ℕ) :
    tail b m ≤ e ↔ e^(-1/b) ≤ (m:ℝ)+1 := by
  have root : (e^(-1/b))^(-b) = e := by
    rw [← Real.rpow_mul he.le,show (-1/b)*(-b)=1 by field_simp,Real.rpow_one]
  have eq := Real.rpow_le_rpow_iff_of_neg (show 0 < (m:ℝ)+1 by positivity)
    (Real.rpow_pos_of_pos he (-1/b)) (neg_neg_of_pos hb)
  rwa [root] at eq

def horizon (b δ : ℝ) := ⌈δ^(-1/b)⌉₊

theorem horizon_spec {b δ : ℝ} (hb : 0 < b) (hd : 0 < δ) :
    tail b (horizon b δ) ≤ δ ∧ (horizon b δ:ℝ) < δ^(-1/b)+1 := by
  have hc := Nat.le_ceil (δ^(-1/b))
  exact ⟨(tail_threshold hb hd _).mpr (hc.trans (by dsimp [horizon]; linarith)),
    Nat.ceil_lt_add_one (Real.rpow_nonneg hd.le _)⟩

/-- The lower bound is valid even for a terminal codebook that can depend on
word length. The upper codebook and decoder work simultaneously at all lengths. -/
theorem offline_all_regimes {a b : ℝ} (ha : 2 ≤ a) (ab : a < b) :
    ∃ c > (0:ℝ), ∃ C > (0:ℝ), ∃ δ₀ > (0:ℝ), ∀ δ ∈ Ioo (0:ℝ) δ₀,
      (∃ L : ℕ, (L:ℝ) ≤ C*(1+log (-log δ)) ∧ Offline a b δ L) ∧
      (∀ K : ℕ, TimedOffline a b δ K → c*log (-log δ) ≤ K) := by
  obtain ⟨r,hr,encoder⟩ := offline_codebook ha ab
  obtain ⟨B,B2,chain⟩ := offline_lower ha ab
  have B1 : 1 < (B:ℝ) := by exact_mod_cast (show 1 < B by omega)
  have logB := log_pos B1
  have lr := log_pos hr
  have log2p := log_pos (by norm_num : (1:ℝ)<2)
  let D := log 4+b*log 2
  have D0 : 0 < D := by
    dsimp [D]
    nlinarith [log_pos (by norm_num : (1:ℝ)<4),
      mul_pos (show 0 < b by linarith) log2p]
  let t := max 1 (D^2)
  have t1 : 1 ≤ t := le_max_left ..
  refine ⟨1/(2*log (B:ℝ)),by positivity,4+2/log r,by positivity,exp (-t),exp_pos _,?_⟩
  intro δ hd
  have small := Real.log_lt_log hd.1 hd.2
  rw [Real.log_exp] at small
  have lg := log_nonneg (show 1 ≤ -log δ by linarith)
  constructor
  · have feasible := encoder δ hd.1 (hd.2.trans (Real.exp_lt_one_iff.mpr (by linarith)))
    refine ⟨_,?_,feasible⟩
    have h := Nat.ceil_lt_add_one (div_nonneg lg lr.le)
    dsimp only [levels]
    push_cast
    simp only [div_eq_mul_inv] at h ⊢
    linarith [inv_pos.mpr lr]
  · intro K safe
    have h := chain safe
    have l := Real.log_le_log (show 0 < (2:ℝ)^(-b*(B:ℝ)^K)/4 by positivity) h
    rw [Real.log_div (by positivity) (by norm_num),Real.log_rpow (by norm_num)] at l
    have lb : -log δ ≤ D*(B:ℝ)^K := by
      dsimp only [D]
      nlinarith [mul_le_mul_of_nonneg_left (one_le_pow₀ B1.le (n := K))
        (log_nonneg (by norm_num : (1:ℝ)≤4))]
    have l' := Real.log_le_log (by linarith : 0 < -log δ) lb
    rw [Real.log_mul D0.ne' (pow_pos (zero_lt_one.trans B1) K).ne',log_pow] at l'
    have growth := Real.log_le_log (pow_pos D0 2) (show D^2 ≤ -log δ by
      have := le_max_right 1 (D^2); dsimp [t] at small; linarith)
    rw [log_pow] at growth
    norm_num1 at growth
    rw [div_mul_eq_mul_div,one_mul,div_le_iff₀ (by positivity)]
    linarith only [growth,l']

/-- Explicit inversion of the critical band inequality, with the logarithms
taken directly in the precision parameter. -/
theorem unit_spread_state_rate {a : ℝ} (ha : 2 ≤ a) :
    ∃ c > (0:ℝ), ∃ δ₀ > (0:ℝ), ∀ δ ∈ Ioo (0:ℝ) δ₀,
      ∀ {K : ℕ} (A : Checkpoint.Clocked (Fin K) Bool ℝ), ClockSafe a (a+1) δ A →
        c*(-log δ)/(1+log (-log δ)) ≤ K := by
  obtain ⟨B,B1,forced⟩ := unit_spread_lower ha
  let b := a+1
  let C := bandConstant b/8
  have b0 : 0 < b := by dsimp [b]; linarith
  have Cp : 0 < C := by dsimp [C]; exact div_pos (band_pos b0) (by norm_num)
  have Bpos : (0:ℝ)<B := by exact_mod_cast (show 0 < B by omega)
  let D := 1+log B+log 2
  have lB := Real.log_nonneg (show (1:ℝ) ≤ B by exact_mod_cast B1)
  have l2 := Real.log_pos (by norm_num : (1:ℝ)<2)
  have D1 : 1 ≤ D := by dsimp [D]; linarith
  let c := min 1 (1/(2*b*D))
  have cpos : 0 < c := lt_min (by norm_num) (div_pos (by norm_num) (mul_pos (by positivity) (by linarith)))
  refine ⟨c,cpos,exp (-(max 1 (-2*log C))),exp_pos _,?_⟩
  intro δ hd K A safe
  let X := -log δ
  have small := Real.log_lt_log hd.1 hd.2
  rw [log_exp] at small
  have X1 : 1 ≤ X := by dsimp [X]; linarith [le_max_left 1 (-2*log C)]
  have X0 := zero_lt_one.trans_le X1
  have lg := log_nonneg X1
  change c*X/(1+log X) ≤ K
  rw [div_le_iff₀ (by linarith)]
  have K0 : (0:ℝ) ≤ K := Nat.cast_nonneg _
  by_cases hi : X ≤ K
  · have le := mul_le_mul_of_nonneg_right (min_le_left 1 (1/(2*b*D))) X0.le
    change c*X ≤ _ at le
    nlinarith [mul_nonneg K0 lg]
  · have f := forced hd.1.le A safe
    change C*((B*(K+1):ℕ):ℝ)^(-b*(K:ℝ)) ≤ δ at f
    push_cast at f
    have t := Real.log_le_log (mul_pos Cp (Real.rpow_pos_of_pos (by positivity) _)) f
    rw [Real.log_mul Cp.ne' (by positivity),Real.log_rpow (by positivity),
      Real.log_mul Bpos.ne' (by positivity)] at t
    have scale : log ((K:ℝ)+1) ≤ log 2+log X := by
      rw [← Real.log_mul (by norm_num) X0.ne']
      exact Real.log_le_log (by positivity) (by linarith)
    have s : X ≤ 2*b*K*(log B+log (K+1:ℝ)) := by
      dsimp [X]; linarith [le_max_right 1 (-2*log C)]
    have sl : log B+log (K+1:ℝ) ≤ D*(1+log X) := by
      dsimp only [D]
      nlinarith [mul_nonneg lB lg,mul_nonneg l2.le lg]
    have fee := mul_le_mul_of_nonneg_left sl (show 0 ≤ 2*b*(K:ℝ) by positivity)
    apply (mul_le_mul_of_nonneg_right (min_le_right 1 (1/(2*b*D))) X0.le).trans
    rw [div_mul_eq_mul_div,one_mul,div_le_iff₀ (by positivity : 0 < 2*b*D)]
    linarith

/-! ## Transport with clipped counters -/

private abbrev Capped {n : ℕ} (cap : Fin n → ℕ) := (i : Fin n) → Bool → Bool → Fin (cap i+1)
private def countsStart {n : ℕ} (cap : Fin n → ℕ) (xs : List (Atom n)) : Capped cap :=
  fun i s h => ⟨min (cap i) (xs.count (some (i,s),h)),by omega⟩

private def countsUpdate {P n : ℕ} (L : AgeLadder.Schedule P n) (cap : Fin n → ℕ)
    (p : Fin P) (r : Capped cap) (event : Bool) : Capped cap := fun i s h =>
  let add := if (L.enter 0 p.val,event)=(some (i,s),h) then 1 else 0
  let src := Finset.univ.filter (fun j : Fin n × Bool => L.advance p.val (some j)=some (i,s))
  ⟨min (cap i) (add+∑ j ∈ src, (r j.1 j.2 h).val),by omega⟩

private def Brackets {n : ℕ} (R cap : Fin n → ℕ) (r : Capped cap) (xs : List (Atom n)) :=
  ∀ i s h, (r i s h).val ≤ xs.count (some (i,s),h) ∧
    xs.count (some (i,s),h) ≤ R i * (r i s h).val

private theorem brackets_start {n P : ℕ} [NeZero P] (L : AgeLadder.Schedule P n)
    (R cap : Fin n → ℕ) (pos : ∀ i, 1 ≤ R i) (capacity : ∀ i : Fin n, 2*L.w i ≤ R i*cap i)
    (p : Fin P) (xs : List Bool) :
    let es := entries L p 0 xs
    Brackets R cap (countsStart cap es) es := by
  intro es i s h
  have hb := count_capacity L p i s h xs 0
  change es.count _ ≤ _ at hb
  refine ⟨min_le_right ..,(sharp_clip_capacity (2*L.w i) (R i) (cap i) (pos i)).mpr
    (capacity i) _ (by omega)⟩

private theorem brackets_tick {n P : ℕ} [NeZero P] (L : AgeLadder.Schedule P n)
    (R cap : Fin n → ℕ) (pos : ∀ i, 1 ≤ R i) (capacity : ∀ i : Fin n, 2*L.w i ≤ R i*cap i)
    (transport : ∀ (p : Fin P) i s j t, L.advance p.val (some (i,s))=some (j,t) → R i ≤ R j)
    (p : Fin P) (r : Capped cap) (xs : List Bool) (v : Bool)
    (inv : Brackets R cap r (entries L p 0 xs)) :
    Brackets R cap (countsUpdate L cap (p+1) r v) (entries L (p+1) 0 (v::xs)) := by
  intro i s h
  let src := Finset.univ.filter (fun j : Fin n × Bool => L.advance (p+1).val (some j)=some (i,s))
  let add := if (L.enter 0 (p+1).val,v)=(some (i,s),h) then 1 else 0
  let old (j : Fin n × Bool) := (entries L p 0 xs).count (some j,h)
  let kept (j : Fin n × Bool) := (r j.1 j.2 h).val
  have eq : (entries L (p+1) 0 (v::xs)).count (some (i,s),h) = add+∑ j ∈ src, old j := by
    simp only [entries,bucket,entries_tick,List.count_cons,beq_iff_eq,transport_count (L.advance (p+1).val) rfl]
    simp [src,Finset.sum_filter,old,add,Nat.add_comm]
  have hb := count_capacity L (p+1) i s h (v::xs) 0
  rw [eq] at hb ⊢
  apply clipped_transport src old kept (R i) (cap i) add (pos i)
  · intro j _
    exact (inv j.1 j.2 h).1
  · intro j hj
    have tr := transport (p+1) j.1 j.2 i s (Finset.mem_filter.mp hj).2
    exact (inv j.1 j.2 h).2.trans (Nat.mul_le_mul_right _ tr)
  · exact le_trans (by omega) (capacity i)

private def capDot {n : ℕ} {cap : Fin n → ℕ} (R : Fin n → ℕ) (F : Fin n → ℝ)
    (r : Capped cap) (h : Bool) := ∑ j : Fin n × Bool, (R j.1:ℝ)*F j.1*(r j.1 j.2 h).val

/-- Physical certification and exact alphabet budget for ratio-certified clipped
histograms. Counts can be lost at insertion, after any merge, and again in later rows. -/
theorem clipped_histogram_upper {a b δ : ℝ} (ha : 2 ≤ a) (ab : a < b)
    {n P : ℕ} [NeZero P] (L : AgeLadder.Schedule P n) (H : ℕ) (reach : H ≤ L.p n)
    (slack : tail b (H+1) ≤ δ) (R cap : Fin n → ℕ) (F : Fin n → ℝ)
    (pos : ∀ i, 1 ≤ R i) (capacity : ∀ i : Fin n, 2*L.w i ≤ R i*cap i)
    (transport : ∀ (p : Fin P) i s j t, L.advance p.val (some (i,s))=some (j,t) → R i ≤ R j)
    (weight : ∀ i : Fin n, ∀ j, L.p i ≤ j → j < L.p i+2*L.w i → (L.w i=1 → j=L.p i) →
      powerWeight b (j+1) ≤ F i ∧ (R i:ℝ)*F i ≤ powerWeight a (j+1)) :
    PeriodicBound a b δ P ((2*∏ i, (cap i+1)^4 : ℕ):ℝ) := by
  let S := Bool × Capped cap
  let A : Checkpoint.Periodic P S Bool ℝ := {
    start := (false,countsStart cap (entries L 0 0 (List.replicate H false)))
    step := fun p q u => (u,countsUpdate L cap (p+1) q.2 q.1)
    read := fun _ q => reflect q.1 (middle a b-capDot R F q.2 q.1) }
  let e := Fintype.equivFin S
  refine ⟨_,recode A e,?_,?_⟩
  · apply Nat.cast_le.mpr
    change Fintype.card (Bool × ((i : Fin n) → Bool → Bool → Fin (cap i+1))) ≤ _
    rw [Fintype.card_prod,Fintype.card_pi]
    simp only [Fintype.card_fun,Fintype.card_bool,Fintype.card_fin,← pow_mul]
    norm_num
  have inv (w : List Bool) :
      let q := Checkpoint.run A (Checkpoint.phase P) 0 A.start w
      q.1=newest w ∧ Brackets R cap q.2 (entries L (Checkpoint.phase P w.length) 0 (older H w)) := by
    induction w using List.reverseRecOn with
    | nil =>
      have z : Checkpoint.phase P 0 = 0 := by apply Fin.ext; simp [Checkpoint.phase]
      simpa [A,Checkpoint.run,older,past,newest,z] using
        brackets_start L R cap pos capacity (0:Fin P) (List.replicate H false)
    | append_singleton w v ih =>
      dsimp only at ih ⊢
      rw [run_append]
      have tick := brackets_tick L R cap pos capacity transport (Checkpoint.phase P w.length)
        _ (older H w) (newest w) ih.2
      simp [A,Checkpoint.run,older,past_snoc,newest_snoc,phase_succ] at tick ⊢
      simpa only [← ih.1] using tick
  intro w
  let p := Checkpoint.phase P w.length
  let q := Checkpoint.run A (Checkpoint.phase P) 0 A.start w
  let es := entries L p 0 (older H w)
  have st := inv w
  change q.1=newest w ∧ Brackets R cap q.2 es at st
  rw [recode_output]
  change Accurate a b δ w (reflect q.1 (middle a b-capDot R F q.2 q.1))
  rw [st.1,correction_iff ha ab.le]
  have a0 : 0 < a := by linarith
  have b0 : 0 < b := by linarith
  have bounds (p' : Fin P) (j : ℕ) (i : Fin n) (s : Bool) (eq : bucket L j p'=some (i,s)) :=
    let spec := bucket_spec L p' j
    weight i j (by rw [eq] at spec; exact spec.1) (by rw [eq] at spec; exact spec.2.1)
      (by rw [eq] at spec; exact spec.2.2)
  have Fpos (i : Fin n) : 0 ≤ F i := (weight_pos b0 _).le.trans (weight i (L.p i) le_rfl
    (by have := L.positive i; omega) (fun _ => rfl)).1
  have Fpay (i : Fin n) : F i ≤ (R i:ℝ)*F i := le_mul_of_one_le_left (Fpos i) (by exact_mod_cast pos i)
  have countProof (i : Fin n × Bool) := st.2 i.1 i.2 (newest w)
  have l := (report_entries a0 b0 L H reach F (fun p' j i s eq =>
    ⟨(bounds p' j i s eq).1,(Fpay i).trans (bounds p' j i s eq).2⟩)
    p 0 (older H w) (newest w) (by simp [older])).1
  have u := (report_entries a0 b0 L H reach (fun i => (R i:ℝ)*F i) (fun p' j i s eq =>
    ⟨(bounds p' j i s eq).1.trans (Fpay i),(bounds p' j i s eq).2⟩)
    p 0 (older H w) (newest w) (by simp [older])).2
  simp only [Nat.zero_add,selected_older,max_eq_left (Nat.zero_le H),← eval_counts] at l u
  let v := capDot R F q.2 (newest w)
  have lower : ∑ i : Fin n × Bool, F i.1*(es.count (some i,newest w):ℝ) ≤ v := by
    apply Finset.sum_le_sum
    intro i _
    have h : (es.count (some i,newest w):ℝ) ≤ R i.1*(q.2 i.1 i.2 (newest w)).val := by
      exact_mod_cast (countProof i).2
    linarith only [mul_le_mul_of_nonneg_left h (Fpos i.1)]
  have upper : v ≤ ∑ i : Fin n × Bool, (R i.1:ℝ)*F i.1*(es.count (some i,newest w):ℝ) := by
    apply Finset.sum_le_sum
    intro i _
    exact mul_le_mul_of_nonneg_left (by exact_mod_cast (countProof i).1)
      (mul_nonneg (Nat.cast_nonneg _) (Fpos i.1))
  change deficit b w ≤ (∑ i : Fin n × Bool, F i.1*(es.count (some i,newest w):ℝ))+tail b (H+1) at l
  change (∑ i : Fin n × Bool, (R i.1:ℝ)*F i.1*(es.count (some i,newest w):ℝ)) ≤ deficit a w at u
  change deficit b w-δ ≤ v ∧ v ≤ deficit a w+δ
  constructor <;> linarith [tail_pos b (H+1)]

/-! ## The empty window and payment across critical scales -/

/-- With a zero-bit raw window the common-time raw report has to cover the whole unit
interval in the limit, even when the device interval is very narrow. -/
theorem sliding_window_zero_iff {a b δ : ℝ} (ha : 2 ≤ a) (ab : a < b) :
    SlidingWindow a b δ 0 ↔ 1 ≤ diameter a b+2*δ := by
  constructor
  · rintro ⟨out,safe⟩
    by_contra! bad
    obtain ⟨t,small⟩ := eventually_atTop.mp
      ((tail_limit (by linarith : 0 < a)).eventually_lt_const (show 0 < 1-(diameter a b+2*δ) by linarith))
    have l := (abs_le.mp (safe (List.replicate t false) a ⟨le_rfl,ab.le⟩)).1
    have u := (abs_le.mp (safe (List.replicate t true) a ⟨le_rfl,ab.le⟩)).2
    simp [output,mass_zeros,mass_ones,show tail a 0 = 1 by simp [tail]] at l u
    linarith [small t le_rfl]
  · intro h
    refine ⟨fun _ _ => 1/2,fun w z hz => ?_⟩
    have m := mass_range (by linarith [hz.1] : 0 < z) w.reverse 0 false
    change 0 ≤ output z w ∧ output z w ≤ tail z 0 at m
    have base : tail z 0=1 := by simp [tail]
    exact abs_le.mpr ⟨by linarith [m.1],by linarith [m.2]⟩

/-- Arbitrary unions of old programmable blocks on the critical line have
total fast mass at most the slow cost of *one* event at their earliest age,
once that age is large enough. -/
theorem unit_spread_multiscale_payment {a : ℝ} (ha : 2 ≤ a) :
    ∃ J : ℕ, ∀ j ≥ J, ∀ bits pad, mass (a+1) j bits pad ≤ powerWeight a j := by
  let b := a+1
  have b0 : 0 < b := by dsimp [b]; linarith
  have a0 : 0 < a := by linarith
  let k := a^(1/b)
  have k1 : 1 < k := Real.one_lt_rpow (by linarith) (by positivity)
  have k0 := zero_lt_one.trans k1
  have pay : a*k^(-b) = 1 := by
    dsimp only [k]
    rw [← Real.rpow_mul a0.le,show 1/b * -b = -1 by field_simp,Real.rpow_neg_one,mul_inv_cancel₀ a0.ne']
  refine ⟨⌈1/(k-1)⌉₊,fun j hj bits pad => ?_⟩
  have big := (div_le_iff₀ (sub_pos.mpr k1)).mp ((Nat.le_ceil (1/(k-1))).trans (Nat.cast_le.mpr hj))
  have bound : (j:ℝ)+2 ≤ k*(j+1) := by linarith
  have hp := Real.rpow_le_rpow_of_nonpos (by positivity : 0 < (j:ℝ)+2) bound (neg_nonpos.mpr b0.le)
  rw [Real.mul_rpow k0.le (by positivity)] at hp
  have fast := mul_le_mul_of_nonneg_left hp a0.le
  rw [← mul_assoc,pay,one_mul] at fast
  apply (mass_range b0 bits j pad).2.trans
  apply le_trans _ (weight_bounds a0 j).1
  simpa only [tail,b,show -a-1= -(a+1) by ring] using fast

/-! ## A tail-payment cap on the last live row -/

private theorem ceiling_sum {I : Type*} (s : Finset I) (a b : I → ℕ) (C : ℕ)
    (point : ∀ j ∈ s, min C (a j)=min C (b j)) (add : ℕ) :
    min C (add+∑ j ∈ s, a j) = min C (add+∑ j ∈ s, b j) := by
  classical
  induction s using Finset.induction_on generalizing add with
  | empty => simp
  | @insert j s hj ih =>
    simp only [Finset.sum_insert hj,← Nat.add_assoc]
    rw [ih (fun i hi => point i (Finset.mem_insert_of_mem hi)) (add+a j)]
    have now := point j (Finset.mem_insert_self ..)
    omega

private theorem sealed_last {P n : ℕ} (L : AgeLadder.Schedule P (n+1))
    (p : Fin P) (s : Bool) (j : Fin (n+1)) (t : Bool)
    (moves : L.advance p.val (some (Fin.last n,s))=some (j,t)) : j=Fin.last n := by
  cases hg : L.gate n p.val <;> cases s <;>
    simp [AgeLadder.Schedule.advance,AgeLadder.Schedule.enter,hg] at moves <;> exact moves.1.symm

private def endCap {P n : ℕ} (L : AgeLadder.Schedule P (n+1)) (C : ℕ) (i : Fin (n+1)) :=
  if i=Fin.last n then C else 2*L.w i

private theorem endcap_tick {n P : ℕ} [NeZero P] (L : AgeLadder.Schedule P (n+1))
    (C : ℕ) (p : Fin P) (xs : List Bool) (v : Bool) :
    let cap := endCap L C
    countsUpdate L cap (p+1) (countsStart cap (entries L p 0 xs)) v =
      countsStart cap (entries L (p+1) 0 (v::xs)) := by
  intro cap
  funext i s h
  apply Fin.ext
  let src := Finset.univ.filter (fun j : Fin (n+1) × Bool => L.advance (p+1).val (some j)=some (i,s))
  let add := if (L.enter 0 (p+1).val,v)=(some (i,s),h) then 1 else 0
  let x (j : Fin (n+1) × Bool) := (entries L p 0 xs).count (some j,h)
  have eq : (entries L (p+1) 0 (v::xs)).count (some (i,s),h) = add+∑ j ∈ src, x j := by
    simp [src,x,entries,bucket,entries_tick,List.count_cons,transport_count (L.advance (p+1).val) rfl,
      Finset.sum_filter,add,Nat.add_comm]
  change min (cap i) (add+∑ j ∈ src, min (cap j.1) (x j)) = min _ _
  rw [eq]
  apply ceiling_sum
  intro j hj
  by_cases last : j.1=Fin.last n
  · obtain ⟨k,u⟩ := j
    change k=Fin.last n at last
    subst k
    have tr := sealed_last L (p+1) u i s (Finset.mem_filter.mp hj).2
    simp [tr]
  · have width : x j ≤ 2*L.w j.1 := by
      have h := count_capacity L p j.1 j.2 h xs 0
      change x j ≤ _ at h; omega
    simp [cap,endCap,last,min_eq_right width]

private theorem young_cover {P n : ℕ} [NeZero P] {b : ℝ} (b0 : 0 < b)
    (L : AgeLadder.Schedule P n) (H : ℕ) (reach : H ≤ L.p n) (F : Fin n → ℝ)
    (pos : ∀ i, 0 ≤ F i) (pay : ∀ p j, j<H → ∀ (i : Fin n) s,
      bucket L j p=some (i,s) → powerWeight b (j+1) ≤ F i)
    (p : Fin P) (j : ℕ) (xs : List Bool) (h : Bool) (long : H ≤ j+xs.length) :
    selected b (j+1) xs h ≤ ((entries L p j xs).map (valueAtom F h)).sum + tail b (max H j+1) := by
  induction xs generalizing j with
  | nil =>
    have old : H ≤ j := by simpa using long
    exact (by simpa [max_eq_right old,entries,selected] using
      (mass_range b0 (([] : List Bool).map (fun u => u == h)) (j+1) (!h)).2)
  | cons v xs ih =>
    by_cases old : H ≤ j
    · rw [max_eq_right old]
      have nonneg : ∀ x : Atom n, 0 ≤ valueAtom F h x := by
        rintro ⟨q,k⟩
        cases q <;> by_cases kb : k=h <;> simp [valueAtom,kb,pos]
      exact (mass_range b0 _ _ _).2.trans (le_add_of_nonneg_left
        (List.sum_nonneg (by intro x hx; obtain ⟨y,_,rfl⟩ := List.mem_map.mp hx; exact nonneg y)))
    · have next := ih (j+1) (by simp at long; omega)
      have t := tail_le b0.le (show max H j+1 ≤ max H (j+1)+1 by omega)
      simp only [selected,List.map_cons,mass,entries,List.sum_cons,valueAtom] at next ⊢
      cases eq : bucket L j p with
      | none =>
        have impossible := bucket_spec L p j
        rw [eq] at impossible; exact False.elim (old (reach.trans impossible))
      | some pair =>
        obtain ⟨i,s⟩ := pair
        have payment := pay p j (by omega) i s eq
        by_cases vb : v=h <;> simp [vb] <;> linarith

/-- A tail-payment cap is safe in the last live row, including all later merges
and switches of the selected symbol. Earlier rows keep exact counts. -/
theorem last_row_payment_cap {a b δ : ℝ} (ha : 2 ≤ a) (ab : a < b)
    {P n : ℕ} [NeZero P] (L : AgeLadder.Schedule P (n+1)) (H C : ℕ) (F : Fin (n+1) → ℝ)
    (reach : H ≤ L.p (n+1)) (slack : tail b (H+1) ≤ δ)
    (weight : ∀ i : Fin (n+1), ∀ j, L.p i ≤ j → j < L.p i+2*L.w i → (L.w i=1 → j=L.p i) →
      powerWeight b (j+1) ≤ F i ∧ F i ≤ powerWeight a (j+1))
    (payment : tail b (L.p n+1) ≤ C*powerWeight a (L.p n+2*L.w n)) :
    ∃ K : ℕ, (K:ℝ) ≤ (2*∏ i : Fin (n+1), ((if i=Fin.last n then C else 2*L.w i)+1)^4:ℕ) ∧
      ∃ A : Checkpoint.Periodic P (Fin K) Bool ℝ,
        ∀ w, Accurate a b δ w (Checkpoint.output A (Checkpoint.phase P) w) := by
  let last := Fin.last n
  let cap := endCap L C
  let young (i : Fin (n+1)) := if i=last then 0 else F i
  let maxWeight (i : Fin (n+1)) :=
    if i=last then max (F i) (powerWeight a (L.p n+2*L.w n)) else F i
  let S := Bool × Capped cap
  let saturated (q : S) := ∃ s, (q.2 last s q.1).val=C
  let read (q : S) := reflect q.1 (middle a b-
    (if saturated q then capDot (fun _ => 1) young q.2 q.1 + tail b (L.p n+1)
     else capDot (fun _ => 1) F q.2 q.1))
  let A : Checkpoint.Periodic P S Bool ℝ := {
    start := (false,countsStart cap (entries L 0 0 (List.replicate H false)))
    step := fun p q u => (u,countsUpdate L cap (p+1) q.2 q.1)
    read := fun _ => read }
  let e := Fintype.equivFin S
  refine ⟨_,?_,recode A e,?_⟩
  · apply Nat.cast_le.mpr
    change Fintype.card (Bool × ((i : Fin (n+1)) → Bool → Bool → Fin (cap i+1))) ≤ _
    rw [Fintype.card_prod,Fintype.card_pi]
    simp only [Fintype.card_fun,Fintype.card_bool,Fintype.card_fin,← pow_mul]
    norm_num [cap,endCap]
  have state (w : List Bool) : Checkpoint.run A (Checkpoint.phase P) 0 A.start w =
      (newest w,countsStart cap (entries L (Checkpoint.phase P w.length) 0 (older H w))) := by
    induction w using List.reverseRecOn with
    | nil =>
      have z : Checkpoint.phase P 0=0 := by apply Fin.ext; simp [Checkpoint.phase]
      simp [A,Checkpoint.run,z,older,past,newest]
    | append_singleton w u ih =>
      rw [run_append,ih]
      simp [A,cap,Checkpoint.run,older,past_snoc,newest_snoc,phase_succ,endcap_tick]
  intro w
  let p := Checkpoint.phase P w.length
  let es := entries L p 0 (older H w)
  let h := newest w
  let q : S := (h,countsStart cap es)
  have a0 : 0 < a := by linarith
  have b0 : 0 < b := by linarith
  have loc (p : Fin P) (j : ℕ) (i : Fin (n+1)) (s : Bool) (eq : bucket L j p=some (i,s)) :=
    let spec := bucket_spec L p j
    weight i j (by rw [eq] at spec; exact spec.1) (by rw [eq] at spec; exact spec.2.1)
      (by rw [eq] at spec; exact spec.2.2)
  let count (i : Fin (n+1) × Bool) := es.count (some i,h)
  let total (u : Fin (n+1) → ℝ) := ∑ i : Fin (n+1) × Bool, u i.1*(count i:ℝ)
  have Fpos (i : Fin (n+1)) := (weight_pos b0 _).le.trans (weight i (L.p i) le_rfl
    (by have := L.positive i; omega) (fun _ => rfl)).1
  have exactYoung (i : Fin (n+1) × Bool) (hi : i.1 ≠ last) :
      (q.2 i.1 i.2 h).val = count i := by
    have hb := count_capacity L p i.1 i.2 h (older H w) 0
    change count i ≤ _ at hb
    change min (cap i.1) (count i)=_
    apply min_eq_right
    change count i ≤ (if i.1=last then C else 2*L.w i.1)
    rw [ite_eq_right hi]; omega
  have budget (u : Fin (n+1) → ℝ) (uWeight : ∀ p' j (i : Fin (n+1)) s, bucket L j p'=some (i,s) →
      powerWeight b (j+1) ≤ u i ∧ u i ≤ powerWeight a (j+1)) :
      deficit b w ≤ total u+tail b (H+1) ∧ total u ≤ deficit a w := by
    have bound := report_entries a0 b0 L H reach u uWeight p 0 (older H w) h (by simp [older])
    simpa only [Nat.zero_add,h,selected_older,max_eq_left (Nat.zero_le H),← eval_counts] using bound
  rw [recode_output]
  change Accurate a b δ w (read (Checkpoint.run A (Checkpoint.phase P) 0 A.start w))
  rw [state]
  change Accurate a b δ w (reflect (newest w) (middle a b-(if saturated q then _ else _)))
  rw [correction_iff ha ab.le]
  have δ0 := (tail_pos b (H+1)).le.trans slack
  by_cases sat : saturated q
  · rw [ite_eq_left sat]
    obtain ⟨s,sc⟩ := sat
    let t : Fin (n+1) × Bool := (last,s)
    have paid : tail b (L.p n+1) ≤ maxWeight last * (count t:ℝ) := by
      change min (cap last) (count t)=C at sc
      have card : (C:ℝ) ≤ count t := by exact_mod_cast sc ▸ min_le_right (cap last) (count t)
      apply payment.trans
      rw [mul_comm (C:ℝ)]
      apply mul_le_mul _ card (Nat.cast_nonneg C) _
      · simp [maxWeight]
      · simp [maxWeight,(Fpos last).trans (le_max_left ..)]
    have exactDot : capDot (fun _ => 1) young q.2 h = total young := by
      apply Finset.sum_congr rfl
      intro i _
      by_cases hi : i.1=last
      · simp [young,hi]
      · simp [exactYoung i hi]
    have pmono : Monotone L.p := monotone_nat_of_le_succ (fun j => by rw [L.next]; omega)
    have youngLow := young_cover b0 L (L.p n) (pmono (Nat.le_succ _)) young
      (fun i => by by_cases eq : i=last <;> simp [young,eq,Fpos])
      (fun p' j small i s eq => by
        have spec := bucket_spec L p' j
        rw [eq] at spec
        have diff : i ≠ last := by rintro rfl; exact (not_le.mpr small) spec.1
        simpa [young,diff] using (loc p' j i s eq).1)
      p 0 (older (max H (L.p n)) w) h (by simp [older]; omega)
    -- For a young warmup shorter than p_n one may initialize more zeros.
    -- Here H may be smaller than p_n; a sharper tail comes from the known
    -- zero padding or from the original physical slack.
    have newBound := budget maxWeight (fun p' j i f eq => by
      have both := loc p' j i f eq
      by_cases hit : i=last
      · subst i
        have spec := bucket_spec L p' j
        rw [eq] at spec
        have late := weight_age_antitone a0 (show j+1 ≤ L.p n+2*L.w n from spec.2.1)
        simp [maxWeight,both.1,both.2,late]
      · simpa [maxWeight,hit] using both)
    have tsum : total young+maxWeight last*(count t:ℝ) ≤ total maxWeight := by
      have term (i : Fin (n+1) × Bool) :
          young i.1*(count i:ℝ)+(if i=t then maxWeight last*(count t:ℝ) else 0) ≤
            maxWeight i.1*(count i:ℝ) := by
        by_cases hit : i=t
        · subst i; simp [t,young,maxWeight]
        · by_cases l : i.1=last
          · simp [young,l,hit,maxWeight]
            exact mul_nonneg ((Fpos last).trans (le_max_left ..)) (Nat.cast_nonneg _)
          · simp [young,maxWeight,hit,l]
      have sum := Finset.sum_le_sum (fun i (_ : i ∈ (Finset.univ : Finset (Fin (n+1) × Bool))) => term i)
      simp only [Finset.sum_add_distrib,Finset.sum_ite_eq',Finset.mem_univ,ite_true] at sum
      exact sum
    have low : deficit b w ≤ total young+tail b (L.p n+1)+δ := by
      by_cases warm : L.p n ≤ H
      · rw [max_eq_left warm] at youngLow
        simpa only [Nat.zero_add,h,selected_older,max_eq_left (Nat.zero_le _),← eval_counts] using
          youngLow.trans (le_add_of_nonneg_right δ0)
      · -- At startup the unrepresented padding lies beyond the cutoff H.
        have h' := young_cover b0 L H reach young
          (fun i => by by_cases eq : i=last <;> simp [young,eq,Fpos])
          (fun p' j small i s eq => by
            have spec := bucket_spec L p' j
            rw [eq] at spec
            have diff : i ≠ last := by rintro rfl; have := spec.1; change L.p n ≤ j at this; omega
            simpa [young,diff] using (loc p' j i s eq).1)
          p 0 (older H w) h (by simp [older])
        simp only [Nat.zero_add,h,selected_older,max_eq_left (Nat.zero_le _),← eval_counts] at h'
        change deficit b w ≤ total young+tail b (H+1) at h'
        linarith [tail_pos b (L.p n+1)]
    change deficit b w-δ ≤ capDot (fun _ => 1) young q.2 h+_ ∧ _ ≤ _
    rw [exactDot]
    constructor <;> linarith [newBound.2]
  · rw [ite_eq_right sat]
    have eq : capDot (fun _ => 1) F q.2 h = total F := by
      apply Finset.sum_congr rfl
      intro i _
      have val : (q.2 i.1 i.2 h).val=count i := by
        by_cases hit : i.1=last
        · have no : (q.2 i.1 i.2 h).val ≠ C := by rw [hit]; exact fun e => sat ⟨i.2,e⟩
          change min (cap i.1) (count i) ≠ C at no
          change min (cap i.1) (count i) = count i
          have ec : cap i.1=C := by change (if i.1=last then C else _)=_; rw [ite_eq_left hit]
          rw [ec] at no ⊢
          omega
        · exact exactYoung i hit
      simp [val]
    have bound := budget F loc
    change deficit b w-δ ≤ capDot (fun _ => 1) F q.2 h ∧ _ ≤ _
    rw [eq]
    constructor <;> linarith [bound.1,bound.2]

/-! ## The last-row cap exponent and timed reports -/

/-- A terminal row of width comparable to H with lower age at least H^(1/r)-2
needs only O(H^(a+1-b/r)) counter values at the tail-payment threshold.
The exponent lies strictly between zero and one throughout the narrow-spread regime. -/
theorem last_cap_exponent {a b r : ℝ} (ha : 2 ≤ a) (ab : a < b) (sub : b < a+1)
    (hr : 1 < r) (mesh : r < (b+1)/(a+1)) :
    0 < a+1-b/r ∧ a+1-b/r < 1 ∧ ∃ A > (0:ℝ),
    ∀ {H : ℝ} {p w : ℕ}, 1 ≤ H → H^(1/r) ≤ (p:ℝ)+2 → (p:ℝ)+2*w+2 ≤ 6*H →
      let C := ⌈tail b (p+1)/powerWeight a (p+2*w)⌉₊
      tail b (p+1) ≤ C*powerWeight a (p+2*w) ∧ (C:ℝ) ≤ A*H^(a+1-b/r) := by
  have a0 : 0 < a := by linarith
  have b0 : 0 < b := by linarith
  have r0 := zero_lt_one.trans hr
  have br : b/r < a+1 := (div_lt_iff₀ r0).mpr (by nlinarith [mul_pos (sub_pos.mpr hr) (by linarith : 0 < a+1)])
  have h := (lt_div_iff₀ (by linarith : 0 < a+1)).mp mesh
  have rb : a < b/r := (lt_div_iff₀ r0).mpr (by linarith)
  let γ := a+1-b/r
  have γ0 : 0 < γ := sub_pos.mpr br
  let Y := a*(6:ℝ)^(-a-1)
  have Y0 : 0 < Y := by dsimp [Y]; positivity
  refine ⟨γ0,by linarith,1/Y+1,by positivity,?_⟩
  intro H p w H1 first last
  have H0 := zero_lt_one.trans_le H1
  have tp := weight_pos a0 (p+2*w)
  let cut := tail b (p+1)/powerWeight a (p+2*w)
  have cut0 : 0 ≤ cut := div_nonneg (tail_pos ..).le tp.le
  refine ⟨(div_le_iff₀ tp).mp (Nat.le_ceil cut),?_⟩
  have fast := Real.rpow_le_rpow_of_nonpos (Real.rpow_pos_of_pos H0 _) first (neg_nonpos.mpr b0.le)
  rw [← Real.rpow_mul H0.le,show 1/r*(-b)= -b/r by ring] at fast
  have low := Real.rpow_le_rpow_of_nonpos (by positivity : 0 < (p:ℝ)+2*w+2) last (by linarith : -a-1 ≤ 0)
  rw [Real.mul_rpow (by norm_num) H0.le] at low
  have slow : Y*H^(-a-1) ≤ powerWeight a (p+2*w) := by
    have t := (weight_bounds a0 (p+2*w)).1
    push_cast at t
    dsimp only [Y]
    linarith [mul_le_mul_of_nonneg_left low a0.le]
  have Hp := Real.rpow_pos_of_pos H0 γ
  have ratio : cut ≤ 1/Y*H^γ := by
    apply (div_le_iff₀ tp).mpr
    have prod := mul_le_mul_of_nonneg_left slow (show 0 ≤ 1/Y*H^γ by positivity)
    have iden : (1/Y*H^γ)*(Y*H^(-a-1)) = H^(-b/r) := by
      calc
        _ = (1/Y*Y)*(H^γ*H^(-a-1)) := by ring
        _ = _ := by rw [one_div,inv_mul_cancel₀ Y0.ne',one_mul,← Real.rpow_add H0]; dsimp [γ]; ring_nf
    rw [iden] at prod
    apply le_trans _ prod
    simpa only [tail,Nat.cast_add,Nat.cast_one,show (p:ℝ)+1+1=p+2 by ring] using fast
  change (⌈cut⌉₊:ℝ) ≤ (1/Y+1)*H^γ
  linarith [Nat.ceil_lt_add_one cut0,Real.one_le_rpow H1 γ0.le]

theorem offline_to_timed {a b δ : ℝ} {K : ℕ} (h : Offline a b δ K) : TimedOffline a b δ K := by
  obtain ⟨enc,dec,safe⟩ := h
  exact ⟨enc,fun _ => dec,safe⟩

theorem clocked_to_timed {a b δ : ℝ} {K : ℕ} (A : Checkpoint.Clocked (Fin K) Bool ℝ)
    (h : ClockSafe a b δ A) : TimedOffline a b δ K :=
  ⟨Checkpoint.run A id 0 A.start,A.read,h⟩

/-! ## Uniform narrow-spread construction with a capped last row -/

/-- Explicit product of the private register alphabets before the last row,
including the newest bit. The exact last row would multiply this by (2w+1)^4. -/
def prefixStates (r : ℝ) (N H : ℕ) := 2*∏ i : Fin (N+depth r H),
  (2*(if i.val<N then 1 else meshWidth r (H.log2+1) (i.val-N))+1)^4

/-- At every sufficiently large precision horizon the last counter range in
the transported histogram falls from order H to order H^(a+1-b/r). -/
theorem narrow_spread_capped_clocked {a b r : ℝ} (ha : 2 ≤ a) (ab : a < b) (sub : b < a+1)
    (hr : 1 < r) (mesh : r < (b+1)/(a+1)) :
    ∃ N : ℕ, ∃ B > (0:ℝ), ∀ (H : ℕ) (δ : ℝ), 2 ≤ H → tail b H ≤ δ →
      ∃ (C K : ℕ) (A : Checkpoint.Clocked (Fin K) Bool ℝ),
        (C:ℝ) ≤ B*(H:ℝ)^(a+1-b/r) ∧ K ≤ prefixStates r N H*(C+1)^4 ∧ ClockSafe a b δ A := by
  obtain ⟨N,assemble⟩ := power_weights ha ab hr mesh
  obtain ⟨_,_,B,B0,threshold⟩ := last_cap_exponent ha ab sub hr mesh
  refine ⟨N,B,B0,fun H δ H2 hd => ?_⟩
  let cap := H.log2+1
  let P := 2^cap
  let G := depth r H
  let m := N+G
  let L := shifted hr cap N (m+1)
  have hp : 0 < P := Nat.two_pow_pos _
  have : NeZero P := ⟨hp.ne'⟩
  have hP : H < P := Nat.lt_log2_self
  have Psmall : P ≤ 2*H := by
    dsimp [P,cap]; rw [pow_succ]; have := Nat.log2_self_le (show H ≠ 0 by omega); omega
  let X := (cap:ℝ)
  have H0 : (0:ℝ) < H := by exact_mod_cast (show 0 < H by omega)
  have X1 : 1 < X := by
    have lg := (Nat.le_log2 (by omega : H ≠ 0)).mpr (show 2^1 ≤ H from H2)
    dsimp [X,cap]; exact_mod_cast (show 1 < H.log2+1 by omega)
  have atG : X ≤ r^G := by
    simpa [X,cap,G,depth] using (pow_depth hr X X1.le).1
  have last : L.w m=P := by
    have ge : cap ≤ exponentAt r G := Nat.cast_le.mp (atG.trans (Nat.le_ceil _))
    simp [L,shifted,m,meshWidth,min_eq_left ge,P]
  obtain ⟨F,weight⟩ := assemble cap (m+1)
  have loc := weight
  change ∀ i : Fin (m+1), ∀ j, L.p i ≤ j → j < L.p i+2*L.w i → _ → _ at loc
  have b0 : 0 < b := by linarith
  have a0 : 0 < a := by linarith
  by_cases early : H ≤ L.p m
  · let L' := shifted hr cap N m
    obtain ⟨F',wt⟩ := assemble cap m
    let A := histogram a b L' H F'
    let e := Fintype.equivFin (Bool × Registers L')
    have safe := histogram_safe ha ab L' H early ((tail_le b0.le (Nat.le_succ H)).trans hd) F'
      (fun p j i s eq => by
        have h := bucket_spec L' p j
        rw [eq] at h
        exact wt i j h.1 h.2.1 h.2.2)
    obtain ⟨A',hs⟩ := stream_lift (recode A e)
    refine ⟨0,_,A',by positivity,?_,fun w => ?_⟩
    · simp only [Nat.zero_add,one_pow,mul_one]
      change Fintype.card (Bool × ((i : Fin m) → Bool → Bool → Fin (2*L'.w i+1))) ≤ _
      rw [Fintype.card_prod,Fintype.card_pi]
      simp only [Fintype.card_fun,Fintype.card_fin,Fintype.card_bool,← pow_mul]
      rfl
    · rw [hs,recode_output]; exact safe w
  · have prev : (H:ℝ)^(1/r) ≤ (L.p m:ℝ)+2 := by
      have Gpos : 0 < G := by
        by_contra! z
        have zero : G=0 := by omega
        rw [zero,pow_zero] at atG
        linarith
      obtain ⟨g,hg⟩ := Nat.exists_eq_succ_of_ne_zero Gpos.ne'
      have mEq : m=N+g+1 := by dsimp [m]; omega
      have row : meshWidth r cap g ≤ L.p m := by
        have eqw : L.w (N+g)=meshWidth r cap g := by simp [L,shifted]
        calc
          _ = L.w (N+g) := eqw.symm
          _ ≤ L.p (N+g)+L.w (N+g) := Nat.le_add_left _ _
          _ = L.p (N+g+1) := (L.next _).symm
          _ = L.p m := congrArg L.p mEq.symm
      have Hwin : (H:ℝ)^(1/r) ≤ (meshWidth r cap g:ℝ) := by
        have r0 := zero_lt_one.trans hr
        have capEnough : X/r ≤ r^g := by
          rw [hg,pow_succ] at atG
          exact (div_le_iff₀ r0).mpr atG
        have exponent : X/r ≤ (min cap (exponentAt r g):ℝ) := by
          exact le_min ((div_le_iff₀ r0).mpr (by dsimp [X]; nlinarith [mul_nonneg (Nat.cast_nonneg cap : (0:ℝ)≤cap) (sub_nonneg.mpr hr.le)]))
            (capEnough.trans (Nat.le_ceil _))
        have high : (H:ℝ) ≤ (2:ℝ)^cap := by exact_mod_cast hP.le
        have rt := Real.rpow_le_rpow H0.le high (by positivity : 0 ≤ 1/r)
        rw [← Real.rpow_natCast_mul (by norm_num : (0:ℝ)≤2)] at rt
        apply rt.trans
        dsimp [meshWidth]; push_cast
        rw [← Real.rpow_natCast (2:ℝ) (min cap (exponentAt r g))]
        apply Real.rpow_le_rpow_of_exponent_le (by norm_num)
        simpa only [mul_one_div,Nat.cast_min] using exponent
      linarith [show (meshWidth r cap g:ℝ) ≤ (L.p m:ℝ) by exact_mod_cast row]
    have lastEnd : (L.p m:ℝ)+2*L.w m+2 ≤ 6*H := by
      rw [last]
      exact_mod_cast (show L.p m+2*P+2 ≤ 6*H by omega)
    have pay := threshold (show 1 ≤ (H:ℝ) by exact_mod_cast (show 1 ≤ H by omega)) prev lastEnd
    let C := ⌈tail b (L.p m+1)/powerWeight a (L.p m+2*L.w m)⌉₊
    have reach : H ≤ L.p (m+1) := by rw [L.next,last]; omega
    obtain ⟨K,bud,A,safe⟩ := last_row_payment_cap ha ab L H C F reach
      ((tail_le b0.le (Nat.le_succ H)).trans hd) loc pay.1
    obtain ⟨A',hs⟩ := stream_lift A
    refine ⟨C,K,A',pay.2,?_,fun w => (hs w).symm ▸ safe w⟩
    have kb := Nat.cast_le.mp bud
    rw [Fin.prod_univ_castSucc] at kb
    simpa [prefixStates,L,shifted,Fin.castSucc_ne_last,m,cap,G,mul_assoc] using kb

#print axioms weight_pos
#print axioms telescoping
#print axioms weight_bounds
#print axioms gain_gt_one
#print axioms weight_gain
#print axioms weight_strictAnti
#print axioms theta_range
#print axioms subConstant_pos
#print axioms deficit_subadditivity
#print axioms output_orientation
#print axioms correction_iff
#print axioms intrinsic_error_floor
#print axioms uniform_power
#print axioms offline_codebook
#print axioms physical_forced_band_at
#print axioms physical_forced_band
#print axioms narrow_spread_lower
#print axioms offline_vs_online_separation
#print axioms unit_spread_lower
#print axioms sliding_window_iff
#print axioms offline_lower
#print axioms autonomous_lower
#print axioms wide_spread_periodic
#print axioms wide_spread_clocked
#print axioms unit_spread_clocked
#print axioms wide_spread_shared
#print axioms histogram_upper
#print axioms unit_spread_multi_match_barrier
#print axioms unit_spread_first_match_barrier
#print axioms clipped_transport
#print axioms sharp_clip_capacity
#print axioms uniform_clip_exponent
#print axioms single_band_piercing
#print axioms optimal_deficit_exponent
#print axioms tail_cap_cannot_recover
#print axioms tail_threshold
#print axioms horizon_spec
#print axioms offline_all_regimes
#print axioms unit_spread_state_rate
#print axioms clipped_histogram_upper
#print axioms sliding_window_zero_iff
#print axioms unit_spread_multiscale_payment
#print axioms weight_age_antitone
#print axioms last_row_payment_cap
#print axioms last_cap_exponent
#print axioms offline_to_timed
#print axioms clocked_to_timed
#print axioms narrow_spread_capped_clocked

end PowerLaw
end
