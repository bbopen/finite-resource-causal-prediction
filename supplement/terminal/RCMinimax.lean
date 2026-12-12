module
public import Mathlib.Analysis.SpecificLimits.Basic
public import Mathlib.Analysis.Calculus.Deriv.MeanValue
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Tactic
@[expose] public section
namespace RC
def tap (a : ℝ) (j : ℕ) := (1-a)*a^j
def voltage (a : ℝ) (n : ℕ) (u : ℕ → Bool) :=
  ∑ j ∈ Finset.range n, if u j then tap a j else 0

private theorem crossing {a b : ℝ} (ha : 0 < a) (hab : a ≤ b) (hb : b < 1)
    {i j : ℕ} (ij : i ≤ j) (h : tap a i ≤ tap b i) : tap a j ≤ tap b j := by
  obtain ⟨k,rfl⟩ := Nat.exists_eq_add_of_le ij
  simp only [tap,pow_add,← mul_assoc]
  exact mul_le_mul h (pow_le_pow_left₀ ha.le hab _) (by positivity)
    (mul_nonneg (by linarith) (pow_nonneg (by linarith) _))

private theorem caps (a b : ℝ) (k n : ℕ) (u : ℕ → Bool)
    (neg : ∀ j < k, tap b j ≤ tap a j) (pos : ∀ j, k ≤ j → j < n → tap a j ≤ tap b j) :
    -(b^(min n k)-a^(min n k)) ≤ voltage b n u-voltage a n u ∧
    voltage b n u-voltage a n u ≤ b^(min n k)-a^(min n k)-(b^n-a^n) := by
  induction n with
  | zero => simp [voltage]
  | succ n ih =>
    obtain ⟨lo,hi⟩ := ih (fun j hj hn => pos j hj (by omega))
    simp only [voltage,Finset.sum_range_succ] at *
    by_cases hn : n < k
    · rw [Nat.min_eq_left (by omega : n+1 ≤ k),pow_succ,pow_succ]
      rw [Nat.min_eq_left (by omega : n ≤ k)] at lo hi
      have h := neg n hn
      cases hbit : u n <;> simp only [Bool.false_eq_true,ite_false,ite_true] <;>
        unfold tap at * <;> constructor <;> linarith
    · rw [Nat.min_eq_right (by omega : k ≤ n+1),pow_succ,pow_succ]
      rw [Nat.min_eq_right (by omega : k ≤ n)] at lo hi
      have h := pos n (by omega) (by omega)
      cases hbit : u n <;> simp only [Bool.false_eq_true,ite_false,ite_true] <;>
        unfold tap at * <;> constructor <;> linarith

theorem pair_bound {l a b h D : ℝ} (hl : 0 < l) (la : l ≤ a) (ab : a ≤ b)
    (bh : b ≤ h) (hh : h < 1) (cap : ∀ k : ℕ, h^k-l^k ≤ D) (n : ℕ) (u : ℕ → Bool) :
    |voltage b n u-voltage a n u| ≤ D := by
  classical
  let k := if ex : ∃ j : ℕ, tap a j ≤ tap b j then Nat.find ex else n
  have lo (i : ℕ) (hi : i < k) : tap b i ≤ tap a i := by
    dsimp [k] at hi
    split at hi
    next ex => exact le_of_not_ge (Nat.find_min ex hi)
    next ex => exact le_of_not_ge (fun p => ex ⟨i,p⟩)
  have up (i : ℕ) (hi : k ≤ i) (hn : i < n) : tap a i ≤ tap b i := by
    dsimp [k] at hi
    split at hi
    next ex => exact crossing (hl.trans_le la) ab (bh.trans_lt hh) hi (Nat.find_spec ex)
    next => omega
  obtain ⟨low,high⟩ := caps a b k n u lo up
  have c := cap (min n k)
  have ca := pow_le_pow_left₀ hl.le la (min n k)
  have cb := pow_le_pow_left₀ (by linarith : 0 ≤ b) bh (min n k)
  have cn := pow_le_pow_left₀ (by linarith : 0 ≤ a) ab n
  exact abs_le.mpr ⟨by linarith,by linarith⟩

theorem ones (a : ℝ) (n : ℕ) : voltage a n (fun _ => true) = 1-a^n := by
  induction n with
  | zero => simp [voltage]
  | succ n ih =>
    simp only [voltage, Finset.sum_range_succ, ite_true] at *
    rw [ih,tap,pow_succ]; ring

theorem peak {l h : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1) :
    ∃ k : ℕ, 1 ≤ k ∧ ∀ j : ℕ, h^j-l^j ≤ h^k-l^k := by
  have limit := tendsto_pow_atTop_nhds_zero_of_lt_one (hl.trans lh).le hh
  obtain ⟨N,hN⟩ := Filter.eventually_atTop.mp (limit.eventually_lt_const (sub_pos.mpr lh))
  let s := Finset.range (N+2)
  obtain ⟨k,_,hk⟩ := Finset.exists_max_image s (fun j => h^j-l^j)
    (by exact ⟨0,Finset.mem_range.mpr (by omega)⟩)
  have h1 := hk 1 (Finset.mem_range.mpr (by omega))
  simp only [pow_one] at h1
  refine ⟨k,?_,fun j => ?_⟩
  · by_contra! bad
    have : k = 0 := by omega
    simp [this] at h1
    linarith
  · by_cases hj : j < N+2
    · exact hk j (Finset.mem_range.mpr hj)
    · have := hN j (by omega)
      have := pow_nonneg hl.le j
      linarith

/-- Every tap has its interval minimum at one of the two endpoints, although
the voltage of a word can have its maximum at an interior retention. -/
theorem common_tap {l z h : ℝ} (hl : 0 ≤ l) (lz : l ≤ z) (zh : z ≤ h) (j : ℕ) :
    min (tap l j) (tap h j) ≤ tap z j := by
  cases j with
  | zero => apply (min_le_right ..).trans; simpa [tap] using sub_le_sub_left zh 1
  | succ j =>
    let f (x : ℝ) := (1-x)*x^(j+1)
    have df (x : ℝ) : HasDerivAt f (x^j*((j+1 : ℝ)-(j+2 : ℝ)*x)) x := by
      convert ((hasDerivAt_const x (1 : ℝ)).sub (hasDerivAt_id x)).mul
        (hasDerivAt_pow (j+1) x) using 1 <;> first | rfl | (simp [pow_succ]; ring)
    have diff : Differentiable ℝ f := fun x => (df x).differentiableAt
    have cont := diff.continuous
    change min (f l) (f h) ≤ f z
    by_cases left : (j+2 : ℝ)*z ≤ (j+1 : ℝ)
    · apply (min_le_left ..).trans
      apply monotoneOn_of_deriv_nonneg (convex_Icc l z) cont.continuousOn diff.differentiableOn
        _ (Set.left_mem_Icc.mpr lz) (Set.right_mem_Icc.mpr lz) lz
      intro x hx
      have hx' : x ∈ Set.Icc l z := interior_subset hx
      rw [(df x).deriv]
      apply mul_nonneg (pow_nonneg (hl.trans hx'.1) _)
      nlinarith [mul_le_mul_of_nonneg_left hx'.2 (by positivity : 0 ≤ (j+2 : ℝ))]
    · apply (min_le_right ..).trans
      apply antitoneOn_of_deriv_nonpos (convex_Icc z h) cont.continuousOn diff.differentiableOn
        _ (Set.left_mem_Icc.mpr zh) (Set.right_mem_Icc.mpr zh) zh
      intro x hx
      have hx' : x ∈ Set.Icc z h := interior_subset hx
      rw [(df x).deriv]
      apply mul_nonpos_of_nonneg_of_nonpos (pow_nonneg ((hl.trans lz).trans hx'.1) _)
      nlinarith [mul_le_mul_of_nonneg_left hx'.1 (by positivity : 0 ≤ (j+2 : ℝ))]

/-- Full-history minimax, with a single decoder valid for every history and retention. -/
theorem minimax {l h : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1) :
    ∃ k : ℕ, 1 ≤ k ∧ (∀ j : ℕ, h^j-l^j ≤ h^k-l^k) ∧ ∀ e : ℝ,
      (∃ g : ℕ → (ℕ → Bool) → ℝ, ∀ n u a, a ∈ Set.Icc l h →
        |voltage a n u-g n u| ≤ e) ↔ (h^k-l^k)/2 ≤ e := by
  classical
  obtain ⟨k,hk,cap⟩ := peak hl lh hh
  refine ⟨k,hk,cap,fun e => ⟨?_,?_⟩⟩
  · rintro ⟨g,safe⟩
    have a := safe k (fun _ => true) l ⟨le_rfl,lh.le⟩
    have b := safe k (fun _ => true) h ⟨lh.le,le_rfl⟩
    rw [ones] at a b
    linarith [(abs_le.mp a).2,(abs_le.mp b).1]
  · intro he
    let V (n : ℕ) (u : ℕ → Bool) := (fun a => voltage a n u) '' Set.Icc l h
    have diam (n u) (x y : ℝ) (hx : x ∈ V n u) (hy : y ∈ V n u) : x-y ≤ 2*e := by
      obtain ⟨a,ha,rfl⟩ := hx
      obtain ⟨b,hb,rfl⟩ := hy
      rcases le_total a b with ab | ba
      · have := (abs_le.mp (pair_bound hl ha.1 ab hb.2 hh cap n u)).1
        linarith
      · have := (abs_le.mp (pair_bound hl hb.1 ba ha.2 hh cap n u)).2
        linarith
    refine ⟨fun n u => sSup (V n u)-e,?_⟩
    intro n u a ha
    have mem : voltage a n u ∈ V n u := ⟨a,ha,rfl⟩
    have upper : ∀ y ∈ V n u, y ≤ voltage a n u+2*e := by
      intro y hy
      linarith [diam n u y _ hy mem]
    have low := le_csSup ⟨_,upper⟩ mem
    have high := csSup_le ⟨_,mem⟩ upper
    exact abs_le.mpr ⟨by linarith,by linarith⟩

/-- A shared state on the ones orbit is impossible before the fast tail is
small. The probe function may already include any fixed suffix transition. -/
theorem no_early_return {S : Type*} (next : S → S) (q : ℕ → S)
    (transition : ∀ i, q (i+1) = next (q i)) (probe : S → ℝ)
    {l h δ : ℝ} (hh : 0 < h) (contract : h < 1) (k : ℕ)
    (fast : ∀ i, |(l^k-l^(i+k))-probe (q i)| ≤ (h^k-l^k)/2+δ)
    (slow : ∀ i, |(h^k-h^(i+k))-probe (q i)| ≤ (h^k-l^k)/2+δ)
    {i j : ℕ} (ij : i < j) (early : 2*δ < l^(i+k)) : q i ≠ q j := by
  intro eq
  have shift (d : ℕ) : q (i+d) = q (j+d) := by
    induction d with
    | zero => exact eq
    | succ d ih => simp only [Nat.add_succ,transition,ih]
  have loop (d : ℕ) : q (i+d*(j-i)) = q i := by
    induction d with
    | zero => simp
    | succ d ih =>
      have hs := shift (d*(j-i))
      have he : i+(d+1)*(j-i) = j+d*(j-i) := by rw [Nat.succ_mul]; omega
      rw [he,← hs,ih]
  have limit := tendsto_pow_atTop_nhds_zero_of_lt_one hh.le contract
  obtain ⟨N,small⟩ := Filter.eventually_atTop.mp (limit.eventually_lt_const (sub_pos.mpr early))
  have bound := (abs_le.mp (slow (i+N*(j-i)))).2
  rw [loop] at bound
  have big : N ≤ N*(j-i) := by
    simpa only [Nat.mul_one] using Nat.mul_le_mul_left N (show 1 ≤ j-i by omega)
  have := small (i+N*(j-i)+k) (by omega)
  linarith [(abs_le.mp (fast i)).1]

#print axioms common_tap
#print axioms no_early_return
#print axioms minimax
#print axioms pair_bound
#print axioms ones
#print axioms peak
end RC
