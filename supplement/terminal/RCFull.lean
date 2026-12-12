import CausalCore
import AgeLadder
import RCMinimax
import FilterDiameter

/-!
# RC prediction on chronological finite words

The window decoder observes only the newest bits. Opaque finite encoders may read
their entire checkpoint and their declared clock. The endpoint tests used for lower
bounds are necessary tests. The upper bounds enclose every retention in the interval.
-/

namespace RCFull
open RC Checkpoint

def bit (b : Bool) : ℝ := if b then 1 else 0

def update (a x : ℝ) (b : Bool) := a*x + (1-a)*bit b

def rcEval (a : ℝ) (w : List Bool) : ℝ := w.foldl (update a) 0

abbrev recentFirst (w : List Bool) (j : ℕ) : Bool := Checkpoint.recentFirst w j

@[simp] theorem rcEval_nil (a : ℝ) : rcEval a [] = 0 := rfl
@[simp] theorem rcEval_snoc (a : ℝ) (w : List Bool) (b : Bool) :
    rcEval a (w ++ [b]) = update a (rcEval a w) b := by simp [rcEval]

theorem rcEval_append (a : ℝ) (v w : List Bool) :
    rcEval a (v ++ w) = rcEval a w + a^w.length * rcEval a v := by
  induction w using List.reverseRecOn with
  | nil => simp
  | append_singleton w b ih =>
    rw [← List.append_assoc, rcEval_snoc, ih, rcEval_snoc]
    simp [update, pow_succ]
    ring

@[simp] theorem rcEval_replicate (a : ℝ) (n : ℕ) (b : Bool) :
    rcEval a (List.replicate n b) = bit b*(1-a^n) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.replicate_succ', rcEval_snoc, ih, update, pow_succ]
    ring

theorem rcEval_bounds {a : ℝ} (ha : a ∈ Set.Icc 0 1) (w : List Bool) :
    rcEval a w ∈ Set.Icc 0 1 := by
  induction w using List.reverseRecOn with
  | nil => simp
  | append_singleton w b ih =>
    rw [rcEval_snoc,update]
    have lo := mul_nonneg ha.1 ih.1
    have hi := mul_le_mul_of_nonneg_left ih.2 ha.1
    cases b <;> simp [bit] <;> constructor <;> linarith [ha.2]

theorem rcEval_voltage (a : ℝ) (w : List Bool) :
    rcEval a w = voltage a w.length (recentFirst w) := by
  induction w using List.reverseRecOn with
  | nil => simp [voltage]
  | append_singleton w b ih =>
    simp only [rcEval_snoc, List.length_append, List.length_singleton, voltage,
      Finset.sum_range_succ', recentFirst, Checkpoint.recentFirst, List.reverse_append, List.reverse_singleton,
      List.singleton_append, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.getD_some]
    rw [update,ih,voltage,Finset.mul_sum]
    have shift (j : ℕ) : (if (w.reverse[j]?.getD false) then tap a (j+1) else 0) =
        a*(if (recentFirst w j) then tap a j else 0) := by
      unfold recentFirst Checkpoint.recentFirst
      split <;> simp [tap,pow_succ]; ring
    simp only [shift]
    cases b <;> simp [bit,tap]

def Valid (l h e : ℝ) (w : List Bool) (y : ℝ) :=
  ∀ a ∈ Set.Icc l h, |rcEval a w - y| ≤ e

abbrev AutOK {S : Type} (l h e : ℝ) (A : Autonomous S Bool ℝ) :=
  ∀ w, Valid l h e w (output A (fun _ => ()) w)

abbrev PerOK {P : ℕ} [NeZero P] {S : Type} (l h e : ℝ) (A : Periodic P S Bool ℝ) :=
  ∀ w, Valid l h e w (output A (phase P) w)

abbrev ClkOK {S : Type} (l h e : ℝ) (A : Clocked S Bool ℝ) :=
  ∀ w, Valid l h e w (output A id w)

abbrev JointOK {N : ℕ} {S : Type} (l h e : ℝ) (A : Joint N Unit S Bool ℝ) :=
  ∀ (w : List (Fin N → Bool)) (a : Fin N → Set.Icc l h) (i : Fin N),
    |rcEval (a i) (w.map (fun u => u i)) - output A (fun _ => ()) w i| ≤ e

/-- The mask makes every bit outside the raw window unobservable. -/
abbrev window (m : ℕ) (w : List Bool) (j : ℕ) : Bool := Checkpoint.window m w j

def WindowOK (l h e : ℝ) (m : ℕ) (d : ℕ → (ℕ → Bool) → ℝ) :=
  ∀ w, Valid l h e w (d w.length (window m w))

def common (l h : ℝ) (j : ℕ) := min (tap l j) (tap h j)

def width (l h : ℝ) (m : ℕ) := 1 - ∑ j ∈ Finset.range m, common l h j

noncomputable def affine (l h : ℝ) (m : ℕ) (_ : ℕ) (u : ℕ → Bool) :=
  (∑ j ∈ Finset.range m, if u j then common l h j else 0) + width l h m / 2

private theorem extend_voltage (a : ℝ) (w : List Bool) {n : ℕ} (hn : w.length ≤ n) :
    voltage a n (recentFirst w) = rcEval a w := by
  rw [rcEval_voltage]
  symm
  apply Finset.sum_subset (Finset.range_mono hn)
  intro j _ hj
  have out : w.reverse.length ≤ j := by simpa using Nat.le_of_not_gt (Finset.mem_range.not.mp hj)
  simp [recentFirst, Checkpoint.recentFirst, List.getElem?_eq_none out]

theorem affine_safe {l h : ℝ} (hl : 0 < l) (hh : h < 1) (m : ℕ) :
    WindowOK l h (width l h m / 2) m (affine l h m) := by
  intro w a ha
  let n := max m w.length
  let u := recentFirst w
  have pos (j : ℕ) : 0 ≤ tap a j := mul_nonneg (by linarith [ha.2]) (pow_nonneg (hl.le.trans ha.1) _)
  have env (j : ℕ) := common_tap hl.le ha.1 ha.2 j
  have comparison (b : Bool) :
      (∑ j ∈ Finset.range m, if u j = b then common l h j else 0) ≤
      ∑ j ∈ Finset.range n, if u j = b then tap a j else 0 := by
    apply le_trans (Finset.sum_le_sum (g := fun j => if u j = b then tap a j else 0) ?_) _
    · intro j _
      split <;> simp_all [common]
    · apply Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono (Nat.le_max_left ..))
      intro j _ _
      split <;> simp [pos]
  have both (f : ℕ → ℝ) (t : ℕ) :
      (∑ j ∈ Finset.range t, if u j = false then f j else 0) =
      (∑ j ∈ Finset.range t, f j) - ∑ j ∈ Finset.range t, if u j then f j else 0 := by
    rw [← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro j _
    cases u j <;> simp
  have lo := comparison true
  have hi := comparison false
  rw [both,both] at hi
  have eq := extend_voltage a w (Nat.le_max_right m w.length)
  change (∑ j ∈ Finset.range n, if u j then tap a j else 0) = rcEval a w at eq
  rw [eq] at lo hi
  have total := ones a n
  simp only [voltage,ite_true] at total
  rw [total] at hi
  have mask : (∑ j ∈ Finset.range m, if window m w j then common l h j else 0) =
      ∑ j ∈ Finset.range m, if u j then common l h j else 0 := by
    apply Finset.sum_congr rfl
    intro j hj
    simp [window, Checkpoint.window, Finset.mem_range.mp hj, u]
  unfold affine width
  rw [mask]
  exact abs_le.mpr ⟨by linarith,by linarith [pow_nonneg (hl.le.trans ha.1) n]⟩

def Peak (l h : ℝ) (k : ℕ) := 1 ≤ k ∧ ∀ j : ℕ, h^j-l^j ≤ h^k-l^k

theorem peak_taps {l h : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1)
    {k : ℕ} (pk : Peak l h k) :
    (∀ j < k, tap h j ≤ tap l j) ∧ (∀ j ≥ k, tap l j ≤ tap h j) := by
  have hk := pk.1
  have diff (i : ℕ) : h^(i+1)-l^(i+1) = h^i-l^i+tap l i-tap h i := by
    simp [tap,pow_succ]; ring
  have last := pk.2 (k-1)
  have step := diff (k-1)
  rw [Nat.sub_add_cancel hk] at step
  have before : tap h (k-1) ≤ tap l (k-1) := by linarith
  have after := pk.2 (k+1)
  rw [diff] at after
  have atK : tap l k ≤ tap h k := by linarith
  have move (a : ℝ) (i d : ℕ) : tap a (i+d) = tap a i*a^d := by simp [tap,pow_add,mul_assoc]
  constructor
  · intro j hj
    by_contra! bad
    obtain ⟨d,ed⟩ := Nat.exists_eq_add_of_le (show j ≤ k-1 by omega)
    rw [ed,move,move] at before
    exact (not_lt.mpr before) (mul_lt_mul_of_lt_of_le_of_nonneg_of_pos bad
      (pow_le_pow_left₀ hl.le lh.le d) (mul_nonneg (by linarith) (pow_nonneg hl.le _)) (pow_pos (hl.trans lh) d))
  · intro j hj
    obtain ⟨d,rfl⟩ := Nat.exists_eq_add_of_le hj
    rw [move,move]
    exact mul_le_mul atK (pow_le_pow_left₀ hl.le lh.le _) (pow_nonneg hl.le _)
      (mul_nonneg (by linarith) (pow_nonneg (hl.trans lh).le _))

theorem width_formula {l h : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1)
    {k : ℕ} (pk : Peak l h k) (m : ℕ) :
    width l h m = if m ≤ k then h^m else h^k-l^k+l^m := by
  obtain ⟨before,after⟩ := peak_taps hl lh hh pk
  induction m with
  | zero => simp [width]
  | succ m ih =>
    have recur : width l h (m+1) = width l h m - common l h m := by
      simp [width,Finset.sum_range_succ]; ring
    rw [recur,ih]
    by_cases hmk : m < k
    · rw [ite_eq_left (Nat.le_of_lt hmk), ite_eq_left (show m+1 ≤ k by omega),common,min_eq_right (before m hmk),tap,pow_succ]
      ring
    · have eq : (if m ≤ k then h^m else h^k-l^k+l^m) = h^k-l^k+l^m := by
        split
        next h => have : m=k := by omega
                  simp [this]
        next => rfl
      rw [eq]
      rw [ite_eq_right (show ¬m+1 ≤ k by omega),common,min_eq_left (after m (by omega)),tap,pow_succ]
      ring

theorem window_append (m : ℕ) (v w : List Bool) (hw : m ≤ w.length) :
    window m (v++w) = window m w :=
  Checkpoint.window_append m v w hw

def probeWord (n k : ℕ) := List.replicate n true ++ List.replicate k false

@[simp] theorem probe_voltage (a : ℝ) (n k : ℕ) :
    rcEval a (probeWord n k) = a^k-a^(n+k) := by
  simp [probeWord, rcEval_append, bit, pow_add]
  ring

theorem sliding_window_minimax {l h : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1)
    {k : ℕ} (pk : Peak l h k) (m : ℕ) (e : ℝ) :
    (∃ d, WindowOK l h e m d) ↔ (if m ≤ k then h^m else h^k-l^k+l^m)/2 ≤ e := by
  constructor
  · rintro ⟨d,safe⟩
    let s := min m k
    let w := probeWord (m-s) s
    have le : s ≤ m := min_le_left ..
    have add : m-s+s=m := Nat.sub_add_cancel le
    have len : w.length=m := by simp [w,probeWord,add]
    have bound (n : ℕ) : h^s-h^m*h^n-(l^s-l^m) ≤ 2*e := by
      have lo := (abs_le.mp (safe (List.replicate n false ++ w) l ⟨le_rfl,lh.le⟩)).1
      have hi := (abs_le.mp (safe (List.replicate n true ++ w) h ⟨lh.le,le_rfl⟩)).2
      simp only [List.length_append,List.length_replicate,window_append m _ w len.ge,
        rcEval_append, rcEval_replicate,len] at lo hi
      simp only [w,probe_voltage,add,bit,ite_true,Bool.false_eq_true,ite_false,zero_mul,
        one_mul,mul_zero,add_zero] at lo hi
      linarith
    have lim := tendsto_pow_atTop_nhds_zero_of_lt_one (hl.trans lh).le hh
    have f := (tendsto_const_nhds (x := h^s)).sub (lim.const_mul (h^m))
    have endpt := le_of_tendsto (f.sub_const (l^s-l^m)) (Filter.Eventually.of_forall bound)
    simp only [mul_zero,sub_zero] at endpt
    by_cases mk : m ≤ k
    · simpa [mk,s,min_eq_left mk] using (show (h^s-l^s+l^m)/2 ≤ e by linarith)
    · simpa [mk,s,min_eq_right (Nat.le_of_not_ge mk)] using
        (show (h^s-l^s+l^m)/2 ≤ e by linarith)
  · rw [← width_formula hl lh hh pk m]
    intro he
    exact ⟨affine l h m, fun w a ha => (affine_safe hl hh m w a ha).trans he⟩

theorem run_append {C S U Y : Type} (A : Machine C S U Y) (clock : ℕ → C)
    (t : ℕ) (s : S) (v w : List U) :
    run A clock t s (v++w) = run A clock (t+v.length) (run A clock t s v) w :=
  Checkpoint.run_append A clock t s v w

abbrev path {S U Y : Type} (A : Autonomous S U Y) (s : S) (w : List U) : S :=
  Checkpoint.path A s w

theorem run_path {S U Y : Type} (A : Autonomous S U Y) (t : ℕ) (s : S) (w : List U) :
    run A (fun _ => ()) t s w = path A s w :=
  Checkpoint.run_path A t s w

theorem output_path {S U Y : Type} (A : Autonomous S U Y) (w : List U) :
    output A (fun _ => ()) w = A.read () (path A A.start w) :=
  Checkpoint.output_path A w

theorem aut_packing {S : Type} [Fintype S] {l h δ : ℝ} (hh0 : 0 < h) (hh : h < 1)
    (k T : ℕ) (early : ∀ i < T, 2*δ < l^(i+k)) (A : Autonomous S Bool ℝ)
    (safe : AutOK l h ((h^k-l^k)/2+δ) A) (lh : l ≤ h) :
    T ≤ Fintype.card S := by
  let q (n : ℕ) := path A A.start (List.replicate n true)
  let probe (s : S) := A.read () (path A s (List.replicate k false))
  have obs (a : ℝ) (ha : a ∈ Set.Icc l h) (i : ℕ) :
      |(a^k-a^(i+k))-probe (q i)| ≤ (h^k-l^k)/2+δ := by
    simpa [output_path,probe,q,probeWord,path,Checkpoint.path,List.foldl_append,rcEval_append,bit,pow_add,
      mul_sub,mul_comm] using safe (probeWord i k) a ha
  have step (n : ℕ) : q (n+1) = A.step () (q n) true := by simp [q,path,Checkpoint.path,List.replicate_succ']
  have distinct (i j : Fin T) (lt : i < j) : q i ≠ q j :=
    no_early_return (fun s => A.step () s true) q step probe hh0 hh k (obs l ⟨le_rfl,lh⟩)
      (obs h ⟨lh,le_rfl⟩) lt (early i i.isLt)
  have inj : Function.Injective (fun i : Fin T => q i) := by
    intro i j eq
    rcases lt_trichotomy i j with lt | same | gt
    · exact False.elim (distinct i j lt eq)
    · exact same
    · exact False.elim (distinct j i gt eq.symm)
  simpa using Fintype.card_le_of_injective _ inj

/-- Equal-time leading-zero padding reduces the actual RC machine to the terminal chain. -/
theorem clock_packing {l h δ : ℝ} (hl : 0 < l) (lh : l ≤ h) (hh : h < 1)
    {k K n : ℕ} (r : ℕ → ℕ) (mono : Monotone r) (start : k ≤ r 0)
    (gap : ∀ i < n, 2*δ < l^(r i)-h^(r (i+1)))
    (A : Clocked (Fin K) Bool ℝ) (safe : ClkOK l h ((h^k-l^k)/2+δ) A) : n ≤ K := by
  by_contra! small
  let T := r n
  let f (i : ℕ) := List.replicate (T-r i) false ++ probeWord (r i-k) k
  have rk (i : ℕ) : r i-k+k=r i := Nat.sub_add_cancel (start.trans (mono (Nat.zero_le i)))
  have val (a : ℝ) (i : ℕ) : rcEval a (f i) = a^k-a^(r i) := by
    simp [f,rcEval_append,rk,bit]
  let s := {w : List Bool | w.length=T}
  let e := (h^k-l^k)/2+δ
  have good (w : List Bool) (_ : w ∈ s) : output A id w ∈ Set.Icc
      (rcEval h w-e) (rcEval l w+e) := by
    have x := (abs_le.mp (safe w l ⟨le_rfl,lh⟩)).1
    have y := (abs_le.mp (safe w h ⟨lh,le_rfl⟩)).2
    exact ⟨by dsimp [e]; linarith, by dsimp [e]; linarith⟩
  apply same_time A s (rcEval l) (rcEval h) e (fun _ hw => hw) good
    (show BddBelow ((fun w => rcEval l w+e) '' s) from
      ⟨e,by rintro _ ⟨w,_,rfl⟩; linarith [(rcEval_bounds ⟨hl.le,lh.trans hh.le⟩ w).1]⟩)
  refine ⟨f,?_,?_⟩
  · intro i hi
    have ri : r i ≤ T := mono (by omega)
    change (f i).length=T
    simp [f,probeWord,rk,Nat.sub_add_cancel ri]
  · intro i hi
    rw [val,val]
    dsimp only [e]
    linarith [gap i (by omega)]

theorem scale_exists {l h : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1) :
    ∃ B : ℕ, 2 ≤ B ∧ h^B ≤ l/4 := by
  obtain ⟨t,ht⟩ := Filter.eventually_atTop.mp
    ((tendsto_pow_atTop_nhds_zero_of_lt_one (hl.trans lh).le hh).eventually_lt_const
      (show 0 < l/4 by positivity))
  exact ⟨max 2 t,le_max_left ..,(ht _ (le_max_right ..)).le⟩

theorem scale_drop {l h : ℝ} (hl : 0 < l) (hh : 0 ≤ h) {B : ℕ}
    (base : h^B ≤ l/4) {r : ℕ} (pos : 0 < r) : h^(r*B) ≤ l^r/4 := by
  rw [Nat.mul_comm,pow_mul]
  apply (pow_le_pow_left₀ (pow_nonneg hh _) base r).trans
  rw [div_pow]
  gcongr
  simpa using (le_self_pow₀ (by norm_num : (1:ℝ) ≤ 4) pos.ne')

theorem clock_scales {l h δ : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1)
    {B : ℕ} (hb : 2 ≤ B) (base : h^B ≤ l/4) (k n : ℕ)
    (early : ∀ i < n, 4*δ ≤ l^((k+1)*B^i)) {K : ℕ}
    (A : Clocked (Fin K) Bool ℝ) (safe : ClkOK l h ((h^k-l^k)/2+δ) A) : n ≤ K := by
  let r (i : ℕ) := (k+1)*B^i
  apply clock_packing hl lh.le hh r (fun _ _ hij => Nat.mul_le_mul_left _ (Nat.pow_le_pow_right
    (by omega) hij)) (by simp [r]) _ A safe
  intro i hi
  have step : r (i+1) = r i*B := by simp [r,pow_succ,Nat.mul_assoc]
  rw [step]
  have hpos : 0 < r i := Nat.mul_pos (by omega) (Nat.pow_pos (by omega))
  have := scale_drop hl (hl.trans lh).le base hpos
  have := early i hi
  change 4*δ ≤ l^(r i) at this
  linarith [pow_pos hl (r i)]

theorem clock_floor_impossible {l h : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1)
    (k K : ℕ) (A : Clocked (Fin K) Bool ℝ) : ¬ ClkOK l h ((h^k-l^k)/2) A := by
  intro safe
  obtain ⟨B,hB,base⟩ := scale_exists hl lh hh
  have bound := clock_scales (δ := 0) hl lh hh hB base k (K+1)
    (fun i _ => by simpa using (pow_nonneg hl.le ((k+1)*B^i))) A (by simpa using safe)
  omega

/-- Natural precision index. The scale is logarithmic in reciprocal slack. -/
noncomputable def depth (l δ : ℝ) := ⌊Real.log (4*δ) / Real.log l⌋₊

theorem depth_spec {l δ : ℝ} (hl : 0 < l) (hl1 : l < 1) (hd : 0 < δ)
    (small : 4*δ ≤ 1) : 4*δ ≤ l^(depth l δ) := by
  have dpos : 0 < 4*δ := by positivity
  have neg := Real.log_neg hl hl1
  have z : 0 ≤ Real.log (4*δ)/Real.log l := by
    apply (le_div_iff_of_neg neg).mpr
    simpa using Real.log_nonpos dpos.le small
  have le := Nat.floor_le z
  apply (Real.log_le_log_iff dpos (pow_pos hl _)).mp
  rw [Real.log_pow]
  exact (le_div_iff_of_neg neg).mp le

private theorem depth_zero {l δ : ℝ} (hl : 0 < l) (lh : l < 1) (large : 1 ≤ 4*δ) :
    depth l δ=0 := by
  have le : Real.log (4*δ)/Real.log l ≤ 0 := (div_le_iff_of_neg (Real.log_neg hl lh)).mpr
    (by simpa using Real.log_nonneg large)
  exact Nat.floor_eq_zero.mpr (le.trans_lt zero_lt_one)

abbrev autCount (k M : ℕ) := M-k
abbrev clkCount (B k M : ℕ) := Nat.log B (M/(k+1))

theorem aut_log_lower {l h δ : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1)
    (hd : 0 < δ) (k : ℕ) {S : Type} [Fintype S]
    (A : Autonomous S Bool ℝ) (safe : AutOK l h ((h^k-l^k)/2+δ) A) :
    autCount k (depth l δ) ≤ Fintype.card S := by
  by_cases small : 4*δ ≤ 1
  swap
  · simp [autCount,depth_zero hl (lh.trans hh) (le_of_not_ge small)]
  apply aut_packing (hl.trans lh) hh _ _ _ A safe lh.le
  intro i hi
  have hi' : i+k ≤ depth l δ := by unfold autCount at hi; omega
  have := (depth_spec hl (lh.trans hh) hd small).trans
    (pow_le_pow_of_le_one hl.le (lh.trans hh).le hi')
  linarith

theorem clock_loglog_lower {l h δ : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1)
    (hd : 0 < δ) {B : ℕ} (hb : 2 ≤ B) (base : h^B ≤ l/4)
    (k : ℕ) {K : ℕ} (A : Clocked (Fin K) Bool ℝ) (safe : ClkOK l h ((h^k-l^k)/2+δ) A) :
    clkCount B k (depth l δ) ≤ K := by
  by_cases small : 4*δ ≤ 1
  swap
  · simp [clkCount,depth_zero hl (lh.trans hh) (le_of_not_ge small)]
  apply clock_scales hl lh hh hb base _ _ _ A safe
  intro i hi
  have non : depth l δ/(k+1) ≠ 0 := by
    intro eq
    simp [clkCount,eq] at hi
  have p := (Nat.le_log_iff_pow_le (by omega : 1 < B) non).mp hi.le
  have bound := (Nat.le_div_iff_mul_le (by omega : 0 < k+1)).mp p
  apply (depth_spec hl (lh.trans hh) hd small).trans
  exact pow_le_pow_of_le_one hl.le (lh.trans hh).le (by simpa [Nat.mul_comm] using bound)

abbrev withTime {C S U Y : Type} (A : Machine C S U Y) (c : ℕ → C) : Clocked S U Y :=
  Checkpoint.withTime A c

theorem withTime_output {C S U Y : Type} (A : Machine C S U Y) (c : ℕ → C) (w : List U) :
    output (withTime A c) id w = output A c w :=
  Checkpoint.withTime_output A c w

theorem periodic_lower {l h δ : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1)
    (hd : 0 < δ) {B : ℕ} (hb : 2 ≤ B) (base : h^B ≤ l/4)
    (k : ℕ) {P K : ℕ} [NeZero P] (A : Periodic P (Fin K) Bool ℝ)
    (safe : PerOK l h ((h^k-l^k)/2+δ) A) :
    max ((autCount k (depth l δ)+P-1)/P) (clkCount B k (depth l δ)) ≤ K := by
  have aut := product_bound _ A safe _ (fun _ _ => aut_log_lower hl lh hh hd k)
  have hp := Nat.pos_of_ne_zero (NeZero.ne P)
  apply max_le _ (clock_loglog_lower hl lh hh hd hb base k (withTime A (phase P))
    (fun w => by rw [withTime_output]; exact safe w))
  apply (Nat.div_le_iff_le_mul_add_pred hp).mpr
  omega

/-! ## A six-slot age tracker on a periodic mesh

All times used to recover an anchor are integer lifts of the available phase. Row
widths are dyadic but the enclosing period may be any positive integer.
-/

namespace PeriodicMesh

/-- The period endpoint is the first point of the next period. -/
def Mesh (P w a : ℤ) := w ∣ a % P

private theorem nearby {P w : ℤ} (hp : 0 < P) (hw : 0 < w) (s : ℤ) :
    ∃ d : ℕ, (d : ℤ) < w ∧ Mesh P w (s+d) := by
  let y := s%P
  let d := (-y)%w
  have hy0 : 0 ≤ y := Int.emod_nonneg _ hp.ne'
  have hy1 : y < P := Int.emod_lt_of_pos _ hp
  have hd0 : 0 ≤ d := Int.emod_nonneg _ hw.ne'
  have hd1 : d < w := Int.emod_lt_of_pos _ hw
  have split : s = y + (s/P)*P := by simpa [y,mul_comm] using (Int.emod_add_mul_ediv s P).symm
  by_cases cross : P ≤ y+d
  · refine ⟨(P-y).toNat,?_,?_⟩
    · omega
    · have eq : s+((P-y).toNat : ℤ) = 0+(s/P+1)*P := by rw [Int.toNat_of_nonneg (by omega)]; linarith
      rw [Mesh,eq,Int.add_mul_emod_self_right]; simp
  · refine ⟨d.toNat,by omega,?_⟩
    have eq : s+(d.toNat : ℤ) = (y+d)+(s/P)*P := by rw [Int.toNat_of_nonneg hd0]; linarith
    rw [Mesh,eq,Int.add_mul_emod_self_right,Int.emod_eq_of_lt (by omega) (by omega)]
    refine ⟨-((-y)/w),?_⟩
    dsimp only [d]
    linarith [Int.emod_add_mul_ediv (-y) w]

def meshPoints (P w s : ℤ) := (Finset.Ico s (s+w)).filter (fun a => w ∣ a%P)

def ceilMesh (P w s : ℤ) :=
  if ex : (meshPoints P w s).Nonempty then (meshPoints P w s).min' ex else s

theorem ceil_spec {P w : ℤ} (hp : 0 < P) (hw : 0 < w) (s : ℤ) :
    s ≤ ceilMesh P w s ∧ ceilMesh P w s < s+w ∧ Mesh P w (ceilMesh P w s) ∧
      ∀ z, s ≤ z → Mesh P w z → ceilMesh P w s ≤ z := by
  obtain ⟨d,hd,md⟩ := nearby hp hw s
  have mem (a : ℤ) : a ∈ meshPoints P w s ↔ (s ≤ a ∧ a < s+w) ∧ Mesh P w a := by
    simp [meshPoints,Mesh]
  have ex : (meshPoints P w s).Nonempty := ⟨s+d,(mem _).mpr ⟨⟨by omega,by omega⟩,md⟩⟩
  rw [ceilMesh,dite_eq_left ex]
  obtain ⟨⟨lo,hi⟩,mesh⟩ := (mem _).mp (Finset.min'_mem _ ex)
  refine ⟨lo,hi,mesh,fun z sz mz => ?_⟩
  by_cases small : z < s+w
  · exact Finset.min'_le _ z ((mem _).mpr ⟨⟨sz,small⟩,mz⟩)
  · omega

theorem ceil_translate {P w : ℤ} (hp : 0 < P) (hw : 0 < w) (s d : ℤ) :
    ceilMesh P w (s+d*P) = ceilMesh P w s+d*P := by
  obtain ⟨a,_,b,c⟩ := ceil_spec hp hw s
  obtain ⟨e,_,f,g⟩ := ceil_spec hp hw (s+d*P)
  apply le_antisymm (g _ (by omega) (by simpa [Mesh,Int.add_mul_emod_self_right] using b))
  have sub : Mesh P w (ceilMesh P w (s+d*P)+(-d)*P) := by
    simpa [Mesh,Int.add_mul_emod_self_right] using f
  linarith [c _ (by linarith : s ≤ ceilMesh P w (s+d*P)+(-d)*P) sub]

theorem ceil_nested {P u w : ℤ} (hp : 0 < P) (hu : 0 < u) (hw : 0 < w)
    (div : u ∣ w) (s : ℤ) : ceilMesh P w (ceilMesh P u s) = ceilMesh P w s := by
  obtain ⟨a,_,_,b⟩ := ceil_spec hp hu s
  obtain ⟨c,_,d,e⟩ := ceil_spec hp hw s
  obtain ⟨f,_,g,h⟩ := ceil_spec hp hw (ceilMesh P u s)
  exact le_antisymm (h _ (b _ c (div.trans d)) d) (e _ (a.trans f) g)

abbrev Slot := Fin 3 × Fin 2

private def residue (n : ℕ) [NeZero n] (x : ℤ) : Fin n :=
  ⟨(x % n).toNat, by have := Int.emod_lt_of_pos x (show 0 < (n : ℤ) by
                        exact_mod_cast Nat.pos_of_ne_zero (NeZero.ne n))
                     have := Nat.pos_of_ne_zero (NeZero.ne n)
                     omega⟩

/-- A period residue and a within-period parity rank the possible anchors in six slots. -/
def slot (P w t a : ℤ) : Slot :=
  (residue 3 (a/P-t/P),residue 2 ((a%P)/w))

theorem slot_translate {P : ℤ} (hp : 0 < P) (w t a d : ℤ) :
    slot P w (t+d*P) (a+d*P) = slot P w t a := by
  simp [slot,Int.add_mul_ediv_right _ _ hp.ne', Int.add_mul_emod_self_right]

def Candidate (P w p t a : ℤ) := Mesh P w a ∧ t-p-w < a ∧ a < t-p+w

theorem slot_injective {P w p t a b : ℤ} (hw : 0 < w) (cap : w ≤ P)
    (ha : Candidate P w p t a) (hb : Candidate P w p t b)
    (he : slot P w t a = slot P w t b) : a=b := by
  have hp := hw.trans_le cap
  obtain ⟨ma,la,ua⟩ := ha
  obtain ⟨mb,lb,ub⟩ := hb
  have h1 := congrArg (fun x : Slot => x.1.val) he
  have h2 := congrArg (fun x : Slot => x.2.val) he
  simp only [slot,residue] at h1 h2
  have d1 := Int.ediv_le_ediv hp (show a ≤ b+2*P by omega)
  have d2 := Int.ediv_le_ediv hp (show b ≤ a+2*P by omega)
  rw [Int.add_mul_ediv_right _ _ hp.ne'] at d1 d2
  have same : a/P = b/P := by omega
  have ea := Int.emod_add_mul_ediv a P
  have eb := Int.emod_add_mul_ediv b P
  rw [same] at ea
  have ma' := Int.ediv_mul_cancel ma
  have mb' := Int.ediv_mul_cancel mb
  change a%P/w*w=a%P at ma'
  change b%P/w*w=b%P at mb'
  have lt1 : a%P/w < b%P/w+2 := by
    by_contra! bad
    have := mul_le_mul_of_nonneg_right bad hw.le
    rw [add_mul,ma',mb'] at this
    omega
  have lt2 : b%P/w < a%P/w+2 := by
    by_contra! bad
    have := mul_le_mul_of_nonneg_right bad hw.le
    rw [add_mul,ma',mb'] at this
    omega
  have eq : a%P/w=b%P/w := by omega
  rw [eq] at ma'
  omega

end PeriodicMesh

namespace PeriodicMesh

structure Rows (P n : ℕ) where
  p : ℕ → ℕ
  w : ℕ → ℕ
  start : p 0 = 0
  positive : ∀ i, 0 < w i
  next : ∀ i, p (i+1) = p i+w i
  nested : ∀ i, w i ∣ w (i+1)
  cap : ∀ i, w i ≤ P

abbrev Label (n : ℕ) := Option (Fin n × Slot)

namespace Rows
variable {P n : ℕ} [NeZero P] (A : Rows P n)
private theorem pp : 0 < (P : ℤ) := by exact_mod_cast Nat.pos_of_ne_zero (NeZero.ne P)
omit [NeZero P] in
private theorem wp (i : ℕ) : 0 < (A.w i : ℤ) := by exact_mod_cast A.positive i

def enter (s t : ℤ) (i : ℕ) : Label n :=
  if h : i<n then some (⟨i,h⟩,slot P (A.w i) t (ceilMesh P (A.w i) s)) else none

def Live (s t : ℤ) : Label n → Prop
  | none => s + A.p n ≤ t
  | some (i,c) => s + A.p i ≤ t ∧ t < A.p i + ceilMesh P (A.w i) s + A.w i ∧
      c = slot P (A.w i) t (ceilMesh P (A.w i) s)

omit [NeZero P] in
theorem enter_live {i : ℕ} (hi : i ≤ n) {s b : ℤ} (sb : s ≤ b)
    (bound : b ≤ ceilMesh P (A.w i) s) :
    A.Live s (A.p i+b) (A.enter s (A.p i+b) i) := by
  unfold enter
  split
  next => simp only [Live]; exact ⟨by omega,by have := A.wp i; omega, trivial⟩
  next h => have : i=n := by omega
            simp only [Live,this]; omega

theorem reset_live (t : ℤ) : A.Live t t (A.enter t t 0) := by
  simpa only [A.start,Nat.cast_zero,zero_add] using A.enter_live (Nat.zero_le _) (le_refl t)
    (ceil_spec (pp (P := P)) (A.wp 0) t).1

def candidates (i : Fin n) (t : ℤ) (c : Slot) :=
  (Finset.Ioo (t-A.p i-A.w i) (t-A.p i+A.w i)).filter
    (fun a => (A.w i : ℤ) ∣ a%P ∧ slot P (A.w i) t a=c)

def recover (i : Fin n) (t : ℤ) (c : Slot) : ℤ :=
  let points := A.candidates i t c
  if ex : points.Nonempty then points.min' ex else 0

omit [NeZero P] in
theorem recover_eq {i : Fin n} {t a : ℤ} (h : Candidate P (A.w i) (A.p i) t a) :
    A.recover i t (slot P (A.w i) t a) = a := by
  let c := slot P (A.w i) t a
  have mem (b : ℤ) : b ∈ A.candidates i t c ↔ Candidate P (A.w i) (A.p i) t b ∧
      slot P (A.w i) t b=c := by
    simp only [candidates, Finset.mem_filter, Finset.mem_Ioo,Candidate,Mesh]
    tauto
  have ex : (A.candidates i t c).Nonempty := ⟨a,(mem a).mpr ⟨h,rfl⟩⟩
  change A.recover i t c=a
  rw [recover,dite_eq_left ex]
  obtain ⟨cand,eq⟩ := (mem _).mp (Finset.min'_mem _ ex)
  exact slot_injective (A.wp i) (by exact_mod_cast A.cap i) cand h eq

def advance (t : ℤ) : Label n → Label n
  | none => none
  | some (i,c) =>
    let a := A.recover i t c
    if t+1 < A.p i+a+A.w i then some (i,slot P (A.w i) (t+1) a)
    else A.enter a (t+1) (i+1)

theorem tick {s t : ℤ} {q : Label n} (live : A.Live s t q) :
    A.Live s (t+1) (A.advance t q) := by
  cases q with
  | none => change s+A.p n ≤ t at live; exact live.trans (by omega)
  | some pair =>
    obtain ⟨i,c⟩ := pair
    obtain ⟨lo,hi,rfl⟩ := live
    let a := ceilMesh P (A.w i) s
    obtain ⟨sa,aw,mesh,_⟩ := ceil_spec (pp (P := P)) (A.wp i) s
    change t < A.p i + a + A.w i at hi
    have cand : Candidate P (A.w i) (A.p i) t a :=
      ⟨mesh,by omega,by dsimp only [a]; omega⟩
    simp only [advance]
    dsimp only [a] at cand
    rw [A.recover_eq cand]
    change A.Live s (t+1) (if t+1 < A.p i+a+A.w i then _ else _)
    split
    next test => exact ⟨by omega,test,rfl⟩
    next test =>
      have nextP : (A.p (i+1) : ℤ) = A.p i+A.w i := by exact_mod_cast A.next i
      have time : t+1 = A.p (i+1)+a := by omega
      rw [time]
      have ent : A.enter a (A.p (i+1)+a) (i+1) = A.enter s (A.p (i+1)+a) (i+1) := by
        simp only [enter,a,ceil_nested (pp (P := P)) (A.wp i) (A.wp (i+1)) (by exact_mod_cast A.nested i)]
      rw [ent]
      apply A.enter_live (by have := i.isLt; omega) sa
      exact (ceil_spec (pp (P := P)) (A.wp i) s).2.2.2 _ (ceil_spec (pp (P := P)) (A.wp (i+1)) s).1
        ((show (A.w i : ℤ) ∣ (A.w (i+1) : ℤ) by exact_mod_cast A.nested i).trans
          (ceil_spec (pp (P := P)) (A.wp (i+1)) s).2.2.1)

theorem translate (s t d : ℤ) (q : Label n) :
    A.Live (s+d*P) (t+d*P) q ↔ A.Live s t q := by
  cases q with
  | none => simp only [Live]; omega
  | some pair =>
    obtain ⟨i,c⟩ := pair
    simp only [Live,ceil_translate (pp (P := P)) (A.wp i),slot_translate (pp (P := P))]
    constructor <;> rintro ⟨x,y,z⟩ <;> exact ⟨by omega,by omega,z⟩

theorem mod_tick {s : ℤ} {t : ℕ} {q : Label n} (live : A.Live s t q) :
    A.Live s ((t:ℤ)+1) (A.advance (phase P t).val q) := by
  let d : ℤ := (t:ℤ)/P
  let u : ℤ := (phase P t).val
  have eq : u+d*P=t := by
    simpa [phase,u,d,Int.natCast_emod,mul_comm] using Int.emod_add_mul_ediv (t:ℤ) P
  have old := (A.translate (s-d*P) u d q).mp (by simpa [eq] using live)
  have new := (A.translate (s-d*P) (u+1) d _).mpr (A.tick old)
  simpa only [sub_add_cancel,show u+1+d*P=(t:ℤ)+1 by omega] using new

theorem mod_reset (t : ℕ) :
    A.Live ((t:ℤ)+1) ((t:ℤ)+1) (A.enter ((phase P t).val+1) ((phase P t).val+1) 0) := by
  let u : ℤ := (phase P t).val
  let d : ℤ := (t:ℤ)/P
  have eq : u+d*P=t := by
    simpa [phase,u,d,Int.natCast_emod,mul_comm] using Int.emod_add_mul_ediv (t:ℤ) P
  simpa only [show u+1+d*P=(t:ℤ)+1 by omega] using
    (A.translate (u+1) (u+1) d _).mpr (A.reset_live (u+1))

theorem accuracy {s t : ℤ} {i : Fin n} {c : Slot} (h : A.Live s t (some (i,c))) :
    (A.p i : ℤ) ≤ t-s ∧ t-s < A.p i+2*(A.w i : ℤ) := by
  have := (ceil_spec (pp (P := P)) (A.wp i) s).2.1
  obtain ⟨lo,hi,_⟩ := h
  omega

end Rows
end PeriodicMesh

namespace PeriodicMesh

def slack (U x : ℕ) := x/U+1

private theorem slack_mono (U : ℕ) : Monotone (slack U) :=
  fun _ _ h => Nat.succ_le_succ (Nat.div_le_div_right h)

private theorem slack_pos (U x : ℕ) : 1 ≤ slack U x := Nat.succ_pos _

def rows (U P n : ℕ) [NeZero P] : Rows P n where
  p := AgeLadder.row (slack U) P.log2
  w := fun i => AgeLadder.width (slack U) P.log2 (AgeLadder.row (slack U) P.log2 i)
  start := rfl
  positive := (AgeLadder.build (slack_mono U) (slack_pos U) P.log2 n).positive
  next := fun _ => rfl
  nested := (AgeLadder.build (slack_mono U) (slack_pos U) P.log2 n).nested
  cap i := (Nat.le_of_dvd (Nat.two_pow_pos _) ((AgeLadder.build (slack_mono U)
    (slack_pos U) P.log2 n).period i)).trans (Nat.log2_self_le (NeZero.ne P))

def rowCount (U P H : ℕ) := 4*U*(H.log2+2+2*(H/P+1))

theorem coverage (U P H : ℕ) [NeZero P] (hu : 0 < U) :
    H ≤ (rows U P (rowCount U P H)).p (rowCount U P H) := by
  let p := AgeLadder.row (slack U) P.log2
  let Q := 2^P.log2
  have mono : Monotone p := monotone_nat_of_le_succ (fun i =>
    show p i ≤ p i + AgeLadder.width (slack U) P.log2 (p i) from Nat.le_add_right ..)
  have block (i j : ℕ) : p i+j*min Q (p i/U+2) ≤ p (i+4*j) := by
    induction j with
    | zero => simp
    | succ j ih =>
      have f := AgeLadder.four_steps (slack_mono U) (slack_pos U) P.log2 (i+4*j)
      change p (i+4*j)+min Q (p (i+4*j)/U+2) ≤ p (i+4*j+4) at f
      have le : min Q (p i/U+2) ≤ min Q (p (i+4*j)/U+2) := min_le_min_left Q (Nat.add_le_add_right
        (Nat.div_le_div_right (mono (Nat.le_add_right i (4*j)))) 2)
      rw [Nat.succ_mul,Nat.mul_succ 4,← Nat.add_assoc i]
      omega
  have gain (i : ℕ) : p i + min Q (p i+1) ≤ p (i+4*U) := by
    apply le_trans _ (block i U)
    apply Nat.add_le_add_left
    by_cases sat : Q ≤ p i/U+2
    · rw [min_eq_left sat]
      exact (min_le_left ..).trans (Nat.le_mul_of_pos_left _ hu)
    · rw [min_eq_right (by omega : p i/U+2 ≤ Q)]
      have div := Nat.mod_add_div (p i) U
      have rem := Nat.mod_lt (p i) hu
      rw [Nat.mul_add]; omega
  have power (j : ℕ) : min Q (2^j) ≤ p (4*U*(j+1)) := by
    induction j with
    | zero => have := gain 0; simpa [p,AgeLadder.row] using this
    | succ j ih =>
      have f := gain (4*U*(j+1))
      rw [Nat.mul_succ (4*U) (j+1)]
      rw [pow_succ]
      omega
  let I := 4*U*(H.log2+2)
  have first : min Q H ≤ p I := (min_le_min_left Q (Nat.lt_log2_self (n := H)).le).trans
    (power (H.log2+1))
  let j := 2*(H/P+1)
  have eq : rowCount U P H = I+4*U*j := by simp [rowCount,I,j,Nat.mul_add]
  change H ≤ p _
  rw [eq]
  by_cases done : H ≤ p I
  · exact done.trans (mono (Nat.le_add_right ..))
  · have big : Q ≤ p I := by omega
    have add (d : ℕ) : p I+d*Q ≤ p (I+4*U*d) := by
      induction d with
      | zero => simp
      | succ d ih =>
        have f := gain (I+4*U*d)
        rw [min_eq_left (by omega : Q ≤ p (I+4*U*d)+1)] at f
        rw [Nat.succ_mul,Nat.mul_succ (4*U),← Nat.add_assoc I]
        omega
    have q : P ≤ Q*2 := by simpa [Q,pow_succ] using (Nat.lt_log2_self (n := P)).le
    have rem := Nat.mod_lt H (Nat.pos_of_ne_zero (NeZero.ne P))
    have div := Nat.mod_add_div H P
    have le := Nat.mul_le_mul_left (H/P+1) q
    have total : H ≤ j*Q := by
      dsimp only [j]
      nlinarith [Nat.mul_comm P (H/P)]
    exact total.trans ((Nat.le_add_left ..).trans (add j))

theorem budget (U P n : ℕ) [NeZero P] (i : Fin n) :
    (rows U P n).p i+2*(rows U P n).w i-1 ≤ (rows U P n).p i+(rows U P n).p i/U+1 :=
  (AgeLadder.width_budget (slack_pos U) P.log2 _).trans (by simp [rows,slack,Nat.add_assoc])
end PeriodicMesh

/-! ## From a boundary age to a scalar predictor

The fixed buffer is recent-first in memory and chronological at evaluation. A switch
at the delayed boundary resets the age. Both the mass of ones and its complement
obey the same enclosure after reflecting the buffered commands.
-/

def mass (b : Bool) (x : ℝ) := if b then x else 1-x

theorem mass_unit {x : ℝ} (hx : x ∈ Set.Icc 0 1) (b : Bool) :
    mass b x ∈ Set.Icc 0 1 := by
  cases b <;> simp [mass] <;> constructor <;> linarith [hx.1,hx.2]

theorem mass_step (b : Bool) (z x : ℝ) :
    mass b (update z x b) = z*mass b x+(1-z) ∧
    mass (!b) (update z x b) = z*mass (!b) x := by
  cases b <;> simp [mass,update,bit] <;> ring

theorem mass_rcEval (b : Bool) (z : ℝ) (w : List Bool) (x : ℝ) :
    mass b (rcEval z w+z^w.length*x) =
    rcEval z (w.map (fun u => decide (u=b)))+z^w.length*mass b x := by
  induction w using List.reverseRecOn generalizing x with
  | nil => simp
  | append_singleton w u ih =>
    have fold : rcEval z (w++[u])+z^(w++[u]).length*x =
        update z (rcEval z w+z^w.length*x) u := by simp [pow_succ,update]; ring
    rw [fold]
    simp only [List.map_append,List.map_cons,List.map_nil,rcEval_snoc,
      List.length_append,List.length_singleton,pow_succ]
    by_cases eq : u=b
    · subst u
      rw [(mass_step b ..).1,ih]
      simp [update,bit]; ring
    · have neq : b=(!u) := by cases b <;> cases u <;> simp_all
      rw [neq,(mass_step u ..).2,← neq,ih]
      simp [update,bit,eq]; ring

/-- The boundary remembers the most recent symbol and the age since its last switch. -/
abbrev Memory (B n : ℕ) := (Fin (B+1) → Bool) × Bool × PeriodicMesh.Label n

def buffer {B : ℕ} (f : Fin (B+1) → Bool) := (List.ofFn f).reverse

def push {B : ℕ} (u : Bool) (f : Fin (B+1) → Bool) : Fin (B+1) → Bool :=
  Fin.cons u (fun i => f i.castSucc)

theorem shift_buffer {B : ℕ} (f : Fin (B+1) → Bool) (u : Bool) :
    buffer f++[u] = f (Fin.last B) :: buffer (push u f) := by
  unfold buffer push
  rw [List.ofFn_cons,List.ofFn_succ_last (f := f)]
  simp

def memStep {B n P : ℕ} (R : PeriodicMesh.Rows P n) (p : Fin P)
    (s : Memory B n) (u : Bool) : Memory B n :=
  let b := s.1 (Fin.last B)
  (push u s.1,b,if b=s.2.1 then R.advance p.val s.2.2 else R.enter ((p:ℤ)+1) ((p:ℤ)+1) 0)

def initial (B n : ℕ) : Memory B n := (fun _ => false,false,none)

def encoder {B n P : ℕ} (R : PeriodicMesh.Rows P n) : Periodic P (Memory B n) Bool Unit :=
  ⟨initial B n,memStep R,fun _ _ => ()⟩

def memRun {B n P : ℕ} [NeZero P] (R : PeriodicMesh.Rows P n) (w : List Bool) :
    Memory B n := run (encoder R) (phase P) 0 (initial B n) w

def Past {P n : ℕ} (R : PeriodicMesh.Rows P n) (q : PeriodicMesh.Label n) (t : ℕ) (z v : ℝ) : Prop :=
  (q=none ∧ v=0) ∨ ∃ d : ℕ, R.Live ((t:ℤ)-d) t q ∧
    (1-z)*z^(d+1) ≤ v ∧ v ≤ z^(d+1)

private theorem past_tick {P n : ℕ} [NeZero P] {R : PeriodicMesh.Rows P n}
    {q : PeriodicMesh.Label n} {t : ℕ} {z v : ℝ} (hz : 0 ≤ z) (valid : Past R q t z v) :
    Past R (R.advance (phase P t).val q) (t+1) z (z*v) := by
  rcases valid with ⟨rfl,rfl⟩ | ⟨d,live,lo,hi⟩
  · exact Or.inl ⟨rfl,mul_zero _⟩
  · refine Or.inr ⟨d+1,?_,?_,?_⟩
    · simpa using R.mod_tick live
    · rw [pow_succ z (d+1)]
      nlinarith [mul_le_mul_of_nonneg_left lo hz]
    · rw [pow_succ z (d+1),mul_comm]
      exact mul_le_mul_of_nonneg_right hi hz

def Represents {B n P : ℕ} (R : PeriodicMesh.Rows P n) (w : List Bool) (s : Memory B n)
    (z : ℝ) := ∃ x ∈ Set.Icc (0:ℝ) 1,
  rcEval z w = rcEval z (buffer s.1)+z^(B+1)*x ∧
  1-z ≤ mass s.2.1 x ∧ Past R s.2.2 w.length z (mass (!s.2.1) x)

theorem memRun_snoc {B n P : ℕ} [NeZero P] (R : PeriodicMesh.Rows P n) (w : List Bool)
    (u : Bool) : memRun (B := B) R (w++[u]) = memStep R (phase P w.length) (memRun R w) u := by
  simp [memRun,run_append,run,encoder]

theorem represents {B n P : ℕ} [NeZero P] (R : PeriodicMesh.Rows P n) (w : List Bool)
    {z : ℝ} (hz : z ∈ Set.Icc 0 1) : Represents R w (memRun (B := B) R w) z := by
  induction w using List.reverseRecOn with
  | nil =>
    refine ⟨0,by simp,?_,?_,Or.inl ⟨rfl,rfl⟩⟩
    · simp [memRun,run,initial,buffer,List.ofFn_const,update,bit]
    · change 1-z ≤ 1-0; linarith [hz.1]
  | append_singleton w u ih =>
    let s := memRun (B := B) R w
    let b := s.1 (Fin.last B)
    obtain ⟨x,hx,eval,last,older⟩ := ih
    change rcEval z w = rcEval z (buffer s.1) + z^(B+1)*x at eval
    change 1-z ≤ mass s.2.1 x at last
    change Past R s.2.2 w.length z (mass (!s.2.1) x) at older
    rw [memRun_snoc]
    have mx := mass_unit hx b
    have zpos := hz.1
    have next : update z x b ∈ Set.Icc (0:ℝ) 1 := by
      have lo := mul_nonneg zpos hx.1
      have hi := mul_le_mul_of_nonneg_left hx.2 zpos
      cases b <;> simp [update,bit] <;> constructor <;> linarith [hz.2]
    refine ⟨update z x b,next,?_,?_,?_⟩
    · have e1 := congrArg (rcEval z) (shift_buffer s.1 u)
      have len : (buffer (push u s.1)).length=B+1 := by simp [buffer]
      change rcEval z (w++[u]) = rcEval z (buffer (push u s.1))+z^(B+1)*update z x b
      change rcEval z (buffer s.1++[u]) = rcEval z ([b]++buffer (push u s.1)) at e1
      rw [rcEval_append z [b],len] at e1
      rw [rcEval_snoc] at e1
      rw [rcEval_snoc,eval]
      change update z (rcEval z (buffer s.1)) u =
        rcEval z (buffer (push u s.1))+z^(B+1)*update z 0 b at e1
      unfold update at *
      nlinarith
    · change 1-z ≤ mass b (update z x b)
      rw [(mass_step b ..).1]
      linarith [mul_nonneg zpos mx.1]
    · change Past R (if b=s.2.1 then _ else _) (w++[u]).length z (mass (!b) (update z x b))
      rw [(mass_step b ..).2,List.length_append,List.length_singleton]
      split
      next eq => rw [eq]; exact past_tick zpos older
      next neq =>
        have flip : (!b)=s.2.1 := by
          exact (show ∀ a c : Bool, a ≠ c → (!a)=c by decide) b s.2.1 neq
        refine Or.inr ⟨0,by simpa using R.mod_reset w.length,?_,?_⟩
        · rw [flip]
          simp only [zero_add,pow_one]
          nlinarith [mul_le_mul_of_nonneg_left last zpos]
        · simpa using mul_le_mul_of_nonneg_left (mass_unit hx (!b)).2 zpos

private theorem interior_cap {l r s h : ℝ} (hl : 0 < l) (lr : l < r) (rh : r < h)
    (ls : l < s) (sh : s < h) (hh : h < 1) {k : ℕ} (pk : Peak l h k) :
    ∃ d, d < h^k-l^k ∧ ∀ x y : ℝ, l ≤ x → x ≤ y → y ≤ h → (r ≤ x ∨ y ≤ s) →
      ∀ t : ℕ, y^t-x^t ≤ d := by
  obtain ⟨i,hi,capI⟩ := peak (hl.trans lr) rh hh
  obtain ⟨j,hj,capJ⟩ := peak hl ls (sh.trans hh)
  refine ⟨max (h^i-r^i) (s^j-l^j),max_lt ?_ ?_,?_⟩
  · linarith [pk.2 i,pow_lt_pow_left₀ lr hl.le (by omega : i ≠ 0)]
  · linarith [pk.2 j,pow_lt_pow_left₀ sh (hl.trans ls).le (by omega : j ≠ 0)]
  · intro x y lx xy yh inner t
    rcases inner with rx | ys
    · apply le_trans _ (le_max_left ..)
      linarith [capI t,pow_le_pow_left₀ (hl.trans lr).le rx t,
        pow_le_pow_left₀ (hl.le.trans (lx.trans xy)) yh t]
    · apply le_trans _ (le_max_right ..)
      linarith [capJ t,pow_le_pow_left₀ hl.le lx t,pow_le_pow_left₀ (hl.le.trans (lx.trans xy)) ys t]

/-- Flipping a disagreeing bit increases the ordered endpoint difference by this amount. -/
def flipGain (a b : ℝ) (u : Bool) (j : ℕ) :=
  if u then tap a j-tap b j else tap b j-tap a j

def Noncritical (l h : ℝ) (J : ℕ) (u : Fin J → Bool) :=
  (∃ i, 0 < flipGain l h (u i) i) ∧ ∃ i, 0 < flipGain h l (u i) i

private theorem flip_voltage (a : ℝ) (u : ℕ → Bool) {j n : ℕ} (hj : j < n) :
    voltage a n (Function.update u j (!u j))-voltage a n u =
      if u j then -tap a j else tap a j := by
  unfold voltage
  rw [← Finset.sum_sub_distrib,Finset.sum_eq_single j]
  · cases u j <;> simp
  · intro i _ ne
    simp [Function.update_of_ne ne]
  · simp [hj]

private theorem parameter_change {a b h : ℝ} (ap : 0 < a) (ab : a ≤ b) (bh : b ≤ h)
    (hh : h < 1) (n : ℕ) (u : ℕ → Bool) :
    |voltage b n u-voltage a n u| ≤ (b-a)/(1-h) := by
  let d := (b-a)/(1-h)
  have dp : 0 ≤ d := div_nonneg (sub_nonneg.mpr ab) (sub_nonneg.mpr hh.le)
  have den : d*(1-h)=b-a := div_mul_cancel₀ _ (sub_ne_zero.mpr hh.ne')
  apply pair_bound ap le_rfl ab le_rfl (bh.trans_lt hh) _ n u
  intro j
  change b^j-a^j ≤ d
  induction j with
  | zero => simpa using dp
  | succ j ih =>
    rw [pow_succ,pow_succ]
    have left := mul_le_mul_of_nonneg_left ih (ap.le.trans ab)
    have right := mul_le_mul_of_nonneg_left (pow_le_one₀ ap.le (ab.trans (bh.trans hh.le)) (n := j))
      (sub_nonneg.mpr ab)
    nlinarith [mul_le_mul_of_nonneg_right bh dp]

/-- Strict cylinder margin, with ties permitted at any zero-gain tap. -/
theorem cylinder_margin {l h : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1) {k : ℕ}
    (pk : Peak l h k) {J : ℕ} (u : Fin J → Bool) (bad : Noncritical l h J u) :
    ∃ γ > 0, ∀ (w : List Bool), J ≤ w.length → (∀ i : Fin J, recentFirst w i=u i) →
      ∀ a ∈ Set.Icc l h, ∀ b ∈ Set.Icc l h, |rcEval b w-rcEval a w| ≤ h^k-l^k-γ := by
  obtain ⟨⟨i,bi⟩,⟨j,bj⟩⟩ := bad
  let g := min (flipGain l h (u i) i) (flipGain h l (u j) j)
  have gp : 0 < g := lt_min bi bj
  let η := min ((h-l)/3) ((1-h)*g/8)
  have ep : 0 < η := lt_min (by linarith) (by positivity)
  have len : η ≤ (h-l)/3 := min_le_left ..
  have perturb : η/(1-h) ≤ g/8 := (div_le_iff₀ (sub_pos.mpr hh)).mpr (by
    have := min_le_right ((h-l)/3) ((1-h)*g/8)
    dsimp only [η]; linarith)
  obtain ⟨d,strict,inner⟩ := interior_cap hl (show l < l+η by linarith)
    (show l+η < h by linarith) (show l < h-η by linarith) (show h-η < h by linarith) hh pk
  let γ := min (h^k-l^k-d) (g/2)
  have far : γ ≤ h^k-l^k-d := min_le_left ..
  have near : γ ≤ g/2 := min_le_right ..
  refine ⟨γ,lt_min (by linarith) (by positivity),?_⟩
  intro w size bits
  let v := recentFirst w
  have endpoint (a b : ℝ) (idx : Fin J)
      (cap : ∀ y, |voltage b w.length y-voltage a w.length y| ≤ h^k-l^k) :
      voltage b w.length v-voltage a w.length v+flipGain a b (u idx) idx ≤ h^k-l^k := by
    have hi := idx.isLt.trans_le size
    have cb := (abs_le.mp (cap (Function.update v idx.val (!v idx.val)))).2
    have a1 := flip_voltage a v hi
    have b1 := flip_voltage b v hi
    rw [← bits idx]
    change voltage b w.length v-voltage a w.length v+flipGain a b (v idx) idx ≤ _
    cases eq : v idx <;> simp [eq,flipGain] at cb a1 b1 ⊢ <;> linarith
  have plus := endpoint l h i (pair_bound hl le_rfl lh.le le_rfl hh pk.2 _)
  have minus := endpoint h l j (fun y => by
    rw [abs_sub_comm]
    exact pair_bound hl le_rfl lh.le le_rfl hh pk.2 _ y)
  have g1 : g ≤ flipGain l h (u i) i := min_le_left ..
  have g2 : g ≤ flipGain h l (u j) j := min_le_right ..
  have ordered (a b : ℝ) (la : l ≤ a) (ab : a ≤ b) (bh : b ≤ h) :
      |voltage b w.length v-voltage a w.length v| ≤ h^k-l^k-γ := by
    by_cases inside : l+η ≤ a ∨ b ≤ h-η
    · exact (pair_bound (hl.trans_le la) le_rfl ab le_rfl (bh.trans_lt hh)
        (inner _ _ la ab bh inside) w.length v).trans (by linarith)
    · push Not at inside
      have x := (parameter_change hl la (ab.trans bh) hh w.length v).trans
        ((div_le_div_of_nonneg_right (show a-l ≤ η by linarith [inside.1]) (sub_nonneg.mpr hh.le)).trans perturb)
      have y := (parameter_change (hl.trans_le (la.trans ab)) bh le_rfl hh w.length v).trans
        ((div_le_div_of_nonneg_right (show h-b ≤ η by linarith [inside.2]) (sub_nonneg.mpr hh.le)).trans perturb)
      obtain ⟨x1,x2⟩ := abs_le.mp x
      obtain ⟨y1,y2⟩ := abs_le.mp y
      exact abs_le.mpr ⟨by linarith,by linarith⟩
  intro a ha b hb
  rw [rcEval_voltage,rcEval_voltage]
  rcases le_total a b with ab | ba
  · exact ordered a b ha.1 ab hb.2
  · rw [abs_sub_comm]
    exact ordered b a hb.1 ba ha.2

theorem cylinder_fallback {l h : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1) {k : ℕ}
    (pk : Peak l h k) {J : ℕ} (u : Fin J → Bool) (bad : Noncritical l h J u) :
    ∃ m ≥ J, ∀ (w : List Bool), m ≤ w.length → (∀ i : Fin J, recentFirst w i=u i) →
      ∀ (v v' : List Bool) (a : ℝ), a ∈ Set.Icc l h → ∀ b ∈ Set.Icc l h,
        rcEval b (v'++w)-rcEval a (v++w) ≤ h^k-l^k := by
  obtain ⟨γ,pos,margin⟩ := cylinder_margin hl lh hh pk u bad
  obtain ⟨N,cut⟩ := Filter.eventually_atTop.mp
    ((tendsto_pow_atTop_nhds_zero_of_lt_one (hl.trans lh).le hh).eventually_lt_const pos)
  refine ⟨max J N,le_max_left ..,?_⟩
  intro w size bits v v' a ha b hb
  have gap := (abs_le.mp (margin w ((le_max_left ..).trans size) bits a ha b hb)).2
  have tail := cut w.length ((le_max_right ..).trans size)
  have ap := hl.le.trans ha.1
  have bp := hl.le.trans hb.1
  have high := mul_le_mul (pow_le_pow_left₀ bp hb.2 w.length)
    (rcEval_bounds ⟨bp,hb.2.trans hh.le⟩ v').2 (rcEval_bounds ⟨bp,hb.2.trans hh.le⟩ v').1
    (pow_nonneg (hl.trans lh).le _)
  simp only [rcEval_append]
  linarith [mul_nonneg (pow_nonneg ap w.length) (rcEval_bounds ⟨ap,ha.2.trans hh.le⟩ v).1]

/-- Constants shared by every precision and period for this device. -/
structure Calibration (l h : ℝ) (k : ℕ) where
  r : ℝ
  s : ℝ
  lr : l < r
  rs : r < s
  sh : s < h
  U : ℕ
  positive : 0 < U
  B : ℕ
  interior : ∀ a b : ℝ, l ≤ a → a ≤ b → b ≤ h → (r ≤ a ∨ b ≤ s) →
    ∀ j : ℕ, b^j-a^j ≤ h^k-l^k-h^(B+1)
  payment : ∀ p : ℕ, r^(B+1+p) ≤ (1-h)*s^(B+1+(p+p/U+2))

theorem calibration_exists {l h : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1)
    {k : ℕ} (pk : Peak l h k) : Nonempty (Calibration l h k) := by
  let r := (2*l+h)/3
  let s := (l+2*h)/3
  have lr : l < r := by dsimp [r]; linarith
  have rs : r < s := by dsimp [r,s]; linarith
  have sh : s < h := by dsimp [s]; linarith
  have rpos := hl.trans lr
  have spos := rpos.trans rs
  obtain ⟨d,gap,cap⟩ := interior_cap hl lr (rs.trans sh) (lr.trans rs) sh hh pk
  let c := r/s
  have cpos : 0 < c := div_pos rpos spos
  have cs : c < 1 := (div_lt_one spos).mpr rs
  have lim := tendsto_pow_atTop_nhds_zero_of_lt_one cpos.le cs
  obtain ⟨u,small⟩ := Filter.eventually_atTop.mp (lim.eventually_lt_const spos)
  let U := u+1
  have uBound : c^U ≤ s := (small U (by dsimp [U]; omega)).le
  obtain ⟨b,hb⟩ := Filter.eventually_atTop.mp (lim.eventually_lt_const
    (show 0 < (1-h)*s^2 by positivity))
  obtain ⟨a,ha⟩ := Filter.eventually_atTop.mp
    ((tendsto_pow_atTop_nhds_zero_of_lt_one (hl.trans lh).le hh).eventually_lt_const
      (sub_pos.mpr gap))
  let B := max a b
  refine ⟨⟨r,s,lr,rs,sh,U,Nat.succ_pos _,B,?_,?_⟩⟩
  · intro x y lx xy yh inner t
    have cut := ha (B+1) (by dsimp [B]; omega)
    linarith [cap x y lx xy yh inner t]
  · intro p
    have exp : c^p ≤ s^(p/U) := calc
      c^p ≤ c^(U*(p/U)) := pow_le_pow_of_le_one cpos.le cs.le (Nat.mul_div_le p U)
      _ = (c^U)^(p/U) := pow_mul ..
      _ ≤ _ := pow_le_pow_left₀ (pow_nonneg cpos.le U) uBound _
    have pay := mul_le_mul (hb (B+1) (by dsimp [B]; omega)).le exp (pow_nonneg cpos.le p)
      (by positivity)
    rw [← pow_add] at pay
    dsimp only [c] at pay
    rw [div_pow,div_le_iff₀ (pow_pos spos _)] at pay
    convert pay using 1; simp only [pow_add]; ring

/-- At the boundary, this interval encloses the mass of the opposite symbol.
It depends on a row and the retention alone. -/
def tailBand {l h : ℝ} {k : ℕ} (C : Calibration l h k) (P n H : ℕ) [NeZero P]
    (q : PeriodicMesh.Label n) (z : ℝ) : ℝ × ℝ :=
  match q with
  | none => (0,z^(H+1))
  | some (i,_) =>
    let p := (PeriodicMesh.rows C.U P n).p i
    ((1-z)*z^(p+p/C.U+2),z^(p+1))

theorem tail_covered {l h : ℝ} {k : ℕ} (C : Calibration l h k) {P n H : ℕ} [NeZero P]
    (cover : H ≤ (PeriodicMesh.rows C.U P n).p n) {q : PeriodicMesh.Label n} {t : ℕ} {z x : ℝ}
    (hz : z ∈ Set.Icc 0 1) (old : Past (PeriodicMesh.rows C.U P n) q t z x) :
    x ∈ Set.Icc (tailBand C P n H q z).1 (tailBand C P n H q z).2 := by
  let R := PeriodicMesh.rows C.U P n
  rcases old with ⟨rfl,rfl⟩ | ⟨d,live,lo,hi⟩
  · exact ⟨le_rfl,pow_nonneg hz.1 _⟩
  · cases q with
    | none =>
      change (t:ℤ)-d+R.p n ≤ t at live
      change H ≤ R.p n at cover
      exact ⟨(mul_nonneg (sub_nonneg.mpr hz.2) (pow_nonneg hz.1 _)).trans lo,
        hi.trans (pow_le_pow_of_le_one hz.1 hz.2 (by omega : H+1 ≤ d+1))⟩
    | some pair =>
      obtain ⟨i,b⟩ := pair
      have bounds := R.accuracy live
      have budget := PeriodicMesh.budget C.U P n i
      change R.p i+2*R.w i-1 ≤ R.p i+R.p i/C.U+1 at budget
      have a : R.p i ≤ d := by omega
      have b : d+1 ≤ R.p i+R.p i/C.U+2 := by omega
      exact ⟨(mul_le_mul_of_nonneg_left (pow_le_pow_of_le_one hz.1 hz.2 b)
        (sub_nonneg.mpr hz.2)).trans lo,hi.trans (pow_le_pow_of_le_one hz.1 hz.2
          (Nat.succ_le_succ a))⟩

private theorem ordered_mass {l h : ℝ} {k : ℕ} (C : Calibration l h k) (hl : 0 < l)
    (hh : h < 1) {H P n : ℕ} [NeZero P] {δ : ℝ} (cut : C.r^H ≤ δ)
    {q : PeriodicMesh.Label n} {b sym : Bool} {a z x y : ℝ}
    (ha : a ∈ Set.Icc l C.r) (hz : z ∈ Set.Icc C.s h)
    (hx : x ∈ Set.Icc 0 1) (hy : y ∈ Set.Icc 0 1) (latest : 1-z ≤ mass b y)
    (high : mass (!b) x ≤ (tailBand C P n H q a).2)
    (low : (tailBand C P n H q z).1 ≤ mass (!b) y) :
    a^(C.B+1)*mass sym x - z^(C.B+1)*mass sym y ≤ δ := by
  let B := C.B+1
  have ap := hl.le.trans ha.1
  have rp := hl.trans C.lr
  have sp := rp.trans C.rs
  have zp := sp.le.trans hz.1
  have r1 := C.rs.trans (C.sh.trans hh)
  have s1 := C.sh.trans hh
  have d0 := (pow_nonneg rp.le H).trans cut
  have zpos := pow_nonneg zp B
  have apos := pow_nonneg ap B
  change a^B*_ - z^B*_ ≤ δ
  by_cases eq : sym=b
  · subst sym
    have lhs := mul_le_mul (pow_le_pow_left₀ ap ha.2 B) (mass_unit hx b).2
      (mass_unit hx b).1 (pow_nonneg rp.le B)
    have rhs := mul_le_mul (pow_le_pow_left₀ sp.le hz.1 B)
      ((sub_le_sub_left hz.2 1).trans latest) (sub_nonneg.mpr hh.le) zpos
    have payment := C.payment 0
    simp only [Nat.zero_div,Nat.add_zero,Nat.zero_add] at payment
    have cheap := pow_le_pow_of_le_one sp.le s1.le (show B ≤ B+2 by omega)
    have bound : C.r^B ≤ (1-h)*C.s^B :=
      payment.trans (mul_le_mul_of_nonneg_left cheap (sub_nonneg.mpr hh.le))
    linarith
  · have flip : sym=(!b) := (show ∀ f g : Bool, f ≠ g → f=(!g) by decide) _ _ eq
    subst sym
    cases q with
    | none =>
      change mass (!b) x ≤ a^(H+1) at high
      have ub := mul_le_mul_of_nonneg_left high apos
      rw [← pow_add] at ub
      have val := (pow_le_pow_left₀ ap ha.2 (B+(H+1))).trans
        (pow_le_pow_of_le_one rp.le r1.le (show H ≤ B+(H+1) by omega))
      linarith [mul_nonneg zpos (mass_unit hy (!b)).1]
    | some pair =>
      obtain ⟨row,slot⟩ := pair
      let p := (PeriodicMesh.rows C.U P n).p row
      change mass (!b) x ≤ a^(p+1) at high
      change (1-z)*z^(p+p/C.U+2) ≤ mass (!b) y at low
      have small := (pow_le_pow_left₀ ap ha.2 (B+(p+1))).trans
        (pow_le_pow_of_le_one rp.le r1.le (show B+p ≤ B+(p+1) by omega))
      have big := pow_le_pow_left₀ sp.le hz.1 (B+(p+p/C.U+2))
      have lower := mul_le_mul_of_nonneg_left low zpos
      have lower' : (1-h)*z^(B+(p+p/C.U+2)) ≤ z^B*mass (!b) y := by
        rw [pow_add]
        nlinarith [mul_le_mul_of_nonneg_right (sub_le_sub_left hz.2 1)
          (mul_nonneg zpos (pow_nonneg zp (p+p/C.U+2)))]
      have upper := mul_le_mul_of_nonneg_left high apos
      rw [← pow_add] at upper
      have chain := upper.trans (small.trans ((C.payment p).trans
        ((mul_le_mul_of_nonneg_left big (sub_nonneg.mpr hh.le)).trans lower')))
      linarith

def Allowed {l h : ℝ} {k : ℕ} (C : Calibration l h k) (P n H : ℕ) [NeZero P]
    (s : Memory C.B n) (z x : ℝ) : Prop :=
  x ∈ Set.Icc 0 1 ∧ 1-z ≤ mass s.2.1 x ∧
    mass (!s.2.1) x ∈ Set.Icc (tailBand C P n H s.2.2 z).1 (tailBand C P n H s.2.2 z).2

/-- The greatest boundary value compatible with the row's two tail bounds. -/
def maxTail {l h : ℝ} {k : ℕ} (C : Calibration l h k) (P n H : ℕ) [NeZero P]
    (s : Memory C.B n) (z : ℝ) :=
  let band := tailBand C P n H s.2.2 z
  if s.2.1 then 1-band.1 else band.2

theorem maxTail_spec {l h : ℝ} {k : ℕ} (C : Calibration l h k) (P n H : ℕ) [NeZero P]
    (s : Memory C.B n) {z : ℝ} (hz : z ∈ Set.Icc 0 1) :
    Allowed C P n H s z (maxTail C P n H s z) ∧
    ∀ x, Allowed C P n H s z x → x ≤ maxTail C P n H s z := by
  let band := tailBand C P n H s.2.2 z
  have bounds : 0 ≤ band.1 ∧ band.1 ≤ band.2 ∧ band.2 ≤ z := by
    cases eq : s.2.2 with
    | none =>
      simp only [band,eq,tailBand]
      refine ⟨le_rfl,pow_nonneg hz.1 _,?_⟩
      simpa using pow_le_pow_of_le_one hz.1 hz.2 (show 1 ≤ H+1 by omega)
    | some pair =>
      obtain ⟨i,b⟩ := pair
      let p := (PeriodicMesh.rows C.U P n).p i
      simp only [band,eq,tailBand]
      refine ⟨mul_nonneg (sub_nonneg.mpr hz.2) (pow_nonneg hz.1 _),?_,?_⟩
      · apply (mul_le_mul (show 1-z ≤ 1 by linarith [hz.1])
          (pow_le_pow_of_le_one hz.1 hz.2 (show p+1 ≤ p+p/C.U+2 by have := Nat.zero_le (p/C.U); omega))
          (pow_nonneg hz.1 _) zero_le_one).trans
        rw [one_mul]
      · simpa using pow_le_pow_of_le_one hz.1 hz.2 (show 1 ≤ p+1 by omega)
  obtain ⟨lo,mid,hi⟩ := bounds
  dsimp only [band] at lo mid hi
  cases b : s.2.1 <;> simp only [maxTail,Allowed,b,Bool.not_false,Bool.not_true,ite_true,
    Bool.false_eq_true,ite_false,mass,Set.mem_Icc] <;> constructor
  all_goals first | (intro x hx; obtain ⟨_,_,a,b⟩ := hx; linarith) |
    (refine ⟨⟨?_,?_⟩,?_,?_,?_⟩ <;> linarith [hz.2])

private theorem ordered_voltage {l h δ : ℝ} (hl : 0 < l) (hh : h < 1) {k : ℕ}
    (pk : Peak l h k) (C : Calibration l h k) {H P n : ℕ} [NeZero P] (cut : C.r^H ≤ δ)
    (s : Memory C.B n) (sym : Bool) {a z x y : ℝ}
    (ha : a ∈ Set.Icc l h) (hz : z ∈ Set.Icc l h) (az : a ≤ z)
    (va : Allowed C P n H s a x) (wz : Allowed C P n H s z y) :
    mass sym (rcEval a (buffer s.1)+a^(C.B+1)*x)-
    mass sym (rcEval z (buffer s.1)+z^(C.B+1)*y) ≤ h^k-l^k+δ := by
  obtain ⟨hx,_,ox⟩ := va
  obtain ⟨hy,ly,oy⟩ := wz
  let f := buffer s.1
  let g := f.map (fun u => decide (u=sym))
  have len : f.length=C.B+1 := by simp [f,buffer]
  have mx := mass_rcEval sym a f x
  have my := mass_rcEval sym z f y
  rw [len] at mx my
  change mass sym (rcEval a f + _) - mass sym (rcEval z f + _) ≤ _
  rw [mx,my]
  change rcEval a g+a^(C.B+1)*mass sym x-(rcEval z g+z^(C.B+1)*mass sym y) ≤ _
  have ap := hl.trans_le ha.1
  have zp := hl.trans_le hz.1
  have d0 := (pow_nonneg (hl.trans C.lr).le H).trans cut
  by_cases far : C.r ≤ a ∨ z ≤ C.s
  · have pair := (abs_le.mp (RC.pair_bound ap le_rfl az le_rfl (hz.2.trans_lt hh)
      (C.interior a z ha.1 az hz.2 far) g.length (recentFirst g))).1
    rw [← rcEval_voltage,← rcEval_voltage] at pair
    have u := mul_le_mul (pow_le_pow_left₀ ap.le ha.2 (C.B+1)) (mass_unit hx sym).2
      (mass_unit hx sym).1 (pow_nonneg (ap.le.trans ha.2) _)
    linarith [mul_nonneg (pow_nonneg zp.le (C.B+1)) (mass_unit hy sym).1]
  · push Not at far
    have pair := (abs_le.mp (RC.pair_bound hl ha.1 az hz.2 hh pk.2 g.length (recentFirst g))).1
    rw [← rcEval_voltage,← rcEval_voltage] at pair
    have m := ordered_mass C hl hh cut (sym := sym) ⟨ha.1,far.1.le⟩ ⟨far.2.le,hz.2⟩
      hx hy ly ox.2 oy.1
    linarith

theorem envelope_width {l h δ : ℝ} (hl : 0 < l) (hh : h < 1) {k : ℕ} (pk : Peak l h k)
    (C : Calibration l h k) {H P n : ℕ} [NeZero P] (cut : C.r^H ≤ δ) (s : Memory C.B n)
    {a z x y : ℝ} (ha : a ∈ Set.Icc l h) (hz : z ∈ Set.Icc l h)
    (ax : Allowed C P n H s a x) (zy : Allowed C P n H s z y) :
    (rcEval a (buffer s.1)+a^(C.B+1)*x)-(rcEval z (buffer s.1)+z^(C.B+1)*y) ≤ h^k-l^k+δ := by
  rcases le_total a z with az | za
  · exact ordered_voltage hl hh pk C cut s true ha hz az ax zy
  · have back := ordered_voltage hl hh pk C cut s false hz ha za zy ax
    simp only [mass,Bool.false_eq_true,ite_false] at back
    linarith

/-- For each label optimize one explicit polynomial over the closed retention interval. -/
def upperCurve {l h : ℝ} {k : ℕ} (C : Calibration l h k) (P n H : ℕ) [NeZero P]
    (s : Memory C.B n) (z : ℝ) :=
  rcEval z (buffer s.1)+z^(C.B+1)*maxTail C P n H s z

noncomputable def predictor {l h : ℝ} {k : ℕ} (C : Calibration l h k) (P H : ℕ)
    [NeZero P] (δ : ℝ) : Periodic P (Memory C.B (PeriodicMesh.rowCount C.U P H)) Bool ℝ :=
  let R := PeriodicMesh.rows C.U P (PeriodicMesh.rowCount C.U P H)
  ⟨initial _ _,memStep R,fun _ s => sSup (upperCurve C P _ H s '' Set.Icc l h)-((h^k-l^k)/2+δ)⟩

private theorem same_run {S U Y Z C : Type} (A : Machine C S U Y) (B : Machine C S U Z)
    (eq : A.step=B.step) (clock : ℕ → C) (w : List U) (t : ℕ) (s : S) :
    run A clock t s w=run B clock t s w := by
  induction w generalizing t s with
  | nil => rfl
  | cons u w ih => simp only [run,eq,ih]

theorem predictor_safe {l h δ : ℝ} (hl : 0 < l) (hh : h < 1) {k : ℕ} (pk : Peak l h k)
    (C : Calibration l h k) (P H : ℕ) [NeZero P] (cut : C.r^H ≤ δ) :
    PerOK l h ((h^k-l^k)/2+δ) (predictor C P H δ) := by
  let R := PeriodicMesh.rows C.U P (PeriodicMesh.rowCount C.U P H)
  intro w a ha
  let s := memRun (B := C.B) R w
  let V := upperCurve C P _ H s '' Set.Icc l h
  have rep := represents (B := C.B) R w (z := a) ⟨hl.le.trans ha.1,ha.2.trans hh.le⟩
  obtain ⟨x,hx,eval,latest,old⟩ := rep
  change rcEval a w=rcEval a (buffer s.1)+a^(C.B+1)*x at eval
  have ax : Allowed C P _ H s a x := ⟨hx,latest,tail_covered C (PeriodicMesh.coverage C.U P H C.positive)
    ⟨hl.le.trans ha.1,ha.2.trans hh.le⟩ old⟩
  have mem : upperCurve C P _ H s a ∈ V := ⟨a,ha,rfl⟩
  have ub : ∀ y ∈ V, y ≤ rcEval a w + (h^k-l^k+δ) := by
    rintro _ ⟨z,hz,rfl⟩
    have bound := envelope_width hl hh pk C cut s hz ha
      (maxTail_spec C P _ H s ⟨hl.le.trans hz.1,hz.2.trans hh.le⟩).1 ax
    dsimp only [upperCurve]; linarith
  have upper := csSup_le ⟨_,mem⟩ ub
  have lower : rcEval a w ≤ sSup V := by
    apply le_trans _ (le_csSup ⟨_,ub⟩ mem)
    rw [eval]
    apply add_le_add_right
    exact mul_le_mul_of_nonneg_left ((maxTail_spec C P _ H s ⟨hl.le.trans ha.1,ha.2.trans hh.le⟩).2 x ax)
      (pow_nonneg (hl.le.trans ha.1) _)
  have runeq := same_run (predictor C P H δ) (encoder (B := C.B) R) rfl (phase P) w 0 (initial _ _)
  unfold output
  change |rcEval a w-(predictor C P H δ).read _ (run _ _ 0 (initial _ _) w)| ≤ _
  rw [runeq]
  change |rcEval a w-(sSup V-((h^k-l^k)/2+δ))| ≤ _
  have := (pow_nonneg (hl.trans C.lr).le H).trans cut
  exact abs_le.mpr ⟨by linarith,by linarith⟩

theorem memory_card (B n : ℕ) : Fintype.card (Memory B n) = 2^(B+1)*2*(6*n+1) := by
  simp [Memory,PeriodicMesh.Label,PeriodicMesh.Slot]
  ring

/-- The same two device constants work for every period, including prime periods. -/
theorem periodic_upper {l h : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1)
    {k : ℕ} (pk : Peak l h k) :
    ∃ (r : ℝ) (c : ℕ), l < r ∧ r < h ∧ ∀ (P H : ℕ) [NeZero P] (δ : ℝ), r^H ≤ δ →
      ∃ (S : Type) (_ : Fintype S) (A : Periodic P S Bool ℝ),
        PerOK l h ((h^k-l^k)/2+δ) A ∧ Fintype.card S ≤ c*(H/P+H.log2+1) := by
  obtain ⟨C⟩ := calibration_exists hl lh hh pk
  refine ⟨C.r,2^(C.B+1)*2*(96*C.U+1),C.lr,C.rs.trans C.sh,?_⟩
  intro P H inst δ cut
  refine ⟨_,inferInstance,predictor C P H δ,predictor_safe hl hh pk C P H cut,?_⟩
  rw [memory_card,Nat.mul_assoc (2^(C.B+1)*2)]
  apply Nat.mul_le_mul_left
  dsimp only [PeriodicMesh.rowCount]
  nlinarith only [Nat.zero_le (C.U*(H/P)),Nat.zero_le (C.U*H.log2),
    Nat.zero_le (H/P),Nat.zero_le H.log2]

/-! ## State counts in logarithmic precision units -/

noncomputable def M (δ : ℝ) := max 1 ⌈-Real.log δ⌉₊
noncomputable def L (δ : ℝ) := (M δ).log2+1

theorem M_pos (δ : ℝ) : 0 < M δ := lt_of_lt_of_le Nat.zero_lt_one (le_max_left ..)

theorem log2_dilate (m : ℕ) (hm : m ≠ 0) (d : ℕ) : (2^d*m).log2=m.log2+d := by
  induction d with
  | zero => simp
  | succ d ih =>
    rw [pow_succ',Nat.mul_assoc,Nat.log2_two_mul (Nat.mul_ne_zero (Nat.two_pow_pos _).ne' hm),ih]
    omega

private theorem geometric_cutoff {r : ℝ} (rp : 0 < r) (rh : r < 1) :
    ∃ d : ℕ, ∀ δ > 0, r^(2^d*M δ) ≤ δ := by
  obtain ⟨d,cut⟩ := Filter.eventually_atTop.mp
    ((tendsto_pow_atTop_nhds_zero_of_lt_one rp.le rh).eventually_lt_const (Real.exp_pos (-1)))
  have contraction := (Real.log_lt_log (pow_pos rp _) (cut (2^d) Nat.lt_two_pow_self.le)).le
  rw [Real.log_pow,Real.log_exp] at contraction
  refine ⟨d,?_⟩
  intro δ hd
  have lc : -Real.log δ ≤ (M δ:ℝ) := (Nat.le_ceil _).trans
    (by exact_mod_cast (le_max_right 1 ⌈-Real.log δ⌉₊))
  apply (Real.log_le_log_iff (pow_pos rp _) hd).mp
  rw [Real.log_pow,Nat.cast_mul]
  nlinarith [mul_le_mul_of_nonneg_right contraction (Nat.cast_nonneg (M δ))]

theorem periodic_rate {l h : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1)
    {k : ℕ} (pk : Peak l h k) :
    ∃ c : ℕ, ∀ (δ : ℝ), 0 < δ → ∀ (P : ℕ) [NeZero P],
      ∃ (S : Type) (_ : Fintype S) (A : Periodic P S Bool ℝ), PerOK l h ((h^k-l^k)/2+δ) A ∧
        Fintype.card S ≤ c*(M δ/P+L δ) := by
  obtain ⟨r,c,lr,rh,upper⟩ := periodic_upper hl lh hh pk
  obtain ⟨d,cut⟩ := geometric_cutoff (hl.trans lr) (rh.trans hh)
  let D := 2^d
  refine ⟨c*(D+d+2),?_⟩
  intro δ hd P inst
  let m := M δ
  have hm : 0 < m := M_pos δ
  obtain ⟨S,ft,A,safe,size⟩ := upper P (D*m) δ (cut δ hd)
  refine ⟨S,ft,A,safe,size.trans ?_⟩
  rw [Nat.mul_assoc c,log2_dilate _ hm.ne' d]
  apply Nat.mul_le_mul_left
  change D*m/P+(m.log2+d)+1 ≤ (D+d+2)*(m/P+(m.log2+1))
  have hp := Nat.pos_of_ne_zero (NeZero.ne P)
  have mlt := Nat.lt_mul_div_succ m hp
  have scaled : D*m/P < D*(m/P+1) := by
    apply (Nat.div_lt_iff_lt_mul hp).mpr
    have hlt := Nat.mul_lt_mul_of_pos_left mlt (Nat.two_pow_pos d)
    simpa [D,Nat.mul_assoc,Nat.mul_comm,Nat.mul_left_comm] using hlt
  nlinarith only [scaled,Nat.zero_le (d*(m/P)),Nat.zero_le (D*m.log2),
    Nat.zero_le (d*m.log2),Nat.zero_le m.log2,Nat.zero_le (m/P)]

theorem internal_output {P : ℕ} [NeZero P] {S U Y : Type} (A : Periodic P S U Y) (w : List U) :
    output (internalize A) (fun _ => ()) w = output A (phase P) w :=
  Checkpoint.internal_output A w

theorem scalar_upper {l h : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1)
    {k : ℕ} (pk : Peak l h k) :
    ∃ c : ℕ, ∀ δ > 0,
      (∃ (S : Type) (_ : Fintype S) (A : Autonomous S Bool ℝ),
        AutOK l h ((h^k-l^k)/2+δ) A ∧ Fintype.card S ≤ c*M δ) ∧
      (∃ (S : Type) (_ : Fintype S) (A : Clocked S Bool ℝ),
        ClkOK l h ((h^k-l^k)/2+δ) A ∧ Fintype.card S ≤ c*L δ) := by
  obtain ⟨c,upper⟩ := periodic_rate hl lh hh pk
  refine ⟨3*c,?_⟩
  intro δ hd
  have mp := M_pos δ
  let _ : NeZero (M δ) := ⟨mp.ne'⟩
  obtain ⟨S,ft,A,safe,size⟩ := upper δ hd 1
  obtain ⟨T,gt,B,good,card⟩ := upper δ hd (M δ)
  constructor
  · refine ⟨Fin 1 × S,inferInstance,internalize A,fun w => by rw [internal_output]; exact safe w,?_⟩
    simp only [Fintype.card_prod,Fintype.card_fin,one_mul]
    apply size.trans
    simp only [Nat.div_one,L]
    have lg := Nat.log2_le_self (n := M δ)
    rw [Nat.mul_comm 3,Nat.mul_assoc]
    exact Nat.mul_le_mul_left _ (by omega)
  · refine ⟨T,gt,withTime B (phase (M δ)),fun w => by rw [withTime_output]; exact good w,card.trans ?_⟩
    rw [Nat.div_self mp,Nat.mul_comm 3,Nat.mul_assoc]
    apply Nat.mul_le_mul_left
    dsimp only [L]; omega

/-- Convert a finite geometric experiment into uniform natural-log precision units. -/
theorem precision_scale {z c : ℝ} (hz : 0 < z) (hz1 : z < 1) (hc : 0 < c) :
    ∃ (G : ℕ) (ε : ℝ), 0 < ε ∧ ∀ δ ∈ Set.Ioc 0 ε, ∃ T : ℕ,
      0 < T ∧ M δ ≤ G*T ∧ L δ ≤ G*(T.log2+1) ∧ 4*δ ≤ c*z^(2*T) := by
  obtain ⟨g,hg⟩ := exists_nat_ge (-8*Real.log z)
  let D := 2^g
  have dp : 0 < D := Nat.two_pow_pos _
  have gd : g ≤ D := Nat.lt_two_pow_self.le
  let b : ℝ := max D (max 1 (2*(Real.log 4-Real.log c)))
  refine ⟨2*D+g+2,Real.exp (-b),Real.exp_pos _,?_⟩
  intro δ hδ
  have logs := Real.log_le_log hδ.1 hδ.2
  rw [Real.log_exp] at logs
  have db : (D:ℝ) ≤ b := le_max_left ..
  have ob : (1:ℝ) ≤ b := (le_max_left ..).trans (le_max_right ..)
  have cb : 2*(Real.log 4-Real.log c) ≤ b := (le_max_right ..).trans (le_max_right ..)
  have mp : M δ=⌈-Real.log δ⌉₊ := max_eq_right (Nat.one_le_ceil_iff.mpr (by linarith))
  have lb := Nat.le_ceil (-Real.log δ)
  have ub := Nat.ceil_lt_add_one (show 0 ≤ -Real.log δ by linarith)
  rw [← mp] at ub lb
  have dm : D ≤ M δ := by exact_mod_cast (show (D:ℝ) ≤ (M δ:ℝ) by linarith)
  let T := M δ/D
  have tp : 0 < T := Nat.div_pos dm dp
  have size := Nat.lt_mul_div_succ (M δ) dp
  have Mle : M δ ≤ 2^(g+1)*T := by
    change M δ < D*(T+1) at size
    rw [pow_succ]
    change M δ ≤ (D*2)*T
    nlinarith [Nat.le_mul_of_pos_right D tp]
  have logle : (M δ).log2 ≤ (2^(g+1)*T).log2 := by
    simpa only [Nat.log2_eq_log_two] using (Nat.log_mono_right (b := 2) Mle)
  rw [log2_dilate T tp.ne'] at logle
  refine ⟨T,tp,?_,?_,?_⟩
  · apply Mle.trans
    apply Nat.mul_le_mul_right
    change 2^(g+1) ≤ 2*2^g+g+2
    rw [pow_succ]; omega
  · dsimp only [L]
    nlinarith only [logle,Nat.zero_le (g*T.log2),Nat.zero_le (D*T.log2),
      Nat.zero_le D,Nat.zero_le T.log2]
  · apply (Real.log_le_log_iff (mul_pos (by norm_num : (0:ℝ) < 4) hδ.1) (mul_pos hc (pow_pos hz _))).mp
    rw [Real.log_mul (by norm_num) hδ.1.ne',Real.log_mul hc.ne' (pow_pos hz _).ne',
      Real.log_pow,Nat.cast_mul,Nat.cast_ofNat]
    have dt : (D:ℝ)*T ≤ M δ := by exact_mod_cast Nat.mul_div_le (M δ) D
    have gc : -8*Real.log z ≤ (D:ℝ) := hg.trans (by exact_mod_cast gd)
    nlinarith [mul_le_mul_of_nonneg_right gc (Nat.cast_nonneg T)]

theorem dyadic_scale {h target : ℝ} (hp : 0 ≤ h) (hh : h < 1) (ht : 0 < target) :
    ∃ e : ℕ, 0 < e ∧ h^(2^e) ≤ target := by
  obtain ⟨n,good⟩ := Filter.eventually_atTop.mp
    ((tendsto_pow_atTop_nhds_zero_of_lt_one hp hh).eventually_lt_const ht)
  exact ⟨n+1,Nat.succ_pos _,(good _ (by have := Nat.lt_two_pow_self (n := n+1); omega)).le⟩

theorem scale_count (e T : ℕ) (he : 0 < e) :
    T.log2+1 ≤ e*(Nat.log (2^e) T+1) := by
  rw [Nat.log_pow_left,← Nat.log2_eq_log_two]
  have := Nat.lt_mul_div_succ T.log2 he
  omega

theorem scalar_lower_rate {l h : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1) (k : ℕ) :
    ∃ (c : ℕ) (ε : ℝ), 0 < ε ∧ ∀ δ ∈ Set.Ioc 0 ε,
      (∀ (S : Type) [Fintype S] (A : Autonomous S Bool ℝ),
        AutOK l h ((h^k-l^k)/2+δ) A → M δ ≤ c*Fintype.card S) ∧
      (∀ (K : ℕ) (A : Clocked (Fin K) Bool ℝ),
        ClkOK l h ((h^k-l^k)/2+δ) A → L δ ≤ c*K) := by
  obtain ⟨e,he,base⟩ := dyadic_scale (hl.trans lh).le hh (show 0 < l/4 by positivity)
  have hb : 2 ≤ 2^e := Nat.le_pow he
  obtain ⟨G,ε,pos,exp⟩ := precision_scale (pow_pos hl (k+1))
    (pow_lt_one₀ hl.le (lh.trans hh) (by omega : k+1 ≠ 0)) (pow_pos hl k)
  refine ⟨G*e,ε,pos,?_⟩
  intro δ hδ
  obtain ⟨T,tp,m,l,cut⟩ := exp δ hδ
  rw [← pow_mul,← pow_add] at cut
  constructor
  · intro S inst A safe
    have aut := aut_packing (hl.trans lh) hh k T (fun i hi => by
      have bound := pow_le_pow_of_le_one hl.le (lh.trans hh).le
        (show i+k ≤ k+(k+1)*(2*T) by nlinarith)
      linarith [hδ.1]) A safe lh.le
    exact m.trans (Nat.mul_le_mul (Nat.le_mul_of_pos_right G he) aut)
  · intro K A safe
    have clk := clock_scales hl lh hh hb base k (Nat.log (2^e) T+1) (fun i hi => by
      have sc := (Nat.le_log_iff_pow_le (by omega : 1 < 2^e) tp.ne').mp (show i ≤ _ by omega)
      exact cut.trans (pow_le_pow_of_le_one hl.le (lh.trans hh).le
        (show (k+1)*(2^e)^i ≤ k+(k+1)*(2*T) by nlinarith [Nat.mul_le_mul_left (k+1) sc])))
      A safe
    rw [Nat.mul_assoc]
    exact l.trans (Nat.mul_le_mul_left G ((scale_count e T he).trans (Nat.mul_le_mul_left e clk)))

theorem periodic_lower_rate {l h : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1) (k : ℕ) :
    ∃ (c : ℕ) (ε : ℝ), 0 < ε ∧ ∀ δ ∈ Set.Ioc 0 ε, ∀ (P K : ℕ) [NeZero P]
      (A : Periodic P (Fin K) Bool ℝ), PerOK l h ((h^k-l^k)/2+δ) A →
        M δ/P+L δ ≤ c*K := by
  obtain ⟨c,ε,pos,bounds⟩ := scalar_lower_rate hl lh hh k
  refine ⟨2*c,ε,pos,?_⟩
  intro δ hδ P K inst A safe
  obtain ⟨aut,clk⟩ := bounds δ hδ
  have prod := aut _ (internalize A) (fun w => by rw [internal_output]; exact safe w)
  simp only [Fintype.card_prod,Fintype.card_fin] at prod
  have priv : M δ/P ≤ c*K := by
    apply Nat.le_of_lt_succ
    apply (Nat.div_lt_iff_lt_mul (Nat.pos_of_ne_zero (NeZero.ne P))).mpr
    nlinarith [Nat.pos_of_ne_zero (NeZero.ne P)]
  have log := clk K (withTime A (phase P)) (fun w => by rw [withTime_output]; exact safe w)
  nlinarith

/-- Relabel a finite state space without changing its chronological output. -/
abbrev relabel {C S T U Y : Type} (A : Machine C S U Y) (e : S ≃ T) : Machine C T U Y :=
  Checkpoint.relabel A e

theorem relabel_output {C S T U Y : Type} (A : Machine C S U Y) (e : S ≃ T)
    (clock : ℕ → C) (w : List U) : output (relabel A e) clock w = output A clock w :=
  Checkpoint.relabel_output A e clock w

theorem periodic_frontier {l h : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1) {k : ℕ}
    (pk : Peak l h k) : ∃ (c : ℕ) (ε : ℝ), 0 < ε ∧ ∀ δ ∈ Set.Ioc 0 ε, ∀ P [NeZero P],
      (∃ K, ∃ A : Periodic P (Fin K) Bool ℝ, PerOK l h ((h^k-l^k)/2+δ) A ∧
        K ≤ c*(M δ/P+L δ)) ∧
      (∀ K (A : Periodic P (Fin K) Bool ℝ), PerOK l h ((h^k-l^k)/2+δ) A →
        M δ/P+L δ ≤ c*K) := by
  obtain ⟨a,up⟩ := periodic_rate hl lh hh pk
  obtain ⟨b,ε,pos,lo⟩ := periodic_lower_rate hl lh hh k
  refine ⟨max a b,ε,pos,?_⟩
  intro δ hd P inst
  obtain ⟨S,ft,A,safe,size⟩ := up δ hd.1 P
  refine ⟨⟨_,relabel A (Fintype.equivFin S),fun w => by rw [relabel_output]; exact safe w,
    size.trans (Nat.mul_le_mul_right _ (le_max_left ..))⟩,?_⟩
  intro K B ok
  exact (lo δ hd P K B ok).trans (Nat.mul_le_mul_right _ (le_max_right ..))

theorem chronological_floor {l h : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1)
    {k : ℕ} (pk : Peak l h k) (e : ℝ) :
    (∃ d : List Bool → ℝ, ∀ w, Valid l h e w (d w)) ↔ (h^k-l^k)/2 ≤ e := by
  constructor
  · rintro ⟨d,ok⟩
    have lo := (abs_le.mp (ok (List.replicate k true) h ⟨lh.le,le_rfl⟩)).1
    have hi := (abs_le.mp (ok (List.replicate k true) l ⟨le_rfl,lh.le⟩)).2
    simp only [rcEval_replicate,bit,ite_true,one_mul] at lo hi
    linarith
  · intro rad
    obtain ⟨k',_,cap,all⟩ := RC.minimax hl lh hh
    have eq := le_antisymm (cap k) (pk.2 k')
    obtain ⟨d,ok⟩ := (all e).mpr (by rwa [← eq])
    exact ⟨fun w => d w.length (recentFirst w),fun w a ha => by rw [rcEval_voltage]; exact ok _ _ a ha⟩

theorem sliding_long_window {l h δ : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1)
    {k m : ℕ} (pk : Peak l h k) (hm : k ≤ m) :
    (∃ d, WindowOK l h ((h^k-l^k)/2+δ) m d) ↔ l^m ≤ 2*δ := by
  rw [sliding_window_minimax hl lh hh pk]
  by_cases mk : m ≤ k
  · have eq := Nat.le_antisymm mk hm
    subst m
    simp only [le_refl,ite_true]
    constructor <;> intro bound <;> linarith
  · rw [ite_eq_right mk]
    constructor <;> intro bound <;> linarith

/-- A matching upper and lower bound for a feasible resource count. -/
def CountBounds (feasible : ℕ → Prop) (scale c : ℕ) :=
  (∃ K, feasible K ∧ K ≤ c*scale) ∧ ∀ K, feasible K → scale ≤ c*K

theorem triple_separation {l h : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1)
    {k : ℕ} (pk : Peak l h k) : ∃ (c : ℕ) (ε : ℝ), 0 < ε ∧ ∀ δ ∈ Set.Ioc 0 ε,
      let e := (h^k-l^k)/2+δ
      CountBounds (fun m => ∃ d, WindowOK l h e m d) (M δ) c ∧
      CountBounds (fun K => ∃ A : Autonomous (Fin K) Bool ℝ, AutOK l h e A) (M δ) c ∧
      CountBounds (fun K => ∃ A : Clocked (Fin K) Bool ℝ, ClkOK l h e A) (L δ) c := by
  obtain ⟨u,upper⟩ := scalar_upper hl lh hh pk
  obtain ⟨v,ε,pos,lower⟩ := scalar_lower_rate hl lh hh k
  obtain ⟨g,cut⟩ := geometric_cutoff hl (lh.trans hh)
  obtain ⟨G,η,ep,experiment⟩ := precision_scale hl (lh.trans hh) (pow_pos hl k)
  let c := k+2^g+G+u+v
  refine ⟨c,min ε η,lt_min pos ep,?_⟩
  intro δ hd
  obtain ⟨autLo,clkLo⟩ := lower δ ⟨hd.1,hd.2.trans (min_le_left ..)⟩
  obtain ⟨⟨S,fs,A,aut,asize⟩,⟨Q,fq,B,clk,bsize⟩⟩ := upper δ hd.1
  obtain ⟨T,_,mT,_,small⟩ := experiment δ ⟨hd.1,hd.2.trans (min_le_right ..)⟩
  have power := Nat.two_pow_pos g
  have ug : u ≤ c := by dsimp [c]; omega
  have vg : v ≤ c := by dsimp [c]; omega
  refine ⟨⟨?_,?_⟩,⟨?_,?_⟩,⟨?_,?_⟩⟩
  · let m := k+2^g*M δ
    refine ⟨m,(sliding_long_window hl lh hh pk (Nat.le_add_right ..)).mpr ?_,?_⟩
    · exact (pow_le_pow_of_le_one hl.le (lh.trans hh).le
        (Nat.le_add_left (2^g*M δ) k)).trans ((cut δ hd.1).trans (by linarith [hd.1]))
    · dsimp only [m,c]
      nlinarith [Nat.le_mul_of_pos_right k (M_pos δ)]
  · intro m good
    have km : k ≤ m := by
      by_contra! mk
      have low := (sliding_window_minimax hl lh hh pk m _).mp good
      rw [ite_eq_left mk.le] at low
      have decay : l^(2*T) ≤ 1 := pow_le_one₀ hl.le (lh.trans hh).le
      have := mul_le_mul_of_nonneg_left decay (pow_nonneg hl.le k)
      linarith [pow_le_pow_of_le_one (hl.trans lh).le hh.le mk.le,hd.1]
    have bound := (sliding_long_window hl lh hh pk km).mp good
    have tm : T ≤ m := by
      by_contra! early
      have tail := pow_le_pow_of_le_one hl.le (lh.trans hh).le (show m ≤ k+2*T by omega)
      rw [pow_add] at tail
      linarith [hd.1]
    exact mT.trans (Nat.mul_le_mul (show G ≤ c by dsimp [c]; omega) tm)
  · exact ⟨Fintype.card S,⟨relabel A (Fintype.equivFin S),fun w => by rw [relabel_output]; exact aut w⟩,
      asize.trans (Nat.mul_le_mul_right _ ug)⟩
  · rintro K ⟨machine,ok⟩
    simpa using (autLo _ machine ok).trans (Nat.mul_le_mul_right _ vg)
  · exact ⟨Fintype.card Q,⟨relabel B (Fintype.equivFin Q),fun w => by rw [relabel_output]; exact clk w⟩,
      bsize.trans (Nat.mul_le_mul_right _ ug)⟩
  · rintro K ⟨machine,ok⟩
    exact (clkLo _ machine ok).trans (Nat.mul_le_mul_right _ vg)

#print axioms triple_separation
#print axioms rcEval_voltage
#print axioms chronological_floor
#print axioms sliding_long_window
#print axioms affine_safe
#print axioms width_formula
#print axioms sliding_window_minimax
#print axioms aut_log_lower
#print axioms clock_packing
#print axioms clock_loglog_lower
#print axioms clock_floor_impossible
#print axioms periodic_lower
#print axioms PeriodicMesh.slot_injective
#print axioms PeriodicMesh.Rows.mod_tick
#print axioms PeriodicMesh.coverage
#print axioms cylinder_margin
#print axioms cylinder_fallback
#print axioms envelope_width
#print axioms predictor_safe
#print axioms periodic_rate
#print axioms scalar_upper
#print axioms scalar_lower_rate
#print axioms periodic_lower_rate
#print axioms periodic_frontier

end RCFull
