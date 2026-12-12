import PositiveAdjointODE

/-!
# Soundness of Bulk Directed-Rounding Monotone Verification (CTMC, DTMC, MDP, Infinite-State)

Formalizes the finite-resource verification guarantees shared across QVBS continuous-time,
discrete-time, nondeterministic (MDP), and truncated infinite-state models:

1. **Forward substochastic matrix powers (`fwdMatMul`, `fwdMatPow`)**: nonnegativity,
   monotonicity, and boundedness by a constant upper bound `M`.
2. **Cumulative time-bounded CTMC rewards (`poissonTail_tsum_eq_u`,
   `ctmc_cumulative_reward_enclosure`)**: exact identity `∑' k, τ_k(u) = u` and
   sound two-sided directed-rounded enclosure of `∫_0^T e^{tQ} r dt = ∑' k, (τ_k(μT)/μ) P^k r`.
3. **Monotone Bellman Interval Iteration & OVI (`bellmanMax`, `bellmanMin`, `ovi_upper_certificate_*`)**:
   lower and upper value iteration soundness plus single-sweep inductive Optimistic Value Iteration
   (OVI) upper certificates under `FE_UPWARD` directed rounding.
4. **Infinite-state truncation escape enclosure (`infinite_truncation_enclosure`)**:
   combines finite-frontier goal mass `[L_goal, U_goal]` and escape-state upper mass `U_esc`.
-/

namespace MonotoneFixpointVerify
open PositiveAdjointODE
open Classical Finset Filter Topology
noncomputable section

/-! ## Section 1: Forward substochastic matrix powers -/

section ForwardMatrix

/-- Forward matrix-vector product `(P v)_i = ∑ j, P i j * v j`. -/
def fwdMatMul {N : ℕ} (P : Fin N → Fin N → ℝ) (v : Fin N → ℝ) (i : Fin N) : ℝ :=
  ∑ j : Fin N, P i j * v j

/-- Iterated `k`-th forward power `P^k v`. -/
def fwdMatPow {N : ℕ} (P : Fin N → Fin N → ℝ) : ℕ → (Fin N → ℝ) → (Fin N → ℝ)
  | 0, v => v
  | k + 1, v => fwdMatMul P (fwdMatPow P k v)

lemma fwdMatMul_nonneg {N : ℕ} {P : Fin N → Fin N → ℝ} {v : Fin N → ℝ}
    (hP : ∀ i j, 0 ≤ P i j) (hv : ∀ i, 0 ≤ v i) :
    ∀ i, 0 ≤ fwdMatMul P v i := fun i =>
  Finset.sum_nonneg fun j _ => mul_nonneg (hP i j) (hv j)

lemma fwdMatMul_mono {N : ℕ} {P : Fin N → Fin N → ℝ} {v₁ v₂ : Fin N → ℝ}
    (hP : ∀ i j, 0 ≤ P i j) (hv : ∀ i, v₁ i ≤ v₂ i) :
    ∀ i, fwdMatMul P v₁ i ≤ fwdMatMul P v₂ i := fun i =>
  Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hv j) (hP i j)

theorem fwdMatPow_nonneg {N : ℕ} {P : Fin N → Fin N → ℝ} {v : Fin N → ℝ}
    (hP : ∀ i j, 0 ≤ P i j) (hv : ∀ i, 0 ≤ v i) :
    ∀ k i, 0 ≤ fwdMatPow P k v i
  | 0, i => hv i
  | k + 1, i => fwdMatMul_nonneg hP (fwdMatPow_nonneg hP hv k) i

theorem fwdMatPow_mono {N : ℕ} {P : Fin N → Fin N → ℝ} {v₁ v₂ : Fin N → ℝ}
    (hP : ∀ i j, 0 ≤ P i j) (hv : ∀ i, v₁ i ≤ v₂ i) :
    ∀ k i, fwdMatPow P k v₁ i ≤ fwdMatPow P k v₂ i
  | 0, i => hv i
  | k + 1, i => fwdMatMul_mono hP (fwdMatPow_mono hP hv k) i

theorem fwdMatPow_le_const {N : ℕ} {P : Fin N → Fin N → ℝ} {v : Fin N → ℝ} {M : ℝ}
    (hP : ∀ i j, 0 ≤ P i j) (hrow : ∀ i, ∑ j : Fin N, P i j ≤ 1)
    (hM : 0 ≤ M) (hv : ∀ i, v i ≤ M) :
    ∀ k i, fwdMatPow P k v i ≤ M
  | 0, i => hv i
  | k + 1, i => by
      change (∑ j : Fin N, P i j * fwdMatPow P k v j) ≤ M
      calc
        (∑ j : Fin N, P i j * fwdMatPow P k v j)
            ≤ ∑ j : Fin N, P i j * M :=
              Finset.sum_le_sum fun j _ =>
                mul_le_mul_of_nonneg_left (fwdMatPow_le_const hP hrow hM hv k j) (hP i j)
        _ = (∑ j : Fin N, P i j) * M := by rw [← Finset.sum_mul]
        _ ≤ 1 * M := mul_le_mul_of_nonneg_right (hrow i) hM
        _ = M := one_mul M

private theorem fwdMatPow_abs_le {N : ℕ} {P : Fin N → Fin N → ℝ} {v : Fin N → ℝ} {M : ℝ}
    (hP : ∀ i j, 0 ≤ P i j) (hv : ∀ i, |v i| ≤ M) :
    ∀ k i, |fwdMatPow P k v i| ≤ M * fwdMatPow P k (fun _ => (1 : ℝ)) i
  | 0, i => by simpa [fwdMatPow] using hv i
  | k + 1, i => by
      change |∑ j : Fin N, P i j * fwdMatPow P k v j| ≤
        M * (∑ j : Fin N, P i j * fwdMatPow P k (fun _ => (1 : ℝ)) j)
      calc
        |∑ j : Fin N, P i j * fwdMatPow P k v j|
            ≤ ∑ j : Fin N, |P i j * fwdMatPow P k v j| := Finset.abs_sum_le_sum_abs _ _
        _ = ∑ j : Fin N, P i j * |fwdMatPow P k v j| := by
              refine Finset.sum_congr rfl fun j _ => ?_
              rw [abs_mul, abs_of_nonneg (hP i j)]
        _ ≤ ∑ j : Fin N, P i j * (M * fwdMatPow P k (fun _ => (1 : ℝ)) j) :=
              Finset.sum_le_sum fun j _ =>
                mul_le_mul_of_nonneg_left (fwdMatPow_abs_le hP hv k j) (hP i j)
        _ = M * ∑ j : Fin N, P i j * fwdMatPow P k (fun _ => (1 : ℝ)) j := by
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun j _ => ?_
              ring

theorem dtmc_subfixpoint_iter {N : ℕ} {P : Fin N → Fin N → ℝ} {r L : Fin N → ℝ}
    (hP : ∀ i j, 0 ≤ P i j) (hsub : ∀ i, L i ≤ r i + fwdMatMul P L i) :
    ∀ k i, L i ≤ (∑ m ∈ Finset.range k, fwdMatPow P m r i) + fwdMatPow P k L i
  | 0, i => by simp [fwdMatPow]
  | k + 1, i => by
      have ih : ∀ j, L j ≤ (∑ m ∈ Finset.range k, fwdMatPow P m r j) + fwdMatPow P k L j :=
        fun j => dtmc_subfixpoint_iter hP hsub k j
      have hmul :
          fwdMatMul P L i ≤
            (∑ m ∈ Finset.range k, fwdMatPow P (m + 1) r i) + fwdMatPow P (k + 1) L i := by
        calc
          fwdMatMul P L i = ∑ j : Fin N, P i j * L j := rfl
          _ ≤ ∑ j : Fin N,
                P i j * ((∑ m ∈ Finset.range k, fwdMatPow P m r j) + fwdMatPow P k L j) :=
              Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (ih j) (hP i j)
          _ = (∑ j : Fin N, ∑ m ∈ Finset.range k, P i j * fwdMatPow P m r j) +
                ∑ j : Fin N, P i j * fwdMatPow P k L j := by
              rw [← Finset.sum_add_distrib]
              refine Finset.sum_congr rfl fun j _ => ?_
              rw [mul_add, Finset.mul_sum]
          _ = (∑ m ∈ Finset.range k, fwdMatPow P (m + 1) r i) + fwdMatPow P (k + 1) L i := by
              congr 1
              rw [Finset.sum_comm]
              rfl
      calc
        L i ≤ r i + fwdMatMul P L i := hsub i
        _ ≤ r i + ((∑ m ∈ Finset.range k, fwdMatPow P (m + 1) r i) + fwdMatPow P (k + 1) L i) :=
              add_le_add_right hmul (r i)
        _ = (∑ m ∈ Finset.range (k + 1), fwdMatPow P m r i) + fwdMatPow P (k + 1) L i := by
              rw [Finset.sum_range_succ']
              change r i + ((∑ x ∈ Finset.range k, fwdMatPow P (x + 1) r i) + fwdMatPow P (k + 1) L i) =
                ((∑ x ∈ Finset.range k, fwdMatPow P (x + 1) r i) + r i) + fwdMatPow P (k + 1) L i
              ring

theorem dtmc_subfixpoint_lower_sound {N : ℕ} {P : Fin N → Fin N → ℝ} {r L V : Fin N → ℝ}
    (hP : ∀ i j, 0 ≤ P i j) (hsub : ∀ i, L i ≤ r i + fwdMatMul P L i) {i : Fin N}
    (hzero : Filter.Tendsto (fun k => fwdMatPow P k (fun _ => (1 : ℝ)) i) Filter.atTop (nhds 0))
    (hV : Filter.Tendsto (fun k => ∑ m ∈ Finset.range k, fwdMatPow P m r i) Filter.atTop (nhds (V i))) :
    L i ≤ V i := by
  let M : ℝ := ∑ j : Fin N, |L j|
  have hM : ∀ j : Fin N, |L j| ≤ M := fun j =>
    Finset.single_le_sum (fun a _ => abs_nonneg (L a)) (Finset.mem_univ j)
  have hbound : ∀ k,
      L i ≤ (∑ m ∈ Finset.range k, fwdMatPow P m r i) + M * fwdMatPow P k (fun _ => (1 : ℝ)) i := by
    intro k
    calc
      L i ≤ (∑ m ∈ Finset.range k, fwdMatPow P m r i) + fwdMatPow P k L i :=
            dtmc_subfixpoint_iter hP hsub k i
      _ ≤ (∑ m ∈ Finset.range k, fwdMatPow P m r i) + |fwdMatPow P k L i| :=
            add_le_add_right (le_abs_self _) _
      _ ≤ (∑ m ∈ Finset.range k, fwdMatPow P m r i) + M * fwdMatPow P k (fun _ => (1 : ℝ)) i :=
            add_le_add_right (fwdMatPow_abs_le hP hM k i) _
  have htend :
      Filter.Tendsto
        (fun k => (∑ m ∈ Finset.range k, fwdMatPow P m r i) + M * fwdMatPow P k (fun _ => (1 : ℝ)) i)
        Filter.atTop (nhds (V i)) := by
    simpa [mul_zero, add_zero] using hV.add (hzero.const_mul M)
  exact ge_of_tendsto htend (Filter.Eventually.of_forall hbound)

end ForwardMatrix

/-! ## Section 2: Cumulative CTMC time-bounded reward uniformization -/

section CumulativePoisson

lemma succ_mul_poissonWeight (n : ℕ) (u : ℝ) :
    ((n + 1 : ℕ) : ℝ) * poissonWeight (n + 1) u = u * poissonWeight n u := by
  have hn1 : ((n + 1 : ℕ) : ℝ) ≠ 0 := by positivity
  have hnf : (n.factorial : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.factorial_ne_zero n)
  unfold poissonWeight
  rw [Nat.factorial_succ, Nat.cast_mul, pow_succ]
  field_simp [hn1, hnf]

lemma poissonTail_prefix_identity (u : ℝ) :
    ∀ n : ℕ, ∑ k ∈ Finset.range n, poissonTail k u =
      (n : ℝ) * poissonTail n u + u * ∑ m ∈ Finset.range n, poissonWeight m u := by
  intro n
  induction n with
  | zero => simp
  | succ n ih =>
      rw [Finset.sum_range_succ, ih, Finset.sum_range_succ, mul_add]
      have hstep : poissonTail (n + 1) u = poissonTail n u - poissonWeight (n + 1) u := by
        unfold poissonTail
        rw [Finset.sum_range_succ]
        ring
      have hw : ((n + 1 : ℕ) : ℝ) * poissonWeight (n + 1) u = u * poissonWeight n u :=
        succ_mul_poissonWeight n u
      push_cast at hw
      rw [hstep]
      push_cast
      nlinarith [hw]

lemma mul_poissonWeight_summable (u : ℝ) :
    Summable fun j : ℕ => (j : ℝ) * poissonWeight j u := by
  rw [← summable_nat_add_iff 1]
  have heq : (fun j : ℕ => ((j + 1 : ℕ) : ℝ) * poissonWeight (j + 1) u) =
      fun j => u * poissonWeight j u := by
    ext j; exact succ_mul_poissonWeight j u
  rw [heq]
  exact (PositiveAdjointODE.poissonWeight_summable u).mul_left u

lemma tendsto_nat_mul_poissonTail_zero {u : ℝ} (hu : 0 ≤ u) :
    Tendsto (fun n : ℕ => (n : ℝ) * poissonTail n u) atTop (𝓝 0) := by
  let g : ℕ → ℝ := fun j => (j : ℝ) * poissonWeight j u
  have hg_sum : Summable g := mul_poissonWeight_summable u
  have hg_nn : ∀ j, 0 ≤ g j := fun j =>
    mul_nonneg (Nat.cast_nonneg j) (poissonWeight_nonneg hu)
  have htail_eq : ∀ n : ℕ, (n : ℝ) * poissonTail n u =
      ∑' j : ℕ, (n : ℝ) * poissonWeight (j + (n + 1)) u := by
    intro n
    have hs := PositiveAdjointODE.poissonWeight_summable u
    have hsplit : (∑ k ∈ Finset.range (n + 1), poissonWeight k u) +
        (∑' j : ℕ, poissonWeight (j + (n + 1)) u) = 1 :=
      (Summable.sum_add_tsum_nat_add (n + 1) hs).trans (poissonWeight_tsum_eq_one u)
    have htau : poissonTail n u = ∑' j : ℕ, poissonWeight (j + (n + 1)) u := by
      unfold poissonTail
      linarith
    rw [htau, ← tsum_mul_left]
  have hub : ∀ n : ℕ, (n : ℝ) * poissonTail n u ≤
      (∑' j : ℕ, g j) - ∑ j ∈ Finset.range (n + 1), g j := by
    intro n
    rw [htail_eq n]
    have hshift : Summable fun j : ℕ => g (j + (n + 1)) :=
      (summable_nat_add_iff (n + 1)).mpr hg_sum
    have hmul_sum : Summable fun j : ℕ => (n : ℝ) * poissonWeight (j + (n + 1)) u :=
      ((summable_nat_add_iff (n + 1)).mpr (PositiveAdjointODE.poissonWeight_summable u)).mul_left _
    have hle : (∑' j : ℕ, (n : ℝ) * poissonWeight (j + (n + 1)) u) ≤ ∑' j : ℕ, g (j + (n + 1)) := by
      refine Summable.tsum_le_tsum (fun j => ?_) hmul_sum hshift
      have hnj : (n : ℝ) ≤ ((j + (n + 1) : ℕ) : ℝ) := by exact_mod_cast (by omega : n ≤ j + (n + 1))
      exact mul_le_mul_of_nonneg_right hnj (poissonWeight_nonneg hu)
    have hrem : (∑' j : ℕ, g (j + (n + 1))) = (∑' j : ℕ, g j) - ∑ j ∈ Finset.range (n + 1), g j :=
      (sub_eq_of_eq_add' (Summable.sum_add_tsum_nat_add (n + 1) hg_sum).symm).symm
    exact hle.trans_eq hrem
  have hlim_rhs : Tendsto (fun n : ℕ => (∑' j : ℕ, g j) - ∑ j ∈ Finset.range (n + 1), g j)
      atTop (𝓝 0) := by
    have ht1 : Tendsto (fun n : ℕ => ∑ j ∈ Finset.range (n + 1), g j) atTop (𝓝 (∑' j : ℕ, g j)) :=
      (hg_sum.hasSum.tendsto_sum_nat).comp (tendsto_add_atTop_nat 1)
    simpa using ((tendsto_const_nhds (x := ∑' j : ℕ, g j)).sub ht1)
  have hlb : ∀ n : ℕ, 0 ≤ (n : ℝ) * poissonTail n u := fun n =>
    mul_nonneg (Nat.cast_nonneg n) (poissonTail_nonneg hu)
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hlim_rhs hlb hub

theorem poissonTail_tendsto_sum_u {u : ℝ} (hu : 0 ≤ u) :
    Tendsto (fun n : ℕ => ∑ k ∈ Finset.range n, poissonTail k u) atTop (𝓝 u) := by
  have ht1 := tendsto_nat_mul_poissonTail_zero hu
  have ht2 : Tendsto (fun n : ℕ => ∑ m ∈ Finset.range n, poissonWeight m u) atTop (𝓝 1) := by
    have hs := PositiveAdjointODE.poissonWeight_summable u
    rw [← poissonWeight_tsum_eq_one u]
    exact hs.hasSum.tendsto_sum_nat
  have ht := ht1.add ((tendsto_const_nhds (x := u)).mul ht2)
  have heq : (fun n : ℕ => ∑ k ∈ Finset.range n, poissonTail k u) =
      fun n : ℕ => (n : ℝ) * poissonTail n u + u * ∑ m ∈ Finset.range n, poissonWeight m u := by
    ext n; exact poissonTail_prefix_identity u n
  rw [heq]
  simpa using ht

theorem poissonTail_summable {u : ℝ} (hu : 0 ≤ u) :
    Summable fun k : ℕ => poissonTail k u := by
  refine summable_of_sum_range_le (fun k => poissonTail_nonneg hu) (c := u) fun n => ?_
  have hmono : Monotone fun m : ℕ => ∑ k ∈ Finset.range m, poissonTail k u := by
    intro a b hab
    exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono hab)
      fun _ _ _ => poissonTail_nonneg hu
  exact hmono.ge_of_tendsto (poissonTail_tendsto_sum_u hu) n

theorem poissonTail_tsum_eq_u {u : ℝ} (hu : 0 ≤ u) :
    (∑' k : ℕ, poissonTail k u) = u :=
  tendsto_nhds_unique (poissonTail_summable hu).hasSum.tendsto_sum_nat (poissonTail_tendsto_sum_u hu)

/-- Truncation tail of cumulative Poisson weights `u - ∑_{k=0}^K τ_k(u)`. -/
def cumRewardTail (K : ℕ) (u : ℝ) : ℝ :=
  u - ∑ k ∈ Finset.range (K + 1), poissonTail k u

theorem cumRewardTail_nonneg (K : ℕ) {u : ℝ} (hu : 0 ≤ u) :
    0 ≤ cumRewardTail K u := by
  unfold cumRewardTail
  have hle : ∑ k ∈ Finset.range (K + 1), poissonTail k u ≤ ∑' k : ℕ, poissonTail k u :=
    Summable.sum_le_tsum (Finset.range (K + 1)) (fun k _ => poissonTail_nonneg hu)
      (poissonTail_summable hu)
  rw [poissonTail_tsum_eq_u hu] at hle
  linarith

lemma tsum_tail_mul_le_const (f w : ℕ → ℝ) (c : ℝ) (K : ℕ)
    (hf : Summable f) (hw : Summable w)
    (hle : ∀ k, f (k + (K + 1)) ≤ w (k + (K + 1)) * c) :
    (∑' k : ℕ, f (k + (K + 1))) ≤ (∑' k : ℕ, w (k + (K + 1))) * c := by
  have h1 : Summable fun k => f (k + (K + 1)) := (summable_nat_add_iff (K + 1)).mpr hf
  have h2 : Summable fun k => w (k + (K + 1)) * c :=
    ((summable_nat_add_iff (K + 1)).mpr hw).mul_right c
  exact (Summable.tsum_le_tsum hle h1 h2).trans_eq tsum_mul_right

/-- Sound CTMC cumulative time-bounded expected reward uniformization enclosure:
`E_exact i = ∑' k, (poissonTail k (μ*T) / μ) * fwdMatPow P k r i`
is enclosed below by any downward-rounded prefix sum `L_i` and above by
`U_i + (M / μ) * tail_hi` whenever `0 ≤ r_i ≤ M` and `cumRewardTail K (μ*T) ≤ tail_hi`. -/
theorem ctmc_cumulative_reward_enclosure {N : ℕ} {P : Fin N → Fin N → ℝ}
    (hP : ∀ i j, 0 ≤ P i j) (hrow : ∀ i, ∑ j : Fin N, P i j ≤ 1)
    {μ T M : ℝ} (hμ : 0 < μ) (hT : 0 ≤ T) (hM : 0 ≤ M)
    {r : Fin N → ℝ} (hr_nn : ∀ i, 0 ≤ r i) (hr_le : ∀ i, r i ≤ M)
    (K : ℕ) {tail_hi : ℝ} (htail : cumRewardTail K (μ * T) ≤ tail_hi)
    (L U : Fin N → ℝ)
    (hL : ∀ i, L i ≤ ∑ k ∈ Finset.range (K + 1), (poissonTail k (μ * T) / μ) * fwdMatPow P k r i)
    (hU : ∀ i, ∑ k ∈ Finset.range (K + 1), (poissonTail k (μ * T) / μ) * fwdMatPow P k r i ≤ U i) :
    ∀ i,
      L i ≤ (∑' k : ℕ, (poissonTail k (μ * T) / μ) * fwdMatPow P k r i) ∧
      (∑' k : ℕ, (poissonTail k (μ * T) / μ) * fwdMatPow P k r i) ≤
        U i + (M / μ) * tail_hi := by
  have hu : 0 ≤ μ * T := mul_nonneg hμ.le hT
  have hw_sum : Summable fun k : ℕ => poissonTail k (μ * T) / μ :=
    (poissonTail_summable hu).div_const μ
  have hterm_nn : ∀ k i, 0 ≤ (poissonTail k (μ * T) / μ) * fwdMatPow P k r i := fun k i =>
    mul_nonneg (div_nonneg (poissonTail_nonneg hu) hμ.le) (fwdMatPow_nonneg hP hr_nn k i)
  have hsum : ∀ i, Summable fun k : ℕ => (poissonTail k (μ * T) / μ) * fwdMatPow P k r i := by
    intro i
    refine Summable.of_nonneg_of_le (fun k => hterm_nn k i) (fun k => ?_) (hw_sum.mul_right M)
    exact mul_le_mul_of_nonneg_left (fwdMatPow_le_const hP hrow hM hr_le k i)
      (div_nonneg (poissonTail_nonneg hu) hμ.le)
  intro i
  have hsplit : (∑ k ∈ Finset.range (K + 1), (poissonTail k (μ * T) / μ) * fwdMatPow P k r i) +
      (∑' k : ℕ, (poissonTail (k + (K + 1)) (μ * T) / μ) * fwdMatPow P (k + (K + 1)) r i) =
      ∑' k : ℕ, (poissonTail k (μ * T) / μ) * fwdMatPow P k r i :=
    Summable.sum_add_tsum_nat_add (K + 1) (hsum i)
  have hshift_nonneg : 0 ≤ ∑' k : ℕ,
      (poissonTail (k + (K + 1)) (μ * T) / μ) * fwdMatPow P (k + (K + 1)) r i :=
    tsum_nonneg fun k => hterm_nn (k + (K + 1)) i
  refine ⟨(hL i).trans (le_add_of_nonneg_right hshift_nonneg |>.trans_eq hsplit), ?_⟩
  have htail_le :
      (∑' k : ℕ, (poissonTail (k + (K + 1)) (μ * T) / μ) * fwdMatPow P (k + (K + 1)) r i) ≤
        (∑' k : ℕ, poissonTail (k + (K + 1)) (μ * T) / μ) * M :=
    tsum_tail_mul_le_const
      (fun k => (poissonTail k (μ * T) / μ) * fwdMatPow P k r i)
      (fun k => poissonTail k (μ * T) / μ) M K (hsum i) hw_sum
      fun k => mul_le_mul_of_nonneg_left (fwdMatPow_le_const hP hrow hM hr_le (k + (K + 1)) i)
        (div_nonneg (poissonTail_nonneg hu) hμ.le)
  have hrem : (∑' k : ℕ, poissonTail (k + (K + 1)) (μ * T)) = cumRewardTail K (μ * T) := by
    have hp := (Summable.sum_add_tsum_nat_add (K + 1) (poissonTail_summable hu)).trans
      (poissonTail_tsum_eq_u hu)
    exact eq_sub_of_add_eq' hp
  have hrhs_eq : (∑' k : ℕ, poissonTail (k + (K + 1)) (μ * T) / μ) * M =
      (M / μ) * cumRewardTail K (μ * T) := by
    rw [tsum_div_const, hrem]
    ring
  have hMmu : 0 ≤ M / μ := div_nonneg hM hμ.le
  have htail_ub : (M / μ) * cumRewardTail K (μ * T) ≤ (M / μ) * tail_hi :=
    mul_le_mul_of_nonneg_left htail hMmu
  calc
    (∑' k : ℕ, (poissonTail k (μ * T) / μ) * fwdMatPow P k r i)
        = (∑ k ∈ Finset.range (K + 1), (poissonTail k (μ * T) / μ) * fwdMatPow P k r i) +
            ∑' k : ℕ, (poissonTail (k + (K + 1)) (μ * T) / μ) * fwdMatPow P (k + (K + 1)) r i :=
          hsplit.symm
    _ ≤ U i + (M / μ) * tail_hi :=
          add_le_add (hU i) (htail_le.trans ((hrhs_eq ▸ htail_ub)))

end CumulativePoisson

/-! ## Section 3: Monotone Bellman operators for DTMC & MDP (Interval Iteration & OVI) -/

section BellmanMDP

/-- Maximizing Bellman operator over finite nonempty action sets `Fin (A i + 1)`:
when `goal i`, value is clamped to `1`; otherwise `max_a (r i a + ∑ j, P i a j * v j)`. -/
def bellmanMax {N : ℕ} (A : Fin N → ℕ)
    (P : (i : Fin N) → Fin (A i + 1) → Fin N → ℝ)
    (r : (i : Fin N) → Fin (A i + 1) → ℝ)
    (goal : Fin N → Bool) (v : Fin N → ℝ) (i : Fin N) : ℝ :=
  if goal i then 1
  else Finset.univ.sup' ⟨0, Finset.mem_univ _⟩ fun a => r i a + ∑ j : Fin N, P i a j * v j

/-- Minimizing Bellman operator over finite nonempty action sets `Fin (A i + 1)`:
when `goal i`, value is clamped to `1`; otherwise `min_a (r i a + ∑ j, P i a j * v j)`. -/
def bellmanMin {N : ℕ} (A : Fin N → ℕ)
    (P : (i : Fin N) → Fin (A i + 1) → Fin N → ℝ)
    (r : (i : Fin N) → Fin (A i + 1) → ℝ)
    (goal : Fin N → Bool) (v : Fin N → ℝ) (i : Fin N) : ℝ :=
  if goal i then 1
  else Finset.univ.inf' ⟨0, Finset.mem_univ _⟩ fun a => r i a + ∑ j : Fin N, P i a j * v j

theorem bellmanMax_mono {N : ℕ} (A : Fin N → ℕ)
    {P : (i : Fin N) → Fin (A i + 1) → Fin N → ℝ}
    (hP : ∀ i a j, 0 ≤ P i a j)
    (r : (i : Fin N) → Fin (A i + 1) → ℝ)
    (goal : Fin N → Bool) {v₁ v₂ : Fin N → ℝ} (hv : ∀ i, v₁ i ≤ v₂ i) :
    ∀ i, bellmanMax A P r goal v₁ i ≤ bellmanMax A P r goal v₂ i := by
  intro i
  unfold bellmanMax
  split_ifs
  · exact le_rfl
  · refine Finset.sup'_le _ _ fun a _ => ?_
    have hle : r i a + ∑ j : Fin N, P i a j * v₁ j ≤ r i a + ∑ j : Fin N, P i a j * v₂ j :=
      add_le_add le_rfl (Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hv j) (hP i a j))
    exact hle.trans (Finset.le_sup' (fun b => r i b + ∑ j : Fin N, P i b j * v₂ j) (Finset.mem_univ a))

theorem bellmanMin_mono {N : ℕ} (A : Fin N → ℕ)
    {P : (i : Fin N) → Fin (A i + 1) → Fin N → ℝ}
    (hP : ∀ i a j, 0 ≤ P i a j)
    (r : (i : Fin N) → Fin (A i + 1) → ℝ)
    (goal : Fin N → Bool) {v₁ v₂ : Fin N → ℝ} (hv : ∀ i, v₁ i ≤ v₂ i) :
    ∀ i, bellmanMin A P r goal v₁ i ≤ bellmanMin A P r goal v₂ i := by
  intro i
  unfold bellmanMin
  split_ifs
  · exact le_rfl
  · refine Finset.le_inf' _ _ fun a _ => ?_
    have hinf : (Finset.univ.inf' ⟨0, Finset.mem_univ _⟩ fun b => r i b + ∑ j : Fin N, P i b j * v₁ j) ≤
        r i a + ∑ j : Fin N, P i a j * v₁ j :=
      Finset.inf'_le _ (Finset.mem_univ a)
    exact hinf.trans (add_le_add le_rfl
      (Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hv j) (hP i a j)))

theorem bellmanMax_nonneg {N : ℕ} (A : Fin N → ℕ)
    {P : (i : Fin N) → Fin (A i + 1) → Fin N → ℝ}
    {r : (i : Fin N) → Fin (A i + 1) → ℝ}
    (hP : ∀ i a j, 0 ≤ P i a j) (hr : ∀ i a, 0 ≤ r i a)
    (goal : Fin N → Bool) {v : Fin N → ℝ} (hv : ∀ i, 0 ≤ v i) :
    ∀ i, 0 ≤ bellmanMax A P r goal v i := by
  intro i
  unfold bellmanMax
  split_ifs
  · norm_num
  · have h0 : 0 ≤ r i 0 + ∑ j : Fin N, P i 0 j * v j :=
      add_nonneg (hr i 0) (Finset.sum_nonneg fun j _ => mul_nonneg (hP i 0 j) (hv j))
    exact h0.trans (Finset.le_sup' (fun b => r i b + ∑ j : Fin N, P i b j * v j) (Finset.mem_univ 0))

theorem bellmanMin_nonneg {N : ℕ} (A : Fin N → ℕ)
    {P : (i : Fin N) → Fin (A i + 1) → Fin N → ℝ}
    {r : (i : Fin N) → Fin (A i + 1) → ℝ}
    (hP : ∀ i a j, 0 ≤ P i a j) (hr : ∀ i a, 0 ≤ r i a)
    (goal : Fin N → Bool) {v : Fin N → ℝ} (hv : ∀ i, 0 ≤ v i) :
    ∀ i, 0 ≤ bellmanMin A P r goal v i := by
  intro i
  unfold bellmanMin
  split_ifs
  · norm_num
  · refine Finset.le_inf' _ _ fun a _ => ?_
    exact add_nonneg (hr i a) (Finset.sum_nonneg fun j _ => mul_nonneg (hP i a j) (hv j))

/-- Abstract one-sided lower iteration soundness for any pointwise monotone operator `T`:
if `T v_star ≤ v_star`, `L 0 ≤ v_star`, and `L (k + 1) ≤ T (L k)`, then `L k ≤ v_star` for all `k`. -/
theorem monotone_iter_lower_sound {N : ℕ} (T : (Fin N → ℝ) → (Fin N → ℝ))
    (hMono : ∀ ⦃u v : Fin N → ℝ⦄, (∀ i, u i ≤ v i) → ∀ i, T u i ≤ T v i)
    {v_star : Fin N → ℝ} (hv_super : ∀ i, T v_star i ≤ v_star i)
    (L : ℕ → Fin N → ℝ) (hL0 : ∀ i, L 0 i ≤ v_star i)
    (hL_step : ∀ k i, L (k + 1) i ≤ T (L k) i) :
    ∀ k i, L k i ≤ v_star i := by
  intro k
  induction k with
  | zero => exact hL0
  | succ k ih =>
      intro i
      exact (hL_step k i).trans ((hMono ih i).trans (hv_super i))

/-- Abstract one-sided upper iteration soundness (order dual of `monotone_iter_lower_sound`). -/
theorem monotone_iter_upper_sound {N : ℕ} (T : (Fin N → ℝ) → (Fin N → ℝ))
    (hMono : ∀ ⦃u v : Fin N → ℝ⦄, (∀ i, u i ≤ v i) → ∀ i, T u i ≤ T v i)
    {v_star : Fin N → ℝ} (hv_sub : ∀ i, v_star i ≤ T v_star i)
    (U : ℕ → Fin N → ℝ) (hU0 : ∀ i, v_star i ≤ U 0 i)
    (hU_step : ∀ k i, T (U k) i ≤ U (k + 1) i) :
    ∀ k i, v_star i ≤ U k i := by
  intro k
  induction k with
  | zero => exact hU0
  | succ k ih =>
      intro i
      exact (hv_sub i).trans ((hMono ih i).trans (hU_step k i))

/-- Abstract single-sweep inductive upper invariant from `0` for any pointwise monotone `T`. -/
theorem monotone_ovi_upper_sound {N : ℕ} (T : (Fin N → ℝ) → (Fin N → ℝ))
    (hMono : ∀ ⦃u v : Fin N → ℝ⦄, (∀ i, u i ≤ v i) → ∀ i, T u i ≤ T v i)
    (U : Fin N → ℝ) (hU_nn : ∀ i, 0 ≤ U i) (hU_ind : ∀ i, T U i ≤ U i) :
    ∀ k i, Nat.iterate T k (fun _ => 0) i ≤ U i := by
  intro k
  induction k with
  | zero => exact hU_nn
  | succ k ih =>
      intro i
      rw [Function.iterate_succ_apply']
      exact (hMono ih i).trans (hU_ind i)

/-- Downward-rounded Interval / Value Iteration soundness for maximizing Bellman operator:
if `L 0 ≤ v*` (`0 ≤ v*` when `L 0 = 0`) and `L (k + 1) ≤ bellmanMax ... (L k)`, then every
super-fixpoint `v*` (`bellmanMax v* ≤ v*`) upper-bounds `L k` for all `k`. -/
theorem bellmanMax_lower_iter_sound {N : ℕ} (A : Fin N → ℕ)
    {P : (i : Fin N) → Fin (A i + 1) → Fin N → ℝ}
    (hP : ∀ i a j, 0 ≤ P i a j) (r : (i : Fin N) → Fin (A i + 1) → ℝ)
    (goal : Fin N → Bool) {v_star : Fin N → ℝ}
    (hv_super : ∀ i, bellmanMax A P r goal v_star i ≤ v_star i)
    (L : ℕ → Fin N → ℝ)
    (hL0 : ∀ i, L 0 i ≤ v_star i)
    (hL_step : ∀ k i, L (k + 1) i ≤ bellmanMax A P r goal (L k) i) :
    ∀ k i, L k i ≤ v_star i :=
  monotone_iter_lower_sound (bellmanMax A P r goal)
    (fun _ _ h => bellmanMax_mono A hP r goal h) hv_super L hL0 hL_step

/-- Downward-rounded Interval / Value Iteration soundness for minimizing Bellman operator. -/
theorem bellmanMin_lower_iter_sound {N : ℕ} (A : Fin N → ℕ)
    {P : (i : Fin N) → Fin (A i + 1) → Fin N → ℝ}
    (hP : ∀ i a j, 0 ≤ P i a j) (r : (i : Fin N) → Fin (A i + 1) → ℝ)
    (goal : Fin N → Bool) {v_star : Fin N → ℝ}
    (hv_super : ∀ i, bellmanMin A P r goal v_star i ≤ v_star i)
    (L : ℕ → Fin N → ℝ)
    (hL0 : ∀ i, L 0 i ≤ v_star i)
    (hL_step : ∀ k i, L (k + 1) i ≤ bellmanMin A P r goal (L k) i) :
    ∀ k i, L k i ≤ v_star i :=
  monotone_iter_lower_sound (bellmanMin A P r goal)
    (fun _ _ h => bellmanMin_mono A hP r goal h) hv_super L hL0 hL_step

/-- Upward-rounded Interval Iteration soundness for maximizing Bellman operator:
if `v* ≤ U 0` and `bellmanMax ... (U k) ≤ U (k + 1)`, then every sub-fixpoint `v*`
(`v* ≤ bellmanMax v*`) satisfies `v* ≤ U k` for all `k`. -/
theorem bellmanMax_upper_iter_sound {N : ℕ} (A : Fin N → ℕ)
    {P : (i : Fin N) → Fin (A i + 1) → Fin N → ℝ}
    (hP : ∀ i a j, 0 ≤ P i a j) (r : (i : Fin N) → Fin (A i + 1) → ℝ)
    (goal : Fin N → Bool) {v_star : Fin N → ℝ}
    (hv_sub : ∀ i, v_star i ≤ bellmanMax A P r goal v_star i)
    (U : ℕ → Fin N → ℝ)
    (hU0 : ∀ i, v_star i ≤ U 0 i)
    (hU_step : ∀ k i, bellmanMax A P r goal (U k) i ≤ U (k + 1) i) :
    ∀ k i, v_star i ≤ U k i :=
  monotone_iter_upper_sound (bellmanMax A P r goal)
    (fun _ _ h => bellmanMax_mono A hP r goal h) hv_sub U hU0 hU_step

/-- Upward-rounded Interval Iteration soundness for minimizing Bellman operator. -/
theorem bellmanMin_upper_iter_sound {N : ℕ} (A : Fin N → ℕ)
    {P : (i : Fin N) → Fin (A i + 1) → Fin N → ℝ}
    (hP : ∀ i a j, 0 ≤ P i a j) (r : (i : Fin N) → Fin (A i + 1) → ℝ)
    (goal : Fin N → Bool) {v_star : Fin N → ℝ}
    (hv_sub : ∀ i, v_star i ≤ bellmanMin A P r goal v_star i)
    (U : ℕ → Fin N → ℝ)
    (hU0 : ∀ i, v_star i ≤ U 0 i)
    (hU_step : ∀ k i, bellmanMin A P r goal (U k) i ≤ U (k + 1) i) :
    ∀ k i, v_star i ≤ U k i :=
  monotone_iter_upper_sound (bellmanMin A P r goal)
    (fun _ _ h => bellmanMin_mono A hP r goal h) hv_sub U hU0 hU_step

/-- Single-sweep Optimistic Value Iteration (OVI) inductive upper certificate (`bellmanMax`):
if `0 ≤ U` and a single `FE_UPWARD` Bellman sweep confirms `bellmanMax ... U ≤ U`, then `U`
upper-bounds every exact value-iteration iterate from `0` (hence the least fixpoint `v* = sup_k B^k 0`). -/
theorem ovi_upper_certificate_max {N : ℕ} (A : Fin N → ℕ)
    {P : (i : Fin N) → Fin (A i + 1) → Fin N → ℝ}
    (hP : ∀ i a j, 0 ≤ P i a j) (r : (i : Fin N) → Fin (A i + 1) → ℝ)
    (goal : Fin N → Bool) (U : Fin N → ℝ)
    (hU_nn : ∀ i, 0 ≤ U i)
    (hU_ind : ∀ i, bellmanMax A P r goal U i ≤ U i) :
    ∀ k i, Nat.iterate (bellmanMax A P r goal) k (fun _ => 0) i ≤ U i :=
  monotone_ovi_upper_sound (bellmanMax A P r goal)
    (fun _ _ h => bellmanMax_mono A hP r goal h) U hU_nn hU_ind

/-- Single-sweep Optimistic Value Iteration (OVI) inductive upper certificate (`bellmanMin`). -/
theorem ovi_upper_certificate_min {N : ℕ} (A : Fin N → ℕ)
    {P : (i : Fin N) → Fin (A i + 1) → Fin N → ℝ}
    (hP : ∀ i a j, 0 ≤ P i a j) (r : (i : Fin N) → Fin (A i + 1) → ℝ)
    (goal : Fin N → Bool) (U : Fin N → ℝ)
    (hU_nn : ∀ i, 0 ≤ U i)
    (hU_ind : ∀ i, bellmanMin A P r goal U i ≤ U i) :
    ∀ k i, Nat.iterate (bellmanMin A P r goal) k (fun _ => 0) i ≤ U i :=
  monotone_ovi_upper_sound (bellmanMin A P r goal)
    (fun _ _ h => bellmanMin_mono A hP r goal h) U hU_nn hU_ind

end BellmanMDP

/-! ## Section 4: Infinite-state CTMC finite-frontier truncation enclosure -/

section InfiniteTruncation

/-- Combining a sound directed-rounded bracket `[L_goal, U_goal]` for trajectories reaching
goal states inside the truncated finite state space and an upper bound `U_esc` for probability
escaping to the truncated frontier `ESC` yields a certified bracket `[L_goal, U_goal + U_esc]`
for the true infinite-state reachability probability `p_true`. -/
theorem infinite_truncation_enclosure {p_goal_in p_esc p_true L_goal U_goal U_esc : ℝ}
    (hgoal_lo : L_goal ≤ p_goal_in)
    (hgoal_hi : p_goal_in ≤ U_goal)
    (hesc_hi : p_esc ≤ U_esc)
    (htrue_lo : p_goal_in ≤ p_true)
    (htrue_hi : p_true ≤ p_goal_in + p_esc) :
    L_goal ≤ p_true ∧ p_true ≤ U_goal + U_esc :=
  ⟨hgoal_lo.trans htrue_lo, htrue_hi.trans (add_le_add hgoal_hi hesc_hi)⟩

end InfiniteTruncation

/-- A Bellman maximum on active states. Killed successors contribute their
fixed boundary payoff to the immediate term. -/
def killedMax {N : ℕ} (A : Fin N → ℕ)
    (P : (i : Fin N) → Fin (A i + 1) → Fin N → ℝ)
    (r : (i : Fin N) → Fin (A i + 1) → ℝ) :=
  bellmanMax A P r (fun _ => false)

theorem killedMax_residual_repair {N : ℕ} (A : Fin N → ℕ)
    (P : (i : Fin N) → Fin (A i + 1) → Fin N → ℝ)
    (r w : (i : Fin N) → Fin (A i + 1) → ℝ) (x h : Fin N → ℝ)
    (α : ℝ) (hα : 0 ≤ α) (hp : ∀ i a j, 0 ≤ P i a j)
    (hn : ∀ i, 0 ≤ x i + α * h i)
    (hr : ∀ i a, r i a + ∑ j, P i a j * x j - x i ≤ α * w i a)
    (hd : ∀ i a, w i a ≤ h i - ∑ j, P i a j * h j) :
    let U := fun i => x i + α * h i
    (∀ i, killedMax A P r U i ≤ U i) ∧
    (∀ k i, Nat.iterate (killedMax A P r) k (fun _ => 0) i ≤ U i) := by
  dsimp only
  constructor <;> try apply ovi_upper_certificate_max A hp r (fun _ => false) _ hn
  all_goals
    intro i
    simp only [killedMax, bellmanMax, Bool.false_eq_true, ite_false]
    apply Finset.sup'_le
    intro a _
    simp_rw [mul_add, show ∀ j, P i a j * (α * h j) = α * (P i a j * h j) by intro; ring]
    rw [Finset.sum_add_distrib, ← Finset.mul_sum]
    linarith [hr i a, mul_le_mul_of_nonneg_left (hd i a) hα]

theorem simplex_row_bounds {N : ℕ} (q l u v : Fin N → ℝ) (c : ℝ)
    (hm : ∑ j, q j = 1) (hl : ∀ j, l j ≤ q j) (hu : ∀ j, q j ≤ u j) :
    c + ∑ j, (if c ≤ v j then l j else u j) * (v j - c) ≤ ∑ j, q j * v j
    ∧ ∑ j, q j * v j ≤ c + ∑ j, (if c ≤ v j then u j else l j) * (v j - c) := by
  have eqn : ∑ j, q j * v j = c + ∑ j, q j * (v j - c) := by
    simp_rw [mul_sub]
    rw [Finset.sum_sub_distrib, ← Finset.sum_mul, hm]
    ring
  rw [eqn]
  constructor <;> refine add_le_add le_rfl ?_ <;> apply Finset.sum_le_sum <;> intro j _
  · split_ifs with hj
    · exact mul_le_mul_of_nonneg_right (hl j) (sub_nonneg.mpr hj)
    · exact mul_le_mul_of_nonpos_right (hu j) (by linarith)
  · split_ifs with hj
    · exact mul_le_mul_of_nonneg_right (hu j) (sub_nonneg.mpr hj)
    · exact mul_le_mul_of_nonpos_right (hl j) (by linarith)

theorem binary_split (p v₁ v₂ : ℝ) :
    p * v₁ + (1 - p) * v₂ = v₂ + p * (v₁ - v₂) := by ring

theorem regenerative_enclosure {s sl su c cl cu H : ℝ}
    (hs : 0 < sl) (hsl : sl ≤ s) (hsu : s ≤ su) (hc : 0 ≤ c)
    (hcl : cl ≤ c) (hcu : c ≤ cu) (he : H = c + (1 - s) * H) :
    cl / su ≤ H ∧ H ≤ cu / sl := by
  have hs' := hs.trans_le hsl
  have eqn : H * s = c := by linarith
  have hn : 0 ≤ H := nonneg_of_mul_nonneg_left (eqn.symm ▸ hc) hs'
  constructor
  · apply (div_le_iff₀ (hs'.trans_le hsu)).2
    exact hcl.trans (eqn ▸ mul_le_mul_of_nonneg_left hsu hn)
  · apply (le_div_iff₀ hs).2
    exact (mul_le_mul_of_nonneg_left hsl hn).trans (eqn.symm ▸ hcu)

/-- With k fair-coin transitions left, an excursion exits only after k
successes. Its expected length includes the initial split step. -/
def excursion : ℕ → ℝ × ℝ
  | 0 => (1, 1)
  | k+1 => ((excursion k).1 / 2, (3 + (excursion k).2) / 2)

theorem excursion_moments (k : ℕ) :
    (excursion k).1 = (1/2 : ℝ)^k ∧ (excursion k).2 = 3 - 2*(1/2 : ℝ)^k := by
  induction k with
  | zero => norm_num [excursion]
  | succ k ih => constructor <;> simp [excursion, ih.1, ih.2, pow_succ] <;> ring

theorem haddad_expected_steps (N : ℕ) (H : ℝ)
    (he : H = (excursion (N-1)).2 + (1 - (excursion (N-1)).1) * H) :
    H = 3 * 2^(N-1) - 2 := by
  obtain ⟨hs,hc⟩ := excursion_moments (N-1)
  rw [hs,hc, div_pow, one_pow] at he
  field_simp at he
  linarith

/-- Derive the split-state value directly from the two local Bellman chains.
Index zero denotes an absorbing endpoint on each branch. -/
theorem haddad_from_rows (N : ℕ) (H p : ℝ) (L R : ℕ → ℝ)
    (hl : L 0 = 0) (hr : R 0 = 0)
    (ls : ∀ k < N-1, L (k+1) = 1 + (L k + H)/2)
    (rs : ∀ k < N-1, R (k+1) = 1 + (R k + H)/2)
    (splitRow : H = 1 + p * L (N-1) + (1-p) * R (N-1)) :
    H = 3 * 2^(N-1) - 2 := by
  have branch (V : ℕ → ℝ) (h₀ : V 0 = 0)
      (step : ∀ k < N-1, V (k+1) = 1 + (V k + H)/2) :
      ∀ k ≤ N-1, V k = (1 - (1/2 : ℝ)^k) * (H+2) := by
    intro k
    induction k with
    | zero => simp [h₀]
    | succ k ih =>
      intro h
      rw [step k (by omega), ih (by omega), pow_succ]
      ring
  apply haddad_expected_steps N
  obtain ⟨hs,hc⟩ := excursion_moments (N-1)
  rw [hs,hc]
  rw [branch L hl ls _ le_rfl, branch R hr rs _ le_rfl] at splitRow
  linarith

theorem haddad_expected_steps_100 (H : ℝ)
    (he : H = (excursion 99).2 + (1 - (excursion 99).1) * H) :
    H = 1901475900342344102245054808062 := by
  rw [haddad_expected_steps 100 H he]
  norm_num

/-- Lower bound along either branch from its terminal boundary to the split. -/
theorem haddad_branch_lower (V : ℕ → ℝ) (H : ℝ) (hb : 0 ≤ V 0)
    (hstep : ∀ k < 99, (V k + H)/2 ≤ V (k+1)) :
    ∀ k ≤ 99, (1 - (1/2 : ℝ)^k) * H ≤ V k := by
  intro k
  induction k with
  | zero => simpa using hb
  | succ k ih =>
    intro h
    rw [pow_succ]
    linarith [ih (by omega), hstep k (by omega)]

theorem haddad_no_upper_100 (p q H : ℝ) (L R : ℕ → ℝ)
    (hp : 0 ≤ p) (hq : 0 ≤ q) (hm : p+q = 1 + (1/2 : ℝ)^53)
    (hn : 0 ≤ H) (hl : 0 ≤ L 0) (hr : 0 ≤ R 0)
    (ls : ∀ k < 99, (L k + H)/2 ≤ L (k+1))
    (rs : ∀ k < 99, (R k + H)/2 ≤ R (k+1)) :
    ¬ 1 + p * L 99 + q * R 99 ≤ H := by
  have b := add_le_add (mul_le_mul_of_nonneg_left (haddad_branch_lower L H hl ls 99 le_rfl) hp)
                       (mul_le_mul_of_nonneg_left (haddad_branch_lower R H hr rs 99 le_rfl) hq)
  rw [← add_mul, hm] at b
  norm_num at b
  intro contra
  linarith


/-! ## Continuous-time transport and sparse trajectory certificates -/

section ContinuousTime

abbrev State (N : ℕ) := Fin N → ℝ
abbrev Operator (N : ℕ) := State N →L[ℝ] State N

local instance {n : ℕ} : NormedAlgebra ℚ (Operator n) := NormedAlgebra.restrictScalars ℚ ℝ _

variable {N : ℕ} (P : Fin N → Fin N → ℝ)

def transitionOp : Operator N :=
  ContinuousLinearMap.pi fun i => ∑ j, P i j • ContinuousLinearMap.proj j

theorem transitionOp_apply (v : State N) (i : Fin N) :
    transitionOp P v i = fwdMatMul P v i := by
  simp [transitionOp, fwdMatMul]

theorem transitionOp_pow (k : ℕ) (v : State N) :
    (transitionOp P ^ k) v = fwdMatPow P k v := by
  induction k with
  | zero => rfl
  | succ k ih =>
    ext i
    rw [pow_succ', mul_apply_eq_comp, ih, transitionOp_apply]
    rfl

def generatorOp (μ : ℝ) : Operator N := μ • (transitionOp P - 1)

def fwdUniformized (μ t : ℝ) (v : State N) : State N :=
  NormedSpace.exp (t • generatorOp P μ) v

theorem fwdUniformized_series (μ t : ℝ) (v : State N) (i : Fin N) :
    HasSum (fun k => poissonWeight k (μ*t) * fwdMatPow P k v i)
      (fwdUniformized P μ t v i) := by
  let u := μ*t
  let A := transitionOp P
  have he : t • generatorOp P μ = algebraMap ℝ (Operator N) (-u) + u • A := by
    simp [generatorOp, Algebra.algebraMap_eq_smul_one, u, A, smul_smul, mul_comm, sub_eq_add_neg, add_comm]
  have hc := Algebra.commutes (A := Operator N) (-u) (u • A)
  rw [fwdUniformized, he, NormedSpace.exp_add_of_commute hc, ← NormedSpace.algebraMap_exp_comm,
    ← Real.exp_eq_exp_ℝ, Algebra.algebraMap_eq_smul_one, mul_apply_eq_comp]
  let E := (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin N => ℝ) i).comp
    (ContinuousLinearMap.apply ℝ (State N) v)
  have hs := (E.hasSum (NormedSpace.exp_series_hasSum_exp' (𝕂 := ℝ) (u • A))).mul_left
    (Real.exp (-u))
  convert hs using 1
  · ext k
    simp [E, smul_pow, A, transitionOp_pow, poissonWeight, u, div_eq_mul_inv]
    ring
  · rfl

variable {P}
variable (hP : ∀ i j, 0 ≤ P i j) (hr : ∀ i, ∑ j, P i j ≤ 1)

include hP in
theorem fwdUniformized_nonneg {μ t : ℝ} (hm : 0 ≤ μ) (ht : 0 ≤ t) {v : State N}
    (hv : 0 ≤ v) : 0 ≤ fwdUniformized P μ t v := by
  intro i
  rw [← (fwdUniformized_series P μ t v i).tsum_eq]
  exact tsum_nonneg fun k => mul_nonneg (poissonWeight_nonneg (mul_nonneg hm ht))
    (fwdMatPow_nonneg hP hv k i)

include hP in
theorem fwdUniformized_mono {μ t : ℝ} (hm : 0 ≤ μ) (ht : 0 ≤ t) {v w : State N}
    (hw : v ≤ w) : fwdUniformized P μ t v ≤ fwdUniformized P μ t w := by
  intro i
  apply hasSum_le _ (fwdUniformized_series P μ t v i) (fwdUniformized_series P μ t w i)
  exact fun k => mul_le_mul_of_nonneg_left (fwdMatPow_mono hP hw k i)
    (poissonWeight_nonneg (mul_nonneg hm ht))

include hP hr in
theorem fwdUniformized_contraction {μ t : ℝ} (hm : 0 ≤ μ) (ht : 0 ≤ t) (v : State N) :
    ‖fwdUniformized P μ t v‖ ≤ ‖v‖ := by
  apply (pi_norm_le_iff_of_nonneg (norm_nonneg v)).2
  intro i
  rw [← (fwdUniformized_series P μ t v i).tsum_eq]
  have hp := (poissonWeight_summable (μ*t)).hasSum.mul_right ‖v‖
  rw [poissonWeight_tsum_eq_one, one_mul] at hp
  have hb (k : ℕ) : ‖poissonWeight k (μ*t) * fwdMatPow P k v i‖ ≤
      poissonWeight k (μ*t) * ‖v‖ := by
    rw [norm_mul, Real.norm_of_nonneg (poissonWeight_nonneg (mul_nonneg hm ht))]
    apply mul_le_mul_of_nonneg_left _ (poissonWeight_nonneg (mul_nonneg hm ht))
    exact (fwdMatPow_abs_le hP (fun j => norm_le_pi_norm v j) k i).trans
      (by simpa using mul_le_mul_of_nonneg_left (fwdMatPow_le_const hP hr zero_le_one
        (fun _ => le_rfl) k i) (norm_nonneg v))
  exact (norm_tsum_le_tsum_norm (Summable.of_nonneg_of_le (fun _ => norm_nonneg _) hb hp.summable)).trans
    (by rw [← hp.tsum_eq]; exact Summable.tsum_le_tsum hb
          (Summable.of_nonneg_of_le (fun _ => norm_nonneg _) hb hp.summable) hp.summable)

theorem fwdUniformized_semigroup (μ t s : ℝ) (v : State N) :
    fwdUniformized P μ (t+s) v = fwdUniformized P μ t (fwdUniformized P μ s v) := by
  simp only [fwdUniformized, add_smul, NormedSpace.exp_add_of_commute
    (((Commute.refl (generatorOp P μ)).smul_left t).smul_right s), mul_apply_eq_comp]

theorem fwdUniformized_hasDerivAt (μ t : ℝ) (v : State N) :
    HasDerivAt (fun s => fwdUniformized P μ s v)
      (generatorOp P μ (fwdUniformized P μ t v)) t := by
  simpa [fwdUniformized, mul_apply_eq_comp] using
    (hasDerivAt_exp_smul_const' (generatorOp P μ) t).clm_apply (hasDerivAt_const t v)

/-- Transport of the error on one smooth slab. Applying this identity on each
    open slab allows arbitrary derivative jumps at the partition points. -/
theorem trajectory_defect_identity (A : Operator N) {a b : ℝ} (hab : a ≤ b)
    (w d : ℝ → State N) (hc : ContinuousOn w (Set.Icc a b))
    (hd : ∀ s ∈ Set.Ioo a b, HasDerivAt w (A (w s) + d s) s)
    (hi : IntervalIntegrable (fun s => NormedSpace.exp ((b-s) • A) (d s))
      MeasureTheory.volume a b) :
    w b = NormedSpace.exp ((b-a) • A) (w a) +
      ∫ s in a..b, NormedSpace.exp ((b-s) • A) (d s) := by
  let U := fun s : ℝ => NormedSpace.exp ((b-s) • A)
  have hU (s : ℝ) : HasDerivAt U (-(U s * A)) s := by
    have h : HasDerivAt (fun x : ℝ => b-x) (-1) s := by
      simpa using (hasDerivAt_id s).const_sub b
    simpa [U, Function.comp_def] using (hasDerivAt_exp_smul_const A (b-s)).scomp s h
  have ht := intervalIntegral.integral_eq_sub_of_hasDerivAt_of_le
    (f := fun s => U s (w s)) hab
    ((continuous_iff_continuousAt.2 fun s => (hU s).continuousAt).continuousOn.clm_apply hc)
    (fun s hs => by simpa [mul_apply_eq_comp, map_add] using
      (hU s).clm_apply (hd s hs)) hi
  simp [U] at ht
  rw [ht]
  abel

include hP hr in
theorem trajectory_defect_bound {μ a b : ℝ} (hm : 0 ≤ μ) (hab : a ≤ b)
    (w d : ℝ → State N) (δ : ℝ → ℝ) (hc : ContinuousOn w (Set.Icc a b))
    (hd : ∀ s ∈ Set.Ioo a b, HasDerivAt w (generatorOp P μ (w s) + d s) s)
    (hi : IntervalIntegrable (fun s => fwdUniformized P μ (b-s) (d s)) MeasureTheory.volume a b)
    (hδ : IntervalIntegrable δ MeasureTheory.volume a b)
    (hb : ∀ s ∈ Set.Icc a b, ‖d s‖ ≤ δ s) :
    ‖w b‖ ≤ ‖w a‖ + ∫ s in a..b, δ s := by
  have he := trajectory_defect_identity (generatorOp P μ) hab w d hc hd hi
  change w b = fwdUniformized P μ (b-a) (w a) +
    ∫ s in a..b, fwdUniformized P μ (b-s) (d s) at he
  calc
    ‖w b‖ ≤ ‖fwdUniformized P μ (b-a) (w a)‖ +
      ‖∫ s in a..b, fwdUniformized P μ (b-s) (d s)‖ := he ▸ norm_add_le _ _
    _ ≤ ‖w a‖ + ∫ s in a..b, δ s := add_le_add
      (fwdUniformized_contraction hP hr hm (sub_nonneg.mpr hab) _) <|
      (intervalIntegral.norm_integral_le_integral_norm hab).trans
        (intervalIntegral.integral_mono_on hab hi.norm hδ fun s hs =>
          (fwdUniformized_contraction hP hr hm (sub_nonneg.mpr hs.2) _).trans (hb s hs))

include hP in
theorem trajectory_defect_nonneg {μ a b : ℝ} (hm : 0 ≤ μ) (hab : a ≤ b)
    (w d : ℝ → State N) (hc : ContinuousOn w (Set.Icc a b))
    (hd : ∀ s ∈ Set.Ioo a b, HasDerivAt w (generatorOp P μ (w s) + d s) s)
    (hi : IntervalIntegrable (fun s => fwdUniformized P μ (b-s) (d s)) MeasureTheory.volume a b)
    (hw : 0 ≤ w a) (hb : ∀ s ∈ Set.Icc a b, 0 ≤ d s) : 0 ≤ w b := by
  rw [trajectory_defect_identity (generatorOp P μ) hab w d hc hd hi]
  apply add_nonneg (fwdUniformized_nonneg hP hm (sub_nonneg.mpr hab) hw)
  rw [intervalIntegral.integral_of_le hab]
  apply MeasureTheory.integral_nonneg_of_ae
  apply (MeasureTheory.ae_restrict_iff' measurableSet_Ioc).2
  exact Filter.Eventually.of_forall fun s hs =>
    fwdUniformized_nonneg hP hm (sub_nonneg.mpr hs.2) (hb s ⟨hs.1.le, hs.2⟩)

theorem subtract_trajectories (A : Operator N) (y z : ℝ → State N)
    (s : ℝ) (g v : State N) (hy : HasDerivAt y (A (y s) + g) s)
    (hz : HasDerivAt z v s) :
    HasDerivAt (fun t => y t - z t) (A (y s-z s) + (A (z s)+g-v)) s := by
  convert hy.sub hz using 1
  rw [map_sub]
  abel

theorem compose_defect_slabs (E D : ℕ → ℝ) (m : ℕ)
    (h : ∀ j < m, E (j+1) ≤ E j + D j) :
    E m ≤ E 0 + ∑ j ∈ range m, D j := by
  induction m with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, ← add_assoc]
    exact (h n (by omega)).trans (add_le_add_left (ih fun j hj => h j (by omega)) _)

include hP hr in
theorem transitionOp_norm : ‖transitionOp P‖ ≤ 1 := by
  apply ContinuousLinearMap.opNorm_le_bound _ zero_le_one
  intro v
  rw [one_mul, pi_norm_le_iff_of_nonneg (norm_nonneg v)]
  intro i
  rw [transitionOp_apply]
  have hh := fwdMatPow_abs_le hP (fun j => norm_le_pi_norm v j) 1 i
  exact hh.trans (by
    simpa using mul_le_mul_of_nonneg_left (fwdMatPow_le_const hP hr zero_le_one (fun _ => le_rfl) 1 i) (norm_nonneg v))

def beRatio (x : ℝ) := x/(1+x)
def beMatrix (P : Fin N → Fin N → ℝ) (x : ℝ) : Operator N :=
  (1+x) • (1 - beRatio x • transitionOp P)
def beInverse (P : Fin N → Fin N → ℝ) (x : ℝ) : Operator N :=
  (1+x)⁻¹ • ∑' k : ℕ, (beRatio x • transitionOp P)^k

theorem beMatrix_generator (h μ : ℝ) (hx : 0 ≤ h*μ) :
    beMatrix P (h*μ) = 1 - h • generatorOp P μ := by
  have hs : (1+h*μ) * beRatio (h*μ) = h*μ := by
    unfold beRatio
    field_simp
  rw [beMatrix, smul_sub, smul_smul, hs, generatorOp, smul_smul, smul_sub, add_smul, one_smul]
  abel

include hP hr in
theorem be_summable {x : ℝ} (hx : 0 ≤ x) :
    Summable fun k : ℕ => (beRatio x • transitionOp P)^k := by
  apply summable_geometric_of_norm_lt_one
  have ha : 0 < 1+x := by linarith
  have hb : 0 ≤ beRatio x := div_nonneg hx ha.le
  rw [norm_smul, Real.norm_of_nonneg hb]
  exact (mul_le_mul_of_nonneg_left (transitionOp_norm hP hr) hb).trans_lt
    (by simp [beRatio, div_lt_iff₀ ha])

include hP hr in
theorem beInverse_products {x : ℝ} (hx : 0 ≤ x) :
    beMatrix P x * beInverse P x = 1 ∧ beInverse P x * beMatrix P x = 1 := by
  have hs := be_summable hP hr hx
  have ha : 1+x ≠ 0 := by linarith
  constructor
  · simp [beMatrix, beInverse, hs.one_sub_mul_tsum_pow, ha]
  · simp [beMatrix, beInverse, hs.tsum_pow_mul_one_sub, ha]

include hP hr in
theorem beInverse_nonneg {x : ℝ} (hx : 0 ≤ x) {v : State N} (hv : 0 ≤ v) :
    0 ≤ beInverse P x v := by
  intro i
  let E := (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin N => ℝ) i).comp
    (ContinuousLinearMap.apply ℝ (State N) v)
  have hs := E.hasSum (be_summable hP hr hx).hasSum
  change 0 ≤ (1+x)⁻¹ * E _
  apply mul_nonneg (by positivity)
  rw [← hs.tsum_eq]
  apply tsum_nonneg
  intro k
  simp only [E, smul_pow, ContinuousLinearMap.comp_apply, ContinuousLinearMap.apply_apply,
    ContinuousLinearMap.proj_apply, smul_apply, Pi.smul_apply,
    smul_eq_mul, transitionOp_pow]
  exact mul_nonneg (pow_nonneg (div_nonneg hx (by linarith : 0 ≤ 1+x)) _)
    (fwdMatPow_nonneg hP hv k i)

include hP hr in
theorem beInverse_mono {x : ℝ} (hx : 0 ≤ x) {u v : State N} (hu : u ≤ v) :
    beInverse P x u ≤ beInverse P x v := by
  have ht := beInverse_nonneg hP hr hx (sub_nonneg.mpr hu)
  rwa [map_sub, sub_nonneg] at ht

include hP hr in
theorem beInverse_bracket {x : ℝ} (hx : 0 ≤ x) (l b u : State N)
    (hl : beMatrix P x l ≤ b) (hu : b ≤ beMatrix P x u) :
    l ≤ beInverse P x b ∧ beInverse P x b ≤ u := by
  have he (v : State N) : beInverse P x (beMatrix P x v) = v := by
    change (beInverse P x * beMatrix P x) v = v
    rw [(beInverse_products hP hr hx).2]
    rfl
  simpa only [he] using And.intro (beInverse_mono hP hr hx hl) (beInverse_mono hP hr hx hu)

include hP hr in
theorem beInverse_one {x : ℝ} (hx : 0 ≤ x) :
    beInverse P x (fun _ => 1) ≤ fun _ => 1 := by
  refine (beInverse_bracket hP hr hx 0 (fun _ => 1) (fun _ => 1) (by rw [map_zero]; exact fun _ => zero_le_one) ?_).2
  intro i
  rw [show x = 1*x by simp, beMatrix_generator (P := P) 1 x (by simpa)]
  simp [generatorOp, transitionOp_apply, fwdMatMul]
  nlinarith [hr i]

theorem linear_slab_defect (A : Operator N) (z₀ z₁ g : State N) {h : ℝ} (hh : 0 < h) :
    (∫ s in (0:ℝ)..h, ‖A (z₀ + (s/h) • (z₁-z₀)) + g - h⁻¹ • (z₁-z₀)‖) ≤
      ‖z₀ + h • g - (z₁ - h • A z₁)‖ + (h/2) * ‖A (z₁-z₀)‖ := by
  let e := z₀ + h • g - (z₁ - h • A z₁)
  let q := A (z₁-z₀)
  have hid (s : ℝ) : A (z₀ + (s/h) • (z₁-z₀)) + g - h⁻¹ • (z₁-z₀) =
      h⁻¹ • e - (1-s/h) • q := by
    dsimp [e,q]
    simp only [map_add, map_sub, map_smul, smul_sub, smul_add, smul_smul, inv_mul_cancel₀ hh.ne',
      one_smul, sub_smul]
    abel
  simp_rw [hid]
  have hc : Continuous (fun s : ℝ => ‖h⁻¹ • e - (1-s/h) • q‖) := by fun_prop
  have hm : Continuous (fun s : ℝ => h⁻¹ * ‖e‖ + (1-s/h) * ‖q‖) := by fun_prop
  apply (intervalIntegral.integral_mono_on hh.le (hc.intervalIntegrable ..)
    (hm.intervalIntegrable ..) (fun s hs => ?_)).trans_eq
  · rw [intervalIntegral.integral_add (by apply Continuous.intervalIntegrable; fun_prop) (by apply Continuous.intervalIntegrable; fun_prop),
      intervalIntegral.integral_const, intervalIntegral.integral_mul_const, intervalIntegral.integral_sub (by apply Continuous.intervalIntegrable; fun_prop) (by apply Continuous.intervalIntegrable; fun_prop),
      intervalIntegral.integral_div, integral_id]
    simp [e,q]
    field_simp
    ring
  · apply (norm_sub_le ..).trans
    rw [norm_smul, norm_smul, Real.norm_of_nonneg (inv_nonneg.mpr hh.le),
      Real.norm_of_nonneg (sub_nonneg.mpr ((div_le_one hh).mpr hs.2))]

theorem forward_adjoint_power (k : ℕ) (w v : State N) :
    ∑ i, w i * fwdMatPow P k v i = ∑ i, adjMatPow P k w i * v i := by
  induction k generalizing w with
  | zero => rfl
  | succ k ih =>
    simp only [fwdMatPow, fwdMatMul, Finset.mul_sum]
    rw [Finset.sum_comm]
    have he (j : Fin N) : ∑ i, w i * (P i j * fwdMatPow P k v j) =
        adjMatMul P w j * fwdMatPow P k v j := by
      rw [adjMatMul, Finset.sum_mul]
      apply sum_congr rfl
      intro i _
      ring
    simp_rw [he]
    rw [ih]
    have ha := adjMatPow_add P k 1 w
    simp only [Nat.add_one] at ha
    rw [ha]
    rfl

include hP hr in
theorem forward_adjoint_pairing {μ t : ℝ} (hm : 0 ≤ μ) (ht : 0 ≤ t) (w v : State N) :
    ∑ i, w i * fwdUniformized P μ t v i = ∑ i, uniformizedAdjoint P μ t w i * v i := by
  have hs := hasSum_sum (s := (univ : Finset (Fin N))) fun i _ =>
    (fwdUniformized_series P μ t v i).mul_left (w i)
  have ha := hasSum_sum (s := (univ : Finset (Fin N))) fun i _ =>
    (uniformizedAdjoint_summable hP hr μ t hm ht w i).hasSum.mul_right (v i)
  apply hs.unique
  convert ha using 1
  ext k
  simp only [mul_assoc, mul_left_comm (w _), ← Finset.mul_sum, forward_adjoint_power]
  ring_nf
  rfl

theorem generatorOp_coordinate (μ : ℝ) (v : State N) (i : Fin N) :
    generatorOp P μ v i = ∑ j, (μ * (P i j - if i = j then 1 else 0)) * v j := by
  simp [generatorOp, transitionOp_apply, fwdMatMul, mul_sub, sub_mul, Finset.sum_sub_distrib,
    Finset.mul_sum, mul_assoc]

theorem fwdUniformized_coordinate_deriv (μ t : ℝ) (v : State N) (i : Fin N) :
    HasDerivAt (fun s => fwdUniformized P μ s v i)
      (∑ j, (μ * (P i j - if i = j then 1 else 0)) * fwdUniformized P μ t v j) t := by
  rw [← generatorOp_coordinate]
  exact (ContinuousLinearMap.proj (R := ℝ) i).hasFDerivAt.comp_hasDerivAt t
    (fwdUniformized_hasDerivAt μ t v)

theorem bernstein_defect_bound {m : ℕ} (c : Fin (m+1) → State N) (s : Set.Icc (0:ℝ) 1)
    {D : ℝ} (hc : ∀ j, ‖c j‖ ≤ D) : ‖∑ j : Fin (m+1), bernstein m j s • c j‖ ≤ D := by
  calc
    _ ≤ ∑ j : Fin (m+1), ‖bernstein m j s • c j‖ := norm_sum_le _ _
    _ ≤ ∑ j : Fin (m+1), bernstein m j s * D := by
      apply sum_le_sum
      intro j _
      rw [norm_smul, Real.norm_of_nonneg bernstein_nonneg]
      exact mul_le_mul_of_nonneg_left (hc j) bernstein_nonneg
    _ = D := by rw [← Finset.sum_mul, bernstein.probability, one_mul]

include hP hr in
theorem adjoint_weighted_defect {μ a b : ℝ} (hm : 0 ≤ μ) (hab : a ≤ b)
    (π : State N) (w d : ℝ → State N) (hc : ContinuousOn w (Set.Icc a b))
    (hd : ∀ s ∈ Set.Ioo a b, HasDerivAt w (generatorOp P μ (w s) + d s) s)
    (hi : IntervalIntegrable (fun s => fwdUniformized P μ (b-s) (d s)) MeasureTheory.volume a b) :
    ∑ i, π i * w b i = (∑ i, uniformizedAdjoint P μ (b-a) π i * w a i) +
      ∫ s in a..b, ∑ i, uniformizedAdjoint P μ (b-s) π i * d s i := by
  let F : State N →L[ℝ] ℝ := ∑ i, π i • ContinuousLinearMap.proj i
  have hF (v : State N) : F v = ∑ i, π i * v i := by simp [F]
  have he := congrArg F (trajectory_defect_identity (generatorOp P μ) hab w d hc hd hi)
  change F (w b) = F (fwdUniformized P μ (b-a) (w a) + ∫ s in a..b, fwdUniformized P μ (b-s) (d s)) at he
  rw [map_add, ← F.intervalIntegral_comp_comm hi] at he
  simp_rw [hF] at he
  rw [he, ← forward_adjoint_pairing hP hr hm (sub_nonneg.mpr hab)]
  congr 1
  apply intervalIntegral.integral_congr
  intro s hs
  rw [Set.uIcc_of_le hab] at hs
  exact forward_adjoint_pairing hP hr hm (sub_nonneg.mpr hs.2) π (d s)

include hP hr in
theorem piecewise_trajectory_defect (μ : ℝ) (hm : 0 ≤ μ) (t : ℕ → ℝ) (m : ℕ)
    (w d : ℝ → State N) (D : ℕ → ℝ) (ht : Monotone t)
    (hc : ContinuousOn w (Set.Icc (t 0) (t m)))
    (hd : ∀ j < m, ∀ s ∈ Set.Ioo (t j) (t (j+1)),
      HasDerivAt w (generatorOp P μ (w s) + d s) s)
    (hi : ∀ j < m, IntervalIntegrable (fun s => fwdUniformized P μ (t (j+1)-s) (d s))
      MeasureTheory.volume (t j) (t (j+1)))
    (hb : ∀ j < m, ∀ s ∈ Set.Icc (t j) (t (j+1)), ‖d s‖ ≤ D j) :
    ‖w (t m)‖ ≤ ‖w (t 0)‖ + ∑ j ∈ range m, (t (j+1)-t j)*D j := by
  apply compose_defect_slabs (fun j => ‖w (t j)‖)
  intro j hj
  simpa using trajectory_defect_bound hP hr hm (ht (Nat.le_succ j)) w d (fun _ => D j)
    (hc.mono (Set.Icc_subset_Icc (ht (Nat.zero_le _)) (ht hj))) (hd j hj)
    (hi j hj) intervalIntegrable_const (hb j hj)

/-- Degree-elevated derivative coefficient used by the CUDA slab checker.
    Both endpoint differences are zero when their multipliers vanish. -/
def slabDerivative (c : Fin 8 → ℝ) (j : Fin 8) : ℝ :=
  (7-(j:ℝ)) * (c ⟨min (j.val+1) 7, by omega⟩ - c j) +
    (j:ℝ) * (c j - c ⟨j.val-1, by omega⟩)

theorem slabPolynomial_derivative (c : Fin 8 → ℝ) :
    Polynomial.derivative (∑ j : Fin 8, Polynomial.C (c j) * bernsteinPolynomial ℝ 7 j) =
      ∑ j : Fin 8, Polynomial.C (slabDerivative c j) * bernsteinPolynomial ℝ 7 j := by
  simp only [Fin.sum_univ_succ, Fin.isValue, Fin.val_zero, Fin.val_succ, slabDerivative,
    bernsteinPolynomial, Polynomial.derivative_add, Polynomial.derivative_mul, Polynomial.derivative_C,
    Polynomial.derivative_X, Polynomial.derivative_sub, Polynomial.derivative_one, Polynomial.derivative_pow]
  norm_num [Nat.choose, Fin.ext_iff, Polynomial.derivative_ofNat]
  simp only [Polynomial.C_ofNat]
  ring

theorem linear_interpolant_derivative (z₀ z₁ : State N) (h s : ℝ) :
    HasDerivAt (fun r : ℝ => z₀ + (r/h) • (z₁-z₀)) (h⁻¹ • (z₁-z₀)) s := by
  simpa [one_div] using (((hasDerivAt_id s).div_const h).smul_const (z₁-z₀)).const_add z₀

include hP in
theorem trajectory_defect_nonpos {μ a b : ℝ} (hm : 0 ≤ μ) (hab : a ≤ b)
    (w d : ℝ → State N) (hc : ContinuousOn w (Set.Icc a b))
    (hd : ∀ s ∈ Set.Ioo a b, HasDerivAt w (generatorOp P μ (w s) + d s) s)
    (hi : IntervalIntegrable (fun s => fwdUniformized P μ (b-s) (d s)) MeasureTheory.volume a b)
    (hw : w a ≤ 0) (hb : ∀ s ∈ Set.Icc a b, d s ≤ 0) : w b ≤ 0 := by
  have hn := trajectory_defect_nonneg hP hm hab (fun s => -w s) (fun s => -d s) hc.neg
    (fun s hs => by
      rw [map_neg, ← neg_add]
      exact (hd s hs).neg)
    (by
      simp only [fwdUniformized, map_neg]
      exact hi.neg)
    (by simpa using hw) (fun s hs => by simpa using hb s hs)
  simpa using hn

include hP hr in
theorem coordinate_contraction {M μ t : ℝ} (hm : 0 ≤ μ) (ht : 0 ≤ t) {v : State N}
    (hv : ∀ i, |v i| ≤ M) (i : Fin N) : |fwdUniformized P μ t v i| ≤ M := by
  have hM := (abs_nonneg (v i)).trans (hv i)
  exact (norm_le_pi_norm (fwdUniformized P μ t v) i).trans
    ((fwdUniformized_contraction hP hr hm ht v).trans ((pi_norm_le_iff_of_nonneg hM).2 hv))

/-- Integrate the error transported to the same final time on every open slab.
    The derivative of the candidate need not exist at the knots. -/
theorem piecewise_defect_identity (A : Operator N) (m : ℕ) (t : ℕ → ℝ) (ht : Monotone t)
    (w d : ℝ → State N) (hc : ContinuousOn w (Set.Icc (t 0) (t m)))
    (hd : ∀ j < m, ∀ s ∈ Set.Ioo (t j) (t (j+1)), HasDerivAt w (A (w s)+d s) s)
    (hi : ∀ j < m, IntervalIntegrable (fun s => NormedSpace.exp ((t m-s) • A) (d s))
      MeasureTheory.volume (t j) (t (j+1))) :
    w (t m) = NormedSpace.exp ((t m-t 0) • A) (w (t 0)) +
      ∑ j ∈ range m, ∫ s in t j..t (j+1), NormedSpace.exp ((t m-s) • A) (d s) := by
  let U := fun s : ℝ => NormedSpace.exp ((t m-s) • A)
  have hU (s : ℝ) : HasDerivAt U (-(U s * A)) s := by
    have h : HasDerivAt (fun x : ℝ => t m-x) (-1) s := by simpa using (hasDerivAt_id s).const_sub (t m)
    simpa [U, Function.comp_def] using (hasDerivAt_exp_smul_const A (t m-s)).scomp s h
  have he (j : ℕ) (hj : j < m) := intervalIntegral.integral_eq_sub_of_hasDerivAt_of_le
    (f := fun s => U s (w s)) (ht (Nat.le_succ j))
    ((continuous_iff_continuousAt.2 fun s => (hU s).continuousAt).continuousOn.clm_apply
      (hc.mono (Set.Icc_subset_Icc (ht (Nat.zero_le _)) (ht hj))))
    (fun s hs => by simpa [mul_apply_eq_comp, map_add] using (hU s).clm_apply (hd j hj s hs)) (hi j hj)
  rw [sum_congr rfl (fun j hj => he j (mem_range.mp hj)), Finset.sum_range_sub (fun j => U (t j) (w (t j))) m]
  simp [U]

include hP hr in
theorem linear_slab_endpoint {μ h : ℝ} (hm : 0 ≤ μ) (hh : 0 < h)
    (y : ℝ → State N) (z₀ z₁ g : State N) (hc : ContinuousOn y (Set.Icc 0 h))
    (hy : ∀ s ∈ Set.Ioo 0 h, HasDerivAt y (generatorOp P μ (y s)+g) s) :
    ‖y h-z₁‖ ≤ ‖y 0-z₀‖ + (‖z₀ + h • g - (z₁ - h • generatorOp P μ z₁)‖ +
      (h/2)*‖generatorOp P μ (z₁-z₀)‖) := by
  let A := generatorOp P μ
  let z := fun s : ℝ => z₀ + (s/h) • (z₁-z₀)
  let d := fun s : ℝ => A (z s) + g - h⁻¹ • (z₁-z₀)
  have hz : Continuous z := by dsimp [z]; fun_prop
  have hd : Continuous d := (((A.continuous.comp hz).add continuous_const).sub continuous_const)
  have hU : Continuous fun s : ℝ => NormedSpace.exp ((h-s) • A) :=
    (differentiable_exp_smul_const ℝ A).continuous.comp (continuous_const.sub continuous_id)
  have hb := trajectory_defect_bound hP hr hm hh.le (fun s => y s-z s) d (fun s => ‖d s‖)
    (hc.sub hz.continuousOn) (fun s hs => subtract_trajectories A y z s g _ (hy s hs)
      (linear_interpolant_derivative z₀ z₁ h s)) ((hU.clm_apply hd).intervalIntegrable ..)
    (hd.norm.intervalIntegrable ..) (fun _ _ => le_rfl)
  have he := linear_slab_defect A z₀ z₁ g hh
  exact (by simpa [z,hh.ne'] using hb : ‖y h-z₁‖ ≤ ‖y 0-z₀‖ + ∫ s in (0:ℝ)..h, ‖d s‖).trans
    (add_le_add_right he _)

include hP hr in
theorem linear_mesh_endpoint {μ : ℝ} (hm : 0 ≤ μ) (m : ℕ) (h : ℕ → ℝ)
    (Y Z : ℕ → State N) (g : State N) (y : ℕ → ℝ → State N)
    (hh : ∀ j < m, 0 < h j)
    (h0 : ∀ j < m, y j 0 = Y j) (h1 : ∀ j < m, y j (h j) = Y (j+1))
    (hc : ∀ j < m, ContinuousOn (y j) (Set.Icc 0 (h j)))
    (hy : ∀ j < m, ∀ s ∈ Set.Ioo 0 (h j), HasDerivAt (y j) (generatorOp P μ (y j s)+g) s) :
    ‖Y m-Z m‖ ≤ ‖Y 0-Z 0‖ + ∑ j ∈ range m,
      (‖Z j + h j • g - (Z (j+1) - h j • generatorOp P μ (Z (j+1)))‖ +
        (h j/2)*‖generatorOp P μ (Z (j+1)-Z j)‖) := by
  apply compose_defect_slabs (fun j => ‖Y j-Z j‖)
  intro j hj
  simpa only [h0 j hj, h1 j hj] using linear_slab_endpoint hP hr hm (hh j hj) (y j)
    (Z j) (Z (j+1)) g (hc j hj) (hy j hj)


/-- Bernstein representation on the normalized time interval. -/
def slabCurve (c : Fin 8 → State N) (s : ℝ) : State N :=
  ∑ j : Fin 8, (bernsteinPolynomial ℝ 7 j).eval s • c j

def slabVelocity (c : Fin 8 → State N) (j : Fin 8) : State N :=
  fun i => slabDerivative (fun k => c k i) j

theorem slabCurve_deriv (c : Fin 8 → State N) (s : ℝ) :
    HasDerivAt (slabCurve c) (slabCurve (slabVelocity c) s) s := by
  apply hasDerivAt_pi.2
  intro i
  let p := ∑ j : Fin 8, Polynomial.C (c j i) * bernsteinPolynomial ℝ 7 j
  have he (r : ℝ) : slabCurve c r i = p.eval r := by
    simp [slabCurve,p,Finset.sum_apply,Polynomial.eval_finsetSum,mul_comm]
  simp_rw [he]
  convert p.hasDerivAt s using 1
  rw [show p.derivative = _ from slabPolynomial_derivative (fun j => c j i)]
  simp [slabCurve, slabVelocity, Finset.sum_apply,Polynomial.eval_finsetSum,mul_comm]

theorem slabCurve_start (c : Fin 8 → State N) : slabCurve c 0 = c 0 := by
  simp [slabCurve, bernsteinPolynomial.eval_at_0, ite_smul]

theorem slabCurve_end (c : Fin 8 → State N) : slabCurve c 1 = c 7 := by
  have he (j : Fin 8) : j.val = 7 ↔ j=7 := by omega
  simp [slabCurve, bernsteinPolynomial.eval_at_1, he, ite_smul]

include hP hr in
theorem bernstein_slab_endpoint {μ : ℝ} (hm : 0 ≤ μ) (y : ℝ → State N) (c : Fin 8 → State N)
    (hc : ContinuousOn y (Set.Icc 0 1))
    (hy : ∀ s ∈ Set.Ioo 0 1, HasDerivAt y (generatorOp P μ (y s)) s)
    {D : ℝ} (hb : ∀ j, ‖generatorOp P μ (c j) - slabVelocity c j‖ ≤ D) :
    ‖y 1 - c 7‖ ≤ ‖y 0 - c 0‖ + D := by
  let A := generatorOp P μ
  let r := fun j => A (c j) - slabVelocity c j
  have hd (s : ℝ) : A (slabCurve c s) - slabCurve (slabVelocity c) s = slabCurve r s := by
    simp [slabCurve,r,map_sum,map_smul,smul_sub,Finset.sum_sub_distrib]
  have hcont (v : Fin 8 → State N) : Continuous (slabCurve v) :=
    continuous_iff_continuousAt.2 fun s => (slabCurve_deriv v s).continuousAt
  have hU : Continuous fun s : ℝ => NormedSpace.exp ((1-s) • A) :=
    (differentiable_exp_smul_const ℝ A).continuous.comp (continuous_const.sub continuous_id)
  have he := trajectory_defect_bound hP hr hm zero_le_one (fun s => y s - slabCurve c s)
    (slabCurve r) (fun _ => D) (hc.sub (hcont c).continuousOn)
    (fun s hs => by
      have e := (hy s hs).sub (slabCurve_deriv c s)
      change HasDerivAt (y - slabCurve c) _ s
      convert e using 1
      rw [← hd, map_sub]
      abel)
    ((hU.clm_apply (hcont r)).intervalIntegrable ..) intervalIntegrable_const
    (fun s hs => by
      convert bernstein_defect_bound r ⟨s,hs⟩ hb using 1
      simp [slabCurve, bernstein_apply, bernsteinPolynomial])
  simpa [slabCurve_start,slabCurve_end] using he

/-- A certified geometric envelope for the omitted Poisson mass and the
    omitted cumulative rewards. The same ratio bounds every subsequent step. -/
theorem geometric_tail_bounds {f : ℕ → ℝ} {r : ℝ} (hr₀ : 0 ≤ r) (hr₁ : r < 1)
    (hf : ∀ k, 0 ≤ f k) (hstep : ∀ k, f (k+1) ≤ r * f k) :
    (∑' k, f (k+1)) ≤ f 0 * (r / (1-r)) ∧
    (∑' k, ∑' j, f (j+k+2)) ≤ (∑' j, f (j+1)) * (r/(1-r)) := by
  have hpow (k l : ℕ) : f (l+k) ≤ f l * r^k := by
    induction k with
    | zero => simp
    | succ k ih =>
      calc
        _ ≤ r * f (l+k) := hstep _
        _ ≤ r * (f l*r^k) := mul_le_mul_of_nonneg_left ih hr₀
        _ = _ := by rw [pow_succ]; ring
  have hg := hasSum_geometric_of_lt_one hr₀ hr₁
  have hs (n : ℕ) : Summable (fun k => f (n+k)) :=
    Summable.of_nonneg_of_le (fun k => hf _) (fun k => hpow k n) (hg.summable.mul_left _)
  have aux {g : ℕ → ℝ} {C : ℝ} (h : Summable g)
      (hb : ∀ k, g k ≤ C * r^(k+1)) : (∑' k, g k) ≤ C * (r/(1-r)) := by
    have H := (hg.mul_left r).mul_left C
    simp_rw [← pow_succ'] at H
    exact (hasSum_le hb h.hasSum H).trans_eq (by ring)
  have hsum := (hs 1).congr (fun k => congrArg f (Nat.add_comm 1 k))
  constructor
  · exact aux hsum fun k => by simpa using hpow (k+1) 0
  · have hb (k : ℕ) : (∑' j, f (j+k+2)) ≤ (∑' j, f (j+1)) * r^(k+1) := by
      rw [← tsum_mul_right]
      apply Summable.tsum_le_tsum (fun j => by convert hpow (k+1) (j+1) using 2; omega)
        ((hs (k+2)).congr fun j => by congr 1; omega) (hsum.mul_right _)
    exact aux (Summable.of_nonneg_of_le (fun k => tsum_nonneg fun j => hf _) hb <|
      by simpa only [pow_succ',←mul_assoc] using hg.summable.mul_left ((∑' j, f (j+1))*r)) hb

theorem poisson_ratio_bound {K k : ℕ} {u : ℝ} (hu : 0 ≤ u) (hk : K ≤ k) :
    poissonWeight (k+1) u ≤ (u/((K:ℝ)+1)) * poissonWeight k u := by
  have he := succ_mul_poissonWeight k u
  rw [Nat.cast_add_one] at he
  calc
    poissonWeight (k+1) u = u * poissonWeight k u / ((k:ℝ)+1) := by
      apply (eq_div_iff (by positivity)).2
      linarith
    _ ≤ u * poissonWeight k u / ((K:ℝ)+1) := by
      apply div_le_div_of_nonneg_left (mul_nonneg hu (poissonWeight_nonneg hu)) (by positivity)
      exact_mod_cast Nat.succ_le_succ hk
    _ = _ := by ring


include hP hr in
theorem beInverse_geometric {x : ℝ} (hx : 0 ≤ x) (v : State N) (i : Fin N) :
    beInverse P x v i = (1+x)⁻¹ * ∑' k, beRatio x ^ k * fwdMatPow P k v i := by
  let E := (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin N => ℝ) i).comp
    (ContinuousLinearMap.apply ℝ (State N) v)
  have hs := E.hasSum (be_summable hP hr hx).hasSum
  change (1+x)⁻¹ * E _ = _
  rw [← hs.tsum_eq]
  simp [E, smul_pow, transitionOp_pow]

theorem conservative_generator_differences (μ : ℝ) (v : State N) (i : Fin N)
    (hr : ∑ j, P i j = 1) :
    generatorOp P μ v i = μ * ∑ j, P i j * (v j-v i) := by
  simp [generatorOp, transitionOp_apply, fwdMatMul, mul_sub, Finset.sum_sub_distrib,
    ← Finset.sum_mul,hr]


include hP in
/-- Slowing every nonabsorbing state's jump clock gives a lower bound when
    the initial observable is subharmonic for the embedded jump chain. -/
theorem embedded_clock_comparison {H : Fin N → Fin N → ℝ} {μ q t : ℝ}
    (hμ : 0 ≤ μ) (hq : 0 < q) (ht : 0 ≤ t) (hH : ∀ i j, 0 ≤ H i j)
    (β : Fin N → ℝ) (hβ : ∀ i, q ≤ β i) (v : State N)
    (hv : 0 ≤ generatorOp H q v)
    (hclock : ∀ w : State N, ∀ i, generatorOp P μ w i =
      (β i/q) * generatorOp H q w i) :
    fwdUniformized H q t v ≤ fwdUniformized P μ t v := by
  let fast := fun s : ℝ => fwdUniformized P μ s v
  let slow := fun s : ℝ => fwdUniformized H q s v
  let d := fun s : ℝ => generatorOp P μ (slow s) - generatorOp H q (slow s)
  have hfast (s : ℝ) := fwdUniformized_hasDerivAt (P := P) μ s v
  have hslow (s : ℝ) := fwdUniformized_hasDerivAt (P := H) q s v
  have hs : Continuous slow := continuous_iff_continuousAt.2 fun s => (hslow s).continuousAt
  have hd : Continuous d := ((generatorOp P μ).continuous.comp hs).sub ((generatorOp H q).continuous.comp hs)
  have hU : Continuous fun s : ℝ => NormedSpace.exp ((t-s) • generatorOp P μ) :=
    (differentiable_exp_smul_const ℝ (generatorOp P μ)).continuous.comp (continuous_const.sub continuous_id)
  have nonneg (s : ℝ) (h : 0 ≤ s) : 0 ≤ generatorOp H q (slow s) := by
    have he := (hasDerivAt_exp_smul_const (generatorOp H q) s).clm_apply (hasDerivAt_const s v)
    have he' : HasDerivAt slow (fwdUniformized H q s (generatorOp H q v)) s := by
      simpa [slow,fwdUniformized,mul_apply_eq_comp] using he
    rw [(hslow s).unique he']
    exact fwdUniformized_nonneg hH hq.le h hv
  have he := trajectory_defect_nonneg hP hμ ht (fun s => fast s-slow s) d
    (((continuous_iff_continuousAt.2 fun s => (hfast s).continuousAt).sub hs).continuousOn)
    (fun s _ => by
      convert (hfast s).sub (hslow s) using 1
      simp [d,fast,slow,map_sub])
    ((hU.clm_apply hd).intervalIntegrable ..) (by simp [fast,slow,fwdUniformized])
    (fun s hs i => by
      change 0 ≤ generatorOp P μ (slow s) i - generatorOp H q (slow s) i
      rw [hclock,sub_nonneg]
      exact le_mul_of_one_le_left (nonneg s hs.1 i) ((one_le_div hq).2 (hβ i)))
  exact sub_nonneg.mp he

include hP in
theorem constant_drift_majorant {μ T c : ℝ} (hm : 0 ≤ μ) (ht : 0 ≤ T)
    (a b : State N) (ha : a ≤ b)
    (hrow : ∀ i, ∑ j, P i j = 1) (hb : ∀ i, generatorOp P μ b i ≤ c) :
    fwdUniformized P μ T a ≤ b + fun _ => T*c := by
  let one : State N := fun _ => 1
  let v := c • one
  have hv : generatorOp P μ v = 0 := by
    ext i
    rw [conservative_generator_differences μ v i (hrow i)]
    simp [v,one]
  let z := fun s : ℝ => b + s • v
  let y := fun s : ℝ => fwdUniformized P μ s a
  have hz (s : ℝ) : HasDerivAt z v s := by
    simpa [z] using ((hasDerivAt_id s).smul_const v).const_add b
  let d := v - generatorOp P μ b
  have hd (s : ℝ) : HasDerivAt (fun r => z r-y r) (generatorOp P μ (z s-y s) + d) s := by
    convert (hz s).sub (fwdUniformized_hasDerivAt (P := P) μ s a) using 1
    simp [y,z,map_sub,map_add,map_smul,hv,d]
  have hU : Continuous fun s : ℝ => NormedSpace.exp ((T-s) • generatorOp P μ) :=
    (differentiable_exp_smul_const ℝ (generatorOp P μ)).continuous.comp (continuous_const.sub continuous_id)
  have he := trajectory_defect_nonneg hP hm ht (fun s => z s-y s) (fun _ => d)
    ((continuous_iff_continuousAt.2 fun s => (hd s).continuousAt).continuousOn) (fun s _ => hd s)
    ((hU.clm_apply continuous_const).intervalIntegrable ..) (by simpa [y,z,fwdUniformized,sub_nonneg] using ha)
    (fun _ _ i => by simpa [d,v,one,sub_nonneg] using hb i)
  simpa [sub_nonneg,z,y,v,one,Pi.smul_def] using he

end ContinuousTime

end
/-! ## Symbolic cones and stopped policy chains -/

theorem symbolic_cone_induction {S D : Type*} [Preorder D]
    {B : (S → ℝ) → (S → ℝ)} (hB : Monotone B) {γ : D → S → ℝ} (hγ : Monotone γ)
    {F : D → D} {u : D} (hs : B (γ u) ≤ γ (F u)) (hu : F u ≤ u) (hz : 0 ≤ γ u) :
    ∀ k : ℕ, B^[k] 0 ≤ γ u := by
  intro k
  induction k with
  | zero => exact hz
  | succ k ih => exact (Function.iterate_succ_apply' .. ▸ (hB ih).trans (hs.trans (hγ hu)) :
      B^[k+1] 0 ≤ γ u)

def policyStep {S : Type*} [Fintype S] (Q : S → S → ℝ) (G : S → Bool) (v : S → ℝ)
    (s : S) : ℝ := if G s then 1 else ∑ t, Q s t * v t

/-- Restriction of a chosen enabled action to a closed finite subgraph. -/
theorem policy_subgraph_lower_sound {N : ℕ} (A : Fin N → ℕ)
    (P : (i : Fin N) → Fin (A i + 1) → Fin N → ℝ) (hP : ∀ i a j, 0 ≤ P i a j)
    (G : Fin N → Bool) (I : Finset (Fin N)) (π : (s : ↥I) → Fin (A s + 1))
    (closed : ∀ s : ↥I, ∀ t ∉ I, P s (π s) t = 0) (k : ℕ) (s : ↥I) :
    (policyStep (fun i j : ↥I => P i (π i) j) (fun i => G i))^[k] 0 s ≤
      (bellmanMax A P (fun _ _ => 0) G)^[k] 0 s := by
  classical
  induction k generalizing s with
  | zero => exact le_rfl
  | succ k ih =>
    rw [Function.iterate_succ_apply', Function.iterate_succ_apply']
    rw [policyStep, bellmanMax]
    split_ifs with hg
    · exact le_rfl
    · let v := (bellmanMax A P (fun _ _ => 0) G)^[k] 0
      calc
        _ ≤ ∑ j : ↥I, P s (π s) j * v j :=
          sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (ih j) (hP ..)
        _ = ∑ j ∈ I, P s (π s) j * v j := (I.sum_subtype (fun _ => Iff.rfl) (fun j => P s (π s) j * v j)).symm
        _ = ∑ j, P s (π s) j * v j := sum_subset (subset_univ _) fun j _ hj => by
          rw [closed s j hj, zero_mul]
        _ ≤ _ := by simpa only [zero_add] using
                    (le_sup' (fun a => (0:ℝ) + ∑ j, P s a j * v j) (mem_univ (π s)))

/-- A minimum of the limiting hitting probabilities propagates along every
positive edge. Following a strictly decreasing rank forces that minimum to one. -/
theorem policy_rank_almost_sure {S : Type*} [Fintype S] (Q : S → S → ℝ) (G : S → Bool)
    (nonneg : ∀ s t, 0 ≤ Q s t) (mass : ∀ s, G s = false → ∑ t, Q s t = 1)
    (rank : S → ℕ)
    (progress : ∀ s, G s = false → ∃ t, 0 < Q s t ∧ (G t = true ∨ rank t < rank s))
    (s₀ : S) : Tendsto (fun k => (policyStep Q G)^[k] 0 s₀) atTop (𝓝 1) := by
  classical
  let B := policyStep Q G
  let v := fun k : ℕ => B^[k] (0 : S → ℝ)
  have step (k : ℕ) : v (k+1) = B (v k) := Function.iterate_succ_apply' ..
  have monoB : Monotone B := by
    intro x y h s
    simp only [B, policyStep]
    split
    · exact le_rfl
    · exact sum_le_sum fun t _ => mul_le_mul_of_nonneg_left (h t) (nonneg s t)
  have inc (k : ℕ) : v k ≤ v (k+1) := by
    induction k with
    | zero =>
      intro s
      simp [v, B, policyStep]
      split <;> norm_num
    | succ k ih => exact (step k).le.trans ((monoB ih).trans (step (k+1)).ge)
  have cap (k : ℕ) : v k ≤ 1 := by
    induction k with
    | zero => exact zero_le_one
    | succ k ih =>
      rw [step]
      refine (monoB ih).trans ?_
      intro s
      cases h : G s <;> simp [B, policyStep, h, mass s]
  let V := fun s => ⨆ k, v k s
  have lim (s : S) : Tendsto (fun k => v k s) atTop (𝓝 (V s)) :=
    tendsto_atTop_ciSup (monotone_nat_of_le_succ fun k => inc k s)
      ⟨1, by rintro _ ⟨k,rfl⟩; exact cap k s⟩
  have bound (s : S) : V s ≤ 1 := le_of_tendsto (lim s) (.of_forall fun k => cap k s)
  have fix (s : S) : V s = B V s := by
    have shift : Tendsto (fun k => v (k+1) s) atTop (𝓝 (V s)) :=
      (tendsto_add_atTop_iff_nat 1).mpr (lim s)
    apply tendsto_nhds_unique shift
    simp only [step, B, policyStep]
    split
    · exact tendsto_const_nhds
    · exact tendsto_finsetSum _ fun t _ => (lim t).const_mul _
  obtain ⟨s, _, hmin⟩ := univ.exists_min_image V ⟨s₀, mem_univ _⟩
  have low (t : S) := hmin t (mem_univ _)
  have reach (n : ℕ) : ∀ t, rank t = n → V t = V s → V s = 1 := by
    induction n using Nat.strong_induction_on with
    | ind n ih =>
      intro t hr hv
      cases hg : G t with
      | true => simpa [B, policyStep, hg, hv] using fix t
      | false =>
        obtain ⟨j, hj, hprog⟩ := progress t hg
        have z : ∑ j, Q t j * (V j - V s) = 0 := by
          simp only [mul_sub, sum_sub_distrib, ← sum_mul, mass t hg, one_mul]
          have eqn := fix t
          apply sub_eq_zero.mpr
          simpa [B, policyStep, hg, hv] using eqn.symm
        have each := (sum_eq_zero_iff_of_nonneg
          (fun j (_ : j ∈ univ) => mul_nonneg (nonneg t j) (sub_nonneg.mpr (low j)))).mp z
        have eqj : V j = V s := sub_eq_zero.mp ((mul_eq_zero.mp (each j (mem_univ _))).resolve_left hj.ne')
        rcases hprog with hgoal | hlt
        · simpa [B, policyStep, hgoal, eqj] using fix j
        · exact ih (rank j) (hr ▸ hlt) j rfl eqj
  have hone := reach (rank s) s rfl rfl
  have hs₀ : V s₀ = 1 := le_antisymm (bound _) (hone ▸ low _)
  exact hs₀ ▸ lim s₀

/-- A bounded region index assigns each concrete state its least witness region.
The comparison and unit upper bound may be discharged on a larger MDP. -/
theorem symbolic_region_pmax_one {S : Type*} [Fintype S] {m : ℕ}
    (Q : S → S → ℝ) (G : S → Bool) (region : S → Fin (m+1))
    (nonneg : ∀ s t, 0 ≤ Q s t) (mass : ∀ s, G s = false → ∑ t, Q s t = 1)
    (base : ∀ s, region s = 0 → G s = true)
    (desc : ∀ s, region s ≠ 0 → G s = false → ∃ t, 0 < Q s t ∧ region t < region s)
    (s : S) (pmax : ℝ) (upper : pmax ≤ 1)
    (lower : ∀ k : ℕ, (policyStep Q G)^[k] 0 s ≤ pmax) : pmax = 1 := by
  apply le_antisymm upper
  apply le_of_tendsto (policy_rank_almost_sure Q G nonneg mass (fun i => (region i).val) ?_ s)
    (.of_forall lower)
  intro i hi
  have hn : region i ≠ 0 := fun hz => by simpa [hi] using base i hz
  obtain ⟨t, ht, hlt⟩ := desc i hn hi
  exact ⟨t, ht, Or.inr hlt⟩

/-- Reachability defined as the supremum of the finite-horizon Bellman values.
Only the policy rows inside the invariant require a positive progress edge. -/
theorem closed_policy_pmax_one {N : ℕ} (A : Fin N → ℕ)
    (P : (i : Fin N) → Fin (A i + 1) → Fin N → ℝ) (hP : ∀ i a j, 0 ≤ P i a j)
    (G : Fin N → Bool) (mass : ∀ i a, G i = false → ∑ j, P i a j = 1)
    (I : Finset (Fin N)) (π : (s : ↥I) → Fin (A s + 1))
    (closed : ∀ s : ↥I, ∀ t ∉ I, P s (π s) t = 0)
    (rank : ↥I → ℕ) (progress : ∀ s : ↥I, G s = false →
      ∃ t : ↥I, 0 < P s (π s) t ∧ (G t = true ∨ rank t < rank s)) (s : ↥I) :
    (⨆ k : ℕ, (bellmanMax A P (fun _ _ => 0) G)^[k] 0 s) = 1 := by
  classical
  let B := bellmanMax A P (fun _ _ => 0) G
  have upper : B 1 ≤ 1 := by
    intro i
    cases h : G i with
    | true => simp [B, bellmanMax, h]
    | false =>
      simp only [B, bellmanMax, h, Bool.false_eq_true, ↓reduceIte, Pi.one_apply,
        mul_one, zero_add]
      exact sup'_le _ _ fun a _ => (mass i a h).le
  have ub (k : ℕ) : B^[k] 0 ≤ 1 := by
    induction k with
    | zero => exact zero_le_one
    | succ k ih =>
      rw [Function.iterate_succ_apply']
      exact fun i => (bellmanMax_mono A hP (fun _ _ => 0) G ih i).trans (upper i)
  have bdd : BddAbove (Set.range fun k : ℕ => B^[k] 0 s) :=
    ⟨1, by rintro _ ⟨k,rfl⟩; exact ub k s⟩
  apply le_antisymm (ciSup_le fun k => ub k s)
  let Q := fun i j : ↥I => P i (π i) j
  have qm (i : ↥I) (hg : G i = false) : ∑ j, Q i j = 1 := by
    calc
      _ = ∑ j ∈ I, P i (π i) j := (I.sum_subtype (fun _ => Iff.rfl) (P i (π i))).symm
      _ = ∑ j, P i (π i) j := sum_subset (subset_univ _) fun j _ hj => closed i j hj
      _ = 1 := mass _ _ hg
  apply le_of_tendsto (policy_rank_almost_sure Q (fun i => G i) (fun i j => hP i (π i) j)
    qm rank progress s)
  exact .of_forall fun k => (policy_subgraph_lower_sound A P hP G I π closed k s).trans
    (le_ciSup bdd k)

/-- A factored region map on a policy-closed invariant induces a concrete
almost-sure certificate. Regions need only expose their order and the selected
enabled action's positive progress successor. -/
theorem symbolic_partition_pmax_one {N m : ℕ} (A : Fin N → ℕ)
    (P : (i : Fin N) → Fin (A i + 1) → Fin N → ℝ) (hP : ∀ i a j, 0 ≤ P i a j)
    (G : Fin N → Bool) (mass : ∀ i a, G i = false → ∑ j, P i a j = 1)
    (I : Finset (Fin N)) (π : (s : ↥I) → Fin (A s + 1))
    (closed : ∀ s : ↥I, ∀ t ∉ I, P s (π s) t = 0) (region : ↥I → Fin (m+1))
    (base : ∀ s : ↥I, region s = 0 → G s = true)
    (desc : ∀ s : ↥I, region s ≠ 0 → G s = false →
      ∃ t : ↥I, 0 < P s (π s) t ∧ region t < region s) (s₀ : ↥I) :
    (⨆ k : ℕ, (bellmanMax A P (fun _ _ => 0) G)^[k] 0 s₀) = 1 := by
  apply closed_policy_pmax_one A P hP G mass I π closed (fun s => (region s).val) _ s₀
  intro s hg
  have hn : region s ≠ 0 := fun hz => by simpa [hg] using base s hz
  obtain ⟨t, hp, ht⟩ := desc s hn hg
  exact ⟨t, hp, Or.inr ht⟩

/-- A normalized stationary occupation measure cancels the entire bias term.
The drift may be a CTMC generator or a discrete action's expected increment. -/
theorem stationary_bias_enclosure {S : Type*} [Fintype S] (π r drift : S → ℝ)
    (pos : ∀ i, 0 ≤ π i) (mass : ∑ i, π i = 1) (balance : ∑ i, π i * drift i = 0)
    {l u : ℝ} (row : ∀ i, l ≤ r i + drift i ∧ r i + drift i ≤ u) :
    l ≤ ∑ i, π i * r i ∧ ∑ i, π i * r i ≤ u := by
  have lo := sum_le_sum (s := univ) (fun i _ => mul_le_mul_of_nonneg_left (row i).1 (pos i))
  have hi := sum_le_sum (s := univ) (fun i _ => mul_le_mul_of_nonneg_left (row i).2 (pos i))
  simpa only [mul_add, sum_add_distrib, balance, add_zero, ← sum_mul, mass, one_mul] using And.intro lo hi

/-- Finite-horizon bias comparison for translation-equivariant monotone reward
operators, including optimized discrete-time Bellman operators. -/
theorem bias_horizon {S : Type*} (B : (S → ℝ) → S → ℝ) (mono : Monotone B)
    (shift : ∀ v c i, B (fun j => v j + c) i = B v i + c)
    (h : S → ℝ) {l u : ℝ} (row : ∀ i, h i + l ≤ B h i ∧ B h i ≤ h i + u)
    (k : ℕ) : ∀ i, h i + k*l ≤ B^[k] h i ∧ B^[k] h i ≤ h i + k*u := by
  induction k with
  | zero => simp
  | succ k ih =>
    intro i
    have lo := mono (show (fun j => h j + (k:ℝ)*l) ≤ B^[k] h from fun j => (ih j).1) i
    have hi := mono (show B^[k] h ≤ (fun j => h j + (k:ℝ)*u) from fun j => (ih j).2) i
    rw [shift] at lo hi
    rw [Function.iterate_succ_apply']
    push_cast
    constructor <;> linarith [(row i).1, (row i).2]

/-- Indicators for first failure of successive slab-containment tests partition
the escaped paths even when every slab uses a different domain. A test covers
its entire slab, including the projection at the knot. -/
theorem changing_projection_first_exit (inside : ℕ → Bool) (n : ℕ) :
    (if ∀ k < n, inside k = true then (1:ℝ) else 0) +
    ∑ k ∈ range n, (if (∀ j < k, inside j = true) ∧ inside k = false then (1:ℝ) else 0) = 1 := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ]
    have step : (∀ k < n+1, inside k = true) ↔ (∀ k < n, inside k = true) ∧ inside n = true := by
      constructor
      · intro h
        exact ⟨fun k hk => h k (by omega), h n (by omega)⟩
      · rintro ⟨h, hn⟩ k hk
        rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hk) with hlt | rfl
        · exact h k hlt
        · exact hn
    simp only [step]
    by_cases past : ∀ k < n, inside k = true <;> cases now : inside n <;> simp_all

/-- Saturating a nonnegative integer budget is invariant under another
destination charge. It therefore preserves lower thresholds at the cap and
closed upper thresholds one below the cap. -/
theorem budget_saturation (spent cost cap : ℕ) :
    min cap (min cap spent + cost) = min cap (spent + cost) := by omega

/-- A unit-cost hitting-time potential has a multiplicative repair using
only a one-step residual and positivity of the denominator. -/
theorem unit_cost_residual_repair {v pv δ : ℝ} (hδ : δ < 1) (row : 1 + pv ≤ v + δ) :
    1 + pv / (1-δ) ≤ v / (1-δ) := by
  have hp : 0 < 1-δ := by linarith
  field_simp
  nlinarith

/-- Linear Foster drift for the p53 reactions with weight vector
(1,1/1000,1/2000). The nonlinear catalytic death term only improves it. -/
theorem p53_linear_drift (x y z catalytic : ℝ) (hc : 0 ≤ catalytic) :
    90 - (2/1000*x + catalytic) + 11/10*x/1000 -
      93/100*y/2000 - 96/100*z/2000 ≤
      90 - 9/10000*x - 93/200000*y - 96/200000*z := by linarith

/-- Global flow balance annihilates the explicit row difference, also when
diagonal events carry impulse rewards. -/
theorem stationary_flow_cancellation {S : Type*} [Fintype S] (w : S → S → ℝ) (h : S → ℝ)
    (balance : ∀ j, ∑ i, w i j = ∑ i, w j i) :
    ∑ i, ∑ j, w i j * (h j - h i) = 0 := by
  simp only [mul_sub, sum_sub_distrib]
  apply sub_eq_zero.mpr
  rw [sum_comm]
  simp only [← sum_mul, balance]

/-- A goal-free all-actions-closed set may have boundary payoff zero. Outside
the checked core use payoff one. The row inequalities quantify over every
enabled action on the remaining states. -/
theorem complete_stopped_rows_upper {N : ℕ} (A : Fin N → ℕ)
    (P : (i : Fin N) → Fin (A i + 1) → Fin N → ℝ)
    (pos : ∀ i a j, 0 ≤ P i a j) (mass : ∀ i a, ∑ j, P i a j ≤ 1)
    (G : Fin N → Bool) (U : Fin N → ℝ) (zeroSet core : Set (Fin N))
    (bounds : ∀ i, 0 ≤ U i ∧ U i ≤ 1) (goal : ∀ i, G i = true → U i = 1)
    (zero : ∀ i ∈ zeroSet, U i = 0)
    (closed : ∀ i ∈ zeroSet, ∀ a j, j ∉ zeroSet → P i a j = 0)
    (outside : ∀ i ∉ zeroSet, i ∉ core → U i = 1)
    (rows : ∀ i ∈ core, i ∉ zeroSet → G i = false → ∀ a, ∑ j, P i a j * U j ≤ U i) :
    ∀ k i, (bellmanMax A P (fun _ _ => 0) G)^[k] 0 i ≤ U i := by
  apply ovi_upper_certificate_max A pos _ G U (fun i => (bounds i).1)
  intro i
  cases hg : G i with
  | true => simp [bellmanMax, hg, goal i hg]
  | false =>
    simp only [bellmanMax, hg, Bool.false_eq_true, ↓reduceIte, zero_add]
    apply sup'_le
    intro a _
    by_cases hz : i ∈ zeroSet
    · rw [zero i hz]
      apply le_of_eq
      apply sum_eq_zero
      intro j _
      by_cases hj : j ∈ zeroSet
      · simp [zero j hj]
      · simp [closed i hz a j hj]
    · by_cases hc : i ∈ core
      · exact rows i hc hz hg a
      · rw [outside i hz hc]
        exact (sum_le_sum (fun j _ => mul_le_of_le_one_right (pos i a j) (bounds j).2)).trans (mass i a)

/-- A strictly negative coercive drift outside a finite set gives a uniform
moment bound for the stopped time-average occupation measures. -/
theorem occupation_drift_budget {time initial terminal integral c : ℝ}
    (ht : 0 < time) (hn : 0 ≤ terminal)
    (dynkin : terminal - initial ≤ time*c - integral) :
    integral / time ≤ c + initial / time := by
  apply (div_le_iff₀ ht).mpr
  rw [add_mul, div_mul_cancel₀ _ ht.ne']
  linarith

/-- On live states, a finite solution of the unit-cost Poisson equation
contracts its own remaining potential geometrically. This gives uniqueness
on a checked closed subset without any spectral estimate from the solver. -/
theorem stopped_potential_decay {N : ℕ} (P : Fin N → Fin N → ℝ) (v : Fin N → ℝ)
    (pos : ∀ i j, 0 ≤ P i j) {M : ℝ} (hM : 1 ≤ M) (cap : ∀ i, v i ≤ M)
    (row : ∀ i, 1 + fwdMatMul P v i ≤ v i) (k : ℕ) :
    ∀ i, fwdMatPow P k v i ≤ (1-1/M)^k * v i := by
  have hm : 0 < M := by linarith
  have hc : 0 ≤ 1-1/M := sub_nonneg.mpr ((div_le_one hm).mpr hM)
  have one (i) : fwdMatMul P v i ≤ (1-1/M)*v i := by
    have hv := (div_le_one hm).mpr (cap i)
    rw [sub_mul, one_mul, one_div, inv_mul_eq_div]
    linarith [row i]
  induction k with
  | zero => simp [fwdMatPow]
  | succ k ih =>
    intro i
    calc
      _ ≤ fwdMatMul P (fun j => (1-1/M)^k*v j) i := fwdMatMul_mono pos ih i
      _ = (1-1/M)^k * fwdMatMul P v i := by
        simp only [fwdMatMul, mul_sum]
        exact sum_congr rfl fun j _ => by ring
      _ ≤ _ := by
        rw [pow_succ, mul_assoc]
        exact mul_le_mul_of_nonneg_left (one i) (pow_nonneg hc _)

/-! ## Section 6: Delete-relaxed dead-ends, interval-MDP ranks, countable-state bias, and killed policies -/

section FoldedVerifiers

noncomputable section

/-- Delete-relaxed reachability over-approximates concrete step additions: any atom
set closed under every enabled relaxed action induces a transition-closed set of
dead-end states when it omits at least one goal atom. -/
theorem delete_relaxed_dead_end_closed {Atom State Act : Type*}
    (facts : State → Set Atom) (goal : Set Atom)
    (guard effects : Act → Set Atom) (step : State → Act → State → Prop)
    (closedFacts : Set Atom)
    (hstep : ∀ s a t, step s a t → guard a ⊆ facts s → facts t ⊆ facts s ∪ effects a)
    (hclosed : ∀ a, guard a ⊆ closedFacts → effects a ⊆ closedFacts)
    (hnoGoal : ¬ goal ⊆ closedFacts) :
    let D : Set State := {s | facts s ⊆ closedFacts}
    (∀ s ∈ D, ¬ goal ⊆ facts s) ∧
      (∀ s ∈ D, ∀ a t, step s a t → guard a ⊆ facts s → t ∈ D) := by
  intro D
  refine ⟨fun s hs hgs => hnoGoal (hgs.trans hs), fun s hs a t hst hga => ?_⟩
  exact (hstep s a t hst hga).trans (Set.union_subset hs (hclosed a (hga.trans hs)))

private lemma bellmanMax_zero_iter_nonneg {N : ℕ} (A : Fin N → ℕ)
    (P : (i : Fin N) → Fin (A i + 1) → Fin N → ℝ) (hP : ∀ i a j, 0 ≤ P i a j)
    (G : Fin N → Bool) :
    ∀ k i, 0 ≤ (bellmanMax A P (fun _ _ => 0) G)^[k] 0 i := by
  intro k
  induction k with
  | zero => intro _; rfl
  | succ k ih =>
    rw [Function.iterate_succ_apply']
    exact bellmanMax_nonneg A hP (fun _ _ => le_rfl) G ih

/-- Every delete-relaxed dead-end state has exact maximizing Bellman reachability
equal to zero across all finite horizons. -/
theorem delete_relaxed_bellman_zero {Atom : Type*} {N : ℕ} (A : Fin N → ℕ)
    (P : (i : Fin N) → Fin (A i + 1) → Fin N → ℝ)
    (G : Fin N → Bool)
    (facts : Fin N → Set Atom) (goal closedFacts : Set Atom)
    (hgoal : ∀ i, G i = true → goal ⊆ facts i)
    (hnoGoal : ¬ goal ⊆ closedFacts)
    (hstep : ∀ i a j, facts i ⊆ closedFacts → 0 < P i a j → facts j ⊆ closedFacts)
    (hP : ∀ i a j, 0 ≤ P i a j) :
    ∀ k i, facts i ⊆ closedFacts → (bellmanMax A P (fun _ _ => 0) G)^[k] 0 i = 0 := by
  have hnn := bellmanMax_zero_iter_nonneg A P hP G
  intro k
  induction k with
  | zero => intro _ _; rfl
  | succ k ih =>
    intro i hi
    rw [Function.iterate_succ_apply', bellmanMax]
    have hg : G i = false := by
      cases hgi : G i with
      | false => rfl
      | true => exact False.elim (hnoGoal ((hgoal i hgi).trans hi))
    simp only [hg, Bool.false_eq_true, ↓reduceIte, zero_add]
    apply le_antisymm
    · apply Finset.sup'_le
      intro a _
      apply le_of_eq
      apply Finset.sum_eq_zero
      intro j _
      by_cases hp : P i a j = 0
      · simp [hp]
      · have hp_pos : 0 < P i a j := lt_of_le_of_ne (hP i a j) (Ne.symm hp)
        rw [ih j (hstep i a j hi hp_pos), mul_zero]
    · exact Finset.le_sup' (fun a => ∑ j : Fin N, P i a j * (bellmanMax A P (fun _ _ => 0) G)^[k] 0 j)
        (Finset.mem_univ 0) |>.trans'
        (Finset.sum_nonneg fun j _ => mul_nonneg (hP i 0 j) (hnn k j))

/-- Finite-horizon reachability probability for a time-varying (adaptive or
interval-perturbed) transition kernel `Q t` from step `t` with horizon `m`. -/
def reachWithin {S : Type*} [Fintype S] (Q : ℕ → S → S → ℝ) (G : S → Bool) :
    ℕ → ℕ → S → ℝ
  | _, 0, s => if G s = true then 1 else 0
  | t, m + 1, s => if G s = true then 1 else ∑ u : S, Q t s u * reachWithin Q G (t + 1) m u

lemma reachWithin_nonneg {S : Type*} [Fintype S] (Q : ℕ → S → S → ℝ) (G : S → Bool)
    (hQ : ∀ t s u, 0 ≤ Q t s u) : ∀ t m s, 0 ≤ reachWithin Q G t m s := by
  intro t m
  induction m generalizing t with
  | zero =>
    intro s
    simp only [reachWithin]
    split_ifs <;> norm_num
  | succ m ih =>
    intro s
    simp only [reachWithin]
    split_ifs
    · norm_num
    · exact sum_nonneg fun u _ => mul_nonneg (hQ t s u) (ih (t + 1) u)

lemma reachWithin_le_one {S : Type*} [Fintype S] (Q : ℕ → S → S → ℝ) (G : S → Bool)
    (hQ : ∀ t s u, 0 ≤ Q t s u) (hmass : ∀ t s, G s = false → ∑ u, Q t s u = 1) :
    ∀ t m s, reachWithin Q G t m s ≤ 1 := by
  intro t m
  induction m generalizing t with
  | zero =>
    intro s
    simp only [reachWithin]
    split_ifs <;> norm_num
  | succ m ih =>
    intro s
    simp only [reachWithin]
    split_ifs with hg
    · norm_num
    · have hgf : G s = false := Bool.eq_false_iff.mpr hg
      calc
        ∑ u : S, Q t s u * reachWithin Q G (t + 1) m u
            ≤ ∑ u : S, Q t s u * 1 :=
          sum_le_sum fun u _ => mul_le_mul_of_nonneg_left (ih (t + 1) u) (hQ t s u)
        _ = 1 := by simp [hmass t s hgf]

lemma reachWithin_add_lower {S : Type*} [Fintype S] (Q : ℕ → S → S → ℝ) (G : S → Bool)
    (hQ : ∀ t s u, 0 ≤ Q t s u) (hmass : ∀ t s, G s = false → ∑ u, Q t s u = 1)
    {c : ℝ} : ∀ t m n s,
    (∀ u, c ≤ reachWithin Q G (t + m) n u) →
    c + (1 - c) * reachWithin Q G t m s ≤ reachWithin Q G t (m + n) s := by
  intro t m n s hc
  induction m generalizing t s with
  | zero =>
    simp only [Nat.zero_add, reachWithin]
    split_ifs with hg
    · cases n <;> simp only [reachWithin, hg, ↓reduceIte] <;> ring_nf <;> linarith
    · simpa [Nat.add_zero] using hc s
  | succ m ih =>
    by_cases hg : G s = true
    · simp only [Nat.succ_add, reachWithin, hg, ↓reduceIte]
      ring_nf; linarith
    · have hg' : G s = false := Bool.eq_false_iff.mpr hg
      simp only [Nat.succ_add, reachWithin, hg', Bool.false_eq_true, ↓reduceIte]
      have hterm : ∀ u, c + (1 - c) * reachWithin Q G (t + 1) m u ≤
          reachWithin Q G (t + 1) (m + n) u := by
        intro u
        apply ih (t + 1) u
        simpa [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using hc
      calc
        c + (1 - c) * ∑ u : S, Q t s u * reachWithin Q G (t + 1) m u
            = ∑ u : S, Q t s u * c + ∑ u : S, Q t s u * ((1 - c) * reachWithin Q G (t + 1) m u) := by
          rw [← sum_mul, hmass t s hg', one_mul, mul_sum]
          congr 1
          exact sum_congr rfl fun u _ => by ring
        _ = ∑ u : S, Q t s u * (c + (1 - c) * reachWithin Q G (t + 1) m u) := by
          rw [← sum_add_distrib]
          exact sum_congr rfl fun u _ => by ring
        _ ≤ ∑ u : S, Q t s u * reachWithin Q G (t + 1) (m + n) u :=
          sum_le_sum fun u _ => mul_le_mul_of_nonneg_left (hterm u) (hQ t s u)

/-- A uniform positive transition floor along a rank function yields probability
at least `δ ^ (r + 1)` of reaching the goal within `r + 1` steps under any
non-stationary / adaptive realization in an interval MDP. -/
theorem interval_rank_block_hit {S : Type*} [Fintype S] (Q : ℕ → S → S → ℝ) (G : S → Bool)
    (rank : S → ℕ) {δ : ℝ} (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1)
    (hQ : ∀ t s u, 0 ≤ Q t s u)
    (hprog : ∀ t s, G s = false → ∃ u, δ ≤ Q t s u ∧ (G u = true ∨ rank u < rank s)) :
    ∀ r t s, rank s ≤ r → δ ^ (r + 1) ≤ reachWithin Q G t (r + 1) s := by
  intro r
  induction r with
  | zero =>
    intro t s hrs
    simp only [reachWithin, Nat.zero_add]
    split_ifs with hg
    · exact pow_le_one₀ hδ0 hδ1
    · have hgf : G s = false := Bool.eq_false_iff.mpr hg
      obtain ⟨u, hQu, hgu | hlt⟩ := hprog t s hgf
      · have hterm : δ ^ 1 ≤ Q t s u * reachWithin Q G (t + 1) 0 u := by
          simp only [reachWithin, hgu, ↓reduceIte, mul_one, pow_one]
          exact hQu
        exact hterm.trans (single_le_sum (fun v _ => mul_nonneg (hQ t s v)
          (reachWithin_nonneg Q G hQ (t + 1) 0 v)) (mem_univ u))
      · have hs0 : rank s = 0 := Nat.eq_zero_of_le_zero hrs
        rw [hs0] at hlt
        exact False.elim (Nat.not_lt_zero _ hlt)
  | succ r ih =>
    intro t s hrs
    simp only [reachWithin]
    split_ifs with hg
    · exact pow_le_one₀ hδ0 hδ1
    · have hgf : G s = false := Bool.eq_false_iff.mpr hg
      obtain ⟨u, hQu, hstep⟩ := hprog t s hgf
      have h1 : δ ^ (r + 1) ≤ reachWithin Q G (t + 1) (r + 1) u := by
        rcases hstep with hgu | hlt
        · simp only [reachWithin, hgu, ↓reduceIte]
          exact pow_le_one₀ hδ0 hδ1
        · exact ih (t + 1) u (Nat.le_of_lt_succ (Nat.lt_of_lt_of_le hlt hrs))
      have hterm : δ ^ (r + 2) ≤ Q t s u * reachWithin Q G (t + 1) (r + 1) u := by
        calc
          δ ^ (r + 2) = δ * δ ^ (r + 1) := by rw [pow_succ']
          _ ≤ Q t s u * reachWithin Q G (t + 1) (r + 1) u :=
            mul_le_mul hQu h1 (pow_nonneg hδ0 _) (hδ0.trans hQu)
      exact hterm.trans (single_le_sum (fun v _ => mul_nonneg (hQ t s v)
        (reachWithin_nonneg Q G hQ (t + 1) (r + 1) v)) (mem_univ u))

/-- Geometric amplification across `k` rank blocks of length `R + 1`: missing the
goal for `k * (R + 1)` adaptive steps has probability at most `(1 - δ ^ (R + 1)) ^ k`. -/
theorem interval_rank_geometric_miss {S : Type*} [Fintype S] (Q : ℕ → S → S → ℝ) (G : S → Bool)
    (rank : S → ℕ) (R : ℕ) {δ : ℝ} (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1)
    (hQ : ∀ t s u, 0 ≤ Q t s u) (hmass : ∀ t s, G s = false → ∑ u, Q t s u = 1)
    (hR : ∀ s, rank s ≤ R)
    (hprog : ∀ t s, G s = false → ∃ u, δ ≤ Q t s u ∧ (G u = true ∨ rank u < rank s)) :
    ∀ k t s, 1 - (1 - δ ^ (R + 1)) ^ k ≤ reachWithin Q G t (k * (R + 1)) s := by
  have hp0 : 0 ≤ δ ^ (R + 1) := pow_nonneg hδ0 _
  have hp1 : δ ^ (R + 1) ≤ 1 := pow_le_one₀ hδ0 hδ1
  have hcomp0 : 0 ≤ 1 - δ ^ (R + 1) := sub_nonneg.mpr hp1
  intro k
  induction k with
  | zero =>
    intro t s
    simpa using reachWithin_nonneg Q G hQ t 0 s
  | succ k ih =>
    intro t s
    have hc_le : 1 - (1 - δ ^ (R + 1)) ^ k ≤ 1 := sub_le_self 1 (pow_nonneg hcomp0 k)
    have h1mc : 0 ≤ 1 - (1 - (1 - δ ^ (R + 1)) ^ k) := sub_nonneg.mpr hc_le
    have hblock : δ ^ (R + 1) ≤ reachWithin Q G t (R + 1) s :=
      interval_rank_block_hit Q G rank hδ0 hδ1 hQ hprog R t s (hR s)
    have hsplit : (1 - (1 - δ ^ (R + 1)) ^ k) +
        (1 - (1 - (1 - δ ^ (R + 1)) ^ k)) * reachWithin Q G t (R + 1) s ≤
        reachWithin Q G t ((R + 1) + k * (R + 1)) s :=
      reachWithin_add_lower Q G hQ hmass t (R + 1) (k * (R + 1)) s (fun u => ih (t + (R + 1)) u)
    have hmul : (1 - (1 - δ ^ (R + 1)) ^ k) +
        (1 - (1 - (1 - δ ^ (R + 1)) ^ k)) * δ ^ (R + 1) ≤
        (1 - (1 - δ ^ (R + 1)) ^ k) +
        (1 - (1 - (1 - δ ^ (R + 1)) ^ k)) * reachWithin Q G t (R + 1) s :=
      add_le_add le_rfl (mul_le_mul_of_nonneg_left hblock h1mc)
    have halg : 1 - (1 - δ ^ (R + 1)) ^ (k + 1) =
        (1 - (1 - δ ^ (R + 1)) ^ k) + (1 - (1 - (1 - δ ^ (R + 1)) ^ k)) * δ ^ (R + 1) := by
      rw [pow_succ]; ring
    rw [Nat.succ_mul, Nat.add_comm (k * (R + 1)) (R + 1)]
    exact (halg.le.trans hmul).trans hsplit

/-- Any adaptive/history-dependent interval realization with a uniform positive
progress floor `δ > 0` hits the goal almost surely. -/
theorem interval_policy_rank_almost_sure {S : Type*} [Fintype S] (Q : ℕ → S → S → ℝ) (G : S → Bool)
    (rank : S → ℕ) (R : ℕ) {δ : ℝ} (hδ0 : 0 < δ) (hδ1 : δ ≤ 1)
    (hQ : ∀ t s u, 0 ≤ Q t s u) (hmass : ∀ t s, G s = false → ∑ u, Q t s u = 1)
    (hR : ∀ s, rank s ≤ R)
    (hprog : ∀ t s, G s = false → ∃ u, δ ≤ Q t s u ∧ (G u = true ∨ rank u < rank s)) (s : S) :
    Tendsto (fun k => reachWithin Q G 0 (k * (R + 1)) s) atTop (𝓝 1) := by
  have hp_pos : 0 < δ ^ (R + 1) := pow_pos hδ0 _
  have hlt1 : 1 - δ ^ (R + 1) < 1 := sub_lt_self 1 hp_pos
  have hnn : 0 ≤ 1 - δ ^ (R + 1) := sub_nonneg.mpr (pow_le_one₀ hδ0.le hδ1)
  have hpow : Tendsto (fun k : ℕ => (1 - δ ^ (R + 1)) ^ k) atTop (𝓝 0) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one hnn hlt1
  have hlow : Tendsto (fun k : ℕ => 1 - (1 - δ ^ (R + 1)) ^ k) atTop (𝓝 1) := by
    simpa using (tendsto_const_nhds (x := (1 : ℝ))).sub hpow
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le hlow tendsto_const_nhds
    (fun k => interval_rank_geometric_miss Q G rank R hδ0.le hδ1 hQ hmass hR hprog k 0 s)
    (fun k => reachWithin_le_one Q G hQ hmass 0 (k * (R + 1)) s)

/-- Countable-state upper stationary bias enclosure whenever the test potential
`drift` has zero stationary integral under `π`. -/
theorem countable_stationary_upper {S : Type*} (π r drift : S → ℝ)
    (pos : ∀ s, 0 ≤ π s) (hπ : Summable π) (mass : ∑' s, π s = 1)
    (hr : Summable fun s => π s * r s) (hd : Summable fun s => π s * drift s)
    (bal : ∑' s, π s * drift s = 0) {b : ℝ}
    (row : ∀ s, r s + drift s ≤ b) : ∑' s, π s * r s ≤ b := by
  have hsum : ∑' s, π s * r s = ∑' s, π s * (r s + drift s) := by
    simp_rw [mul_add]
    rw [hr.tsum_add hd, bal, add_zero]
  have hb : Summable fun s => π s * b := hπ.mul_right b
  rw [hsum]
  calc
    ∑' s, π s * (r s + drift s) ≤ ∑' s, π s * b :=
      (hr.add hd |>.congr fun s => by ring).tsum_le_tsum
        (fun s => mul_le_mul_of_nonneg_left (row s) (pos s)) hb
    _ = (∑' s, π s) * b := tsum_mul_right
    _ = b := by rw [mass, one_mul]

/-- Countable-state lower stationary bias enclosure via negated reward `-r`. -/
theorem countable_stationary_lower {S : Type*} (π r drift : S → ℝ)
    (pos : ∀ s, 0 ≤ π s) (hπ : Summable π) (mass : ∑' s, π s = 1)
    (hr : Summable fun s => π s * r s) (hd : Summable fun s => π s * drift s)
    (bal : ∑' s, π s * drift s = 0) {b_neg : ℝ}
    (row : ∀ s, -r s + drift s ≤ b_neg) : -b_neg ≤ ∑' s, π s * r s := by
  have hneg : ∑' s, π s * (-r s) ≤ b_neg :=
    countable_stationary_upper π (fun s => -r s) drift pos hπ mass
      (by simpa [mul_neg] using hr.neg) hd bal row
  have heq : ∑' s, π s * (-r s) = - ∑' s, π s * r s := by
    simp_rw [mul_neg, tsum_neg]
  linarith

/-- Pairing globally verified upper and lower stationary bias witnesses with
strictly improved negative exterior ceilings yields an explicit upper bound on
stationary tail probability outside a finite core. -/
theorem stationary_exterior_tail_bound {S : Type*} (π r drift_pos drift_neg : S → ℝ)
    (ext : S → Prop) [DecidablePred ext]
    (pos : ∀ s, 0 ≤ π s) (hπ : Summable π) (mass : ∑' s, π s = 1)
    (hr : Summable fun s => π s * r s)
    (hd_pos : Summable fun s => π s * drift_pos s)
    (hd_neg : Summable fun s => π s * drift_neg s)
    (bal_pos : ∑' s, π s * drift_pos s = 0)
    (bal_neg : ∑' s, π s * drift_neg s = 0)
    {b_pos b_neg e_pos e_neg : ℝ}
    (hglob_pos : ∀ s, r s + drift_pos s ≤ b_pos)
    (hglob_neg : ∀ s, -r s + drift_neg s ≤ b_neg)
    (hext_pos : ∀ s, ext s → r s + drift_pos s ≤ e_pos)
    (hext_neg : ∀ s, ext s → -r s + drift_neg s ≤ e_neg)
    (hmargin : 0 < (b_pos + b_neg) - (e_pos + e_neg)) :
    ∑' s, (if ext s then π s else 0) ≤
      (b_pos + b_neg) / ((b_pos + b_neg) - (e_pos + e_neg)) := by
  let p_ext : S → ℝ := fun s => if ext s then π s else 0
  let p_in : S → ℝ := fun s => if ext s then 0 else π s
  have hsum_ext : Summable p_ext := hπ.of_nonneg_of_le
    (fun s => by dsimp [p_ext]; split_ifs <;> simp [pos s])
    (fun s => by dsimp [p_ext]; split_ifs <;> simp [pos s])
  have hsum_in : Summable p_in := hπ.of_nonneg_of_le
    (fun s => by dsimp [p_in]; split_ifs <;> simp [pos s])
    (fun s => by dsimp [p_in]; split_ifs <;> simp [pos s])
  have hsplit : ∑' s, p_ext s + ∑' s, p_in s = 1 := by
    rw [← hsum_ext.tsum_add hsum_in, ← mass]
    congr 1
    ext s
    dsimp [p_ext, p_in]
    split_ifs <;> ring
  have hsplit_ub (f dr : S → ℝ) (hf : Summable fun s => π s * f s)
      (hdr : Summable fun s => π s * dr s) (hbal : ∑' s, π s * dr s = 0)
      {b e : ℝ} (hglob : ∀ s, f s + dr s ≤ b) (hext : ∀ s, ext s → f s + dr s ≤ e) :
      ∑' s, π s * f s ≤ (∑' s, p_ext s) * e + (∑' s, p_in s) * b := by
    have hsum1 : ∑' s, π s * f s = ∑' s, π s * (f s + dr s) := by
      simp_rw [mul_add]; rw [hf.tsum_add hdr, hbal, add_zero]
    have hsum2 : Summable fun s => p_ext s * e + p_in s * b :=
      (hsum_ext.mul_right e).add (hsum_in.mul_right b)
    have hle : ∑' s, π s * (f s + dr s) ≤ ∑' s, (p_ext s * e + p_in s * b) := by
      refine (hf.add hdr |>.congr fun s => by ring).tsum_le_tsum ?_ hsum2
      intro s
      dsimp [p_ext, p_in]
      split_ifs with hs
      · simpa using mul_le_mul_of_nonneg_left (hext s hs) (pos s)
      · simpa using mul_le_mul_of_nonneg_left (hglob s) (pos s)
    rw [hsum1]
    refine hle.trans_eq ?_
    rw [hsum_ext.mul_right e |>.tsum_add (hsum_in.mul_right b), tsum_mul_right, tsum_mul_right]
  have hpos_ub : ∑' s, π s * r s ≤
      (∑' s, p_ext s) * e_pos + (∑' s, p_in s) * b_pos :=
    hsplit_ub r drift_pos hr hd_pos bal_pos hglob_pos hext_pos
  have hneg_ub : - ∑' s, π s * r s ≤
      (∑' s, p_ext s) * e_neg + (∑' s, p_in s) * b_neg := by
    have h := hsplit_ub (fun s => -r s) drift_neg (by simpa [mul_neg] using hr.neg)
      hd_neg bal_neg hglob_neg hext_neg
    simpa [mul_neg, tsum_neg] using h
  have hcomb : 0 ≤ (b_pos + b_neg) - (∑' s, p_ext s) * ((b_pos + b_neg) - (e_pos + e_neg)) := by
    have hadd : 0 ≤ (∑' s, p_ext s) * e_pos + (∑' s, p_in s) * b_pos +
        ((∑' s, p_ext s) * e_neg + (∑' s, p_in s) * b_neg) := by
      linarith [hpos_ub, hneg_ub]
    have hin : ∑' s, p_in s = 1 - ∑' s, p_ext s := by linarith
    rw [hin] at hadd
    linarith
  exact (le_div_iff₀ hmargin).mpr (by linarith)

/-- Full coercive Foster-Lyapunov inequality for `W(x, y, z) = 1 + x + y/1000 + z/2000`
on the p53 CTMC generator: `Q W ≤ 900009/10000 - (9/10000) * W`. -/
theorem p53_coercive_W_drift (x y z catalytic : ℝ)
    (hy : 0 ≤ y) (hz : 0 ≤ z) (hc : 0 ≤ catalytic) :
    90 - (2 / 1000 * x + catalytic) + 11 / 10 * x / 1000 -
      93 / 100 * y / 2000 - 96 / 100 * z / 2000 ≤
      900009 / 10000 - 9 / 10000 * (1 + x + y / 1000 + z / 2000) := by linarith

/-- Matrix-vector product on an arbitrary finite type `S`. -/
def genMatMul {S : Type*} [Fintype S] (Q : S → S → ℝ) (v : S → ℝ) (s : S) : ℝ :=
  ∑ t : S, Q s t * v t

/-- Iterated matrix power on an arbitrary finite type `S`. -/
def genMatPow {S : Type*} [Fintype S] (Q : S → S → ℝ) : ℕ → (S → ℝ) → (S → ℝ)
  | 0, v => v
  | k + 1, v => genMatMul Q (genMatPow Q k v)

/-- One step of a killed-policy operator on subset `I`: states exiting `I` directly
to goals count immediately, while exiting non-goal states are killed to zero. -/
def killedPolicyStep {N : ℕ} (A : Fin N → ℕ)
    (P : (i : Fin N) → Fin (A i + 1) → Fin N → ℝ)
    (G : Fin N → Bool) (I : Finset (Fin N)) (π : (s : ↥I) → Fin (A s + 1))
    (v : ↥I → ℝ) (s : ↥I) : ℝ :=
  if G s then 1 else
    (∑ j ∈ univ \ I, if G j then P s (π s) j else 0) + ∑ t : ↥I, P s (π s) t * v t

lemma killedPolicyStep_mono {N : ℕ} (A : Fin N → ℕ)
    (P : (i : Fin N) → Fin (A i + 1) → Fin N → ℝ) (hP : ∀ i a j, 0 ≤ P i a j)
    (G : Fin N → Bool) (I : Finset (Fin N)) (π : (s : ↥I) → Fin (A s + 1)) :
    Monotone (killedPolicyStep A P G I π) := by
  intro v₁ v₂ hv s
  unfold killedPolicyStep
  split_ifs
  · exact le_rfl
  · refine add_le_add le_rfl (sum_le_sum fun t _ => mul_le_mul_of_nonneg_left (hv t) (hP ..))

/-- Every finite-horizon iterate of an arbitrary (possibly unclosed) killed policy
on `I` is upper-bounded by the `(k + 1)`-step maximizing Bellman value. -/
theorem killedPolicy_iter_le_bellman {N : ℕ} (A : Fin N → ℕ)
    (P : (i : Fin N) → Fin (A i + 1) → Fin N → ℝ) (hP : ∀ i a j, 0 ≤ P i a j)
    (G : Fin N → Bool) (I : Finset (Fin N)) (π : (s : ↥I) → Fin (A s + 1)) :
    ∀ k (s : ↥I), (killedPolicyStep A P G I π)^[k] 0 s ≤
      (bellmanMax A P (fun _ _ => 0) G)^[k + 1] 0 s := by
  have hnn := bellmanMax_zero_iter_nonneg A P hP G
  have hgoal_one : ∀ k j, G j = true → (bellmanMax A P (fun _ _ => 0) G)^[k + 1] 0 j = 1 := by
    intro k j hj
    rw [Function.iterate_succ_apply', bellmanMax]
    simp [hj]
  intro k
  induction k with
  | zero => intro s; exact hnn 1 s
  | succ k ih =>
    intro s
    rw [Function.iterate_succ_apply', Function.iterate_succ_apply']
    rw [killedPolicyStep, bellmanMax]
    split_ifs with hg
    · exact le_rfl
    · let w := (bellmanMax A P (fun _ _ => 0) G)^[k + 1] 0
      have hout : (∑ j ∈ univ \ I, if G j then P s (π s) j else 0) ≤
          ∑ j ∈ univ \ I, P s (π s) j * w j := by
        apply sum_le_sum
        intro j _
        split_ifs with hj
        · rw [show w j = 1 from hgoal_one k j hj, mul_one]
        · exact mul_nonneg (hP s (π s) j) (hnn (k + 1) j)
      have hin : (∑ t : ↥I, P s (π s) t * (killedPolicyStep A P G I π)^[k] 0 t) ≤
          ∑ j ∈ I, P s (π s) j * w j := by
        calc
          _ ≤ ∑ t : ↥I, P s (π s) t * w t :=
            sum_le_sum fun t _ => mul_le_mul_of_nonneg_left (ih t) (hP ..)
          _ = ∑ j ∈ I, P s (π s) j * w j :=
            (I.sum_subtype (fun _ => Iff.rfl) (fun j => P s (π s) j * w j)).symm
      calc
        _ ≤ ∑ j ∈ univ \ I, P s (π s) j * w j + ∑ j ∈ I, P s (π s) j * w j := add_le_add hout hin
        _ = ∑ j, P s (π s) j * w j := Finset.sum_sdiff (subset_univ I)
        _ ≤ _ := by
          simpa only [zero_add] using
            (le_sup' (fun a => (0 : ℝ) + ∑ j, P s a j * w j) (mem_univ (π s)))

/-- Any sub-fixpoint `v` of a killed policy on `I` whose transient residual
`Q^k v` vanishes in the limit is a sound lower bound for `Pmax`. -/
theorem killed_policy_subfixpoint_lower_sound {N : ℕ} (A : Fin N → ℕ)
    (P : (i : Fin N) → Fin (A i + 1) → Fin N → ℝ) (hP : ∀ i a j, 0 ≤ P i a j)
    (G : Fin N → Bool) (I : Finset (Fin N)) (π : (s : ↥I) → Fin (A s + 1))
    (v : ↥I → ℝ) (hsub : ∀ s : ↥I, v s ≤ killedPolicyStep A P G I π v s)
    (htrans : ∀ s : ↥I, Tendsto (fun k =>
      genMatPow (fun a b : ↥I => if G a then 0 else P a (π a) b) k v s) atTop (𝓝 0))
    (hbdd : BddAbove (Set.range fun m : ℕ => (bellmanMax A P (fun _ _ => 0) G)^[m] 0))
    (s : ↥I) :
    v s ≤ ⨆ m : ℕ, (bellmanMax A P (fun _ _ => 0) G)^[m] 0 s := by
  let Q : ↥I → ↥I → ℝ := fun a b => if G a then 0 else P a (π a) b
  have step_eq : ∀ u t, killedPolicyStep A P G I π u t =
      killedPolicyStep A P G I π 0 t + genMatMul Q u t := by
    intro u t
    dsimp [killedPolicyStep, genMatMul, Q]
    by_cases hg : (G t : Bool) = true
    · simp [hg]
    · simp [hg]
  have hdecr : ∀ k t, v t ≤ (killedPolicyStep A P G I π)^[k] 0 t + genMatPow Q k v t := by
    intro k
    induction k with
    | zero => intro t; simp [genMatPow]
    | succ k ih =>
      intro t
      have h1 : v t ≤ killedPolicyStep A P G I π (fun a => (killedPolicyStep A P G I π)^[k] 0 a + genMatPow Q k v a) t :=
        (hsub t).trans (killedPolicyStep_mono A P hP G I π ih t)
      have h2 : killedPolicyStep A P G I π (fun a => (killedPolicyStep A P G I π)^[k] 0 a + genMatPow Q k v a) t =
          (killedPolicyStep A P G I π)^[k + 1] 0 t + genMatPow Q (k + 1) v t := by
        rw [Function.iterate_succ_apply']
        nth_rw 1 [step_eq]
        nth_rw 2 [step_eq]
        rw [genMatPow]
        dsimp [genMatMul]
        simp_rw [mul_add, sum_add_distrib]
        ring
      exact h2 ▸ h1
  have hupper : ∀ k, v s - genMatPow Q k v s ≤
      ⨆ m : ℕ, (bellmanMax A P (fun _ _ => 0) G)^[m] 0 s := by
    intro k
    have hsb : BddAbove (Set.range fun m : ℕ => (bellmanMax A P (fun _ _ => 0) G)^[m] 0 s) := by
      obtain ⟨ub, hub⟩ := hbdd
      refine ⟨ub s, ?_⟩
      rintro _ ⟨m, rfl⟩
      exact hub ⟨m, rfl⟩ s
    calc
      v s - genMatPow Q k v s ≤ (killedPolicyStep A P G I π)^[k] 0 s := sub_le_iff_le_add.mpr (hdecr k s)
      _ ≤ (bellmanMax A P (fun _ _ => 0) G)^[k + 1] 0 s := killedPolicy_iter_le_bellman A P hP G I π k s
      _ ≤ _ := le_ciSup hsb (k + 1)
  have htend : Tendsto (fun k => v s - genMatPow Q k v s) atTop (𝓝 (v s)) := by
    simpa using (tendsto_const_nhds (x := v s)).sub (htrans s)
  exact le_of_tendsto htend (.of_forall hupper)

end

end FoldedVerifiers

end MonotoneFixpointVerify
