import CausalCore
import RCFull
import PowerLawFilter
import BoundedRealInput
import ComputableDecoders
import RandomizedLower
import GeneralKernel
import ExtremalGeometry
import Mathlib

/-!
# Compositional causal computing across interconnected physical systems

Extends single-filter causal memory limits to interconnected physical systems through four
structural components:

1. **Sparse positive-adjoint compositional bounds and shared-resource economics**:
   `adjoint_compositional_contractive`, `adjoint_compositional_screened`,
   `active_support_slack_allocation`, and `shared_table_amortization_breakeven` bind
   spatial adjoint residuals to per-node temporal checkpoint tolerances and multi-component
   shared table/clock amortization.
2. **Discrete cascade convolution and universal tail sandwich**:
   `convTail_exact` and `convTail_sandwich` prove
   `max(S_u(m), S_v(m)) ≤ convTail S_u S_v m ≤ S_u(m/2) + S_v(m - m/2)`, yielding
   `powerlaw_cascade_tail_invariance` and `rc_powerlaw_cascade_tail_dominance`.
3. **Uncertain-diffusivity algebraic lattice family (`R(p) = O(1/p)`)**:
   Constructs `diffusiveFamily` with tail `S_θ(j) = (1 + θ * j)^(-α)` (`1 ≤ α * a`, `0 < a < b`),
   proves `diffusive_payRatio_le`, and derives the clocked state barrier
   `diffusive_clocked_lower : c * δ^(-(1/α)) ≤ K_st` alongside `diffusive_real_randomized_lower`.
4. **Two-stage relaxation cascade, wrapping excess, and modular vs. joint separation**:
   Constructs `rcCascadeFamily` on `[1 - h, 1 - l]` (`0 < a₀ < l < h`, `2 * h + a₀ ≤ 1`),
   proves exact diameter `D_cas = (1 - a₀) * (h - l)` (`rcCascade_diam_exact`) and positive
   wrapping excess `a₀ * (h - l)` over modular endpoint interval propagation, proves the
   joint binary-input clocked upper bound `O(log log (1/δ))` (`rcCascade_joint_clocked_upper`),
   and proves `modular_vs_joint_separation` (with concrete witness `[1/8, 1/4, 3/8]`) alongside
   `binary_source_vs_continuous_wire_tied_peak` (with concrete `[1/4, 3/4]` witness) pitting
   binary-source clocked `O(log log (1/δ))` states against `Ω((1 - η) log(1/δ))` and
   `Ω((1 - η) / δ)` continuous-wire barriers.
-/

namespace CompositionalNetwork
noncomputable section
open Classical Set Filter Topology

/-! ## Section 1: Sparse positive-adjoint compositional error bounds -/

section AdjointCompositional

/-- Master positive-adjoint error transport inequality: for any nonnegative matrix `P`,
if `e ≤ b + P * e`, `e ≤ M`, `v ≥ 0`, and `r := c + Pᵀ v - v ≥ 0`, then
`⟨c, e⟩ ≤ ⟨v, b⟩ + (∑ i, r i) * M`. -/
theorem positive_adjoint_transport {N : ℕ} (P : Fin N → Fin N → ℝ)
    (e b c v : Fin N → ℝ) (M : ℝ)
    (hv_nn : ∀ i, 0 ≤ v i)
    (hstep : ∀ i, e i ≤ b i + ∑ j, P i j * e j)
    (hbound : ∀ i, e i ≤ M)
    (hr_nn : ∀ i, 0 ≤ c i + (∑ j, P j i * v j) - v i) :
    ∑ i, c i * e i ≤
      ∑ i, v i * b i + (∑ i, (c i + (∑ j, P j i * v j) - v i)) * M := by
  let r : Fin N → ℝ := fun i => c i + (∑ j, P j i * v j) - v i
  have h1 : ∑ i, v i * e i ≤ ∑ i, v i * (b i + ∑ j, P i j * e j) :=
    Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hstep i) (hv_nn i)
  have hsplit : ∑ i, v i * (b i + ∑ j, P i j * e j) =
      ∑ i, v i * b i + ∑ i, ∑ j, v i * (P i j * e j) := by
    simp_rw [mul_add, Finset.sum_add_distrib, Finset.mul_sum]
  have hswap : (∑ i, ∑ j, v i * (P i j * e j)) =
      ∑ j, (∑ i, P i j * v i) * e j := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun i _ => by ring
  have hcomb : ∑ i, (v i - ∑ j, P j i * v j) * e i ≤ ∑ i, v i * b i := by
    have hsub : ∑ i, v i * e i - ∑ i, (∑ j, P j i * v j) * e i ≤ ∑ i, v i * b i := by
      linarith [h1, hsplit, hswap]
    have hlhs : ∑ i, (v i - ∑ j, P j i * v j) * e i =
        ∑ i, v i * e i - ∑ i, (∑ j, P j i * v j) * e i := by
      rw [← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    linarith
  have hdiff : ∑ i, c i * e i =
      ∑ i, (v i - ∑ j, P j i * v j) * e i + ∑ i, r i * e i := by
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by dsimp only [r]; ring
  have hr_sum : ∑ i, r i * e i ≤ (∑ i, r i) * M := by
    rw [Finset.sum_mul]
    exact Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hbound i) (hr_nn i)
  dsimp only [r] at hdiff hr_sum
  linarith

/-- Exact mass conservation for screened sparse-adjoint residuals: with shunt damping
`d i = 1 - ∑ j, P i j` and residual `r i = c i + (∑ j, P j i * v j) - v i`, total active
direct weight plus total residual mass equals total query weight `∑ i, c i`. -/
theorem positive_adjoint_screened_mass {N : ℕ} (P : Fin N → Fin N → ℝ)
    (c v : Fin N → ℝ) :
    ∑ i, (1 - ∑ j, P i j) * v i + ∑ i, (c i + (∑ j, P j i * v j) - v i) = ∑ i, c i := by
  have hswap : ∑ i, (∑ j, P i j) * v i = ∑ i, ∑ j, P j i * v j := by
    simp_rw [Finset.sum_mul]
    exact Finset.sum_comm
  calc
    ∑ i, (1 - ∑ j, P i j) * v i + ∑ i, (c i + (∑ j, P j i * v j) - v i)
        = (∑ i, v i - ∑ i, (∑ j, P i j) * v i) +
            (∑ i, c i + ∑ i, ∑ j, P j i * v j - ∑ i, v i) := by
          simp only [sub_mul, one_mul, Finset.sum_sub_distrib, Finset.sum_add_distrib]
    _ = ∑ i, c i := by linarith [hswap]

/-- Uniform contraction bound: any nonnegative defect vector satisfying
`e i ≤ ε i + ∑ j, Γ i j * e j` with `0 ≤ e i`, `ε i ≤ ε_max`, `Γ ≥ 0`, and
row sums `≤ ρ < 1` satisfies `e i ≤ ε_max / (1 - ρ)` at every node. -/
theorem uniform_contractive_bound {N : ℕ} (Γ : Fin N → Fin N → ℝ)
    (e ε : Fin N → ℝ) {ρ ε_max : ℝ}
    (hρ1 : ρ < 1)
    (he_nn : ∀ i, 0 ≤ e i)
    (hΓnn : ∀ i j, 0 ≤ Γ i j)
    (hΓrow : ∀ i, ∑ j, Γ i j ≤ ρ)
    (hstep : ∀ i, e i ≤ ε i + ∑ j, Γ i j * e j)
    (hεmax : ∀ i, ε i ≤ ε_max) :
    ∀ i, e i ≤ ε_max / (1 - ρ) := by
  intro i
  by_cases hN : N = 0
  · subst hN; exact Fin.elim0 i
  · have hne : (Finset.univ : Finset (Fin N)).Nonempty :=
      ⟨⟨0, Nat.pos_of_ne_zero hN⟩, Finset.mem_univ _⟩
    obtain ⟨im, _, him⟩ := Finset.exists_max_image (Finset.univ : Finset (Fin N)) e hne
    have hsum : ∑ j, Γ im j * e j ≤ (∑ j, Γ im j) * e im := by
      rw [Finset.sum_mul]
      exact Finset.sum_le_sum fun j _ =>
        mul_le_mul_of_nonneg_left (him j (Finset.mem_univ j)) (hΓnn im j)
    have h1ρ : 0 < 1 - ρ := sub_pos.mpr hρ1
    have hstep_m := hstep im
    have hε_m := hεmax im
    have hmul_le : (1 - ∑ j, Γ im j) * e im ≤ ε_max := by linarith
    have hlow : (1 - ρ) * e im ≤ (1 - ∑ j, Γ im j) * e im :=
      mul_le_mul_of_nonneg_right (by linarith [hΓrow im]) (he_nn im)
    have him_bound : e im ≤ ε_max / (1 - ρ) := (le_div_iff₀ h1ρ).mpr (by linarith)
    exact (him i (Finset.mem_univ i)).trans him_bound

/-- Contractive sparse positive-adjoint compositional bound: if a nonnegative residual
`r i := c i + ∑ j, Γ j i * v j - v i ≥ 0` has total mass `m = ∑ i, r i` (`v ≥ 0`), then
`∑ i, c i * e i ≤ ∑ i, v i * ε i + (m / (1 - ρ)) * ε_max`. -/
theorem adjoint_compositional_contractive {N : ℕ} (Γ : Fin N → Fin N → ℝ)
    (e ε c v : Fin N → ℝ) {ρ ε_max : ℝ}
    (hρ1 : ρ < 1)
    (he_nn : ∀ i, 0 ≤ e i)
    (hv_nn : ∀ i, 0 ≤ v i)
    (hΓnn : ∀ i j, 0 ≤ Γ i j)
    (hΓrow : ∀ i, ∑ j, Γ i j ≤ ρ)
    (hstep : ∀ i, e i ≤ ε i + ∑ j, Γ i j * e j)
    (hεmax : ∀ i, ε i ≤ ε_max)
    (hr_nn : ∀ i, 0 ≤ c i + (∑ j, Γ j i * v j) - v i) :
    ∑ i, c i * e i ≤
      ∑ i, v i * ε i + ((∑ i, (c i + (∑ j, Γ j i * v j) - v i)) / (1 - ρ)) * ε_max := by
  have htr := positive_adjoint_transport Γ e ε c v (ε_max / (1 - ρ))
    hv_nn hstep (uniform_contractive_bound Γ e ε hρ1 he_nn hΓnn hΓrow hstep hεmax) hr_nn
  simpa only [mul_div_assoc', div_mul_eq_mul_div] using htr

/-- Uniform screened bound: on a substochastic positive coupling `P` with shunt damping
`d i = 1 - ∑ j, P i j > 0`, `e i ≤ d i * ε i + ∑ j, P i j * e j` implies `e i ≤ ε_max`. -/
theorem uniform_screened_bound {N : ℕ} (P : Fin N → Fin N → ℝ)
    (e ε : Fin N → ℝ) {ε_max : ℝ}
    (hPnn : ∀ i j, 0 ≤ P i j)
    (hd_pos : ∀ i, 0 < 1 - ∑ j, P i j)
    (hstep : ∀ i, e i ≤ (1 - ∑ j, P i j) * ε i + ∑ j, P i j * e j)
    (hεmax : ∀ i, ε i ≤ ε_max) :
    ∀ i, e i ≤ ε_max := by
  intro i
  by_cases hN : N = 0
  · subst hN; exact Fin.elim0 i
  · have hne : (Finset.univ : Finset (Fin N)).Nonempty :=
      ⟨⟨0, Nat.pos_of_ne_zero hN⟩, Finset.mem_univ _⟩
    obtain ⟨im, _, him⟩ := Finset.exists_max_image (Finset.univ : Finset (Fin N)) e hne
    have hsum : ∑ j, P im j * e j ≤ (∑ j, P im j) * e im := by
      rw [Finset.sum_mul]
      exact Finset.sum_le_sum fun j _ =>
        mul_le_mul_of_nonneg_left (him j (Finset.mem_univ j)) (hPnn im j)
    have hdm : 0 < 1 - ∑ j, P im j := hd_pos im
    have hstep_m := hstep im
    have hε_m := mul_le_mul_of_nonneg_left (hεmax im) hdm.le
    have hmul : (1 - ∑ j, P im j) * e im ≤ (1 - ∑ j, P im j) * ε_max := by linarith
    exact (him i (Finset.mem_univ i)).trans (le_of_mul_le_mul_left hmul hdm)

/-- Screened-network sparse positive-adjoint compositional bound matching `sensing.tex`
(`sen:residual`): with `d i := 1 - ∑ j, P i j > 0` and `r i := c i + ∑ j, P j i * v j - v i ≥ 0`,
`∑ i, c i * e i ≤ ∑ i, (d i * v i) * ε i + (∑ i, r i) * ε_max`. -/
theorem adjoint_compositional_screened {N : ℕ} (P : Fin N → Fin N → ℝ)
    (e ε c v : Fin N → ℝ) {ε_max : ℝ}
    (hv_nn : ∀ i, 0 ≤ v i)
    (hPnn : ∀ i j, 0 ≤ P i j)
    (hd_pos : ∀ i, 0 < 1 - ∑ j, P i j)
    (hstep : ∀ i, e i ≤ (1 - ∑ j, P i j) * ε i + ∑ j, P i j * e j)
    (hεmax : ∀ i, ε i ≤ ε_max)
    (hr_nn : ∀ i, 0 ≤ c i + (∑ j, P j i * v j) - v i) :
    ∑ i, c i * e i ≤
      ∑ i, ((1 - ∑ j, P i j) * v i) * ε i +
        (∑ i, (c i + (∑ j, P j i * v j) - v i)) * ε_max := by
  have htr := positive_adjoint_transport P e (fun i => (1 - ∑ j, P i j) * ε i) c v ε_max
    hv_nn hstep (uniform_screened_bound P e ε hPnn hd_pos hstep hεmax) hr_nn
  simpa only [mul_left_comm, mul_assoc] using htr

/-- Active-support temporal tolerance allocation on a screened network: only sites with `v_i ≠ 0` need
individual allocations. All sites obey the uniform cap used in the residual term.
Splitting `δ_tot = δ_tot/2 + δ_tot/2` between active adjoint weights and residual tail mass
yields global error `≤ ∑_{i ∈ supp(v)} (d_i * v_i)(D_i / 2) + δ_tot`. -/
theorem active_support_slack_allocation {N : ℕ} (P : Fin N → Fin N → ℝ)
    (e ε c v D_loc δ_loc : Fin N → ℝ) {ε_max δ_tot : ℝ}
    (hv_nn : ∀ i, 0 ≤ v i)
    (hPnn : ∀ i j, 0 ≤ P i j)
    (hd_pos : ∀ i, 0 < 1 - ∑ j, P i j)
    (hstep : ∀ i, e i ≤ (1 - ∑ j, P i j) * ε i + ∑ j, P i j * e j)
    (hεmax : ∀ i, ε i ≤ ε_max)
    (hr_nn : ∀ i, 0 ≤ c i + (∑ j, P j i * v j) - v i)
    (hlocal : ∀ i, v i ≠ 0 → ε i ≤ D_loc i / 2 + δ_loc i)
    (htail : (∑ i, (c i + (∑ j, P j i * v j) - v i)) * ε_max ≤ δ_tot / 2)
    (hact : ∑ i ∈ Finset.univ.filter (fun i => v i ≠ 0),
      ((1 - ∑ j, P i j) * v i) * δ_loc i ≤ δ_tot / 2) :
    ∑ i, c i * e i ≤
      (∑ i ∈ Finset.univ.filter (fun i => v i ≠ 0),
        ((1 - ∑ j, P i j) * v i) * (D_loc i / 2)) + δ_tot := by
  have hmain := adjoint_compositional_screened P e ε c v hv_nn hPnn hd_pos hstep hεmax hr_nn
  let S := Finset.univ.filter (fun i : Fin N => v i ≠ 0)
  have hsplit : ∑ i : Fin N, ((1 - ∑ j, P i j) * v i) * ε i =
      ∑ i ∈ S, ((1 - ∑ j, P i j) * v i) * ε i := by
    rw [← Finset.sum_filter_add_sum_filter_not (Finset.univ : Finset (Fin N)) (fun i => v i ≠ 0)]
    have hzero : ∑ i ∈ Finset.univ.filter (fun i => ¬ v i ≠ 0),
        ((1 - ∑ j, P i j) * v i) * ε i = 0 := by
      refine Finset.sum_eq_zero fun i hi => ?_
      have hvi : v i = 0 := by simpa using (Finset.mem_filter.mp hi).2
      simp [hvi]
    change (∑ i ∈ S, _) + _ = _
    linarith
  have hS_le : ∑ i ∈ S, ((1 - ∑ j, P i j) * v i) * ε i ≤
      ∑ i ∈ S, ((1 - ∑ j, P i j) * v i) * (D_loc i / 2 + δ_loc i) := by
    refine Finset.sum_le_sum fun i hi => ?_
    have hvi : v i ≠ 0 := (Finset.mem_filter.mp hi).2
    have hcoeff : 0 ≤ (1 - ∑ j, P i j) * v i := mul_nonneg (hd_pos i).le (hv_nn i)
    exact mul_le_mul_of_nonneg_left (hlocal i hvi) hcoeff
  have hS_expand : ∑ i ∈ S, ((1 - ∑ j, P i j) * v i) * (D_loc i / 2 + δ_loc i) =
      (∑ i ∈ S, ((1 - ∑ j, P i j) * v i) * (D_loc i / 2)) +
      (∑ i ∈ S, ((1 - ∑ j, P i j) * v i) * δ_loc i) := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => by ring
  dsimp only [S] at hsplit hS_le hS_expand
  linarith

/-- Shared read-only weight-table and periodic-clock amortization across `N` homogeneous
components: total bits `P_bits + T_bits + N * C_bits ≤ N * W_bits` whenever
`P_bits + T_bits ≤ N * (W_bits - C_bits)`. -/
theorem shared_table_amortization_breakeven {N P_bits T_bits C_bits W_bits : ℕ}
    (hC : C_bits ≤ W_bits)
    (hbreak : P_bits + T_bits ≤ N * (W_bits - C_bits)) :
    P_bits + T_bits + N * C_bits ≤ N * W_bits := by
  have hmul : N * (W_bits - C_bits) + N * C_bits = N * W_bits := by
    rw [← Nat.mul_add, Nat.sub_add_cancel hC]
  omega

/-- Direct cardinality identity for `Checkpoint.share`: `N` homogeneous `K`-state periodic
machines sharing one period-`P` phase register have total joint state count `P * K ^ N`. -/
theorem shared_periodic_state_count (N P K : ℕ) :
    Fintype.card (Fin P × (Fin N → Fin K)) = P * K ^ N := by
  simp [Fintype.card_prod]

end AdjointCompositional

/-! ## Section 2: Discrete cascade convolution and universal tail sandwich -/

section CascadeConvolution

/-- Weight sequence induced by a normalized nonincreasing tail profile `S` (`S 0 = 1`). -/
def tailWeight (S : ℕ → ℝ) (j : ℕ) : ℝ := S j - S (j + 1)

/-- Discrete causal Cauchy convolution of two nonnegative weight sequences. -/
def conv (u v : ℕ → ℝ) (j : ℕ) : ℝ :=
  ∑ i ∈ Finset.range (j + 1), u i * v (j - i)

/-- Truncated residual tail of the cascade `u * v` at horizon `m`. -/
def convTail (S_u S_v : ℕ → ℝ) (m : ℕ) : ℝ :=
  1 - ∑ j ∈ Finset.range m, conv (tailWeight S_u) (tailWeight S_v) j

theorem conv_comm (u v : ℕ → ℝ) (j : ℕ) : conv u v j = conv v u j := by
  unfold conv
  refine Finset.sum_bij (fun i _ => j - i) ?_ ?_ ?_ ?_
  · intro i hi
    have := Finset.mem_range.mp hi
    exact Finset.mem_range.mpr (by omega)
  · intro i₁ hi₁ i₂ hi₂ eq
    have := Finset.mem_range.mp hi₁
    have := Finset.mem_range.mp hi₂
    omega
  · intro i hi
    have := Finset.mem_range.mp hi
    exact ⟨j - i, Finset.mem_range.mpr (by omega), by omega⟩
  · intro i hi
    have := Finset.mem_range.mp hi
    rw [show j - (j - i) = i by omega, mul_comm]

theorem convTail_comm (S_u S_v : ℕ → ℝ) (m : ℕ) : convTail S_u S_v m = convTail S_v S_u m := by
  unfold convTail
  congr 1
  exact Finset.sum_congr rfl fun j _ => conv_comm (tailWeight S_u) (tailWeight S_v) j

theorem sum_tailWeight (S : ℕ → ℝ) (h0 : S 0 = 1) (m : ℕ) :
    ∑ i ∈ Finset.range m, tailWeight S i = 1 - S m := by
  induction m with
  | zero => simp [h0]
  | succ m ih =>
    rw [Finset.sum_range_succ, ih]
    unfold tailWeight
    ring

theorem sum_tailWeight_Ico (S : ℕ → ℝ) {m n : ℕ} (hmn : m ≤ n) :
    ∑ i ∈ Finset.Ico m n, tailWeight S i = S m - S n := by
  have hdisj : Disjoint (Finset.range m) (Finset.Ico m n) :=
    Finset.disjoint_left.mpr fun j hj1 hj2 => by
      simp only [Finset.mem_range, Finset.mem_Ico] at hj1 hj2; omega
  have hunion : Finset.range n = Finset.range m ∪ Finset.Ico m n := by
    ext j; simp only [Finset.mem_range, Finset.mem_union, Finset.mem_Ico]; omega
  have hrec (k : ℕ) : ∑ i ∈ Finset.range k, tailWeight S i = S 0 - S k := by
    induction k with
    | zero => simp
    | succ k ihk => rw [Finset.sum_range_succ, ihk]; unfold tailWeight; ring
  have hsum : ∑ i ∈ Finset.range n, tailWeight S i =
      (∑ i ∈ Finset.range m, tailWeight S i) + ∑ i ∈ Finset.Ico m n, tailWeight S i := by
    rw [hunion, Finset.sum_union hdisj]
  rw [hrec n, hrec m] at hsum
  linarith

/-- Exact finite identity for the residual tail of a discrete convolution:
`convTail S_u S_v m = S_u m + ∑ i ∈ Finset.range m, tailWeight S_u i * S_v (m - i)`. -/
theorem convTail_exact (S_u S_v : ℕ → ℝ) (hu0 : S_u 0 = 1) (hv0 : S_v 0 = 1) (m : ℕ) :
    convTail S_u S_v m =
      S_u m + ∑ i ∈ Finset.range m, tailWeight S_u i * S_v (m - i) := by
  induction m with
  | zero => simp [convTail, hu0]
  | succ m ih =>
    unfold convTail at ih ⊢
    rw [Finset.sum_range_succ]
    have hsplit : conv (tailWeight S_u) (tailWeight S_v) m =
        (∑ i ∈ Finset.range m, tailWeight S_u i * tailWeight S_v (m - i)) +
        tailWeight S_u m * tailWeight S_v 0 := by
      unfold conv
      rw [Finset.sum_range_succ, Nat.sub_self]
    have hstep_sum :
        (∑ i ∈ Finset.range m, tailWeight S_u i * S_v (m - i)) -
        (∑ i ∈ Finset.range m, tailWeight S_u i * tailWeight S_v (m - i)) =
        ∑ i ∈ Finset.range m, tailWeight S_u i * S_v (m + 1 - i) := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i hi => ?_
      have him : i < m := Finset.mem_range.mp hi
      have hsub : m + 1 - i = (m - i) + 1 := by omega
      rw [hsub]
      unfold tailWeight
      ring
    calc 1 - (∑ j ∈ Finset.range m, conv (tailWeight S_u) (tailWeight S_v) j +
          conv (tailWeight S_u) (tailWeight S_v) m)
        = (1 - ∑ j ∈ Finset.range m, conv (tailWeight S_u) (tailWeight S_v) j) -
            conv (tailWeight S_u) (tailWeight S_v) m := by ring
      _ = (S_u m + ∑ i ∈ Finset.range m, tailWeight S_u i * S_v (m - i)) -
            ((∑ i ∈ Finset.range m, tailWeight S_u i * tailWeight S_v (m - i)) +
              tailWeight S_u m * tailWeight S_v 0) := by rw [ih, hsplit]
      _ = (S_u m - tailWeight S_u m * tailWeight S_v 0) +
            ((∑ i ∈ Finset.range m, tailWeight S_u i * S_v (m - i)) -
              (∑ i ∈ Finset.range m, tailWeight S_u i * tailWeight S_v (m - i))) := by ring
      _ = (S_u (m + 1) + tailWeight S_u m * S_v 1) +
            ∑ i ∈ Finset.range m, tailWeight S_u i * S_v (m + 1 - i) := by
          rw [hstep_sum]
          have h0 : tailWeight S_v 0 = 1 - S_v 1 := by unfold tailWeight; rw [hv0]
          have hu : tailWeight S_u m = S_u m - S_u (m + 1) := rfl
          rw [h0, hu]
          ring
      _ = S_u (m + 1) + ∑ i ∈ Finset.range (m + 1), tailWeight S_u i * S_v (m + 1 - i) := by
          rw [Finset.sum_range_succ]
          have hm1 : m + 1 - m = 1 := by omega
          rw [hm1]
          ring

/-- Universal cascade tail sandwich: for any two antitone nonnegative normalized tail profiles
`S_u, S_v` (`S 0 = 1`, `Antitone S`, `0 ≤ S`),
`max (S_u m) (S_v m) ≤ convTail S_u S_v m ≤ S_u (m / 2) + S_v (m - m / 2)`. -/
theorem convTail_sandwich {S_u S_v : ℕ → ℝ}
    (hu0 : S_u 0 = 1) (hu_anti : Antitone S_u) (hu_nn : ∀ j, 0 ≤ S_u j)
    (hv0 : S_v 0 = 1) (hv_anti : Antitone S_v) (hv_nn : ∀ j, 0 ≤ S_v j)
    (m : ℕ) :
    max (S_u m) (S_v m) ≤ convTail S_u S_v m ∧
      convTail S_u S_v m ≤ S_u (m / 2) + S_v (m - m / 2) := by
  have hu_w_nn (i : ℕ) : 0 ≤ tailWeight S_u i := sub_nonneg.mpr (hu_anti (Nat.le_succ i))
  have hv_w_nn (i : ℕ) : 0 ≤ tailWeight S_v i := sub_nonneg.mpr (hv_anti (Nat.le_succ i))
  have h1 : S_u m ≤ convTail S_u S_v m := by
    rw [convTail_exact S_u S_v hu0 hv0 m]
    have hs : 0 ≤ ∑ i ∈ Finset.range m, tailWeight S_u i * S_v (m - i) :=
      Finset.sum_nonneg fun i _ => mul_nonneg (hu_w_nn i) (hv_nn _)
    linarith
  have h2 : S_v m ≤ convTail S_u S_v m := by
    rw [convTail_comm, convTail_exact S_v S_u hv0 hu0 m]
    have hs : 0 ≤ ∑ i ∈ Finset.range m, tailWeight S_v i * S_u (m - i) :=
      Finset.sum_nonneg fun i _ => mul_nonneg (hv_w_nn i) (hu_nn _)
    linarith
  have hup : convTail S_u S_v m ≤ S_u (m / 2) + S_v (m - m / 2) := by
    rw [convTail_exact S_u S_v hu0 hv0 m]
    let q := m / 2
    have hqm : q ≤ m := Nat.div_le_self m 2
    have hdisj : Disjoint (Finset.range q) (Finset.Ico q m) :=
      Finset.disjoint_left.mpr fun i hi1 hi2 => by
        simp only [Finset.mem_range, Finset.mem_Ico] at hi1 hi2; omega
    have hunion : Finset.range m = Finset.range q ∪ Finset.Ico q m := by
      ext i; simp only [Finset.mem_range, Finset.mem_union, Finset.mem_Ico]; omega
    rw [hunion, Finset.sum_union hdisj]
    have hlow_half : ∑ i ∈ Finset.range q, tailWeight S_u i * S_v (m - i) ≤ S_v (m - q) := by
      have hpt : ∑ i ∈ Finset.range q, tailWeight S_u i * S_v (m - i) ≤
          ∑ i ∈ Finset.range q, tailWeight S_u i * S_v (m - q) := by
        refine Finset.sum_le_sum fun i hi => ?_
        have hiq : i < q := Finset.mem_range.mp hi
        exact mul_le_mul_of_nonneg_left (hv_anti (by omega)) (hu_w_nn i)
      rw [← Finset.sum_mul, sum_tailWeight S_u hu0 q] at hpt
      have h1u : 1 - S_u q ≤ 1 := by linarith [hu_nn q]
      exact hpt.trans (mul_le_of_le_one_left (hv_nn (m - q)) h1u)
    have hhi_half : S_u m + ∑ i ∈ Finset.Ico q m, tailWeight S_u i * S_v (m - i) ≤ S_u q := by
      have hpt : ∑ i ∈ Finset.Ico q m, tailWeight S_u i * S_v (m - i) ≤
          ∑ i ∈ Finset.Ico q m, tailWeight S_u i := by
        refine Finset.sum_le_sum fun i _ => ?_
        have hv1 : S_v (m - i) ≤ 1 := hv0 ▸ hv_anti (Nat.zero_le _)
        exact mul_le_of_le_one_right (hu_w_nn i) hv1
      rw [sum_tailWeight_Ico S_u hqm] at hpt
      linarith
    dsimp only [q] at hlow_half hhi_half
    linarith
  exact ⟨max_le h1 h2, hup⟩

/-- Power-law cascade tail invariance: convolving two `z`-exponent power-law tails `(j + 1)^(-z)`
(`z > 0`) preserves algebraic order `(m + 1)^(-z) ≤ convTail ≤ 2 ^ (z + 1) * (m + 1)^(-z)`. -/
theorem powerlaw_cascade_tail_invariance {z : ℝ} (hz : 0 < z) (m : ℕ) :
    ((m : ℝ) + 1) ^ (-z) ≤
      convTail (fun j => ((j : ℝ) + 1) ^ (-z)) (fun j => ((j : ℝ) + 1) ^ (-z)) m ∧
    convTail (fun j => ((j : ℝ) + 1) ^ (-z)) (fun j => ((j : ℝ) + 1) ^ (-z)) m ≤
      (2 : ℝ) ^ (z + 1) * ((m : ℝ) + 1) ^ (-z) := by
  let S : ℕ → ℝ := fun j => ((j : ℝ) + 1) ^ (-z)
  have hS0 : S 0 = 1 := by simp [S]
  have hS_anti : Antitone S := fun i j hij =>
    Real.rpow_le_rpow_of_nonpos (by positivity) (by exact_mod_cast Nat.succ_le_succ hij) (by linarith)
  have hS_nn (j : ℕ) : 0 ≤ S j := (Real.rpow_pos_of_pos (by positivity) _).le
  have hsand := convTail_sandwich hS0 hS_anti hS_nn hS0 hS_anti hS_nn m
  refine ⟨(le_max_left _ _).trans hsand.1, ?_⟩
  have hhalf_le : S (m - m / 2) ≤ S (m / 2) := hS_anti (by omega)
  have hpow : S (m / 2) ≤ (2 : ℝ) ^ z * ((m : ℝ) + 1) ^ (-z) := by
    have hm_ge : (m : ℝ) + 1 ≤ 2 * (((m / 2 : ℕ) : ℝ) + 1) := by
      have hnat : m + 1 ≤ 2 * (m / 2 + 1) := by omega
      exact_mod_cast hnat
    have hdiv_le : ((m : ℝ) + 1) / 2 ≤ ((m / 2 : ℕ) : ℝ) + 1 := by linarith
    have h1 : (((m / 2 : ℕ) : ℝ) + 1) ^ (-z) ≤ (((m : ℝ) + 1) / 2) ^ (-z) :=
      Real.rpow_le_rpow_of_nonpos (by positivity) hdiv_le (by linarith)
    have h2 : (((m : ℝ) + 1) / 2) ^ (-z) = (2 : ℝ) ^ z * ((m : ℝ) + 1) ^ (-z) := by
      rw [Real.div_rpow (by positivity) (by norm_num), div_eq_mul_inv, ← Real.rpow_neg (by norm_num)]
      ring
    exact h1.trans_eq h2
  have h2z : (2 : ℝ) ^ (z + 1) = 2 * (2 : ℝ) ^ z := by
    rw [Real.rpow_add (by norm_num), Real.rpow_one]
    ring
  calc convTail (fun j => ((j : ℝ) + 1) ^ (-z)) (fun j => ((j : ℝ) + 1) ^ (-z)) m
      ≤ S (m / 2) + S (m - m / 2) := hsand.2
    _ ≤ S (m / 2) + S (m / 2) := add_le_add le_rfl hhalf_le
    _ ≤ (2 : ℝ) ^ z * ((m : ℝ) + 1) ^ (-z) + (2 : ℝ) ^ z * ((m : ℝ) + 1) ^ (-z) := add_le_add hpow hpow
    _ = (2 : ℝ) ^ (z + 1) * ((m : ℝ) + 1) ^ (-z) := by rw [h2z]; ring

/-- RC-with-power-law cascade tail dominance: cascading exponential RC (`a^j`, `0 < a < 1`) with
power-law (`(j + 1)^(-z)`, `z > 0`) inherits `(m + 1)^(-z)` lower bound and
`a^(m/2) + (m - m/2 + 1)^(-z)` upper bound. -/
theorem rc_powerlaw_cascade_tail_dominance {a z : ℝ} (ha0 : 0 < a) (ha1 : a < 1) (hz : 0 < z)
    (m : ℕ) :
    ((m : ℝ) + 1) ^ (-z) ≤ convTail (fun j => a ^ j) (fun j => ((j : ℝ) + 1) ^ (-z)) m ∧
    convTail (fun j => a ^ j) (fun j => ((j : ℝ) + 1) ^ (-z)) m ≤
      a ^ (m / 2) + (((m - m / 2 : ℕ) : ℝ) + 1) ^ (-z) := by
  let S₁ : ℕ → ℝ := fun j => a ^ j
  let S₂ : ℕ → ℝ := fun j => ((j : ℝ) + 1) ^ (-z)
  have h10 : S₁ 0 = 1 := by simp [S₁]
  have h1_anti : Antitone S₁ := fun i j hij => pow_le_pow_of_le_one ha0.le ha1.le hij
  have h1_nn (j : ℕ) : 0 ≤ S₁ j := (pow_pos ha0 j).le
  have h20 : S₂ 0 = 1 := by simp [S₂]
  have h2_anti : Antitone S₂ := fun i j hij =>
    Real.rpow_le_rpow_of_nonpos (by positivity) (by exact_mod_cast Nat.succ_le_succ hij) (by linarith)
  have h2_nn (j : ℕ) : 0 ≤ S₂ j := (Real.rpow_pos_of_pos (by positivity) _).le
  have hsand := convTail_sandwich h10 h1_anti h1_nn h20 h2_anti h2_nn m
  exact ⟨(le_max_right _ _).trans hsand.1, hsand.2⟩

end CascadeConvolution

/-! ## Section 3: Uncertain-diffusivity lattice (`R(p) = O(1/p)`) and clocked lower bound -/

section DiffusiveLattice

/-- Dimensionless algebraic diffusive tail profile `S_θ(j) = (1 + θ * j)^(-α)`. -/
def diffusiveTail (α θ : ℝ) (j : ℕ) : ℝ :=
  (1 + θ * (j : ℝ)) ^ (-α)

def diffusiveWeight (α θ : ℝ) (j : ℕ) : ℝ :=
  diffusiveTail α θ j - diffusiveTail α θ (j + 1)

theorem diffusiveTail_mvt_bounds {α θ : ℝ} (hα : 0 < α) (hθ : 0 < θ) (j : ℕ) :
    α * θ * (1 + θ * ((j : ℝ) + 1)) ^ (-(α + 1)) ≤ diffusiveWeight α θ j ∧
      diffusiveWeight α θ j ≤ α * θ * (1 + θ * (j : ℝ)) ^ (-(α + 1)) := by
  let f : ℝ → ℝ := fun t => (1 + θ * t) ^ (-α)
  let df : ℝ → ℝ := fun t => (-α * θ) * (1 + θ * t) ^ (-(α + 1))
  have hpos (t : ℝ) (ht : 0 ≤ t) : 0 < 1 + θ * t := by nlinarith
  have hderiv (t : ℝ) (ht : t ∈ Icc (j : ℝ) ((j : ℝ) + 1)) : HasDerivAt f (df t) t := by
    have hpt : 0 < 1 + θ * t := hpos t ((Nat.cast_nonneg j).trans ht.1)
    have hlin : HasDerivAt (fun x : ℝ => 1 + θ * x) θ t := by
      have h1 := ((hasDerivAt_id t).const_mul θ).const_add 1
      simpa using h1
    have hrp := hlin.rpow_const (p := -α) (Or.inl hpt.ne')
    convert hrp using 1
    dsimp only [df]
    have hexp : -α - 1 = -(α + 1) := by ring
    rw [hexp]
    ring
  have hcont : ContinuousOn f (Icc (j : ℝ) ((j : ℝ) + 1)) := fun t ht =>
    (hderiv t ht).continuousAt.continuousWithinAt
  obtain ⟨ξ, hξ, heq⟩ := exists_hasDerivAt_eq_slope f df (by linarith : (j : ℝ) < (j : ℝ) + 1)
    hcont (fun t ht => hderiv t ⟨ht.1.le, ht.2.le⟩)
  have hdiff1 : ((j : ℝ) + 1) - (j : ℝ) = 1 := by ring
  rw [hdiff1, div_one] at heq
  have hj_le : 1 + θ * (j : ℝ) ≤ 1 + θ * ξ := by nlinarith [hξ.1]
  have hξ_le : 1 + θ * ξ ≤ 1 + θ * ((j : ℝ) + 1) := by nlinarith [hξ.2]
  have hpow1 : (1 + θ * ((j : ℝ) + 1)) ^ (-(α + 1)) ≤ (1 + θ * ξ) ^ (-(α + 1)) :=
    Real.rpow_le_rpow_of_nonpos (hpos ξ ((Nat.cast_nonneg j).trans hξ.1.le)) hξ_le (by linarith)
  have hpow2 : (1 + θ * ξ) ^ (-(α + 1)) ≤ (1 + θ * (j : ℝ)) ^ (-(α + 1)) :=
    Real.rpow_le_rpow_of_nonpos (hpos j (Nat.cast_nonneg j)) hj_le (by linarith)
  have hdw : diffusiveWeight α θ j = f (j : ℝ) - f ((j : ℝ) + 1) := by
    unfold diffusiveWeight diffusiveTail f
    push_cast
    rfl
  dsimp only [df] at heq
  rw [hdw]
  constructor
  · nlinarith [mul_le_mul_of_nonneg_left hpow1 (by positivity : 0 ≤ α * θ)]
  · nlinarith [mul_le_mul_of_nonneg_left hpow2 (by positivity : 0 ≤ α * θ)]

private theorem diffusiveWeight_age_antitone {α θ : ℝ} (hα : 0 < α) (hθ : 0 < θ) :
    ∀ {i j : ℕ}, i ≤ j → diffusiveWeight α θ j ≤ diffusiveWeight α θ i := by
  have hstep (m : ℕ) : diffusiveWeight α θ (m + 1) ≤ diffusiveWeight α θ m := by
    have b1 := (diffusiveTail_mvt_bounds hα hθ m).1
    have b2 := (diffusiveTail_mvt_bounds hα hθ (m + 1)).2
    have hcast : ((m + 1 : ℕ) : ℝ) = (m : ℝ) + 1 := by push_cast; ring
    rw [hcast] at b2
    exact b2.trans b1
  intro i j hij
  induction hij with
  | refl => exact le_rfl
  | @step m _ ih => exact (hstep m).trans ih

private theorem diffusiveWeight_theta_antitone {α a b : ℝ} (hα : 0 < α) (ha : 0 < a)
    (hαa : 1 ≤ α * a) {j : ℕ} (hj : 1 ≤ j) {θ₁ θ₂ : ℝ} (hθ₁ : a ≤ θ₁) (_hθ₂ : θ₂ ≤ b)
    (h12 : θ₁ ≤ θ₂) :
    diffusiveWeight α θ₂ j ≤ diffusiveWeight α θ₁ j := by
  let φ : ℝ → ℝ := fun θ => (1 + θ * (j : ℝ)) ^ (-α) - (1 + θ * ((j : ℝ) + 1)) ^ (-α)
  let dφ : ℝ → ℝ := fun θ =>
    (-α * (j : ℝ)) * (1 + θ * (j : ℝ)) ^ (-(α + 1)) -
      (-α * ((j : ℝ) + 1)) * (1 + θ * ((j : ℝ) + 1)) ^ (-(α + 1))
  have hjpos : (0 : ℝ) < j := by exact_mod_cast hj
  have hj1 : (1 : ℝ) ≤ j := by exact_mod_cast hj
  have hθ₁pos : 0 < θ₁ := ha.trans_le hθ₁
  have hpos1 (θ : ℝ) (hθ : θ ∈ Icc θ₁ θ₂) : 0 < 1 + θ * (j : ℝ) := by
    have := hθ₁pos.trans_le hθ.1; nlinarith
  have hpos2 (θ : ℝ) (hθ : θ ∈ Icc θ₁ θ₂) : 0 < 1 + θ * ((j : ℝ) + 1) := by
    have := hθ₁pos.trans_le hθ.1; nlinarith
  have hderiv (θ : ℝ) (hθ : θ ∈ Icc θ₁ θ₂) : HasDerivAt φ (dφ θ) θ := by
    have l1 : HasDerivAt (fun x : ℝ => 1 + x * (j : ℝ)) (j : ℝ) θ := by
      have h := ((hasDerivAt_id θ).mul_const (j : ℝ)).const_add 1
      simpa using h
    have l2 : HasDerivAt (fun x : ℝ => 1 + x * ((j : ℝ) + 1)) ((j : ℝ) + 1) θ := by
      have h := ((hasDerivAt_id θ).mul_const ((j : ℝ) + 1)).const_add 1
      simpa using h
    have d1 := l1.rpow_const (p := -α) (Or.inl (hpos1 θ hθ).ne')
    have d2 := l2.rpow_const (p := -α) (Or.inl (hpos2 θ hθ).ne')
    have hsub := d1.sub d2
    convert hsub using 1
    dsimp only [dφ]
    have hexp : -α - 1 = -(α + 1) := by ring
    rw [hexp]
    ring
  have hdφ_nonpos (θ : ℝ) (hθ : θ ∈ Icc θ₁ θ₂) : dφ θ ≤ 0 := by
    have hθa : a ≤ θ := hθ₁.trans hθ.1
    have hp1 := hpos1 θ hθ
    have hp2 := hpos2 θ hθ
    have hratio_eq : (1 + θ * ((j : ℝ) + 1)) / (1 + θ * (j : ℝ)) =
        1 + θ / (1 + θ * (j : ℝ)) := by
      field_simp [hp1.ne']
      ring
    have hbern : 1 + (α + 1) * (θ / (1 + θ * (j : ℝ))) ≤
        (1 + θ / (1 + θ * (j : ℝ))) ^ (α + 1) := by
      let t_val := θ / (1 + θ * (j : ℝ))
      have ht_nn : 0 ≤ t_val := div_nonneg (ha.trans_le hθa).le hp1.le
      let g : ℝ → ℝ := fun u => (1 + u) ^ (α + 1)
      let dg : ℝ → ℝ := fun u => (α + 1) * (1 + u) ^ α
      have hdg (u : ℝ) (hu : u ∈ Icc 0 t_val) : HasDerivAt g (dg u) u := by
        have h1u : 0 < 1 + u := by linarith [hu.1]
        have hl : HasDerivAt (fun x : ℝ => 1 + x) 1 u := by
          simpa using (hasDerivAt_id u).const_add (1 : ℝ)
        have hp := hl.rpow_const (p := α + 1) (Or.inl h1u.ne')
        convert hp using 1
        dsimp only [dg]
        rw [add_sub_cancel_right, one_mul]
      by_cases ht0 : t_val = 0
      · simp [t_val, ht0]
      · have ht_pos : 0 < t_val := lt_of_le_of_ne ht_nn (Ne.symm ht0)
        obtain ⟨ξ, hξ, heq⟩ := exists_hasDerivAt_eq_slope g dg ht_pos
          (fun u hu => (hdg u hu).continuousAt.continuousWithinAt)
          (fun u hu => hdg u ⟨hu.1.le, hu.2.le⟩)
        have h1ξ : 1 ≤ (1 + ξ) ^ α := Real.one_le_rpow (by linarith [hξ.1]) hα.le
        have hdg_ge : α + 1 ≤ dg ξ := by
          dsimp only [dg]; nlinarith
        have hdiff : g t_val - g 0 = dg ξ * (t_val - 0) :=
          (div_eq_iff (sub_ne_zero.mpr ht_pos.ne')).mp heq.symm
        dsimp only [g] at hdiff
        rw [add_zero, Real.one_rpow, sub_zero] at hdiff
        dsimp only [t_val] at hdiff ⊢
        nlinarith
    have hj_ineq : 1 + 1 / (j : ℝ) ≤ 1 + (α + 1) * (θ / (1 + θ * (j : ℝ))) := by
      have hmul_αθ : 1 ≤ α * θ := hαa.trans (mul_le_mul_of_nonneg_left hθa hα.le)
      have hnum : 1 + θ * (j : ℝ) ≤ (α + 1) * θ * (j : ℝ) := by
        have h1 : 1 ≤ α * θ * (j : ℝ) := by nlinarith
        linarith
      rw [add_le_add_iff_left, mul_div_assoc', div_le_div_iff₀ hjpos hp1]
      linarith
    have hpow_ge : ((j : ℝ) + 1) / (j : ℝ) ≤
        ((1 + θ * ((j : ℝ) + 1)) / (1 + θ * (j : ℝ))) ^ (α + 1) := by
      have hjlhs : ((j : ℝ) + 1) / (j : ℝ) = 1 + 1 / (j : ℝ) := by
        field_simp [hjpos.ne']
      rw [hjlhs, hratio_eq]
      exact hj_ineq.trans hbern
    rw [Real.div_rpow hp2.le hp1.le] at hpow_ge
    have hcross : ((j : ℝ) + 1) * (1 + θ * (j : ℝ)) ^ (α + 1) ≤
        (j : ℝ) * (1 + θ * ((j : ℝ) + 1)) ^ (α + 1) := by
      have h := (div_le_div_iff₀ hjpos (Real.rpow_pos_of_pos hp1 _)).mp hpow_ge
      nlinarith
    have hneg_pow1 : (1 + θ * (j : ℝ)) ^ (-(α + 1)) = ((1 + θ * (j : ℝ)) ^ (α + 1))⁻¹ :=
      Real.rpow_neg hp1.le (α + 1)
    have hneg_pow2 : (1 + θ * ((j : ℝ) + 1)) ^ (-(α + 1)) = ((1 + θ * ((j : ℝ) + 1)) ^ (α + 1))⁻¹ :=
      Real.rpow_neg hp2.le (α + 1)
    have hfrac : ((j : ℝ) + 1) / (1 + θ * ((j : ℝ) + 1)) ^ (α + 1) ≤
        (j : ℝ) / (1 + θ * (j : ℝ)) ^ (α + 1) := by
      rw [div_le_div_iff₀ (Real.rpow_pos_of_pos hp2 _) (Real.rpow_pos_of_pos hp1 _)]
      exact hcross
    dsimp only [dφ]
    rw [hneg_pow1, hneg_pow2]
    have h1 : α * (((j : ℝ) + 1) / (1 + θ * ((j : ℝ) + 1)) ^ (α + 1)) ≤
        α * ((j : ℝ) / (1 + θ * (j : ℝ)) ^ (α + 1)) :=
      mul_le_mul_of_nonneg_left hfrac hα.le
    linarith [show (-α * (j : ℝ)) * ((1 + θ * (j : ℝ)) ^ (α + 1))⁻¹ =
        -(α * ((j : ℝ) / (1 + θ * (j : ℝ)) ^ (α + 1))) by ring,
      show (-α * ((j : ℝ) + 1)) * ((1 + θ * ((j : ℝ) + 1)) ^ (α + 1))⁻¹ =
        -(α * (((j : ℝ) + 1) / (1 + θ * ((j : ℝ) + 1)) ^ (α + 1))) by ring]
  have hanti : AntitoneOn φ (Icc θ₁ θ₂) :=
    antitoneOn_of_hasDerivWithinAt_nonpos (convex_Icc θ₁ θ₂)
      (fun θ hθ => (hderiv θ hθ).continuousAt.continuousWithinAt)
      (fun θ hθ => (hderiv θ (interior_subset hθ)).hasDerivWithinAt)
      (fun θ hθ => hdφ_nonpos θ (interior_subset hθ))
  have hval := hanti (left_mem_Icc.mpr h12) (right_mem_Icc.mpr h12) h12
  simpa only [φ, diffusiveWeight, diffusiveTail, Nat.cast_add, Nat.cast_one] using hval

/-- Monotone single-crossing filter family for uncertain-diffusivity algebraic lattice tails
`S_θ(j) = (1 + θ * j)^(-α)` on `θ ∈ [a, b]` (`1 ≤ α * a`, `0 < a < b`). -/
noncomputable def diffusiveFamily (α a b : ℝ) (hα : 0 < α) (ha : 0 < a) (hab : a < b)
    (hαa : 1 ≤ α * a) : GeneralKernel.KernelFamily a b where
  k := 1
  hk := le_rfl
  hab := hab
  S θ j := diffusiveTail α θ j
  S_zero θ _ := by simp [diffusiveTail]
  S_antitone_age θ hθ i j hij := by
    have hθpos : 0 < θ := ha.trans_le hθ.1
    exact Real.rpow_le_rpow_of_nonpos (by positivity)
      (by nlinarith [show (i : ℝ) ≤ j from Nat.cast_le.mpr hij]) (by linarith)
  S_nonneg θ hθ j := by
    have hθpos : 0 < θ := ha.trans_le hθ.1
    exact (Real.rpow_pos_of_pos (by positivity) _).le
  S_tendsto θ hθ := by
    have hθpos : 0 < θ := ha.trans_le hθ.1
    have hlin : Tendsto (fun j : ℕ => (1 : ℝ) + θ * (j : ℝ)) atTop atTop :=
      tendsto_const_nhds.add_atTop (tendsto_natCast_atTop_atTop.const_mul_atTop hθpos)
    exact (tendsto_rpow_neg_atTop hα).comp hlin
  below_cross j hj θ hθ := by
    have hj0 : j = 0 := by omega
    subst hj0
    simp only [diffusiveTail, Nat.cast_zero, mul_zero, add_zero, Real.one_rpow, zero_add,
      Nat.cast_one, mul_one]
    have h1 : (1 + θ) ^ (-α) ≤ (1 + a) ^ (-α) :=
      Real.rpow_le_rpow_of_nonpos (by linarith) (by linarith [hθ.1]) (by linarith)
    have h2 : (1 + b) ^ (-α) ≤ (1 + θ) ^ (-α) :=
      Real.rpow_le_rpow_of_nonpos (by linarith [ha.trans_le hθ.1]) (by linarith [hθ.2]) (by linarith)
    exact ⟨by linarith, by linarith⟩
  above_cross j hj θ hθ :=
    ⟨diffusiveWeight_theta_antitone hα ha hαa hj hθ.1 le_rfl hθ.2,
     diffusiveWeight_theta_antitone hα ha hαa hj le_rfl hθ.2 hθ.1⟩
  weight_antitone_a _ _ _ hij := diffusiveWeight_age_antitone hα ha hij
  weight_antitone_b _ _ _ hij := diffusiveWeight_age_antitone hα (ha.trans hab) hij

/-- Payment-to-tail ratio of `diffusiveFamily` decays algebraically as `R(p) ≤ C / (p + 1) → 0`. -/
theorem diffusive_payRatio_le {α a b : ℝ} (hα : 0 < α) (ha : 0 < a) (hab : a < b)
    (hαa : 1 ≤ α * a) (p : ℕ) :
    (diffusiveFamily α a b hα ha hab hαa).payRatio p ≤
      (α * max 1 a * (b / a) ^ α) / ((p : ℝ) + 1) := by
  let K := diffusiveFamily α a b hα ha hab hαa
  have hweight : K.weight a p ≤ α * a * (1 + a * (p : ℝ)) ^ (-(α + 1)) :=
    (diffusiveTail_mvt_bounds hα ha p).2
  have ha_pos1 : 0 < 1 + a * (p : ℝ) := by positivity
  have hb_pos1 : 0 < 1 + b * (p : ℝ) := by nlinarith [ha.trans hab]
  have hSb_pos : 0 < K.S b p := Real.rpow_pos_of_pos hb_pos1 _
  have hsplit : (1 + a * (p : ℝ)) ^ (-(α + 1)) =
      (1 + a * (p : ℝ)) ^ (-α) * (1 + a * (p : ℝ))⁻¹ := by
    rw [show -(α + 1) = (-α) + (-1 : ℝ) by ring, Real.rpow_add ha_pos1, Real.rpow_neg_one]
  have hcmp : (1 + b * (p : ℝ)) ^ α ≤ (b / a) ^ α * (1 + a * (p : ℝ)) ^ α := by
    have hmul : 1 + b * (p : ℝ) ≤ (b / a) * (1 + a * (p : ℝ)) := by
      have h1ba : 1 ≤ b / a := (one_le_div ha).mpr hab.le
      calc 1 + b * (p : ℝ) ≤ b / a + b * (p : ℝ) := by linarith
        _ = (b / a) * (1 + a * (p : ℝ)) := by field_simp [ha.ne']
    rw [← Real.mul_rpow (div_nonneg (ha.trans hab).le ha.le) ha_pos1.le]
    exact Real.rpow_le_rpow hb_pos1.le hmul hα.le
  have hdiv : (1 + a * (p : ℝ)) ^ (-α) / K.S b p ≤ (b / a) ^ α := by
    change (1 + a * (p : ℝ)) ^ (-α) / (1 + b * (p : ℝ)) ^ (-α) ≤ (b / a) ^ α
    rw [Real.rpow_neg ha_pos1.le, Real.rpow_neg hb_pos1.le, div_eq_mul_inv, inv_inv,
      ← div_eq_inv_mul, div_le_iff₀ (Real.rpow_pos_of_pos ha_pos1 _)]
    exact hcmp
  have hm_pos : 0 < min 1 a := lt_min zero_lt_one ha
  have hm_le : min 1 a * ((p : ℝ) + 1) ≤ 1 + a * (p : ℝ) := by
    rcases le_total 1 a with h1a | ha1
    · rw [min_eq_left h1a]
      nlinarith [Nat.cast_nonneg (α := ℝ) p]
    · rw [min_eq_right ha1]
      nlinarith
  have hinv_le : (1 + a * (p : ℝ))⁻¹ ≤ (min 1 a * ((p : ℝ) + 1))⁻¹ :=
    inv_anti₀ (mul_pos hm_pos (by positivity)) hm_le
  have ha_div_max : a / min 1 a = max 1 a := by
    rcases le_total 1 a with h1a | ha1
    · rw [min_eq_left h1a, max_eq_right h1a, div_one]
    · rw [min_eq_right ha1, max_eq_left ha1, div_self ha.ne']
  have hpay_eq : K.payRatio p = K.weight a p / K.S b p := rfl
  rw [hpay_eq]
  have hstep1 : K.weight a p / K.S b p ≤
      α * a * ((1 + a * (p : ℝ)) ^ (-α) / K.S b p) * (1 + a * (p : ℝ))⁻¹ := by
    have h1 := div_le_div_of_nonneg_right hweight hSb_pos.le
    rw [hsplit] at h1
    nlinarith [show (α * a * ((1 + a * (p : ℝ)) ^ (-α) * (1 + a * (p : ℝ))⁻¹)) / K.S b p =
      α * a * ((1 + a * (p : ℝ)) ^ (-α) / K.S b p) * (1 + a * (p : ℝ))⁻¹ by ring]
  have hstep2 : α * a * ((1 + a * (p : ℝ)) ^ (-α) / K.S b p) * (1 + a * (p : ℝ))⁻¹ ≤
      α * a * (b / a) ^ α * (min 1 a * ((p : ℝ) + 1))⁻¹ := by
    have h1 : α * a * ((1 + a * (p : ℝ)) ^ (-α) / K.S b p) ≤ α * a * (b / a) ^ α :=
      mul_le_mul_of_nonneg_left hdiv (by positivity)
    exact mul_le_mul h1 hinv_le (inv_nonneg.mpr ha_pos1.le)
      (mul_nonneg (mul_nonneg hα.le ha.le) (Real.rpow_nonneg (div_nonneg (ha.trans hab).le ha.le) _))
  have hstep3 : α * a * (b / a) ^ α * (min 1 a * ((p : ℝ) + 1))⁻¹ =
      (α * max 1 a * (b / a) ^ α) / ((p : ℝ) + 1) := by
    rw [mul_inv, ← ha_div_max]
    ring
  linarith [hstep1, hstep2, hstep3]

/-- Clocked memory barrier for uncertain-diffusivity algebraic lattice tails
`S_θ(j) = (1 + θ * j)^(-α)`: because `R(p) = O(1/p) → 0`, every deterministic
clocked predictor with excess error `≤ δ` requires `Ω(δ^(-(1/α)))` states
(no doubly-logarithmic clocked compression). -/
theorem diffusive_clocked_lower {α a b : ℝ} (hα : 0 < α) (ha : 0 < a) (hab : a < b)
    (hαa : 1 ≤ α * a) :
    let K := diffusiveFamily α a b hα ha hab hαa
    ∃ (c δ₀ : ℝ), 0 < c ∧ 0 < δ₀ ∧
      ∀ δ ∈ Ioo (0 : ℝ) δ₀,
        ∀ {K_st : ℕ} (A : Checkpoint.Clocked (Fin K_st) Bool ℝ),
          (∀ w, K.Accurate δ w (Checkpoint.output A id w)) →
            c * δ ^ (-(1 / α)) ≤ (K_st : ℝ) := by
  intro K
  have hb : 0 < b := ha.trans hab
  let C1 : ℝ := 1 + 3 * b
  have hC1 : 1 < C1 := by dsimp only [C1]; linarith
  let c_lo : ℝ := α * b * C1 ^ (-(α + 1))
  let C_hi : ℝ := α * a * a ^ (-(α + 1))
  have hc_lo : 0 < c_lo := mul_pos (mul_pos hα hb) (Real.rpow_pos_of_pos (by linarith) _)
  have hC_hi : 0 < C_hi := mul_pos (mul_pos hα ha) (Real.rpow_pos_of_pos ha _)
  refine ⟨(c_lo / (16 * C_hi)) * (c_lo / 12) ^ (1 / α), c_lo / 24,
    mul_pos (div_pos hc_lo (by linarith)) (Real.rpow_pos_of_pos (div_pos hc_lo (by norm_num)) _),
    div_pos hc_lo (by norm_num), fun δ hδ K_st A safe => ?_⟩
  have hδpos : 0 < δ := hδ.1
  let X : ℝ := (c_lo / (12 * δ)) ^ (1 / α)
  have hX_gt1 : 1 < X := by
    have hgt : 1 < c_lo / (12 * δ) := by
      rw [one_lt_div (by positivity)]
      linarith [hδ.2]
    exact Real.one_lt_rpow hgt (by positivity)
  let n : ℕ := Nat.floor X
  have hnpos : 0 < n := Nat.floor_pos.mpr hX_gt1.le
  have hn_real : (1 : ℝ) ≤ n := by exact_mod_cast hnpos
  have hn_le_X : (n : ℝ) ≤ X := Nat.floor_le (by positivity)
  have hn_ge_halfX : X / 2 ≤ (n : ℝ) := by
    have h1 : X < (n : ℝ) + 1 := Nat.lt_floor_add_one X
    linarith [hn_real]
  have h12 : 12 * δ ≤ (n : ℝ) * K.weight b (1 + 2 * n - 1) := by
    have heq : 1 + 2 * n - 1 = 2 * n := by omega
    rw [heq]
    have hmvt := (diffusiveTail_mvt_bounds hα hb (2 * n)).1
    have hle_b : 1 + b * (((2 * n : ℕ) : ℝ) + 1) ≤ C1 * (n : ℝ) := by
      have hcast : ((2 * n : ℕ) : ℝ) = 2 * (n : ℝ) := by push_cast; ring
      rw [hcast]
      dsimp only [C1]
      nlinarith [hn_real]
    have hpow_lo : (C1 * (n : ℝ)) ^ (-(α + 1)) ≤ (1 + b * (((2 * n : ℕ) : ℝ) + 1)) ^ (-(α + 1)) :=
      Real.rpow_le_rpow_of_nonpos (by positivity) hle_b (by linarith)
    have hsplit : (C1 * (n : ℝ)) ^ (-(α + 1)) = C1 ^ (-(α + 1)) * (n : ℝ) ^ (-(α + 1)) :=
      Real.mul_rpow (by positivity) (by positivity)
    have hweight_lo : c_lo * (n : ℝ) ^ (-(α + 1)) ≤ K.weight b (2 * n) := by
      change c_lo * (n : ℝ) ^ (-(α + 1)) ≤ diffusiveWeight α b (2 * n)
      calc c_lo * (n : ℝ) ^ (-(α + 1))
          = α * b * (C1 ^ (-(α + 1)) * (n : ℝ) ^ (-(α + 1))) := by dsimp only [c_lo]; ring
        _ = α * b * (C1 * (n : ℝ)) ^ (-(α + 1)) := by rw [← hsplit]
        _ ≤ α * b * (1 + b * (((2 * n : ℕ) : ℝ) + 1)) ^ (-(α + 1)) :=
            mul_le_mul_of_nonneg_left hpow_lo (by positivity)
        _ ≤ diffusiveWeight α b (2 * n) := hmvt
    have hn_mul_pow : (n : ℝ) * (n : ℝ) ^ (-(α + 1)) = (n : ℝ) ^ (-α) := by
      conv_lhs => lhs; rw [← Real.rpow_one (n : ℝ)]
      rw [← Real.rpow_add (by positivity : (0 : ℝ) < n)]
      ring_nf
    have hX_pow : X ^ (-α) ≤ (n : ℝ) ^ (-α) :=
      Real.rpow_le_rpow_of_nonpos (by positivity) hn_le_X (by linarith)
    have hX_eq : X ^ (-α) = 12 * δ / c_lo := by
      dsimp only [X]
      rw [← Real.rpow_mul (by positivity)]
      have hexp : (1 / α) * (-α) = -1 := by field_simp [hα.ne']
      rw [hexp, Real.rpow_neg_one, inv_div]
    have hmain_lo : 12 * δ ≤ (n : ℝ) * (c_lo * (n : ℝ) ^ (-(α + 1))) := by
      calc 12 * δ = c_lo * (12 * δ / c_lo) := by field_simp [hc_lo.ne']
        _ = c_lo * X ^ (-α) := by rw [hX_eq]
        _ ≤ c_lo * (n : ℝ) ^ (-α) := mul_le_mul_of_nonneg_left hX_pow hc_lo.le
        _ = (n : ℝ) * (c_lo * (n : ℝ) ^ (-(α + 1))) := by rw [← hn_mul_pow]; ring
    exact hmain_lo.trans (mul_le_mul_of_nonneg_left hweight_lo (by positivity))
  have hWa : 0 < K.weight a (1 + n) := by
    have h1 := (diffusiveTail_mvt_bounds hα ha (1 + n)).1
    have hpos1 : 0 < α * a * (1 + a * (((1 + n : ℕ) : ℝ) + 1)) ^ (-(α + 1)) := by positivity
    exact hpos1.trans_le h1
  have hSb : 0 < K.S b (1 + n) := by
    change 0 < diffusiveTail α b (1 + n)
    unfold diffusiveTail
    positivity
  have hsub := K.subcritical_payRatio_lower hδpos.le A safe hnpos (le_refl (1 + 2 * n)) h12 hWa hSb
  have hk1 : K.k = 1 := rfl
  simp only [hk1] at hsub
  have hpay_eq : (((n : ℝ) * K.weight b (1 + 2 * n - 1) / K.S b (1 + n)) / (8 * K.payRatio (1 + n))) =
      ((n : ℝ) * K.weight b (1 + 2 * n - 1)) / (8 * K.weight a (1 + n)) := by
    dsimp only [GeneralKernel.KernelFamily.payRatio]
    field_simp [hSb.ne', hWa.ne']
  rw [hpay_eq] at hsub
  have hweight_a_hi : K.weight a (1 + n) ≤ C_hi * (n : ℝ) ^ (-(α + 1)) := by
    have hmvt := (diffusiveTail_mvt_bounds hα ha (1 + n)).2
    have hle_a : a * (n : ℝ) ≤ 1 + a * ((1 + n : ℕ) : ℝ) := by
      have hcast : ((1 + n : ℕ) : ℝ) = 1 + (n : ℝ) := by push_cast; ring
      rw [hcast]
      nlinarith
    have hpow_hi : (1 + a * ((1 + n : ℕ) : ℝ)) ^ (-(α + 1)) ≤ (a * (n : ℝ)) ^ (-(α + 1)) :=
      Real.rpow_le_rpow_of_nonpos (by positivity) hle_a (by linarith)
    have hsplit : (a * (n : ℝ)) ^ (-(α + 1)) = a ^ (-(α + 1)) * (n : ℝ) ^ (-(α + 1)) :=
      Real.mul_rpow ha.le (by positivity)
    calc K.weight a (1 + n)
        ≤ α * a * (1 + a * ((1 + n : ℕ) : ℝ)) ^ (-(α + 1)) := hmvt
      _ ≤ α * a * (a * (n : ℝ)) ^ (-(α + 1)) := mul_le_mul_of_nonneg_left hpow_hi (by positivity)
      _ = C_hi * (n : ℝ) ^ (-(α + 1)) := by rw [hsplit]; dsimp only [C_hi]; ring
  have hweight_b_lo : c_lo * (n : ℝ) ^ (-(α + 1)) ≤ K.weight b (1 + 2 * n - 1) := by
    have heq : 1 + 2 * n - 1 = 2 * n := by omega
    rw [heq]
    have hmvt := (diffusiveTail_mvt_bounds hα hb (2 * n)).1
    have hle_b : 1 + b * (((2 * n : ℕ) : ℝ) + 1) ≤ C1 * (n : ℝ) := by
      have hcast : ((2 * n : ℕ) : ℝ) = 2 * (n : ℝ) := by push_cast; ring
      rw [hcast]; dsimp only [C1]; nlinarith [hn_real]
    have hpow_lo : (C1 * (n : ℝ)) ^ (-(α + 1)) ≤ (1 + b * (((2 * n : ℕ) : ℝ) + 1)) ^ (-(α + 1)) :=
      Real.rpow_le_rpow_of_nonpos (by positivity) hle_b (by linarith)
    have hsplit : (C1 * (n : ℝ)) ^ (-(α + 1)) = C1 ^ (-(α + 1)) * (n : ℝ) ^ (-(α + 1)) :=
      Real.mul_rpow (by positivity) (by positivity)
    calc c_lo * (n : ℝ) ^ (-(α + 1))
        = α * b * (C1 ^ (-(α + 1)) * (n : ℝ) ^ (-(α + 1))) := by dsimp only [c_lo]; ring
      _ = α * b * (C1 * (n : ℝ)) ^ (-(α + 1)) := by rw [← hsplit]
      _ ≤ α * b * (1 + b * (((2 * n : ℕ) : ℝ) + 1)) ^ (-(α + 1)) :=
          mul_le_mul_of_nonneg_left hpow_lo (by positivity)
      _ ≤ K.weight b (2 * n) := hmvt
  have hn_pos_real : (0 : ℝ) < (n : ℝ) := by positivity
  have hpow_pos : 0 < (n : ℝ) ^ (-(α + 1)) := Real.rpow_pos_of_pos hn_pos_real _
  have hdiv_step : (c_lo / (8 * C_hi)) * (n : ℝ) ≤
      ((n : ℝ) * K.weight b (1 + 2 * n - 1)) / (8 * K.weight a (1 + n)) := by
    have hnum : (n : ℝ) * (c_lo * (n : ℝ) ^ (-(α + 1))) ≤ (n : ℝ) * K.weight b (1 + 2 * n - 1) :=
      mul_le_mul_of_nonneg_left hweight_b_lo hn_pos_real.le
    have hden : 8 * K.weight a (1 + n) ≤ 8 * (C_hi * (n : ℝ) ^ (-(α + 1))) :=
      mul_le_mul_of_nonneg_left hweight_a_hi (by norm_num)
    have hratio : ((n : ℝ) * (c_lo * (n : ℝ) ^ (-(α + 1)))) / (8 * (C_hi * (n : ℝ) ^ (-(α + 1)))) ≤
        ((n : ℝ) * K.weight b (1 + 2 * n - 1)) / (8 * K.weight a (1 + n)) :=
      div_le_div₀ ((mul_nonneg hn_pos_real.le (mul_nonneg hc_lo.le hpow_pos.le)).trans hnum)
        hnum (mul_pos (by norm_num) hWa) hden
    have hsimp : ((n : ℝ) * (c_lo * (n : ℝ) ^ (-(α + 1)))) / (8 * (C_hi * (n : ℝ) ^ (-(α + 1)))) =
        (c_lo / (8 * C_hi)) * (n : ℝ) := by
      field_simp [hC_hi.ne', hpow_pos.ne']
    rwa [hsimp] at hratio
  have hX_split : X = (c_lo / 12) ^ (1 / α) * δ ^ (-(1 / α)) := by
    dsimp only [X]
    have hrew : c_lo / (12 * δ) = (c_lo / 12) * δ⁻¹ := by ring
    rw [hrew, Real.mul_rpow (div_pos hc_lo (by norm_num)).le (inv_nonneg.mpr hδpos.le),
      Real.inv_rpow hδpos.le, ← Real.rpow_neg hδpos.le]
  have hc_final : (c_lo / (16 * C_hi)) * (c_lo / 12) ^ (1 / α) * δ ^ (-(1 / α)) ≤
      (c_lo / (8 * C_hi)) * (n : ℝ) := by
    calc (c_lo / (16 * C_hi)) * (c_lo / 12) ^ (1 / α) * δ ^ (-(1 / α))
        = (c_lo / (8 * C_hi)) * (X / 2) := by rw [hX_split]; ring
      _ ≤ (c_lo / (8 * C_hi)) * (n : ℝ) :=
          mul_le_mul_of_nonneg_left hn_ge_halfX (div_nonneg hc_lo.le (by linarith))
  exact hc_final.trans (hdiv_step.trans hsub)

/-- Real-input randomized offline logarithmic lower bound for uncertain-diffusivity
lattice filters via `ExtremalGeometry.kernelStrictVertexRay`. -/
theorem diffusive_real_randomized_lower {α a b : ℝ} (hα : 0 < α) (ha : 0 < a) (hab : a < b)
    (hαa : 1 ≤ α * a) {δ η : ℝ} (hδ : 0 < δ) (hη : η ≤ 1)
    {K_st : ℕ} {Rcoin : Type} [Fintype Rcoin]
    (E : RandomizedLower.RandOffline K_st Rcoin ℝ ℝ)
    (safe : RandomizedLower.RandOfflineSafe E
      (fun w y => BoundedReal.UnitStream w →
        (ExtremalGeometry.kernelFilterPair (diffusiveFamily α a b hα ha hab hαa) rfl).Safe δ w y) η) :
    (1 - η) *
      (Real.log (1 + ((1 + a) ^ (-α) - (1 + b) ^ (-α)) / (2 * δ)) /
        Real.log ((1 - (1 + b) ^ (-α)) / (1 - (1 + a) ^ (-α)))) ≤ (K_st : ℝ) := by
  let KF := diffusiveFamily α a b hα ha hab hαa
  have ha1 : 1 < 1 + a := by linarith
  have hb1 : 1 + a < 1 + b := by linarith
  have ha_pos : 0 < 1 + a := by linarith
  have hb_pos : 0 < 1 + b := by linarith
  have hSa1 : KF.S a 1 < 1 := by
    dsimp only [KF, diffusiveFamily, diffusiveTail]
    simp only [Nat.cast_one, mul_one]
    simpa using Real.rpow_lt_rpow_of_exponent_lt ha1 (by linarith : -α < 0)
  have hSab : KF.S b 1 < KF.S a 1 := by
    dsimp only [KF, diffusiveFamily, diffusiveTail]
    simp only [Nat.cast_one, mul_one]
    rw [Real.rpow_neg hb_pos.le, Real.rpow_neg ha_pos.le]
    exact inv_strictAnti₀ (Real.rpow_pos_of_pos ha_pos α)
      (Real.rpow_lt_rpow ha_pos.le hb1 hα)
  let R := ExtremalGeometry.kernelStrictVertexRay KF rfl hSa1 hSab
  have hstrict : R.s0 < R.s1 := by
    dsimp only [R, ExtremalGeometry.kernelStrictVertexRay]
    linarith
  have hlow := ExtremalGeometry.strict_vertex_randomized_lower R hstrict hδ hη E safe
  have hSa : KF.S a 1 = (1 + a) ^ (-α) := by
    change diffusiveTail α a 1 = _
    simp [diffusiveTail]
  have hSb : KF.S b 1 = (1 + b) ^ (-α) := by
    change diffusiveTail α b 1 = _
    simp [diffusiveTail]
  have hs0 : R.s0 = 1 - (1 + a) ^ (-α) := by
    change 1 - KF.S a 1 = _; rw [hSa]
  have hs1 : R.s1 = 1 - (1 + b) ^ (-α) := by
    change 1 - KF.S b 1 = _; rw [hSb]
  rw [hs0, hs1] at hlow
  have hdiff : (1 - (1 + b) ^ (-α)) - (1 - (1 + a) ^ (-α)) = (1 + a) ^ (-α) - (1 + b) ^ (-α) := by
    ring
  rwa [hdiff] at hlow

end DiffusiveLattice

/-! ## Section 4: Two-stage RC cascade, wrapping excess, and modular vs. joint separation -/

section RCCascade

/-- Two-stage exponential cascade weight with fixed Stage-1 retention `a₀` and unknown
Stage-2 damping rate `θ ∈ [1 - h, 1 - l]` (so Stage-2 retention `r = 1 - θ ∈ [l, h]`). -/
def rcCascadeWeight (a₀ θ : ℝ) (j : ℕ) : ℝ :=
  (1 - a₀) * θ * ∑ m ∈ Finset.range (j + 1), (1 - θ) ^ m * a₀ ^ (j - m)

/-- Exact closed-form tail `S_θ(j)` summing `rcCascadeWeight a₀ θ m` for `m ≥ j`. -/
def rcCascadeTail (a₀ θ : ℝ) (j : ℕ) : ℝ :=
  ((1 - a₀) * (1 - θ) ^ (j + 1) - θ * a₀ ^ (j + 1)) / ((1 - θ) - a₀)

private theorem geom_diff_mul_eq (r a₀ : ℝ) (j : ℕ) :
    (r - a₀) * ∑ m ∈ Finset.range (j + 1), r ^ m * a₀ ^ (j - m) =
      r ^ (j + 1) - a₀ ^ (j + 1) := by
  induction j with
  | zero => simp
  | succ j ih =>
    rw [Finset.sum_range_succ]
    have hsplit : ∑ m ∈ Finset.range (j + 1), r ^ m * a₀ ^ (j + 1 - m) =
        a₀ * ∑ m ∈ Finset.range (j + 1), r ^ m * a₀ ^ (j - m) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun m hm => ?_
      have hm_le : m ≤ j := Nat.lt_succ_iff.mp (Finset.mem_range.mp hm)
      have hpow : a₀ ^ (j + 1 - m) = a₀ * a₀ ^ (j - m) := by
        rw [show j + 1 - m = (j - m) + 1 by omega, pow_succ']
      rw [hpow]; ring
    rw [hsplit, Nat.sub_self, pow_zero, mul_one]
    calc (r - a₀) * (a₀ * ∑ m ∈ Finset.range (j + 1), r ^ m * a₀ ^ (j - m) + r ^ (j + 1))
        = a₀ * ((r - a₀) * ∑ m ∈ Finset.range (j + 1), r ^ m * a₀ ^ (j - m)) +
          (r - a₀) * r ^ (j + 1) := by ring
      _ = a₀ * (r ^ (j + 1) - a₀ ^ (j + 1)) + (r - a₀) * r ^ (j + 1) := by rw [ih]
      _ = r ^ (j + 1 + 1) - a₀ ^ (j + 1 + 1) := by ring

theorem rcCascadeTail_zero {a₀ θ : ℝ} (hneq : (1 - θ) - a₀ ≠ 0) :
    rcCascadeTail a₀ θ 0 = 1 := by
  unfold rcCascadeTail
  have hnum : (1 - a₀) * (1 - θ) ^ (0 + 1) - θ * a₀ ^ (0 + 1) = (1 - θ) - a₀ := by ring
  rw [hnum, div_self hneq]

theorem rcCascadeTail_sub {a₀ θ : ℝ} (hneq : (1 - θ) - a₀ ≠ 0) (j : ℕ) :
    rcCascadeTail a₀ θ j - rcCascadeTail a₀ θ (j + 1) = rcCascadeWeight a₀ θ j := by
  unfold rcCascadeTail rcCascadeWeight
  have hgeom := geom_diff_mul_eq (1 - θ) a₀ j
  have hnum :
      ((1 - a₀) * (1 - θ) ^ (j + 1) - θ * a₀ ^ (j + 1)) -
        ((1 - a₀) * (1 - θ) ^ (j + 1 + 1) - θ * a₀ ^ (j + 1 + 1)) =
      (1 - a₀) * θ * ((1 - θ) ^ (j + 1) - a₀ ^ (j + 1)) := by ring
  rw [← sub_div, hnum, ← hgeom]
  field_simp [hneq]

private theorem rcCascadeWeight_age_antitone {a₀ r : ℝ} (ha0 : 0 < a₀) (har : a₀ < r) (hr : r ≤ 1 / 2)
    (j : ℕ) :
    (1 - a₀) * (1 - r) * ∑ m ∈ Finset.range (j + 1 + 1), r ^ m * a₀ ^ (j + 1 - m) ≤
      (1 - a₀) * (1 - r) * ∑ m ∈ Finset.range (j + 1), r ^ m * a₀ ^ (j - m) := by
  have hsum_diff :
      (r - a₀) * (∑ m ∈ Finset.range (j + 1), r ^ m * a₀ ^ (j - m) -
        ∑ m ∈ Finset.range (j + 1 + 1), r ^ m * a₀ ^ (j + 1 - m)) =
      (r ^ (j + 1) - a₀ ^ (j + 1)) - (r ^ (j + 1 + 1) - a₀ ^ (j + 1 + 1)) := by
    rw [mul_sub, geom_diff_mul_eq, geom_diff_mul_eq]
  have hrhs_eq :
      (r ^ (j + 1) - a₀ ^ (j + 1)) - (r ^ (j + 1 + 1) - a₀ ^ (j + 1 + 1)) =
      r ^ (j + 1) * (1 - r) - a₀ ^ (j + 1) * (1 - a₀) := by ring
  let φ : ℝ → ℝ := fun x => x ^ (j + 1) * (1 - x)
  let dφ : ℝ → ℝ := fun x => x ^ j * ((j + 1 : ℝ) - ((j : ℝ) + 2) * x)
  have hderiv (x : ℝ) (_ : x ∈ Icc a₀ r) : HasDerivAt φ (dφ x) x := by
    have h1 : HasDerivAt (fun t : ℝ => t ^ (j + 1)) (((j + 1 : ℕ) : ℝ) * x ^ j) x := by
      simpa using hasDerivAt_pow (j + 1) x
    have h2 : HasDerivAt (fun t : ℝ => (1 : ℝ) - t) (-1) x := by
      simpa using (hasDerivAt_id x).const_sub (1 : ℝ)
    have hmul := h1.mul h2
    convert hmul using 1
    dsimp only [dφ]
    push_cast
    ring
  have hdφ_nonneg (x : ℝ) (hx : x ∈ Icc a₀ r) : 0 ≤ dφ x := by
    have hx0 : 0 ≤ x := ha0.le.trans hx.1
    have hxr : x ≤ 1 / 2 := hx.2.trans hr
    have hj0 : (0 : ℝ) ≤ (j : ℝ) := Nat.cast_nonneg j
    have hlin : ((j : ℝ) + 2) * x ≤ (j + 1 : ℝ) := by nlinarith
    exact mul_nonneg (pow_nonneg hx0 j) (sub_nonneg.mpr hlin)
  have hmono : MonotoneOn φ (Icc a₀ r) :=
    monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc a₀ r)
      (fun x hx => (hderiv x hx).continuousAt.continuousWithinAt)
      (fun x hx => (hderiv x (interior_subset hx)).hasDerivWithinAt)
      (fun x hx => hdφ_nonneg x (interior_subset hx))
  have hφ_le : φ a₀ ≤ φ r := hmono (left_mem_Icc.mpr har.le) (right_mem_Icc.mpr har.le) har.le
  have hprod_nn : 0 ≤ (r - a₀) * (∑ m ∈ Finset.range (j + 1), r ^ m * a₀ ^ (j - m) -
      ∑ m ∈ Finset.range (j + 1 + 1), r ^ m * a₀ ^ (j + 1 - m)) := by
    dsimp only [φ] at hφ_le
    linarith
  have hinner : ∑ m ∈ Finset.range (j + 1 + 1), r ^ m * a₀ ^ (j + 1 - m) ≤
      ∑ m ∈ Finset.range (j + 1), r ^ m * a₀ ^ (j - m) := by
    nlinarith [sub_pos.mpr har]
  have hcoeff : 0 ≤ (1 - a₀) * (1 - r) := mul_nonneg (by linarith) (by linarith)
  exact mul_le_mul_of_nonneg_left hinner hcoeff

private theorem rcCascadeWeight_r_mono {a₀ r₁ r₂ : ℝ} (ha0 : 0 < a₀) (har : a₀ ≤ r₁)
    (h12 : r₁ ≤ r₂) (hc : 2 * r₂ + a₀ ≤ 1) {j : ℕ} (hj : 1 ≤ j) :
    (1 - r₁) * ∑ m ∈ Finset.range (j + 1), r₁ ^ m * a₀ ^ (j - m) ≤
      (1 - r₂) * ∑ m ∈ Finset.range (j + 1), r₂ ^ m * a₀ ^ (j - m) := by
  let ψ (r : ℝ) : ℝ :=
    a₀ ^ (j - 1) * (a₀ * (1 - r) + (r - r ^ 2)) +
      ∑ m ∈ Finset.Ico 2 (j + 1), a₀ ^ (j - m) * (r ^ m - r ^ (m + 1))
  let dψ (r : ℝ) : ℝ :=
    a₀ ^ (j - 1) * (1 - 2 * r - a₀) +
      ∑ m ∈ Finset.Ico 2 (j + 1), a₀ ^ (j - m) * (((m : ℝ) * r ^ (m - 1)) - ((m : ℝ) + 1) * r ^ m)
  have hψ_eq (r : ℝ) :
      (1 - r) * ∑ m ∈ Finset.range (j + 1), r ^ m * a₀ ^ (j - m) = ψ r := by
    rw [Finset.mul_sum]
    have hdisj : Disjoint (Finset.range 2) (Finset.Ico 2 (j + 1)) :=
      Finset.disjoint_left.mpr fun m hm1 hm2 => by
        simp only [Finset.mem_range, Finset.mem_Ico] at hm1 hm2; omega
    have hunion : Finset.range (j + 1) = Finset.range 2 ∪ Finset.Ico 2 (j + 1) := by
      ext m; simp only [Finset.mem_range, Finset.mem_union, Finset.mem_Ico]; omega
    rw [hunion, Finset.sum_union hdisj, Finset.sum_range_succ, Finset.sum_range_one]
    have hsub0 : j - 0 = (j - 1) + 1 := by omega
    have h01 : (1 - r) * (r ^ 0 * a₀ ^ (j - 0)) + (1 - r) * (r ^ 1 * a₀ ^ (j - 1)) =
        a₀ ^ (j - 1) * (a₀ * (1 - r) + (r - r ^ 2)) := by
      rw [hsub0, pow_succ', pow_zero, pow_one]; ring
    have hIco : ∑ m ∈ Finset.Ico 2 (j + 1), (1 - r) * (r ^ m * a₀ ^ (j - m)) =
        ∑ m ∈ Finset.Ico 2 (j + 1), a₀ ^ (j - m) * (r ^ m - r ^ (m + 1)) :=
      Finset.sum_congr rfl fun m _ => by rw [pow_succ]; ring
    dsimp only [ψ]
    linarith
  have hderiv (r : ℝ) (_ : r ∈ Icc r₁ r₂) : HasDerivAt ψ (dψ r) r := by
    have hbase : HasDerivAt (fun t : ℝ => a₀ ^ (j - 1) * (a₀ * (1 - t) + (t - t ^ 2)))
        (a₀ ^ (j - 1) * (1 - 2 * r - a₀)) r := by
      have d1 : HasDerivAt (fun t : ℝ => a₀ * (1 - t) + (t - t ^ 2)) (1 - 2 * r - a₀) r := by
        have ht1 : HasDerivAt (fun t : ℝ => 1 - t) (-1) r := by
          simpa using (hasDerivAt_id r).const_sub (1 : ℝ)
        have ht2 : HasDerivAt (fun t : ℝ => t ^ 2) (2 * r ^ 1) r := by
          simpa using hasDerivAt_pow 2 r
        have hsum_t : HasDerivAt (fun t : ℝ => a₀ * (1 - t) + (t - t ^ 2))
            (a₀ * (-1) + (1 - 2 * r ^ 1)) r :=
          HasDerivAt.add (ht1.const_mul a₀) (HasDerivAt.sub (hasDerivAt_id r) ht2)
        convert hsum_t using 1
        ring
      exact d1.const_mul (a₀ ^ (j - 1))
    have hsum : HasDerivAt
        (fun t : ℝ => ∑ m ∈ Finset.Ico 2 (j + 1), a₀ ^ (j - m) * (t ^ m - t ^ (m + 1)))
        (∑ m ∈ Finset.Ico 2 (j + 1), a₀ ^ (j - m) * (((m : ℝ) * r ^ (m - 1)) - ((m : ℝ) + 1) * r ^ m))
        r := by
      apply HasDerivAt.fun_sum
      intro m _
      have d1 : HasDerivAt (fun t : ℝ => t ^ m) ((m : ℝ) * r ^ (m - 1)) r := hasDerivAt_pow m r
      have d2 : HasDerivAt (fun t : ℝ => t ^ (m + 1)) (((m + 1 : ℕ) : ℝ) * r ^ m) r := by
        simpa using hasDerivAt_pow (m + 1) r
      convert (d1.sub d2).const_mul (a₀ ^ (j - m)) using 1
      push_cast; ring
    exact hbase.add hsum
  have hdψ_nn (r : ℝ) (hr : r ∈ Icc r₁ r₂) : 0 ≤ dψ r := by
    have hr0 : 0 ≤ r := (ha0.le.trans har).trans hr.1
    have h2r : 2 * r + a₀ ≤ 1 := by linarith [hr.2]
    have hterm1 : 0 ≤ a₀ ^ (j - 1) * (1 - 2 * r - a₀) :=
      mul_nonneg (pow_nonneg ha0.le _) (by linarith)
    have hterm2 : 0 ≤ ∑ m ∈ Finset.Ico 2 (j + 1),
        a₀ ^ (j - m) * (((m : ℝ) * r ^ (m - 1)) - ((m : ℝ) + 1) * r ^ m) := by
      refine Finset.sum_nonneg fun m hm => ?_
      have hm2 : 2 ≤ m := (Finset.mem_Ico.mp hm).1
      have hfac : ((m : ℝ) * r ^ (m - 1)) - ((m : ℝ) + 1) * r ^ m =
          r ^ (m - 1) * ((m : ℝ) - ((m : ℝ) + 1) * r) := by
        have hpow : r ^ m = r ^ (m - 1) * r := by
          conv_lhs => rw [show m = (m - 1) + 1 by omega, pow_succ]
        rw [hpow]; ring
      rw [hfac]
      have hr_half : r ≤ 1 / 2 := by linarith
      have hm_real : (2 : ℝ) ≤ m := by exact_mod_cast hm2
      have hnonneg : 0 ≤ (m : ℝ) - ((m : ℝ) + 1) * r := by nlinarith
      exact mul_nonneg (pow_nonneg ha0.le _) (mul_nonneg (pow_nonneg hr0 _) hnonneg)
    dsimp only [dψ]
    linarith
  have hmono : MonotoneOn ψ (Icc r₁ r₂) :=
    monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc r₁ r₂)
      (fun r hr => (hderiv r hr).continuousAt.continuousWithinAt)
      (fun r hr => (hderiv r (interior_subset hr)).hasDerivWithinAt)
      (fun r hr => hdψ_nn r (interior_subset hr))
  rw [hψ_eq r₁, hψ_eq r₂]
  exact hmono (left_mem_Icc.mpr h12) (right_mem_Icc.mpr h12) h12

private lemma rcCascade_tail_antitone {a₀ r : ℝ} (ha0 : 0 < a₀) (har : a₀ < r) (hr : r ≤ 1 / 2)
    {i j : ℕ} (hij : i ≤ j) :
    rcCascadeTail a₀ (1 - r) j - rcCascadeTail a₀ (1 - r) (j + 1) ≤
      rcCascadeTail a₀ (1 - r) i - rcCascadeTail a₀ (1 - r) (i + 1) := by
  have hsub1 : (1 - (1 - r)) - a₀ ≠ 0 := by linarith
  rw [rcCascadeTail_sub hsub1 j, rcCascadeTail_sub hsub1 i]
  have hstep (m : ℕ) :
      rcCascadeWeight a₀ (1 - r) (m + 1) ≤ rcCascadeWeight a₀ (1 - r) m := by
    simpa only [rcCascadeWeight, sub_sub_cancel] using
      rcCascadeWeight_age_antitone ha0 har hr m
  induction hij with
  | refl => exact le_rfl
  | @step m _ ih => exact (hstep m).trans ih

/-- Monotone single-crossing filter family for a 2-stage RC cascade `RC(a₀) * RC(r)`
parameterized by `θ = 1 - r ∈ [1 - h, 1 - l]` (`0 < a₀ < l < h`, `2 * h + a₀ ≤ 1`). -/
noncomputable def rcCascadeFamily {a₀ l h : ℝ} (ha0 : 0 < a₀) (hal : a₀ < l) (hlh : l < h)
    (hcap : 2 * h + a₀ ≤ 1) : GeneralKernel.KernelFamily (1 - h) (1 - l) where
  k := 1
  hk := le_rfl
  hab := by linarith
  S θ j := rcCascadeTail a₀ θ j
  S_zero θ hθ := rcCascadeTail_zero (by linarith [hθ.2])
  S_antitone_age θ hθ i j hij := by
    have hr_nn : 0 ≤ 1 - θ := by linarith [hθ.2]
    have hθ_nn : 0 ≤ θ := by
      have hh1 : h < 1 / 2 := by linarith
      linarith [hθ.1]
    have hw_nn (m : ℕ) : 0 ≤ rcCascadeWeight a₀ θ m := by
      unfold rcCascadeWeight
      have ha1 : 0 ≤ 1 - a₀ := by linarith
      exact mul_nonneg (mul_nonneg ha1 hθ_nn)
        (Finset.sum_nonneg fun q _ => mul_nonneg (pow_nonneg hr_nn q) (pow_nonneg ha0.le _))
    have hstep (m : ℕ) : rcCascadeTail a₀ θ (m + 1) ≤ rcCascadeTail a₀ θ m := by
      have hsub := rcCascadeTail_sub (a₀ := a₀) (θ := θ) (by linarith [hθ.2]) m
      linarith [hw_nn m]
    induction hij with
    | refl => exact le_rfl
    | @step m _ ih => exact (hstep m).trans ih
  S_nonneg θ hθ j := by
    have hr_ge : a₀ < 1 - θ := by linarith [hθ.2]
    have hθ_nn : 0 ≤ θ := by
      have hh1 : h < 1 / 2 := by linarith
      linarith [hθ.1]
    have hθ_le : θ ≤ 1 - a₀ := by linarith [hr_ge]
    have hpow_le : a₀ ^ (j + 1) ≤ (1 - θ) ^ (j + 1) :=
      pow_le_pow_left₀ ha0.le hr_ge.le _
    have hnum_nn : 0 ≤ (1 - a₀) * (1 - θ) ^ (j + 1) - θ * a₀ ^ (j + 1) := by
      have hmul := mul_le_mul hθ_le hpow_le (pow_nonneg ha0.le _) (by linarith)
      linarith
    unfold rcCascadeTail
    exact div_nonneg hnum_nn (by linarith)
  S_tendsto θ hθ := by
    have hr_nn : 0 ≤ 1 - θ := by linarith [hθ.2]
    have hr_lt1 : 1 - θ < 1 := by linarith [hθ.1, show h < 1 / 2 by linarith]
    have ha0_lt1 : a₀ < 1 := by linarith
    have ht1 : Tendsto (fun j : ℕ => (1 - a₀) * (1 - θ) ^ (j + 1)) atTop (𝓝 0) := by
      have ht := (tendsto_pow_atTop_nhds_zero_of_lt_one hr_nn hr_lt1).comp (tendsto_add_atTop_nat 1)
      simpa using ht.const_mul (1 - a₀)
    have ht2 : Tendsto (fun j : ℕ => θ * a₀ ^ (j + 1)) atTop (𝓝 0) := by
      have ht := (tendsto_pow_atTop_nhds_zero_of_lt_one ha0.le ha0_lt1).comp (tendsto_add_atTop_nat 1)
      simpa using ht.const_mul θ
    have ht := (ht1.sub ht2).div_const ((1 - θ) - a₀)
    simpa [rcCascadeTail] using ht
  below_cross j hj θ hθ := by
    have hj0 : j = 0 := by omega
    subst hj0
    have hneq1 : (1 - (1 - h)) - a₀ ≠ 0 := by linarith
    have hneqθ : (1 - θ) - a₀ ≠ 0 := by linarith [hθ.2]
    have hneq2 : (1 - (1 - l)) - a₀ ≠ 0 := by linarith
    simp only [zero_add]
    have hrew0 (z : ℝ) (hz : (1 - z) - a₀ ≠ 0) :
        rcCascadeTail a₀ z 0 - rcCascadeTail a₀ z 1 = rcCascadeWeight a₀ z 0 :=
      rcCascadeTail_sub hz 0
    rw [hrew0 (1 - h) hneq1, hrew0 θ hneqθ, hrew0 (1 - l) hneq2]
    have hweq (z : ℝ) : rcCascadeWeight a₀ z 0 = (1 - a₀) * z := by
      simp [rcCascadeWeight]
    rw [hweq, hweq, hweq]
    have ha1 : 0 ≤ 1 - a₀ := by linarith
    exact ⟨mul_le_mul_of_nonneg_left hθ.1 ha1, mul_le_mul_of_nonneg_left hθ.2 ha1⟩
  above_cross j hj θ hθ := by
    have hrew (z : ℝ) (hz : (1 - z) - a₀ ≠ 0) :
        rcCascadeTail a₀ z j - rcCascadeTail a₀ z (j + 1) = rcCascadeWeight a₀ z j :=
      rcCascadeTail_sub hz j
    have hneq1 : (1 - (1 - h)) - a₀ ≠ 0 := by linarith
    have hneqθ : (1 - θ) - a₀ ≠ 0 := by linarith [hθ.2]
    have hneq2 : (1 - (1 - l)) - a₀ ≠ 0 := by linarith
    rw [hrew (1 - h) hneq1, hrew θ hneqθ, hrew (1 - l) hneq2]
    have hweq (z : ℝ) : rcCascadeWeight a₀ z j =
        (1 - a₀) * ((1 - (1 - z)) * ∑ m ∈ Finset.range (j + 1), (1 - z) ^ m * a₀ ^ (j - m)) := by
      unfold rcCascadeWeight; ring
    rw [hweq (1 - h), hweq θ, hweq (1 - l)]
    have ha1 : 0 ≤ 1 - a₀ := by linarith
    refine ⟨mul_le_mul_of_nonneg_left ?_ ha1, mul_le_mul_of_nonneg_left ?_ ha1⟩
    · simpa only [sub_sub_cancel] using
        rcCascadeWeight_r_mono (r₁ := l) (r₂ := 1 - θ) ha0 hal.le
          (by linarith [hθ.2]) (by linarith [hθ.1]) hj
    · simpa only [sub_sub_cancel] using
        rcCascadeWeight_r_mono (r₁ := 1 - θ) (r₂ := h) ha0 (by linarith [hθ.2])
          (by linarith [hθ.1]) hcap hj
  weight_antitone_a _ _ _ hij :=
    rcCascade_tail_antitone ha0 (by linarith) (by linarith) hij
  weight_antitone_b _ _ _ hij :=
    rcCascade_tail_antitone ha0 hal (by linarith) hij

/-- Exact full-history worst-case diameter of the 2-stage cascade `RC(a₀) * RC(r)`
with `r ∈ [l, h]`: `D_cas = (1 - a₀) * (h - l)`. -/
theorem rcCascade_diam_exact {a₀ l h : ℝ} (ha0 : 0 < a₀) (hal : a₀ < l) (hlh : l < h)
    (hcap : 2 * h + a₀ ≤ 1) :
    (rcCascadeFamily ha0 hal hlh hcap).diam = (1 - a₀) * (h - l) := by
  unfold GeneralKernel.KernelFamily.diam
  change rcCascadeTail a₀ (1 - h) 1 - rcCascadeTail a₀ (1 - l) 1 = (1 - a₀) * (h - l)
  have h1 : rcCascadeTail a₀ (1 - h) 1 = 1 - (1 - a₀) * (1 - h) := by
    have hz := rcCascadeTail_zero (a₀ := a₀) (θ := 1 - h) (by linarith)
    have hs := rcCascadeTail_sub (a₀ := a₀) (θ := 1 - h) (by linarith) 0
    have hw : rcCascadeWeight a₀ (1 - h) 0 = (1 - a₀) * (1 - h) := by simp [rcCascadeWeight]
    linarith
  have h2 : rcCascadeTail a₀ (1 - l) 1 = 1 - (1 - a₀) * (1 - l) := by
    have hz := rcCascadeTail_zero (a₀ := a₀) (θ := 1 - l) (by linarith)
    have hs := rcCascadeTail_sub (a₀ := a₀) (θ := 1 - l) (by linarith) 0
    have hw : rcCascadeWeight a₀ (1 - l) 0 = (1 - a₀) * (1 - l) := by simp [rcCascadeWeight]
    linarith
  rw [h1, h2]
  ring

/-- Wrapping excess between naive modular Stage-1/Stage-2 interval composition (floor `(h - l)/2`)
and true joint cascade floor `(1 - a₀) * (h - l) / 2`: exact diameter difference equals
`a₀ * (h - l)`. -/
theorem rcCascade_wrapping_excess {a₀ l h : ℝ} (ha0 : 0 < a₀) (hal : a₀ < l) (hlh : l < h)
    (hcap : 2 * h + a₀ ≤ 1) :
    (rcCascadeFamily ha0 hal hlh hcap).diam + a₀ * (h - l) = h - l := by
  rw [rcCascade_diam_exact ha0 hal hlh hcap]
  ring

/-- Joint binary-input clocked upper bound for `rcCascadeFamily`: achieves error `D_cas / 2 + δ`
in `O(log log (1/δ))` states via `GeneralKernel.KernelFamily.supercritical_geometric_upper`. -/
theorem rcCascade_joint_clocked_upper {a₀ l h : ℝ} (ha0 : 0 < a₀) (hal : a₀ < l) (hlh : l < h)
    (hcap : 2 * h + a₀ ≤ 1) :
    let K := rcCascadeFamily ha0 hal hlh hcap
    ∃ (CClk δ₀ : ℝ), 0 < CClk ∧ 0 < δ₀ ∧
      ∀ δ ∈ Ioo (0 : ℝ) δ₀,
        ∃ (K_st : ℕ) (A : Checkpoint.Clocked (Fin K_st) Bool ℝ),
          (K_st : ℝ) ≤ CClk * (Real.log (-Real.log δ) + 1) ∧
          ∀ w, K.Accurate δ w (Checkpoint.output A id w) := by
  intro K
  have hh_half : h < 1 / 2 := by linarith
  have hl0 : 0 < l := ha0.trans hal
  have h1h_pos : 0 < 1 - h := by linarith
  have h1l_pos : 0 < 1 - l := by linarith
  have ha1_pos : 0 < 1 - a₀ := by linarith
  let c₁ : ℝ := ((1 - h) * (h + a₀)) / ((1 - l) * (l + a₀))
  let c₂ : ℝ := ((1 - h) * h ^ 2) / ((1 - l) * l ^ 2)
  have hc₁ : 1 < c₁ := by
    dsimp only [c₁]
    rw [one_lt_div (by positivity)]
    have hdiff : (1 - h) * (h + a₀) - (1 - l) * (l + a₀) = (h - l) * (1 - h - l - a₀) := by ring
    have hpos : 0 < (h - l) * (1 - h - l - a₀) := mul_pos (by linarith) (by linarith)
    linarith
  have hc₂ : 1 < c₂ := by
    dsimp only [c₂]
    rw [one_lt_div (by positivity)]
    let φ : ℝ → ℝ := fun r => (1 - r) * r ^ 2
    let dφ : ℝ → ℝ := fun r => r * (2 - 3 * r)
    have hderiv (r : ℝ) (_ : r ∈ Icc l h) : HasDerivAt φ (dφ r) r := by
      have d1 : HasDerivAt (fun t : ℝ => 1 - t) (-1) r := by
        simpa using (hasDerivAt_id r).const_sub (1 : ℝ)
      have d2 : HasDerivAt (fun t : ℝ => t ^ 2) (2 * r ^ 1) r := by simpa using hasDerivAt_pow 2 r
      convert d1.mul d2 using 1
      dsimp only [dφ]; ring
    have hdφ_pos (r : ℝ) (hr : r ∈ Icc l h) : 0 < dφ r := by
      have hr0 : 0 < r := hl0.trans_le hr.1
      have h3r : 3 * r < 2 := by linarith [hr.2]
      exact mul_pos hr0 (by linarith)
    have hstrict := strictMonoOn_of_deriv_pos (convex_Icc l h)
      (fun r hr => (hderiv r hr).continuousAt.continuousWithinAt)
      (fun r hr => by rw [(hderiv r (interior_subset hr)).deriv]; exact hdφ_pos r (interior_subset hr))
    exact hstrict (left_mem_Icc.mpr hlh.le) (right_mem_Icc.mpr hlh.le) hlh
  let κ : ℝ := min c₁ c₂
  have hκ : 1 < κ := lt_min hc₁ hc₂
  have hgain : ∀ j, 1 ≤ j → κ * K.weight (1 - l) j ≤ K.weight (1 - h) j := by
    intro j hj
    have hsub_h : (1 - (1 - h)) - a₀ ≠ 0 := by linarith
    have hsub_l : (1 - (1 - l)) - a₀ ≠ 0 := by linarith
    have hrew (z : ℝ) (hz : (1 - z) - a₀ ≠ 0) :
        K.weight z j = rcCascadeWeight a₀ z j := by
      change rcCascadeTail a₀ z j - rcCascadeTail a₀ z (j + 1) = _
      exact rcCascadeTail_sub hz j
    rw [hrew (1 - l) hsub_l, hrew (1 - h) hsub_h]
    simp only [rcCascadeWeight, sub_sub_cancel, mul_assoc]
    have hsplit (r : ℝ) :
        (1 - r) * ∑ m ∈ Finset.range (j + 1), r ^ m * a₀ ^ (j - m) =
        a₀ ^ (j - 1) * ((1 - r) * (r + a₀)) +
          ∑ m ∈ Finset.Ico 2 (j + 1), a₀ ^ (j - m) * ((1 - r) * r ^ m) := by
      rw [Finset.mul_sum]
      have hdisj : Disjoint (Finset.range 2) (Finset.Ico 2 (j + 1)) :=
        Finset.disjoint_left.mpr fun m hm1 hm2 => by
          simp only [Finset.mem_range, Finset.mem_Ico] at hm1 hm2; omega
      have hunion : Finset.range (j + 1) = Finset.range 2 ∪ Finset.Ico 2 (j + 1) := by
        ext m; simp only [Finset.mem_range, Finset.mem_union, Finset.mem_Ico]; omega
      rw [hunion, Finset.sum_union hdisj, Finset.sum_range_succ, Finset.sum_range_one]
      have hsub0 : j - 0 = (j - 1) + 1 := by omega
      have h01 : (1 - r) * (r ^ 0 * a₀ ^ (j - 0)) + (1 - r) * (r ^ 1 * a₀ ^ (j - 1)) =
          a₀ ^ (j - 1) * ((1 - r) * (r + a₀)) := by
        rw [hsub0, pow_succ', pow_zero, pow_one]; ring
      have hIco : ∑ m ∈ Finset.Ico 2 (j + 1), (1 - r) * (r ^ m * a₀ ^ (j - m)) =
          ∑ m ∈ Finset.Ico 2 (j + 1), a₀ ^ (j - m) * ((1 - r) * r ^ m) :=
        Finset.sum_congr rfl fun m _ => by ring
      linarith
    rw [hsplit l, hsplit h]
    have hκc1 : κ * ((1 - l) * (l + a₀)) ≤ (1 - h) * (h + a₀) := by
      have hle : κ ≤ c₁ := min_le_left ..
      have h1 : κ * ((1 - l) * (l + a₀)) ≤ c₁ * ((1 - l) * (l + a₀)) :=
        mul_le_mul_of_nonneg_right hle (by positivity)
      have h2 : c₁ * ((1 - l) * (l + a₀)) = (1 - h) * (h + a₀) := by
        dsimp only [c₁]; field_simp
      exact h1.trans_eq h2
    have hκc2 : κ * ((1 - l) * l ^ 2) ≤ (1 - h) * h ^ 2 := by
      have hle : κ ≤ c₂ := min_le_right ..
      have h1 : κ * ((1 - l) * l ^ 2) ≤ c₂ * ((1 - l) * l ^ 2) :=
        mul_le_mul_of_nonneg_right hle (by positivity)
      have h2 : c₂ * ((1 - l) * l ^ 2) = (1 - h) * h ^ 2 := by
        dsimp only [c₂]; field_simp
      exact h1.trans_eq h2
    have hterm1 : κ * (a₀ ^ (j - 1) * ((1 - l) * (l + a₀))) ≤ a₀ ^ (j - 1) * ((1 - h) * (h + a₀)) := by
      calc κ * (a₀ ^ (j - 1) * ((1 - l) * (l + a₀)))
          = a₀ ^ (j - 1) * (κ * ((1 - l) * (l + a₀))) := by ring
        _ ≤ a₀ ^ (j - 1) * ((1 - h) * (h + a₀)) :=
          mul_le_mul_of_nonneg_left hκc1 (pow_nonneg ha0.le _)
    have hterm2 : κ * ∑ m ∈ Finset.Ico 2 (j + 1), a₀ ^ (j - m) * ((1 - l) * l ^ m) ≤
        ∑ m ∈ Finset.Ico 2 (j + 1), a₀ ^ (j - m) * ((1 - h) * h ^ m) := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun m hm => ?_
      have hm2 : 2 ≤ m := (Finset.mem_Ico.mp hm).1
      have hpm : l ^ (m - 2) ≤ h ^ (m - 2) := pow_le_pow_left₀ hl0.le hlh.le _
      have hm_eq (r : ℝ) : (1 - r) * r ^ m = ((1 - r) * r ^ 2) * r ^ (m - 2) := by
        rw [mul_assoc, ← pow_add, show 2 + (m - 2) = m by omega]
      rw [hm_eq l, hm_eq h]
      have hsub : κ * ((1 - l) * l ^ 2 * l ^ (m - 2)) ≤ (1 - h) * h ^ 2 * h ^ (m - 2) := by
        calc κ * ((1 - l) * l ^ 2 * l ^ (m - 2))
            = (κ * ((1 - l) * l ^ 2)) * l ^ (m - 2) := by ring
          _ ≤ ((1 - h) * h ^ 2) * h ^ (m - 2) :=
            mul_le_mul hκc2 hpm (pow_nonneg hl0.le _) (by positivity)
      calc κ * (a₀ ^ (j - m) * ((1 - l) * l ^ 2 * l ^ (m - 2)))
          = a₀ ^ (j - m) * (κ * ((1 - l) * l ^ 2 * l ^ (m - 2))) := by ring
        _ ≤ a₀ ^ (j - m) * ((1 - h) * h ^ 2 * h ^ (m - 2)) :=
          mul_le_mul_of_nonneg_left hsub (pow_nonneg ha0.le _)
    nlinarith [mul_le_mul_of_nonneg_left (add_le_add hterm1 hterm2) ha1_pos.le]
  have hWbpos : ∀ j, 1 ≤ j → 0 < K.weight (1 - l) j := by
    intro j _
    have hsub_l : (1 - (1 - l)) - a₀ ≠ 0 := by linarith
    have hrew : K.weight (1 - l) j = rcCascadeWeight a₀ (1 - l) j := by
      change rcCascadeTail a₀ (1 - l) j - rcCascadeTail a₀ (1 - l) (j + 1) = _
      exact rcCascadeTail_sub hsub_l j
    rw [hrew]
    simp only [rcCascadeWeight, sub_sub_cancel]
    have hsum_pos : 0 < ∑ m ∈ Finset.range (j + 1), l ^ m * a₀ ^ (j - m) :=
      Finset.sum_pos (fun m _ => mul_pos (pow_pos hl0 m) (pow_pos ha0 _))
        ⟨0, Finset.mem_range.mpr (Nat.succ_pos j)⟩
    exact mul_pos (mul_pos ha1_pos h1l_pos) hsum_pos
  have hh_lt1 : h < 1 := by linarith
  have hl_lt1 : l < 1 := hlh.trans hh_lt1
  have hh0 : 0 < h := hl0.trans hlh
  let L_ratio : ℝ := Real.log (1 / l) / Real.log (1 / h)
  have hlog_h_pos : 0 < Real.log (1 / h) := Real.log_pos (by rw [one_lt_div hh0]; exact hh_lt1)
  have hlog_hl : Real.log (1 / h) < Real.log (1 / l) :=
    Real.log_lt_log (by positivity) (div_lt_div_of_pos_left one_pos hl0 hlh)
  have hL_gt1 : 1 < L_ratio := (one_lt_div hlog_h_pos).mpr hlog_hl
  let r_step : ℝ := (1 + L_ratio) / 2
  have hr_gt1 : 1 < r_step := by dsimp only [r_step]; linarith
  have hr_ltL : r_step < L_ratio := by dsimp only [r_step]; linarith
  have hhr_gt_l : l < h ^ r_step := by
    have hlog1 : r_step * Real.log (1 / h) < Real.log (1 / l) := (lt_div_iff₀ hlog_h_pos).mp hr_ltL
    have hlog2 : Real.log l < r_step * Real.log h := by
      rw [Real.log_div one_ne_zero hh0.ne', Real.log_div one_ne_zero hl0.ne',
        Real.log_one, zero_sub, zero_sub] at hlog1
      linarith
    rw [← Real.log_rpow hh0 r_step] at hlog2
    exact (Real.log_lt_log_iff hl0 (Real.rpow_pos_of_pos hh0 r_step)).mp hlog2
  let ρ_dec : ℝ := l / h ^ r_step
  have hρ_pos : 0 < ρ_dec := div_pos hl0 (Real.rpow_pos_of_pos hh0 r_step)
  have hρ_lt1 : ρ_dec < 1 := (div_lt_one (Real.rpow_pos_of_pos hh0 r_step)).mpr hhr_gt_l
  let A_const : ℝ := (l - a₀) * (1 - h) * h * h ^ r_step / (l ^ 2)
  have hA_pos : 0 < A_const := by
    have hla : 0 < l - a₀ := by linarith
    have hrp : 0 < h ^ r_step := Real.rpow_pos_of_pos hh0 r_step
    positivity
  obtain ⟨J₀, hJ₀⟩ : ∃ J₀ : ℕ, ∀ p ≥ J₀, ρ_dec ^ p ≤ A_const := by
    have ht := tendsto_pow_atTop_nhds_zero_of_lt_one hρ_pos.le hρ_lt1
    obtain ⟨J₀, hJ₀⟩ := (ht.eventually (gt_mem_nhds hA_pos)).exists_forall_of_atTop
    exact ⟨J₀, fun p hp => (hJ₀ p hp).le⟩
  have hpay : ∀ p : ℕ, J₀ ≤ p →
      K.S (1 - l) (p + 1) ≤ K.weight (1 - h) (1 + ⌊r_step * ((p : ℝ) + 1)⌋₊) := by
    intro p hp
    have hS_hi : K.S (1 - l) (p + 1) ≤ ((1 - a₀) * l ^ (p + 2)) / (l - a₀) := by
      change ((1 - a₀) * (1 - (1 - l)) ^ (p + 1 + 1) - (1 - l) * a₀ ^ (p + 1 + 1)) /
        ((1 - (1 - l)) - a₀) ≤ _
      have hla : 0 < l - a₀ := by linarith
      rw [show (1 - (1 - l)) - a₀ = l - a₀ by ring, show 1 - (1 - l) = l by ring]
      apply div_le_div_of_nonneg_right _ hla.le
      have hterm : 0 ≤ (1 - l) * a₀ ^ (p + 1 + 1) := mul_nonneg h1l_pos.le (pow_nonneg ha0.le _)
      have hpeq : p + 1 + 1 = p + 2 := by omega
      rw [hpeq]; linarith
    let m := 1 + ⌊r_step * ((p : ℝ) + 1)⌋₊
    have hw_lo : (1 - a₀) * (1 - h) * h ^ m ≤ K.weight (1 - h) m := by
      have hsub_h : (1 - (1 - h)) - a₀ ≠ 0 := by linarith
      have hrew : K.weight (1 - h) m = rcCascadeWeight a₀ (1 - h) m := by
        change rcCascadeTail a₀ (1 - h) m - rcCascadeTail a₀ (1 - h) (m + 1) = _
        exact rcCascadeTail_sub hsub_h m
      rw [hrew]
      simp only [rcCascadeWeight, sub_sub_cancel]
      have hm_le_sum : h ^ m ≤ ∑ i ∈ Finset.range (m + 1), h ^ i * a₀ ^ (m - i) := by
        have hmem : m ∈ Finset.range (m + 1) := Finset.mem_range.mpr (Nat.lt_succ_self m)
        have hterm := Finset.single_le_sum (f := fun i => h ^ i * a₀ ^ (m - i))
          (fun i _ => mul_nonneg (pow_nonneg hh0.le _) (pow_nonneg ha0.le _)) hmem
        simpa [Nat.sub_self, pow_zero, mul_one] using hterm
      exact mul_le_mul_of_nonneg_left hm_le_sum (by positivity)
    have hh_rpow_lo : h ^ (1 + r_step * ((p : ℝ) + 1)) ≤ h ^ m := by
      have h1 : h ^ (m : ℝ) = h ^ m := Real.rpow_natCast h m
      rw [← h1]
      exact Real.rpow_le_rpow_of_exponent_ge hh0 hh_lt1.le (by
        have hf := Nat.floor_le (by positivity : 0 ≤ r_step * ((p : ℝ) + 1))
        dsimp only [m]; push_cast; linarith)
    have hrpow_split : h ^ (1 + r_step * ((p : ℝ) + 1)) =
        h * h ^ r_step * (h ^ r_step) ^ (p : ℕ) := by
      rw [Real.rpow_add hh0, Real.rpow_one, mul_add, mul_one, Real.rpow_add hh0,
        ← Real.rpow_natCast (h ^ r_step) p, ← Real.rpow_mul hh0.le]
      ring_nf
    have hρ_p : l ^ (p + 2) / (l - a₀) ≤ (1 - h) * h ^ (1 + r_step * ((p : ℝ) + 1)) := by
      have hp_bound := hJ₀ p hp
      have hla : 0 < l - a₀ := by linarith
      have hpow_p : ρ_dec ^ p = l ^ p / (h ^ r_step) ^ p := by
        dsimp only [ρ_dec]; rw [div_pow]
      calc l ^ (p + 2) / (l - a₀)
          = (l ^ 2 / (l - a₀)) * l ^ p := by ring
        _ = (l ^ 2 / (l - a₀)) * (ρ_dec ^ p * (h ^ r_step) ^ p) := by
            rw [hpow_p]; field_simp [(pow_pos (Real.rpow_pos_of_pos hh0 r_step) p).ne']
        _ ≤ (l ^ 2 / (l - a₀)) * (A_const * (h ^ r_step) ^ p) := by
            have h1 : ρ_dec ^ p * (h ^ r_step) ^ p ≤ A_const * (h ^ r_step) ^ p :=
              mul_le_mul_of_nonneg_right hp_bound (pow_nonneg (Real.rpow_pos_of_pos hh0 r_step).le _)
            exact mul_le_mul_of_nonneg_left h1 (by positivity)
        _ = (1 - h) * (h * h ^ r_step) * (h ^ r_step) ^ p := by
            dsimp only [A_const]; field_simp [hla.ne']
        _ = (1 - h) * h ^ (1 + r_step * ((p : ℝ) + 1)) := by rw [hrpow_split]; ring
    have hmul := mul_le_mul_of_nonneg_left hρ_p ha1_pos.le
    calc K.S (1 - l) (p + 1) ≤ ((1 - a₀) * l ^ (p + 2)) / (l - a₀) := hS_hi
      _ = (1 - a₀) * (l ^ (p + 2) / (l - a₀)) := by ring
      _ ≤ (1 - a₀) * ((1 - h) * h ^ (1 + r_step * ((p : ℝ) + 1))) := hmul
      _ ≤ (1 - a₀) * ((1 - h) * h ^ m) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hh_rpow_lo h1h_pos.le) ha1_pos.le
      _ = (1 - a₀) * (1 - h) * h ^ m := by ring
      _ ≤ K.weight (1 - h) m := hw_lo
  obtain ⟨C, hC_pos, hsup⟩ := K.supercritical_geometric_upper rfl hκ hgain hWbpos hr_gt1 J₀ hpay
  let M_const : ℝ := (1 - a₀) / (l - a₀)
  have hM_pos : 0 < M_const := div_pos ha1_pos (sub_pos.mpr hal)
  have hlog1l : 0 < Real.log (1 / l) := Real.log_pos (by rw [one_lt_div hl0]; exact hl_lt1)
  refine ⟨C * (Real.log (2 + 2 / Real.log (1 / l)) + 1), Real.exp (-2 * (|Real.log M_const| + 1)) / 2,
    mul_pos hC_pos (add_pos_of_nonneg_of_pos
      (Real.log_nonneg (by have := div_pos zero_lt_two hlog1l; linarith)) zero_lt_one),
    div_pos (Real.exp_pos _) zero_lt_two, fun δ hδ => ?_⟩
  have hδpos : 0 < δ := hδ.1
  have hlogδ_neg : Real.log δ < -(2 * (|Real.log M_const| + 1)) := by
    have h1 : Real.log (2 * δ) < Real.log (Real.exp (-2 * (|Real.log M_const| + 1))) :=
      Real.log_lt_log (by positivity) (by linarith [hδ.2])
    rw [Real.log_mul (by norm_num) hδpos.ne', Real.log_exp] at h1
    linarith [Real.log_pos (by norm_num : (1 : ℝ) < 2)]
  have hneg_log_gt1 : 1 ≤ -Real.log δ := by
    have := abs_nonneg (Real.log M_const); linarith
  have hδ_lt_M : δ < M_const := by
    have h1 : Real.log δ < -|Real.log M_const| := by linarith [abs_nonneg (Real.log M_const)]
    have h2 : -|Real.log M_const| ≤ Real.log M_const := neg_abs_le _
    exact (Real.log_lt_log_iff hδpos hM_pos).mp (h1.trans_le h2)
  let H : ℕ := Nat.ceil (Real.log (M_const / δ) / Real.log (1 / l))
  have hSH : K.S (1 - l) H ≤ δ := by
    have hS_bound : K.S (1 - l) H ≤ M_const * l ^ H := by
      have hla : 0 < l - a₀ := sub_pos.mpr hal
      have hnum : (1 - a₀) * l ^ (H + 1) - (1 - l) * a₀ ^ (H + 1) ≤ (1 - a₀) * l ^ (H + 1) := by
        have h1 : 0 ≤ (1 - l) * a₀ ^ (H + 1) := mul_nonneg h1l_pos.le (pow_nonneg ha0.le _)
        linarith
      calc K.S (1 - l) H
          = ((1 - a₀) * (1 - (1 - l)) ^ (H + 1) - (1 - l) * a₀ ^ (H + 1)) /
              ((1 - (1 - l)) - a₀) := rfl
        _ = ((1 - a₀) * l ^ (H + 1) - (1 - l) * a₀ ^ (H + 1)) / (l - a₀) := by ring_nf
        _ ≤ ((1 - a₀) * l ^ (H + 1)) / (l - a₀) := div_le_div_of_nonneg_right hnum hla.le
        _ = M_const * l ^ H * l := by dsimp only [M_const]; rw [pow_succ']; ring
        _ ≤ M_const * l ^ H := mul_le_of_le_one_right (mul_nonneg hM_pos.le (pow_nonneg hl0.le _)) hl_lt1.le
    have hpow_le : l ^ H ≤ δ / M_const := by
      have hceil : Real.log (M_const / δ) / Real.log (1 / l) ≤ (H : ℝ) := Nat.le_ceil _
      have hmul_log : Real.log (M_const / δ) ≤ (H : ℝ) * Real.log (1 / l) :=
        (div_le_iff₀ hlog1l).mp hceil
      have hinv_le : Real.log (M_const / δ) ≤ Real.log ((1 / l) ^ H) := by
        rwa [Real.log_pow]
      have hpow_hi : M_const / δ ≤ (1 / l) ^ H :=
        (Real.log_le_log_iff (div_pos hM_pos hδpos) (pow_pos (one_div_pos.mpr hl0) H)).mp hinv_le
      rw [one_div, inv_pow, ← one_div] at hpow_hi
      have hmul : M_const * l ^ H ≤ δ := by
        have h1 := (div_le_div_iff₀ hδpos (pow_pos hl0 H)).mp hpow_hi
        linarith
      exact (le_div_iff₀' hM_pos).mpr hmul
    exact hS_bound.trans ((mul_le_mul_of_nonneg_left hpow_le hM_pos.le).trans_eq (by field_simp [hM_pos.ne']))
  obtain ⟨K_st, A, hK_st, hacc⟩ := hsup H δ hSH
  refine ⟨K_st, A, ?_, hacc⟩
  have hH_le : (H : ℝ) + 1 ≤ (2 + 2 / Real.log (1 / l)) * (-Real.log δ) := by
    have hceil_lt : (H : ℝ) < Real.log (M_const / δ) / Real.log (1 / l) + 1 :=
      Nat.ceil_lt_add_one (div_nonneg (Real.log_nonneg ((one_le_div hδpos).mpr hδ_lt_M.le)) hlog1l.le)
    have hMδ_eq : Real.log (M_const / δ) = Real.log M_const + (-Real.log δ) := by
      rw [Real.log_div hM_pos.ne' hδpos.ne']; ring
    have hlogM_le : Real.log M_const ≤ -Real.log δ := by
      have h1 : Real.log M_const ≤ |Real.log M_const| := le_abs_self _
      linarith
    have hfrac_le : Real.log (M_const / δ) / Real.log (1 / l) ≤
        (2 / Real.log (1 / l)) * (-Real.log δ) := by
      rw [hMδ_eq]
      calc (Real.log M_const + -Real.log δ) / Real.log (1 / l)
          ≤ (-Real.log δ + -Real.log δ) / Real.log (1 / l) :=
            div_le_div_of_nonneg_right (by linarith) hlog1l.le
        _ = (2 / Real.log (1 / l)) * (-Real.log δ) := by ring
    linarith [hneg_log_gt1]
  have hlogH : Real.log ((H : ℝ) + 1) + 1 ≤
      (Real.log (2 + 2 / Real.log (1 / l)) + 1) * (Real.log (-Real.log δ) + 1) := by
    have h1 : Real.log ((H : ℝ) + 1) ≤ Real.log ((2 + 2 / Real.log (1 / l)) * (-Real.log δ)) :=
      Real.log_le_log (by positivity) hH_le
    rw [Real.log_mul (by positivity) (by linarith)] at h1
    have hc_nn : 0 ≤ Real.log (2 + 2 / Real.log (1 / l)) :=
      Real.log_nonneg (by have := div_pos zero_lt_two hlog1l; linarith)
    have hd_nn : 0 ≤ Real.log (-Real.log δ) := Real.log_nonneg hneg_log_gt1
    nlinarith
  calc (K_st : ℝ) ≤ C * (Real.log ((H : ℝ) + 1) + 1) := hK_st
    _ ≤ C * ((Real.log (2 + 2 / Real.log (1 / l)) + 1) * (Real.log (-Real.log δ) + 1)) :=
        mul_le_mul_of_nonneg_left hlogH hC_pos.le
    _ = C * (Real.log (2 + 2 / Real.log (1 / l)) + 1) * (Real.log (-Real.log δ) + 1) := by ring

/-- Whenever `0 < l < h` and `l + h ≤ 1`, lag `k = 1` attains the RC difference peak
`max_j (h^j - l^j)`. -/
theorem rc_peak_one_of_sum_le_one {l h : ℝ} (hl : 0 < l) (hlh : l < h) (hsum : l + h ≤ 1) :
    RCFull.Peak l h 1 := by
  refine ⟨le_rfl, fun j => ?_⟩
  induction j with
  | zero => simp; linarith
  | succ n ih =>
    rcases n with _ | m
    · simp
    · have hl1 : 0 ≤ 1 - l := by linarith
      have hbase : l * (1 - l) ≤ h * (1 - h) := by nlinarith
      have hmul : l ^ m * (l * (1 - l)) ≤ h ^ m * (h * (1 - h)) :=
        mul_le_mul (pow_le_pow_left₀ hl.le hlh.le m) hbase
          (mul_nonneg hl.le hl1) (pow_nonneg (hl.trans hlh).le m)
      have hstep : l ^ (m + 1) * (1 - l) ≤ h ^ (m + 1) * (1 - h) := by
        simpa [pow_succ, mul_assoc] using hmul
      have hdiff : h ^ (m + 1 + 1) - l ^ (m + 1 + 1) ≤ h ^ (m + 1) - l ^ (m + 1) := by
        have hp1 : h ^ (m + 1 + 1) = h ^ (m + 1) * h := pow_succ h (m + 1)
        have hp2 : l ^ (m + 1 + 1) = l ^ (m + 1) * l := pow_succ l (m + 1)
        linarith
      exact hdiff.trans ih

/-- Exponential separation between **joint end-to-end compression** over the binary input
of `RC(a₀) * RC(r)` (`O(log log (1/δ))` clocked states) and **modular black-box compression**
at peak `k = 1` over the continuous `[0, 1]` wire between Stage 1 and Stage 2
(`Ω((1 - η) log(1/δ))` offline randomized states). Because `2 * h + a₀ ≤ 1` and `a₀ < l < h`,
`l + h ≤ 1` holds automatically so `k = 1` is always a valid peak (`rc_peak_one_of_sum_le_one`). -/
theorem modular_vs_joint_separation {a₀ l h : ℝ} (ha0 : 0 < a₀) (hal : a₀ < l) (hlh : l < h)
    (hcap : 2 * h + a₀ ≤ 1) :
    let K := rcCascadeFamily ha0 hal hlh hcap
    ∃ (CClk δ₀ : ℝ), 0 < CClk ∧ 0 < δ₀ ∧
      ∀ δ ∈ Ioo (0 : ℝ) δ₀,
        (∃ (K_joint : ℕ) (A : Checkpoint.Clocked (Fin K_joint) Bool ℝ),
          (K_joint : ℝ) ≤ CClk * (Real.log (-Real.log δ) + 1) ∧
          ∀ w, K.Accurate δ w (Checkpoint.output A id w)) ∧
        (∀ {η : ℝ}, η ≤ 1 →
          ∀ {K_mod : ℕ} {Rcoin : Type} [Fintype Rcoin]
            (E : RandomizedLower.RandOffline K_mod Rcoin ℝ ℝ),
            RandomizedLower.RandOfflineSafe E
              (fun w y => BoundedReal.UnitStream w →
                BoundedReal.RealValid l h ((h - l) / 2 + δ) w y) η →
              (1 - η) *
                (Real.log (1 + (h - l) / (2 * δ)) / Real.log ((1 - l) / (1 - h))) ≤ (K_mod : ℝ)) := by
  intro K
  have hh_lt1 : h < 1 := by linarith
  have hl0 : 0 < l := ha0.trans hal
  have pk : RCFull.Peak l h 1 := rc_peak_one_of_sum_le_one hl0 hlh (by linarith)
  obtain ⟨CClk, δ₀, hC, hδ₀, hjoint⟩ := rcCascade_joint_clocked_upper ha0 hal hlh hcap
  refine ⟨CClk, δ₀, hC, hδ₀, fun δ hδ => ⟨hjoint δ hδ, ?_⟩⟩
  intro η hη K_mod Rcoin _ E safeE
  have safeE' : RandomizedLower.RandOfflineSafe E
      (fun w y => BoundedReal.UnitStream w →
        BoundedReal.RealValid l h ((h ^ 1 - l ^ 1) / 2 + δ) w y) η := by
    simpa [pow_one] using safeE
  exact ExtremalGeometry.rc_real_randomized_log_lower hl0 hlh hh_lt1 le_rfl pk hδ.1 hη E safeE'

/-- Concrete non-vacuous witness instantiating `modular_vs_joint_separation` at
`a₀ = 1/8`, `l = 1/4`, `h = 3/8` (where `2 * h + a₀ = 7/8 ≤ 1`). -/
theorem modular_vs_joint_separation_witness :
    ∃ (CClk δ₀ : ℝ), 0 < CClk ∧ 0 < δ₀ ∧
      ∀ δ ∈ Ioo (0 : ℝ) δ₀,
        (∃ (K_joint : ℕ) (A : Checkpoint.Clocked (Fin K_joint) Bool ℝ),
          (K_joint : ℝ) ≤ CClk * (Real.log (-Real.log δ) + 1) ∧
          ∀ w, (rcCascadeFamily (by norm_num : (0 : ℝ) < 1 / 8)
            (by norm_num : (1 / 8 : ℝ) < 1 / 4)
            (by norm_num : (1 / 4 : ℝ) < 3 / 8)
            (by norm_num : 2 * (3 / 8 : ℝ) + 1 / 8 ≤ 1)).Accurate
              δ w (Checkpoint.output A id w)) ∧
        (∀ {η : ℝ}, η ≤ 1 →
          ∀ {K_mod : ℕ} {Rcoin : Type} [Fintype Rcoin]
            (E : RandomizedLower.RandOffline K_mod Rcoin ℝ ℝ),
            RandomizedLower.RandOfflineSafe E
              (fun w y => BoundedReal.UnitStream w →
                BoundedReal.RealValid (1 / 4) (3 / 8) (((3 / 8 : ℝ) - 1 / 4) / 2 + δ) w y) η →
              (1 - η) * (Real.log (1 + ((3 / 8 : ℝ) - 1 / 4) / (2 * δ)) /
                Real.log ((1 - (1 / 4 : ℝ)) / (1 - 3 / 8))) ≤ (K_mod : ℝ)) :=
  modular_vs_joint_separation (a₀ := 1 / 8) (l := 1 / 4) (h := 3 / 8)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)

/-- Doubly-exponential separation on a single RC filter with tied peak
`h^k - l^k = h^(k+1) - l^(k+1)` (which requires `1/2 < h < 1` at `k = 1`, e.g. `l + h = 1`):
a joint binary-input clocked encoder uses at most `c * L δ` (`O(log log (1/δ))`) states,
whereas compressing a bounded continuous `[0, 1]` intermediate stream for the same filter
requires at least `(1 - η) * (((1 - l) * l^k) / (2 * δ))` (`Ω((1 - η) / δ)`) randomized
offline states. -/
theorem binary_source_vs_continuous_wire_tied_peak {l h : ℝ} (hl : 0 < l) (hlh : l < h)
    (hh : h < 1) {k : ℕ} (pk : RCFull.Peak l h k) (htie : h ^ k - l ^ k = h ^ (k + 1) - l ^ (k + 1)) :
    ∃ (c : ℕ) (ε : ℝ), 0 < ε ∧
      ∀ δ ∈ Ioc (0 : ℝ) ε,
        (∃ (K_bin : ℕ) (A : Checkpoint.Clocked (Fin K_bin) Bool ℝ),
          RCFull.ClkOK l h ((h ^ k - l ^ k) / 2 + δ) A ∧ K_bin ≤ c * RCFull.L δ) ∧
        (∀ {η : ℝ}, η ≤ 1 →
          ∀ {K_mod : ℕ} {Rcoin : Type} [Fintype Rcoin]
            (E : RandomizedLower.RandOffline K_mod Rcoin ℝ ℝ),
            RandomizedLower.RandOfflineSafe E
              (fun w y => BoundedReal.UnitStream w →
                BoundedReal.RealValid l h ((h ^ k - l ^ k) / 2 + δ) w y) η →
              (1 - η) * (((1 - l) * l ^ k) / (2 * δ)) ≤ (K_mod : ℝ)) := by
  obtain ⟨c, ε, hε, hsep⟩ := RCFull.triple_separation hl hlh hh pk
  refine ⟨c, ε, hε, fun δ hδ => ?_⟩
  obtain ⟨_, _, hclk⟩ := hsep δ hδ
  obtain ⟨⟨K_bin, ⟨A, hA⟩, hK⟩, _⟩ := hclk
  refine ⟨⟨K_bin, A, hA, hK⟩, ?_⟩
  intro η hη K_mod Rcoin _ E safeE
  exact ExtremalGeometry.rc_real_tied_peak_randomized_lower hl hlh hh pk htie hδ.1 hη E safeE

/-- Concrete non-vacuous tied-peak witness instantiating
`binary_source_vs_continuous_wire_tied_peak` on the symmetric interval `[l, h] = [1/4, 3/4]` at
`k = 1` (where `h - l = h^2 - l^2 = 1/2`): binary-input clocked states scale as `O(log log (1/δ))`
while continuous-wire randomized states satisfy `3 * (1 - η) / (32 * δ) ≤ K_mod`. -/
theorem binary_source_vs_continuous_wire_quarter_three_quarter :
    ∃ (c : ℕ) (ε : ℝ), 0 < ε ∧
      ∀ δ ∈ Ioc (0 : ℝ) ε,
        (∃ (K_bin : ℕ) (A : Checkpoint.Clocked (Fin K_bin) Bool ℝ),
          RCFull.ClkOK (1 / 4) (3 / 4) (((3 / 4 : ℝ) - 1 / 4) / 2 + δ) A ∧
            K_bin ≤ c * RCFull.L δ) ∧
        (∀ {η : ℝ}, η ≤ 1 →
          ∀ {K_mod : ℕ} {Rcoin : Type} [Fintype Rcoin]
            (E : RandomizedLower.RandOffline K_mod Rcoin ℝ ℝ),
            RandomizedLower.RandOfflineSafe E
              (fun w y => BoundedReal.UnitStream w →
                BoundedReal.RealValid (1 / 4) (3 / 4) (((3 / 4 : ℝ) - 1 / 4) / 2 + δ) w y) η →
              (1 - η) * (3 / (32 * δ)) ≤ (K_mod : ℝ)) := by
  have pk : RCFull.Peak (1 / 4 : ℝ) (3 / 4) 1 :=
    rc_peak_one_of_sum_le_one (by norm_num) (by norm_num) (by norm_num)
  obtain ⟨c, ε, hε, h⟩ := binary_source_vs_continuous_wire_tied_peak
    (l := 1 / 4) (h := 3 / 4) (k := 1) (by norm_num) (by norm_num) (by norm_num) pk (by norm_num)
  refine ⟨c, ε, hε, fun δ hδ => ?_⟩
  obtain ⟨⟨K_bin, A, hA, hK⟩, hlow⟩ := h δ hδ
  refine ⟨⟨K_bin, A, by simpa [pow_one] using hA, hK⟩, ?_⟩
  intro η hη K_mod Rcoin _ E safeE
  have hlow' := hlow hη E (by simpa [pow_one] using safeE)
  have hcoef : ((1 - (1 / 4 : ℝ)) * (1 / 4 : ℝ) ^ 1) / (2 * δ) = 3 / (32 * δ) := by ring
  rwa [hcoef] at hlow'

end RCCascade

end
end CompositionalNetwork
