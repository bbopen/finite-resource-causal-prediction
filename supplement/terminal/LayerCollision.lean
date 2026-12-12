module
public import Mathlib.Tactic
@[expose] public section
namespace LayerCollision

/-- Two attainable counts at the same state after a layer of a branching program. -/
structure Pair (K : ℕ) (R : Fin K → ℕ → Prop) (budget : ℕ) where
  state : Fin K
  low : ℕ
  high : ℕ
  cheap : low ≤ budget
  left : R state low
  right : R state high

/-- A layered deterministic encoder, even with a free clock, merges a sparse
word with a word having at least half of its bits set. -/
theorem sparse_dense (K n : ℕ) (positive : 0 < K) (R : ℕ → Fin K → ℕ → Prop)
    (start : ∃ q, R 0 q 0)
    (step : ∀ t q (b : Bool), ∃ z, ∀ c, R t q c → R (t+1) z (c+b.toNat)) :
    ∃ q a b, R n q a ∧ R n q b ∧ a < 2*K ∧ n ≤ 2*b := by
  classical
  let I := Fin (2*K)
  have layers (t : ℕ) : ∃ f : (i : I) → Pair K (R t) i,
      t*K ≤ ∑ i, (f i).high := by
    induction t with
    | zero =>
      obtain ⟨q,hq⟩ := start
      exact ⟨fun _ => ⟨q,0,0,Nat.zero_le _,hq,hq⟩,by simp⟩
    | succ t ih =>
      obtain ⟨f,hf⟩ := ih
      let first (i : I) := ¬ ∃ j : I, j < i ∧ (f j).state = (f i).state
      let E := Finset.univ.filter first
      have inj : (E : Set I).InjOn (fun i => (f i).state) := by
        intro i hi j hj eq
        have fi : first i := (Finset.mem_filter.mp hi).2
        have fj : first j := (Finset.mem_filter.mp hj).2
        rcases lt_trichotomy i j with lt | same | gt
        · exact False.elim (fj ⟨i,lt,eq⟩)
        · exact same
        · exact False.elim (fi ⟨j,gt,eq.symm⟩)
      have count : E.card ≤ K := by
        rw [← Finset.card_image_of_injOn inj]
        exact (Finset.card_le_univ _).trans_eq (Fintype.card_fin K)
      have extend (i : I) : ∃ g : Pair K (R (t+1)) i,
          g.high = (f i).high + (if i ∈ E then 0 else 1) := by
        by_cases hi : i ∈ E
        · obtain ⟨z,hz⟩ := step t (f i).state false
          exact ⟨⟨z,_,_,(f i).cheap,hz _ (f i).left,hz _ (f i).right⟩,by simp [hi]⟩
        · have nf : ¬first i := fun h => hi (Finset.mem_filter.mpr ⟨Finset.mem_univ _,h⟩)
          obtain ⟨j,lt,eq⟩ := Classical.not_not.mp nf
          obtain ⟨z,hz⟩ := step t (f i).state true
          have r := (f j).left
          rw [eq] at r
          have cheap := (f j).cheap
          have lt' : j.val < i.val := lt
          exact ⟨⟨z,_,_,by change (f j).low+1 ≤ i.val; omega,hz _ r,hz _ (f i).right⟩,
            by simp [hi]⟩
      choose g hg using extend
      refine ⟨g,?_⟩
      simp only [hg,Finset.sum_add_distrib]
      have complement : (∑ i : I, if i ∈ E then 0 else 1 : ℕ) = 2*K-E.card := by
        calc
          _ = ∑ i : I, if i ∈ Eᶜ then 1 else 0 := by
            apply Finset.sum_congr rfl
            intro i _
            by_cases h : i ∈ E <;> simp [h]
          _ = (Eᶜ).card := by
            exact (Finset.card_eq_sum_ite (Finset.subset_univ Eᶜ)).symm
          _ = _ := by simp [Finset.card_compl,I]
      rw [complement,Nat.succ_mul]
      omega
  obtain ⟨f,hf⟩ := layers n
  by_contra! bad
  have allsmall (i : I) : 2*(f i).high < n :=
    bad _ _ _ (f i).left (f i).right (lt_of_le_of_lt (f i).cheap i.isLt)
  have : Nonempty I := ⟨⟨0,by omega⟩⟩
  have total := Finset.sum_lt_sum_of_nonempty (s := (Finset.univ : Finset I))
    Finset.univ_nonempty (fun i _ => allsmall i)
  simp only [← Finset.mul_sum,Finset.sum_const,Finset.card_univ,Fintype.card_fin,
    smul_eq_mul,I] at total
  nlinarith

/-- Convert a count collision into a forced common prediction interval. F and
S bound the contributions of one fast and slow tap on the programmed block. -/
theorem forced_band (K n : ℕ) (positive : 0 < K) (R : ℕ → Fin K → ℕ → Prop)
    (start : ∃ q, R 0 q 0)
    (step : ∀ t q (b : Bool), ∃ z, ∀ c, R t q c → R (t+1) z (c+b.toNat))
    (v : Fin K → ℝ) (F S δ : ℝ) (hF : 0 ≤ F) (hS : 0 ≤ S)
    (safe : ∀ q c, R n q c → F*c-δ ≤ v q ∧ v q ≤ S*c+2*δ) :
    ∃ q, F*n/2-δ ≤ v q ∧ v q ≤ S*(2*K)+2*δ := by
  obtain ⟨q,a,b,ha,hb,cheap,dense⟩ := sparse_dense K n positive R start step
  have low := (safe q b hb).1
  have high := (safe q a ha).2
  have hd : (n : ℝ) ≤ 2*(b : ℝ) := by exact_mod_cast dense
  have hc : (a : ℝ) ≤ 2*(K : ℝ) := by exact_mod_cast cheap.le
  exact ⟨q,by nlinarith [mul_le_mul_of_nonneg_left hd hF],
    by linarith [mul_le_mul_of_nonneg_left hc hS]⟩

#print axioms forced_band
#print axioms sparse_dense
end LayerCollision
