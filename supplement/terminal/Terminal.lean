import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fintype.Pigeonhole
import Mathlib.Tactic

namespace Terminal

def Hits {X : Type*} (s : Set X) (l u : X → ℝ) (K : ℕ) :=
  ∃ g : Fin K → ℝ, ∀ x ∈ s, ∃ i, g i ∈ Set.Icc (l x) (u x)

def Separated {X : Type*} (s : Set X) (l u : X → ℝ) (K : ℕ) :=
  ∃ f : ℕ → X, (∀ i ≤ K, f i ∈ s) ∧ ∀ i j, i < j → j ≤ K → u (f i) < l (f j)

theorem interval_alternative {X : Type*} (l u : X → ℝ) (K : ℕ) (s : Set X)
    (valid : ∀ x ∈ s, l x ≤ u x) (bound : BddBelow (u '' s)) :
    Hits s l u K ↔ ¬ Separated s l u K := by
  classical
  constructor
  · rintro ⟨g, hg⟩ ⟨f, hf, gap⟩
    have h (i : Fin (K+1)) := hg (f i) (hf i (by omega))
    let label := fun i : Fin (K+1) => (h i).choose
    obtain ⟨i,j,hn,eq⟩ := Fintype.exists_ne_map_eq_of_card_lt label (by simp)
    have clash (a b : Fin (K+1)) (lt : a < b) (he : label a = label b) : False := by
      have ha : g (label a) ≤ u (f a) := (h a).choose_spec.2
      have hb : l (f b) ≤ g (label b) := (h b).choose_spec.1
      rw [← he] at hb
      linarith [gap a b lt (by omega)]
    rcases lt_or_gt_of_ne hn with lt | lt
    · exact clash i j lt eq
    · exact clash j i lt eq.symm
  · induction K generalizing s with
    | zero =>
      intro no
      refine ⟨Fin.elim0, fun x hx => False.elim (no ?_)⟩
      exact ⟨fun _ => x, fun _ _ => hx, by omega⟩
    | succ k ih =>
      intro no
      by_cases hs : s.Nonempty
      · let c := sInf (u '' s)
        let t := {x | x ∈ s ∧ c < l x}
        have sub : t ⊆ s := fun _ hx => hx.1
        have nt : ¬ Separated t l u k := by
          rintro ⟨f,hf,gap⟩
          have hfirst := hf 0 (Nat.zero_le _)
          obtain ⟨_, ⟨x,hx,rfl⟩, hlt⟩ := (csInf_lt_iff bound (hs.image u)).mp hfirst.2
          let f' : ℕ → X | 0 => x | i+1 => f i
          apply no
          refine ⟨f', ?_, ?_⟩
          · intro i hi
            cases i with
            | zero => exact hx
            | succ j => exact (hf j (by omega)).1
          · intro i j hij hj
            cases j with
            | zero => omega
            | succ b =>
              cases i with
              | zero =>
                cases b with
                | zero => exact hlt
                | succ n => exact hlt.trans_le ((valid _ hfirst.1).trans (gap 0 (n+1) (by omega) (by omega)).le)
              | succ a => exact gap a b (by omega) (by omega)
        obtain ⟨g, hg⟩ := ih t (fun x hx => valid x hx.1) (bound.mono (Set.image_mono sub)) nt
        refine ⟨Fin.cases c g, fun x hx => ?_⟩
        by_cases h : c < l x
        · obtain ⟨i, hi⟩ := hg x ⟨hx,h⟩
          exact ⟨i.succ, by simpa using hi⟩
        · exact ⟨0, le_of_not_gt h, csInf_le bound ⟨x,hx,rfl⟩⟩
      · exact ⟨fun _ => 0, fun x hx => False.elim (hs ⟨x,hx⟩)⟩

#print axioms interval_alternative

theorem chain_criterion {X : Type*} (s : Set X) (a b : X → ℝ) (K : ℕ) (e : ℝ)
    (bounded : BddBelow ((fun x => a x + e) '' s)) :
    Hits s (fun x => b x - e) (fun x => a x + e) K ↔
      ¬ ∃ f : ℕ → X, (∀ i ≤ K, f i ∈ s) ∧ ∀ i < K, 2*e < b (f (i+1)) - a (f i) := by
  by_cases valid : ∀ x ∈ s, b x - e ≤ a x + e
  · rw [interval_alternative _ _ _ _ valid bounded]
    apply not_congr
    constructor
    · rintro ⟨f,hf,gap⟩
      exact ⟨f, hf, fun i hi => by linarith [gap i (i+1) (by omega) (by omega)]⟩
    · rintro ⟨f,hf,edge⟩
      refine ⟨f, hf, ?_⟩
      intro i j hij hj
      induction j with
      | zero => omega
      | succ j ih =>
        have h := edge j (by omega)
        by_cases heq : i = j
        · subst i; linarith
        · have h' := ih (by omega) (by omega)
          linarith [valid (f j) (hf j (by omega))]
  · push Not at valid
    obtain ⟨x,hx,wide⟩ := valid
    constructor
    · rintro ⟨g,hg⟩
      obtain ⟨i, hlo, hhi⟩ := hg x hx
      linarith
    · intro no
      exact False.elim (no ⟨fun _ => x, fun _ _ => hx, fun _ _ => by dsimp; linarith⟩)

#print axioms chain_criterion

def Feasible (r : ℝ) (K : ℕ) (e : ℝ) : Prop :=
  ∃ (encode : ℝ → Fin K) (decode : Fin K → ℝ),
    ∀ z ∈ Set.Icc (0 : ℝ) 1, ∀ y ∈ Set.Icc (r*z) z, |y - decode (encode z)| ≤ e

private theorem cell (t : ℕ → ℝ) (k : ℕ) (z : ℝ)
    (h0 : t 0 ≤ z) (hk : z ≤ t (k+1)) :
    ∃ i : Fin (k+1), t i ≤ z ∧ z ≤ t (i.val+1) := by
  induction k with
  | zero => exact ⟨0, h0, hk⟩
  | succ n ih =>
    by_cases h : z ≤ t (n+1)
    · obtain ⟨i, hi, hi'⟩ := ih h
      exact ⟨i.castSucc, hi, hi'⟩
    · exact ⟨Fin.last (n+1), le_of_not_ge h, hk⟩

theorem gain_minimax (r : ℝ) (hr : 0 ≤ r) (hr' : r < 1) (k : ℕ) (e : ℝ) :
    Feasible r (k+1) e ↔ (1-r)/(2*(1-r^(k+1))) ≤ e := by
  classical
  let d := 1-r^(k+1)
  have hd : 0 < d := sub_pos.mpr (pow_lt_one₀ hr hr' (by omega))
  let E := (1-r)/(2*d)
  let t := fun i : ℕ => (1-r^i)/d
  have t0 : t 0 = 0 := by simp [t]
  have tk : t (k+1) = 1 := by simpa [t, d] using div_self hd.ne'
  have monoT : Monotone t := by
    intro i j h
    exact div_le_div_of_nonneg_right (sub_le_sub_left (pow_le_pow_of_le_one hr hr'.le h) 1) hd.le
  have step (i : ℕ) : t (i+1) = r*t i + 2*E := by
    dsimp [t, E]
    rw [pow_succ]
    field_simp
    ring
  change Feasible r (k+1) e ↔ E ≤ e
  constructor
  · rintro ⟨f, g, safe⟩
    let label := fun i : Fin ((k+1)+1) => f (t i)
    obtain ⟨i, j, hn, he⟩ := Fintype.exists_ne_map_eq_of_card_lt label (by simp)
    have bounds (s : Fin ((k+1)+1)) : t s ∈ Set.Icc (0 : ℝ) 1 := by
      constructor
      · rw [← t0]; exact monoT (Nat.zero_le _)
      · rw [← tk]; exact monoT (by omega)
    have sep (a b : Fin ((k+1)+1)) (h : a < b) (eq : label a = label b) : E ≤ e := by
      have ha := bounds a
      have hb := bounds b
      have left := safe (t a) ha (r*t a) ⟨le_rfl, by nlinarith [ha.1]⟩
      have right := safe (t b) hb (t b) ⟨by nlinarith [hb.1], le_rfl⟩
      change f (t a) = f (t b) at eq
      rw [← eq] at right
      have hab : t (a.val+1) ≤ t b := monoT h
      linarith [(abs_le.mp left).1, (abs_le.mp right).2, step a.val]
    rcases lt_or_gt_of_ne hn with h | h
    · exact sep i j h he
    · exact sep j i h he.symm
  · intro he
    have locate (z : ℝ) (hz : z ∈ Set.Icc (0 : ℝ) 1) := cell t k z (t0 ▸ hz.1) (tk ▸ hz.2)
    let enc := fun z => if h : z ∈ Set.Icc (0 : ℝ) 1 then (locate z h).choose else 0
    refine ⟨enc, fun i => r*t i + E, ?_⟩
    intro z hz y hy
    have hh := (locate z hz).choose_spec
    simp only [enc, dite_eq_left hz]
    have hs := step (locate z hz).choose.val
    exact abs_le.mpr ⟨by linarith [hy.1, mul_le_mul_of_nonneg_left hh.1 hr],
                        by linarith [hy.2, hh.2]⟩

#print axioms gain_minimax
end Terminal

namespace Terminal

def Thermal (x z y : ℝ) : Prop :=
  let m := 4*y-x-2*z;
  -1 ≤ x ∧ x ≤ 1 ∧ -1 ≤ z ∧ z ≤ 1 ∧ -1 ≤ m ∧ m ≤ 1 ∧
    m-x ≤ 1/4 ∧ x-m ≤ 1/4 ∧ m-z ≤ 1/2 ∧ z-m ≤ 1/2

private noncomputable def reports : Fin 4 → ℝ := ![-45/64, -15/64, 15/64, 45/64]

private theorem thermal_cover (x z : ℝ) :
    ∃ i, ∀ y, Thermal x z y → |y - reports i| ≤ 19/64 := by
  classical
  by_contra! fail
  obtain ⟨a,ha,ea⟩ := fail 0
  obtain ⟨b,hb,eb⟩ := fail 1
  obtain ⟨c,hc,ec⟩ := fail 2
  obtain ⟨d,hd,ed⟩ := fail 3
  norm_num [reports, abs_lt, lt_abs] at ea eb ec ed
  simp only [Thermal] at ha hb hc hd
  grind

private noncomputable def xs : Fin 5 → ℝ := ![-1, -19/32, 0, 11/32, 1]
private noncomputable def zs : Fin 5 → ℝ := ![-1, -11/32, 0, 19/32, 1]
private noncomputable def lows : Fin 5 → ℝ := ![-1, -17/32, -1/16, 13/32, 15/16]
private noncomputable def highs : Fin 5 → ℝ := ![-15/16, -13/32, 1/16, 17/32, 1]

theorem thermal_four (e : ℝ) :
    (∃ g : Fin 4 → ℝ, ∀ x z, ∃ i, ∀ y, Thermal x z y → |y - g i| ≤ e) ↔
    19/64 ≤ e := by
  classical
  constructor
  · rintro ⟨g, safe⟩
    let label := fun i : Fin 5 => (safe (xs i) (zs i)).choose
    have witness (i : Fin 5) : Thermal (xs i) (zs i) (lows i) ∧ Thermal (xs i) (zs i) (highs i) := by
      fin_cases i <;> norm_num [xs,zs,lows,highs,Thermal]
    obtain ⟨i,j,hn,eq⟩ := Fintype.exists_ne_map_eq_of_card_lt label (by decide)
    have collide (a b : Fin 5) (lt : a < b) (he : label a = label b) : 19/64 ≤ e := by
      have diff : 19/32 ≤ highs b - lows a := by
        fin_cases a <;> fin_cases b <;> norm_num [highs,lows] at *
      have lower : |lows a - g (label a)| ≤ e :=
        (safe _ _).choose_spec _ (witness a).1
      have upper : |highs b - g (label b)| ≤ e :=
        (safe _ _).choose_spec _ (witness b).2
      rw [← he] at upper
      linarith [(abs_le.mp lower).1, (abs_le.mp upper).2]
    rcases lt_or_gt_of_ne hn with h | h
    · exact collide i j h eq
    · exact collide j i h eq.symm
  · intro he
    refine ⟨reports, fun x z => ?_⟩
    obtain ⟨i, hi⟩ := thermal_cover x z
    exact ⟨i, fun y hy => (hi y hy).trans he⟩

#print axioms thermal_four
end Terminal
