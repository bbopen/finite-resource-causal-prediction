module
public import Mathlib.Data.Nat.ModEq
public import Mathlib.Data.Fintype.Card
public import Mathlib.Tactic
@[expose] public section
namespace AgeLadder

/-- The final row is represented by none. A live row is filling or sealed. -/
abbrev Label (n : ℕ) := Option (Fin n × Bool)

structure Schedule (P n : ℕ) where
  p : ℕ → ℕ
  w : ℕ → ℕ
  start : p 0 = 0
  positive : ∀ i, 0 < w i
  next : ∀ i, p (i+1) = p i + w i
  nested : ∀ i, w i ∣ w (i+1)
  period : ∀ i, w i ∣ P

namespace Schedule
variable {P n : ℕ} (A : Schedule P n)

def gate (i t : ℕ) : Bool := t % A.w i == A.p i % A.w i

def enter (i t : ℕ) : Label n :=
  if h : i < n then some (⟨i,h⟩,A.gate i t) else none

def advance (t : ℕ) : Label n → Label n
  | none => none
  | some (i,sealed) =>
    if A.gate i t then
      if sealed then A.enter (i+1) t else some (i,true)
    else some (i,sealed)

def step (t : ℕ) (s : Label n) (event : Bool) : Label n :=
  if event then A.enter 0 (t%P) else A.advance (t%P) s

def Valid (s t : ℕ) : Label n → Prop
  | none => s + A.p n ≤ t
  | some (i,sealed) => ∃ r, A.w i ∣ r ∧ s ≤ r ∧ r < s+A.w i ∧
    s+A.p i ≤ t ∧ t < A.p i+r+A.w i ∧ (sealed = true ↔ A.p i+r ≤ t)

private theorem rounded (s w : ℕ) (hw : 0 < w) :
    ∃ r, w ∣ r ∧ s ≤ r ∧ r < s+w := by
  have hm := Nat.mod_lt s hw
  have he := Nat.mod_add_div s w
  by_cases h : s%w = 0
  · exact ⟨s,Nat.dvd_of_mod_eq_zero h,le_rfl,by omega⟩
  · exact ⟨w*(s/w+1),dvd_mul_right ..,by rw [Nat.mul_add_one]; omega,
      by rw [Nat.mul_add_one]; omega⟩

private theorem gate_spec (i t : ℕ) : A.gate i (t%P) = true ↔ t ≡ A.p i [MOD A.w i] := by
  simp [gate,Nat.mod_mod_of_dvd _ (A.period i),Nat.ModEq]

private theorem enter_valid (i s b : ℕ) (hi : i ≤ n) (sb : s ≤ b)
    (roundLe : ∀ r, A.w i ∣ r → s ≤ r → b ≤ r) :
    A.Valid s (A.p i+b) (A.enter i ((A.p i+b)%P)) := by
  unfold enter
  split
  next h =>
    obtain ⟨r,dr,sr,rs⟩ := rounded s _ (A.positive i)
    have br := roundLe r dr sr
    dsimp only [Valid]
    refine ⟨r,dr,sr,rs,by omega,by have := A.positive i; omega,?_⟩
    rw [gate_spec,Nat.add_modEq_left_iff]
    constructor
    · intro db
      have eq : b ≡ r [MOD A.w i] := db.modEq_zero_nat.trans dr.zero_modEq_nat
      have := eq.symm.le_of_lt_add (by omega)
      omega
    · intro h
      have : b=r := by omega
      simpa [this] using dr
  next h =>
    have : i=n := by omega
    simp [Valid,this]; omega

theorem reset (s : ℕ) : A.Valid s s (A.enter 0 (s%P)) := by
  simpa [A.start] using enter_valid A 0 s s (Nat.zero_le _) le_rfl (fun _ _ h => h)

theorem tick {s t : ℕ} {q : Label n} (h : A.Valid s t q) :
    A.Valid s (t+1) (A.advance ((t+1)%P) q) := by
  cases q with
  | none => change s+A.p n ≤ t at h; change s+A.p n ≤ t+1; omega
  | some v =>
    obtain ⟨i,b⟩ := v
    obtain ⟨r,d,sr,rs,st,te,hb⟩ := h
    have origin : A.p i+r ≡ A.p i [MOD A.w i] := Nat.add_modEq_left_iff.mpr d
    have finish : A.p i+r+A.w i ≡ A.p i [MOD A.w i] :=
      (Nat.add_modulus_modEq_iff.mpr origin)
    cases hg : A.gate i ((t+1)%P) with
    | false =>
      have no : ¬ t+1 ≡ A.p i [MOD A.w i] := fun hh => by
        have := (gate_spec A i (t+1)).mpr hh
        simp [hg] at this
      have n1 : t+1 ≠ A.p i+r := fun e => no (e ▸ origin)
      have n2 : t+1 ≠ A.p i+r+A.w i := fun e => no (e ▸ finish)
      simp only [advance,hg,Bool.false_eq_true,ite_false]
      exact ⟨r,d,sr,rs,by omega,by omega,by rw [hb]; omega⟩
    | true =>
      have aligned := (gate_spec A i (t+1)).mp hg
      have eqv := aligned.trans origin.symm
      cases b with
      | false =>
        have ht : t < A.p i+r := by simp only [Bool.false_eq_true,false_iff] at hb; omega
        have := eqv.symm.le_of_lt_add (by omega)
        simp only [advance,hg,ite_true,Bool.false_eq_true,ite_false]
        exact ⟨r,d,sr,rs,by omega,by have := A.positive i; omega,by simp; omega⟩
      | true =>
        have ht := hb.mp rfl
        have := eqv.symm.add_le_of_lt (by omega)
        have endTime : t+1 = A.p (i+1)+r := by rw [A.next]; omega
        simp only [advance,hg,ite_true]
        rw [endTime]
        apply enter_valid A _ _ _ (by omega) sr
        intro z dz sz
        have eqz := d.modEq_zero_nat.trans ((A.nested i).trans dz).zero_modEq_nat
        exact eqz.le_of_lt_add (by omega)

theorem safe_step {s t : ℕ} {q : Label n} (h : A.Valid s t q) (event : Bool) :
    A.Valid (if event then t+1 else s) (t+1) (A.step (t+1) q event) := by
  cases event
  · exact tick A h
  · exact reset A _

def trajectory (event : ℕ → Bool) : ℕ → Label n
  | 0 => A.enter 0 (0%P)
  | t+1 => A.step (t+1) (trajectory event t) (event (t+1))

def birth (event : ℕ → Bool) : ℕ → ℕ
  | 0 => 0
  | t+1 => if event (t+1) then t+1 else birth event t

theorem stream_safe (event : ℕ → Bool) (t : ℕ) :
    A.Valid (birth event t) t (A.trajectory event t) := by
  induction t with
  | zero => exact reset A 0
  | succ t ih => exact safe_step A ih _

theorem accuracy (φ : ℕ → ℕ) (budget : ∀ i : Fin n, A.p i+2*A.w i-1 ≤ φ (A.p i))
    {s t : ℕ} {i : Fin n} {b : Bool} (h : A.Valid s t (some (i,b))) :
    A.p i ≤ t-s ∧ t-s ≤ φ (A.p i) := by
  obtain ⟨r,_,_,rs,lo,hi,_⟩ := h
  have := budget i
  omega

theorem states (n : ℕ) : Fintype.card (Label n) = 2*n+1 := by
  simp [Label,Nat.mul_comm]

#print axioms stream_safe
#print axioms safe_step
#print axioms accuracy
#print axioms states
end Schedule

/-- Use a dyadic width no greater than half the available slack (rounded up). -/
def exponent (slack : ℕ → ℕ) (cap x : ℕ) :=
  min cap (((slack x+1)/2).log2)

def width (slack : ℕ → ℕ) (cap x : ℕ) := 2^(exponent slack cap x)

def row (slack : ℕ → ℕ) (cap : ℕ) : ℕ → ℕ
  | 0 => 0
  | i+1 => row slack cap i + width slack cap (row slack cap i)

theorem exponent_mono {slack : ℕ → ℕ} (mono : Monotone slack)
    (pos : ∀ x, 1 ≤ slack x) (cap : ℕ) : Monotone (exponent slack cap) := by
  intro x y xy
  apply min_le_min_left
  apply (Nat.le_log2 (by have := pos y; omega)).mpr
  have h := Nat.log2_self_le (show (slack x+1)/2 ≠ 0 by have := pos x; omega)
  have := mono xy
  omega

def build {slack : ℕ → ℕ} (mono : Monotone slack) (pos : ∀ x, 1 ≤ slack x)
    (cap n : ℕ) : Schedule (2^cap) n where
  p := row slack cap
  w := fun i => width slack cap (row slack cap i)
  start := rfl
  positive := fun _ => Nat.two_pow_pos _
  next := fun _ => rfl
  nested := fun i => pow_dvd_pow 2 (exponent_mono mono pos cap
    (Nat.le_add_right (row slack cap i) _))
  period := fun _ => pow_dvd_pow 2 (min_le_left ..)

theorem width_budget {slack : ℕ → ℕ} (pos : ∀ x, 1 ≤ slack x) (cap x : ℕ) :
    x + 2*width slack cap x-1 ≤ x+slack x := by
  have h := Nat.log2_self_le (show (slack x+1)/2 ≠ 0 by have := pos x; omega)
  have hw : width slack cap x ≤ 2^(((slack x+1)/2).log2) :=
    Nat.pow_le_pow_right (by decide) (min_le_right ..)
  omega

theorem row_reaches (slack : ℕ → ℕ) (cap i : ℕ) : i ≤ row slack cap i := by
  induction i with
  | zero => exact Nat.zero_le _
  | succ i ih =>
    rw [row]
    have : 0 < width slack cap (row slack cap i) := Nat.two_pow_pos _
    omega

/-- Four bounded steps reach the greedy next uncovered age, or advance by a full cap. -/
theorem four_steps {slack : ℕ → ℕ} (mono : Monotone slack) (pos : ∀ x, 1 ≤ slack x)
    (cap i : ℕ) :
    let x := row slack cap i
    x + min (2^cap) (slack x+1) ≤ row slack cap (i+4) := by
  let p := row slack cap
  let w := fun j => width slack cap (p j)
  have inc (j : ℕ) : p (j+1) = p j + w j := rfl
  have wm (j : ℕ) : w j ≤ w (j+1) := Nat.pow_le_pow_right (by decide)
    (exponent_mono mono pos cap (by change p j ≤ p (j+1); rw [inc]; omega))
  have block : p i + 4*w i ≤ p (i+4) := by
    have a := inc i; have b := inc (i+1); have c := inc (i+2); have d := inc (i+3)
    have e := wm i; have f := wm (i+1); have g := wm (i+2)
    simp only [Nat.add_assoc] at a b c d e f g
    norm_num at a b c d e f g
    omega
  change p i + min (2^cap) (slack (p i)+1) ≤ p (i+4)
  apply le_trans _ block
  apply Nat.add_le_add_left
  change min (2^cap) (slack (p i)+1) ≤ 4*2^(min cap (((slack (p i)+1)/2).log2))
  by_cases h : cap ≤ ((slack (p i)+1)/2).log2
  · rw [min_eq_left h]
    exact (min_le_left ..).trans (by omega)
  · rw [min_eq_right (by omega : ((slack (p i)+1)/2).log2 ≤ cap)]
    have hb := Nat.lt_log2_self (n := (slack (p i)+1)/2)
    rw [pow_succ] at hb
    exact (min_le_right ..).trans (by omega)

def greedy (slack : ℕ → ℕ) : ℕ → ℕ
  | 0 => 0
  | i+1 => greedy slack i + slack (greedy slack i) + 1

theorem greedy_comparison {slack : ℕ → ℕ} (mono : Monotone slack)
    (pos : ∀ x, 1 ≤ slack x) (cap H : ℕ) (big : H ≤ 2^cap) (i : ℕ) :
    min H (greedy slack i) ≤ row slack cap (4*i) := by
  induction i with
  | zero => simp [greedy,row]
  | succ i ih =>
    have h := four_steps mono pos cap (4*i)
    dsimp only at h
    rw [Nat.mul_succ,greedy]
    by_cases large : H ≤ row slack cap (4*i)
    · omega
    · have g : greedy slack i ≤ row slack cap (4*i) := by omega
      have := mono g
      omega

/-- A linear-size periodic clock and at most eight labels per greedy piercing
step, plus one absorbing label. The local reset/tick theorems apply to A. -/
theorem dyadic_cover {d : ℕ → ℕ} (mono : Monotone d) (pos : ∀ x, 1 ≤ d x)
    (H G : ℕ) (hH : 0 < H) (cover : H ≤ greedy d G) :
    ∃ P n, H ≤ P ∧ P ≤ 2*H ∧ ∃ A : Schedule P n,
      H ≤ A.p n ∧ Fintype.card (Label n) ≤ 8*G+1 ∧
      ∀ s t (i : Fin n) b, A.Valid s t (some (i,b)) →
        A.p i ≤ t-s ∧ t-s ≤ A.p i+d (A.p i) := by
  let cap := H.log2+1
  have big : H ≤ 2^cap := Nat.lt_log2_self.le
  have small : 2^cap ≤ 2*H := by
    dsimp only [cap]
    rw [pow_succ]
    have := Nat.log2_self_le hH.ne'
    omega
  let A := build mono pos cap (4*G)
  refine ⟨_,_,big,small,A,?_,?_,?_⟩
  · change H ≤ row d cap (4*G)
    simpa only [min_eq_left cover] using greedy_comparison mono pos cap H big G
  · rw [Schedule.states]; omega
  · intro s t i b h
    exact Schedule.accuracy A (fun x => x+d x)
      (fun j => width_budget pos cap (row d cap j)) h

#print axioms dyadic_cover
#print axioms build
#print axioms width_budget
#print axioms four_steps
end AgeLadder
