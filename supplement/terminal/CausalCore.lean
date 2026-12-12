import Terminal

namespace Checkpoint
structure Machine (C S U Y : Type) where
  start : S
  step : C → S → U → S
  read : C → S → Y

abbrev Autonomous := Machine Unit
abbrev Clocked := Machine ℕ
abbrev Periodic (P : ℕ) := Machine (Fin P)
abbrev Joint (N : ℕ) (C S U Y : Type) := Machine C S (Fin N → U) (Fin N → Y)

def run {C S U Y : Type} (A : Machine C S U Y) (clock : ℕ → C) :
    ℕ → S → List U → S
  | _, s, [] => s
  | t, s, u :: us => run A clock (t+1) (A.step (clock t) s u) us

def output {C S U Y : Type} (A : Machine C S U Y) (c : ℕ → C) (w : List U) :=
  A.read (c w.length) (run A c 0 A.start w)

def phase (P : ℕ) [NeZero P] (t : ℕ) : Fin P := Fin.ofNat P t

def internalize {P : ℕ} [NeZero P] {S U Y : Type} (A : Periodic P S U Y) :
    Autonomous (Fin P × S) U Y where
  start := (0,A.start)
  step := fun _ s u => (s.1+1,A.step s.1 s.2 u)
  read := fun _ s => A.read s.1 s.2

theorem simulation {P : ℕ} [NeZero P] {S U Y : Type} (A : Periodic P S U Y)
    (t : ℕ) (s : S) (w : List U) :
    run (internalize A) (fun _ => ()) t (phase P t,s) w =
    (phase P (t+w.length),run A (phase P) t s w) := by
  induction w generalizing t s with
  | nil => simp [run]
  | cons u us ih =>
    have h : phase P t + 1 = phase P (t+1) := by
      apply Fin.ext
      simp [phase,Fin.val_add,Nat.add_mod]
    simpa only [run,internalize,h,List.length_cons,Nat.add_right_comm,Nat.add_assoc,
      Nat.add_comm 1 us.length] using ih (t+1) (A.step (phase P t) s u)

theorem product_bound {P K : ℕ} [NeZero P] {U Y : Type}
    (valid : List U → Y → Prop) (A : Periodic P (Fin K) U Y)
    (good : ∀ w, valid w (output A (phase P) w))
    (minimum : ℕ) (lower : ∀ (S : Type) [Fintype S] (B : Autonomous S U Y),
      (∀ w, valid w (output B (fun _ => ()) w)) → minimum ≤ Fintype.card S) :
    minimum ≤ P*K := by
  apply (by simpa using lower (Fin P × Fin K) (internalize A) : _ → minimum ≤ P*K)
  intro w
  have sim := simulation A 0 A.start w
  have z : phase P 0 = 0 := by apply Fin.ext; simp [phase]
  simp only [z,Nat.zero_add] at sim
  change valid w (A.read (run (internalize A) (fun _ => ()) 0 (0,A.start) w).1
    (run (internalize A) (fun _ => ()) 0 (0,A.start) w).2)
  rw [sim]
  exact good w

def share {N P : ℕ} [NeZero P] {S U Y : Type} (A : Periodic P S U Y) :
    Joint N Unit (Fin P × (Fin N → S)) U Y :=
  internalize { start := fun _ => A.start
                step := fun p s u i => A.step p (s i) (u i)
                read := fun p s i => A.read p (s i) }

theorem same_time {U : Type} {K T : ℕ} (A : Clocked (Fin K) U ℝ)
    (s : Set (List U)) (a b : List U → ℝ) (e : ℝ)
    (time : ∀ w ∈ s, List.length w = T)
    (good : ∀ w ∈ s, output A id w ∈ Set.Icc (b w-e) (a w+e))
    (bounded : BddBelow ((fun w => a w+e) '' s)) :
    ¬ ∃ f : ℕ → List U, (∀ i ≤ K, f i ∈ s) ∧ ∀ i < K, 2*e < b (f (i+1))-a (f i) := by
  apply (Terminal.chain_criterion s a b K e bounded).mp
  refine ⟨A.read T, fun w hw => ⟨run A id 0 A.start w,?_⟩⟩
  simpa only [output,id_eq,time w hw] using good w hw

/-- Sequential machine runs compose cleanly across list concatenation with shifted start time. -/
theorem run_append {C S U Y : Type} (A : Machine C S U Y) (clock : ℕ → C)
    (t : ℕ) (s : S) (v w : List U) :
    run A clock t s (v ++ w) = run A clock (t + v.length) (run A clock t s v) w := by
  induction v generalizing t s with
  | nil => simp [run]
  | cons u v ih =>
      simpa [run, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using
        ih (t + 1) (A.step (clock t) s u)

/-- Two clock schedules agreeing from `(t₁, t₂)` onward induce identical transitions on every suffix. -/
theorem run_clock_congr {C S U Y : Type} (A : Machine C S U Y)
    {c₁ c₂ : ℕ → C} {t₁ t₂ : ℕ} (hc : ∀ s, c₁ (t₁ + s) = c₂ (t₂ + s))
    (q : S) (x : List U) :
    run A c₁ t₁ q x = run A c₂ t₂ q x := by
  induction x generalizing t₁ t₂ q with
  | nil => rfl
  | cons u us ih =>
      simp only [run]
      have h0 : c₁ t₁ = c₂ t₂ := by simpa using hc 0
      have hs (s : ℕ) : c₁ ((t₁ + 1) + s) = c₂ ((t₂ + 1) + s) := by
        simpa only [Nat.add_assoc] using hc (1 + s)
      rw [h0]
      exact ih hs (A.step (c₂ t₂) q u)

/-- Two finite histories `v` and `w` are future-compatible under specification `ok` if
every common continuation `x` admits at least one output acceptable for both. -/
def FutureCompat {U Y : Type} (ok : List U → Y → Prop) (v w : List U) : Prop :=
  ∀ x : List U, ∃ y : Y, ok (v ++ x) y ∧ ok (w ++ x) y

/-- Master clock-aligned lower bound: pairwise future-incompatible histories aligned under
future clock shift `∀ s, clock ((words i).length + s) = clock (t₀ + s)` force `m ≤ K` states. -/
theorem incompat_clique_lower {C U Y : Type} {K m : ℕ}
    (A : Machine C (Fin K) U Y) (clock : ℕ → C) (ok : List U → Y → Prop)
    (safe : ∀ w, ok w (output A clock w))
    (t₀ : ℕ) (words : Fin m → List U)
    (hshift : ∀ i s, clock ((words i).length + s) = clock (t₀ + s))
    (hincompat : ∀ i j, i ≠ j → ¬ FutureCompat ok (words i) (words j)) :
    m ≤ K := by
  have hinj : Function.Injective (fun i : Fin m => run A clock 0 A.start (words i)) := by
    intro i j heq
    by_contra hne
    apply hincompat i j hne
    intro x
    let q := run A clock 0 A.start (words i)
    have hrun_i : run A clock 0 A.start (words i ++ x) = run A clock t₀ q x := by
      rw [run_append, zero_add]
      exact run_clock_congr A (fun s => hshift i s) q x
    have hrun_j : run A clock 0 A.start (words j ++ x) =
        run A clock t₀ (run A clock 0 A.start (words j)) x := by
      rw [run_append, zero_add]
      exact run_clock_congr A (fun s => hshift j s) _ x
    have hstate : run A clock 0 A.start (words i ++ x) =
        run A clock 0 A.start (words j ++ x) := by
      dsimp only at heq
      dsimp only [q] at hrun_i
      rw [hrun_i, hrun_j, heq]
    have hclk_end : clock (words i ++ x).length = clock (words j ++ x).length := by
      simpa only [List.length_append] using
        (hshift i x.length).trans (hshift j x.length).symm
    have hout : output A clock (words i ++ x) = output A clock (words j ++ x) := by
      unfold output
      rw [hclk_end, hstate]
    refine ⟨output A clock (words i ++ x), safe (words i ++ x), ?_⟩
    rw [hout]
    exact safe (words j ++ x)
  simpa using Fintype.card_le_of_injective _ hinj

/-- Autonomous specialization of `incompat_clique_lower`. -/
theorem autonomous_incompat_clique_lower {U Y : Type} {K m : ℕ}
    (A : Autonomous (Fin K) U Y) (ok : List U → Y → Prop)
    (safe : ∀ w, ok w (output A (fun _ => ()) w)) (words : Fin m → List U)
    (hincompat : ∀ i j, i ≠ j → ¬ FutureCompat ok (words i) (words j)) :
    m ≤ K :=
  incompat_clique_lower A (fun _ => ()) ok safe 0 words (fun _ _ => rfl) hincompat

/-- Equal-length clocked specialization of `incompat_clique_lower`. -/
theorem clocked_equal_len_incompat_lower {U Y : Type} {K m : ℕ}
    (A : Clocked (Fin K) U Y) (ok : List U → Y → Prop)
    (safe : ∀ w, ok w (output A id w)) (T : ℕ) (words : Fin m → List U)
    (hlen : ∀ i, (words i).length = T)
    (hincompat : ∀ i j, i ≠ j → ¬ FutureCompat ok (words i) (words j)) :
    m ≤ K :=
  incompat_clique_lower A id ok safe T words (fun i s => by simp [hlen i]) hincompat

/-- Master autonomous history-compression characterization: an autonomous `K`-state predictor
exists iff histories admit a transition-closed `K`-class partition with joint valid answers. -/
theorem autonomous_history_compression_iff {U Y : Type} (ok : List U → Y → Prop) (K : ℕ) :
    (∃ A : Autonomous (Fin K) U Y, ∀ w, ok w (output A (fun _ => ()) w)) ↔
    ∃ P : List U → Fin K,
      (∀ v w u, P v = P w → P (v ++ [u]) = P (w ++ [u])) ∧
      (∀ q : Fin K, ∃ y : Y, ∀ w, P w = q → ok w y) := by
  classical
  constructor
  · rintro ⟨A, safe⟩
    refine ⟨fun w => run A (fun _ => ()) 0 A.start w, ?_, ?_⟩
    · intro v w u heq
      simp only [run_append, run, heq]
    · intro q
      refine ⟨A.read () q, fun w hw => ?_⟩
      simpa only [output, hw] using safe w
  · rintro ⟨P, hcong, hcompat⟩
    choose readOne hreadOne using hcompat
    let stepFn : Unit → Fin K → U → Fin K := fun _ q u =>
      if h : ∃ w : List U, P w = q then P (Classical.choose h ++ [u]) else P []
    let A : Autonomous (Fin K) U Y :=
      { start := P [], step := stepFn, read := fun _ q => readOne q }
    have hrun (w : List U) : run A (fun _ => ()) 0 A.start w = P w := by
      induction w using List.reverseRecOn with
      | nil => rfl
      | append_singleton w u ih =>
        rw [run_append, zero_add]
        change stepFn () (run A (fun _ => ()) 0 A.start w) u = P (w ++ [u])
        rw [ih]
        dsimp only [stepFn]
        split_ifs with hex
        · exact hcong _ w u (Classical.choose_spec hex)
        · exact False.elim (hex ⟨w, rfl⟩)
    refine ⟨A, fun w => ?_⟩
    unfold output
    rw [hrun]
    exact hreadOne (P w) w rfl

/-- Output invariance when internalizing a periodic machine's clock into autonomous state. -/
theorem internal_output {P : ℕ} [NeZero P] {S U Y : Type} (A : Periodic P S U Y) (w : List U) :
    output (internalize A) (fun _ => ()) w = output A (phase P) w := by
  have sim := simulation A 0 A.start w
  have z : phase P 0 = 0 := by apply Fin.ext; simp [phase]
  rw [z, Nat.zero_add] at sim
  unfold output
  change A.read (run (internalize A) (fun _ => ()) 0 (0, A.start) w).1
    (run (internalize A) (fun _ => ()) 0 (0, A.start) w).2 = _
  rw [sim]

/-- Relabel a finite state space without changing its chronological output. -/
def relabel {C S T U Y : Type} (A : Machine C S U Y) (e : S ≃ T) : Machine C T U Y where
  start := e A.start
  step c t u := e (A.step c (e.symm t) u)
  read c t := A.read c (e.symm t)

theorem relabel_output {C S T U Y : Type} (A : Machine C S U Y) (e : S ≃ T)
    (clock : ℕ → C) (w : List U) : output (relabel A e) clock w = output A clock w := by
  have sim (v : List U) (t : ℕ) (s : S) :
      run (relabel A e) clock t (e s) v = e (run A clock t s v) := by
    induction v generalizing t s with
    | nil => rfl
    | cons u v ih =>
      simpa only [run, relabel, Equiv.symm_apply_apply] using ih (t + 1) (A.step (clock t) s u)
  unfold output
  change A.read _ (e.symm (run _ clock 0 (e A.start) w)) = _
  rw [sim, Equiv.symm_apply_apply]

/-- Embed any machine driven by clock schedule `c` as a `Clocked` machine. -/
def withTime {C S U Y : Type} (A : Machine C S U Y) (c : ℕ → C) : Clocked S U Y where
  start := A.start
  step t := A.step (c t)
  read t := A.read (c t)

theorem withTime_output {C S U Y : Type} (A : Machine C S U Y) (c : ℕ → C) (w : List U) :
    output (withTime A c) id w = output A c w := by
  have eq (t : ℕ) (s : S) (v : List U) : run (withTime A c) id t s v = run A c t s v := by
    induction v generalizing t s with
    | nil => rfl
    | cons u v ih => exact ih _ _
  unfold output
  rw [eq]
  rfl

/-- Time-independent state fold for autonomous machines. -/
def path {S U Y : Type} (A : Autonomous S U Y) (s : S) (w : List U) : S :=
  w.foldl (A.step ()) s

theorem run_path {S U Y : Type} (A : Autonomous S U Y) (t : ℕ) (s : S) (w : List U) :
    run A (fun _ => ()) t s w = path A s w := by
  induction w generalizing t s with
  | nil => rfl
  | cons u w ih => exact ih (t + 1) _

theorem output_path {S U Y : Type} (A : Autonomous S U Y) (w : List U) :
    output A (fun _ => ()) w = A.read () (path A A.start w) := by
  simp [output, run_path]

/-- Coordinatewise projection of a shared-clock joint machine. -/
theorem share_output {P N : ℕ} [NeZero P] {S U Y : Type} (A : Periodic P S U Y)
    (w : List (Fin N → U)) (i : Fin N) :
    output (share A) (fun _ => ()) w i = output A (phase P) (w.map (fun u => u i)) := by
  let J : Periodic P (Fin N → S) (Fin N → U) (Fin N → Y) :=
    { start := fun _ => A.start
      step := fun p s u j => A.step p (s j) (u j)
      read := fun p s j => A.read p (s j) }
  have separate (t : ℕ) (q : Fin N → S) (v : List (Fin N → U)) :
      run J (phase P) t q v i = run A (phase P) t (q i) (v.map (fun u => u i)) := by
    induction v generalizing t q with
    | nil => rfl
    | cons u v ih => exact ih (t + 1) _
  change output (internalize J) (fun _ => ()) w i = _
  rw [internal_output]
  simp only [output, J, List.length_map, separate]

/-! ## Chronological binary-word indexing and window primitives -/

/-- Index a chronological binary word `w` from most recent (`j = 0`) backward, zero-padded. -/
def recentFirst (w : List Bool) (j : ℕ) : Bool := w.reverse[j]?.getD false

theorem recentFirst_ge_length {w : List Bool} {j : ℕ} (hj : w.length ≤ j) :
    recentFirst w j = false := by
  have hrev : w.reverse.length ≤ j := by simpa only [List.length_reverse] using hj
  simp [recentFirst, List.getElem?_eq_none hrev]

theorem recentFirst_append_lt (v u : List Bool) {j : ℕ} (hj : j < u.length) :
    recentFirst (v ++ u) j = recentFirst u j := by
  simp only [recentFirst, List.reverse_append]
  rw [List.getElem?_append_left (by simpa using hj)]

theorem recentFirst_append_ge (v u : List Bool) {j : ℕ} (hj : u.length ≤ j) :
    recentFirst (v ++ u) j = recentFirst v (j - u.length) := by
  simp only [recentFirst, List.reverse_append]
  rw [List.getElem?_append_right (by simpa using hj), List.length_reverse]

theorem recentFirst_replicate_lt (n : ℕ) (b : Bool) {j : ℕ} (hj : j < n) :
    recentFirst (List.replicate n b) j = b := by
  simp [recentFirst, List.reverse_replicate, hj]

theorem recentFirst_replicate_false (n j : ℕ) :
    recentFirst (List.replicate n false) j = false := by
  by_cases hj : j < n
  · exact recentFirst_replicate_lt n false hj
  · exact recentFirst_ge_length (by simp; omega)

theorem recentFirst_ofFn_reverse {n : ℕ} (f : Fin n → Bool) {j : ℕ} (hj : j < n) :
    recentFirst (List.ofFn f).reverse j = f ⟨j, hj⟩ := by
  unfold recentFirst
  rw [List.reverse_reverse, List.getElem?_eq_getElem (by simpa using hj), Option.getD_some,
    List.getElem_ofFn]

theorem count_recentFirst (u : List Bool) :
    (∑ i ∈ Finset.range u.length, if recentFirst u i then (1 : ℝ) else 0) =
      (u.reverse.count true : ℝ) := by
  induction u using List.reverseRecOn with
  | nil => simp
  | append_singleton u b ih =>
    rw [List.length_append, List.length_singleton, Finset.sum_range_succ']
    have ih' : (∑ i ∈ Finset.range u.length, if recentFirst (u ++ [b]) (i + 1) then (1 : ℝ) else 0) =
        (u.reverse.count true : ℝ) := by
      have hc : ∀ i ∈ Finset.range u.length,
          (if recentFirst (u ++ [b]) (i + 1) then (1 : ℝ) else 0) =
          (if recentFirst u i then (1 : ℝ) else 0) := by
        intro i _
        simp only [recentFirst, List.reverse_append, List.reverse_singleton,
          List.singleton_append, List.getElem?_cons_succ]; rfl
      rw [Finset.sum_congr rfl hc, ih]
    simp only [List.reverse_append, List.reverse_singleton, List.singleton_append,
      List.count_cons, ih']
    cases b <;> simp [recentFirst]

/-- Mask hiding every input bit outside the most recent `m` lags. -/
def window (m : ℕ) (w : List Bool) (j : ℕ) : Bool := decide (j < m) && recentFirst w j

theorem window_append (m : ℕ) (v w : List Bool) (hw : m ≤ w.length) :
    window m (v ++ w) = window m w := by
  funext j
  by_cases hj : j < m
  · simp [window, recentFirst_append_lt v w (hj.trans_le hw), hj]
  · simp [window, hj]

/-- Newest input symbol of a chronological binary word (zero-padded to `false`). -/
def newest (w : List Bool) : Bool := w.reverse.headD false

/-- Past symbols strictly before the newest symbol, padded with a terminal `false`. -/
def past (w : List Bool) : List Bool := (w.reverse ++ [false]).tail

theorem head_past (w : List Bool) : newest w :: past w = w.reverse ++ [false] := by
  cases h : w.reverse <;> simp [newest, past, h]

theorem past_snoc (w : List Bool) (u : Bool) : past (w ++ [u]) = newest w :: past w := by
  rw [head_past]; simp [past]

theorem newest_snoc (w : List Bool) (u : Bool) : newest (w ++ [u]) = u := by
  simp [newest]

/-- Reflection involution `x ↦ 1 - x` controlled by a binary bit. -/
def reflect (bit : Bool) (x : ℝ) : ℝ := if bit then 1 - x else x

/-- Relative lag to the first occurrence of `v` in a zero-padded recent-first list. -/
def seek (v : Bool) : List Bool → Option ℕ
  | [] => if v then none else some 0
  | h :: t => if h = v then some 0 else (seek v t).map Nat.succ

theorem seek_head (xs : List Bool) : seek (xs.headD false) xs = some 0 := by
  cases xs <;> simp [seek]

/-- Fixed-width recent-first bit buffer and shift-push update. -/
def bitBuffer (W : ℕ) (xs : List Bool) (i : Fin W) : Bool := xs[i.val]?.getD false

def bitPush {W : ℕ} (v : Bool) (f : Fin W → Bool) (i : Fin W) : Bool :=
  if h : i.val = 0 then v else f ⟨i.val - 1, by omega⟩

theorem bitBuffer_push (W : ℕ) (v : Bool) (xs : List Bool) :
    bitBuffer W (v :: xs) = bitPush v (bitBuffer W xs) := by
  funext i
  obtain ⟨i, h⟩ := i
  cases i <;> simp [bitBuffer, bitPush]

/-- Self-compatibility requires a valid answer after every continuation. -/
theorem futureCompat_self_iff {U Y : Type} (ok : List U → Y → Prop) (w : List U) :
    FutureCompat ok w w ↔ ∀ x : List U, ∃ y, ok (w ++ x) y := by
  simp [FutureCompat]

theorem futureCompat_symm {U Y : Type} (ok : List U → Y → Prop) {v w : List U}
    (h : FutureCompat ok v w) : FutureCompat ok w v := by
  intro x
  obtain ⟨y, hv, hw⟩ := h x
  exact ⟨y, hw, hv⟩

theorem futureCompat_reflexive_iff {U Y : Type} (ok : List U → Y → Prop) :
    (∀ w, FutureCompat ok w w) ↔ ∀ w, ∃ y, ok w y := by
  constructor
  · intro h w
    simpa using (futureCompat_self_iff ok w).mp (h w) []
  · exact fun h w => (futureCompat_self_iff ok w).mpr fun x => h (w ++ x)

/-- An infeasible one-symbol continuation defeats self-compatibility at the root. -/
example : ¬ FutureCompat (fun w : List Unit => fun y : ℝ =>
    w ≠ [] → |y| ≤ 1 / 2 ∧ |y - 2| ≤ 1 / 2) [] [] := by
  intro h
  obtain ⟨y, hy, _⟩ := h [()]
  obtain ⟨h₀, h₂⟩ := hy (by simp)
  linarith [(abs_le.mp h₀).2, (abs_le.mp h₂).1]

#print axioms futureCompat_self_iff
#print axioms futureCompat_symm
#print axioms futureCompat_reflexive_iff
#print axioms simulation
#print axioms product_bound
#print axioms same_time
#print axioms incompat_clique_lower
#print axioms autonomous_history_compression_iff
#print axioms internal_output
#print axioms relabel_output
#print axioms withTime_output
#print axioms share_output
#print axioms window_append
#print axioms count_recentFirst
end Checkpoint
