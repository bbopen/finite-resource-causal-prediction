import RCFull

/-!
# Independent relaxation filters sharing an autonomous checkpoint

The upper bound shares a periodic clock. For the converse, an arbitrary joint state
must distinguish marked times on each chosen path and marked states across different
tuples of scales. The number of private coordinates is `n`, so the theorem includes
one filter when `n = 0`.
-/

namespace RCProduct
open RCFull
open Checkpoint hiding recentFirst window window_append run_append path run_path
  output_path withTime withTime_output internal_output relabel relabel_output share_output

def parallel {P S U Y : Type} (A : Machine P S U Y) (N : ℕ) :
    Joint N P (Fin N → S) U Y where
  start _ := A.start
  step p s u i := A.step p (s i) (u i)
  read p s i := A.read p (s i)

theorem share_output {P N : ℕ} [NeZero P] {S U Y : Type} (A : Periodic P S U Y)
    (w : List (Fin N → U)) (i : Fin N) :
    output (share A) (fun _ => ()) w i = output A (phase P) (w.map (fun u => u i)) :=
  Checkpoint.share_output A w i

theorem share_safe {P N : ℕ} [NeZero P] {S : Type} {l h e : ℝ} (A : Periodic P S Bool ℝ)
    (safe : PerOK l h e A) : JointOK (N := N) l h e (share A) := by
  intro w a i
  rw [share_output]
  exact safe _ _ (a i).property

theorem product_upper {l h : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1) {k : ℕ}
    (pk : Peak l h k) : ∃ C : ℕ, ∀ δ > 0, ∀ n : ℕ,
      ∃ (S : Type) (_ : Fintype S) (A : Joint (n+1) Unit S Bool ℝ),
        JointOK l h ((h^k-l^k)/2+δ) A ∧ Fintype.card S ≤ C^(n+1)*M δ*L δ^n := by
  obtain ⟨c,up⟩ := periodic_rate hl lh hh pk
  refine ⟨6*(c+1),?_⟩
  intro δ hd n
  let m := M δ
  let b := L δ
  let P := m/b+1
  have bp : 0 < b := Nat.succ_pos _
  have mp := M_pos δ
  have bl : b ≤ 2*m := by
    change (M δ).log2+1 ≤ 2*M δ
    have := Nat.log2_le_self (M δ); omega
  let _ : NeZero P := ⟨Nat.succ_ne_zero _⟩
  obtain ⟨S,ft,A,ok,size⟩ := up δ hd P
  refine ⟨Fin P × (Fin (n+1) → S),inferInstance,share A,share_safe A ok,?_⟩
  simp only [Fintype.card_prod,Fintype.card_fin,Fintype.card_fun]
  have product : P*b ≤ 3*m := by
    dsimp only [P]
    rw [Nat.succ_mul]
    have := Nat.mul_div_le m b
    simpa [Nat.mul_comm] using (show b*(m/b)+b ≤ 3*m by omega)
  have priv : Fintype.card S ≤ (2*c)*b := by
    apply size.trans
    have d : m/P < b := (Nat.div_lt_iff_lt_mul (Nat.succ_pos _)).mpr (Nat.lt_mul_div_succ m bp)
    change c*(m/P+b) ≤ 2*c*b
    nlinarith [Nat.mul_le_mul_left c d.le]
  apply (Nat.mul_le_mul_left P (Nat.pow_le_pow_left priv (n+1))).trans
  change P*(2*c*b)^(n+1) ≤ (6*(c+1))^(n+1)*m*b^n
  rw [mul_pow,pow_succ b]
  calc
    _ = (P*b)*(2*c)^(n+1)*b^n := by ring
    _ ≤ (3*m)*(2*c)^(n+1)*b^n := by gcongr
    _ ≤ (6*(c+1))^(n+1)*m*b^n := by
      suffices bound : 3*(2*c)^(n+1) ≤ (6*(c+1))^(n+1) by
        nlinarith only [Nat.mul_le_mul_right (m*b^n) bound]
      have three : 3 ≤ 3^(n+1) := Nat.le_pow (Nat.succ_pos _)
      calc
        _ ≤ 3^(n+1)*(2*c)^(n+1) := Nat.mul_le_mul_right _ three
        _ = (3*(2*c))^(n+1) := (mul_pow ..).symm
        _ ≤ _ := Nat.pow_le_pow_left (by omega) _

/-! ## A common probe on arbitrary joint paths -/

def project {N : ℕ} (w : List (Fin N → Bool)) (i : Fin N) := w.map (fun u => u i)

def zeros (N k : ℕ) : List (Fin N → Bool) := List.replicate k (fun _ => false)

def observe {S : Type} {N : ℕ} (A : Joint N Unit S Bool ℝ) (k : ℕ) (s : S) (i : Fin N) :=
  A.read () (path A s (zeros N k)) i

theorem probe_safe {S : Type} {N : ℕ} {l h e : ℝ} (A : Joint N Unit S Bool ℝ)
    (ok : JointOK l h e A) (w : List (Fin N → Bool)) (k : ℕ) (z : ℝ)
    (hz : z ∈ Set.Icc l h) (i : Fin N) :
    |z^k*rcEval z (project w i)-observe A k (path A A.start w) i| ≤ e := by
  have test := ok (w++zeros N k) (fun _ => ⟨z,hz⟩) i
  simpa [output_path,path,Checkpoint.path,List.foldl_append,observe,project,zeros,rcEval_append,bit] using test

def repeatWord {U : Type} (w : List U) : ℕ → List U
  | 0 => []
  | d+1 => repeatWord w d ++ w

theorem pump {S : Type} {n : ℕ} {l h δ : ℝ} (hl : 0 < l) (lh : l ≤ h) (hh : h < 1)
    {k W i m : ℕ} (hm : 0 < m) (early : 2*δ < l^(i+k)) (A : Joint (n+1) Unit S Bool ℝ)
    (ok : JointOK l h ((h^k-l^k)/2+δ) A) (v w : List (Fin (n+1) → Bool))
    (start : project v 0=List.replicate W false++List.replicate i true)
    (block : project w 0=List.replicate m true) :
    path A A.start v ≠ path A A.start (v++w) := by
  intro collision
  let q := path A A.start v
  have cycle (d : ℕ) : path A A.start (v++repeatWord w d)=q := by
    induction d with
    | zero => simp [repeatWord,q]
    | succ d ih =>
      rw [repeatWord,← List.append_assoc]
      change (v++repeatWord w d++w).foldl (A.step ()) A.start=_
      rw [List.foldl_append]
      change path A (path A A.start (v++repeatWord w d)) w=q
      rw [ih]
      simpa [path,Checkpoint.path,List.foldl_append,q] using collision.symm
  have copies (d : ℕ) : project (repeatWord w d) 0=List.replicate (d*m) true := by
    induction d with
    | zero => simp [repeatWord,project]
    | succ d ih =>
      change (repeatWord w d++w).map _ = _
      rw [List.map_append,Nat.succ_mul,List.replicate_add]
      exact congrArg₂ (· ++ ·) ih block
  have see (d : ℕ) (z : ℝ) (hz : z ∈ Set.Icc l h) :
      |(z^k-z^(i+d*m+k))-observe A k q 0| ≤ (h^k-l^k)/2+δ := by
    have test := probe_safe A ok (v++repeatWord w d) k z hz 0
    rw [cycle] at test
    have proj : project (v++repeatWord w d) 0 =
        List.replicate W false++List.replicate (i+d*m) true := by
      simp only [project,List.map_append] at start copies ⊢
      rw [start,copies,List.append_assoc,List.replicate_add]
    rw [proj,rcEval_append] at test
    simpa [bit,pow_add,mul_sub,mul_comm,mul_left_comm,mul_assoc] using test
  obtain ⟨d,small⟩ := Filter.eventually_atTop.mp
    ((tendsto_pow_atTop_nhds_zero_of_lt_one (hl.le.trans lh) hh).eventually_lt_const
      (sub_pos.mpr early))
  have large := Nat.le_mul_of_pos_right d hm
  have low := (abs_le.mp (see 0 l ⟨le_rfl,lh⟩)).1
  simp only [Nat.zero_mul,Nat.add_zero] at low
  linarith [(abs_le.mp (see d h ⟨lh,le_rfl⟩)).2,small (i+d*m+k) (by omega)]

/-- After a zero block and a partial one block, the remaining deficit is uniform in the old word. -/
theorem marked_deficit {z : ℝ} (hz : z ∈ Set.Icc 0 1) (old : List Bool) (k j v : ℕ) :
    let w := old++List.replicate j false++List.replicate v true
    z^(k+v)*(1-z^j) ≤ z^k*(1-rcEval z w) ∧ z^k*(1-rcEval z w) ≤ z^(k+v) := by
  dsimp only
  simp only [rcEval_append,rcEval_replicate,List.length_replicate,bit,ite_true,
    Bool.false_eq_true,ite_false,one_mul,zero_mul,zero_add]
  have range := rcEval_bounds hz old
  have prod := mul_le_mul_of_nonneg_left range.2 (pow_nonneg hz.1 j)
  have low := mul_le_mul_of_nonneg_left (show 1-z^j ≤ 1-z^j*rcEval z old by linarith)
    (pow_nonneg hz.1 (k+v))
  have hi := mul_le_mul_of_nonneg_left (show 1-z^j*rcEval z old ≤ 1 by
    linarith [mul_nonneg (pow_nonneg hz.1 j) range.1]) (pow_nonneg hz.1 (k+v))
  rw [pow_add] at *
  constructor <;> linarith

def factor (l : ℝ) (k : ℕ) := l^k*(1-l)

def Band (l h δ : ℝ) (k s : ℕ) := Set.Icc (factor l k*l^(2*s)-δ) (h^s+δ)

theorem marked_band {S : Type} {N : ℕ} {l h δ : ℝ} (hl : 0 < l) (lh : l ≤ h)
    (hh : h < 1) {k s v : ℕ} (sp : 0 < s) (sv : s ≤ v) (vs : v ≤ 2*s)
    (A : Joint N Unit S Bool ℝ) (ok : JointOK l h ((h^k-l^k)/2+δ) A)
    (w : List (Fin N → Bool)) (i : Fin N) (old : List Bool)
    (marked : project w i = old++List.replicate (2*s) false++List.replicate v true) :
    (h^k+l^k)/2-observe A k (path A A.start w) i ∈ Band l h δ k s := by
  have fast := (abs_le.mp (probe_safe A ok w k l ⟨le_rfl,lh⟩ i)).1
  have slow := (abs_le.mp (probe_safe A ok w k h ⟨lh,le_rfl⟩ i)).2
  change _ ∈ Set.Icc _ _
  rw [marked] at fast slow
  have fp := marked_deficit ⟨hl.le,lh.trans hh.le⟩ old k (2*s) v
  have hp := marked_deficit ⟨hl.le.trans lh,hh.le⟩ old k (2*s) v
  dsimp only at fp hp
  have payment : factor l k*l^(2*s) ≤ l^(k+v)*(1-l^(2*s)) := by
    have one : l^(2*s) ≤ l := by
      simpa using pow_le_pow_of_le_one hl.le (lh.trans hh.le) (show 1 ≤ 2*s by omega)
    have le := mul_le_mul (pow_le_pow_of_le_one hl.le (lh.trans hh.le)
      (show k+v ≤ k+2*s by omega)) (sub_le_sub_left one 1)
      (sub_nonneg.mpr (lh.trans hh.le)) (pow_nonneg hl.le (k+v))
    rw [pow_add l k (2*s)] at le
    dsimp only [factor]
    linarith
  have slowCap := pow_le_pow_of_le_one (hl.le.trans lh) hh.le (show s ≤ k+v by omega)
  exact ⟨by linarith [fp.1],by linarith [hp.2]⟩

theorem bands_disjoint {l h δ : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1) {k B : ℕ}
    (bp : 1 < B) (base : h^B ≤ factor l k*l^2/4)
    {i j : ℕ} (ij : i < j) (cut : 4*δ ≤ factor l k*l^(2*B^i)) :
    Disjoint (Band l h δ k (B^i)) (Band l h δ k (B^j)) := by
  let c := factor l k/4
  have lp := sub_pos.mpr (lh.trans hh)
  have cp : 0 < c := div_pos (mul_pos (pow_pos hl _) lp) (by norm_num)
  have cl : c ≤ 1 := by
    have one : l^k ≤ 1 := pow_le_one₀ hl.le (lh.trans hh).le
    dsimp [c,factor]
    nlinarith [mul_le_mul_of_nonneg_right one lp.le]
  have drop : h^(B^(i+1)) ≤ c*l^(2*B^i) := calc
    _ = (h^B)^(B^i) := by rw [← pow_mul,pow_succ']
    _ ≤ (c*l^2)^(B^i) := pow_le_pow_left₀ (pow_nonneg (hl.trans lh).le _) (by dsimp [c]; linarith) _
    _ ≤ _ := by
      rw [mul_pow,← pow_mul]
      apply mul_le_mul_of_nonneg_right _ (pow_nonneg hl.le _)
      simpa using pow_le_pow_of_le_one cp.le cl (Nat.pow_pos (by omega : 0 < B))
  have small := (pow_le_pow_of_le_one (hl.trans lh).le hh.le
    (Nat.pow_le_pow_right bp.le (show i+1 ≤ j by omega))).trans drop
  apply Set.disjoint_left.mpr
  intro x xi xj
  have lo := xi.1
  have hi := xj.2
  dsimp only [c] at small
  have pos : 0 < factor l k*l^(2*B^i) := mul_pos (mul_pos (pow_pos hl k) lp) (pow_pos hl _)
  linarith

/-- Chronological segment with absolute stream indices. -/
def segment {U : Type} (f : ℕ → U) (t n : ℕ) := List.ofFn (fun i : Fin n => f (t+i))

theorem segment_snoc {U : Type} (f : ℕ → U) (t n : ℕ) :
    segment f t (n+1) = segment f t n ++ [f (t+n)] := by
  unfold segment; rw [List.ofFn_succ_last]; rfl

theorem segment_join {U : Type} (f : ℕ → U) (t n m : ℕ) :
    segment f t (n+m) = segment f t n ++ segment f (t+n) m := by
  induction m with
  | zero => simp [segment]
  | succ m ih =>
    rw [← Nat.add_assoc,segment_snoc,ih,segment_snoc f (t+n),List.append_assoc,Nat.add_assoc]

theorem segment_const {U : Type} (f : ℕ → U) (t n : ℕ) (u : U)
    (same : ∀ i < n, f (t+i)=u) : segment f t n = List.replicate n u := by
  unfold segment
  rw [show (fun i : Fin n => f (t+i))=(fun _ => u) by funext i; exact same i i.isLt]
  simp

theorem project_segment {N : ℕ} (f : ℕ → Fin N → Bool) (t n : ℕ) (i : Fin N) :
    project (segment f t n) i = segment (fun j => f j i) t n := by simp [project,segment,List.map_ofFn,Function.comp_def]

def streamBit (s φ t : ℕ) := decide (2*s ≤ (t+φ)%(4*s))

abbrev Marked (s φ t : ℕ) := 3*s ≤ (t+φ)%(4*s)

theorem marked_suffix {s φ t : ℕ} (sp : 0 < s) (warm : 4*s ≤ t) (mark : Marked s φ t) :
    ∃ old v, s ≤ v ∧ v ≤ 2*s ∧ segment (streamBit s φ) 0 t =
      old++List.replicate (2*s) false++List.replicate v true := by
  let r := (t+φ)%(4*s)
  let start := t-r
  let v := r-2*s
  have hr : r < 4*s := Nat.mod_lt _ (by omega)
  change 3*s ≤ r at mark
  have rt : start+r=t := by dsimp [start]; omega
  have base : (start+φ)%(4*s)=0 := by
    have div := Nat.mod_add_div (t+φ) (4*s)
    change r+4*s*((t+φ)/(4*s))=t+φ at div
    have eq : start+φ=((t+φ)/(4*s))*(4*s) := by rw [Nat.mul_comm]; omega
    simp [eq]
  have residue (i : ℕ) (hi : i < r) : (start+i+φ)%(4*s)=i := by
    rw [show start+i+φ=start+φ+i by omega,Nat.add_mod,base,Nat.zero_add,Nat.mod_mod,
      Nat.mod_eq_of_lt (hi.trans hr)]
  have eqv : 2*s+v=r := by dsimp [v]; omega
  refine ⟨segment (streamBit s φ) 0 start,v,by dsimp [v]; omega,by dsimp [v]; omega,?_⟩
  rw [← rt,segment_join,zero_add,← eqv,segment_join,List.append_assoc]
  congr 1
  congr 1
  · apply segment_const
    intro i hi
    simp [streamBit,residue i (by omega),show ¬2*s ≤ i by omega]
  · apply segment_const
    intro i hi
    rw [streamBit,Nat.add_assoc start,residue (2*s+i) (by omega)]
    simp

/-! ## Simultaneously marked ticks -/

abbrev PhaseTuple {n : ℕ} (s : Fin n → ℕ) := (i : Fin n) → Fin (4*s i)

abbrev Tick {n : ℕ} (s : Fin n → ℕ) (φ : PhaseTuple s) (W T : ℕ) :=
  {t : Fin T // ∀ i, Marked (s i) (φ i) (W+t.val)}

/-- Count pairs (phase tuple, tick) by translating each cyclic factor at each tick. -/
theorem phase_average {n : ℕ} (s : Fin n → ℕ) (sp : ∀ i, 0 < s i) (W T : ℕ) :
    ∃ φ : PhaseTuple s, T ≤ 4^n*Fintype.card (Tick s φ W T) := by
  classical
  let Small := (i : Fin n) → Fin (s i)
  let _ (i : Fin n) : NeZero (4*s i) := ⟨(Nat.mul_pos (by decide) (sp i)).ne'⟩
  let hit (u : Small) (i : Fin n) : Fin (4*s i) :=
    ⟨3*s i+(u i).val,by have := (u i).isLt; omega⟩
  let shift (t : Fin T) (u : Small) : PhaseTuple s :=
    fun i => hit u i - Fin.ofNat _ (W+t.val)
  have localMark (t : Fin T) (u : Small) (i : Fin n) :
      Marked (s i) (shift t u i) (W+t.val) := by
    have eq : Fin.ofNat _ (W+t.val)+shift t u i=hit u i := by simp [shift]
    have obs := congrArg Fin.val eq
    simp only [Fin.val_add,Fin.val_ofNat,Nat.mod_add_mod,hit] at obs
    unfold Marked
    omega
  let assign (x : Fin T × Small) : Σ φ : PhaseTuple s, Tick s φ W T :=
    ⟨shift x.1 x.2,x.1,localMark x.1 x.2⟩
  have inject : Function.Injective assign := by
    rintro ⟨t,u⟩ ⟨t',u'⟩ eq
    have teq := congrArg (fun x : Σ φ : PhaseTuple s, Tick s φ W T => x.2.val) eq
    change t=t' at teq
    subst t'
    have peq := congrArg Sigma.fst eq
    change shift t u=shift t u' at peq
    have ueq : u=u' := by
      funext i
      have hi := congrFun peq i
      change hit u i - _ = hit u' i - _ at hi
      have h := congrArg Fin.val (sub_left_inj.mp hi)
      change 3*s i+(u i).val=3*s i+(u' i).val at h
      exact Fin.ext (by omega)
    rw [ueq]
  have total := Fintype.card_le_of_injective _ inject
  rw [Fintype.card_prod,Fintype.card_fin,Fintype.card_sigma] at total
  obtain ⟨φ,_,best⟩ := Finset.exists_max_image Finset.univ
    (fun φ : PhaseTuple s => Fintype.card (Tick s φ W T))
    (show Finset.univ.Nonempty from ⟨fun i => ⟨0,by have := sp i; omega⟩,Finset.mem_univ _⟩)
  have maxSum := Finset.sum_le_sum best
  simp only [Finset.sum_const,Finset.card_univ,smul_eq_mul] at maxSum
  have product : Fintype.card (PhaseTuple s) = 4^n*Fintype.card Small := by
    simp [PhaseTuple,Small,Fintype.card_pi,Finset.prod_mul_distrib]
  rw [product] at maxSum
  have pos : 0 < Fintype.card Small := Fintype.card_pos_iff.mpr ⟨fun i => ⟨0,sp i⟩⟩
  refine ⟨φ,Nat.le_of_mul_le_mul_right ?_ pos⟩
  simpa [Nat.mul_assoc,Nat.mul_comm,Nat.mul_left_comm] using total.trans maxSum

def feed {n : ℕ} (W : ℕ) (s : Fin n → ℕ) (φ : PhaseTuple s) (t : ℕ) : Fin (n+1) → Bool :=
  Fin.cons (decide (W ≤ t)) (fun i => streamBit (s i) (φ i) t)

def history {n : ℕ} (W : ℕ) (s : Fin n → ℕ) (φ : PhaseTuple s) (t : ℕ) :=
  segment (feed W s φ) 0 (W+t)

theorem warm_path {S : Type} {n : ℕ} {l h δ : ℝ} (hl : 0 < l) (lh : l ≤ h) (hh : h < 1)
    {k W T : ℕ} (early : ∀ t < T, 2*δ < l^(t+k)) (A : Joint (n+1) Unit S Bool ℝ)
    (ok : JointOK l h ((h^k-l^k)/2+δ) A) (s : Fin n → ℕ) (φ : PhaseTuple s) :
    Function.Injective (fun t : Fin T => path A A.start (history W s φ t)) := by
  have distinct (i j : Fin T) (ij : i < j) :
      path A A.start (history W s φ i) ≠ path A A.start (history W s φ j) := by
    let f := feed W s φ
    let v := history W s φ i
    let m := j.val-i.val
    let w := segment f (W+i.val) m
    have words : history W s φ j=v++w := by
      change segment f 0 (W+j.val)=_++_
      rw [show W+j.val=W+i.val+m by dsimp [m]; omega,segment_join,zero_add]
      rfl
    rw [words]
    apply pump hl lh hh (W := W) (i := i.val) (m := m) (by dsimp [m]; omega)
      (early i i.isLt) A ok v w
    · dsimp only [v,history]; rw [project_segment,segment_join,zero_add]
      congr 1
      · apply segment_const
        intro t ht
        simp [feed,Nat.not_le.mpr ht]
      · apply segment_const
        intro t _
        simp [feed]
    · rw [project_segment]
      apply segment_const
      intro t _
      simp [f,feed,show W ≤ W+i.val+t by omega]
  intro i j eq
  rcases lt_trichotomy i j with lt | same | gt
  · exact False.elim (distinct i j lt eq)
  · exact same
  · exact False.elim (distinct j i gt eq.symm)

/-- Finite product experiment. Its state budget applies to any finite joint state type. -/
theorem product_packing {S : Type} [Fintype S] {n : ℕ} {l h δ : ℝ}
    (hl : 0 < l) (lh : l < h) (hh : h < 1) {k B T J : ℕ} (bp : 1 < B)
    (base : h^B ≤ factor l k*l^2/4) (ages : ∀ i < J, B^i ≤ T)
    (cut : ∀ i < J, 4*δ ≤ factor l k*l^(2*B^i)) (early : ∀ t < T, 2*δ < l^(t+k))
    (A : Joint (n+1) Unit S Bool ℝ) (ok : JointOK l h ((h^k-l^k)/2+δ) A) :
    T*J^n ≤ 4^n*Fintype.card S := by
  classical
  let Tuple := Fin n → Fin J
  let s (σ : Tuple) (i : Fin n) := B^(σ i).val
  have sp (σ : Tuple) (i : Fin n) : 0 < s σ i := Nat.pow_pos (by omega)
  let W := 4*T
  have chooseφ (σ : Tuple) := phase_average (s σ) (sp σ) W T
  let φ (σ : Tuple) := (chooseφ σ).choose
  let Ts (σ : Tuple) := Tick (s σ) (φ σ) W T
  have count (σ : Tuple) : T ≤ 4^n*Fintype.card (Ts σ) := (chooseφ σ).choose_spec
  let state (σ : Tuple) (t : Ts σ) := path A A.start (history W (s σ) (φ σ) t.val)
  have mark (σ : Tuple) (t : Ts σ) (i : Fin n) :
      (h^k+l^k)/2-observe A k (state σ t) i.succ ∈ Band l h δ k (s σ i) := by
    have young := ages (σ i) (σ i).isLt
    have warm : 4*s σ i ≤ W+t.val.val := by dsimp [W,s]; omega
    obtain ⟨old,v,sv,vs,proof⟩ := marked_suffix (sp σ i) warm (t.property i)
    apply marked_band hl lh.le hh (sp σ i) sv vs A ok _ _ old
    simpa only [history,project_segment,feed,Fin.cons_succ] using proof
  have tupleEq (σ τ : Tuple) (t : Ts σ) (u : Ts τ) (eq : state σ t=state τ u) : σ=τ := by
    funext i
    have x := mark σ t i
    have y := mark τ u i
    rw [eq] at x
    rcases lt_trichotomy (σ i) (τ i) with lt | same | gt
    · exact False.elim ((Set.disjoint_left.mp
        (bands_disjoint hl lh hh bp base lt (cut (σ i) (σ i).isLt))) x y)
    · exact same
    · exact False.elim ((Set.disjoint_left.mp
        (bands_disjoint hl lh hh bp base gt (cut (τ i) (τ i).isLt))) y x)
  let encode (x : Σ σ : Tuple, Ts σ) := state x.1 x.2
  have inj : Function.Injective encode := by
    rintro ⟨σ,t⟩ ⟨τ,u⟩ eq
    change state σ t=state τ u at eq
    have same := tupleEq σ τ t u eq
    subst τ
    have ticks := warm_path hl lh.le hh early A ok (s σ) (φ σ) (W := W) eq
    rw [show t=u from Subtype.ext ticks]
  have sum := Fintype.card_le_of_injective _ inj
  rw [Fintype.card_sigma] at sum
  have lower := Finset.sum_le_sum (s := Finset.univ) (fun σ _ => count σ)
  simp only [Finset.sum_const,Finset.card_univ,smul_eq_mul,← Finset.mul_sum] at lower
  have card : Fintype.card Tuple=J^n := by simp [Tuple]
  rw [card,Nat.mul_comm (J^n) T] at lower
  exact lower.trans (Nat.mul_le_mul_left _ sum)

theorem product_lower {l h : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1) (k : ℕ) :
    ∃ (C : ℕ) (ε : ℝ), 0 < ε ∧ ∀ δ ∈ Set.Ioc 0 ε, ∀ (n : ℕ) (S : Type) [Fintype S]
      (A : Joint (n+1) Unit S Bool ℝ), JointOK l h ((h^k-l^k)/2+δ) A →
        M δ*L δ^n ≤ C^(n+1)*Fintype.card S := by
  let c := factor l k
  have cp : 0 < c := mul_pos (pow_pos hl k) (sub_pos.mpr (lh.trans hh))
  obtain ⟨e,he,base⟩ := dyadic_scale (hl.trans lh).le hh
    (show 0 < c*l^2/4 by positivity)
  obtain ⟨G,ε,pos,hG⟩ := precision_scale hl (lh.trans hh) cp
  let C := G*(4*e+1)+1
  refine ⟨C,ε,pos,?_⟩
  intro δ hδ n S ft A ok
  obtain ⟨T,tp,m,lg,cut⟩ := hG δ hδ
  let B := 2^e
  have bp : 1 < B := Nat.le_pow he
  let J := Nat.log B T+1
  have scales (i : ℕ) (hi : i < J) : B^i ≤ T :=
    (Nat.le_log_iff_pow_le bp tp.ne').mp (by change i < Nat.log B T+1 at hi; omega)
  have bandcut (i : ℕ) (hi : i < J) : 4*δ ≤ factor l k*l^(2*B^i) :=
    cut.trans (mul_le_mul_of_nonneg_left (pow_le_pow_of_le_one hl.le (lh.trans hh).le
      (Nat.mul_le_mul_left 2 (scales i hi))) cp.le)
  have factorLe : c ≤ l^k := by
    dsimp only [c,factor]
    nlinarith [mul_nonneg (pow_nonneg hl.le k) hl.le]
  have early (t : ℕ) (ht : t < T) : 2*δ < l^(t+k) := by
    have le := cut.trans (mul_le_mul factorLe
      (pow_le_pow_of_le_one hl.le (lh.trans hh).le (show t ≤ 2*T by omega))
      (pow_nonneg hl.le _) (pow_nonneg hl.le _))
    rw [pow_add]; linarith [hδ.1]
  have pack := product_packing hl lh hh bp base scales bandcut early A ok
  have levels : L δ ≤ (G*e)*J := by
    rw [Nat.mul_assoc]
    exact lg.trans (Nat.mul_le_mul_left G (scale_count e T he))
  calc
    _ ≤ (G*T)*((G*e)*J)^n := Nat.mul_le_mul m (Nat.pow_le_pow_left levels n)
    _ = G*(G*e)^n*(T*J^n) := by rw [mul_pow]; ring
    _ ≤ G*(G*e)^n*(4^n*Fintype.card S) := Nat.mul_le_mul_left _ pack
    _ = (G*(G*e*4)^n)*Fintype.card S := by rw [mul_pow (G*e)]; ring
    _ ≤ C^(n+1)*Fintype.card S := by
      rw [pow_succ']
      apply Nat.mul_le_mul_right
      apply Nat.mul_le_mul (by dsimp [C]; nlinarith)
      exact Nat.pow_le_pow_left (by dsimp [C]; nlinarith) n

/-- Matching state counts with one constant per filter and a slack cutoff independent of N. -/
theorem product_law {l h : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1) {k : ℕ}
    (pk : Peak l h k) : ∃ (C : ℕ) (ε : ℝ), 0 < C ∧ 0 < ε ∧ ∀ δ ∈ Set.Ioc 0 ε,
      ∀ n : ℕ,
      (∃ (S : Type) (_ : Fintype S) (A : Joint (n+1) Unit S Bool ℝ),
        JointOK l h ((h^k-l^k)/2+δ) A ∧ Fintype.card S ≤ C^(n+1)*M δ*L δ^n) ∧
      (∀ (S : Type) [Fintype S] (A : Joint (n+1) Unit S Bool ℝ),
        JointOK l h ((h^k-l^k)/2+δ) A → M δ*L δ^n ≤ C^(n+1)*Fintype.card S) := by
  obtain ⟨u,up⟩ := product_upper hl lh hh pk
  obtain ⟨d,ε,pos,low⟩ := product_lower hl lh hh k
  refine ⟨max u d+1,ε,Nat.succ_pos _,pos,?_⟩
  intro δ hδ n
  constructor
  · obtain ⟨S,ft,A,ok,size⟩ := up δ hδ.1 n
    exact ⟨S,ft,A,ok,size.trans (by gcongr; omega)⟩
  · intro S ft A ok
    exact (low δ hδ n S A ok).trans (by gcongr; omega)

#print axioms share_safe
#print axioms product_upper
#print axioms pump
#print axioms marked_deficit
#print axioms bands_disjoint
#print axioms phase_average
#print axioms product_packing
#print axioms product_lower
#print axioms product_law

/-! ## The least integer checkpoint size in bits -/

def Achievable (N : ℕ) (l h e : ℝ) (K : ℕ) :=
  ∃ A : Joint N Unit (Fin K) Bool ℝ, JointOK l h e A

noncomputable def logBits (K : ℕ) := Real.log K / Real.log 2

private theorem logBits_mul {a b : ℕ} (ha : 0 < a) (hb : 0 < b) :
    logBits (a*b)=logBits a+logBits b := by
  simp only [logBits,Nat.cast_mul,Real.log_mul (Nat.cast_ne_zero.mpr ha.ne')
    (Nat.cast_ne_zero.mpr hb.ne'),add_div]

private theorem logBits_pow (a n : ℕ) : logBits (a^n)=n*logBits a := by
  simp only [logBits,Nat.cast_pow,Real.log_pow,mul_div_assoc]

private theorem logBits_mono {a b : ℕ} (ha : 0 < a) (ab : a ≤ b) : logBits a ≤ logBits b :=
  div_le_div_of_nonneg_right (Real.log_le_log (by exact_mod_cast ha) (by exact_mod_cast ab))
    (Real.log_nonneg (by norm_num))

private theorem rounding {K : ℕ} (hk : 0 < K) :
    logBits K ≤ Nat.clog 2 K ∧ (Nat.clog 2 K : ℝ) < logBits K+1 := by
  have two : logBits 2=1 := by
    dsimp [logBits]; norm_num [ne_of_gt (Real.log_pos (by norm_num : (1:ℝ)<2))]
  have lo := logBits_mono hk (Nat.le_pow_clog (by decide : 1 < 2) K)
  rw [logBits_pow,two,mul_one] at lo
  refine ⟨lo,?_⟩
  by_cases small : K=1
  · simp [small,logBits]
  · have big : 1 < K := by omega
    have pred := Nat.pow_pred_clog_lt_self 2 big
    have lt : logBits (2^(Nat.clog 2 K).pred) < logBits K :=
      div_lt_div_of_pos_right (Real.log_lt_log (by exact_mod_cast Nat.two_pow_pos _)
        (by exact_mod_cast pred)) (Real.log_pos (by norm_num))
    rw [logBits_pow,two,mul_one] at lt
    have plus := Nat.succ_pred_eq_of_pos (Nat.clog_pos (by decide : 1<2) big)
    have eq : ((Nat.clog 2 K).pred:ℝ)+1=(Nat.clog 2 K:ℝ) := by exact_mod_cast plus
    linarith

/-- The optimal integer bit count, including rounding. Here N = n+1. -/
theorem optimal_bits {l h : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1) {k : ℕ} (pk : Peak l h k) :
    ∃ (C : ℕ) (ε : ℝ), 0 < C ∧ 0 < ε ∧ ∀ δ ∈ Set.Ioc 0 ε, ∀ n : ℕ, ∃ K : ℕ,
      IsLeast {j | Achievable (n+1) l h ((h^k-l^k)/2+δ) j} K ∧
      |(Nat.clog 2 K : ℝ) - (logBits (M δ)+n*logBits (L δ))| ≤ (n+1)*logBits C+1 := by
  classical
  obtain ⟨C,ε,cp,pos,law⟩ := product_law hl lh hh pk
  refine ⟨C,ε,cp,pos,?_⟩
  intro δ hd n
  obtain ⟨⟨S,ft,A,ok,sz⟩,lower⟩ := law δ hd n
  let e := (h^k-l^k)/2+δ
  have witness : Achievable (n+1) l h e (Fintype.card S) := by
    refine ⟨relabel A (Fintype.equivFin S),?_⟩
    intro w a i
    rw [relabel_output]; exact ok w a i
  have ex : ∃ j, Achievable (n+1) l h e j := ⟨_,witness⟩
  let K := Nat.find ex
  have least : IsLeast {j | Achievable (n+1) l h e j} K :=
    ⟨Nat.find_spec ex,fun _ h => Nat.find_min' ex h⟩
  obtain ⟨B,valid⟩ := least.1
  have kp : 0 < K := Nat.zero_lt_of_lt B.start.isLt
  have lo := lower _ B valid
  rw [Fintype.card_fin] at lo
  have hi := (least.2 witness).trans sz
  have mp := M_pos δ
  have lp : 0 < L δ := Nat.succ_pos _
  have low := logBits_mono (Nat.mul_pos mp (Nat.pow_pos lp)) lo
  have high := logBits_mono kp hi
  rw [logBits_mul mp (Nat.pow_pos lp),logBits_pow,logBits_mul (Nat.pow_pos cp) kp,logBits_pow] at low
  rw [logBits_mul (Nat.mul_pos (Nat.pow_pos cp) mp) (Nat.pow_pos lp),
    logBits_mul (Nat.pow_pos cp) mp,logBits_pow,logBits_pow] at high
  simp only [Nat.cast_add,Nat.cast_one] at low high
  obtain ⟨roundLo,roundHi⟩ := rounding kp
  exact ⟨K,least,abs_le.mpr ⟨by linarith,by linarith⟩⟩

#print axioms optimal_bits

end RCProduct
