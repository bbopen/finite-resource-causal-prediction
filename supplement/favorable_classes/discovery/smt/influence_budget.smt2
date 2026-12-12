(set-logic QF_NRA)
(declare-const L Real) (declare-const V Real) (declare-const m Real)
(declare-const a Real) (declare-const e Real)
(assert (and (<= 0 L V 1) (<= V (+ L m)) (<= 0 a 1)))
; a = 1-1/K. The computed upper error is always within a*m of the optimum.
(assert (or (< (- 1 (* a L)) (- 1 (* a V)))
            (> (- (- 1 (* a L)) (- 1 (* a V))) (* a m))))
(check-sat)
