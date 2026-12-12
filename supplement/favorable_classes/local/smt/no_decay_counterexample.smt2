; The identity update preserves an old forcing perturbation indefinitely.
(set-logic QF_LRA)
(declare-const before Real) (declare-const after Real)
(assert (= before 1)) (assert (= after before)) (assert (> after (/ 1 100)))
(check-sat)
