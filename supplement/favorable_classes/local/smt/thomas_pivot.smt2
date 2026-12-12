(set-logic QF_NRA)
; Magnitudes of off-diagonal nonpositive entries. r is strictly positive
; diagonal dominance margin. Every new pivot retains at least r+upper.
(declare-const r Real) (declare-const prev_p Real) (declare-const prev_u Real)
(declare-const lower Real) (declare-const diag Real) (declare-const upper Real)
(declare-const newp Real)
(assert (and (> r 0) (>= prev_u 0) (>= prev_p (+ prev_u r))
             (>= lower 0) (>= upper 0) (>= diag (+ r lower upper))
             (= (* newp prev_p) (- (* diag prev_p) (* lower prev_u)))))
(assert (< newp (+ r upper)))
(check-sat)
