; P = (1/4) [[1,1],[1,-1]]. Starting input at coordinate 2 has
; two size-1/16 paths into coordinate 1 at lag two. They cancel exactly.
(set-logic QF_LRA)
(declare-const x0 Real) (declare-const x1 Real)
(assert (= x0 (/ 1 4))) (assert (= x1 (- (/ 1 4))))
(assert (= (+ (/ x0 4) (/ x1 4)) 0))
(assert (> (+ (/ x0 4) (- (/ x1 4))) 0))
(check-sat)
