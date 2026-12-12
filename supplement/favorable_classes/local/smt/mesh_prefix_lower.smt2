(set-logic QF_NRA)
; q is captured fraction of sites (0..1). Late mass ratio C is uniform
; bound on N times the pointwise late kernel. Every tested q is symbolic.
(declare-const eps Real) (declare-const frac Real) (declare-const C Real)
(declare-const captured Real)
(assert (and (< 0 eps 1) (<= 0 frac 1) (>= C 1) (>= captured (- 1 eps))
             (<= captured (+ (/ (- 1 eps) 2) (* (/ (+ 1 eps) 2) C frac)))))
(assert (< (* (+ 1 eps) C frac) (- 1 eps)))
(check-sat)
