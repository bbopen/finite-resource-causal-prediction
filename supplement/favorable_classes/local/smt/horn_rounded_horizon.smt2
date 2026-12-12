; e is current state error, a is the remaining old-history radius, and R is
; the reserved roundoff budget. Arbitrary-length evolution and arbitrary
; bounded rounding perturbations. Compare against a+R at all depths.
(set-logic HORN)
(declare-rel dyn (Real Real Real))
(declare-rel bad ())
(declare-var e Real) (declare-var a Real) (declare-var R Real) (declare-var f Real)
(rule (=> (and (>= a 0) (>= R 0) (<= (- a) e) (<= e a)) (dyn e a R)))
(rule (=> (and (dyn e a R) (<= (- (/ R 2)) f) (<= f (/ R 2)))
          (dyn (+ (/ e 2) f) (/ a 2) R)))
(rule (=> (and (dyn e a R) (<= (- (/ (* 3 R) 4)) f) (<= f (/ (* 3 R) 4)))
          (dyn (+ (- (/ e 4)) f) (/ a 4) R)))
(rule (=> (and (dyn e a R) (> e (+ a R))) bad))
(rule (=> (and (dyn e a R) (< e (- (+ a R)))) bad))
(query bad)
