; An unbounded family of irregular binary causal DAGs (trees by unfolding).
; Each node can be a source, 1/4 + 1/4 positive diffusion, or a signed
; 1/8 and -3/8 weighted update. Arbitrary bounded local defects at every node.
(set-logic HORN)
(declare-rel R (Real Real))
(declare-rel bad ())
(declare-var x Real) (declare-var y Real)
(declare-var a Real) (declare-var b Real)
(declare-var d Real) (declare-var h Real)
(rule (=> (and (>= a 0) (<= (- a) x) (<= x a)) (R x a)))
(rule (=> (and (R x a) (R y b) (>= h 0) (<= (- h) d) (<= d h))
          (R (+ (/ x 4) (/ y 4) d) (+ (/ a 4) (/ b 4) h))))
(rule (=> (and (R x a) (R y b) (>= h 0) (<= (- h) d) (<= d h))
          (R (+ (/ x 8) (- (/ (* 3 y) 8)) d) (+ (/ a 8) (/ (* 3 b) 8) h))))
(rule (=> (and (R x a) (R y b)) (R (+ x y) (+ a b))))
(rule (=> (R x a) (R (- x) a)))
(rule (=> (and (R x a) (> x a)) bad))
(rule (=> (and (R x a) (< x (- a))) bad))
(query bad)
