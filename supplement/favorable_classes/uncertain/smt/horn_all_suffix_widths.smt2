; Reach(p,q,D,W): l^k,h^k,total matches,W, for l=1/4,h=1/2.
; Each recursive rule appends one OLDER symbol after normalizing latest to zero.
(set-logic HORN)
(declare-rel R (Real Real Real Real)) (declare-rel bad ())
(declare-var p Real) (declare-var q Real) (declare-var D Real) (declare-var W Real)
(rule (R (/ 1 4) (/ 1 2) 0 (/ 1 2)))
(rule (=> (R p q D W) (R (/ p 4) (/ q 2) D (- W (/ (* 3 p) 4)))))
(rule (=> (R p q D W) (R (/ p 4) (/ q 2)
       (+ D (- (/ q 2) (/ (* 3 p) 4))) (- W (/ q 2)))))
(rule (=> (and (R p q D W) (distinct W (- (+ (/ 1 4) p) D))) bad))
(query bad)
