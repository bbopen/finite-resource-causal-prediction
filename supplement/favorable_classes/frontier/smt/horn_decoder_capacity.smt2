(set-logic HORN)
(declare-rel ranked (Int Int Int))
(declare-rel violation ())
(declare-var k Int)
(declare-var j Int)
(declare-var a Int)
(declare-var b Int)
; A ranked prefix of disjoint increasing required-center intervals. The
; initial rank a can be any codebook index, with arbitrary symbolic K>=1.
(rule (=> (and (> k 0) (<= 0 a) (< a k)) (ranked k 0 a)))
(rule (=> (and (ranked k j a) (< a b) (< b k)) (ranked k (+ j 1) b)))
(rule (=> (and (ranked k j a) (>= j k)) violation))
(query violation)
