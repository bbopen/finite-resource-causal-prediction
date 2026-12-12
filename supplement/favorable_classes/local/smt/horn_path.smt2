; Arbitrary depth. gap is the output difference in two ordered worlds.
; path is a lower bound carried along one dependency. Branches alternate
; the local coefficient. Other positive paths may contribute arbitrarily.
(set-logic HORN)
(declare-rel W (Real Real))
(declare-rel bad ())
(declare-var gap Real) (declare-var path Real) (declare-var other Real)
(rule (W 2 2))
(rule (=> (and (W gap path) (>= other 0))
          (W (+ (/ gap 16) other) (/ path 16))))
(rule (=> (and (W gap path) (>= other 0))
          (W (+ (/ gap 8) other) (/ path 8))))
(rule (=> (and (W gap path) (< gap path)) bad))
(query bad)
