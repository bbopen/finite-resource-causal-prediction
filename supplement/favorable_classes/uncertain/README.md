# A double-logarithmic memory law at an RC uncertainty floor

## Contract and theorem

A scalar state is updated by x' = a x + (1-a)u, starting at x = 0. The input u is either 0 or 1. The retention a is fixed for the entire sequence and belongs to a known interval [l,h] with 0 < l < h ≤ 1/2. The predictor sees the inputs as they arrive. It has no output measurements, history archive, or external clock. Its update and scalar decoder are deterministic and time independent. It must answer after every input for every admissible input sequence and every admissible retention. The cost B is the ceiling of log base two of the number of possible persistent labels. Fixed model information, program storage, decoder constants, output precision, and scratch arithmetic are separate resources.

Let Δ = h-l, ε₀ = Δ/2, and δ = ε-ε₀. Then ε₀ is the sharp uniform error floor, even for a predictor with access to the entire input sequence. For fixed l and h and δ tending to zero through positive values, the optimal autonomous checkpoint satisfies

    B*(ε₀+δ) = log₂ log(1/δ) + O_{l,h}(1).

At ε = ε₀, a predictor with arbitrary finite persistent memory fails, even if supplied a public clock. Any tolerance below ε₀ is impossible with the stated observations.

## The uncertainty envelope

Write g_j(a) = (1-a)a^j. If the latest bit is 0, and the k newest bits are known, denote the other k-1 bits by v_j, aged 1 through k-1. The oldest unknown output is in [0,1]. For j ≥ 1, g_j increases on [l,h], since its derivative is a^{j-1}(j-(j+1)a) and h ≤ 1/2. Thus the output lies between

    L = Σ_{j=1}^{k-1} g_j(l) v_j,
    U = h^k + Σ_{j=1}^{k-1} g_j(h) v_j.

Both endpoints are sharp for an arbitrary entering output in [0,1]. If the newest bit is 1, complement all commands and the output, calculate these same endpoints, and reflect the interval to [1-U,1-L]. This is a valid enclosure for zero initialization in either case. Leading zeros can be prefixed indefinitely.

Let d_j = g_j(h)-g_j(l) > 0. Telescoping the sum of the geometric weights gives Σ_{j=1}^{k-1}d_j = Δ-h^k+l^k. Consequently the width, for either value of the current command, is exactly

    U-L = Δ + l^k - Σ_{1≤j<k, command at age j = current command} d_j.

The midpoint is accurate to half the width. As k increases through padded input history, the unknown-tail allowance l^k tends to zero. Equivalently, the enclosing intervals for a known history are nested with limiting width at most Δ. This proves uniform achievability of ε₀ with unrestricted history. The first input 1 produces 1-l and 1-h on two admissible devices. Their separation Δ proves the floor.

## Constructing a finite-state predictor

Choose a fixed integer j₀ ≥ 2 with (1-h)(h/l)^{j₀} ≥ 1. For every j ≥ j₀ we then have

    d_j = (1-h)h^j - (1-l)l^j ≥ l^{j+1}.

Choose a fixed J > j₀ such that l^J ≤ min_{1≤j<j₀} d_j. Finally choose the least integer M ≥ J with l^{M+1} ≤ 2δ. Here j₀ and J depend only on the parameter interval. M grows as log(1/δ).

Store the J newest bits and a capped run length. If the two latest bits agree, store the current run length, capped at M. If they differ, the current run has length one, so use the register to store the preceding run length, capped at M. The J-bit window tells the decoder which case holds. Start with a padded all-zero history and a saturated register. On a switch, transfer the current capped length into the preceding-length register. On repetition, increment the current length with saturation. At most 2^J(M+1) labels suffice and both branches update online.

The decoder uses the following rules, in order.

1. If the current command has an equal predecessor at an age j < j₀, enclose the output using the known J-bit window. The width is at most Δ since d_j ≥ l^J.
2. Otherwise the current command is the first in its run. If the stored preceding run length m < M, the suffix consists of the newest command, then m opposite bits, then an equal bit at age j = m+1 ≥ j₀. Set k = j+1. The width is at most Δ because d_j ≥ l^{j+1}.
3. A saturated preceding run gives the newest command and M opposite predecessors. The width is at most Δ+l^{M+1} ≤ Δ+2δ.

Midpoint decoding proves the upper bound. With a newest zero and an uncapped preceding run, the endpoints in rule 2 are l(1-l^m) and h(1-h^m)+h^{m+2}. In rule 3 they are l(1-l^M) and h. These formulas allow the actual predictive output to be computed from the stored label. Arbitrary precision in these public constants is a separate implementation cost. For a positive digital rounding budget one may allocate part of δ to the decoder and use the construction with the remaining slack.

## Exact comparison with the best fixed-length input history

For k ≥ 1, even an optimal decoder using the newest k commands has worst-case error exactly (Δ+l^k)/2, where worst case uses the supremum across finite horizons. The width identity above gives the upper bound. For the lower bound select the common suffix of k-1 ones followed by zero. Prepend equally long blocks of zeros on device l and ones on device h. The low-output is l-l^k. As the initial block length grows, the high-output tends to h. Thus the same suffix at the same clock time forces error at least (Δ+l^k)/2 in the supremum. A zero-length history has optimum error 1/2, since reachable outputs include zero and approach one. For ε₀+δ < 1/2 the optimal history length is precisely the least positive k satisfying l^k ≤ 2δ.

For l=1/4, h=1/3 and δ=2^(-p), the physical floor is 1/24. The following counts compare the best raw window with an arbitrary-state converse and the verified run-length encoder. The bounds in the last two columns can differ by a constant. At p=80 the explicit encoder cuts the persistent bits by five against an optimally decoded raw window at identical tolerance. This comparison counts post-update checkpoint storage at the same physical task and horizon.

| Slack exponent p | Best fixed window, bits | Necessary for every autonomous code, bits | Implemented encoder, bits |
|---|---:|---:|---:|
| 10 | 5 | 3 | 4 |
| 20 | 10 | 4 | 6 |
| 40 | 20 | 5 | 7 |
| 80 | 40 | 6 | 8 |
| 256 | 128 | 7 | 9 |
| 1024 | 512 | 9 | 11 |

A second interval yields a twofold reduction at a larger slack. With l=1/3, h=1/2, and δ=2^(-20), the tolerance is 1/12+2^(-20). The optimal raw window needs 12 bits. The verified autonomous encoder fits in six bits.

## A lower bound for every autonomous predictor

Write q_n for the persistent label after n consecutive ones from zero, including n = 0. If q_n = q_{n'} for n < n', repeated applications of the deterministic one-input transition produce the same state after n+t(n'-n) ones for every integer t ≥ 0. The prediction after a following zero must therefore be the same at every such revisit. On the l-device in the first experiment the output is l-l^{n+1}. On the h-device at later revisits the output tends to h. Thus one scalar prediction must cover a limiting separation of at least Δ+l^{n+1}. Necessarily l^{n+1} ≤ 2δ.

Consequently every n with l^{n+1} > 2δ needs a label distinct from all later ones. One additional label is needed for a later run. This is at least a constant times log(1/δ) distinct labels for sufficiently small δ. The constructive upper bound uses at most a constant times the same number. Taking the binary logarithm proves the displayed bit law with leading coefficient one. For δ = 0 pumping rules out every finite autonomous predictor.

## Even a free clock cannot attain the floor with finite memory

Fix a common readout time. Zero padding followed by n ones and a zero yields endpoint values l-l^{n+1} and h-h^{n+1}. A decoder meeting ε₀ on both devices must output a value in the necessary interval

    [(l+h)/2-h^{n+1}, (l+h)/2-l^{n+1}].

Select successively larger n so h^{n_next+1} < l^{n+1}. These intervals are pairwise disjoint. For any desired number of such histories, pick a large enough common readout time and pad every history to it. Two histories sharing a checkpoint would receive the same decoded value at the same time. Thus arbitrarily many labels are required. This clocked refinement concerns δ = 0. The double-logarithmic matching rate above uses autonomy.

## Verification and scope

The code in machine.py constructs all reachable labels, checks every decoder enclosure and transition against the case conditions used in the proof, and compares predictions with exact rational trajectories on finite input trees for three device retentions. It reports both the pumping lower bound and the bit count of the implemented reachable-state encoder. These two finite bit counts can differ by an additive constant. check_z3.py supplies independently executable symbolic obligations for the algebra of the envelopes and bounds. The unbounded theorem also uses the explicit induction, deterministic-state pumping, and limiting arguments given above. The physical contract treats retention as fixed, and excludes output feedback and parameter drift.
