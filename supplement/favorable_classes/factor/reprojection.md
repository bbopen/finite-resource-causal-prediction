# The projected four-bit BitFSAI row on a screened chain

## Theorem

Let A be a symmetric open tridiagonal matrix of any size, with unit diagonal and entries −bᵢ on the edge between i−1 and i, where 3/16 ≤ bᵢ ≤ 5/16. Index rows from zero and put b₀ = 0. For each row i > 0 give the exact local energy projection a nonzero decoded direction on the single predecessor i−1. Row zero is the identity row. The projected factor G produces H = GAGᵀ with unit diagonal and

    ‖H−I‖∞ ≤ 25/88,      κ₂(H) ≤ 113/63.

The chain is positive definite by strict diagonal dominance. At every size the same spectral condition bound holds for the symmetrically preconditioned matrix with M = GᵀG, by polar decomposition.

## Projection and band formula

For a nonzero row code v the scalar Gram coefficient is v², the coupling to the diagonal direction is −bᵢv, and their quotient is p = −bᵢ/v. Subtracting p times the code direction in Cholesky coordinates leaves squared length 1−bᵢ². Normalization gives diagonal dᵢ = 1/√(1−bᵢ²) and scale −p dᵢ, so the realized predecessor coefficient is v(−p dᵢ) = dᵢ bᵢ. This explains exactly how the code's magnitude and sign cancel on a single-predecessor stencil. The finite-precision implementation can decline a projected row. Its stored coefficients can be certified by the tests below.

Multiplication gives Hᵢᵢ = dᵢ²(1−bᵢ²) = 1. The two possible lower off-diagonals, at valid indices, are

    H[i,i−1] = −dᵢ d[i−1] bᵢ b[i−1]²,
    H[i,i−2] = −dᵢ d[i−2] bᵢ b[i−1].

All other lower entries vanish by support. With β = 5/16, every dᵢ ≤ 1/√(1−β²). A row has at most two entries of each magnitude bound, so its absolute off-diagonal sum is at most 2(β³+β²)/(1−β²) = 25/88. Symmetry and Gershgorin give the condition estimate. An interior row with all relevant bᵢ = β attains this row-sum bound.

## Decoded coefficient error

Let Ĝ = G+E keep the same support and suppose the magnitude of each coefficient error is at most u times the magnitude of its exact coefficient. Both maximum absolute row and column sums of G are bounded by C = (1+β)/√(1−β²), with corresponding bounds uC for E. Expand ĜAĜᵀ−GAGᵀ into EAGᵀ+GAEᵀ+EAEᵀ. Submultiplicativity and ‖A‖∞ ≤ 1+2β give

    ‖ĜAĜᵀ−I‖∞ ≤ 25/88 + (2u+u²)(1+2β)(1+β)²/(1−β²).

At u = 2⁻²³ this bound is below 0.284092, giving a spectral condition bound below 1.793654 for every size. This is the stored-factor spectral bound. Rounding in a later floating-point solve or matrix-vector kernel requires its own error analysis.

A positive decoded value t satisfies the coefficient premise precisely when

    (1−u)² m² ≤ t²(1−bᵢ²) ≤ (1+u)² m²

for 0 ≤ u < 1, with m = 1 for the diagonal and m = bᵢ for the predecessor. These are rational tests on the exact binary encodings of the inputs and outputs. Unit energy alone permits a fallback row with bᵢ = 1/4, d = 1, and predecessor value zero, which violates the coefficient premise.

## Replay and implementation evidence

Run `python3 factor/reprojection.py` from the proof packet root. Nine exact-real Z3 obligations returned UNSAT for the negated projection, band, magnitude, row-radius, rational-audit and perturbation statements. One negative control returned SAT. With C++17 available the script also compiles the bundled MIT-licensed upstream projector, verifies its Git blob hash, and tests 513 rational edge values b = k/4096 for integers 768 ≤ k ≤ 1280, with 15 nonzero signed four-bit arguments apiece. The host routine accepted all 7,695 rows. Exact rational checks passed on all 23,085 tested outputs, covering each FP32 diagonal and two ways to multiply the stored FP32 scale by the code (exact product, or FP32-rounded product). These are discrete host test cases. The per-row rational test extends certification to any other stored chain satisfying it, independently of which setup produced the factor. In a stencil with multiple predecessor coefficients a single row scale generally leaves directional quantization error. [Pinned upstream projector](https://github.com/bbopen/bitfsai/blob/79832ee2aad58c37e5cf9ed5aa820c346a2b0d7e/reference/row_projection.hpp)
