# A screened-network theorem for a four-bit stored factor

## General spectral and observable certificate

For a real SPD matrix A and a proposed square factor G, form H=G A Gᵀ. If the maximum absolute row sum of I−H is bounded by delta<1, symmetry gives spectrum(H) in [1−delta,1+delta]. H is invertible and therefore so is G. The SPD-preconditioned spectrum of M=GᵀG equals the spectrum of H (similarity after the square root or polar decomposition). Consequently its 2-norm spectral condition number is at most (1+delta)/(1−delta). The row test is sufficient. Its failure need not imply divergence of an actual solver.

For linear observable y=cᵀx and residual r=b−A xhat, an optional approximate adjoint z leaves s=c−A z. From A⁻¹=Gᵀ H⁻¹ G we have exactly y−cᵀxhat−zᵀr=sᵀA⁻¹r, hence

    |y−cᵀxhat−zᵀr| ≤ ||Gs||₂ ||Gr||₂ /(1−delta).

This certifies a numerical output for the stated A and b. Model discrepancy, measurement uncertainty, and rounding in residual/inner-product evaluation need their own justified error budgets.

## A uniform heterogeneous chain, with the factor actually quantized

For a finite open chain let A have unit diagonal and off-diagonal entries −b_i between sites i−1 and i, where 3/16 ≤ b_i ≤ 5/16. Missing edges are zero. This is a positive grounded chain because every row has at least 1−2(5/16)=3/8 excess diagonal. Define G with unit diagonal and one subdiagonal g_i=round(16 b_i)/16. The off-diagonal code is 3, 4 or 5 and fits signed INT4 with one shared scale. Thus |g_i−b_i| ≤ 1/32 and g_i ≤ 5/16. No additional inverse coefficient is needed beyond the generated pattern, codes and scale.

Direct multiplication gives H_ii=1+g_i²−2g_i b_i, H_(i,i−1)=g_i−b_i−g_i g_(i−1)b_(i−1), and H_(i,i−2)=−g_i b_(i−1). H is symmetric and all other entries vanish. Missing-edge contributions vanish, and missing g_i,b_i are jointly zero. The three entrywise bounds around the identity are (5/16)², 1/32+(5/16)³ and (5/16)², respectively. In particular 0≤2g_i b_i−g_i²=b_i²−(g_i−b_i)²≤b_i². Summing one diagonal, two first-neighbor, and two second-neighbor bounds gives

    delta ≤ 853/2048,    kappa ≤ 2901/1195 < 2.428.

This holds for every length and every admissible edge assignment, with arbitrary tie selection between nearest allowable codes. The coefficient rule certifies an unseen chain by construction. For an arbitrary array with no such guarantee, its ranges or local residuals must be checked. With constant stencil width this costs O(N) for a full global audit.

Writing R=I−H gives A⁻¹=Gᵀ Σ_{j≥0} R^j G. Its k-term output truncation has max-norm error at most (21/16)² delta^k ||b||∞/(1−delta), using the maximal absolute row sums of G and its transpose. Only right-hand-side entries at distance at most 2k+2 can enter one reported coordinate. Precomputing this row's local weights costs O(k²) elementary stencil operations in 1D and then O(k) terms per new right-hand side, or one may use the one-off local tridiagonal solve in ../local/. The lower bound for any deterministic local scalar algorithm on the same chain comes from the original positive walk in A⁻¹=(I−(I−A))⁻¹. The shortest path to a loading r edges away has weight at least (3/16)^r, hence any such independent loading with this weight > epsilon must be read. The logarithmic input dependence in this class is sharp before boundary saturation. The unquantized chain is already uniformly well conditioned; its simple upper condition estimate is (1+5/8)/(1−5/8)=13/3. The improved uniform bound is a constant-factor spectral guarantee. No runtime ratio is inferred.

## Evidence and scope

Run python check.py with Python, SymPy and native Z3. Z3 checked four symbolic universal inequalities by refuting their negations, and produced an intended failure when the quantization constraint was removed. Exact rational matrix multiplication on 256 five-site chains independently verified all boundary cases in those examples; their maximum observed row norm was 725/2048. The arbitrary-length proof uses the band formulas and the symmetric spectral theorem. This deliberately simple diagonal-split factor illustrates a BitFSAI-style application. It does not analyze all factors produced by the upstream row projection, prove an AMG hierarchy theorem, or imply a GPU speedup. It represents screened conduction and passive conductance chains meeting the specified bounds.
