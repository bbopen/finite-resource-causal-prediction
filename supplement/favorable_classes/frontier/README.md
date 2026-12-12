# Exact recovery with bounded sensor errors, sensing costs and a finite message

A terminal scalar prediction is required once. An encoder can read selected physical inputs, then transmit one of K labels. The decoder receives only the label and the public model. The worst-case measurement cost must stay within C on every transcript. This model accounts for what was observed and what survives the encoder/decoder boundary. An algorithm that must update the same label after each future input is a distinct specification.

## The scalar theorem

Let the prediction target be y = y₀ + Σᵢ aᵢ xᵢ + w, with independently variable xᵢ ∈ [−rᵢ,rᵢ] and |w| ≤ Δ. The admissible set is the full Cartesian product, including the output discrepancy. The coefficients, finite collection of coordinates, positive action costs, calibration bounds and offset y₀ are known. A read of sensor level j on coordinate i returns any real value z with |z−xᵢ| ≤ ηᵢⱼ. Errors on repeated reads can be arbitrarily dependent subject to those bounds. This is a deterministic worst-case criterion. Affine input intervals are included by transferring their centers to y₀.

For a chosen plan A, let hᵢ be the smaller of rᵢ and the smallest noise radius of any read of coordinate i, with hᵢ=rᵢ if unread. Define

    W = Σᵢ |aᵢ|rᵢ
    V(A) = Σᵢ |aᵢ|(rᵢ−hᵢ)
    V_C = max { V(A) : total cost(A) ≤ C }.

Then, for each positive integer K, the exact minimax absolute error is

    E*(C,K) = Δ + W − V_C + V_C/K.

Arbitrary adaptive coordinate choices, repeated measurements, stopping decisions, computations and nonlinear finite encodings are allowed. The proof assumes no external channel from encoder to decoder via selected coordinates, timing, acquisition count or side information. Intermediate arithmetic and observations are exact in this model. Label count K is the full decoder alphabet. Setting K=2ᴮ gives the fixed-width bit budget. Under perfect unit-price sensors, equal prior half-widths, and Δ=0, this specializes to D_q+(W−D_q)/K from the earlier study.

### Achievability

Execute a fixed maximizing plan. Use the finest reading z for each inspected coordinate, clipped to [−(rᵢ−hᵢ),rᵢ−hᵢ]. Use zero on an unseen coordinate or when hᵢ=rᵢ. Call the result cᵢ. For every allowed real reading and underlying xᵢ, |xᵢ−cᵢ|≤hᵢ. When z is clipped above, for example, xᵢ≤rᵢ implies xᵢ−cᵢ≤hᵢ, while xᵢ≥z−hᵢ≥cᵢ−hᵢ whenever the sensor is informative. The lower endpoint is symmetric. Empty and uninformative reads are covered by |xᵢ|≤rᵢ.

The value c=Σᵢ aᵢcᵢ lies in [−V_C,V_C], and |y−y₀−c|≤Δ+W−V_C. Partition that interval into K equal bins, using their midpoints as reconstruction centers. This gives the stated error, including equality at the endpoints. When V_C=0 one reconstruction center suffices.

### Converse for adaptive multilevel measurements

Fix t∈[−1,1]. Whenever the algorithm requests precision η on coordinate i, answer

    zᵢ(η,t) = sign(aᵢ) t (rᵢ−h),       h = min(η,rᵢ).

Use sign(0)=1. The possible true xᵢ values include every point of [zᵢ−h,zᵢ+h]. That interval is within the prior; when η>rᵢ it is the entire prior. As the chosen precision improves, these intervals nest, because the center moves by at most the decrease in the radius. Every adaptive path has a consistent completion. Repeated measurements cannot eliminate the finest of these witness intervals.

Let V be the recovered weight along the resulting transcript. By the pathwise budget, V≤V_C, even if the actions on different transcripts differ. The possible true outputs include the interval centered at y₀+tV with radius Δ+W−V: independent coordinate extrema and disturbance endpoints attain both ends and continuous inputs fill the interval. It contains the common interval centered at y₀+tV_C with radius R=Δ+W−V_C because |t|(V_C−V)≤V_C−V.

For any proposed error ε to be valid on that transcript, its reconstruction must therefore lie within ε−R of y₀+tV_C. If V_C=0 the two endpoint worlds already force ε≥R. Otherwise, take K+1 test values tⱼ=−1+2j/K, j=0,…,K. At ε<R+V_C/K, the allowed reconstruction intervals for adjacent tⱼ are disjoint, even when all future measurements depend on prior replies. K labels cannot distinguish K+1 histories requiring disjoint answers. Thus ε≥R+V_C/K. This finite witness bypasses any assumption about regularity, continuity or measurability of the policy.

The proof extends to countably many coordinates when Σᵢ|aᵢ|rᵢ<∞ and finite plans attain V_C. Absolute convergence justifies summing the independent endpoint completions. When only a supremum exists, the same expression is the infimum of achievable errors; equality may require an unattainable plan.

### Cost of finding a plan

For equal-cost single-level sensors, sort by |aᵢ|(rᵢ−min(rᵢ,ηᵢ)); selecting the q largest is optimal. Comparison sorting costs O(n log n), or linear-time selection obtains a cutoff and a maximizing set. Significance order can be known from the model; the exponential kernel below gives this directly. General positive integer prices are a multiple-choice knapsack over the levels on each coordinate. A single finest level per coordinate suffices in an optimal fixed plan. Integer-budget dynamic programming takes O(C Σᵢ mᵢ) value comparisons and additions with mᵢ candidate levels (plus the no-read choice), using O(C) value memory with rolling rows. Reconstructing the selected levels requires backpointers, recomputation, or path storage. The example code keeps explicit paths for clarity.

The cost of optimal plan selection is a genuine limitation. With one perfect sensor per coordinate, rᵢ=1, arbitrary positive profit aᵢ and integer price, deciding whether E*(C,K) ≤ Δ+W−(1−1/K)P for any fixed K≥2 is exactly the 0–1 knapsack decision at profit P. The reduction identifies the weak NP-hardness of the general selection problem. Special equal-cost or geometrically ordered tasks avoid that search. A feasible plan supplies a valid upper error directly. Any certified upper bound on the maximum recoverable weight supplies a lower error bound. An independent matching pair certifies optimality.

## Several disjoint physical observations using one shared message

Suppose outputs j depend on disjoint independent coordinate blocks, have independent additive disturbances and separate per-block acquisition budgets Cⱼ on every path. Adaptive reads can interleave between blocks. The decoder must report every output with respective tolerance εⱼ after receiving one common label. Write Vⱼ for that block's V_C and Rⱼ=Δⱼ+Wⱼ−Vⱼ. For εⱼ>Rⱼ set

    nⱼ = max(1, ceil(Vⱼ/(εⱼ−Rⱼ))).

If εⱼ<Rⱼ, the task is impossible. If εⱼ=Rⱼ, take nⱼ=1 for Vⱼ=0 and nⱼ=∞ otherwise. For all feasible finite cases the exact minimum alphabet size and fixed-width storage are

    K_min = ∏ⱼ nⱼ,         B_min = ceil(log₂ K_min).

Independent bins give the upper bound. For the converse choose nⱼ witness centers evenly spaced from −Vⱼ to Vⱼ whenever nⱼ≥2. The spacing 2Vⱼ/(nⱼ−1) is strictly greater than 2(εⱼ−Rⱼ). For nⱼ=1 choose one center. For each Cartesian grid point, answer queries in each block according to its own tⱼ. The transcript's completion set includes the entire common product box with radii Rⱼ by block independence, regardless of interleaving. Two different grid points require disjoint decoder choices in at least one output coordinate. Thus each grid point needs a distinct label. At zero extra margin and positive Vⱼ one may take arbitrarily many distinct centers. A single common fixed-width packing can save bits relative to independently byte- or bit-aligning each output.

Example: output 1 has two independent unit-range coordinates with gains 3 and 1; output 2 has two more with gains 5 and 1. Both outputs get one perfect coordinate read and tolerance 2. The recoverable weights are 3 and 5 and each irreducible radius is 1. Exactly 15 shared labels suffice and are necessary, using 4 bits. Separate fixed-width messages would use 2+3=5 bits. Z3 verifies directly that no single decoded vector can serve two distinct points of the 3×5 witness grid. Overlapping observables, correlated physical worlds and freely pooled sensing budgets require a different analysis.

## Geometric weights

Consider the recurrence xₜ₊₁=λxₜ+(1−λ)uₜ with 0<λ<1. In its infinite-past bounded solution, input of age j has coefficient (1−λ)λʲ. Assume |u|≤1 independently by time, each retrospective forcing reading is within η∈[0,1] of the true input, and the target includes an independent final output discrepancy of radius Δ. Then q reads select the q most recent inputs. For a one-time report,

    E*(q,K) = Δ + η + (1−η)/K + (1−η)(1−1/K) λ^q.

For a fixed finite K, the limiting floor is F₀=Δ+η+(1−η)/K. When K>1 and η<1, no finite q can reach ε≤F₀. If ε≥F₀+(1−η)(1−1/K), then zero reads suffice. In the remaining case

    q_min = ceil[ log((1−η)(1−1/K)/(ε−F₀)) / log(1/λ) ].

For ε=.02, λ=3/4, η=.01, Δ=.005, 6 or 7 bits are impossible. At 8, 9, 10, 12 and 16 bits the exact read minima are 24, 21, 20, 19 and 19, respectively. examples.json gives the exact floor and the errors immediately above and below each feasible read-count threshold. q measures retrospective input acquisitions for one output. A system that already maintains a streaming state has a different access model. Correlated input signals, uncertainty about λ and nonadditive model-form discrepancy require further proof.

## Scope of mechanization and reproduction

Run from this directory:

    python3 frontier.py
    python3 runner.py

The first command rebuilds the arithmetic and policy SMT-LIB files and exact examples. The two handwritten horn_*.smt2 files are retained. The second invokes native Z3 through ctypes, including Z3's fixed-point interface for the Horn systems. It records solver version, every result and the inductive answer for both Horn checks in z3_results.json.

* Z3 4.13.3.0 gave 14 UNSAT and 2 SAT. The Horn checks establish error accumulation for arbitrarily many correct local contributions, and the impossibility of K+1 strictly increasing decoder ranks below K for arbitrary symbolic positive K.
* Two solver queries encode entire deterministic decision trees on K+1 adversarial transcripts, using arbitrarily chosen real-valued decoder centers. The tree can stop early, repeat reads, choose different levels and condition future reads on earlier outcomes. One problem permits 161 distinct action/observation histories and the other 61. The lower query is UNSAT for ε strictly below 83/24 or 53/16, respectively. At equality the corresponding finite-witness queries are SAT. The upper proof above covers every admissible reading and continuous physical input, including inputs outside those finite witness suites.
* Independent algebraic checks cover clipping with overlarge noise, nested observations, full transcript inclusion, separation, joint quantization and vector packing. Two UNSAT boundary examples show that a binary support permits exact one-bit scalar reconstruction, and that a perfectly correlated continuous pair x₁=x₂ permits error 1/2 with one coordinate read and four labels for x₁+x₂. Incorrectly treating the latter as two independent coordinates would predict 5/4.
* The arbitrary-policy mapping, Cartesian modeling assumptions, optimization reduction and assembly of these obligations into the full general theorem are proved in the text. These results are not presented as a full Lean formalization.

The terminal minimax model belongs to the tradition of worst-case optimal recovery. Bakhvalov's 1971 paper on optimality of linear methods on convex classes and Ettehad & Foucart's 2021 paper on optimal recovery with observation errors are relevant context; this note establishes no literature priority. https://doi.org/10.1016/0041-5553(71)90017-6 and https://doi.org/10.1137/20M1328476
