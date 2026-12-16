"""Writes verification.nb (to open in Mathematica and evaluate cell by cell) and verification.wls
(the same input cells in one script, which prints every text cell followed by the result).

    python make_notebook.py
    wolframscript -file verification.wls > verification_output.txt

The notebook follows Appendix A of the paper subsection by subsection, and then the formulas of
Appendices C, D and G and of Secs. S1 and S2 of the Supplemental Material.  Style: one idea per
cell, every quantity a named variable, a text cell before each input cell that says what the
output should be.  The pass/fail list of all statements is separate (checks.nb, checks.wls).
"""
import io
import os

T, S, SS, I = "Text", "Section", "Subsection", "Input"
cells = [
("Title", "Trained classically, deployed on 100-qubit processors: the derivations step by step"),
(T, "This notebook repeats the derivations of the paper on examples small enough to print. It follows Appendix A "
    "subsection by subsection, then the formulas of Appendices C, D and G and of Secs. S1 and S2 of the Supplemental "
    "Material. Equation numbers are those of the paper."),
(T, "How to read it. Evaluate the cells in order, from the top (Evaluation > Evaluate Notebook takes about one minute). "
    "The text above each input cell says what the cell computes and what the output should be: a formula to compare "
    "with the paper, numbers quoted in the paper, or a difference that should be 0. Change the angles, the occupations "
    "or the seeds and evaluate again to see what depends on them. The running example of Appendix A is a chain of "
    "three qubits. The file checks.nb holds the list of all statements as pass/fail checks, including those of "
    "Secs. S4 and S5, which are not repeated here."),

# =============================================================================================== A 1
(S, "Appendix A. Derivation of the training formula"),
(SS, "A 1. Thermal state of independent qubits"),
(T, "One qubit with energies 0 (state 0) and en (state 1) at inverse temperature beta. The Boltzmann weight of state 1 "
    "relative to state 0."),
(I, "boltz = Exp[-beta en]"),
(T, "The occupation is the probability of state 1."),
(I, "qB = boltz/(1 + boltz)"),
(T, "The polarization r = 1 - 2 q equals Tanh[beta en/2], Eq. (A2). Should give 0."),
(I, "FullSimplify[(1 - 2 qB) - Tanh[beta en/2]]"),
(T, "Three qubits. The eight bitstrings, in the order of the matrix rows. Qubit 1 is the leftmost bit."),
(I, "bits = Tuples[{0, 1}, 3]"),
(T, "The thermal state is a product: bit j is 1 with probability q_j, independently. B_q(y) of Eq. (A1) for the eight "
    "strings y."),
(I, "qs = {q1, q2, q3};\nBq = Table[Product[qs[[j]]^bits[[y, j]] (1 - qs[[j]])^(1 - bits[[y, j]]), {j, 3}], {y, 8}]"),
(T, "It is normalized. Should give 1."),
(I, "Simplify[Total[Bq]]"),
(T, "The average of the sign (-1)^y_j over B_q is the polarization 1 - 2 q_j, Eq. (A2). Should give {0, 0, 0}."),
(I, "Simplify[Table[Sum[Bq[[y]] (-1)^bits[[y, j]], {y, 8}], {j, 3}] - (1 - 2 qs)]"),

# =============================================================================================== A 2
(SS, "A 2. Propagation of bit flips"),
(T, "Single-qubit matrices."),
(I, "had = {{1, 1}, {1, -1}}/Sqrt[2];\npx = {{0, 1}, {1, 0}};\npz = {{1, 0}, {0, -1}};\nid = IdentityMatrix[2];"),
(T, "Pauli operators on each of the three qubits."),
(I, "X1 = KroneckerProduct[px, id, id]; X2 = KroneckerProduct[id, px, id]; X3 = KroneckerProduct[id, id, px];\n"
    "Z1 = KroneckerProduct[pz, id, id]; Z2 = KroneckerProduct[id, pz, id]; Z3 = KroneckerProduct[id, id, pz];"),
(T, "The chain 1 - 2 - 3. The exponent of the diagonal part D of Eq. (1): two gates and three vertex phases. Its eight "
    "diagonal entries."),
(I, "gen = th12 Z1 . Z2 + th23 Z2 . Z3 + ph1 Z1 + ph2 Z2 + ph3 Z3;\nDiagonal[gen]"),
(T, "The circuit U = H D H of Eq. (1), with a Hadamard gate on every qubit."),
(I, "Dmat = DiagonalMatrix[Exp[I Diagonal[gen]]];\nHwall = KroneckerProduct[had, had, had];\nU = Hwall . Dmat . Hwall;"),
(T, "The Hadamard gate turns Z into X. Should give a zero matrix."),
(I, "had . pz . had - px"),
(T, "So U is the same product with X in place of Z, Eq. (A3). Build it that way."),
(I, "Ux = MatrixExp[I th12 X1 . X2] . MatrixExp[I th23 X2 . X3] . MatrixExp[I ph1 X1] . MatrixExp[I ph2 X2] . MatrixExp[I ph3 X3];"),
(T, "The two forms agree. Should give True."),
(I, "AllTrue[Flatten[Simplify[ExpToTrig[U - Ux]]], # === 0 &]"),
(T, "U commutes with a bit flip on any qubit. Should give True (qubit 2 shown; try X1 and X3)."),
(I, "AllTrue[Flatten[Simplify[ExpToTrig[U . X2 - X2 . U]]], # === 0 &]"),
(T, "A table of the XOR of two strings: entry (a, b) is the position of the string bits[[a]] XOR bits[[b]]."),
(I, "xorTable = Table[FromDigits[BitXor[bits[[a]], bits[[b]]], 2] + 1, {a, 8}, {b, 8}];\nxorTable // MatrixForm"),
(T, "The output distribution p0 of the all-zero input: squared moduli of the first column of U. The angles are real. "
    "Shown is the probability of the string 000; the other seven have the same structure."),
(I, "p0 = Simplify[ComplexExpand[U[[All, 1]] Conjugate[U[[All, 1]]]]];\np0[[1]]"),
(T, "It is normalized. Should give 1."),
(I, "Simplify[Total[p0]]"),
(T, "For input string y the probability of output x is p0 at x XOR y, which follows from Eq. (A4). Should give True."),
(I, "AllTrue[Flatten[Table[Simplify[ComplexExpand[U[[a, b]] Conjugate[U[[a, b]]]] - p0[[xorTable[[a, b]]]]], {a, 8}, {b, 8}]], # === 0 &]"),
(T, "The model distribution, Eq. (2): p0 with independent flips of the output bits."),
(I, "pq = Table[Sum[Bq[[y]] p0[[xorTable[[x, y]]]], {y, 8}], {x, 8}];"),
(T, "The same from the density matrix: the diagonal of U rho0 U^dagger with rho0 the thermal product state. Should give True."),
(I, "rho0 = DiagonalMatrix[Bq];\nAllTrue[Simplify[ComplexExpand[Diagonal[U . rho0 . ConjugateTranspose[U]]] - pq], # === 0 &]"),
(T, "Numbers from here on: all angles Pi/8, the target occupations qStar and a second point qOff of the cube, as in the "
    "examples of Appendix A 8 to A 10."),
(I, "num = {th12 -> Pi/8, th23 -> Pi/8, ph1 -> Pi/8, ph2 -> Pi/8, ph3 -> Pi/8};\nstar = {q1 -> 0.08, q2 -> 0.15, q3 -> 0.05};\noff = {q1 -> 0.20, q2 -> 0.31, q3 -> 0.11};\nqSt = qs /. star;\nqOff = qs /. off;"),
(T, "The numerical p0, the model as a function of q1, q2, q3, and the target distribution."),
(I, "p0n = N[p0 /. num];\npqn = Expand[pq /. num // N];\npStar = pqn /. star;"),
(T, "The eight strings with their probabilities: without flips (p0), at the target (pStar) and at qOff. The flips move "
    "probability from the likely strings to the others."),
(I, "TableForm[Transpose[{StringJoin /@ Map[ToString, bits, {2}], p0n, pStar, pqn /. off}], TableHeadings -> {None, {\"x\", \"p0\", \"target\", \"at qOff\"}}]"),
(T, "A sample of the model by the recipe below Eq. (2): draw z from p0, draw the hidden flips y from the coins, output "
    "z XOR y. The frequencies of 10^5 such samples, next to pStar."),
(I, "SeedRandom[10];\nzs = RandomChoice[p0n -> bits, 10^5];\nys = Transpose[Table[RandomChoice[{1 - qSt[[j]], qSt[[j]]} -> {0, 1}, 10^5], {j, 3}]];\nxs = BitXor[zs, ys];\nTableForm[Transpose[{N[Table[Count[xs, bits[[x]]], {x, 8}]/10^5], pStar}], TableHeadings -> {None, {\"frequency\", \"target\"}}]"),

# =============================================================================================== A 3
(SS, "A 3. Total variation distance"),
(T, "The definition, Eq. (A6): half the sum of the absolute differences of the probabilities."),
(I, "tv[p_, r_] := Total[Abs[p - r]]/2"),
(T, "The model at qOff, and the difference d(x) between target and model for the eight strings."),
(I, "pOff = pqn /. off;\nd = pStar - pOff"),
(T, "Both distributions sum to 1, so the positive differences and the negative differences have the same total size. "
    "Should give two equal numbers."),
(I, "{Total[Select[d, # > 0 &]], -Total[Select[d, # < 0 &]]}"),
(T, "Each of them is the distance, Eq. (A7). Compare with the definition. This is the value 0.101 of Appendix A 8."),
(I, "tv[pStar, pOff]"),
(T, "Second form, Eq. (A8): the largest difference of the probability of an event. An event is a set of strings; there "
    "are 2^8 = 256 of them for three bits. The gap of each event, and the largest gap minus the distance. Should give 0."),
(I, "events = Subsets[Range[8]];\ngaps = Table[Abs[Total[d[[A]]]], {A, events}];\nChop[Max[gaps] - tv[pStar, pOff]]"),
(T, "The event that reaches the maximum is the set of strings that are more likely under the target (first list), or its "
    "complement. The second list is the event found by the search."),
(I, "{Flatten[Position[d, _?Positive]], events[[First[Ordering[gaps, -1]]]]}"),
(T, "The largest difference for a single string is a different quantity and can be far smaller. A uniform distribution on "
    "the first four strings against a uniform one on the last four: a single string differs by 1/4, but the distance is 1."),
(I, "pa = {1, 1, 1, 1, 0, 0, 0, 0}/4;\npb = {0, 0, 0, 0, 1, 1, 1, 1}/4;\n{Max[Abs[pa - pb]], tv[pa, pb]}"),
(T, "Third form, Eq. (A9): half the largest difference of the average of a function with values between -1 and 1. The best "
    "function is the sign of d. Should give 0."),
(I, "Chop[Abs[Sign[d] . d]/2 - tv[pStar, pOff]]"),
(T, "Any other such function gives less. 1000 random functions: the largest value found, next to the distance."),
(I, "SeedRandom[2];\n{Max[Table[Abs[RandomReal[{-1, 1}, 8] . d]/2, {1000}]], tv[pStar, pOff]}"),
(T, "Direct minimization of the distance. The distance between target and model as a function of the three occupations "
    "needs all eight output probabilities; for n qubits, 2^n of them. It vanishes at the target. Should give 0."),
(I, "tvq = tv[pStar, pqn];\nChop[tvq /. star]"),
(T, "It cannot be estimated from few samples. 20 samples of the target against the target itself: the distance between the "
    "frequencies and the true distribution, averaged over 2000 repetitions. The paper quotes 0.22."),
(I, "SeedRandom[4];\nMean[Table[few = RandomChoice[pStar -> Range[8], 20]; tv[N[Table[Count[few, x], {x, 8}]/20], pStar], {2000}]]"),
(T, "It is not jointly convex. For a convex function the value at the midpoint of two points is at most the mean of the two "
    "values. 4000 random pairs of points of the cube: the fraction that violates this (the paper quotes a quarter), and "
    "the largest violation."),
(I, "SeedRandom[11];\nviol = Table[ra = RandomReal[{0, 1}, 3]; rb = RandomReal[{0, 1}, 3]; (tvq /. Thread[qs -> (ra + rb)/2]) - ((tvq /. Thread[qs -> ra]) + (tvq /. Thread[qs -> rb]))/2, {4000}];\n{N[Count[viol, v_ /; v > 10^-9]/Length[viol]], Max[viol]}"),

# =============================================================================================== A 4
(SS, "A 4. Contraction under channels"),
(T, "A channel is a matrix of non-negative entries whose columns sum to 1. A random channel on eight strings."),
(I, "SeedRandom[12];\nWrand = Transpose[Table[#/Total[#] &[RandomReal[{0, 1}, 8]], {8}]];\nTotal[Wrand]"),
(T, "Applied to the target and to the model at qOff, it brings them closer, Eq. (A10). Distance after the channel, "
    "distance before."),
(I, "{tv[Wrand . pStar, Wrand . pOff], tv[pStar, pOff]}"),
(T, "The first channel that we use is the circuit acting on the hidden flips, Eq. (A11): W[[x, y]] = p0 at x XOR y."),
(I, "W = Table[p0n[[xorTable[[x, y]]]], {x, 8}, {y, 8}];\nMatrixForm[Round[W, 0.001]]"),
(T, "Each column sums to 1, and W applied to the coins gives the model for every q. Should give {True, True}."),
(I, "{AllTrue[Total[W], Abs[# - 1] < 10^-12 &], AllTrue[Chop[Expand[W . Bq - pqn]], # === 0 &]}"),
(T, "The second channel is the measurement of one qubit: it keeps bit j and discards the others. For qubit 1 it is a matrix "
    "of two rows (outcome 0, outcome 1) and eight columns."),
(I, "keep1 = {1 - bits[[All, 1]], bits[[All, 1]]};\nMatrixForm[keep1]"),

# =============================================================================================== A 5
(SS, "A 5. Single-qubit tests"),
(T, "The probability that output bit j reads 1, for the model (three functions of q) and for the target."),
(I, "sModel = Chop[Table[Sum[pqn[[x]] bits[[x, j]], {x, 8}], {j, 3}]];\nsStar = sModel /. star;\n{sModel, sStar}"),
(T, "The event 'bit j reads 1'. Its gap at qOff for j = 1, 2, 3, and the distance. Each gap is below the distance, Eq. (A12)."),
(I, "{Abs[sStar - sModel] /. off, tvq /. off}"),
(T, "These gaps are three of the 256 gaps of A 3. The event 'bit 1 reads 1' is the set of strings 5 to 8. Should give 0."),
(I, "Chop[Abs[Total[d[[{5, 6, 7, 8}]]]] - (Abs[sStar - sModel] /. off)[[1]]]"),
(T, "The same number from the contraction under the measurement of qubit 1. Should give 0."),
(I, "Chop[tv[keep1 . pStar, keep1 . pOff] - (Abs[sStar - sModel] /. off)[[1]]]"),
(T, "The bound holds at random points of the cube. Should give True."),
(I, "SeedRandom[3];\nAllTrue[Table[rp = Thread[qs -> RandomReal[{0, 1}, 3]]; Max[Abs[sStar - sModel] /. rp] <= (tvq /. rp) + 10^-12, {2000}], TrueQ]"),

# =============================================================================================== A 6
(SS, "A 6. Single-qubit marginal and visibility"),
(T, "One qubit by hand first, U = Exp[I ph X]. Its output probabilities for the input 0."),
(I, "u1 = MatrixExp[I ph px] . {1, 0};\np01 = Simplify[ComplexExpand[u1 Conjugate[u1]]]"),
(T, "The average of the sign is Cos[2 ph]: the coefficient c of one qubit."),
(I, "Simplify[p01[[1]] - p01[[2]]]"),
(T, "A flip with probability q gives the outcome 1 with probability (1 - c (1 - 2 q))/2, Eq. (A13). Should give 0."),
(I, "Simplify[(p01[[2]] (1 - q) + p01[[1]] q) - (1 - Cos[2 ph] (1 - 2 q))/2]"),
(T, "Three qubits. The single-qubit averages of p0 with symbolic angles. Compare with Eq. (4): the vertex phase times the "
    "gates that touch the qubit. Qubit 2 has two gates."),
(I, "cvec = Table[Simplify[Sum[p0[[x]] (-1)^bits[[x, j]], {x, 8}]], {j, 3}]"),
(T, "The operator step behind it, Eq. (A14): U^dagger Z1 U equals Z1 times the doubled rotations that contain X1. Should give True."),
(I, "AllTrue[Flatten[Simplify[ExpToTrig[ComplexExpand[ConjugateTranspose[Ux] . Z1 . Ux] - Z1 . MatrixExp[2 I ph1 X1] . MatrixExp[2 I th12 X1 . X2]]]], # === 0 &]"),
(T, "The probability that output bit j reads 1, from the full symbolic model, minus Eq. (A13). Should give {0, 0, 0}: the "
    "marginal of bit j is linear in q_j and does not contain the other occupations."),
(I, "sSym = Table[Sum[pq[[x]] bits[[x, j]], {x, 8}], {j, 3}];\nSimplify[sSym - (1 - cvec (1 - 2 qs))/2]"),
(T, "The magnetization of output bit 1 as a quantum expectation value in the measured state. It is the coefficient times the "
    "polarization, m = c r."),
(I, "Simplify[ComplexExpand[Tr[U . rho0 . ConjugateTranspose[U] . Z1]]]"),
(T, "The coefficients at the numerical angles: the values (0.5, 0.354, 0.5) of Appendix A 8."),
(I, "cn = N[cvec /. num]"),
(T, "At the Clifford angle Pi/4 of a gate the coefficient vanishes, and the marginals of the two qubits of the gate are 1/2 for every "
    "occupation: the single-qubit statistics carry no information."),
(I, "Simplify[sSym[[{1, 2}]] /. th12 -> Pi/4]"),

# =============================================================================================== A 7
(SS, "A 7. Parity averages of any set of qubits"),
(T, "The seven non-empty sets of qubits."),
(I, "sets = Rest[Subsets[{1, 2, 3}]]"),
(T, "The parity of a set S on each of the eight strings: one row per set."),
(I, "chi = Table[(-1)^Total[bits[[x, S]]], {S, sets}, {x, 8}];\nMatrixForm[chi]"),
(T, "The coefficients c_S of the circuit: the parity averages of p0. The single-qubit ones are Eq. (4). The pair {1, 3} has a common neighbor, and its coefficient is not a single product (A 12)."),
(I, "cS = Simplify[chi . p0];\nsetNames = ToString /@ sets;\nTableForm[Transpose[{setNames, cS}]]"),
(T, "The parity averages m_S of the model, divided by c_S. Compare with Eq. (A16): the result is the product of the "
    "polarizations 1 - 2 q_j of the qubits in S, for every set."),
(I, "mS = chi . pq;\nTableForm[Transpose[{setNames, Factor[Simplify[mS/cS]]}]]"),
(T, "Numbers at the target. Temperature suppresses the averages of larger sets more: the factor is a product of more "
    "polarizations."),
(I, "TableForm[Transpose[{setNames, N[cS /. num], N[mS /. num /. star]}], TableHeadings -> {None, {\"S\", \"c_S\", \"m_S at target\"}}]"),
(T, "Parities as a basis. Together with the constant function they are orthogonal: the 8 x 8 matrix of their products."),
(I, "chiAll = Prepend[chi, ConstantArray[1, 8]];\nMatrixForm[chiAll . Transpose[chiAll]]"),
(T, "So a distribution is fixed by its parity averages. Rebuild the model from them, Eq. (A18). Should give True."),
(I, "AllTrue[Simplify[Transpose[chiAll] . (chiAll . pq)/8 - pq], # === 0 &]"),
(T, "Parities as tests, Eq. (A19): half the largest parity gap, the distance, half the root of the sum of the squared gaps. "
    "Between target and qOff the paper quotes 0.072, 0.101, 0.156."),
(I, "dm = chi . (pStar - pOff);\n{Max[Abs[dm]]/2, tv[pStar, pOff], Sqrt[Total[dm^2]]/2}"),
(T, "The example of two qubits with one gate and no vertex phases. Its output distribution on 00, 01, 10, 11."),
(I, "u2 = MatrixExp[I th KroneckerProduct[px, px]] . {1, 0, 0, 0};\np02 = Simplify[ComplexExpand[u2 Conjugate[u2]]]"),
(T, "The model with polarizations r1 and r2: its averages m_1, m_2, m_12."),
(I, "bits2 = Tuples[{0, 1}, 2];\nB2 = Table[Product[((1 - {r1, r2}[[j]])/2)^bits2[[y, j]] ((1 + {r1, r2}[[j]])/2)^(1 - bits2[[y, j]]), {j, 2}], {y, 4}];\npq2 = Table[Sum[B2[[y]] p02[[FromDigits[BitXor[bits2[[x]], bits2[[y]]], 2] + 1]], {y, 4}], {x, 4}];\nm2 = Simplify[{pq2 . (-1)^bits2[[All, 1]], pq2 . (-1)^bits2[[All, 2]], pq2 . (-1)^Total[bits2, {2}]}]"),
(T, "At the Clifford angle the distribution contains only the product r1 r2. The inputs (1/2, 1/2) and (1/3, 3/4) give the "
    "same four probabilities, and no number of samples separates them."),
(I, "{pq2 /. {th -> Pi/4, r1 -> 1/2, r2 -> 1/2}, pq2 /. {th -> Pi/4, r1 -> 1/3, r2 -> 3/4}}"),
(T, "Away from it, the ratio m_12/(m_1 m_2) does not contain the polarizations and returns the angle."),
(I, "Simplify[m2[[3]]/(m2[[1]] m2[[2]])]"),

# =============================================================================================== A 8
(SS, "A 8. Two-sided bound"),
(T, "Upper bound. Two coins with probabilities a and b of showing 1 are at the distance |a - b|. Should give 0."),
(I, "Simplify[tv[{1 - a, a}, {1 - b, b}] - Abs[a - b], Element[a | b, Reals]]"),
(T, "Change one coin of three: q1 becomes t1, the others stay. The distance of the two product distributions is |q1 - t1|. Should give 0."),
(I, "Bt1 = Bq /. q1 -> t1;\nFullSimplify[tv[Bq, Bt1] - Abs[q1 - t1], 0 < q1 < 1 && 0 < q2 < 1 && 0 < q3 < 1 && 0 < t1 < 1]"),
(T, "Change the coins one at a time, from qOff to the target: four product distributions, three steps."),
(I, "steps = {Bq /. Thread[qs -> qOff], Bq /. Thread[qs -> {qSt[[1]], qOff[[2]], qOff[[3]]}], Bq /. Thread[qs -> {qSt[[1]], qSt[[2]], qOff[[3]]}], Bq /. Thread[qs -> qSt]};"),
(T, "The distance of each step equals the change of that coin. Should give two equal lists."),
(I, "{Table[tv[steps[[k]], steps[[k + 1]]], {k, 3}], Abs[qOff - qSt]}"),
(T, "The chain of inequalities of A 8: distance of the models, distance of the coins [Eq. (A20), contraction under W], sum of "
    "the changes (triangle inequality). Increasing order expected."),
(I, "{tvq /. off, tv[steps[[1]], steps[[4]]], Total[Abs[qOff - qSt]]}"),
(T, "Both bounds together, Eq. (A22) [Eq. (6) of the main text]. The paper quotes 0.060 <= 0.101 <= 0.340."),
(I, "{Max[Abs[cn] Abs[qOff - qSt]], tvq /. off, Total[Abs[qOff - qSt]]}"),
(T, "The same at 2000 random points of the cube. Should give True."),
(I, "SeedRandom[6];\nAllTrue[Table[rv = RandomReal[{0, 1}, 3]; Max[Abs[cn] Abs[rv - qSt]] - 10^-12 <= (tvq /. Thread[qs -> rv]) <= Total[Abs[rv - qSt]] + 10^-12, {2000}], TrueQ]"),
(T, "The three quantities along the straight line from the target (u = 0) through qOff (u = 1): lower bound, distance, upper "
    "bound. All three vanish only at the target."),
(I, "line = Thread[qs -> qSt + u (qOff - qSt)];\nPlot[{Max[Abs[cn] Abs[qOff - qSt]] Abs[u], tvq /. line, Total[Abs[qOff - qSt]] Abs[u]}, {u, -0.4, 2}, PlotLegends -> {\"lower bound\", \"distance\", \"upper bound\"}, AxesLabel -> {\"u\", None}]"),
(T, "For one qubit the lower bound is an equality: the distance between the models with occupations q and t is |c| |q - t|. Should give 0."),
(I, "p1q = {p01[[1]] (1 - q) + p01[[2]] q, p01[[2]] (1 - q) + p01[[1]] q};\nSimplify[tv[p1q, p1q /. q -> t] - Abs[(q - t) Cos[2 ph]], Element[ph | q | t, Reals]]"),

# =============================================================================================== A 9
(SS, "A 9. Loss and its minimum"),
(T, "One term of the loss of Eq. (A23): the gap between the measured frequency st of the outcome 1 and the model frequency. "
    "c is the coefficient of the qubit, q its occupation."),
(I, "sOne = (1 - c (1 - 2 q))/2;\nabsOne = Abs[st - sOne]"),
(T, "The term vanishes where the model frequency equals the measured one. Solve for q, and write the frequency through the "
    "magnetization, st = (1 - mt)/2. The result is the training formula, Eq. (5)."),
(I, "solAbs = Solve[sOne == st, q];\nSimplify[q /. First[solAbs] /. st -> (1 - mt)/2]"),
(T, "A squared gap has its minimum at the same place: the formula does not depend on how the gap is measured."),
(I, "Simplify[Solve[D[(st - sOne)^2, q] == 0, q] /. st -> (1 - mt)/2]"),
(T, "The term as a function of q for c = 1/2 and three measured frequencies. Each curve is convex with one zero. For "
    "st = 0.2 the zero is outside the range, because the model only reaches frequencies between 1/4 and 3/4."),
(I, "Plot[Evaluate[Table[absOne /. {c -> 1/2, st -> v}, {v, {0.3, 0.45, 0.2}}]], {q, -0.2, 1}, PlotLegends -> {\"st = 0.3\", \"st = 0.45\", \"st = 0.2\"}, AxesLabel -> {\"q\", \"gap\"}]"),
(T, "Clipping. For st = 1/5 and c = 1/2 the formula gives a negative occupation."),
(I, "(1 - (1 - 2/5)/(1/2))/2"),
(T, "The minimum of the term over the allowed range 0 <= q <= 1 is at the end point 0, the clipped value."),
(I, "Minimize[{absOne /. {c -> 1/2, st -> 1/5}, 0 <= q <= 1}, q]"),
(T, "The loss against the distance, Eq. (A24), with exact frequencies: loss/n, distance, loss/c_min at qOff. The paper "
    "quotes 0.049 <= 0.101 <= 0.415."),
(I, "lossOff = Total[Abs[sStar - sModel]] /. off;\n{lossOff/3, tvq /. off, lossOff/Min[Abs[cn]]}"),
(T, "Statistical efficiency. The standard error of the closed formula for M = 2000 samples, from the variance of the "
    "magnetization (A 10). The paper quotes (0.020, 0.031, 0.020)."),
(I, "Ms = 2000;\nseClosed = Sqrt[(1 - (cn (1 - 2 qSt))^2)/(4 cn^2 Ms)]"),
(T, "The best possible standard error uses the full distribution. Its Fisher information matrix at the target: entry (j, k) is "
    "the sum over x of the product of the derivatives of p with respect to q_j and q_k, divided by p."),
(I, "fisher = Table[Sum[D[pqn[[x]], u] D[pqn[[x]], v]/pqn[[x]], {x, 8}], {u, qs}, {v, qs}];\nMatrixForm[fisher /. star]"),
(T, "The Cramer-Rao bound for M = 2000. The paper quotes (0.016, 0.025, 0.016): the closed formula has an error larger by "
    "about a quarter."),
(I, "seFull = Sqrt[Diagonal[Inverse[fisher /. star]]/Ms]"),
(T, "A simulation of both estimators. 300 datasets of 2000 samples; for each, the closed formula and the maximum of the full "
    "likelihood, which needs the frequency of each of the eight strings. The cell stores the 300 pairs of answers."),
(I, "SeedRandom[5];\nreps = Table[sm = RandomChoice[pStar -> bits, Ms]; qt = (1 - (1 - 2 N[Mean[sm]])/cn)/2; fr = N[Table[Count[sm, bits[[x]]], {x, 8}]/Ms]; {qt, qs /. Last[FindMinimum[{-fr . Log[pqn], 0 <= q1 <= 1 && 0 <= q2 <= 1 && 0 <= q3 <= 1}, Transpose[{qs, Clip[qt, {0.01, 0.99}]}]]]}, {300}];"),
(T, "Root-mean-square errors of the two estimators over the 300 datasets: closed formula (first row), full likelihood "
    "(second row). Compare with seClosed and seFull."),
(I, "{Sqrt[Mean[(# - qSt)^2 & /@ reps[[All, 1]]]], Sqrt[Mean[(# - qSt)^2 & /@ reps[[All, 2]]]]}"),
(T, "The average of the 300 closed-formula answers minus the target: no bias beyond noise."),
(I, "Mean[reps[[All, 1]]] - qSt"),
(T, "At high temperature the difference disappears. At q = 1/2 the Fisher information is diagonal with the entries 4 c_j^2, "
    "the inverse variance of the closed formula per sample. Here 4 c_j^2 is (1, 0.5, 1)."),
(I, "MatrixForm[Chop[fisher /. {q1 -> 0.5, q2 -> 0.5, q3 -> 0.5}]]"),

# =============================================================================================== A 10
(SS, "A 10. Finite-sample guarantees"),
(T, "Draw M = 10^5 bitstrings from the target. The first five."),
(I, "SeedRandom[1];\nM = 10^5;\nsamples = RandomChoice[pStar -> bits, M];\nTake[samples, 5]"),
(T, "The measured frequency of the outcome 1 for each qubit, and the magnetization."),
(I, "sTilde = N[Mean[samples]];\nmTilde = 1 - 2 sTilde"),
(T, "The training formula, Eq. (5), and its error against the target occupations (0.08, 0.15, 0.05)."),
(I, "qTilde = (1 - mTilde/cn)/2;\n{qTilde, qTilde - qSt}"),
(T, "The same from a numerical minimization of the loss of Eq. (A23). The minimum should be 0 and the minimizer should equal qTilde."),
(I, "NMinimize[{Total[Abs[sTilde - sModel]], 0 <= q1 <= 1 && 0 <= q2 <= 1 && 0 <= q3 <= 1}, qs]"),
(T, "The confidence radius of Eq. (7) for delta = 0.05. Every error above should be smaller in modulus."),
(I, "radius = Sqrt[2 Log[2 3/0.05]/M]/(2 Abs[cn])"),
(T, "The standard error expected from the variance, Sqrt[(1 - m^2)/M]/(2 |c|). The errors above are of this size; the radius "
    "is a guarantee for the worst case and is larger."),
(I, "Sqrt[(1 - (cn (1 - 2 qSt))^2)/M]/(2 Abs[cn])"),
(T, "How often does the interval hold? 400 datasets of 2000 samples: the fraction in which all three errors are inside the "
    "radius of Eq. (7). It should be at least 0.95."),
(I, "SeedRandom[13];\nradius2000 = Sqrt[2 Log[2 3/0.05]/2000]/(2 Abs[cn]);\nN[Mean[Table[sm = RandomChoice[pStar -> bits, 2000]; Boole[Max[Abs[(1 - (1 - 2 N[Mean[sm]])/cn)/2 - qSt]/radius2000] <= 1], {400}]]]"),
(T, "The distance between the trained model and the target, between its two bounds, Eq. (A22) at the learned occupations. "
    "The paper quotes 0.0018 <= 0.0034 <= 0.0088 for one dataset; another seed gives other numbers of this size."),
(I, "learned = Thread[qs -> qTilde];\n{Max[Abs[cn] Abs[qTilde - qSt]], tvq /. learned, Total[Abs[qTilde - qSt]]}"),
(T, "The guaranteed version, Eq. (A26): the sum of the radii bounds the distance with probability 0.95. The paper quotes 0.033."),
(I, "Total[radius]"),
(T, "The number of samples that guarantees a distance below 0.05 with probability 0.95. The paper quotes 4.5 x 10^4."),
(I, "Log[2 3/0.05] Total[1/Abs[cn]]^2/(2 0.05^2)"),
(T, "The trained model predicts the correlations that the training never used. For each set: the prediction c_S times the learned "
    "polarizations, the exact value at the target, and the value in the samples."),
(I, "cSn = N[cS /. num];\nTableForm[Table[{setNames[[k]], cSn[[k]] Product[1 - 2 qTilde[[j]], {j, sets[[k]]}], N[mS[[k]] /. num /. star], N[Mean[(-1)^Total[samples[[All, sets[[k]]]], {2}]]]}, {k, 7}], TableHeadings -> {None, {\"S\", \"predicted\", \"exact\", \"in the data\"}}]"),

# =============================================================================================== A 11
(SS, "A 11. Relative guarantee for rare events"),
(T, "The quantities kappa_j of Eq. (A28) between qOff and the target, and their sum."),
(I, "kap = MapThread[Max[Abs[Log[#1/#2]], Abs[Log[(1 - #1)/(1 - #2)]]] &, {qOff, qSt}];\n{kap, Total[kap]}"),
(T, "The ratio of the two model probabilities for each of the eight strings, with the two limits Exp[-kappa] and Exp[kappa] of "
    "Eq. (A29) at the ends of the list. All eight ratios should lie between the limits."),
(I, "{Exp[-Total[kap]], pOff/pStar, Exp[Total[kap]]}"),
(T, "An event of few qubits: 'bit 1 reads 1'. The ratio of its probabilities, between the limits with kappa of qubit 1 only."),
(I, "{Exp[-kap[[1]]], (sModel[[1]] /. off)/sStar[[1]], Exp[kap[[1]]]}"),
(T, "The numbers of the example with 100 qubits: the radius of Eq. (7) at M = 10^6 and |c| = 0.5, the resulting kappa_j at "
    "q = 0.1, and the factors for events of 8 and of 100 qubits. The paper quotes 0.004, 0.042, 1.4 and Exp[4.2]."),
(I, "rad100 = Sqrt[2 Log[2 100/0.05]/10^6]/(2 0.5);\nkap100 = -Log[(0.1 - rad100)/0.1];\n{rad100, kap100, Exp[8 kap100], 100 kap100}"),
(T, "Events of all qubits. The chi-square divergence of the two models, and the quantity Xi of the coins, Eq. (A30). The first "
    "should be below the second."),
(I, "xi = Product[1 + (qOff[[j]] - qSt[[j]])^2/(qSt[[j]] (1 - qSt[[j]])), {j, 3}] - 1;\n{Total[(pOff - pStar)^2/pStar], xi}"),
(T, "Eq. (A31) for all 255 non-empty events: the error of the probability of the event divided by Sqrt[Xi p(A)]. The largest of "
    "these ratios should be below 1."),
(I, "Max[Table[Abs[Total[pOff[[A]] - pStar[[A]]]]/Sqrt[xi Total[pStar[[A]]]], {A, Rest[events]}]]"),
(T, "Typical events, Eq. (A32). The identity behind it holds for any p0: the derivative of p_q(x) with respect to q_1 is the "
    "difference between the probability of x with bit 1 flipped and that of x, divided by 1 - 2 q_1. General p0 with eight symbolic "
    "entries; should give eight zeros."),
(I, "pg = Array[P, 8];\npqg = Table[Sum[Bq[[y]] pg[[xorTable[[x, y]]]], {y, 8}], {x, 8}];\nflip1 = Table[FromDigits[BitXor[bits[[x]], {1, 0, 0}], 2] + 1, {x, 8}];\nSimplify[D[pqg, q1] (1 - 2 q1) - (pqg[[flip1]] - pqg)]"),
(T, "An unlikely event on the three-qubit chain: all three bits read 1. Its probability at the target."),
(I, "pRare = pStar[[8]]"),
(T, "Two ways to estimate it from the 300 datasets of 2000 strings of A 9: the trained model (closed formula, then the model "
    "probability of the string 111), and the fraction of the strings that read 111, which has the relative error "
    "1/Sqrt[M p]. The relative root-mean-square errors of the two: model, counting."),
(I, "modelRare = Table[pqn[[8]] /. Thread[qs -> rep[[1]]], {rep, reps}];\n{Sqrt[Mean[(modelRare/pRare - 1)^2]], 1/Sqrt[Ms pRare]}"),
(T, "The first-order formula of Eq. (A32) predicts the error of the model: the coefficients g_j for this event, and "
    "Sqrt[Sum g_j^2 Var(q_j)]. Compare with the first number above."),
(I, "flipOf[j_] := FromDigits[BitXor[{1, 1, 1}, UnitVector[3, j]], 2] + 1;\ngRare = Table[(pStar[[flipOf[j]]]/pRare - 1)/(1 - 2 qSt[[j]]), {j, 3}];\n{gRare, Sqrt[Total[gRare^2 seClosed^2]]}"),

# =============================================================================================== A 12
(SS, "A 12. Circuit coefficients of any set of qubits"),
(T, "A graph of four qubits with a triangle and a four-cycle: the square 1 - 2 - 3 - 4 with the diagonal 1 - 3. The edges, with an angle "
    "for each, and a vertex phase for each qubit."),
(I, "g4 = {{1, 2}, {2, 3}, {3, 4}, {4, 1}, {1, 3}};\nthe4 = {t12, t23, t34, t41, t13};\nphi4 = {f1, f2, f3, f4};\nGraph[UndirectedEdge @@@ g4, VertexLabels -> \"Name\", ImageSize -> 160]"),
(T, "The sixteen bitstrings and their signs 1 - 2 z."),
(I, "bits4 = Tuples[{0, 1}, 4];\nsign4 = 1 - 2 bits4;"),
(T, "The amplitudes of the circuit on the all-zero input: the Hadamard transform of the diagonal of D, divided by 16."),
(I, "diag4 = Table[Exp[I (Sum[the4[[e]] s[[g4[[e, 1]]]] s[[g4[[e, 2]]]], {e, 5}] + phi4 . s)], {s, sign4}];\nhad4 = KroneckerProduct @@ Table[{{1, 1}, {1, -1}}, 4];\namp4 = had4 . diag4/16;"),
(T, "The output distribution p0 and its exact coefficient for a set of qubits: the average of the parity of the set."),
(I, "p04 = ComplexExpand[amp4 Conjugate[amp4]];\ncExact[set_] := Sum[p04[[x]] (-1)^Total[bits4[[x, set]]], {x, 16}]"),
(T, "The cut terms of a set, Eq. (A33): the edges with one end in the set, and the vertex terms of the set. Each term is stored "
    "as {its qubits, its angle}. For the single qubit 1: three edges and its vertex phase."),
(I, "cutTerms[set_] := Join[Table[If[Length[Intersection[g4[[e]], set]] == 1, {g4[[e]], the4[[e]]}, Nothing], {e, 5}], Table[{{j}, phi4[[j]]}, {j, set}]];\ncutTerms[{1}]"),
(T, "For the pair {2, 4}: the edge 1 - 3 is not cut, the other four are, and so are the two vertex terms."),
(I, "cutTerms[{2, 4}]"),
(T, "The cut-term formula, Eq. (A33): the average over all strings z of the product of Exp[-2 I angle sign] over the cut terms, "
    "where the sign of a term is the product of the signs of its qubits."),
(I, "cutFormula[set_] := Mean[Table[Product[Exp[-2 I w[[2]] Product[s[[v]], {v, w[[1]]}]], {w, cutTerms[set]}], {s, sign4}]]"),
(T, "For qubit 1 it gives the product of cosines of Eq. (4)."),
(I, "FullSimplify[ExpToTrig[cutFormula[{1}]]]"),
(T, "For the pair {2, 4} it gives more than a product of cosines: a second term with sines. This is interference."),
(I, "c24 = FullSimplify[ExpToTrig[cutFormula[{2, 4}]]]"),
(T, "The formula agrees with the exact coefficient for all 15 sets. Should give True."),
(I, "sets4 = Rest[Subsets[Range[4]]];\nAllTrue[sets4, Simplify[ExpToTrig[cExact[#] - cutFormula[#]]] === 0 &]"),
(T, "Even-subgraph expansion, Eq. (A34). A subset of the cut terms is even if every qubit appears in it an even number of times."),
(I, "evenQ[sub_] := AllTrue[Tally[Flatten[sub[[All, 1]]]], EvenQ[#[[2]]] &];\nevenSubsets[set_] := Select[Subsets[cutTerms[set]], evenQ]"),
(T, "For a single qubit only the empty subset is even."),
(I, "evenSubsets[{1}]"),
(T, "For the pair {2, 4} there are further even subsets. Each contains for qubit 1, and for qubit 3, both edges to the pair or neither; "
    "the two vertex terms of the pair come together. Only the qubits of each term are shown."),
(I, "evenSubsets[{2, 4}][[All, All, 1]]"),
(T, "The expansion: the sum over the even subsets T of (-1)^(|T|/2) times the sines of the terms in T and the cosines of the other cut terms."),
(I, "evenFormula[set_] := Sum[(-1)^(Length[sub]/2) Product[Sin[2 w[[2]]], {w, sub}] Product[Cos[2 w[[2]]], {w, Complement[cutTerms[set], sub]}], {sub, evenSubsets[set]}]"),
(T, "For the pair {2, 4}: one term per even subset. Compare with c24 above."),
(I, "evenFormula[{2, 4}]"),
(T, "It agrees with the exact coefficient for all 15 sets. Should give True."),
(I, "AllTrue[sets4, Simplify[ExpToTrig[cExact[#]] - evenFormula[#]] === 0 &]"),
(T, "All angles Pi/8: the coefficient of a qubit of degree d is 2^(-(d + 1)/2). The four qubits of this graph have the degrees 3, 2, 3, 2. "
    "First row: exact coefficients; second row: the formula. The paper quotes 0.354, 0.25 and 0.177 for degrees two, three and four."),
(I, "all8 = Thread[Join[the4, phi4] -> Pi/8];\n{N[Table[cExact[{j}], {j, 4}] /. all8], N[2^(-({3, 2, 3, 2} + 1)/2)], N[2^(-(4 + 1)/2)]}"),

# =============================================================================================== A 13
(SS, "A 13. Pair ratio and the couplings"),
(T, "The ratio of Eq. (A35) for a pair: the coefficient of the pair divided by the two single-qubit coefficients. By Eq. (A16) "
    "the same ratio is m_jk/(m_j m_k) of the data, for any occupations."),
(I, "ratio[j_, k_] := FullSimplify[evenFormula[{j, k}]/(evenFormula[{j}] evenFormula[{k}])]"),
(T, "A path of four qubits 1 - 2 - 3 - 4: remove the edges 4 - 1 and 1 - 3 by setting their angles to zero. The edge 2 - 3 lies on no "
    "triangle, and the ratio is 1/Cos[2 t23]^2, Eq. (A37): one angle and no occupation."),
(I, "path = {t41 -> 0, t13 -> 0};\nFullSimplify[ratio[2, 3] /. path]"),
(T, "The pair {1, 3} of the path is not joined and has the common neighbor 2: one plus the product of four tangents."),
(I, "FullSimplify[ratio[1, 3] /. path]"),
(T, "The pair {1, 4} of the path is at distance three: the ratio is 1, the two bits are uncorrelated in p0."),
(I, "FullSimplify[ratio[1, 4] /. path]"),
(T, "On the full graph the edge 1 - 2 lies on the triangle 1 - 2 - 3, and its ratio contains the angles of the neighboring "
    "edges as well, Eq. (S6)."),
(I, "ratio[1, 2]"),
(T, "Learning a coupling from data. The path with all angles Pi/8, occupations qPath, and 10^5 samples drawn by the recipe "
    "of A 2 (circuit string XOR hidden flips)."),
(I, "SeedRandom[21];\np0path = N[p04 /. path /. all8];\nqPath = {0.08, 0.15, 0.05, 0.12};\nzs4 = RandomChoice[p0path -> bits4, 10^5];\nys4 = Transpose[Table[RandomChoice[{1 - qPath[[j]], qPath[[j]]} -> {0, 1}, 10^5], {j, 4}]];\nxs4 = BitXor[zs4, ys4];"),
(T, "The averages of bits 2 and 3 and of their parity in the samples."),
(I, "mData = {Mean[(-1)^xs4[[All, 2]]], Mean[(-1)^xs4[[All, 3]]], Mean[(-1)^(xs4[[All, 2]] + xs4[[All, 3]])]} // N"),
(T, "Eq. (A37) solved for the angle of the edge 2 - 3, next to the true value Pi/8. The occupations were not used."),
(I, "{ArcCos[Sqrt[mData[[1]] mData[[2]]/mData[[3]]]]/2, N[Pi/8]}"),

# =============================================================================================== C
(S, "Appendix C. Deployment: compensation"),
(T, "Two independent flips of one bit with probabilities qDev (device) and qAdd (added). The probability that the bit is flipped in the end."),
(I, "qBoth = qDev (1 - qAdd) + qAdd (1 - qDev)"),
(T, "Polarizations multiply when flips are composed. Should give 0."),
(I, "Simplify[(1 - 2 qBoth) - (1 - 2 qDev) (1 - 2 qAdd)]"),
(T, "The rate of added flips that brings a device with occupation qDev to the target qTarget. Compare with Eq. (C1)."),
(I, "Simplify[Solve[qBoth == qTarget, qAdd]]"),
(T, "Example: a device occupation of 0.02 and a target of 0.10."),
(I, "(0.10 - 0.02)/(1 - 2 0.02)"),

# =============================================================================================== D
(S, "Appendix D. Which circuits can be learned"),
(SS, "D 1. Clifford circuits and closed sets"),
(T, "The 3 x 3 lattice with the qubits numbered row by row."),
(I, "lat = Join[Flatten[Table[{3 (i - 1) + j, 3 (i - 1) + j + 1}, {i, 3}, {j, 2}], 1], Flatten[Table[{3 (i - 1) + j, 3 i + j}, {i, 2}, {j, 3}], 1]];\nGraph[UndirectedEdge @@@ lat, VertexLabels -> \"Name\", VertexCoordinates -> Flatten[Table[{j, -i}, {i, 3}, {j, 3}], 1], ImageSize -> 180]"),
(T, "The output distribution of a circuit on this lattice for given edge angles and vertex phases, by the same steps as in A 12."),
(I, "bits9 = Tuples[{0, 1}, 9];\nsign9 = 1 - 2 bits9;\nhad9 = KroneckerProduct @@ Table[{{1, 1}, {1, -1}}, 9];\ncircuit9[th_, ph_] := Abs[had9 . Table[Exp[I (th Total[Table[s[[e[[1]]]] s[[e[[2]]]], {e, lat}]] + ph . s)], {s, sign9}]/512]^2"),
(T, "A Clifford circuit: every edge at Pi/4, random vertex phases. Its coefficients c_S for all 512 sets are the Hadamard transform of p0."),
(I, "SeedRandom[31];\npCliff = circuit9[Pi/4, RandomReal[{0, 3}, 9]];\ncCliff = had9 . pCliff;"),
(T, "The sets with a nonzero coefficient: how many of the 512 they are (the empty set is one of them), and those of at most four qubits."),
(I, "nonzero = Select[Range[512], Abs[cCliff[[#]]] > 10^-10 &];\n{Length[nonzero], Select[Flatten[Position[bits9[[#]], 1]] & /@ nonzero, Length[#] <= 4 &]}"),
(T, "A set is closed if every qubit outside it has an even number of neighbors in it."),
(I, "closedQ[s_] := AllTrue[Range[9], s[[#]] == 1 || EvenQ[Count[lat, {#, k_} | {k_, #} /; s[[k]] == 1]] &]"),
(T, "The even-cut rule, Eq. (D1): every set with a nonzero coefficient is closed. Should give True."),
(I, "AllTrue[nonzero, closedQ[bits9[[#]]] &]"),
(T, "All non-empty closed sets of the lattice, sorted by size: their number, and the first six. There are as many as sets with a nonzero coefficient above. The smallest have three qubits, the two diagonals; "
    "no single qubit and no pair is closed, so every single-qubit and pair average of a Clifford circuit vanishes."),
(I, "closedSets = SortBy[Flatten[Position[#, 1]] & /@ Select[Rest[bits9], closedQ], Length];\n{Length[closedSets], Take[closedSets, 6]}"),
(T, "Why the diagonal is closed: the number of neighbors on the diagonal for each qubit outside it."),
(I, "Table[k -> Count[lat, {k, j_} | {j_, k} /; MemberQ[{1, 5, 9}, j]], {k, {2, 3, 4, 6, 7, 8}}]"),
(T, "The consequence. The distance of the model from the uniform distribution at equal occupations q = 0, 0.1, 0.2, 0.3, for the Clifford "
    "circuit (first row) and for all angles Pi/8 (second row). The first collapses with temperature, the second stays visible."),
(I, "pEight = circuit9[N[Pi/8], ConstantArray[N[Pi/8], 9]];\nflips9[p_, q_] := had9 . ((had9 . p) (1 - 2 q)^Total[bits9, {2}])/512;\nTable[tv[flips9[p, q], ConstantArray[1/512, 512]], {p, {pCliff, pEight}}, {q, {0, 0.1, 0.2, 0.3}}] // MatrixForm"),
(T, "The bound of Eq. (D2) for the Clifford circuit at the same occupations, with the smallest closed set of size 3. Each "
    "number should be above the first row."),
(I, "z0Cliff = Total[cCliff^2];\nTable[Sqrt[z0Cliff] (1 - 2 q)^3/2, {q, {0, 0.1, 0.2, 0.3}}]"),
(SS, "D 2. Visibility against anticoncentration"),
(T, "The collision ratio, Eq. (D3), in its two forms for the three-qubit chain with symbolic angles: 2^n times the sum of the squared "
    "probabilities, and the sum of the squared coefficients including the empty set. Should give 0."),
(I, "Simplify[8 Total[p0^2] - (1 + Total[cS^2])]"),
(T, "Its value for the two circuits on the 3 x 3 lattice: Clifford, Pi/8. The uniform distribution has 1 and a single string 512."),
(I, "{z0Cliff, Total[(had9 . pEight)^2]}"),
(T, "Coefficients factorize over separated sets. Qubits 1 and 9 are opposite corners, at distance four. The coefficient of the pair "
    "and the product of the two single-qubit coefficients, for a circuit with random angles on the lattice."),
(I, "SeedRandom[32];\nthRandom = RandomReal[{0.1, 0.6}, 12];\nphRandom = RandomReal[{0.1, 0.6}, 9];\npRandom = Abs[had9 . Table[Exp[I (thRandom . Table[s[[e[[1]]]] s[[e[[2]]]], {e, lat}] + phRandom . s)], {s, sign9}]/512]^2;\ncRandom = had9 . pRandom;\nposition9[set_] := FromDigits[Table[If[MemberQ[set, j], 1, 0], {j, 9}], 2] + 1;\n{cRandom[[position9[{1, 9}]]], cRandom[[position9[{1}]]] cRandom[[position9[{9}]]]}"),
(T, "The lower bound of Eq. (D4) with I = {1, 9}: the collision ratio, the product of 1 + c_j^2 over I, and (1 + c_min^2) to the power "
    "Ceiling[n/(d^2 + 1)] with d = 4. Decreasing order expected."),
(I, "cSingle = Table[cRandom[[position9[{j}]]], {j, 9}];\n{Total[cRandom^2], (1 + cSingle[[1]]^2) (1 + cSingle[[9]]^2), (1 + Min[cSingle^2])^Ceiling[9/17]}"),

# =============================================================================================== G
(S, "Appendix G. Thermometry"),
(T, "Temperature from the occupation for a known splitting, Eq. (G1). Planck's constant divided by Boltzmann's constant, in kelvin per hertz."),
(I, "hOverK = 6.62607015*^-34/1.380649*^-23;\ntemperature[f_, x_] := hOverK f/Log[(1 - x)/x]"),
(T, "A qubit at 5 GHz with occupations 0.005, 0.01 and 0.03, in millikelvin. The paper quotes 45, 52 and 69 mK."),
(I, "1000 temperature[5.*^9, {0.005, 0.01, 0.03}]"),
(T, "The relative change of the temperature per unit change of the occupation: the derivative of 1/Log[(1 - x)/x], divided by it. Compare with the second line of Eq. (G1)."),
(I, "Simplify[D[1/Log[(1 - x)/x], x] Log[(1 - x)/x]]"),
(T, "The error of the occupation that gives the temperature to 10%, and its ratio to the occupation at q = 0.01. The paper quotes 45%."),
(I, "dq[x_] := 0.1 x (1 - x) Log[(1 - x)/x];\ndq[0.01]/0.01"),
(T, "The number of bitstrings for this accuracy at coefficient c: the variance (1 - c^2 r^2)/(4 c^2 M) of the occupation set equal to dq^2. "
    "At q = 0.01 the paper quotes 4 x 10^4 for c = 0.5 and 3 x 10^5 for c = 0.2."),
(I, "shots[x_, c_] := (1 - c^2 (1 - 2 x)^2)/(4 c^2 dq[x]^2);\n{shots[0.01, 0.5], shots[0.01, 0.2]}"),
(T, "The number is smallest near q = 0.17, where the paper quotes 2 x 10^3 for c = 0.5."),
(I, "FindMinimum[shots[x, 0.5], {x, 0.2, 0.02, 0.48}]"),
(T, "The number of bitstrings against the occupation for three coefficients, as in Fig. 20(b)."),
(I, "LogPlot[{shots[x, 0.8], shots[x, 0.5], shots[x, 0.2]}, {x, 0.003, 0.47}, PlotLegends -> {\"c = 0.8\", \"c = 0.5\", \"c = 0.2\"}, AxesLabel -> {\"q\", \"bitstrings\"}]"),
(T, "Choice of the angle. The connected pair correlation m_23 - m_2 m_3 on the edge 2 - 3 of the path of A 13 with one angle b on "
    "every edge and no vertex phases. Both end qubits have degree two. Compare with Eq. (G2) for d_j + d_k = 4, which is Cos[2 b]^2 Sin[2 b]^2 = Sin[4 b]^2/4 per unit of the two polarizations."),
(I, "uniformPath = {t12 -> b, t23 -> b, t34 -> b, t41 -> 0, t13 -> 0, f1 -> 0, f2 -> 0, f3 -> 0, f4 -> 0};\nFullSimplify[(evenFormula[{2, 3}] - evenFormula[{2}] evenFormula[{3}]) /. uniformPath]"),
(T, "The signal of Eq. (G2) per unit of r_j r_k for the sum dsum = d_j + d_k of the two degrees, and the angle that maximizes it."),
(I, "signal[t_, dsum_] := Cos[2 t]^(dsum - 2) Sin[2 t]^2;\nbestAngle[dsum_] := ArcCos[Sqrt[1 - 2/dsum]]/2;"),
(T, "Chain (dsum = 4), two sites of degree three (6), square lattice (8): the best angle in units of Pi, and the signal there. The paper "
    "quotes Pi/8, about Pi/10 and Pi/12, with the signals 0.25, 0.15 and 0.11."),
(I, "Table[{dsum, N[bestAngle[dsum]/Pi], N[signal[bestAngle[dsum], dsum]]}, {dsum, {4, 6, 8}}] // TableForm"),
(T, "The signal against the angle for the three cases. It vanishes at small angles and at the Clifford angle Pi/4."),
(I, "Plot[{signal[t, 4], signal[t, 6], signal[t, 8]}, {t, 0, Pi/4}, PlotLegends -> {\"chain\", \"degree three\", \"square lattice\"}, AxesLabel -> {\"angle\", \"signal\"}, Ticks -> {{0, Pi/16, Pi/8, 3 Pi/16, Pi/4}, Automatic}]"),
(T, "Spectator spins. A probe with vertex phase phi next to one spectator that shifts the phase by +x or -x, and is in the state "
    "with the plus sign with probability (1 + rho)/2. The coefficient of the probe is the average of Cos[2 (phase)] over the two cases."),
(I, "probe = (1 + rho)/2 Cos[2 (phi + x)] + (1 - rho)/2 Cos[2 (phi - x)];\nFullSimplify[probe]"),
(T, "It equals Eq. (G3) for one spectator. Should give 0."),
(I, "FullSimplify[probe - ComplexExpand[Re[Exp[2 I phi] (Cos[2 x] + I rho Sin[2 x])]]]"),
(T, "The coefficient against the shift x (coupling times evolution time) for phi = Pi/8 and three polarizations of the spectator, as in "
    "Fig. 20(c). An unpolarized spectator only lowers the visibility; a polarized one shifts the curve, and the shift reads its polarization."),
(I, "Plot[Evaluate[Table[probe /. {phi -> Pi/8, rho -> v}, {v, {0, 0.5, 1}}]], {x, 0, Pi/2}, PlotLegends -> {\"rho = 0\", \"rho = 0.5\", \"rho = 1\"}, AxesLabel -> {\"x\", \"c\"}]"),

# =============================================================================================== S1
(S, "Sec. S1. Alternative derivation from the relative entropy"),
(T, "The same training formula from the relative entropy, for readers who work with likelihood losses. The examples are those of the "
    "three-qubit chain of Appendix A."),
(T, "The derivation of the gradient uses nothing about p0, so we take the model pqg of A 11 with a general p0. The probability that bit 1 was flipped, "
    "given the output x (Bayes' rule): the part of the sum with y_1 = 1, divided by the whole sum."),
(I, "post1 = Table[Sum[Bq[[y]] bits[[y, 1]] pg[[xorTable[[x, y]]]], {y, 8}]/pqg[[x]], {x, 8}];"),
(T, "The derivative of Log p_q(x) with respect to q1 equals (post1 - q1)/(q1 (1 - q1)) for every x, which gives Eq. (S1). Should give eight zeros."),
(I, "Simplify[D[Log[pqg], q1] - (post1 - q1)/(q1 (1 - q1))]"),
(T, "The relative entropy between target and model as a function of the three occupations. It vanishes at the target, and so does its gradient. "
    "Should give 0 and {0, 0, 0}."),
(I, "KL = Sum[pStar[[x]] Log[pStar[[x]]/pqn[[x]]], {x, 8}];\n{Chop[KL /. star], Chop[D[KL, {qs}] /. star, 10^-12]}"),
(T, "It is not jointly convex. The matrix of second derivatives at 4000 random points of the cube: the fraction of points with a "
    "negative eigenvalue. The paper quotes about 30%."),
(I, "hess = D[KL, {qs, 2}];\nSeedRandom[7];\nN[Mean[Table[Boole[Min[Eigenvalues[hess /. Thread[qs -> RandomReal[{0, 1}, 3]]]] < 0], {4000}]]]"),
(T, "The relative entropy of two coins."),
(I, "kl[a_, b_] := a Log[a/b] + (1 - a) Log[(1 - a)/(1 - b)]"),
(T, "The two bounds of Eq. (S2) at qOff: the average of the relative entropies of the single-bit marginals, the relative entropy of "
    "the models, the relative entropy of the coins. Increasing order expected."),
(I, "lower = Sum[kl[sStar[[j]], sModel[[j]]], {j, 3}]/3;\nupper = Sum[kl[qSt[[j]], qs[[j]]], {j, 3}];\n{lower, KL, upper} /. off"),
(T, "The order holds at random points. Should give True."),
(I, "SeedRandom[3];\nAllTrue[Table[rp = Thread[qs -> RandomReal[{0.01, 0.99}, 3]]; (lower /. rp) <= (KL /. rp) <= (upper /. rp), {2000}], TrueQ]"),
(T, "One term of the likelihood loss, Eq. (S3), with sOne of A 9."),
(I, "lossOne = -(st Log[sOne] + (1 - st) Log[1 - sOne])"),
(T, "Its derivative is Eq. (S4). Should give 0."),
(I, "Simplify[D[lossOne, q] - c (sOne - st)/(sOne (1 - sOne))]"),
(T, "Its second derivative is c^2 (st/s^2 + (1 - st)/(1 - s)^2), which is never negative: the loss is convex. Should give 0."),
(I, "Simplify[D[lossOne, {q, 2}] - c^2 (st/sOne^2 + (1 - st)/(1 - sOne)^2)]"),
(T, "Set the derivative to zero, solve for q and write st = (1 - mt)/2. The result is again Eq. (5)."),
(I, "Simplify[q /. First[Solve[D[lossOne, q] == 0, q]] /. st -> (1 - mt)/2]"),
(T, "The two losses for c = 1/2 and st = 0.3: the gap of A 9 and the likelihood term, shifted to zero at its minimum. Different functions, same minimum."),
(I, "Plot[{absOne /. {c -> 1/2, st -> 0.3}, (lossOne - (lossOne /. q -> 0.1)) /. {c -> 1/2, st -> 0.3}}, {q, 0, 0.6}, PlotLegends -> {\"gap, Eq. (A23)\", \"likelihood, Eq. (S3)\"}, AxesLabel -> {\"q\", None}]"),
(T, "The numerical minimum of the likelihood loss on the 10^5 samples of A 10, next to qTilde."),
(I, "lossFull = -Sum[sTilde[[j]] Log[sModel[[j]]] + (1 - sTilde[[j]]) Log[1 - sModel[[j]]], {j, 3}];\n{qs /. Last[FindMinimum[lossFull, {{q1, 0.3}, {q2, 0.3}, {q3, 0.3}}]], qTilde}"),
(T, "For the trained model: the relative entropy to the target, and the bound of Eq. (S5). Increasing order expected."),
(I, "klLearned = Sum[pStar[[x]] Log[pStar[[x]]/(pqn[[x]] /. learned)], {x, 8}];\n{klLearned, Sum[(qTilde[[j]] - qSt[[j]])^2/(qTilde[[j]] (1 - qTilde[[j]])), {j, 3}]}"),
(T, "Pinsker's inequality for the trained model: the distance, Sqrt[KL/2], and the relative entropy in bits. The paper quotes "
    "0.0034, 0.0039 and about 4 x 10^-5 bits."),
(I, "{tvq /. learned, Sqrt[klLearned/2], klLearned/Log[2]}"),

# =============================================================================================== S2
(S, "Sec. S2. The classical counterpart"),
(T, "A classical model on the graph of A 12: every term of the circuit flips its bits independently with probability Sin[angle]^2, one "
    "bit for a vertex term and two for an edge. The terms as {qubits, flip probability}."),
(I, "terms4 = Join[Table[{g4[[e]], Sin[the4[[e]]]^2}, {e, 5}], Table[{{j}, Sin[phi4[[j]]]^2}, {j, 4}]];"),
(T, "Its distribution: start from the string 0000 and apply the terms one after another. A term with probability pr moves the "
    "fraction pr of the weight of each string to the string with the bits of the term flipped."),
(I, "xor4 = Table[FromDigits[BitXor[bits4[[a]], bits4[[b]]], 2] + 1, {a, 16}, {b, 16}];\nposition4[set_] := FromDigits[Table[If[MemberQ[set, j], 1, 0], {j, 4}], 2] + 1;\napplyTerm[p_, term_] := (1 - term[[2]]) p + term[[2]] p[[xor4[[All, position4[term[[1]]]]]]];\npFlip = Fold[applyTerm, UnitVector[16, 1], terms4];"),
(T, "The parity average of the pair {2, 4} in this model. It is the product of Cos[2 angle] over the cut terms: the empty subset of "
    "Eq. (A34), without the interference term of c24."),
(I, "FullSimplify[Sum[pFlip[[x]] (-1)^Total[bits4[[x, {2, 4}]]], {x, 16}]]"),
(T, "For single qubits the two models agree: the classical model has the visibilities of Eq. (4). Should give {0, 0, 0, 0}."),
(I, "Table[Simplify[Sum[pFlip[[x]] (-1)^bits4[[x, j]], {x, 16}] - evenFormula[{j}]], {j, 4}]"),
(T, "On the path without vertex phases (a tree) the classical model is the circuit: no two sets of flips lead to the same output. "
    "The largest difference of the 16 probabilities at random angles. Should give 0."),
(I, "SeedRandom[41];\ntree = {t12 -> RandomReal[], t23 -> RandomReal[], t34 -> RandomReal[], t41 -> 0, t13 -> 0, f1 -> 0, f2 -> 0, f3 -> 0, f4 -> 0};\nChop[Max[Abs[(p04 - pFlip) /. tree]]]"),
(T, "On the full graph with all angles Pi/8 the two distributions differ. Their total variation distance."),
(I, "tv[N[p04 /. all8], N[pFlip /. all8]]"),
(T, "End of the walk-through. The statements of Secs. S4 (fourth moment of the sparse ensemble) and S5 (flag qubits) are verified in "
    "checks.nb, next to pass/fail versions of the statements above."),
]


def esc(s):
    return s.replace("\\", "\\\\").replace('"', '\\"')


here = os.path.dirname(os.path.abspath(__file__))
nb = ["(* Content-type: application/vnd.wolfram.mathematica *)", "",
      "(*** Wolfram Notebook File ***)", "(* http://www.wolfram.com/nb *)", "",
      "(* CreatedBy='Mathematica 13.3' *)", "", "Notebook[{", ""]
nb.append(",\n\n".join('Cell["%s", "%s"]' % (esc(t), k) for k, t in cells))
nb += ["", "},", 'WindowSize->{1000, 850},', 'StyleDefinitions->"Default.nb"', "]", ""]
with io.open(os.path.join(here, "verification.nb"), "w", encoding="ascii", newline="\n") as f:
    f.write("\n".join(nb))

out = ["(* generated by make_notebook.py: the cells of verification.nb as one script *)",
       "(* run with: wolframscript -file verification.wls *)",
       "cells = {"]
rows = []
for k, t in cells:
    rows.append('{"%s", "%s"}' % (k, esc(t)))
out.append(",\n".join(rows))
out += ["};",
        'show[res_] := Which[res === Null, Null, '
        '! FreeQ[res, _Graphics | _Graph | _Legended], Print["   (plot, see the notebook)"], '
        'True, Print["   ", StringReplace[ToString[res /. x_Real :> N[Round[x, 10.^-6]], OutputForm, PageWidth -> 105], "\\n" -> "\\n   "]]];',
        'Do[Switch[cells[[iCell, 1]], '
        '"Title" | "Section", Print[""]; Print[StringRepeat["=", 100]]; Print[cells[[iCell, 2]]]; Print[StringRepeat["=", 100]], '
        '"Subsection", Print[""]; Print["--- ", cells[[iCell, 2]], " ---"], '
        '"Text", Print[""]; Print[InsertLinebreaks[cells[[iCell, 2]], 100]], '
        '"Input", t0 = AbsoluteTime[]; show[ToExpression[cells[[iCell, 2]]]]; If[AbsoluteTime[] - t0 > 8, Print["   (", Round[AbsoluteTime[] - t0], " s)"]]], {iCell, Length[cells]}]', ""]
with io.open(os.path.join(here, "verification.wls"), "w", encoding="ascii", newline="\n") as f:
    f.write("\n".join(out))
print(len([1 for k, _ in cells if k == I]), "input cells")
