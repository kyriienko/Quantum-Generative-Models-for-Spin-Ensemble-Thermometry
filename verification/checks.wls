(* the input cells of checks.nb: every statement as a pass/fail check *)
(* run with: wolframscript -file checks.wls *)
cells = {
"results = {};
check[label_String, test_] := (AppendTo[results, {label, TrueQ[test]}]; If[TrueQ[test], \"PASS  \", \"FAIL  \"] <> label)",
"bits[n_] := Tuples[{0, 1}, n];
xorTable[n_] := xorTable[n] = Table[FromDigits[BitXor[x, y], 2] + 1, {x, bits[n]}, {y, bits[n]}];
hadamard[n_] := hadamard[n] = KroneckerProduct @@ Table[{{1, 1}, {1, -1}}, n];
index[n_, set_] := FromDigits[Table[If[MemberQ[set, j], 1, 0], {j, n}], 2] + 1;",
"diagonal[n_, edges_, a_, f_] := Table[Product[a[[e]]^(s[[edges[[e, 1]]]] s[[edges[[e, 2]]]]), {e, Length[edges]}] Product[f[[j]]^s[[j]], {j, n}], {s, 1 - 2 bits[n]}];
amplitudes[n_, edges_, a_, f_] := hadamard[n] . diagonal[n, edges, a, f]/2^n;",
"coins[q_] := Table[Product[If[y[[j]] == 1, q[[j]], 1 - q[[j]]], {j, Length[q]}], {y, bits[Length[q]]}];
model[p0_, q_] := With[{n = Length[q], b = coins[q]}, Table[Sum[b[[y]] p0[[xorTable[n][[x, y]]]], {y, 2^n}], {x, 2^n}]];
parities[p_] := hadamard[Log2[Length[p]]] . p;
tv[p_, r_] := Total[Abs[p - r]]/2;",
"g4 = {{1, 2}, {2, 3}, {3, 4}, {4, 1}, {1, 3}};
av = {a1, a2, a3, a4, a5}; fv = {f1, f2, f3, f4}; qv = {q1, q2, q3, q4};
conj[x_] := (x /. Complex[u_, v_] :> Complex[u, -v]) /. Thread[Join[av, fv] -> 1/Join[av, fv]];
cos2[x_] := (x^2 + x^-2)/2; sin2[x_] := (x^2 - x^-2)/(2 I); tan2[x_] := sin2[x]/cos2[x];
zeroQ[x_] := AllTrue[Flatten[{Expand[x]}], # === 0 &];",
"amp4 = amplitudes[4, g4, av, fv];
p04 = Expand[amp4 conj[amp4]];
pq4 = model[p04, qv];
c4 = Expand[parities[p04]];
m4 = parities[pq4];",
"numCircuit[n_, edges_, th_, ph_] := Abs[amplitudes[n, edges, Exp[I th], Exp[I ph]]]^2;
rnd[k_, lo_, hi_] := RandomReal[Rationalize[{lo, hi}], k, WorkingPrecision -> 30];
SeedRandom[2026];",
"x3[j_] := KroneckerProduct @@ ReplacePart[Table[IdentityMatrix[2], 3], j -> {{0, 1}, {1, 0}}];
u3 = hadamard[3] . DiagonalMatrix[diagonal[3, {{1, 2}, {2, 3}}, Exp[I {t1, t2}], Exp[I {h1, h2, h3}]]] . hadamard[3]/8;
u3x = MatrixExp[I t1 x3[1] . x3[2]] . MatrixExp[I t2 x3[2] . x3[3]] . MatrixExp[I h1 x3[1]] . MatrixExp[I h2 x3[2]] . MatrixExp[I h3 x3[3]];
check[\"A-01  U = H D H equals the product of X rotations, Eq. (A3)\", AllTrue[Flatten[FullSimplify[ExpToTrig[u3 - u3x]]], # === 0 &]]",
"u4 = hadamard[4] . DiagonalMatrix[diagonal[4, g4, av, fv]] . hadamard[4]/16;
check[\"A-02  <x|U|y> = <x XOR y|U|0>, Eq. (A4)\", zeroQ[Table[u4[[x, y]] - amp4[[xorTable[4][[x, y]]]], {x, 16}, {y, 16}]]]",
"rho4 = u4 . DiagonalMatrix[coins[qv]] . Transpose[conj[u4]];
check[\"A-03  diagonal of U rho0 U^dagger equals Eq. (2)\", zeroQ[Diagonal[rho4] - pq4]]",
"randDist[k_] := (#/Total[#]) &[RandomInteger[{1, 100}, k]];
events3 = Tuples[{0, 1}, 8];
check[\"A-04  TV as a maximum over events, Eq. (A8)\", AllTrue[Table[With[{p = randDist[8], r = randDist[8]}, tv[p, r] == Max[Abs[events3 . (p - r)]]], {20}], TrueQ]]",
"randChannel[k_] := Transpose[Table[randDist[k], {k}]];
check[\"A-05  contraction under a channel, Eq. (A10)\", AllTrue[Table[With[{p = randDist[8], r = randDist[8], w = randChannel[8]}, tv[w . p, w . r] <= tv[p, r]], {500}], TrueQ]]",
"cFormula4 = Table[cos2[fv[[j]]] Product[If[MemberQ[g4[[e]], j], cos2[av[[e]]], 1], {e, 5}], {j, 4}];
check[\"A-06  c_j = cos(2 phi_j) prod cos(2 theta_jk), Eq. (4)\", zeroQ[Table[c4[[index[4, {j}]]], {j, 4}] - cFormula4]]",
"rProd4 = Table[Product[If[s[[j]] == 1, 1 - 2 qv[[j]], 1], {j, 4}], {s, bits[4]}];
check[\"A-07  m_S = c_S prod r_j for every set S, Eq. (A16)\", zeroQ[Expand[m4 - c4 rProd4]]]",
"th4 = rnd[5, 0.1, 0.6]; ph4 = rnd[4, 0.1, 0.6];
p04n = numCircuit[4, g4, th4, ph4];
c4n = Table[parities[p04n][[index[4, {j}]]], {j, 4}];
pair[] := {rnd[4, 0.01, 0.6], rnd[4, 0.01, 0.6]};",
"check[\"A-08  max |c_j||dq_j| <= TV <= sum |dq_j|, Eq. (6), 2000 random pairs\", AllTrue[Table[With[{u = pair[]}, With[{d = tv[model[p04n, u[[1]]], model[p04n, u[[2]]]]}, Max[Abs[c4n] Abs[u[[1]] - u[[2]]]] <= d + 10^-20 && d <= Total[Abs[u[[1]] - u[[2]]]] + 10^-20]], {2000}], TrueQ]]",
"check[\"A-09  parity bounds on TV, Eq. (A19), 2000 random pairs\", AllTrue[Table[With[{u = pair[]}, With[{d = tv[model[p04n, u[[1]]], model[p04n, u[[2]]]], dm = parities[model[p04n, u[[1]]]] - parities[model[p04n, u[[2]]]]}, Max[Abs[dm]]/2 <= d + 10^-20 && d <= Sqrt[Total[dm^2]]/2 + 10^-20]], {2000}], TrueQ]]",
"chain = {{1, 2}, {2, 3}};
p0c = RootReduce[FullSimplify[Abs[amplitudes[3, chain, Exp[I {Pi/8, Pi/8}], Exp[I {Pi/8, Pi/8, Pi/8}]]]^2]];
cc = RootReduce[Table[parities[p0c][[index[3, {j}]]], {j, 3}]];
qStar = {8/100, 15/100, 5/100}; qOff = {20/100, 31/100, 11/100};
dpc = RootReduce[model[p0c, qStar] - model[p0c, qOff]];
tvc = Total[Abs[dpc]]/2;
dmc = RootReduce[parities[dpc]];
r3[x_] := Round[N[x], 0.001];
check[\"A-10  three-qubit example: c = (0.5, 0.354, 0.5), 0.060 <= 0.101 <= 0.340, parity bounds 0.072 and 0.156\", r3[cc] == {0.5, 0.354, 0.5} && r3[{Max[cc Abs[qStar - qOff]], tvc, Total[Abs[qStar - qOff]]}] == {0.06, 0.101, 0.34} && r3[{Max[Abs[dmc]]/2, Sqrt[Total[dmc^2]]/2}] == {0.072, 0.156}]",
"sData = RootReduce[(1 - cc (1 - 2 qStar))/2];
loss1 = Sum[Abs[sData[[j]] - (1 - cc[[j]] (1 - 2 {x1, x2, x3}[[j]]))/2], {j, 3}];
minimum = NMinimize[{N[loss1], 0 <= x1 <= 1, 0 <= x2 <= 1, 0 <= x3 <= 1}, {x1, x2, x3}];
closedForm = (1 - (1 - 2 sData)/cc)/2;
check[\"A-11  the minimum of the loss is Eq. (5)\", Max[Abs[({x1, x2, x3} /. minimum[[2]]) - closedForm]] < 10^-5 && RootReduce[closedForm - qStar] == {0, 0, 0}]",
"loss4[u_] := Total[Abs[c4n (u[[1]] - u[[2]])]];
check[\"A-12  L/n <= TV <= L/c_min, Eq. (A24), 2000 random pairs\", AllTrue[Table[With[{u = pair[]}, With[{d = tv[model[p04n, u[[1]]], model[p04n, u[[2]]]]}, loss4[u]/4 <= d + 10^-20 && d <= loss4[u]/Min[Abs[c4n]] + 10^-20]], {2000}], TrueQ]]",
"lossC = Total[Abs[cc (qStar - qOff)]];
check[\"A-13  three-qubit example: 0.049 <= 0.101 <= 0.415\", r3[{lossC/3, tvc, lossC/Min[cc]}] == {0.049, 0.101, 0.415}]",
"pSym = model[p0c, {y1, y2, y3}];
fisher = Table[Sum[D[pSym[[x]], u] D[pSym[[x]], v]/pSym[[x]], {x, 8}], {u, {y1, y2, y3}}, {v, {y1, y2, y3}}];
at = Thread[{y1, y2, y3} -> qStar];
seClosed = Sqrt[(1 - (cc (1 - 2 qStar))^2)/(4 cc^2 2000)];
seFull = Sqrt[Diagonal[Inverse[fisher /. at]]/2000];
check[\"A-14  standard errors (0.020, 0.031, 0.020) against (0.016, 0.025, 0.016)\", r3[seClosed] == {0.02, 0.031, 0.02} && r3[seFull] == {0.016, 0.025, 0.016}]",
"check[\"A-15  Fisher information at q = 1/2 is 4 c_j^2 delta_jk\", FullSimplify[(fisher /. Thread[{y1, y2, y3} -> 1/2]) - DiagonalMatrix[4 cc^2]] == ConstantArray[0, {3, 3}]]",
"pTarget = N[model[p0c, qStar]]; signs3 = 1 - 2 bits[3]; mm = 2000;
half = Sqrt[2 Log[2 3/0.05]/mm]/(2 N[cc]);
trial[] := With[{mt = Mean[signs3[[RandomChoice[pTarget -> Range[8], mm]]]]}, Max[Abs[(1 - mt/N[cc])/2 - qStar]/half] <= 1];
coverage = Mean[Boole[Table[trial[], {400}]]];
check[\"A-16  the interval of Eq. (7) covers all occupations (simulated coverage >= 0.95)\", coverage >= 0.95]",
"check[\"A-17  Eq. (A26) gives 0.033, and the sample count below it gives 4.5 x 10^4\", r3[Sqrt[2 Log[120]/10^5] Total[1/(2 cc)]] == 0.033 && Round[N[Log[120]/(2 0.05^2) Total[1/cc]^2], 1000] == 45000]",
"kap[u_] := MapThread[Max[Abs[Log[#1/#2]], Abs[Log[(1 - #1)/(1 - #2)]]] &, u];
check[\"A-18  Exp[-kappa] <= p_q(x)/p_q*(x) <= Exp[kappa], Eq. (A29), 2000 random pairs\", AllTrue[Table[With[{u = pair[]}, Max[Abs[Log[model[p04n, u[[1]]]/model[p04n, u[[2]]]]]] <= Total[kap[u]] + 10^-20], {2000}], TrueQ]]",
"marginal[p_, set_] := Map[Total[p[[#]]] &, GatherBy[Range[16], bits[4][[#, set]] &]];
subsets4 = Rest[Subsets[Range[4]]];
check[\"A-19  events of a few qubits: kappa summed over those qubits only, 300 random pairs\", AllTrue[Table[With[{u = pair[]}, AllTrue[subsets4, Function[set, Max[Abs[Log[marginal[model[p04n, u[[1]]], set]/marginal[model[p04n, u[[2]]], set]]]] <= Total[kap[u][[set]]] + 10^-20]]], {300}], TrueQ]]",
"chi[p_, r_] := Total[(p - r)^2/r];
xBound[u_] := Product[1 + (u[[1, j]] - u[[2, j]])^2/(u[[2, j]] (1 - u[[2, j]])), {j, 4}] - 1;
check[\"A-20  chi-square of the models <= X of the coins, Eq. (A30), 2000 random pairs\", AllTrue[Table[With[{u = pair[]}, chi[model[p04n, u[[1]]], model[p04n, u[[2]]]] <= xBound[u] + 10^-20], {2000}], TrueQ]]",
"check[\"A-21  |p_q(A) - p_q*(A)| <= Sqrt[X p_q*(A)], Eq. (A31), random pairs and random events\", AllTrue[Table[With[{u = pair[], ev = RandomInteger[1, 16]}, Abs[ev . (model[p04n, u[[1]]] - model[p04n, u[[2]]])] <= Sqrt[xBound[u] ev . model[p04n, u[[2]]]] + 10^-20], {2000}], TrueQ]]",
"flipIndex[x_, j_] := FromDigits[ReplacePart[bits[4][[x]], j -> 1 - bits[4][[x, j]]], 2] + 1;
check[\"A-22  d p_q(x)/d q_j = [p_q(x with bit j flipped) - p_q(x)]/(1 - 2 q_j), Eq. (A32)\", With[{pw = model[Array[w, 16], qv]}, zeroQ[Table[D[pw[[x]], qv[[j]]] (1 - 2 qv[[j]]) - (pw[[flipIndex[x, j]]] - pw[[x]]), {x, 16}, {j, 4}]]]]",
"lattice[l_] := Join[Flatten[Table[{l (i - 1) + j, l (i - 1) + j + 1}, {i, l}, {j, l - 1}], 1], Flatten[Table[{l (i - 1) + j, l i + j}, {i, l - 1}, {j, l}], 1]];
closedQ[n_, edges_, s_] := AllTrue[Range[n], s[[#]] == 1 || EvenQ[Count[edges, {#, k_} | {k_, #} /; s[[k]] == 1]] &];
l3 = lattice[3];
cCliff = parities[numCircuit[9, l3, ConstantArray[Pi/4, 12], rnd[9, 0, 3]]];
check[\"D-01  even-cut rule, Eq. (D1): c_S is nonzero only on closed sets (3 x 3 lattice, all 512 sets)\", AllTrue[Range[512], Abs[cCliff[[#]]] < 10^-20 || closedQ[9, l3, bits[9][[#]]] &]]",
"smin[l_] := Min[Total /@ Select[Rest[bits[l^2]], closedQ[l^2, lattice[l], #] &]];
check[\"D-02  smallest closed set on the L x L lattice has size L, for L = 2, 3, 4\", {smin[2], smin[3], smin[4]} == {2, 3, 4}]",
"check[\"D-03  Z_0 = 2^n sum p0^2 = sum c_S^2, Eq. (D3)\", zeroQ[Expand[16 Total[p04^2] - Total[c4^2]]]]",
"path6 = Table[{j, j + 1}, {j, 5}];
c6 = parities[numCircuit[6, path6, rnd[5, 0.1, 0.6], rnd[6, 0.1, 0.6]]];
check[\"D-04  c of a union of separated sets is the product, Appendix D 2\", Abs[c6[[index[6, {1, 4}]]] - c6[[index[6, {1}]]] c6[[index[6, {4}]]]] < 10^-20 && Abs[c6[[index[6, {1, 2, 5, 6}]]] - c6[[index[6, {1, 2}]]] c6[[index[6, {5, 6}]]]] < 10^-20]",
"budgetQ[n_, edges_, set_, d_] := With[{c = parities[numCircuit[n, edges, rnd[Length[edges], 0.1, 0.6], rnd[n, 0.1, 0.6]]]}, With[{z = Total[c^2], cj = Table[c[[index[n, {j}]]], {j, n}]}, z >= Product[1 + cj[[j]]^2, {j, set}] && Product[1 + cj[[j]]^2, {j, set}] >= (1 + Min[cj^2])^Ceiling[n/(d^2 + 1)]]];
ring8 = Table[{j, Mod[j, 8] + 1}, {j, 8}];
check[\"D-05  Z_0 >= prod (1 + c_j^2) >= (1 + c_min^2)^ceil(n/(d^2+1)), Eq. (D4)\", budgetQ[9, l3, {1, 9}, 4] && budgetQ[8, ring8, {1, 5}, 2] && budgetQ[6, path6, {1, 4}, 2]]",
"kl2[x_, y_] := x Log[x/y] + (1 - x) Log[(1 - x)/(1 - y)];
klFull[p_, r_] := Total[p Log[p/r]];
sBit[u_] := (1 - c4n (1 - 2 u))/2;
check[\"S1-01  two-sided bound on the relative entropy, Eq. (S2), 2000 random pairs\", AllTrue[Table[With[{u = pair[]}, With[{k = klFull[model[p04n, u[[1]]], model[p04n, u[[2]]]]}, Mean[MapThread[kl2, {sBit[u[[1]]], sBit[u[[2]]]}]] <= k + 10^-20 && k <= Total[MapThread[kl2, u]] + 10^-20]], {2000}], TrueQ]]",
"sOne = (1 - c (1 - 2 q))/2;
lossOne = -(st Log[sOne] + (1 - st) Log[1 - sOne]);
check[\"S1-02  the likelihood loss, Eq. (S3), is stationary at Eq. (5) and convex\", Simplify[(q /. First[Solve[D[lossOne, q] == 0, q]]) - (1 - (1 - 2 st)/c)/2] === 0 && Simplify[D[lossOne, {q, 2}] - c^2 (st/sOne^2 + (1 - st)/(1 - sOne)^2)] === 0]",
"check[\"S1-03  kl(a||b) <= (a - b)^2/(b (1 - b)), 5000 random pairs\", AllTrue[Table[With[{x = RandomReal[{0.001, 0.999}], y = RandomReal[{0.001, 0.999}]}, kl2[x, y] <= (x - y)^2/(y (1 - y)) + 10^-12], {5000}], TrueQ]]",
"check[\"S1-04  TV <= Sqrt[KL/2] between two models, 2000 random pairs\", AllTrue[Table[With[{u = pair[]}, tv[model[p04n, u[[1]]], model[p04n, u[[2]]]] <= Sqrt[klFull[model[p04n, u[[1]]], model[p04n, u[[2]]]]/2] + 10^-20], {2000}], TrueQ]]",
"cutTerms[set_] := Join[Table[If[Length[Intersection[g4[[e]], set]] == 1, {g4[[e]], cos2[av[[e]]], sin2[av[[e]]]}, Nothing], {e, 5}], Table[{{j}, cos2[fv[[j]]], sin2[fv[[j]]]}, {j, set}]];",
"cutFormula[set_] := With[{t = cutTerms[set]}, Mean[Table[Product[w[[2]] - I w[[3]] Product[s[[v]], {v, w[[1]]}], {w, t}], {s, 1 - 2 bits[4]}]]];
check[\"A-23  cut-term formula for c_S, Eq. (A33), all 15 sets\", zeroQ[Table[c4[[index[4, set]]] - cutFormula[set], {set, subsets4}]]]",
"evenQ[sub_] := AllTrue[Tally[Flatten[sub[[All, 1]]]], EvenQ[#[[2]]] &];
evenFormula[set_] := With[{t = cutTerms[set]}, Total[Table[If[evenQ[sub], (-1)^(Length[sub]/2) Product[w[[3]], {w, sub}] Product[w[[2]], {w, Complement[t, sub]}], 0], {sub, Subsets[t]}]]];
check[\"A-24  even-subgraph expansion, Eq. (A34), all 15 sets\", zeroQ[Table[c4[[index[4, set]]] - evenFormula[set], {set, subsets4}]]]",
"p4 = {{1, 2}, {2, 3}, {3, 4}}; bv = {b1, b2, b3};
conjP[x_] := (x /. Complex[u_, v_] :> Complex[u, -v]) /. Thread[Join[bv, fv] -> 1/Join[bv, fv]];
ampP = amplitudes[4, p4, bv, fv];
mP = Expand[parities[model[Expand[ampP conjP[ampP]], qv]]];
mp[set_] := mP[[index[4, set]]];
check[\"A-25  pair ratio, Eq. (A37): 1/cos^2(2 theta) on an edge, 1 + tan tan tan tan with a common neighbor, 1 at distance three\", zeroQ[mp[{2, 3}] cos2[b2]^2 - mp[{2}] mp[{3}]] && zeroQ[mp[{1, 3}] cos2[f1] cos2[f3] cos2[b1] cos2[b2] - mp[{1}] mp[{3}] (cos2[f1] cos2[f3] cos2[b1] cos2[b2] + sin2[f1] sin2[f3] sin2[b1] sin2[b2])] && zeroQ[mp[{1, 4}] - mp[{1}] mp[{4}]]]",
"extra = Table[(1 - (1 - 2 q0)/(1 - 2 qv[[j]]))/2, {j, 4}];
With[{pw = Array[w, 16]}, check[\"F-01  reduction to equal occupations\", zeroQ[Together[model[model[pw, qv], extra] - model[pw, {q0, q0, q0, q0}]]]]]",
"flipDist[n_, terms_] := Fold[Function[{p, t}, With[{k = index[n, t[[1]]]}, Table[(1 - t[[2]]) p[[x]] + t[[2]] p[[xorTable[n][[x, k]]]], {x, 2^n}]]], UnitVector[2^n, 1], terms];
sinSq[x_] := (1 - cos2[x])/2;
terms4 = Join[Table[{g4[[e]], sinSq[av[[e]]]}, {e, 5}], Table[{{j}, sinSq[fv[[j]]]}, {j, 4}]];
cFlip = parities[flipDist[4, terms4]];
check[\"S2-01  parities of the flip model are products of cos(2 angle) over the cut terms\", zeroQ[Table[cFlip[[index[4, set]]] - Product[w[[2]], {w, cutTerms[set]}], {set, subsets4}]]]",
"noPhase = Thread[fv -> 1];
flipPath = flipDist[4, Table[{p4[[e]], sinSq[bv[[e]]]}, {e, 3}]];
check[\"S2-02  flip model = circuit on a tree without vertex phases, and differs on the graph with cycles\", zeroQ[Expand[(ampP conjP[ampP]) /. noPhase] - flipPath] && tv[p04n, N[flipDist[4, terms4] /. Thread[av -> Exp[I th4]] /. Thread[fv -> Exp[I ph4]], 20]] > 10^-3]",
"check[\"C-01  compensation rate, Eq. (C1)\", Simplify[(1 - (1 - 2 qd) (1 - 2 (qt - qd)/(1 - 2 qd)))/2 - qt] === 0]",
"hOverK = 6.62607015*^-34/1.380649*^-23;
temp[f_, x_] := hOverK f/Log[(1 - x)/x];
check[\"G-01  5 GHz: 45, 52 and 69 mK\", Round[1000 temp[5.*^9, {0.005, 0.01, 0.03}]] == {45, 52, 69}]",
"dq[x_] := 0.1 x (1 - x) Log[(1 - x)/x];
shots[x_, c_] := (1 - c^2 (1 - 2 x)^2)/(4 c^2 dq[x]^2);
best = FindMinimum[shots[x, 0.5], {x, 0.2, 0.02, 0.48}];
check[\"G-02  4 x 10^4 and 3 x 10^5 bitstrings at q = 0.01, and 2 x 10^3 at the optimum near q = 0.17\", Round[shots[0.01, 0.5], 10^4] == 40000 && Round[shots[0.01, 0.2], 10^5] == 300000 && Round[best[[1]], 10^3] == 2000 && Abs[(x /. best[[2]]) - 0.17] < 0.01 && Abs[dq[0.01]/0.01 - 0.46] < 0.01]",
"uniform = Join[Thread[bv -> b], Thread[fv -> 1]];
pairSignal = (mp[{2, 3}] - mp[{2}] mp[{3}]) /. uniform;
check[\"G-03  m_jk - m_j m_k = r_j r_k cos^(d_j+d_k-2)(2 theta) sin^2(2 theta), Eq. (G2)\", zeroQ[pairSignal - (1 - 2 q2) (1 - 2 q3) cos2[b]^2 sin2[b]^2]]",
"sig[t_, d_] := Cos[2 t]^(d - 2) Sin[2 t]^2;
opt[d_] := ArcCos[Sqrt[1 - 2/d]]/2;
check[\"G-04  optimal angles Pi/8, about Pi/10, Pi/12 with signals 0.25, 0.15, 0.11\", AllTrue[{4, 6, 8}, (D[sig[t, #], t] /. t -> opt[#]) == 0 &] && opt[4] == Pi/8 && FullSimplify[opt[8] - Pi/12] == 0 && Abs[opt[6] - Pi/10] < 0.01 && Round[N[{sig[opt[4], 4], sig[opt[6], 6], sig[opt[8], 8]}], 0.01] == {0.25, 0.15, 0.11}]",
"probe = Sum[(1 + s1 rho1)/2 (1 + s2 rho2)/2 Cos[2 (phi + s1 x1 + s2 x2)], {s1, {1, -1}}, {s2, {1, -1}}];
check[\"G-05  coefficient of a probe next to polarized spectators, Eq. (G3)\", FullSimplify[probe - ComplexExpand[Re[Exp[2 I phi] (Cos[2 x1] + I rho1 Sin[2 x1]) (Cos[2 x2] + I rho2 Sin[2 x2])]]] === 0]",
"gp[m_] := Sum[Binomial[m, k] (1 - p)^(k (m - k)), {k, 0, m}];
alpha[n_] := Sum[Binomial[n, m] gp[m], {m, 0, n}]/2^n;
z0[edges_, th_, ph_] := 8 Total[Abs[amplitudes[3, edges, Exp[I N[th, 40]], Exp[I N[ph, 40]]]]^4];
phases3 = Tuples[{1, 3, 5, 7} Pi/8, 3];
graphMean[edges_] := Mean[Flatten[Table[z0[edges, sg Pi/8, ph], {sg, Tuples[{1, -1}, Length[edges]]}, {ph, phases3}]]];
exhaustive = Sum[p^Length[edges] (1 - p)^(3 - Length[edges]) graphMean[edges], {edges, Subsets[{{1, 2}, {2, 3}, {1, 3}}]}];
check[\"S4-01  fourth-moment formula, Eq. (S8), against the exhaustive ensemble average at n = 3\", Max[Abs[CoefficientList[exhaustive - alpha[3], p]]] < 10^-30]",
"blk = {{1, 2, 3}, {4, 5, 6}}; b6 = bits[6]; sg6 = 1 - 2 b6;
{thL, phL1, phL2} = rnd[3, 0.1, 1.2];
blockSign[s_, k_] := Times @@ s[[blk[[k]]]];
dEnc = Table[Exp[I (thL blockSign[s, 1] blockSign[s, 2] + phL1 blockSign[s, 1] + phL2 blockSign[s, 2])], {s, sg6}];
uEnc = hadamard[6] . DiagonalMatrix[dEnc] . hadamard[6]/64;
fanout = Normal[SparseArray[Table[{FromDigits[ReplacePart[x, {2 -> BitXor[x[[2]], x[[1]]], 3 -> BitXor[x[[3]], x[[1]]], 5 -> BitXor[x[[5]], x[[4]]], 6 -> BitXor[x[[6]], x[[4]]]}], 2] + 1, FromDigits[x, 2] + 1} -> 1, {x, b6}]]];
dL = Table[Exp[I (thL s[[1]] s[[4]] + phL1 s[[1]] + phL2 s[[4]])], {s, sg6}];
uL = hadamard[6] . DiagonalMatrix[dL] . hadamard[6]/64;
hOthers = KroneckerProduct @@ Table[If[MemberQ[{1, 4}, j], IdentityMatrix[2], {{1, 1}, {1, -1}}/Sqrt[2]], {j, 6}];
uLogical = hOthers . uL . hOthers;
check[\"S5-01  H D_enc H = F (U_L x 1) F, Eq. (S17)\", Max[Abs[uEnc - fanout . uLogical . fanout]] < 10^-20]",
"cEnc = parities[Abs[uEnc[[All, 1]]]^2];
check[\"S5-02  c_S = 1 for pairs inside a block, Eq. (S18)\", AllTrue[{{1, 2}, {1, 3}, {2, 3}, {4, 5}, {4, 6}, {5, 6}}, Abs[cEnc[[index[6, #]]] - 1] < 10^-20 &] && Abs[cEnc[[index[6, {1, 4}]]]] < 0.999]",
"q6 = rnd[6, 0.02, 0.3]; mEnc = parities[model[Abs[uEnc[[All, 1]]]^2, q6]];
pp[i_, j_] := mEnc[[index[6, {i, j}]]];
check[\"S5-03  q_i = (1 - Sqrt[m_ij m_ik/m_jk])/2, Eq. (S19)\", Abs[(1 - Sqrt[pp[1, 2] pp[1, 3]/pp[2, 3]])/2 - q6[[1]]] < 10^-20 && Abs[(1 - Sqrt[pp[5, 4] pp[5, 6]/pp[4, 6]])/2 - q6[[5]]] < 10^-20]",
"check[\"S5-04  P(at least b/2 of b bits flipped) <= (4 q (1 - q))^(b/2), for b up to 15\", AllTrue[Flatten[Table[Sum[Binomial[b, k] x^k (1 - x)^(b - k), {k, Ceiling[b/2], b}] <= (4 x (1 - x))^(b/2), {b, 3, 15}, {x, 1/100, 49/100, 1/100}]], TrueQ]]",
"Grid[Prepend[{If[#[[2]], \"PASS\", \"FAIL\"], #[[1]]} & /@ results, {\"\", ToString[Count[results, {_, True}]] <> \" of \" <> ToString[Length[results]] <> \" checks passed\"}], Alignment -> Left]"
};
Do[t0 = AbsoluteTime[]; res = TimeConstrained[ToExpression[cells[[k]]], 300, "TIMEOUT in input cell " <> ToString[k]]; If[StringQ[res], Print[res], If[AbsoluteTime[] - t0 > 5, Print["      (input cell ", k, " took ", Round[AbsoluteTime[] - t0, 0.1], " s)"]]], {k, Length[cells] - 1}];
Print[""]; Print[Count[results, {_, True}], " of ", Length[results], " checks passed"];
If[Count[results, {_, True}] < Length[results], Print["FAILED: ", Select[results, ! #[[2]] &][[All, 1]]]; Exit[1]]
