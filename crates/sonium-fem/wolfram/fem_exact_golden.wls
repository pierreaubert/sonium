(*! Wolfram Engine golden oracle for sonium-fem (50-digit precision).
   Generates fixtures/wolfram-fem-golden-v1.json.
   Run: wolframscript -file wolfram/fem_exact_golden.wls
*)

prec = 50;
fmt[x_] := ToString[NumberForm[N[x, prec], {prec, prec - 1}, ExponentFunction -> (Null &)]];
fmtSci[x_] := ToString[CForm[N[x, prec]]];
fmtReal[x_] := ToString[DecimalForm[N[Re[x], prec], {prec, 40}]];
fmtC[z_] := <|"re" -> fmtReal[Re[z]], "im" -> fmtReal[Im[z]]|>;
fmtMat[m_] := Map[fmtReal, m, {2}];

(* ------------------------------------------------------------------ *)
(* 1. Reference & affine P1 Triangle (0,0), (1,0), (0,1)              *)
(* ------------------------------------------------------------------ *)
p1TriN[xi_, eta_] := {1 - xi - eta, xi, eta};
p1TriGrad = {{-1, -1}, {1, 0}, {0, 1}};

p1TriRefM = Table[
  Integrate[p1TriN[xi, eta][[i]] * p1TriN[xi, eta][[j]], {xi, 0, 1}, {eta, 0, 1 - xi}],
  {i, 3}, {j, 3}
];
p1TriRefK = Table[
  Integrate[p1TriGrad[[i]] . p1TriGrad[[j]], {xi, 0, 1}, {eta, 0, 1 - xi}],
  {i, 3}, {j, 3}
];

(* General affine P1 triangle *)
triCoords = {{3/10, 2/10}, {17/10, 5/10}, {6/10, 14/10}};
triJ = Transpose[{triCoords[[2]] - triCoords[[1]], triCoords[[3]] - triCoords[[1]]}];
triDetJ = Abs[Det[triJ]];
triInvJT = Transpose[Inverse[triJ]];
triPhysGrad = Map[triInvJT . # &, p1TriGrad];
p1TriAffM = triDetJ * p1TriRefM;
p1TriAffK = Table[
  triDetJ * (1/2) * (triPhysGrad[[i]] . triPhysGrad[[j]]),
  {i, 3}, {j, 3}
];

(* ------------------------------------------------------------------ *)
(* 2. Reference P2 Triangle (6 nodes: 3 vertices + 3 edge midpoints)  *)
(* Ordering: v0(0,0), v1(1,0), v2(0,1), e01(1/2,0), e12(1/2,1/2), e20(0,1/2) *)
(* ------------------------------------------------------------------ *)
p2TriN[xi_, eta_] := Module[{l0 = 1 - xi - eta, l1 = xi, l2 = eta},
  {l0 (2 l0 - 1), l1 (2 l1 - 1), l2 (2 l2 - 1), 4 l0 l1, 4 l1 l2, 4 l2 l0}
];
p2TriGrad[xi_, eta_] := Table[D[p2TriN[xi, eta][[i]], {{xi, eta}}], {i, 6}];

p2TriRefM = Table[
  Integrate[p2TriN[xi, eta][[i]] * p2TriN[xi, eta][[j]], {xi, 0, 1}, {eta, 0, 1 - xi}],
  {i, 6}, {j, 6}
];
p2TriRefK = Table[
  Integrate[p2TriGrad[xi, eta][[i]] . p2TriGrad[xi, eta][[j]], {xi, 0, 1}, {eta, 0, 1 - xi}],
  {i, 6}, {j, 6}
];

(* ------------------------------------------------------------------ *)
(* 3. Warped (non-affine) Q1 Quadrilateral on [-1, 1]^2               *)
(* Vertices: (0,0), (1.3, 0.15), (1.1, 1.25), (-0.1, 0.95)            *)
(* ------------------------------------------------------------------ *)
q1N[xi_, eta_] := {
  (1 - xi) (1 - eta)/4,
  (1 + xi) (1 - eta)/4,
  (1 + xi) (1 + eta)/4,
  (1 - xi) (1 + eta)/4
};
q1Grad[xi_, eta_] = Table[D[q1N[xi, eta][[i]], {{xi, eta}}], {i, 4}];

warpedQuadCoords = {{0, 0}, {13/10, 15/100}, {11/10, 125/100}, {-1/10, 95/100}};
q1Map[xi_, eta_] = Sum[q1N[xi, eta][[a]] * warpedQuadCoords[[a]], {a, 4}];
q1Jac[xi_, eta_] = D[q1Map[xi, eta], {{xi, eta}}];
q1DetJ[xi_, eta_] = Simplify[Det[q1Jac[xi, eta]]];

(* Exact mass matrix (polynomial integrand) *)
q1WarpedM = Table[
  Integrate[q1N[xi, eta][[i]] * q1N[xi, eta][[j]] * q1DetJ[xi, eta], {xi, -1, 1}, {eta, -1, 1}],
  {i, 4}, {j, 4}
];

(* Stiffness matrix has rational integrand 1/detJ: compute to 50 digits via NIntegrate *)
q1KIntegrand[i_, j_, xi_?NumericQ, eta_?NumericQ] := Module[
  {jac, det, invJT, gi, gj},
  jac = q1Jac[xi, eta];
  det = Det[jac];
  invJT = Transpose[Inverse[jac]];
  gi = invJT . q1Grad[xi, eta][[i]];
  gj = invJT . q1Grad[xi, eta][[j]];
  (gi . gj) * Abs[det]
];

q1WarpedKUpper = Table[
  If[i <= j,
    NIntegrate[
      q1KIntegrand[i, j, xi, eta],
      {xi, -1, 1}, {eta, -1, 1},
      WorkingPrecision -> 55, AccuracyGoal -> 35, PrecisionGoal -> 35
    ],
    0
  ],
  {i, 4}, {j, 4}
];
q1WarpedK = Table[
  If[i <= j, q1WarpedKUpper[[i, j]], q1WarpedKUpper[[j, i]]],
  {i, 4}, {j, 4}
];

(* ------------------------------------------------------------------ *)
(* 4. General affine P1 Tetrahedron                                   *)
(* Vertices: (0.1,0.2,0.3), (1.2,0.3,0.1), (0.2,1.4,0.2), (0.3,0.1,1.5) *)
(* ------------------------------------------------------------------ *)
p1TetN[xi_, eta_, zeta_] := {1 - xi - eta - zeta, xi, eta, zeta};
p1TetGrad = {{-1, -1, -1}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
tetCoords = {{1/10, 2/10, 3/10}, {12/10, 3/10, 1/10}, {2/10, 14/10, 2/10}, {3/10, 1/10, 15/10}};
tetJ = Transpose[{tetCoords[[2]] - tetCoords[[1]], tetCoords[[3]] - tetCoords[[1]], tetCoords[[4]] - tetCoords[[1]]}];
tetDetJ = Abs[Det[tetJ]];
tetInvJT = Transpose[Inverse[tetJ]];
tetPhysGrad = Map[tetInvJT . # &, p1TetGrad];

p1TetRefM = Table[
  Integrate[p1TetN[xi, eta, zeta][[i]] * p1TetN[xi, eta, zeta][[j]],
    {xi, 0, 1}, {eta, 0, 1 - xi}, {zeta, 0, 1 - xi - eta}],
  {i, 4}, {j, 4}
];
p1TetAffM = tetDetJ * p1TetRefM;
p1TetAffK = Table[
  tetDetJ * (1/6) * (tetPhysGrad[[i]] . tetPhysGrad[[j]]),
  {i, 4}, {j, 4}
];

(* ------------------------------------------------------------------ *)
(* 5. 1D Helmholtz waveguide with Robin impedance BC                  *)
(*    -p''(x) - k^2 p(x) = 0 on [0, 1]                                *)
(*    p(0) = 1,   p'(1) + alpha * p(1) = 0,   alpha = -I * k / Z      *)
(*    k = 5/2 = 2.5,   Z = 13/10 + (4/10) I                           *)
(* ------------------------------------------------------------------ *)
kWave = 5/2;
zImp = 13/10 + (4/10) I;
alphaRobin = -I * kWave / zImp;

sol1D = DSolveValue[
  {-p''[x] - kWave^2 p[x] == 0, p[0] == 1, p'[1] + alphaRobin * p[1] == 0},
  p[x], x
];
waveguideXs = {2/10, 4/10, 6/10, 8/10, 1};
waveguidePts = Map[
  <|"x" -> fmtReal[#], "p" -> fmtC[sol1D /. x -> #]|> &,
  waveguideXs
];

(* ------------------------------------------------------------------ *)
(* 6. 2D Poisson & Helmholtz eigenmode on [0, 1]^2                    *)
(*    u(x, y) = Sin[Pi x] Sin[Pi y]                                   *)
(*    -Delta u = 2 Pi^2 u,   (-Delta - k^2) u = (2 Pi^2 - k^2) u      *)
(* ------------------------------------------------------------------ *)
uExact[x_, y_] := Sin[Pi x] Sin[Pi y];
uL2 = Sqrt[Integrate[uExact[x, y]^2, {x, 0, 1}, {y, 0, 1}]];
uH1Semi = Sqrt[Integrate[D[uExact[x, y], x]^2 + D[uExact[x, y], y]^2, {x, 0, 1}, {y, 0, 1}]];
eigenPts = Map[
  <|"x" -> fmtReal[#[[1]]], "y" -> fmtReal[#[[2]]], "u" -> fmtReal[uExact[#[[1]], #[[2]]]]|> &,
  {{1/4, 1/4}, {1/2, 1/2}, {3/4, 1/4}, {1/3, 2/3}}
];

out = <|
  "meta" -> <|
    "engine" -> "Wolfram Engine " <> $Version,
    "precision_digits" -> prec,
    "script" -> "wolfram/fem_exact_golden.wls"
  |>,
  "p1_triangle_reference" -> <|
    "mass" -> fmtMat[p1TriRefM],
    "stiffness" -> fmtMat[p1TriRefK]
  |>,
  "p1_triangle_affine" -> <|
    "coords" -> Map[Map[fmtReal, #] &, triCoords],
    "det_j" -> fmtReal[triDetJ],
    "mass" -> fmtMat[p1TriAffM],
    "stiffness" -> fmtMat[p1TriAffK]
  |>,
  "p2_triangle_reference" -> <|
    "mass" -> fmtMat[p2TriRefM],
    "stiffness" -> fmtMat[p2TriRefK]
  |>,
  "q1_quad_warped" -> <|
    "coords" -> Map[Map[fmtReal, #] &, warpedQuadCoords],
    "mass" -> fmtMat[q1WarpedM],
    "stiffness" -> fmtMat[q1WarpedK]
  |>,
  "p1_tetrahedron_affine" -> <|
    "coords" -> Map[Map[fmtReal, #] &, tetCoords],
    "det_j" -> fmtReal[tetDetJ],
    "mass" -> fmtMat[p1TetAffM],
    "stiffness" -> fmtMat[p1TetAffK]
  |>,
  "helmholtz_1d_waveguide" -> <|
    "k" -> fmtReal[kWave],
    "z" -> fmtC[zImp],
    "alpha" -> fmtC[alphaRobin],
    "samples" -> waveguidePts
  |>,
  "square_eigenmode_2d" -> <|
    "k_helmholtz" -> fmtReal[kWave],
    "poisson_rhs_factor" -> fmtReal[2 Pi^2],
    "helmholtz_rhs_factor" -> fmtReal[2 Pi^2 - kWave^2],
    "l2_norm" -> fmtReal[uL2],
    "h1_seminorm" -> fmtReal[uH1Semi],
    "samples" -> eigenPts
  |>
|>;

outPath = FileNameJoin[{DirectoryName[$InputFileName], "..", "fixtures", "wolfram-fem-golden-v1.json"}];
Export[outPath, out, "RawJSON"];
Print["Wrote ", outPath];
