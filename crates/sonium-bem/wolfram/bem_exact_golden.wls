#!/usr/bin/env wolframscript
(* Exact 50-digit Wolfram golden reference for sonium-bem cross-validation.
   Convention: exp(-i omega t), outgoing G(x, y) = exp(+i k |y - x|) / (4 pi |y - x|). *)

$HistoryLength = 0;
wp = 50;

fmtReal[x_] := ToString[NumberForm[N[Re[x], 20], {22, 18}, ExponentFunction -> (If[-4 <= # <= 6, Null, #] &)]];
toNum[x_] := N[x, 20];
toC[z_] := <|"re" -> toNum[Re[z]], "im" -> toNum[Im[z]]|>;

(* 1. Exact 3D Helmholtz Green's function and derivatives via symbolic Grad *)
greenExact[x_, y_, nx_, ny_, k_] := Module[
  {xv, yv, rExpr, gExpr, dgDnyExpr, dgDnxExpr, d2gExpr, rules, x1, x2, x3, y1, y2, y3},
  xv = {x1, x2, x3};
  yv = {y1, y2, y3};
  rExpr = Sqrt[(y1 - x1)^2 + (y2 - x2)^2 + (y3 - x3)^2];
  gExpr = Exp[I * k * rExpr] / (4 * Pi * rExpr);
  dgDnyExpr = Grad[gExpr, yv] . ny;
  dgDnxExpr = Grad[gExpr, xv] . nx;
  d2gExpr = Grad[dgDnyExpr, xv] . nx;
  rules = {
    x1 -> SetPrecision[x[[1]], wp], x2 -> SetPrecision[x[[2]], wp], x3 -> SetPrecision[x[[3]], wp],
    y1 -> SetPrecision[y[[1]], wp], y2 -> SetPrecision[y[[2]], wp], y3 -> SetPrecision[y[[3]], wp]
  };
  <|
    "x" -> N[x, 20],
    "y" -> N[y, 20],
    "nx" -> N[nx, 20],
    "ny" -> N[ny, 20],
    "k" -> toNum[k],
    "r" -> toNum[Norm[SetPrecision[y, wp] - SetPrecision[x, wp]]],
    "g" -> toC[gExpr /. rules],
    "dg_dny" -> toC[dgDnyExpr /. rules],
    "dg_dnx" -> toC[dgDnxExpr /. rules],
    "d2g_dnxdny" -> toC[d2gExpr /. rules]
  |>
];

unitVec[v_] := With[{vp = SetPrecision[v, wp]}, vp / Norm[vp]];

kernelCases = {
  (* Low k, aligned normals *)
  greenExact[{0, 0, 0}, {1/2, 0, 0}, unitVec[{0, 0, 1}], unitVec[{0, 0, 1}], 10^-4],
  (* Medium k, non-aligned non-coplanar normals *)
  greenExact[{1/10, -2/10, 3/10}, {13/10, 7/10, -4/10}, unitVec[{1, 2, -1}], unitVec[{-2, 1, 3}], 5/2],
  (* High k, near-distance *)
  greenExact[{0, 0, 0}, {1/1000, 2/1000, -1/1000}, unitVec[{3, -1, 2}], unitVec[{1, 4, -2}], 15],
  (* Orthogonal normals, moderate distance *)
  greenExact[{-1, 1/2, 0}, {3/10, -4/5, 6/5}, unitVec[{1, 0, 0}], unitVec[{0, 1, 0}], 7/10],
  (* Laplace limit k = 0 *)
  greenExact[{1/5, 2/5, -3/5}, {9/10, -1/5, 4/5}, unitVec[{1, -2, 2}], unitVec[{2, 1, -1}], 0]
};

(* 2. Exact analytical Laplace single-layer self-integral on planar triangles (Wilton 1984) *)
wiltonSingleLayer[verts_, x0_] := Module[
  {v, p, e1, e2, n, total, i, a, b, edge, len, t, m, p0, sm, sp, rm, rp},
  v = SetPrecision[verts, wp];
  p = SetPrecision[x0, wp];
  e1 = v[[2]] - v[[1]];
  e2 = v[[3]] - v[[1]];
  n = Cross[e1, e2];
  n = n / Norm[n];
  total = SetPrecision[0, wp];
  Do[
    a = v[[i]];
    b = v[[Mod[i, 3] + 1]];
    edge = b - a;
    len = Norm[edge];
    t = edge / len;
    m = Cross[t, n];
    p0 = (a - p) . m;
    sm = (a - p) . t;
    sp = (b - p) . t;
    rm = Norm[a - p];
    rp = Norm[b - p];
    If[Abs[p0] > 10^-40,
      total += p0 * Log[(rp + sp) / (rm + sm)]
    ],
    {i, 1, 3}
  ];
  total / (4 * Pi)
];

(* Cross-check Wilton formula on unit right triangle centroid with Duffy-transformed NIntegrate *)
unitTri = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
unitCentroid = {1/3, 1/3, 0};
wiltonCheck = wiltonSingleLayer[unitTri, unitCentroid];
(* Exact symbolic/numerical check by splitting into 3 polar sub-triangles around (1/3, 1/3) *)
subTriInt[va_, vb_] := Module[{da = va - {1/3, 1/3}, db = vb - {1/3, 1/3}, det},
  det = Abs[da[[1]]*db[[2]] - db[[1]]*da[[2]]];
  NIntegrate[
    det / (4 * Pi * Sqrt[((1 - s)*da[[1]] + s*db[[1]])^2 + ((1 - s)*da[[2]] + s*db[[2]])^2]),
    {s, 0, 1},
    WorkingPrecision -> 30, PrecisionGoal -> 20
  ]
];
nintCheck = subTriInt[{0, 0}, {1, 0}] + subTriInt[{1, 0}, {0, 1}] + subTriInt[{0, 1}, {0, 0}];
If[Abs[wiltonCheck - nintCheck] > 10^-18,
  Print["ERROR: Wilton check failed: wilton=", N[wiltonCheck, 20], " nint=", N[nintCheck, 20]];
  Exit[1];
];

wiltonCase[name_, verts_, x0_] := <|
  "name" -> name,
  "vertices" -> N[verts, 20],
  "source" -> N[x0, 20],
  "g0_integral" -> toNum[wiltonSingleLayer[verts, x0]]
|>;

triangleCases = {
  wiltonCase["unit_right_centroid", {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}, {1/3, 1/3, 0}],
  wiltonCase["unit_right_offcenter", {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}, {1/6, 1/6, 0}],
  wiltonCase["high_aspect_ratio_20_1", {{0, 0, 0}, {2, 0, 0}, {0, 1/10, 0}}, {2/3, 1/30, 0}],
  wiltonCase["scalene_3d_centroid", {{1/5, -3/10, 1/2}, {7/5, 1/10, 1/5}, {-1/10, 9/10, 11/10}}, {1/2, 7/30, 3/5}]
};

(* 3. Exact pulsating sphere & rigid sphere Mie scattering *)
a = SetPrecision[1/10, wp];
c = SetPrecision[343, wp];
rho = SetPrecision[121/100, wp];

pulsatingCase[kaVal_] := Module[
  {ka, k, omega, freq, pSurf, evals},
  ka = SetPrecision[kaVal, wp];
  k = ka / a;
  omega = k * c;
  freq = omega / (2 * Pi);
  (* Outgoing wave p(r) = A exp(i k r)/r with dp/dr = +i omega rho v_r => p(a) = -i omega rho a v_0 / (1 - i k a) *)
  pSurf = -I * omega * rho * a / (1 - I * ka);
  evals = Table[
    With[{r = rMult * a},
      <|
        "r" -> toNum[r],
        "pressure" -> toC[pSurf * (a / r) * Exp[I * k * (r - a)]]
      |>
    ],
    {rMult, {1, 2, 5}}
  ];
  <|
    "radius" -> toNum[a],
    "speed_of_sound" -> toNum[c],
    "density" -> toNum[rho],
    "ka" -> toNum[ka],
    "frequency_hz" -> toNum[freq],
    "surface_pressure" -> toC[pSurf],
    "field_evaluations" -> evals
  |>
];

pulsatingCases = {pulsatingCase[1/2], pulsatingCase[3/2]};

(* Rigid sphere plane wave scattering: p_inc = exp(i k z) *)
sphJ[n_, z_] := SphericalBesselJ[n, z];
sphH1[n_, z_] := SphericalHankelH1[n, z];
sphJp[n_, z_] := D[SphericalBesselJ[n, t], t] /. t -> z;
sphH1p[n_, z_] := D[SphericalHankelH1[n, t], t] /. t -> z;

rigidScatteringCase[kaVal_] := Module[
  {ka, k, omega, freq, rEval, kr, maxN, angles, evals},
  ka = SetPrecision[kaVal, wp];
  k = ka / a;
  omega = k * c;
  freq = omega / (2 * Pi);
  rEval = 2 * a;
  kr = k * rEval;
  maxN = 20;
  angles = {0, Pi/2, Pi};
  evals = Table[
    Module[{pTot, pInc, pScat, n},
      pInc = Exp[I * kr * Cos[theta]];
      pScat = Sum[
        -(2 n + 1) * I^n * (sphJp[n, ka] / sphH1p[n, ka]) * sphH1[n, kr] * LegendreP[n, Cos[theta]],
        {n, 0, maxN}
      ];
      pTot = pInc + pScat;
      <|
        "theta_rad" -> toNum[theta],
        "r" -> toNum[rEval],
        "p_incident" -> toC[pInc],
        "p_scattered" -> toC[pScat],
        "p_total" -> toC[pTot]
      |>
    ],
    {theta, angles}
  ];
  <|
    "radius" -> toNum[a],
    "speed_of_sound" -> toNum[c],
    "density" -> toNum[rho],
    "ka" -> toNum[ka],
    "frequency_hz" -> toNum[freq],
    "evaluations" -> evals
  |>
];

rigidCases = {rigidScatteringCase[1/2], rigidScatteringCase[1]};

payload = <|
  "schema_version" -> 1,
  "working_precision" -> wp,
  "convention" -> "exp(-i*omega*t), G(x,y) = exp(+i*k*|y-x|)/(4*pi*|y-x|)",
  "greens_kernels" -> kernelCases,
  "wilton_triangles" -> triangleCases,
  "pulsating_sphere" -> pulsatingCases,
  "rigid_sphere_scattering" -> rigidCases
|>;

outPath = FileNameJoin[{DirectoryName[$InputFileName], "..", "fixtures", "wolfram-bem-golden-v1.json"}];
CreateDirectory[DirectoryName[outPath], CreateIntermediateDirectories -> True];
Export[outPath, payload, "JSON"];
Print["Wrote ", outPath];
