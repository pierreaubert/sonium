(* Wolfram Engine arbitrary-precision edge-case golden for sonium-wave.
 *
 * Emits 50-digit reference values for edge-case regimes of:
 *   - Spherical Bessel j_n, y_n, derivatives j_n', y_n', and Hankel h_n^(1)
 *     at tiny Rayleigh arguments (1e-10, 1e-7, 1e-4), roots of j_0 (Pi, 10 Pi),
 *     and large oscillatory arguments (100, 500) up to order 24.
 *   - Legendre polynomials P_n and derivatives P'_n at and near the poles
 *     x = +-1, x = +-(1 - 1e-12), and x = 0.
 *   - 3D rigid sphere Mie scattering (pressure & RCS) from ka = 1e-4 to ka = 25.
 *   - 2D rigid cylinder scattering (pressure & cross-section) from ka = 1e-3 to ka = 8.
 *   - 2D & 3D Helmholtz Green's functions (G_3d, G_2d, normal & hypersingular).
 *
 * Run from repository root:
 *   wolframscript -file sonium/crates/sonium-wave/wolfram/wave_edge_cases.wls \
 *     > sonium/crates/sonium-wave/fixtures/wolfram-wave-edge-v1.json
 *)
Off[General::munfl];
$MaxExtraPrecision = 500;

prec = 50;
num[value_] := ToString[CForm[N[value, prec]]];
cpx[value_] := <|
  "re" -> num[Re[value]],
  "im" -> num[Im[value]]
|>;

(* ------------------------------------------------------------------------- *)
(* 1. Spherical Bessel / Hankel edge cases                                   *)
(* ------------------------------------------------------------------------- *)
sphJ[n_, x_] := SphericalBesselJ[n, x];
sphY[n_, x_] := SphericalBesselY[n, x];
sphJd[n_, x_] := D[SphericalBesselJ[n, \[FormalX]], \[FormalX]] /. \[FormalX] -> x;
sphYd[n_, x_] := D[SphericalBesselY[n, \[FormalX]], \[FormalX]] /. \[FormalX] -> x;

sphericalSpecs = {
  {"tiny_1e-10", 10^-10, 10},
  {"cancel_1e-7", 10^-7, 12},
  {"rayleigh_1e-4", 10^-4, 15},
  {"small_1e-2", 10^-2, 20},
  {"root_pi", Pi, 20},
  {"root_10pi", 10*Pi, 25},
  {"large_100", 100, 25},
  {"large_500", 500, 25}
};

evalSpherical[{name_, xExact_, order_}] := Module[{xc = N[xExact, prec + 20], ns = Range[0, order - 1]},
  <|
    "name" -> name,
    "x" -> num[xExact],
    "order" -> order,
    "j" -> Table[num[sphJ[n, xc]], {n, ns}],
    "y" -> Table[num[sphY[n, xc]], {n, ns}],
    "j_derivative" -> Table[num[sphJd[n, xc]], {n, ns}],
    "y_derivative" -> Table[num[sphYd[n, xc]], {n, ns}]
  |>
];

(* ------------------------------------------------------------------------- *)
(* 2. Legendre polynomials & derivatives near poles                          *)
(* ------------------------------------------------------------------------- *)
legendreSpecs = {
  {"pole_plus_1", 1},
  {"pole_minus_1", -1},
  {"near_plus_1", 1 - 10^-12},
  {"near_minus_1", -1 + 10^-12},
  {"zero", 0}
};
legendreOrder = 16;

evalLegendre[{name_, xExact_}] := Module[{xc = N[xExact, prec + 20], ns = Range[0, legendreOrder - 1]},
  <|
    "name" -> name,
    "x" -> num[xExact],
    "order" -> legendreOrder,
    "p" -> Table[num[LegendreP[n, xc]], {n, ns}],
    "p_derivative" -> Table[
      num[D[LegendreP[n, \[FormalX]], \[FormalX]] /. \[FormalX] -> xc],
      {n, ns}
    ]
  |>
];

(* ------------------------------------------------------------------------- *)
(* 3. 3D Rigid Sphere Mie Scattering (pressure & RCS)                        *)
(* ------------------------------------------------------------------------- *)
mieCoeff[n_, ka_] := Module[{jp, yp, hp},
  jp = sphJd[n, ka];
  yp = sphYd[n, ka];
  hp = jp + I*yp;
  jp / hp
];

miePressure[k_, a_, nTerms_, r_, theta_] := Module[{ka = k*a, kr = k*r, ct = Cos[theta]},
  Sum[
    Module[{an = mieCoeff[n, ka], jn = sphJ[n, kr], hn = sphJ[n, kr] + I*sphY[n, kr]},
      (2*n + 1) * I^n * (jn - an * hn) * LegendreP[n, ct]
    ],
    {n, 0, nTerms - 1}
  ]
];

mieRcs[k_, a_, nTerms_] := Module[{ka = k*a},
  (4*Pi / k^2) * Sum[(2*n + 1) * Abs[mieCoeff[n, ka]]^2, {n, 0, nTerms - 1}]
];

mieSpecs = {
  {"rayleigh_1e-4", 10^-4, 1, 12, {1, 2}, {0, Pi/2, Pi}},
  {"rayleigh_1e-2", 10^-2, 1, 15, {1, 2}, {0, Pi/2, Pi}},
  {"mie_1", 1, 1, 25, {1, 2, 5}, {0, Pi/4, Pi/2, Pi}},
  {"mie_5", 5, 1, 40, {1, 2}, {0, Pi/2, Pi}},
  {"geo_15", 15, 1, 80, {2}, {0, Pi/2, Pi}}
};

evalMie[{name_, kExact_, aExact_, nTerms_, rList_, thetaList_}] := Module[
  {kc = N[kExact, prec + 20], ac = N[aExact, prec + 20], pts},
  pts = Flatten[
    Table[
      <|
        "r" -> num[rEx],
        "theta" -> num[thEx],
        "pressure" -> cpx[miePressure[kc, ac, nTerms, N[rEx, prec + 20], N[thEx, prec + 20]]]
      |>,
      {rEx, rList}, {thEx, thetaList}
    ],
    1
  ];
  <|
    "name" -> name,
    "k" -> num[kExact],
    "a" -> num[aExact],
    "num_terms" -> nTerms,
    "rcs" -> num[mieRcs[kc, ac, nTerms]],
    "points" -> pts
  |>
];

(* ------------------------------------------------------------------------- *)
(* 4. 2D Rigid Cylinder Scattering                                           *)
(* ------------------------------------------------------------------------- *)
cylCoeff[n_, ka_] := Module[{jp, yp, hp},
  jp = D[BesselJ[n, \[FormalX]], \[FormalX]] /. \[FormalX] -> ka;
  yp = D[BesselY[n, \[FormalX]], \[FormalX]] /. \[FormalX] -> ka;
  hp = jp + I*yp;
  -I^n * jp / hp
];

cylPressure[k_, a_, nTerms_, r_, theta_] := Module[{ka = k*a, kr = k*r},
  Exp[I*kr*Cos[theta]] + Sum[
    Module[{eps = If[n == 0, 1, 2], an = cylCoeff[n, ka], hn = BesselJ[n, kr] + I*BesselY[n, kr]},
      eps * an * hn * Cos[n*theta]
    ],
    {n, 0, nTerms - 1}
  ]
];

cylSigma[k_, a_, nTerms_] := Module[{ka = k*a},
  (4 / k) * Sum[If[n == 0, 1, 2] * Abs[cylCoeff[n, ka]]^2, {n, 0, nTerms - 1}]
];

cylSpecs = {
  {"rayleigh_1e-3", 10^-3, 1, 10, {1, 2}, {0, Pi/2, Pi}},
  {"mid_1", 1, 1, 20, {1, 2}, {0, Pi/3, Pi/2, Pi}},
  {"high_8", 8, 1, 35, {2}, {0, Pi/2, Pi}}
};

evalCyl[{name_, kExact_, aExact_, nTerms_, rList_, thetaList_}] := Module[
  {kc = N[kExact, prec + 20], ac = N[aExact, prec + 20], pts},
  pts = Flatten[
    Table[
      <|
        "r" -> num[rEx],
        "theta" -> num[thEx],
        "pressure" -> cpx[cylPressure[kc, ac, nTerms, N[rEx, prec + 20], N[thEx, prec + 20]]]
      |>,
      {rEx, rList}, {thEx, thetaList}
    ],
    1
  ];
  <|
    "name" -> name,
    "k" -> num[kExact],
    "a" -> num[aExact],
    "num_terms" -> nTerms,
    "cross_section" -> num[cylSigma[kc, ac, nTerms]],
    "points" -> pts
  |>
];

(* ------------------------------------------------------------------------- *)
(* 5. Helmholtz Green's functions (2D & 3D)                                  *)
(* ------------------------------------------------------------------------- *)
greenSpecs = {
  {"near_1e-6", 10^-6, 1},
  {"unit", 1, 2},
  {"high_kr_100", 2, 50},
  {"high_kr_1000", 10, 100}
};

evalGreen[{name_, rExact_, kExact_}] := Module[
  {rc = N[rExact, prec + 20], kc = N[kExact, prec + 20], g3, g2, dg3dr},
  g3 = Exp[I*kc*rc] / (4*Pi*rc);
  g2 = (I/4) * (BesselJ[0, kc*rc] + I*BesselY[0, kc*rc]);
  dg3dr = (I*kc - 1/rc) * g3;
  <|
    "name" -> name,
    "r" -> num[rExact],
    "k" -> num[kExact],
    "g3d" -> cpx[g3],
    "g2d" -> cpx[g2],
    "dg3d_dr" -> cpx[dg3dr]
  |>
];

payload = <|
  "schema" -> "sonium-wave.wolfram-edge-cases.v1",
  "precision_digits" -> prec,
  "generator" -> StringJoin["Wolfram Engine ", $Version],
  "spherical" -> Map[evalSpherical, sphericalSpecs],
  "legendre" -> Map[evalLegendre, legendreSpecs],
  "mie_3d" -> Map[evalMie, mieSpecs],
  "cylinder_2d" -> Map[evalCyl, cylSpecs],
  "greens" -> Map[evalGreen, greenSpecs]
|>;

WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
