(* Wolfram arbitrary-precision Mie golden for sonium-wave.
 *
 * Independent oracle for the sphere-scattering references consumed by the
 * sonium-bem Phase C1 qualification gates: rigid (Neumann), soft
 * (Dirichlet) and impedance (Robin) exterior scattering coefficients
 * a_n in the convention
 *   p(r, th) = Sum_n (2n+1) i^n [j_n(kr) - a_n h_n^(1)(kr)] P_n(cos th),
 * penetrable fluid-sphere transmission coefficients (A_n, B_n) from the
 * exact 2x2 pressure/normal-velocity continuity system per mode, and the
 * rigid spherical-cavity radial solution for a centred point source.
 * Probe pressures are the same series summed here at working precision,
 * so the Rust replay checks both the coefficients and the field algebra.
 *
 * Conventions match sonium-wave analytical solutions_3d: unit incident
 * phasor exp(+i k z), exp(+i w t) time dependence, h_n^(1) = j_n + i y_n
 * (SphericalHankelH1), impedance coefficient
 *   a_n = [j_n'(ka) - I beta j_n(ka)] / [h_n'(ka) - I beta h_n(ka)]
 * with beta the normalized admittance. Dimensionless throughout: a = 1,
 * k = ka. Inputs are the exact binary64 values of the decimal strings in
 * the fixture (SetPrecision of the machine double), outputs are 30-digit
 * decimals that round-trip through binary64 parsing.
 *
 * Run from the repository root:
 *   wolframscript -file crates/sonium-wave/fixtures/mie_golden.wls \
 *     > crates/sonium-wave/fixtures/mie-golden-wolfram-v1.json
 * The checked-in fixture is replayed by tests/wolfram_mie_golden.rs; no
 * live engine is needed to run the test.
 *)
Off[General::munfl];

$MaxExtraPrecision = 500;
outPrec = 30;
workPrec = 50;

num[value_] := ToString[CForm[N[value, outPrec]]];
cpx[value_] := <|"re" -> num[Re[value]], "im" -> num[Im[value]]|>;
exact[s_String] := SetPrecision[ToExpression[s], workPrec + 10];

kaStrings = {"0.01", "0.1", "0.5", "1.0", "3.141592653589793",
  "4.493409457909064", "6.0", "8.0", "10.0"};
rStrings = {"1.0", "1.05", "2.4", "12.0"};
thetaStrings = {"0.0", "0.7", "1.5707963267948966", "2.5",
  "3.141592653589793"};

(* Generous fixed truncation: the farthest probe needs n beyond kr. *)
nTerms[ka_, krMax_] := Ceiling[Max[N[ka], N[krMax]]] + 50;

jTab[nmax_, x_] := Table[SphericalBesselJ[n, x], {n, 0, nmax}];
yTab[nmax_, x_] := Table[SphericalBesselY[n, x], {n, 0, nmax}];

(* Argument derivatives from f_n'(x) = f_{n-1}(x) - (n+1)/x f_n(x),
   with j_{-1}(x) = Cos[x]/x and y_{-1}(x) = Sin[x]/x. *)
derivTab[tab_, x_, minusOne_] := Table[
  (If[n == 0, minusOne, tab[[n]]]) - (n + 1)/x tab[[n + 1]],
  {n, 0, Length[tab] - 1}];

exteriorCase[bc_, beta_, kaString_] := Module[
  {ka, krMax, nmax, jt, yt, jp, yp, coeffs, probes, rs, thetas},
  ka = exact[kaString];
  rs = exact /@ rStrings;
  thetas = exact /@ thetaStrings;
  krMax = ka Max[rs];
  nmax = nTerms[ka, krMax] - 1;
  jt = jTab[nmax, ka];
  yt = yTab[nmax, ka];
  jp = derivTab[jt, ka, Cos[ka]/ka];
  yp = derivTab[yt, ka, Sin[ka]/ka];
  coeffs = Table[
    Module[{j = jt[[n + 1]], y = yt[[n + 1]], dj = jp[[n + 1]],
      dy = yp[[n + 1]], h, dh},
      h = j + I y;
      dh = dj + I dy;
      Switch[bc,
        "rigid", dj/dh,
        "soft", j/h,
        "impedance", (dj - I beta j)/(dh - I beta h)]],
    {n, 0, nmax}];
  probes = Flatten[Table[
    Module[{kr = ka r, jr, yr, terms},
      jr = jTab[nmax, kr];
      yr = yTab[nmax, kr];
      terms = Table[
        (2 n + 1) I^n (jr[[n + 1]] -
          coeffs[[n + 1]] (jr[[n + 1]] + I yr[[n + 1]])),
        {n, 0, nmax}];
      Table[
        <|"r_over_a" -> num[r], "theta" -> num[th],
          "p" -> cpx[Sum[terms[[n + 1]] LegendreP[n, Cos[th]],
            {n, 0, nmax}]]|>,
        {th, thetas}]],
    {r, rs}], 1];
  <|"bc" -> bc,
    "beta" -> If[bc === "impedance", cpx[beta], Null],
    "ka" -> kaString, "num_terms" -> nmax + 1,
    "coefficients" -> (cpx /@ coeffs), "probes" -> probes|>
];

transmissionCase[kaString_] := Module[
  {kae, kai, rhoE, rhoI, ratio, nmax, extCoeffs, intCoeffs,
   thetas, extProbes, intProbes, ifProbes, omega},
  kae = exact[kaString];
  ratio = exact["1.4291666666666667"]; (* binary64 of 343/240 *)
  kai = kae ratio;
  rhoE = exact["1.21"];
  rhoI = exact["2.4"];
  nmax = nTerms[kai, 12 kae] - 1;
  thetas = exact /@ thetaStrings;
  {extCoeffs, intCoeffs} = Transpose[Table[
    Module[{inc = (2 n + 1) I^n, je, ji, he, dje, dji, dhe, sol},
      je = SphericalBesselJ[n, kae];
      ji = SphericalBesselJ[n, kai];
      he = SphericalHankelH1[n, kae];
      dje = D[SphericalBesselJ[n, t], t] /. t -> kae;
      dji = D[SphericalBesselJ[n, t], t] /. t -> kai;
      dhe = D[SphericalHankelH1[n, t], t] /. t -> kae;
      sol = LinearSolve[
        {{he, -ji},
         {(kae/rhoE) dhe, -(kai/rhoI) dji}},
        {-inc je, -(kae/rhoE) inc dje}];
      sol],
    {n, 0, nmax}]];
  extProbes = Flatten[Table[
    Table[
      <|"r_over_a" -> num[r], "theta" -> num[th],
        "p" -> cpx[Sum[
          ((2 n + 1) I^n SphericalBesselJ[n, kae r] +
            extCoeffs[[n + 1]] SphericalHankelH1[n, kae r])*
            LegendreP[n, Cos[th]], {n, 0, nmax}]]|>,
      {th, thetas}],
    {r, exact /@ {"1.0", "2.4", "12.0"}}], 1];
  intProbes = Flatten[Table[
    Table[
      <|"r_over_a" -> num[r], "theta" -> num[th],
        "p" -> cpx[Sum[
          intCoeffs[[n + 1]] SphericalBesselJ[n, kai r]*
            LegendreP[n, Cos[th]], {n, 0, nmax}]]|>,
      {th, thetas}],
    {r, exact /@ {"0.3", "0.7", "1.0"}}], 1];
  omega = 343 kae; (* a = 1, exterior sound speed 343 m/s *)
  ifProbes = Table[
    Module[{dpdr},
      dpdr = kae Sum[
        ((2 n + 1) I^n (D[SphericalBesselJ[n, t], t] /. t -> kae) +
          extCoeffs[[n + 1]] (D[SphericalHankelH1[n, t], t] /. t -> kae))*
          LegendreP[n, Cos[th]], {n, 0, nmax}];
      <|"theta" -> num[th],
        "p" -> cpx[Sum[
          ((2 n + 1) I^n SphericalBesselJ[n, kae] +
            extCoeffs[[n + 1]] SphericalHankelH1[n, kae])*
            LegendreP[n, Cos[th]], {n, 0, nmax}]],
        "vn" -> cpx[dpdr/(I omega rhoE)]|>],
    {th, thetas}];
  <|"exterior_ka" -> kaString,
    "interior_over_exterior_wavenumber" -> "1.4291666666666667",
    "exterior_density" -> "1.21", "interior_density" -> "2.4",
    "angular_frequency_over_exterior_ka" -> "343.0",
    "num_terms" -> nmax + 1,
    "exterior_coefficients" -> (cpx /@ extCoeffs),
    "interior_coefficients" -> (cpx /@ intCoeffs),
    "exterior_probes" -> extProbes, "interior_probes" -> intProbes,
    "interface_probes" -> ifProbes|>
];

cavityCase[kaString_] := Module[{ka, probes},
  ka = exact[kaString];
  probes = Table[
    <|"r_over_a" -> num[r],
      "p" -> cpx[(I ka/(4 Pi))*
        (SphericalHankelH1[0, ka r] -
          (SphericalHankelH1[1, ka]/SphericalBesselJ[1, ka])*
            SphericalBesselJ[0, ka r])]|>,
    {r, exact /@ {"0.3", "0.6", "1.0"}}];
  <|"ka" -> kaString, "probes" -> probes|>
];

exterior = Join[
  exteriorCase["rigid", 0, #] & /@ kaStrings,
  exteriorCase["soft", 0, #] & /@ kaStrings,
  exteriorCase["impedance", exact["1.0"], #] & /@ kaStrings,
  exteriorCase["impedance",
    exact["0.4"] + I exact["0.25"], #] & /@ kaStrings];
transmission = transmissionCase /@ {"0.75", "2.0"};
cavity = cavityCase /@ {"0.8", "1.7", "2.6"};

payload = <|
  "schema" -> "sonium-wave.mie-golden-wolfram.v1",
  "case_id" -> "mie-sphere-fields-rigid-soft-impedance-transmission-cavity-v1",
  "precision_digits" -> workPrec,
  "generator" -> StringJoin["Wolfram Engine ", $Version,
    " arbitrary-precision Mie golden (fixtures/mie_golden.wls)"],
  "conventions" -> <|
    "geometry" -> "unit sphere a=1, k=ka, incident exp(+i k z), exp(+i w t)",
    "exterior_series" -> "p = Sum (2n+1) i^n [j_n(kr) - a_n h1_n(kr)] P_n(cos th)",
    "transmission_series" -> "p_e = Sum [I_n j_n + A_n h1_n] P_n; p_i = Sum B_n j_n P_n; vn = (dp/dr)/(i w rho_e), w = 343 ka_e",
    "cavity" -> "p = (i k/4pi)[h1_0(kr) - (h1_0'(ka)/j_0'(ka)) j_0(kr)], centred unit point source",
    "inputs" -> "exact binary64 values of the decimal strings",
    "outputs" -> "50-digit evaluation, 30-digit decimal strings"|>,
  "exterior" -> exterior,
  "transmission" -> transmission,
  "cavity" -> cavity
|>;

WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
