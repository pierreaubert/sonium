(* Wolfram 50-digit golden oracle for sonium-materials.
 *
 * Run from the repository root:
 *   wolframscript -file crates/sonium-materials/wolfram/materials_golden.wls \
 *     > crates/sonium-materials/fixtures/wolfram-materials-golden-v1.json
 *)
Off[General::munfl];

$MaxExtraPrecision = 500;
prec = 50;
num[value_] := ToString[CForm[N[value, prec]]];

(* Exact rational inputs matching sonium-materials seed pack *)
airRho = 1204/1000;
airC = 343;
airK = 26/1000;
airCp = 1005;

cuRho = 8960;
cuE = 117*10^9;
cuNu = 34/100;
cuSigma = 596*10^5;
cuK = 401;
cuCp = 385;

mdfRho = 750;
mdfE = 35*10^8;
mdfNu = 25/100;
mdfK = 14/100;
mdfCp = 1700;

(* Elastic Lame constants from (E, nu) *)
lameLambda[e_, nu_] := e * nu / ((1 + nu) * (1 - 2 * nu));
lameMu[e_, nu_] := e / (2 * (1 + nu));
bulkK[e_, nu_] := e / (3 * (1 - 2 * nu));

(* Log-frequency interpolation between (f1, s1 + I l1) and (f2, s2 + I l2) *)
logFreqInterp[f_, f1_, s1_, l1_, f2_, s2_, l2_] := Module[{t},
  t = Log[f / f1] / Log[f2 / f1];
  {s1 * (1 - t) + s2 * t, l1 * (1 - t) + l2 * t}
];

(* Two-slice temperature-linear + log-frequency interpolation:
 * Slice 1 at T1 = 290 K: (10 Hz, 4e6 + 4e5 i) -> (1000 Hz, 8e6 + 1.2e6 i)
 * Slice 2 at T2 = 310 K: (10 Hz, 2e6 + 2e5 i) -> (1000 Hz, 5e6 + 7e5 i)
 * Query at f = 100 Hz, T = 295 K (weight = 1/4)
 *)
s1At100 = logFreqInterp[100, 10, 4*10^6, 4*10^5, 1000, 8*10^6, 12*10^5];
s2At100 = logFreqInterp[100, 10, 2*10^6, 2*10^5, 1000, 5*10^6, 7*10^5];
wT = (295 - 290) / (310 - 290);
cmLin = (1 - wT) * s1At100 + wT * s2At100;

(* Close-knot log-frequency interpolation: f1 = 100, f2 = 105, f = 102 *)
cmClose = logFreqInterp[102, 100, 5*10^6, 5*10^5, 105, 51*10^5, 52*10^4];

(* Piecewise-linear B-H curve: (0, 0), (1, 500), (3/2, 2000), (2, 12000) *)
bhSlope01 = (500 - 0) / (1 - 0);
bhSlope12 = (2000 - 500) / (3/2 - 1);
bhSlope23 = (12000 - 2000) / (2 - 3/2);

bhH[b_] := Which[
  Abs[b] <= 1, bhSlope01 * Abs[b],
  Abs[b] <= 3/2, 500 + bhSlope12 * (Abs[b] - 1),
  True, 2000 + bhSlope23 * (Abs[b] - 3/2)
];
bhDiff[b_] := Which[
  Abs[b] < 1, bhSlope01,
  Abs[b] < 3/2, bhSlope12,
  True, bhSlope23
];
bhReluct[b_] := If[b == 0, bhSlope01, bhH[b] / Abs[b]];

payload = <|
  "schema" -> "sonium-materials.wolfram-golden.v1",
  "precision_digits" -> prec,
  "generator" -> StringJoin["Wolfram Engine ", $Version, " materials golden"],
  "ambient" -> <|
    "air_impedance" -> num[airRho * airC],
    "air_diffusivity" -> num[airK / (airRho * airCp)]
  |>,
  "thermal_electric" -> {
    <|
      "id" -> "copper",
      "diffusivity" -> num[cuK / (cuRho * cuCp)],
      "resistivity" -> num[1 / cuSigma]
    |>,
    <|
      "id" -> "mdf-18mm",
      "diffusivity" -> num[mdfK / (mdfRho * mdfCp)]
    |>
  },
  "elastic_lame" -> {
    <|
      "id" -> "copper",
      "e_pa" -> num[cuE],
      "nu" -> num[cuNu],
      "lambda_pa" -> num[lameLambda[cuE, cuNu]],
      "mu_pa" -> num[lameMu[cuE, cuNu]],
      "bulk_k_pa" -> num[bulkK[cuE, cuNu]]
    |>,
    <|
      "id" -> "mdf-18mm",
      "e_pa" -> num[mdfE],
      "nu" -> num[mdfNu],
      "lambda_pa" -> num[lameLambda[mdfE, mdfNu]],
      "mu_pa" -> num[lameMu[mdfE, mdfNu]],
      "bulk_k_pa" -> num[bulkK[mdfE, mdfNu]]
    |>
  },
  "complex_modulus" -> <|
    "linear_295k_100hz" -> <|
      "storage_pa" -> num[cmLin[[1]]],
      "loss_pa" -> num[cmLin[[2]]]
    |>,
    "close_knot_102hz" -> <|
      "storage_pa" -> num[cmClose[[1]]],
      "loss_pa" -> num[cmClose[[2]]]
    |>
  |>,
  "bh_curve" -> {
    <|
      "b_t" -> num[0],
      "h_a_per_m" -> num[bhH[0]],
      "reluctivity" -> num[bhReluct[0]],
      "diff_reluctivity" -> num[bhDiff[0]]
    |>,
    <|
      "b_t" -> num[5/4],
      "h_a_per_m" -> num[bhH[5/4]],
      "reluctivity" -> num[bhReluct[5/4]],
      "diff_reluctivity" -> num[bhDiff[5/4]]
    |>,
    <|
      "b_t" -> num[-7/4],
      "h_a_per_m" -> num[bhH[-7/4]],
      "reluctivity" -> num[bhReluct[-7/4]],
      "diff_reluctivity" -> num[bhDiff[-7/4]]
    |>,
    <|
      "b_t" -> num[5/2],
      "h_a_per_m" -> num[bhH[5/2]],
      "reluctivity" -> num[bhReluct[5/2]],
      "diff_reluctivity" -> num[bhDiff[5/2]]
    |>
  }
|>;

WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
