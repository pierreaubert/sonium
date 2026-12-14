(* Extended Wolfram 60-digit exact sin/cos golden oracle for sonium-fastmath.
 *
 * Covers extreme edge cases beyond fixtures/wolfram-golden-v1.json:
 *   1. High-cancellation near-multiples of pi/2 (2^22, 2^50, 1e100, 1e300,
 *      and rational approximations near k*pi/2).
 *   2. Cody-Waite crossover boundary values around +/-1000 and +/-1e8
 *      (exact binary64 neighbors via 2^(e-52) spacing).
 *   3. Subnormal f64 and f32 inputs (2^-1074, 1e-320, 2^-1022, 2^-149, 1e-42).
 *   4. Large-angle f32 inputs where f32 ULP > 2*pi (2^26, 2^30, 1e10, 1e20,
 *      1e38, FLT_MAX = (2 - 2^-23)*2^127) evaluated at their exact binary32
 *      rational values.
 *
 * Run from the repository root once Wolfram Engine is activated:
 *   wolframscript -file crates/sonium-fastmath/wolfram/extended_sincos_golden.wls \
 *     > crates/sonium-fastmath/fixtures/wolfram-extended-golden-v1.json
 *
 * Do NOT overwrite fixtures/wolfram-golden-v1.json with this script.
 *)
Off[General::munfl];

$MaxExtraPrecision = 1000;
outPrec = 60;
workPrec = 120;

(* 60-significant-digit decimal strings without backtick precision marks. *)
num60[value_] := ToString[CForm[N[value, outPrec]]];
(* Correctly rounded binary64 and binary32 representations. *)
rounded64[value_] := N[value, MachinePrecision];

entry64[name_, exactInput_] := Module[{sExact, cExact},
  sExact = N[Sin[exactInput], workPrec];
  cExact = N[Cos[exactInput], workPrec];
  <|
    "name" -> name,
    "precision" -> "f64",
    "x_exact_60" -> num60[exactInput],
    "sin_exact_60" -> num60[sExact],
    "cos_exact_60" -> num60[cExact],
    "sin_f64" -> ToString[CForm[N[rounded64[sExact], 30]]],
    "cos_f64" -> ToString[CForm[N[rounded64[cExact], 30]]]
  |>
];

(* Exact binary32 rational value: round target to 24-bit significand. *)
toExactF32[val_] := Module[{m, e},
  If[val == 0, Return[0]];
  {m, e} = MantissaExponent[N[Abs[val], 40], 2];
  Sign[val] * Round[m * 2^24] * 2^(e - 24)
];

entry32[name_, exactF32Input_] := Module[{sExact, cExact},
  sExact = N[Sin[exactF32Input], workPrec];
  cExact = N[Cos[exactF32Input], workPrec];
  <|
    "name" -> name,
    "precision" -> "f32",
    "x_exact_60" -> num60[exactF32Input],
    "sin_exact_60" -> num60[sExact],
    "cos_exact_60" -> num60[cExact],
    "sin_f32_rounded" -> ToString[CForm[N[toExactF32[sExact], 17]]],
    "cos_f32_rounded" -> ToString[CForm[N[toExactF32[cExact], 17]]]
  |>
];

(* Adjacent binary64 values around the nearest double to target via exact
   rational spacing 2^(e-52). *)
neighbors64[name_, target_, offsets_List] := Module[{d, exact, sp},
  d = N[target, MachinePrecision];
  exact = SetPrecision[d, Infinity];
  sp = 2^(Exponent[d, 2] - 52);
  Table[
    entry64[name <> "_ulp_" <> ToString[off], exact + off * sp],
    {off, offsets}
  ]
];

(* Near-multiple of pi/2 at binary64 scale around a large integer k. *)
nearPiOver2[name_, k_] := neighbors64[name, k * Pi / 2, {-2, -1, 0, 1, 2}];

cases64 = Join[
  (* 1. Subnormals and tiny normals *)
  {
    entry64["f64_subnormal_min", 2^-1074],
    entry64["f64_subnormal_min_neg", -2^-1074],
    entry64["f64_subnormal_1e_320", SetPrecision[1.0*^-320, Infinity]],
    entry64["f64_subnormal_max", 2^-1022 - 2^-1074],
    entry64["f64_min_positive", 2^-1022]
  },

  (* 2. Cody-Waite crossover boundary (+/-1000) and mid-range boundary (+/-1e8) *)
  neighbors64["cw_pos_1000", 1000, {-2, -1, 0, 1, 2}],
  neighbors64["cw_neg_1000", -1000, {-2, -1, 0, 1, 2}],
  neighbors64["mid_pos_1e8", 10^8, {-2, -1, 0, 1, 2}],
  neighbors64["mid_neg_1e8", -10^8, {-2, -1, 0, 1, 2}],

  (* 3. High-cancellation angles & large powers of two *)
  nearPiOver2["near_kpi2_637", 637],
  nearPiOver2["near_kpi2_63661977", 63661977],
  {
    entry64["pow2_22", 2^22],
    entry64["pow2_50", 2^50],
    (* Known high-cancellation binary64 angle near a multiple of pi/2:
       k = 398159500668499 (floor(2^50 * 2/pi)) *)
    entry64["huge_1e100_exact_f64", SetPrecision[10.^100, Infinity]],
    entry64["huge_1e300_exact_f64", SetPrecision[10.^300, Infinity]],
    entry64["f64_max", 2^1024 - 2^971]
  },
  nearPiOver2["near_kpi2_pow2_22", Floor[2^22 * 2 / Pi]],
  nearPiOver2["near_kpi2_pow2_50", Floor[2^50 * 2 / Pi]]
];

cases32 = {
  (* 4. f32 subnormals, boundary, and large angles where f32 ULP > 2*pi *)
  entry32["f32_subnormal_min", 2^-149],
  entry32["f32_subnormal_1e_42", toExactF32[10^-42]],
  entry32["f32_min_positive", 2^-126],
  entry32["f32_cw_1000", 1000],
  entry32["f32_cw_1000_up", 1000 + 2^-14],
  entry32["f32_pow2_26", 2^26],
  entry32["f32_pow2_30", 2^30],
  entry32["f32_1e10", toExactF32[10^10]],
  entry32["f32_1e20", toExactF32[10^20]],
  entry32["f32_1e38", toExactF32[10^38]],
  entry32["f32_max", (2 - 2^-23) * 2^127]
};

payload = <|
  "schema" -> "sonium-fastmath.wolfram-extended-golden.v1",
  "precision_digits" -> outPrec,
  "working_precision_digits" -> workPrec,
  "generator" -> StringJoin["Wolfram Engine ", $Version, " extended 60-digit sin/cos golden"],
  "cases" -> Join[cases64, cases32]
|>;

WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
