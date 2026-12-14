(* Extended Wolfram exact-transform golden for sonium-fft.
 *
 * Emits 50-digit exact oracles for additional transform families beyond
 * fixtures/wolfram-golden-v1.json:
 *   - Bluestein prime complex DFT (N = 11, N = 13)
 *   - Odd and even real-input FFT half-spectra (N = 7, N = 8, N = 12)
 *   - DCT-III and DCT-IV (N = 8, N = 11)
 *   - DST-III and DST-IV (N = 8, N = 11)
 *   - 2D complex DFT (3 x 5 and 4 x 4, row-major flattened)
 *
 * Run from the repository root once Wolfram Engine is activated:
 *   wolframscript -file crates/sonium-fft/wolfram/extended_golden.wls \
 *     > crates/sonium-fft/fixtures/wolfram-extended-golden-v1.json
 *
 * Conventions (matching sonium-fft):
 * - Forward 1D DFT: X[k] = Sum_{j=0}^{N-1} x[j] Exp[-2 Pi I j k / N]
 * - Inverse 1D DFT (normalized): x[j] = (1/N) Sum_{k=0}^{N-1} X[k] Exp[+2 Pi I j k / N]
 * - Real FFT: bins k = 0..Floor[N/2] of forward DFT of real input
 * - DCT-III (inverse of unnormalized DCT-II, dct.rs):
 *     out[j] = (2/N) * (x[0]/2 + Sum_{k=1}^{N-1} x[k] Cos[Pi k (j + 1/2) / N])
 * - DCT-IV (unnormalized):
 *     out[k] = Sum_{j=0}^{N-1} x[j] Cos[Pi (j + 1/2) (k + 1/2) / N]
 * - DST-III (inverse of unnormalized DST-II, dct.rs):
 *     out[j] = Sum_{k=0}^{N-2} (2/N) x[k] Sin[Pi (j + 1/2) (k + 1) / N]
 *            + (1/N) x[N-1] Sin[Pi (j + 1/2) N / N]
 * - DST-IV (unnormalized):
 *     out[k] = Sum_{j=0}^{N-1} x[j] Sin[Pi (j + 1/2) (k + 1/2) / N]
 * - 2D DFT (rows x cols, row-major):
 *     Y[kr, kc] = Sum_{r=0}^{R-1} Sum_{c=0}^{C-1} X[r, c]
 *                 Exp[-2 Pi I (r kr / R + c kc / C)]
 *)
Off[General::munfl];

$MaxExtraPrecision = 500;
prec = 50;
workPrec = prec + 15;

num[value_] := ToString[CForm[N[value, prec]]];
cnum[z_] := <|"re" -> num[Re[z]], "im" -> num[Im[z]]|>;

dftMatrix[n_] := N[Table[
  Exp[-2*Pi*I*j*k/n], {k, 0, n - 1}, {j, 0, n - 1}
], workPrec];

dftCase[n_, vec_] := Module[{mat = dftMatrix[n], v = N[vec, workPrec], fwd, inv},
  fwd = mat . v;
  inv = (1/n)*Conjugate[mat] . fwd;
  <|
    "n" -> n,
    "input" -> cnum /@ vec,
    "forward" -> cnum /@ fwd,
    "inverse_of_forward" -> cnum /@ inv
  |>
];

realFftCase[n_, vec_] := Module[{mat = dftMatrix[n], v = N[vec, workPrec], full, half},
  full = mat . v;
  half = Take[full, Floor[n/2] + 1];
  <|
    "n" -> n,
    "input" -> num /@ vec,
    "half_spectrum" -> cnum /@ half
  |>
];

dct3Matrix[n_] := N[Table[
  If[k == 0, 1/n, (2/n)*Cos[Pi*k*(j + 1/2)/n]],
  {j, 0, n - 1}, {k, 0, n - 1}
], workPrec];

dct4Matrix[n_] := N[Table[
  Cos[Pi*(j + 1/2)*(k + 1/2)/n],
  {k, 0, n - 1}, {j, 0, n - 1}
], workPrec];

dst3Matrix[n_] := N[Table[
  If[k == n - 1, (1/n), (2/n)] * Sin[Pi*(j + 1/2)*(k + 1)/n],
  {j, 0, n - 1}, {k, 0, n - 1}
], workPrec];

dst4Matrix[n_] := N[Table[
  Sin[Pi*(j + 1/2)*(k + 1/2)/n],
  {k, 0, n - 1}, {j, 0, n - 1}
], workPrec];

realTransformCase[mat_, vec_] := Module[{out = mat . N[vec, workPrec]},
  <|
    "n" -> Length[vec],
    "input" -> num /@ vec,
    "output" -> num /@ out
  |>
];

dft2dCase[rows_, cols_, matInput_] := Module[{mr = dftMatrix[rows], mc = dftMatrix[cols], x, fwd, inv},
  x = N[matInput, workPrec];
  fwd = mr . x . Transpose[mc];
  inv = (1/(rows*cols)) * Conjugate[mr] . fwd . Transpose[Conjugate[mc]];
  <|
    "rows" -> rows,
    "cols" -> cols,
    "input_row_major" -> cnum /@ Flatten[matInput],
    "forward_row_major" -> cnum /@ Flatten[fwd],
    "inverse_of_forward_row_major" -> cnum /@ Flatten[inv]
  |>
];

vec8 = {1, -1, 2, -2, 3, -3, 4, -4};
vec11 = {2, -3, 5, -7, 11, -13, 17, -19, 23, -29, 31};

payload = <|
  "schema" -> "sonium-fft.wolfram-extended-golden.v1",
  "precision_digits" -> prec,
  "generator" -> StringJoin["Wolfram Engine ", $Version, " extended exact-transform golden"],
  "bluestein_prime_dft" -> {
    <|"name" -> "dft-11-prime", "case" -> dftCase[11, {1 + I, -2, 3 - I, 4 + 2*I, -5, 6 - 3*I, -7 + I, 8, -9 - 2*I, 10 + I, -11 + 4*I}]|>,
    <|"name" -> "dft-13-prime", "case" -> dftCase[13, {2 - I, 1 + 3*I, -4, 5 - 2*I, -6 + I, 7, -8 - I, 9 + 2*I, -10, 11 - 3*I, -12 + I, 13, -1 + 2*I}]|>
  },
  "real_fft" -> {
    <|"name" -> "rfft-7-odd", "case" -> realFftCase[7, {1, -2, 3, -4, 5, -6, 7}]|>,
    <|"name" -> "rfft-8-even", "case" -> realFftCase[8, {1, -2, 3, -4, 5, -6, 7, -8}]|>,
    <|"name" -> "rfft-12-even-mixed", "case" -> realFftCase[12, {3, -1, 4, 1, -5, 9, -2, 6, -5, 3, -5, 8}]|>
  },
  "dct_dst_extended" -> {
    <|"name" -> "dct3-8", "case" -> realTransformCase[dct3Matrix[8], vec8]|>,
    <|"name" -> "dct3-11", "case" -> realTransformCase[dct3Matrix[11], vec11]|>,
    <|"name" -> "dct4-8", "case" -> realTransformCase[dct4Matrix[8], vec8]|>,
    <|"name" -> "dct4-11", "case" -> realTransformCase[dct4Matrix[11], vec11]|>,
    <|"name" -> "dst3-8", "case" -> realTransformCase[dst3Matrix[8], vec8]|>,
    <|"name" -> "dst3-11", "case" -> realTransformCase[dst3Matrix[11], vec11]|>,
    <|"name" -> "dst4-8", "case" -> realTransformCase[dst4Matrix[8], vec8]|>,
    <|"name" -> "dst4-11", "case" -> realTransformCase[dst4Matrix[11], vec11]|>
  },
  "dft_2d" -> {
    <|"name" -> "dft2d-3x5", "case" -> dft2dCase[3, 5, {
      {1 + I, -2, 3 - I, 4, -5 + 2*I},
      {-1, 2 + I, -3, 4 - I, 5},
      {6 - I, -7, 8 + 2*I, -9, 10 - I}
    }]|>,
    <|"name" -> "dft2d-4x4", "case" -> dft2dCase[4, 4, {
      {1, -2 + I, 3, -4 - I},
      {5 + I, -6, 7 - I, -8},
      {-9, 10 + I, -11, 12 - I},
      {13 - I, -14, 15 + I, -16}
    }]|>
  }
|>;

WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
