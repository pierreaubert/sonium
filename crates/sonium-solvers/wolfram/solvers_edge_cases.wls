(* High-precision (50-digit) Wolfram Engine oracle for sonium-solvers edge cases.
   Generates fixtures/wolfram-solvers-edge-v1.json covering:
   - Ill-conditioned 6x6 Hilbert system (LU, Cholesky, QR, SVD, symmetric eigen)
   - 11x11 Wilkinson tridiagonal matrix with tightly clustered eigenvalues
   - 6x4 rectangular Vandermonde least-squares & thin SVD
   - 6x6 complex non-Hermitian Helmholtz-like system (dense LU & complex Krylov) *)

Off[General::munfl];

fmtReal[x_] := ToString[NumberForm[N[x, 30], {30, 22}, ExponentFunction -> (If[-4 <= # <= 4, Null, #] &)]];
fmtExact[x_] := Module[{val = N[x, 50]},
  ToString[CForm[N[val, 25]]]
];
fmtComplex[z_] := <|
  "re" -> fmtExact[Re[z]],
  "im" -> fmtExact[Im[z]]
|>;

(* 1. Ill-conditioned 6x6 Hilbert matrix *)
nH = 6;
H = Table[1/(i + j - 1), {i, nH}, {j, nH}];
xHExact = {1, -2, 3, -1, 2, -1/2};
bH = H . xHExact;
H50 = N[H, 50];
LChol = Transpose[CholeskyDecomposition[H50]];
svdH = SingularValueList[H50, Tolerance -> 0];
eigH = Sort[Eigenvalues[H50]];

(* 2. 11x11 Wilkinson tridiagonal matrix W_11 (clustered eigenvalue pairs) *)
nW = 11;
mW = (nW - 1)/2;
W = Table[
  Which[
    i == j, Abs[i - 1 - mW],
    Abs[i - j] == 1, 1,
    True, 0
  ],
  {i, nW}, {j, nW}
];
W50 = N[W, 50];
eigW = Sort[Eigenvalues[W50]];

(* 3. 6x4 rectangular Vandermonde matrix *)
ts = Table[(i - 1)/5, {i, 6}];
V = Table[If[j == 1, 1, ts[[i]]^(j - 1)], {i, 6}, {j, 4}];
bV = {1, 2, -1, 3, 0, -2};
V50 = N[V, 50];
bV50 = N[bV, 50];
xVLS = LeastSquares[V50, bV50];
svdV = SingularValueList[V50, Tolerance -> 0];

(* 4. 6x6 complex non-Hermitian Helmholtz-like system *)
nC = 6;
k2 = 17/10;
eta = 1/4;
AC = Table[
  Which[
    i == j, (2 - k2) + I*eta + (i/10),
    j == i + 1, -1 + I*(1/10),
    i == j + 1, -1 - I*(1/20),
    True, 0
  ],
  {i, nC}, {j, nC}
];
xCExact = Table[((-1)^i * i/3) + I * (2*i - 5)/4, {i, nC}];
bC = AC . xCExact;

payload = <|
  "schema" -> "sonium-solvers.wolfram-edge-cases.v1",
  "precision_digits" -> 50,
  "hilbert_6x6" -> <|
    "n" -> nH,
    "a" -> Map[fmtExact, H, {2}],
    "b" -> Map[fmtExact, bH],
    "x_exact" -> Map[fmtExact, xHExact],
    "cholesky_diag" -> Map[fmtExact, Diagonal[LChol]],
    "singular_values" -> Map[fmtExact, svdH],
    "eigenvalues_sorted" -> Map[fmtExact, eigH]
  |>,
  "wilkinson_11x11" -> <|
    "n" -> nW,
    "a" -> Map[fmtExact, W, {2}],
    "eigenvalues_sorted" -> Map[fmtExact, eigW]
  |>,
  "vandermonde_6x4" -> <|
    "rows" -> 6,
    "cols" -> 4,
    "a" -> Map[fmtExact, V, {2}],
    "b" -> Map[fmtExact, bV],
    "x_least_squares" -> Map[fmtExact, xVLS],
    "singular_values" -> Map[fmtExact, svdV]
  |>,
  "helmholtz_complex_6x6" -> <|
    "n" -> nC,
    "a" -> Map[fmtComplex, AC, {2}],
    "b" -> Map[fmtComplex, bC],
    "x_exact" -> Map[fmtComplex, xCExact]
  |>
|>;

outPath = FileNameJoin[{DirectoryName[$InputFileName], "..", "fixtures", "wolfram-solvers-edge-v1.json"}];
CreateDirectory[DirectoryName[outPath], CreateIntermediateDirectories -> True];
Export[outPath, payload, "RawJSON", "Compact" -> False];
Print["Wrote ", outPath];
