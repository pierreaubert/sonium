(* Extended Wolfram 50-digit exact oracle for sonium-compute BLAS-1/3.
 *
 * Emits one compact RawJSON document on stdout covering:
 *   - BLAS-3 GEMM (real & complex, NoTrans/Trans/ConjTrans, rectangular,
 *     general alpha/beta)
 *   - BLAS-3 SYRK (Upper/Lower, NoTrans/Trans, real & complex)
 *   - BLAS-3 TRSM (Left/Right x Upper/Lower x NoTrans/Trans/ConjTrans x
 *     Unit/NonUnit diagonal, real & complex)
 *   - Extreme-scale & ill-conditioned BLAS-1 nrm2 / dotc
 *
 * Run once Wolfram Engine is activated:
 *   wolframscript -file sonium/crates/sonium-compute/wolfram/extended_blas_golden.wls \
 *     > sonium/crates/sonium-compute/wolfram/extended-blas-v1.json
 *
 * Note: Does NOT touch `sonium-qa/wolfram/goldens/exact-linear-algebra-v1.json`.
 *)
Off[General::munfl];

$MaxExtraPrecision = 500;
prec = 50;

num[value_] := ToString[CForm[N[value, prec]]];
cnum[z_] := <|"re" -> num[Re[z]], "im" -> num[Im[z]]|>;
vecNum[v_] := num /@ v;
cvecNum[v_] := cnum /@ v;
matNum[m_] := Table[num[m[[j, k]]], {j, Length[m]}, {k, Length[m[[1]]]}];
cmatNum[m_] := Table[cnum[m[[j, k]]], {j, Length[m]}, {k, Length[m[[1]]]}];

(* ---------- BLAS-3 GEMM (real 3x4 * 4x2, general alpha/beta) ---------- *)
gemmAReal = {{1, -2, 3, 1/2}, {4, 0, -1, 2}, {-3, 5, 1/4, -2}};
gemmBReal = {{2, -1}, {1/2, 3}, {-4, 1}, {2, -3/2}};
gemmCReal = {{1, 2}, {-1, 1/2}, {3, -2}};
alphaReal = 3/2;
betaReal = -1/4;

(* ---------- BLAS-3 GEMM (complex 2x3 * 3x2, NoTrans/Trans/ConjTrans) ---------- *)
gemmAC = {{1 + I, -2, 3 - I}, {2*I, 1 - 2*I, 4}};
gemmBC = {{2 - I, 1}, {I, -1 + 2*I}, {3, 2 + I}};
gemmCC = {{1 - I, 2*I}, {-1, 3 + I}};
alphaC = 1/2 - I/4;
betaC = -1 + I/2;

(* ---------- BLAS-3 SYRK (real & complex, NoTrans A*A^T and Trans A^T*A) ---------- *)
syrkAReal = {{1, 2, -1}, {0, 3, 2}, {-2, 1, 4}};
syrkCReal = {{2, -1, 0}, {-1, 3, 1}, {0, 1, 5}};
syrkAC = {{1 + I, 2}, {3 - I, -I}, {2, 1 + 2*I}};
syrkCC = {{1, I, 0}, {I, 2, -1}, {0, -1, 3}};

(* ---------- BLAS-3 TRSM (Left/Right, Lower/Upper, Unit/NonUnit, real & complex) ---------- *)
trsmLNonUnit = {{4, 0, 0}, {-1, 3, 0}, {2, -1/2, 5}};
trsmLUnit    = {{1, 0, 0}, {-1, 1, 0}, {2, -1/2, 1}};
trsmUNonUnit = {{4, -1, 2}, {0, 3, -1/2}, {0, 0, 5}};
trsmUUnit    = {{1, -1, 2}, {0, 1, -1/2}, {0, 0, 1}};
trsmBReal    = {{1, -2}, {3, 4}, {-1, 5}};
trsmBRight   = {{1, 3, -1}, {-2, 4, 5}};

trsmLCNonUnit = {{4 + I, 0, 0}, {1 - I, 3 - I, 0}, {-I, 1/2 + I, 5 + 2*I}};
trsmLCUnit    = {{1, 0, 0}, {1 - I, 1, 0}, {-I, 1/2 + I, 1}};
trsmUCNonUnit = {{4 + I, 1 - I, -I}, {0, 3 - I, 1/2 + I}, {0, 0, 5 + 2*I}};
trsmBC        = {{1 + I, -2}, {3 - I, 4*I}, {-1, 5 + 2*I}};
trsmBCRight   = {{1 + I, 3 - I, -1}, {-2, 4*I, 5 + 2*I}};

(* ---------- Extreme-scale & ill-conditioned BLAS-1 nrm2 / dotc ---------- *)
nrmLarge = {3*10^160, 4*10^160};
nrmSmall = {3*10^(-160), 4*10^(-160)};
nrmMixed = {10^160, 1, 10^(-160)};
dotcIllX = {10^8 + I, 1 - 10^8*I, -10^8 + I, 1 + 10^8*I};
dotcIllY = {1 + I, 1 - I, 1 + I, 1 - I};

payload = <|
  "schema" -> "sonium-compute.extended-blas-golden.v1",
  "precision_digits" -> prec,
  "generator" -> StringJoin["Wolfram Engine ", $Version, " extended BLAS-1/3 golden"],
  "gemm_f64" -> <|
    "a" -> matNum[gemmAReal],
    "b" -> matNum[gemmBReal],
    "c_in" -> matNum[gemmCReal],
    "alpha" -> num[alphaReal],
    "beta" -> num[betaReal],
    "nn" -> matNum[alphaReal * (gemmAReal . gemmBReal) + betaReal * gemmCReal],
    "nt" -> matNum[alphaReal * (gemmAReal . Transpose[Transpose[gemmBReal]]) + betaReal * gemmCReal],
    "tn" -> matNum[alphaReal * (Transpose[Transpose[gemmAReal]] . gemmBReal) + betaReal * gemmCReal]
  |>,
  "gemm_c64" -> <|
    "a" -> cmatNum[gemmAC],
    "b" -> cmatNum[gemmBC],
    "c_in" -> cmatNum[gemmCC],
    "alpha" -> cnum[alphaC],
    "beta" -> cnum[betaC],
    "nn" -> cmatNum[alphaC * (gemmAC . gemmBC) + betaC * gemmCC],
    "tt_ab" -> cmatNum[alphaC * (Transpose[gemmBC] . Transpose[gemmAC]) + betaC * Transpose[gemmCC]],
    "hh_ab" -> cmatNum[alphaC * (ConjugateTranspose[gemmBC] . ConjugateTranspose[gemmAC]) + betaC * ConjugateTranspose[gemmCC]]
  |>,
  "syrk_f64" -> <|
    "a" -> matNum[syrkAReal],
    "c_in" -> matNum[syrkCReal],
    "alpha" -> num[alphaReal],
    "beta" -> num[betaReal],
    "notrans" -> matNum[alphaReal * (syrkAReal . Transpose[syrkAReal]) + betaReal * syrkCReal],
    "trans" -> matNum[alphaReal * (Transpose[syrkAReal] . syrkAReal) + betaReal * syrkCReal]
  |>,
  "syrk_c64" -> <|
    "a" -> cmatNum[syrkAC],
    "c_in" -> cmatNum[syrkCC],
    "alpha" -> cnum[alphaC],
    "beta" -> cnum[betaC],
    "notrans" -> cmatNum[alphaC * (syrkAC . Transpose[syrkAC]) + betaC * syrkCC]
  |>,
  "trsm_f64" -> <|
    "l_nonunit" -> matNum[trsmLNonUnit],
    "l_unit" -> matNum[trsmLUnit],
    "u_nonunit" -> matNum[trsmUNonUnit],
    "u_unit" -> matNum[trsmUUnit],
    "b_left" -> matNum[trsmBReal],
    "b_right" -> matNum[trsmBRight],
    "alpha" -> num[alphaReal],
    "left_lower_notrans_nonunit" -> matNum[LinearSolve[trsmLNonUnit, alphaReal * trsmBReal]],
    "left_lower_notrans_unit" -> matNum[LinearSolve[trsmLUnit, alphaReal * trsmBReal]],
    "left_lower_trans_nonunit" -> matNum[LinearSolve[Transpose[trsmLNonUnit], alphaReal * trsmBReal]],
    "left_upper_notrans_nonunit" -> matNum[LinearSolve[trsmUNonUnit, alphaReal * trsmBReal]],
    "left_upper_notrans_unit" -> matNum[LinearSolve[trsmUUnit, alphaReal * trsmBReal]],
    "left_upper_trans_nonunit" -> matNum[LinearSolve[Transpose[trsmUNonUnit], alphaReal * trsmBReal]],
    "right_lower_notrans_nonunit" -> matNum[(alphaReal * trsmBRight) . Inverse[trsmLNonUnit]],
    "right_upper_notrans_nonunit" -> matNum[(alphaReal * trsmBRight) . Inverse[trsmUNonUnit]],
    "right_upper_trans_nonunit" -> matNum[(alphaReal * trsmBRight) . Inverse[Transpose[trsmUNonUnit]]]
  |>,
  "trsm_c64" -> <|
    "l_nonunit" -> cmatNum[trsmLCNonUnit],
    "l_unit" -> cmatNum[trsmLCUnit],
    "u_nonunit" -> cmatNum[trsmUCNonUnit],
    "b_left" -> cmatNum[trsmBC],
    "b_right" -> cmatNum[trsmBCRight],
    "alpha" -> cnum[alphaC],
    "left_lower_notrans_nonunit" -> cmatNum[LinearSolve[trsmLCNonUnit, alphaC * trsmBC]],
    "left_lower_conjtrans_nonunit" -> cmatNum[LinearSolve[ConjugateTranspose[trsmLCNonUnit], alphaC * trsmBC]],
    "left_lower_notrans_unit" -> cmatNum[LinearSolve[trsmLCUnit, alphaC * trsmBC]],
    "left_upper_notrans_nonunit" -> cmatNum[LinearSolve[trsmUCNonUnit, alphaC * trsmBC]],
    "right_lower_conjtrans_nonunit" -> cmatNum[(alphaC * trsmBCRight) . Inverse[ConjugateTranspose[trsmLCNonUnit]]],
    "right_upper_notrans_nonunit" -> cmatNum[(alphaC * trsmBCRight) . Inverse[trsmUCNonUnit]]
  |>,
  "blas1_extreme" -> <|
    "nrm2_large_x" -> vecNum[nrmLarge],
    "nrm2_large" -> num[Norm[nrmLarge]],
    "nrm2_small_x" -> vecNum[nrmSmall],
    "nrm2_small" -> num[Norm[nrmSmall]],
    "nrm2_mixed_x" -> vecNum[nrmMixed],
    "nrm2_mixed" -> num[Norm[nrmMixed]],
    "dotc_ill_x" -> cvecNum[dotcIllX],
    "dotc_ill_y" -> cvecNum[dotcIllY],
    "dotc_ill" -> cnum[Conjugate[dotcIllX] . dotcIllY]
  |>
|>;

WriteString["stdout", ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
