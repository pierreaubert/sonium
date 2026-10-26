(* Navier-Stokes time integration, turbulence, compressible flow, ALE and FSI mortar.
   Independent references with exact inputs and 40-digit evaluation.
   No Sonium outputs are read; this script prints reference JSON. *)
ClearAll["Global`*"];
cases = <||>;

(* Derivative weights from a quadratic interpolant on unequal time levels. *)
Do[
  r = {1/2, 1, 3/2, 2}[[i]];
  times = {0, -1, -1-1/r};
  poly = InterpolatingPolynomial[Transpose[{times, {u0, u1, u2}}], t];
  weights = (Coefficient[D[poly, t] /. t -> 0, #] &) /@ {u0, u1, u2};
  derivative = D[InterpolatingPolynomial[({#, 3+2 #+2 #^2} &) /@ times, t], t] /. t -> 0;
  AssociateTo[cases, "bdf2_" <> ToString[i-1] -> Append[weights, derivative]],
  {i, 4}];

dt = 1/100;
AssociateTo[cases, "adaptive_cfl" -> Table[
  bound = If[speed > 0, (1/2) (1/10)/speed, 1/10];
  dt = Max[1/1000, Min[1/10, bound, (3/2) dt]], {speed, {0, 1, 100, 0}}]];

(* Piecewise algebraic closure, including its active-branch derivative. *)
muEff[s_] := 18/10^6 + Min[(6/1000) s, 18/1000];
AssociateTo[cases, "sst" -> Flatten[Table[
  {muEff[s], If[0 < s < 3, 6/1000, 0]}, {s, {0, 1/2, 50}}]]];
g = {{0, 10, 0}, {5, 0, 0}, {0, 0, 0}};
strain = (g + Transpose[g])/2;
sd = (g.g + Transpose[g.g])/2 - Tr[g.g] IdentityMatrix[3]/3;
ss = Tr[strain.Transpose[strain]];
dd = Tr[sd.Transpose[sd]];
AssociateTo[cases, "les" -> {1/5000, (1/100)^2 dd^(3/2)/(ss^(5/2)+dd^(5/4)), 0}];

Do[
  temp = {200, 27315/100, 500}[[i]];
  viscosity = (1716/10^8) (temp/(27315/100))^(3/2) (38355/100)/(temp+1104/10);
  AssociateTo[cases, "transport_" <> ToString[i-1] -> {viscosity, viscosity (1004675/1000)/(72/100)}],
  {i, 3}];

(* Exact unit-area integrals and the divergence of a constant Euler flux. *)
Do[AssociateTo[cases, "dg_" <> ToString[i] -> {1, 2, 0, 0, 9/2, 0}], {i, 0, 1}];
rho = 2; velocity = 3; pressure = 5; meshSpeed = 1;
energy = pressure/(7/5-1) + rho velocity^2/2;
AssociateTo[cases, "ale_flux" -> {rho (velocity-meshSpeed),
  rho velocity (velocity-meshSpeed)+pressure, 0, 0,
  (energy+pressure) velocity - meshSpeed energy}];
Do[AssociateTo[cases, "ale_gcl_" <> ToString[i] -> Flatten[ConstantArray[{1, 5/2}, 4]]], {i, 0, 1}];
(* Signed area swept outwards by an oriented horizontal edge. *)
AssociateTo[cases, "ale_sweep" -> {Integrate[1, {x, 0, 1}, {y, -1/5, 0}]}];

traceIntegral = Integrate[1-x-y,{x,0,1},{y,0,1-x}];
AssociateTo[cases,"fsi_mortar" -> Join[ConstantArray[traceIntegral,9],{3,-3,3}]];

Print[ExportString[<|"schema_version" -> 1, "cases" -> Map[N[#, 40] &, cases]|>, "RawJSON", "Compact" -> True]];
