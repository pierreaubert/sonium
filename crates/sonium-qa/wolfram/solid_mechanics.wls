(* Viscoelasticity, foam, plasticity, rupture, shell and solid elements, joints and contact.
   Independent references with exact inputs and 40-digit evaluation.
   No Sonium outputs are read; this script prints reference JSON. *)
ClearAll["Global`*"];
cases = <||>;

(* Fourier transform of generalized Maxwell relaxation: E_inf+E_i i x/(1+i x). *)
Do[
  omegaTau = {1/100, 1/10, 1, 10}[[i]];
  modulus = 2*10^6+6*10^6 I omegaTau/(1+I omegaTau);
  AssociateTo[cases, "prony_" <> ToString[i-1] -> {Re[modulus], Im[modulus]}], {i, 4}];
fraction = (Log[100]-Log[10])/(Log[1000]-Log[10]);
AssociateTo[cases, "complex_moduli" -> {2*10^6, 4*10^5,
  Exp[Log[2*10^6]+fraction*(Log[8*10^6]-Log[2*10^6])], 10^5+fraction*2*10^5}];

gamma = -1/10;
air = Max[0, -10^5 gamma/(1+gamma-1/10)];
cap = Abs[-177000+677000*(1-(334/100)*gamma)];
trial = DiagonalMatrix[{-3500000+air, air, air}];
principal = Eigenvalues[trial];
(* Diagonal test: clipping each skeleton principal value leaves yy/zz elastic. *)
AssociateTo[cases, "foam33" -> {air, cap, -cap-air, 0, 0}];
(* Calibrate q^2=a0+a1*p+a2*p^2 independently from tension/compression/shear. *)
calibration = First[Solve[{a0 == 3*420000^2,
  a0-a1*500000/3+a2*(500000/3)^2 == 500000^2,
  a0+a1*900000/3+a2*(900000/3)^2 == 900000^2}, {a0,a1,a2}]];
AssociateTo[cases, "samp76" -> ((a0+a1*# + a2*#^2 /. calibration) &) /@ {-500000/3, 0, 300000}];
young = 210*10^9; nu = 3/10; thickness = 2/1000; density = 7800;
AssociateTo[cases, "shell_section" -> {young*thickness/(1-nu^2),
  Integrate[young*z^2/(1-nu^2), {z, -thickness/2, thickness/2}],
  (5/6)*young*thickness/(2*(1+nu)), density*thickness,
  Integrate[density*z^2, {z, -thickness/2, thickness/2}]}];
AssociateTo[cases, "joint_type8" -> Table[Sign[d] If[Abs[d] <= 1/100,
  1000 Abs[d], 10+100 (Abs[d]-1/100)], {d, {-3/100,-1/100,0,1/100,3/100}}]];
epsilon = DiagonalMatrix[{1/100,-2/100,3/100}];
AssociateTo[cases, "eas_hex" -> {Integrate[Tr[epsilon]^2+3 Tr[epsilon.epsilon],
  {x,0,1},{y,0,1},{z,0,1}], 0}];

AssociateTo[cases, {"damage_history" -> {0,0}, "damage_frozen" -> ConstantArray[0,6]}];

(* Affine H8 uniaxial stress and exact face-traction integrals. *)
stress = 200*10^9/10^6;
hexReference = Join[{stress,0,0,0,0,0},(stress/4)*{-1,1,1,-1,-1,1,1,-1}];
Do[AssociateTo[cases,"hex_plastic_" <> ToString[i] -> hexReference],{i,0,1}];
rot = {{0,-1,0},{1,0,0},{0,0,1}};
stretch = DiagonalMatrix[{2,3,4}];
tensor = rot.{{1,4,6},{4,2,5},{6,5,3}}.Transpose[rot];
AssociateTo[cases,"foam_rotation" -> Join[Flatten[rot],Flatten[stretch],
  {tensor[[1,1]],tensor[[2,2]],tensor[[3,3]],tensor[[1,2]],tensor[[2,3]],tensor[[3,1]]}]];
nodalMass = 7800*(2/1000)*(1/2)/3;
AssociateTo[cases,"shell_explicit" -> {nodalMass,nodalMass*(2/1000)^2/12,
  (52/10)/nodalMass/1000,(52/10)/nodalMass/1000^2}];

AssociateTo[cases,"quad_shell" -> {(1/2)*2*10^6*(1/100)*(1/1000)^2/(1-(3/10)^2),0}];
AssociateTo[cases,"rigid_contact" -> {0,0,1000 Max[0,1/100],0,0,0}];

Print[ExportString[<|"schema_version" -> 1, "cases" -> Map[N[#, 40] &, cases]|>, "RawJSON", "Compact" -> True]];
