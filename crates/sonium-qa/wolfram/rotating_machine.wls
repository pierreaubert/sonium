(* Rotating-machine fields, windings, drive, torque, losses, demagnetization and thermal mechanics.
   Independent references with exact inputs and 40-digit evaluation.
   No Sonium outputs are read; this script prints reference JSON. *)
ClearAll["Global`*"];
cases = <||>;

angles = {Pi/6, Pi/6-2 Pi/3, Pi/6+2 Pi/3};
abc = (3 Cos[#]+2 Sin[#] &) /@ angles;
dq = {2/3 abc.Cos[angles], -2/3 abc.Sin[angles]};
AssociateTo[cases, "park" -> Join[abc, dq]];
psi = {8/100, 1/10, 14/100, 11/100};
current = {0, 2, 4, 1};
steps = {1/100, 2/100, 1/100};
means = (Most[current]+Rest[current])/2;
AssociateTo[cases, "voltage" -> Join[means/2+Differences[psi]/steps, means]];
AssociateTo[cases, "bertotti" -> Table[2*50*b^2+(3/100)*(50*b)^2+(2/5)*(50*b)^(3/2), {b, {0, 1/2, 3/2}}]];
power = (1724/10^11) (1393/1000) (2/10^-6)^2 (12/10^6) (3/2);
AssociateTo[cases, "copper" -> {power, power/48, 0, power/48}];
(* H = dW/dB and tangent = Hessian(W), with W = |B|^2/(2 mu). *)
w = (bx^2+by^2)/(2*(2/1000));
h = D[w, {{bx, by}}];
tangent = D[w, {{bx, by}, 2}];
values = {bx -> 3/10, by -> -4/10};
AssociateTo[cases, "magnetic_material" -> ({h[[1]], h[[2]], tangent[[1,1]], tangent[[1,2]],
  tangent[[2,2]], w, {bx, by}.h-w} /. values)];

(* P1 four-triangle fan: integrate the center basis phi=2y on the
   bottom triangle; the four congruent triangles give the full operators. *)
stiffness = 4 Integrate[2*4, {x,0,1/2},{y,0,x}] +
  4 Integrate[2*4, {x,1/2,1},{y,0,1-x}];
mass = 4 (Integrate[(2 y)^2,{x,0,1/2},{y,0,x}] +
  Integrate[(2 y)^2,{x,1/2,1},{y,0,1-x}]);
load = 4 (Integrate[12*(2 y),{x,0,1/2},{y,0,x}] +
  Integrate[12*(2 y),{x,1/2,1},{y,0,1-x}]);
basisIntegral = load/12;
az = load/stiffness;
AssociateTo[cases, "az_static" -> {az, stiffness*az^2/20, stiffness*az^2/20, 0}];
eddy = First[Solve[stiffness*a+30*mass*(a-1/5) == load,a]];
AssociateTo[cases, "az_eddy" -> {a /. eddy}];
floating = First[Solve[{stiffness*a+30*mass*(a-1/5)-3*basisIntegral*e0 == load,
  3*e0-30*basisIntegral*(a-1/5) == 0},{a,e0}]];
AssociateTo[cases, "az_floating" -> ({a,e0} /. floating)];
temp = ts /. First[Solve[10*(ts-20) == 1000*(1/10),ts]];
AssociateTo[cases, "motor_thermal" -> Join[ConstantArray[temp,5],{100,10*(temp-20),0}]];
AssociateTo[cases, "rotor_expansion" -> {12/10^6*50,12/10^6*50,0}];
meanTorque = Integrate[3*(-4 Sin[theta])*(-(1/10)*2 Sin[theta]), {theta,0,2 Pi}]/(2 Pi);
AssociateTo[cases, "motor_torque" -> {meanTorque,meanTorque*Sin[2 Pi/32]/(2 Pi/32)}];
history = Table[3+2 Cos[2 Pi*k/16]+(1/2) Sin[6 Pi*k/16]+(1/4) Cos[16 Pi*k/16],{k,0,15}];
coefficients = FullSimplify[Table[Sum[history[[k+1]] Exp[-2 Pi I*m*k/16],{k,0,15}]/16,{m,1,8}]];
AssociateTo[cases, "motor_harmonics" -> Join[MapIndexed[If[First[#2]==8,Abs[#1],2 Abs[#1]] &, coefficients],Range[50,400,50]]];
(* Intrinsic knee J=2+mu0 H intersects load J=-(2/3) mu0 H. *)
mu0 = 4 Pi/10^7;
hc = demagH /. First[Solve[2+mu0*demagH == -(2/3)*mu0*demagH,demagH]];
factor = 2+mu0*hc;
AssociateTo[cases, "motor_demag" -> {1,factor,Min[factor,1]}];
AssociateTo[cases, "measured_iron" -> {2*150^2*(2/5)^2,0,2*400^2*2^2,1}];

Print[ExportString[<|"schema_version" -> 1, "cases" -> Map[N[#, 40] &, cases]|>, "RawJSON", "Compact" -> True]];
