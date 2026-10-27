(* Independent tensor-energy reference for a carbon/epoxy thin shell.
   Exact inputs; no Rust-generated matrices. Rotation is performed on
   strain/stress tensors before thickness integration, not using Q-bar
   component formulas. Regenerate with:
   wolframscript -file wolfram/composite_diaphragm.wls *)
ClearAll["Global`*"];
e1 = 135*10^9; e2 = 9*10^9; g12 = 5*10^9; nu12 = 7/25;
q = Inverse[{{1/e1,-nu12/e1,0},{-nu12/e1,1/e2,0},{0,0,1/g12}}];
angles = {0,Pi/6,-Pi/4};
thicknesses = {1/10000,1/12500,3/25000};
densities = {1600,1550,1650};
strainTensor[v_] := {{v[[1]],v[[3]]/2},{v[[3]]/2,v[[2]]}};
strainVector[t_] := {t[[1,1]],t[[2,2]],2*t[[1,2]]};
stressTensor[v_] := {{v[[1]],v[[3]]},{v[[3]],v[[2]]}};
stressVector[t_] := {t[[1,1]],t[[2,2]],t[[1,2]]};
rot[a_] := {{Cos[a],-Sin[a]},{Sin[a],Cos[a]}};
qbar[a_] := Transpose[Table[Module[{r=rot[a],eps,sigma},
  eps=strainVector[Transpose[r].strainTensor[UnitVector[3,j]].r];
  sigma=r.stressTensor[q.eps].Transpose[r];
  stressVector[sigma]],{j,3}]];
h=Total[thicknesses]; z=-h/2;
aa=ConstantArray[0,{3,3}]; bb=aa; dd=aa; moments={0,0,0};
Do[next=z+thicknesses[[i]]; c=qbar[angles[[i]]];
  aa+=c*(next-z); bb+=c*(next^2-z^2)/2; dd+=c*(next^3-z^3)/3;
  moments+=densities[[i]]*Table[(next^n-z^n)/n,{n,3}]; z=next,
  {i,Length[angles]}];
eps={1/1000,-3/10000,1/2000}; kap={1/5,-1/10,3/50};
area=1/250;
energy=area*(eps.aa.eps+2*eps.bb.kap+kap.dd.kap);
(* Independently integrate the Kirchhoff curvature field for the first
   transverse DOF of a right triangle, all other DOFs fixed. The edge
   constraints give beta_x=6 xi(1-xi-eta)/L and
   beta_y=6 eta(1-xi-eta)/H. The resulting one-coordinate diaphragm is
   voltage-driven through a reciprocal 4 N/A motor and a passive
   synthetic distributed acoustic impedance (not an exterior BEM golden). *)
ll=1/10; hh=2/25; triangleArea=ll*hh/2;
curvature={6*(1-2*xi-eta)/ll^2,6*(1-xi-2*eta)/hh^2,-6*(xi+eta)/(ll*hh)};
kk=Integrate[ll*hh*(curvature.dd.curvature),{xi,0,1},{eta,0,1-xi}];
mm=moments[[1]]*triangleArea/3;
omega=2*Pi*1000; loss=3/100; bl=4;
acoustic=1000+500*I;
dynamic=kk*(1+I*loss)-omega^2*mm+I*omega*triangleArea*acoustic/9;
coil=6+I*omega/10000;
impedance=coil+I*omega*bl^2/dynamic;
current=1/impedance; displacement=bl*current/dynamic;
pair[v_]:=N[{Re[v],Im[v]},MachinePrecision];
result=<|"schema_version"->1,"engine"->$Version,
  "reference"->"Exact rotated stress/strain tensors and thickness-integrated energy",
  "a"->N[aa,MachinePrecision],"b"->N[bb,MachinePrecision],"d"->N[dd,MachinePrecision],
  "density_moments"->N[moments,MachinePrecision],"twice_strain_energy_j"->N[energy,MachinePrecision],
  "voltage_driven_triangle"-><|"stiffness_n_per_m"->N[kk,MachinePrecision],
    "mass_kg"->N[mm,MachinePrecision],"displacement_rms_m"->pair[displacement],
    "current_rms_a"->pair[current],"impedance_ohm"->pair[impedance]|>|>;
WriteString[$Output,ExportString[result,"RawJSON","Compact"->True]];
