(* Wolfram 50-digit golden oracle for sonium-sim-speaker-modeling.
 *
 * Emits exact closed-form Thiele-Small free-air electrical impedance Z(f),
 * closed-box (sealed) response (Z, velocity transfer H_v = v/V, fc, Qtc),
 * and vented-box (4th-order bass-reflex) response (Z, H_v, Z_port, fb)
 * as one compact RawJSON document on stdout.
 *
 * Run from the repository root:
 *   wolframscript -file crates/sonium-sim-speaker-modeling/wolfram/speaker_modeling_golden.wls \
 *     > crates/sonium-sim-speaker-modeling/fixtures/wolfram-speaker-modeling-golden-v1.json
 *)
Off[General::munfl];

$MaxExtraPrecision = 500;
prec = 50;
num[value_] := ToString[CForm[N[value, prec]]];
cnum[z_] := <|"re" -> num[Re[z]], "im" -> num[Im[z]]|>;

(* Exact rational physical parameters matching detailed_frequency_domain_driver *)
rho = 1204/1000;
c = 343;
ReCoil = 58/10;
LeCoil = 42/100000;
BL = 68/10;
Mms = 14/1000;
Rms = 11/10;
Kms = 950;
Cms = 1/Kms;
a = 525/10000;
Sd = Pi * a^2;

(* Closed-box parameters *)
VbSealed = 15/1000;

(* Vented-box (4th-order bass-reflex) parameters *)
VbVented = 25/1000;
rPort = 25/1000;
lPort = 15/100;
endCorr = 2/100;
rPortLoss = 20;
sPort = Pi * rPort^2;
lEff = lPort + endCorr;

(* Derived Thiele-Small and enclosure scalars *)
fs = Sqrt[Kms / Mms] / (2 * Pi);
qms = 2 * Pi * fs * Mms / Rms;
qes = 2 * Pi * fs * Mms * ReCoil / BL^2;
qts = qms * qes / (qms + qes);
vas = rho * c^2 * Sd^2 * Cms;
fcSealed = fs * Sqrt[1 + vas / VbSealed];
qtcSealed = qts * Sqrt[1 + vas / VbSealed];
fbVented = (c / (2 * Pi)) * Sqrt[sPort / (VbVented * lEff)];

(* Exact impedance and transfer functions *)
zRadPiston[rad_, f_] := Module[{w, ka, area},
  w = 2 * Pi * f;
  ka = w * rad / c;
  area = Pi * rad^2;
  rho * c * area * ((1 - BesselJ[1, 2 * ka] / ka) + I * (StruveH[1, 2 * ka] / ka))
];

zMech[f_] := Module[{w = 2 * Pi * f},
  Rms + I * (w * Mms - Kms / w)
];

zBlocked[f_] := ReCoil + I * 2 * Pi * f * LeCoil;

zFreeAirTS[f_] := zBlocked[f] + BL^2 / zMech[f];

zBoxSealedAc[f_] := Module[{w = 2 * Pi * f, cab = VbSealed / (rho * c^2)},
  1 / (I * w * cab)
];

zPortAc[f_] := Module[{w = 2 * Pi * f, map, zRad, rRadAc},
  map = rho * lEff / sPort;
  zRad = zRadPiston[rPort, f];
  rRadAc = Re[zRad] / sPort^2;
  (rPortLoss + rRadAc) + I * w * map
];

zBoxVentedAc[f_] := Module[{w = 2 * Pi * f, cab = VbVented / (rho * c^2)},
  1 / (I * w * cab + 1 / zPortAc[f])
];

solveDriver[f_, zEncAc_] := Module[{zTotMech, zElec, hVel},
  zTotMech = zMech[f] + zRadPiston[a, f] + Sd^2 * zEncAc;
  zElec = zBlocked[f] + BL^2 / zTotMech;
  hVel = BL / (zBlocked[f] * zTotMech + BL^2);
  <|"z_elec" -> cnum[zElec], "h_vel" -> cnum[hVel]|>
];

freqs = {20, 35, 50, 75, 120, 300, 1000};

freqEntry[f_] := Module[{sealed, vented},
  sealed = solveDriver[f, zBoxSealedAc[f]];
  vented = solveDriver[f, zBoxVentedAc[f]];
  <|
    "f_hz" -> num[f],
    "z_free_air_ts" -> cnum[zFreeAirTS[f]],
    "z_sealed" -> sealed["z_elec"],
    "h_vel_sealed" -> sealed["h_vel"],
    "z_port_ac" -> cnum[zPortAc[f]],
    "z_vented_ac" -> cnum[zBoxVentedAc[f]],
    "z_vented" -> vented["z_elec"],
    "h_vel_vented" -> vented["h_vel"]
  |>
];

payload = <|
  "meta" -> <|
    "engine" -> StringJoin["Wolfram Engine ", $Version],
    "protocol" -> "audit-oracle-hermetic-v1",
    "precision_digits" -> prec
  |>,
  "scalars" -> <|
    "fs_hz" -> num[fs],
    "qms" -> num[qms],
    "qes" -> num[qes],
    "qts" -> num[qts],
    "vas_m3" -> num[vas],
    "fc_sealed_hz" -> num[fcSealed],
    "qtc_sealed" -> num[qtcSealed],
    "fb_vented_hz" -> num[fbVented]
  |>,
  "frequencies" -> Map[freqEntry, freqs]
|>;

WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
