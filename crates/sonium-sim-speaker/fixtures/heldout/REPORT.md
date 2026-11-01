# Held-out measured validation report

Campaign `heldout-2026-10` (report schema 1). Generated from the machine-readable campaign report; regenerate, do not edit by hand.

## Verdicts

- Campaign complete: **false** (held-out speakers 2/3, held-out rooms 1/1)
- SPL budgets within pre-registered acceptance (worst raw band p90 ≤ 3.0 dB over 100-4000 Hz): **false**
- Complete-speaker evidence (complex, all observables): **false**
- Campaign passed: **false**

## Model freeze

- Model-input SHA-256: `c10b3f7c87a981f310f7d429010e9a3a5e8b957c585f22372ae8450d2e59f2e8`
- Tuned on: no measured dataset in this campaign
- Freeze note: Campaign-level freeze binds the Mechano23 model (mechano23_tierb descriptor, as before). As of this revision each further dataset carries its own per-dataset frozen model hash: the C-Note first-principles kit model (cnote_tierb descriptor; published manual/datasheet parameters only, tweeter motor derived from the sibling ND25FA-4 datasheet), and the Genelec badroom FEM case (room_held_out_case descriptor; nominal symmetric geometry, Sabine resistive walls and one level scalar calibrated on the L_M1 transfer only, which is excluded from the held-out bundle). No parameter of any model was tuned on any held-out dataset in this manifest. Carmody S2000 still has no model and counts as missing evidence.

## Datasets

### asr-mechano23 (Speaker, HeldOut)

- Source: Audio Science Review Klippel NFS measurement of the XMechanik Mechano23 DIY loudspeaker (ASR review thread 54066; spinorama dataset 'XMechanik Mechano23 DIY', origin asr)
- Licence: CC BY-NC-SA 4.0, (c) Audio Science Review LLC; see ../tierb/mechano23/LICENSE.txt
- Frozen file `../tierb/mechano23/SPL Horizontal.txt` SHA-256 `43f897849b9db73f10cfd5257f05b7be58abe501705b4679fdbf8f1cc5010017`
- Frozen file `../tierb/mechano23/SPL Vertical.txt` SHA-256 `88f5f3a29fe08cf7ab225fde2ed0fe3e24aa6906d62fea4a991a415cbc8204cd`
- Prediction SHA-256: `9dd97784e35fd9af376b108c072858621ac3d3414b47a47c5b46c50d028edbfa`
- Worst raw band p90 in acceptance range: 16.29 dB (within: false)
- Headline budget: 1224 samples, broadband offset -2.95 dB (reported separately; raw budgets below are not offset-corrected)

| Band (Hz) | n | bias med (dB) | MAE (dB) | p50 | p90 | p95 | max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 50 | 72 | -14.15 | 14.24 | 14.09 | 15.71 | 15.76 | 15.88 |
| 63 | 72 | -5.38 | 5.33 | 5.35 | 6.55 | 6.60 | 6.66 |
| 80 | 72 | -1.16 | 1.06 | 1.16 | 1.58 | 1.78 | 1.85 |
| 125 | 72 | -1.54 | 1.55 | 1.54 | 2.10 | 2.35 | 2.40 |
| 160 | 72 | -1.17 | 0.95 | 1.17 | 1.48 | 1.60 | 1.67 |
| 200 | 72 | -0.67 | 0.72 | 0.67 | 1.27 | 1.55 | 1.65 |
| 250 | 72 | -0.42 | 0.57 | 0.41 | 1.23 | 1.31 | 1.40 |
| 315 | 72 | -0.23 | 0.69 | 0.48 | 1.42 | 1.76 | 2.03 |
| 500 | 72 | -0.46 | 0.53 | 0.46 | 0.93 | 1.07 | 1.43 |
| 630 | 72 | -0.42 | 0.76 | 0.52 | 1.45 | 2.17 | 3.91 |
| 800 | 72 | -2.03 | 2.19 | 2.02 | 3.39 | 3.76 | 4.00 |
| 1000 | 72 | -2.45 | 2.73 | 2.51 | 5.15 | 6.23 | 6.99 |
| 1250 | 72 | -4.45 | 5.03 | 4.28 | 7.82 | 8.61 | 10.44 |
| 1600 | 72 | -3.82 | 4.59 | 3.82 | 7.40 | 10.18 | 13.35 |
| 2500 | 72 | -6.15 | 6.39 | 6.20 | 10.47 | 11.60 | 12.69 |
| 3150 | 72 | -1.57 | 9.24 | 7.82 | 16.29 | 18.01 | 25.80 |
| 4000 | 72 | -4.56 | 4.88 | 4.59 | 8.06 | 10.78 | 25.80 |

| Curve | n | offset (dB) | worst raw p90 (dB) | worst raw max (dB) |
| --- | --- | --- | --- | --- |
| on_axis | 17 | -2.73 | 13.03 | 13.03 |
| listening_window | 17 | -2.74 | 13.08 | 13.08 |
| early_reflections | 17 | -2.45 | 13.57 | 13.57 |
| sound_power | 17 | -2.62 | 14.12 | 14.12 |
| estimated_in_room | 17 | -2.55 | 13.75 | 13.75 |

Mesh convergence: Single production mesh from the Tier B configuration (surface mesh sized at lambda/8 for 4 kHz, H-matrix BEM, all 17 frequencies converged with true residuals <= 1e-7). No mesh-refinement study was run for this cabinet, so no last-step QoI change exists; this record documents that absence rather than claiming convergence. (DOFs: 6494, last-step QoI change: not run, tolerance: none)

Missing evidence:
- missing complete-speaker observables: ElectricalImpedanceOhm, DisplacementRmsM, PressureThdFraction, CompressionDb, CoilTemperatureK
- complex all-observable speaker gate did not pass
- mesh-convergence record has no last-step QoI change

### asr-c-note (Speaker, HeldOut)

- Source: Audio Science Review Klippel NFS measurement of the Parts Express DIY C-Note loudspeaker kit (ASR review thread 12693, 2020-04-19; spinorama dataset 'Part Express DIY C-Note', origin asr)
- Licence: CC BY-NC-SA 4.0, (c) Audio Science Review LLC; see c-note/LICENSE.txt
- Per-dataset model-input SHA-256: `db6776e16bf8ef39c7a7637f87e6391ec8b04c57ecd0f2645581405b9298d211`
- Frozen file `c-note/SPL Horizontal.txt` SHA-256 `acb81a2bfa9dc0f725b32f98c3fab19fa07facbeb2e932e5bc06854d27f5c8a5`
- Frozen file `c-note/SPL Vertical.txt` SHA-256 `2517ebe08934d812cf5a4eb2e027dd278f7a6a69a7192b7e5cd2c0017bd1e7f5`
- Frozen file `c-note/CEA2034.txt` SHA-256 `c21025c1a98df66b918e0af05ee9194da08daee4a9ce08e1ce02b119c089cbba`
- Prediction SHA-256: `7e66d0ecb7968d1fac91b830d030890e478cc11a4e674e4e6b39e20c9cc8f08f`
- Worst raw band p90 in acceptance range: 11.58 dB (within: false)
- Headline budget: 1224 samples, broadband offset -2.47 dB (reported separately; raw budgets below are not offset-corrected)

| Band (Hz) | n | bias med (dB) | MAE (dB) | p50 | p90 | p95 | max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 50 | 72 | -8.47 | 8.53 | 8.45 | 10.01 | 10.08 | 10.15 |
| 63 | 72 | -5.08 | 5.03 | 5.04 | 6.29 | 6.32 | 6.37 |
| 80 | 72 | -2.70 | 2.55 | 2.68 | 3.10 | 3.26 | 3.29 |
| 125 | 72 | -1.97 | 1.82 | 1.89 | 3.16 | 3.20 | 3.22 |
| 160 | 72 | -0.90 | 0.76 | 0.89 | 1.16 | 1.32 | 1.35 |
| 200 | 72 | -0.52 | 0.45 | 0.55 | 0.70 | 0.74 | 0.77 |
| 250 | 72 | -0.09 | 0.46 | 0.39 | 0.96 | 1.07 | 1.18 |
| 315 | 72 | +0.15 | 0.58 | 0.56 | 0.91 | 0.96 | 1.09 |
| 500 | 72 | -0.12 | 0.37 | 0.34 | 0.63 | 0.72 | 0.84 |
| 630 | 72 | -0.33 | 0.45 | 0.37 | 0.89 | 1.08 | 1.23 |
| 800 | 72 | -3.16 | 4.76 | 3.45 | 11.58 | 12.63 | 13.64 |
| 1000 | 72 | -1.65 | 3.13 | 1.66 | 7.66 | 10.57 | 12.97 |
| 1250 | 72 | -2.75 | 3.21 | 2.92 | 5.95 | 7.88 | 9.43 |
| 1600 | 72 | -3.48 | 4.20 | 3.48 | 7.70 | 9.15 | 16.56 |
| 2500 | 72 | -3.49 | 4.63 | 3.61 | 11.58 | 12.59 | 14.91 |
| 3150 | 72 | -2.92 | 3.62 | 3.02 | 7.91 | 8.63 | 14.62 |
| 4000 | 72 | -2.12 | 4.73 | 2.76 | 10.35 | 13.40 | 21.01 |

| Curve | n | offset (dB) | worst raw p90 (dB) | worst raw max (dB) |
| --- | --- | --- | --- | --- |
| on_axis | 17 | -2.11 | 13.40 | 13.40 |
| listening_window | 17 | -1.68 | 7.25 | 7.25 |
| early_reflections | 17 | -2.05 | 7.77 | 7.77 |
| sound_power | 17 | -2.32 | 8.45 | 8.45 |

Mesh convergence: Single production mesh (surface mesh sized at lambda/8 for 4 kHz, H-matrix BEM, 17 frequencies; exact uncompressed TBEM residuals at 1e-7 level on the slowest lanes). No mesh-refinement study was run for this cabinet, so no last-step QoI change exists; this record documents that absence rather than claiming convergence. (DOFs: 6240, last-step QoI change: not run, tolerance: none)

Missing evidence:
- missing complete-speaker observables: ElectricalImpedanceOhm, DisplacementRmsM, PressureThdFraction, CompressionDb, CoilTemperatureK
- complex all-observable speaker gate did not pass
- mesh-convergence record has no last-step QoI change

### asr-carmody-s2000 (Speaker, HeldOut)

- Source: Audio Science Review Klippel NFS measurement of the Carmody S2000 DIY speaker kit (ASR review thread 17507; spinorama dataset 'Carmody S2000 DIY Speaker Kit', origin asr)
- Licence: CC BY-NC-SA 4.0, (c) Audio Science Review LLC; see carmody-s2000/LICENSE.txt
- Frozen file `carmody-s2000/SPL Horizontal.txt` SHA-256 `54fbecc8ed3f133e2754084eb51bd4da72e23651f38d08ee762de2bf12f34f6a`
- Frozen file `carmody-s2000/SPL Vertical.txt` SHA-256 `cadc7bc3c22b0bb2be738e2e7e61132e8c50eb2d601cb629d46d4e5c5a718bfd`
- Frozen file `carmody-s2000/CEA2034.txt` SHA-256 `562acf27b06c216aa7ef9ef92c47fc708cc5a2e11acb46b419af05ecd22496c8`

No predictions submitted yet.
Missing evidence:
- no predictions submitted for this dataset

### genelec-8340a-badroom (Room, HeldOut)

- Source: Author REW measurements 2026-10-09 (SOTF autoeq data_tests 2.0_gen8340a_p1_badroom): Genelec 8340A pair at 4 m in a 10x6x2.5 m room, 4 microphone positions per channel; case.json records the nominal-geometry reconstruction and every modelling assumption (exact speaker/mic coordinates were not recorded)
- Licence: Author's own measurement data, redistributed with the Sonium tree
- Per-dataset model-input SHA-256: `786607cc9ca86558cc9e9cd1301e460be11ec93b1d54a26ed975d2cf6cd1532d`
- Frozen file `genelec-8340a-badroom/left_m1.csv` SHA-256 `04bce5f10d6d0ad3222c7e899ac2308c8ddd05a17c3207325b5e456d17e66325`
- Frozen file `genelec-8340a-badroom/left_m2.csv` SHA-256 `e661dc7b49b823e6f1a9f57cb40b2e4d8fbb66465b708071abafcb4201eaa888`
- Frozen file `genelec-8340a-badroom/left_m3.csv` SHA-256 `6f9bade77fae5d75db2666b1235f9e4b0754d54b49cf0984c1d97793824df846`
- Frozen file `genelec-8340a-badroom/left_m4.csv` SHA-256 `5da9d55adf4eb41d18ffd987ae570cd0036e39e664d0205bd1f57fb54bf27c69`
- Frozen file `genelec-8340a-badroom/right_m1.csv` SHA-256 `d695069f16ef35270e21fb42441cabbf50c00032c006d06b580740edb298574d`
- Frozen file `genelec-8340a-badroom/right_m2.csv` SHA-256 `b9119c859ebc24f048d7b1e894db73817016af5b5217765c6e2afe3dac2b6050`
- Frozen file `genelec-8340a-badroom/right_m3.csv` SHA-256 `77aef7272419e343c15f9f1d2610c84fcb0c8f592ff256aea4a8efa9403ca5dc`
- Frozen file `genelec-8340a-badroom/right_m4.csv` SHA-256 `45952e0cd3cdfcc0b19b594ccbfee9dfc383851f84c274e7e903ba321aaf9eb2`
- Frozen file `genelec-8340a-badroom/recordings.json` SHA-256 `985be3f88b20e4f0a0e3cdbf632c16f4ed9a78902a20201f1f4d93f3d1a095cc`
- Frozen file `genelec-8340a-badroom/case.json` SHA-256 `b7196cb339dfdb19cf64c3f113d8ceb41aa03da18cde92e536ab2d38b4b80b26`
- Prediction SHA-256: `a09a850a13a45af888c9ab743aed129587bb1cbdadf2443b651ed8c616c53c98`
- Worst raw band p90 in acceptance range: 26.80 dB (within: false)
- Headline budget: 32 samples, broadband offset +5.29 dB (reported separately; raw budgets below are not offset-corrected)

| Band (Hz) | n | bias med (dB) | MAE (dB) | p50 | p90 | p95 | max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 20 | 1 | -1.41 | 1.41 | 1.41 | 1.41 | 1.41 | 1.41 |
| 25 | 3 | +1.48 | 2.19 | 2.39 | 2.71 | 2.71 | 2.71 |
| 32 | 3 | +1.18 | 3.10 | 1.18 | 7.46 | 7.46 | 7.46 |
| 40 | 2 | -3.38 | 3.38 | 3.37 | 3.40 | 3.40 | 3.40 |
| 50 | 3 | -12.85 | 11.38 | 12.85 | 18.04 | 18.04 | 18.04 |
| 63 | 3 | +2.64 | 12.46 | 2.64 | 32.93 | 32.93 | 32.93 |
| 80 | 2 | -0.16 | 2.12 | 1.96 | 2.28 | 2.28 | 2.28 |
| 100 | 3 | +3.89 | 6.67 | 3.89 | 14.78 | 14.78 | 14.78 |
| 125 | 3 | +11.71 | 12.25 | 11.71 | 16.80 | 16.80 | 16.80 |
| 160 | 2 | +11.23 | 11.23 | 8.44 | 14.03 | 14.03 | 14.03 |
| 200 | 3 | +14.67 | 14.09 | 14.67 | 24.31 | 24.31 | 24.31 |
| 250 | 3 | +8.79 | 9.06 | 8.79 | 11.82 | 11.82 | 11.82 |
| 315 | 1 | +15.72 | 15.72 | 15.72 | 15.72 | 15.72 | 15.72 |

| Curve | n | offset (dB) | worst raw p90 (dB) | worst raw max (dB) |
| --- | --- | --- | --- | --- |
| r_m1 | 32 | +5.29 | 32.93 | 32.93 |
| l_avg234 | 32 | +0.45 | 25.89 | 25.89 |
| r_avg234 | 32 | +5.71 | 26.80 | 26.80 |

Mesh convergence: no record attached.

Missing evidence:
- no mesh-convergence record attached

