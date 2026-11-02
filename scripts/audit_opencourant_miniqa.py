#!/usr/bin/env python3
"""Inventory vendor miniqa decks and distinguish goldens from native evidence.

Source mentions are navigation hints, never proof of a native solve. Reviewed
coverage below records the scope of existing comparisons, not their runtime pass
status. Every vendor data directory is retained, including disabled cases.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess

# Explicit scope review of the case-specific QA entry points. Generic harvest,
# parser, restart and material tests do not establish full spatial deck parity.
REVIEWED = {
    "INTERF/INT_7/igsti/small_boule_igsti": ("spatial-parity-implemented", "bin/fem_opencourant_small_boule_igsti.rs", "Original149-node113-shell IGSTI ball model, two original TYPE7 interfaces and fullEND0.13. Permanent fresh native9.765625e-9/4.8828125e-9 gate passes all76 histories, all four parity combinations and native/source convergence at unchanged1%/0.1%/1e-8 limits;460 threshold checks pass. Newest original source.000703125 also passes every history. Independent accounted work and kinetic identities pass; signed source defects and raw physical residual remain explicit, with no physical-conservation certification. Complete evidence in native_qualification.json. Nested dtmin_02 is a different unqualified original model."),
    "INTERF/INT_7/small_boule": ("spatial-parity-implemented", "bin/fem_opencourant_small_boule.rs", "Original149-node113-shell ball-impact model, original geometry/loads/TYPE7/wall controls and fullEND0.13. Permanent fresh native9.765625e-9/4.8828125e-9 gate passes all64 histories, native/source temporal convergence and all four parity comparisons with unchanged1%/0.1%/1e-8 budgets;388 threshold checks pass. Newest unchanged-source refinement also passes every history. Independent accounted discrete work and kinetic identities pass; signed source defects and raw physical residual remain explicit, with no physical-conservation certification. Complete fresh traces/result/provenance retained in native_qualification.json."),
    "INTERF/int357": ("spatial-parity-implemented", "bin/fem_opencourant_int357.rs", "Original 36-node, nine-Q4-shell TYPE3/5/7 and Slide=2 wall model, all 216 DOFs and full 0.001-second duration. All 334 physical histories pass against two independently refined, dense-output vendor trajectories: 320 strict histories and the recorded eight ringing, three symmetry-vanishing and three frictional-ledger certifications. Initial half kick, force-epoch loading, retained wall-impulse knots, exact piecewise-linear L2 integration and cancellation-free fixed-plane anchor slip. Native ringing peak convergence is below 0.59%, and both independent work-ledger audits are below 6.5e-9. Failed diagnostics and reference provenance remain retained."),
    "OPTIONS/NEW_BOX_V11/BOX_GRSHEL": ("spatial-parity-implemented", "bin/fem_opencourant_new_box_grshel.rs", "Original 4906-node, 2800-HEX8 LAW70 foam, 1440 rigid sphere shells, fixed wall, original gravity and three TYPE7 interfaces; full 0.01 duration and exact geometric element groups. All 40 physical histories pass at both native timesteps against both external refinements, with temporal convergence and independent work/energy gates. Original duration has no active contact; contact activation is separately unit tested."),
    "OPTIONS/NEW_BOX_V11/BOX_GRBRICK": ("spatial-parity-implemented", "bin/fem_opencourant_new_box_grbrick.rs", "Original 4906-node, 2800-HEX8 LAW70 foam, 1440 rigid sphere shells, fixed wall, original gravity and three TYPE7 interfaces; full 0.01 duration and exact geometric element groups. All 40 physical histories pass at both native timesteps against both external refinements, with temporal convergence and independent work/energy gates. Original duration has no active contact; contact activation is separately unit tested."),
    "ACCELEROMETRES": ("spatial-parity-implemented", "bin/fem_opencourant_accelerometers.rs", "Original 207-node, 160-shell LAW36 model, five thickness points, exceptional shell thickness, original rotary inertia, V4 frame, two rigid grips and 810 free spatial DOFs; full 0.02551-second trajectory. All 110 histories pass for both native timesteps against both independent external refinements, with native and external convergence, physical work and reference energy identities. Rigid-body histories retain accumulated impulses; accelerometer histories include the original startup impulse and causal fourth-order filter."),
    "INTERF/INT_22/1D_U-SURF_9ELEMS_LAW6_Linear_EOS_EULER_0.FVM": ("spatial-parity-implemented", "bin/fem_opencourant_type22_fluid.rs", "Original 71-node, nine-brick 3D Euler fluid domain, three rigid shells, eight void triangles and all constraints; complete 500-second TYPE22 moving cut-cell trajectory. All 120 physical histories pass against two independent fixed-step external refinements. Native and external convergence use union grids retaining every interpolation knot; geometry-driven native event refinement, physical work, region mass and distinct structural reaction-work accounting are checked."),
    "REFERENCE_STATE_FILES/REFSTA/SOLIDES/law42": ("spatial-parity-implemented", "bin/fem_opencourant_reference_ogden.rs", "Original 1331-node, 1000-solid LAW42 model with complete reference mesh, 1000-increment reference-state initialization, original Z constraints, selected stabilization and kinetic relaxation; full 1.01-second trajectory. All 22 physical histories pass against two independent external refinements, with native and external convergence, raw physical work and reference energy identities. Native event refinement uses only native energy history."),
    "LOIS/FOAM/FOAM429/input_100/isolid_101": ("spatial-parity-implemented", "bin/fem_opencourant_foam429.rs", "Original 1341-node, 1000-solid LAW33 foam with ten collapsed bricks, two rigid platens, all original constraints, TYPE7 V227 contact and all-node gravity; full 0.61-second trajectory. All 428 physical histories pass against two timestep-only external refinements, with 428 native and 428 external convergence checks, independent physical work balance and reference energy identities. Earlier failing diagnostics remain retained."),
    "INTERF/INT_7/fpenmax": ("original-constrained-parity-implemented", "bin/fem_opencourant_fpenmax.rs", "Original 40-node, 26-shell geometry with all 240 coordinates prescribed; native FPENMAX initial-overlap exclusion, assembled mass, exact constraint elimination and inertial work. All 52 physical histories pass at two independent external timestep refinements with dense output resolving the prescribed velocity reversal. Reference convergence and energy identities pass. Original coarse golden remains a failing diagnostic."),
    "COQUES3N/ct3a": ("spatial-parity-implemented", "bin/fem_opencourant_c0_strip.rs", "Original 32-node, 40-triangle C0 shell with all boundary groups, capped plane-stress radial projection, five thickness layers, angle-weighted mass/inertia and full duration 2000. All 663 physical histories pass at two timestep-only external refinements, with native half-step, physical work and reference energy identities. Original coarse reference is preserved."),
    "LOIS/LOI35/NewTests/Coques/test2": ("spatial-parity-implemented", "bin/fem_opencourant_viscoelastic_shell.rs", "Original four-node LAW35 shell with four free in-plane coordinates, Kelvin-state viscoelasticity, QBAT assumed shear, default membrane viscosity and full duration 4e-5. All 39 physical histories pass at two validated timestep-only refinements with no history decimation. Native physical work, half-step and independent quadrature-observation probe refinement are gated; original coarse reference remains a failing diagnostic."),
    "LOIS/LOI66/test_shell": ("spatial-parity-implemented", "bin/fem_opencourant_law66_shells.rs", "Both original LAW66 shell membranes, original imposed motion and four free lateral nodal coordinates, rate-table plasticity and evolving thickness, full time 1.5. All 62 physical histories pass at original and half reference steps; native half-step, physical work balance and analytical constrained-yield checks. Observation-only leading geometric force-work defect retains the external energy diagnostic."),
    "LOIS/LOI12/test1": ("spatial-parity-implemented", "bin/fem_opencourant_law12_axes.rs", "All three original orthotropic bricks, 24 prescribed axial and 48 free lateral DOFs, original default bulk viscosity and full 4-time-unit trajectory. All 73 physical histories pass at independently refined external timesteps with native half-step and physical work checks; constitutive observations exclude separately tracked viscosity dissipation. Original coarse reference remains a failing diagnostic."),
    "LOIS/LOI14": ("spatial-parity-implemented", "bin/fem_opencourant_law14_axes.rs", "All three original orthotropic bricks, 24 prescribed axial and 48 free lateral DOFs, original default bulk viscosity and full 4-time-unit trajectory. All 73 physical histories pass at independently refined external timesteps with native half-step and physical work checks; constitutive observations exclude separately tracked viscosity dissipation. Original coarse reference remains a failing diagnostic."),
    "LOIS/LOI21": ("spatial-parity-implemented", "bin/fem_opencourant_soil_brick.rs", "Original eight-node LAW21 brick with 8 prescribed axial and 16 free lateral DOFs, tabulated compaction and native Drucker-Prager return. All 66 physical histories pass at original and half external timesteps, with independent work, analytical energy and native half-step checks. Stress comparisons include a machine-roundoff tensor allowance; explicit corruption is rejected."),
    "PROP/PROPSOL_ORTH_Istrain": ("original-constrained-parity-implemented", "bin/fem_opencourant_orthotropic_brick.rs", "Original fully prescribed 24-DOF brick with native 3D orthotropic compliance and finite logarithmic strain. All 22 physical global histories pass at original and independently halved reference timesteps; leading LAW12 work-staggering conversion is observation-only, with separate native physical-energy and half-step checks."),
    "EOS/EOS_PUFF_2": ("original-constrained-parity-implemented", "bin/fem_opencourant_puff_expansion.rs", "Original fully prescribed eight-node copper expansion, with native coupled PUFF pressure, Johnson-Cook deviatoric return, temperature and nodal work. All 54 physical histories, full 1200 time units, half-step and energy checks; original unrefined reference."),
    "RESSORT/kjoint2": ("spatial-parity-implemented", "bin/fem_opencourant_kinematic_joint.rs", "Both original rigid blocks with six free generalized DOFs, native bushing and corner-mass inertia, full 20.01 seconds and all 79 physical histories. Original automatic penalty is resolved before timestep refinement; work, impulse, rigid geometry and half-step gates checked."),
    "OPTIONS/frame_or_skew/MOV/frame": ("spatial-parity-implemented", "bin/fem_opencourant_moving_frame.rs", "Full native finite rigid-body and independent ballistic motion; moving skew projection of all 70 physical histories. Validated timestep-only reference refinement resolves zero local acceleration; original reference retained."),
    "OPTIONS/damp/damping_all_nodes/input_44": ("spatial-parity-implemented", "bin/fem_opencourant_damping_all_nodes.rs", "Both original ten-spring chains with assembled stiffness, lumped mass and alpha=40 damping on all nodes; all 472 physical histories, dissipated work and native half-step checked."),
    "OPTIONS/desacti/test2/version_5": ("spatial-parity-implemented", "bin/fem_opencourant_activation.rs", "Original 1144-node, 1020-quad ACTIV axisymmetric transient with sensor-driven deactivation (t=0.5) and reactivation (t=1.0) of quads 904/909/914; component-exact LAW4, JWL/gruneisen EOS, MQVISCB viscosity, QHVIS2 hourglass and TYPE3/5 contact. All 177 physical histories pass same-step parity at both external steps (dt=1e-6 and 5e-7; worst budgets 0.044 coarse, 0.247 fine). Thirty reactivation-pulse histories are certified against the external temporal scatter rather than the strict native 0.1% self-convergence budget: the pulse is a one-step discrete event, the vendor pair itself reaches a 1.33 temporal budget on element 909, and the native temporal change stays within 1.10x the external one (gate bound 1.5x). Independent ledger audit per level: reactivation jump identity holds to 4e-9 of peak ledger, off-switch identity and per-segment closure hold, with a dt-independent 5.5e-3 segment drift from the dual-mass ledger definition (physical-mass kinetic energy vs QMASS2 acceleration masses; gate bound 1e-2). Gate references are stride-4 compactions of the retained full-density precise engines (worst proven decimation budget 4e-5, hashes in gate_precise_provenance.json)."),
    "OPTIONS/damp/new_test_v11": ("spatial-parity-implemented", "bin/fem_opencourant_damped_composite.rs", "Both original ten-quad 15-ply composite panels (264 shell DOFs, six cylindrical walls, prescribed punch, /SHFRA/V4, capped force-difference /DAMP); full 1.001-second trajectory. All 188 physical histories pass at both native timesteps (1e-6/5e-7) against both external legs re-executed with dense 1 ms history output (original engine and its documented /DT refinement; dense engines differ only by /TFILE), with native/external temporal convergence, native energy balance (5.6e-5) and reference energy identities. Six shell stress components per reported element (~2,~4,~16,~19,~21,~24) vanish under the deck's uniaxial bending up to Poisson/numerical coupling: both references carry them within 2% of the same element's dominant ply-stress scale while the vendor pair (relative budgets to 81) and the two identical-physics vendor panels (to 117) cannot reproduce them relatively, so they are certified against that dominant scale with relative budgets retained. EXTERNAL WORK is the O(dt) force-difference damping work (0.08% of total energy; vendor pair relative budget 54.5; native fine matches the refined branch at 0.46) and is certified against NO NAME the same reference-decided way."),
    "RESSORT/prop_type25/input_51": ("spatial-parity-implemented", "bin/fem_opencourant_spring_type25.rs", "Complete native spatial trajectory with radial shear hardening and bending; all histories and native half-step pass against independently refined external timestep. Original coarse reference retained; runtime proves only timestep/print controls changed."),
    "RESSORT/prop_type32/ILOCK2": ("spatial-parity-implemented", "bin/fem_opencourant_spring_type32.rs", "Complete pretension/locking and free-vibration trajectory; all histories pass against two independently refined external timesteps. Runtime engine-diff checks allow only timestep/print changes; original coarse golden retained as diagnostic."),
    "PROP/spring_beam_Hardening7/Type13/Hardening7": ("spatial-parity-implemented", "bin/fem_opencourant_spring_type13_hardening7.rs", "Complete original beam-spring with axial hysteresis, nonlinear shear, shear couples, free transverse and angular dynamics; all physical histories, independent native work balance and half-step study."),
    "PROP/spring_beam_Hardening7/Type4/Hardening7": ("spatial-parity-implemented", "bin/fem_opencourant_spring_type4_hardening7.rs", "Complete original free transverse trajectory with finite-rotation axial H=7 hysteresis, original imposed X velocity, all physical histories, half-step and independent native work balance."),
    "PROP/spring_beam_Hardening7/Type8/Hardening6": ("original-constrained-parity-implemented", "bin/fem_opencourant_spring_hardening6.rs", "Original full H=6 cyclic trajectory; native nonlinear unloading, original velocity input, all physical channels with explicit staggered velocity sampling, half-step and energy-residual checks."),
    "RESSORT/prop_type8/ecrouissage": ("original-constrained-parity-implemented", "bin/fem_opencourant_spring_hardening.rs", "Complete original cyclic spring with five native H=0/1/2/4/5 modes, original prescribed velocities, all physical channels, energy-residual consistency and half-step study. Standard 1% numerical parity, not vendor replay tolerance."),
    "RESSORT/couple": ("original-constrained-parity-implemented", "bin/fem_opencourant_spring_couple.rs", "Complete original two-node spring with all prescribed velocities, native coupled rupture and energy evolution; all physical history channels and half-step study. Standard 1% numerical parity, not vendor self-replay tolerance."),
    "LOIS/LOI25/test_crasurv_bloc/input_44": ("spatial-parity-implemented", "bin/fem_opencourant_crasurv_shell.rs", "Original 4-node patch with three coincident two-ply LAW25 CRASURV shells ([+45,-45], [0,0], [90,90]), 14 free DOFs under imposed X velocity; full 2 ms trajectory. All 106 physical histories pass at both native timesteps (5e-7/2.5e-7) against both /DT/SHELL external refinements (0.0005/0.00025), with native/external temporal convergence, native work (1.1e-14) and reference energy identities. NO NAME is normalized by EXTERNAL WORK (spring-hardening precedent). The nine transverse shell resultants th_Shell ~3..~5 vanish by symmetry for this in-plane tensile patch (reference weighted RMS about 1e-7 of the same element's axial stress, reference pair relative budgets 40-210): they are certified against the same-element dominant stress scale when both references stay within 1% of it, with relative budgets retained."),
    "LOIS/LOI49/bar2_v44/loi_4_49": ("spatial-parity-implemented", "bin/fem_opencourant_law49_ale.rs", "Original 612-node, 500-cell axisymmetric ALE impact: two disconnected 250-cell copper bars (LAW49 Steinberg and LAW4 Johnson-Cook, polynomial EOS), Donea grid motion, conservative scalar remap, AREZO2 intensive rezoning, SUPG momentum convection and separate material/grid boundary masks; full END=71 trajectory. All 176 physical histories pass at both native timesteps against both converged external refinements (dt caps 0.001/0.0005), with native/external temporal convergence and reference energy identities. The source QFINT2/QCUMU2 strong form has a measured spatial work-pairing defect (AX corrections work against centroid translation; 0.002306 of initial energy, timestep-consistent to 1e-6, proven by an affine element test): the gate bounds it (<=3e-3) and requires the accounted residual after it to close <=1e-4 (measured 2.7e-12), with kinetic closure <=1e-10."),
    "PYTHON/FUNCT_PYTHON": ("spatial-parity-implemented", "bin/fem_opencourant_python_tube.rs", "Original 1052-node, 1000-QEPH-shell tube with two rigid rings, Python-function imposed axial/torsional motion, LAW2/ORTHSTRAIN five-point sections, evolving thickness and original 5% targeted nodal mass control; full 0.0015-second trajectory with 5700 free spatial DOFs. All 52 physical histories pass at both native timesteps (2e-8/1e-8) against both ultrafine external refinements (DTIX 5e-10/2.5e-10; external temporal maximum 2.2e-4), with native/external temporal convergence, native work (4.4e-10) and reference energy identities. NO NAME is each integrator's energy-balance error and is normalized by EXTERNAL WORK as in the verified spring-hardening gates."),
    "IMPOSED/IMPDISP_FGEO": ("spatial-parity-implemented", "bin/fem_opencourant_imposed_geometry.rs", "Original 8428-node, 8200-shell final-geometry model with 4214 prescribed final-coordinate constraints, symmetric V5 frame, ISHELL=1 projected hourglass pattern and original dynamic mass/inertia scaling; full 25-second trajectory. All 40 physical histories pass at both native timesteps against both external DTIX refinements, with native/external temporal convergence, native work (6.2e-12) and reference energy identities. NO NAME is each integrator's energy-balance error and is normalized by EXTERNAL WORK as in the verified spring-hardening gates (its self-relative budget is scale-invariant at about 100 under any refinement)."),
    "KIN_CONSTRAINTS/RBODY/ROTA": ("spatial-parity-implemented", "bin/fem_opencourant_rigid_rotation.rs", "Original two-node ordered-constraint fixture: fixed translations with imposed 2 rad/s rigid rotation over 10 seconds. The vendor trajectory is a timestep-dependent discrete mechanism (finite-chord branch at the original step, cross-product branch at the halved step); the native ordered-constraint integration reproduces each branch against its matching independently executed reference, all 49 physical histories within 1.7e-5 of budget, with cross-branch acceleration budgets above 1 and final-radius separation 0.0198 proving the branches distinct. Discrete-branch parity only; no continuum convergence is claimed for the impulse acceleration."),
    "LOIS/LOI13/solide": ("spatial-parity-implemented", "bin/fem_opencourant_rigid_solids.rs", "Original 732-node box beam: 464 deformable LAW2 bricks plus 48 LAW13 rigid bricks in three freely moving rigid parts, both original boundary cards and exact prescribed velocity ramp; full 8.01-second trajectory. All 22 physical histories pass at both native timesteps against both external refinements, with native/external temporal convergence, rigid-geometry, physical work (2.4e-9) and reference energy identities. NO NAME is each integrator's energy-balance error and is normalized by EXTERNAL WORK as in the verified spring-hardening gates (its self-relative budget is scale-invariant at about 100 under any refinement); its consistency is gated by the reference energy identity."),
    "INTERF/INT_2/pl_dam_ilev": ("spatial-parity-implemented", "bin/fem_opencourant_tied_plates.rs", "Original 18-node, ten-shell TYPE2 spot-tied plates with six-mode spring and original lumped inertia transfer; full 0.501-second trajectory. 173 histories pass 1% relative parity at both native timesteps against both external refinements. The two symmetry-zero spring-moment channels (~6/~7, stiffness 1e5 times deformations of order 1e-13) are reference roundoff: the reference pair fails its own relative temporal budget (1.009) while both references stay within twice the 1e-8 absolute floor, so they are certified by absolute agreement within twice the floor (noise_floor_* metrics; relative budgets retained as informational metrics). Native temporal, work balance and reference energy identities pass."),
    "INTERF/INT_25/tetra4": ("spatial-parity-implemented", "bin/fem_opencourant_type25_tetra.rs", "Original 409-node, 900-element TYPE25 tetra transient (Johnson-Cook plasticity with Johnson failure erosion, rigid master, two TYPE25 interfaces); full END=5 trajectory compared cycle-by-cycle at the external branch timesteps with no interpolation. Coarse branch (dt=1e-4, 50000 cycles): maximum nodal error 1.1e-9 over reported nodes 13/14/170, nodal relative RMS 1.2e-11, six global energy relative RMS <=1.7e-8, and 162 failed elements matching the vendor deletion count. Fine branch (dt=5e-5) gated over the prefix t<=1.40 (maximum nodal error 1.6e-9): beyond that prefix the fine branch amplifies pre-existing ~1e-10 floating-point differences, proven not to be a discrete-event divergence -- an instrumented vendor engine (i25mainf logging) reproduces the native contact event sequence cycle-identically (secondary 534 on segment 219 at 28245/28271/28322; secondary 9 owner switch at 28289) and the vendor coarse/fine pair itself scatters 13.8%/15.0% RMS on node-13 DX/VX (gated >=5% as separation evidence; native fine full trajectory is 0.072/0.095, inside that scatter, recorded informationally). ROTA-style discrete-branch parity; frame-convected element stresses are not gated, as in the prior comparator. References are the unchanged original mesh executed with a history-output-only diagnostic starter and /DTIX-capped engines (deck hashes pinned in the gate)."),
    "INTERF/INT_7/friction": ("spatial-parity-implemented", "bin/fem_opencourant_friction.rs", "Original FRICT41 TYPE7 friction fixture: one Q4 shell (part 1, element 31) pressed and dragged by nodal loads across a fixed 20x20 master shell, third shell stopped by a Slide=2 plane rigid wall (fric 0.2); full END=0.001 trajectory. Native fixed-step explicit shells (NPT=3 LAW2 with IPLA=0 projection, source-faithful TYPE7 quadratic-viscosity contact with the I7DST3 fan closest-feature law, rgwalp wall with its WFEXT ledger convention) at dt=1.5625e-10 and 7.8125e-11 against vendor quarter (/DT 0.0025) and eighth (0.00125) engines. 125 of 130 histories pass strict 1% finest-step parity against both vendor levels (worst 0.966). Five histories (shell-31 internal/rotation energy family and node-31 transverse velocity) are dominated by the free transverse-shear ringing left after the 7.1e-4 impact: a near-cancellation residual (IE about 3.7e-5 against an energy throughput of 25) that the vendor pair itself reproduces only to temporal budgets 1.61-1.88; they are certified with native parity within that vendor scatter (worst ratio 0.74), native peak within 5% of the vendor mean peak (measured 2.7%) and native peak self-convergence <=1% between the finest steps (measured 0.09%). Accounted ledger residual <=7.7e-7 of peak external work (gate bound 1e-4). NO NAME is the hist2.F WA(23) balance evaluated directly; the earlier 1.1-budget offset was the rgwalp tied-branch tangential stop, which the vendor WFEXT ledger never credits (a -0.0112 jump at first wall contact in both vendor runs)."),
    "CRASH/crashsection/box1_42": ("spatial-parity-implemented", "bin/support/crash_box_golden.rs", "Original Q4 crash box impact history; execution status must be checked separately."),
    "CRASH/crashtriangles": ("integrity-only", "bin/fem_crash_shells.rs", "Golden self-consistency only; the separate circular plate is a different fixture."),
    "ALE2D/bar2_v41": ("reduced-native-model", "bin/fem_ale.rs", "Native impact slab invariants; default external replay is a golden round trip."),
}
MATERIAL = {
    "LOIS/LOI2/BESH/input_44", "LOIS/LOI22/sol2223/version_100",
    "LOIS/LOI27/B_POKE_9", "LOIS/LOI44/solides_8pt",
    "LOIS/LOI62/cisaillement", "LOIS/LOI68/cisaillement/test1/input_51",
}


def scope(case):
    if case in REVIEWED:
        return REVIEWED[case]
    if case in {"LOIS/LEAK_MAT/run2_LAW19_quads", "LOIS/LEAK_MAT/run2_LAW58_quads"}:
        return ("native-parity-not-established", "crates/sonium-fem/src/physics/fluid/airbag_porosity.rs",
                "Original602-node588-quad24-triangle folded bag and602-node reference state retained. "
                "Constant /LEAK/MAT gas permeability/contact blockage now implemented and coupled into "
                "gas mass/enthalpy outflow with the joint vent limiter;972 compiled source controls pass. "
                "The former exponential stress-decay helper was not this law and is now explicitly "
                "named stress relaxation. Source-faithful LAW19 passes4032 compiled source updates; "
                "the small-strain reference initializer passes all588 original quadrilaterals and3 warped controls. "
                "The native reference/QBAT ISMSTR11 chain matches compiled geometry,strain and force operators "
                "on588 original quadrilaterals,3 warped and12 evolved controls. "
                "Rotated LAW19 shell/work points pass1008 compiled updates; all588 quads pass controlled "
                "material/force/work composition checks with independent Gauss states and constant-shear work correction. "
                "Full original fabric/reference-state mechanics,pressure loads "
                "and TYPE7/11 contact driver remain incomplete. Dense original source refinements are "
                "retained and fail temporal convergence; no full native case or physical-work qualification.")
    if case == "onefile_rad":
        return ("native-parity-not-established", "bin/fem_opencourant_onefile.rs",
                "Full original851-node768-shell END20 independent native1.25e-6/6.25e-7 pair passes "
                "all111 histories across source/native convergence and all four parity comparisons. "
                "A permanent fresh-solve gate is now registered with668 thresholds, pinned original "
                "source artifacts and independently accounted work1e-6. Raw physical residual and "
                "signed source contact defects remain explicit; no physical-conservation certification. "
                "Actual fresh gate qualification is pending; retained comparison success alone does not promote the case.")
    if case == "INTERF/INT_7/igsti/small_boule_igsti/dtmin_02":
        return ("native-parity-not-established", "examples/miniqa_small_boule.rs --dtmin",
                "Original109-node72-shell END0.0025 model now independently implemented with original "
                "initial velocity, two TYPE7 interfaces, separately proven inactive TYPE19 boundary, "
                "plane wall and both closing-time/stiffness timestep-deletion rules. All70 histories "
                "pass against both matching original source timesteps1e-6/5e-7. Native/source convergence "
                "and cross-step parity remain failed; no qualification or physical-work certification. "
                "Evidence:native_validation.json in the separate nested fixture directory.")
    if case == "INTERF/INT_25/hexa8":
        return ("native-parity-not-established", "examples/miniqa_type25_hexa_transient.rs",
                "Full original409-node120-brick180-shell independent END5 trajectories now pass all72 histories "
                "against each matching original source timestep (.0002/.0001), after source starter mass, "
                "rigid initialization and actual IRESP=0 material-pressure corrections. Cross-timestep "
                "comparisons and native/source temporal convergence remain failed; physical work is not "
                "certified. The case remains unqualified. Evidence:ha8_pressure_caller_validation.json.")
    if case.startswith("SOLIDES/"):
        return "integrity-only", "bin/fem_axisym.rs", "SOLIDES golden presence/schema audit; no original native field solve."
    if case in MATERIAL:
        return "material-replay", "bin/fem_crash_laws.rs", "Constitutive replay driven by harvested kinematics; not independent full spatial evolution."
    if case == "SPH/WavesCompression":
        return "reduced-native-model", "bin/fem_sph.rs", "Native compression invariants; vendor-tolerance replay is external-series or golden round trip."
    if case == "AIRBAG/jetting41b":
        return "prescribed-kinematics-replay", "bin/fem_airbag.rs", "Native monitored-volume updates with prescribed bag kinematics; no coupled spatial bag evolution."
    if case.startswith("FLUIDE_NEW/"):
        return "postprocessing-replay", "bin/fem_caa.rs", "Acoustic radiation from harvested source histories; not original native flow evolution."
    if case.startswith(("SUBMODEL/", "RESTART/")):
        return "contract-replay", "bin/rad_submodel.rs", "Transform/split/restart contracts and harvested continuity; not independent original trajectories."
    if case.startswith("RUPTURE/"):
        return "material-replay", "bin/fem_rupture_native.rs", "Native coupled fracture along prescribed strain paths; no full original spatial fracture solve."
    if case in {"LOIS/LOI50/test1/pid_6/input_44", "LOIS/LOI76/shell/test1/compression"}:
        return "material-replay", "bin/fem_foam_native.rs", "Native constitutive evolution; separate generated foam spatial fixtures are not original miniqa parity."
    if case.startswith("LOIS/LOI51/JWL/01-PG_degenerated/"):
        return "material-replay", "bin/support/foam_material_golden.rs", "Native material-point replay from independently imposed volume; no spatial solve."
    return "native-parity-not-established", "", "No full-deck parity claim assigned by this audit; source mentions need scope review."


def audit(miniqa, qa):
    sources = {str(p.relative_to(qa)): p.read_text() for p in (qa / "bin").rglob("*.rs")}
    records = []
    for data in sorted(miniqa.rglob("data")):
        if not data.is_dir():
            continue
        case = data.parent.relative_to(miniqa).as_posix()
        metadata = data / "test_files.json"
        config = json.loads(metadata.read_text()) if metadata.exists() else {}
        golden = qa / "goldens/miniqa" / (case + ".json")
        doc = json.loads(golden.read_text()) if golden.exists() else {}
        decks = sorted(p for p in data.iterdir() if p.is_file() and p.suffix.lower() in (".rad", ".d00", ".key", ".k"))
        cards = set()
        for deck in decks:
            for line in deck.read_text(errors="replace").splitlines():
                if line.startswith("/"):
                    cards.add(line.strip().split()[0])
        status, entry, note = scope(case)
        records.append({
            "case": case, "enabled": config.get("enabled"),
            "metadata_present": metadata.exists(),
            "golden_present": golden.exists(),
            "golden_case_matches": doc.get("case") == case,
            "golden_normal_termination": doc.get("meta", {}).get("normal_termination"),
            "native_coverage": status, "reviewed_entry": entry, "scope": note,
            "source_mentions": sorted(p for p, text in sources.items() if case in text),
            "deck_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in decks},
            "cards": sorted(cards),
        })
    if not records:
        raise ValueError("miniqa root contains no data directories")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("miniqa", type=Path)
    parser.add_argument("--qa", type=Path, default=Path(__file__).resolve().parents[1] / "crates/sonium-qa")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = audit(args.miniqa, args.qa)
    revision = subprocess.run(["git", "-C", str(args.miniqa), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    result = {
        "schema": "sonium-miniqa-coverage-v1", "vendor_revision": revision.stdout.strip() or None,
        "scope": "Static source/fixture audit. Golden availability and source mentions are not numerical parity or runtime pass evidence. Unclassified cases remain explicitly unestablished.",
        "case_count": len(records), "golden_count": sum(r["golden_present"] for r in records),
        "coverage_counts": dict(sorted(Counter(r["native_coverage"] for r in records).items())),
        "cases": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "cases"}, indent=2))


if __name__ == "__main__":
    main()
