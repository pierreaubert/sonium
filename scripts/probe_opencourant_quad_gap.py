"""Compare quad contact geometry and normal forces with compiled source.

Uses unmodified I7DST3 and extracted I7FOR3 blocks for the uncurved,
frictionless, untied branch. This is operator evidence, not case parity.
"""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np


def arguments(source, routine):
    header = source[source.index(f"      SUBROUTINE {routine}("):].split("C---")[0]
    header = re.sub(r"(?m)^     .", "", header)
    return [s.strip() for s in header.split("(", 1)[1].split(")", 1)[0].replace("\n", "").split(",")]


def force_wrapper(source):
    anchor = "        ELSE\n          DO I=1,JLT-JLT_TIED\nC\n            D1 = SQRT(P1(I))"
    start = source.index("          DO I=", source.index(anchor))
    end = source.index("        ENDIF\nC\n        DO I=1,JLT-JLT_TIED", start)
    conversion = source[start:end]
    start = source.index("        DO I=1,JLT-JLT_TIED\n          IF(IX3(I)/=IX4(I))", end)
    aggregation = source[start:source.index("      ELSE  ! HEAT EXCHANGE", start)]
    start = source.index("      DO I=1,JLT-JLT_TIED\n        S2 = ONE/MAX(EM30,SQRT(N1(I)**2")
    normalization = source[start:source.index("      DO I=1,JLT-JLT_TIED", start + 10)]
    start = source.index("        VX(I) = VXI(I)")
    correction = source[start:source.index("      END DO", start)]
    start = source.index("          DO I=1,JLT-JLT_TIED\n            VIS2(I) = TWO * STIF(I) * MSI(I)")
    damping_scale = source[start:source.index("          ENDDO", start)+len("          ENDDO\n")]
    start = source.index("            DO I=1,JLT-JLT_TIED\n              FAC = STIF(I) / MAX(EM30,STIF(I))", start)
    damping_force = source[start:source.index("            ENDDO", start)+len("            ENDDO\n")]
    elastic_lines = [line for line in source.splitlines() if line in (
        "          FAC = GAPV(I)/MAX( EM10,( GAPV(I)-PENE(I) ) )",
        "            STIF(I) = HALF*STIF(I) * FAC",
        "          FNI(I)= -STIF(I) * PENE(I)")]
    # Both implicit and explicit branches contain some of these lines.
    elastic_lines = list(dict.fromkeys(elastic_lines))
    assert len(elastic_lines) == 3
    ordered = [next(line for line in elastic_lines if pattern in line)
               for pattern in ("FAC =", "STIF(I) =", "FNI(I)=")]
    real_arrays = ([f"{prefix}{i}" for prefix in ["NX", "NY", "NZ", "LB", "LC", "P"] for i in range(1, 5)]
                   + ["GAPV", "STIF", "N1", "N2", "N3", "H1", "H2", "H3", "H4", "PENE", "FNI"])
    real_arrays += ["VXI", "VYI", "VZI", "MSI", "VISCFFRIC"]
    params = real_arrays + ["V", "VISC", "IX1", "IX2", "IX3", "IX4", "FFO", "VN"]
    declaration = "      SUBROUTINE SOURCEFORCE(" + ",".join(params) + ")\n"
    declaration += "      USE CONSTANT_MOD, ONLY: ONE,ZERO,FOURTH,HALF,EM10,EM20,EM30,TWO,ZEP4\n"
    declaration += "      IMPLICIT NONE\n      INTEGER I,JLT,JLT_TIED,IX1(1),IX2(1),IX3(1),IX4(1)\n"
    declaration += "      DOUBLE PRECISION " + ",".join(f"{v}(1)" for v in real_arrays) + "\n"
    declaration += """      DOUBLE PRECISION D1,D2,D3,D4,A1,A2,A3,A4,
     . LA1,LA2,LA3,LA4,H0,H00,S2,FAC,VISC,VISCA,VIS,FF,FFO,DT1INV,
     . V(3,4),VX(1),VY(1),VZ(1),VN(1),VIS2(1)
      JLT=1
      JLT_TIED=0
      DT1INV=0D0
"""
    body = (declaration + conversion + aggregation + normalization
            + "      DO I=1,JLT\n" + correction + "      END DO\n"
            + "      DO I=1,JLT\n" + "\n".join(ordered) + "\n      END DO\n"
            + "      IF(VISC/=ZERO)THEN\n" + damping_scale
            + "      VISCA=ZEP4\n" + damping_force + "      ENDIF\n      END\n")
    return body, params


def geometries(starter, states, dynamic=False):
    if hashlib.sha256(starter.read_bytes()).hexdigest() != "f80552da087d5e20c266a0f7b621cb9c81a4be58b58531947ab0d4fc3aada6ee":
        raise ValueError("Original small_boule physical starter changed")
    nodes, shells, groups = {}, [], {}
    section = ""
    for raw in starter.read_text().splitlines():
        line = raw.strip()
        if line.startswith("/"):
            section = line
            continue
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if section == "/NODE":
            nodes[int(fields[0])] = [float(x) for x in fields[1:]]
        elif section in ("/SHELL/1", "/SHELL/2"):
            shells.append((int(section[-1])-1, int(fields[0]), [int(x) for x in fields[1:]]))
        elif section.startswith("/GRNOD/NODE/") and all(f.isdecimal() for f in fields):
            groups.setdefault(int(section.rsplit("/", 1)[1]), []).extend(map(int, fields))
    rows = [json.loads(line) for line in states.read_text().splitlines()]
    assert len(nodes) == 149 and len(shells) == 113 and rows[-1]["time"] == .13
    ids = list(nodes)
    reference = np.array(list(nodes.values()))
    mass = dict.fromkeys(ids, 0.)
    for _, _, ns in shells:
        q = np.array([nodes[n] for n in ns])
        area = .5 * np.linalg.norm(np.cross(q[2]-q[0], q[3]-q[1]))
        for node in ns:
            mass[node] += .0078 * area / 4
    # Independent analytical sign/magnitude control, separate from case data.
    probes = [dict(master=[[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]],
                   secondary=[0., 0., .25], gap=.5, stiffness=200000.,
                   label=["flat_control", 0, 0, 0])]
    epochs = list(range(0, len(rows), 40))
    if epochs[-1] != len(rows)-1:
        epochs.append(len(rows)-1)
    for epoch in epochs:
        x = dict(zip(ids, reference + np.array(rows[epoch]["displacement"])))
        v = dict(zip(ids, np.array(rows[epoch]["velocity"])))
        for interface, part, group in [(1, 1, 3), (2, 0, 5)]:
            masters = [(eid, ns) for p, eid, ns in shells if p == part]
            gap = min(1., .5 * min(float(np.linalg.norm(reference[ids.index(ns[k])] - reference[ids.index(ns[(k+1) % 4])]))
                                  for _, ns in masters for k in range(4)))
            for eid, ns in masters:
                corners = np.array([x[n] for n in ns])
                center = corners.mean(axis=0)
                reach = max(np.linalg.norm(p-center) for p in corners) + 1.
                for node in groups[group]:
                    if node in ns or np.linalg.norm(x[node]-center) > reach:
                        continue
                    p = dict(master=corners.tolist(), secondary=x[node].tolist(), gap=gap,
                             stiffness=200000., label=[epoch, interface, eid, node])
                    if dynamic:
                        p.update(master_velocity=[v[n][:3].tolist() for n in ns],
                                 secondary_velocity=v[node][:3].tolist(), secondary_mass=float(mass[node]),
                                 damping=[.05, .4, 0., 0.])
                    probes.append(p)
    return probes, len(epochs)


def probe(vendor, native, starter, states, output, dynamic=False):
    root = vendor.resolve()
    source_dir = root / "engine/source/interfaces/int07"
    dst_source = (source_dir / "i7dst3.F").read_text()
    force_source = (source_dir / "i7for3.F").read_text()
    wrapper, force_params = force_wrapper(force_source)
    params = arguments(dst_source, "I7DST3")
    build = root / "engine/cbuild_engine_linux64_gf/CMakeFiles"
    includes = [root / "common_source/includes", root / "common_source/modules", root / "engine/share/includes",
                root / "engine/share/r8", root / "engine/share/spe_inc", build / "includes_engine_linux64_gf", build / "modules"]
    flags = ["-O3", "-shared", "-fPIC", "-ffp-contract=off", "-frounding-math", "-DMYREAL8",
             "-DCOMP_GFORTRAN=1", "-DCPP_mach=CPP_p4linux964", "-DCPP_rel=80", "-DCPP_comp=f90",
             "-ffixed-line-length-none", "-fallow-argument-mismatch", "-fallow-invalid-boz", "-std=legacy"]
    probes, epochs = geometries(starter, states, dynamic)
    native_run = subprocess.run([str(native.resolve())], input=json.dumps(probes), text=True,
                                capture_output=True, check=True)
    actual = json.loads(native_run.stdout)
    assert len(actual) == len(probes)
    integers = set("JLT JLT_NEW INACTI INTFRIC ITIED JLT_TIED IORTHFRIC CAND_N CN_LOC CAND_E CE_LOC NSVG KINI IX1 IX2 IX3 IX4 INDEX INTTH IELECI NSMS IPARTFRICSI IPARTFRICMI IREP_FRICMI IRECT ICURV IADM".split())
    worst, failures, active = 0., [], 0
    with tempfile.TemporaryDirectory() as temporary:
        tmp = Path(temporary)
        (tmp / "wrapper.F").write_text(wrapper + """      INTEGER FUNCTION GETSIZE()
#include "mvsiz_p.inc"
      GETSIZE=MVSIZ
      END
      SUBROUTINE I7CMAJ()
      STOP 99
      END
""")
        subprocess.run(["gfortran", *flags, *[f"-I{p}" for p in includes], str(source_dir / "i7dst3.F"),
                        str(tmp / "wrapper.F"), "-o", str(tmp / "probe.so")], check=True, capture_output=True)
        lib = ct.CDLL(str(tmp / "probe.so"))
        n = lib.getsize_()
        for p, got in zip(probes, actual):
            a = {name: np.zeros(8*n, dtype=np.int32 if name in integers else np.float64) for name in params}
            for name in ["JLT", "CAND_E", "CE_LOC", "CN_LOC", "INDEX"]:
                a[name][0] = 1
            a["CAND_N"][0] = a["NSVG"][0] = 5
            a["STIF"][0] = p["stiffness"]
            a["GAPV"][0] = p["gap"]
            a["MSI"][0] = p.get("secondary_mass", 0.)
            a["V"] = np.array(p.get("master_velocity", np.zeros((4, 3))), order="F").T.copy(order="F")
            a["VISC"] = np.array([.05 if dynamic else 0.])
            for axis, name in enumerate(["VXI", "VYI", "VZI"]):
                a[name][0] = p.get("secondary_velocity", [0.]*3)[axis]
            for axis, coordinate in enumerate("XYZ"):
                a[coordinate+"I"][0] = p["secondary"][axis]
                for k in range(4):
                    a[coordinate+str(k+1)][0] = p["master"][k][axis]
                    a["IX"+str(k+1)][0] = k+1
            lib.i7dst3_(*[a[k].ctypes.data_as(ct.c_void_p) for k in params])
            if a["JLT_NEW"][0] == 0:
                if got is not None:
                    failures.append(dict(label=p["label"], reason="native-only contact"))
                continue
            active += 1
            if got is None:
                failures.append(dict(label=p["label"], reason="source-only contact"))
                continue
            for name in force_params:
                a.setdefault(name, np.zeros(1))
            lib.sourceforce_(*[a[k].ctypes.data_as(ct.c_void_p) for k in force_params])
            expected = -a["FNI"][0] * np.array([a[k][0] for k in ["N1", "N2", "N3"]])
            master = -np.outer([a[k][0] for k in ["H1", "H2", "H3", "H4"]], expected)
            if p["label"][0] == "flat_control":
                np.testing.assert_array_equal(expected, [0., 0., 50000.])
                np.testing.assert_array_equal(master, [[0., 0., -12500.]] * 4)
            err = max(float(np.max(abs(expected-np.array(got["secondary_force"]))/(1+abs(expected)))),
                      float(np.max(abs(master-np.array(got["master_forces"]))/(1+abs(master)))),
                      abs(float(a["PENE"][0])-got["overlap"])/(1+abs(a["PENE"][0])))
            worst = max(worst, err)
            if err > 1e-11:
                failures.append(dict(label=p["label"], error=err, source_force=expected.tolist(), native=got))
    result = dict(verified=False, physical_work_certified=False, case="INTERF/INT_7/small_boule",
                  scope=("Uncurved untied TYPE7 geometry and total normal forces at recorded velocities with source quadratic damping."
                         if dynamic else "Uncurved untied TYPE7 geometry and elastic forces; zero velocities, no damping.") + " No full-case certification.",
                  geometries=len(probes), synthetic_controls=1,
                  source_active=active, epochs=epochs, threshold=1e-11,
                  worst_scaled_error=worst, failures=failures, compiler_flags=flags,
                  source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [source_dir/"i7dst3.F", source_dir/"i7for3.F"]},
                  wrapper_sha256=hashlib.sha256(wrapper.encode()).hexdigest(),
                  native_executable_sha256=hashlib.sha256(native.read_bytes()).hexdigest(),
                  starter_sha256=hashlib.sha256(starter.read_bytes()).hexdigest(),
                  states_sha256=hashlib.sha256(states.read_bytes()).hexdigest())
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps({k: result[k] for k in ["geometries", "source_active", "epochs", "worst_scaled_error"]}))
    if failures:
        raise SystemExit(f"{len(failures)} source/native operator failures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["vendor", "native", "starter", "states", "output"]:
        parser.add_argument(name, type=Path)
    parser.add_argument("--dynamic", action="store_true")
    args = parser.parse_args()
    probe(args.vendor, args.native, args.starter, args.states, args.output, args.dynamic)
