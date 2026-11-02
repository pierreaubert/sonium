"""Check the actual onefile contact caller against compiled original source."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from probe_opencourant_quad_gap import arguments, force_wrapper


def probe(vendor, native, output):
    root = vendor.resolve()
    directory = root / "engine/source/interfaces/int07"
    paths = [directory / "i7dst3.F", directory / "i7for3.F", root / "common_source/modules/constant_mod.F"]
    reference_commit = "33e685176cccf0c539a3ce07aa2096985a284e2a"
    # The reference executable reports this commit. Ignore copyright changes
    # only; reject any functional source drift before deriving a reference.
    for path in paths:
        old = subprocess.run(["git", "-C", str(root), "show", reference_commit+":"+str(path.relative_to(root))],
                             text=True, capture_output=True, check=True).stdout
        code = lambda text: [line for line in text.splitlines() if not line.startswith("Copyright>")]
        if code(old) != code(path.read_text()):
            raise ValueError(f"Functional drift from reference engine commit: {path}")
    control_run = subprocess.run([str(native.resolve()), "--contact-controls"], text=True,
                                 capture_output=True, check=True)
    controls = json.loads(control_run.stdout)
    assert controls["case"] == "onefile_rad" and len(controls["controls"]) == 4
    wrapper, force_params = force_wrapper(paths[1].read_text())
    params = arguments(paths[0].read_text(), "I7DST3")
    build = root / "engine/cbuild_engine_linux64_gf/CMakeFiles"
    includes = [root / "common_source/includes", root / "common_source/modules", root / "engine/share/includes",
                root / "engine/share/r8", root / "engine/share/spe_inc", build / "includes_engine_linux64_gf", build / "modules"]
    flags = ["-O3", "-shared", "-fPIC", "-ffp-contract=off", "-frounding-math", "-DMYREAL8",
             "-DCOMP_GFORTRAN=1", "-DCPP_mach=CPP_p4linux964", "-DCPP_rel=80", "-DCPP_comp=f90",
             "-ffixed-line-length-none", "-fallow-argument-mismatch", "-fallow-invalid-boz", "-std=legacy"]
    integers = set("JLT JLT_NEW INACTI INTFRIC ITIED JLT_TIED IORTHFRIC CAND_N CN_LOC CAND_E CE_LOC NSVG KINI IX1 IX2 IX3 IX4 INDEX INTTH IELECI NSMS IPARTFRICSI IPARTFRICMI IREP_FRICMI IRECT ICURV IADM".split())
    results = []
    with tempfile.TemporaryDirectory() as temporary:
        tmp = Path(temporary)
        (tmp / "wrapper.F").write_text(wrapper + """      INTEGER FUNCTION GETSIZE()
#include "mvsiz_p.inc"
      GETSIZE=MVSIZ
      END
      DOUBLE PRECISION FUNCTION GETRATIO()
      USE CONSTANT_MOD, ONLY: ZEP4
      GETRATIO=ZEP4
      END
      SUBROUTINE I7CMAJ()
      STOP 99
      END
""")
        compiled = subprocess.run(["gfortran", *flags, *[f"-I{p}" for p in includes], str(paths[0]),
                                   str(tmp / "wrapper.F"), "-o", str(tmp / "probe.so")], text=True, capture_output=True)
        if compiled.returncode:
            raise RuntimeError(compiled.stderr)
        lib = ct.CDLL(str(tmp / "probe.so"))
        n = lib.getsize_()
        lib.getratio_.restype = ct.c_double
        ratio = lib.getratio_()
        for control in controls["controls"]:
            p, got = control["input"], control["native"]
            a = {name: np.zeros(8*n, dtype=np.int32 if name in integers else np.float64) for name in params}
            for name in ["JLT", "CAND_E", "CE_LOC", "CN_LOC", "INDEX"]:
                a[name][0] = 1
            a["CAND_N"][0] = a["NSVG"][0] = 5
            a["STIF"][0], a["GAPV"][0], a["MSI"][0] = p["stiffness"], p["gap"], p["secondary_mass"]
            a["V"] = np.array(p["master_velocity"]).T.copy(order="F")
            a["VISC"] = np.array([.05])
            for axis, coordinate in enumerate("XYZ"):
                a[coordinate+"I"][0] = p["secondary"][axis]
                a["V"+coordinate+"I"][0] = p["secondary_velocity"][axis]
                for k in range(4):
                    a[coordinate+str(k+1)][0] = p["master"][k][axis]
                    a["IX"+str(k+1)][0] = k+1
            lib.i7dst3_(*[a[k].ctypes.data_as(ct.c_void_p) for k in params])
            assert a["JLT_NEW"][0] == 1
            for name in force_params:
                a.setdefault(name, np.zeros(1))
            lib.sourceforce_(*[a[k].ctypes.data_as(ct.c_void_p) for k in force_params])
            expected = -a["FNI"][0] * np.array([a[k][0] for k in ["N1", "N2", "N3"]])
            master = -np.outer([a[k][0] for k in ["H1", "H2", "H3", "H4"]], expected)
            dissipation = float(a["FFO"][0] * a["VN"][0]**2)
            error = max(float(np.max(abs(expected-np.array(got["secondary_force"]))/(1+abs(expected)))),
                        float(np.max(abs(master-np.array(got["master_forces"]))/(1+abs(master)))),
                        abs(dissipation-got["normal_dissipation"])/(1+abs(dissipation)))
            results.append(dict(label=control["label"], input=p, source_force=expected.tolist(),
                                source_master_forces=master.tolist(), source_normal_dissipation=dissipation,
                                native=got, scaled_error=error, passes=error<=1e-11))
    report = dict(case="onefile_rad", verified=False, physical_work_certified=False,
                  scope="Four isolated original-face operator controls, not a full-case run",
                  reference_commit=reference_commit, functional_source_matches_reference_commit=True,
                  native_quadratic_ratio=controls["quadratic_damping_ratio"], source_quadratic_ratio=ratio,
                  native_executable_sha256=hashlib.sha256(native.read_bytes()).hexdigest(),
                  source_sha256={str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                  wrapper_sha256=hashlib.sha256(wrapper.encode()).hexdigest(), compiler_flags=flags,
                  controls=results, passing=sum(c["passes"] for c in results), threshold=1e-11)
    output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps({k:report[k] for k in ["passing", "native_quadratic_ratio", "source_quadratic_ratio"]}))
    if report["passing"] != 4 or report["native_quadratic_ratio"] != ratio:
        raise SystemExit("Native onefile contact parameters/forces differ from original source")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["vendor", "native", "output"]:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    probe(args.vendor, args.native, args.output)
