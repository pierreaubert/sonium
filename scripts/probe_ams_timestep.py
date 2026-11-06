"""Compile the unchanged pinned CDT3 routine for selected-shell AMS controls."""
import argparse
import ctypes as ct
import gzip
import hashlib
import itertools
import json
import re
from pathlib import Path
import subprocess

import numpy as np
from audit_ams_runtime import PIN


def source_provenance(pinned, built):
    """Permit only fixed/free-form copyright comments to differ."""
    def payload(raw):
        return b"".join(line for line in raw.splitlines(keepends=True)
                        if not (line.startswith(b"Copyright>")
                                or line.lstrip().startswith(b"!Copyright>")))
    a, b = payload(pinned), payload(built)
    if a != b:
        raise ValueError("Build-root executable source differs from pinned source")
    return dict(pinned_source_sha256=hashlib.sha256(pinned).hexdigest(),
                build_source_sha256=hashlib.sha256(built).hexdigest(),
                executable_payload_sha256=hashlib.sha256(a).hexdigest(),
                executable_payload_identical=True, copyright_header_only_difference=pinned != built)


def probe(vendor, build, scratch, output):
    scratch.mkdir(parents=True, exist_ok=False)
    source = "engine/source/elements/shell/coque/cdt3.F"
    paths = [source, "common_source/modules/constant_mod.F",
             "common_source/modules/elements/element_mod.F90"]
    raw = [subprocess.check_output(["git", "-C", str(vendor), "show", PIN + ":" + p]) for p in paths]
    compatibility = {p: source_provenance(b, (build / p).read_bytes())
                     for p, b in zip(paths[1:], raw[1:])}
    (scratch / "cdt3.F").write_bytes(raw[0])
    wrapper = '''      SUBROUTINE CONTROL(STIFF,MASS,OLD,OFFVAL,VOIDVAL,
     . TARGET,FACTOR,ADDED,LIMIT)
      USE ELEMENT_MOD, ONLY: NIXC
#include "implicit_f.inc"
#include "mvsiz_p.inc"
#include "com01_c.inc"
#include "com08_c.inc"
#include "scr02_c.inc"
#include "scr07_c.inc"
#include "scr17_c.inc"
#include "scr18_c.inc"
#include "sms_c.inc"
      DOUBLE PRECISION STIFF,MASS,OLD,OFFVAL,VOIDVAL,TARGET,
     . FACTOR,ADDED,LIMIT
      my_real YM(MVSIZ),OFF(MVSIZ),STI(MVSIZ),STIR(MVSIZ),
     . OFFG(MVSIZ),DTC(MVSIZ),DT2C(MVSIZ),SSP(MVSIZ),
     . VISCMX(MVSIZ),PX1(MVSIZ),PX2(MVSIZ),PY1(MVSIZ),
     . PY2(MVSIZ),VOL0(MVSIZ),VOL00(MVSIZ),RHO(MVSIZ),
     . ALDT(MVSIZ),ALPE(MVSIZ),MSC(MVSIZ),DMELC(MVSIZ),
     . DTEL(MVSIZ)
      INTEGER NDT(MVSIZ),IXC(NIXC,MVSIZ),INDXOF(MVSIZ),
     . NGL(MVSIZ),NELTST,ITYPTST,IOFC
      YM=ZERO
      OFF=OFFVAL
      STI=STIFF
      STIR=ZERO
      OFFG=VOIDVAL
      DTC=ZERO
      DT2C=ZERO
      SSP=ONE
      VISCMX=ONE
      PX1=ZERO
      PX2=ZERO
      PY1=ZERO
      PY2=ZERO
      VOL0=ONE
      VOL00=ONE
      RHO=ONE
      ALDT=ONE
      ALPE=ONE
      MSC=MASS
      DMELC=OLD
      DTEL=ZERO
      NDT=0
      IXC=0
      INDXOF=0
      NGL=1
      NELTST=0
      ITYPTST=0
      IOFC=0
      NODADT=0
      IDTMIN=0
      IDTMINS=2
      DTFACS=FACTOR
      DTMINS=TARGET
      LIMIT=1D100
      CALL CDT3(1,1,YM,OFF,LIMIT,NELTST,ITYPTST,STI,STIR,
     . OFFG,DTC,NDT,DT2C,IXC,SSP,VISCMX,PX1,PX2,PY1,PY2,
     . VOL0,VOL00,RHO,ALDT,ALPE,INDXOF,NGL,2,IOFC,MSC,
     . DMELC,1,0,DTEL)
      ADDED=DMELC(1)
      END
'''
    (scratch / "wrapper.F").write_text(wrapper)
    includes = [build / "common_source/includes", build / "common_source/modules",
                build / "engine/share/includes", build / "engine/share/r8",
                build / "engine/share/spe_inc", build / "build/CMakeFiles/includes_engine_linux64_gf",
                build / "build/CMakeFiles/modules"]
    flags = ["-O0", "-shared", "-fPIC", "-ffp-contract=off", "-frounding-math", "-DMYREAL8",
             "-DCOMP_GFORTRAN=1", "-DCPP_mach=CPP_p4linux964", "-DCPP_rel=80", "-DCPP_comp=f90",
             "-ffixed-line-length-none", "-std=legacy", "-fcheck=all"]
    inc = ["-I" + str(p) for p in includes]
    library = scratch / "probe.so"
    subprocess.run(["gfortran", *flags, *inc, str(scratch / "cdt3.F"),
                    str(scratch / "wrapper.F"), "-o", str(library)], check=True)
    preprocessed = subprocess.check_output(["gfortran", *flags, *inc, "-E", str(scratch / "cdt3.F")])
    (scratch / "cdt3.preprocessed.F").write_bytes(preprocessed)
    for name in sorted(set(re.findall(r'^# \d+ "([^"]+)"', preprocessed.decode(), re.M))):
        path = Path(name)
        if not path.is_relative_to(build):
            continue
        relative = path.relative_to(build).as_posix()
        pinned = subprocess.check_output(["git", "-C", str(vendor), "show", PIN + ":" + relative])
        compatibility[relative] = source_provenance(pinned, path.read_bytes())
        paths.append(relative)
        raw.append(pinned)
    lib = ct.CDLL(str(library.resolve()))
    controls = []
    for stiffness, mass, old, target, factor, off, void in itertools.product(
            [0., 1e-25, 2., 230000.], [.01, 40.], [0., 100.], [.0015, .00075],
            [.67, .91], [0., .5, 1.], [-1., 0., 1.]):
        values = [stiffness, mass, old, off, void, target, factor, 0., 0.]
        args = [np.array([v]) for v in values]
        lib.control_(*[a.ctypes.data_as(ct.c_void_p) for a in args])
        controls.append(dict(stiffness=stiffness, mass=mass, old=old, off=off, void=void,
                             target=target, factor=factor, increment=float(args[7][0]),
                             timestep=None if args[8][0] == 1e100 else float(args[8][0])))
    doc = dict(commit=PIN, full_case_qualified=False, physical_work_certified=False,
               scope="Full unchanged CDT3 selected-shell branch only; caller supplies independently computed stiffness and MSC. No native shell stiffness, contact evolution, transient driver or case qualification.",
               source_sha256={p: hashlib.sha256(b).hexdigest() for p, b in zip(paths, raw)},
               constant_compatibility=compatibility, compiler_flags=flags,
               wrapper_sha256=hashlib.sha256(wrapper.encode()).hexdigest(),
               preprocessed_sha256=hashlib.sha256(preprocessed).hexdigest(),
               library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(), controls=controls)
    with output.open("xb") as f:
        f.write(gzip.compress(json.dumps(doc, separators=(",", ":"), allow_nan=False).encode(), mtime=0))
    print(f"{len(controls)} full CDT3 controls; no full-case qualification")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["vendor", "build", "scratch", "output"]:
        p.add_argument(name, type=Path)
    a = p.parse_args()
    probe(a.vendor, a.build, a.scratch, a.output)
