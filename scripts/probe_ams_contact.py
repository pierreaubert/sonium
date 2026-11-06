"""Compile unchanged I7SMS2 for local positive-node contact mass controls."""
import argparse
import ctypes as ct
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from audit_ams_runtime import PIN
from probe_ams_timestep import source_provenance


def probe(vendor, build, scratch, output):
    scratch.mkdir(parents=True, exist_ok=False)
    relative = "engine/source/interfaces/int07/i7sms2.F"
    raw = subprocess.check_output(["git", "-C", str(vendor), "show", PIN + ":" + relative])
    (scratch / "i7sms2.F").write_bytes(raw)
    # MPI remote-node tables and message sinks are explicitly outside this scope.
    # These stand-ins provide their interfaces; the complete I7SMS2 is unchanged.
    stubs = '''module tri7box
  type integer_table
    integer, pointer :: p(:)
  end type
  type(integer_table) :: nodamsfi(1),procamsfi(1)
end module
module message_mod
  integer, parameter :: aninfo=1
contains
  subroutine ancmsg(msgid,anmode)
    integer :: msgid,anmode
    stop 99
  end subroutine
end module
subroutine arret(code)
  integer :: code
  stop 99
end subroutine
'''
    (scratch / "stubs.f90").write_text(stubs)
    wrapper = '''      SUBROUTINE CONTROL(SELECTED,TANGENT,ELASTIC,DAMPING,
     . FRICTION,WEIGHTS,TARGET,FACTOR,INTTARGET,INTFACTOR,
     . OVERRIDE,LIMIT,ADDED,COUNT,ENDPOINTS)
#include "implicit_f.inc"
#include "mvsiz_p.inc"
#include "parit_c.inc"
#include "task_c.inc"
#include "sms_c.inc"
      INTEGER SELECTED,COUNT,ENDPOINTS(4,2),I,
     . IX1(MVSIZ),IX2(MVSIZ),IX3(MVSIZ),IX4(MVSIZ),
     . NSVG(MVSIZ),NSMS(MVSIZ),SKY(4,3)
      DOUBLE PRECISION TANGENT,ELASTIC,DAMPING,FRICTION,
     . WEIGHTS(4),TARGET,FACTOR,INTTARGET,INTFACTOR,
     . OVERRIDE,LIMIT,ADDED(4),H1(MVSIZ),H2(MVSIZ),
     . H3(MVSIZ),H4(MVSIZ),STIF(MVSIZ),KT(MVSIZ),
     . C(MVSIZ),CF(MVSIZ),MASS(4)
      IX1=11
      IX2=12
      IX3=13
      IX4=14
      NSVG=20
      NSMS=SELECTED
      H1=WEIGHTS(1)
      H2=WEIGHTS(2)
      H3=WEIGHTS(3)
      H4=WEIGHTS(4)
      STIF=TANGENT
      KT=ELASTIC
      C=DAMPING
      CF=FRICTION
      MASS=ZERO
      SKY=0
      LSKYI_SMS=4
      NISKY_SMS=0
      ISPMD=0
      DTMINS=TARGET
      DTFACS=FACTOR
      DTMINS_INT=INTTARGET
      DTFACS_INT=INTFACTOR
      CALL I7SMS2(1,IX1,IX2,IX3,IX4,NSVG,H1,H2,H3,H4,
     . STIF,1,3,MASS,SKY,NSMS,KT,C,CF,OVERRIDE,LIMIT)
      COUNT=NISKY_SMS
      ADDED=MASS
      DO I=1,4
        ENDPOINTS(I,1)=SKY(I,1)
        ENDPOINTS(I,2)=SKY(I,2)
      ENDDO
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
    inc = ["-I" + str(p.resolve()) for p in includes]
    library = scratch / "probe.so"
    subprocess.run(["gfortran", *flags, "-J" + str(scratch.resolve()), "-I" + str(scratch.resolve()), *inc,
                    str(scratch / "stubs.f90"), str(scratch / "i7sms2.F"), str(scratch / "wrapper.F"),
                    "-o", str(library)], check=True)
    preprocessed = subprocess.check_output(["gfortran", *flags, *inc, "-E", str(scratch / "i7sms2.F")])
    (scratch / "i7sms2.preprocessed.F").write_bytes(preprocessed)
    compatibility = {}
    for name in sorted(set(re.findall(r'^# \d+ "([^"]+)"', preprocessed.decode(), re.M))):
        path = Path(name)
        if not path.is_relative_to(build.resolve()): continue
        p = path.relative_to(build.resolve()).as_posix()
        pinned = subprocess.check_output(["git", "-C", str(vendor), "show", PIN + ":" + p])
        compatibility[p] = source_provenance(pinned, path.read_bytes())
    p = "common_source/modules/constant_mod.F"
    compatibility[p] = source_provenance(subprocess.check_output(["git", "-C", str(vendor), "show", PIN + ":" + p]), (build / p).read_bytes())
    lib = ct.CDLL(str(library.resolve()));controls = []
    for selected, tangent, elastic, damping, friction, weights, override in itertools.product(
            [-1, 0, 1], [0., 2., 230000.], [0., 100000.], [0., .3], [0., 200.],
            [[.25]*4, [0., .1, -.2, .7], [0., 0., 0., 1.]], [0., .000375]):
        scalars = [tangent, elastic, damping, friction, .0015, .67, .00075, .91, override, 1e100]
        values = [np.array([x], dtype=np.float64) for x in scalars]
        select = np.array([selected], dtype=np.int32);w = np.array(weights);added = np.zeros(4)
        count = np.zeros(1, dtype=np.int32);endpoints = np.zeros((4, 2), dtype=np.int32, order="F")
        args = [select, *values[:4], w, *values[4:], added, count, endpoints]
        lib.control_(*[a.ctypes.data_as(ct.c_void_p) for a in args])
        controls.append(dict(selected=selected, tangent=tangent, elastic=elastic, damping=damping,
            friction=friction, weights=weights, target=.0015, factor=.67, interface_target=.00075,
            interface_factor=.91, override=override, timestep=None if values[-1][0] == 1e100 else float(values[-1][0]),
            count=int(count[0]), increments=added.tolist(), endpoints=endpoints.tolist()))
    doc = dict(commit=PIN, full_case_qualified=False, physical_work_certified=False, controls=controls,
        source=dict(path=relative, sha256=hashlib.sha256(raw).hexdigest()), compatibility=compatibility,
        wrapper_sha256=hashlib.sha256(wrapper.encode()).hexdigest(), stubs_sha256=hashlib.sha256(stubs.encode()).hexdigest(),
        library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(), compiler_flags=flags,
        scope="Full unchanged I7SMS2 local positive-node branch,including signed selection,zero tangent skip,absolute nonzero shape weights,friction bound,and interface timestep override. Remote/MPI tables and message sinks are stand-ins. Force/geometry inputs are controlled;no native contact detection or trajectory qualification.")
    with output.open("xb") as f: f.write(gzip.compress(json.dumps(doc, separators=(",", ":"), allow_nan=False).encode(), mtime=0))
    print(f"{len(controls)} full I7SMS2 local controls;no full-case qualification")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ["vendor", "build", "scratch", "output"]: p.add_argument(n, type=Path)
    a = p.parse_args();probe(a.vendor, a.build.resolve(), a.scratch, a.output)
