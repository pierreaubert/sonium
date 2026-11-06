"""Compile full pinned CHVIS3 for BOXBEAM's multilayer IHBE1 AMS branch."""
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
    source = "engine/source/elements/shell/coque/chvis3.F"
    raw = subprocess.check_output(["git", "-C", str(vendor), "show", PIN + ":" + source])
    text = raw.decode()
    header = text[text.index("      SUBROUTINE CHVIS3("):text.index("      use element_mod")]
    args = "".join(line[6:] for line in header.splitlines()).split("(", 1)[1].rsplit(")", 1)[0]
    args = [v.strip() for v in args.split(",")]
    scalars = ["density", "thickness", "young", "poisson", "area", "px1", "px2", "py1", "py2",
               "vhx", "vhy", "dt", "hm", "hf", "hr", "sound", "a11", "alpe", "viscosity",
               "off", "helas", "hvisc", "hvlin", "stiffness", "shf"]
    assign = dict(RHO="density", THK="thickness", THK0="thickness", YM="young", NU="poisson",
                  AREA="area", PX1="px1", PX2="px2", PY1="py1", PY2="py2", VHX="vhx", VHY="vhy",
                  DT1C="dt", H1="hm", H2="hf", H3="hr", SSP="sound", A11="a11", ALPE="alpe",
                  VISCMX="viscosity", OFF="off", HELAS="helas", HVISC="hvisc", HVLIN="hvlin",
                  STI="stiffness", SHF="shf")
    integers = dict(JFT=1, JLT=1, IHBE=1, NFT=0, ISMSTR="MODE", KFTS=0, IGTYP=2, IGMAT=0, NEL=1)
    arrays = [a for a in args if a not in integers and a not in ["IXC", "IPARTC", "HOUR", "PARTSAV"]]
    commons = ["implicit_f.inc", "mvsiz_p.inc", "com04_c.inc", "com06_c.inc", "param_c.inc",
               "remesh_c.inc", "scr02_c.inc", "scr06_c.inc", "scr14_c.inc", "scr16_c.inc",
               "scr17_c.inc", "sms_c.inc"]
    wrapper = "      SUBROUTINE CONTROL(P,V,OLD,MODE,RESULT)\n      USE ELEMENT_MOD, ONLY: NIXC\n"
    wrapper += "".join('#include "' + p + '"\n' for p in commons)
    wrapper += "      DOUBLE PRECISION P(25),V(6,4),OLD(5),RESULT(28)\n"
    wrapper += "      INTEGER MODE,IXC(NIXC,1),IPARTC(1),I\n"
    wrapper += "      my_real HOUR(1,5),PARTSAV(12,1)\n"
    wrapper += "".join(f"      my_real {a}(MVSIZ)\n" for a in arrays)
    wrapper += "".join(f"      {a}=ZERO\n" for a in arrays)
    wrapper += "      HOUR(1,:)=OLD\n      PARTSAV=ZERO\n      IPARTC=1\n      IXC=0\n      IXC(4,1)=3\n      IXC(5,1)=4\n"
    wrapper += "      NPSAV=12\n      NUMELS=0\n      EHOUR=ZERO\n      NADMESH=0\n      NODADT=0\n      IDT1SH=0\n      IDTMINS=2\n"
    wrapper += "".join(f"      {a}=P({scalars.index(key)+1})\n" for a, key in assign.items())
    wrapper += "      THK02=THK0*THK0\n      SRH1=SQRT(H1)\n      SRH2=SQRT(H2)\n      SRH3=SQRT(H3)\n"
    for d, prefix in enumerate(["VX", "VY", "VZ", "RX", "RY"], 1):
        wrapper += "".join(f"      {prefix}{n}=V({d},{n})\n" for n in range(1, 5))
    wrapper += "      CALL CHVIS3(" + ",".join(str(integers.get(a, a)) for a in args) + ")\n"
    # CHVIS3 emits three translational nodal values; CFINT3 balances the fourth.
    wrapper += "".join(f"      RESULT({1+3*d+n})={name}(1)\n" for d, names in enumerate(
        [["H11", "H12", "H13"], ["H21", "H22", "H23"], ["H31", "H32", "H33"]]) for n, name in enumerate(names))
    wrapper += "".join(f"      RESULT({10+4*d+n})={name}(1)\n" for d, names in enumerate(
        [["B11", "B12", "B13", "B14"], ["B21", "B22", "B23", "B24"]]) for n, name in enumerate(names))
    wrapper += "      RESULT(18:22)=HOUR(1,:)\n      RESULT(23)=STI(1)\n      RESULT(24)=STIR(1)\n      RESULT(25)=EANI(1)\n      RESULT(26)=PARTSAV(8,1)\n      RESULT(27)=EHOUR\n      RESULT(28)=OFF(1)\n      END\n"
    (scratch / "chvis3.F").write_bytes(raw)
    (scratch / "wrapper.F").write_text(wrapper)
    includes = [build / "common_source/includes", build / "common_source/modules", build / "engine/share/includes",
                build / "engine/share/r8", build / "engine/share/spe_inc", build / "build/CMakeFiles/includes_engine_linux64_gf",
                build / "build/CMakeFiles/modules"]
    flags = ["-O0", "-shared", "-fPIC", "-ffp-contract=off", "-frounding-math", "-DMYREAL8",
             "-DCOMP_GFORTRAN=1", "-DCPP_mach=CPP_p4linux964", "-DCPP_rel=80", "-DCPP_comp=f90",
             "-ffixed-line-length-none", "-std=legacy", "-fcheck=all"]
    inc = ["-I" + str(p) for p in includes]
    library = scratch / "probe.so"
    subprocess.run(["gfortran", *flags, *inc, str(scratch / "chvis3.F"), str(scratch / "wrapper.F"), "-o", str(library)], check=True)
    preprocessed = subprocess.check_output(["gfortran", *flags, *inc, "-E", str(scratch / "chvis3.F")])
    (scratch / "chvis3.preprocessed.F").write_bytes(preprocessed)
    hashes = {source: hashlib.sha256(raw).hexdigest()}; compatibility = {}
    paths = ["common_source/modules/constant_mod.F", "common_source/modules/elements/element_mod.F90"]
    paths += [Path(name).relative_to(build).as_posix() for name in sorted(set(
        re.findall(r'^# \d+ "([^"]+)"', preprocessed.decode(), re.M))) if Path(name).is_relative_to(build)]
    for path in paths:
        pinned = subprocess.check_output(["git", "-C", str(vendor), "show", PIN + ":" + path])
        hashes[path] = hashlib.sha256(pinned).hexdigest()
        compatibility[path] = source_provenance(pinned, (build / path).read_bytes())
    lib = ct.CDLL(str(library.resolve())); controls = []
    # Stateful histories exercise changing geometry, velocity, damping and step size.
    for mode, damping, off in itertools.product([1, 2, 11], [0., .3], [0., .5, 1.]):
        old = np.zeros(5)
        for step in range(16):
            scale = 1. + .02 * step
            p = dict(density=.00779999979, thickness=.913999975, young=210000., poisson=.300000012,
                     area=100.*scale, px1=-5.*scale, px2=4.5*scale, py1=-4.8*scale, py2=-5.1*scale,
                     vhx=.02*step, vhy=-.01*step, dt=[0., 1e-12, .0007, .0015][step % 4],
                     hm=.01, hf=.01, hr=1e-5, sound=5432., a11=210000./(1.-.300000012**2),
                     alpe=1.+.01*step, viscosity=(1.+damping*damping)**.5-damping, off=off,
                     helas=.5, hvisc=.5, hvlin=damping, stiffness=float(step), shf=5./6.)
            velocity = np.array([[np.sin((step+1)*(n+1)*(d+1)*.23)*.4 for d in range(6)] for n in range(4)])
            packed = np.array([p[k] for k in scalars]);vel = velocity.T.copy(order="F");saved = old.copy()
            selected = np.array([mode], dtype=np.int32); result = np.zeros(28)
            lib.control_(*[a.ctypes.data_as(ct.c_void_p) for a in [packed, vel, saved, selected, result]])
            force = np.zeros((5, 4));force[:3, :3] = result[:9].reshape(3, 3)
            for d in range(3): force[d, 3] = -force[d, 0]-force[d, 1]-force[d, 2]
            force[3:] = result[9:17].reshape(2, 4)
            if not (result[24] == result[25] == result[26]): raise ValueError("Source work ledgers disagree")
            controls.append(dict(parameters=p, mode=mode, velocity=velocity.tolist(), old=old.tolist(),
                                 history=result[17:22].tolist(), forces=force.tolist(), stiffness=result[22:24].tolist(), work=float(result[24])))
            old = result[17:22].copy()
    doc = dict(commit=PIN, full_case_qualified=False, physical_work_certified=False, controls=controls,
               scope="Full unchanged CHVIS3 IHBE1,IGTYP2,NADMESH0,IDTMINS2 kernel controls only. Physical-model material stiffness/geometry and full native trajectory remain to be coupled and verified.",
               source_sha256=hashes, constant_compatibility=compatibility, compiler_flags=flags,
               wrapper_sha256=hashlib.sha256(wrapper.encode()).hexdigest(), preprocessed_sha256=hashlib.sha256(preprocessed).hexdigest(),
               library_sha256=hashlib.sha256(library.read_bytes()).hexdigest())
    with output.open("xb") as f:
        f.write(gzip.compress(json.dumps(doc, separators=(",", ":"), allow_nan=False).encode(), mtime=0))
    print(f"{len(controls)} full CHVIS3 history/force/stiffness/work controls;no full-case qualification")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["vendor", "build", "scratch", "output"]: p.add_argument(name, type=Path)
    a = p.parse_args();probe(a.vendor, a.build, a.scratch, a.output)
