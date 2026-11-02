"""Compile pinned QBAT ISMSTR11 operators on the original LEAK quadrilaterals."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

from probe_opencourant_qbat import DRIVER, routine

COMMIT = "33e685176cccf0c539a3ce07aa2096985a284e2a"


def probe(vendor, build_root, reference, scratch, output):
    scratch.mkdir(parents=True, exist_ok=False)
    original = json.loads(reference.read_text())
    if original["commit"] != COMMIT or len(original["controls"]) != 591:
        raise ValueError("Unexpected original reference initializer controls")
    cases = [dict(element=c["element"], corners=c["folded"], reference=c["local"], unfolded=c["reference"])
             for c in original["controls"]]
    # Same frozen shape with new displacement/rotation/warping, rather than only
    # the starter epoch where its initial stress offsets can conceal errors.
    for case in cases[:12]:
        moved = [[p[0] + .03*p[1] + .1, p[1]*1.02 - .2, p[2] + .004*p[0]] for p in case["corners"]]
        cases.append(dict(element=case["element"], corners=moved, reference=case["reference"], unfolded=case["unfolded"], control="evolved"))
    driver = DRIVER.replace("      DOUBLE PRECISION SMSTR(6)", """      DOUBLE PRECISION SMSTR(6)
      MY_REAL GST(1,8),GPG(1,8),DTC(1),EDOT(6,1),EX(1),EY(1),
     . EXY(1),EXZ(1),EYZ(1),KXX(1),KYY(1),KXY(1),WXY(1),
     . FDEF(1,8),GW(1),TOTAL(3,4)
""")
    anchor = "        OFFG=ONE\n        OFF=ONE\n        VCORE=ZERO"
    driver = driver.replace(anchor, "        READ(*,*)SMSTR\n" + anchor)
    call_start = driver.index("          CALL CBACOOR(")
    call_end = driver.index("          DO NG=1,4", call_start)
    call = driver[call_start:call_end].replace("0,NPT,0,1,0,SMSTR", "0,NPT,11,1,0,SMSTR")
    start = driver.index("        CALL CBACOORK(")
    end = driver.index("        CALL CBAINI3(", start)
    driver = driver[:start] + "        V=ZERO\n        VR=ZERO\n        NPT=5\n        THK=.3D0\n" + call + driver[end:]
    driver = driver.replace("0,NPT,0,1,0,SMSTR", "0,NPT,11,1,0,SMSTR")
    # Original LEAK physical thickness, including bending normalization.
    driver = driver.replace(".32D0", ".3D0")
    total = """        DTC=ZERO
        WXY=ZERO
        FDEF=ZERO
        GW=ZERO
        GST=ZERO
        DO NG=1,4
          GPG=ZERO
          VDEF=ZERO
          BM=ZERO
          CALL CBADEFSH(1,1,X13,X24,Y13,Y24,BM,VDEF,VXYZ,NPLAT,IPLAT)
          CALL CBADEF(1,1,NG,VCORE,AREA,JAC(:,NG),VQN,VQG,VJFI,
     .      VXYZ,RXYZ,VDEF,VNRM,VASTN,HX,HY,VETA,VKSI,BM,BMF,BF,
     .      BC,TC,NPLAT,IPLAT,0,BRZ)
          CALL CBASTRA3(GST,GPG,1,1,0,4,VDEF,EX,EY,EXY,EXZ,EYZ,
     .      KXX,KYY,KXY,DTC,EDOT,0,1,UX(:,1),UX(:,2),UX(:,3),
     .      UX(:,4),UX(:,5),UX(:,6),UX(:,7),UX(:,8),
     .      X13,X24,Y13,Y24,BM,11,19,NPLAT,IPLAT,0,WXY,FDEF,GW,1)
          TOTAL(:,NG)=GPG(1,1:3)
        ENDDO
        WRITE(*,'(*(ES26.17E3,1X))') TOTAL
"""
    driver = driver.replace("        WRITE(*,'(*(ES26.17E3,1X))') VISCOP\n", "        WRITE(*,'(*(ES26.17E3,1X))') VISCOP\n" + total)
    shell = "engine/source/elements/shell/coqueba/"
    needed = [(shell+"cbake3.F", ["CBAINI3"]),
              ("engine/source/elements/sh3n/coquedk/cdkcoor3.F", ["CLSKEW3"]),
              (shell+"cbadef.F", ["CBADEF", "CBADEFSH"]),
              (shell+"cbacoor.F", ["CBACOOR"]),
              (shell+"cbafori.F", ["CBAFORI", "CBAFORCT"]),
              (shell+"cbaproj.F", ["CBAPROJ"]),
              (shell+"cbavisc.F", ["CBAVISC"]),
              (shell+"cbastra3.F", ["CBASTRA3"]),
              (shell+"cbabe3.F", None),
              ("engine/source/elements/shell/coque/cortdir3.F", None)]
    provenance, chunks = {}, []
    for path, names in needed:
        raw = subprocess.check_output(["git", "-C", str(vendor), "show", f"{COMMIT}:{path}"])
        provenance[path] = hashlib.sha256(raw).hexdigest()
        source = raw.decode()
        if names is None:
            source = "\n".join(line for line in source.splitlines() if not line.startswith("Copyright>"))
        else:
            source = "\n".join(routine(source, name) for name in names)
        if path.endswith("cortdir3.F"):
            (scratch / "cortdir3.F").write_text(source)
        else:
            chunks.append(source)
    (scratch / "driver.F").write_text(driver)
    (scratch / "extracted.F").write_text("\n".join(chunks))
    build = build_root / "build/CMakeFiles"
    includes = [build_root / "common_source/includes", build_root / "common_source/modules",
                build_root / "engine/share/includes", build_root / "engine/share/r8",
                build_root / "engine/share/spe_inc", build / "includes_engine_linux64_gf", build / "modules"]
    objects = [next(build.rglob(name)) for name in ["elbufdef_mod.F90.o", "plyxfem_mod.F.o"]]
    flags = ["-O3", "-fdec-math", "-ffp-contract=off", "-frounding-math", "-fopenmp",
             "-DMYREAL8", "-DCOMP_GFORTRAN=1", "-DCPP_mach=CPP_p4linux964",
             "-DCPP_rel=80", "-DCPP_comp=f90", "-ffixed-line-length-none",
             "-fallow-argument-mismatch", "-fallow-invalid-boz", "-std=legacy"]
    exe = scratch / "probe"
    command = ["gfortran", *flags, *[f"-I{p}" for p in includes], str(scratch / "driver.F"),
               str(scratch / "extracted.F"), str(scratch / "cortdir3.F"), *map(str, objects), "-o", str(exe)]
    with (scratch / "build.log").open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    rows = [str(len(cases))]
    for case in cases:
        rows.extend(" ".join(map(str, p)) for p in case["corners"])
        rows.append(" ".join(map(str, sum(case["reference"][1:], []))))
    inputs = "\n".join(rows) + "\n"
    (scratch / "inputs.txt").write_text(inputs)
    result = subprocess.check_output([str(exe)], input=inputs, text=True)
    (scratch / "output.txt").write_text(result)
    lines = result.splitlines()
    if len(lines) != len(cases)*10:
        raise ValueError("Incomplete ISMSTR11 source operators")
    fields = {"area": 1, "jacobian": 4, "vcore": 12, "nodal_frames": 36,
              "gauss_frames": 36, "element_frame": 9, "inverse_jacobian": 24,
              "normals": 12, "assumed_terms": 16, "hx": 4, "hy": 4, "diagonals": 4}
    bfields = {"membrane": 36, "curvature_translation": 36, "curvature_rotation": 24,
               "transverse_shear": 40, "tc": 4, "bzz": 8, "brz": 16}
    def split(line, sizes):
        values = list(map(float, line.split()))
        if len(values) != sum(sizes.values()):
            raise ValueError("Invalid source operator size")
        result, offset = {}, 0
        for name, size in sizes.items():
            result[name] = values[offset:offset+size]
            offset += size
        return result
    for i, case in enumerate(cases):
        rows = lines[10*i:10*i+10]
        if int(rows[0]) != 1:
            raise ValueError("ISMSTR11 did not force flat operator geometry")
        case["geometry"] = split(rows[1], fields)
        case["gauss_operators"] = [split(row, bfields) for row in rows[2:6]]
        case["global_rate_operator"] = list(map(float, rows[6].split()))
        case["global_force_operator"] = list(map(float, rows[7].split()))
        case["total_strain"] = list(map(float, rows[9].split()))
        if (len(case["global_rate_operator"]), len(case["global_force_operator"]), len(case["total_strain"])) != (768,768,12):
            raise ValueError("Incomplete source response")
    doc = dict(commit=COMMIT, scope="ISMSTR11 QBAT operators only; no full LEAK transient qualification.",
               source_sha256=provenance, reference_fixture_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
               includes_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for directory in includes for p in directory.glob("*.inc")},
               module_object_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in objects},
               driver_sha256=hashlib.sha256(driver.encode()).hexdigest(), compiler_flags=flags,
               compiler=subprocess.check_output(["gfortran", "--version"], text=True).splitlines()[0],
               executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
               thickness=.3, elements=cases)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as stream, gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as zipped:
        zipped.write((json.dumps(doc, allow_nan=False) + "\n").encode())
    print(f"{len(cases)} compiled ISMSTR11 operators retained")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["vendor", "build_root", "reference", "scratch", "output"]:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    probe(args.vendor, args.build_root, args.reference, args.scratch, args.output)
