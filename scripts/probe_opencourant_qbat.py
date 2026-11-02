"""Export unmodified QBAT geometry and strain operators for native development.

This is element-level evidence, not SMOKE_TEST transient parity. Compile the
vendor routines with their actual declarations and production floating-point
flags. Orthotropic direction handling is disabled by the isotropic property. The original source tree is never modified.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def routine(source, name):
    match = re.search(r"(?mi)^ +SUBROUTINE " + name + r"\(", source)
    if match is None:
        raise ValueError(f"Missing routine {name}")
    end = re.search(r"(?mi)^ +END[ \t]*$", source[match.start():])
    if end is None:
        raise ValueError(f"Missing END for {name}")
    return source[match.start():match.start() + end.end()] + "\n"


def mesh_elements(path):
    nodes, elements, section = {}, [], ""
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        if line.startswith("/"):
            section = line
        elif section == "/NODE":
            nodes[int(line[:10])] = [float(line[i:i+20]) for i in (10, 30, 50)]
        elif section.startswith("/SHELL/"):
            elements.append({"id": int(line[:10]), "part": int(section[7:]),
                             "corners": [nodes[int(line[i:i+10])] for i in (10, 20, 30, 40)]})
        else:
            raise ValueError(f"Unsupported mesh section {section}")
    if len(nodes) != 172 or len(elements) != 123:
        raise ValueError("Original SMOKE_TEST mesh coverage changed")
    return elements


DRIVER = r"""      PROGRAM QBAT_PROBE
      USE ELBUFDEF_MOD
#include "implicit_f.inc"
#include "mvsiz_p.inc"
#include "param_c.inc"
#include "impl1_c.inc"
#include "com08_c.inc"
      TYPE(ELBUF_STRUCT_) :: ELBUF_STR
      INTEGER IXC(7,1),IPLAT(MVSIZ),PID(MVSIZ),MAT(MVSIZ),NGL(MVSIZ)
      INTEGER NG,NPLAT,NPT,I,J,K,NC,IC,IBASIS,INOD(MVSIZ),ISTRESS
      MY_REAL X(3,4),PM(1,1),GEO(1,1),OFFG(MVSIZ),OFF(MVSIZ),
     . AREA(MVSIZ),VCORE(MVSIZ,12),JAC(MVSIZ,4),
     . HX(MVSIZ,4),HY(MVSIZ,4),VQN(MVSIZ,9,4),VQG(MVSIZ,9,4),
     . VQ(MVSIZ,3,3),VJFI(MVSIZ,6,4),VNRM(MVSIZ,12),
     . VASTN(MVSIZ,16),X13(MVSIZ),X24(MVSIZ),Y13(MVSIZ),Y24(MVSIZ),
     . DIRA(1,1),DIRB(1,1),VKSI(4,4),VETA(4,4),
     . BM(MVSIZ,36),BMF(MVSIZ,36),BF(MVSIZ,24),BC(MVSIZ,40),
     . TC(MVSIZ,2,2),BZZ(MVSIZ,8),BRZ(MVSIZ,4,4),
     . KM(9,MVSIZ,36)
      MY_REAL V(3,4),VR(3,4),VXYZ(MVSIZ,12),RXYZ(MVSIZ,8),
     . LL(MVSIZ),DI(MVSIZ,6),FACN(MVSIZ,2),ZL1(MVSIZ),
     . R11(MVSIZ),R12(MVSIZ),R13(MVSIZ),R21(MVSIZ),R22(MVSIZ),
     . R23(MVSIZ),R31(MVSIZ),R32(MVSIZ),R33(MVSIZ),RLZ(MVSIZ,4),
     . THK(MVSIZ),UX(MVSIZ,8),VL(MVSIZ,3,4),XL(MVSIZ,6),
     . XLCOR(MVSIZ,2,3),VDEF(MVSIZ,8),RATEOP(8,24,4)
      MY_REAL VF(MVSIZ,3,4),VM(MVSIZ,2,4),VMZ(MVSIZ,4),
     . FF0(1,5),MM0(1,3),TH12(MVSIZ),VOL(MVSIZ),VOLG(MVSIZ),
     . FOUT(MVSIZ,3,4),MOUT(MVSIZ,3,4),FORCEOP(24,8,4)
      MY_REAL VISCOP(8,8,4),AMU(MVSIZ),SHF(MVSIZ),NU(MVSIZ),
     . RHO(MVSIZ),SSP(MVSIZ),EVIS(12,1)
      INTEGER IPARTC(MVSIZ)
      DOUBLE PRECISION SMSTR(6)
      NPSAV=12
      AMU=.001D0
      SHF=.833D0
      NU=.22000001D0
      RHO=.000734D0
      SSP=SQRT(29000000D0/RHO)
      IPARTC=1
      NPROPM=1
      NPROPG=1
      IMP_CHK=0
      DT1=ZERO
      IMPL_S=0
      IMP_LR=0
      INOD=0
      ELBUF_STR%IDRAPE=0
      IXC(:,1)=[1,1,2,3,4,1,1]
      PM=ZERO
      GEO=ZERO
      DIRA=ZERO
      DIRB=ZERO
      SMSTR=0D0
      READ(*,*) NC
      DO IC=1,NC
        DO I=1,4
          READ(*,*) X(:,I)
        ENDDO
        OFFG=ONE
        OFF=ONE
        VCORE=ZERO
        JAC=ZERO
        HX=ZERO
        HY=ZERO
        VQN=ZERO
        VQG=ZERO
        VQ=ZERO
        VJFI=ZERO
        VNRM=ZERO
        VASTN=ZERO
        BM=ZERO
        NPT=0
        CALL CBACOORK(1,1,X,IXC,PM,OFFG,GEO,AREA,VCORE,JAC,HX,HY,
     .     VQN,VQG,VQ,VJFI,VNRM,VASTN,NPLAT,IPLAT,X13,X24,Y13,Y24,
     .     ELBUF_STR,1,SMSTR,0,NPT,0,DIRA,DIRB,PID,MAT,NGL,OFF,0,1)
        CALL CBAINI3(1,1,VKSI,VETA,
     .    KM(:,:,1),KM(:,:,2),KM(:,:,3),KM(:,:,4),KM(:,:,5),
     .    KM(:,:,6),KM(:,:,7),KM(:,:,8),KM(:,:,9),KM(:,:,10),
     .    KM(:,:,11),KM(:,:,12),KM(:,:,13),KM(:,:,14),KM(:,:,15),
     .    KM(:,:,16),KM(:,:,17),KM(:,:,18),KM(:,:,19),KM(:,:,20),
     .    KM(:,:,21),KM(:,:,22),KM(:,:,23),KM(:,:,24),KM(:,:,25),
     .    KM(:,:,26),KM(:,:,27),KM(:,:,28),KM(:,:,29),KM(:,:,30),
     .    KM(:,:,31),KM(:,:,32),KM(:,:,33),KM(:,:,34),KM(:,:,35),KM(:,:,36))
        CALL CBABEC3(1,1,X13,X24,Y13,Y24,BM,NPLAT,IPLAT)
        WRITE(*,*) NPLAT
        WRITE(*,'(*(ES26.17E3,1X))') AREA(1),JAC(1,:),VCORE(1,:),
     .     VQN(1,:,:),VQG(1,:,:),VQ(1,:,:),VJFI(1,:,:),VNRM(1,:),
     .     VASTN(1,:),HX(1,:),HY(1,:),X13(1),X24(1),Y13(1),Y24(1)
        DO NG=1,4
          BMF=ZERO
          BF=ZERO
          BC=ZERO
          TC=ZERO
          BZZ=ZERO
          BRZ=ZERO
          CALL CBABE3(1,1,NG,VCORE,AREA,JAC(:,NG),VQN,VQG,VJFI,
     .       VNRM,VASTN,HX,HY,VETA,VKSI,BM,BMF,BF,BC,TC,BZZ,NPLAT,
     .       IPLAT,0,BRZ)
          WRITE(*,'(*(ES26.17E3,1X))') BM(1,:),BMF(1,:),BF(1,:),
     .       BC(1,:),TC(1,:,:),BZZ(1,:),BRZ(1,:,:)
        ENDDO
        DO IBASIS=1,24
          V=ZERO
          VR=ZERO
          J=(IBASIS-1)/6+1
          K=MOD(IBASIS-1,6)+1
          IF(K<=3) THEN
            V(K,J)=ONE
          ELSE
            VR(K-3,J)=ONE
          ENDIF
          OFFG=ONE
          OFF=ONE
          NPT=5
          THK=.32D0
          CALL CBACOOR(ELBUF_STR,1,1,X,V,VR,IXC,PM,OFFG,LL,
     .      AREA,VXYZ,RXYZ,VCORE,JAC,HX,HY,VKSI,VETA,VQN,VQG,VQ,
     .      VJFI,VNRM,VASTN,NPLAT,IPLAT,X13,X24,Y13,Y24,OFF,DI,1,
     .      0,NPT,0,1,0,SMSTR,DIRA,DIRB,FACN,ZL1,
     .      R11,R12,R13,R21,R22,R23,R31,R32,R33,INOD,RLZ,
     .      THK,0,UX(:,1),UX(:,2),UX(:,3),UX(:,4),UX(:,5),
     .      UX(:,6),UX(:,7),UX(:,8),VL(:,:,1),VL(:,:,2),VL(:,:,3),
     .      VL(:,:,4),XL(:,1),XL(:,2),XL(:,3),XL(:,4),XL(:,5),
     .      XL(:,6),XLCOR,0)
          DO NG=1,4
            VDEF=ZERO
            BM=ZERO
            CALL CBADEFSH(1,1,X13,X24,Y13,Y24,BM,VDEF,VXYZ,NPLAT,IPLAT)
            CALL CBADEF(1,1,NG,VCORE,AREA,JAC(:,NG),VQN,VQG,VJFI,
     .        VXYZ,RXYZ,VDEF,VNRM,VASTN,HX,HY,VETA,VKSI,BM,BMF,BF,
     .        BC,TC,NPLAT,IPLAT,0,BRZ)
            RATEOP(:,IBASIS,NG)=VDEF(1,:)
          ENDDO
        ENDDO
        WRITE(*,'(*(ES26.17E3,1X))') RATEOP
        DO NG=1,4
          VDEF=ZERO
          BM=ZERO
          CALL CBADEFSH(1,1,X13,X24,Y13,Y24,BM,VDEF,VXYZ,NPLAT,IPLAT)
          CALL CBADEF(1,1,NG,VCORE,AREA,JAC(:,NG),VQN,VQG,VJFI,
     .      VXYZ,RXYZ,VDEF,VNRM,VASTN,HX,HY,VETA,VKSI,BM,BMF,BF,
     .      BC,TC,NPLAT,IPLAT,0,BRZ)
          DO ISTRESS=1,8
            FF0=ZERO
            MM0=ZERO
            IF(ISTRESS<=3) THEN
              FF0(1,ISTRESS)=ONE
            ELSEIF(ISTRESS<=5) THEN
              FF0(1,9-ISTRESS)=ONE
            ELSE
              MM0(1,ISTRESS-5)=.32D0/12D0
            ENDIF
            VF=ZERO
            VM=ZERO
            VMZ=ZERO
            TH12=.32D0*.32D0
            VOL=.32D0*JAC(:,NG)
            VOLG=.32D0*AREA
            CALL CBAFORI(1,1,NG,JAC(:,NG),THK,TH12,FF0,MM0,1,
     .         BM,BMF,BF,BC,TC,VF,VM,NPLAT,IPLAT,VOL)
            FF0(1,3)=FF0(1,3)/4D0
            CALL CBAFORCT(1,1,VOLG,X13,X24,Y13,Y24,FF0,VF,
     .         NPLAT,IPLAT,OFF,1)
            CALL CBAPROJ(1,1,VQN,VQ,VF,VM,NPLAT,IPLAT,
     .        FOUT(:,1,1),FOUT(:,1,2),FOUT(:,1,3),FOUT(:,1,4),
     .        FOUT(:,2,1),FOUT(:,2,2),FOUT(:,2,3),FOUT(:,2,4),
     .        FOUT(:,3,1),FOUT(:,3,2),FOUT(:,3,3),FOUT(:,3,4),
     .        MOUT(:,1,1),MOUT(:,1,2),MOUT(:,1,3),MOUT(:,1,4),
     .        MOUT(:,2,1),MOUT(:,2,2),MOUT(:,2,3),MOUT(:,2,4),
     .        MOUT(:,3,1),MOUT(:,3,2),MOUT(:,3,3),MOUT(:,3,4),
     .        VCORE,DI,VMZ,0,OFF)
            DO J=1,4
              FORCEOP(6*(J-1)+1:6*(J-1)+3,ISTRESS,NG)=FOUT(1,:,J)
              FORCEOP(6*(J-1)+4:6*J,ISTRESS,NG)=MOUT(1,:,J)
            ENDDO
          ENDDO
        ENDDO
        WRITE(*,'(*(ES26.17E3,1X))') FORCEOP
        DO NG=1,4
          DO ISTRESS=1,8
            VDEF=ZERO
            VDEF(1,ISTRESS)=ONE
            FF0=ZERO
            MM0=ZERO
            EVIS=ZERO
            CALL CBAVISC(1,1,VDEF,AMU,OFF,SHF,NU,RHO,SSP,JAC(:,NG),
     .        THK,FF0,MM0,0,1,IPARTC,EVIS,ZERO,1)
            VISCOP(1:3,ISTRESS,NG)=FF0(1,1:3)
            VISCOP(4,ISTRESS,NG)=FF0(1,5)
            VISCOP(5,ISTRESS,NG)=FF0(1,4)
            VISCOP(6:8,ISTRESS,NG)=12D0/.32D0*MM0(1,:)
          ENDDO
        ENDDO
        WRITE(*,'(*(ES26.17E3,1X))') VISCOP
      ENDDO
      END
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vendor", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mesh", type=Path, default=Path(
        "crates/sonium-qa/goldens/miniqa-refined/SMOKE_TEST/TWISBEAMD0B"))
    args = parser.parse_args()
    root = args.vendor.resolve()
    shell = root / "engine/source/elements/shell/coqueba"
    source_paths = [shell / "cbacoork.F", shell / "cbabe3.F", shell / "cbake3.F",
                    root / "engine/source/elements/sh3n/coquedk/cdkcoor3.F"]
    rate_source = shell / "cbadef.F"
    coordinate_source = shell / "cbacoor.F"
    direction_source = root / "engine/source/elements/shell/coque/cortdir3.F"
    force_source = shell / "cbafori.F"
    projection_source = shell / "cbaproj.F"
    viscosity_source = shell / "cbavisc.F"
    elements = mesh_elements(args.mesh)
    planar = np.array([[0.,0.,0.], [2.,0.,0.], [2.,1.,0.], [0.,1.,0.]])
    warped = planar.copy()
    warped[2,2] = .3
    angle = .713
    axis = np.array([1.,2.,3.]) / np.sqrt(14.)
    cross = np.array([[0.,-axis[2],axis[1]], [axis[2],0.,-axis[0]], [-axis[1],axis[0],0.]])
    rotation = np.eye(3)*np.cos(angle)+(1-np.cos(angle))*np.outer(axis,axis)+np.sin(angle)*cross
    controls = [{"control": name, "corners": corners.tolist()}
                for name, corners in [("planar", planar), ("warped", warped),
                  ("planar_rigid", planar @ rotation.T + [3.,-7.,2.]),
                  ("warped_rigid", warped @ rotation.T + [3.,-7.,2.])]]
    # Distortion and warping vary independently so the regular original mesh
    # cannot hide sign errors in hourglass or membrane-bending terms.
    random = np.random.default_rng(357)
    for i in range(12):
        corners = planar.copy()
        corners[:,:2] += random.uniform(-.15,.15,(4,2))
        if i % 2:
            corners[:,2] += random.uniform(-.15,.15,4)
        controls.append({"control": f"distorted_{i}", "corners": corners.tolist()})
    cases = controls + elements
    build = root / "engine/cbuild_engine_linux64_gf/CMakeFiles"
    includes = [root / "common_source/includes", root / "common_source/modules",
                root / "engine/share/includes", root / "engine/share/r8",
                root / "engine/share/spe_inc", build / "includes_engine_linux64_gf",
                build / "modules"]
    flags = ["-O3", "-fdec-math", "-ffp-contract=off", "-frounding-math", "-fopenmp",
             "-DMYREAL8", "-DCOMP_GFORTRAN=1", "-DCPP_mach=CPP_p4linux964",
             "-DCPP_rel=80", "-DCPP_comp=f90", "-ffixed-line-length-none",
             "-fallow-argument-mismatch", "-fallow-invalid-boz", "-std=legacy"]
    with tempfile.TemporaryDirectory(prefix="qbat-operator-") as tmp:
        work = Path(tmp)
        driver = work / "driver.F"
        driver.write_text(DRIVER)
        extracted = work / "extracted.F"
        extracted.write_text(routine(source_paths[2].read_text(), "CBAINI3")
                             + routine(source_paths[3].read_text(), "CLSKEW3")
                             + routine(rate_source.read_text(), "CBADEF")
                             + routine(rate_source.read_text(), "CBADEFSH")
                             + routine(coordinate_source.read_text(), "CBACOOR")
                             + routine(force_source.read_text(), "CBAFORI")
                             + routine(force_source.read_text(), "CBAFORCT")
                             + routine(projection_source.read_text(), "CBAPROJ")
                             + routine(viscosity_source.read_text(), "CBAVISC"))
        # The module's derived-type default initializer is supplied by the same
        # source compilation as the reference engine, never a guessed ABI.
        module_objects = list(build.rglob("elbufdef_mod.F90.o"))
        if len(module_objects) != 1:
            raise ValueError("Build the diagnostic engine to supply its Fortran module")
        ply_objects = list(build.rglob("plyxfem_mod.F.o"))
        if len(ply_objects) != 1:
            raise ValueError("Missing original PLYXFEM module object")
        command = ["gfortran", *flags, *[f"-I{p}" for p in includes], str(driver),
                   str(extracted), str(direction_source), *map(str, source_paths[:2]), str(module_objects[0]), str(ply_objects[0]),
                   "-o", str(work / "probe")]
        compiled = subprocess.run(command, capture_output=True, text=True)
        if compiled.returncode:
            raise RuntimeError(f"QBAT probe compilation failed:\n{compiled.stderr}")
        inputs = str(len(cases))+"\n"+"\n".join(
            " ".join(map(str, row)) for case in cases for row in case["corners"])+"\n"
        executed = subprocess.run([str(work / "probe")], input=inputs, capture_output=True, text=True)
        if executed.returncode:
            raise RuntimeError(f"QBAT probe failed:\n{executed.stderr}")
        lines = executed.stdout.splitlines()
    if len(lines) != 9*len(cases):
        raise ValueError(f"Unexpected output record count {len(lines)}")
    fields = {"area": 1, "jacobian": 4, "vcore": 12, "nodal_frames": 36,
              "gauss_frames": 36, "element_frame": 9, "inverse_jacobian": 24,
              "normals": 12, "assumed_terms": 16, "hx": 4, "hy": 4, "diagonals": 4}
    bfields = {"membrane": 36, "curvature_translation": 36, "curvature_rotation": 24,
               "transverse_shear": 40, "tc": 4, "bzz": 8, "brz": 16}

    def split(line, sizes):
        values = list(map(float, line.split()))
        if len(values) != sum(sizes.values()) or not np.isfinite(values).all():
            raise ValueError("Invalid operator values")
        result, offset = {}, 0
        for name, size in sizes.items():
            result[name] = values[offset:offset+size]
            offset += size
        return result

    for i, case in enumerate(cases):
        case["flat"] = bool(int(lines[9*i]))
        case["geometry"] = split(lines[9*i+1], fields)
        case["gauss_operators"] = [split(line, bfields) for line in lines[9*i+2:9*i+6]]
        case["global_rate_operator"] = list(map(float, lines[9*i+6].split()))
        if len(case["global_rate_operator"]) != 768 or not np.isfinite(case["global_rate_operator"]).all():
            raise ValueError("Invalid global strain rate operator")
        case["global_force_operator"] = list(map(float, lines[9*i+7].split()))
        if len(case["global_force_operator"]) != 768 or not np.isfinite(case["global_force_operator"]).all():
            raise ValueError("Invalid global force operator")
        case["numerical_stress_operator"] = list(map(float,lines[9*i+8].split()))
        if len(case["numerical_stress_operator"]) != 256 or not np.isfinite(case["numerical_stress_operator"]).all():
            raise ValueError("Invalid numerical stress operator")
        geometry = case["geometry"]
        if geometry["area"][0] <= 0 or min(geometry["jacobian"]) <= 0:
            raise ValueError("Nonpositive area or Jacobian")
        frame = np.array(geometry["element_frame"]).reshape(3,3,order="F")
        if np.max(np.abs(frame.T @ frame - np.eye(3))) > 1e-12:
            raise ValueError("Element frame is not orthonormal")
        for operators in case["gauss_operators"]:
            bm = np.array(operators["membrane"])
            # Flat branch stores dN/dx,dN/dy; warped branch stores 3x12 B.
            translation = (np.array([sum(bm[:4]),sum(bm[4:8])]) if case["flat"]
                           else bm.reshape(3,12,order="F").reshape(3,4,3).sum(axis=1))
            if np.max(np.abs(translation)) > 1e-12:
                raise ValueError("Membrane operator violates rigid translation")
    if not cases[0]["flat"] or cases[1]["flat"]:
        raise ValueError("Flat/warped branch control failed")
    covariance = []
    for i in (0,1):
        original, moved = cases[i]["geometry"], cases[i+2]["geometry"]
        scalar_error = max(abs(a-b) for name in ("area","jacobian")
                           for a,b in zip(original[name],moved[name]))
        a = np.array(original["element_frame"]).reshape(3,3,order="F")
        b = np.array(moved["element_frame"]).reshape(3,3,order="F")
        frame_error = float(np.max(np.abs(b-rotation@a)))
        if max(scalar_error, frame_error) > 1e-12:
            raise ValueError("Rigid geometry covariance control failed")
        covariance.append({"control": cases[i]["control"], "scalar_error": scalar_error,
                           "frame_error": frame_error})
    output = {"case": "SMOKE_TEST", "verified": False,
              "scope": "Unmodified QBAT element operators; no transient parity claim",
              "probe_sha256": sha(Path(__file__)), "mesh_sha256": sha(args.mesh),
              "source_sha256": {str(p.relative_to(root)): sha(p) for p in source_paths + [rate_source, coordinate_source, direction_source, force_source, projection_source, viscosity_source]},
              "include_sha256": {str(p.relative_to(root)): sha(p)
                                 for directory in includes for p in directory.glob("*.inc")},
              "module_object_sha256": {"elbufdef": sha(module_objects[0]), "plyxfem": sha(ply_objects[0])},
              "rate_operator_timestep": 0., "force_operator_thickness": .32,
              "force_operator_stress_convention": "Unit membrane/shear stress or unit bending modulus times curvature (MM0=t/12)",
              "compiler": subprocess.check_output(["gfortran","--version"],text=True).splitlines()[0],
              "floating_point_flags": flags, "array_order": "Fortran column-major",
              "rigid_geometry_controls": covariance, "elements": cases}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output, "wt") as stream:
        json.dump(output, stream)
        stream.write("\n")
    print(f"Exported {len(elements)} original elements and {len(controls)} controls; transient remains unverified")


if __name__ == "__main__":
    main()
