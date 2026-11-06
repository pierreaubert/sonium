"""Compile pinned four-corner AMS assembly and product controls on BOXBEAM topology."""
import argparse
import ctypes as ct
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from probe_opencourant_fabric_reference import COMMIT
from probe_opencourant_qbat_velocity import constant_provenance


def probe(vendor, build, scratch, output):
    scratch.mkdir(parents=True, exist_ok=False)
    paths = ["engine/source/ams/sms_build_mat_2.F", "engine/source/ams/sms_build_diag.F",
             "engine/source/ams/sms_pcg.F", "common_source/modules/constant_mod.F"]
    raw = [subprocess.check_output(["git", "-C", str(vendor), "show", COMMIT + ":" + p]) for p in paths]
    compatibility = constant_provenance(raw[3], (build / paths[3]).read_bytes())
    assembly, diagonal, product = [b.decode() for b in raw[:3]]
    branch = assembly.split("      ELSEIF(ITY==3)THEN\n", 1)[1].split("      ELSEIF(ITY==4)THEN\n", 1)[0]
    branch = branch[branch.index("        DO J=LFT,LLT\n"):]
    diag = diagonal[diagonal.index("          DO I=NODFT,NODLT\nC reset of the past\n"):]
    diag = diag.split("        ELSE\n", 1)[0]
    add_mass = "        IF(TAGSLV_RBY_SMS(N)==0) DIAG_SMS(N) = MS(N)+DIAG_SMS(N)"
    assert add_mass in diagonal
    mav = product[product.index("          DO N=NODFT1_SMS,NODLT1_SMS\n", product.index("      SUBROUTINE SMS_MAV_LT(")):]
    mav = mav.split("        ELSE\n", 1)[0]
    wrapper = """      SUBROUTINE CONTROL(NN,NE,IXC,DMELC,NATIV_SMS,OFFG,
     . MLW,MS,V,DIAG_SMS,W,MATRIX)
      USE CONSTANT_MOD, ONLY: ZERO,HALF,THIRD
      IMPLICIT NONE
      INTEGER NN,NE,IXC(5,NE),NATIV_SMS(NN),MLW
      INTEGER JADC_SMS(4,NE),I,J,K,KK,JJ,IJ,IE,LFT,LLT,NFT,
     . NODFT,NODLT,N,NODFT1_SMS,NODLT1_SMS,INDX1_SMS(NN),
     . IADL(NN+1),JDIL(NN*NN),K3,K2,K1,I3,I2,I1,IDTMINS,
     . OWNER(12*NE),TARGET(12*NE),SLOT
      DOUBLE PRECISION DMELC(NE),OFFG(NE),MS(NN),V(3*NN),
     . DIAG_SMS(NN),W(3*NN),MATRIX(NN,NN),LTK_SMS(12*NE),
     . MELE4,MELE12,LT_SMS(NN*NN),LT_K(NN*NN),DIAG_K(NN),
     . WEIGHT(NN),L_K
      LFT=1
      LLT=NE
      NFT=0
      LTK_SMS=ZERO
      OWNER=0
      TARGET=0
      DO IE=1,NE
        DO K=1,4
          I=IXC(1+K,IE)
          SLOT=(IE-1)*12+(K-1)*3+1
          JADC_SMS(K,IE)=SLOT
          DO KK=1,4
            JJ=IXC(1+KK,IE)
            IF(JJ/=I.AND..NOT.(NATIV_SMS(I)==0.AND.
     .         NATIV_SMS(JJ)==0))THEN
              OWNER(SLOT)=I
              TARGET(SLOT)=JJ
              SLOT=SLOT+1
            ENDIF
          ENDDO
        ENDDO
      ENDDO
""" + branch + """
      MATRIX=ZERO
      DO SLOT=1,12*NE
        I=OWNER(SLOT)
        J=TARGET(SLOT)
        IF(I/=0) MATRIX(I,J)=MATRIX(I,J)+LTK_SMS(SLOT)
      ENDDO
      IJ=1
      DO I=1,NN
        IADL(I)=IJ
        DO J=1,NN
          IF(I/=J.AND.MATRIX(I,J)/=ZERO)THEN
            JDIL(IJ)=J
            LT_SMS(IJ)=MATRIX(I,J)
            IJ=IJ+1
          ENDIF
        ENDDO
      ENDDO
      IADL(NN+1)=IJ
      NODFT=1
      NODLT=NN
""" + diag.replace("JAD_SMS", "IADL") + """
      DO N=1,NN
        DIAG_SMS(N)=MS(N)+DIAG_SMS(N)
        MATRIX(N,N)=DIAG_SMS(N)
        INDX1_SMS(N)=N
      ENDDO
      NODFT1_SMS=1
      NODLT1_SMS=NN
      IDTMINS=1
      WEIGHT=1D0
      DIAG_K=DIAG_SMS
      LT_K=LT_SMS
""" + mav + "      END\n"
    (scratch / "wrapper.F").write_text(wrapper)
    for p, b in zip(paths, raw): (scratch / Path(p).name).write_bytes(b)
    flags = ["-O0", "-shared", "-fPIC", "-ffp-contract=off", "-frounding-math",
             "-ffixed-line-length-none", "-fcheck=all"]
    library = scratch / "probe.so"
    subprocess.run(["gfortran", *flags, "-I" + str(build / "build/CMakeFiles/modules"),
                    str(scratch / "wrapper.F"), "-o", str(library)], check=True)
    root = Path(__file__).resolve().parents[1]
    deck = root / "crates/sonium-qa/goldens/miniqa-refined/AMS/boxbeam/original_starter.rad"
    section = ""; nodes = {}; faces = []
    for line in deck.read_text().splitlines():
        if line.startswith("/"): section = line
        elif line.strip() and not line.startswith(("#", "$")):
            if section == "/NODE":
                values = line.split(); nodes[int(values[0])] = list(map(float, values[1:4]))
            elif section.startswith("/SHELL/"):
                values = [int(line[10*i:10*(i+1)]) for i in range(5)]; faces.append(values)
    assert len(nodes) == 979 and len(faces) == 897
    ids = sorted(nodes); index = {n: i+1 for i, n in enumerate(ids)}; nn = len(ids); ne = len(faces)
    ix = np.array([[f[0], *[index[n] for n in f[1:]]] for f in faces], dtype=np.int32).T.copy(order="F")
    lib = ct.CDLL(str(library.resolve())); controls = []
    for mode in range(10):
        ms = np.array([.1 + .013*(n % 17) for n in ids])
        selected = np.array([int(mode != 0 and (mode % 3 != 0 or n % 4 == 0)) for n in ids], dtype=np.int32)
        off = np.array([float(mode % 4 != 0 or i % 5 != 0) for i in range(ne)])
        dmel = np.array([(.001 if mode < 5 else 20.) * (1 + f[0] % 11) for f in faces])
        mlw = np.array([int(mode != 1)], dtype=np.int32)
        velocity = np.array([[.01*n + .3*mode, .03*(n % 11), -.02*(n % 7)] for n in ids])
        v = velocity.ravel().copy(); diag_out = np.zeros(nn); out = np.zeros(3*nn); matrix = np.zeros((nn, nn), order="F")
        ni = np.array([nn], dtype=np.int32); ei = np.array([ne], dtype=np.int32)
        arrays = [ni, ei, ix, dmel, selected, off, mlw, ms, v, diag_out, out, matrix]
        lib.control_(*[a.ctypes.data_as(ct.c_void_p) for a in arrays])
        controls.append(dict(physical={n: float(ms[i]) for i,n in enumerate(ids)},
            native={n: bool(selected[i]) for i,n in enumerate(ids)},
            quads=[dict(nodes=f[1:], increment=float(dmel[i]), enabled=bool(mlw[0] and off[i]>0)) for i,f in enumerate(faces)],
            vector={n: velocity[i].tolist() for i,n in enumerate(ids)},
            product={n: out.reshape(nn,3)[i].tolist() for i,n in enumerate(ids)},
            rows={n: {ids[j]: float(matrix[i,j]) for j in np.flatnonzero(matrix[i])} for i,n in enumerate(ids)}))
    doc = dict(commit=COMMIT, full_case_qualified=False, physical_work_certified=False,
        scope="Pinned DMELC four-corner assembly,diagonal reduction,and sparse three-axis product controls on all897 BOXBEAM faces/979 node IDs. Synthetic positive physical masses,controlled increments,selections and inactive faces;not actual runtime AMS selection,mass increments,or a full case solve.",
        nodes=979, quads=897, sources={p:hashlib.sha256(b).hexdigest() for p,b in zip(paths,raw)},
        starter_sha256=hashlib.sha256(deck.read_bytes()).hexdigest(), constant_compatibility=compatibility,
        wrapper_sha256=hashlib.sha256(wrapper.encode()).hexdigest(), library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
        compiler_flags=flags, controls=controls)
    with output.open("xb") as f: f.write(gzip.compress(json.dumps(doc, separators=(",", ":"), allow_nan=False).encode(),mtime=0))
    print("10 compiled AMS matrix/product controls on897 original BOXBEAM faces/979 nodes;no full-case qualification")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ["vendor", "build", "scratch", "output"]: p.add_argument(name,type=Path)
    a=p.parse_args(); probe(a.vendor,a.build,a.scratch,a.output)
