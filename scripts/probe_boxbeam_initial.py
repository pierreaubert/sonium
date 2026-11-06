"""Combine actual startup inertia with pinned COQINI five-point integration tables."""
import argparse
import ctypes as ct
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np
from audit_ams_runtime import PIN, read_source
from probe_opencourant_qbat_velocity import constant_provenance


def inertia_nodes(runtime, rows):
    epoch=runtime["epochs"][0]
    if epoch["cycle"]!=0 or runtime.get("source_history_values_unchanged")!=30438:
        raise ValueError("Original full-duration source startup proof required")
    if len(rows)!=979 or any(len(r)!=3 or not all(math.isfinite(x) for x in r)
                            or r[1]<=0. or r[2]<=0. for r in rows):
        raise ValueError("Incomplete or invalid original rotational inertia")
    result={}
    for node,mass,inertia in rows:
        if int(node)!=node or int(node) in result or int(node) not in epoch["physical"] \
                or epoch["physical"][int(node)]!=mass:
            raise ValueError("Startup inertia node or physical mass changed")
        result[int(node)]=dict(position=epoch["positions"][int(node)],mass=mass,inertia=inertia)
    if result.keys()!=epoch["positions"].keys(): raise ValueError("Missing original startup node")
    return result


def probe(vendor,build,source_root,scratch,output):
    scratch.mkdir(parents=True,exist_ok=False)
    runtime,run=read_source(source_root)
    path=run/"miniqa_ams_inertia.txt";rows=[list(map(float,l.split())) for l in path.read_text().splitlines()]
    nodes=inertia_nodes(runtime,rows)
    paths=["engine/source/elements/shell/coqini.F","engine/share/includes/com20_c.inc",
           "common_source/modules/constant_mod.F","starter/source/general_controls/computation/aleat.F",
           "starter/source/general_controls/computation/hm_read_rand.F"]
    raw=[subprocess.check_output(["git","-C",str(vendor),"show",PIN+":"+p]) for p in paths]
    compatibility={paths[i]:constant_provenance(raw[i],(build/paths[i]).read_bytes()) for i in [1,2]}
    (scratch/"coqini.F").write_bytes(raw[0])
    wrapper='''      SUBROUTINE POINTS(ZOUT,WOUT,MOUT)
#include "implicit_f.inc"
#include "com20_c.inc"
      DOUBLE PRECISION ZOUT(5),WOUT(5),MOUT(5)
      INTEGER I
      CALL COQINI
      DO I=1,5
        ZOUT(I)=Z0(I,5)
        WOUT(I)=WF(I,5)
        MOUT(I)=WM(I,5)
      ENDDO
      END
'''
    (scratch/"wrapper.F").write_text(wrapper)
    includes=[build/"common_source/includes",build/"common_source/modules",build/"engine/share/includes",
              build/"engine/share/r8",build/"engine/share/spe_inc",build/"build/CMakeFiles/includes_engine_linux64_gf",build/"build/CMakeFiles/modules"]
    flags=["-O0","-shared","-fPIC","-ffp-contract=off","-frounding-math","-DMYREAL8","-DCOMP_GFORTRAN=1",
           "-DCPP_mach=CPP_p4linux964","-DCPP_rel=80","-DCPP_comp=f90","-ffixed-line-length-none","-std=legacy","-fcheck=all"]
    library=scratch/"probe.so"
    subprocess.run(["gfortran",*flags,*["-I"+str(p) for p in includes],str(scratch/"coqini.F"),str(scratch/"wrapper.F"),"-o",str(library)],check=True)
    lib=ct.CDLL(str(library.resolve()));arrays=[np.zeros(5) for _ in range(3)]
    lib.points_(*[a.ctypes.data_as(ct.c_void_p) for a in arrays])
    doc=dict(commit=PIN,full_case_qualified=False,physical_work_certified=False,source_history_values_unchanged=30438,
        nodes=nodes,thickness_points=dict(z=arrays[0].tolist(),weight=arrays[1].tolist(),moment=arrays[2].tolist()),
        source_sha256={p:hashlib.sha256(b).hexdigest() for p,b in zip(paths,raw)},constant_compatibility=compatibility,
        inertia_trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),wrapper_sha256=hashlib.sha256(wrapper.encode()).hexdigest(),
        library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),compiler_flags=flags,
        scope="All979 actual source startup positions,physical nodal masses and rotational inertias;original fullEND8.01 histories unchanged. Five-point normalized COQINI layer coordinates,membrane weights and legacy single-precision moment weights compiled from pinned full source. No native transient qualification.")
    with output.open("xb") as f:f.write(gzip.compress(json.dumps(doc,separators=(",",":"),allow_nan=False).encode(),mtime=0))
    print("979 startup position/mass/inertia controls and5 compiled COQINI points;no full-case qualification")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ["vendor","build","source_root","scratch","output"]:p.add_argument(name,type=Path)
    a=p.parse_args();probe(a.vendor,a.build,a.source_root,a.scratch,a.output)
