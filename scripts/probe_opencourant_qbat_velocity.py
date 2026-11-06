"""Compile explicit finite-step QBAT velocities and active NPT1 numerical forces."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

from probe_opencourant_qbat import DRIVER, routine
from probe_opencourant_qbat_small_strain import COMMIT, probe as geometry_probe


def constant_provenance(pinned, built):
    """Allow only the non-executable fixed-form Copyright> header to differ."""
    def payload(raw):
        return b"".join(line for line in raw.splitlines(keepends=True) if not line.startswith(b"Copyright>"))
    a,b=payload(pinned),payload(built)
    if a!=b:
        raise ValueError("Build-root constants differ from the pinned executable source")
    return dict(pinned_source_sha256=hashlib.sha256(pinned).hexdigest(),
                build_source_sha256=hashlib.sha256(built).hexdigest(),
                executable_payload_sha256=hashlib.sha256(a).hexdigest(),
                executable_payload_identical=True, copyright_header_only_difference=pinned!=built)


def probe(vendor, build_root, reference, scratch, output):
    scratch.mkdir(parents=True, exist_ok=False)
    base_path = scratch / "geometry.json.gz"
    geometry_probe(vendor, build_root, reference, scratch / "base", base_path)
    base = json.loads(gzip.decompress(base_path.read_bytes()))
    prefix = DRIVER[:DRIVER.index("      READ(*,*) NC")]
    prefix = prefix.replace("      NPSAV=12", """      MY_REAL RATES(8,4),STRESSES(8,4),GLOBALFORCE(24),
     . AVGXY,OLDVIS,NPWORK,PRIMARYWORK,GMOD(1)
      NPSAV=12""")
    prefix += """      NU=.35D0
      RHO=8D-7
      SSP=SQRT(.38D0/(1D0-.35D0*.35D0)/RHO)
      GMOD=.14D0
      READ(*,*) NC
      DO IC=1,NC
        DO I=1,4
          READ(*,*)X(:,I)
        ENDDO
        READ(*,*)SMSTR
        DO I=1,4
          READ(*,*)V(:,I)
        ENDDO
        DO I=1,4
          READ(*,*)VR(:,I)
        ENDDO
        READ(*,*)DT1,AMU(1)
        OFFG=ONE
        OFF=ONE
        THK=.3D0
        NPT=1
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
        VXYZ=ZERO
        RXYZ=ZERO
"""
    start = DRIVER.index("          CALL CBACOOR(")
    end = DRIVER.index("          DO NG=1,4", start)
    call = DRIVER[start:end].replace("0,NPT,0,1,0,SMSTR", "0,NPT,11,1,0,SMSTR")
    start = DRIVER.index("        CALL CBAINI3(")
    end = DRIVER.index("        CALL CBABEC3(", start)
    initialize = DRIVER[start:end]
    body = """        WRITE(*,'(*(ES26.17E3,1X))') VXYZ(1,:),RXYZ(1,:)
        VF=ZERO
        VM=ZERO
        VMZ=ZERO
        EVIS=ZERO
        AVGXY=ZERO
        PRIMARYWORK=ZERO
        TH12=.3D0*.3D0
        VOLG=.3D0*AREA
        DO NG=1,4
          BM=ZERO
          VDEF=ZERO
          CALL CBADEFSH(1,1,X13,X24,Y13,Y24,BM,VDEF,VXYZ,NPLAT,IPLAT)
          CALL CBADEF(1,1,NG,VCORE,AREA,JAC(:,NG),VQN,VQG,VJFI,
     .      VXYZ,RXYZ,VDEF,VNRM,VASTN,HX,HY,VETA,VKSI,BM,BMF,BF,
     .      BC,TC,NPLAT,IPLAT,0,BRZ)
          RATES(:,NG)=VDEF(1,:)
          FF0=ZERO
          MM0=ZERO
          CALL CBAVISC(1,1,VDEF,AMU,OFF,SHF,NU,RHO,SSP,JAC(:,NG),
     .      THK,FF0,MM0,1,19,IPARTC,EVIS,DT1,1)
          STRESSES(1:3,NG)=FF0(1,1:3)
          STRESSES(4,NG)=FF0(1,5)
          STRESSES(5,NG)=FF0(1,4)
          STRESSES(6:8,NG)=12D0/.3D0*MM0(1,:)
          VOL=.3D0*JAC(:,NG)
          CALL CBAFORI(1,1,NG,JAC(:,NG),THK,TH12,FF0,MM0,1,
     .      BM,BMF,BF,BC,TC,VF,VM,NPLAT,IPLAT,VOL)
          PRIMARYWORK=PRIMARYWORK+(FF0(1,1)*VDEF(1,1)
     .      +FF0(1,2)*VDEF(1,2))*VOL(1)*DT1
     .      +FF0(1,3)*VDEF(1,3)*VOLG(1)*DT1/4D0
          AVGXY=AVGXY+FF0(1,3)/4D0
        ENDDO
        WRITE(*,'(*(ES26.17E3,1X))')RATES
        WRITE(*,'(*(ES26.17E3,1X))')STRESSES
        FF0=ZERO
        FF0(1,3)=AVGXY
        CALL CBAFORCT(1,1,VOLG,X13,X24,Y13,Y24,FF0,VF,
     .    NPLAT,IPLAT,OFF,1)
        OLDVIS=EVIS(8,1)
        CALL CBAVISNP1(1,1,VXYZ,RXYZ,VCORE,AMU,OFF,RHO,SSP,
     .    AREA,THK,GMOD,DT1,VF,IPARTC,EVIS,0)
        NPWORK=EVIS(8,1)-OLDVIS
        CALL CBAPROJ(1,1,VQN,VQ,VF,VM,NPLAT,IPLAT,
     .    FOUT(:,1,1),FOUT(:,1,2),FOUT(:,1,3),FOUT(:,1,4),
     .    FOUT(:,2,1),FOUT(:,2,2),FOUT(:,2,3),FOUT(:,2,4),
     .    FOUT(:,3,1),FOUT(:,3,2),FOUT(:,3,3),FOUT(:,3,4),
     .    MOUT(:,1,1),MOUT(:,1,2),MOUT(:,1,3),MOUT(:,1,4),
     .    MOUT(:,2,1),MOUT(:,2,2),MOUT(:,2,3),MOUT(:,2,4),
     .    MOUT(:,3,1),MOUT(:,3,2),MOUT(:,3,3),MOUT(:,3,4),
     .    VCORE,DI,VMZ,0,OFF)
        DO J=1,4
          GLOBALFORCE(6*(J-1)+1:6*(J-1)+3)=FOUT(1,:,J)
          GLOBALFORCE(6*(J-1)+4:6*J)=MOUT(1,:,J)
        ENDDO
        WRITE(*,'(*(ES26.17E3,1X))')GLOBALFORCE,EVIS(8,1),NPWORK,PRIMARYWORK
      ENDDO
      END
"""
    driver = prefix + call + initialize + body
    viscosity_path = "engine/source/elements/shell/coqueba/cbavisc.F"
    raw = subprocess.check_output(["git", "-C", str(vendor), "show", f"{COMMIT}:{viscosity_path}"])
    extracted = (scratch / "base/extracted.F").read_text() + "\n" + routine(raw.decode(), "CBAVISNP1")
    (scratch / "driver.F").write_text(driver)
    (scratch / "extracted.F").write_text(extracted)
    build = build_root / "build/CMakeFiles"
    includes = [build_root / "common_source/includes", build_root / "common_source/modules",
                build_root / "engine/share/includes", build_root / "engine/share/r8",
                build_root / "engine/share/spe_inc", build / "includes_engine_linux64_gf", build / "modules"]
    objects = [next(build.rglob(name)) for name in ["elbufdef_mod.F90.o", "plyxfem_mod.F.o"]]
    constant_path="common_source/modules/constant_mod.F"
    constant_source=subprocess.check_output(["git","-C",str(vendor),"show",f"{COMMIT}:{constant_path}"])
    constant_identity=constant_provenance(constant_source,(build_root/constant_path).read_bytes())
    module_interfaces={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (build/"modules").glob("*.mod")}
    exe = scratch / "probe"
    command = ["gfortran", *base["compiler_flags"], *[f"-I{p}" for p in includes], str(scratch/"driver.F"),
               str(scratch/"extracted.F"), str(scratch/"base/cortdir3.F"), *map(str, objects), "-o", str(exe)]
    with (scratch / "build.log").open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    geometries, controls = [], []
    for index, case in enumerate(base["elements"]):
        geometries.append(dict(corners=case["corners"], unfolded=case["unfolded"]))
        normal = case["geometry"]["element_frame"][6:9]
        mixed = [[1.3,-.8,.4],[-.7,.2,1.2],[.5,.9,-.3],[-.2,-.4,.7]]
        modes = [([[.3,-.2,.4]]*4, [[0.,0.,0.]]*4),
                 (mixed, [[0.,0.,0.]]*4),
                 ([[(-1 if n%2 else 1)*.3*v for v in normal] for n in range(4)], [[0.,0.,0.]]*4),
                 ([[-8*v for v in p] for p in mixed], [[.02*(n+1),-.015*(n+1),.01*(n+1)] for n in range(4)])]
        for dt in [0., .0002, .005]:
            for mode in [0,2,1,3]:
                velocity,angular=modes[mode]
                controls.append(dict(geometry=index,dt=dt,damping=0. if mode==0 else .001,
                                     velocity=velocity,angular=angular))
    lines = [str(len(controls))]
    for control in controls:
        case=base["elements"][control["geometry"]]
        lines.extend(" ".join(map(str,p)) for p in case["corners"])
        lines.append(" ".join(map(str,sum(case["reference"][1:],[]))))
        lines.extend(" ".join(map(str,p)) for p in control["velocity"])
        lines.extend(" ".join(map(str,p)) for p in control["angular"])
        lines.append(f"{control['dt']:.17g} {control['damping']:.17g}")
    inputs="\n".join(lines)+"\n"
    (scratch/"inputs.txt").write_text(inputs)
    executed=subprocess.run([str(exe)],input=inputs,text=True,capture_output=True)
    (scratch/"output.txt").write_text(executed.stdout)
    (scratch/"stderr.txt").write_text(executed.stderr)
    executed.check_returncode()
    result=executed.stdout
    rows=result.splitlines()
    if len(rows)!=4*len(controls):
        raise ValueError("Incomplete finite-step QBAT controls")
    history_geometry=None
    history_strain=None
    previous_numerical=None
    history_reported=history_viscous=history_primary=history_np1=0.
    for i,control in enumerate(controls):
        packed,rates,stress,forces=[list(map(float,row.split())) for row in rows[i*4:i*4+4]]
        if (len(packed),len(rates),len(stress),len(forces))!=(20,32,32,27):
            raise ValueError("Incomplete source velocity/force/work response")
        control.update(packed=packed,rates=[rates[g*8:g*8+8] for g in range(4)],
                       stress=[stress[g*8:g*8+8] for g in range(4)],force=forces[:24],
                       reported_work=forces[24],stabilization_work=forces[25],primary_constitutive_work=forces[26])
        # Independent coupled reference: initialize LAW19 at this same shape
        # with zero velocity, then apply this velocity epoch without moving it.
        # Its unchanged membrane trial cancels the reference offset. Equal
        # G23/G31 make the transverse response isotropic for any processed fiber.
        case=base["elements"][control["geometry"]]
        coupled_force=forces[:24].copy()
        material_work=0.
        reported_numerical_work=0.
        for gauss in range(4):
            strain_xz=rates[gauss*8+3]*control["dt"]
            strain_yz=rates[gauss*8+4]*control["dt"]
            sxz=.14*(5/6)*strain_xz
            syz=.14*(5/6)*strain_yz
            for dof in range(24):
                coupled_force[dof]+=sxz*case["global_force_operator"][gauss*192+3*24+dof]
                coupled_force[dof]+=syz*case["global_force_operator"][gauss*192+4*24+dof]
            volume=.3*case["geometry"]["jacobian"][gauss]
            material_work+=.5*(sxz*strain_xz+syz*strain_yz)*volume
            reported_numerical_work+=.5*.3*case["geometry"]["area"][0]/4*stress[gauss*8+2]*rates[gauss*8+2]*control["dt"]
        control.update(coupled_force=coupled_force,material_work=material_work,
                       reported_numerical_work=reported_numerical_work)
        if history_geometry!=control["geometry"]:
            history_geometry=control["geometry"]
            history_strain=[[0.,0.] for _ in range(4)]
            previous_numerical=[[0.]*8 for _ in range(4)]
            history_reported=history_viscous=history_primary=history_np1=0.
        history_force=forces[:24].copy()
        history_material=0.
        for gauss in range(4):
            history_strain[gauss][0]+=rates[gauss*8+3]*control["dt"]
            history_strain[gauss][1]+=rates[gauss*8+4]*control["dt"]
            sxz=.14*(5/6)*history_strain[gauss][0]
            syz=.14*(5/6)*history_strain[gauss][1]
            for dof in range(24):
                history_force[dof]+=sxz*case["global_force_operator"][gauss*192+3*24+dof]
                history_force[dof]+=syz*case["global_force_operator"][gauss*192+4*24+dof]
            volume=.3*case["geometry"]["jacobian"][gauss]
            history_material+=.5*.14*(5/6)*sum(v*v for v in history_strain[gauss])*volume
            # Literal old-normal DEGMB contribution plus CBAENERS's old/new
            # constant membrane shear. Inputs are independently compiled
            # source rates and numerical stresses, not native observations.
            history_reported+=.5*volume*(previous_numerical[gauss][0]*rates[gauss*8]
                +previous_numerical[gauss][1]*rates[gauss*8+1])*control["dt"]
            history_reported+=.5*.3*case["geometry"]["area"][0]/4*(previous_numerical[gauss][2]+stress[gauss*8+2])*rates[gauss*8+2]*control["dt"]
            previous_numerical[gauss]=stress[gauss*8:gauss*8+8]
        history_viscous+=forces[24]
        history_np1+=forces[25]
        history_primary+=forces[26]
        control.update(history_force=history_force,history_material_work=history_material,
            history_reported_numerical_work=history_reported,history_viscous_work=history_viscous,
            history_primary_work=history_primary,history_stabilization_work=history_np1)
    doc=dict(commit=COMMIT,full_case_qualified=False,
             scope="Explicit flat ISMSTR11 finite-step velocity and active NPT1 numerical force/work controls only; no bag transient qualification.",
             coupled_reference_scope="Same-shape reference initialization then a prescribed velocity epoch. Analytic equal-modulus LAW19 transverse response and compiled QBAT force-basis composition; not original bag dynamics or part-axis admission.",
             history_reference_scope="Twelve consecutive prescribed velocity epochs per fixed geometry. Analytic transverse elastic energy and compiled force/stress/rate composition with the literal source old-normal/constant-shear numerical energy-report rule; not a full engine trajectory.",
             base_geometry_fixture_sha256=hashlib.sha256(base_path.read_bytes()).hexdigest(),
             source_sha256={**base["source_sha256"],constant_path:hashlib.sha256(constant_source).hexdigest()},
             includes_sha256=base["includes_sha256"],module_interface_sha256=module_interfaces,
             build_constant_source_provenance=constant_identity,
             module_object_sha256=base["module_object_sha256"],compiler_flags=base["compiler_flags"],
             driver_sha256=hashlib.sha256(driver.encode()).hexdigest(),executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
             density=8e-7,shear_modulus=.14,poisson=.35,sound_speed=(.38/(1-.35*.35)/8e-7)**.5,
             thickness=.3,geometries=geometries,controls=controls)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("wb") as stream,gzip.GzipFile(fileobj=stream,mode="wb",mtime=0) as zipped:
        zipped.write((json.dumps(doc,allow_nan=False)+"\n").encode())
    print(f"{len(controls)} compiled finite-step/NPT1 controls retained")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ["vendor","build_root","reference","scratch","output"]:
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    probe(args.vendor,args.build_root,args.reference,args.scratch,args.output)
