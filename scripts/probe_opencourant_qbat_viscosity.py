"""Check elastic QBAT bending memory through unmodified material/viscosity calls.

The global LAW1 wrapper restores physical membrane stresses from FOR_G, but
passes its persistent MOM directly into the next material update. This probe
uses that exact ordering for a prescribed curvature ramp followed by a hold.
It is material-point evidence, not full SMOKE_TEST parity.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from probe_opencourant_qbat import routine

DRIVER = r"""      PROGRAM QBAT_MEMORY
#include "implicit_f.inc"
#include "mvsiz_p.inc"
#include "param_c.inc"
      MY_REAL G(MVSIZ),GS(MVSIZ),A1(MVSIZ),A2(MVSIZ),NU(MVSIZ),
     . THK(MVSIZ),THK0(MVSIZ),OFF(MVSIZ),FDEF(MVSIZ,8),
     . DEPS(1,8),FOR(1,5),FNEW(1,5),MOM(1,3),MNEW(1,3),
     . VDEF(MVSIZ,8),AMU(MVSIZ),SHF(MVSIZ),RHO(MVSIZ),
     . SSP(MVSIZ),AREA(MVSIZ),EVIS(12,1),DT,YOUNG,TARGET,
     . PHYSICAL(3),RAMP_MOMENT(3),VISCOSITY,RATE
      INTEGER IPARTC(MVSIZ),LEVEL,STEP,NSTEPS,CONTROL,RESTORE
      NPSAV=12
      YOUNG=29000000D0
      NU=.22000001D0
      A1=YOUNG/(ONE-NU*NU)
      A2=NU*A1
      G=YOUNG/(TWO*(ONE+NU))
      GS=.833D0*G
      RHO=.000734D0
      SSP=SQRT(YOUNG/RHO)
      AREA=.25D0
      SHF=.833D0
      OFF=ONE
      THK0=.32D0
      FDEF=ZERO
      TARGET=.001D0
      IPARTC=1
      DO CONTROL=0,1
      DO RESTORE=0,1
      DO LEVEL=1,3
        NSTEPS=1000*2**(LEVEL-1)
        DT=.0001D0/NSTEPS
        AMU=.001D0*CONTROL
        FOR=ZERO
        MOM=ZERO
        EVIS=ZERO
        DO STEP=1,2*NSTEPS
          THK=THK0
          DEPS=ZERO
          RATE=ZERO
          IF(STEP<=NSTEPS)THEN
            RATE=TARGET/(NSTEPS*DT)
            DEPS(1,6)=RATE*DT
          ENDIF
          CALL SIGEPS01G(1,1,G,THK,OFF,GS,A1,A2,NU,THK0,1,
     .      FDEF,0,DEPS(:,1),DEPS(:,2),DEPS(:,3),DEPS(:,5),
     .      DEPS(:,4),DEPS(:,6),DEPS(:,7),DEPS(:,8),
     .      FOR(:,1),FOR(:,2),FOR(:,3),FOR(:,4),FOR(:,5),
     .      MOM(:,1),MOM(:,2),MOM(:,3),FNEW(:,1),FNEW(:,2),
     .      FNEW(:,3),FNEW(:,4),FNEW(:,5),MNEW(:,1),MNEW(:,2),
     .      MNEW(:,3),ZERO)
          FOR=FNEW
          MOM=MNEW
          PHYSICAL=MOM(1,:)
          VDEF=ZERO
          VDEF(1,6)=RATE
          CALL CBAVISC(1,1,VDEF,AMU,OFF,SHF,NU,RHO,SSP,AREA,
     .      THK0,FOR,MOM,0,1,IPARTC,EVIS,DT,1)
          IF(STEP==NSTEPS)RAMP_MOMENT=MOM(1,:)
          IF(RESTORE==1)MOM(1,:)=PHYSICAL
        ENDDO
        VISCOSITY=ONEP414*AMU(1)*RHO(1)*SSP(1)*SQRT(AREA(1))
        WRITE(*,'(3I8,11ES26.17E3)') CONTROL,RESTORE,NSTEPS,DT,
     .     VISCOSITY,ZEP3,THK0(1)*A1(1)*TARGET/12D0,
     .     RAMP_MOMENT,MOM(1,:),EVIS(8,1)
      ENDDO
      ENDDO
      ENDDO
      END
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vendor", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.vendor.resolve()
    paths = {
        "elastic": root / "engine/source/materials/mat/mat001/sigeps01g.F",
        "viscosity": root / "engine/source/elements/shell/coqueba/cbavisc.F",
        "wrapper": root / "engine/source/materials/mat_share/mulawglc.F",
        "caller": root / "engine/source/elements/shell/coqueba/cbaforc3.F",
    }
    build = root / "engine/cbuild_engine_linux64_gf/CMakeFiles"
    includes = [root / "common_source/includes",root / "common_source/modules",
                root / "engine/share/includes",root / "engine/share/r8",
                root / "engine/share/spe_inc",build / "includes_engine_linux64_gf",build / "modules"]
    flags = ["-O3","-fdec-math","-ffp-contract=off","-frounding-math","-fopenmp",
             "-DMYREAL8","-DCOMP_GFORTRAN=1","-DCPP_mach=CPP_p4linux964",
             "-DCPP_rel=80","-DCPP_comp=f90","-ffixed-line-length-none",
             "-fallow-argument-mismatch","-fallow-invalid-boz","-std=legacy"]
    with tempfile.TemporaryDirectory(prefix="qbat-memory-") as tmp:
        work = Path(tmp)
        (work / "driver.F").write_text(DRIVER)
        (work / "routines.F").write_text(routine(paths["elastic"].read_text(),"SIGEPS01G")
                                        +routine(paths["viscosity"].read_text(),"CBAVISC"))
        compiled = subprocess.run(["gfortran",*flags,*[f"-I{p}" for p in includes],
                                   str(work / "driver.F"),str(work / "routines.F"),
                                   "-o",str(work / "probe")],capture_output=True,text=True)
        if compiled.returncode:
            raise RuntimeError(compiled.stderr)
        lines = subprocess.check_output([str(work / "probe")],text=True).splitlines()
    records = []
    for line in lines:
        row = line.split()
        if len(row) != 14:
            raise ValueError(f"Unexpected material probe columns: {row}")
        control,restore,steps = map(int,row[:3])
        dt,viscosity,bending_factor,elastic,*rest = map(float,row[3:])
        ramp,held,work = rest[:3],rest[3:6],rest[6]
        expected = elastic if restore else elastic + steps*bending_factor*.32*viscosity*10.
        expected_vector = [expected,.22000001*expected,0.]
        if any(abs(a-b)>1e-10*max(1.,abs(expected)) for a,b in zip(held,expected_vector)):
            raise ValueError("Elastic/viscous moment recurrence does not match extracted source")
        if work < 0:
            raise ValueError("Negative dissipative work")
        records.append({"viscosity_enabled":bool(control),"physical_moment_restored":bool(restore),
                        "ramp_steps":steps,"dt":dt,"viscosity":viscosity,
                        "bending_viscosity_factor":bending_factor,
                        "elastic_moment":elastic,"end_ramp_moment":ramp,
                        "end_hold_moment":held,"accumulated_viscous_work":work,
                        "held_moment_excess_ratio":held[0]/elastic-1.})
    output = {"case":"SMOKE_TEST","verified":False,
              "scope":"Prescribed material-point ramp/hold; no transient parity claim",
              "probe_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "source_sha256":{name:hashlib.sha256(p.read_bytes()).hexdigest() for name,p in paths.items()},
              "compiler":subprocess.check_output(["gfortran","--version"],text=True).splitlines()[0],
              "floating_point_flags":flags,"records":records}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(output,indent=2)+"\n")
    for r in records:
        print(r["viscosity_enabled"],r["physical_moment_restored"],r["dt"],r["held_moment_excess_ratio"])


if __name__ == "__main__":
    main()
