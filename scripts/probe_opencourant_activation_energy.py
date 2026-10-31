"""Probe unmodified MEINT's Lagrangian LAW4 energy split for ACTIV."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("vendor", type=Path)
parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5/energy_reference.json")
args = parser.parse_args()
source = args.vendor / "engine/source/materials/mat_share/meint.F"
modules = """module ale_mod
implicit none
type global_
 integer::incomp=0
end type
type ale_
 type(global_)::global
end type
type(ale_)::ale
end module
module output_mod
implicit none
type th_
 real(8)::wfext=0d0
end type
type output_
 type(th_)::th
end type
end module
"""
driver = """program probe
use output_mod
implicit none
type(output_)::output
real(8)::off(1),snew(1,6),qold(1),energy(1),volume(1),espe(1),sold(1,6),d(1,6)
real(8)::psh(1),dv(1),df(1),qnew(1),pnew(1),vis(1),tmu(1),einc(1),vavg(1),dt1,v0
common /time_step/ dt1
read(*,*) off,dt1,v0,volume,dv,energy,qold,qnew,psh
read(*,*) sold
read(*,*) snew
read(*,*) d
df=volume/v0;vavg=volume-.5d0*dv;pnew=0d0;vis=0d0;tmu=0d0
call meint(output,off,snew,qold,energy,volume,espe,sold(:,1),sold(:,2), &
 sold(:,3),sold(:,4),sold(:,5),sold(:,6),d(:,1),d(:,2),d(:,3),d(:,4),d(:,5),d(:,6), &
 psh,dv,df,qnew,pnew,vis,tmu,einc,4,vavg,1,0,1,0)
write(*,'(5ES25.16)') energy,espe,einc,qold,output%th%wfext
end program
"""
records = []
with tempfile.TemporaryDirectory(prefix="activation-energy-") as tmp:
    root = Path(tmp)
    (root / "modules.f90").write_text(modules)
    (root / "driver.f90").write_text(driver)
    includes = {
        "implicit_f.inc": "      IMPLICIT NONE\n",
        "com06_c.inc": "      real(8) DT1\n      common /time_step/ DT1\n",
        "mvsiz_p.inc": "      integer,parameter::MVSIZ=1\n",
        "com08_c.inc": "      real(8),parameter::HALF=.5d0,THIRD=1d0/3d0,EM15=1d-15,ZERO=0d0\n",
        "scr06_c.inc": "",
    }
    for name, content in includes.items():
        (root / name).write_text(content)
    subprocess.run(["gfortran", "-cpp", "-Dmy_real=real(kind=8)", "-ffixed-line-length-none", "-ffree-line-length-none", "-I", str(root), str(root / "modules.f90"), str(source), str(root / "driver.f90"), "-o", str(root / "probe")], cwd=root, check=True, capture_output=True, text=True)
    for active in [False, True]:
        for dv in [-.2, 0., .2]:
            for qold, qnew in [(0., 0.), (.003, .007)]:
                for psh in [0., .01]:
                    old = [.02, -.01, -.04, .004, -.002, .003]
                    new = [.015, -.007, -.008, .005, -.001, .002]
                    rate = [.12, -.17, .03, .21, -.13, .05]
                    volume = 2. + dv
                    payload = "\n".join(" ".join(map(str, row)) for row in [[int(active), .004, 2., volume, dv, .08, qold, qnew, psh], old, new, rate]) + "\n"
                    run = subprocess.run([str(root / "probe")], input=payload, text=True, capture_output=True, check=True)
                    values = list(map(float, run.stdout.split()))
                    assert len(values) == 5
                    records.append(dict(active=active, dt=.004, reference_volume=2., volume=volume, volume_change=dv, energy=.08, old_viscosity=qold, new_viscosity=qnew, pressure_shift=psh, old_stress=old, new_deviator=new, strain_rate=rate, expected=dict(zip(["partial_energy", "reference_energy_density", "deviatoric_work", "viscosity", "external_work"], values))))
args.output.write_text(json.dumps(dict(verified=False, description="Unmodified MEINT, compressible Lagrangian LAW4, no turbulence. Component evidence only; not transient parity.", source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), records=records), indent=2) + "\n")
print(f"{len(records)} original MEINT probes retained")
