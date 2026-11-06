"""Compile pinned principal-inertia, free-rotation and rigid-member source controls."""
import argparse
import ctypes as ct
import gzip
import hashlib
import json
import re
from pathlib import Path
import subprocess
import numpy as np
from audit_ams_runtime import PIN
from probe_ams_timestep import source_provenance


def probe(vendor, build, scratch, model, output, original):
    scratch.mkdir(parents=True,exist_ok=False)
    base='engine/source/constraints/general/rbody/'
    paths=[base+n for n in ('inepri.F','valpr.F','rgbodfp.F','rgbodv.F')]+['engine/source/tools/skew/rotbmr.F','starter/source/constraints/general/rbody/inirby.F']
    raw={p:subprocess.check_output(['git','-C',str(vendor),'show',PIN+':'+p]) for p in paths}
    src=raw[base+'rgbodfp.F'].decode()
    start=src.index('            WA1=AM(1,M)',src.index('          IF(ISPHER==1) THEN'))
    end=src.index('          END IF !(ISPHER==1) THEN',start)
    rotate=src[start:end]
    phase=src[src.index('        DO I=1,NSN',src.index('       IF(IDTMINS/=2)THEN')):src.index('       ELSE ! IF(IDTMINS/=2)THEN')]
    start_sum=src.index('         DO I=1,NSN\n           K = 1',src.index('       IF(IPARIT > 0)THEN'))
    sum_phase=src[start_sum:src.index('       END IF',start_sum)]
    src=raw[base+'rgbodv.F'].decode()
    start=src.index('          DO I=1,NSN',src.index('       ELSE\n          DO I=1,NSN'))
    end=src.index('       END IF ! (NSN<=2) THEN',start)
    member=src[start:end]
    wrapper='''      SUBROUTINE INITIAL(TENSOR,RBY)
#include "implicit_f.inc"
      my_real TENSOR(3,3),RBY(25),INMIN,INMAX
      RBY=ZERO
      RBY(1:9)=RESHAPE(TENSOR,(/9/))
      CALL INEPRI(RBY(10),RBY(1))
      INMIN=MIN(RBY(10),RBY(11),RBY(12))
      INMAX=MAX(RBY(10),RBY(11),RBY(12))
      IF(INMIN<=1.E-3*INMAX)THEN
        IF(RBY(10)/INMAX<EM03)RBY(10)=RBY(10)+EM01*INMAX
        IF(RBY(11)/INMAX<EM03)RBY(11)=RBY(11)+EM01*INMAX
        IF(RBY(12)/INMAX<EM03)RBY(12)=RBY(12)+EM01*INMAX
      ENDIF
      END
      SUBROUTINE ROTATE(RBY,OMEGA,TORQUE,DT1,RESULT)
#include "implicit_f.inc"
      INTEGER M,IMPL_S
      my_real RBY(25),OMEGA(3),TORQUE(3),DT1,RESULT(3),
     . AM(3,1),VR(3,1),IN(1),VI(3),WA1,WA2,WA3,
     . II1,II2,II3,II4,II5,II6,II7,II8,II9
      M=1
      IMPL_S=0
      VR(:,1)=OMEGA
      AM(:,1)=TORQUE
      IN(1)=MIN(RBY(10),RBY(11),RBY(12))
'''+rotate+'''      RESULT=AM(:,1)/IN(1)
      END
      SUBROUTINE MEMBER(X,V,VR,A,AR,DT12,DT2)
#include "implicit_f.inc"
      INTEGER M,NSN,NOD(70),I,N
      my_real X(3,71),V(3,71),VR(3,71),A(3,71),AR(3,71),
     . DT12,DT2,VG(3),USDT,AM1,AM2,AM3,
     . V1X2,V2X1,V2X3,V3X2,V3X1,V1X3,VX1,VX2,VX3
      M=71
      NSN=70
      DO I=1,70
        NOD(I)=I
      ENDDO
      VG=VR(:,M)+AR(:,M)*DT12
      USDT=ONE/DT12
      AM1=A(1,M)
      AM2=A(2,M)
      AM3=A(3,M)
'''+member+'''      END
'''
    wrapper+='''      SUBROUTINE LOADS(X,FORCE,STIFF,RESULT)
#include "implicit_f.inc"
      INTEGER I,N,M,NSN,K,NOD(70),WEIGHT(71)
      my_real X(3,71),FORCE(6,71),STIFF(2,71),RESULT(8),
     . AF(3,71),AM(3,71),STIFN(71),STIFR(71),DD,
     . F1(70),F2(70),F3(70),F4(70),F5(70),F6(70),F7(70),F8(70),
     . RBF6(8,6)
      M=71
      NSN=70
      WEIGHT=1
      RBF6=ZERO
      AF=FORCE(1:3,:)
      AM=FORCE(4:6,:)
      STIFN=STIFF(1,:)
      STIFR=STIFF(2,:)
      DO I=1,70
        NOD(I)=I
      ENDDO
'''+phase+sum_phase+'''      RESULT(1:2)=RBF6(1:2,1)+STIFF(:,71)
      RESULT(3:8)=RBF6(3:8,1)+FORCE(:,71)
      END
'''
    for p in paths:
        if p.endswith(('inepri.F','valpr.F','rotbmr.F')):(scratch/Path(p).name).write_bytes(raw[p])
    (scratch/'wrapper.F').write_text(wrapper)
    includes=[build/'common_source/includes',build/'common_source/modules',build/'engine/share/includes',build/'engine/share/r8',build/'engine/share/spe_inc',build/'engine/cbuild_engine_linux64_gf/CMakeFiles/includes_engine_linux64_gf',build/'engine/cbuild_engine_linux64_gf/CMakeFiles/modules']
    flags=['-O0','-shared','-fPIC','-ffp-contract=off','-frounding-math','-DMYREAL8','-DCOMP_GFORTRAN=1','-DCPP_mach=CPP_p4linux964','-DCPP_rel=80','-DCPP_comp=f90','-ffixed-line-length-none','-std=legacy','-fcheck=all']
    libpath=scratch/'probe.so'
    subprocess.run(['gfortran',*flags,*['-I'+str(p) for p in includes],*[str(scratch/n) for n in ('inepri.F','valpr.F','rotbmr.F','wrapper.F')],'-o',str(libpath)],check=True)
    lib=ct.CDLL(str(libpath.resolve()))
    def call(name,*args):getattr(lib,name+'_')(*[a.ctypes.data_as(ct.c_void_p) for a in args])
    physical=next(json.loads(l) for l in model.read_text().splitlines() if l.startswith('{'))
    tensor=np.array(physical['rigid_inertia'])
    # Control inputs include original physical tensor and a near-singular one.
    tensors=[tensor,np.diag([1.,2.,3.]),np.diag([1e-7,2.,3.]),np.array([[3.,.2,-.1],[.2,2.,.3],[-.1,.3,1.]])]
    initial=[];rotations=[]
    for t in tensors:
        b=np.zeros(25);call('initial',t.copy(order='F'),b)
        initial.append(dict(tensor=t.tolist(),rotor=dict(axes=b[:9].reshape(3,3).tolist(),moments=b[9:12].tolist())))
        for step in range(32):
            old=b.copy();omega=np.array([.3*np.sin(step*.7),-.2*np.cos(step*.3),.1*step]);torque=np.array([.01*step,-.02*(step+1),.03*np.cos(step)])
            dt=np.array([[0.,1e-12,1e-5,.002][step%4]]);alpha=np.zeros(3)
            call('rotate',b,omega,torque,dt,alpha)
            rotations.append(dict(old=dict(axes=old[:9].reshape(3,3).tolist(),moments=old[9:12].tolist()),omega=omega.tolist(),torque=torque.tolist(),dt=float(dt[0]),new=dict(axes=b[:9].reshape(3,3).tolist(),moments=b[9:12].tolist()),acceleration=alpha.tolist(),inertia=b[16:25].reshape(3,3).tolist()))
    # Every original physical rigid member, with variable and constant timesteps.
    deck=Path('crates/sonium-qa/decks/idel_original/IDEL8_0000.rad');nodes={};active=False
    for line in deck.read_text().splitlines():
        if line.startswith('/'):active=line=='/NODE'
        elif active and line.strip() and not line.startswith('#'):
            f=line.split();nodes[int(f[0])]=list(map(float,f[1:]))
    position=np.array([nodes[n] for n in range(1,71)]+[physical['rigid_center']]);members=[];loads=[]
    for step in range(16):
        v=np.array([[.1*(n+1)*np.sin((step+1)*(d+1)) for d in range(3)] for n in range(71)])
        vr=v*.03;a=np.zeros((3,71),order='F');ar=np.zeros_like(a,order='F')
        a[:,70]=[.03,-.02,.01];ar[:,70]=[.02,.03,-.01]
        dt12=np.array([1e-5*(1+step*.1)]);dt2=np.array([1.3*dt12[0]])
        call('member',position.T.copy(order='F'),v.T.copy(order='F'),vr.T.copy(order='F'),a,ar,dt12,dt2)
        for n in range(70):
            members.append(dict(node=n+1,offset=(position[n]-position[70]).tolist(),velocity=[*v[n],*vr[n]],master_velocity=[*v[70],*vr[70]],master_acceleration=[*a[:,70],*ar[:,70]],dt12=float(dt12[0]),dt2=float(dt2[0]),acceleration=[*a[:,n],*ar[:,n]]))
        force=np.array([[.01*np.sin((n+1)*(k+1)*(step+1)) for k in range(6)] for n in range(71)])
        stiff=np.array([[.3*(n+1)*(step+1),.1*(n+1)] for n in range(71)])
        result=np.zeros(8)
        call('loads',position.T.copy(order='F'),force.T.copy(order='F'),stiff.T.copy(order='F'),result)
        def load(n):return dict(offset=(position[n]-position[70]).tolist(),force=force[n].tolist(),stiffness=stiff[n].tolist())
        loads.append(dict(master=load(70),members=[load(n) for n in range(70)],force=result[2:].tolist(),stiffness=result[:2].tolist()))
    source=next((original/'scratch').glob('*/IDEL8_0000.out'))
    history=original/'output/miniqa/INTERF/INT_7/idel7=2.json'
    reference=json.loads(history.read_text())
    if not reference['meta']['normal_termination'] or reference['meta']['exe_sha256']['engine']!='9e2a9c0a674765c20d997f2205431477ad871839268f26b46b700bca3d2b20df':
        raise ValueError('Unpinned original source initialization')
    actual=dict(moments=list(map(float,re.search(r'PRINCIPAL INERTIA([^\n]+)',source.read_text()).group(1).split())),
                stdout_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),history_sha256=hashlib.sha256(history.read_bytes()).hexdigest(),
                source_engine_sha256=reference['meta']['exe_sha256']['engine'],starter_sha256=reference['meta']['deck_sha256']['starter'])
    d=dict(commit=PIN,full_case_qualified=False,physical_work_certified=False,initial=initial,rotations=rotations,members=members,loads=loads,actual_original_initialization=actual,compiler_flags=flags,
           source_sha256={p:hashlib.sha256(b).hexdigest() for p,b in raw.items()},wrapper_sha256=hashlib.sha256(wrapper.encode()).hexdigest(),library_sha256=hashlib.sha256(libpath.read_bytes()).hexdigest(),model_input_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),starter_sha256=hashlib.sha256(deck.read_bytes()).hexdigest(),
           constant_compatibility=source_provenance(subprocess.check_output(['git','-C',str(vendor),'show',PIN+':common_source/modules/constant_mod.F']),(build/'common_source/modules/constant_mod.F').read_bytes()),
           scope='Unchanged full INEPRI/VALPR/ROTBMR and extracted explicit free ISPHER2 RGBODFP/RGBODV branches. Physical input tensor and original member positions; synthetic velocities/loads. No original coupled transient or work qualification.')
    output.write_bytes(gzip.compress(json.dumps(d,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    print(len(initial),'initializations,',len(rotations),'rotation epochs,',len(members),'original member controls')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('vendor','build','scratch','model','output'):p.add_argument(n,type=Path)
    p.add_argument('--original',type=Path,default=Path('target/miniqa-idel-original-source-v1'))
    a=p.parse_args();probe(a.vendor,a.build,a.scratch,a.model,a.output,a.original)
