"""Compile unchanged TYPE25 activation normal, centroid, and reversal blocks."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('vendor',type=Path);p.add_argument('model',type=Path);p.add_argument('output',type=Path)
a=p.parse_args()
normal=a.vendor/'engine/source/interfaces/interf/get_segment_normal.F90'
orientation=a.vendor/'engine/source/interfaces/interf/get_segment_orientation.F90'
s=normal.read_text();normal_block=s[s.index('          segment_position(1) = zero'):s.index('          ! -------------------------',s.index('          normal(3)=nor3/area'))]
s=orientation.read_text();orient_block=s[s.index('            node_id = list(1)'):s.index('            ! -------------------------',s.index('            if(dds  >= zero) then'))]
program='''program probe
implicit none
integer,parameter :: wp=kind(1d0)
real(wp),parameter :: zero=0d0,one=1d0,fourth=1d0/4d0,third=1d0/3d0,em20=1d-20
type buffer
 integer :: irectm(4)
end type
type(buffer) :: intbuf_tab
integer :: i,j,node_id,node_id_3,node_id_4,node_number,real_nb_node,elem_id,segment_id
integer :: segment_node_id(4),list(8),node_id_list(8),nn,active,k,owner_count
logical :: elem_state(1)
real(wp),allocatable :: x(:,:)
real(wp) :: segment_position(3),normal(3),xx1(4),xx2(4),xx3(4)
real(wp) :: xx13,yy13,zz13,xx24,yy24,zz24,nor1,nor2,nor3,area,ratio,xc,yc,zc,dds
read(*,*)nn,owner_count,active
allocate(x(3,nn));x=0d0
read(*,*)intbuf_tab%irectm
read(*,*)list(1:owner_count)
do k=1,nn
 read(*,*)x(:,k)
enddo
segment_id=1;elem_id=1;elem_state(1)=active==1
'''+normal_block+'''node_number=owner_count
xc=zero;yc=zero;zc=zero
'''+orient_block+'''write(*,*)intbuf_tab%irectm
end program
'''
cases=[]
unit={'1':[0.,0.,0.],'2':[1.,0.,0.],'3':[0.,1.,0.],'4':[0.,0.,1.]}
for label,nodes,owner,positions in [
 ('triangle',[1,2,3,3],[1,1,2,2,4,3,3,4],unit),
 ('triangle_reverse',[2,1,3,3],[4,3,2,1],unit),
 ('flat_zero',[1,2,3,3],[1,2,3,4],dict(unit,**{'4':[.2,.2,0.]})),
 ('degenerate_normal',[1,2,3,3],[1,2,3,4],dict(unit,**{'3':[2.,0.,0.]})),
 ('quad',[1,2,3,4],[1,2,3,4,5,6,7,8],{str(i+1):pt for i,pt in enumerate([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]])}),
 ('warped_quad',[1,2,3,4],[1,2,3,4,5],{'1':[0,0,0],'2':[1,0,.1],'3':[1,1,0],'4':[0,1,-.2],'5':[.4,.6,1]})]:
 for active in [False,True]:cases.append(dict(label=label,nodes=nodes,owner=owner,active=active,positions=positions))
model=json.loads(a.model.read_text())
faces=json.loads((a.model.parent.parent/'tetra_faces_reference.json').read_text())
for row in faces['records'][:12]:
 n=row['nodes'];owner=[n[0],n[0],n[1],n[1],n[3],n[2],n[2],n[3]]
 for face in row['expected']:
  for active in [False,True]:
   cases.append(dict(label=row['label'],nodes=face,owner=owner,active=active,positions={str(node):model['nodes'][str(node)] for node in n}))
with tempfile.TemporaryDirectory(prefix='type25-activation-orientation-') as tmp:
 root=Path(tmp);(root/'probe.f90').write_text(program)
 subprocess.run(['gfortran','-fcheck=bounds','-ffree-line-length-none',str(root/'probe.f90'),'-o',str(root/'probe')],check=True)
 for case in cases:
  owner=sorted(case['owner']);nn=max(owner)
  data=f'{nn} {len(owner)} {int(case["active"])}\n'+' '.join(map(str,case['nodes']))+'\n'+' '.join(map(str,owner))+'\n'
  data+='\n'.join(' '.join(map(str,case['positions'].get(str(n),[0,0,0]))) for n in range(1,nn+1))+'\n'
  out=subprocess.run([str(root/'probe')],input=data,text=True,capture_output=True,check=True)
  case['expected']=list(map(int,out.stdout.split()));assert len(case['expected'])==4
a.output.write_text(json.dumps(dict(verified=False,description='Source activation orientation given the associated owner and active/deleted state; neighbor repair and deletion detection not covered.',source_sha256={str(path.relative_to(a.vendor)):hashlib.sha256(path.read_bytes()).hexdigest() for path in [normal,orientation]},block_sha256=[hashlib.sha256(b.encode()).hexdigest() for b in [normal_block,orient_block]],records=cases),indent=2)+'\n')
print(f'Retained {len(cases)} activation orientation cases')
