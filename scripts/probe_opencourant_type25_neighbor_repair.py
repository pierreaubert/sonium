"""Compile source geometry/edge routines and local reciprocal repair reduction."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('vendor',type=Path);p.add_argument('model',type=Path);p.add_argument('output',type=Path)
a=p.parse_args();base=a.vendor/'engine/source/interfaces/interf'
paths=[base/(name+'.F90') for name in ['get_segment_normal','get_convexity_normals','get_segment_criteria','get_segment_edge']]
s=(base/'update_neighbour_segment.F90').read_text()
select=s[s.index('                if(segment_id/=n_segment_id.and.already_a_neighbour==0'):s.index('                ! -------',s.index('                if(segment_id/=n_segment_id.and.already_a_neighbour==0'))]
reserve=s[s.index('              if(segment_pair(new_segment_id(i),my_iedge,1) /= 0)'):s.index('\n            endif',s.index('              if(segment_pair(new_segment_id(i),my_iedge,1) /= 0)'))]
stubs='''module precision_mod
integer,parameter :: wp=kind(1d0)
end module
module constant_mod
use precision_mod
real(wp),parameter :: zero=0d0,one=1d0,em20=1d-20,fourth=1d0/4d0,third=1d0/3d0
end module
module intbufdef_mod
type intbuf_struct_
 integer,allocatable :: irectm(:)
end type
end module
'''
program='''program probe
use precision_mod
use intbufdef_mod
use get_segment_normal_mod
use get_segment_edge_mod
use get_convexity_normals_mod
use get_segment_criteria_mod
implicit none
integer :: n,nn,i,j,e,f,k,ii,jj,segment_id,n_segment_id,n_seg_id,n_iedge_id,my_iedge,proc_id,local_n_segment_id,local_segment_id,already_a_neighbour,a,b,tmp
integer,allocatable :: ids(:),active(:),solid(:),reset(:),order(:),new_segment_id(:),segment_pair(:,:,:)
real(wp),allocatable :: x(:,:),normals(:,:),criteria(:,:)
real(wp) :: segment_position(3),normal(3),v_convexity(3),n_vconvexity(3),convexity,my_criteria
integer :: segment_node_id(4)
type(intbuf_struct_) :: intbuf_tab
read(*,*)n,nn
allocate(ids(n),active(n),solid(n),reset(n),order(n),new_segment_id(n),segment_pair(n,4,5),criteria(n,4),x(3,nn),normals(3,n),intbuf_tab%irectm(4*n))
read(*,*)ids
read(*,*)intbuf_tab%irectm
read(*,*)active
read(*,*)solid
read(*,*)reset
read(*,*)x
segment_pair=0;criteria=-1.01d0
! Input old reciprocal links as one-based segment/edge pairs.
do i=1,n
 do e=1,4
  read(*,*)j,f
  if(j>0)then
   if(active(i)==1.and.active(j)==1.and.reset(i)==0.and.reset(j)==0)then
    segment_pair(i,e,1)=ids(j);segment_pair(i,e,3)=j;segment_pair(i,e,4)=f
   endif
  endif
 enddo
 order(i)=i;new_segment_id(i)=i
 if(active(i)==1)call get_segment_normal(i,segment_node_id,segment_position,normals(:,i),intbuf_tab,nn,x)
enddo
! Unique global IDs: insertion order equals the source's ascending request order.
do ii=2,n
 tmp=order(ii);jj=ii-1
 do while(jj>=1)
  if(ids(order(jj))<=ids(tmp))exit
  order(jj+1)=order(jj);jj=jj-1
 enddo
 order(jj+1)=tmp
enddo
proc_id=1
do ii=1,n
 i=order(ii)
 if(active(i)==0.or.solid(i)==0)cycle
 segment_id=ids(i);local_segment_id=i;normal=normals(:,i)
 do my_iedge=1,4
  if(my_iedge==3.and.intbuf_tab%irectm(4*i-1)==intbuf_tab%irectm(4*i))cycle
  if(segment_pair(i,my_iedge,1)/=0)cycle
  a=intbuf_tab%irectm(4*(i-1)+my_iedge)
  b=intbuf_tab%irectm(4*(i-1)+mod(my_iedge,4)+1)
  call get_convexity_normals(a,b,normal,v_convexity,nn,x)
  do j=1,n
   if(active(j)==0)cycle
   call get_segment_edge(j,a,b,n_iedge_id,intbuf_tab)
   if(n_iedge_id<1)cycle
   n_segment_id=ids(j);n_seg_id=j;local_n_segment_id=j;already_a_neighbour=0
   call get_convexity_normals(a,b,normals(:,j),n_vconvexity,nn,x)
'''+select+'''  enddo
'''+reserve+'\n'+''' enddo
enddo
do i=1,n
 do e=1,4
  write(*,*)segment_pair(i,e,3),segment_pair(i,e,4)
 enddo
enddo
end program
'''
positions={'1':[0,0,0],'2':[1,0,0],'3':[0,1,0],'4':[0,-1,0],'5':[0,0,1],'6':[0,1,0]}
segments=[dict(global_segment=g,nodes=f,active=True,solid=True) for g,f in [(10,[1,2,3,3]),(30,[2,1,4,4]),(20,[2,1,5,5]),(5,[2,1,6,6])]]
cases=[]
for label,permutation in [('shared_edge',[0,1,2,3]),('permuted',[3,1,0,2])]:
 seg=[segments[i] for i in permutation]
 cases.append(dict(label=label,segments=seg,positions=positions,previous=[[[0,0] for _ in range(4)] for _ in seg],newly_activated=[]))
for scenario in ['preserve','deleted','reset','shell_candidate','degenerate','parallel_ties']:
 c=copy.deepcopy(cases[0]);c['label']=scenario
 if scenario in ['preserve','deleted','reset']:
  c['previous'][0][0]=[2,1];c['previous'][1][0]=[1,1]
 if scenario=='deleted':c['segments'][1]['active']=False
 if scenario=='reset':c['newly_activated']=[0]
 if scenario=='shell_candidate':c['segments'][3]['solid']=False
 if scenario=='degenerate':c['positions']['3']=[2,0,0]
 if scenario=='parallel_ties':c['positions']['5']=[0,-2,0];c['positions']['6']=[0,-3,0]
 cases.append(c)
model=json.loads(a.model.read_text());listing=json.loads((a.model.parent.parent/'starter_segments_reference.json').read_text())
solid=[e for e in model['elements'] if e['kind']=='TETRA4']
seg=[]
for i,f in enumerate(listing['interfaces']['1']):
 owners=sum(set(f)<=set(e['nodes']) for e in solid)
 seg.append(dict(global_segment=i+1,nodes=f,active=owners==1,solid=True))
cases.append(dict(label='original_solid_all_edges_free_engine_path',segments=seg,positions=model['nodes'],previous=[[[0,0] for _ in range(4)] for _ in seg],newly_activated=[]))
with tempfile.TemporaryDirectory(prefix='type25-neighbor-repair-') as tmp:
 root=Path(tmp);(root/'stubs.f90').write_text(stubs);(root/'probe.f90').write_text(program)
 subprocess.run(['gfortran','-fcheck=bounds','-ffree-line-length-none',str(root/'stubs.f90'),*[str(path) for path in paths],str(root/'probe.f90'),'-o',str(root/'probe')],cwd=root,check=True)
 for case in cases:
  seg=case['segments'];nn=max(map(int,case['positions']));data=f'{len(seg)} {nn}\n'
  data+=' '.join(str(s['global_segment']) for s in seg)+'\n'
  data+=' '.join(str(n) for s in seg for n in s['nodes'])+'\n'
  for field in ['active','solid']:data+=' '.join(str(int(s[field])) for s in seg)+'\n'
  data+=' '.join(str(int(i in case['newly_activated'])) for i in range(len(seg)))+'\n'
  data+=' '.join(str(v) for n in range(1,nn+1) for v in case['positions'].get(str(n),[0,0,0]))+'\n'
  data+='\n'.join(' '.join(map(str,pair)) for links in case['previous'] for pair in links)+'\n'
  out=subprocess.run([str(root/'probe')],input=data,text=True,capture_output=True,check=True)
  rows=[list(map(int,line.split())) for line in out.stdout.splitlines()];assert len(rows)==4*len(seg)
  case['expected']=[rows[4*i:4*i+4] for i in range(len(seg))]
a.output.write_text(json.dumps(dict(verified=False,description='Local engine repair with source normal/edge/tangent routines and unchanged selection/reservation blocks; harness supplies local active candidates and existing links. No distributed or transient claim.',source_sha256={str(path.relative_to(a.vendor)):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths+[base/'update_neighbour_segment.F90']},block_sha256=[hashlib.sha256(b.encode()).hexdigest() for b in [select,reserve]],records=cases),indent=2)+'\n')
print(f'Retained {len(cases)} repair configurations')
