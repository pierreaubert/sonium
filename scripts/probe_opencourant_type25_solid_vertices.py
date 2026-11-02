"""Probe ADMSR construction on supplied topology inputs, not full starter initialization."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("vendor",type=Path);p.add_argument("output",type=Path);p.add_argument("--inputs",type=Path);args=p.parse_args()
base=args.vendor/"starter/source/interfaces/inter3d1"
source=(base/"i25neigh.F").read_text()
start=source.index("      NVERTX=0");end=source.index("C     Compute addresses for Parith/ON",start)
mapping="\n".join(line for line in source[start:end].splitlines() if "my_dealloc(" not in line.lower())+"\n"
routines=[];hashes={}
for filename,names in [("i25neigh.F",["I25NEIGH_SEG_E"]),("i24tools.F",["ADD_ID","INTAB","SAME_SEG"])]:
    path=base/filename;s=path.read_text();hashes[filename]=hashlib.sha256(path.read_bytes()).hexdigest()
    for name in names:
        match=re.search(r"^      (?:SUBROUTINE|LOGICAL FUNCTION) "+name+r"\(",s,re.M)
        block=s[match.start():];block=block[:block.index("\n      END\n")+len("\n      END\n")]
        routines.append(block.replace('#include      "implicit_f.inc"',"      IMPLICIT NONE"))
driver="""      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER NRTM,NMAX,NN,IDEL_SOLID,NVERTX,NADMSR,I,J,K,IS,
     . I1,I2,J1,J2,IEDG,JEDG,MI,MJ,IOK,IVERTX,JVERTX,II(4),JJ(4),ISTDO,
     . NE,OLDN,NODE
      INTEGER,ALLOCATABLE::IRECT(:,:),MVOISIN(:,:),EVOISIN(:,:),
     . ADMSR(:,:),ROOT(:),NTAG(:),ITAG_S(:),MNEIGH_SOLID(:,:,:),ITAB(:),
     . SOLID(:),INTERNAL(:),NINC(:),INC(:,:),IC(:),MSEGTYP(:)
      READ(*,*)NRTM,NMAX,NN
      ALLOCATE(IRECT(4,NRTM),MVOISIN(4,NRTM),EVOISIN(4,NRTM),
     . ADMSR(4,NRTM),ROOT(4*NRTM),NTAG(4*NRTM),ITAG_S(NRTM),
     . MNEIGH_SOLID(NMAX,4,NRTM),ITAB(NN),SOLID(NRTM),INTERNAL(NRTM),
     . NINC(NN),INC(NMAX,NN),IC(4*NMAX+10),MSEGTYP(NRTM))
      READ(*,*)IRECT
      READ(*,*)MVOISIN
      READ(*,*)SOLID
      READ(*,*)INTERNAL
      IDEL_SOLID=1;ISTDO=6;EVOISIN=0;NINC=0;INC=0
      MNEIGH_SOLID=0;MSEGTYP=0;ITAG_S=0
      DO I=1,NRTM
        IF(INTERNAL(I)==1)ITAG_S(I)=I
        IF(SOLID(I)==0)CYCLE
        DO J=1,4
          IF(J==4.AND.IRECT(3,I)==IRECT(4,I))CYCLE
          NODE=IRECT(J,I);NINC(NODE)=NINC(NODE)+1
          INC(NINC(NODE),NODE)=I
        ENDDO
      ENDDO
      DO I=1,NRTM
        IF(INTERNAL(I)==0)CYCLE
        NE=0;IC=0
        DO J=1,4
          I1=IRECT(J,I);I2=IRECT(MOD(J,4)+1,I);OLDN=NE
          CALL I25NEIGH_SEG_E(NINC(I1),INC(1,I1),NINC(I2),INC(1,I2),
     .         NE,IC,I,I1,I2,IRECT,NRTM,MSEGTYP,MVOISIN)
          MNEIGH_SOLID(1:NE-OLDN,J,I)=IC(OLDN+1:NE)
        ENDDO
      ENDDO
      DO I=1,NN
        ITAB(I)=I
      ENDDO
"""
# Mapping deallocations are omitted so the alternative table can also be printed.
program=driver+mapping+"""      WRITE(*,*)NADMSR
      DO I=1,NRTM
        WRITE(*,*)ADMSR(:,I)
      ENDDO
      DO I=1,NRTM
        DO J=1,4
          WRITE(*,*)COUNT(MNEIGH_SOLID(:,J,I)/=0)
          DO K=1,NMAX
            IF(MNEIGH_SOLID(K,J,I)/=0)WRITE(*,*)MNEIGH_SOLID(K,J,I)
          ENDDO
        ENDDO
      ENDDO
      END
"""+"".join(routines)
if args.inputs:
    records=json.loads(args.inputs.read_text())["records"]
else:
    folder=args.output.parent
    model=json.loads((folder/"tetra4/model.json").read_text())
    owners=collections.Counter()
    for e in model["elements"]:
        if e["kind"]!="TETRA4":continue
        n=e["nodes"]
        for omit in range(4):owners[tuple(sorted(n[:omit]+n[omit+1:]))]+=1
    listing=json.loads((folder/"starter_segments_reference.json").read_text())["interfaces"]
    mixed=json.loads((folder/"mixed_neighbors_reference.json").read_text())["records"][0]
    # These constructed inputs only mark internal faces. They deliberately exercise
    # the local kernel; actual original initialization also marks exposed junctions.
    # engine_topology_reference.json is the authoritative original-deck map.
    records=[]
    for interface in ["1","2"]:
        faces=[f[:] for f in listing[interface]]
        if interface=="2":
            faces += [[f[1],f[0],f[3],f[2]] for f in faces[1784:]]
        lookup={tuple(f):i for i,f in enumerate(faces)}
        neighbors=[[None]*4 for f in faces]
        for old,f in enumerate(mixed["faces"]):
            if tuple(f) not in lookup:continue
            i=lookup[tuple(f)]
            neighbors[i]=[None if j is None else lookup[tuple(mixed["faces"][j])] for j in mixed["expected_neighbors"][old]]
        solid=[i<1784 for i in range(len(faces))]
        internal=[solid[i] and owners[tuple(sorted(f[:3]))]==2 for i,f in enumerate(faces)]
        records.append(dict(label="original_interface_"+interface,faces=faces,solid=solid,internal=internal,neighbors=neighbors))
    faces=[[1,2,3,3],[2,1,4,4],[2,1,5,5],[1,2,6,6]]
    for reserved in [False,True]:
        neighbors=[[None]*4 for _ in faces]
        if reserved:neighbors[1][0]=3;neighbors[3][0]=1
        records.append(dict(label=f"reserved_{reserved}",faces=faces,solid=[True]*4,internal=[True]*4,neighbors=neighbors))
    records.append(dict(label="quad_multiple_edges",faces=[[1,2,3,4],[3,2,1,5],[2,1,6,6]],solid=[True]*3,internal=[True]*3,neighbors=[[None]*4 for _ in range(3)]))
with tempfile.TemporaryDirectory(prefix="type25-solid-vertices-") as tmp:
    root=Path(tmp);(root/"probe.f").write_text(program)
    subprocess.run(["gfortran","-ffixed-line-length-none",str(root/"probe.f"),"-o",str(root/"probe")],check=True)
    for row in records:
        incidence=collections.Counter(n for f,solid in zip(row["faces"],row["solid"]) if solid for n in dict.fromkeys(f))
        nmax=max(1,max(incidence.values(),default=0));nn=max(n for f in row["faces"] for n in f)
        parts=[[len(row["faces"]),nmax,nn],[n for f in row["faces"] for n in f],
            [0 if j is None else j+1 for ns in row["neighbors"] for j in ns],
            list(map(int,row["solid"])),list(map(int,row["internal"]))]
        out=list(map(int,subprocess.run([str(root/"probe")],input="\n".join(" ".join(map(str,p)) for p in parts)+"\n",text=True,capture_output=True,check=True).stdout.split()))
        row["expected_count"]=out[0];nf=len(row["faces"])
        row["expected_vertices"]=[[out[1+4*i+j]-1 for j in range(4)] for i in range(nf)]
        cursor=1+4*nf;alternatives=[]
        for i in range(nf):
            edges=[]
            for j in range(4):
                n=out[cursor];cursor+=1
                edges.append([v-1 for v in out[cursor:cursor+n]]);cursor+=n
            alternatives.append(edges)
        assert cursor==len(out)
        row["expected_alternatives"]=alternatives
        print(row["label"],nf,row["expected_count"],sum(len(e) for es in alternatives for e in es))
args.output.write_text(json.dumps(dict(verified=False,description=__doc__,source_sha256=hashes,mapping_sha256=hashlib.sha256(mapping.encode()).hexdigest(),records=records),indent=2)+"\n")
