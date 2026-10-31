"""Run original TYPE25 tetra startup with added nodal history and short capped timesteps."""
import argparse, hashlib, json, math, os, subprocess, struct
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('vendor',type=Path);p.add_argument('scratch',type=Path)
p.add_argument('--material',action='store_true')
p.add_argument('--end-time',type=float,default=.0002)
p.add_argument('--coarse-dt',type=float,default=1e-5)
p.add_argument('--nodes',type=lambda value:[int(node) for node in value.split(',')],default=[13,14,170])
p.add_argument('--reactions',action='store_true',help='Include REAC components (cumulative reaction impulses in this engine history).')
p.add_argument('--engine',type=Path,help='Diagnostic engine override; its actual executable hash is retained.')
p.add_argument('--cases',nargs='+',choices=['coarse','fine'],default=['coarse','fine'])
p.add_argument('--decode-only',action='store_true',help='Validate and decode completed runs without executing them again.')
a=p.parse_args();a.vendor=a.vendor.resolve();a.scratch=a.scratch.resolve()
assert 0<a.end_time<=5 and 0<a.coarse_dt<=a.end_time
assert abs(a.end_time/a.coarse_dt-round(a.end_time/a.coarse_dt))<1e-8
source=a.vendor/'qa-tests/miniqa/INTERF/INT_25/tetra4/data/model_00_0000.rad'
raw=source.read_bytes()
assert hashlib.sha256(raw).hexdigest()=='d2483e05ab18c3be1010f116967c126338258ddd9e8212a09ddd76d785aa65e0'
assert a.nodes and all(node>0 for node in a.nodes) and len(set(a.nodes))==len(a.nodes)
node_fields=['DX','DY','DZ','VX','VY','VZ']+(['REACX','REACY','REACZ'] if a.reactions else [])
node_width=len(node_fields)
extra='/TH/NODE/3\nStartup nodes\n'+''.join(f'{field:<10}' for field in node_fields)+'\n'
extra+=''.join(f'{node:10d}{0:10d}\n' for node in a.nodes)
if a.material:
    extra+='/TH/BRIC/4\nStartup material\nSX        SY        SZ        SXY       SYZ       SXZ       DENS      BULK      VOL\n       162\n       163\n       165\n       168\n'
deck=raw.decode().replace('/END',extra+'/END')
outer=a.vendor.parent;env=os.environ.copy()
executables={k:outer/f'exec/{k}_linux64_gf' for k in ['starter','engine','th_to_csv']}
if a.engine is not None:
    executables['engine']=a.engine.resolve(strict=True)
env.update(RAD_CFG_PATH=str(outer/'hm_cfg_files'),LD_LIBRARY_PATH=str(outer/'extlib/hm_reader/linux64'),OMP_NUM_THREADS='1')
for name,dt in [('coarse',a.coarse_dt),('fine',a.coarse_dt/2)]:
    if name not in a.cases:
        continue
    root=a.scratch/name;root.mkdir(parents=True,exist_ok=True)
    engine=f'/RUN/model_00/1\n{a.end_time+a.coarse_dt:.12g}\n/DTIX\n{dt:.12g} {dt:.12g}\n/TFILE/1\n{dt:.12g}\n/PRINT/1\n'
    if a.decode_only:
        assert (root/source.name).read_text()==deck
        assert (root/'model_00_0001.rad').read_text()==engine
    else:
        (root/source.name).write_text(deck)
        (root/'model_00_0001.rad').write_text(engine)
    for kind,args in [('starter',['-i',source.name,'-np','1']),('engine',['-i','model_00_0001.rad'])]:
        exe=executables[kind]
        if not a.decode_only:
            with (root/f'{kind}.log').open('w') as out:
                subprocess.run([str(exe)]+args,cwd=root,env=env,stdout=out,stderr=subprocess.STDOUT,check=True)
        assert 'NORMAL TERMINATION' in (root/f'model_00_000{0 if kind=="starter" else 1}.out').read_text()
    converter=outer/'exec/th_to_csv_linux64_gf'
    # Read the native double-precision sequential records directly.
    provenance=dict(verified=False,description=__doc__,original_sha256=hashlib.sha256(raw).hexdigest(),starter_deck_sha256=hashlib.sha256(deck.encode()).hexdigest(),engine_deck_sha256=hashlib.sha256(engine.encode()).hexdigest(),dt=dt,end_time=a.end_time,history_format="native-dp-sequential",executables={k:hashlib.sha256(path.read_bytes()).hexdigest() for k,path in executables.items()})
    if a.decode_only:
        previous=json.loads((root/'provenance.json').read_text())
        assert all(previous[key]==provenance[key] for key in ['original_sha256','starter_deck_sha256','engine_deck_sha256','dt','end_time','executables'])
    (root/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    data=(root/'model_00T01').read_bytes();records=[];offset=0
    while offset<len(data):
        size=struct.unpack_from('<I',data,offset)[0]
        assert size<=len(data)-offset-8
        assert struct.unpack_from('<I',data,offset+4+size)[0]==size
        records.append(data[offset+4:offset+4+size]);offset+=size+8
    # Exact diagnostic schema, not a general T01 decoder. Validate group,
    # node IDs, variable IDs, scalar widths and all per-sample record lengths.
    shift=6 if a.material else 0
    if a.material:
        assert struct.unpack('<5i',records[25][:20])==(4,1,0,4,9)
        element_ids=[struct.unpack('<i',records[i][:4])[0] for i in range(26,30)]
        assert sorted(element_ids)==[162,163,165,168]
        assert struct.unpack('<9i',records[30])==(2,3,4,5,6,7,9,10,11)
    node_count=len(a.nodes)
    assert struct.unpack('<5i',records[25+shift][:20])==(3,0,0,node_count,node_width)
    node_ids=[struct.unpack('<i',records[i+shift][:4])[0] for i in range(26,26+node_count)]
    assert sorted(node_ids)==sorted(a.nodes)
    variable_ids=struct.unpack(f'<{node_width}i',records[26+node_count+shift])
    assert variable_ids==((1,2,3,4,5,6,620,621,622) if a.reactions else (1,2,3,4,5,6)),variable_ids
    assert len(records[3])==23*4
    samples=[]
    width=6 if a.material else 5
    for i in range(30+node_count+shift,len(records),width):
        chunk=records[i:i+width]
        assert [len(x) for x in chunk]==([8,184,48,288,8*node_width*node_count,72] if a.material else [8,184,48,8*node_width*node_count,72])
        time=struct.unpack('<d',chunk[0])[0]
        nodes=struct.unpack(f'<{node_width*node_count}d',chunk[4 if a.material else 3])
        samples.append(dict(time=time,nodes={str(node):dict(zip(node_fields,nodes[k*node_width:(k+1)*node_width])) for k,node in enumerate(node_ids)},global_values=list(struct.unpack('<23d',chunk[1]))))
        if a.material:
            values=struct.unpack('<36d',chunk[3])
            samples[-1]['elements']={str(e):dict(zip(['SX','SY','SZ','SXY','SYZ','SXZ','DENS','BULK','VOL'],values[k*9:(k+1)*9])) for k,e in enumerate(element_ids)}
    steps=round(a.end_time/dt)
    # Repeated floating-point time addition accumulates error at long END times.
    # This bound validates the grid only; it does not interpolate physical fields.
    time_tolerance=max(1e-12,8*steps*math.ulp(a.end_time))
    assert time_tolerance<dt/4
    samples=[sample for sample in samples if sample["time"] <= a.end_time+time_tolerance]
    assert len(samples)==steps+1
    assert all(abs(sample['time']-i*dt)<time_tolerance for i,sample in enumerate(samples))
    provenance['history_sha256']=hashlib.sha256(data).hexdigest()
    (root/'reference.json').write_text(json.dumps(dict(meta=provenance,samples=samples),indent=2)+'\n')
    print(name, len(samples), 'validated history samples',flush=True)
