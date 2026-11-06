"""Run original TYPE25 hexa8 startup with added nodal history and short capped timesteps."""
import argparse, hashlib, json, math, os, subprocess, struct
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('vendor',type=Path);p.add_argument('scratch',type=Path)
p.add_argument('--material',action='store_true')
p.add_argument('--elements',type=lambda value:[int(element) for element in value.split(',')],default=[41,120,199,277])
p.add_argument('--end-time',type=float,default=.0002)
p.add_argument('--coarse-dt',type=float,default=1e-5)
p.add_argument('--nodes',type=lambda value:[int(node) for node in value.split(',')],default=[13,14,170])
p.add_argument('--positions',action='store_true',help='Report exact current XYZ instead of DX/DY/DZ for operator replay.')
p.add_argument('--accelerations',action='store_true',help='Include source current nodal AX/AY/AZ.')
p.add_argument('--jsonl',action='store_true',help='Also write a streaming operator-replay reference.jsonl file.')
p.add_argument('--reactions',action='store_true',help='Include REAC components (cumulative reaction impulses in this engine history).')
p.add_argument('--engine',type=Path,help='Diagnostic engine override; its actual executable hash is retained.')
p.add_argument('--cases',nargs='+',choices=['coarse','fine'],default=['coarse','fine'])
p.add_argument('--full-histories',action='store_true',help='Decode original default TH/INTER and TH/RBODY cumulative histories, validating their exact variable IDs.')
p.add_argument('--decode-only',action='store_true',help='Validate and decode completed runs without executing them again.')
p.add_argument('--compact-reference',action='store_true',help='Retain every END5 72-channel epoch as a bounded-memory float64 cache instead of a large JSON object.')
p.add_argument('--parith',action='store_true',help='Use original deterministic node-ordered parallel-arithmetic force reduction, including with one thread.')
a=p.parse_args();a.vendor=a.vendor.resolve();a.scratch=a.scratch.resolve()
assert 0<a.end_time<=5 and 0<a.coarse_dt<=a.end_time
assert abs(a.end_time/a.coarse_dt-round(a.end_time/a.coarse_dt))<1e-8
if a.compact_reference:
    assert (a.end_time==5 and a.material and a.full_histories and a.engine is None
            and not (a.positions or a.accelerations or a.reactions)
            and set(a.nodes)=={13,14,170} and set(a.elements)=={81,79,41,277}), 'Compact references require the original full72-channel diagnostic schema'
source=a.vendor/'qa-tests/miniqa/INTERF/INT_25/hexa8/data/model_00_0000.rad'
raw=source.read_bytes()
assert hashlib.sha256(raw).hexdigest()=='6acdc0be3b1c0f033952b6d29b47102ad43a617bf86b6f420b2387ca3a158335'
assert a.nodes and all(node>0 for node in a.nodes) and len(set(a.nodes))==len(a.nodes)
assert a.elements and all(element>0 for element in a.elements) and len(set(a.elements))==len(a.elements)
node_fields=(['X','Y','Z'] if a.positions else ['DX','DY','DZ'])+['VX','VY','VZ']+(['AX','AY','AZ'] if a.accelerations else [])+(['REACX','REACY','REACZ'] if a.reactions else [])
assert len(node_fields)<=10, 'Original TH variable card supports at most10 fields'
node_width=len(node_fields)
extra='/TH/NODE/3\nStartup nodes\n'+''.join(f'{field:<10}' for field in node_fields)+'\n'
extra+=''.join(f'{node:10d}{0:10d}\n' for node in a.nodes)
if a.material:
    extra+='/TH/BRIC/4\nStartup material\nSX        SY        SZ        SXY       SYZ       SXZ       DENS      BULK      VOL\n'+''.join(f'{element:10d}\n' for element in a.elements)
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
    if a.parith:
        engine += '/PARITH/ON\n'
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
    provenance=dict(verified=False,normal_termination=True,description=__doc__,original_sha256=hashlib.sha256(raw).hexdigest(),starter_deck_sha256=hashlib.sha256(deck.encode()).hexdigest(),engine_deck_sha256=hashlib.sha256(engine.encode()).hexdigest(),dt=dt,end_time=a.end_time,history_format="native-dp-sequential",executables={k:hashlib.sha256(path.read_bytes()).hexdigest() for k,path in executables.items()})
    if a.parith:
        provenance['parallel_arithmetic'] = 'ON'
    if a.decode_only:
        previous=json.loads((root/'provenance.json').read_text())
        assert all(previous[key]==provenance[key] for key in ['original_sha256','starter_deck_sha256','engine_deck_sha256','dt','end_time','executables'])
    (root/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    if a.compact_reference:
        from compact_type25_histories import sha as stream_sha, source as compact_source
        provenance['history_sha256']=stream_sha(root/'model_00T01')
        (root/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
        cache=root/'reference.npy'
        compact=compact_source(root,cache)
        cache.with_suffix('.meta.json').write_text(json.dumps(compact,indent=2,allow_nan=False)+'\n')
        print(name,compact['rows'],'validated complete float64 history epochs',flush=True)
        continue
    data=(root/'model_00T01').read_bytes();records=[];offset=0
    while offset<len(data):
        size=struct.unpack_from('<I',data,offset)[0]
        assert size<=len(data)-offset-8
        assert struct.unpack_from('<I',data,offset+4+size)[0]==size
        records.append(data[offset+4:offset+4+size]);offset+=size+8
    # Exact diagnostic schema, not a general T01 decoder. Validate group,
    # node IDs, variable IDs, scalar widths and all per-sample record lengths.
    element_count=len(a.elements)
    node_header=20+element_count if a.material else 18
    if a.material:
        assert struct.unpack('<5i',records[18][:20])==(4,1,0,element_count,9)
        element_ids=[struct.unpack('<i',records[i][:4])[0] for i in range(19,19+element_count)]
        assert sorted(element_ids)==sorted(a.elements)
        assert struct.unpack('<9i',records[19+element_count])==(2,3,4,5,6,7,9,10,11)
    node_count=len(a.nodes)
    assert struct.unpack('<5i',records[node_header][:20])==(3,0,0,node_count,node_width)
    node_ids=[struct.unpack('<i',records[i][:4])[0] for i in range(node_header+1,node_header+1+node_count)]
    assert sorted(node_ids)==sorted(a.nodes)
    variable_ids=struct.unpack(f'<{node_width}i',records[node_header+1+node_count])
    expected_ids=((16,17,18) if a.positions else (1,2,3))+(4,5,6)+((7,8,9) if a.accelerations else ())+((620,621,622) if a.reactions else ())
    assert variable_ids==tuple(sorted(expected_ids)),variable_ids
    variable_names={1:'DX',2:'DY',3:'DZ',4:'VX',5:'VY',6:'VZ',7:'AX',8:'AY',9:'AZ',16:'X',17:'Y',18:'Z',620:'REACX',621:'REACY',622:'REACZ'}
    decoded_fields=[variable_names[i] for i in variable_ids]
    rigid_header=node_header+node_count+2
    if a.full_histories:
        assert struct.unpack('<5i',records[15][:20])==(2,101,0,1,6)
        assert struct.unpack('<i',records[16][:4])==(1,)
        assert struct.unpack('<6i',records[17])==(1,2,3,4,5,6)
        assert struct.unpack('<5i',records[rigid_header][:20])==(1,103,0,1,9)
        assert struct.unpack('<i',records[rigid_header+1][:4])==(2,)
        assert struct.unpack('<9i',records[rigid_header+2])==(1,2,3,4,5,6,7,8,9)
    assert len(records[3])==23*4
    samples=[]
    width=6 if a.material else 5
    for i in range(rigid_header+3,len(records),width):
        chunk=records[i:i+width]
        assert [len(x) for x in chunk]==([8,184,48,8*9*element_count,8*node_width*node_count,72] if a.material else [8,184,48,8*node_width*node_count,72])
        time=struct.unpack('<d',chunk[0])[0]
        nodes=struct.unpack(f'<{node_width*node_count}d',chunk[4 if a.material else 3])
        samples.append(dict(time=time,nodes={str(node):dict(zip(decoded_fields,nodes[k*node_width:(k+1)*node_width])) for k,node in enumerate(node_ids)},global_values=list(struct.unpack('<23d',chunk[1]))))
        if a.full_histories:
            samples[-1]['interface_history']=list(struct.unpack('<6d',chunk[2]))
            samples[-1]['rigid_history']=list(struct.unpack('<9d',chunk[5 if a.material else 4]))
        if a.material:
            values=struct.unpack(f'<{9*element_count}d',chunk[3])
            samples[-1]['elements']={str(e):dict(zip(['SX','SY','SZ','SXY','SYZ','SXZ','DENS','BULK','VOL'],values[k*9:(k+1)*9])) for k,e in enumerate(element_ids)}
    steps=round(a.end_time/dt)
    # Repeated floating-point time addition accumulates error at long END times.
    # This bound validates the grid only; it does not interpolate physical fields.
    time_tolerance=max(1e-12,8*steps*math.ulp(a.end_time))
    assert time_tolerance<dt/4
    samples=[sample for sample in samples if sample["time"] <= a.end_time+time_tolerance]
    assert len(samples)==steps+1
    assert all(abs(sample['time']-i*dt)<time_tolerance for i,sample in enumerate(samples))
    if a.full_histories:
        provenance['default_history_variables']={'interface_1':list(range(1,7)), 'rigid_body_2':list(range(1,10))}
    provenance['history_sha256']=hashlib.sha256(data).hexdigest()
    if a.positions or a.accelerations or element_count!=4:
        provenance['node_fields']=decoded_fields
        provenance['node_ids']=node_ids
        if a.material: provenance['element_ids']=element_ids
    if a.jsonl:
        with (root/'reference.jsonl').open('w') as stream:
            stream.write(json.dumps(dict(meta=provenance))+'\n')
            for sample in samples: stream.write(json.dumps(sample)+'\n')
    (root/'reference.json').write_text(json.dumps(dict(meta=provenance,samples=samples),indent=2)+'\n')
    print(name, len(samples), 'validated history samples',flush=True)
