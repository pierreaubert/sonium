"""Compare time-matched TYPE25 motion, material, and energy without promoting a parity gate."""
import argparse, bisect, gzip, hashlib, json, math
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('scratch',type=Path);p.add_argument('output',type=Path)
p.add_argument('--cases',nargs='+',choices=['coarse','fine'],default=['coarse','fine'])
a=p.parse_args();results={}
for name in a.cases:
    external_path=a.scratch/name/'reference.json'
    native_path=a.scratch/f'native-{name}.jsonl'
    external=json.loads(external_path.read_text())
    native=[json.loads(line) for line in native_path.read_text().splitlines()]
    end_time=external['meta'].get('end_time',.0002)
    dt=external['meta']['dt']
    time_tolerance=max(1e-12,8*round(end_time/dt)*math.ulp(end_time))
    assert time_tolerance<dt/4
    assert native and abs(native[-1]['time']-end_time)<time_tolerance
    assert len(native)==round(end_time/dt)
    assert all(abs(row['time']-(index+1)*dt)<time_tolerance
               and abs(row['force_time']-index*dt)<time_tolerance
               for index,row in enumerate(native))
    times=[sample['time'] for sample in external['samples']]
    assert all(left<right for left,right in zip(times,times[1:]))
    def at_time(time):
        index=bisect.bisect_left(times,time)
        candidates=range(max(0,index-1),min(len(times),index+1))
        nearest=min(candidates,key=lambda i:abs(times[i]-time))
        assert abs(times[nearest]-time)<time_tolerance
        return external['samples'][nearest]
    pairs=[]
    for n in native:
        e=at_time(n['time'])
        pairs.append((n,e))
    metrics={}
    for node in ['13','14','170']:
        for field in ['DX','DY','DZ','VX','VY','VZ']:
            errors=[n['nodes'][node][field]-e['nodes'][node][field] for n,e in pairs]
            scale=max(abs(e['nodes'][node][field]) for _,e in pairs)
            rms=math.sqrt(sum(x*x for x in errors)/len(errors))
            metrics[f'{node}:{field}']=dict(max_abs=max(map(abs,errors)),rms=rms,
                external_peak=scale,normalized_rms=rms/scale if scale>1e-12 else None,
                final_native=pairs[-1][0]['nodes'][node][field],final_external=pairs[-1][1]['nodes'][node][field])
    energy_metrics={}
    force_pairs=[(row,at_time(row['force_time'])) for row in native]
    for field,index in [('internal_work',0),('force_time_kinetic',1),('force_time_external_work',8),
                        ('force_time_contact_elastic_energy',12),
                        ('force_time_contact_friction_work',13),('force_time_contact_damping_work',14)]:
        if not all(field in row for row in native):
            continue
        values=[]
        for row,sample in force_pairs:
            values.append((row[field],sample['global_values'][index]))
        errors=[n-e for n,e in values]
        scale=max(abs(e) for _,e in values)
        rms=math.sqrt(sum(x*x for x in errors)/len(errors))
        energy_metrics[field]=dict(max_abs=max(map(abs,errors)),rms=rms,
            external_peak=scale,normalized_rms=rms/scale if scale>1e-12 else None,
            phase='force_time')
    material_metrics={}
    if all('elements' in n and 'elements' in e for n,e in force_pairs):
        for element in ['162','163','165','168']:
            for index,field in enumerate(['SX','SY','SZ','SXY','SYZ','SXZ','BULK']):
                values=[(n['elements'][element]['BULK'] if field=='BULK'
                         else n['elements'][element]['stress'][index],
                         e['elements'][element][field]) for n,e in force_pairs]
                errors=[n-e for n,e in values]
                scale=max(abs(e) for _,e in values)
                rms=math.sqrt(sum(x*x for x in errors)/len(errors))
                material_metrics[f'{element}:{field}']=dict(
                    max_abs=max(map(abs,errors)),rms=rms,external_peak=scale,
                    normalized_rms=rms/scale if scale>1e-12 else None,
                    phase='force_time')
    results[name]=dict(samples=len(pairs),metrics=metrics,energy_metrics=energy_metrics,
        material_metrics=material_metrics,
        native_sha256=hashlib.sha256(native_path.read_bytes()).hexdigest(),
        external_sha256=hashlib.sha256(external_path.read_bytes()).hexdigest())
    for label,path in [('external',external_path),('native',native_path)]:
        a.output.with_name(a.output.stem+f'_{name}_{label}.json'+('l' if label=='native' else '')+'.gz').write_bytes(gzip.compress(path.read_bytes(),mtime=0))
a.output.write_text(json.dumps(dict(verified=False,description=__doc__,results=results),indent=2)+'\n')
for name,result in results.items():
    print(name,{key:value['normalized_rms'] for key,value in result['metrics'].items() if key.startswith('13:')})
