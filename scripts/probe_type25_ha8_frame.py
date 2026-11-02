"""Compile pinned SREPISO3/SORTHO3 and retain the HA8 frame component oracle."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

from probe_type25_ha8_operator import COMMIT, NODES


def probe(vendor, scratch, output, source_state=None):
    scratch.mkdir(parents=True, exist_ok=False)
    hashes = {}
    sources = []
    for routine in ('srepiso3', 'sortho3'):
        path = f'engine/source/elements/solid/solide/{routine}.F'
        raw = subprocess.check_output(['git', '-C', str(vendor), 'show', f'{COMMIT}:{path}'])
        hashes[path] = hashlib.sha256(raw).hexdigest()
        source = '\n'.join(line for line in raw.decode().splitlines()
                           if not line.startswith('Copyright>'))+'\n'
        source, count = re.subn(r'^#include\s+"implicit_f.inc"',
            '      IMPLICIT DOUBLE PRECISION (A-H,O-Z)\n'
            '      PARAMETER (ZERO=0D0,ONE=1D0)', source, flags=re.M)
        assert count == 1
        source = re.sub(r'^#include\s+"mvsiz_p.inc"',
            '      INTEGER MVSIZ\n      PARAMETER (MVSIZ=1)', source, flags=re.M)
        assert '#include' not in source
        source = source.replace('my_real', 'DOUBLE PRECISION')
        target = scratch/f'{routine}.f'
        target.write_text(source)
        sources.append(str(target))
    inputs = [axis+str(n) for axis in 'XYZ' for n in range(1,9)]
    directions = [a+b for a in 'RST' for b in 'XYZ']
    rotation = [f'R{i}{j}' for i in range(1,4) for j in range(1,4)]
    lines = ['program oracle', 'implicit none', 'integer :: NEL']
    lines += [f'real(8) :: {name}(1)' for name in inputs+directions+rotation]
    records = [{'case':'cube','coordinates':NODES},
               {'case':'skew','coordinates':[[2*r+.3*s,3*s-.4*t,4*t+.2*r] for r,s,t in NODES]}]
    s,c = math.sin(.7), math.cos(.7)
    records.append({'case':'rotated_skew','coordinates':[
        [c*x-s*y+17,s*x+c*y-9,z+4] for x,y,z in records[1]['coordinates']]})
    model = json.loads(Path('crates/sonium-qa/decks/type25_original/hexa8/model.json').read_text())
    for element in model['elements']:
        if element['kind'] == 'BRICK':
            records.append({'case':f"original_{element['id']}",
                            'coordinates':[model['nodes'][str(n)] for n in element['nodes']]})
    replay_provenance = None
    if source_state is not None:
        wanted = {1, 100, 500, 677, 1000, 2500, 5000, 6000}
        captured = set()
        with source_state.open() as stream:
            metadata = json.loads(next(stream))['meta']
            assert metadata['normal_termination'] is True
            assert metadata['original_sha256'] == '6acdc0be3b1c0f033952b6d29b47102ad43a617bf86b6f420b2387ca3a158335'
            assert metadata['executables']['engine'] == '9e2a9c0a674765c20d997f2205431477ad871839268f26b46b700bca3d2b20df'
            for cycle, line in enumerate(stream):
                if cycle not in wanted:
                    continue
                row = json.loads(line)
                captured.add(cycle)
                for element in model['elements']:
                    if element['kind'] == 'BRICK':
                        records.append({'case':f"source_cycle{cycle}_brick{element['id']}",
                                        'coordinates':[[row['nodes'][str(n)][axis] for axis in ['X','Y','Z']]
                                                       for n in element['nodes']]})
        assert captured == wanted
        with source_state.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        replay_provenance = dict(meta=metadata, jsonl_sha256=digest, cycles=sorted(captured))
    # Exact SRCOOR3 JHBE=14 output permutation, not the generic SORTHO3 frame.
    permutation = ['R12','R13','R11','R22','R23','R21','R32','R33','R31']
    for record in records:
        lines.append('NEL=1')
        for i, axis in enumerate('XYZ'):
            for n, x in enumerate(record['coordinates']):
                lines.append(f'{axis}{n+1}(1)={x[i]:.17e}'.replace('e','D'))
        lines.append('call SREPISO3( &\n'+', &\n'.join(inputs+directions+['NEL'])+')')
        lines.append('call SORTHO3( &\n'+', &\n'.join(directions+permutation+['NEL'])+')')
        axes = [f'R{i}{j}(1)' for j in range(1,4) for i in range(1,4)]
        lines.append("write(*,'(*(ES26.17E3,1X))') &\n"+', &\n'.join(axes))
    lines.append('end program')
    wrapper = scratch/'wrapper.f90'
    wrapper.write_text('\n'.join(lines)+'\n')
    exe = scratch/'oracle'
    subprocess.run(['gfortran','-O0','-ffixed-line-length-none','-ffree-line-length-none',
                    '-fcheck=all',*sources,str(wrapper),'-o',str(exe)],check=True)
    result = subprocess.check_output([str(exe)],text=True).splitlines()
    assert len(result) == len(records)
    for record, line in zip(records,result):
        values = list(map(float,line.split()))
        assert len(values)==9 and all(map(math.isfinite,values))
        record['axes'] = [values[i:i+3] for i in (0,3,6)]
    result = {'verified':False,'stage':'compiled HA8 frame component oracle; transient parity pending',
        'source_commit':COMMIT,'source_sha256':hashes,
        'wrapper_sha256':hashlib.sha256(wrapper.read_bytes()).hexdigest(),
        'executable_sha256':hashlib.sha256(exe.read_bytes()).hexdigest(),
        'compiler':subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        'records':records}
    if replay_provenance is not None:
        result['source_state'] = replay_provenance
    output.write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('vendor',type=Path)
    p.add_argument('scratch',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--source-state',type=Path)
    a=p.parse_args()
    probe(a.vendor,a.scratch,a.output,a.source_state)
