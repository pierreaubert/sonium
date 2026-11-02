"""Compile the original SRCOOR3 active absolute-coordinate rotation branch."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from probe_type25_ha8_operator import COMMIT


def probe(vendor, scratch, frames, output):
    scratch.mkdir(parents=True, exist_ok=False)
    source = 'engine/source/elements/solid/solide/srcoor3.F'
    raw = subprocess.check_output(['git', '-C', str(vendor), 'show', f'{COMMIT}:{source}'])
    text = raw.decode()
    start = text.index('            XDL=R11(I)*XD1(I)',
                       text.index('IF(ABS(OFFG(I)) > ONE)THEN'))
    end = text.index('            OFF(I)', start)
    body = text[start:end]
    (scratch/'original-branch.f').write_text(body)
    fixture = json.loads(frames.read_text())
    assert fixture['source_commit'] == COMMIT
    axes = [f'R{i}{j}' for j in range(1, 4) for i in range(1, 4)]
    coords = [f'{d}D{n}' for n in range(1, 9) for d in 'XYZ']
    names = axes + coords
    lines = ['program oracle', 'implicit none', 'integer :: I,record_index']
    lines += [f'real(8) :: {n}(1)' for n in names]
    lines += ['real(8) :: XDL,YDL,ZDL', 'I=1',
              f'do record_index=1,{len(fixture["records"])}',
              'read(*,*) &\n' + ', &\n'.join(f'{n}(1)' for n in names), body,
              "write(*,'(*(ES26.17E3,1X))') &\n" + ', &\n'.join(f'{n}(1)' for n in coords),
              'end do', 'end program']
    wrapper = scratch/'wrapper.f90'
    wrapper.write_text('\n'.join(lines)+'\n')
    inputs = ''.join(' '.join(f'{v:.17e}' for group in [record['axes'], record['coordinates']]
                             for row in group for v in row)+'\n'
                     for record in fixture['records'])
    (scratch/'inputs.txt').write_text(inputs)
    exe = scratch/'oracle'
    subprocess.run(['gfortran', '-O0', '-ffree-line-length-none', '-fcheck=all',
                    str(wrapper), '-o', str(exe)], check=True)
    rows = subprocess.check_output([str(exe)], input=inputs, text=True)
    (scratch/'outputs.txt').write_text(rows)
    records = []
    for record, row in zip(fixture['records'], rows.splitlines(), strict=True):
        values = list(map(float, row.split()))
        assert len(values) == 24
        records.append({**record, 'local_coordinates':
                        [values[i:i+3] for i in range(0, 24, 3)]})
    result = dict(verified=False, qualified=False,
                  scope='Compiled original SRCOOR3 absolute-coordinate rotation only; frames from compiled SREPISO3/SORTHO3 fixture. No trajectory qualification.',
                  source_commit=COMMIT, source_file=source,
                  source_sha256=hashlib.sha256(raw).hexdigest(),
                  frame_fixture_sha256=hashlib.sha256(frames.read_bytes()).hexdigest(),
                  wrapper_sha256=hashlib.sha256(wrapper.read_bytes()).hexdigest(),
                  executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
                  compiler=subprocess.check_output(['gfortran', '--version'], text=True).splitlines()[0],
                  records=records)
    output.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['vendor', 'scratch', 'frames', 'output']:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    probe(args.vendor, args.scratch, args.frames, args.output)
