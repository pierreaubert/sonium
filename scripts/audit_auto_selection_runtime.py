"""Check auto-selection source observations against every original decoded value."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import re

PIN = '33e685176cccf0c539a3ce07aa2096985a284e2a'
STARTER = 'f4c964496dfc979e779ef8dd82e53d41682e5b30d6e2a4639299941e17ab978c'
ENGINE = '9f56b5bec59917e6e09a4f1b9a5612385d4a91c1311745f920b5179cbec41b53'
STARTER_EXE = '122c09311ecf6155fb998cd980d4c478c01734fdd1d4287e6f7a817b62e39db8'
CONVERTER_EXE = '704d647331ae4befd329d18b991d644f2af930abd117c5d204c23925f75fc8db'
REFERENCE = Path('crates/sonium-qa/goldens/miniqa-refined/AMS/auto_element_selection/original_reference.json.gz')
FIXTURE = REFERENCE.parent / 'initial_runtime_source.json.gz'


def canonical(doc):
    pairs = []
    for name, value in doc['channels'].items():
        name = ' '.join(name.split())
        match = re.fullmatch(r'(.*) var (\d+)', name)
        pairs.append((match[1] if match else name,
                      int(match[2]) if match else None,
                      value['values'] if isinstance(value, dict) else value))
    counts = Counter(name for name, index, _ in pairs if index is not None)
    ordinals = {}
    for name, index, _ in pairs:
        if index is not None:
            ordinals.setdefault(name, []).append(index)
    if any(len(set(indices)) != len(indices) for indices in ordinals.values()):
        raise ValueError('Duplicate legacy channel indices')
    out = {}
    for name, index, values in pairs:
        if index is not None and counts[name] > 1:
            name += ' ~' + str(sorted(ordinals[name]).index(index) + 1)
        if name in out or not all(math.isfinite(v) for v in values):
            raise ValueError('Invalid or duplicate channel')
        out[name] = values
    return out


def audit(fixture, baseline):
    doc = fixture['history']
    meta = doc['meta']
    if (doc['case'] != 'AMS/auto_element_selection'
            or baseline['case'] != doc['case']
            or meta['engine_commit'] != PIN or not meta['normal_termination']
            or meta['threads'] != 1 or meta['np'] != 1
            or meta['deck_sha256'] != dict(starter=STARTER, engine=ENGINE)
            or meta['exe_sha256'] != dict(starter=STARTER_EXE,
                                         engine=fixture['engine_sha256'],
                                         th_to_csv=CONVERTER_EXE)):
        raise ValueError('Changed original source identity or termination')
    old, new = canonical(baseline), canonical(doc)
    if (len(old) != 176 or old != new or doc['time'] != baseline['time']
            or len(doc['time']) != 150 or doc['time'][-1] < .0149):
        raise ValueError('Observer changed original full-duration decoded trajectory')
    shells, ties = fixture['shell_flags'], fixture['tie_modes']
    if (len(shells) != 9 or any(len(r) != 14 or not all(map(math.isfinite, r)) for r in shells)
            or len(ties) != 42 or any(len(r) != 12 or not all(map(math.isfinite, r)) for r in ties)):
        raise ValueError('Incomplete or invalid observation coverage')
    for cycle in range(3):
        selected = sorted((r for r in shells if r[0] == cycle), key=lambda r: r[3])
        expected = [[float(i), float(n), float(offset), 5., 23., 2., 1., 1., 1., 0., 1.]
                    for i, n, offset in [(1, 128, 0), (2, 128, 128), (3, 66, 256)]]
        if [r[3:] for r in selected] != expected:
            raise ValueError('Changed original processed QEPH controls')
        for interface in [6, 7]:
            group = sorted((r for r in ties if r[0] == cycle and r[1] == interface), key=lambda r:r[4])
            indices = [385 + 2*i + (interface-6) for i in range(7)]
            wanted = [[float(cycle), float(interface), 7., 16., float(i+1), float(node),
                       0., 0., 0., .05, 7., 0.] for i, node in enumerate(indices)]
            if group != wanted:
                raise ValueError('Changed original TYPE2 kinematic dispatch')
    return dict(case=doc['case'], commit=PIN, full_case_qualified=False,
                physical_work_certified=False, preserved_channels=176,
                preserved_time_samples=150, preserved_channel_values=26400,
                shell_control_records=9, tie_mode_records=42,
                runtime_shell_mode=23, shell_kernel='CZFORC3',
                thickness_points=5, ismstr=2, istrain=1, ithk=1, ipla=1,
                isrot=0, jsms=1,
                tie_modes='All14 secondary nodes use kinematic IPENA0 at cycles0,1,2; IROT0, PENFLAG0 and VISC0.05.',
                scope='Processed controls and startup dispatch only; not a native force, trajectory or work validation.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    root = args.root
    raw = next((root/'scratch').glob('oc_harvest*'))
    def rows(name):
        return [[float(v) for v in line.split()] for line in (raw/name).read_text().splitlines()]
    fixture = dict(history=json.loads((root/'output/miniqa/AMS/auto_element_selection.json').read_text()),
                   engine_sha256=hashlib.sha256((root/'exec/engine_linux64_gf').read_bytes()).hexdigest(),
                   shell_flags=rows('miniqa_auto_shell_flags.txt'),
                   tie_modes=rows('miniqa_auto_i2for28p_tie_modes.txt'))
    result = audit(fixture, json.loads(gzip.decompress(REFERENCE.read_bytes())))
    FIXTURE.write_bytes(gzip.compress(json.dumps(fixture, separators=(',', ':')).encode(), mtime=0))
    result['fixture'] = str(FIXTURE)
    result['fixture_sha256'] = hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
    result['prepare'] = str(root/'prepare/prepare.json')
    result['source_provenance'] = json.loads((root/'prepare/prepare.json').read_text())
    result['audit_script_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result['probe_script_sha256'] = hashlib.sha256(Path('scripts/probe_auto_selection_runtime.py').read_bytes()).hexdigest()
    (REFERENCE.parent/'initial_runtime_validation.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
