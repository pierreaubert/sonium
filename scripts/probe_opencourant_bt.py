"""Compare native BT operators against unmodified CDEFO3/CCURV3/CFINT3.

The source routines use native-exported frames and geometric derivatives;
this isolates strain and resultant assembly, not frame construction or the
full material/transient model. No case promotion follows from these checks.
"""
import argparse
import ctypes as ct, json, re, subprocess, tempfile, hashlib
from pathlib import Path
import numpy as np
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('vendor', type=Path)
parser.add_argument('native_operators', type=Path)
parser.add_argument('output', type=Path)
args = parser.parse_args()
root = args.vendor.resolve()
d = root / 'engine/source/elements/shell/coque'
build = root / 'engine/cbuild_engine_linux64_gf/CMakeFiles'
inc = [root / 'common_source/includes', root / 'common_source/modules', root / 'engine/share/includes', root / 'engine/share/r8', root / 'engine/share/spe_inc', build / 'includes_engine_linux64_gf', build / 'modules']
flags = ['-O3', '-shared', '-fPIC', '-ffp-contract=off', '-frounding-math', '-DMYREAL8', '-DCOMP_GFORTRAN=1', '-DCPP_mach=CPP_p4linux964', '-DCPP_rel=80', '-DCPP_comp=f90', '-ffixed-line-length-none', '-fallow-argument-mismatch', '-fallow-invalid-boz', '-std=legacy']
with tempfile.TemporaryDirectory() as tmp:
    p = Path(tmp)
    (p / 'size.F').write_text('      INTEGER FUNCTION GETSIZE()\n#include "mvsiz_p.inc"\n      GETSIZE=MVSIZ\n      END\n')
    subprocess.run(['gfortran', *flags, *[f'-I{x}' for x in inc], str(d / 'cfint3.F'), str(d / 'cdefo3.F'), str(d / 'ccurv3.F'), str(root / 'engine/source/elements/shell/coqini.F'), str(p / 'size.F'), '-o', str(p / 'probe.so')], check=True, capture_output=True)
    lib = ct.CDLL(str(p / 'probe.so'))
    n = lib.getsize_()
    s = (d / 'cfint3.F').read_text()
    header = s[s.index('      SUBROUTINE CFINT3('):].split('C---')[0]
    params = re.sub('(?m)^     .', '', header).split('(', 1)[1].split(')', 1)[0].replace('\n', '').split(',')
    params = [x.strip() for x in params]
    lib.coqini_()
    table = np.ctypeslib.as_array((ct.c_double * (121 * 3 + 132)).in_dll(lib, 'com20_'))
    thickness_rule = {name: table[offset + 22:offset + 25].tolist() for name, offset in [('z', 0), ('membrane_weight', 121), ('moment_weight', 242)]}
    elements = json.loads(args.native_operators.read_text())['elements']
    worst = 0
    bad = []
    for element in elements:
        for basis in range(8):
            a = {k: np.zeros(n, order='F') for k in params}
            a.update({k: np.array([v], dtype=np.int32) for k, v in [('JFT', 1), ('JLT', 1), ('NEL', 1), ('IHBE', 0), ('NPT', 3)]})
            a['FOR'] = np.zeros((1, 5), order='F')
            a['MOM'] = np.zeros((1, 3), order='F')
            a['FZERO'] = np.zeros((3, 4, 1), order='F')
            a['THK0'][:] = 1
            a['THK02'][:] = 1
            a['AREA'][:] = element['area']
            if basis < 3:
                a['FOR'][0, basis] = 1
            elif basis < 6:
                a['MOM'][0, basis - 3] = 1
            else:
                a['FOR'][0, 4 if basis == 6 else 3] = 1
            for i, key in enumerate(['PX1', 'PX2', 'PY1', 'PY2']):
                a[key][:] = element['area'] * element['membrane_b'][[0, 2, 9, 11][i]]
            for row in range(3):
                for col in range(3):
                    a[f'E{row + 1}{'XYZ'[col]}'][:] = element['frame'][row][col]
            lib.cfint3_(*[x.ctypes.data_as(ct.c_void_p) for x in [a[k] for k in params]])
            force = np.array([[a[f'{kind}{axis + 1}{node + 1}'][0] for kind in ['F', 'M'] for axis in range(3)] for node in range(4)]).flatten()
            native = np.array(element['resultant_force_operator'][basis])
            err = np.max(np.abs(force - native) / (1 + np.abs(force)))
            worst = max(worst, err)
            if err > 1e-12:
                bad.append((element['id'], basis, float(err), force.tolist(), native.tolist()))
    rate_worst = 0.0
    rate_bad = []

    def arguments(name):
        source = (d / f'{name.lower()}.F').read_text()
        h = source[source.index(f'      SUBROUTINE {name}('):].split('C---')[0]
        return [x.strip() for x in re.sub('(?m)^     .', '', h).split('(', 1)[1].split(')', 1)[0].replace('\n', '').split(',')]
    cp = arguments('CDEFO3')
    rp = arguments('CCURV3')
    for e in elements:
        for basis in range(24):
            a = {k: np.zeros(n, order='F') for k in set(cp + rp)}
            a.update({k: np.array([v], dtype=np.int32) for k, v in [('JFT', 1), ('JLT', 1), ('IHBE', 0), ('ISMSTR', 1)]})
            a['AREA'][:] = e['area']
            for i, key in enumerate(['PX1', 'PX2', 'PY1', 'PY2']):
                a[key][:] = e['area'] * e['membrane_b'][[0, 2, 9, 11][i]]
            for row in range(3):
                for col in range(3):
                    a[f'E{row + 1}{'XYZ'[col]}'][:] = e['frame'][row][col]
            for node in range(4):
                a[f'VL{node + 1}'] = np.zeros((n, 3), order='F')
                a[f'VRL{node + 1}'] = np.zeros((n, 3), order='F')
            node, axis = divmod(basis, 6)
            a[f'{('VL' if axis < 3 else 'VRL')}{node + 1}'][0, axis % 3] = 1
            for name, pars in [('cdefo3_', cp), ('ccurv3_', rp)]:
                getattr(lib, name)(*[a[k].ctypes.data_as(ct.c_void_p) for k in pars])
            v = np.zeros((4, 6))
            v[node, axis] = 1
            lv = v.copy()
            for node in range(4):
                lv[node, :3] = np.array(e['frame']) @ v[node, :3]
                lv[node, 3:] = np.array(e['frame']) @ v[node, 3:]
            membrane = np.array(e['membrane_b']).reshape(3, 8) @ lv[:, :2].flatten()
            curv = np.array(e['bending_b']).reshape(3, 12) @ lv[:, 2:5].flatten()
            shear = np.array(e['shear_b']).reshape(2, 12) @ lv[:, 2:5].flatten()
            native = np.r_[membrane, curv, shear]
            actual = np.array([a[k][0] / e['area'] for k in ['EXX', 'EYY', 'EXY', 'KXX', 'KYY', 'KXY', 'EXZ', 'EYZ']])
            error = float(np.max(abs(actual - native) / (1 + abs(actual))))
            rate_worst = max(rate_worst, error)
            if error > 1e-12:
                rate_bad.append((e['id'], basis, error, actual.tolist(), native.tolist()))
    result = {'case': 'INTERF/INT_7/small_boule', 'verified': False, 'scope': 'Strain and force assembly on native-exported frames/geometric derivatives; no material or transient certification', 'source_ordinary_shell_npt3': thickness_rule, 'elements': len(elements), 'velocity_bases_per_element': 24, 'resultant_bases_per_element': 8, 'rate_worst_scaled_error': rate_worst, 'force_worst_scaled_error': float(worst), 'rate_failures': rate_bad, 'force_failures': bad, 'threshold': 1e-12, 'source_sha256': {str(d / name): hashlib.sha256((d / name).read_bytes()).hexdigest() for name in ['cdefo3.F', 'ccurv3.F', 'cfint3.F']}, 'native_operator_sha256': hashlib.sha256(args.native_operators.read_bytes()).hexdigest(), 'compiler_flags': flags, 'thickness_rule_source_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in [root / 'engine/source/elements/shell/coqini.F', d / 'layini.F', root / 'engine/source/materials/mat_share/mulawc.F90']}}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: result[k] for k in ['elements', 'rate_worst_scaled_error', 'force_worst_scaled_error']}))
    if bad or rate_bad:
        raise SystemExit('Native/source BT operator mismatch')
