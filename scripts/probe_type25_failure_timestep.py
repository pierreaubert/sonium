"""Run and retain all actual epochs of the declared Johnson timestep experiment."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

import numpy as np

from compact_type25_histories import CASE, END, NAMES, fields, sha, source_rows, write_cache
from retain_type25_binary_history import retain as retain_binary_history

STARTER = '122c09311ecf6155fb998cd980d4c478c01734fdd1d4287e6f7a817b62e39db8'
PHYSICAL = '6acdc0be3b1c0f033952b6d29b47102ad43a617bf86b6f420b2387ca3a158335'


def retain_variable(rows, output, cap, expected_cycles, *, source=True):
    """Retain every executed force epoch without assuming a uniform grid."""
    if not math.isfinite(cap) or cap <= 0 or (expected_cycles is None and source) or (expected_cycles is not None and expected_cycles < 2):
        raise ValueError('Positive timestep and completed cycle count required')
    raw = output.with_suffix('.raw.partial')
    temporary = output.with_suffix('.npy.partial')
    if any(p.exists() for p in [output, raw, temporary, output.with_suffix('.meta.json')]):
        raise ValueError('Unused output paths required')
    previous, count, maximum, previous_step = -1., 0, 0., None
    with raw.open('xb') as stream:
        for row in rows:
            if not source and (row.get('case') != CASE or row.get('end') != END
                    or row.get('dt') != cap or row.get('cycle') != count
                    or row.get('adaptive_failure_timestep') is not True):
                raise ValueError('Complete independent adaptive native scope and cycle sequence required')
            values = fields(row, source=source)
            epoch = values[0]
            if not source:
                step = row.get('actual_next_dt')
                if (type(step) not in (int, float) or not math.isfinite(step)
                        or (epoch == END and step != 0.)
                        or (epoch < END and not 0. < step <= cap + 2*math.ulp(END))
                        or (count and abs(epoch - (previous + previous_step)) > 2*math.ulp(END))):
                    raise ValueError('Every actual native motion interval and final force epoch required')
                previous_step = step
            if count == 0 and epoch != 0.:
                raise ValueError('Original initial epoch required')
            if count and (epoch <= previous or epoch - previous > cap + 2*math.ulp(END + cap)):
                raise ValueError('Monotone actual epochs within declared maximum step required')
            if count:
                maximum = max(maximum, epoch - previous)
            stream.write(np.asarray(values, dtype='<f8').tobytes())
            previous, count = epoch, count + 1
    if (expected_cycles is not None and count != expected_cycles) or count < 2 or not END <= previous <= END + cap + 2*math.ulp(END + cap) or (not source and previous != END):
        raise ValueError('Every completed engine force epoch and original END5 coverage required')
    source = np.memmap(raw, mode='r', dtype='<f8', shape=(count, 73))
    destination = np.lib.format.open_memmap(temporary, mode='w+', dtype='<f8', shape=(count, 73))
    for start in range(0, count, 32768):
        destination[start:start+32768] = source[start:start+32768]
    destination.flush()
    del destination, source
    temporary.rename(output)
    raw.unlink()
    return dict(case=CASE, end=END, maximum_dt=cap, rows=count, names=NAMES,
                dtype='<f8', actual_last_epoch=previous, actual_maximum_step=maximum,
                cache_sha256=sha(output), every_epoch_retained=True,
                grid='actual adaptive force epochs', full_case_qualified=False,
                physical_work_certified=False)


def run(args):
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    vendor = Path('/home/pierre/src_3rdparties/OpenCourant')
    original = vendor/'OpenCourant/qa-tests/miniqa/INTERF/INT_25/hexa8/data/model_00_0000.rad'
    observed = Path('target/miniqa-type25-parith-source-v1/source/coarse/model_00_0000.rad')
    # Derive the observational additions again from original physical bytes.
    raw = original.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PHYSICAL:
        raise ValueError('Original physical starter changed')
    extra = '/TH/NODE/3\nStartup nodes\nDX        DY        DZ        VX        VY        VZ        \n'
    extra += ''.join(f'{node:10d}{0:10d}\n' for node in [13,14,170])
    extra += '/TH/BRIC/4\nStartup material\nSX        SY        SZ        SXY       SYZ       SXZ       DENS      BULK      VOL\n'
    extra += ''.join(f'{element:10d}\n' for element in [81,79,41,277])
    deck = raw.decode().replace('/END', extra+'/END')
    if observed.read_text() != deck:
        raise ValueError('Diagnostic history coverage changed')
    (root/'model_00_0000.rad').write_text(deck)
    h = args.dt
    output_dt = h / 131072. if args.adaptive else h
    card = f'/RUN/model_00/1\n{END+h:.12g}\n/DTIX\n{h:.12g} {h:.12g}\n/TFILE/1\n{output_dt:.17g}\n/PRINT/1\n'
    (root/'model_00_0001.rad').write_text(card)
    starter = vendor/'exec/starter_linux64_gf'
    if sha(starter) != STARTER:
        raise ValueError('Pinned original starter required')
    executable = root/'engine'
    shutil.copy2(args.engine.resolve(strict=True), executable)
    env = os.environ.copy()
    env.pop('MINIQA_JOHNSON_DT_MS', None)
    env.pop('MINIQA_JOHNSON_DAMAGE_STEP', None)
    env.update(RAD_CFG_PATH=str(vendor/'hm_cfg_files'),
               LD_LIBRARY_PATH=str(vendor/'extlib/hm_reader/linux64'), OMP_NUM_THREADS='1')
    if args.adaptive:
        env['MINIQA_JOHNSON_DT_MS'] = str(h)
    if args.damage_step is not None:
        env['MINIQA_JOHNSON_DAMAGE_STEP'] = str(args.damage_step)
    source_root = args.source_root.resolve(strict=True)
    files = [source_root/p for p in ['engine/source/engine/resol.F',
             'engine/source/materials/fail/johnson_cook/fail_johnson.F',
             'engine/source/modules/miniqa_failure_dt_mod.F90']]
    source_hashes = {}
    for path in files:
        target = root/'source'/path.relative_to(source_root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        source_hashes[str(path.relative_to(source_root))] = sha(target)
    job = dict(case=CASE, end=END, maximum_dt=h, adaptive=args.adaptive,
               damage_increment_limit=args.damage_step,
               source_root=str(source_root),
               source_engine_code_is_unmodified=False, complete=False,
               executable_sha256=sha(executable), starter_sha256=sha(starter),
               physical_original_sha256=PHYSICAL, starter_deck_sha256=sha(root/'model_00_0000.rad'),
               engine_deck_sha256=sha(root/'model_00_0001.rad'), source_sha256=source_hashes,
               source_response_drives_motion=False, started_unix=time.time(),
               environment={key:env.get(key) for key in ['RAD_CFG_PATH','LD_LIBRARY_PATH','OMP_NUM_THREADS','MINIQA_JOHNSON_DT_MS','MINIQA_JOHNSON_DAMAGE_STEP']},
               full_case_qualified=False, physical_work_certified=False)
    jobfile = root/'job.json'
    jobfile.write_text(json.dumps(job, indent=2)+'\n')
    for kind, command in [('starter',[str(starter),'-i','model_00_0000.rad','-np','1']),
                          ('engine',[str(executable),'-i','model_00_0001.rad'])]:
        with (root/(kind+'.log')).open('w') as log:
            result = subprocess.run(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
        report = root/f'model_00_000{0 if kind=="starter" else 1}.out'
        if result.returncode != 0 or not report.exists() or 'NORMAL TERMINATION' not in report.read_text():
            raise ValueError(f'{kind} did not terminate normally: {result.returncode}')
    report = (root/'model_00_0001.out').read_text()
    cycles = re.findall(r'TOTAL NUMBER OF CYCLES\s*:\s*(\d+)', report)
    if len(cycles) != 1:
        raise ValueError('One actual completed cycle count required')
    history = root/'model_00T01'
    output = root/'reference.npy'
    if args.adaptive:
        meta = retain_binary_history(history, output, h, int(cycles[0]))
        # Both child processes have returned0 and their normal-termination
        # reports were checked above; raw retention alone never asserts this.
        meta['source_process_completion_verified'] = True
    else:
        with history.open('rb') as stream:
            meta = write_cache(source_rows(stream, h), output, h, source=True)
    meta.update(input=str(history), input_sha256=sha(history), kind='source',
                declared_source_variant=('johnson_damage_increment_v2' if args.damage_step is not None else 'johnson_next_timestep_v1') if args.adaptive else 'johnson_variant_disabled_control')
    output.with_suffix('.meta.json').write_text(json.dumps(meta,indent=2)+'\n')
    job.update(complete=True, normal_exit=0, finished_unix=time.time(),
               engine_cycles=int(cycles[0]), retained_epochs=meta['rows'],
               cache_sha256=sha(output), actual_history_sha256=sha(history))
    jobfile.write_text(json.dumps(job,indent=2)+'\n')
    print(json.dumps(job),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--dt',type=float,required=True)
    parser.add_argument('--adaptive',action='store_true')
    parser.add_argument('--damage-step',type=float)
    parser.add_argument('--source-root',type=Path,default=Path('target/opencourant-failure-timestep'))
    args=parser.parse_args()
    if not math.isfinite(args.dt) or args.dt <= 0 or abs(END/args.dt-round(END/args.dt)) > 1e-8:
        parser.error('Finite positive integral END5 maximum timestep required')
    if args.damage_step is not None and (not args.adaptive or not math.isfinite(args.damage_step) or not 0.<args.damage_step<=1.):
        parser.error('Damage resolution requires adaptive mode and a finite increment in (0,1]')
    run(args)
