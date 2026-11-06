"""Execute a retained original-input LEAK source experiment without qualification."""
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


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run(args):
    if any(not math.isfinite(value) for value in [args.end,args.output_interval,args.macro_dt,args.gas_dt]
           if value is not None):
        raise ValueError('Finite numerical experiment controls required')
    if args.law not in ['19','58'] or args.end <= 0. or args.output_interval <= 0.:
        raise ValueError('Original law and positive observation controls required')
    if args.gas_dt is not None and (args.macro_dt is None or not 0. < args.gas_dt <= args.macro_dt):
        raise ValueError('Explicit positive independent gas and structural caps required')
    args.root.mkdir(exist_ok=False, parents=True)
    case = 'LOIS/LEAK_MAT/run2_LAW'+args.law+'_quads'
    physical = Path('crates/sonium-qa/decks/leak_mat_original') / case.split('/')[-1]
    data = args.root / 'miniqa' / case / 'data'
    data.mkdir(parents=True)
    for source in physical.iterdir():
        if source.is_file():
            shutil.copy2(source, data / source.name)
    deck = data / 'RBPLI_0001.rad'
    text = deck.read_bytes().decode('latin1')
    extension = args.macro_dt or args.output_interval
    text, count = re.subn(r'(/RUN/[^\n]+\n)[^\n]+', lambda m:m[1]+repr(args.end+extension), text, count=1)
    if count != 1:
        raise ValueError('Original engine RUN card required')
    text, count = re.subn(r'(/TFILE[^\n]*\n)[^\n]+', lambda m:m[1]+repr(args.output_interval), text, count=1)
    if count != 1:
        raise ValueError('Original time-history card required')
    text = re.sub(r'\n/DTIX\n[^\n]+', '', text)
    if args.macro_dt is not None:
        if not 0. < args.macro_dt <= .001:
            raise ValueError('Positive bounded structural cap required')
        text += '\n/DTIX\n'+repr(args.macro_dt)+' '+repr(args.macro_dt)+'\n'
    if '/PARITH/ON' not in text:
        text += '\n/PARITH/ON\n'
    deck.write_bytes(text.encode('latin1'))
    executables = args.root / 'exec'
    executables.mkdir()
    original = Path('/home/pierre/src_3rdparties/OpenCourant/exec')
    for name in ['starter_linux64_gf','th_to_csv_linux64_gf']:
        shutil.copy2(original/name, executables/name)
    shutil.copy2(args.engine, executables/'engine_linux64_gf')
    harvest = Path('target/miniqa-dtmin-deep-refinement-v1/harvest').resolve()
    command = ['nice','-n','10',str(harvest),'--deck',case,'--miniqa',str((args.root/'miniqa').resolve()),
               '--exe',str(executables.resolve()),'--out',str((args.root/'output').resolve()),
               '--scratch-root',str((args.root/'scratch').resolve()),'--threads','1','--keep-scratch','--max-samples','0']
    environment = os.environ.copy()
    environment.pop('MINIQA_GAS_SUBCYCLE_DT_MS', None)
    selected = dict(RAD_CFG_PATH='/home/pierre/src_3rdparties/OpenCourant/hm_cfg_files',
                    LD_LIBRARY_PATH='/home/pierre/src_3rdparties/OpenCourant/extlib/hm_reader/linux64',
                    OMP_NUM_THREADS='1')
    if args.gas_dt is not None:
        selected['MINIQA_GAS_SUBCYCLE_DT_MS'] = repr(args.gas_dt)
    environment.update(selected)
    job = dict(case=case, end=args.end, source_run_stop=args.end+extension,
               macro_dt=args.macro_dt,gas_dt=args.gas_dt,output_interval=args.output_interval,
               command=command,environment=selected,complete=False,started_unix=time.time(),
               executable_sha256={p.name:sha(p) for p in executables.iterdir()},
               original_physical_input_sha256={p.name:sha(p) for p in physical.iterdir() if p.is_file()},
               executed_input_sha256={p.name:sha(p) for p in data.iterdir() if p.is_file()},
               full_case_qualified=False,physical_work_certified=False,
               scope='Numerical experiment only. Original starter/reference state retained; '
                     'RUN extension retains original endpoint, and only output/parallel-order/timestep controls change.')
    path = args.root/'job.json'
    path.write_text(json.dumps(job,indent=2)+'\n')
    with (args.root/'harvest.log').open('w') as stream:
        result = subprocess.run(command, env=environment, stdout=stream, stderr=subprocess.STDOUT)
    job.update(complete=True, normal_exit=result.returncode, finished_unix=time.time())
    path.write_text(json.dumps(job,indent=2)+'\n')
    (args.root/'exit-status').write_text(str(result.returncode)+'\n')
    return result.returncode


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--engine',type=Path,required=True)
    parser.add_argument('--law',required=True)
    parser.add_argument('--end',type=float,default=.1)
    parser.add_argument('--macro-dt',type=float)
    parser.add_argument('--gas-dt',type=float)
    parser.add_argument('--output-interval',type=float,default=.001)
    raise SystemExit(run(parser.parse_args()))
