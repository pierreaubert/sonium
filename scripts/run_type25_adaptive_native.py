"""Retain every native adaptive history and raw work record for independent audits."""
import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

from compact_type25_histories import CASE, END, loads, sha
from probe_type25_failure_timestep import retain_variable
from audit_type25_motion_work import audit
from audit_type25_coupled_work import audit_history


def run(executable, root, cap, sources_root, damage_step=None):
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    native = root/'native'
    shutil.copy2(executable.resolve(strict=True), native)
    sources_root = sources_root.resolve()
    sources = sorted(set((sources_root/'crates').rglob('*.rs')) | set((sources_root/'crates').rglob('Cargo.toml'))
                     | {sources_root/'Cargo.toml', sources_root/'Cargo.lock'}
                     | set((sources_root/'crates/sonium-qa/decks/type25_original/hexa8').rglob('*')))
    hashes = {}
    for path in sources:
        if not path.is_file():
            continue
        relative = path.relative_to(sources_root)
        snapshot = root/'source'/relative
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, snapshot)
        hashes[str(relative)] = sha(snapshot)
    command = ['nice','-n','10',str(native),str(cap),str(END),'--failure-adaptive','--audit-work']
    if damage_step is not None:
        command.append('--damage-step='+str(damage_step))
    job = dict(case=CASE, end=END, maximum_dt=cap, event_floor=cap/65536.,
               damage_increment_limit=damage_step,
               complete=False, command=command, environment={'RAYON_NUM_THREADS':'1'},
               executable_sha256=sha(native), source_sha256=hashes, started_unix=time.time(),
               source_response_drives_motion=False, full_case_qualified=False,
               physical_work_certified=False)
    jobfile = root/'job.json'
    jobfile.write_text(json.dumps(job,indent=2)+'\n')
    digest = hashlib.sha256()
    with (root/'stderr.log').open('wb') as errors, gzip.open(root/'all-history-and-work.jsonl.gz','xb',compresslevel=1) as raw:
        process = subprocess.Popen(command,stdout=subprocess.PIPE,stderr=errors,
                                   env=os.environ|job['environment'])
        def rows():
            for line in process.stdout:
                if not line.endswith(b'\n'):
                    raise ValueError('Truncated native history/work record')
                raw.write(line)
                digest.update(line)
                row=loads(line)
                if damage_step is not None and row.get('adaptive_damage_increment_limit')!=damage_step:
                    raise ValueError('Actual native damage resolution must match its declared control')
                yield row
        try:
            meta = retain_variable(rows(),root/'reference.npy',cap,None,source=False)
        except BaseException:
            process.terminate()
            process.wait()
            raise
        if process.wait() != 0:
            raise ValueError('Adaptive native dynamics failed')
    meta.update(kind='native',input_sha256=digest.hexdigest(),
                raw_history_and_work='all-history-and-work.jsonl.gz',
                every_work_record_retained=True)
    with gzip.open(root/'all-history-and-work.jsonl.gz','rb') as stream:
        motion=audit((loads(line) for line in stream),END,cap)
    (root/'independent-motion-work.json').write_text(json.dumps(motion,indent=2)+'\n')
    coupled=audit_history(root/'all-history-and-work.jsonl.gz',END,cap)
    (root/'independent-coupled-work.json').write_text(json.dumps(coupled,indent=2)+'\n')
    (root/'reference.meta.json').write_text(json.dumps(meta,indent=2)+'\n')
    job.update(complete=True,normal_exit=0,finished_unix=time.time(),
               epochs=meta['rows'],cache_sha256=meta['cache_sha256'],
               raw_history_and_work_sha256=sha(root/'all-history-and-work.jsonl.gz'),
               decoded_history_and_work_sha256=digest.hexdigest(),
               independent_motion_work_audit_complete=True,
               independent_full_material_and_contact_work_audit_complete=True,
               coupled_absolute_work_residual=coupled['absolute_accounted_residual'])
    jobfile.write_text(json.dumps(job,indent=2)+'\n')
    print(json.dumps(job),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('executable',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--dt',type=float,required=True)
    parser.add_argument('--sources',type=Path,default=Path('.'))
    parser.add_argument('--damage-step',type=float)
    args=parser.parse_args()
    if not math.isfinite(args.dt) or args.dt<=0.:
        parser.error('Finite positive maximum timestep required')
    if args.damage_step is not None and (not math.isfinite(args.damage_step) or not 0.<args.damage_step<=1.):
        parser.error('Finite positive damage increment in (0,1] required')
    run(args.executable,args.output,args.dt,args.sources,args.damage_step)
