"""Run the full HA8 native matrix after the pinned damage-v2 source pair passes.

Run this from a frozen workspace containing the executable's build sources.
The resulting matrix is evidence for review; this command never registers a case.
"""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from audit_type25_coupled_work import audit_history
from compact_type25_histories import CASE, NAMES, compare_arrays, load_cache, sha

CONTROLS = ((3.125e-6, 3.125e-7), (1.5625e-6, 1.5625e-7))
ENGINE = 'd70d1260eda3ef08642e0670b00df4d203b2e623d1f2ef2fc71d69340b36a713'
PHYSICAL = '6acdc0be3b1c0f033952b6d29b47102ad43a617bf86b6f420b2387ca3a158335'


def validate_comparison(comparison, relative):
    if (type(comparison.get('physical_histories')) is not int
            or comparison['physical_histories'] != 72
            or type(comparison.get('passed_histories')) is not int
            or comparison['passed_histories'] != 72
            or comparison.get('relative_tolerance') != relative
            or comparison.get('absolute_rms_tolerance') != 1e-8
            or set(comparison.get('budgets', {})) != set(NAMES)):
        raise ValueError('All72 original histories with unchanged RMS limits required')
    for value in comparison['budgets'].values():
        if type(value) not in (int, float) or not math.isfinite(value) or not 0. <= value <= 1.:
            raise ValueError('Every raw history budget must pass')


def validate_source_report(report, directories):
    if (report.get('complete') is not True
            or type(report.get('normal_exit')) is not int or report['normal_exit'] != 0
            or report.get('source_variant_has_converged') is not True
            or report.get('end') != 5.
            or report.get('source_response_drives_native_motion') is not False
            or report.get('full_case_qualified') is not False
            or report.get('physical_work_certified') is not False):
        raise ValueError('Normally completed full source convergence required before native launch')
    validate_comparison(report.get('comparison', {}), .01)
    jobs = report.get('source_jobs', [])
    if len(jobs) != 2:
        raise ValueError('Both source executions required')
    for index, (directory, item, controls) in enumerate(zip(directories, jobs, CONTROLS)):
        if (Path(report.get(('coarse', 'fine')[index], '')).resolve() != directory.resolve()
                or item.get('complete') is not True
                or type(item.get('normal_exit')) is not int or item['normal_exit'] != 0
                or item.get('end') != 5.
                or item.get('maximum_dt') != controls[0]
                or item.get('damage_increment_limit') != controls[1]
                or item.get('executable_sha256') != ENGINE
                or item.get('physical_original_sha256') != PHYSICAL
                or item.get('source_engine_code_is_unmodified') is not False):
            raise ValueError('Pinned full original-input source controller runs required')


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as stream:
        stream.write(json.dumps(data, indent=2, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def verify_cache_metadata(directory, job, source):
    meta = json.loads((directory/'reference.meta.json').read_text())
    count = job.get('retained_epochs' if source else 'epochs')
    if (type(count) is not int or count < 2 or meta.get('rows') != count
            or job.get('cache_sha256') != meta.get('cache_sha256')
            or (source and job.get('engine_cycles') != count)):
        raise ValueError('Every actual executed epoch must belong to the retained cache')


def run(args):
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    sources = args.sources.resolve(strict=True)
    executable = args.executable.resolve(strict=True)
    binary_sha = sha(executable)
    # Only frozen scripts are used by the subprocesses; source responses are
    # compared after native execution and never passed to the dynamics command.
    runner = sources/'scripts/run_type25_adaptive_native.py'
    dependencies = {str(path): sha(path) for path in (sources/'scripts').glob('*.py')}
    status = dict(case=CASE, complete=False, native_runs_started=False,
                  waiting_for='all72 full source histories', end=5.,
                  full_case_qualified=False, physical_work_certified=False,
                  executable_sha256=binary_sha, started_unix=time.time(),
                  auditor_dependencies_sha256=dependencies)
    record = root/'watch.json'
    write_json(record, status)
    try:
        while True:
            try:
                report = json.loads(args.source_report.read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                time.sleep(10)
                continue
            if report.get('complete'):
                break
            time.sleep(10)
        directories = [args.coarse.resolve(), args.fine.resolve()]
        validate_source_report(report, directories)
        for directory, job in zip(directories, report['source_jobs']):
            if json.loads((directory/'job.json').read_text()) != job:
                raise ValueError('Actual source execution changed after convergence audit')
            verify_cache_metadata(directory, job, source=True)
        source = [load_cache(directory/'reference.npy') for directory in directories]
        # Recompute the source leg from the checked full caches rather than
        # admitting a source report's claimed passing count on its own.
        comparisons = {'source_convergence': compare_arrays(*source, .01, end=5.)}
        validate_comparison(comparisons['source_convergence'], .01)
        if sha(executable) != binary_sha or any(sha(Path(p)) != h for p, h in dependencies.items()):
            raise ValueError('Frozen executable or auditor changed before native launch')
        if shutil.disk_usage(root).free < 100 * 2**30:
            raise ValueError('At least100GiB free required before full raw native collection')
        processes = []
        for level, (cap, damage) in zip(('coarse', 'fine'), CONTROLS):
            log = (root/(level + '.log')).open('xb')
            command = [sys.executable, str(runner), str(executable), str(root/level),
                       '--dt', str(cap), '--damage-step', str(damage), '--sources', str(sources)]
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            processes.append((level, process, log))
            status.update(native_runs_started=True, source_report_sha256=sha(args.source_report),
                          source_jobs=report['source_jobs'],
                          processes=[dict(level=l, pid=p.pid) for l, p, _ in processes])
            write_json(record, status)
        while any(process.poll() is None for _, process, _ in processes):
            time.sleep(10)
        for level, process, log in processes:
            log.close()
            if process.returncode != 0:
                raise ValueError(f'Actual native {level} collector exited {process.returncode}')
        native = []
        work = []
        for level, (cap, damage) in zip(('coarse', 'fine'), CONTROLS):
            directory = root/level
            jobfile = directory/'job.json'
            job = json.loads(jobfile.read_text())
            if (job.get('complete') is not True or type(job.get('normal_exit')) is not int
                    or job['normal_exit'] != 0 or job.get('end') != 5.
                    or job.get('maximum_dt') != cap or job.get('damage_increment_limit') != damage
                    or job.get('executable_sha256') != binary_sha
                    or job.get('source_response_drives_motion') is not False):
                raise ValueError('Actual complete independent native producer required')
            verify_cache_metadata(directory, job, source=False)
            if sha(directory/'all-history-and-work.jsonl.gz') != job.get('raw_history_and_work_sha256'):
                raise ValueError('Actual retained raw native history changed')
            native.append(load_cache(directory/'reference.npy'))
            work.append(audit_history(directory/'all-history-and-work.jsonl.gz', 5., cap, jobfile))
            write_json(directory/'verified-independent-coupled-work.json', work[-1])
        comparisons['native_convergence'] = compare_arrays(*native, .001, end=5.)
        for i in range(2):
            for j in range(2):
                comparisons[f'parity_{i}_{j}'] = compare_arrays(native[i], source[j], .01, end=5.)
        if sha(executable) != binary_sha or any(sha(Path(p)) != h for p, h in dependencies.items()):
            raise ValueError('Frozen executable or auditor changed during native qualification')
        passed = True
        for name, comparison in comparisons.items():
            try:
                validate_comparison(comparison, .001 if name == 'native_convergence' else .01)
            except ValueError:
                passed = False
        status.update(complete=True, normal_exit=0 if passed else 1,
                      comparisons=comparisons, all432_history_budgets_passed=passed,
                      independent_full_work_audit_complete=True, work=work,
                      source_variant='johnson_damage_increment_v2',
                      finished_unix=time.time())
        write_json(root/'full-history-matrix.json', status)
        write_json(record, status)
        return 0 if passed else 1
    except Exception as error:
        status.update(complete=True, normal_exit=1, error=str(error), finished_unix=time.time())
        write_json(record, status)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source_report', 'coarse', 'fine', 'executable', 'sources', 'output'):
        parser.add_argument(name, type=Path)
    raise SystemExit(run(parser.parse_args()))
