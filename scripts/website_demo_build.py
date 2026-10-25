"""Incremental, resource-bounded execution of independent website demo stages."""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import signal
import subprocess
import sys
import time
import tomllib


STAGES = ("simulate", "convert", "render", "encode")
GIB = 1024 ** 3
SCHEMA = 1
# Estimates include solver workspaces and Krylov storage. Independent frame
# stages use multiple bounded processes instead of retaining the whole movie.
SIMULATION_RESOURCES = {
    "motor": (8, 8), "taylor-green": (4, 4), "arch": (32, 2),
    "room-wave": (4, 4), "plate-modes": (8, 4), "necking": (1, 2),
    "propeller-noise": (4, 6), "thermal-spreading": (4, 4),
    "melting-plate": (4, 4), "sloshing-tank": (8, 8),
    "sloshing-turbulent": (8, 8), "cylinder-wake": (4, 8),
    "cylinder-mach1": (16, 8), "naca0012": (16, 8), "crush": (1, 2),
}
MESH_CONFIGURATIONS = json.loads(Path(__file__).with_name('website_demo_meshes.json').read_text())


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read_text(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def cpu_ids() -> list[int]:
    if hasattr(os, "sched_getaffinity"):
        return sorted(os.sched_getaffinity(0))
    return list(range(os.cpu_count() or 1))


def cpu_limit() -> int:
    count = len(cpu_ids())
    quota = read_text(Path('/sys/fs/cgroup/cpu.max')).split()
    if len(quota) == 2 and quota[0] != 'max':
        count = min(count, max(1, math.ceil(int(quota[0]) / int(quota[1]))))
    return count


def available_memory() -> int:
    try:
        import psutil
        available = psutil.virtual_memory().available
    except ImportError:
        values = dict(line.split(':', 1) for line in read_text(Path('/proc/meminfo')).splitlines())
        if 'MemAvailable' in values:
            available = int(values['MemAvailable'].split()[0]) * 1024
        else:
            try:
                available = os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
            except (ValueError, OSError):
                if sys.platform == 'darwin':
                    output = subprocess.check_output(['vm_stat'], text=True)
                    page_size = int(re.search(r'page size of (\d+) bytes', output).group(1))
                    pages = dict(re.findall(r'^([^:]+):\s+(\d+)\.', output, re.MULTILINE))
                    available = sum(int(pages.get(name, 0)) for name in
                                    ('Pages free', 'Pages inactive', 'Pages speculative')) * page_size
                else:
                    available = 8 * GIB
    limit = read_text(Path('/sys/fs/cgroup/memory.max'))
    current = read_text(Path('/sys/fs/cgroup/memory.current'))
    if limit.isdecimal() and current.isdecimal():
        available = min(available, max(0, int(limit) - int(current)))
    return available


def process_memory(pid: int) -> int:
    """Resident bytes of a worker and its native solver/renderer children."""
    try:
        import psutil
        process = psutil.Process(pid)
        return sum(p.memory_info().rss for p in [process, *process.children(recursive=True)]
                   if p.is_running())
    except (ImportError, OSError):
        pass
    except Exception:
        # A process may exit between children() and memory_info().
        return 0
    try:
        rss = int(Path(f'/proc/{pid}/statm').read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE')
        children = Path(f'/proc/{pid}/task/{pid}/children').read_text().split()
        return rss + sum(process_memory(int(child)) for child in children)
    except (OSError, IndexError, ValueError):
        return 0


class CpuMonitor:
    """Observe idle time on the CPUs available to this invocation."""

    def __init__(self):
        self.previous = self.sample()
        self.idle_order = cpu_ids()

    @staticmethod
    def sample():
        allowed = set(cpu_ids())
        result = {}
        for line in read_text(Path('/proc/stat')).splitlines():
            fields = line.split()
            if fields and fields[0].startswith('cpu') and fields[0][3:].isdigit():
                index = int(fields[0][3:])
                if index in allowed:
                    # Guest counters are already included in user/nice time.
                    times = [int(v) for v in fields[1:9]]
                    result[index] = (sum(times), times[3] + times[4])
        return result

    def busy_cores(self, reserved=frozenset()) -> float:
        current = self.sample()
        busy = 0.0
        activity = {}
        for index, (total, idle) in current.items():
            old_total, old_idle = self.previous.get(index, (total, idle))
            elapsed = total - old_total
            if elapsed > 0:
                activity[index] = 1.0 - (idle - old_idle) / elapsed
                if index not in reserved:
                    busy += activity[index]
        self.previous = current
        if current:
            self.idle_order = sorted(current, key=lambda index: (activity.get(index, 0), index))
        if not current:
            # On systems without /proc, load average still limits dispatch on
            # a busy host; the explicit CPU reservations remain authoritative.
            try:
                return max(0, min(len(cpu_ids()), os.getloadavg()[0]) - len(reserved))
            except (AttributeError, OSError):
                return 0.0
        return busy


@dataclasses.dataclass(frozen=True)
class Resources:
    cpus: int
    memory: int


@dataclasses.dataclass(frozen=True)
class Policy:
    cpus: int
    memory: int
    jobs: int
    max_threads: int
    memory_reserve: int
    mesh_scale: int = 1

    @classmethod
    def detect(cls, args):
        detected = cpu_limit()
        cpus = args.cpus or max(1, detected - min(4, max(1, detected // 16)))
        if cpus > detected:
            raise ValueError(f'--cpus exceeds the available CPU limit ({detected})')
        available = available_memory()
        reserve = min(GIB, available // 10)
        memory = int(args.memory_gb * GIB) if args.memory_gb else available - reserve
        return cls(cpus, memory, args.jobs or cpus, args.threads_per_demo or cpus,
                   reserve, args.mesh_scale)


def resources_for(slug: str, stage: str, work: Path, policy: Policy) -> Resources:
    if stage == 'simulate':
        cpus, memory_gb = SIMULATION_RESOURCES.get(slug, (4, 4))
        dimension = MESH_CONFIGURATIONS[slug]['dimension']
        memory = memory_gb * GIB * policy.mesh_scale ** dimension
    elif stage == 'convert':
        frames = list((work / slug / 'vtu').glob('frame_*.vtu'))
        sizes = [p.stat().st_size for p in frames]
        # Amortize Python/VTK startup instead of launching idle processes for
        # tiny movies. Large frame sets can still use the entire CPU budget.
        cpus = min(max(1, math.ceil(len(frames) / 4)),
                   max(1, math.ceil(sum(sizes) / (1024 ** 2))), policy.max_threads, policy.cpus)
        per_worker = max(GIB // 2, max(sizes, default=0) * 16)
        # Leave room for the coordinator and bound process count by RAM too.
        cpus = min(cpus, max(1, (policy.memory - GIB // 2) // per_worker))
        memory = GIB // 2 + cpus * per_worker
    elif stage == 'render':
        frames = len(list((work / slug / 'ply').glob('frame_*.ply')))
        cpus = min(max(1, math.ceil(frames / 4) * 2), policy.max_threads, policy.cpus,
                   max(1, policy.memory // (2 * GIB) * 2))
        memory = max(2 * GIB, math.ceil(cpus / 2) * 2 * GIB)
    else:
        cpus, memory = 8, GIB
    return Resources(min(cpus, policy.max_threads, policy.cpus), memory)


def allocation_for(resources, stage, free_cpus, free_memory, requests):
    """Share idle CPUs between queued stages, scaling frame RAM with workers."""
    fair = max(1, free_cpus // max(1, len(requests)))
    spare = max(0, free_cpus - sum(min(request, fair) for request in requests))
    cpus = min(resources.cpus, free_cpus, fair + spare)
    memory = resources.memory
    if stage == 'convert':
        per_worker = (resources.memory - GIB // 2) // resources.cpus
        cpus = min(cpus, max(0, (free_memory - GIB // 2) // per_worker))
        memory = GIB // 2 + cpus * per_worker
    elif stage == 'render':
        cpus = min(cpus, max(0, free_memory // (2 * GIB)) * 2)
        memory = max(2 * GIB, math.ceil(cpus / 2) * 2 * GIB)
    return Resources(cpus, memory)


def worker_environment(cores: list[int], scratch: Path, mesh_scale=None) -> dict[str, str]:
    scratch.mkdir(parents=True, exist_ok=True)
    for directory in ('matplotlib', 'cache/fontconfig'):
        (scratch / directory).mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if mesh_scale is not None:
        env['SONIUM_DEMO_MESH_SCALE'] = str(mesh_scale)
    for name in ('RAYON_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS',
                 'VTK_SMP_MAX_THREADS', 'TBB_NUM_THREADS', 'LP_NUM_THREADS'):
        env[name] = str(len(cores))
    env.update(SONIUM_DEMO_THREADS=str(len(cores)),
               SONIUM_DEMO_CPU_SET=','.join(map(str, cores)),
               TMPDIR=str(scratch.resolve()),
               MPLCONFIGDIR=str((scratch / 'matplotlib').resolve()),
               XDG_CACHE_HOME=str((scratch / 'cache').resolve()))
    return env


class Fingerprints:
    """Content hashes; timestamps are used only to avoid rehashing unchanged inputs."""

    def __init__(self, work: Path):
        self.path = work / 'input-hashes.json'
        try:
            self.cache = json.loads(self.path.read_text())
        except (OSError, ValueError):
            self.cache = {}
        if not isinstance(self.cache, dict):
            self.cache = {}

    def file(self, path: Path) -> str:
        path = path.resolve()
        stat = path.stat()
        key = str(path)
        stamp = [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
        entry = self.cache.get(key, {})
        if (not isinstance(entry, dict) or entry.get('stamp') != stamp
                or not isinstance(entry.get('hash'), str) or len(entry['hash']) != 64):
            with path.open('rb') as stream:
                content_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
            entry = dict(stamp=stamp, hash=content_hash)
            self.cache[key] = entry
        return entry['hash']

    def save(self):
        atomic_json(self.path, self.cache)


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.pending')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def source_files(root: Path, cargo: list[str]) -> list[Path]:
    """Track local Cargo dependencies, including sibling path dependencies."""
    metadata = json.loads(subprocess.check_output(
        [*cargo, 'metadata', '--offline', '--locked', '--no-deps', '--format-version=1'], cwd=root, text=True))
    roots = {Path(p['manifest_path']).parent for p in metadata['packages']}
    roots.update(Path(dep['path']) for p in metadata['packages'] for dep in p['dependencies']
                 if dep.get('path'))
    files = {root / 'Cargo.toml', root / 'Cargo.lock'}
    meshes = root / 'scripts/website_demo_meshes.json'
    if meshes.exists():
        files.add(meshes)
    for name in ('.cargo',):
        files.update(p for p in (root / name).glob('*') if p.is_file())
    files.update(root.glob('rust-toolchain*'))
    # --no-deps avoids fetching unused registry packages. Follow local path
    # dependencies ourselves, including dependencies inherited from a sibling
    # repository's workspace manifest.
    manifests = {}
    def manifest(path):
        if path not in manifests:
            manifests[path] = tomllib.loads(path.read_text())
        return manifests[path]
    pending, seen = list(roots), set()
    while pending:
        package = pending.pop().resolve()
        if package in seen:
            continue
        seen.add(package)
        data = manifest(package / 'Cargo.toml')
        workspace_root, workspace = package, data.get('workspace', {})
        if 'workspace' not in data:
            for parent in package.parents:
                candidate = parent / 'Cargo.toml'
                if candidate.is_file() and 'workspace' in manifest(candidate):
                    workspace_root, workspace = parent, manifest(candidate)['workspace']
                    files.add(candidate)
                    files.update(p for p in (parent / '.cargo').glob('*') if p.is_file())
                    break
        tables = [data.get(key, {}) for key in ('dependencies', 'build-dependencies')]
        for target in data.get('target', {}).values():
            tables.extend(target.get(key, {}) for key in ('dependencies', 'build-dependencies'))
        for table in tables:
            for name, dependency in table.items():
                base = package
                if isinstance(dependency, dict) and dependency.get('workspace'):
                    dependency = workspace.get('dependencies', {}).get(name, {})
                    base = workspace_root
                if isinstance(dependency, dict) and dependency.get('path'):
                    pending.append((base / dependency['path']).resolve())
        files.update(p for p in (package / 'Cargo.toml', package / 'build.rs') if p.is_file())
        for directory in ('src', 'fixtures', 'assets'):
            for current, directories, names in os.walk(package / directory):
                directories[:] = [d for d in directories if d not in
                                   {'target', '.git', 'node_modules', '__pycache__'}]
                files.update(Path(current) / name for name in names)
    driver = root / 'crates/sonium-qa/bin/website_demos.rs'
    files.add(driver)
    files.update(p for p in driver.with_suffix('').rglob('*') if p.is_file())
    return sorted(files)


def tool_version(command: list[str]) -> str:
    try:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, timeout=15, check=False)
        return result.stdout.splitlines()[0] if result.returncode == 0 and result.stdout else 'unavailable'
    except (OSError, subprocess.TimeoutExpired):
        return 'unavailable'


def tracked_inputs(root: Path, rust_files) -> list[Path]:
    paths = set(rust_files)
    for name in ('website_demos.py', 'website_demo_build.py', 'website_demo_frames.py', 'blender_movie_render.py'):
        path = root / 'scripts' / name
        if path.is_file():
            paths.add(path)
    restart = os.environ.get('SONIUM_CYLINDER_RESTART_BIN')
    if restart and Path(restart).is_file():
        paths.add(Path(restart).resolve())
    return sorted(paths)


def stage_signatures(specs, root: Path, work: Path, output: Path, cargo, fingerprints, mesh_scale=None):
    files = source_files(root, cargo)
    rust = digest([(str(p), fingerprints.file(p)) for p in files])
    python = root / 'scripts/website_demos.py'
    text = python.read_text()
    functions = {node.name: ast.get_source_segment(text, node) for node in ast.parse(text).body
                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    constants = {node.targets[0].id: ast.get_source_segment(text, node)
                 for node in ast.parse(text).body if isinstance(node, ast.Assign)
                 and isinstance(node.targets[0], ast.Name)}
    conversion = digest([functions[name] for name in (
        'gallery_colour', 'write_ply', '_append_rotor', 'convert_slices',
        'nodal_vorticity_magnitude', 'convert')])
    frame_workers = root / 'scripts/website_demo_frames.py'
    conversion = digest([conversion, fingerprints.file(frame_workers) if frame_workers.exists() else ''])
    environment = {key: value for key, value in os.environ.items()
                   if key.startswith(('CRUSH_', 'SONIUM_')) and key not in
                   {'SONIUM_CARGO', 'SONIUM_DEMO_THREADS', 'SONIUM_DEMO_CPU_SET'}}
    environment.update({key: os.environ.get(key, '') for key in (
        'RUSTFLAGS', 'CARGO_ENCODED_RUSTFLAGS', 'CARGO_BUILD_TARGET')})
    environment['SONIUM_DEMO_MESH_SCALE'] = str(mesh_scale if mesh_scale is not None else
                                                os.environ.get('SONIUM_DEMO_MESH_SCALE', '2'))
    # Restart data is an input too, not merely the path of that input.
    restart = os.environ.get('SONIUM_CYLINDER_RESTART_BIN')
    if restart and Path(restart).is_file():
        environment['restart_sha256'] = fingerprints.file(Path(restart))
    versions = {name: tool_version(command) for name, command in {
        'cargo': [*cargo, '--version'], 'rustc': ['rustc', '-vV'],
        'blender': ['blender', '--version'], 'ffmpeg': ['ffmpeg', '-version'],
    }.items()}
    libraries = {}
    for name in ('numpy', 'pyvista', 'vtk'):
        try:
            libraries[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            libraries[name] = 'unavailable'
    result = {}
    for spec in specs:
        simulation = digest([SCHEMA, rust, versions['rustc'], versions['cargo'],
                             platform.machine(), environment, spec.slug, functions['simulate'],
                             str(work.resolve())])
        convert = digest([SCHEMA, simulation, conversion, libraries, spec.field_mode,
                          spec.signed_field, spec.volume_slices, spec.rotor_geometry,
                          # Rotor constants are outside the conversion functions.
                          [(n.targets[0].id, ast.get_source_segment(text, n))
                           for n in ast.parse(text).body if isinstance(n, ast.Assign)
                           and isinstance(n.targets[0], ast.Name)
                           and n.targets[0].id.startswith('ROTOR_')]])
        render = digest([SCHEMA, convert, functions['render'],
                         fingerprints.file(root / 'scripts/blender_movie_render.py'),
                         versions['blender'], spec.direction, spec.distance_factor, spec.material])
        encode = digest([SCHEMA, render, functions['encode'], versions['ffmpeg'],
                         spec.poster_at, constants['FPS'], str(output.resolve())])
        result[spec.slug] = dict(zip(STAGES, (simulation, convert, render, encode)))
    return result, tracked_inputs(root, files)


def inventory(paths) -> dict:
    return {str(p.absolute()): [p.stat().st_size, p.stat().st_mtime_ns] for p in sorted(paths)}


def intact(outputs: dict) -> bool:
    if not isinstance(outputs, dict) or not outputs:
        return False
    try:
        return all(size > 0 and Path(name).is_file()
                   and [Path(name).stat().st_size, Path(name).stat().st_mtime_ns] == [size, mtime]
                   for name, (size, mtime) in outputs.items())
    except (OSError, ValueError, TypeError):
        return False


@dataclasses.dataclass
class Demo:
    spec: object
    signatures: dict
    state_path: Path
    records: dict
    next_stage: int
    reason: str

    @property
    def slug(self):
        return self.spec.slug

    @classmethod
    def plan(cls, spec, signatures, work: Path, force_stage=None):
        path = work / spec.slug / 'build.json'
        try:
            state = json.loads(path.read_text())
            records = state.get('stages', {}) if isinstance(state, dict) and state.get('schema') == SCHEMA else {}
        except (OSError, ValueError):
            records = {}
        if not isinstance(records, dict):
            records = {}
        cutoff = STAGES.index(force_stage) if force_stage else len(STAGES)
        reason = 'no successful build record'
        start = 0
        # A finished movie need not retain every intermediate frame. Work
        # backwards from the requested product to the newest reusable stage.
        for index in reversed(range(len(STAGES))):
            stage = STAGES[index]
            record = records.get(stage, {})
            if not isinstance(record, dict):
                continue
            if index >= cutoff:
                reason = f'{force_stage} forced'
                continue
            if record.get('signature') != signatures[stage]:
                if record:
                    reason = f'{stage} inputs changed'
                continue
            if intact(record.get('outputs', {})):
                start = index + 1
                break
            reason = f'{stage} outputs missing or modified'
        return cls(spec, signatures, path, records, start, reason)

    def invalidate(self):
        for stage in STAGES[self.next_stage:]:
            self.records.pop(stage, None)
        self.save()

    def save(self):
        atomic_json(self.state_path, dict(schema=SCHEMA, stages=self.records))


def collect_outputs(slug: str, stage: str, work: Path, output: Path) -> dict:
    base = work / slug
    if stage == 'simulate':
        manifest = base / 'vtu/manifest.json'
        data = json.loads(manifest.read_text())
        names, times = data['frames'], data['times']
        if not names or len(names) != len(set(names)) or len(names) != len(times):
            raise ValueError(f'{slug}: incomplete simulation manifest')
        if any(Path(name).name != name for name in names):
            raise ValueError(f'{slug}: invalid frame path')
        if not all(math.isfinite(t) for t in times) or any(a > b for a, b in zip(times, times[1:])):
            raise ValueError(f'{slug}: invalid frame times')
        paths = [manifest, *(base / 'vtu' / name for name in names)]
    elif stage in ('convert', 'render'):
        directory, extension = ('ply', 'ply') if stage == 'convert' else ('png', 'png')
        if stage == 'convert':
            count = len(json.loads((base / 'vtu/manifest.json').read_text())['frames'])
        else:
            count = len(list((base / 'ply').glob('frame_*.ply')))
        paths = [base / directory / f'frame_{index:04d}.{extension}' for index in range(count)]
        if count == 0 or set(paths) != set((base / directory).glob(f'frame_*.{extension}')):
            raise ValueError(f'{slug}: incomplete {stage} frames')
    else:
        paths = [output / slug / name for name in ('poster.png', 'movie.webm', 'movie.mp4')]
    outputs = inventory(paths)
    if not intact(outputs):
        raise ValueError(f'{slug}: empty {stage} output')
    return outputs


@dataclasses.dataclass
class Running:
    demo: Demo
    stage: str
    process: subprocess.Popen
    cores: list[int]
    memory: int
    log: Path
    started: float
    handle: object
    peak_memory: int = 0
    cpu_seconds: float = 0.0
    sampled_cpu_seconds: float = 0.0
    last_cpu_sample: float = 0.0
    cpu_used: float = 0.0


def process_cpu_seconds(pid):
    try:
        import psutil
        process = psutil.Process(pid)
        total = 0.0
        for child in [process, *process.children(recursive=True)]:
            try:
                times = child.cpu_times()
                total += times.user + times.system
            except psutil.Error:
                pass
        return total
    except (ImportError, OSError):
        return 0.0
    except Exception:
        return 0.0


def stop_workers(running):
    for job in running:
        if job.process.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(job.process.pid, signal.SIGTERM)
    deadline = time.monotonic() + 5
    for job in running:
        try:
            job.process.wait(timeout=max(0.01, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(job.process.pid, signal.SIGKILL)
            job.process.wait()
        job.handle.close()


def schedule(demos, policy: Policy, work: Path, output: Path, site: Path,
             script: Path, binary: Path | None, *, memory_probe=available_memory,
             cpu_monitor=None, popen=subprocess.Popen, poll_seconds=0.5):
    pending = [demo for demo in demos if demo.next_stage < len(STAGES)]
    ready = [demo.spec for demo in demos if demo.next_stage == len(STAGES)]
    running, failed = [], []
    monitor = cpu_monitor or CpuMonitor()
    # Allow a counter delta before the initial dispatch, without launching
    # idle workers that immediately compete with an already busy host.
    time.sleep(min(0.2, poll_seconds))
    last_dispatch = time.monotonic()
    last_wait_notice = 0.0
    last_progress = time.monotonic()
    try:
        while pending or running:
            for job in list(running):
                code = job.process.poll()
                if code is None:
                    continue
                job.handle.close()
                running.remove(job)
                demo = job.demo
                try:
                    if code:
                        raise RuntimeError(f'worker exited {code}')
                    outputs = collect_outputs(demo.slug, job.stage, work, output)
                    demo.records[job.stage] = dict(signature=demo.signatures[job.stage], outputs=outputs,
                                                  cpus=len(job.cores), peak_memory_bytes=job.peak_memory,
                                                  cpu_seconds=job.cpu_seconds,
                                                  seconds=time.monotonic() - job.started)
                    demo.save()
                    demo.next_stage += 1
                    print(f'✓ {demo.slug}: {job.stage} ({time.monotonic() - job.started:.1f}s)', flush=True)
                    if demo.next_stage == len(STAGES):
                        ready.append(demo.spec)
                    else:
                        pending.append(demo)
                except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
                    failed.append(demo.slug)
                    print(f'FAILED {demo.slug}: {job.stage}: {error}; log: {job.log}', flush=True)
                    print('\n'.join(read_text(job.log).splitlines()[-15:]), flush=True)
            assigned = sum(len(job.cores) for job in running)
            used_cores = {core for job in running for core in job.cores}
            external_busy = max(0, math.ceil(monitor.busy_cores(used_cores)))
            free_cpus = max(0, min(policy.cpus - assigned, len(cpu_ids()) - assigned - external_busy))
            if not running and not free_cpus and time.monotonic() - last_dispatch > 60:
                free_cpus = 1  # Avoid indefinite starvation on a busy host.
            resident = {}
            for job in running:
                resident[job.process.pid] = process_memory(job.process.pid)
                job.peak_memory = max(job.peak_memory, resident[job.process.pid])
                job.memory = max(job.memory, int(job.peak_memory * 1.2))
                now = time.monotonic()
                cpu = process_cpu_seconds(job.process.pid)
                delta = max(0.0, cpu - job.sampled_cpu_seconds)
                job.cpu_seconds += delta
                job.cpu_used = delta / max(.001, now - (job.last_cpu_sample or job.started))
                job.sampled_cpu_seconds, job.last_cpu_sample = cpu, now
            reserved = sum(job.memory for job in running)
            growth = sum(max(0, job.memory - resident[job.process.pid]) for job in running)
            free_memory = min(policy.memory - reserved,
                              memory_probe() - policy.memory_reserve - growth)
            available_cores = [core for core in monitor.idle_order if core not in used_cores]
            for demo in list(pending):
                if len(running) >= policy.jobs or free_cpus < 1:
                    break
                stage = STAGES[demo.next_stage]
                resources = resources_for(demo.slug, stage, work, policy)
                if resources.memory > policy.memory:
                    failed.append(demo.slug)
                    pending.remove(demo)
                    print(f'FAILED {demo.slug}: {stage} needs an estimated {resources.memory / GIB:.1f} GiB; '
                          f'budget is {policy.memory / GIB:.1f} GiB', flush=True)
                    continue
                requests = [resources_for(other.slug, STAGES[other.next_stage], work, policy).cpus
                            for other in pending]
                resources = allocation_for(resources, stage, free_cpus, free_memory, requests)
                if resources.cpus < 1:
                    continue
                if resources.memory > free_memory:
                    continue
                cores = available_cores[:min(resources.cpus, free_cpus)]
                del available_cores[:len(cores)]
                log = work / demo.slug / 'logs' / f'{stage}.log'
                log.parent.mkdir(parents=True, exist_ok=True)
                demo.invalidate()
                command = [sys.executable, str(script), demo.slug, '--worker-stage', stage,
                           '--work-dir', str(work), '--out-dir', str(output), '--site-data', str(site)]
                if binary:
                    command += ['--demo-binary', str(binary)]
                handle = log.open('w')
                try:
                    process = popen(command, env=worker_environment(cores, work / demo.slug / 'scratch', policy.mesh_scale),
                                    stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
                except OSError as error:
                    handle.close()
                    failed.append(demo.slug)
                    pending.remove(demo)
                    print(f'FAILED {demo.slug}: {stage}: {error}', flush=True)
                    continue
                except BaseException:
                    handle.close()
                    raise
                running.append(Running(demo, stage, process, cores, resources.memory, log,
                                       time.monotonic(), handle))
                pending.remove(demo)
                free_cpus -= len(cores)
                free_memory -= resources.memory
                last_dispatch = time.monotonic()
                print(f'+ {demo.slug}: {stage} [{len(cores)} CPUs, {resources.memory / GIB:.1f} GiB; '
                      f'{len(running)} jobs active] log: {log}', flush=True)
            if pending and not running and time.monotonic() - last_wait_notice > 15:
                print(f'Waiting for resources: {free_cpus} CPUs, {max(0, free_memory) / GIB:.1f} GiB available',
                      flush=True)
                last_wait_notice = time.monotonic()
            if running and time.monotonic() - last_progress > 30:
                longest = min(running, key=lambda job: job.started)
                print(f'Active: {len(running)}, queued: {len(pending)}; '
                      f'{sum(job.cpu_used for job in running):.1f} CPUs busy, '
                      f'{sum(len(job.cores) for job in running)}/{policy.cpus} CPUs reserved; '
                      f'longest: {longest.demo.slug}/{longest.stage} '
                      f'{time.monotonic() - longest.started:.0f}s', flush=True)
                last_progress = time.monotonic()
            if pending or running:
                time.sleep(poll_seconds)
    finally:
        stop_workers(running)
    return ready, failed


@contextlib.contextmanager
def build_lock(path: Path):
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'another website demo build is using {path.parent}') from error
        yield


def build_binary(root: Path, work: Path, cargo: list[str], policy: Policy) -> Path:
    log = work / 'cargo-build.log'
    command = [*cargo, 'build', '--release', '--locked', '-p', 'sonium-qa', '--features', 'qa-binaries',
               '--bin', 'qa-website-demos', '--message-format=json']
    # Leave approximately 2 GiB per compiler process, within the same total
    # budget used for demo execution. Cargo and its linker inherit affinity.
    jobs = min(policy.cpus, max(1, min(policy.memory, available_memory()) // (2 * GIB)))
    print(f'+ build shared Rust driver once [{jobs} CPUs]; log: {log}', flush=True)
    env = worker_environment(cpu_ids()[:jobs], work / 'build-scratch')
    env['CARGO_BUILD_JOBS'] = str(jobs)
    bootstrap = (
        "import os,sys; "
        "cores={int(c) for c in os.environ['SONIUM_DEMO_CPU_SET'].split(',')}; "
        "os.sched_setaffinity(0,cores) if hasattr(os,'sched_setaffinity') else None; "
        "os.execvpe(sys.argv[1],sys.argv[1:],os.environ)"
    )
    executable = None
    with log.open('w') as handle:
        process = subprocess.Popen([sys.executable, '-c', bootstrap, *command], cwd=root, env=env, stdout=subprocess.PIPE,
                                   stderr=handle, text=True, start_new_session=True)
        try:
            for line in process.stdout:
                handle.write(line)
                try:
                    message = json.loads(line)
                except ValueError:
                    continue
                if message.get('reason') == 'compiler-artifact' and message.get('target', {}).get('name') == 'qa-website-demos':
                    executable = message.get('executable') or executable
            code = process.wait()
        except BaseException:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise
        finally:
            process.stdout.close()
    if code or not executable:
        raise RuntimeError(f'Rust driver build failed; see {log}\n' + '\n'.join(read_text(log).splitlines()[-15:]))
    return Path(executable).resolve()


def execute(args, specs, root: Path, script: Path, write_site_data):
    work, output, site = (p.resolve() for p in (args.work_dir, args.out_dir, args.site_data))
    cargo = shlex.split(os.environ.get('SONIUM_CARGO') or os.environ.get('CARGO', 'cargo'))
    fingerprints = Fingerprints(work)
    signatures, inputs = stage_signatures(specs, root, work, output, cargo, fingerprints,
                                        mesh_scale=args.mesh_scale)
    policy = Policy.detect(args)
    force = 'simulate' if args.force else args.force_stage
    demos = [Demo.plan(spec, signatures[spec.slug], work, force) for spec in specs]
    print(f'Budget: {policy.cpus}/{cpu_limit()} CPUs, {policy.memory / GIB:.1f} GiB, '
          f'up to {policy.jobs} concurrent stages, {policy.max_threads} CPUs per stage ceiling', flush=True)
    print(f'Mesh: {policy.mesh_scale}× subdivisions per axis; '
          f'~{policy.mesh_scale ** 2}× cells in 2D, ~{policy.mesh_scale ** 3}× in 3D', flush=True)
    for demo in demos:
        if demo.next_stage == len(STAGES):
            print(f'= {demo.slug}: up to date', flush=True)
        else:
            print(f'~ {demo.slug}: {" → ".join(STAGES[demo.next_stage:])} ({demo.reason})', flush=True)
    if args.status:
        return 0
    work.mkdir(parents=True, exist_ok=True)
    with build_lock(work / '.build.lock'), build_lock(root / 'target/website-demo-locks' / (digest(str(output)) + '.lock')):
        fingerprints.save()
        initial_sources = {str(p): fingerprints.file(p) for p in inputs}
        binary = build_binary(root, work, cargo, policy) if any(d.next_stage == 0 for d in demos) else None
        ready, failed = schedule(demos, policy, work, output, site, script, binary)
        if tracked_inputs(root, source_files(root, cargo)) != inputs or any(
                not p.exists() or fingerprints.file(p) != initial_sources[str(p)] for p in inputs):
            for demo in demos:
                demo.records.clear()
                demo.save()
            raise RuntimeError('source inputs changed during the build; rerun to certify fresh outputs')
        if ready:
            write_site_data(site, ready)
        fingerprints.save()
    if failed:
        print('Failed demos: ' + ', '.join(failed), flush=True)
        return 1
    print('website demos done', flush=True)
    return 0
