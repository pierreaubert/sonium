"""Bounded frame processes; native libraries initialize after CPU assignment."""

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import math
import os
from pathlib import Path
import time


def initialize_worker(core_queue):
    core = core_queue.get()
    if core is not None and hasattr(os, 'sched_setaffinity'):
        os.sched_setaffinity(0, {core})
    for name in ('RAYON_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS',
                 'VTK_SMP_MAX_THREADS', 'TBB_NUM_THREADS', 'LP_NUM_THREADS'):
        os.environ[name] = '1'
    if core is not None:
        os.environ['SONIUM_DEMO_CPU_SET'] = str(core)
    os.environ['SONIUM_DEMO_THREADS'] = '1'


def frame_statistics(task):
    import numpy as np
    import pyvista as pv
    from website_demos import nodal_vorticity_magnitude
    path, field, vorticity, slices = task
    mesh = pv.read(path)
    values = (nodal_vorticity_magnitude(mesh.extract_surface().triangulate())
              if vorticity else np.asarray(mesh.point_data[field], dtype=None if slices else float))
    if not np.isfinite(values).all():
        raise ValueError(f'nonfinite field in {path}')
    return float((values ** 2).mean() ** .5) if slices else float(np.max(values))


def convert_frame(task):
    import numpy as np
    import pyvista as pv
    from website_demos import (_append_rotor, gallery_colour,
                              nodal_vorticity_magnitude, write_ply, ROTOR_OMEGA,
                              ROTOR_RADIUS)
    path, destination, spec, scale, frame_time = task
    started = time.process_time()
    mesh = pv.read(path)
    if spec['volume_slices']:
        center = mesh.center
        parts = [mesh.slice(normal=normal, origin=center).triangulate()
                 for normal in ('x', 'y', 'z')]
        parts = [part for part in parts if part.n_points]
        if not parts:
            raise ValueError(f'no slice geometry in {path}')
        surface = parts[0].merge(parts[1:])
    else:
        surface = mesh.extract_surface().triangulate()
    points = np.asarray(surface.points)
    faces = np.asarray(surface.regular_faces)
    values = (nodal_vorticity_magnitude(surface) if spec['field_mode'] == 'vorticity'
              else np.asarray(surface.point_data[spec['field_mode']], dtype=float))
    colours = (gallery_colour(0.5 + 0.5 * values / scale if
               spec['signed_field'] or spec['volume_slices'] else values / scale) * 255).astype(np.uint8)
    if spec['volume_slices'] and spec['rotor_geometry']:
        centre = np.asarray(center, dtype=float)
        centroids = points[faces].mean(axis=1)
        faces = faces[np.linalg.norm(centroids - centre, axis=1) > ROTOR_RADIUS + .13]
        points, faces, colours = _append_rotor(
            points, faces, colours, centre, ROTOR_OMEGA * frame_time)
    write_ply(Path(destination), points, faces, colours)
    return dict(pid=os.getpid(), cpu_seconds=time.process_time() - started,
                affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else [])


def convert_frames(spec, vtu_dir, work, manifest):
    """Use one-frame workspaces and a movie-wide color scale in two passes."""
    import statistics
    frames = manifest['frames']
    if not frames:
        raise ValueError('no simulation frames')
    cores = sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else [None] * (os.cpu_count() or 1)
    budget = int(os.environ.get('SONIUM_DEMO_THREADS', '1'))
    workers = min(math.ceil(len(frames) / 4), len(cores), budget)
    output = work / spec.slug / 'ply'
    output.mkdir(parents=True, exist_ok=True)
    for stale in output.glob('frame_*.ply'):
        stale.unlink()
    settings = {name: getattr(spec, name) for name in
                ('field_mode', 'signed_field', 'volume_slices', 'rotor_geometry')}
    stats_tasks = [(str(vtu_dir / name), spec.field_mode, spec.field_mode == 'vorticity',
                    spec.volume_slices) for name in frames]
    context = multiprocessing.get_context('spawn')
    queue = context.SimpleQueue()
    for core in cores[:workers]:
        queue.put(core)
    started = time.monotonic()
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=context,
                                 initializer=initialize_worker, initargs=(queue,)) as pool:
            values = list(pool.map(frame_statistics, stats_tasks))
            scale = ((5 * statistics.median(values[5:]) if len(values) > 5 else 1.)
                     if spec.volume_slices else max(values)) or 1.
            tasks = [(str(vtu_dir / name), str(output / f'frame_{index:04d}.ply'),
                      settings, scale, manifest['times'][index]) for index, name in enumerate(frames)]
            reports = list(pool.map(convert_frame, tasks))
    finally:
        queue.close()
    report = dict(workers=workers, frames=len(frames), seconds=time.monotonic() - started,
                  scale=scale, worker_pids=sorted({r['pid'] for r in reports}),
                  worker_affinities={str(r['pid']): r['affinity'] for r in reports},
                  frame_export_cpu_seconds=sum(r['cpu_seconds'] for r in reports))
    (work / spec.slug / 'conversion-report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f'Converted {len(frames)} frames with {workers} processes in {report["seconds"]:.1f}s', flush=True)
    return output
