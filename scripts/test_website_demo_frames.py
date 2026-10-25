"""Parallel frames retain color scales, frame indices, and isolated CPU sets."""

import dataclasses
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import website_demos as demos


ROOT = Path(__file__).resolve().parents[1] / 'target/website-frame-tests'
ROOT.mkdir(parents=True, exist_ok=True)
CACHE = ROOT / 'caches'
for directory in ('matplotlib', 'cache/fontconfig'):
    (CACHE / directory).mkdir(parents=True, exist_ok=True)


class FrameTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.work = self.root / 'work'
        scratch = self.root / 'scratch'
        scratch.mkdir()
        environment = patch.dict(os.environ, TMPDIR=str(scratch),
                                 MPLCONFIGDIR=str(CACHE / 'matplotlib'),
                                 XDG_CACHE_HOME=str(CACHE / 'cache'))
        environment.start()
        self.addCleanup(environment.stop)

    def convert(self, spec, frames):
        import numpy as np
        import pyvista as pv
        source = self.work / spec.slug / 'vtu'
        source.mkdir(parents=True)
        for index, values in enumerate(frames):
            if spec.volume_slices:
                mesh = pv.ImageData(dimensions=(3, 3, 3)).cast_to_unstructured_grid()
                mesh.point_data[spec.field_mode] = np.full(mesh.n_points, values, dtype=float)
            else:
                mesh = pv.UnstructuredGrid([3, 0, 1, 2], [5],
                                          [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
                mesh.point_data[spec.field_mode] = np.asarray(values, dtype=float)
            mesh.save(source / f'frame_{index:04d}.vtu')
        manifest = dict(frames=[f'frame_{i:04d}.vtu' for i in range(len(frames))],
                        times=list(map(float, range(len(frames)))))
        (source / 'manifest.json').write_text(json.dumps(manifest))
        with patch.dict(os.environ, SONIUM_DEMO_THREADS='2'):
            output = demos.convert(spec, source, self.work)
        report = json.loads((self.work / spec.slug / 'conversion-report.json').read_text())
        self.assertEqual(report['workers'], min(2, len(os.sched_getaffinity(0))))
        assignments = list(report['worker_affinities'].values())
        self.assertTrue(all(len(cores) == 1 for cores in assignments))
        self.assertEqual(len({cores[0] for cores in assignments}), len(assignments))
        return output, report

    def test_parallel_surface_frames_share_one_global_scale(self):
        import numpy as np
        import pyvista as pv
        frames = [[i + 1., 0., 2 * (i + 1.)] for i in range(8)]
        output, report = self.convert(demos.DEMOS['arch'], frames)
        self.assertEqual(report['scale'], 16.)
        self.assertEqual(len(list(output.glob('frame_*.ply'))), 8)
        actual = pv.read(output / 'frame_0000.ply').point_data['RGB']
        expected = (demos.gallery_colour(np.asarray(frames[0]) / 16.) * 255).astype('uint8')
        np.testing.assert_array_equal(actual, expected)

    def test_parallel_slices_keep_the_movie_rms_reference(self):
        import numpy as np
        import pyvista as pv
        spec = dataclasses.replace(demos.DEMOS['room-wave'], volume_slices=True)
        output, report = self.convert(spec, list(range(1, 8)))
        self.assertEqual(report['scale'], 32.5)
        colours = pv.read(output / 'frame_0000.ply').point_data['RGB']
        expected = (demos.gallery_colour(np.array([.5 + .5 / 32.5])) * 255).astype('uint8')[0]
        np.testing.assert_array_equal(colours, np.tile(expected, (len(colours), 1)))

    def test_render_parts_cover_every_frame_and_overlap_on_disjoint_cpus(self):
        renderer = Path(demos.__file__).with_name('blender_movie_render.py')
        frames = self.root / 'ply'
        frames.mkdir()
        for index in range(6):
            (frames / f'frame_{index:04d}.ply').write_text('input')
        executable = self.root / 'bin/blender'
        executable.parent.mkdir()
        executable.write_text('''#!/usr/bin/env python3
import json,sys,os,time
from pathlib import Path
args=sys.argv[sys.argv.index('--')+1:];spec=json.loads(args[2]);out=Path(args[1])
record=dict(start=time.monotonic(),cores=sorted(os.sched_getaffinity(0)),indices=spec['frame_indices'])
time.sleep(.3)
for index in spec['frame_indices']:
 if str(index)!=os.environ.get('MISSING_FRAME'):(out/f'frame_{index:04d}.png').write_bytes(b'complete PNG')
record['end']=time.monotonic()
(out.parent/f'part-{os.getpid()}.json').write_text(json.dumps(record))
''')
        executable.chmod(0o755)
        output = self.root / 'png'
        env = dict(os.environ, PATH=str(executable.parent) + os.pathsep + os.environ['PATH'])
        command = [sys.executable, str(renderer), '--frames-dir', str(frames), '--out-dir',
                   str(output), '--threads', '2', '--workers', '2']
        subprocess.run(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        parts = [json.loads(p.read_text()) for p in self.root.glob('part-*.json')]
        self.assertEqual(len(parts), 2)
        self.assertLess(max(p['start'] for p in parts), min(p['end'] for p in parts))
        self.assertTrue(set(parts[0]['cores']).isdisjoint(parts[1]['cores']))
        self.assertEqual(sorted(i for p in parts for i in p['indices']), list(range(6)))
        result = subprocess.run(command, env=dict(env, MISSING_FRAME='2'),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.assertNotEqual(result.returncode, 0)


if __name__ == '__main__':
    unittest.main()
