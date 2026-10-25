"""Build freshness, failure isolation, and CPU/memory admission regressions."""

import contextlib
import dataclasses
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import website_demo_build as build
import website_demos as demos


TEST_ROOT = Path(__file__).resolve().parents[1] / 'target/website-demo-tests'
TEST_ROOT.mkdir(parents=True, exist_ok=True)

WORKER = r'''
import argparse,json,os,time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('slug')
p.add_argument('--worker-stage')
p.add_argument('--work-dir',type=Path)
p.add_argument('--out-dir',type=Path)
p.add_argument('--site-data')
p.add_argument('--demo-binary')
a=p.parse_args()
base=a.work_dir/a.slug
events=a.work_dir/'events';events.mkdir(exist_ok=True)
event=dict(slug=a.slug,stage=a.worker_stage,cpus=os.environ['SONIUM_DEMO_CPU_SET'],
           threads=int(os.environ['RAYON_NUM_THREADS']),time=time.monotonic())
(events/f'{os.getpid()}-start.json').write_text(json.dumps(event))
time.sleep(.08)
if (a.work_dir/f'fail-{a.slug}').exists():
 print('deliberate worker failure',flush=True)
 raise SystemExit(7)
if a.worker_stage=='simulate':
 out=base/'vtu';out.mkdir(parents=True,exist_ok=True)
 (out/'frame_0000.vtu').write_text('computed state')
 (out/'manifest.json').write_text(json.dumps(dict(frames=['frame_0000.vtu'],times=[0.])))
 if (a.work_dir/f'corrupt-{a.slug}').exists():
  (out/'manifest.json').write_text(json.dumps(dict(frames=None,times=[None])))
elif a.worker_stage in ('convert','render'):
 suffix='ply' if a.worker_stage=='convert' else 'png'
 out=base/suffix;out.mkdir(parents=True,exist_ok=True)
 (out/f'frame_0000.{suffix}').write_text('complete frame')
else:
 out=a.out_dir/a.slug;out.mkdir(parents=True,exist_ok=True)
 for name in ('poster.png','movie.mp4','movie.webm'):(out/name).write_text('complete media')
event['time']=time.monotonic()
(events/f'{os.getpid()}-end.json').write_text(json.dumps(event))
'''


class IdleMonitor:
    idle_order = build.cpu_ids()

    def busy_cores(self, reserved):
        return 0


class DemoBuildTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(dir=TEST_ROOT)
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.work, self.output = self.root / 'work', self.root / 'published'
        self.work.mkdir()
        self.script = self.root / 'worker.py'
        self.script.write_text(WORKER)
        self.specs = [demos.DEMOS[name] for name in ('arch', 'crush')]
        self.signatures = {stage: f'{stage}-v1' for stage in build.STAGES}

    def plans(self):
        return [build.Demo.plan(spec, dict(self.signatures), self.work) for spec in self.specs]

    def test_frame_stages_can_use_idle_cpus_beyond_eight_without_starving_small_jobs(self):
        directory = self.work / 'arch/ply'
        directory.mkdir(parents=True)
        for index in range(300):
            (directory / f'frame_{index:04d}.ply').write_text('frame')
        policy = build.Policy(120, 200 * build.GIB, 8, 120, build.GIB)
        resources = build.resources_for('arch', 'render', self.work, policy)
        self.assertEqual(resources.cpus, 120)
        allocation = build.allocation_for(resources, 'render', 120, 200 * build.GIB, [120, 8])
        self.assertEqual(allocation.cpus, 112)
        self.assertEqual(allocation.memory, 112 * build.GIB)

    def test_frame_process_count_shrinks_to_fit_available_ram(self):
        resources = build.Resources(32, int(16.5 * build.GIB))
        allocation = build.allocation_for(resources, 'convert', 32, 2 * build.GIB, [32])
        self.assertEqual(allocation.cpus, 3)
        self.assertEqual(allocation.memory, 2 * build.GIB)

    def test_mesh_catalogue_covers_every_movie_and_resources_scale_by_dimension(self):
        self.assertEqual(set(build.MESH_CONFIGURATIONS), set(demos.DEMOS))
        coarse = build.Policy(120, 200 * build.GIB, 8, 120, build.GIB, mesh_scale=1)
        fine = dataclasses.replace(coarse, mesh_scale=2)
        for slug, configuration in build.MESH_CONFIGURATIONS.items():
            with self.subTest(slug=slug):
                before = build.resources_for(slug, 'simulate', self.work, coarse)
                after = build.resources_for(slug, 'simulate', self.work, fine)
                self.assertEqual(after.memory, before.memory * 2 ** configuration['dimension'])
                self.assertTrue(all(value > 0 for value in configuration['grid']))
        env = build.worker_environment([build.cpu_ids()[0]], self.work / 'fine-scratch', 2)
        self.assertEqual(env['SONIUM_DEMO_MESH_SCALE'], '2')

    def run_jobs(self, plans=None, *, cpus=2, memory=8, jobs=2, popen=subprocess.Popen):
        policy = build.Policy(cpus, memory * build.GIB, jobs, 1, 0)
        with contextlib.redirect_stdout(io.StringIO()):
            return build.schedule(plans or self.plans(), policy, self.work, self.output,
                                  self.root / 'site', self.script, None,
                                  cpu_monitor=IdleMonitor(), memory_probe=lambda: 16 * build.GIB,
                                  popen=popen, poll_seconds=.02)

    def events(self):
        return sorted((json.loads(p.read_text()) for p in (self.work / 'events').glob('*.json')),
                      key=lambda entry: entry['time'])

    def assert_budgets(self, cpu_budget, memory_budget):
        active, peak = {}, 0
        for event in self.events():
            key = event['slug'], event['stage']
            if key in active:
                active.pop(key)
            else:
                active[key] = event
            peak = max(peak, len(active))
            cores = [core for item in active.values() for core in item['cpus'].split(',')]
            self.assertEqual(len(cores), len(set(cores)))
            self.assertLessEqual(len(cores), cpu_budget)
            self.assertTrue(all(item['threads'] == len(item['cpus'].split(',')) for item in active.values()))
            reserved = sum(build.resources_for(slug, stage, self.work,
                           build.Policy(cpu_budget, memory_budget * build.GIB, 2, 1, 0)).memory
                           for slug, stage in active)
            self.assertLessEqual(reserved, memory_budget * build.GIB)
        self.assertFalse(active)
        return peak

    def test_independent_demos_overlap_and_second_build_runs_no_stages(self):
        ready, failed = self.run_jobs()
        self.assertEqual({s.slug for s in ready}, {'arch', 'crush'})
        self.assertFalse(failed)
        self.assertEqual(self.assert_budgets(2, 8), 2)
        self.assertEqual([p.next_stage for p in self.plans()], [4, 4])
        before = len(self.events())
        ready, failed = self.run_jobs()
        self.assertEqual(len(self.events()), before)
        self.assertEqual(len(ready), 2)
        self.assertFalse(failed)

    def test_memory_budget_blocks_overlapping_large_stages(self):
        self.run_jobs(memory=2)
        self.assert_budgets(2, 2)

    def test_job_limit_serializes_even_with_free_cpu_and_memory(self):
        self.run_jobs(jobs=1)
        self.assertEqual(self.assert_budgets(2, 8), 1)

    def test_failed_demo_does_not_prevent_other_demo_finishing(self):
        (self.work / 'fail-arch').touch()
        ready, failed = self.run_jobs()
        self.assertEqual([s.slug for s in ready], ['crush'])
        self.assertEqual(failed, ['arch'])
        self.assertEqual(self.plans()[0].next_stage, 0)
        self.assertEqual(self.plans()[1].next_stage, 4)

    def test_invalid_manifest_does_not_abort_independent_demos(self):
        (self.work / 'corrupt-arch').touch()
        ready, failed = self.run_jobs()
        self.assertEqual([s.slug for s in ready], ['crush'])
        self.assertEqual(failed, ['arch'])

    def test_interrupt_terminates_worker_process_groups_and_leaves_stage_dirty(self):
        processes = []
        def launch(*args, **kwargs):
            if processes:
                raise KeyboardInterrupt
            process = subprocess.Popen(*args, **kwargs)
            processes.append(process)
            return process
        with self.assertRaises(KeyboardInterrupt):
            self.run_jobs(popen=launch)
        self.assertIsNotNone(processes[0].poll())
        self.assertEqual(self.plans()[0].next_stage, 0)

    def test_changed_render_inputs_reuse_simulation_and_conversion(self):
        self.run_jobs()
        signatures = dict(self.signatures, render='new-render', encode='new-encode')
        plan = build.Demo.plan(self.specs[0], signatures, self.work)
        self.assertEqual(plan.next_stage, 2)

    def test_finished_media_survives_cleaned_intermediates(self):
        self.run_jobs()
        import shutil
        for name in ('vtu', 'ply', 'png'):
            shutil.rmtree(self.work / 'arch' / name)
        self.assertEqual(self.plans()[0].next_stage, 4)

    def test_missing_movie_only_reencodes_when_png_frames_remain(self):
        self.run_jobs()
        (self.output / 'arch/movie.mp4').unlink()
        self.assertEqual(self.plans()[0].next_stage, 3)

    def test_corrupt_cache_and_modified_outputs_are_not_fresh(self):
        self.run_jobs()
        (self.output / 'arch/movie.mp4').write_text('truncated')
        self.assertEqual(self.plans()[0].next_stage, 3)
        (self.work / 'arch/build.json').write_text('[]')
        self.assertEqual(self.plans()[0].next_stage, 0)

    def test_forcing_stage_does_not_recompute_earlier_stages(self):
        self.run_jobs()
        plan = build.Demo.plan(self.specs[0], self.signatures, self.work, 'encode')
        self.assertEqual(plan.next_stage, 3)
        plan = build.Demo.plan(self.specs[0], self.signatures, self.work, 'simulate')
        self.assertEqual(plan.next_stage, 0)

    def test_incomplete_frames_cannot_be_recorded_as_success(self):
        self.run_jobs()
        (self.work / 'arch/ply/frame_0001.ply').write_text('second frame')
        with self.assertRaisesRegex(ValueError, 'incomplete render'):
            build.collect_outputs('arch', 'render', self.work, self.output)
        path = self.work / 'arch/vtu/manifest.json'
        path.write_text(json.dumps(dict(frames=['frame_0000.vtu'] * 2, times=[0, 1])))
        with self.assertRaisesRegex(ValueError, 'incomplete simulation'):
            build.collect_outputs('arch', 'simulate', self.work, self.output)

    def test_encoder_failure_keeps_existing_published_media(self):
        png = self.work / 'arch/png'
        png.mkdir(parents=True)
        (png / 'frame_0000.png').write_bytes(b'new poster')
        output = self.output / 'arch'
        output.mkdir(parents=True)
        for name in ('poster.png', 'movie.webm', 'movie.mp4'):
            (output / name).write_bytes(b'previous valid asset')
        def command(args, label):
            if label.startswith('poster'):
                Path(args[-1]).write_bytes(b'new poster')
            elif 'webm' in label:
                Path(args[-1]).write_bytes(b'new webm')
            else:
                raise RuntimeError('encoder failed')
        with patch.object(demos, 'run', command), self.assertRaisesRegex(RuntimeError, 'encoder failed'):
            demos.encode(self.specs[0], png, self.output)
        self.assertTrue(all(p.read_bytes() == b'previous valid asset' for p in output.iterdir()))

    def test_fingerprints_detect_code_and_fps_changes_at_correct_stage(self):
        root = self.root / 'source'
        (root / 'scripts').mkdir(parents=True)
        source = Path(demos.__file__).read_text()
        (root / 'scripts/website_demos.py').write_text(source)
        renderer = root / 'scripts/blender_movie_render.py'
        renderer.write_text('renderer version 1')
        rust = root / 'driver.rs'
        rust.write_text('solver version 1')
        fingerprints = build.Fingerprints(self.work)
        def signatures(mesh_scale=2):
            with patch.object(build, 'source_files', return_value=[rust]), \
                 patch.object(build, 'tool_version', return_value='version'):
                return build.stage_signatures([self.specs[0]], root, self.work, self.output,
                                              ['cargo'], fingerprints, mesh_scale=mesh_scale)[0]['arch']
        original = signatures()
        self.assertTrue(all(signatures(1)[stage] != original[stage] for stage in build.STAGES))
        with patch.dict(os.environ, SONIUM_DEMO_MESH_SCALE='4'):
            self.assertEqual(signatures(2), original)
        renderer.write_text('renderer version 2')
        changed = signatures()
        self.assertEqual(original['simulate'], changed['simulate'])
        self.assertEqual(original['convert'], changed['convert'])
        self.assertNotEqual(original['render'], changed['render'])
        self.assertNotEqual(original['encode'], changed['encode'])
        (root / 'scripts/website_demos.py').write_text(source.replace('FPS = 12', 'FPS = 24'))
        fps = signatures()
        self.assertEqual(changed['render'], fps['render'])
        self.assertNotEqual(changed['encode'], fps['encode'])
        (root / 'scripts/website_demo_frames.py').write_text('updated frame conversion')
        frames = signatures()
        self.assertEqual(fps['simulate'], frames['simulate'])
        self.assertNotEqual(fps['convert'], frames['convert'])
        self.assertNotEqual(fps['render'], frames['render'])
        rust.write_text('solver version 2')
        self.assertTrue(all(fps[stage] != signatures()[stage] for stage in build.STAGES))

    def test_locks_reject_concurrent_builds(self):
        lock = self.work / '.build.lock'
        with build.build_lock(lock), self.assertRaisesRegex(RuntimeError, 'another website demo build'):
            with build.build_lock(lock):
                self.fail('second build acquired the same lock')

    def test_worker_temporaries_and_thread_pools_use_allocated_resources(self):
        scratch = self.work / 'scratch'
        env = build.worker_environment([2, 4], scratch)
        self.assertEqual(env['RAYON_NUM_THREADS'], '2')
        self.assertEqual(env['OMP_NUM_THREADS'], '2')
        self.assertEqual(env['LP_NUM_THREADS'], '2')
        self.assertEqual(Path(env['TMPDIR']), scratch.resolve())

    def test_shared_driver_build_uses_one_budgeted_cargo_invocation_and_reports_executable(self):
        compiler = self.root / 'cargo.py'
        executable = self.root / 'qa-website-demos'
        executable.write_text('test driver')
        compiler.write_text('''import json,os,sys
from pathlib import Path
Path('cargo-invocations.json').write_text(json.dumps(dict(args=sys.argv[1:],
    jobs=os.environ['CARGO_BUILD_JOBS'],affinity=list(os.sched_getaffinity(0))
    if hasattr(os,'sched_getaffinity') else [])))
print(json.dumps(dict(reason='compiler-artifact',target=dict(name='qa-website-demos'),
                     executable=str(Path('qa-website-demos').resolve()))))
''')
        policy = build.Policy(2, 2 * build.GIB, 2, 2, 0)
        with contextlib.redirect_stdout(io.StringIO()):
            actual = build.build_binary(self.root, self.work, [os.sys.executable, str(compiler)], policy)
        self.assertEqual(actual, executable)
        record = json.loads((self.root / 'cargo-invocations.json').read_text())
        self.assertEqual(record['jobs'], '1')
        self.assertEqual(record['args'].count('build'), 1)
        self.assertIn('--locked', record['args'])
        if hasattr(os, 'sched_getaffinity'):
            self.assertEqual(len(record['affinity']), 1)

    def test_busy_host_does_not_consume_configured_budget_when_other_cores_are_idle(self):
        # A 2-core build on a 128-core host can still run when 3 unrelated
        # cores are busy. The budget is a ceiling, not a dedicated CPU set.
        class Monitor(IdleMonitor):
            def busy_cores(self, reserved):
                return 3
        policy = build.Policy(2, 8 * build.GIB, 2, 1, 0)
        with patch.object(build, 'cpu_ids', return_value=list(range(8))), \
             contextlib.redirect_stdout(io.StringIO()):
            ready, failed = build.schedule(self.plans(), policy, self.work, self.output,
                                          self.root / 'site', self.script, None,
                                          cpu_monitor=Monitor(), memory_probe=lambda: 16 * build.GIB,
                                          poll_seconds=.02)
        self.assertFalse(failed)
        self.assertEqual(len(ready), 2)
        self.assertEqual(self.assert_budgets(2, 8), 2)

    def test_status_never_rebuilds_the_website(self):
        with patch.object(build, 'execute', return_value=0), patch.object(demos, 'build_website') as website:
            self.assertEqual(demos.main(['website_demos.py', '--status', '--build-website']), 0)
            website.assert_not_called()

    def test_website_rebuild_only_follows_successful_demo_builds(self):
        with patch.object(build, 'execute', return_value=1), patch.object(demos, 'build_website') as website:
            self.assertEqual(demos.main(['website_demos.py', 'crush', '--build-website']), 1)
            website.assert_not_called()
        with patch.object(build, 'execute', return_value=0), patch.object(demos, 'build_website') as website:
            self.assertEqual(demos.main(['website_demos.py', 'crush', '--build-website']), 0)
            website.assert_called_once()

    @unittest.skipUnless(hasattr(os, 'sched_setaffinity'), 'CPU affinity is supported on Linux')
    def test_worker_affinity_is_applied_before_native_library_imports(self):
        probe = self.root / 'affinity.json'
        (self.root / 'numpy.py').write_text('''import os,json
from pathlib import Path
Path(os.environ['AFFINITY_PROBE']).write_text(json.dumps(sorted(os.sched_getaffinity(0))))
raise SystemExit(0)
''')
        chosen = [build.cpu_ids()[0]]
        env = build.worker_environment(chosen, self.work / 'scratch')
        env.update(PYTHONPATH=str(self.root) + os.pathsep + str(Path(demos.__file__).parent), AFFINITY_PROBE=str(probe))
        subprocess.run([os.sys.executable, '-c',
                        'import website_demos; website_demos.gallery_colour(None)'], env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True)
        self.assertEqual(json.loads(probe.read_text()), chosen)


if __name__ == '__main__':
    unittest.main()
