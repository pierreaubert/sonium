"""Publishing a regenerated subset must preserve other showcase galleries."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import website_gallery as gallery


ROOT = Path(__file__).resolve().parents[1] / 'target/website-gallery-tests'
ROOT.mkdir(parents=True, exist_ok=True)


def make_gallery(path, label):
    path.mkdir(parents=True, exist_ok=True)
    source = path / 'data.csv'
    source.write_text('x,y\n0,1\n')
    image = path / 'image.svg'
    image.write_text(f'<svg xmlns="http://www.w3.org/2000/svg"><text>{label}</text></svg>')
    (path / 'gallery.json').write_text(json.dumps(dict(width_px=1920, height_px=1080, figures=[dict(
        filename=image.name, kind='svg', source=source.name,
        checksum_fnv1a64=gallery.fnv1a64(image.read_bytes()),
        source_checksum_fnv1a64=gallery.fnv1a64(source.read_bytes()))])))


class GalleryPublicationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(self.directory.cleanup)
        self.work, self.output = Path(self.directory.name) / 'work', Path(self.directory.name) / 'out'
        for name in ('roomsim', 'sim-room/fast-hybrid/small_stereo_2_0', 'pcfan'):
            make_gallery(self.work / name, 'fresh')
        (self.work / 'sim-room-data').mkdir()
        for name in ('port-optim', 'propeller'):
            make_gallery(self.output / name, 'preserved')

    def test_refresh_preserves_other_galleries_and_removes_stale_files_only_in_owned_subtrees(self):
        sentinel = self.output / 'custom-gallery/image.svg'
        sentinel.parent.mkdir()
        sentinel.write_text('custom')
        stale = self.output / 'pcfan/obsolete.png'
        stale.parent.mkdir()
        stale.write_text('old')
        gallery.stage_finalize(self.work, self.output)
        self.assertEqual(sentinel.read_text(), 'custom')
        self.assertFalse(stale.exists())
        for name in ('port-optim', 'propeller'):
            self.assertIn('preserved', (self.output / name / 'image.svg').read_text())

    def test_new_supplemental_galleries_are_validated_and_published(self):
        for name in ('port-optim', 'propeller'):
            make_gallery(self.work / name, 'updated')
        gallery.stage_finalize(self.work, self.output)
        for name in ('port-optim', 'propeller'):
            self.assertIn('updated', (self.output / name / 'image.svg').read_text())

    def test_missing_supplemental_gallery_fails_before_changing_published_outputs(self):
        import shutil
        shutil.rmtree(self.output / 'propeller')
        with self.assertRaisesRegex(ValueError, 'missing propeller'):
            gallery.stage_finalize(self.work, self.output)
        self.assertFalse((self.output / 'roomsim').exists())
        self.assertIn('preserved', (self.output / 'port-optim/image.svg').read_text())

    def test_copy_failure_does_not_remove_published_galleries(self):
        make_gallery(self.output / 'roomsim', 'previous roomsim')
        with patch.object(gallery.shutil, 'copytree', side_effect=OSError('disk full')):
            with self.assertRaisesRegex(OSError, 'disk full'):
                gallery.stage_finalize(self.work, self.output)
        self.assertIn('previous roomsim', (self.output / 'roomsim/image.svg').read_text())
        self.assertIn('preserved', (self.output / 'propeller/image.svg').read_text())


if __name__ == '__main__':
    unittest.main()
