"""Negative controls for the retained original TR3 startup observation audit."""
import json
from pathlib import Path
import tempfile
import unittest

from audit_leak_triangle_startup import audit

DATA=Path(__file__).resolve().parents[1]/'crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT/triangle_startup'


class StartupIntegrity(unittest.TestCase):
    def run_mutation(self,kind):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            a=json.loads((DATA/'original.json').read_text());b=json.loads((DATA/'instrumented.json').read_text())
            rows=(DATA/'trace.txt').read_text().splitlines()
            if kind=='history':next(iter(b['channels'].values()))['values'][0]+=1e-12
            elif kind=='engine':a['meta']['exe_sha256']['engine']='0'*64
            elif kind=='missing':rows.pop()
            elif kind=='mode':
                values=rows[0].split();values[4]='1';rows[0]=' '.join(values)
            for name,data in [('original.json',a),('instrumented.json',b)]:
                (root/name).write_text(json.dumps(data))
            (root/'trace.txt').write_text('\n'.join(rows)+'\n')
            with self.assertRaises(ValueError):audit(root/'original.json',root/'instrumented.json',root/'trace.txt',root/'result.json')

    def test_rejects_any_changed_history_value(self):self.run_mutation('history')
    def test_rejects_changed_original_engine(self):self.run_mutation('engine')
    def test_rejects_incomplete_triangle_coverage(self):self.run_mutation('missing')
    def test_rejects_wrong_runtime_formulation(self):self.run_mutation('mode')


if __name__=='__main__':unittest.main()
