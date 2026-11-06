"""Negative controls for the actual-engine timestep observation audit."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from audit_leak_tr3_timestep import audit


class TimestepAudit(unittest.TestCase):
    def run_audit(self, mutation):
        retained=Path('crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT/triangle_startup')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            original=retained/'original.json'
            instrumented=root/'instrumented.json';instrumented.write_bytes((retained/'timestep_instrumented.json').read_bytes())
            trace=root/'trace.txt';trace.write_bytes((retained/'timestep.txt').read_bytes())
            # Engine byte identity is separately pinned by the retained observation.
            engine=root/'engine';engine.write_bytes(b'audit-test-engine')
            d=json.loads(instrumented.read_text())
            import hashlib
            d['meta']['exe_sha256']['engine']=hashlib.sha256(engine.read_bytes()).hexdigest()
            instrumented.write_text(json.dumps(d))
            mutation(instrumented,trace)
            with contextlib.redirect_stdout(io.StringIO()):
                return audit(original,instrumented,trace,engine,root/'result.json')
    def test_changed_history_is_rejected(self):
        def change(p,t):
            d=json.loads(p.read_text());d['time'][1]+=1e-6;p.write_text(json.dumps(d))
        with self.assertRaises(ValueError):self.run_audit(change)
    def test_changed_timestep_factor_is_rejected(self):
        def change(p,t):
            rows=t.read_text().splitlines();row=rows[0].split();row[9]='0.9';rows[0]=' '.join(row);t.write_text('\n'.join(rows)+'\n')
        with self.assertRaises(ValueError):self.run_audit(change)
    def test_missing_triangle_is_rejected(self):
        def change(p,t):t.write_text('\n'.join(t.read_text().splitlines()[1:])+'\n')
        with self.assertRaises(ValueError):self.run_audit(change)
    def test_wrong_engine_is_rejected(self):
        def change(p,t):
            d=json.loads(p.read_text());d['meta']['exe_sha256']['engine']='0'*64;p.write_text(json.dumps(d))
        with self.assertRaises(ValueError):self.run_audit(change)


if __name__=='__main__':unittest.main()
