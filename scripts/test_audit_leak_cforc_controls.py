"""Negative controls for original ordinary-shell dispatch and state admission."""
import contextlib
import gzip
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from audit_leak_cforc_controls import audit


class CforcAudit(unittest.TestCase):
    def run_audit(self,mutation):
        retained=Path('crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);engine=root/'engine';engine.write_bytes(b'quad-audit-test-engine')
            source=json.loads((retained/'quad_startup/instrumented.json').read_text())
            source['meta']['exe_sha256']['engine']=hashlib.sha256(engine.read_bytes()).hexdigest()
            instrumented=root/'instrumented.json';instrumented.write_text(json.dumps(source))
            trace=root/'trace.txt';trace.write_bytes(gzip.decompress((retained/'quad_startup/trace.txt.gz').read_bytes()))
            mutation(instrumented,trace)
            with contextlib.redirect_stdout(io.StringIO()):
                return audit(retained/'triangle_startup/original.json',instrumented,trace,engine,root/'result.json')
    def test_changed_formulation_is_rejected(self):
        def mutation(p,t):
            rows=t.read_text().splitlines();r=rows[0].split();r[4]='11';rows[0]=' '.join(r);t.write_text('\n'.join(rows)+'\n')
        with self.assertRaises(ValueError):self.run_audit(mutation)
    def test_missing_element_is_rejected(self):
        def mutation(p,t):t.write_text('\n'.join(t.read_text().splitlines()[1:])+'\n')
        with self.assertRaises(ValueError):self.run_audit(mutation)
    def test_changed_history_is_rejected(self):
        def mutation(p,t):
            d=json.loads(p.read_text());d['time'][1]+=1e-6;p.write_text(json.dumps(d))
        with self.assertRaises(ValueError):self.run_audit(mutation)
    def test_changed_engine_is_rejected(self):
        def mutation(p,t):
            d=json.loads(p.read_text());d['meta']['exe_sha256']['engine']='0'*64;p.write_text(json.dumps(d))
        with self.assertRaises(ValueError):self.run_audit(mutation)


if __name__=='__main__':unittest.main()
