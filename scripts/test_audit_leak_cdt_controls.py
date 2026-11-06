"""Negative controls for selected original CDT3 timestep/stiffness observations."""
import contextlib
import gzip
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from audit_leak_cdt_controls import audit


class CdtAudit(unittest.TestCase):
    def run_audit(self,mutation):
        retained=Path('crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);engine=root/'engine';engine.write_bytes(b'cdt-audit-test-engine')
            d=json.loads((retained/'quad_startup/cdt_instrumented.json').read_text());d['meta']['exe_sha256']['engine']=hashlib.sha256(engine.read_bytes()).hexdigest()
            instrumented=root/'instrumented.json';instrumented.write_text(json.dumps(d))
            trace=root/'trace.txt';trace.write_bytes(gzip.decompress((retained/'quad_startup/cdt_trace.txt.gz').read_bytes()))
            mutation(instrumented,trace)
            with contextlib.redirect_stdout(io.StringIO()):
                return audit(retained/'triangle_startup/original.json',instrumented,trace,engine,root/'result.json')
    def test_changed_returned_timestep_is_rejected(self):
        def mutation(p,t):
            rows=t.read_text().splitlines()
            for i,line in enumerate(rows):
                r=line.split()
                if float(r[0])==1:
                    r[22]=str(float(r[22])*1.1);rows[i]=' '.join(r);break
            t.write_text('\n'.join(rows)+'\n')
        with self.assertRaises(ValueError):self.run_audit(mutation)
    def test_changed_factor_is_rejected(self):
        def mutation(p,t):
            rows=t.read_text().splitlines();r=rows[0].split();r[9]='.9';rows[0]=' '.join(r);t.write_text('\n'.join(rows)+'\n')
        with self.assertRaises(ValueError):self.run_audit(mutation)
    def test_missing_record_is_rejected(self):
        def mutation(p,t):t.write_text('\n'.join(t.read_text().splitlines()[1:])+'\n')
        with self.assertRaises(ValueError):self.run_audit(mutation)
    def test_changed_history_is_rejected(self):
        def mutation(p,t):
            d=json.loads(p.read_text());d['time'][1]+=1e-6;p.write_text(json.dumps(d))
        with self.assertRaises(ValueError):self.run_audit(mutation)
    def test_wrong_engine_is_rejected(self):
        def mutation(p,t):
            d=json.loads(p.read_text());d['meta']['exe_sha256']['engine']='0'*64;p.write_text(json.dumps(d))
        with self.assertRaises(ValueError):self.run_audit(mutation)


if __name__=='__main__':unittest.main()
