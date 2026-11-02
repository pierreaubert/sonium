"""Integrity controls for the full-mesh state diagnostic, not solver certification."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from diagnose_type25_hexa_first_state import CASE, ENGINE, STARTER, diagnose


class FirstStateTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.source = Path(self.directory.name)/'source.jsonl'
        self.native = Path(self.directory.name)/'native.jsonl'
        model = json.loads((Path(__file__).resolve().parents[1]/
                            'crates/sonium-qa/decks/type25_original/hexa8/model.json').read_text())
        self.meta = dict(normal_termination=True, original_sha256=STARTER,
                         executables=dict(engine=ENGINE), dt=.0002, end_time=.0002)
        nodes = {n: dict.fromkeys(['X','Y','Z','VX','VY','VZ'], 0.) for n in model['nodes']}
        elements = {str(e['id']): dict.fromkeys(['SX','SY','SZ','SXY','SYZ','SXZ','DENS','BULK','VOL'],0.)
                    for e in model['elements'] if e['kind']=='BRICK'}
        self.references = [dict(time=t,nodes=copy.deepcopy(nodes),elements=copy.deepcopy(elements))
                           for t in [0.,.0002]]
        self.rows = [dict(copy.deepcopy(row),case=CASE,cycle=i,dt=.0002,end=.0002)
                     for i,row in enumerate(self.references)]
        solid = {n for e in model['elements'] if e['kind']=='BRICK' for n in e['nodes']}
        self.free = str(min(solid-set(model['rigid_slave_nodes'])))

    def run_diagnostic(self):
        self.source.write_text(json.dumps(dict(meta=self.meta))+'\n'+
                               ''.join(json.dumps(r)+'\n' for r in self.references))
        self.native.write_text(''.join(json.dumps(r)+'\n' for r in self.rows))
        return diagnose(self.source,self.native)

    def test_complete_mesh_diagnostic_records_first_velocity_difference_without_promotion(self):
        self.rows[1]['nodes'][self.free]['VX']=1e-6
        result=self.run_diagnostic()
        self.assertEqual(result['nodes'],409)
        self.assertEqual(result['bricks'],120)
        self.assertEqual(result['free_nodes'],180)
        self.assertEqual(result['rows'],2)
        self.assertFalse(result['full_case_qualified'])
        self.assertEqual(result['first_exceeding_absolute_error']['free_velocity']['1e-08']['cycle'],1)
        self.assertEqual(result['first_exceeding_absolute_error']['free_position'],{})

    def test_incomplete_native_mesh_is_rejected(self):
        self.rows[1]['nodes'].pop(self.free)
        with self.assertRaisesRegex(ValueError,'coverage'):
            self.run_diagnostic()

    def test_abnormal_source_is_rejected(self):
        self.meta['normal_termination']=False
        with self.assertRaisesRegex(ValueError,'identity or termination'):
            self.run_diagnostic()

    def test_nonfinite_native_state_is_rejected(self):
        self.rows[1]['nodes'][self.free]['VX']=float('nan')
        with self.assertRaisesRegex(ValueError,'Nonfinite'):
            self.run_diagnostic()


if __name__=='__main__':
    unittest.main()
