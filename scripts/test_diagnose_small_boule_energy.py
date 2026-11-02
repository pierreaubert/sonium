"""Case labels must survive the kinetic-identity calculation in energy audits."""
import json
from pathlib import Path
import tempfile
import unittest

from diagnose_small_boule_energy import diagnose


class EnergyIdentityLabels(unittest.TestCase):
    def test_case_label_and_kinetic_identity_are_independent(self):
        rows=[]
        for time in [0., .13]:
            rows.append(dict(time=time, internal=[0.], hourglass_physical_work=[0.],
                             kinetic=[0.], rotation=[0.], contact_elastic=0., contact_damping=0.,
                             wall_loss=1. if time else 0., imposed_work=0.,
                             contact_interpolation_work=0., contact_geometric_work=0.,
                             reported_wall_external_work=0., centered_kinetic=[0.], cross_kinetic=[0.],
                             constraint_reaction_work=0., kinetic_staggering_energy=[0.], hourglass=[0.]))
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/"samples.jsonl"
            path.write_text("".join(json.dumps(row)+"\n" for row in rows))
            for case, expected in [("original","INTERF/INT_7/small_boule"),
                                   ("igsti","INTERF/INT_7/igsti/small_boule_igsti")]:
                result=diagnose(path,case)
                self.assertEqual(result["case"],expected)
                self.assertEqual(result["kinetic_epoch_diagnostics"]["kinetic_identity_error"]["maximum_absolute_residual"],0.)
            self.assertEqual(diagnose(path),diagnose(path,"original"))


if __name__ == "__main__":
    unittest.main()
