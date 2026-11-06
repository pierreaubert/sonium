"""Require both complete physical TYPE7 groups and all six original epochs."""
import copy
import gzip
import json
import unittest

from audit_boxbeam_contact import GOLD, controls


class ContactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = json.load(gzip.open(GOLD / "ams_runtime_source.json.gz"))
        for epoch in cls.runtime["epochs"]:
            epoch["positions"] = {int(k): v for k, v in epoch["positions"].items()}
        cls.shell = json.load(gzip.open(GOLD / "shell_runtime_source.json.gz"))
        cls.topology, cls.forces = [[list(map(float,line.split())) for line in gzip.decompress(
            (GOLD / f"contact_runtime/{name}.txt.gz").read_bytes()).decode().splitlines()] for name in ["topology", "forces"]]

    def test_both_groups_and_late_self_contact_are_retained(self):
        result = controls(self.runtime,self.shell,self.topology,self.forces)
        self.assertEqual(sum(len(e["pairs"]) for e in result["epochs"]),92)
        self.assertEqual(sum(p["interface"]==2 for e in result["epochs"] for p in e["pairs"]),26)
        canonical = json.load(gzip.open(GOLD / "contact_runtime_source.json.gz"))
        self.assertEqual(json.loads(json.dumps(result)), {k:canonical[k] for k in ["surfaces","epochs"]})

    def test_missing_faces_pairs_and_changed_defaults_are_rejected(self):
        for kind in ["face", "pair", "flags", "node"]:
            topology=self.topology.copy();forces=self.forces.copy()
            if kind=="face":topology.pop(1)
            elif kind=="pair":forces.pop()
            else:
                index=0 if kind=="flags" else 1
                topology[index]=topology[index].copy();topology[index][6]=-5. if kind=="flags" else 10000.
            with self.subTest(kind=kind),self.assertRaises(ValueError): controls(self.runtime,self.shell,topology,forces)

    def test_duplicate_or_nonfinite_force_controls_are_rejected(self):
        for kind in ["duplicate","nonfinite","gap","unknown_node"]:
            forces=self.forces.copy();forces[0]=forces[0].copy()
            if kind=="duplicate":forces[1]=forces[0]
            elif kind=="nonfinite":forces[0][20]=float("nan")
            elif kind=="gap":forces[0][10]*=2.
            else:forces[0][4]=10000.
            with self.subTest(kind=kind),self.assertRaises(ValueError): controls(self.runtime,self.shell,self.topology,forces)

    def test_inconsistent_or_nonfinite_full_mesh_kinematics_are_rejected(self):
        for field in ["corners","velocity"]:
            shell=copy.deepcopy(self.shell);shell["controls"][0][field][0][0]=float("nan")
            with self.assertRaises(ValueError):controls(self.runtime,shell,self.topology,self.forces)

    def test_unchanged_full_history_proof_is_required(self):
        runtime=dict(self.runtime,source_history_values_unchanged=30437)
        with self.assertRaises(ValueError):controls(runtime,self.shell,self.topology,self.forces)


if __name__ == "__main__":unittest.main()
