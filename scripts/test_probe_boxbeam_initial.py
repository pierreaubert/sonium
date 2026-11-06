"""Reject incomplete or inconsistent source startup inertia controls."""
import copy
import gzip
import json
from pathlib import Path
import unittest

from probe_boxbeam_initial import inertia_nodes


class BoxbeamInitialSourceTests(unittest.TestCase):
    def setUp(self):
        path=Path(__file__).resolve().parents[1]/"crates/sonium-qa/goldens/miniqa-refined/AMS/boxbeam/initial_source.json.gz"
        data=json.load(gzip.open(path,"rt"));nodes={int(n):v for n,v in data["nodes"].items()}
        self.runtime=dict(source_history_values_unchanged=30438,epochs=[dict(cycle=0,
            physical={n:v["mass"] for n,v in nodes.items()},positions={n:v["position"] for n,v in nodes.items()})])
        self.rows=[[n,v["mass"],v["inertia"]] for n,v in nodes.items()]

    def test_all979_original_nodes_are_retained(self):
        self.assertEqual(len(inertia_nodes(self.runtime,self.rows)),979)

    def test_missing_or_duplicate_node_is_rejected(self):
        with self.assertRaises(ValueError):inertia_nodes(self.runtime,self.rows[:-1])
        self.rows[-1]=self.rows[0][:]
        with self.assertRaises(ValueError):inertia_nodes(self.runtime,self.rows)

    def test_changed_physical_mass_or_nonpositive_inertia_is_rejected(self):
        changed=copy.deepcopy(self.rows);changed[0][1]*=1.01
        with self.assertRaises(ValueError):inertia_nodes(self.runtime,changed)
        self.rows[0][2]=0.
        with self.assertRaises(ValueError):inertia_nodes(self.runtime,self.rows)

    def test_nonfinite_or_noninitial_frame_is_rejected(self):
        self.rows[0][2]=float("nan")
        with self.assertRaises(ValueError):inertia_nodes(self.runtime,self.rows)
        self.rows[0][2]=1.;self.runtime["epochs"][0]["cycle"]=1
        with self.assertRaises(ValueError):inertia_nodes(self.runtime,self.rows)

    def test_full_source_history_proof_cannot_be_omitted(self):
        self.runtime["source_history_values_unchanged"]=0
        with self.assertRaises(ValueError):inertia_nodes(self.runtime,self.rows)


if __name__=="__main__":unittest.main()
