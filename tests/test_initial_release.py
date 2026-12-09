"""Standalone synthetic end-to-end checks; no historical assets required."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from fret_reporter_optimization import Site, Fluorophores, Objectives, evaluate

ROOT=Path(__file__).resolve().parents[1]
class InitialReleaseTests(unittest.TestCase):
    def test_geometry_placement(self):
        sites=[Site("a","left",True,True),Site("b","right",True,True)]
        native=np.array([[[0.,0.,0.],[5.,0.,0.]],[[0.,0.,0.],[8.,0.,0.]]])
        motion=np.array([native,native])
        result=evaluate(sites,native,[10.,20.],motion,[10.,20.],np.ones((2,2)),Fluorophores((5.5,6.5),(0.,.15)),Objectives((20.,),rank_offset_nm=.15))
        self.assertTrue(bool(result.meets_targets[0]))
        self.assertEqual(result.pairs.tolist(),[[0,1]])
    def test_inverse_design_cli_and_corrupt_input(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            def write(name,obj):
                p=root/name
                p.write_text(json.dumps(obj))
                return p
            def pin(p):
                return {"path":p.name,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()}
            g=root/"geometry.npz"
            np.savez(g,off_nm=np.array([[8.],[8.2]]),on_nm=np.array([[5.],[5.1]]),nominal_mask=np.array([True,False]))
            pairs=write("pairs.json",[{"id":"synthetic_pair","donor":{"terminus":"3prime","sequence":"ACGT","address":[0,0],"staple":"a"},"acceptor":{"terminus":"5prime","sequence":"TGCA","address":[1,0],"staple":"b"}}])
            preserve=["sequence","backbone","mechanical_connections"]
            req=write("request.json",{"version":1,"function":"fret_motion_reporter","output":"increase","minimum_delta_e":.15,"uncertainty":{"minimum_delta_e":.10,"per_dye_offset_nm":.15,"radius_half_width_nm":.2},"permitted_modification":"terminal_dye_conjugates","preserve":preserve,"state_changes":["synthetic"],"permitted_chemistries":["synthetic"]})
            catalog=write("catalog.json",{"chemistries":{"synthetic":{"radius_nm":6.,"donor_suffix":"[synthetic donor]","acceptor_prefix":"[synthetic acceptor]"}},"modules":[{"id":"synthetic_module","name":"Synthetic demonstration","state_change":["synthetic"],"evidence":"SYNTHETIC_ONLY","preserves":preserve,"geometry":pin(g),"pairs":pin(pairs),"chemistries":["synthetic"]},{"id":"missing","name":"Missing geometry control","state_change":["synthetic"],"evidence":"MISSING","preserves":preserve}]})
            args=[sys.executable,str(ROOT/"functional_inverse_design.py"),str(req),str(catalog)]
            run=subprocess.run(args,capture_output=True,text=True,check=True)
            result=json.loads(run.stdout)
            self.assertEqual(result["selected_new_design"]["module"],"synthetic_module")
            self.assertEqual({x["id"]:x["status"] for x in result["ranked_modules"]}["missing"],"BLOCKED_EVIDENCE")
            g.write_bytes(g.read_bytes()+b"changed")
            run=subprocess.run(args,capture_output=True,text=True)
            self.assertNotEqual(run.returncode,0)
            self.assertIn("Evidence hash mismatch",run.stderr)
