import json,tempfile,unittest
from pathlib import Path
import numpy as np
import pandas as pd
from h2r.vision import detect,geometry,PatchTracker,gray
from h2r.sync import align_tactile
from h2r.metrics import binary_scores,action_metrics,mask_metrics
from h2r.interactions import distance_to_mask,events_from_rows
from h2r.robot import retarget,constraint_benchmark
from h2r.pipeline import validate_config
from h2r.validate import validate_episode

ROOT=Path(__file__).resolve().parents[1]
CFG=json.loads((ROOT/"configs/demo.json").read_text())
class CoreTests(unittest.TestCase):
    def test_mask_color_and_geometry(self):
        f=np.zeros((40,40,3),np.uint8);f[12:26,10:24]=[220,85,38]
        m,s=detect(f,CFG["objects"][0]);xy,box,area=geometry(m)
        self.assertEqual(box,[10,12,24,26]);self.assertEqual(area,196);self.assertAlmostEqual(xy[0],16.5)
    def test_mask_loss(self):
        m,s=detect(np.zeros((30,30,3),np.uint8),CFG["objects"][0]);self.assertFalse(m.any());self.assertIsNone(geometry(m)[1])
    def test_patch_translation(self):
        rng=np.random.default_rng(10);f=np.zeros((64,64),np.float32);f[18:42,18:42]=rng.uniform(10,255,(24,24));mask=f>0
        tr=PatchTracker();p=tr.seed(f,mask)
        nxt=np.roll(np.roll(f,3,axis=1),2,axis=0);q,score=tr.step(nxt)
        self.assertIsNotNone(q);np.testing.assert_allclose(q-p,[3,2]);self.assertGreater(score,.99)
    def test_patch_loss(self):
        f=np.random.default_rng(9).random((50,50)).astype(np.float32)*255
        tr=PatchTracker();tr.seed(f,np.ones_like(f,bool));p,_=tr.step(np.zeros_like(f));self.assertIsNone(p)
    def test_sync_gap_and_affine_clock(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"t.csv"; t=np.array([0,.1,.2,.8,.9,1.0]);f=[0,.2,.4,.8,.8,.8]
            pd.DataFrame(dict(timestamp_s=t*1.0002+.137,force=f)).to_csv(p,index=False)
            c=dict(CFG["tactile"],max_gap_s=.15)
            aligned,rep=align_tactile(p,np.array([.05,.15,.5,.85]),c)
            np.testing.assert_allclose(aligned.force[[0,1,3]],[.1,.3,.8]);self.assertTrue(np.isnan(aligned.force[2]));self.assertEqual(rep["missing_frames"],1)
    def test_exact_boundary_sample(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"t.csv";pd.DataFrame(dict(timestamp_s=[0,.8],force=[0,1])).to_csv(p,index=False)
            c=dict(CFG["tactile"],clock_offset_s=0,clock_scale=1)
            a,_=align_tactile(p,np.array([0,.4,.8]),c);self.assertListEqual(a.valid.tolist(),[True,False,True])
    def test_missing_tactile_is_unknown(self):
        a,q=align_tactile(None,np.arange(3),CFG["tactile"]);self.assertFalse(a.valid.any());self.assertTrue(a.contact.isna().all())
    def test_reject_duplicate_sensor_times(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"t.csv";pd.DataFrame(dict(timestamp_s=[0,0],force=[0,1])).to_csv(p,index=False)
            with self.assertRaises(ValueError):align_tactile(p,np.array([0]),CFG["tactile"])
    def test_contact_distance(self):
        m=np.zeros((20,20),bool);m[5:10,5:10]=True
        self.assertEqual(distance_to_mask([7,7],m),0);self.assertEqual(distance_to_mask([12,7],m),3)
        self.assertTrue(np.isnan(distance_to_mask([1,1],np.zeros_like(m))))
    def test_event_partition(self):
        e=events_from_rows([dict(timestamp_s=x,action=a) for x,a in zip([0,.1,.2,.3],["idle","reach","reach","grasp"])],10,"cup")
        self.assertEqual([v["action"] for v in e],["idle","reach","grasp"]);self.assertAlmostEqual(e[-1]["end"],.4)
        self.assertEqual(e[1]["frame_end_exclusive"],3)
    def test_binary_metrics(self):
        q=binary_scores([1,1,0,0],[1,0,1,0]);self.assertEqual(q["f1"],.5)
    def test_temporal_perfect(self):
        es=[{"start":0,"end":1,"action":"reach"},{"start":1,"end":2,"action":"grasp"}]
        q=action_metrics(es,es,np.arange(0,2,.1));self.assertEqual(q["event_f1_iou50"],1)
    def test_constraint_bounds_and_speed(self):
        hands=[dict(frame=i,visible=True,x=x,y=50) for i,x in enumerate([30,500,100])]
        inter=[{"contact":False}]*3;ts=np.array([0,.1,.2]);rows,acts=retarget(hands,inter,ts,CFG["robot"],(192,320))
        arr=np.array([[r["x_m"],r["y_m"],r["z_m"]] for r in rows]);self.assertTrue((arr<=np.array(CFG["robot"]["workspace_max_m"])+1e-8).all())
        self.assertTrue((np.linalg.norm(np.diff(arr,axis=0),axis=1)/.1<=CFG["robot"]["max_speed_m_s"]+1e-8).all())
    def test_invalid_proxy_disabled(self):
        c=dict(CFG["robot"],enabled=False);r,a=retarget([dict(frame=0,visible=True,x=1,y=1)],[{"contact":False}],[0],c,(192,320))
        self.assertFalse(r[0]["valid"]);self.assertTrue(np.isnan(a[0]["target_x_m"]))
    def test_config_ids(self):
        c=dict(CFG,objects=[CFG["objects"][0],CFG["objects"][0]])
        with self.assertRaises(ValueError):validate_config(c)
    def test_delivered_episode_schema(self):
        p=ROOT/"runs/demo/episode_0001"
        if not p.exists():self.skipTest("Run demo first")
        result=validate_episode(p);self.assertTrue(result["passed"],result["errors"])
        q=json.loads((p/"annotations/quality_report.json").read_text())
        self.assertEqual(q["frames"],300);self.assertGreater(q["ground_truth_metrics"]["mask_miou_nonempty_union"],.8)
        self.assertEqual(q["synchronization"]["missing_frames"],6);self.assertFalse(q["training_ready"])
if __name__=="__main__":unittest.main()
