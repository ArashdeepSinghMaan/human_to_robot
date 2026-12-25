"""Independent validation of saved, canonical episode arrays and timeline."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .io import probe_video
def validate_episode(path):
    p=Path(path); errors=[]
    try:
        meta=json.loads((p/"metadata.json").read_text());n=meta["frames"];ids={o["id"] for o in meta["objects"]}
        timestamps=pd.read_parquet(p/"observations/timestamps.parquet")
        t=timestamps.timestamp_s.to_numpy()
        if len(t)!=n or not np.isfinite(t).all() or np.any(np.diff(t)<=0):errors.append("invalid timestamps")
        for name in ["observations/hand_pose.parquet","observations/tactile.csv","robot/actions.parquet","robot/end_effector_pose.parquet"]:
            x=pd.read_csv(p/name) if name.endswith(".csv") else pd.read_parquet(p/name)
            if len(x)!=n or not np.allclose(x.timestamp_s,t):errors.append("misaligned "+name)
        tracks=pd.read_parquet(p/"observations/object_tracks.parquet")
        if len(tracks)!=n*len(ids) or set(tracks.object_id)!=ids or tracks.duplicated(["frame","object_id"]).any():errors.append("invalid track keys")
        for oid in ids:
            r=tracks[tracks.object_id==oid].sort_values("frame")
            if len(r)!=n or not np.array_equal(r.frame,np.arange(n)) or not np.allclose(r.timestamp_s,t):errors.append(f"object {oid}: track alignment")
            a=np.load(p/f"observations/object_masks/object_{oid:03}.npz")
            if a["mask"].shape!=(n,meta["decoded_height"],meta["decoded_width"]) or not np.allclose(a["timestamps"],t):errors.append(f"object {oid}: mask alignment")
            elif not np.array_equal(a["mask"].any(axis=(1,2)),r.visible.to_numpy()):errors.append(f"object {oid}: visibility disagrees with mask")
        e=json.loads((p/"annotations/actions.json").read_text())["events"];r=json.loads((p/"annotations/interactions.json").read_text())
        if len(r)!=n or not np.allclose([x["timestamp_s"] for x in r],t):errors.append("interaction alignment")
        if not e or e[0]["frame_start"]!=0 or e[-1]["frame_end_exclusive"]!=n or any(a["end"]<=a["start"] for a in e) or any(a["frame_end_exclusive"]!=b["frame_start"] or not np.isclose(a["end"],b["start"]) for a,b in zip(e,e[1:])):errors.append("action timeline discontinuity")
        robot=pd.read_parquet(p/"robot/actions.parquet")
        columns=["target_x_m","target_y_m","target_z_m","target_gripper_m"]
        if not np.isfinite(robot.loc[robot.valid,columns].to_numpy()).all():errors.append("nonfinite valid robot actions")
        if not robot.loc[~robot.valid,columns].isna().all().all():errors.append("invalid actions must be missing")
        for v in ["ego_rgb.mp4","annotated.mp4"]:
            w,h,fps,vt=probe_video(p/"videos"/v)
            if len(vt)!=n or (w,h)!=(meta["decoded_width"],meta["decoded_height"]):errors.append("video frame mismatch "+v)
    except Exception as e:errors.append(f"{type(e).__name__}: {e}")
    return {"passed":not errors,"errors":errors,"scope":"canonical schema and synchronization; not physical robot readiness"}
