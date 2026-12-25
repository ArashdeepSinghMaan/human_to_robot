"""Native SDK adapter, deliberately gated because observations are proxy actions."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .io import read_video
from .validate import validate_episode
def export_lerobot(episode,out,repo_id,allow_proxy=False):
    episode=Path(episode);out=Path(out)
    if not allow_proxy:raise ValueError("This is a proxy demonstration, NOT robot training data; pass --allow-proxy for a local format experiment")
    if out.exists():raise FileExistsError(out)
    report=validate_episode(episode)
    if not report["passed"]:raise ValueError(report["errors"])
    meta=json.loads((episode/"metadata.json").read_text());robot=pd.read_parquet(episode/"robot/actions.parquet")
    if not robot.valid.all():raise ValueError("Invalid proxy frames: resolve missing data through review before native export")
    fps=int(round(meta["video_fps"]))
    if not np.allclose(robot.timestamp_s,np.arange(len(robot))/fps,atol=.001):raise ValueError("Native adapter requires constant integer FPS; resampling not implicit")
    frames,_,_,_=read_video(episode/"videos/ego_rgb.mp4",max_frames=len(robot),max_width=meta["decoded_width"])
    from lerobot.datasets import LeRobotDataset
    names=["x_m","y_m","z_m","gripper_m"]
    features={"observation.images.ego_rgb":{"dtype":"video","shape":tuple(frames.shape[1:]),"names":["height","width","channel"]},"observation.state":{"dtype":"float32","shape":(4,),"names":names},"action":{"dtype":"float32","shape":(4,),"names":names}}
    ds=LeRobotDataset.create(repo_id=repo_id,fps=fps,root=out,robot_type="human_cartesian_proxy_not_robot",features=features,use_videos=True)
    states=pd.read_parquet(episode/"robot/end_effector_pose.parquet")[names].to_numpy(np.float32)
    acts=robot[["target_x_m","target_y_m","target_z_m","target_gripper_m"]].to_numpy(np.float32)
    for im,s,a in zip(frames,states,acts):ds.add_frame({"observation.images.ego_rgb":im,"observation.state":s,"action":a,"task":meta["task"]})
    ds.save_episode();ds.finalize()
    # SDK roundtrip (local, no upload).
    check=LeRobotDataset(repo_id=repo_id,root=out)
    if len(check)!=len(frames):raise RuntimeError("LeRobot readback length differs")
    (out/"PROXY_ONLY.txt").write_text("Synthetic or human planar targets; no measured robot joints. Not validated for robot training or execution.\n")
