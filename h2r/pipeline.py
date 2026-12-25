"""Orchestration, canonical episode contract, overlays and quality report."""
from __future__ import annotations
from pathlib import Path
from copy import deepcopy
import json, shutil, time
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from .io import read_video,write_video,json_write,table_write
from .vision import run_color,geometry
from .sync import align_tactile
from .interactions import infer,events_from_rows
from .robot import retarget,constraint_benchmark
from .metrics import mask_metrics,binary_scores,action_metrics

def validate_config(cfg):
    ids=[x["id"] for x in cfg["objects"]]
    if not ids or len(ids)!=len(set(ids)) or cfg["target_id"] not in ids: raise ValueError("Object IDs must be unique and target present")
    if cfg["vision"]["max_frames"]<1 or cfg["vision"]["max_width"]<2:raise ValueError("Invalid video limits")
    if cfg["interaction"]["motion_window_frames"]<1:raise ValueError("Invalid motion window")

def overlays(frames,masks,handrows,rows,interactions,tactile):
    colors=[(255,161,70),(107,222,149),(197,150,255)]
    out=[];n_obj=masks.shape[1]
    for i,im in enumerate(frames):
        blend=im.copy()
        for j in range(n_obj):
            m=masks[i,j]
            blend[m]=(.58*blend[m]+.42*np.array(colors[j%len(colors)])).astype(np.uint8)
        canvas=Image.fromarray(blend);d=ImageDraw.Draw(canvas)
        for j in range(n_obj):
            r=rows[i*n_obj+j]; col=colors[j%len(colors)]
            if r["bbox"]:
                x,y,x1,y1=r["bbox"];d.rectangle((x,y,x1,y1),outline=col,width=2);d.text((x,max(0,y-13)),f'{r["label"]} #{r["object_id"]}',fill=col,stroke_width=1,stroke_fill=(20,24,28))
            if np.isfinite(r["point_x"]):
                x,y=r["point_x"],r["point_y"];d.ellipse((x-3,y-3,x+3,y+3),fill=(255,255,255),outline=(0,0,0))
        hand=handrows[i]
        if hand["bbox"]:d.rectangle(hand["bbox"],outline=(70,222,249),width=2)
        if hand.get("landmarks"):
            for xy in hand["landmarks"]:
                x,y=xy[:2];d.ellipse((x-1.5,y-1.5,x+1.5,y+1.5),fill=(70,222,249))
        r=interactions[i]; label=r["action"].replace("_"," ")
        force=tactile.force.iloc[i];f=f"{force:.2f}" if np.isfinite(force) else "missing"
        d.rectangle((0,canvas.height-19,canvas.width,canvas.height),fill=(15,25,32))
        d.text((5,canvas.height-15),f'{r["timestamp_s"]:05.1f}s  {label.upper()}  force {f}',fill=(237,246,248))
        out.append(np.asarray(canvas))
    return out

def run_episode(video,tactile_path,output,cfg,gt_path=None,gt_actions=None,benchmark=False):
    validate_config(cfg);output=Path(output)
    if output.exists() and any(output.iterdir()): raise FileExistsError(f"Output directory not empty: {output}")
    output.mkdir(parents=True,exist_ok=True)
    t0=time.perf_counter()
    frames,times,fps,origin=read_video(video,cfg["vision"]["max_frames"],cfg["vision"]["max_width"])
    if len(frames)<2: raise ValueError("Need at least two frames")
    h,w=frames.shape[1:3]
    if cfg["vision"]["backend"]=="color":
        masks,hands,rows,handrows,points=run_color(frames,times,cfg)
    elif cfg["vision"]["backend"]=="foundation":
        from .models import run_foundation
        masks,hands,rows,handrows,points=run_foundation(frames,times,cfg)
    else: raise ValueError("Unknown vision backend")
    vision_s=time.perf_counter()-t0
    aligned,sync_report=align_tactile(tactile_path,times,cfg["tactile"])
    interactions=infer(masks,rows,handrows,aligned,times,cfg)
    target=next(s["label"] for s in cfg["objects"] if s["id"]==cfg["target_id"])
    events=events_from_rows(interactions,fps,target)
    robot,actions=retarget(handrows,interactions,times,cfg["robot"],(h,w))
    # Quality checks distinguish valid schema, unresolved observation and proxy readiness.
    n=len(times);nobj=len(cfg["objects"])
    gt_metrics=None
    if gt_path:
        truth=np.load(gt_path)
        tm=truth["masks"]
        if tm.shape!=masks.shape or not np.allclose(truth["timestamps"],times,atol=1e-5):
            raise ValueError("Ground truth must match decoded dimensions, frame count and relative PTS")
        gt_metrics=mask_metrics(masks,tm,rows)
        visual_pred=np.array([r["visual_contact_candidate"] for r in interactions])
        valid=np.array([r["contact"] is not None for r in interactions])
        pred=np.array([r["contact"] is True for r in interactions])
        # Unknown predictions count as no positive on full-frame metric, report coverage separately.
        gt_metrics["contact_full_frames"]=binary_scores(pred,truth["contact"])
        gt_metrics["contact_known_frames"]=binary_scores(pred[valid],truth["contact"][valid])
        gt_metrics["contact_coverage"]=float(valid.mean())
        gt_metrics["visual_contact"]=binary_scores(visual_pred,truth["contact"])
        proxy=np.array([[r["x"],r["y"]] for r in handrows]);good=np.isfinite(proxy).all(1)
        errors=np.linalg.norm(proxy[good]-truth["hand_xy"][good],axis=1)
        gt_metrics["hand_proxy_center_rmse_px"]=float(np.sqrt(np.mean(errors**2))) if good.any() else None
        gt_metrics["hand_proxy_pck_10px"]=float(np.sum(errors<=10)/n)
        if gt_actions:
            g=json.loads(Path(gt_actions).read_text())["events"];gt_metrics["action"]=action_metrics(events,g,times)
    ablations={}
    if benchmark and gt_path and cfg["vision"]["backend"]=="color":
        truth=np.load(gt_path)
        alt=deepcopy(cfg);alt["vision"]["redetect_every"]=15
        am,_,ar,_,_=run_color(frames,times,alt)
        ablations["periodic_color_redetection_15_frames"]=mask_metrics(am,truth["masks"],ar)
        ablations["retargeting_stress"]=constraint_benchmark(handrows,interactions,times,cfg["robot"],(h,w))
        ablations["tactile_offset_sweep"]=[]
        for shift in [-.50,-.25,0,.25,.50]:
            sc=deepcopy(cfg["tactile"]);sc["clock_offset_s"]+=shift
            aa,ss=align_tactile(tactile_path,times,sc)
            ii=infer(masks,rows,handrows,aa,times,cfg)
            prediction=[r["contact"] is True for r in ii]
            ablations["tactile_offset_sweep"].append({"offset_error_s":shift,**binary_scores(prediction,truth["contact"]),"valid_fraction":ss["valid_fraction"]})
    report={"schema_version":"1.0","frames":n,"objects":nobj,"frame_rows_expected":n*nobj,"frame_rows_actual":len(rows),"timestamp_strictly_increasing":bool(np.all(np.diff(times)>0)),"hand_visible_fraction":float(np.mean([r["visible"] for r in handrows])),"object_visible_fraction":float(np.mean([r["visible"] for r in rows])),"unknown_action_fraction":float(np.mean([r["action"]=="unknown" for r in interactions])),"robot_proxy_valid_fraction":float(np.mean([r["valid"] for r in robot])),"robot_proxy_limited_frames":int(sum(r["workspace_or_speed_limited"] for r in robot)),"synchronization":sync_report,"ground_truth_metrics":gt_metrics,"ablations":ablations,"vision_runtime_s":round(vision_s,3),"review_required":True,"training_ready":False,"limitations":["Single instance per configured object ID; no standard HOTA/IDF1 reported.","Planar Cartesian proxy; no measured robot state, depth, extrinsics or IK.","Rule-based lift_and_move is image motion, not measured physical lift.","Synthetic metrics validate a controlled fixture only." if cfg["data_origin"]=="synthetic_fixture" else "Real-world accuracy requires independently annotated ground truth."]}
    metadata={"schema_version":"1.0","episode_id":cfg["episode_id"],"task":cfg["task"],"origin":cfg["data_origin"],"video_fps":fps,"decoded_width":w,"decoded_height":h,"frames":n,"source_pts_origin_s":origin,"start_s":float(times[0]),"end_s":events[-1]["end"],"time_base":"seconds relative to first selected video presentation timestamp","image_frame":"decoded RGB, origin top-left, +x right, +y down","robot_frame":cfg["robot"]["frame"],"robot_units":"m; absolute Cartesian target x,y,z and aperture","calibration_status":cfg["robot"]["calibration_status"],"vision_backend":cfg["vision"]["backend"],"annotation_backend":"rule_based_evidence","native_lerobot_exported":False,"objects":cfg["objects"],"target_id":cfg["target_id"],"source_file":Path(video).name,"frame_limit":cfg["vision"]["max_frames"],"possible_truncation":n==cfg["vision"]["max_frames"]}
    (output/"videos").mkdir();write_video(output/"videos/ego_rgb.mp4",frames,fps);write_video(output/"videos/annotated.mp4",overlays(frames,masks,handrows,rows,interactions,aligned),fps)
    (output/"observations/object_masks").mkdir(parents=True)
    for j,s in enumerate(cfg["objects"]):np.savez_compressed(output/f"observations/object_masks/object_{s['id']:03}.npz",mask=masks[:,j],timestamps=times)
    if hands is not None:np.savez_compressed(output/"observations/hand_region_proxy.npz",mask=hands,timestamps=times)
    table_write(output/"observations/object_tracks.parquet",rows);table_write(output/"observations/hand_pose.parquet",handrows)
    aligned.to_csv(output/"observations/tactile.csv",index=False)
    table_write(output/"observations/timestamps.parquet",[{"frame":i,"timestamp_s":float(t),"review_video_time_s":i/fps} for i,t in enumerate(times)])
    json_write(output/"annotations/actions.json",{"episode_id":cfg["episode_id"],"task":cfg["task"],"events":events,"review_required":True})
    json_write(output/"annotations/interactions.json",interactions);json_write(output/"annotations/quality_report.json",report)
    table_write(output/"robot/end_effector_pose.parquet",robot);table_write(output/"robot/actions.parquet",actions)
    json_write(output/"metadata.json",metadata);json_write(output/"config.json",cfg)
    from .report import build_report
    build_report(output,metadata,report,events,interactions,aligned,rows,handrows,robot)
    return report
