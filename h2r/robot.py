"""Planar retargeting proxy. No inferred metric depth or robot joint commands."""
import numpy as np
import pandas as pd

def retarget(handrows,interactions,times,cfg,shape):
    h,w=shape
    names=["x_m","y_m","z_m","gripper_m"]
    rows=[]; action=[];prev=None;prev_t=None
    origin=np.array(cfg["origin_m"],float);lower=np.array(cfg["workspace_min_m"],float);upper=np.array(cfg["workspace_max_m"],float)
    if cfg["meters_per_pixel"]<=0 or cfg["max_speed_m_s"]<=0 or np.any(lower>upper): raise ValueError("Invalid robot configuration")
    for hand, inter,t in zip(handrows,interactions,times):
        valid=bool(cfg["enabled"] and hand["visible"] and inter["contact"] is not None and np.isfinite([hand["x"],hand["y"]]).all())
        clipped=False
        if valid:
            target=origin+cfg["meters_per_pixel"]*np.array([hand["x"],h-1-hand["y"],0])
            pos=np.clip(target,lower,upper);clipped=not np.allclose(target,pos)
            if prev is not None:
                step=pos-prev[:3];limit=cfg["max_speed_m_s"]*(t-prev_t)
                if np.linalg.norm(step)>limit:
                    pos=prev[:3]+step/np.linalg.norm(step)*limit;clipped=True
            state=np.r_[pos,cfg["gripper_closed_m"] if inter["contact"] else cfg["gripper_open_m"]]
        else: state=np.full(4,np.nan)
        delta=state[:3]-prev[:3] if valid and prev is not None else np.full(3,np.nan)
        # actions are absolute Cartesian targets, not commands to actual hardware.
        rows.append(dict(frame=hand["frame"],timestamp_s=float(t),valid=valid,workspace_or_speed_limited=clipped,**dict(zip(names,state))))
        action.append(dict(frame=hand["frame"],timestamp_s=float(t),valid=valid,target_x_m=state[0],target_y_m=state[1],target_z_m=state[2],target_gripper_m=state[3],delta_x_m=delta[0],delta_y_m=delta[1],delta_z_m=delta[2],action_type="absolute_cartesian_proxy"))
        prev=state.copy() if valid else None;prev_t=t
    return rows,action

def constraint_benchmark(handrows,interactions,times,cfg,shape):
    """Deterministic stress test: injected hand-position jump tests bounds/speed, not physical grasp."""
    from copy import deepcopy
    hs=deepcopy(handrows);i=len(hs)//2
    hs[i]["x"]+=shape[1]*2
    naive=deepcopy(cfg);naive["workspace_min_m"]=[-1e6]*3;naive["workspace_max_m"]=[1e6]*3;naive["max_speed_m_s"]=1e6
    lower=np.array(cfg["workspace_min_m"]);upper=np.array(cfg["workspace_max_m"])
    results={}
    for k,c in [("naive",naive),("constrained",cfg)]:
        states,_=retarget(hs,interactions,times,c,shape)
        x=np.array([[r["x_m"],r["y_m"],r["z_m"]] for r in states])
        valid=np.isfinite(x).all(axis=1)
        vel=np.linalg.norm(np.diff(x,axis=0),axis=1)/np.diff(times)
        results[k]={"workspace_violation_frames":int(np.sum(valid & ((x<lower-1e-8)|(x>upper+1e-8)).any(axis=1))),"speed_violation_steps":int(np.sum(vel>cfg["max_speed_m_s"]+1e-8)),"max_speed_m_s":float(np.nanmax(vel)) if np.isfinite(vel).any() else None}
    return {"injected_frame":i,"note":"Kinematic stress test with one artificial 2x image-width displacement; no physical grasp simulation.","results":results}
