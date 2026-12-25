"""Evidence-based hand/object association and temporal action segmentation."""
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

def distance_to_mask(xy,mask):
    if not mask.any() or not np.isfinite(xy).all(): return np.nan
    x,y=np.round(xy).astype(int);h,w=mask.shape
    if not (0<=x<w and 0<=y<h): return np.nan
    return float(distance_transform_edt(~mask)[y,x])

def speed(xy,t,window):
    out=np.full(len(t),np.nan)
    for i in range(1,len(t)):
        j=max(0,i-window)
        if np.isfinite(xy[i]).all() and np.isfinite(xy[j]).all():
            out[i]=np.linalg.norm(xy[i]-xy[j])/(t[i]-t[j])
    return out

def infer(masks,rows,hands,tactile,times,cfg):
    specs=cfg["objects"]; target_id=cfg["target_id"]; j=next(i for i,s in enumerate(specs) if s["id"]==target_id)
    obj=pd.DataFrame(rows); hh=pd.DataFrame(hands)
    track=obj[obj.object_id==target_id][["x","y"]].to_numpy()
    hxy=hh[["x","y"]].to_numpy(); tips=hh[["tip_x","tip_y"]].to_numpy()
    window=cfg["interaction"]["motion_window_frames"]
    os=speed(track,times,window);hs=speed(hxy,times,window)
    near_limit=cfg["interaction"]["proximity_px"]; motion=cfg["interaction"]["motion_px_s"]
    output=[];labels=[];was_moving=False;last_contact=False;last_distance=np.nan;release_until=-np.inf
    for i,t in enumerate(times):
        landmarks=hands[i].get("landmarks")
        candidates=np.asarray(landmarks)[[4,8,12,16,20],:2] if landmarks else [tips[i]]
        ds=[]
        for m in masks[i]:
            values=[distance_to_mask(point,m) for point in candidates]
            ds.append(float(np.nanmin(values)) if np.any(np.isfinite(values)) else np.nan)
        near_idx=int(np.nanargmin(ds)) if np.any(np.isfinite(ds)) else None
        d=ds[j]; vis=np.isfinite(d); near=vis and d<=near_limit
        tactile_valid=bool(tactile.valid.iloc[i])
        visual_contact=bool(near and d<=5)
        # Contact supported by tactile only if hand/object association is plausible or previously active.
        if tactile_valid:
            contact=bool(tactile.contact.iloc[i]) and bool(near or (last_contact and not vis)); evidence="tactile+proximity" if vis else ("tactile+prior_association" if last_contact else "tactile_unassociated")
        elif vis:
            contact=visual_contact; evidence="visual_candidate_only"
        else:
            contact=None;evidence="unobserved"
        if contact is True:
            if np.isfinite(os[i]) and os[i]>motion: action="lift_and_move";was_moving=True
            elif not vis or not np.isfinite(os[i]): action="unknown"
            else: action="hold" if was_moving else "grasp"
        elif contact is None: action="unknown"
        else:
            if last_contact: release_until=float(t)+0.6;was_moving=False
            away=vis and np.isfinite(last_distance) and d>last_distance+.1
            approaching=vis and np.isfinite(last_distance) and d<last_distance-.1
            if float(t)<release_until or (labels and labels[-1]=="release" and np.isfinite(hs[i]) and hs[i]>motion):
                action="release"
            elif vis and np.isfinite(hs[i]) and hs[i]>motion and approaching: action="reach"
            elif vis and np.isfinite(hs[i]) and hs[i]>motion and labels and labels[-1]=="reach" and not away: action="reach"
            else: action="idle" if vis else "unknown"
        if contact is not None: last_contact=bool(contact)
        if vis: last_distance=d
        output.append(dict(frame=i,timestamp_s=float(t),associated_object_id=int(specs[near_idx]["id"]) if near_idx is not None and ds[near_idx]<=near_limit else None,
                           target_object_id=target_id,distance_px=float(d) if vis else None,visual_contact_candidate=visual_contact,contact=contact,evidence=evidence,
                           object_speed_px_s=float(os[i]) if np.isfinite(os[i]) else None,hand_speed_px_s=float(hs[i]) if np.isfinite(hs[i]) else None,action=action))
        labels.append(action)
    return output

def events_from_rows(rows,fps,label):
    if not rows: return []
    out=[]; start=0; times=[r["timestamp_s"] for r in rows]
    dt=float(np.median(np.diff(times))) if len(times)>1 else 1/fps
    for i in range(1,len(rows)+1):
        if i==len(rows) or rows[i]["action"]!=rows[start]["action"]:
            out.append({"start":times[start],"end":times[i] if i<len(rows) else times[-1]+dt,"action":rows[start]["action"],"object":label,"frame_start":start,"frame_end_exclusive":i,"source":"rule_based_evidence"})
            start=i
    return out
