"""Affine clock correction, bounded interpolation and hysteretic contact."""
import numpy as np
import pandas as pd

def align_tactile(path, times, cfg):
    times=np.asarray(times,float)
    if path is None:
        return pd.DataFrame({"timestamp_s":times,"force":np.nan,"valid":False,"nearest_error_s":np.nan,"contact":pd.array([None]*len(times),dtype="boolean")}),{"provided":False,"valid_fraction":0.0}
    raw=pd.read_csv(path)
    if not {"timestamp_s","force"}<=set(raw): raise ValueError("Tactile CSV requires timestamp_s,force")
    t=raw.timestamp_s.to_numpy(float); f=raw.force.to_numpy(float)
    if len(t)<2 or not np.isfinite(t).all() or not np.isfinite(f).all() or np.any(np.diff(t)<=0):
        raise ValueError("Tactile timestamps must be finite and strictly increasing; force finite")
    if cfg["clock_scale"]<=0 or cfg["max_gap_s"]<=0 or cfg["off_threshold"]>=cfg["on_threshold"] or int(cfg["debounce_frames"])<1:
        raise ValueError("Invalid tactile settings")
    t=(t-cfg["clock_offset_s"])/cfg["clock_scale"]
    idx=np.searchsorted(t,times,side="left"); hi=np.clip(idx,1,len(t)-1);lo=hi-1
    nearest=np.minimum(np.abs(t[lo]-times),np.abs(t[hi]-times))
    exact_idx=np.clip(idx,0,len(t)-1); exact=np.isclose(t[exact_idx],times,atol=1e-8,rtol=0)
    valid=((times>=t[0])&(times<=t[-1])&((t[hi]-t[lo])<=cfg["max_gap_s"]))|exact
    force=np.where(valid,np.interp(times,t,f),np.nan)
    contact=[]; state=False; streak=0
    for v,x in zip(valid,force):
        if not v:
            contact.append(None);streak=0;continue
        transition=x>=cfg["on_threshold"] if not state else x<=cfg["off_threshold"]
        streak=streak+1 if transition else 0
        if streak>=cfg["debounce_frames"]: state=not state;streak=0
        contact.append(state)
    df=pd.DataFrame(dict(timestamp_s=times,force=force,valid=valid,nearest_error_s=np.where(valid,nearest,np.nan),contact=pd.array(contact,dtype="boolean")))
    gaps=np.diff(t)
    result={"provided":True,"raw_samples":len(t),"valid_fraction":float(np.mean(valid)),"missing_frames":int((~valid).sum()),"clock_offset_s":float(cfg["clock_offset_s"]),"clock_scale":float(cfg["clock_scale"]),"sample_gap_median_s":float(np.median(gaps)),"sample_gap_jitter_s":float(np.std(gaps[gaps<cfg["max_gap_s"]])) if np.any(gaps<cfg["max_gap_s"]) else None,"nearest_sample_median_s":float(np.median(nearest[valid])) if valid.any() else None,"nearest_sample_p95_s":float(np.quantile(nearest[valid],.95)) if valid.any() else None,"large_sensor_gaps":int(np.sum(gaps>cfg["max_gap_s"]))}
    return df,result
