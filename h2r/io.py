"""Video I/O (presentation timestamps, not frame-index assumptions)."""
from __future__ import annotations
import json, subprocess
from fractions import Fraction
from pathlib import Path
import numpy as np
import pandas as pd

def require_ffmpeg():
    import shutil
    for cmd in ("ffmpeg", "ffprobe"):
        if not shutil.which(cmd):
            raise RuntimeError(f"{cmd} is required on PATH")

def probe_video(path):
    require_ffmpeg()
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0",
           "-show_streams", "-show_frames", "-show_entries",
           "stream=width,height,avg_frame_rate:frame=best_effort_timestamp_time", "-of", "json", str(path)]
    raw=json.loads(subprocess.check_output(cmd))
    if not raw.get("streams"): raise ValueError("No video stream")
    stream=raw["streams"][0]
    fps=float(Fraction(stream["avg_frame_rate"]))
    if fps<=0: raise ValueError("Invalid frame rate")
    times=np.array([float(f["best_effort_timestamp_time"]) for f in raw["frames"]],dtype=float)
    if not len(times) or not np.all(np.isfinite(times)) or np.any(np.diff(times)<=0):
        raise ValueError("Video needs finite, strictly increasing PTS")
    return int(stream["width"]),int(stream["height"]),fps,times

def read_video(path, max_frames=600, max_width=640):
    w,h,fps,times=probe_video(path)
    times=times[:max_frames]
    scale=min(1,max_width/w); ow=int(w*scale)//2*2; oh=int(h*scale)//2*2
    if min(ow,oh)<2: raise ValueError("Input too small")
    cmd=["ffmpeg","-v","error","-i",str(path),"-map","0:v:0","-an","-vf",f"scale={ow}:{oh}","-vsync","0","-frames:v",str(max_frames),"-f","rawvideo","-pix_fmt","rgb24","pipe:1"]
    data=subprocess.check_output(cmd)
    frames=np.frombuffer(data,dtype=np.uint8).reshape(-1,oh,ow,3)
    if len(frames)!=len(times): raise ValueError(f"Decoded {len(frames)} frames for {len(times)} PTS")
    return frames, times-times[0], fps, float(times[0])

def write_video(path, frames, fps):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    frames=np.asarray(frames,dtype=np.uint8)
    _,h,w,c=frames.shape
    if c!=3 or w%2 or h%2: raise ValueError("RGB frames with even dimensions required")
    cmd=["ffmpeg","-y","-v","error","-f","rawvideo","-pix_fmt","rgb24","-s",f"{w}x{h}","-r",str(fps),"-i","pipe:0","-an","-c:v","libx264","-crf","17","-pix_fmt","yuv420p","-movflags","+faststart",str(path)]
    subprocess.run(cmd,input=frames.tobytes(),check=True)

def json_write(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")

def table_write(path, rows):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_parquet(path,index=False)

def load_config(path):
    return json.loads(Path(path).read_text())
