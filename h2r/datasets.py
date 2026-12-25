"""Local dataset clip adapter: caller is responsible for dataset access and licensing."""
import subprocess
from pathlib import Path
from .io import require_ffmpeg,json_write
def extract_clip(video,start,duration,output):
    if start<0 or duration<=0: raise ValueError("Invalid interval")
    require_ffmpeg();output=Path(output)
    if output.exists():raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(["ffmpeg","-v","error","-ss",str(start),"-i",str(video),"-t",str(duration),"-map","0:v:0","-an","-c:v","libx264","-pix_fmt","yuv420p",str(output)],check=True)
    json_write(output.with_suffix(".source.json"),{"source_file":Path(video).name,"source_interval_start_s":start,"requested_duration_s":duration,"clock_note":"Clip video timestamp origin is reset; transform tactile and labels to the same clip-relative time."})
