"""Standalone, offline episode explorer: video, actual timeline and measured metrics."""
import json,base64
from pathlib import Path
import numpy as np

def build_report(output,meta,quality,events,interactions,tactile,tracks,hands,robot):
    target=meta["target_id"]
    target_rows=[r for r in tracks if r["object_id"]==target]
    def finite(x): return float(x) if x is not None and np.isfinite(x) else None
    data={"meta":meta,"quality":quality,"events":events,"frames":[{"t":r["timestamp_s"],"action":r["action"],"contact":r["contact"],"evidence":r["evidence"],"force":finite(tactile.force.iloc[i]),"object":[finite(target_rows[i]["x"]),finite(target_rows[i]["y"])],"point":[finite(target_rows[i]["point_x"]),finite(target_rows[i]["point_y"])],"hand":[finite(hands[i]["x"]),finite(hands[i]["y"])],"robot":[finite(robot[i]["x_m"]),finite(robot[i]["y_m"]),finite(robot[i]["z_m"]),finite(robot[i]["gripper_m"])]} for i,r in enumerate(interactions)]}
    s=json.dumps(data,allow_nan=False).replace("<","\\u003c")
    video=base64.b64encode((output/"videos/annotated.mp4").read_bytes()).decode()
    template=Path(__file__).with_name("report_template.html").read_text()
    (output/"review.html").write_text(template.replace("__DATA__",s).replace("__VIDEO__",video))
