"""Command-line pipeline entrypoints."""
import argparse,json
from pathlib import Path
from .io import load_config
from .pipeline import run_episode
from .synthetic import generate
def main(argv=None):
    p=argparse.ArgumentParser(prog="h2r")
    sub=p.add_subparsers(dest="cmd",required=True)
    a=sub.add_parser("demo",help="Generate fixture and run complete pipeline")
    a.add_argument("--root",default="runs/demo");a.add_argument("--config",default="configs/demo.json");a.add_argument("--no-benchmark",action="store_true")
    a=sub.add_parser("run",help="Process a real or synthetic video")
    a.add_argument("--video",required=True);a.add_argument("--config",required=True);a.add_argument("--tactile");a.add_argument("--output",required=True);a.add_argument("--ground-truth");a.add_argument("--gt-actions");a.add_argument("--benchmark",action="store_true")
    a=sub.add_parser("validate");a.add_argument("episode")
    a=sub.add_parser("vlm");a.add_argument("episode");a.add_argument("--model",default="Qwen/Qwen2.5-VL-3B-Instruct");a.add_argument("--device",default="cuda")
    a=sub.add_parser("export-lerobot");a.add_argument("episode");a.add_argument("--output",required=True);a.add_argument("--repo-id",default="local/h2r-proxy");a.add_argument("--allow-proxy",action="store_true")
    a=sub.add_parser("extract-clip",help="Extract a local licensed dataset clip, no download")
    a.add_argument("--video",required=True);a.add_argument("--start",type=float,required=True);a.add_argument("--duration",type=float,required=True);a.add_argument("--output",required=True)
    args=p.parse_args(argv)
    if args.cmd=="demo":
        root=Path(args.root); source=generate(root/"source");cfg=load_config(args.config)
        q=run_episode(source/"ego_rgb.mp4",source/"tactile.csv",root/cfg["episode_id"],cfg,source/"ground_truth.npz",source/"ground_truth_actions.json",not args.no_benchmark);print(json.dumps(q,indent=2))
    elif args.cmd=="run":
        q=run_episode(args.video,args.tactile,args.output,load_config(args.config),args.ground_truth,args.gt_actions,args.benchmark);print(json.dumps(q,indent=2))
    elif args.cmd=="validate":
        from .validate import validate_episode
        result=validate_episode(args.episode); print(json.dumps(result,indent=2));return 0 if result["passed"] else 1
    elif args.cmd=="vlm":
        from .models import annotate_vlm
        annotate_vlm(args.episode,args.model,args.device)
    elif args.cmd=="export-lerobot":
        from .export import export_lerobot
        export_lerobot(args.episode,args.output,args.repo_id,args.allow_proxy)
    else:
        from .datasets import extract_clip
        extract_clip(args.video,args.start,args.duration,args.output)
    return 0
if __name__=="__main__":raise SystemExit(main())
