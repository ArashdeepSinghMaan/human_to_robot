"""Optional GPU adapters; imports are lazy and no checkpoints are bundled.
Foundation path: DINO boxes -> SAM2 per-window propagation -> CoTracker -> MediaPipe.
Track IDs are configured target class IDs; for multiple same-class objects add MOT association.
"""
from pathlib import Path
import gc,json,tempfile
import numpy as np
from PIL import Image
from .vision import geometry
from .io import json_write,read_video

def _release():
    import torch
    gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()

def grounding_boxes(frames,specs,indices,settings):
    import torch
    from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection
    from inspect import signature
    device=settings.get("device","cuda")
    mid=settings.get("dino_model","IDEA-Research/grounding-dino-tiny")
    processor=AutoProcessor.from_pretrained(mid);model=AutoModelForZeroShotObjectDetection.from_pretrained(mid).to(device).eval()
    result={}
    # Individual prompt passes remove ambiguous label-to-ID matching.
    for i in indices:
        im=Image.fromarray(frames[i]);result[i]={}
        for s in specs:
            inp=processor(images=im,text=s["label"].strip(".")+".",return_tensors="pt").to(device)
            with torch.inference_mode():out=model(**inp)
            fn=processor.post_process_grounded_object_detection
            kwargs={"text_threshold":settings.get("text_threshold",.25),"target_sizes":[(im.height,im.width)]}
            kwargs["threshold" if "threshold" in signature(fn).parameters else "box_threshold"]=settings.get("box_threshold",.35)
            if "input_ids" in signature(fn).parameters:kwargs["input_ids"]=inp.input_ids
            res=fn(out,**kwargs)[0]
            if len(res["scores"]):
                j=int(res["scores"].argmax().item());result[i][s["id"]]=(res["boxes"][j].detach().cpu().numpy(),float(res["scores"][j].item()))
    del model,processor;_release()
    return result

def sam2_masks(frames,specs,boxes,settings):
    import torch
    from sam2.build_sam import build_sam2_video_predictor
    n,h,w,_=frames.shape
    predictor=build_sam2_video_predictor(settings["sam2_config"],settings["sam2_checkpoint"],device=settings.get("device","cuda"))
    masks=np.zeros((n,len(specs),h,w),bool);score=np.full((n,len(specs)),np.nan)
    lookup={s["id"]:j for j,s in enumerate(specs)}
    starts=sorted(boxes)
    # Each redetection checkpoint starts a bounded propagation window.
    # If DINO misses an object, it is unobserved in that window, not fabricated.
    for k,start in enumerate(starts):
        end=starts[k+1] if k+1<len(starts) else n
        if not boxes[start]:continue
        with tempfile.TemporaryDirectory() as folder:
            for j,i in enumerate(range(start,end)):Image.fromarray(frames[i]).save(Path(folder)/f"{j:06d}.jpg",quality=95)
            with torch.inference_mode():
                state=predictor.init_state(video_path=folder,offload_video_to_cpu=True,offload_state_to_cpu=True)
                for oid,(box,conf) in boxes[start].items():
                    predictor.add_new_points_or_box(inference_state=state,frame_idx=0,obj_id=oid,box=box.astype(np.float32))
                    score[start,lookup[oid]]=conf
                for idx,ids,logits in predictor.propagate_in_video(state):
                    if start+idx>=end:break
                    for j,oid in enumerate(ids):masks[start+idx,lookup[oid]]=logits[j].detach().cpu().numpy().reshape(h,w)>0
                predictor.reset_state(state)
                del state
        _release()
    del predictor;_release()
    return masks,score

def cotracker_points(frames,masks,settings):
    import torch
    device=settings.get("device","cuda"); n,k=masks.shape[:2];points=np.full((n,k,2),np.nan);confidence=np.full((n,k),np.nan)
    # Run per bounded clip to control GPU use. Queries start at first visible centroid.
    model=torch.hub.load("facebookresearch/co-tracker","cotracker3_offline",trust_repo=True).to(device).eval()
    chunk=int(settings.get("cotracker_chunk",80))
    for start in range(0,n,chunk):
        end=min(n,start+chunk);queries=[];js=[]
        for j in range(k):
            visible=np.flatnonzero(masks[start:end,j].any(axis=(1,2)))
            if len(visible):
                v=int(visible[0]);mask=masks[start+v,j];xy=np.array(geometry(mask)[0]); ys,xs=np.nonzero(mask); coords=np.c_[xs,ys]
                point=coords[np.argmin(np.sum((coords-xy)**2,axis=1))]
                queries.append([v,*point.tolist()]);js.append(j)
        if not queries:continue
        video=torch.from_numpy(frames[start:end].copy()).permute(0,3,1,2)[None].float().to(device)
        q=torch.tensor(queries,dtype=torch.float32,device=device)[None]
        with torch.inference_mode():tracks,vis=model(video,queries=q)
        tracks=tracks[0].detach().cpu().numpy();vis=vis[0].detach().cpu().numpy().reshape(end-start,len(js))
        for idx,j in enumerate(js):
            v=vis[:,idx]>.5;v[:int(queries[idx][0])]=False
            points[start:end,j]=np.where(v[:,None],tracks[:,idx],np.nan);confidence[start:end,j]=vis[:,idx]
        del video,q,tracks,vis;_release()
    del model;_release()
    return points,confidence

def mediapipe_hands(frames,times,settings):
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    h,w=frames.shape[1:3];rows=[]
    opts=vision.HandLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=settings["hand_model"]),running_mode=vision.RunningMode.VIDEO,num_hands=1)
    previous_ms=-1
    with vision.HandLandmarker.create_from_options(opts) as detector:
        for i,(frame,t) in enumerate(zip(frames,times)):
            ms=max(previous_ms+1,int(round(t*1000)));previous_ms=ms
            r=detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(frame)),ms)
            if r.hand_landmarks:
                lm=[[p.x*w,p.y*h,p.z*w] for p in r.hand_landmarks[0]]
                a=np.array(lm);p=a[[0,5,9,13,17],:2].mean(axis=0);tip=a[[4,8,12,16,20],:2].mean(axis=0)
                b=[max(0,int(a[:,0].min())),max(0,int(a[:,1].min())),min(w,int(a[:,0].max()+1)),min(h,int(a[:,1].max()+1))]
                conf=float(r.handedness[0][0].score) if r.handedness else None
                rows.append(dict(frame=i,timestamp_s=float(t),visible=True,x=float(p[0]),y=float(p[1]),tip_x=float(tip[0]),tip_y=float(tip[1]),bbox=b,landmarks=lm,confidence=conf,pose_source="mediapipe_image_landmarks"))
            else:rows.append(dict(frame=i,timestamp_s=float(t),visible=False,x=np.nan,y=np.nan,tip_x=np.nan,tip_y=np.nan,bbox=None,landmarks=None,confidence=None,pose_source="mediapipe_image_landmarks"))
    return rows

def run_foundation(frames,times,cfg):
    settings=cfg["models"];specs=cfg["objects"]
    stride=max(1,int(settings.get("redetect_every",30)));starts=list(range(0,len(frames),stride))
    boxes=grounding_boxes(frames,specs,starts,settings)
    masks,score=sam2_masks(frames,specs,boxes,settings)
    points,pcs=cotracker_points(frames,masks,settings)
    hands=mediapipe_hands(frames,times,settings)
    rows=[]
    for i,t in enumerate(times):
        for j,s in enumerate(specs):
            xy,b,a=geometry(masks[i,j]);pt=points[i,j]
            rows.append(dict(frame=i,timestamp_s=float(t),object_id=s["id"],label=s["label"],visible=bool(a),x=xy[0],y=xy[1],bbox=b,area=a,mask_score=float(score[i,j]) if np.isfinite(score[i,j]) else None,mask_source="grounding_dino_seed" if i in starts else "sam2_propagation",recovery=i in starts and i>0,point_x=float(pt[0]),point_y=float(pt[1]),point_score=float(pcs[i,j]) if np.isfinite(pcs[i,j]) else None,point_source="cotracker" if np.isfinite(pt).all() else "lost"))
    return masks,None,rows,hands,points

def annotate_vlm(episode,model_id,device):
    """Generate a description for each evidence-bounded event; preserve times/labels."""
    import torch
    from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
    episode=Path(episode);out=episode/"annotations/vlm_proposals.json"
    if out.exists():raise FileExistsError(out)
    obj=json.loads((episode/"annotations/actions.json").read_text())
    frames,_,_,_=read_video(episode/"videos/ego_rgb.mp4",max_frames=100000,max_width=512)
    processor=AutoProcessor.from_pretrained(model_id,min_pixels=128*28*28,max_pixels=256*28*28)
    model=Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id,torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32,attn_implementation="sdpa").to(device).eval()
    result=[]
    for e in obj["events"]:
        idx=np.unique(np.linspace(e["frame_start"],e["frame_end_exclusive"]-1,3,dtype=int))
        prompt=f"Describe only what is visible in these consecutive frames. Candidate action: {e['action']}; object: {e['object']}. If uncertain, say uncertain. Do not claim depth, tactile force, or robot commands. Return JSON with keys action, object, description. Allowed action is the candidate or unknown."
        # PIL image inputs encoded by processor from the multi-image message.
        messages=[{"role":"user","content":[{"type":"image","image":Image.fromarray(frames[i])} for i in idx]+[{"type":"text","text":prompt}]}]
        inputs=processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors="pt").to(device)
        with torch.inference_mode():gen=model.generate(**inputs,max_new_tokens=100)
        raw=processor.batch_decode(gen[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)[0]
        try:
            proposal=json.loads(raw.strip().removeprefix("```json").removesuffix("```").strip())
            valid=isinstance(proposal,dict) and proposal.get("action") in (e["action"],"unknown") and proposal.get("object")==e["object"] and isinstance(proposal.get("description"),str) and bool(proposal["description"].strip())
        except (ValueError,AttributeError):proposal=None;valid=False
        result.append({"start":e["start"],"end":e["end"],"candidate_action":e["action"],"sample_frames":idx.tolist(),"proposal":proposal,"schema_and_evidence_label_valid":valid,"raw":raw,"review_required":True})
    json_write(out,{"model":model_id,"source":"visual_proposal_only","events":result,"review_required":True,"note":"Validation checks schema and allowed labels, not truthfulness; human review required."})
