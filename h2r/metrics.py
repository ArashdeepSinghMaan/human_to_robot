"""Metrics with explicit denominators and synthetic-only ground truth."""
import numpy as np
from .vision import geometry

def binary_scores(pred,gt):
    pred=np.asarray(pred,bool);gt=np.asarray(gt,bool)
    tp=int(np.sum(pred&gt)); fp=int(np.sum(pred&~gt)); fn=int(np.sum(~pred&gt))
    precision=tp/(tp+fp) if tp+fp else None; recall=tp/(tp+fn) if tp+fn else None
    return dict(tp=tp,fp=fp,fn=fn,precision=precision,recall=recall,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None)

def mask_metrics(pred,gt,rows):
    inter=(pred&gt).sum(axis=(-1,-2)); union=(pred|gt).sum(axis=(-1,-2))
    visible=gt.any(axis=(-1,-2)); detected=pred.any(axis=(-1,-2))
    iou=np.divide(inter,union,out=np.ones_like(inter,float),where=union!=0)
    overlap=detected&visible&(iou>=.5)
    tp=int(overlap.sum());fp=int(detected.sum()-tp);fn=int(visible.sum()-tp)
    err=[];point_disp_err=[];fragments=0
    for j in range(pred.shape[1]):
        missing=False; seen=False
        for i in range(pred.shape[0]):
            if visible[i,j] and detected[i,j]:
                xy=geometry(pred[i,j])[0];gxy=geometry(gt[i,j])[0];err.append(np.linalg.norm(np.subtract(xy,gxy)))
                if missing and seen: fragments+=1
                seen=True;missing=False
            elif visible[i,j] and seen: missing=True
            elif not visible[i,j]: missing=False
            if i>0 and visible[i,j] and visible[i-1,j]:
                r=rows[i*pred.shape[1]+j];prev=rows[(i-1)*pred.shape[1]+j]
                if r["point_source"]=="tracked" and np.isfinite([r["point_x"],r["point_y"],prev["point_x"],prev["point_y"]]).all():
                    p=np.subtract([r["point_x"],r["point_y"]],[prev["point_x"],prev["point_y"]])
                    delta=np.subtract(geometry(gt[i,j])[0],geometry(gt[i-1,j])[0])
                    point_disp_err.append(np.linalg.norm(p-delta))
    return {"mask_miou_nonempty_union":float(iou[union>0].mean()) if (union>0).any() else None,"mask_iou_visible":float(iou[visible].mean()) if visible.any() else None,"detection_precision_iou50":tp/(tp+fp) if tp+fp else None,"detection_recall_iou50":tp/(tp+fn) if tp+fn else None,"detection_tp":tp,"detection_fp":fp,"detection_fn":fn,"visible_track_fraction":float((detected&visible).sum()/visible.sum()) if visible.any() else None,"center_rmse_px":float(np.sqrt(np.mean(np.square(err)))) if err else None,"point_displacement_rmse_px":float(np.sqrt(np.mean(np.square(point_disp_err)))) if point_disp_err else None,"point_displacement_pairs":len(point_disp_err),"visible_track_fragments":fragments,"false_visible_occluded":int((detected&~visible).sum())}
def action_metrics(events,gt_events,times):
    labels=np.array([next((e["action"] for e in events if e["start"]<=t<e["end"]),"unknown") for t in times])
    gt=np.array([next((e["action"] for e in gt_events if e["start"]<=t<e["end"]),"unknown") for t in times])
    per={}
    for label in sorted(set(labels)|set(gt)):
        denom=np.sum((labels==label)|(gt==label))
        per[label]=float(np.sum((labels==label)&(gt==label))/denom) if denom else None
    # one-to-one temporal matching at 0.5 IoU, class constrained
    candidates=[]
    for i,p in enumerate(events):
        for j,g in enumerate(gt_events):
            if p["action"]!=g["action"]: continue
            inter=max(0,min(p["end"],g["end"])-max(p["start"],g["start"]))
            union=max(p["end"],g["end"])-min(p["start"],g["start"])
            if union and inter/union>=.5: candidates.append((inter/union,i,j))
    pu=set();gu=set()
    for _,i,j in sorted(candidates,reverse=True):
        if i not in pu and j not in gu:pu.add(i);gu.add(j)
    return {"frame_accuracy":float(np.mean(labels==gt)),"temporal_iou_by_class":per,"mean_temporal_iou":float(np.mean(list(per.values()))),"event_f1_iou50":2*len(pu)/(len(events)+len(gt_events)) if events or gt_events else None,"matched_events":len(pu),"predicted_events":len(events),"gt_events":len(gt_events)}
