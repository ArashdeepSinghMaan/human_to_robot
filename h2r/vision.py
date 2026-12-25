"""CPU reference masks, persistent single-instance IDs and independent point tracking."""
from __future__ import annotations
import numpy as np
from scipy import ndimage
from numpy.lib.stride_tricks import sliding_window_view

def geometry(mask):
    y,x=np.nonzero(mask)
    if not len(x): return (np.nan,np.nan),None,0
    return (float(np.mean(x)),float(np.mean(y))),[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)],len(x)

def color_candidates(frame,spec):
    dist=np.linalg.norm(frame.astype(np.float32)-np.asarray(spec["rgb"],np.float32),axis=2)
    raw=dist<=spec["tolerance"]
    raw=ndimage.binary_closing(raw,iterations=1)
    labs,num=ndimage.label(raw); sizes=np.bincount(labs.ravel())
    return [(labs==i,float(np.mean(1-dist[labs==i]/spec["tolerance"]))) for i in range(1,num+1) if sizes[i]>=spec["min_area"]]

def detect(frame,spec,last=None,max_jump=34):
    candidates=color_candidates(frame,spec)
    if not candidates: return np.zeros(frame.shape[:2],bool),0.
    def rank(candidate):
        m,c=candidate; pos,_,a=geometry(m)
        return a if last is None else a/(1+np.linalg.norm(np.array(pos)-last)/max_jump)
    return max(candidates,key=rank)

def gray(img):
    return np.asarray(img,dtype=np.float32) @ np.array([.299,.587,.114],np.float32)

class PatchTracker:
    """Single local textured point, normalized cross-correlation, explicit loss and reseeding."""
    def __init__(self,radius=6,search=20,threshold=.64):
        self.r=radius; self.search=search; self.threshold=threshold
        self.template=None; self.xy=None; self.last_score=0.
    def seed(self,img,mask):
        r=self.r; h,w=img.shape
        y,x=np.nonzero(ndimage.binary_erosion(mask,iterations=3))
        valid=(x>=r)&(x<w-r)&(y>=r)&(y<h-r); x=x[valid]; y=y[valid]
        if not len(x): self.template=None;self.xy=None;return None
        # Select interior point with a well-textured patch.
        var=ndimage.uniform_filter(img*img,2*r+1)-ndimage.uniform_filter(img,2*r+1)**2
        idx=np.argmax(var[y,x]); px,py=int(x[idx]),int(y[idx])
        patch=img[py-r:py+r+1,px-r:px+r+1].copy()
        if patch.std()<2: self.template=None;self.xy=None;return None
        self.template=patch;self.xy=np.array([px,py],float); self.last_score=1.
        return self.xy.copy()
    def step(self,img):
        if self.xy is None or self.template is None: return None,0.
        x,y=np.round(self.xy).astype(int); r=self.r; h,w=img.shape
        x0=max(0,x-self.search-r); x1=min(w,x+self.search+r+1)
        y0=max(0,y-self.search-r); y1=min(h,y+self.search+r+1)
        win=img[y0:y1,x0:x1]
        if min(win.shape)<2*r+1: return None,0.
        patches=sliding_window_view(win,(2*r+1,2*r+1))
        tmpl=self.template-self.template.mean()
        # NCC: centered template means numerator does not require centering each patch.
        numerator=np.einsum("ijxy,xy->ij",patches,tmpl,optimize=False)
        means=patches.mean(axis=(-2,-1)); squares=np.einsum("ijxy,ijxy->ij",patches,patches,optimize=False)
        denom=np.sqrt(np.maximum(squares-means**2*tmpl.size,1e-6))*np.linalg.norm(tmpl)
        ncc=numerator/denom
        iy,ix=np.unravel_index(np.argmax(ncc),ncc.shape); score=float(np.clip(ncc[iy,ix],-1,1))
        if score<self.threshold: return None,score
        self.xy=np.array([x0+ix+r,y0+iy+r],float);self.last_score=score
        return self.xy.copy(),score

def run_color(frames,times,cfg):
    specs=cfg["objects"]; vision=cfg["vision"]; n,h,w,_=frames.shape
    ids=[s["id"] for s in specs]
    masks=np.zeros((n,len(ids),h,w),bool); hands=np.zeros((n,h,w),bool)
    points=np.full((n,len(ids),2),np.nan)
    rows=[]; handrows=[]
    previous=[None]*len(ids); trackers=[PatchTracker() for _ in ids]; last=[None]*len(ids)
    # ID assignment is class/spec bound: one instance per configured ID.
    for i,(im,t) in enumerate(zip(frames,times)):
        g=gray(im)
        for j,(spec,tr) in enumerate(zip(specs,trackers)):
            old=tr.xy.copy() if tr.xy is not None else None
            point,score=tr.step(g) if i else (None,0.)
            scheduled=i%max(1,int(vision["redetect_every"]))==0
            source="color_redetect"; recovery=False
            if not scheduled and point is not None and old is not None and previous[j] is not None and previous[j].any():
                delta=point-old
                m=ndimage.shift(previous[j],(delta[1],delta[0]),order=0,mode="constant",cval=False)
                dist=np.linalg.norm(im[m].astype(float)-np.array(spec["rgb"]),axis=1)
                confidence=float(np.mean(dist<=spec["tolerance"])) if len(dist) else 0.
                if confidence>=.62: source="point_propagation"
                else: m,confidence=detect(im,spec,last[j],vision["max_jump_px"]); source="recovery_redetect"; recovery=True
            else:
                m,confidence=detect(im,spec,last[j],vision["max_jump_px"])
                if not scheduled: source="recovery_redetect";recovery=True
            xy,box,area=geometry(m); masks[i,j]=m; previous[j]=m
            if area: last[j]=np.array(xy)
            if point is not None:
                px,py=np.round(point).astype(int)
                if not (0<=px<w and 0<=py<h and m[py,px]): point=None
            if point is None and area:
                point=tr.seed(g,m); source_point="reseed" if i else "seed"
                score=tr.last_score if point is not None else 0.
            elif point is not None: source_point="tracked"
            else: source_point="lost";tr.template=None;tr.xy=None
            if point is not None: points[i,j]=point
            rows.append(dict(frame=i,timestamp_s=float(t),object_id=spec["id"],label=spec["label"],visible=bool(area),x=xy[0],y=xy[1],bbox=box,area=area,mask_score=confidence,mask_source=source,recovery=recovery,point_x=points[i,j,0],point_y=points[i,j,1],point_score=score,point_source=source_point))
        hm,hconf=detect(im,cfg["hand"]);hands[i]=hm
        xy,box,a=geometry(hm)
        # Proxy point is extremal right side for this controlled fixture, not anatomy.
        tip=[float(box[2]-1),xy[1]] if box else [np.nan,np.nan]
        handrows.append(dict(frame=i,timestamp_s=float(t),visible=bool(a),x=xy[0],y=xy[1],tip_x=tip[0],tip_y=tip[1],bbox=box,landmarks=None,confidence=hconf,pose_source="color_region_proxy"))
    return masks,hands,rows,handrows,points
