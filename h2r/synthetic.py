"""Deterministic, independent ground truth for a tabletop manipulation fixture."""
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from .io import write_video, json_write

W,H,FPS,DURATION=320,192,10,30
def lerp(a,b,t):
    return np.array(a)+(np.array(b)-a)*np.clip(t,0,1)

def pose(t):
    cup=lerp((117,126),(238,82),(t-10)/8)
    # hand is near left edge of cup from grasp through release
    if t<3: hand=np.array([38,153])
    elif t<8: hand=lerp((38,153),(88,126),(t-3)/5)
    elif t<10: hand=np.array([88,126])
    elif t<22: hand=cup+[-29,0]
    elif t<26: hand=lerp((209,82),(282,156),(t-22)/4)
    else: hand=np.array([282,156])
    return cup,hand

def generate(root):
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(19)
    frames=[]; masks=[]; hand_masks=[]; hand_xy=[]
    times=np.arange(FPS*DURATION)/FPS
    for t in times:
        cup,hand=pose(t); cx,cy=map(round,cup); hx,hy=map(round,hand)
        im=Image.new("RGB",(W,H),(35,44,48)); d=ImageDraw.Draw(im)
        d.rounded_rectangle((9,12,310,181),radius=11,fill=(91,101,101),outline=(143,151,147))
        for y in range(30,180,20): d.line((12,y,308,y), fill=(99,109,107),width=1)
        d.rectangle((216,61,259,104),outline=(186,193,156),width=2)
        d.text((221,48),"TARGET",fill=(224,231,209))
        d.text((18,19),"TABLETOP / SYNTHETIC",fill=(213,221,218))
        # independent masks from rendered geometry.
        cm=Image.new("L",(W,H)); bm=Image.new("L",(W,H)); hm=Image.new("L",(W,H))
        cd=ImageDraw.Draw(cm); bd=ImageDraw.Draw(bm); hd=ImageDraw.Draw(hm)
        cd.rounded_rectangle((cx-13,cy-15,cx+13,cy+15),radius=5,fill=255)
        cd.ellipse((cx+9,cy-7,cx+21,cy+7),fill=255); cd.ellipse((cx+12,cy-4,cx+18,cy+4),fill=0)
        bd.rounded_rectangle((157,140,184,164),radius=3,fill=255)
        hd.ellipse((hx-13,hy-10,hx+8,hy+10),fill=255)
        for dy in [-7,-2,3,8]: hd.rounded_rectangle((hx+3,hy+dy-2,hx+16,hy+dy+1),radius=2,fill=255)
        c=np.asarray(cm)>0; b=np.asarray(bm)>0; h=np.asarray(hm)>0
        im.paste((220,85,38),mask=cm); im.paste((65,162,93),mask=bm); im.paste((40,184,224),mask=hm)
        d=ImageDraw.Draw(im)
        # interior texture points for independent local patch tracking
        d.rectangle((cx-4,cy-8,cx-1,cy-4),fill=(168,54,22))
        d.rectangle((cx+2,cy+3,cx+5,cy+7),fill=(244,123,71))
        d.line((165,148,176,148),fill=(45,121,74),width=2)
        occl=np.zeros((H,W),bool)
        if 13.2<=t<14.3:
            # marker covers cup (including handle) but not entire hand
            x0,y0=cx-15,cy-18; x1,y1=cx+23,cy+18
            d.rectangle((x0,y0,x1,y1),fill=(48,56,65),outline=(106,116,123),width=1)
            occl[y0:y1+1,x0:x1+1]=True
        masks.append(np.stack([c&~h&~occl,b&~h&~c&~occl]))
        hand_masks.append(h&~occl); hand_xy.append([hx,hy])
        frame=np.asarray(im,dtype=np.int16)+rng.integers(-2,3,(H,W,3))
        frames.append(np.clip(frame,0,255).astype(np.uint8))
    write_video(root/"ego_rgb.mp4",frames,FPS)
    np.savez_compressed(root/"ground_truth.npz",masks=np.array(masks),hand_masks=np.array(hand_masks),hand_xy=np.array(hand_xy),timestamps=times,contact=(times>=8)&(times<22))
    s=np.arange(-0.25,DURATION+0.25,1/73)
    s=s+rng.normal(0,0.001,len(s))
    s=np.sort(s)
    force=np.where((s>=8)&(s<22), 0.87+0.05*np.sin(s*4),0.06)+rng.normal(0,.025,len(s))
    keep=~((s>=15)&(s<15.55)) & (rng.random(len(s))>.015)
    pd.DataFrame({"timestamp_s": s[keep]*1.0002+.137,"force":np.clip(force[keep],0,1)}).to_csv(root/"tactile.csv",index=False)
    json_write(root/"ground_truth_actions.json",{"events":[{"start":a,"end":b,"action":label,"object":"cup"} for a,b,label in [(0,3,"idle"),(3,8,"reach"),(8,10,"grasp"),(10,18,"lift_and_move"),(18,22,"hold"),(22,26,"release"),(26,30,"idle")]]})
    json_write(root/"source.json",{"origin":"synthetic_fixture","fps":FPS,"duration_s":DURATION,"seed":19,"note":"Not egocentric human footage. Controlled planar RGB fixture with independent visible masks and synthetic tactile clock."})
    return root
