#!/usr/bin/env python3
"""Living ASCII Portrait v2: single-photo automatic generator (Python 3.12).
Install requirements.txt, change IMAGE_PATH below, then run this file.
Model weights are downloaded on first use; all image inference is local.
"""
import argparse
import json
import math
import os
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

# ======================= EDIT ONLY THIS LINE =======================
IMAGE_PATH = r"mamitha-baiju-41207.WEBP"  # e.g. r"C:\Users\prasa\Pictures\portrait.jpg"
# ==================================================================
W, H, COLS, ROWS = 1024, 576, 220, 92
CW, CH = W / COLS, H / ROWS
R_HAIR, R_FACE, R_EYE_L, R_EYE_R, R_BINDI, R_HAND, R_BODY = range(1, 8)
RAMP = " .,:;-~=+*!?#%@08&$"
MODEL_BASE = "https://storage.googleapis.com/mediapipe-models/"
MODELS = {
    "face": ("face_landmarker.task", "face_landmarker/face_landmarker/float16/1/face_landmarker.task"),
    "segment": ("selfie_multiclass_256x256.tflite", "image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite"),
    "hand": ("hand_landmarker.task", "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"),
}
# Standard MediaPipe mesh indices, not coordinates from a particular photograph.
FACE_OVAL = [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109]
EYE_GROUPS = [[33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246], [362,382,381,380,374,373,390,249,263,466,388,387,386,385,384,398]]
BROWS = [70,63,105,66,107,336,296,334,293,300]


def project_root():
    here = Path(__file__).resolve().parent
    for p in (here, *here.parents):
        if (p / 'index.html').is_file():
            return p
    return here.parent if here.name.lower() == 'tools' else here


def model_file(kind, cache):
    name, suffix = MODELS[kind]
    dest = cache / name
    if dest.is_file() and dest.stat().st_size > 10000:
        return dest
    cache.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(dest.suffix + '.part')
    print(f'Downloading {name} (first run only)...', flush=True)
    try:
        with urllib.request.urlopen(MODEL_BASE + suffix, timeout=90) as response, temp.open('wb') as f:
            while chunk := response.read(1024 * 1024):
                f.write(chunk)
        if temp.stat().st_size < 10000:
            raise RuntimeError('Downloaded model is unexpectedly small.')
        temp.replace(dest)
    except Exception as exc:
        temp.unlink(missing_ok=True)
        raise RuntimeError(f'Cannot download {name}. Check internet access or place the model at {dest}. URL: {MODEL_BASE + suffix}') from exc
    return dest


def mp_image(rgb, mp):
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb, dtype=np.uint8))


def detect_face(photo, cache):
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    opts = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model_file('face',cache))), running_mode=vision.RunningMode.IMAGE, num_faces=3, min_face_detection_confidence=.5, min_face_presence_confidence=.5)
    small = photo.copy(); small.thumbnail((1600,1600), Image.Resampling.LANCZOS)
    with vision.FaceLandmarker.create_from_options(opts) as detector:
        result = detector.detect(mp_image(np.asarray(small), mp))
    if not result.face_landmarks:
        raise ValueError('No face detected. Use a sharp, front-facing or slightly tilted, single-person photo with visible eyes.')
    if len(result.face_landmarks) != 1:
        raise ValueError('Multiple faces detected. Use a single-person portrait or crop to one person first.')
    iw, ih = photo.size
    points = np.array([(p.x*iw,p.y*ih) for p in result.face_landmarks[0]], dtype=np.float32)
    if len(points) < 468 or not np.isfinite(points).all():
        raise ValueError('Invalid facial landmark output.')
    if np.linalg.norm(points[33]-points[263]) < 35:
        raise ValueError('Face is too small for reliable ASCII animation. Use a closer photo.')
    return points


def eye_geometry(points, ids):
    p = points[ids]
    # Farthest landmark pair provides a stable eye axis, even for a tilted face.
    ds = ((p[:,None,:]-p[None,:,:])**2).sum(axis=2)
    i,j = np.unravel_index(ds.argmax(),ds.shape)
    a,b = sorted((p[i],p[j]), key=lambda q:q[0])
    axis = b-a; length = float(np.linalg.norm(axis))
    if length < 3: raise ValueError('Eye landmarks too close together.')
    axis /= length; normal = np.array([-axis[1],axis[0]])
    pu,pv = p@axis,p@normal
    center = axis*(pu.min()+pu.max())/2 + normal*(pv.min()+pv.max())/2
    return dict(cx=float(center[0]),cy=float(center[1]),rx=length*.56,ry=max(length*.12,float(np.ptp(pv))*.67),tilt=math.atan2(float(axis[1]),float(axis[0])))


def detect_bindi(rgb, points, eyes, mode='auto'):
    """Conservative local color/contrast blob heuristic; not a trained bindi detector."""
    if mode == 'off': return None
    l,r = (np.array([e['cx'],e['cy']]) for e in eyes.values())
    mid=(l+r)/2; gap=float(np.linalg.norm(r-l)); axis=(r-l)/gap
    up=np.array([axis[1],-axis[0]])
    # Work in a roll-corrected coordinate patch relative to the eye separation.
    brow_up=float(np.median((points[BROWS]-mid)@up))/gap
    forehead_up=float((points[10]-mid)@up)/gap
    lo=max(.22,brow_up+.09); hi=min(.95,forehead_up-.08)
    if hi-lo < .10: return None
    unit=gap/160.; uu,vv=np.meshgrid(np.arange(-48,49),np.arange(0,161))
    xx=mid[0]+unit*(uu*axis[0]+vv*up[0]); yy=mid[1]+unit*(uu*axis[1]+vv*up[1])
    patch=cv2.remap(rgb,xx.astype('float32'),yy.astype('float32'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    f=patch.astype(np.float32)
    gray=cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY).astype(np.float32)
    red=f[:,:,0]-(f[:,:,1]+f[:,:,2])/2
    dark=cv2.GaussianBlur(gray,(0,0),7)-gray
    chroma=red-cv2.GaussianBlur(red,(0,0),7)
    roi=(np.abs(uu)<=33)&(vv>=lo*160)&(vv<=hi*160)
    candidate=roi & (((chroma>10)&(red>14)&(dark>5)) | ((dark>24)&(gray<125)))
    mask=cv2.morphologyEx(candidate.astype(np.uint8),cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    n,labels,stats,centers=cv2.connectedComponentsWithStats(mask,8)
    found=[]
    for k in range(1,n):
        x,y,w,h,area=stats[k]; cx,cy=centers[k]; pix=labels==k
        if not(7<=area<=430 and 3<=w<=28 and 3<=h<=28 and .40<=w/h<=2.5 and area/(w*h)>.30): continue
        if abs(cx-48)>30 or cy<lo*160+3 or cy>hi*160-3: continue
        d=float(dark[pix].mean()); ch=float(chroma[pix].mean())
        if not (d>=16 or (ch>=9 and d>=7)): continue
        score=d+max(0,ch)*1.4+min(area,80)*.10-abs(cx-48)*.55
        if score>=18: found.append((score,cx,cy,w,h))
    if not found: return None
    found.sort(reverse=True)
    if len(found)>1 and found[1][0]>.86*found[0][0]: return None
    _,cx,cy,w,h=found[0]; pos=mid+unit*((cx-48)*axis+cy*up)
    return dict(cx=float(pos[0]),cy=float(pos[1]),rx=max(unit*2,w*unit*.62),ry=max(unit*2,h*unit*.62),tilt=math.atan2(float(axis[1]),float(axis[0])))


def crop_box(size, points):
    iw,ih=size; oval=points[FACE_OVAL]; low=oval.min(0); high=oval.max(0)
    fw,fh=high-low; cx=(low[0]+high[0])/2
    if min(fw,fh)<25: raise ValueError('Face too small to crop.')
    # Include hair and shoulders, while removing excess space above a portrait.
    half=max(fw*1.30,fh*.96)
    return (max(0,math.floor(cx-half)),max(0,math.floor(low[1]-.40*fh)),min(iw,math.ceil(cx+half)),min(ih,math.ceil(high[1]+.88*fh)))


def segment_crop(cropped, cache, hands=True):
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    rgb=np.asarray(cropped); im=mp_image(rgb,mp)
    opts=vision.ImageSegmenterOptions(base_options=BaseOptions(model_asset_path=str(model_file('segment',cache))),running_mode=vision.RunningMode.IMAGE,output_category_mask=True,output_confidence_masks=False)
    with vision.ImageSegmenter.create_from_options(opts) as detector:
        result=detector.segment(im)
        if result.category_mask is None: raise ValueError('No segmentation mask returned.')
        labels=np.array(result.category_mask.numpy_view(),dtype=np.uint8).squeeze().copy()
    if labels.ndim != 2 or labels.max()>5: raise ValueError('Unexpected segmentation labels. Use the supplied multiclass selfie model.')
    labels=cv2.resize(labels,cropped.size,interpolation=cv2.INTER_NEAREST)
    hand_points=[]
    if hands:
        try:
            opts=vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model_file('hand',cache))),running_mode=vision.RunningMode.IMAGE,num_hands=2,min_hand_detection_confidence=.45,min_hand_presence_confidence=.45)
            with vision.HandLandmarker.create_from_options(opts) as detector:
                result=detector.detect(im)
                hand_points=[np.array([(p.x*cropped.width,p.y*cropped.height) for p in hand],dtype=np.float32) for hand in result.hand_landmarks]
        except Exception as exc:
            print(f'Warning: optional hand detection unavailable; skin remains static body. {exc}',file=sys.stderr)
    return labels,hand_points


def poly_mask(points, shape):
    mask=np.zeros(shape,dtype=np.uint8)
    cv2.fillPoly(mask,[np.rint(points).astype(np.int32)],1)
    return mask.astype(bool)


def fit_portrait(cropped, crop, points, eyes, bindi, labels, hands, face_x=520., keep_background=False):
    left,top,_,_=crop; cw,ch=cropped.size
    s=min(W/cw,H/ch); nw,nh=max(1,round(cw*s)),max(1,round(ch*s)); sx,sy=nw/cw,nh/ch
    center=points[FACE_OVAL].mean(0)
    ox=int(np.clip(round(face_x-(center[0]-left)*sx),0,W-nw)); oy=(H-nh)//2
    def trans(p): return (np.asarray(p)-[left,top])*[sx,sy]+[ox,oy]
    def e_trans(e):
        if e is None: return None
        x,y=trans([e['cx'],e['cy']]); t=e['tilt']
        return dict(cx=float(x),cy=float(y),rx=e['rx']*math.hypot(sx*math.cos(t),sy*math.sin(t)),ry=e['ry']*math.hypot(sx*math.sin(t),sy*math.cos(t)),tilt=math.atan2(sy*math.sin(t),sx*math.cos(t)))
    face=trans(points[FACE_OVAL]); center=trans(center); eyes={k:e_trans(e) for k,e in eyes.items()}; bindi=e_trans(bindi)
    canvas=Image.new('RGB',(W,H)); canvas.paste(cropped.resize((nw,nh),Image.Resampling.LANCZOS),(ox,oy))
    classes=np.zeros((H,W),np.uint8); classes[oy:oy+nh,ox:ox+nw]=cv2.resize(labels,(nw,nh),interpolation=cv2.INTER_NEAREST)
    # Keep connected foreground components touching the detected face's main subject.
    fg=classes!=0; face_mask=poly_mask(face,(H,W)); n,components,stats,_=cv2.connectedComponentsWithStats(fg.astype(np.uint8),8)
    hits=np.bincount(components[face_mask & fg],minlength=n); hits[0]=0
    if not hits.any(): raise ValueError('Foreground segmentation did not overlap the face. Try a clearer portrait.')
    main=int(hits.argmax()); fg=components==main
    # Recover small gaps in the face only when they are immediately adjacent to the foreground.
    near=cv2.dilate(fg.astype(np.uint8),np.ones((7,7),np.uint8)).astype(bool)
    fg |= face_mask & near & (classes==0)
    region=np.zeros((H,W),np.uint8); region[fg]=R_BODY
    region[fg & (classes==1)]=R_HAIR
    region[fg & ((classes==3) | (face_mask & (classes!=1) & (classes!=4)))]=R_FACE
    for hand in hands:
        hull=cv2.convexHull(np.rint(trans(hand+[left,top])).astype(np.int32)).reshape(-1,2)
        mask=poly_mask(hull,(H,W)); mask=cv2.dilate(mask.astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool)
        region[mask & fg & (classes==2)]=R_HAND
    if not keep_background:
        alpha=Image.fromarray(fg.astype(np.uint8)*255).filter(ImageFilter.GaussianBlur(.8))
        canvas=Image.composite(canvas,Image.new('RGB',(W,H)),alpha)
    else:
        box=np.zeros((H,W),bool); box[oy:oy+nh,ox:ox+nw]=True; region[box & ~fg]=R_BODY
    return canvas,region,face,center,eyes,bindi,(nw,nh)


def eye_local(x,y,e):
    dx,dy=x-e['cx'],y-e['cy']; ct,st=math.cos(e['tilt']),math.sin(e['tilt'])
    u=(dx*ct+dy*st)/e['rx']; v=(-dx*st+dy*ct)/e['ry']
    if abs(u)>=1: return None
    bound=(1-u*u)**.70
    return (u,v/max(bound,1e-6)) if abs(v)<=bound else None


def generate_cells(canvas,region,face,center,eyes,bindi):
    # Use contrast statistics of foreground, not the large black canvas margin.
    raw0=np.asarray(canvas.convert('L'),dtype=np.float32); fg=region>0
    if not fg.any(): raise ValueError('Empty foreground.')
    lo,hi=np.percentile(raw0[fg],[.5,99.5]); raw=np.clip((raw0-lo)*255/max(hi-lo,1),0,255)
    smooth=cv2.GaussianBlur(raw,(0,0),1.1)
    fmask=poly_mask(face,(H,W)); distances=cv2.distanceTransform((~fmask).astype(np.uint8),cv2.DIST_L2,5)
    counts={k:0 for k in range(1,8)}; cells=[]; fx,fy=center
    for r in range(ROWS):
        y0,y1=int(r*CH),int((r+1)*CH); cy=(r+.5)*CH; iy=int(cy)
        for c in range(COLS):
            x0,x1=int(c*CW),int((c+1)*CW); cx=(c+.5)*CW; ix=int(cx)
            reg=int(region[iy,ix]); hw=0.; hs=hz=u=vcoord=0
            if reg==0: continue
            el=eye_local(cx,cy,eyes['left']); er=eye_local(cx,cy,eyes['right'])
            if reg in (R_FACE,R_BODY) and (el is not None or er is not None):
                reg=R_EYE_L if el is not None else R_EYE_R; u,vcoord=(round(100*t) for t in (el if el is not None else er))
            elif bindi is not None and reg==R_FACE and eye_local(cx,cy,bindi) is not None: reg=R_BINDI
            vals=raw[y0:y1,x0:x1]; val=float(.5*smooth[y0:y1,x0:x1].mean()+.35*vals.mean()+.15*np.percentile(vals,90))
            if reg==R_HAIR:
                v=min(255.,max(0.,(val-3)*1.55)); v=(v/255)**.82*255; threshold=8.
                d=min(1.,float(distances[iy,ix])/85); vertical=min(1.,max(0.,cy/240))
                hw=max(.05,min(1.,(.25*d+.75*d**.65)*(.38+.62*vertical)))
                if cy>fy+95: hw=min(1.,hw*1.18)
                if cy<min(e['cy'] for e in eyes.values())-65 and abs(cx-fx)<90: hz,hs=0,int((cx-fx+90)/24)%8
                elif cx<=fx: hz=3 if cy>fy+90 else 1; hs=int((cx+math.sin(cy*.014)*28)/34)%10
                else: hz=4 if cy>fy+60 else 2; hs=(10+int((cx-fx+math.sin(cy*.016+1.2)*20)/28))%16
                oc=max(0,c-2) if cx<fx else min(COLS-1,c+2); u=int(region[iy,min(W-1,int((oc+.5)*CW))]==0)
            elif reg in (R_EYE_L,R_EYE_R): v=min(255.,max(0.,(val-6)*1.34)); threshold=-1.
            elif reg==R_BINDI: v=min(255.,max(0.,(val-12)*.90)); threshold=-1.
            else: v=min(255.,max(0.,(val-6)*1.30)); threshold=9.
            if v<threshold: continue
            idx=0 if v<10 else min(len(RAMP)-1,max(1,int((v/255)**.90*(len(RAMP)-1))))
            lum=int(min(255,0 if v<10 else 50+v*.82))
            cells.append([c,r,idx,lum,reg,round(hw*100),hs,hz,u,vcoord]); counts[reg]+=1
    if min(counts[R_EYE_L],counts[R_EYE_R])<3: raise ValueError('Too few eye cells for safe blink alignment. Use a closer, unobstructed portrait.')
    # Map a confidently detected sub-cell-sized mark to the nearest face cell.
    if bindi is not None and not counts[R_BINDI]:
        candidates=[cell for cell in cells if cell[4]==R_FACE]
        if candidates:
            cell=min(candidates,key=lambda q:((q[0]+.5)*CW-bindi['cx'])**2+((q[1]+.5)*CH-bindi['cy'])**2)
            if math.hypot((cell[0]+.5)*CW-bindi['cx'],(cell[1]+.5)*CH-bindi['cy'])<=math.hypot(CW,CH):
                cell[4]=R_BINDI; counts[R_FACE]-=1; counts[R_BINDI]+=1
    return dict(cols=COLS,rows=ROWS,srcW=W,srcH=H,ramp=RAMP,faceCenter=[float(fx/W),float(fy/H)],eyes={k:dict(cx=e['cx']/W,cy=e['cy']/H,rx=e['rx']/W,ry=e['ry']/H,tilt=e['tilt']) for k,e in eyes.items()},cells=cells),counts


def ellipse_points(e):
    t=e['tilt']; ct,st=math.cos(t),math.sin(t)
    return [(e['cx']+e['rx']*math.cos(a)*ct-e['ry']*math.sin(a)*st,e['cy']+e['rx']*math.cos(a)*st+e['ry']*math.sin(a)*ct) for a in np.linspace(0,2*math.pi,101)]


def write_outputs(out, previews, canvas, region, face, eyes, bindi, payload, counts):
    previews.mkdir(parents=True,exist_ok=True); out.parent.mkdir(parents=True,exist_ok=True)
    canvas.save(previews/'cropped-portrait.png')
    debug=canvas.copy(); draw=ImageDraw.Draw(debug); draw.line([tuple(p) for p in np.vstack((face,face[0]))],fill='#65baff',width=1)
    for label,e,color in [('Left eye',eyes['left'],'#00ffbb'),('Right eye',eyes['right'],'#00ffbb'),('Bindi',bindi,'#ffcc44')]:
        if e is None: continue
        draw.line(ellipse_points(e),fill=color,width=2); draw.text((e['cx']-e['rx'],e['cy']-e['ry']-15),label,fill=color,stroke_width=1,stroke_fill='black')
    debug.save(previews/'landmarks.png')
    palette=np.array([[0,0,0],[90,65,145],[235,170,110],[30,220,200],[30,220,200],[255,210,0],[110,200,120],[100,140,220]],dtype=np.uint8)
    Image.fromarray(palette[region]).save(previews/'regions.png')
    preview=Image.new('RGB',(COLS*8,ROWS*12)); draw=ImageDraw.Draw(preview)
    for name in ('DejaVuSansMono.ttf','consola.ttf'):
        try: font=ImageFont.truetype(name,11); break
        except OSError: font=ImageFont.load_default()
    for c,r,idx,lum,*_ in payload['cells']: draw.text((c*8,r*12),RAMP[idx],font=font,fill=(lum,lum,lum))
    preview.resize((W*2,H*2),Image.Resampling.LANCZOS).save(previews/'ascii-preview.png')
    # Do not replace the last working JS until all processing succeeds.
    temp=out.with_name(out.name+'.tmp')
    try:
        with temp.open('w',encoding='utf-8') as f:
            f.write('// Auto-generated 220x92 grid\nwindow.PORTRAIT_DATA = '); json.dump(payload,f,separators=(',',':'),allow_nan=False); f.write(';\n')
        os.replace(temp,out)
    finally: temp.unlink(missing_ok=True)


def main():
    root=project_root(); parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--img',type=Path,default=Path(os.environ.get('IMG_PATH') or IMAGE_PATH)); parser.add_argument('--out',type=Path,default=Path(os.environ.get('OUT_JS') or root/'portrait-data.js')); parser.add_argument('--preview-dir',type=Path); parser.add_argument('--model-dir',type=Path,default=root/'.models'); parser.add_argument('--face-x',type=float,default=520.); parser.add_argument('--keep-background',action='store_true'); parser.add_argument('--bindi',choices=['auto','off'],default='auto'); parser.add_argument('--no-hands',action='store_true'); args=parser.parse_args()
    def path(p): return p if p.is_absolute() else root/p
    img,out,cache=map(path,(args.img,args.out,args.model_dir)); previews=path(args.preview_dir) if args.preview_dir else out.parent/'portrait-preview'
    if not img.is_file(): raise ValueError(f'Image not found: {img}. Edit IMAGE_PATH or pass --img.')
    if img.resolve()==out.resolve(): raise ValueError('Input and output paths must be different.')
    with Image.open(img) as source: photo=ImageOps.exif_transpose(source).convert('RGB')
    print(f'Input: {img} | {photo.width}x{photo.height}',flush=True)
    points=detect_face(photo,cache)
    eye_list=sorted([eye_geometry(points,ids) for ids in EYE_GROUPS],key=lambda e:e['cx']); eyes=dict(zip(('left','right'),eye_list))
    bindi=detect_bindi(np.asarray(photo),points,eyes,args.bindi)
    crop=crop_box(photo.size,points); cropped=photo.crop(crop)
    # Limit segmentation working resolution without changing framing or coordinates.
    work=cropped.copy(); work.thumbnail((1400,1400),Image.Resampling.LANCZOS)
    labels,hands=segment_crop(work,cache,not args.no_hands); labels=cv2.resize(labels,cropped.size,interpolation=cv2.INTER_NEAREST); hands=[p*[cropped.width/work.width,cropped.height/work.height] for p in hands]
    canvas,region,face,center,eyes,bindi,fit=fit_portrait(cropped,crop,points,eyes,bindi,labels,hands,args.face_x,args.keep_background)
    payload,counts=generate_cells(canvas,region,face,center,eyes,bindi)
    write_outputs(out,previews,canvas,region,face,eyes,bindi,payload,counts)
    print(f'Crop: {crop} | fit: {fit} | canvas: {W}x{H}')
    print('Eyes:',{k:(round(e['cx'],1),round(e['cy'],1)) for k,e in eyes.items()})
    print('Bindi:', 'candidate mapped' if counts[R_BINDI] else 'not confidently mapped / too small / disabled')
    print(f'Cells: {len(payload["cells"])} | regions: {counts}')
    print(f'Generated: {out}\nPreviews: {previews}\nHard-refresh browser with Ctrl+Shift+R.')


if __name__=='__main__':
    try: main()
    except (ImportError,OSError,ValueError,RuntimeError) as exc:
        print(f'ERROR: {exc}\nInstall dependencies if needed: python -m pip install -r requirements.txt',file=sys.stderr); sys.exit(1)
