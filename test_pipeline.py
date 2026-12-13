"""Offline downstream tests with synthetic detector outputs (no MediaPipe required)."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import cv2
import numpy as np
from PIL import Image, ImageDraw
from tools import build_portrait_data as m


def fixture(mark):
    w,h=640,840
    pts=np.zeros((478,2),np.float32)
    a=np.linspace(-np.pi/2,3*np.pi/2,len(m.FACE_OVAL),endpoint=False)
    pts[m.FACE_OVAL]=np.stack([320+100*np.cos(a),310+135*np.sin(a)],1)
    for ids,cx in zip(m.EYE_GROUPS,[270,370]):
        a=np.linspace(0,2*np.pi,len(ids),endpoint=False)
        pts[ids]=np.stack([cx+26*np.cos(a),295+10*np.sin(a)],1)
    pts[m.BROWS]=np.array([[x,265] for x in np.linspace(243,397,len(m.BROWS))])
    im=Image.new('RGB',(w,h),(130,100,70)); draw=ImageDraw.Draw(im)
    draw.ellipse((185,145,455,525),fill=(45,35,30));draw.ellipse((220,175,420,445),fill=(192,138,108));draw.rectangle((150,445,490,680),fill=(150,120,170))
    for cx in (270,370):
        draw.ellipse((cx-26,285,cx+26,305),fill=(245,240,225));draw.ellipse((cx-7,287,cx+7,303),fill=(25,20,20))
    if mark: draw.ellipse((314,238,326,250),fill=(125,30,25))
    classes=np.zeros((h,w),np.uint8);cv2.ellipse(classes,(320,335),(135,190),0,0,360,1,-1);cv2.ellipse(classes,(320,310),(100,135),0,0,360,3,-1);cv2.rectangle(classes,(150,445),(490,680),4,-1)
    return im,pts,classes


def test(mark):
    im,pts,classes=fixture(mark)
    eyes=dict(zip(('left','right'),sorted([m.eye_geometry(pts,ids) for ids in m.EYE_GROUPS],key=lambda e:e['cx'])))
    bindi=m.detect_bindi(np.asarray(im),pts,eyes)
    assert (bindi is not None)==mark,(mark,bindi)
    if bindi: assert abs(bindi['cx']-320)<4 and abs(bindi['cy']-244)<4,bindi
    assert m.detect_bindi(np.asarray(im),pts,eyes,'off') is None
    box=m.crop_box(im.size,pts); x0,y0,x1,y1=box
    canvas,region,face,center,eyes,bindi,fit=m.fit_portrait(im.crop(box),box,pts,eyes,bindi,classes[y0:y1,x0:x1],[])
    assert abs(fit[0]/fit[1]-(x1-x0)/(y1-y0))<.005
    payload,counts=m.generate_cells(canvas,region,face,center,eyes,bindi)
    assert min(counts[3],counts[4])>=3
    assert bool(counts[5])==mark,counts
    assert all(len(c)==10 and 0<=c[0]<m.COLS and 0<=c[1]<m.ROWS and 0<=c[2]<len(m.RAMP) and 0<=c[3]<=255 for c in payload['cells'])
    assert len({tuple(c[:2]) for c in payload['cells']})==len(payload['cells'])
    with TemporaryDirectory() as tmp:
        out=Path(tmp)/'portrait-data.js'; preview=Path(tmp)/'portrait-preview'
        m.write_outputs(out,preview,canvas,region,face,eyes,bindi,payload,counts)
        data=json.loads(out.read_text().split('window.PORTRAIT_DATA = ')[1].rstrip(';\n'))
        assert data==payload
        assert all((preview/f).exists() for f in ('cropped-portrait.png','landmarks.png','regions.png','ascii-preview.png'))
    print(f'PASS: synthetic portrait {"with" if mark else "without"} bindi; {len(payload["cells"])} cells; regions {counts}')

if __name__=='__main__':
    test(True);test(False)
