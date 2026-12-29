#!/usr/bin/env python3
"""Project the provided straight-ahead eye-detail reference onto the existing mesh.
Only the frontal eye layer is changed. The approved right texture stays intact.
"""
import argparse,json,base64,io
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates,distance_transform_edt
EYES=[([33,246,161,160,159,158,157,173,133,155,154,153,145,144,163,7],468,[33,133,159,145]),([263,466,388,387,386,385,384,398,362,382,381,380,374,373,390,249],473,[263,362,386,374])]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('preview',type=Path);ap.add_argument('eye_detail',type=Path);ap.add_argument('landmarks',type=Path);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    d=json.JSONDecoder().raw_decode(a.preview.read_text().split('const D=',1)[1])[0]
    p=np.array(d['positions']);pts=np.array(next(v for v in json.loads(a.landmarks.read_text())['views'] if v['detected'])['points']);photo=np.asarray(Image.open(a.eye_detail).convert('RGB'),dtype=float)
    size=720;xy=(p[:,:2]*[.7,-.7]+1)*size/2
    layer=np.zeros((size,size,4),dtype=float)
    for contour,iris,ids in EYES:
        outer,inner,upper,lower=p[ids,:2];target=(outer+inner)*.5
        target[1]=upper[1]*.66+lower[1]*.34
        center=(target*[.7,-.7]+1)*size/2
        dst=xy[contour];src=pts[contour,:2];source=pts[iris,:2]
        mask=np.zeros((size,size),bool)
        for aa,bb,sa,sb in zip(dst,np.roll(dst,-1,axis=0),src,np.roll(src,-1,axis=0)):
            t=np.array([center,aa,bb]);s=np.array([source,sa,sb])
            lo=np.maximum(np.floor(t.min(0)).astype(int),0);hi=np.minimum(np.ceil(t.max(0)).astype(int),size-1)
            mat=np.stack([t[1]-t[0],t[2]-t[0]],axis=1)
            if abs(np.linalg.det(mat))<1e-8:continue
            X,Y=np.meshgrid(np.arange(lo[0],hi[0]+1)+.5,np.arange(lo[1],hi[1]+1)+.5)
            bc=np.stack([X-t[0,0],Y-t[0,1]],axis=-1)@np.linalg.inv(mat).T
            weights=np.dstack([1-bc.sum(-1),bc]);inside=weights.min(-1)>=-1e-6;U=weights@s
            rgb=np.stack([map_coordinates(photo[:,:,k],[U[:,:,1],U[:,:,0]],order=1,mode='nearest') for k in range(3)],axis=-1)
            # Slightly match the warmer surrounding portrait without hiding the iris.
            rgb=rgb*np.array([1.00,.97,.96])
            layer[lo[1]:hi[1]+1,lo[0]:hi[0]+1,:3][inside]=rgb[inside]
            mask[lo[1]:hi[1]+1,lo[0]:hi[0]+1]|=inside
        alpha=np.clip(distance_transform_edt(mask)/3.5,0,1);layer[:,:,3]=np.maximum(layer[:,:,3],alpha*255)
    buf=io.BytesIO();Image.fromarray(np.clip(layer,0,255).astype('uint8')).save(buf,format='PNG')
    d['frontEyeTexture']='data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()
    a.out.write_text(json.dumps(d,separators=(',',':')))
if __name__=='__main__':main()
