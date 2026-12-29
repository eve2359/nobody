#!/usr/bin/env python3
"""Generate a private multiview textured face geometry preview (not a Nobody rig).
Uses 468 detected face landmarks, no downloaded topology or reference image redistribution.
"""
import argparse, base64, io, json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import Delaunay
from scipy.spatial.transform import Rotation
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import spsolve
from matplotlib.path import Path as Poly
from PIL import Image

OVAL=[10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109]
def proj(p,x):
    return (x@Rotation.from_rotvec(p[:3]).as_matrix().T)[:,:2]*np.exp(p[3])+p[4:6]
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('image',type=Path);ap.add_argument('landmarks',type=Path)
    ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    im=Image.open(a.image).convert('RGB')
    d=json.loads(a.landmarks.read_text())
    views=[next(v for v in d['views'] if v['name']==n and v['detected']) for n in ('front','quarter-right','quarter-left')]
    pts=[np.array(v['points'],dtype=float) for v in views]
    f=pts[0];mid=f[[468,473],:2].mean(0);scale=np.linalg.norm(f[468,:2]-f[473,:2])
    if scale<5:raise ValueError('Unusable front eye calibration')
    # All points use an eye-distance unit; the front observation is retained exactly.
    xyz=np.c_[(f[:468,0]-mid[0])/scale,(mid[1]-f[:468,1])/scale,(-f[:468,2]+f[[468,473],2].mean())/scale]
    # Front projection, Delaunay facets clipped to the detected face oval.
    tris=Delaunay(xyz[:,:2]).simplices
    polygon=Poly(np.r_[xyz[OVAL,:2],xyz[OVAL[:1],:2]])
    tris=tris[polygon.contains_points(xyz[tris,:2].mean(1),radius=1e-8)]
    # Consistent outward winding toward the camera.
    n=np.cross(xyz[tris[:,1]]-xyz[tris[:,0]],xyz[tris[:,2]]-xyz[tris[:,0]])
    tris[n[:,2]<0]=tris[n[:,2]<0][:,[0,2,1]]
    cams=[np.array([0,0,0,np.log(scale),mid[0],-mid[1]])]
    obs=[np.c_[v[:468,0],-v[:468,1]] for v in pts]
    interior=np.array([i for i in range(468) if i not in OVAL])
    for v,o in zip(views[1:],obs[1:]):
        R=np.array(v['transform'])[:3,:3].copy();R/=np.linalg.norm(R,axis=0)
        r=Rotation.from_matrix(R).as_rotvec()
        q=(xyz@Rotation.from_rotvec(r).as_matrix().T)[:,:2]
        s=np.std(o[:,1])/np.std(q[:,1]);t=(o-s*q).mean(0)
        init=np.r_[r,np.log(s),t]
        def residual(p):return np.r_[(proj(p,xyz)[interior]-o[interior]).ravel(),(p[:3]-r)*12,(p[3]-np.log(s))*12]
        cams.append(least_squares(residual,init,loss='soft_l1',f_scale=3,max_nfev=200).x)
    # Multi-view refinement: only depth changes, front texture and silhouette stay exact.
    z0=xyz[:,2].copy();A=[];B=[]
    for p,o in zip(cams[1:],obs[1:]):
        mat=Rotation.from_rotvec(p[:3]).as_matrix()[:2,:]*np.exp(p[3])
        A.append(mat[:,2]);B.append(o-(xyz[:,:2]@mat[:,:2].T+p[4:6]))
    A=np.concatenate(A);B=np.concatenate(B,axis=1)
    corrections=np.zeros(468)
    for i in range(468):
        def res(q):return np.r_[A*(z0[i]+q[0])-B[i],q[0]*18]
        corrections[i]=least_squares(res,[0.],loss='soft_l1',f_scale=3,bounds=(-.32,.32)).x[0]
    # Smooth the corrections, not the geometry, to preserve eye/nose definition.
    edges=np.unique(np.sort(np.vstack([tris[:,[0,1]],tris[:,[1,2]],tris[:,[2,0]]]),axis=1),axis=0)
    row=np.r_[edges[:,0],edges[:,1]];col=np.r_[edges[:,1],edges[:,0]]
    adj=coo_matrix((np.ones(len(row)),(row,col)),shape=(468,468)).tocsr()
    degree=np.asarray(adj.sum(1)).ravel()
    lap=eye(468)-coo_matrix((1/np.maximum(degree[row],1),(row,col)),shape=(468,468)).tocsr()
    xyz[:,2]+=spsolve(eye(468)+.9*lap.T@lap,corrections)
    # Center and calculate averaged normals for neutral clay inspection.
    xyz-=np.mean(xyz[OVAL],axis=0)
    normals=np.zeros_like(xyz)
    n=np.cross(xyz[tris[:,1]]-xyz[tris[:,0]],xyz[tris[:,2]]-xyz[tris[:,0]])
    for k in range(3):np.add.at(normals,tris[:,k],n)
    normals/=np.maximum(1e-10,np.linalg.norm(normals,axis=1,keepdims=True))
    # Use per-view detected texture coordinates, not a painted-on guessed skin color.
    w,h=im.size
    uv=[(p[:468,:2]/np.array([w,h])).round(7).tolist() for p in pts]
    buf=io.BytesIO();im.save(buf,format='JPEG',quality=94,subsampling=0)
    payload={'positions':xyz.round(6).tolist(),'normals':normals.round(6).tolist(),'triangles':tris.tolist(),'uv':uv,'texture':'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode(),'frontBox':views[0]['box'],'sheetSize':[w,h],'cameraYaw':[float(np.degrees(np.arctan2(Rotation.from_rotvec(p[:3]).as_matrix()[0,2],Rotation.from_rotvec(p[:3]).as_matrix()[2,2]))) for p in cams]}
    assert np.isfinite(xyz).all() and len(tris)>600
    a.out.parent.mkdir(parents=True,exist_ok=True)
    template=Path(__file__).with_name('reference-face-viewer.html').read_text()
    a.out.write_text(template.replace('__FACE_PAYLOAD__',json.dumps(payload,separators=(',',':'))))
    info={'vertices':len(xyz),'triangles':len(tris),'depthRangeEyeDistance':float(np.ptp(xyz[:,2])),'maxDepthCorrectionEyeDistance':float(np.max(np.abs(corrections))),'viewYaw':payload['cameraYaw']}
    a.out.with_suffix('.json').write_text(json.dumps(info,indent=2))
    print(json.dumps(info))
if __name__=='__main__':main()
