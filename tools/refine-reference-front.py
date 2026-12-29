#!/usr/bin/env python3
"""Refit one shared face mesh to a new frontal portrait with a protected right-view projection.
The new image is an independent UV source; the existing right atlas and UVs stay unchanged.
"""
import argparse,base64,io,json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.sparse import coo_matrix,eye,kron,vstack,csr_matrix
from scipy.sparse.linalg import lsqr
OVAL=[10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('preview',type=Path);ap.add_argument('image',type=Path);ap.add_argument('landmarks',type=Path);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    d=json.JSONDecoder().raw_decode(a.preview.read_text().split('const D=',1)[1])[0]
    p=np.array(d['positions']);tri=np.array(d['triangles']);n=len(p)
    v=next(v for v in json.loads(a.landmarks.read_text())['views'] if v['detected']);pts=np.array(v['points'])[:n];obs=np.c_[pts[:,0],-pts[:,1]]
    r=np.array(v['transform'])[:3,:3].copy();r/=np.linalg.norm(r,axis=0);r0=Rotation.from_matrix(r).as_rotvec()
    scale=np.std(obs[:,1])/np.std((p@r.T)[:,1]);t=(obs-(p@r.T)[:,:2]*scale).mean(0)
    def project(x,P):return (P@Rotation.from_rotvec(x[:3]).as_matrix().T)[:,:2]*np.exp(x[3])+x[4:6]
    c0=least_squares(lambda x:np.r_[(project(x,p)-obs).ravel(),(x[:3]-r0)*8],np.r_[r0,np.log(scale),t],loss='soft_l1',f_scale=2).x
    R=Rotation.from_euler('yxz',d['rightPreset'],degrees=True).as_matrix()
    edges=np.unique(np.sort(np.vstack([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]),axis=1),axis=0)
    row=np.r_[edges[:,0],edges[:,1]];col=np.r_[edges[:,1],edges[:,0]]
    adj=coo_matrix((np.ones(len(row)),(row,col)),shape=(n,n)).tocsr()
    deg=np.asarray(adj.sum(1)).ravel();lap=eye(n)-coo_matrix((1/np.maximum(deg[row],1),(row,col)),shape=(n,n)).tocsr()
    c=c0.copy();P=p.copy()
    for _ in range(3):
        frontR=Rotation.from_rotvec(c[:3]).as_matrix()
        # Optimize in the old right camera coordinates; screen-plane shifts cost much more than depth.
        A=frontR[:2]@R.T;rhs=(obs-project(c,p))/np.exp(c[3])
        weights=np.ones(n);weights[OVAL]=1.15
        W=csr_matrix(np.diag(weights))
        M=vstack([kron(W,csr_matrix(A))*2.5,kron(eye(n),csr_matrix(np.diag([3.0,3.0,.65]))),kron(lap,eye(3))*2.1]).tocsr()
        b=np.r_[(rhs*weights[:,None]).ravel()*2.5,np.zeros(n*6)]
        delta=lsqr(M,b,atol=1e-9,btol=1e-9)[0].reshape(n,3)
        # A strict small displacement envelope protects the approved view.
        plane=np.linalg.norm(delta[:,:2],axis=1);delta[:,:2]*=np.minimum(1,.017/np.maximum(plane,1e-12))[:,None]
        delta[:,2]=np.clip(delta[:,2],-.13,.13);P=p+delta@R
        c=least_squares(lambda x:np.r_[(project(x,P)-obs).ravel(),(x[:3]-c0[:3])*45,(x[3]-c0[3])*30],c,loss='soft_l1',f_scale=2).x
    normals=np.zeros_like(P);N=np.cross(P[tri[:,1]]-P[tri[:,0]],P[tri[:,2]]-P[tri[:,0]])
    for k in range(3):np.add.at(normals,tri[:,k],N)
    normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-10)
    im=Image.open(a.image).convert('RGB');w,h=im.size;uv=pts[:,:2]/[w,h]
    # A lossless texture is used here so the exact facial appearance of the supplied image is retained.
    buf=io.BytesIO();im.save(buf,format='PNG')
    d.pop('frontEyeTexture',None)
    d.update(positions=P.round(6).tolist(),normals=normals.round(6).tolist(),
             newFrontTexture='data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode(),
             newFrontUV=uv.round(8).tolist(),
             frontPreset=Rotation.from_rotvec(c[:3]).as_euler('yxz',degrees=True).round(4).tolist())
    a.out.write_text(json.dumps(d,separators=(',',':')))
    pre=np.sqrt(np.mean(np.sum((project(c0,p)-obs)**2,axis=1)));post=np.sqrt(np.mean(np.sum((project(c,P)-obs)**2,axis=1)))
    right=np.linalg.norm(((P-p)@R.T)[:,:2],axis=1)
    print(json.dumps({'vertices':n,'triangles':len(tri),'front_before_rms_px':float(pre),'front_after_rms_px':float(post),'right_max_displacement_eye_distance':float(right.max()),'right_rms_displacement_eye_distance':float(np.sqrt(np.mean(right**2))),'front_preset':d['frontPreset']},indent=2))
if __name__=='__main__':main()
