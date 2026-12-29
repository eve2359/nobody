#!/usr/bin/env python3
"""Propagate an approved oblique-reference fit across one face mesh.
Keep the approved camera projection locked; use estimated depth and bilateral
regularization to resolve remaining shape ambiguity. Mirror texture coordinates
only where the approved photo does not observe the opposite side directly.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
from scipy.sparse import coo_matrix, eye, vstack, diags
from scipy.sparse.linalg import lsqr
MID=[10,151,9,168,6,197,195,5,4,1,2,94,0,13,14,17,200,199,175,152,18,8]
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('preview',type=Path);ap.add_argument('landmarks',type=Path)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    data=json.JSONDecoder().raw_decode(a.preview.read_text().split('const D=',1)[1])[0]
    p=np.array(data['positions']);tri=np.array(data['triangles']);uv=np.array(data['uv'])
    R=Rotation.from_euler('yxz',data['rightPreset'],degrees=True).as_matrix()
    v=p@R.T;ray=R[2,:]
    view=next(v for v in json.loads(a.landmarks.read_text())['views'] if v['detected'])
    pts=np.array(view['points'])[:468];obs=np.c_[pts[:,0],-pts[:,1]]
    A=np.c_[v[:,:2].ravel(),np.tile(np.eye(2),(468,1))]
    s,*t=np.linalg.lstsq(A,obs.ravel(),rcond=None)[0]
    target=-pts[:,2]/s;target+=np.median(v[:,2]-target)
    dz=target-v[:,2]
    line=np.polyfit(p[MID,1],p[MID,0],1);center=np.polyval(line,p[:,1])
    q=p.copy();q[:,0]-=center;r=q.copy();r[:,0]*=-1
    cost=np.sum(((q[:,None,:]-r[None,:,:])*[1,1.2,.25])**2,axis=2)
    _,mirror=linear_sum_assignment(cost)
    if not np.all(mirror[mirror]==np.arange(468)):raise ValueError('Bilateral matching was ambiguous')
    edges=np.unique(np.sort(np.vstack([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]),axis=1),axis=0)
    row=np.r_[edges[:,0],edges[:,1]];col=np.r_[edges[:,1],edges[:,0]]
    adj=coo_matrix((np.ones(len(row)),(row,col)),shape=(468,468)).tocsr()
    degree=np.asarray(adj.sum(1)).ravel()
    lap=eye(468)-coo_matrix((1/np.maximum(degree[row],1),(row,col)),shape=(468,468)).tocsr()
    # Solve one depth displacement per vertex along the approved camera ray.
    # Every x/y projection in that camera is unchanged, including the silhouette.
    reflection=np.array([-1.,1.,1.]);E=[];rhs=[]
    for i,j in enumerate(mirror):
        if i>j:continue
        for k in range(3):
            e=np.zeros(468);e[i]+=ray[k];e[j]-=reflection[k]*ray[k]
            E.append(e);rhs.append(-(q[i,k]-reflection[k]*q[j,k]))
    from scipy.sparse import csr_matrix
    sym=csr_matrix(np.array(E))
    # Depth estimates are a prior, not ground truth. Smooth displacement and penalize extremes.
    M=vstack([eye(468)*1.7,eye(468)*.28,lap*2.1,sym*.85]).tocsr()
    b=np.r_[np.clip(dz,-.22,.22)*1.7,np.zeros(468*2),np.array(rhs)*.85]
    delta=np.clip(lsqr(M,b,atol=1e-10,btol=1e-10)[0],-.18,.18)
    out=p+delta[:,None]*ray
    normals=np.zeros_like(out);n=np.cross(out[tri[:,1]]-out[tri[:,0]],out[tri[:,2]]-out[tri[:,0]])
    for k in range(3):np.add.at(normals,tri[:,k],n)
    normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-10)
    # Select the actual near-side source across the nose, blending gently at midline.
    # The mirrored observation is explicitly an estimate; retain the original left
    # and front textures as low-weight fallbacks for asymmetric hair and occlusion.
    data.update(positions=out.round(6).tolist(),normals=normals.round(6).tolist(),
                mirrorUV=uv[1,mirror].round(8).tolist(),
                sourceSide=(q[:,0]).round(6).tolist(),
                leftPreset=[-data['rightPreset'][0],data['rightPreset'][1],-data['rightPreset'][2]],
                unified=True)
    template=Path(__file__).with_name('reference-face-viewer.html').read_text()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(template.replace('__FACE_PAYLOAD__',json.dumps(data,separators=(',',':'))))
    err=np.max(np.abs((out@R.T)[:,:2]-v[:,:2]))
    assert err<1e-10 and np.isfinite(out).all()
    print(json.dumps({'vertices':len(p),'triangles':len(tri),'right_projection_max_displacement':float(err),
        'max_depth_displacement_eye_distance':float(np.max(np.abs(delta))),
        'median_depth_displacement_eye_distance':float(np.median(np.abs(delta))),
        'mirrored_pairs':int(sum(i<j for i,j in enumerate(mirror)))},indent=2))
if __name__=='__main__':main()
