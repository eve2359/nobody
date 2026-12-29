#!/usr/bin/env python3
"""Refine an existing generated face preview with a new right oblique reference.
Preserves all frontal x/y coordinates and topology; updates depth and texture atlas.
The input and generated HTML contain private character imagery; don't publish either.
"""
import argparse,base64,io,json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import spsolve
from PIL import Image

OVAL=[10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109]
def load_html(p):
    return json.JSONDecoder().raw_decode(p.read_text().split('const D=',1)[1])[0]
def camera_project(c,p):
    return (p@Rotation.from_rotvec(c[:3]).as_matrix().T)[:,:2]*np.exp(c[3])+c[4:6]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('preview',type=Path);ap.add_argument('side_image',type=Path);ap.add_argument('landmarks',type=Path);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    data=load_html(a.preview);p0=np.array(data['positions'],float);tri=np.array(data['triangles'])
    view=next(v for v in json.loads(a.landmarks.read_text())['views'] if v['detected'])
    pts=np.array(view['points'],float);obs=np.c_[pts[:468,0],-pts[:468,1]]
    R=np.array(view['transform'])[:3,:3].copy();R/=np.linalg.norm(R,axis=0);r=Rotation.from_matrix(R).as_rotvec()
    filter_idx=np.array([i for i in range(468) if i not in OVAL])
    q=(p0@R.T)[:,:2]
    scale=np.std(obs[filter_idx,1])/np.std(q[filter_idx,1]);t=(obs[filter_idx]-scale*q[filter_idx]).mean(0)
    start=np.r_[r,np.log(scale),t]
    # Calibrate the camera separately; normalize by image scale to avoid pixel-count bias.
    def pose_fit(p,init):
        def residual(c):
            return np.r_[(camera_project(c,p)[filter_idx]-obs[filter_idx]).ravel()/scale,(c[:3]-r)*.35,(c[3]-np.log(scale))*.25]
        return least_squares(residual,init,loss='soft_l1',f_scale=.035,max_nfev=160).x
    c0=pose_fit(p0,start)
    # Smooth the change over the connected mesh; near-side jaw and midline are retained.
    edges=np.unique(np.sort(np.vstack([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]),axis=1),axis=0)
    row=np.r_[edges[:,0],edges[:,1]];col=np.r_[edges[:,1],edges[:,0]]
    adj=coo_matrix((np.ones(len(row)),(row,col)),shape=(468,468)).tocsr()
    degree=np.asarray(adj.sum(1)).ravel()
    lap=eye(468)-coo_matrix((1/np.maximum(degree[row],1),(row,col)),shape=(468,468)).tocsr()
    # Far-side oval is often guessed by the tracker; reduce the influence of those points.
    w=np.ones(468);w[OVAL]=.8
    for i in OVAL:
        if p0[i,0]>.45:w[i]=.35
    # Nasal bridge, tip, lips and chin are important for the requested profile.
    for i in [168,6,197,195,5,4,1,2,94,0,13,14,17,200,199,175,152]:w[i]=1.4
    c=c0.copy();p=p0.copy()
    for _ in range(3):
        mat=Rotation.from_rotvec(c[:3]).as_matrix()[:2]*np.exp(c[3])/scale
        rhs=(obs-camera_project(c,p0))/scale
        dz=np.zeros(468)
        for i in range(468):
            def residual(z):return np.r_[(mat[:,2]*z[0]-rhs[i])*w[i],z[0]*.28]
            dz[i]=least_squares(residual,[0.],bounds=(-.32,.32),loss='soft_l1',f_scale=.035).x[0]
        p=p0.copy();p[:,2]+=spsolve(eye(468)+1.15*lap.T@lap,dz)
        c=pose_fit(p,c)
    normals=np.zeros_like(p);n=np.cross(p[tri[:,1]]-p[tri[:,0]],p[tri[:,2]]-p[tri[:,0]])
    for k in range(3):np.add.at(normals,tri[:,k],n)
    normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-10)
    old_img=Image.open(io.BytesIO(base64.b64decode(data['texture'].split(',')[1]))).convert('RGB')
    new_img=Image.open(a.side_image).convert('RGB')
    old_w,old_h=old_img.size;new_w,new_h=new_img.size
    atlas=Image.new('RGB',(old_w+new_w,max(old_h,new_h)),(35,38,44));atlas.paste(old_img,(0,0));atlas.paste(new_img,(old_w,0))
    aw,ah=atlas.size; uv=np.array(data['uv']);uv*=np.array([old_w,old_h]);side_uv=pts[:468,:2].copy()
    # Avoid sampling the background at partially occluded oval landmarks.
    for i in OVAL:
        inner=[j for j in adj[i].indices if j not in OVAL]
        if inner:
            toward=side_uv[inner].mean(axis=0)-side_uv[i]
            distance=np.linalg.norm(toward)
            side_uv[i]+=toward*min(.45,6/max(distance,1e-6))
    uv[1]=side_uv+np.array([old_w,0]);uv/=np.array([aw,ah])
    buf=io.BytesIO();atlas.save(buf,format='JPEG',quality=96,subsampling=0)
    angle=Rotation.from_rotvec(c[:3]).as_euler('yxz',degrees=True)
    before=float(np.sqrt(np.mean(np.sum((camera_project(c0,p0)-obs)**2,axis=1))))
    after=float(np.sqrt(np.mean(np.sum((camera_project(c,p)-obs)**2,axis=1))))
    fixed_before=float(np.sqrt(np.mean(np.sum((camera_project(c,p0)-obs)**2,axis=1))))
    assert np.max(np.abs(p[:,:2]-p0[:,:2]))<1e-12
    assert np.isfinite(p).all() and after<before
    data.update({'positions':p.round(6).tolist(),'normals':normals.round(6).tolist(),'uv':uv.round(8).tolist(),'texture':'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode(),'sheetSize':[aw,ah],'rightBox':[old_w,0,old_w+new_w,new_h],'rightPreset':angle.round(4).tolist(),'cameraYaw':[0,float(angle[0]),data['cameraYaw'][2]],'rightLabel':'新参考图'})
    template=Path(__file__).with_name('reference-face-viewer.html').read_text()
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(template.replace('__FACE_PAYLOAD__',json.dumps(data,separators=(',',':'))))
    info={'vertices':len(p),'triangles':len(tri),'front_xy_max_change':float(np.max(np.abs(p[:,:2]-p0[:,:2]))),'depth_max_change_eye_distance':float(np.max(np.abs(p[:,2]-p0[:,2]))),'right_camera_yaw_pitch_roll_degrees':angle.tolist(),'reprojection_rms_px_before':before,'reprojection_rms_px_after':after,'reprojection_rms_px_before_at_final_camera':fixed_before,'reference_image_size':[new_w,new_h]}
    a.out.with_suffix('.json').write_text(json.dumps(info,indent=2)); print(json.dumps(info))
if __name__=='__main__':main()
