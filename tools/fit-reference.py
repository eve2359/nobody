#!/usr/bin/env python3
"""Fit a Nobody mesh to MediaPipe observations using weak-perspective cameras.
Needs NumPy/SciPy, not the inference model. Source points are V2 mesh mm.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

# Stable semantic correspondences, not arbitrary nearest-neighbour indices.
MAP={'se':168,'rhi':197,'supratip':5,'prn':4,'sn':2,'ls':0,'sto':13,'li':17,'sl':200,'pg':199,'me':152,
     'al_R':98,'al_L':327,'ch_R':61,'ch_L':291,
     'en_R':133,'ex_R':33,'ps_R':159,'pi_R':145,'en_L':362,'ex_L':263,'ps_L':386,'pi_L':374,
     'kas_ic_R':107,'kas_orta_R':105,'kas_dis_R':70,'kas_ic_L':336,'kas_orta_L':334,'kas_dis_L':300,
     'zy_R':93,'zy_L':323,'go_R':172,'go_L':397,'cene_yan_R':150,'cene_yan_L':379,
     'cph_R':37,'cph_L':267,'ust_dudak_orta_R':39,'ust_dudak_orta_L':269,'alt_dudak_orta_R':84,'alt_dudak_orta_L':314}
# These curves are sampled at their interior landmarks; endpoints use named vertices.
CURVES={
 'kapak_ust_on_R':[158,160], 'kapak_alt_on_R':[153,144],
 'kapak_ust_on_L':[385,387], 'kapak_alt_on_L':[380,373],
}
def camera(p, xyz):
    R=Rotation.from_rotvec(p[:3]).as_matrix()
    return (xyz@R.T)[:,:2]*np.exp(p[3])+p[4:6]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('landmarks',type=Path);ap.add_argument('mesh',type=Path);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    data=json.loads(a.landmarks.read_text());mesh=json.loads((a.mesh/'mesh.json').read_text())
    verts=np.fromfile(a.mesh/'vertices.f32',np.float32).reshape(-1,3).astype(float)*1000
    names=list(MAP); ids=[MAP[n] for n in names]; indices=[mesh['indices'][n] for n in names]
    for curve,mpids in CURVES.items():
        c=mesh['curves'][curve]
        for frac,mpid in zip([0.34,0.72],mpids):
            names.append(curve+str(frac));ids.append(mpid);indices.append(c[round((len(c)-1)*frac)])
    source=verts[indices]
    # Exclude profiles from camera fitting since hidden eye landmarks are inferred.
    views=[v for v in data['views'] if v['detected'] and abs(v.get('yaw',0))<=55]
    front=next((v for v in views if v['name']=='front'),None)
    if front is None or len(views)<2: raise ValueError('Need a front and at least one oblique view')
    # Use eye spacing to set a stable mm calibration, then anchor eye height.
    f=np.array(front['points']); iris=f[[468,473],:2]
    iris_x=float(np.mean(iris[:,0])); iris_y=float(np.mean(iris[:,1]))
    scale=float(abs(iris[1,0]-iris[0,0])/64)
    c0=np.array([0.,0.,0.,np.log(scale),iris_x,-iris_y-16*scale])
    # y is up in model coordinates; negate image y.
    observations=[];cams=[];cam_report=[]
    # Fit cameras primarily using midface interior, not silhouette or eyebrows.
    stable=np.array([not (n.startswith(('zy','go','cene','kas','kapak')) or n=='me') for n in names])
    for view in views:
        obs=np.array(view['points'])[ids,:2].copy();obs[:,1]*=-1
        if view is front:p=c0
        else:
            R=np.array(view['transform'])[:3,:3]
            R/=np.linalg.norm(R,axis=0)
            r=Rotation.from_matrix(R).as_rotvec()
            # A calibrated weak-perspective transform, initialized by the detector pose.
            rot=Rotation.from_rotvec(r).as_matrix()
            sp=(source@rot.T)[:,:2]
            s=np.std(obs[stable,1])/max(np.std(sp[stable,1]),1e-3)
            t=np.mean(obs[stable]-s*sp[stable],axis=0)
            init=np.r_[r,np.log(s),t]
            def residual(p):
                return np.r_[(camera(p,source)[stable]-obs[stable]).ravel(),
                     (p[:3]-r)*10,(p[3]-np.log(s))*10]
            p=least_squares(residual,init,loss='soft_l1',f_scale=3,max_nfev=200).x
        cams.append(p);observations.append(obs)
        cam_report.append({'name':view['name'],'scale':float(np.exp(p[3])),'rotation':p[:3].tolist(),'translation':p[4:6].tolist()})
    # Solve 3D target positions from all images, with stronger front-plane confidence
    # and regularized depth. Per-feature displacement limits preserve the existing rig.
    matrices=[Rotation.from_rotvec(p[:3]).as_matrix()[:2]*np.exp(p[3]) for p in cams]
    targets=source.copy()
    for i,n in enumerate(names):
        src=source[i]
        A=np.vstack(matrices); b=np.concatenate([o[i]-p[4:6] for o,p in zip(observations,cams)])
        # Front and oblique views have different portrait cameras; Huber loss limits outliers.
        weights=np.array([1.6 if v is front else 1.0 for v in views]).repeat(2)
        reg=np.array([.32,.32,.65])
        def resid(q):return np.r_[(A@q-b)*weights,(q-src)*reg]
        q=least_squares(resid,src,loss='soft_l1',f_scale=3,max_nfev=80).x
        delta=q-src
        if n.startswith(('en','ex','ps','pi','kapak')):
            # Preserve the physical eyeballs. Actual gap is re-checked in the engine.
            delta[2]=np.clip(delta[2],-1.2,1.2)
            lim=3.8
        elif n.startswith('kas'): lim=8
        else:lim=10
        targets[i]=src+delta*min(1.,lim/max(np.linalg.norm(delta),1.e-6))
    # Compact radial field with protective stationary anchors.
    fixed=np.array([[s*77,-5,6] for s in (-1,1)]+[[s*38,-115,15] for s in (-1,1)]+[[0,65,87],[0,-115,35],[0,75,-20]])
    centers=np.vstack([source,fixed])
    delta=np.vstack([targets-source,np.zeros_like(fixed)])
    radius=35.
    def kernel(x):
        r=np.minimum(x/radius,1.)
        return (1-r)**4*(4*r+1)
    gram=kernel(np.linalg.norm(centers[:,None]-centers[None,:],axis=2))
    weights=np.linalg.solve(gram+np.eye(len(centers))*.055,delta)
    # Evaluate actual radial deformation, not the requested positions.
    pred=source+kernel(np.linalg.norm(source[:,None]-centers[None,:],axis=2))@weights
    def rms(x):
        return float(np.sqrt(np.mean(np.concatenate([np.sum((camera(p,x)-o)**2,axis=1) for p,o in zip(cams,observations)]))))
    report={'views':cam_report,'controlCount':len(names),'initialReprojectionRmsPx':rms(source),'fittedReprojectionRmsPx':rms(pred),'maximumControlShiftMm':float(np.max(np.linalg.norm(pred-source,axis=1))),
      'controls':[{'name':n,'meshIndex':i,'mediapipeIndex':j,'source':s.tolist(),'target':t.tolist(),'fitted':q.tolist()} for n,i,j,s,t,q in zip(names,indices,ids,source,targets,pred)],'radiusMm':radius,'centers':centers.tolist(),'weights':weights.tolist()}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'fit.json').write_text(json.dumps(report,indent=2))
    (a.out/'image-reference-data.ts').write_text('// Generated by tools/fit-reference.py; positions in mm. No source pixels.\nexport const IMAGE_REFERENCE_RADIUS = '+str(radius)+';\nexport const IMAGE_REFERENCE_CENTERS = '+json.dumps(centers.round(5).tolist(),separators=(',',':'))+';\nexport const IMAGE_REFERENCE_WEIGHTS = '+json.dumps(weights.round(5).tolist(),separators=(',',':'))+';\n')
    print(f"{len(names)} controls, {len(views)} views; reprojection RMS {rms(source):.2f} -> {rms(pred):.2f} px")
if __name__=='__main__':main()
