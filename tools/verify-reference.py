#!/usr/bin/env python3
"""Compare actual exported geometry and calibrated image observations."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

def main():
    p=argparse.ArgumentParser()
    for n in ['baseline','fitted','landmarks','fit']:p.add_argument(n,type=Path)
    a=p.parse_args()
    report=json.loads(a.fit.read_text()); mp=json.loads(a.landmarks.read_text())
    def verts(d):return np.fromfile(d/'vertices.f32',np.float32).reshape(-1,3)*1000
    v1,v2=verts(a.baseline),verts(a.fitted)
    tri=np.fromfile(a.fitted/'triangles.u32',np.uint32).reshape(-1,3)
    assert v1.shape==v2.shape and np.isfinite(v2).all()
    assert np.array_equal(tri,np.fromfile(a.baseline/'triangles.u32',np.uint32).reshape(-1,3))
    def normal(v):return np.cross(v[tri[:,1]]-v[tri[:,0]],v[tri[:,2]]-v[tri[:,0]])
    n1,n2=normal(v1),normal(v2)
    mask=np.linalg.norm(n1,axis=1)>1e-5
    flipped=int(np.sum((np.sum(n1*n2,axis=1)<0)&mask))
    i=np.array([c['meshIndex'] for c in report['controls']]); ids=np.array([c['mediapipeIndex'] for c in report['controls']])
    def rms(v):
        errors=[]
        for cam in report['views']:
            view=next(v for v in mp['views'] if v['name']==cam['name'])
            obs=np.array(view['points'])[ids,:2].copy();obs[:,1]*=-1
            proj=(v[i]@Rotation.from_rotvec(cam['rotation']).as_matrix().T)[:,:2]*cam['scale']+cam['translation']
            errors.append(np.sum((proj-obs)**2,axis=1))
        return float(np.sqrt(np.mean(np.concatenate(errors))))
    r={'vertices':len(v2),'triangles':len(tri),'normalReversals':flipped,
       'beforeRmsPx':rms(v1),'afterRmsPx':rms(v2),'maxDisplacementMm':float(np.max(np.linalg.norm(v2-v1,axis=1)))}
    print(json.dumps(r,indent=2))
    assert flipped==0, 'Unsafe triangle normal reversal'
    assert r['afterRmsPx']<r['beforeRmsPx'], 'Fit did not improve mapped reprojection'
if __name__=='__main__':main()
