#!/usr/bin/env python3
"""Complete the fitted reference face with a welded cranium and closed auxiliary meshes.
All original face positions, normals, UVs and textures remain unchanged in the preview.
Shell anatomy is estimated from the reference proportions, not a scanned skull.
"""
import argparse, json, collections
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
def outward(verts,tri,center):
    out=[]
    for a,b,c in tri:
        v=np.array([verts[a],verts[b],verts[c]])
        if np.dot(np.cross(v[1]-v[0],v[2]-v[0]),v.mean(0)-center)<0:b,c=c,b
        out.append([int(a),int(b),int(c)])
    return out
def normals(v,t):
    v=np.array(v);t=np.array(t);n=np.zeros_like(v,dtype=float)
    N=np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]])
    for k in range(3):np.add.at(n,t[:,k],N)
    n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12)
    return n
def loft(rings,cap0=True,cap1=True):
    v=[p for ring in rings for p in ring];n=len(rings[0]);t=[]
    for i in range(len(rings)-1):
        for j in range(n):
            a=i*n+j;b=i*n+(j+1)%n;c=(i+1)*n+j;d=(i+1)*n+(j+1)%n;t.extend([[a,b,c],[b,d,c]])
    if cap0:
        k=len(v);v.append(np.mean(rings[0],axis=0).tolist());t.extend([[k,(i+1)%n,i] for i in range(n)])
    if cap1:
        k=len(v);v.append(np.mean(rings[-1],axis=0).tolist());s=(len(rings)-1)*n;t.extend([[k,s+i,s+(i+1)%n] for i in range(n)])
    return np.array(v),t
def add_mesh(allv,allt,allcolors,allparts,v,t,colors,part,center):
    off=len(allv);allv.extend(np.asarray(v).tolist());tt=np.array(t);vv=np.array(v);volume=np.sum(np.einsum("ij,ij->i",vv[tt[:,0]],np.cross(vv[tt[:,1]],vv[tt[:,2]])))/6
    if volume<0:tt=tt[:,[0,2,1]]
    allt.extend((tt+off).tolist())
    allcolors.extend(np.asarray(colors).tolist());allparts.extend([part]*len(v))
def ear(sign):
    # Helix ring, recessed concha, antihelix and rear shell.
    N=48;th=np.arange(N)*2*np.pi/N
    rings=[];colors=[]
    for frac,xbase in [(0.08,1.023),(.20,1.030),(.36,1.043),(.49,1.067),(.62,1.085),(.76,1.103),(.86,1.160),(.94,1.169),(1.0,1.125),(.89,1.016),(.62,.93),(.26,.925)]:
        y=.065+frac*.405*np.sin(th)
        z=-.76+frac*(.25*np.cos(th)*(.79+.21*np.sin(th))+.10*np.sin(th))
        # Outer ear rim sweeps outward more towards the back. An interior raised arc forms the antihelix.
        side=xbase+frac*(.065*(-np.cos(th))+.015*np.sin(th))
        # Antihelix and tragus localized raised regions, rather than uniform concentric rings.
        if .36<=frac<=.76:side+=.052*np.exp(-((np.cos(th)+.37)/.38)**2)*np.exp(-((frac-.58)/.22)**2)
        if .20<=frac<=.62:side+=.068*np.exp(-((np.cos(th)-.91)/.30)**2)*np.exp(-((np.sin(th)+.24)/.45)**2)
        rings.append(np.stack([sign*side,y,z],axis=1))
        col=np.tile(np.array([164,106,91],float) if frac<.45 else np.array([190,137,120],float),(N,1))
        if frac<.45:col-=np.maximum(0,-np.cos(th))[:,None]*[16,9,6]
        colors.extend(col)
    v,t=loft(rings);colors.extend([[150,94,82],[177,119,104]])
    return v,t,np.array(colors)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('preview',type=Path);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    D=json.JSONDecoder().raw_decode(a.preview.read_text().split('const D=',1)[1])[0]
    p=np.array(D['positions']);tri=np.array(D['triangles']);counts=collections.Counter(tuple(sorted(e)) for t in tri for e in zip(t,np.roll(t,-1)))
    directed=[(int(i),int(j)) for t in tri for i,j in zip(t,np.roll(t,-1)) if counts[tuple(sorted((i,j)))]==1]
    nxt=dict(directed);start=10;boundary=[start];x=nxt[start]
    while x!=start:
        if x in boundary:raise ValueError('Invalid boundary')
        boundary.append(x);x=nxt[x]
    assert len(boundary)==len(directed)==36
    seam=p[boundary];N=len(boundary);th=np.arctan2((seam[:,1]-.02)/1.17,seam[:,0]/1.04);sn=np.sin(th);cs=np.cos(th)
    # Profile control rings: width, crown y, lower jaw/base y, crown z, side z, underside z.
    profile=[(1.055,1.38,-1.20,.62,-.70,-.03),(1.09,1.58,-1.10,.20,-.94,-.43),(1.06,1.65,-.95,-.28,-1.15,-.85),(.93,1.52,-.80,-.85,-1.40,-1.14),(.68,1.18,-.58,-1.32,-1.58,-1.41),(.38,.70,-.17,-1.61,-1.71,-1.61),(.16,.43,.09,-1.73,-1.75,-1.72)]
    raw=[seam]
    for width,top,bottom,zt,zs,zb in profile:
        y=.22+np.where(sn>=0,(top-.22)*sn,(.22-bottom)*sn)
        z=zs+np.where(sn>=0,(zt-zs)*sn**2,(zb-zs)*sn**2)
        x=width*cs
        if len(raw)<4:
            lower=np.clip(-sn,0,1);x*=1-.08*lower
        raw.append(np.stack([x,y,z],axis=1))
    # Interpolated rings for smooth silhouette; exact seam at ring 0.
    interp=PchipInterpolator(np.arange(len(raw)),np.array(raw),axis=0)
    rings=interp(np.linspace(0,len(raw)-1,22))
    v=p.tolist();t=tri.tolist();parts=['face']*len(v)
    # Use face UV color at the border as an approximation, interpolate to neutral skin.
    from PIL import Image
    import base64,io
    photo=np.asarray(Image.open(io.BytesIO(base64.b64decode(D['newFrontTexture'].split(',')[1]))).convert('RGB'),float)
    uv=np.array(D['newFrontUV']);ij=np.clip((uv[boundary]*[photo.shape[1]-1,photo.shape[0]-1]).astype(int),[0,0],[photo.shape[1]-1,photo.shape[0]-1])
    seamcol=photo[ij[:,1],ij[:,0]]
    # Avoid extending hair, background or dark shadows as broad patches on bare scalp.
    base=np.array([198,150,130]);seamcol=np.clip(seamcol,[125,83,66],[231,190,174]);seamcol=.52*seamcol+.48*base
    colors=np.tile(base,(len(p),1)).tolist()
    for k,ring in enumerate(rings[1:],1):
        v.extend(ring.tolist());parts.extend(['cranium']*N)
        w=np.exp(-k/3.1);colors.extend((seamcol*w+base*(1-w)).tolist())
        prev=boundary if k==1 else list(range(len(p)+(k-2)*N,len(p)+(k-1)*N));cur=list(range(len(p)+(k-1)*N,len(p)+k*N))
        for j in range(N):
            z=(j+1)%N;t.extend([[prev[z],prev[j],cur[j]],[prev[z],cur[j],cur[z]]])
    pole=len(v);v.append([0,.25,-1.76]);colors.append(base.tolist());parts.append('cranium')
    for j in range(N):t.append([cur[(j+1)%N],cur[j],pole])
    skull_count=len(v);skull_tri_count=len(t)
    # Closed cranium topology check: every edge occurs twice, opposite winding.
    E=collections.Counter(tuple(sorted(e)) for tr in t for e in zip(tr,np.roll(tr,-1)))
    assert all(n==2 for n in E.values()),'Cranium is not closed'
    directedE=collections.Counter(tuple(e) for tr in t for e in zip(tr,np.roll(tr,-1)))
    assert all(directedE[(b,a)]==n for (a,b),n in directedE.items()),'Inconsistent skull winding'
    for sign in [-1,1]:
        ev,et,ec=ear(sign);add_mesh(v,t,colors,parts,ev,et,ec,'ear',np.array([sign*1.04,.055,-.76]))
    # Neck has a broad attachment inside the skull, soft taper, and closed base.
    th2=np.arange(64)*np.pi/32;rings=[]
    for y,rx,rz,zc in [(-.43,.44,.47,-.80),(-.67,.57,.56,-.77),(-.91,.64,.59,-.74),(-1.16,.60,.57,-.72),(-1.46,.57,.55,-.70),(-1.75,.65,.60,-.67),(-2.02,.72,.63,-.64)]:
        rings.append(np.stack([rx*np.cos(th2),np.full(64,y),zc+rz*np.sin(th2)],axis=1))
    nv,nt=loft(rings);nc=np.tile([180,130,111],(len(nv),1));add_mesh(v,t,colors,parts,nv,nt,nc,'neck',np.array([0,-1.35,-.69]))
    n=normals(v,t)
    # Smooth new shell normals across the seam, but keep original face normals.
    n[:len(p)]=np.array(D['normals'])
    # At the welded boundary, use the combined surface normal for smooth clay shading.
    n[boundary]=normals(v,t)[boundary]
    atlas=np.asarray(Image.open(io.BytesIO(base64.b64decode(D['texture'].split(',')[1]))).convert('RGB'),float)
    def sample(im,uv):
        xy=np.clip((np.array(uv)*[im.shape[1]-1,im.shape[0]-1]).astype(int),[0,0],[im.shape[1]-1,im.shape[0]-1])
        return im[xy[:,1],xy[:,0]]
    seamF=sample(photo,np.array(D['newFrontUV'])[boundary])
    seamR=sample(atlas,np.array(D['uv'][1])[boundary])
    seamL=sample(atlas,np.array(D['mirrorUV'])[boundary])
    for C in [seamF,seamR,seamL]:
        bg=(C[:,2]-C[:,0]>10)&(C[:,1]-C[:,0]>2)
        C[bg]=seamF[bg]
    seamWeight=np.zeros(len(v));seamColors=np.zeros((3,len(v),3))
    for k in range(len(rings)):
        idx=boundary if k==0 else list(range(len(p)+(k-1)*N,len(p)+k*N))
        seamWeight[idx]=np.exp(-k/1.5)
        for j,C in enumerate([seamF,seamR,seamL]):seamColors[j,idx]=C
    D['head']={'seamWeight':seamWeight.round(6).tolist(),'seamColors':seamColors.round(2).tolist(),'positions':np.array(v).round(6).tolist(),'normals':n.round(6).tolist(),'triangles':t,'colors':np.array(colors).round(2).tolist(),'parts':parts,'faceTriangleCount':len(tri),'skullVertexCount':skull_count,'skullTriangleCount':skull_tri_count}
    a.out.write_text(json.dumps(D,separators=(',',':')))
    print(json.dumps({'face_vertices':len(p),'face_triangles':len(tri),'welded_cranium_vertices':skull_count,'welded_cranium_triangles':skull_tri_count,'total_vertices':len(v),'total_triangles':len(t),'open_cranium_edges':sum(c==1 for c in E.values()),'face_positions_changed':False,'separate_closed_parts':['left ear','right ear','neck']},indent=2))
if __name__=='__main__':main()
