#!/usr/bin/env python3
"""Procedural layered chestnut hair groom for the V6 reference head.
Creates actual tapered 3D locks, a scalp cap, a three-strand temple braid,
and fine fringe strands. No face/head vertices are modified.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
rng=np.random.default_rng(731)
def norm(v):return v/max(np.linalg.norm(v),1e-9)
def boundary(phi):
    a=abs((phi+np.pi)%(2*np.pi)-np.pi)
    return np.interp(a,[0,.30,.75,1.15,1.57,2.08,2.62,np.pi],[.95,1.03,1.19,1.32,1.44,1.94,2.29,2.40])
def surface(t,f,offset=0):
    # larger volume over the swept crown, thinner near the nape
    wave=.012*np.sin(9*f+4*t)+.010*np.sin(17*f-5*t)
    rx=1.38+wave+offset;ry=1.62+offset+.035*np.maximum(0,-np.sin(f));rz=1.53+wave+offset
    return np.array([rx*np.sin(t)*np.sin(f)+.035*np.cos(t),.34+ry*np.cos(t)+.055*np.sin(f)*np.sin(t),-.43+rz*np.sin(t)*np.cos(f)])
def main():
    ap=argparse.ArgumentParser();ap.add_argument('preview',type=Path);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    D=json.JSONDecoder().raw_decode(a.preview.read_text().split('const D=',1)[1])[0];H=D['head']
    V=H['positions'];T=H['triangles'];C=H['colors'];N=H['normals'];parts=H['parts'];base_n=len(V);base_t=len(T)
    groups=[]
    def append_mesh(v,t,col,group):
        v=np.array(v,float);t=np.array(t,int)
        crown=np.clip((v[:,1]-.48)/1.25,0,1);v[:,0]*=(1+.075*crown+.04*np.clip((v[:,1]+.4)/1.1,0,1));v[:,1]+=.13*crown**1.4
        vol=np.sum(np.einsum('ij,ij->i',v[t[:,0]],np.cross(v[t[:,1]],v[t[:,2]])))/6
        if vol<0:t=t[:,[0,2,1]]
        n=np.zeros_like(v);nn=np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]])
        for k in range(3):np.add.at(n,t[:,k],nn)
        n/=np.maximum(1e-12,np.linalg.norm(n,axis=1,keepdims=True))
        off=len(V); start=len(T);V.extend(v.round(6).tolist());T.extend((t+off).tolist());C.extend(np.clip(col,0,255).round(2).tolist());N.extend(n.round(6).tolist());parts.extend(['hair']*len(v));groups.append({'name':group,'startVertex':off,'vertexCount':len(v),'startTriangle':start,'triangleCount':len(t)})
    def loft(rings):
        n=len(rings[0]);v=np.concatenate(rings).tolist();t=[]
        for i in range(len(rings)-1):
            for j in range(n):
                a=i*n+j;b=i*n+(j+1)%n;c=(i+1)*n+j;d=(i+1)*n+(j+1)%n;t.extend([[a,b,c],[b,d,c]])
        for start in [True,False]:
            k=len(v);ring=rings[0] if start else rings[-1];v.append(np.mean(ring,axis=0).tolist())
            off=0 if start else (len(rings)-1)*n
            for j in range(n):t.append([k,off+(j+1)%n,off+j] if start else [k,off+j,off+(j+1)%n])
        return v,t
    # Hair foundation follows the skull but has its own irregular front hairline and nape.
    nphi=96;ph=np.arange(nphi)*2*np.pi/nphi-np.pi;rings=[];cols=[]
    for u in np.linspace(.018,1,28):
        ring=[]
        for f in ph:
            t=u*(boundary(f)+.018*np.sin(13*f)+.013*np.cos(21*f))
            ring.append(surface(t,f,0))
            shade=.91+.09*np.sin(22*f+6*t)+.05*np.sin(51*f+9*t)
            cols.append(np.array([75,39,30])*shade)
        rings.append(np.array(ring))
    # Turn the cap edge inward before closing it, keeping the closure behind the forehead.
    inner=[]
    for f in ph:
        t=boundary(f)+.018*np.sin(13*f)+.013*np.cos(21*f)
        inner.append(surface(t*.98,f,-.16))
        cols.append([61,31,24])
    rings.append(np.array(inner))
    capv,capt=loft(rings);cols.extend([[65,32,24],[57,27,22]])
    append_mesh(capv,capt,cols,'Scalp foundation')
    # Cross sections aligned against scalp radial direction. Narrow elliptical clumps
    # have individually colored longitudinal ridges; caps close each strand mesh.
    def lock(ctrl,width,thick,base,group,steps=19,sides=10,curve=True,root=.34):
        ctrl=np.array(ctrl,float)
        if curve:
            z=np.r_[0,np.cumsum(np.linalg.norm(np.diff(ctrl,axis=0),axis=1))];z/=z[-1]
            path=CubicSpline(z,ctrl,axis=0)(np.linspace(0,1,steps))
        else:path=ctrl
        rings=[];cols=[]
        for i,u in enumerate(np.linspace(0,1,len(path))):
            p=path[i];tangent=norm(path[min(i+1,len(path)-1)]-path[max(i-1,0)])
            radial=norm(np.array([p[0]/1.3,(p[1]-.34)/1.57,(p[2]+.43)/1.53]))
            side=norm(np.cross(tangent,radial));normal=norm(np.cross(side,tangent))
            taper=max(.018,(root+(1-root)*min(u/.22,1))*(max(0,1-u)**.65+.045))
            ring=[]
            for k in range(sides):
                ang=2*np.pi*k/sides
                pos=p+side*(width*taper*np.cos(ang))+normal*(thick*taper*np.sin(ang))
                ring.append(pos)
                # Hair highlights vary across and along each ribbon, not as a flat tube.
                ridge=1+.11*np.cos(3*ang+.15)+.07*np.sin(2*ang+u*3)+.10*np.sin(np.pi*u)
                cols.append(np.array(base)*ridge)
            rings.append(np.array(ring))
        v,t=loft(rings);cols.extend([base,base]);append_mesh(v,t,cols,group)
    def color(light=0):
        a=rng.uniform(-13,16)+light
        return [74+a,40+a*.58,33+a*.48]
    # Layered locks travel from the off-center part toward the side and rear.
    # Three rows of roots create a directional, overlapping cut.
    for layer in range(3):
        for j in range(32):
            f=-np.pi+(j+.18*rng.random()+.27*layer)*2*np.pi/32
            limit=boundary(f)
            # On the front, the large swept crown is responsible for the visible hairstyle;
            # the cap-support strands end before the forehead. Rear layers end at varying heights.
            if abs(f)<.95:
                end=limit-rng.uniform(.05,.18)+(.04 if layer==0 else -.06)
                start=.12+layer*.19+rng.uniform(0,.10)
            else:
                end=limit+rng.uniform(-.02,.12)+(0.06 if abs(f)>1.9 else 0)-(.32 if layer==1 else .50 if layer==2 else 0)
                start=.12+layer*.32+rng.uniform(0,.15)
            end=max(start+.30,end)
            drift=(-.42 if f<.15 else .42)+rng.uniform(-.08,.08)
            pts=[]
            for u in np.linspace(0,1,6):
                t=start+(end-start)*u
                ph=f+drift*(1-u)**1.4
                bulge=(.028+.026*layer)*np.sin(np.pi*u)+(.024+.008*layer)
                q=surface(t,ph,bulge)
                if u>.82:
                    # lift/drop tips independently to create irregular separation
                    q+=norm(q-np.array([0,.34,-.43]))*rng.uniform(.015,.09)*(u-.82)/.18
                pts.append(q)
            lock(pts,rng.uniform(.095,.145)*(1-.09*layer),rng.uniform(.026,.046),color(),f'Layer {layer+1}',steps=22,sides=12)
    # Sculpted front sweep: large smooth locks follow a side part rather than a radial helmet.
    # Left swept wave, exposing the brow and the character's right-temple braid.
    for j in range(11):
        u=j/10
        pts=[[.30-.015*j,1.82-.025*j,.39+.039*j],
             [-.14-.025*j,1.87-.045*j,.68+.024*j],
             [-.70-.036*j,1.58-.039*j,.87+.012*j],
             [-1.10-.014*j,1.20-.028*j,.73-.027*j],
             [-1.29+.009*j,.78-.023*j,.41-.025*j]]
        lock(pts,.135+.020*np.sin(j),.049,color(7),'Left swept crown',steps=26,sides=12,root=.48)
    # Right swept front and feathered fringe, larger near the part, pointed toward temple.
    for j in range(12):
        f=j/11
        pts=[[.32+.025*j,1.82-.036*j,.47+.034*j],
             [.65+.035*j,1.78-.058*j,.75+.024*j],
             [.94+.025*j,1.48-.048*j,.88+.005*j],
             [1.20-.013*j,1.03-.043*j,.86+.008*j],
             [1.22-.039*j,.71-.051*j,.60+.014*j]]
        lock(pts,.101+.020*np.sin(f*np.pi),.048,color(8),'Right swept fringe',steps=25,sides=10,root=.45)
    # Fine directional fibers flow over the larger front waves. The curves follow
    # the same swept profiles, but their length and spacing differ naturally.
    for sideSign in [-1,1]:
        for j in range(16):
            u=j/15
            if sideSign<0:
                pts=[[.28-.20*u,1.86-.15*u,.47+.24*u],[-.18-.28*u,1.90-.23*u,.71+.17*u],[-.75-.20*u,1.58-.18*u,.90-.05*u],[-1.14-.10*u,1.22-.30*u,.70-.13*u],[-1.34+.05*u,.78-.17*u,.40-.15*u]]
            else:
                pts=[[.32+.22*u,1.86-.15*u,.49+.23*u],[.66+.23*u,1.82-.25*u,.77+.15*u],[.98+.15*u,1.50-.22*u,.91+.04*u],[1.20-.03*u,1.07-.30*u,.89+.04*u],[1.22-.35*u,.72-.30*u,.63+.11*u]]
            lock(pts,rng.uniform(.013,.026),.012,color(14),'Swept fine fibers',steps=24,sides=6,root=.55)
    # Very short swept wisps transition across the frontal hairline rather than
    # leaving a solid band of cap above the forehead.
    for j in range(26):
        f=-1.20+2.40*j/25
        if abs(f)<.13:continue
        edge=boundary(f)
        sign=-1 if f<0 else 1
        pts=[surface(edge-.40,f-sign*.24,.072),surface(edge-.22,f-sign*.14,.093),surface(edge-.05,f,.085),surface(edge+.05,f+sign*.10,.018)]
        lock(pts,rng.uniform(.025,.043),.018,color(9),'Hairline wisps',steps=16,sides=8,root=.48)
    # Loose individual bangs, at most a few across the center of the forehead.
    fringe=[
        ([[.24,1.58,.89],[.15,1.22,1.00],[.13,.81,1.02],[.20,.46,1.01],[.17,.14,.93]],.016),
        ([[.32,1.52,.87],[.30,1.17,1.00],[.28,.81,1.04],[.31,.49,1.01],[.37,.27,.96]],.013),
        ([[.16,1.56,.88],[.06,1.16,1.00],[.07,.78,1.02],[.02,.4,1.0]],.010),
        ([[1.02,1.25,.89],[1.01,.84,.96],[.92,.45,.87],[.71,.06,.80]],.041),
        ([[1.14,1.12,.87],[1.18,.70,.92],[.98,.25,.77],[.76,-.18,.60]],.054),
        ([[1.18,1.04,.84],[1.14,.65,.94],[1.05,.22,.82],[.96,-.12,.61]],.040)]
    for i,(pts,w) in enumerate(fringe):lock(pts,w,w*.4,color(6),'Loose fringe',steps=29,sides=8,root=.65)
    # A genuine three-strand helix following a temple path. Position on top of the swept hair.
    ctrl=np.array([surface(t,f,.155) for t,f in [(1.00,-.65),(1.10,-.94),(1.26,-1.22),(1.36,-1.55),(1.48,-1.83),(1.60,-2.06)]])
    z=np.r_[0,np.cumsum(np.linalg.norm(np.diff(ctrl,axis=0),axis=1))];z/=z[-1];spline=CubicSpline(z,ctrl,axis=0);ts=np.linspace(0,1,105);cent=spline(ts)
    for strand in range(3):
        pts=[]
        for i,(u,p) in enumerate(zip(ts,cent)):
            tang=norm(cent[min(i+1,len(cent)-1)]-cent[max(0,i-1)])
            rad=norm(p-np.array([0,.34,-.43]));b=norm(np.cross(tang,rad));nr=norm(np.cross(b,tang))
            phase=2*np.pi*(4.1*u+strand/3);r=.056*(.70+.30*np.sin(np.pi*u))
            pts.append(p+r*(b*np.cos(phase)+nr*np.sin(phase)))
        lock(pts,.045,.043,color(5+strand*3),'Temple braid',steps=len(pts),sides=10,curve=False,root=.8)
    # Lower nape and side feathers break up the scalp outline.
    for j in range(34):
        f=rng.uniform(1.45,4.82);f=(f+np.pi)%(2*np.pi)-np.pi
        end=boundary(f);pts=[]
        for u in np.linspace(0,1,5):
            t=end-.48+.64*u;ph=f+rng.uniform(-.024,.024);p=surface(t,ph,.05+.09*np.sin(np.pi*u));p[1]-=.12*u**2;p[0]+=.10*np.sign(p[0])*u**2;p[2]-=.08*u**2
            pts.append(p)
        lock(pts,rng.uniform(.07,.115),.035,color(-1),'Nape feathers',steps=16,sides=8)
    # Fine flyaways provide silhouette variation, without spending millions of triangles.
    for j in range(64):
        f=rng.uniform(-np.pi,np.pi);e=boundary(f);start=rng.uniform(.28,max(.35,e-.27));end=min(e+.12,start+rng.uniform(.4,.8))
        pts=[]
        for u in np.linspace(0,1,5):
            p=surface(start+(end-start)*u,f+.14*u,.105+.045*np.sin(np.pi*u));p+=norm(p-[0,.34,-.43])*.03*u**2;pts.append(p)
        lock(pts,rng.uniform(.008,.018),.010,color(17),'Fine flyaways',steps=17,sides=6)
    H['seamWeight'].extend([0]*(len(V)-base_n))
    for seq in H['seamColors']:seq.extend([[0,0,0]]*(len(V)-base_n))
    H['hairStartVertex']=base_n;H['hairStartTriangle']=base_t;H['hairGroups']=groups
    D['hairGroom']={'style':'swept layered chestnut hair with three-strand temple braid','hairVertices':len(V)-base_n,'hairTriangles':len(T)-base_t,'editableGroups':len(groups)}
    a.out.write_text(json.dumps(D,separators=(',',':')))
    print(json.dumps({'headVertices':base_n,'headTriangles':base_t,**D['hairGroom'],'totalVertices':len(V),'totalTriangles':len(T)},indent=2))
if __name__=='__main__':main()
