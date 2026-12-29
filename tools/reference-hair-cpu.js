/* CPU rasterizer: perspective-free multi-view face mesh, no WebGL requirement.
 * The same 468 vertices and z-buffer are used at every angle. */
function renderHairCPU(D, atlas, eyes, angles, size=440, clay=false, frontPhoto=null, showHair=true) {
  const rad=Math.PI/180, [yaw,pitch,roll]=angles.map(x=>x*rad);
  const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch),cr=Math.cos(roll),sr=Math.sin(roll);
  function rot(p){let x=cy*p[0]+sy*p[2],y=p[1],z=-sy*p[0]+cy*p[2];let yy=cp*y-sp*z,zz=sp*y+cp*z;return [cr*x-sr*yy,sr*x+cr*yy,zz];}
  const H=D.head,positions=H.positions; const v=positions.map(rot), normals=H.normals.map(rot), zoom=.425, offset=-.02, xy=v.map(p=>[(p[0]*zoom+1)*size/2,(1-(p[1]-offset)*zoom)*size/2]);
  const out=new Uint8ClampedArray(size*size*4),depth=new Float32Array(size*size);depth.fill(-Infinity);
  for(let i=0;i<out.length;i+=4){out[i]=36;out[i+1]=38;out[i+2]=43;out[i+3]=255;}
  const clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x));
  const sm=(a,b,x)=>{let t=clamp((x-a)/(b-a));return t*t*(3-2*t)};
  const mix=(a,b,t)=>[a[0]+(b[0]-a[0])*t,a[1]+(b[1]-a[1])*t,a[2]+(b[2]-a[2])*t];
  const bg=c=>sm(.025,.085,(c[2]-c[0])/255)*sm(0,.04,(c[1]-c[0])/255);
  const q=sm(.12,yaw>0?Math.max(.13,Math.abs((D.rightPreset||[37.2])[0])*rad):.65,Math.abs(yaw));
  const tex=atlas.data,tw=atlas.width,th=atlas.height,uv=D.uv,mirrorUV=D.mirrorUV||uv[1],sourceSide=D.sourceSide||D.positions.map(p=>p[0]);
  const get=(u,w,shift=0)=>{let U=clamp(u[0]-shift,0,1),V=clamp(u[1],0,1),i=(Math.floor(V*(th-1))*tw+Math.floor(U*(tw-1)))*4;return [tex[i],tex[i+1],tex[i+2]];};
  const light=[-.35,.7,1],ll=Math.hypot(...light);
  for(let ti=0;ti<H.triangles.length;ti++){const ix=H.triangles[ti],shell=ti>=H.faceTriangleCount,hair=H.hairStartTriangle!==undefined&&ti>=H.hairStartTriangle;if(hair&&!showHair)continue;
    const [ia,ib,ic]=ix, a=xy[ia],b=xy[ib],c=xy[ic],ux=b[0]-a[0],uy=b[1]-a[1],vx=c[0]-a[0],vy=c[1]-a[1],det=ux*vy-uy*vx;
    if(Math.abs(det)<1e-8)continue;
    const x0=Math.max(0,Math.floor(Math.min(a[0],b[0],c[0]))),x1=Math.min(size-1,Math.ceil(Math.max(a[0],b[0],c[0]))),y0=Math.max(0,Math.floor(Math.min(a[1],b[1],c[1]))),y1=Math.min(size-1,Math.ceil(Math.max(a[1],b[1],c[1])));
    for(let y=y0;y<=y1;y++)for(let x=x0;x<=x1;x++){
      const dx=x+.5-a[0],dy=y+.5-a[1],wb=(dx*vy-dy*vx)/det,wc=(ux*dy-uy*dx)/det,wa=1-wb-wc;
      if(Math.min(wa,wb,wc)<-1e-6)continue;
      const k=y*size+x,z=wa*v[ia][2]+wb*v[ib][2]+wc*v[ic][2];if(z<=depth[k])continue;depth[k]=z;
      const scalar=(arr)=>wa*arr[ia]+wb*arr[ib]+wc*arr[ic],coord=(arr)=>[wa*arr[ia][0]+wb*arr[ib][0]+wc*arr[ic][0],wa*arr[ia][1]+wb*arr[ib][1]+wc*arr[ic][1]];
      let rgb;
      if(shell||clay){let nn=[0,1,2].map(j=>wa*normals[ia][j]+wb*normals[ib][j]+wc*normals[ic][j]);let L=.37+.63*Math.max(0,(nn[0]*light[0]+nn[1]*light[1]+nn[2]*light[2])/Math.max(1e-8,Math.hypot(...nn)*ll));if(clay)rgb=[189*L,194*L,204*L];else if(hair){const nl=Math.max(1e-8,Math.hypot(...nn)),diff=Math.max(0,(nn[0]*light[0]+nn[1]*light[1]+nn[2]*light[2])/(nl*ll));const shine=Math.pow(Math.max(0,(nn[0]*-.17+nn[1]*.35+nn[2]*1.45)/(nl*1.50)),12)*.17;rgb=[0,1,2].map(j=>(wa*H.colors[ia][j]+wb*H.colors[ib][j]+wc*H.colors[ic][j])*(.57+.58*diff)+shine*[101,64,44][j]);}else{const lighting=.62+.38*Math.max(0,(nn[0]*light[0]+nn[1]*light[1]+nn[2]*light[2])/Math.max(1e-8,Math.hypot(...nn)*ll));rgb=[0,1,2].map(j=>(wa*H.colors[ia][j]+wb*H.colors[ib][j]+wc*H.colors[ic][j])*lighting);if(H.seamWeight){const w=scalar(H.seamWeight),S=H.seamColors,near=yaw<0?2:1;if(w>0.001){const sc=[0,1,2].map(j=>{const front=wa*S[0][ia][j]+wb*S[0][ib][j]+wc*S[0][ic][j],side=wa*S[near][ia][j]+wb*S[near][ib][j]+wc*S[near][ic][j];return front*(1-q)+side*q;});rgb=mix(rgb,sc,w);}}}}
      else {
        const F=get(coord(uv[0])),S=get(coord(yaw<0?uv[2]:uv[1]));
        rgb=mix(F,S,q*(yaw>0?1:.9)*(1-bg(S)));
        if(D.unified){
          const M=coord(mirrorUV),O=get(coord(uv[1])),Mir=get(M),sx=scalar(sourceSide);
          const Y=wa*D.positions[ia][1]+wb*D.positions[ib][1]+wc*D.positions[ic][1],X=wa*D.positions[ia][0]+wb*D.positions[ib][0]+wc*D.positions[ic][0];
          const shared=mix(O,Mir,sm(-.07,.07,sx)),hair=sm(.46,.86,Y),off=sm(.12,.65,sx)*sm(.08,.50,Y),weight=(.88-.64*hair)*(1-bg(shared))*(1-.35*off);
          let common=mix(F,shared,weight);
          if(frontPhoto&&D.newFrontUV){const [u,v]=coord(D.newFrontUV),fx=Math.floor(clamp(u,0,.999999)*(frontPhoto.width-1)),fy=Math.floor(clamp(v,0,.999999)*(frontPhoto.height-1)),fi=(fy*frontPhoto.width+fx)*4,fd=frontPhoto.data;const color=[fd[fi],fd[fi+1],fd[fi+2]];common=mix(color,common,bg(color));}
          else if(eyes){const ex=Math.floor(clamp((X*.7+1)/2,0,.999999)*eyes.width),ey=Math.floor(clamp((1-Y*.7)/2,0,.999999)*eyes.height),ei=(ey*eyes.width+ex)*4,ed=eyes.data;common=mix(common,[ed[ei],ed[ei+1],ed[ei+2]],ed[ei+3]/255);}
          if(yaw<0){const oldL=get(coord(uv[2])),mBg=1-sm(-.025,.065,(Mir[0]-Mir[2])/255),inward=get(M,0,.012),valid=sm(.025,.09,(inward[0]-inward[2])/255),clean=mix(Mir,inward,mBg*valid),base=mix(oldL,F,bg(oldL)),left=mix(base,clean,(.91-.61*hair)*(1-mBg*(1-valid)));rgb=mix(common,left,q);}
          else rgb=mix(common,rgb,q);
        }
      }
      const o=k*4;out[o]=rgb[0];out[o+1]=rgb[1];out[o+2]=rgb[2];
    }
  }
  return {pixels:out,xy,depth};
}
if(typeof module!=='undefined')module.exports=renderHairCPU;
