/**
 * Character V2: manually annotated reference-sheet fitting, in millimetres.
 * Independent orthographic front/profile calibrations; not photogrammetry.
 * The targets are approximate (the two drawings do not share a camera).
 * Keep topology, eyelid sphere and 58-year rest mesh intact.
 */
export const CHARACTER_AGE = 24;
type V3 = [number, number, number];
type Guide = { name: string; source: V3; target: V3 };
const frontY = (p: number) => 16 + (240.5 - p) / 1.08;
const sideZ = (p: number) => 6 + (p - 550) / 1.03;
const fx = (p: number) => (p - 124) / 1.08;
const guides: Guide[] = [];
function mid(name: string, source: V3, front: number, side: number) {
  guides.push({ name, source, target: [source[0] * 0.25, frontY(front), sideZ(side)] });
}
function pair(name: string, source: V3, x: number, y: number, z = source[2]) {
  for (const s of [-1, 1]) guides.push({name: name + (s > 0 ? '_L' : '_R'), source: [s*source[0],source[1],source[2]], target: [s*fx(x),y,z]});
}
mid('prn',[1,-19.4,126.4],281,667);
mid('sn',[-0.2,-30,108.2],293,647);
mid('ls',[0.7,-47.8,107.8],307,649);
mid('sto',[0.9,-53.3,99.2],311,641);
mid('li',[0.7,-61.2,104.9],321,645);
mid('sl',[-2.3,-71.2,101.3],330,638);
mid('pg',[-4.3,-82.7,104],337,637);
mid('me',[-5.9,-95.2,96.3],347,625);
pair('al',[19.9,-22.5,94.3],140,frontY(287));
pair('ch',[27.1,-55.1,88.4],151,frontY(313));
pair('zy',[69.9,-5.1,34.6],187,-5.1);
pair('go',[55.3,-67.0,10.1],175,-60,17);
pair('masseter',[61.3,-46.4,25.1],178,-42);
function lock(source: V3) { guides.push({name:'fixed',source,target:[...source]}); }
for (const s of [-1,1]) {
  lock([s*16,12.5,85]); lock([s*32,16,87]); lock([s*45,15,78]);
  lock([s*77,-5,6]); lock([s*42,-118,12]); lock([s*44,51,81]);
}
lock([0,25.5,99.5]); lock([0,59,89]); lock([0,-120,35]);
export const PORTRAIT_GUIDES = guides;

const R = 48;
const kernel = (a: V3,b: V3) => {
  const r = Math.hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2])/R;
  return r >= 1 ? 0 : (1-r)**4*(4*r+1);
};
// Fit a compactly supported radial field, with a small regularization term.
const n=guides.length;
const matrix=guides.map((a,i)=>[...guides.map((b,j)=>kernel(a.source,b.source)+(i===j?0.025:0)),...a.target.map((v,k)=>v-a.source[k])]);
for(let i=0;i<n;i++){
  let pivot=i;
  for(let k=i+1;k<n;k++) if(Math.abs(matrix[k][i])>Math.abs(matrix[pivot][i])) pivot=k;
  [matrix[i],matrix[pivot]]=[matrix[pivot],matrix[i]];
  const d=matrix[i][i];
  for(let j=i;j<n+3;j++) matrix[i][j]/=d;
  for(let k=0;k<n;k++) if(k!==i){const d=matrix[k][i];for(let j=i;j<n+3;j++) matrix[k][j]-=d*matrix[i][j];}
}
const weights=matrix.map(a=>a.slice(n));
const smooth=(a:number,b:number,x:number)=>{const t=Math.max(0,Math.min(1,(x-a)/(b-a)));return t*t*(3-2*t);};
export function fitYoungPortrait(positions: Float64Array): void {
  for(let i=0;i<positions.length;i+=3){
    const x=positions[i],y=positions[i+1],z=positions[i+2];
    if(y < -140 || y > 95 || z < -40) continue;
    // Do not move the globe's contact patch or the tear duct.
    const eye=smooth(12,23,Math.hypot((Math.abs(x)-31)*0.85,(y-16)*1.2,(z-84)*0.9));
    let dx=0,dy=0,dz=0;
    for(let j=0;j<n;j++){
      const w=kernel([x,y,z],guides[j].source);
      if(w){dx+=w*weights[j][0];dy+=w*weights[j][1];dz+=w*weights[j][2];}
    }
    const amount=eye*Math.min(1,17/Math.max(17,Math.hypot(dx,dy,dz)));
    positions[i]+=dx*amount; positions[i+1]+=dy*amount; positions[i+2]+=dz*amount;
  }
}
