/** Multi-view image fit (MediaPipe -> regularized RBF), on top of V2.
 *  Uses existing mesh topology and leaves 58-year rest mesh intact.
 *  No inference model or original image is needed at runtime.
 */
import {IMAGE_REFERENCE_RADIUS,IMAGE_REFERENCE_CENTERS,IMAGE_REFERENCE_WEIGHTS} from './image-reference-data.ts';
let enabled=true;
export function setImageReferenceEnabled(value:boolean):void { enabled=value; }
export function fitImageReference(p:Float64Array):void {
  if(!enabled)return;
  const R=IMAGE_REFERENCE_RADIUS;
  for(let i=0;i<p.length;i+=3){
    const x=p[i],y=p[i+1],z=p[i+2];
    if(y<-125||y>100||z<-30)continue;
    let dx=0,dy=0,dz=0;
    for(let j=0;j<IMAGE_REFERENCE_CENTERS.length;j++){
      const c=IMAGE_REFERENCE_CENTERS[j],a=x-c[0],b=y-c[1],d=z-c[2];
      const r2=(a*a+b*b+d*d)/(R*R);
      if(r2>=1)continue;
      const r=Math.sqrt(r2),t=1-r,k=t*t*t*t*(4*r+1),w=IMAGE_REFERENCE_WEIGHTS[j];
      dx+=k*w[0];dy+=k*w[1];dz+=k*w[2];
    }
    // The original eyeballs and lid-contact topology are kept fixed until
    // an explicit eye-rig reconstruction is validated.
    const eyeDistance=Math.hypot((Math.abs(x)-31)*0.85,(y-16)*1.2,(z-84)*0.9);
    const t=Math.max(0,Math.min(1,(eyeDistance-20)/12));
    const cap=t*t*(3-2*t)*Math.min(1,10/Math.max(10,Math.hypot(dx,dy,dz)));
    p[i]+=cap*dx;p[i+1]+=cap*dy;p[i+2]+=cap*dz;
  }
}
