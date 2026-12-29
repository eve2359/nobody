#!/usr/bin/env python3
"""Locally run MediaPipe on a multi-view reference. No reference upload."""
import argparse, json
from pathlib import Path
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw
from mediapipe.tasks.python import BaseOptions, vision

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('image',type=Path)
    ap.add_argument('panels',type=Path,help='JSON array of named crop rectangles and optional yaw')
    ap.add_argument('--model',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    img=Image.open(a.image).convert('RGB')
    panels=json.loads(a.panels.read_text())
    a.out.mkdir(parents=True,exist_ok=True)
    options=vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(a.model),delegate=BaseOptions.Delegate.CPU),running_mode=vision.RunningMode.IMAGE,num_faces=1,min_face_detection_confidence=0.45,min_face_presence_confidence=0.45,output_facial_transformation_matrixes=True)
    results=[]
    annotated=img.copy(); draw=ImageDraw.Draw(annotated)
    with vision.FaceLandmarker.create_from_options(options) as detector:
        for panel in panels:
            name=panel['name']; l,t,r,b=panel['box']
            if not (0<=l<r<=img.width and 0<=t<b<=img.height): raise ValueError(f'Invalid crop {name}')
            crop=img.crop((l,t,r,b))
            # Upsample narrow panels so the detector sees a usable input.
            factor=max(1,512/min(crop.size))
            crop=crop.resize((round(crop.width*factor),round(crop.height*factor)),Image.Resampling.LANCZOS)
            result=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.array(crop)))
            record=dict(panel,detected=bool(result.face_landmarks))
            if result.face_landmarks:
                pts=[[l+p.x*(r-l),t+p.y*(b-t),p.z*(r-l)] for p in result.face_landmarks[0]]
                record['points']=pts
                record['transform']=result.facial_transformation_matrixes[0].tolist()
                for x,y,z in pts:
                    if l<=x<r and t<=y<b: draw.ellipse((x-1.15,y-1.15,x+1.15,y+1.15),fill=(62,255,194))
                # The z values are relative estimated depth, not real millimetres.
            results.append(record)
            print(name,len(record.get('points',[])),flush=True)
    (a.out/'landmarks.json').write_text(json.dumps({'imageSize':list(img.size),'method':'MediaPipe Face Landmarker','modelDepth':'relative, scaled to crop pixels','views':results},indent=2))
    annotated.save(a.out/'landmark-overlay.png')
    if not any(x['detected'] for x in results): raise SystemExit('No usable face found')

if __name__=='__main__':main()
