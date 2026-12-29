# V3 — image-driven face fitting

This stage connects real local MediaPipe Face Landmarker inference to Nobody:
1. Crop the supplied multiview reference into individual panels.
2. Detect 478 landmarks per usable panel (inference is local, CPU).
3. Estimate weak-perspective cameras for front and oblique views, and
   fit mapped semantic points using robust least-squares.
4. Generate a compact radial displacement field with rig-preserving limits.
5. Apply it to the 24-year keyframe, retaining V2, vertex/UV/triangle IDs,
   and the upstream 58-year rest shape.

**Tested with the user's private reference:** 5/10 panels returned 478
landmarks each; 3 reliable front/oblique views used in the fit, 2 profile
detections excluded because hidden-side landmarks are inferred.
49 semantic/curve controls. Actual exported V3 geometry measured RMS
reprojection of 4.96 px versus 7.35 px in V2, at the fixed fitted cameras.
This is a training-control fit, not an independent likeness score.
165,855 vertices; 329,984 triangles; zero reversed triangle normals
relative to V2 in this check. A conservative eye-contact lock was needed
to preserve existing eyeballs and lids. Hair, clothing, iris and skin
materials are still the previous version; they require dedicated work.
GPU appearance and interaction are not yet verified on the user's Mac.

The original image, 478-point JSON, and third-party model assets are
not committed. 3DDFA_V2 was evaluated but not integrated:
its bundled BFM2009 data is explicitly academic-use-only
(see its bfm/readme.md). Do not distribute its assets or use them for
non-academic projects without permission.

## Reuse pipeline (developers)

Node 24; Python 3.12. Use a Python virtual environment for the preprocessing
dependencies (MediaPipe 0.10.32, NumPy, SciPy, Pillow). Obtain the official
Face Landmarker task model from Google:
https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
SHA256 for the tested model: 64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff.
Check model terms before redistribution. Preprocess images on your own
machine; they are not sent to a remote inference API.

Copy/edit tools/reference-panels.example.json for a new sheet:
crop boxes are image pixels and yaw is the expected approximate view angle.
The front panel must be named front. Use one or more oblique views.

```sh
node tools/export-reference-mesh.mjs /tmp/base --v2-baseline
python tools/reference-landmarks.py reference.webp panels.json --model face_landmarker.task --out /tmp/detect
python tools/fit-reference.py /tmp/detect/landmarks.json /tmp/base --out /tmp/fit
# Review the overlay and fit.json before replacing the compiled character data.
cp /tmp/fit/image-reference-data.ts src/character/image-reference-data.ts
node tools/export-reference-mesh.mjs /tmp/fitted
python tools/verify-reference.py /tmp/base /tmp/fitted /tmp/detect/landmarks.json /tmp/fit/fit.json
npm run typecheck
npm run build
node tools/test-character.mjs
```

The runtime contains only the generated displacement field (~3 KB source),
not the AI inference engine. The Vite build creates a standalone HTML.
