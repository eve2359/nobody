# Character V2 — reference-sheet geometry and groom experiment

V2 supersedes the conservative V1 portrait. The source image is not published.
The front and right profile panels were manually annotated and independently
scaled to Nobody's head coordinates. Eighteen points guide the nose, mouth,
lower face and cheeks. A compact radial displacement field preserves the
mesh connectivity and 58-year rest shape; the eye-contact area is protected.

- Front/profile geometry: narrower nose, mouth and cheek contour; shorter
  lower face, adjusted chin projection and jaw angle.
- Groom: central part, swept-back right temple, longer loose left fringe
  and neck-length rear strands. Uses the existing strand roots and shader;
  it does not yet contain a modeled braid.
- Still missing: explicit braid and hairline geometry, reference skin and
  iris materials, garment and gold embroidery. The original shirt remains.
  This is a manually fitted approximation, not a 3D reconstruction from
  calibrated photographs.

## Run
```sh
git switch character-v1
git pull --ff-only
npm run dev
```
Open http://127.0.0.1:5510/?lang=zh&yas=24&hafif=1.

## Local verification
TypeScript and Vite build passed. CPU geometry test passed (165,855 vertices,
329,984 triangles; CPU/GPU age-delta reconstruction error 1.49e-8 m).
A comparison with the unmodified young mesh measured RMS distance to the
18 manual landmark targets of 11.63 mm before and 2.23 mm after;
zero triangles with reversed normals relative to that baseline in this test.
These are geometric checks, not an identity/likeness score or a GPU visual
test. The local environment does not have a usable WebGPU browser; shader
runtime, interactive physics, appearance and actual Mac performance remain
unverified. V1 is retained in the branch history for rollback.
