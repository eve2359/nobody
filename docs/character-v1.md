# Character v1 — experimental portrait adaptation

This branch preserves the upstream Nobody engine and MIT license. The reference was used to guide a conservative first-pass young portrait, not as a texture pasted on a face. The image is not included in this public repository.

- Default age: 24. The original age slider and URL override still work.
- Smooth lower-face taper in the 24-year keyframe. Vertex IDs, UVs, and the original 58-year physical rest mesh are preserved; CPU and GPU age deltas use the same morph.
- Experimental warm chestnut hair pigment, longer existing strands, and reduced visible beard strands around the young keyframe.
- Hair direction, braid, face landmarks, skin albedo, precise iris color and costume are not yet reconstructed from the reference. The existing young skin/eye maps, hair roots and T-shirt remain in use; beard shadow may remain.
- This is a visual approximation, not a 3D scan or a verified likeness. The original age interpolation is retained.

## Run on Mac (Node 22.12+)
```sh
npm ci
npm run dev
```
Open http://127.0.0.1:5510/?lang=zh&yas=24&hafif=1 for a lighter preview, or omit `hafif=1` for full rendering. Node 24 can run the geometry test directly.

## Verification
```sh
npm run typecheck
npm run build
node tools/test-character.mjs
```
The local TypeScript check, Vite build and CPU geometry regression passed. WebGPU shader compilation, physical interaction, likeness, and M2 frame rate have not been visually validated. The next stage should compare front, profile and rear renders with the reference, then rebuild hair guides and the garment separately.
