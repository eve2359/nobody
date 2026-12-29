# Reference-driven face preview (isolated test, not Nobody V4)

The user's V3 screenshot showed age 24 and an unsatisfactory original
identity. This experiment deliberately separates verification of visual
likeness from the upstream rig. It does not change Nobody's runtime.

Run the existing MediaPipe detector first, then:

```sh
python tools/preview-reference-face.py reference.webp /tmp/detect/landmarks.json --out /tmp/Reference-face-3D.html
```

The generator uses 468 face landmarks, Delaunay triangulation clipped to
the face oval, three weak-perspective view cameras, regularized
multi-view depth refinement, and direct texture coordinates from the
three images. It creates a standalone WebGL2 preview and a JSON report.
For the private reference: 468 vertices, 898 triangles, estimated
cameras 0/38.5/-33.5 degrees. A CPU rasterizer rendered front, 32-degree
and clay views for inspection; browser GPU execution was not verified
because Chromium installation failed. The JavaScript syntax check passed.

This is a static face surface, not a full head, photogrammetric scan,
animation rig, eye or hair replacement. It includes baked-in original
lighting and has view-edge blending artifacts; it requires retopology,
skin material reconstruction and rig retargeting before replacing
Nobody's original face. The generated HTML contains the reference image,
therefore keep it private. No reference pixels are committed here.
