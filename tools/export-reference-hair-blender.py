"""Run with Blender: blender -b --python export-reference-hair-blender.py -- payload.json output.blend output.glb
Creates the welded cranium, ears, neck and separately editable hair geometry with packed front image.
The standard Blender/glTF material uses the frontal projection; view-dependent side matching stays in the interactive HTML.
"""
import bpy,sys,json,base64,tempfile,os,math
from pathlib import Path
from mathutils import Vector
args=sys.argv[sys.argv.index('--')+1:];D=json.loads(Path(args[0]).read_text());H=D['head'];blend=Path(args[1]);glb=Path(args[2])
bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
def lin(c):
    c=max(0,min(1,c/255));return c/12.92 if c<=.04045 else ((c+.055)/1.055)**2.4
face=bpy.data.materials.new('Front reference | packed');face.use_nodes=True;face.diffuse_color=(.65,.4,.3,1)
bs=face.node_tree.nodes.get('Principled BSDF');bs.inputs['Roughness'].default_value=.82
with tempfile.NamedTemporaryFile(suffix='.png',delete=False) as f:
    f.write(base64.b64decode(D['newFrontTexture'].split(',')[1]));name=f.name
im=bpy.data.images.load(name);im.name='Frontal reference (packed)';im.pack();os.unlink(name)
tex=face.node_tree.nodes.new('ShaderNodeTexImage');tex.image=im;face.node_tree.links.new(tex.outputs['Color'],bs.inputs['Base Color'])
skin=bpy.data.materials.new('Estimated skin | vertex colors');skin.use_nodes=True;skin.diffuse_color=(.56,.32,.23,1)
bs2=skin.node_tree.nodes.get('Principled BSDF');bs2.inputs['Roughness'].default_value=.85
attr=skin.node_tree.nodes.new('ShaderNodeVertexColor');attr.layer_name='SkinColor';skin.node_tree.links.new(attr.outputs['Color'],bs2.inputs['Base Color'])
hair=bpy.data.materials.new('Chestnut hair | directional fibers');hair.use_nodes=True;hair.diffuse_color=(.11,.038,.025,1)
bh=hair.node_tree.nodes.get('Principled BSDF');bh.inputs['Roughness'].default_value=.48
if 'Anisotropic IOR Level' in bh.inputs:bh.inputs['Anisotropic IOR Level'].default_value=.35
hattr=hair.node_tree.nodes.new('ShaderNodeVertexColor');hattr.layer_name='SkinColor';hair.node_tree.links.new(hattr.outputs['Color'],bh.inputs['Base Color'])
parts=H['parts'];n=H['skullVertexCount'];nt=H['skullTriangleCount'];P=H['positions'];T=H['triangles']
# Convert from fitting coordinates (X horizontal,Y up,Z forward) to Blender (X horizontal,Y back,Z up).
def convert(v):return (v[0],-v[2],v[1])
head_indices=list(range(n))
sections=[('Head | welded face and cranium',head_indices,T[:nt],True)]
for name,indices in [('Ear.L',[i for i,v in enumerate(P) if parts[i]=='ear' and v[0]<0]),('Ear.R',[i for i,v in enumerate(P) if parts[i]=='ear' and v[0]>0]),('Neck',[i for i,v in enumerate(P) if parts[i]=='neck'])]:
    ids=set(indices);sections.append((name,indices,[t for t in T[nt:] if t[0] in ids],False))
from collections import defaultdict
hair_sections=defaultdict(lambda:([],[]))
for g in H['hairGroups']:
    ids,ts=hair_sections[g['name']];ids.extend(range(g['startVertex'],g['startVertex']+g['vertexCount']));ts.extend(T[g['startTriangle']:g['startTriangle']+g['triangleCount']])
for name,(ids,ts) in hair_sections.items():sections.append(('Hair | '+name,ids,ts,False))
for name,ids,tris,ishead in sections:
    ix={j:i for i,j in enumerate(ids)};mesh=bpy.data.meshes.new(name);mesh.from_pydata([convert(P[i]) for i in ids],[],[[ix[j] for j in t] for t in tris]);mesh.update()
    ob=bpy.data.objects.new(name,mesh);bpy.context.collection.objects.link(ob)
    mesh.materials.append(face);mesh.materials.append(skin);mesh.materials.append(hair)
    uv=mesh.uv_layers.new(name='FrontReferenceUV')
    colors=mesh.color_attributes.new(name='SkinColor',type='FLOAT_COLOR',domain='POINT')
    for local,global_i in enumerate(ids):
        col=H['colors'][global_i];w=H['seamWeight'][global_i];sc=H['seamColors'][0][global_i]
        colors.data[local].color=tuple(lin(a*(1-w)+b*w) for a,b in zip(col,sc))+(1,)
    for poly in mesh.polygons:
        poly.use_smooth=True;poly.material_index=2 if name.startswith("Hair |") else 0 if ishead and poly.index<H['faceTriangleCount'] else 1
        for li in poly.loop_indices:
            j=ids[mesh.loops[li].vertex_index];u,v=D['newFrontUV'][j] if j<len(D['positions']) else (0,0)
            uv.data[li].uv=(u,1-v)
    mesh.update()
    ob['reference_stage']='V7: geometric groom; no animation or independent eye rig'
# Set a useful opening view, camera and light for inspecting the scene if rendered.
bpy.ops.object.light_add(type='AREA',location=(3,-4,5));light=bpy.context.object;light.name='Key light';light.data.energy=450;light.data.shape='DISK';light.data.size=5
light.rotation_euler=(Vector((0,0,.0))-light.location).to_track_quat('-Z','Y').to_euler()
bpy.ops.object.light_add(type='AREA',location=(-3,-2,1));light=bpy.context.object;light.name='Fill light';light.data.energy=130;light.data.size=4;light.rotation_euler=(-light.location).to_track_quat('-Z','Y').to_euler()
bpy.ops.object.camera_add(location=(4,-8,1));cam=bpy.context.object;cam.name='Inspection camera';cam.rotation_euler=(Vector((0,.2,-.15))-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.type='ORTHO';cam.data.ortho_scale=4.9;bpy.context.scene.camera=cam
bpy.context.scene.world.color=(.16,.16,.16)
for ob in bpy.context.selected_objects:ob.select_set(False)
head=bpy.data.objects.get('Head | welded face and cranium');head.select_set(True);bpy.context.view_layer.objects.active=head
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type=='VIEW_3D':
            space=area.spaces.active;space.region_3d.view_distance=5.8;space.region_3d.view_location=(0,.25,-.12);space.region_3d.view_rotation=(Vector((0,-1,.12))).to_track_quat('Z','Y');space.shading.type='SOLID';space.shading.color_type='MATERIAL'
bpy.ops.wm.save_as_mainfile(filepath=str(blend))
# Export only meshes, without lights/camera.
bpy.ops.object.select_all(action='DESELECT')
for ob in bpy.data.objects:
    if ob.type=='MESH':ob.select_set(True)
bpy.ops.export_scene.gltf(filepath=str(glb),export_format='GLB',use_selection=True,export_materials='EXPORT')
print('V7 export complete',blend,glb)
