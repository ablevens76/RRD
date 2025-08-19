# Blender round-trip: profile→scene and export masks
PROFILE_PATH = "profiles/DAW-9Pad.json"
MASKS_OUT = "masks/masks.json"
import json, bpy, numpy as np, os
def clear_scene():
    for obj in list(bpy.data.objects): bpy.data.objects.remove(obj, do_unlink=True)
def add_plane():
    bpy.ops.mesh.primitive_plane_add(size=2.4, enter_editmode=False, location=(0,0,0))
def add_node(n):
    x,y,z = n.get("x",0)/100.0, n.get("y",0)/100.0, n.get("z",0)/100.0
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.05, enter_editmode=False, location=(x,y,z))
    bpy.context.active_object.name = n.get("id","N")
clear_scene(); add_plane()
P=json.load(open(PROFILE_PATH,"r"))
for n in P.get("nodes",[]): add_node(n)
def normalize(v): n=np.linalg.norm(v); return v/n if n>0 else v
def gs(rnd):
    out=[] 
    for v in rnd:
        w=v.copy()
        for u in out: w = w - (np.dot(w,u)/np.dot(u,u))*u
        out.append(normalize(w))
    return np.stack(out, axis=0)
K=6; M=6; rnd=[normalize(np.random.uniform(-1,1,size=K)) for _ in range(M)]
Pmat = gs(rnd)
os.makedirs(os.path.dirname(MASKS_OUT), exist_ok=True)
json.dump({"K":K,"M":M,"masks":Pmat.tolist(),"profile":P.get("name")}, open(MASKS_OUT,"w"), indent=2)
print("Wrote", MASKS_OUT)
