"""
Buff Pig - procedural Blender model (v3).

Run headless:
  blender -b --python blender/build_pig.py -- <output_dir> [--preview]

How it is built
  1. Every muscle (and face part) is a metaball ellipsoid with a tag.
  2. The metaballs are fused into one mesh and voxel-remeshed.
  3. Muscle separations are found automatically: wherever two differently
     tagged muscles contribute almost equally, a groove is pressed in.
  4. Fibre striations, veins and skin noise add fine detail.
  5. Cavity-shaded vertex colours, then export models/pig.glb + blender/pig.blend.
Coordinates: Blender Z-up, the pig faces -Y.
"""
import bpy, bmesh, math, os, sys
import numpy as np
from mathutils import Euler, Vector, Quaternion, Matrix
from mathutils.kdtree import KDTree
from mathutils.bvhtree import BVHTree

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = os.path.abspath(argv[0]) if argv else os.path.abspath(".")
PREVIEW = "--preview" in argv

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
col = scene.collection

K = 0.573  # metaball ellipsoid: visible half-extent ~= K * size (radius=1, stiffness=2, thr=0.6)

mb = bpy.data.metaballs.new("PigMB")
mb.resolution = 0.012
mb.render_resolution = 0.012
mb.threshold = 0.6
mb_obj = bpy.data.objects.new("PigBody", mb)
col.objects.link(mb_obj)

ELEMS = []   # python-side copy of every element, used for the muscle-groove pass

def E(pos, half, rot=(0, 0, 0), neg=False, mirror=False, stiff=2.0,
      tag=None, fib=None, gf=1.0):
    """Ellipsoid with centre `pos` and visible half-extents `half` (metres).

    tag  : muscle id for automatic grooves (None = filler, no grooves)
    fib  : local axis index (0/1/2) the muscle fibres run along -> striations
    gf   : groove strength factor for this element
    """
    variants = [(pos, rot, "_R")]
    if mirror:
        variants.append(((-pos[0], pos[1], pos[2]), (rot[0], -rot[1], -rot[2]), "_L"))
    for p, r, side in variants:
        q = Euler([math.radians(a) for a in r]).to_quaternion()
        p = Vector(p)
        e = mb.elements.new(type='ELLIPSOID')
        e.co = p
        e.radius = 1.0
        size = Vector([h / K for h in half])
        e.size_x, e.size_y, e.size_z = size
        e.rotation = q
        e.stiffness = stiff
        e.use_negative = neg
        ELEMS.append(dict(co=np.array(p), rot=np.array(q.to_matrix()), size=np.array(size),
                          stiff=stiff, neg=neg, gf=gf, fib=fib,
                          tag=(tag + (side if mirror else "")) if tag else None))


# ---------------------------------------------------------------- torso fillers
E((0, 0.05, 0.92), (0.40, 0.78, 0.40))                         # core
E((0, -0.55, 0.86), (0.44, 0.36, 0.42))                        # chest mass
E((0, -0.55, 1.24), (0.40, 0.38, 0.30))                        # hump
E((0, 0.05, 0.53), (0.38, 0.55, 0.20))                         # belly

# ---------------------------------------------------------------- back / neck
E((0.22, -0.66, 1.33), (0.22, 0.32, 0.20), (0, 15, 0), mirror=True, tag="trapU", fib=1)
E((0.17, -0.26, 1.35), (0.18, 0.26, 0.14), (0, 8, 0), mirror=True, tag="trapM", fib=0)
E((0.14, 0.22, 1.30), (0.15, 0.50, 0.13), mirror=True, tag="erector", fib=1)
E((0.33, -0.15, 1.28), (0.16, 0.20, 0.12), (0, 25, 0), mirror=True, tag="infra", fib=0)

# ---------------------------------------------------------------- shoulders / chest
E((0.55, -0.86, 0.98), (0.21, 0.20, 0.30), (0, 12, 0), mirror=True, tag="deltA", fib=2, gf=0.6)
E((0.71, -0.66, 1.02), (0.20, 0.24, 0.31), (0, 18, 0), mirror=True, tag="deltL", fib=2, gf=0.6)
E((0.66, -0.44, 1.02), (0.19, 0.20, 0.28), (0, 15, 0), mirror=True, tag="deltP", fib=2, gf=0.6)
E((0.23, -0.99, 0.93), (0.25, 0.16, 0.17), (0, 0, -8), mirror=True, tag="pecU", fib=0)
E((0.25, -0.95, 0.70), (0.27, 0.20, 0.22), (0, 0, -10), mirror=True, tag="pecL", fib=0)

# ---------------------------------------------------------------- front legs
E((0.62, -0.40, 0.64), (0.18, 0.20, 0.28), mirror=True, tag="triLong", fib=2)
E((0.74, -0.57, 0.66), (0.15, 0.20, 0.24), mirror=True, tag="triLat", fib=2)
E((0.56, -0.87, 0.60), (0.18, 0.17, 0.24), mirror=True, tag="biceps", fib=2, gf=0.7)
E((0.69, -0.76, 0.48), (0.12, 0.14, 0.14), mirror=True, tag="brach", fib=2, gf=0.4)
E((0.60, -0.62, 0.33), (0.13, 0.15, 0.18), mirror=True, tag="faExt", fib=2, gf=0.4)
E((0.48, -0.72, 0.33), (0.12, 0.14, 0.18), mirror=True, tag="faFlex", fib=2, gf=0.4)
E((0.53, -0.67, 0.14), (0.10, 0.11, 0.09), mirror=True)        # wrist

# ---------------------------------------------------------------- flank / abs
for i in range(5):
    E((0.57 - i * 0.012, -0.30 + i * 0.105, 0.86 - i * 0.03), (0.085, 0.05, 0.16), (0, 25, 0),
      mirror=True, tag=f"serr{i}", gf=0.8)
E((0.50, 0.00, 1.02), (0.20, 0.46, 0.34), (0, 15, 0), mirror=True, tag="lat", fib=1)
E((0.44, 0.22, 0.66), (0.15, 0.40, 0.19), mirror=True, tag="obl", fib=1)
for i in range(3):
    E((0.11, -0.42 + i * 0.2, 0.36), (0.10, 0.09, 0.06), mirror=True, tag=f"abs{i}", gf=0.8)

# ---------------------------------------------------------------- hind legs
E((0.30, 0.80, 1.05), (0.32, 0.32, 0.34), mirror=True, tag="glute", fib=0)
E((0.43, 0.50, 1.15), (0.20, 0.24, 0.20), mirror=True, tag="gmed", fib=1)
E((0.50, 0.47, 0.93), (0.12, 0.15, 0.18), mirror=True, tag="tfl", fib=2)
E((0.47, 0.93, 0.72), (0.20, 0.26, 0.32), mirror=True, tag="bfem", fib=2)
E((0.27, 1.00, 0.74), (0.16, 0.18, 0.30), mirror=True, tag="semit", fib=2)
E((0.56, 0.62, 0.66), (0.20, 0.25, 0.30), (10, 0, 0), mirror=True, tag="vlat", fib=2)
E((0.46, 0.89, 0.38), (0.13, 0.14, 0.17), mirror=True, tag="calf", fib=2, gf=0.5)
E((0.45, 0.79, 0.28), (0.12, 0.13, 0.20), mirror=True)          # shin
E((0.44, 0.82, 0.14), (0.10, 0.11, 0.09), mirror=True)          # ankle

# ---------------------------------------------------------------- head: human-like front face on a pig
# Head-local frame: x = pig's left/right, -y = where the face looks, z = up.
# The whole head is pitched up (chin raised).  The reference photo is a 3/4
# view; a matching camera (REF_*) is solved below so that features can be
# placed by their pixel position in that photo.
HEAD_POS = Vector((0.0, -1.10, 1.22))
HEAD_PITCH = -22.0                                   # negative = nose up
HEAD_Q = Euler((math.radians(HEAD_PITCH), 0, 0)).to_quaternion()
HEAD_M = HEAD_Q.to_matrix()


def HW(p):
    """head-local -> world"""
    return HEAD_POS + HEAD_M @ Vector(p)


def H(pos, half, rot=(0, 0, 0), **kw):
    q = HEAD_Q @ Euler([math.radians(a) for a in rot]).to_quaternion()
    variants = [pos] if not kw.pop("mirror", False) else [pos, (-pos[0], pos[1], pos[2])]
    for p in variants:
        r = q if p is pos else HEAD_Q @ Euler([math.radians(a) for a in (rot[0], -rot[1], -rot[2])]).to_quaternion()
        E(tuple(HW(p)), half, tuple(math.degrees(a) for a in r.to_euler()), **kw)


# neck / double chin under the raised jaw
E((0, -0.93, 0.86), (0.40, 0.30, 0.36))                          # throat (world)
H((0, -0.15, -0.40), (0.31, 0.26, 0.17))                         # double chin
H((0, 0.14, -0.30), (0.34, 0.24, 0.26))                          # neck behind jaw
# skull
H((0, 0.02, 0.04), (0.30, 0.30, 0.28))                           # cranium
H((0, 0.20, -0.04), (0.32, 0.22, 0.30))                          # back of head
H((0, -0.17, 0.15), (0.26, 0.16, 0.13), (-15, 0, 0))             # forehead
H((0.12, -0.30, 0.10), (0.12, 0.07, 0.06), mirror=True)          # brow mass over each eye
H((0, -0.32, 0.01), (0.13, 0.08, 0.08))                          # low broad nose root
# snout in the middle of the face
H((0, -0.46, -0.09), (0.115, 0.16, 0.10))
H((0, -0.605, -0.085), (0.11, 0.035, 0.092))                     # disc
H((0.04, -0.635, -0.09), (0.02, 0.028, 0.03), neg=True, mirror=True)   # nostrils
# cheeks, mouth area, chin
H((0.19, -0.27, -0.10), (0.15, 0.13, 0.12), mirror=True)         # smiling cheeks
H((0.21, -0.20, -0.01), (0.11, 0.11, 0.08), mirror=True)         # cheekbones
H((0, -0.44, -0.20), (0.19, 0.11, 0.07))                         # upper lip / muzzle
H((0, -0.40, -0.285), (0.15, 0.08, 0.05))                        # lower lip
H((0, -0.37, -0.345), (0.12, 0.09, 0.075))                       # chin
H((0.20, -0.12, -0.22), (0.16, 0.20, 0.15), mirror=True)         # jaw

# ---------------------------------------------------------------- reference camera (3/4 view)
REF_YAW, REF_ELEV = math.radians(57), math.radians(7)      # fitted to the photo
REF_D = Vector((-math.cos(REF_YAW) * math.cos(REF_ELEV), math.sin(REF_YAW) * math.cos(REF_ELEV),
                math.sin(REF_ELEV))).normalized()                       # view direction
REF_R = REF_D.cross(Vector((0, 0, 1))).normalized()                    # screen right
REF_U = REF_R.cross(REF_D).normalized()                                # screen up
REF_LANDMARKS = [  # head-local point -> pixel in the reference photo
    ((0.15, -0.31, 0.03), (165, 85)), ((0.0, -0.63, -0.07), (18, 82)), ((-0.09, -0.34, 0.13), (76, 50)),
    ((0.0, -0.43, -0.38), (38, 228)), ((0.22, -0.31, -0.12), (170, 140)), ((0.25, 0.0, 0.30), (268, 62)),
]
_A, _b = [], []
for lp, (pu_, pv_) in REF_LANDMARKS:
    w_ = HW(lp)
    _A += [[w_ @ REF_R, 1, 0], [-(w_ @ REF_U), 0, 1]]
    _b += [pu_, pv_]
REF_K, REF_CU, REF_CV = np.linalg.lstsq(np.array(_A), np.array(_b, float), rcond=None)[0]


def ref_ray(u, v):
    sr, su = (u - REF_CU) / REF_K, (REF_CV - v) / REF_K
    return sr * REF_R + su * REF_U - REF_D * 6.0, REF_D


# ---------------------------------------------------------------- helpers
def new_mesh_obj(name, build):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    build(bm)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    col.objects.link(ob)
    return ob


def ear(side):
    def b(bm):
        bmesh.ops.create_uvsphere(bm, u_segments=40, v_segments=28, radius=1.0)
        for v in bm.verts:
            x, y, z = v.co
            t = (z + 1) / 2                       # 0 base .. 1 tip
            w = (1 - t) ** 0.55 * 1.0 + 0.06      # broad, rounded
            cup = 0.4 * (1 - min(1.0, (x / max(w, 1e-3)) ** 2)) * (1 - t * 0.7)
            v.co = Vector((x * w * 0.14, y * 0.03 + cup * 0.06, z * 0.16 + 0.16))
    ob = new_mesh_obj("Ear", b)
    base = HW((0.24 * side, -0.06, 0.19))
    zw = HEAD_M @ Vector((0.25 * side, 0.25, 1.0)).normalized()       # up, slightly back and out
    yw = HEAD_M @ Vector((-1.0 * side, 0.45, 0.0))                    # opening faces out/forward
    yw = (yw - zw * yw.dot(zw)).normalized()
    xw = yw.cross(zw)
    ob.matrix_world = Matrix.Translation(base) @ Matrix((xw, yw, zw)).transposed().to_4x4()
    return ob


def tail():
    cu = bpy.data.curves.new("Tail", 'CURVE')
    cu.dimensions = '3D'
    cu.bevel_depth = 0.026
    cu.bevel_resolution = 3
    cu.use_fill_caps = True
    sp = cu.splines.new('POLY')
    pts = [(0, 1.05, 1.12), (0, 1.20, 1.15), (0, 1.33, 1.19)]
    for i in range(1, 46):
        a = i / 45 * math.pi * 3.0
        r = 0.065 * (1 - i / 70)
        pts.append((r * math.sin(a), 1.33 + i * 0.0028, 1.19 + 0.065 - r * math.cos(a)))
    sp.points.add(len(pts) - 1)
    for p, c in zip(sp.points, pts):
        p.co = (*c, 1)
    ob = bpy.data.objects.new("Tail", cu)
    col.objects.link(ob)
    return ob


def select_only(objs, active):
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = active


def read_mesh(me):
    n = len(me.vertices)
    co = np.empty(n * 3, np.float64); me.vertices.foreach_get("co", co)
    nr = np.empty(n * 3, np.float64); me.vertices.foreach_get("normal", nr)
    ed = np.empty(len(me.edges) * 2, np.int64); me.edges.foreach_get("vertices", ed)
    return co.reshape(n, 3), nr.reshape(n, 3), ed.reshape(-1, 2)


def make_smoother(ed, n):
    deg = np.maximum(np.bincount(ed.ravel(), minlength=n), 1).astype(np.float64)

    def smooth(f, it):
        f = f.astype(np.float64)
        for _ in range(it):
            if f.ndim == 1:
                acc = np.bincount(ed[:, 0], f[ed[:, 1]], n) + np.bincount(ed[:, 1], f[ed[:, 0]], n)
                f = 0.5 * f + 0.5 * acc / deg
            else:
                acc = np.stack([np.bincount(ed[:, 0], f[ed[:, 1], k], n) +
                                np.bincount(ed[:, 1], f[ed[:, 0], k], n) for k in range(f.shape[1])], 1)
                f = 0.5 * f + 0.5 * acc / deg[:, None]
        return f
    return smooth


# ---------------------------------------------------------------- fuse body
tail_obj = tail()
parts = [mb_obj, ear(1), ear(-1), tail_obj]
for o in parts:
    select_only([o], o)
    bpy.ops.object.convert(target='MESH')
parts = [o for o in col.objects if not o.name.startswith("Tail")]
body = [o for o in parts if o.type == 'MESH' and o.name.startswith("PigBody")][0]
select_only(parts, body)
bpy.ops.object.join()
body.name = "Pig"
for o in list(col.objects):
    if o.type == 'META':
        bpy.data.objects.remove(o)

m = body.modifiers.new("Remesh", 'REMESH')
m.mode = 'VOXEL'
m.voxel_size = 0.0052
m = body.modifiers.new("Smooth", 'SMOOTH')
m.factor = 0.6
m.iterations = 5
select_only([body], body)
for mod in list(body.modifiers):
    bpy.ops.object.modifier_apply(modifier=mod.name)

# ---------------------------------------------------------------- muscle-ID field
me = body.data
co, nr, ed = read_mesh(me)
n = len(co)
smooth = make_smoother(ed, n)
print("dense verts", n)

pos_elems = [e for e in ELEMS if not e["neg"]]
tags = sorted({e["tag"] for e in pos_elems if e["tag"]})
tag_idx = {t: i for i, t in enumerate(tags)}
T = len(tags)

G = np.zeros((n, T), np.float32)          # strongest contribution per tag
Fall = np.zeros(n, np.float32)            # total field (fillers too)
best_e = np.full(n, -1, np.int32)         # dominant element (for striations)
best_f = np.zeros(n, np.float32)
GF = np.ones(T, np.float32)

for j, e in enumerate(pos_elems):
    local = (co - e["co"]) @ e["rot"]                 # rot columns are local axes
    d2 = np.sum((local / e["size"]) ** 2, axis=1)
    f = (e["stiff"] * np.clip(1 - d2, 0, None) ** 3).astype(np.float32)
    Fall += f
    if e["tag"]:
        ti = tag_idx[e["tag"]]
        G[:, ti] = np.maximum(G[:, ti], f)
        GF[ti] = e["gf"]
        upd = f > best_f
        best_f[upd] = f[upd]
        best_e[upd] = j

order = np.argsort(-G, axis=1)[:, :2]
f1 = np.take_along_axis(G, order[:, :1], 1)[:, 0]
f2 = np.take_along_axis(G, order[:, 1:2], 1)[:, 0]
ratio = f2 / np.maximum(f1, 1e-6)
share = (f1 + f2) / np.maximum(Fall, 1e-6)           # how much the two muscles own this spot


def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


gw = sstep(0.2, 0.97, ratio) * sstep(0.3, 0.7, share) * sstep(0.004, 0.04, f2)
gw *= np.minimum(GF[order[:, 0]], GF[order[:, 1]])
gw = smooth(gw, 30)
gw = gw / max(np.percentile(gw, 99.5), 1e-6)
gw = np.clip(gw, 0, 1)
# relax the sharp metaball crease first, then press in a broad soft valley
relax = np.clip(gw * 1.8, 0, 1)[:, None]
co = co + (smooth(co, 14) - co) * relax
disp = -0.013 * gw

# ---------------------------------------------------------------- fibre striations
stri = np.zeros(n)
for j, e in enumerate(pos_elems):
    if e["fib"] is None:
        continue
    msk = best_e == j
    if not msk.any():
        continue
    local = (co[msk] - e["co"]) @ e["rot"]
    across = [a for a in range(3) if a != e["fib"]]
    # stripes run along the fibre axis: vary along the larger cross axis
    ax = across[int(np.argmax(e["size"][across]))]
    wav = np.sin(local[:, ax] * (2 * math.pi / 0.02) + 0.3 * np.sin(local[:, e["fib"]] * 40))
    dom = np.clip((0.7 - ratio[msk]) * 2.0, 0, 1)        # fade near muscle borders
    stri[msk] = wav * dom
stri = smooth(stri, 1)
disp += 0.00012 * stri

# ---------------------------------------------------------------- skin noise (cheap value noise)
rng = np.random.default_rng(7)
def value_noise(p, scale):
    g = p / scale
    i0 = np.floor(g).astype(np.int64); fr = g - i0
    fr = fr * fr * (3 - 2 * fr)
    def h(ix, iy, iz):
        v = (ix * 73856093) ^ (iy * 19349663) ^ (iz * 83492791)
        return ((v * 2654435761) % 4294967296) / 4294967296.0
    out = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (fr[:, 0] if dx else 1 - fr[:, 0]) * (fr[:, 1] if dy else 1 - fr[:, 1]) * (fr[:, 2] if dz else 1 - fr[:, 2])
                out = out + w * h(i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz)
    return out - 0.5
disp += 0.0018 * value_noise(co, 0.035) + 0.0004 * value_noise(co, 0.012)

# ---------------------------------------------------------------- veins (snapped to the surface)
bm = bmesh.new(); bm.from_mesh(me)
bvh = BVHTree.FromBMesh(bm)
bm.free()
kd = KDTree(n)
for i, c in enumerate(co):
    kd.insert(c, i)
kd.balance()


def vein(points, width=0.016, amp=0.0065, step=0.006):
    pts = [Vector(p) for p in points]
    samples = []
    for a, b in zip(pts[:-1], pts[1:]):
        k = max(2, int((b - a).length / step))
        for s in range(k):
            q = a.lerp(b, s / k)
            hit = bvh.find_nearest(q)
            if hit[0] is not None:
                samples.append(hit[0])
    dist = {}
    for s in samples:
        for (_, idx, d) in kd.find_range(s, width * 3):
            if d < dist.get(idx, 1e9):
                dist[idx] = d
    if dist:
        idx = np.fromiter(dist.keys(), np.int64)
        d = np.fromiter(dist.values(), np.float64)
        return idx, amp * np.exp(-(d / width) ** 2)
    return None, None


vein_w = np.zeros(n)
for sx in (1, -1):
    V = lambda pts: [(sx * x, y, z) for x, y, z in pts]
    for path in (
        V([(0.70, -0.98, 0.95), (0.70, -0.98, 0.78), (0.66, -0.97, 0.62), (0.62, -0.88, 0.44), (0.62, -0.80, 0.25)]),
        V([(0.66, -0.97, 0.70), (0.58, -0.99, 0.62), (0.52, -0.92, 0.48)]),
        V([(0.85, -0.70, 0.75), (0.82, -0.68, 0.55), (0.72, -0.64, 0.38), (0.68, -0.64, 0.22)]),
        V([(0.62, 0.50, 0.85), (0.70, 0.62, 0.70), (0.68, 0.72, 0.52), (0.58, 0.82, 0.35)]),
    ):
        idx, h = vein(path)
        if idx is not None:
            vein_w[idx] = np.maximum(vein_w[idx], h)
disp += vein_w

# ---------------------------------------------------------------- face sculpting, placed from the reference
def hit_px(u, v):
    o, d = ref_ray(u, v)
    return bvh.ray_cast(o, d)[0]


def mirror_pt(pw):
    """mirror a world point across the head's mid-plane"""
    l = HEAD_M.transposed() @ (pw - HEAD_POS)
    l.x = -l.x
    return bvh.find_nearest(HW(l))[0]


def center_pt(pw):
    """same point moved onto the head's mid-plane"""
    l = HEAD_M.transposed() @ (pw - HEAD_POS)
    l.x = 0.0
    return bvh.find_nearest(HW(l))[0]


def px_line(pts, width, amp, mirror=False, step=0.004, center=False):
    snapped = [hit_px(u, v) for u, v in pts]
    snapped = [s_ for s_ in snapped if s_ is not None]
    if center and snapped:
        snapped = [center_pt(snapped[0])] + snapped
    if mirror:
        snapped = [mirror_pt(s_) for s_ in snapped]
        snapped = [s_ for s_ in snapped if s_ is not None]
    if len(snapped) < 2:
        return None, None
    return vein([tuple(s_) for s_ in snapped], width=width, amp=amp, step=step)


face_w = np.zeros(n)
lip_w = np.zeros(n)
brow_w = np.zeros(n)


def add(target, res, mode="add"):
    idx, h = res
    if idx is not None:
        if mode == "max":
            target[idx] = np.maximum(target[idx], h)
        else:
            target[idx] += h


# mouth: long smile from under the snout, corner curling up into the cheek
MOUTH = [(52, 149), (75, 151), (100, 155), (125, 160), (148, 160), (163, 151), (172, 138)]
cut_w = np.zeros(n)          # symmetric cuts that meet at the centre line (max-combined)
add(cut_w, px_line(MOUTH, 0.009, 0.010, center=True), "max")
add(lip_w, px_line(MOUTH, 0.022, 1.0, center=True), "max")
MOUTH_FAR = [(52, 149), (75, 151), (100, 155), (125, 160), (148, 162), (160, 160)]   # far corner: less lifted
add(cut_w, px_line(MOUTH_FAR, 0.009, 0.010, mirror=True, center=True), "max")
add(lip_w, px_line(MOUTH_FAR, 0.022, 1.0, mirror=True, center=True), "max")
# smile fold near the mouth corner
add(face_w, px_line([(150, 112), (163, 126), (172, 140)], 0.010, -0.006))
add(face_w, px_line([(150, 112), (163, 126), (172, 140)], 0.010, -0.006, mirror=True))
# brows: near brow raised in an arch, far brow pulled down toward the nose (both visible)
BROW_NEAR = [(122, 66), (140, 56), (162, 50), (184, 50), (204, 56)]
BROW_FAR = [(126, 74), (142, 64), (162, 60), (184, 60), (204, 62)]   # drawn on the near side, mirrored: low, frowning
add(face_w, px_line(BROW_NEAR, 0.018, 0.016))
add(brow_w, px_line(BROW_NEAR, 0.011, 1.0), "max")
add(face_w, px_line(BROW_FAR, 0.018, 0.016, mirror=True))
add(brow_w, px_line(BROW_FAR, 0.011, 1.0, mirror=True), "max")
add(face_w, px_line([(140, 44), (165, 38), (190, 40)], 0.007, -0.004))    # crease above raised brow
add(face_w, px_line([(104, 52), (100, 38)], 0.005, -0.004))               # frown lines between brows
add(face_w, px_line([(112, 54), (110, 40)], 0.005, -0.004))
# under-eye, lip shadow, chin and neck creases
for mir in (False, True):
    add(face_w, px_line([(150, 100), (166, 104), (184, 99)], 0.008, -0.004, mirror=mir))
    add(cut_w, px_line([(60, 188), (85, 194), (112, 190)], 0.022, 0.0025, mirror=mir, center=True), "max")
    add(cut_w, px_line([(30, 242), (70, 252), (120, 254), (170, 246)], 0.024, 0.009, mirror=mir, center=True), "max")
face_w -= cut_w
LID_FOLD = [(140, 83), (154, 80), (170, 79), (184, 81), (194, 86)]
for mir in (False, True):
    add(face_w, px_line(LID_FOLD, 0.006, -0.004, mirror=mir))
    add(brow_w, px_line(LID_FOLD, 0.006, 0.75, mirror=mir), "max")
# forehead wrinkles
add(face_w, px_line([(105, 25), (140, 18), (180, 16), (215, 20)], 0.007, -0.0035))
add(face_w, px_line([(115, 10), (150, 5), (190, 4)], 0.007, -0.003))

# eyes: almond pits; near eye from the reference, far eye mirrored
EYES = []
Pe0 = hit_px(173, 88)
for Pe in (Pe0, mirror_pt(Pe0)):
    Ne = bvh.find_nearest(Pe)[1]
    l = HEAD_M.transposed() @ (Pe - HEAD_POS)
    a_ = HEAD_M @ Vector((1 if l.x > 0 else -1, 0.25, 0.12))   # outward, slightly up at the outer corner
    a_ = (a_ - Ne * a_.dot(Ne)).normalized()
    b_ = Ne.cross(a_)
    if b_.dot(HEAD_M @ Vector((0, 0, 1))) < 0:
        b_ = -b_
    rel = co - np.array(Pe)
    da = rel @ np.array(a_) / 0.046
    db = rel @ np.array(b_) / 0.0115
    dn = rel @ np.array(Ne)
    taper = 1 - 0.55 * np.clip(da ** 2, 0, 1)
    r = np.sqrt(da ** 2 + (db / np.maximum(taper, 0.2)) ** 2)
    near = (np.abs(dn) < 0.07).astype(float)
    pit = -0.034 * sstep(1.25, 0.55, r)
    lid = np.where(db > 0, 0.013, 0.005) * np.exp(-((r - 1.3) / 0.3) ** 2)
    face_w += (pit + lid) * near
    EYES.append((Vector(Pe), Vector(Ne), a_, b_))

disp += smooth(face_w, 3)

co += nr * disp[:, None]
me.vertices.foreach_set("co", co.ravel())
me.update()

# per-vertex data that must survive decimation -> store as attributes
groove_attr = me.attributes.new("groove", 'FLOAT', 'POINT'); groove_attr.data.foreach_set("value", gw.astype(np.float32))
brow_attr = me.attributes.new("brow", 'FLOAT', 'POINT'); brow_attr.data.foreach_set("value", np.clip(brow_w, 0, 1).astype(np.float32))
lip_attr = me.attributes.new("lip", 'FLOAT', 'POINT'); lip_attr.data.foreach_set("value", np.clip(lip_w, 0, 1).astype(np.float32))
vein_attr = me.attributes.new("vein", 'FLOAT', 'POINT'); vein_attr.data.foreach_set("value", (np.clip(vein_w, 0, None) / 0.0065).astype(np.float32))

m = body.modifiers.new("Decimate", 'DECIMATE')
m.ratio = 0.33
select_only([body], body)
bpy.ops.object.modifier_apply(modifier="Decimate")
bpy.ops.object.shade_smooth()

# ---------------------------------------------------------------- vertex colours
me = body.data
co, nrm, ed = read_mesh(me)
n = len(co)
smooth = make_smoother(ed, n)
gv = np.empty(n, np.float32); me.attributes["groove"].data.foreach_get("value", gv)
vv = np.empty(n, np.float32); me.attributes["vein"].data.foreach_get("value", vv)
lv = np.empty(n, np.float32); me.attributes["lip"].data.foreach_get("value", lv)
bv = np.empty(n, np.float32); me.attributes["brow"].data.foreach_get("value", bv)


def cavity(it):
    return np.einsum("ij,ij->i", smooth(co, it) - co, nrm)


cav = 0.5 * cavity(6) / 0.003 + 0.5 * cavity(40) / 0.012 + 0.28 * gv
cav = smooth(np.clip(cav, -1.5, 1.5), 2)

srgb = lambda c: np.power(np.array(c), 2.2)
skin = srgb((0.93, 0.55, 0.49))
deep = srgb((0.68, 0.28, 0.26))
light = srgb((0.99, 0.71, 0.62))
snout = srgb((0.95, 0.50, 0.50))
lip = srgb((0.86, 0.42, 0.42))
veinc = srgb((0.80, 0.45, 0.50))

dark = np.clip(cav, 0, 1)[:, None]
high = np.clip(-cav, 0, 1)[:, None]
col_v = skin * (1 - dark * 0.7) + deep * dark * 0.7
col_v = col_v * (1 - high * 0.35) + light * high * 0.35

hl = (co - np.array(HEAD_POS)) @ np.array(HEAD_M)      # head-local coordinates
w = (sstep(-0.50, -0.535, hl[:, 1]) * (np.abs(hl[:, 2] + 0.04) < 0.13))[:, None]
col_v = col_v * (1 - w * 0.55) + snout * (1 - dark * 0.5) * w * 0.55
lipw = np.clip(lv, 0, 1)[:, None] * 0.3
col_v = col_v * (1 - lipw) + lip * lipw
broww = np.clip(bv, 0, 1)[:, None] * 0.8
col_v = col_v * (1 - broww) + srgb((0.45, 0.21, 0.18)) * broww
vw = np.clip(vv, 0, 1)[:, None] * 0.35
col_v = col_v * (1 - vw) + veinc * vw
belly = np.clip((0.55 - co[:, 2]) / 0.3, 0, 1)[:, None] * 0.22
col_v = col_v * (1 - belly) + light * belly

ca = me.color_attributes.new("Col", 'FLOAT_COLOR', 'POINT')
ca.data.foreach_set("color", np.hstack([col_v, np.ones((n, 1))]).ravel())
me.color_attributes.active_color = ca
me.attributes.remove(me.attributes["groove"])
me.attributes.remove(me.attributes["vein"])
me.attributes.remove(me.attributes["lip"])
me.attributes.remove(me.attributes["brow"])


# ---------------------------------------------------------------- materials
def material(name, rgb=None, rough=0.5, use_attr=False, spec=0.5):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.diffuse_color = (*(rgb or (0.8, 0.42, 0.36)), 1)
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = rough
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = spec
    if use_attr:
        an = mat.node_tree.nodes.new("ShaderNodeVertexColor")
        an.layer_name = "Col"
        mat.node_tree.links.new(an.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (*rgb, 1)
    return mat


body.data.materials.append(material("PigSkin", use_attr=True, rough=0.5, spec=0.45))
hoof_mat = material("Hoof", (0.42, 0.30, 0.22), rough=0.45)
eye_mat = material("Eye", (0.025, 0.014, 0.01), rough=0.06, spec=1.0)


def hoof(x, y):
    for dx in (-0.045, 0.045):
        def b(bm):
            bmesh.ops.create_cone(bm, cap_ends=True, segments=24, radius1=0.062, radius2=0.05, depth=0.11)
        h = new_mesh_obj("Hoof", b)
        h.location = (x + dx, y - 0.02, 0.055)
        h.scale = (0.85, 1.15, 1)
        h.data.materials.append(hoof_mat)
        h.data.polygons.foreach_set("use_smooth", [True] * len(h.data.polygons))


for sx in (1, -1):
    hoof(0.53 * sx, -0.67)
    hoof(0.44 * sx, 0.82)


sclera_mat = material("EyeWhite", (0.86, 0.72, 0.66), rough=0.25, spec=0.6)
iris_mat = material("Iris", (0.075, 0.036, 0.02), rough=0.05, spec=1.0)
pupil_mat = material("Pupil", (0.005, 0.004, 0.004), rough=0.03, spec=1.0)
LOOK = (HEAD_M @ Vector((1.0, -0.35, -0.03))).normalized()    # both eyes glance sideways, like the reference


def eye(Pe, Ne, a_, b_):
    def sph(bm):
        bmesh.ops.create_uvsphere(bm, u_segments=40, v_segments=24, radius=1.0)

    def part(name, mat, center, axes):
        o = new_mesh_obj(name, sph)
        o.matrix_world = Matrix.Translation(center) @ Matrix(axes).transposed().to_4x4()
        o.data.materials.append(mat)
        o.data.polygons.foreach_set("use_smooth", [True] * len(o.data.polygons))

    c = Pe - Ne * 0.021
    part("EyeWhite", sclera_mat, c, (a_ * 0.045, b_ * 0.024, Ne * 0.024))
    # iris sits on the front of the eyeball, shifted toward the look direction
    t = LOOK - Ne * LOOK.dot(Ne)
    t = t.normalized() if t.length > 1e-6 else a_
    sa = abs(t.dot(a_)) * 0.045 + abs(t.dot(b_)) * 0.024          # how far the white extends that way
    off = t * (sa * 0.46) + b_ * 0.002
    front = Ne * 0.024 * math.sqrt(max(0.0, 1 - 0.46 ** 2))
    n2 = (Ne * front.length + off).normalized()                   # local surface normal at the iris
    u2 = b_.cross(n2).normalized(); v2 = n2.cross(u2)
    part("Iris", iris_mat, c + front + off - n2 * 0.0075, (u2 * 0.0195, v2 * 0.0195, n2 * 0.0085))
    part("Pupil", pupil_mat, c + front + off - n2 * 0.0045, (u2 * 0.009, v2 * 0.009, n2 * 0.0065))


for info in EYES:
    eye(*info)

tail_obj.data.materials.append(material("Tail", (0.86, 0.36, 0.31), rough=0.55, spec=0.4))
select_only([tail_obj], tail_obj)
bpy.ops.object.shade_smooth()

print("final verts", n, "faces", len(me.polygons))

# ---------------------------------------------------------------- previews
if PREVIEW:
    scene.render.engine = 'BLENDER_WORKBENCH'
    scene.display.shading.light = 'STUDIO'
    scene.display.shading.color_type = 'VERTEX'
    scene.render.resolution_x = 900
    scene.render.resolution_y = 700
    world = bpy.data.worlds.new("W"); scene.world = world
    cam_data = bpy.data.cameras.new("Cam"); cam_data.lens = 50
    cam = bpy.data.objects.new("Cam", cam_data); col.objects.link(cam); scene.camera = cam
    target = Vector((0, -0.15, 0.8))
    head_t = HW((0, -0.3, -0.05))
    views = {
        "orig": ((-4.6, -3.0, 1.9), target),
        "side": ((-6.0, -0.1, 1.0), target),
        "front": ((0, -6.0, 1.2), target),
        "back": ((3.4, 4.8, 2.4), target),
        "face": ((-0.9, -2.9, 1.45), head_t),
        "face34": ((-1.7, -2.4, 1.5), head_t),
        "arm": ((-2.6, -2.6, 1.0), Vector((-0.6, -0.7, 0.7))),
    }
    for name, (pos, tgt) in views.items():
        cam_data.type = 'PERSP'
        cam.location = pos
        cam.rotation_euler = (tgt - Vector(pos)).to_track_quat('-Z', 'Y').to_euler()
        scene.render.filepath = os.path.join(OUT, f"preview_{name}.png")
        bpy.ops.render.render(write_still=True)
    # orthographic side view framed exactly like the reference image
    cam_data.type = 'ORTHO'
    cam_data.ortho_scale = 330 / REF_K
    scene.render.resolution_x, scene.render.resolution_y = 660, 596
    o_, _ = ref_ray(165, 149)
    cam.location = o_
    cam.rotation_euler = REF_D.to_track_quat('-Z', 'Y').to_euler()
    scene.render.filepath = os.path.join(OUT, "preview_profile.png")
    bpy.ops.render.render(write_still=True)
    scene.display.shading.color_type = 'MATERIAL'
    cam_data.ortho_scale = 95 / REF_K
    scene.render.resolution_x, scene.render.resolution_y = 760, 480
    cam.location, _ = ref_ray(167.5, 85)
    scene.render.filepath = os.path.join(OUT, "preview_eye.png")
    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(cam)

# ---------------------------------------------------------------- save / export
os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
os.makedirs(os.path.join(OUT, "blender"), exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "blender", "pig.blend"))
bpy.ops.export_scene.gltf(
    filepath=os.path.join(OUT, "models", "pig.glb"),
    export_format='GLB',
    export_draco_mesh_compression_enable=True,
    export_draco_mesh_compression_level=7,
    export_draco_position_quantization=16,
    export_draco_normal_quantization=12,
    export_yup=True,
    export_apply=True,
)
print("EXPORT DONE")
