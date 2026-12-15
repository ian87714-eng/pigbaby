"""Fluffy laughing piglet driving a battered toy bulldozer.

Run (Blender 4.x / 5.x):
    blender -b --python blender/build_dozer.py -- <out_dir> [--preview] [--nobake]

Pipeline
  * Bulldozer: hard-surface parts built with bmesh, grouped by material
    (paint / dark metal / rubber / chrome / glass), UV-unwrapped, then a
    procedural "weathering" shader (chipped edges, rust, scratches, streaks,
    cavity grime, mud splashed from below) is baked in Cycles into
    colour / roughness / normal maps so it survives export to glTF.
  * Piglet: metaball body -> voxel remesh, ears added as separate shells,
    vertex colours carry the colour and, in the alpha channel, how long the
    fur is (0 = bare: mouth, nostrils).  The web viewer grows shell fur from it.
"""
import bpy, bmesh, math, os, sys
import numpy as np
from mathutils import Vector, Matrix, Euler
from mathutils.bvhtree import BVHTree

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = os.path.abspath(argv[0]) if argv and not argv[0].startswith("--") else os.getcwd()
PREVIEW = "--preview" in argv
BAKE = "--nobake" not in argv

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
col = scene.collection
TEX_DIR = os.path.join(OUT, "blender", "textures")
os.makedirs(TEX_DIR, exist_ok=True)


# =================================================================== helpers
def select_only(objs, active):
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = active


def frame_to(z_axis, up_hint=Vector((0, 0, 1))):
    """Rotation matrix whose local Z points along z_axis."""
    z = Vector(z_axis).normalized()
    up = up_hint if abs(z.dot(up_hint)) < 0.95 else Vector((1, 0, 0))
    x = up.cross(z).normalized()
    y = z.cross(x)
    return Matrix((x, y, z)).transposed()


class Builder:
    """Accumulates geometry for one material into a single bmesh."""

    def __init__(self, name):
        self.name = name
        self.bm = bmesh.new()
        self.tmp_me = bpy.data.meshes.new(name + "_tmp")

    def _merge(self, tmp, mat4):
        bmesh.ops.transform(tmp, matrix=mat4, verts=tmp.verts)
        tmp.to_mesh(self.tmp_me)
        tmp.free()
        self.bm.from_mesh(self.tmp_me)

    def box(self, c, s, bevel=0.0, seg=2, rot=None):
        """Box centred at c with full size s; optional rotation matrix (3x3)."""
        tmp = bmesh.new()
        bmesh.ops.create_cube(tmp, size=1.0)
        for v in tmp.verts:
            v.co = Vector((v.co.x * s[0], v.co.y * s[1], v.co.z * s[2]))
        if bevel > 0:
            bmesh.ops.bevel(tmp, geom=list(tmp.edges), offset=bevel, segments=seg,
                            profile=0.5, affect='EDGES', clamp_overlap=True)
        m = (rot.to_4x4() if rot is not None else Matrix.Identity(4))
        self._merge(tmp, Matrix.Translation(Vector(c)) @ m)

    def box_between(self, p0, p1, w, h, bevel=0.0, up=Vector((0, 0, 1))):
        p0, p1 = Vector(p0), Vector(p1)
        d = p1 - p0
        R = frame_to(d, up)
        self.box((p0 + p1) / 2, (w, h, d.length), bevel, 2, R)

    def cyl(self, c, axis, r, depth, seg=32, r2=None, bevel=0.0):
        tmp = bmesh.new()
        bmesh.ops.create_cone(tmp, cap_ends=True, cap_tris=False, segments=seg,
                              radius1=r, radius2=r if r2 is None else r2, depth=depth)
        if bevel > 0:
            rim = [e for e in tmp.edges if len(e.link_faces) == 2 and
                   abs(e.link_faces[0].normal.dot(e.link_faces[1].normal)) < 0.5]
            bmesh.ops.bevel(tmp, geom=rim, offset=bevel, segments=2, profile=0.5,
                            affect='EDGES', clamp_overlap=True)
        self._merge(tmp, Matrix.Translation(Vector(c)) @ frame_to(axis).to_4x4())

    def sphere(self, c, r, scale=(1, 1, 1), seg=24):
        tmp = bmesh.new()
        bmesh.ops.create_uvsphere(tmp, u_segments=seg, v_segments=seg // 2 + 2, radius=r)
        for v in tmp.verts:
            v.co = Vector((v.co.x * scale[0], v.co.y * scale[1], v.co.z * scale[2]))
        self._merge(tmp, Matrix.Translation(Vector(c)))

    def sweep(self, path, profile, closed=False, frames=None, caps=True):
        """Sweep a 2D profile [(a,b),...] along a 3D path.
        frames: optional list of (N, B) per path point; profile point = P + a*B + b*N."""
        tmp = bmesh.new()
        P = [Vector(p) for p in path]
        n = len(P)
        if frames is None:
            frames = []
            t0 = (P[1] - P[0]).normalized()
            N = frame_to(t0).col[0].copy()
            for i in range(n):
                t = (P[(i + 1) % n] - P[i - 1]) if (closed or 0 < i < n - 1) else \
                    ((P[1] - P[0]) if i == 0 else (P[-1] - P[-2]))
                t.normalize()
                N = (N - t * N.dot(t)).normalized()
                frames.append((N.copy(), t.cross(N)))
        rings = []
        for p, (N, B) in zip(P, frames):
            rings.append([tmp.verts.new(p + B * a + N * b) for a, b in profile])
        m = len(profile)
        segs = n if closed else n - 1
        for i in range(segs):
            r0, r1 = rings[i], rings[(i + 1) % n]
            for j in range(m):
                tmp.faces.new((r0[j], r0[(j + 1) % m], r1[(j + 1) % m], r1[j]))
        if caps and not closed:
            tmp.faces.new(list(reversed(rings[0])))
            tmp.faces.new(rings[-1])
        bmesh.ops.recalc_face_normals(tmp, faces=tmp.faces)
        self._merge(tmp, Matrix.Identity(4))

    def tube(self, path, r, seg=16, closed=False):
        prof = [(r * math.cos(2 * math.pi * k / seg), r * math.sin(2 * math.pi * k / seg)) for k in range(seg)]
        self.sweep(path, prof, closed=closed)

    def grid(self, fn, nu, nv, thick):
        """Surface fn(u,v)->Vector, solidified by `thick` along -normal."""
        tmp = bmesh.new()
        vs = [[tmp.verts.new(fn(i / nu, j / nv)) for j in range(nv + 1)] for i in range(nu + 1)]
        for i in range(nu):
            for j in range(nv):
                tmp.faces.new((vs[i][j], vs[i + 1][j], vs[i + 1][j + 1], vs[i][j + 1]))
        bmesh.ops.recalc_face_normals(tmp, faces=tmp.faces)
        res = bmesh.ops.solidify(tmp, geom=list(tmp.faces), thickness=thick)
        self._merge(tmp, Matrix.Identity(4))

    def finish(self):
        me = bpy.data.meshes.new(self.name)
        bmesh.ops.remove_doubles(self.bm, verts=self.bm.verts, dist=1e-5)
        self.bm.to_mesh(me)
        self.bm.free()
        bpy.data.meshes.remove(self.tmp_me)
        ob = bpy.data.objects.new(self.name, me)
        col.objects.link(ob)
        for p in me.polygons:
            p.use_smooth = True
        return ob


def autosmooth(ob, angle=35):
    """Keep hard edges crisp: split normals by angle (works in 4.1+ and 5.x)."""
    select_only([ob], ob)
    try:
        bpy.ops.object.shade_smooth_by_angle(angle=math.radians(angle))
    except Exception:
        try:
            ob.data.use_auto_smooth = True
            ob.data.auto_smooth_angle = math.radians(angle)
        except Exception:
            pass


# =================================================================== bulldozer
PAINT = Builder("Dozer_Paint")
DARK = Builder("Dozer_Dark")
RUB = Builder("Dozer_Rubber")
CHROME = Builder("Dozer_Chrome")
GLASS = Builder("Dozer_Glass")

TX, TW = 0.66, 0.30            # track centre x, width
TZ, TR = 0.30, 0.22            # wheel centre z, belt centre-line radius
TY0, TY1 = -0.72, 0.78         # front idler / rear sprocket y
BELT_T = 0.05


def stadium(n_arc=18, n_line=24):
    """Closed belt path in the YZ plane (x=0), CCW seen from +X, with outward normals."""
    pts, nrm = [], []
    for k in range(n_line):                       # bottom run, front -> back
        y = TY0 + (TY1 - TY0) * k / n_line
        pts.append((y, TZ - TR)); nrm.append((0, -1))
    for k in range(n_arc):                        # rear arc, bottom -> top
        a = -math.pi / 2 + math.pi * k / n_arc
        pts.append((TY1 + TR * math.cos(a), TZ + TR * math.sin(a))); nrm.append((math.cos(a), math.sin(a)))
    for k in range(n_line):                       # top run, back -> front
        y = TY1 - (TY1 - TY0) * k / n_line
        pts.append((y, TZ + TR)); nrm.append((0, 1))
    for k in range(n_arc):                        # front arc, top -> bottom
        a = math.pi / 2 + math.pi * k / n_arc
        pts.append((TY0 + TR * math.cos(a), TZ + TR * math.sin(a))); nrm.append((math.cos(a), math.sin(a)))
    return pts, nrm


def track(side):
    xc = TX * side
    pts, nrm = stadium()
    path = [(xc, y, z) for y, z in pts]
    frames = [(Vector((0, ny, nz)), Vector((1, 0, 0))) for ny, nz in nrm]
    hw, ht, r = TW / 2, BELT_T / 2, 0.012
    prof = []                                       # rounded rectangle (a across x, b along normal)
    for cx, cy, a0 in ((hw - r, ht - r, 0), (-hw + r, ht - r, 90), (-hw + r, -ht + r, 180), (hw - r, -ht + r, 270)):
        for k in range(4):
            a = math.radians(a0 + 90 * k / 3)
            prof.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    RUB.sweep(path, prof, closed=True, frames=frames)
    # chunky lugs along the perimeter
    perim = 2 * (TY1 - TY0) + 2 * math.pi * TR
    nl = int(perim / 0.125)
    for k in range(nl):
        s = perim * k / nl
        L = TY1 - TY0
        if s < L:
            p = Vector((xc, TY0 + s, TZ - TR)); nv = Vector((0, 0, -1))
        elif s < L + math.pi * TR:
            a = -math.pi / 2 + (s - L) / TR
            p = Vector((xc, TY1 + TR * math.cos(a), TZ + TR * math.sin(a))); nv = Vector((0, math.cos(a), math.sin(a)))
        elif s < 2 * L + math.pi * TR:
            p = Vector((xc, TY1 - (s - L - math.pi * TR), TZ + TR)); nv = Vector((0, 0, 1))
        else:
            a = math.pi / 2 + (s - 2 * L - math.pi * TR) / TR
            p = Vector((xc, TY0 + TR * math.cos(a), TZ + TR * math.sin(a))); nv = Vector((0, math.cos(a), math.sin(a)))
        t = Vector((1, 0, 0)).cross(nv)
        R = Matrix((Vector((1, 0, 0)), t, nv)).transposed()
        RUB.box(p + nv * (ht + 0.022), (TW + 0.02, 0.062, 0.05), bevel=0.012, seg=2, rot=R)
    # wheels and frame (dark metal)
    for yc in (TY0, TY1):
        DARK.cyl((xc, yc, TZ), (1, 0, 0), TR - BELT_T / 2 - 0.006, TW * 0.82, seg=40, bevel=0.012)
        DARK.cyl((xc + side * TW * 0.42, yc, TZ), (1, 0, 0), 0.085, 0.04, seg=28, bevel=0.008)
        DARK.cyl((xc + side * TW * 0.46, yc, TZ), (1, 0, 0), 0.035, 0.05, seg=16, bevel=0.006)
        for k in range(6):                         # wheel bolts
            a = 2 * math.pi * k / 6
            DARK.cyl((xc + side * TW * 0.44, yc + 0.06 * math.cos(a), TZ + 0.06 * math.sin(a)),
                     (1, 0, 0), 0.011, 0.03, seg=6)
    for k in range(12):                            # sprocket teeth poking into the belt
        a = 2 * math.pi * k / 12
        R = frame_to(Vector((0, math.cos(a), math.sin(a))))
        DARK.box((xc, TY1 + 0.17 * math.cos(a), TZ + 0.17 * math.sin(a)), (0.06, 0.05, 0.05), 0.01, 1, R)
    DARK.box((xc, (TY0 + TY1) / 2, TZ - 0.01), (TW * 0.78, TY1 - TY0 - 0.2, 0.26), bevel=0.02)
    for k in range(4):                             # bottom rollers
        y = TY0 + 0.3 + k * (TY1 - TY0 - 0.6) / 3
        DARK.cyl((xc, y, TZ - TR + 0.08), (1, 0, 0), 0.055, TW * 0.86, seg=24, bevel=0.008)
        DARK.cyl((xc + side * TW * 0.44, y, TZ - TR + 0.08), (1, 0, 0), 0.025, 0.03, seg=12)


track(1)
track(-1)

# chassis, rear counterweight, fenders
PAINT.box((0, 0.01, 0.42), (1.00, 1.62, 0.40), bevel=0.03)
PAINT.box((0, 0.87, 0.44), (1.04, 0.12, 0.40), bevel=0.035)
for s in (1, -1):
    PAINT.box((s * 0.67, 0.11, 0.645), (0.40, 1.46, 0.045), bevel=0.012)
    PAINT.box_between((s * 0.67, -0.61, 0.645), (s * 0.67, -0.86, 0.50), 0.40, 0.045, bevel=0.012)
    PAINT.box((s * 0.865, 0.11, 0.62), (0.025, 1.46, 0.07), bevel=0.008)       # fender lip
    PAINT.box((s * 0.70, 0.56, 0.80), (0.28, 0.44, 0.28), bevel=0.03)         # tool / battery boxes
    for k in range(3):
        PAINT.box((s * 0.70, 0.40 + k * 0.16, 0.945), (0.22, 0.04, 0.012), bevel=0.004)

# engine hood
PAINT.box((0, -0.615, 0.85), (0.80, 0.87, 0.46), bevel=0.04, seg=3)
PAINT.box((0, -0.62, 1.09), (0.62, 0.62, 0.035), bevel=0.014)              # raised top panel
for k in range(5):                                                           # vent louvres on sides
    for s in (1, -1):
        PAINT.box((s * 0.405, -0.86 + k * 0.08, 0.86), (0.02, 0.035, 0.20), bevel=0.006)
# front: grille frame + dark grille + headlights
PAINT.box((0, -1.06, 0.80), (0.50, 0.04, 0.32), bevel=0.012)
DARK.box((0, -1.075, 0.80), (0.42, 0.02, 0.25), bevel=0.004)
for k in range(9):
    DARK.box((-0.18 + k * 0.045, -1.088, 0.80), (0.012, 0.016, 0.25), bevel=0.003)
for k in range(6):
    DARK.box((0, -1.092, 0.695 + k * 0.042), (0.42, 0.012, 0.010), bevel=0.003)
for s in (1, -1):
    PAINT.box((s * 0.31, -1.075, 0.90), (0.15, 0.07, 0.13), bevel=0.025)
    CHROME.box((s * 0.31, -1.112, 0.90), (0.12, 0.012, 0.10), bevel=0.02)
    GLASS.box((s * 0.31, -1.118, 0.90), (0.10, 0.012, 0.082), bevel=0.022)
# hood top hardware
DARK.cyl((-0.27, -0.30, 1.11), (0, 0, 1), 0.05, 0.05, seg=24, bevel=0.01)     # filler cap
DARK.cyl((-0.27, -0.30, 1.145), (0, 0, 1), 0.03, 0.03, seg=16, bevel=0.008)
DARK.tube([(0.27, -0.85, 1.07), (0.27, -0.85, 1.30), (0.27, -0.88, 1.36), (0.27, -0.95, 1.38)], 0.035)
DARK.cyl((0.27, -0.85, 1.12), (0, 0, 1), 0.05, 0.06, seg=20, bevel=0.008)

# dash, floor, seat
PAINT.box_between((0, -0.20, 1.07), (0, -0.10, 0.90), 0.70, 0.10, bevel=0.025, up=Vector((0, -1, 0)))
DARK.box((0, 0.22, 0.645), (0.92, 0.84, 0.03), bevel=0.008)
for k in range(8):
    DARK.box((0, -0.10 + k * 0.08, 0.663), (0.8, 0.02, 0.008), bevel=0.003)
DARK.box((0, 0.40, 0.72), (0.60, 0.48, 0.14), bevel=0.05, seg=3)
DARK.box((0, 0.66, 1.02), (0.60, 0.10, 0.52), bevel=0.045, seg=3)
DARK.box((0, 0.45, 0.665), (0.30, 0.30, 0.04), bevel=0.01)

# control levers with rubber boots and ball knobs
LEVER_TOP = {}
for s in (1, -1):
    base = Vector((s * 0.20, -0.18, 1.075))
    top = Vector((s * 0.21, -0.27, 1.225))
    RUB.cyl(base + Vector((0, 0, 0.03)), (0, 0, 1), 0.045, 0.06, seg=20, r2=0.018)
    DARK.cyl((base + top) / 2, top - base, 0.014, (top - base).length, seg=12)
    DARK.sphere(top + Vector((0, 0, 0.025)), 0.042, seg=24)
    LEVER_TOP[s] = top + Vector((0, 0, 0.025))

# roll-over frame (rounded rectangle arch) + base plates
arch = []
xr, zb, zt, cr = 0.70, 0.66, 2.02, 0.22
arch.append((-xr, 0.76, zb))
for k in range(9):
    a = math.pi - (math.pi / 2) * k / 8
    arch.append((-xr + cr + cr * math.cos(a), 0.76, zt - cr + cr * math.sin(a)))
for k in range(9):
    a = math.pi / 2 - (math.pi / 2) * k / 8
    arch.append((xr - cr + cr * math.cos(a), 0.76, zt - cr + cr * math.sin(a)))
arch.append((xr, 0.76, zb))
# densify straight runs so the tube bends cleanly
dense = []
for a_, b_ in zip(arch[:-1], arch[1:]):
    a_, b_ = Vector(a_), Vector(b_)
    k = max(1, int((b_ - a_).length / 0.06))
    for i in range(k):
        dense.append(a_.lerp(b_, i / k))
dense.append(Vector(arch[-1]))
DARK.tube(dense, 0.05, seg=20)
for s in (1, -1):
    DARK.box((s * xr, 0.76, 0.68), (0.16, 0.16, 0.03), bevel=0.008)
    DARK.box_between((s * xr, 0.76, 1.25), (s * xr, 0.95, 0.68), 0.05, 0.05, bevel=0.012)   # rear brace

# blade (curved moldboard), cutting edge, end plates, ribs, push arms, lift rams
BW, BZ0, BZ1, BY = 1.02, 0.0, 0.74, -1.55


def blade_front(u, v):
    x = -BW + 2 * BW * u
    z = BZ0 + (BZ1 - BZ0) * v
    y = BY + 0.13 * math.sin(math.pi * v) - 0.04 * v + 0.05 * (abs(x) / BW) ** 3
    return Vector((x, y, z))


PAINT.grid(blade_front, 48, 24, 0.045)
PAINT.tube([blade_front(u / 40, 1.0) + Vector((0, 0.015, 0.0)) for u in range(41)], 0.028, seg=14)
DARK.box((0, BY + 0.02, 0.03), (2 * BW + 0.02, 0.05, 0.065), bevel=0.01)
for k in range(8):                                                      # bolts on the cutting edge
    DARK.cyl((-0.85 + k * 0.243, BY - 0.008, 0.035), (0, 1, 0), 0.013, 0.012, seg=8)
for s in (1, -1):
    def endplate(u, v, s=s):
        f = blade_front(1.0 if s > 0 else 0.0, v)
        y = (f.y - 0.03) * (1 - u) + (BY + 0.30 - 0.12 * v) * u
        return Vector((s * (BW + 0.002), y, f.z if v < 1 else f.z + 0.02))
    PAINT.grid(endplate, 6, 16, 0.035)
for zr in (0.20, 0.50):
    yb = blade_front(0.5, (zr - BZ0) / (BZ1 - BZ0)).y + 0.07
    PAINT.box((0, yb + 0.04, zr), (2 * BW - 0.1, 0.09, 0.09), bevel=0.015)
for s in (1, -1):
    PAINT.box_between((s * TX, -1.36, 0.25), (s * TX, -0.30, 0.30), 0.10, 0.13, bevel=0.02)
    DARK.cyl((s * TX, -0.30, 0.30), (1, 0, 0), 0.07, TW + 0.06, seg=24, bevel=0.01)  # trunnion
    a, b = Vector((s * 0.36, -0.98, 0.98)), Vector((s * 0.46, -1.38, 0.62))
    m = a.lerp(b, 0.5)
    PAINT.cyl(a.lerp(m, 0.5), b - a, 0.045, (m - a).length + 0.04, seg=20, bevel=0.01)
    CHROME.cyl(m.lerp(b, 0.5), b - a, 0.022, (b - m).length, seg=16)
    DARK.box(a, (0.07, 0.07, 0.07), bevel=0.012)
    DARK.box(b, (0.07, 0.07, 0.07), bevel=0.012)

dozer = {}
for B in (PAINT, DARK, RUB, CHROME, GLASS):
    ob = B.finish()
    autosmooth(ob, 40)
    dozer[B.name] = ob


# =================================================================== mud clods
def mud_clods():
    rng = np.random.default_rng(7)
    mbd = bpy.data.metaballs.new("MudMB")
    mbd.resolution = 0.012
    mbd.threshold = 0.6
    ob = bpy.data.objects.new("Mud", mbd)
    col.objects.link(ob)
    spots = []
    for k in range(26):                             # along the cutting edge, both faces
        u = rng.uniform(0.04, 0.96)
        p = blade_front(u, rng.uniform(0.0, 0.14))
        spots.append((p + Vector((0, rng.uniform(-0.02, 0.03), 0)), rng.uniform(0.022, 0.05)))
    for k in range(10):                             # a few splats higher up the blade
        u = rng.uniform(0.08, 0.92)
        p = blade_front(u, rng.uniform(0.2, 0.75))
        spots.append((p + Vector((0, 0.01, 0)), rng.uniform(0.018, 0.035)))
    for s in (1, -1):                               # caked between lugs / on fenders
        for k in range(14):
            y = rng.uniform(TY0, TY1)
            spots.append((Vector((s * TX + rng.uniform(-0.12, 0.12), y, TZ + TR + 0.06)), rng.uniform(0.025, 0.05)))
        for k in range(6):
            spots.append((Vector((s * rng.uniform(0.55, 0.8), rng.uniform(-0.6, 0.2), 0.67)), rng.uniform(0.02, 0.04)))
    for p, r in spots:
        for j in range(3):
            e = mbd.elements.new(type='ELLIPSOID')
            e.co = p + Vector(rng.normal(0, r * 0.5, 3))
            e.radius = 1.0
            e.size_x, e.size_y, e.size_z = (r * rng.uniform(0.7, 1.4) / 0.573 for _ in range(3))
            e.size_z *= 0.55
    select_only([ob], ob)
    bpy.ops.object.convert(target='MESH')
    ob = bpy.context.view_layer.objects.active
    ob.name = "Mud"
    m = ob.modifiers.new("Dec", 'DECIMATE'); m.ratio = 0.35
    bpy.ops.object.modifier_apply(modifier="Dec")
    me = ob.data
    n = len(me.vertices)
    co = np.empty(n * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    t = 0.5 + 0.5 * np.sin(co[:, 0] * 37 + np.sin(co[:, 1] * 53) * 2 + co[:, 2] * 29)
    wet = np.array((0.055, 0.032, 0.018)); dry = np.array((0.22, 0.16, 0.10))
    c = wet[None] * (1 - t[:, None]) + dry[None] * t[:, None]
    ca = me.color_attributes.new("Col", 'FLOAT_COLOR', 'POINT')
    ca.data.foreach_set("color", np.hstack([c, np.ones((n, 1))]).ravel())
    bpy.ops.object.shade_smooth()
    return ob


mud = mud_clods()


# =================================================================== piglet
K = 0.573
pmb = bpy.data.metaballs.new("PigMB")
pmb.resolution = 0.010
pmb.threshold = 0.6
pig_mb = bpy.data.objects.new("Pig", pmb)
col.objects.link(pig_mb)
NEG = []


amb = bpy.data.metaballs.new("ArmMB")
amb.resolution = 0.010
amb.threshold = 0.6
arm_mb = bpy.data.objects.new("PigArms", amb)
col.objects.link(arm_mb)


def E(pos, half, rot=(0, 0, 0), neg=False, mirror=False, stiff=2.0, mbd=None):
    variants = [(pos, rot)]
    if mirror:
        variants.append(((-pos[0], pos[1], pos[2]), (rot[0], -rot[1], -rot[2])))
    for p, r in variants:
        e = (mbd or pmb).elements.new(type='ELLIPSOID')
        e.co = Vector(p)
        e.radius = 1.0
        e.size_x, e.size_y, e.size_z = (h / K for h in half)
        e.rotation = Euler([math.radians(a) for a in r]).to_quaternion()
        e.stiffness = stiff
        e.use_negative = neg
        if neg:
            NEG.append((Vector(p), Vector(half)))


HC = Vector((0, 0.0, 1.60))             # head centre
# body: a big round fluffy ball, wider than the head at the bottom
E((0, 0.24, 1.02), (0.41, 0.32, 0.28))
E((0, 0.14, 1.15), (0.41, 0.30, 0.28))                              # big belly
E((0, 0.14, 1.32), (0.36, 0.27, 0.22))                              # no neck at all
E((0.28, 0.12, 1.02), (0.15, 0.17, 0.15), mirror=True)              # love handles
# hind legs folded forward
E((0.25, 0.00, 0.93), (0.14, 0.19, 0.12), mirror=True)
E((0.25, -0.14, 0.90), (0.09, 0.08, 0.09), mirror=True)
# chubby arms as a separate blob so they stay readable against the belly
E((0.35, -0.08, 1.29), (0.12, 0.12, 0.12), mirror=True, mbd=amb)
E((0.31, -0.18, 1.30), (0.10, 0.10, 0.09), rot=(0, 0, 25), mirror=True, mbd=amb)
E((0.25, -0.25, 1.30), (0.08, 0.075, 0.075), mirror=True, mbd=amb)
E((0.215, -0.285, 1.295), (0.07, 0.06, 0.062), mirror=True, mbd=amb)   # paws on the knobs
# head: huge and round, laughing cheeks pushed up into the eyes
E(HC, (0.38, 0.32, 0.31))
E(HC + Vector((0, 0.03, 0.08)), (0.33, 0.27, 0.24))                 # rounder crown
E((0.20, -0.16, 1.50), (0.165, 0.145, 0.145), mirror=True)          # fat cheeks
E((0.20, -0.20, 1.60), (0.11, 0.09, 0.08), mirror=True)             # cheek tops squeeze the eyes
E((0.29, -0.04, 1.46), (0.13, 0.15, 0.15), mirror=True)             # jowls
E((0, -0.19, 1.37), (0.19, 0.14, 0.10))                             # chin / lower jaw
E((0, -0.10, 1.30), (0.24, 0.15, 0.09))                             # double chin
# snout: big, protruding, slightly above the middle of the face
SN = Vector((0, -0.315, 1.63))
E(SN, (0.125, 0.085, 0.08))
E(SN + Vector((0, -0.072, 0)), (0.12, 0.028, 0.077), stiff=3.0)
# laughing open mouth right under the snout
MOUTH = Vector((0, -0.335, 1.45))
MOUTH_H = Vector((0.112, 0.13, 0.082))
NOSTRILS = [(Vector((s * 0.046, -0.41, 1.63)), Vector((0.02, 0.03, 0.034))) for s in (1, -1)]


def pig_ear(side):
    base = Vector((0.25 * side, 0.03, 1.83))
    zw = Vector((0.88 * side, -0.14, 0.42)).normalized()       # out, only a little up
    yw = Vector((0.0, -1.0, 0.25))                              # opening faces forward
    yw = (yw - zw * yw.dot(zw)).normalized()
    xw = yw.cross(zw)
    R = Matrix((xw, yw, zw)).transposed()
    down = R.transposed() @ Vector((0, 0, -1))
    me = bpy.data.meshes.new("Ear")
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=44, v_segments=32, radius=1.0)
    for v in bm.verts:
        x, y, z = v.co
        t = (z + 1) / 2                                         # 0 base .. 1 tip
        w = math.sin(math.pi * min(1.0, 0.22 + t * 0.85)) ** 0.7 * (1 - t) ** 0.2 + 0.04
        cup = 0.8 * (1 - min(1.0, (x / max(w, 1e-3)) ** 2)) * (1 - t * 0.5)
        p = Vector((x * w * 0.235, y * 0.028 + cup * 0.065, t * 0.47))
        ang = math.radians(55) * t ** 1.6                       # tip folds forward
        c, s_ = math.cos(ang), math.sin(ang)
        p = Vector((p.x, p.y * c + p.z * s_ * 0.8, -p.y * s_ + p.z * c))
        p += down * 0.21 * t ** 1.8                             # heavy floppy droop                             # and droops
        v.co = p
    bm.normal_update()
    inner = bm.verts.layers.float.new("earin")
    for v in bm.verts:
        v[inner] = max(0.0, min(1.0, v.normal.y * 2))
    bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new("Ear", me)
    col.objects.link(ob)
    ob.matrix_world = Matrix.Translation(base) @ R.to_4x4()
    return ob


select_only([arm_mb], arm_mb)
bpy.ops.object.convert(target='MESH')
arms = bpy.context.view_layer.objects.active
select_only([pig_mb], pig_mb)
bpy.ops.object.convert(target='MESH')
pig = bpy.context.view_layer.objects.active
pig.name = "Pig"
for o in list(col.objects):
    if o.type == 'META':
        bpy.data.objects.remove(o)
def cutter(c, h, name, vshape=False):
    me_ = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=32, radius=1.0)
    for v in bm.verts:
        x, y, z = v.co
        if vshape:
            z = z * (0.6 if z > 0 else 1.12)                # flat top, round deep bottom
            x = x * (1.0 - 0.22 * max(0.0, -z) ** 2)        # bottom narrows a little, stays round (U)
            z = z + 0.28 * x * x                            # corners lifted into a grin
        else:
            z = z * (0.75 if z > 0 else 1.0)
        v.co = Vector((x * h[0], y * h[1], z * h[2]))
    bm.to_mesh(me_); bm.free()
    o = bpy.data.objects.new(name, me_); col.objects.link(o)
    o.location = c
    return o


cutters = [cutter(MOUTH, MOUTH_H, "MouthCut", vshape=True)] + [cutter(c, h, "NostrilCut") for c, h in NOSTRILS]
for ct in cutters:
    m = pig.modifiers.new("Cut", 'BOOLEAN'); m.operation = 'DIFFERENCE'; m.object = ct
    select_only([pig], pig)
    bpy.ops.object.modifier_apply(modifier=m.name)
mc = cutters[0]
MOUTH_BVH = BVHTree.FromPolygons([v.co + mc.location for v in mc.data.vertices],
                                 [tuple(p.vertices) for p in mc.data.polygons])
for ct in cutters:
    bpy.data.objects.remove(ct)
select_only([arms, pig], pig)          # arms join after the cuts (booleans dislike overlapping shells)
bpy.ops.object.join()
m = pig.modifiers.new("Remesh", 'REMESH'); m.mode = 'VOXEL'; m.voxel_size = 0.0055
m = pig.modifiers.new("Smooth", "SMOOTH"); m.factor = 0.7; m.iterations = 14
m = pig.modifiers.new("Dec", 'DECIMATE'); m.ratio = 0.45
select_only([pig], pig)
for mod in list(pig.modifiers):
    bpy.ops.object.modifier_apply(modifier=mod.name)

# surface helpers for eyes (ray-cast from the front onto the head)
pig_bvh = BVHTree.FromObject(pig, bpy.context.evaluated_depsgraph_get())


def hit(x, z, y0=-1.0):
    loc, nrm, _, _ = pig_bvh.ray_cast(Vector((x, y0, z)), Vector((0, 1, 0)))
    return loc, nrm


def eye_frame(s):
    c, n_ = hit(s * 0.215, 1.70)
    pin, _ = hit(s * 0.17, 1.69)
    pout, _ = hit(s * 0.265, 1.67)
    T_ = pout - pin; T_ = (T_ - n_ * T_.dot(n_)).normalized()
    B_ = n_.cross(T_) * s
    if B_.z < 0:
        B_ = -B_
    return c, n_, T_, B_


# eye sockets: press the eye area in, keep a soft brow ridge above it
pm = pig.data
pn = len(pm.vertices)
P = np.empty(pn * 3); pm.vertices.foreach_get("co", P); P = P.reshape(-1, 3)
PN = np.empty(pn * 3); pm.vertices.foreach_get("normal", PN); PN = PN.reshape(-1, 3)
disp = np.zeros(pn)
SOCK_W = np.zeros(pn)
for s_ in (1, -1):
    c, n_, T_, B_ = eye_frame(s_)
    rel = P - np.array(c)
    u_ = rel @ np.array(T_) / 0.092
    v_ = rel @ np.array(B_) / 0.066
    w_ = rel @ np.array(n_)
    near = np.abs(w_) < 0.09
    sock = near * np.exp(-(u_ ** 2 + (v_ + 0.1) ** 2) * 1.1)
    SOCK_W = np.maximum(SOCK_W, sock)
    disp += near * (-0.020 * np.exp(-(u_ ** 2 + (v_ + 0.1) ** 2) * 1.1)
                    + 0.006 * np.exp(-(u_ ** 2 / 1.6 + ((v_ - 1.2) / 0.45) ** 2))
                    + 0.004 * np.exp(-(u_ ** 2 / 1.2 + ((v_ + 1.3) / 0.4) ** 2)))
for sx in (1, -1):                                      # laughing mouth corners dig into the cheeks
    cx = MOUTH.x + sx * MOUTH_H.x * 1.08
    cz = MOUTH.z + 0.28 * MOUTH_H.z + 0.004
    cp, _ = hit(cx, cz)
    if cp is not None:
        dd = np.linalg.norm(P - np.array(cp), axis=1)
        disp += -0.009 * np.exp(-(dd / 0.017) ** 2)
P += PN * disp[:, None]
pm.vertices.foreach_set("co", P.ravel())
sa = pm.attributes.new("socket", 'FLOAT', 'POINT'); sa.data.foreach_set("value", SOCK_W.astype(np.float32))
pm.update()
pig_bvh = BVHTree.FromObject(pig, bpy.context.evaluated_depsgraph_get())


# ---- realistic closed, laughing eyes -------------------------------------------
# Each eye is a fine sculpted skin patch laid over the head: the eyeball bulges
# under the lid, the upper lid has a thick fold, the laughing cheek pushes up
# from below, and the two lids meet in a deep, dark slit lined with real lashes.
def gauss(x, w):
    return math.exp(-(x / w) ** 2)


lin3 = lambda c: tuple(v ** 2.2 for v in c)
SKIN = lin3((0.90, 0.52, 0.62)); LID = lin3((0.84, 0.44, 0.54)); SLIT = lin3((0.07, 0.025, 0.03))
LASHLINE = lin3((0.05, 0.02, 0.025))
EYE_PTS = []
lid_bm = bmesh.new()
lid_col = lid_bm.loops.layers.float_color.new("Col")
LASH = Builder("Pig_Eyes")
NU, NV = 90, 64
for s in (1, -1):
    c_world, n_c, T, B = eye_frame(s)                                   # inside the carved socket
    A, Bh = 0.086, 0.062                                                # patch half-size (m)

    def slit_v(u):                                                      # "∩" curve of the closed lids
        return 0.55 * (1 - u * u) - 0.22 - 0.10 * u

    grid = []
    for i in range(NU + 1):
        u = -1 + 2 * i / NU
        row = []
        for j in range(NV + 1):
            v = -1 + 2 * j / NV
            q = c_world + T * (u * A) + B * (v * Bh)
            loc, nrm, _, _ = pig_bvh.find_nearest(q)
            r = math.sqrt(u * u + v * v)
            edge = max(0.0, min(1.0, (1.0 - r) / 0.7))
            edge = edge * edge * (3 - 2 * edge)
            d = (v - slit_v(u)) * Bh                                    # signed distance to slit (m)
            end = max(0.0, 1 - u * u) ** 0.35                           # crease fades at the corners
            h = 0.0
            h += 0.016 * gauss(u, 0.8) * gauss(d + 0.003, 0.028)        # eyeball under the lids
            h += 0.011 * gauss(d - 0.011, 0.009) * end                 # upper lid fold
            h += 0.006 * gauss(d + 0.013, 0.011) * end                 # cheek pushing the lower lid up
            h -= 0.015 * gauss(d, 0.0045) * end                         # the slit itself
            h -= 0.004 * gauss(d - 0.022, 0.0045) * end                 # crease above the upper lid
            h -= 0.0022 * gauss(d + 0.024, 0.0035) * end                # lower lid line
            h = h * edge + 0.0012 * edge - 0.004 * (1 - edge)
            col_ = [SKIN[k] * (1 - 0.45 * gauss(d - 0.008, 0.016) * end) + LID[k] * 0.45 * gauss(d - 0.008, 0.016) * end
                    for k in range(3)]
            occ = 0.30 * gauss(d, 0.012) * end + 0.18 * gauss(d - 0.022, 0.005) * end + 0.12 * gauss(d + 0.024, 0.005) * end
            ring = max(0.0, min(1.0, (r - 0.35) / 0.6))                 # hollow of the socket around the lids
            under_brow = gauss(v - 0.85, 0.3) * 0.25 + gauss(u + 0.85, 0.3) * 0.15
            occ = occ + 0.25 * ring + under_brow * 0.6 * (1 - ring)
            col_ = [col_[k] * (1 - min(0.75, occ)) for k in range(3)]
            dk = gauss(d, 0.0058) * end ** 0.6
            col_ = [col_[k] * (1 - dk) + SLIT[k] * dk for k in range(3)]
            ll = gauss(d - 0.0045, 0.0042) * end ** 0.6
            col_ = [col_[k] * (1 - ll * 0.95) + LASHLINE[k] * ll * 0.95 for k in range(3)]
            row.append((lid_bm.verts.new(loc + nrm * h), col_))
        grid.append(row)
    for i in range(NU):
        for j in range(NV):
            q = [grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]]
            f = lid_bm.faces.new([x[0] for x in (q if s > 0 else q[::-1])])
            for loop in f.loops:
                cc = next(x[1] for x in q if x[0] is loop.vert)
                loop[lid_col] = (*cc, 1.0)
    # slit points (for the fur mask) and lashes hanging from the upper lid
    for k in range(41):
        u = -0.95 + 1.9 * k / 40
        v = slit_v(u)
        loc, nrm, _, _ = pig_bvh.find_nearest(c_world + T * (u * A) + B * (v * Bh))
        EYE_PTS.append(loc.copy())
    rng_l = np.random.default_rng(3 if s > 0 else 4)
    for k in range(78):
        u = -0.85 + 1.8 * (k + rng_l.uniform(-0.4, 0.4)) / 77
        v = slit_v(u) + 0.004 / Bh
        loc, nrm, _, _ = pig_bvh.find_nearest(c_world + T * (u * A) + B * (v * Bh))
        dslope = (slit_v(u + 0.01) - slit_v(u - 0.01)) / 0.02 * Bh / A   # follow the curve's normal
        down = (-B + T * dslope).normalized()
        L = (0.016 + 0.018 * max(0.0, (u + 0.75) / 1.68) ** 1.5) * rng_l.uniform(0.85, 1.15)
        splay = T * (0.35 * u)
        p0 = loc + nrm * 0.0035
        path = [p0]
        for t in (0.33, 0.66, 1.0):
            path.append(p0 + (down * (1 - 0.35 * t) + nrm * (0.55 + 0.9 * t * t) + splay).normalized() * L * t)
        prof_n = 5
        tmp = bmesh.new()
        rings = []
        for idx, pp in enumerate(path):
            tt = idx / (len(path) - 1)
            rad = 0.0024 * (1 - 0.8 * tt)
            tan = (path[min(idx + 1, 3)] - path[max(idx - 1, 0)]).normalized()
            ax = tan.cross(nrm).normalized(); ay = tan.cross(ax)
            rings.append([tmp.verts.new(pp + (ax * math.cos(2 * math.pi * q_ / prof_n) +
                                               ay * math.sin(2 * math.pi * q_ / prof_n)) * rad)
                          for q_ in range(prof_n)])
        for r0, r1 in zip(rings[:-1], rings[1:]):
            for q_ in range(prof_n):
                tmp.faces.new((r0[q_], r0[(q_ + 1) % prof_n], r1[(q_ + 1) % prof_n], r1[q_]))
        tmp.faces.new(rings[-1])
        bmesh.ops.recalc_face_normals(tmp, faces=tmp.faces)
        LASH._merge(tmp, Matrix.Identity(4))
lid_me = bpy.data.meshes.new("Pig_EyeLids")
lid_bm.to_mesh(lid_me); lid_bm.free()
lid_me.color_attributes.active_color = lid_me.color_attributes["Col"]
for pl in lid_me.polygons:
    pl.use_smooth = True
lids = bpy.data.objects.new("Pig_EyeLids", lid_me)
col.objects.link(lids)
eyes = LASH.finish()

# mouth interior pieces: tongue + two little teeth + hooves
TONGUE = Builder("Pig_Tongue")
TONGUE.sphere(MOUTH + Vector((0, 0.055, -0.058)), 1.0, scale=(0.074, 0.075, 0.027), seg=40)
tongue = TONGUE.finish()
for v in tongue.data.vertices:                     # centre groove + slightly pointed, curled tip
    rel = v.co - (MOUTH + Vector((0, 0.055, -0.058)))
    if rel.z > 0:
        v.co.z -= 0.006 * math.exp(-(rel.x / 0.012) ** 2) * (rel.z / 0.027)
    v.co.z += 0.010 * max(0.0, -rel.y / 0.075) ** 2


def mouth_outline(th):
    x, z = math.cos(th), math.sin(th)
    z = z * (0.6 if z > 0 else 1.12)
    x = x * (1.0 - 0.22 * max(0.0, -z) ** 2)
    z = z + 0.28 * x * x
    return x * MOUTH_H.x, z * MOUTH_H.z


LIPS_B = bmesh.new()
NL, PRF = 140, 12
ctrs, rads, outs, nrms = [], [], [], []
for k in range(NL):
    th = 2 * math.pi * k / NL
    x, z = mouth_outline(th)
    out = Vector((x, 0, z)).normalized()
    p = nrm = None
    for gi in range(60):                           # walk outwards until the ray lands on the face, not in the hole
        grow = 0.70 + gi * 0.008
        hp, hn = hit(MOUTH.x + x * grow, MOUTH.z + z * grow)
        if hp is not None and hp.y < MOUTH.y + 0.035:
            p, nrm = hp, hn
            break
    if p is None:
        continue
    sz = math.sin(th)
    r = 0.0075 + 0.0115 * (-sz) ** 0.8 if sz < 0 else 0.0065 + 0.0035 * sz
    ctrs.append(p); rads.append(r); outs.append(out); nrms.append(nrm)
m_ = len(ctrs)
for _ in range(6):                                 # smooth the rim so the lip runs clean
    ctrs = [(ctrs[i - 1] + ctrs[i] * 2 + ctrs[(i + 1) % m_]) / 4 for i in range(m_)]
    nrms = [(nrms[i - 1] + nrms[i] * 2 + nrms[(i + 1) % m_]).normalized() for i in range(m_)]
rings = []
for i in range(m_):
    tan = (ctrs[(i + 1) % m_] - ctrs[i - 1]).normalized()
    ay = (nrms[i] - tan * nrms[i].dot(tan)).normalized()
    ax = tan.cross(ay)
    if ax.dot(outs[i]) < 0:
        ax = -ax
    r = rads[i]
    ctr = ctrs[i] + ay * (r * 0.35) - ax * (r * 0.55)
    rings.append([LIPS_B.verts.new(ctr + (ax * math.cos(2 * math.pi * q_ / PRF) * 1.15 +
                                          ay * math.sin(2 * math.pi * q_ / PRF)) * r) for q_ in range(PRF)])
for r0, r1 in zip(rings, rings[1:] + rings[:1]):
    for q_ in range(PRF):
        LIPS_B.faces.new((r0[q_], r0[(q_ + 1) % PRF], r1[(q_ + 1) % PRF], r1[q_]))
bmesh.ops.recalc_face_normals(LIPS_B, faces=LIPS_B.faces)
lips_me = bpy.data.meshes.new("Pig_Lips")
LIPS_B.to_mesh(lips_me); LIPS_B.free()
for pl in lips_me.polygons:
    pl.use_smooth = True
lips = bpy.data.objects.new("Pig_Lips", lips_me)
col.objects.link(lips)
TEETH = Builder("Pig_Teeth")
for s in (1, -1):
    TEETH.cyl(MOUTH + Vector((s * 0.068, -0.03, 0.05)), (0, 0.3, -1), 0.011, 0.022, seg=10, r2=0.004)
teeth = TEETH.finish()
HOOF = Builder("Pig_Hooves")
for s in (1, -1):
    kt = LEVER_TOP[s]
    for dx in (-0.022, 0.022):
        HOOF.sphere(kt + Vector((dx * 1.1, -0.06, 0.04)), 1.0, scale=(0.026, 0.03, 0.034), seg=20)
    for dx in (-0.026, 0.026):            # hind trotters peeking under the dash
        HOOF.sphere(Vector((s * 0.25 + dx, -0.22, 0.89)), 1.0, scale=(0.026, 0.03, 0.04), seg=16)
hooves = HOOF.finish()


def tail():
    cu = bpy.data.curves.new("Tail", 'CURVE')
    cu.dimensions = '3D'; cu.bevel_depth = 0.022; cu.bevel_resolution = 3; cu.use_fill_caps = True
    sp = cu.splines.new('POLY')
    pts = [(0, 0.50, 0.98), (0, 0.60, 1.0)]
    for i in range(1, 40):
        a = i / 39 * math.pi * 2.6
        r = 0.05 * (1 - i / 70)
        pts.append((r * math.sin(a), 0.60 + i * 0.0025, 1.05 - r * math.cos(a)))
    sp.points.add(len(pts) - 1)
    for p, c in zip(sp.points, pts):
        p.co = (*c, 1)
    ob = bpy.data.objects.new("Tail", cu)
    col.objects.link(ob)
    select_only([ob], ob)
    bpy.ops.object.convert(target='MESH')
    return bpy.context.view_layer.objects.active


parts = [pig_ear(1), pig_ear(-1), tail()]
pig.data.attributes.new("earin", 'FLOAT', 'POINT')
select_only(parts + [pig], pig)
bpy.ops.object.join()
bpy.ops.object.shade_smooth()

# ---- pig vertex colours (rgb) + fur length (alpha)
me = pig.data
n = len(me.vertices)
co = np.empty(n * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
nr = np.empty(n * 3); me.vertices.foreach_get("normal", nr); nr = nr.reshape(-1, 3)
earin = np.empty(n, np.float32); me.attributes["earin"].data.foreach_get("value", earin)
sockw = np.empty(n, np.float32); me.attributes["socket"].data.foreach_get("value", sockw)


def ell(c, h):
    return np.sqrt((((co - np.array(c)) / np.array(h)) ** 2).sum(1))


def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


lin = lambda c: np.power(np.array(c, float), 2.2)
pink = lin((0.99, 0.60, 0.70))
deep = lin((0.96, 0.48, 0.62))
snoutc = lin((0.98, 0.54, 0.66))
lipc = lin((0.82, 0.32, 0.44))
mouthc = lin((0.42, 0.07, 0.10))
nostc = lin((0.45, 0.14, 0.18))
inner = lin((1.0, 0.66, 0.76))
cream = lin((1.0, 0.76, 0.84))

c = np.tile(pink, (n, 1))
fur = np.ones(n)
# lighter belly, a touch of colour on the cheeks
belly = sstep(0.4, 0.9, -nr[:, 1]) * sstep(1.3, 1.1, co[:, 2]) * (co[:, 2] > 0.85)
c = c * (1 - belly[:, None] * 0.5) + cream * belly[:, None] * 0.5
for sx in (1, -1):
    ck = np.clip(1.3 - ell((sx * 0.24, -0.24, 1.53), (0.09, 0.09, 0.08)), 0, 1)
    c = c * (1 - ck[:, None] * 0.35) + deep * ck[:, None] * 0.35
# snout disc
sn = ell(SN + Vector((0, -0.035, 0)), (0.135, 0.11, 0.09))
w = sstep(1.05, 0.85, sn)
c = c * (1 - w[:, None]) + snoutc * w[:, None]
fur = fur * (1 - w * 0.85)
disc = sstep(-0.385, -0.41, co[:, 1]) * w
fur = fur * (1 - disc * 0.9)
for sx in (1, -1):
    nw = sstep(1.5, 1.05, ell((sx * 0.046, -0.41, 1.63), (0.02, 0.03, 0.034)))
    c = c * (1 - nw[:, None]) + nostc * nw[:, None]
    fur = fur * (1 - nw)
# mouth: dark inside, darker lips around it
md = np.empty(n); mdot = np.empty(n)
for i in range(n):
    loc_, nrm_, _, d_ = MOUTH_BVH.find_nearest(Vector(co[i]), 0.08)
    if loc_ is None:
        md[i], mdot[i] = 1.0, 1.0
    else:
        md[i], mdot[i] = d_, Vector(nr[i]).dot(nrm_)
inside = sstep(0.03, 0.018, md) * sstep(-0.1, -0.4, mdot)
lipb = sstep(0.035, 0.012, md) * (1 - inside)
c = c * (1 - lipb[:, None] * 0.7) + lipc * lipb[:, None] * 0.7
deep_m = sstep(-0.40, -0.25, co[:, 1])[:, None]
throat = lin((0.16, 0.02, 0.035))
mc = mouthc * (1 - deep_m) + throat * deep_m
gum = (sstep(0.0, 0.03, co[:, 2] - MOUTH.z) * sstep(-0.33, -0.38, co[:, 1]))[:, None]
mc = mc * (1 - gum * 0.6) + lin((0.78, 0.33, 0.40)) * gum * 0.6
c = c * (1 - inside[:, None]) + mc * inside[:, None]
fur = fur * (1 - inside) * (1 - lipb * 0.8)
# short fur around the eyes so the closed-eye lines read
if EYE_PTS:
    ep = np.array([tuple(p) for p in EYE_PTS])
    dmin = np.min(np.linalg.norm(co[:, None, :] - ep[None, :, :], axis=2), axis=1)
    fur = fur * (0.22 + 0.78 * sstep(0.012, 0.06, dmin))
# short fur on the trotters
for sx in (1, -1):
    tip = np.array(tuple(LEVER_TOP[sx] + Vector((0, -0.07, 0.03))))
    fur = fur * (0.35 + 0.65 * sstep(0.03, 0.08, np.linalg.norm(co - tip, axis=1)))
# eye sockets: shadowed and short-haired so the hollow reads under the fur
sk = sstep(0.05, 0.55, sockw)
c = c * (1 - 0.25 * sk[:, None])
fur = fur * (1 - 0.6 * sk)
# inner ears pinker and less furry
c = c * (1 - earin[:, None] * 0.8) + inner * earin[:, None] * 0.8
fur = fur * (1 - earin * 0.5)

ca = me.color_attributes.new("Col", 'FLOAT_COLOR', 'POINT')
ca.data.foreach_set("color", np.hstack([c, fur[:, None]]).astype(np.float32).ravel())
me.color_attributes.active_color = ca
me.attributes.remove(me.attributes["earin"])
me.attributes.remove(me.attributes["socket"])
print("pig verts", n, "faces", len(me.polygons))


# =================================================================== materials
def principled(name, rgb=(0.8, 0.8, 0.8), rough=0.5, metal=0.0, use_attr=False, spec=0.5):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.diffuse_color = (*rgb, 1)
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = spec
    if use_attr:
        an = mat.node_tree.nodes.new("ShaderNodeVertexColor")
        an.layer_name = "Col"
        mat.node_tree.links.new(an.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (*rgb, 1)
    return mat


pig.data.materials.append(principled("PigFur", rough=0.85, use_attr=True, spec=0.3))
eyes.data.materials.append(principled("PigLash", (0.012, 0.008, 0.008), rough=0.4))
lids.data.materials.append(principled("PigLid", rough=0.55, use_attr=True, spec=0.45))
tongue.data.materials.append(principled("PigTongue", (0.80, 0.22, 0.25), rough=0.35, spec=0.6))
lips.data.materials.append(principled("PigLip", (0.62, 0.16, 0.22), rough=0.3, spec=0.6))
teeth.data.materials.append(principled("PigTooth", (0.92, 0.88, 0.80), rough=0.25))
hooves.data.materials.append(principled("PigHoof", (0.80, 0.40, 0.38), rough=0.5))
mud.data.materials.append(principled("Mud", rough=0.95, use_attr=True, spec=0.3))
dozer["Dozer_Chrome"].data.materials.append(principled("Chrome", (0.55, 0.52, 0.48), rough=0.38, metal=1.0))
dozer["Dozer_Glass"].data.materials.append(principled("Lens", (0.86, 0.82, 0.66), rough=0.28, spec=0.8))


# ---- procedural weathering graph (baked to images)
class G:
    def __init__(self, mat):
        self.nt = mat.node_tree
        self.N = self.nt.nodes
        self.L = self.nt.links

    def node(self, t, **props):
        nd = self.N.new(t)
        for k, v in props.items():
            setattr(nd, k, v)
        return nd

    def put(self, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.L.new(v, sock)
        elif isinstance(v, (tuple, list)) and len(v) == 3 and sock.type == 'RGBA':
            sock.default_value = (*v, 1)
        else:
            sock.default_value = v

    def math(self, op, a, b=0.0, clamp=False):
        nd = self.node("ShaderNodeMath", operation=op, use_clamp=clamp)
        self.put(nd.inputs[0], a); self.put(nd.inputs[1], b)
        return nd.outputs[0]

    def rng(self, v, a, b, c=0.0, d=1.0):
        nd = self.node("ShaderNodeMapRange", clamp=True)
        self.put(nd.inputs[0], v)
        nd.inputs[1].default_value, nd.inputs[2].default_value = a, b
        nd.inputs[3].default_value, nd.inputs[4].default_value = c, d
        return nd.outputs[0]

    def noise(self, vec, scale, detail=6.0, rough=0.55, distort=0.0):
        nd = self.node("ShaderNodeTexNoise")
        self.put(nd.inputs["Vector"], vec)
        nd.inputs["Scale"].default_value = scale
        nd.inputs["Detail"].default_value = detail
        nd.inputs["Roughness"].default_value = rough
        if "Distortion" in nd.inputs:
            nd.inputs["Distortion"].default_value = distort
        return nd.outputs["Fac"]

    def vmul(self, vec, s):
        nd = self.node("ShaderNodeVectorMath", operation='MULTIPLY')
        self.put(nd.inputs[0], vec); nd.inputs[1].default_value = s
        return nd.outputs[0]

    def mix(self, fac, a, b):
        nd = self.node("ShaderNodeMix", data_type='RGBA')
        ins = {s.identifier: s for s in nd.inputs}
        self.put(ins["Factor_Float"], fac); self.put(ins["A_Color"], a); self.put(ins["B_Color"], b)
        return {s.identifier: s for s in nd.outputs}["Result_Color"]

    def mixf(self, fac, a, b):
        nd = self.node("ShaderNodeMix", data_type='FLOAT')
        ins = {s.identifier: s for s in nd.inputs}
        self.put(ins["Factor_Float"], fac); self.put(ins["A_Float"], a); self.put(ins["B_Float"], b)
        return {s.identifier: s for s in nd.outputs}["Result_Float"]


def weathered(name, base, base2, bare, rough_base, mud_amount=1.0, chip_amount=1.0, rust_amount=1.0):
    """Returns (material, sockets) where sockets = {color, rough, height}."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.diffuse_color = (*base, 1)
    g = G(mat)
    tc = g.node("ShaderNodeTexCoord").outputs["Object"]
    sep = g.node("ShaderNodeSeparateXYZ"); g.put(sep.inputs[0], tc)
    z = sep.outputs["Z"]
    # edge mask from bevel-vs-true normal
    bev = g.node("ShaderNodeBevel", samples=8); bev.inputs["Radius"].default_value = 0.018
    geo = g.node("ShaderNodeNewGeometry")
    dot = g.node("ShaderNodeVectorMath", operation='DOT_PRODUCT')
    g.put(dot.inputs[0], bev.outputs["Normal"]); g.put(dot.inputs[1], geo.outputs["Normal"])
    edge = g.rng(g.math('SUBTRACT', 1.0, dot.outputs["Value"]), 0.004, 0.07)
    ao = g.node("ShaderNodeAmbientOcclusion", samples=12); ao.inputs["Distance"].default_value = 0.12
    occl = ao.outputs["AO"]
    cav = g.rng(occl, 0.35, 0.95, 1.0, 0.0)                  # 1 in crevices

    n_low = g.noise(tc, 1.6, 4, 0.5)
    n_chip = g.noise(tc, 9.0, 10, 0.62, 0.3)
    n_fine = g.noise(tc, 45.0, 6, 0.6)
    # chipped paint: along edges + scattered dings
    chip_f = g.math('ADD', g.math('MULTIPLY', edge, 0.85 * chip_amount),
                    g.math('MULTIPLY', g.rng(n_chip, 0.52, 0.68), 0.8 * chip_amount))
    chip_f = g.math('ADD', chip_f, g.math('MULTIPLY', g.rng(n_fine, 0.70, 0.78), 0.5 * chip_amount))
    chip = g.rng(g.math('ADD', chip_f, g.math('MULTIPLY', n_fine, 0.35)), 0.56, 0.64)
    # rust blooms inside the chips and in crevices
    n_rust = g.noise(tc, 4.5, 8, 0.65, 0.6)
    rust = g.rng(g.math('ADD', g.math('MULTIPLY', chip, 0.7),
                        g.math('MULTIPLY', g.math('MULTIPLY', cav, n_rust), 0.9 * rust_amount)), 0.45, 0.8)
    rust = g.math('MULTIPLY', rust, rust_amount, clamp=True)
    # vertical grime / rust streaks running down
    streak_v = g.vmul(tc, (5.0, 5.0, 0.7))
    streak = g.rng(g.noise(streak_v, 3.0, 5, 0.55), 0.55, 0.72)
    # scratches: thin iso-lines of a stretched noise
    sc_v = g.vmul(tc, (3.0, 3.0, 12.0))
    sc_n = g.noise(sc_v, 6.0, 3, 0.5, 1.5)
    scratch = g.rng(g.math('ABSOLUTE', g.math('SUBTRACT', sc_n, 0.5)), 0.0, 0.006, 1.0, 0.0)
    scratch = g.math('MULTIPLY', scratch, g.rng(g.noise(tc, 3.0, 3), 0.5, 0.6), clamp=True)
    # mud: thick near the ground, splatters higher up
    n_mud = g.noise(tc, 3.5, 12, 0.66, 0.4)
    h = g.rng(z, 0.05, 0.75, 1.0, 0.0)
    mud = g.rng(g.math('ADD', g.math('MULTIPLY', h, 0.85), g.math('MULTIPLY', n_mud, 0.55)), 0.68, 0.82)
    splat = g.rng(g.noise(tc, 22.0, 4, 0.5), 0.70, 0.74)
    splat = g.math('MULTIPLY', splat, g.rng(g.noise(tc, 2.0, 2), 0.45, 0.6), clamp=True)
    mud = g.math('MULTIPLY', g.math('MAXIMUM', mud, g.math('MULTIPLY', splat, 0.9)), mud_amount, clamp=True)
    dust = g.math('MULTIPLY', g.rng(n_low, 0.35, 0.7), 0.32)
    wet = g.rng(g.noise(tc, 6.0, 6), 0.4, 0.65)

    paint = g.mix(g.rng(n_low, 0.3, 0.75), base, base2)            # faded / patchy paint
    paint = g.mix(g.math('MULTIPLY', streak, 0.42), paint, (0.18, 0.08, 0.02))
    colr = g.mix(scratch, paint, (0.55, 0.50, 0.42))
    colr = g.mix(chip, colr, bare)
    rust_c = g.mix(g.noise(tc, 14.0, 4), (0.20, 0.06, 0.018), (0.42, 0.15, 0.035))
    colr = g.mix(rust, colr, rust_c)
    grime = g.mix(g.math('MULTIPLY', cav, 0.75), (1, 1, 1), (0.22, 0.17, 0.12))
    mm = g.node("ShaderNodeMix", data_type='RGBA', blend_type='MULTIPLY')
    ins = {s.identifier: s for s in mm.inputs}
    g.put(ins["Factor_Float"], 1.0); g.put(ins["A_Color"], colr); g.put(ins["B_Color"], grime)
    colr = {s.identifier: s for s in mm.outputs}["Result_Color"]
    colr = g.mix(dust, colr, (0.36, 0.26, 0.16))
    mud_c = g.mix(wet, (0.26, 0.17, 0.09), (0.07, 0.042, 0.022))
    colr = g.mix(mud, colr, mud_c)

    rough = g.mixf(chip, rough_base, 0.55)
    rough = g.mixf(rust, rough, 0.92)
    rough = g.mixf(dust, rough, 0.9)
    rough = g.mixf(mud, rough, g.mixf(wet, 0.95, 0.55))
    height = g.math('ADD', g.math('MULTIPLY', mud, g.math('ADD', 0.6, g.math('MULTIPLY', n_fine, 0.8))),
                    g.math('MULTIPLY', rust, g.math('MULTIPLY', n_fine, 0.6)))
    height = g.math('SUBTRACT', height, g.math('MULTIPLY', chip, 0.25))
    height = g.math('SUBTRACT', height, g.math('MULTIPLY', scratch, 0.15))

    bsdf = g.N["Principled BSDF"]
    g.put(bsdf.inputs["Base Color"], colr)
    g.put(bsdf.inputs["Roughness"], rough)
    bump = g.node("ShaderNodeBump"); bump.inputs["Strength"].default_value = 0.55
    bump.inputs["Distance"].default_value = 0.004
    g.put(bump.inputs["Height"], height)
    g.put(bsdf.inputs["Normal"], bump.outputs["Normal"])
    return mat, {"color": colr, "rough": rough}


Y_PAINT = (0.80, 0.36, 0.004)      # linear: saturated toy-yellow
Y_FADE = (0.62, 0.32, 0.03)
paint_mat, paint_s = weathered("YellowPaint", Y_PAINT, Y_FADE, (0.06, 0.055, 0.05), 0.42)
dark_mat, dark_s = weathered("BlackMetal", (0.022, 0.021, 0.02), (0.04, 0.036, 0.03), (0.30, 0.28, 0.25), 0.5,
                             mud_amount=0.9, chip_amount=0.8)
rub_mat, rub_s = weathered("Rubber", (0.018, 0.018, 0.018), (0.03, 0.028, 0.026), (0.05, 0.05, 0.05), 0.82,
                           mud_amount=1.25, chip_amount=0.0, rust_amount=0.0)
dozer["Dozer_Paint"].data.materials.append(paint_mat)
dozer["Dozer_Dark"].data.materials.append(dark_mat)
dozer["Dozer_Rubber"].data.materials.append(rub_mat)


def unwrap(ob):
    select_only([ob], ob)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=0.004, scale_to_bounds=False)
    bpy.ops.object.mode_set(mode='OBJECT')


def bake_material(ob, mat, sockets, res, tag):
    """Bake colour/roughness/normal of the procedural graph into images,
    then rebuild the material with plain image textures (glTF friendly)."""
    nt = mat.node_tree
    out = nt.nodes["Material Output"]
    bsdf = nt.nodes["Principled BSDF"]
    imgs = {}
    for kind in ("color", "rough", "normal"):
        img = bpy.data.images.new(f"{tag}_{kind}", res, res, alpha=False, float_buffer=False)
        img.colorspace_settings.name = 'sRGB' if kind == "color" else 'Non-Color'
        tex = nt.nodes.new("ShaderNodeTexImage"); tex.image = img
        for nd in nt.nodes:
            nd.select = False
        tex.select = True; nt.nodes.active = tex
        select_only([ob], ob)
        if kind == "normal":
            nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
            bpy.ops.object.bake(type='NORMAL', normal_space='TANGENT', margin=6, use_clear=True)
        else:
            em = nt.nodes.new("ShaderNodeEmission")
            src = sockets[kind]
            if kind == "rough":
                nt.links.new(src, em.inputs["Color"])
            else:
                nt.links.new(src, em.inputs["Color"])
            nt.links.new(em.outputs[0], out.inputs["Surface"])
            bpy.ops.object.bake(type='EMIT', margin=6, use_clear=True)
            nt.nodes.remove(em)
        img.filepath_raw = os.path.join(TEX_DIR, f"{tag}_{kind}.png")
        img.file_format = 'PNG'
        img.save()
        nt.nodes.remove(tex)
        imgs[kind] = img
        print("baked", tag, kind, flush=True)
    # rebuild as an image-texture material
    for nd in list(nt.nodes):
        if nd.bl_idname not in ("ShaderNodeOutputMaterial",):
            nt.nodes.remove(nd)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    tc = nt.nodes.new("ShaderNodeTexImage"); tc.image = imgs["color"]
    tr = nt.nodes.new("ShaderNodeTexImage"); tr.image = imgs["rough"]
    tn = nt.nodes.new("ShaderNodeTexImage"); tn.image = imgs["normal"]
    sepc = nt.nodes.new("ShaderNodeSeparateColor")
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(tc.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tr.outputs["Color"], sepc.inputs[0])
    nt.links.new(sepc.outputs[0], bsdf.inputs["Roughness"])
    nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Metallic"].default_value = 0.0


if BAKE:
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 12
    scene.render.bake.margin = 6
    for ob, mat, s, res, tag in ((dozer["Dozer_Paint"], paint_mat, paint_s, 2048, "paint"),
                                 (dozer["Dozer_Dark"], dark_mat, dark_s, 1024, "dark"),
                                 (dozer["Dozer_Rubber"], rub_mat, rub_s, 1024, "rubber")):
        unwrap(ob)
        bake_material(ob, mat, s, res, tag)

# group everything under two parents (handy in Blender, keeps glTF tidy)
for name, members in (("Bulldozer", list(dozer.values()) + [mud]),
                      ("Piglet", [pig, eyes, lids, lips, tongue, teeth, hooves])):
    root = bpy.data.objects.new(name, None)
    col.objects.link(root)
    for o in members:
        o.parent = root

# =================================================================== previews
if PREVIEW:
    scene.render.engine = 'BLENDER_WORKBENCH'
    scene.display.shading.light = 'STUDIO'
    scene.display.shading.color_type = 'TEXTURE' if BAKE else 'VERTEX'
    scene.render.resolution_x, scene.render.resolution_y = 900, 700
    world = bpy.data.worlds.new("W"); scene.world = world
    cam_data = bpy.data.cameras.new("Cam"); cam_data.lens = 40
    cam = bpy.data.objects.new("Cam", cam_data); col.objects.link(cam); scene.camera = cam
    views = {
        "front": ((0.9, -4.6, 1.1), Vector((0, -0.3, 0.9))),
        "orig": ((0.35, -3.6, 0.55), Vector((0, -0.3, 1.1))),
        "side": ((-4.8, -0.2, 1.3), Vector((0, -0.2, 0.9))),
        "back": ((3.2, 3.6, 2.4), Vector((0, 0, 0.9))),
        "face": ((0.25, -1.8, 1.7), Vector((0, -0.1, 1.55))),
        "eye": ((0.3, -0.95, 1.72), Vector((0.2, -0.2, 1.68))),
    }
    for vname, (pos, tgt) in views.items():
        cam.location = pos
        cam.rotation_euler = (tgt - Vector(pos)).to_track_quat('-Z', 'Y').to_euler()
        scene.render.filepath = os.path.join(OUT, f"preview_{vname}.png")
        bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(cam)

# =================================================================== save / export
os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "blender", "pig_dozer.blend"))
props = bpy.ops.export_scene.gltf.get_rna_type().properties.keys()
kw = dict(
    filepath=os.path.join(OUT, "models", "pig_dozer.glb"),
    export_format='GLB',
    export_draco_mesh_compression_enable=True,
    export_draco_mesh_compression_level=7,
    export_draco_position_quantization=16,
    export_draco_normal_quantization=12,
    export_yup=True,
    export_apply=True,
)
if "export_image_format" in props:
    kw["export_image_format"] = 'JPEG'
for q in ("export_image_quality", "export_jpeg_quality"):
    if q in props:
        kw[q] = 88
if "export_vertex_color" in props:
    kw["export_vertex_color"] = 'MATERIAL'
bpy.ops.export_scene.gltf(**kw)
print("EXPORT DONE")
