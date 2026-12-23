"""Build Stumpy in Blender from the traced shapes. Runs without a window:

  Blender -b --factory-startup --python tools/stumpy/build.py -- TEX_DIR OUT_DIR [RENDER_DIR]

Metres, Z up, origin on the ground at the trunk's centre, face toward -Y.
Every traced point is put in 3D by casting a ray from the photo's camera, so a render
from that camera lines up with the photo.
"""
import math
import random
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import delaunay_2d_cdt

sys.path.insert(0, str(Path(__file__).parent))
import shapes as S

args = sys.argv[sys.argv.index("--") + 1:]
TEX, OUT = Path(args[0]), Path(args[1])
RENDER = Path(args[2]) if len(args) > 2 else None
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(5)
random.seed(5)
CAM = np.array([0.0, -S.D, S.CAM_Z])
X0 = (995 - S.CX) * S.D / S.F          # the trunk's centre line in the photo


def ray(px, py):
    return np.array([(px - S.CX) / S.F, 1.0, (S.CY - py) / S.F])


def at(px, py, depth):
    return CAM + ray(px, py) * depth


def project(p):
    q = np.asarray(p) - CAM
    return S.CX + S.F * q[..., 0] / q[..., 1], S.CY - S.F * q[..., 2] / q[..., 1]


def smooth(a, lo, hi):
    t = np.clip((a - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------ materials
def material(name, image=None, color=(1, 1, 1), rough=0.9):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = rough
    b.inputs["Specular IOR Level"].default_value = 0.15
    if image is not None:
        t = m.node_tree.nodes.new("ShaderNodeTexImage")
        t.image = image
        m.node_tree.links.new(t.outputs["Color"], b.inputs["Base Color"])
    else:
        b.inputs["Base Color"].default_value = (*color, 1)
    m.use_backface_culling = False
    return m


def srgb(h):
    c = np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return tuple(np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4))


parts_img = bpy.data.images.load(str(TEX / "parts.jpg"))
PARTS = material("parts", parts_img)
SOLID = {}


def solid(h, rough=0.85):
    return SOLID.setdefault(h, material("paint_" + h[1:], color=srgb(h), rough=rough))


root = bpy.data.objects.new("stumpy", None)
for o in list(bpy.data.objects):
    if o is not root:
        bpy.data.objects.remove(o)
bpy.context.scene.collection.objects.link(root)


def add(name, verts, faces, mat, uv=None, shade=True):
    """uv: 'photo', or one (u, v) per vertex, or None. mat: one material, or (list, per-face index)."""
    verts = np.asarray(verts, float)
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts.tolist(), [], [tuple(int(i) for i in f) for f in faces])
    if isinstance(mat, tuple):
        for m in mat[0]:
            me.materials.append(m)
        me.polygons.foreach_set("material_index", np.asarray(mat[1], np.int32))
    else:
        me.materials.append(mat)
    if uv is not None:
        if isinstance(uv, str):
            px, py = project(verts)
            uv = np.c_[(px - 440) / 820, 1 - py / 1160]
        li = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", li)
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.asarray(uv, np.float32)[li].ravel())
    me.polygons.foreach_set("use_smooth", np.full(len(me.polygons), shade))
    me.validate()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.parent = root
    return ob


# ------------------------------------------------------------------ trunk
NT, NZ, H = 420, 132, 2.62
theta = np.linspace(-np.pi, np.pi, NT, endpoint=False)      # 0 faces the camera, + is right
zs = H * np.linspace(0, 1, NZ) ** 1.15
o = np.array(S.OUTLINE, float)


def lobe(center, width):
    d = (theta - math.radians(center) + np.pi) % (2 * np.pi) - np.pi
    return np.exp(-(d / math.radians(width)) ** 2)


def base_radius():
    """Radius (theta, z): round above, buttress roots below. The two visible roots are
    solved so the outline matches the photo; the back ones are guesses."""
    core = np.full(NZ, 0.50) + 0.035 * (1 - smooth(zs, 0, 1.0))
    left_foot, right_foot = lobe(-82, 24), lobe(57, 20)
    arch = lobe(24, 13)
    back = 0.62 * lobe(165, 24) + 0.52 * lobe(115, 17) + 0.55 * lobe(-138, 19)
    flare = np.clip(1 - zs / 0.95, 0, 1) ** 2.1
    r = core[:, None] + flare[:, None] * back[None] + (0.20 * (1 - smooth(zs, 0.25, 0.75)))[:, None] * arch[None]
    al, ar, cx = np.zeros(NZ), np.zeros(NZ), np.zeros(NZ)
    side_l, side_r = lobe(-90, 40), lobe(90, 40)
    st, ct = np.sin(theta), np.cos(theta)
    low = 1 - smooth(zs, 0.55, 1.0)
    for _ in range(60):
        wl = left_foot[None] * low[:, None] + side_l[None] * (1 - low[:, None])
        wr = right_foot[None] * low[:, None] + side_r[None] * (1 - low[:, None])
        rr = r + al[:, None] * wl + ar[:, None] * wr
        px, py = project(np.stack([X0 + rr * st, -rr * ct, np.repeat(zs[:, None], NT, 1)], -1))
        i, j = px.argmin(1), px.argmax(1)
        n = np.arange(NZ)
        el = px[n, i] - np.interp(py[n, i], o[:, 0], o[:, 1])
        er = np.interp(py[n, j], o[:, 0], o[:, 2]) - px[n, j]
        k = 0.5 * S.D / S.F
        al += k * el; ar += k * er
        ker = np.array([1, 2, 1]) / 4
        al[1:-1] = np.convolve(al, ker, "valid"); ar[1:-1] = np.convolve(ar, ker, "valid")
    print(f"outline error px: left {np.abs(el).mean():.1f} max {np.abs(el).max():.1f}, right {np.abs(er).mean():.1f} max {np.abs(er).max():.1f}")
    return rr


R0 = base_radius()


def surface(r):
    return np.stack([X0 + r * np.sin(theta)[None], -r * np.cos(theta)[None], np.repeat(zs[:, None], NT, 1)], -1)


def grid_faces(ny, nx):
    a = np.arange(ny * nx).reshape(ny, nx)
    b = np.roll(a, -1, 1)
    return np.stack([a[:-1], b[:-1], b[1:], a[1:]], -1).reshape(-1, 4)


smooth_pts = surface(R0)
SMOOTH = BVHTree.FromPolygons(smooth_pts.reshape(-1, 3).tolist(), grid_faces(NZ, NT).tolist())


def hit(px, py):
    """Depth of the smooth trunk along the photo ray, clamped just inside the outline."""
    L, Rr = np.interp(py, o[:, 0], o[:, 1]), np.interp(py, o[:, 0], o[:, 2])
    x = min(max(px, L + 5), Rr - 5)
    for dx in (0, 3, 6, 10, 16, 24):
        d = Vector(ray(x + (dx if x < 995 else -dx), py))
        p = SMOOTH.ray_cast(Vector(CAM), d.normalized())[0]
        if p is not None:
            return p.y - CAM[1]
    return S.D


# Relief from the paint/bark itself, plus vertical grain.
clean = bpy.data.images.load(str(TEX / "trunk_clean.png"))
cw, ch = clean.size
CL = np.array(clean.pixels[:], np.float32).reshape(ch, cw, 4)[::-1, :, :3]     # sRGB values, top row first
CX0, CY0 = 690, 360


def sample(px, py):
    x, y = np.clip(px - CX0, 0, cw - 1.01), np.clip(py - CY0, 0, ch - 1.01)
    i, j = y.astype(int), x.astype(int)
    fy, fx = (y - i)[..., None], (x - j)[..., None]
    return (CL[i, j] * (1 - fy) * (1 - fx) + CL[i, j + 1] * (1 - fy) * fx + CL[i + 1, j] * fy * (1 - fx) + CL[i + 1, j + 1] * fy * fx)


def grain(t, z):
    g = np.zeros(np.broadcast(t, z).shape)
    for k, amp in ((23, .4), (41, .3), (67, .2), (109, .1)):
        ph = rng.uniform(0, 6.28)
        g += amp * np.sin(k * t + ph + 1.3 * np.sin(2.1 * z + ph) + 0.6 * np.sin(5.3 * z + 2 * ph))
    return g


px, py = project(smooth_pts)
front = np.cos(theta)[None] > 0.15
boards = smooth(px, 978, 990) * (1 - smooth(px, 1078, 1090)) * (py < 880) * front
rough = 1 - 0.85 * boards
r = R0 + 0.011 * grain(theta[None], zs[:, None]) * rough
r += np.where(front, 0.010 * (sample(px, py).mean(-1) - 0.45) * rough, 0)
# The hollow in the right root, and the arch of bark around it.
e = np.hypot((px - 1096) / 14, (py - 1015) / 52)
r = np.where(front, r - 0.24 * (1 - smooth(e, 0.75, 1.1)) + 0.03 * np.exp(-((e - 1.7) / 0.45) ** 2), r)
# Recess behind the bottom of the maze panel, so it hangs clear.
r = np.where(front, r - 0.09 * smooth(px, 890, 920) * (1 - smooth(px, 1035, 1060)) * smooth(py, 940, 1000), r)

# Splintered top: each slat keeps its own height and stands in or out a little.
sx, sy = np.array(S.SPLINTERS, float).T
edges = (sx[1:] + sx[:-1]) / 2
top_z, slat = np.zeros(NT), np.zeros(NT)
back_slats = np.cumsum(rng.uniform(math.radians(2.2), math.radians(5), 200)) - np.pi
bh = rng.uniform(2.36, 2.50, 200); bo = rng.uniform(-.018, .014, 200)
for t in range(NT):
    p = smooth_pts[np.searchsorted(zs, 2.3), t]
    x, _ = project(p)
    if abs(theta[t]) < math.radians(82):
        k = int(np.searchsorted(edges, x))
        depth = hit(x, 440)
        top_z[t] = at(x, sy[k], depth)[2]
        slat[t] = 0 if 1026 < x < 1085 else ((k * 7919) % 11 - 5) * 0.003
    else:
        k = int(np.searchsorted(back_slats, theta[t]))
        top_z[t], slat[t] = bh[k], bo[k]
r += slat[None] * smooth(zs, 1.9, 2.25)[:, None]

pts = surface(r)
pts[..., 2] = np.minimum(pts[..., 2], top_z[None])
nv = NZ * NT
top = pts[-1].copy()
inner = top.copy(); inner[:, :2] = (inner[:, :2] - [X0, 0]) * 0.84 + [X0, 0]
deep = inner.copy(); deep[:, 2] = 2.08
verts = np.concatenate([pts.reshape(-1, 3), inner, deep, [[X0, 0, 2.05]]])
ring = np.arange(NT); nxt = np.roll(ring, -1)
faces = [tuple(f) for f in grid_faces(NZ, NT)]
n_out = len(faces)
faces += [(nv - NT + a, nv - NT + b, nv + b, nv + a) for a, b in zip(ring, nxt)]
faces += [(nv + a, nv + b, nv + NT + b, nv + NT + a) for a, b in zip(ring, nxt)]
faces += [(nv + NT + a, nv + NT + b, nv + 2 * NT) for a, b in zip(ring, nxt)]

# Trunk texture: unrolled (angle across, height up). The camera side is the photo; the
# sides and back mirror it, darker and barer, because no photo shows them.
TW, TH = 4096, 2048
tt = (np.arange(TW) + 0.5) / TW * 2 * np.pi - np.pi
tz = (np.arange(TH) + 0.5) / TH * H


def on_trunk(t, z):
    ti = (t + np.pi) / (2 * np.pi) * NT
    zi = np.interp(z, zs, np.arange(NZ))
    i = np.clip(zi.astype(int), 0, NZ - 2); j = np.floor(ti).astype(int)
    fz, ft = zi - i, ti - j
    rr = (r[i, j % NT] * (1 - fz) * (1 - ft) + r[i + 1, j % NT] * fz * (1 - ft)
          + r[i, (j + 1) % NT] * (1 - fz) * ft + r[i + 1, (j + 1) % NT] * fz * ft)
    return np.stack([X0 + rr * np.sin(t), -rr * np.cos(t), z], -1)


atlas = np.empty((TH, TW, 3), np.float32)
lim = math.radians(72)
for a in range(0, TH, 256):
    T, Z = np.meshgrid(tt, tz[a:a + 256])
    X, Y = project(on_trunk(T, Z))
    direct = sample(X, Y)
    u = np.abs(T)
    far = smooth(u, lim, lim + 0.5)

    def seen(sign):
        """Paint from the seen side, bent and shifted so the mirroring doesn't show."""
        m = u + far * (0.16 * np.sin(3.1 * Z + sign) + 0.07 * np.sin(8.3 * Z + 2 * sign))
        span = lim - 0.35
        m = 0.35 + np.abs((m - 0.35 + span) % (2 * span) - span)
        z2 = (Z + far * (0.10 * np.sin(2.3 * u + sign) + 0.05 * np.sin(6.1 * u))).clip(0.02, 2.45)
        return sample(*project(on_trunk(sign * m, z2)))

    side = np.where(T > 0, 1.0, -1.0)
    join = (0.5 * smooth(u, np.pi - 0.5, np.pi))[..., None]        # the two sides meet at the back
    mirror = seen(side) * (1 - join) + seen(-side) * join
    grey = mirror.mean(-1, keepdims=True)
    k = smooth(u, 1.35, 2.3)[..., None] * 0.72
    bark = grey * np.array([1.02, 0.86, 0.80]) * 0.85
    mirror = mirror * (1 - k) + bark * k
    w = smooth(u, lim - 0.12, lim + 0.02)[..., None]
    atlas[a:a + 256] = direct * (1 - w) + mirror * w
img = bpy.data.images.new("stumpy_trunk", TW, TH)
img.pixels.foreach_set(np.concatenate([atlas.clip(0, 1), np.ones((TH, TW, 1), np.float32)], -1).ravel())
img.filepath_raw = str(TEX / "stumpy_trunk.jpg"); img.file_format = "JPEG"
bpy.context.scene.render.image_settings.quality = 92
img.save()
img = bpy.data.images.load(str(TEX / "stumpy_trunk.jpg"))
TRUNK, DARK = material("trunk", img), solid("#1C1412")

uv_v = np.concatenate([np.repeat(pts[..., 2:3] / H, 1, 2).reshape(-1), np.full(2 * NT + 1, .9)])
uv_u = np.concatenate([np.tile((theta + np.pi) / (2 * np.pi), NZ + 2), [.5]])
trunk = add("trunk", verts, faces, ([TRUNK, DARK], [0] * (n_out + NT) + [1] * (2 * NT)), np.c_[uv_u, uv_v])
# Fix the wrap column: its right-hand loops need u = 1, not 0.
me = trunk.data
luv = me.uv_layers[0].data
for poly in me.polygons:
    us = [luv[i].uv.x for i in poly.loop_indices]
    if max(us) - min(us) > 0.5:
        for i in poly.loop_indices:
            if luv[i].uv.x < 0.5:
                luv[i].uv.x += 1.0
# Drop the zero-height rows above each splinter.
import bmesh
bm = bmesh.new(); bm.from_mesh(me)
bmesh.ops.dissolve_degenerate(bm, dist=1e-5, edges=bm.edges)
bm.to_mesh(me); bm.free()


# ------------------------------------------------------------------ flat cut-out parts
def triangulate(poly, step):
    P = [Vector(p) for p in poly]
    n = len(P)
    a = np.array(poly, float)
    pts2, edges2 = list(P), [(i, (i + 1) % n) for i in range(n)]
    if step:
        lo, hi = a.min(0), a.max(0)
        for x in np.arange(lo[0] + step / 2, hi[0], step):
            for y in np.arange(lo[1] + step / 2, hi[1], step):
                pts2.append(Vector((x, y)))
    v, e, f, *_ = delaunay_2d_cdt(pts2, edges2, [list(range(n))], 1, 1e-4)
    return np.array([tuple(p) for p in v]), [tuple(q) for q in f], n


def round_poly(poly, n=3):
    """Catmull-Rom, so traced curves read as curves."""
    p = np.array(poly, float); out = []
    for i in range(len(p)):
        a, b, c, d = p[i - 1], p[i], p[(i + 1) % len(p)], p[(i + 2) % len(p)]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    return np.array(out)


def plate(name, poly, thick=0.018, off=0.015, wrap=False, curve=False, step=6, mat=None, depth=None, edge="#15100F", face=0.0):
    """A cut-out: a flat board laid against the trunk, or wrapped round it."""
    if curve:
        poly = round_poly(poly)
    p2, f2, _ = triangulate([tuple(p) for p in poly], step if wrap else 0)
    if depth is None:
        q = np.array([at(x, y, hit(x, y)) for x, y in p2])
        if not wrap:                                    # best flat plane, moved out to clear the trunk
            c = np.array(poly).mean(0)
            g = [(c[0] + dx, c[1] + dy) for dx in (-12, 0, 12) for dy in (-7, 0, 7)]
            h = np.array([at(x, y, hit(x, y)) for x, y in g])
            mu = h.mean(0); n = np.linalg.svd(h - mu)[2][2]
            n = n if n @ (CAM - mu) > 0 else -n
            mu = mu + n * max(0, *((q - mu) @ n * 0.35))
            to_cam = (CAM - mu) / np.linalg.norm(CAM - mu)
            n = n * (1 - face) + to_cam * face; n /= np.linalg.norm(n)      # turn it toward the camera
            q = np.array([CAM + ray(x, y) * ((mu - CAM) @ n) / (ray(x, y) @ n) for x, y in p2])
            nn = np.repeat(n[None], len(q), 0)
        else:
            nn = np.c_[q[:, 0] - X0, q[:, 1], 0 * q[:, 2]]; nn /= np.linalg.norm(nn, axis=1)[:, None]
    else:
        q = np.array([at(x, y, depth(x, y) if callable(depth) else depth) for x, y in p2])
        nn = np.repeat(np.array([[0, -1.0, 0]]), len(q), 0)
    view = (q - CAM) / np.linalg.norm(q - CAM, axis=1)[:, None]
    # Slide toward the camera, not along the normal, so the outline stays on the photo's.
    slide = lambda d: q - view * (d / np.clip(-(view * nn).sum(1), .45, 1))[:, None]
    fr, bk = slide(off + thick), slide(off)
    n = len(q)
    cnt = {}
    for f in f2:
        for a, b in zip(f, f[1:] + f[:1]):
            cnt[(a, b)] = 1
    rim = [(a, b) for a, b in cnt if (b, a) not in cnt]
    faces = [tuple(reversed(f)) for f in f2] + [tuple(n + i for i in f) for f in f2] + [(a, b, n + b, n + a) for a, b in rim]
    front_first = Vector(np.cross(fr[f2[0][1]] - fr[f2[0][0]], fr[f2[0][2]] - fr[f2[0][0]])).dot(Vector(CAM - fr[0])) < 0
    if not front_first:
        faces = [tuple(reversed(f)) for f in faces]
    m = mat or PARTS
    em = solid(edge)
    pxy = np.r_[p2, p2]
    uv = np.c_[(pxy[:, 0] - 440) / 820, 1 - pxy[:, 1] / 1160]
    return add(name, np.r_[fr, bk], faces, ([m, em], [0] * len(f2) + [1] * (len(f2) + len(rim))), uv, shade=False), fr


def width_m(p):
    return float(np.linalg.norm(p.max(0) - p.min(0)))


report = {}
for name, poly in S.EYES.items():
    lo, hi = 0.0, 1.0
    for _ in range(8 if name.endswith("R") else 1):
        # Each pair is taken to be the same size: turn the right one until it matches.
        face = 0.0 if name.endswith("L") else (lo + hi) / 2
        old = bpy.data.objects.get(name)
        if old:
            bpy.data.objects.remove(old)
        _, fr = plate(name, poly, 0.018, 0.016, curve=True, edge="#120E0E", face=face)
        report[name] = width_m(fr)
        if name.endswith("R"):
            lo, hi = (face, hi) if report[name] > report[name[:-1] + "L"] else (lo, face)
for name, poly in S.BROWS.items():
    plate(name, poly, 0.028, 0.004, wrap=True, curve=True, edge="#17161A")
plate("plaque", S.PLAQUE, 0.01, 0.006)
plate("flower", S.FLOWER, 0.02, 0.012, wrap=True, edge="#5B3FA0")
plate("mouth", S.MOUTH, 0.022, 0.002, wrap=True, edge="#1B1A1D")
for i, q in enumerate(S.TEETH, 1):
    plate(f"tooth_{i:02d}", q, 0.02, 0.022, wrap=True, edge="#6F6C74")
plate("maze_panel", S.PANEL, 0.024, 0.03, edge="#2B3A17")


# ------------------------------------------------------------------ tubes, cone, floats
def tube(name, pts3, radii, mat, sides=10, uv="photo", seen=None):
    pts3 = np.asarray(pts3, float); radii = np.broadcast_to(radii, len(pts3)).astype(float)
    # Resample smoothly.
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts3, axis=0), axis=1))]
    tan = np.gradient(pts3, s, axis=0)
    V, UVp = [], []
    up = np.array([0, 0, 1.0]) if abs(tan[0][2]) < .8 * np.linalg.norm(tan[0]) else np.array([0, 1.0, 0])
    for i, (p, t, rad) in enumerate(zip(pts3, tan, radii)):
        t = t / np.linalg.norm(t); a = np.cross(up, t); a /= np.linalg.norm(a); b = np.cross(t, a); up = b
        for k in range(sides):
            w = 2 * math.pi * k / sides
            d = a * math.cos(w) + b * math.sin(w)
            V.append(p + d * rad)
            j = i if seen is None else min(i, seen)
            UVp.append(project(pts3[j] + d * radii[j] * 0.75))
    n = len(pts3)
    F = [tuple(int(q) for q in f) for f in grid_faces(n, sides)] + [tuple(reversed(range(sides))), tuple(range((n - 1) * sides, n * sides))]
    U = np.array(UVp)
    return add(name, V, F, mat, np.c_[(U[:, 0] - 440) / 820, 1 - U[:, 1] / 1160] if uv else None)


def spline(p, n=4):
    p = np.asarray(p, float); q = np.r_[[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]]; out = []
    for i in range(1, len(q) - 2):
        a, b, c, d = q[i - 1:i + 3]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    return np.array(out + [p[-1]])


b3 = spline([at(x, y, hit(x, y) - 0.03) for x, y in S.BRANCH])
tube("branch", b3, np.linspace(0.013, 0.020, len(b3)), PARTS)
f3 = spline([at(x, y, hit(x, y) - 0.03) for x, y in S.BRANCH_FORK])
tube("branch_fork", f3, np.linspace(0.005, 0.013, len(f3)), PARTS, sides=8)

# Traffic cone: solved so its base ring and its tip both land on the photo.
bx, by = S.CONE_BASE
db = hit(bx, by) - 0.03
B = at(bx, by, db); base_r = S.CONE_BASE_R * db / S.F
TIP = at(*S.CONE_TIP, db - 0.42)
axis = TIP - B; length = np.linalg.norm(axis); axis /= length
a = np.cross(axis, [0, 0, 1.0]); a /= np.linalg.norm(a); bb = np.cross(axis, a)
# (distance along, radius, colour of the band that starts here)
prof = [(-0.03, base_r * 0.97, "#241C1E"), (0.0, base_r, "#DB969D"),
        (0.36, None, "#DADCE2"), (0.70, None, "#D58A92"), (0.94, None, "#F2B062"), (1.0, 0.014, "#F2B062")]
rad = lambda t: base_r + (0.016 - base_r) * t
rows, cols = [], []
for (t0, r0, c), nx_ in zip(prof, prof[1:] + [None]):
    rows.append((t0 * length if abs(t0) > .02 else t0, r0 or rad(t0))); cols.append(c)
V, F, MI, N = [], [], [], 40
mats = [solid(h) for h in dict.fromkeys(cols)]; order = list(dict.fromkeys(cols))
for (t0, r0) in rows:
    V += [B + axis * t0 + (a * math.cos(w) + bb * math.sin(w)) * r0 for w in np.linspace(0, 2 * math.pi, N, endpoint=False)]
for f, k in zip(grid_faces(len(rows), N), np.repeat(np.arange(len(rows) - 1), N)):
    F.append(tuple(f)); MI.append(order.index(cols[k]))
F += [tuple(reversed(range(N))), tuple(range((len(rows) - 1) * N, len(rows) * N))]; MI += [0, order.index(cols[-1])]
add("cone", V, F, (mats, MI))
dt = db - 0.42
plate("ribbon", S.RIBBON, 0.006, 0.0, depth=lambda x, y: dt + 0.02 + 0.0012 * max(0, y - 760), edge="#9C0D3E")

# Canopy
rim = np.array([at(x, y, d) for x, y, d in S.RIM]); hub = at(*S.HUB)
nr = len(rim)
V, F, UVc = [], [], []
G = 10
for i in range(nr):
    A, C = rim[i], rim[(i + 1) % nr]; k0 = len(V); idx = {}
    for u in range(G + 1):
        for v in range(G + 1 - u):
            fu, fv = u / G, v / G; fh = 1 - fu - fv
            p = A * fu + C * fv + hub * fh
            p[2] -= 1.5 * fu * fv * fh * (0.7 + 0.3 * math.sin(i * 2.4))      # taut at rim and ribs
            idx[u, v] = len(V); V.append(p)
            # Panels hidden behind the trunk borrow the left one's cloth.
            q = rim[7] * fu + rim[0] * fv + hub * fh if i in (4, 5) else p
            x, y = project(q)
            if y > 392 and i == 6: x = min(x, 855)
            if y > 392 and i == 3: x = max(x, 1137)
            UVc.append(((x - 440) / 820, 1 - y / 1160))
    for u in range(G):
        for v in range(G - u):
            F.append((idx[u, v], idx[u + 1, v], idx[u, v + 1]))
            if u + v < G - 1:
                F.append((idx[u + 1, v], idx[u + 1, v + 1], idx[u, v + 1]))
add("canopy_cloth", V, F, PARTS, UVc)
for i in range(nr):
    seg = np.linspace(rim[i], rim[(i + 1) % nr], 9)
    tube(f"canopy_rim_{i + 1}", seg, 0.017, PARTS, sides=8)
    rib = np.linspace(rim[i], hub, 6); rib[:, 2] += np.linspace(0, 0.03, 6) if i in (0, 1, 2) else -0.01      # the front ribs sit above the cloth
    tube(f"canopy_rib_{i + 1}", rib, 0.015, solid("#33221F"), sides=4)
tube("canopy_post", [(hub[0], hub[1], 2.06), (hub[0], hub[1], hub[2])], 0.045, solid("#241917"), sides=4)
px0 = 1040
pd = hit(px0, 430) - 0.02
tube("canopy_front_post", [at(px0, 470, pd), at(px0, 424, pd), at(px0, 382, pd + 0.02)], 0.030, solid("#7C5E5A"), sides=4)
plate("canopy_flap", S.FLAP, 0.004, 0.0, depth=lambda x, y: 4.60 + 0.004 * max(0, 393 - y) * 0.2, edge="#B9AE9C")

rim_px = np.array([(x, y) for x, y, _ in S.RIM], float)


def rim_depth(x, y):
    best = (1e9, 5.4)
    for i in range(nr):
        a_, b_ = rim_px[i], rim_px[(i + 1) % nr]; ab = b_ - a_
        t = np.clip(((x, y) - a_) @ ab / (ab @ ab), 0, 1)
        best = min(best, (np.hypot(*(a_ + ab * t - (x, y))), (rim[i] * (1 - t) + rim[(i + 1) % nr] * t)[1] + S.D))
    return best[1]


for i, (top_, (x, y), col) in enumerate(S.FLOATS, 1):
    d = rim_depth(*top_); c = at(x, y, d); rr, hh = 8.3 * d / S.F, 7.6 * d / S.F
    prof = [(-hh, rr * .55), (-hh * .93, rr * .88), (-hh * .75, rr), (hh * .75, rr), (hh * .93, rr * .88), (hh, rr * .55)]
    V = [c + [r_ * math.cos(w), r_ * math.sin(w), z_] for z_, r_ in prof for w in np.linspace(0, 2 * math.pi, 16, endpoint=False)]
    F = [tuple(f) for f in grid_faces(6, 16)] + [tuple(reversed(range(16))), tuple(range(80, 96))]
    add(f"float_{i:02d}", V, F, solid(col))
    tube(f"float_cord_{i:02d}", [at(*top_, d), c + [0, 0, hh]], 0.003, solid("#B8AFA2"), sides=4)


# ------------------------------------------------------------------ flagpole
pd = S.F * S.CAM_Z / (1103 - S.CY)          # it stands on the level ground
p3 = spline([at(x, y, pd) for x, y in S.POLE])
tube("flagpole", p3, np.linspace(0.017, 0.025, len(p3)), PARTS)
ld = np.linspace(pd + 0.03, 5.75, len(S.LEAN))
l3 = spline([at(x, y, d) for (x, y), d in zip(S.LEAN, ld)])
tube("leaning_branch", l3, np.linspace(0.02, 0.029, len(l3)), PARTS, seen=S.LEAN_SEEN * 4)
for i, poly in enumerate(S.PENNANTS, 1):
    dd = pd - 0.03 if i < 8 else float(np.interp(575, [q[0] for q in S.LEAN], ld)) - 0.04
    plate(f"pennant_{i:02d}", poly, 0.003, 0.0, depth=dd, edge="#8E8A86")


# ------------------------------------------------------------------ ground and small props
def ground_z(x, y):
    """Soil banked up against the front of the trunk; level further out."""
    rr = np.hypot(np.asarray(x) - X0, y)
    f = np.asarray(-np.asarray(y) / np.maximum(rr, 1e-6))
    side = np.exp(-((np.asarray(x) + 0.12) / 0.34) ** 2)
    return 0.23 * (1 - smooth(rr, 0.52, 1.08)) * smooth(f, 0.3, 0.9) * side


def on_ground(px_, py_):
    d = 3.5
    for d in np.arange(3.4, 6.5, 0.01):
        p = at(px_, py_, d)
        if p[2] <= ground_z(p[0], p[1]):
            return d
    return d


def rock(name, b, mat=PARTS, squash=1.0, flat_top=False):
    x0, x1, y0, y1 = b
    d = min(on_ground((x0 + x1) / 2, y1), hit((x0 + x1) / 2, min(y1, 1050)) - 0.03); c = at((x0 + x1) / 2, (y0 + y1) / 2, d)
    w, h = (x1 - x0) / 2 * d / S.F, (y1 - y0) / 2 * d / S.F * 0.8
    c[1] += w * 0.5 * squash; c[2] -= h * 0.1
    V, F, ns, nr_ = [], [], 18, 9
    ph = rng.uniform(0, 6.28, 4)
    for i in range(nr_):
        la = math.pi * i / (nr_ - 1)
        for j in range(ns):
            lo = 2 * math.pi * j / ns
            k = 1 + 0.10 * math.sin(3 * lo + ph[0]) + 0.07 * math.sin(5 * lo + ph[1] + la)
            sgn = lambda q, e_: math.copysign(abs(q) ** e_, q)
            V.append(c + [w * k * sgn(math.sin(la), .5) * math.cos(lo), w * .7 * squash * k * sgn(math.sin(la), .5) * math.sin(lo), -h * sgn(math.cos(la), .6)])
    n_ = np.array(V) - c; n_ /= np.abs(n_).max(0)
    X = (x0 + x1) / 2 + n_[:, 0] * (x1 - x0) * .40
    Y = (y0 + y1) / 2 - (0.6 * n_[:, 2] + 0.4 * n_[:, 1]) * (y1 - y0) * .40      # its top runs away from us
    return add(name, V, grid_faces(nr_, ns), mat, np.c_[(X - 440) / 820, 1 - Y / 1160], shade=False)


for i, b in enumerate(S.ROCKS, 1):
    rock(f"rock_{i:02d}", b)
rock("pink_object", S.PINK, squash=1.2)
x0, x1, y0, y1 = S.SMALL_STUMP
d = on_ground((x0 + x1) / 2, y1)
r0 = (x1 - x0) / 2 * d / S.F; g = at((x0 + x1) / 2, y1, d); g[1] += r0
hgt = 0.125
V = [g + [q * math.cos(w) * (1 + .05 * math.sin(3 * w)), q * math.sin(w), z_] for z_, q in ((-.03, r0 * 1.05), (hgt * .8, r0 * .86), (hgt, r0 * .78)) for w in np.linspace(0, 2 * math.pi, 20, endpoint=False)]
add("small_stump", V, [tuple(f) for f in grid_faces(3, 20)] + [tuple(range(40, 60))], ([solid("#4B474A"), solid("#6B676A")], [0] * 40 + [1]), shade=False)
cd = on_ground(1004, 1044)
plate("card_face", S.CARD, 0.006, 0.0, depth=lambda x, y: cd + (1044 - y) * 0.0012, edge="#C9C9C9")

V, F = [], []
rs = np.linspace(0, 1.9, 22); nt = 64
for q in rs:
    for w in np.linspace(0, 2 * math.pi, nt, endpoint=False):
        x, y = X0 + q * math.cos(w), q * math.sin(w)
        V.append((x, y, float(ground_z(x, y)) + (0.006 * math.sin(9 * x + 3) * math.cos(8 * y) + 0.022 if q < 1.85 else -0.03)))
litter = bpy.data.images.load(str(TEX / "ground.jpg"))
add("ground_patch", V, grid_faces(len(rs), nt)[:, ::-1], material("ground", litter), [(x / 2, y / 2) for x, y, _ in V])

# ------------------------------------------------------------------ checks and output
bpy.context.view_layer.update()
allv = lambda ob: np.array([v.co[:] for v in ob.data.vertices])
tv = allv(trunk)
low_ = tv[tv[:, 2] < 0.12]
tris = sum(len(p.vertices) - 2 for ob in bpy.data.objects if ob.type == "MESH" for p in ob.data.polygons)
print("CHECK trunk at the roots: %.2f wide x %.2f deep; upper trunk %.2f x %.2f; height %.2f" % (
    *np.ptp(low_, 0)[:2], *np.ptp(tv[abs(tv[:, 2] - 2.0) < .03], 0)[:2], tv[:, 2].max()))
print("CHECK cone length %.2f m, base %.2f m across" % (length, 2 * base_r))
for k in range(1, 6):
    print("CHECK eye pair %d: left %.3f m, right %.3f m" % (k, report[f"eye_{k}L"], report[f"eye_{k}R"]))
print("CHECK objects %d, triangles %d" % (sum(o_.type == "MESH" for o_ in bpy.data.objects), tris))

for im_ in bpy.data.images:
    if im_.filepath:
        im_.pack()
        im_.filepath = im_.filepath_raw = "//" + Path(im_.filepath).name      # no local paths in the file
bpy.data.images.remove(clean)
bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "stumpy.blend"), compress=True)
bpy.ops.export_scene.gltf(filepath=str(OUT / "stumpy.glb"), export_format="GLB", export_yup=True, export_apply=True)

if RENDER:
    RENDER.mkdir(parents=True, exist_ok=True)
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_EEVEE"
    sc.view_settings.view_transform = "Standard"
    sc.world = sc.world or bpy.data.worlds.new("w"); sc.world.use_nodes = True
    bg = sc.world.node_tree.nodes.get("Background") or sc.world.node_tree.nodes.new("ShaderNodeBackground")
    bg.inputs[0].default_value = (0.75, 0.8, 0.85, 1); bg.inputs[1].default_value = 0.75
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN")); sun.data.energy = 1.6; sun.data.angle = 0.6
    sun.rotation_euler = (0.7, 0.2, -0.3); sc.collection.objects.link(sun)
    cam = bpy.data.objects.new("photo_camera", bpy.data.cameras.new("c")); sc.collection.objects.link(cam); sc.camera = cam
    cam.data.sensor_width = 36
    sc.render.image_settings.file_format = "PNG"
    def shot(name, loc, look, lens, w, h):
        cam.location = loc; cam.rotation_euler = (Vector(look) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        cam.data.lens = lens; sc.render.resolution_x, sc.render.resolution_y = w, h
        sc.render.filepath = str(RENDER / f"{name}.png"); bpy.ops.render.render(write_still=True)
    shot("photo_view", CAM, CAM + [0, 1, 0], S.F * 36 / 2000, *S.SIZE)
    shot("right", (4.2, -3.4, 1.7), (0, 0, 1.3), 34, 900, 900)
    shot("left", (-4.2, -3.4, 1.7), (0, 0, 1.3), 34, 900, 900)
    shot("back", (1.5, 5.2, 1.9), (0, 0, 1.3), 34, 900, 900)
