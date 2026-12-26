"""A gritting lorry at four in the morning. A square orange cab grinds along the floor edge, up a front post, over
the top and down again, one amber lamp turning on its roof. The road is broken panes of blue glass. The bass is the
spinning plate, a tilted steel disc cut into blades. Each kick throws a flat fan of white grit off it, each snare
rattles grains up every post, and they arc, bounce, skitter and stick. Wherever grit lands the ice goes black, and
slowly freezes over again. Before a drop only the lamp turns. On it the foot goes down and the grit flies both ways,
and from the second drop a second lorry comes round the other way.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {"title": "20 - Danny Byrd feat. Roni Size - Grit", "artist": "", "bpm": 174, "seconds": 304}
SWATCHES = {"cab": "#ff4a00", "lamp": "#ff9a00", "ice": "#0a48ff", "glass": "#35b4ff", "grit": "#fff6ea"}

BINS, GRAINS = 48, 240
POSTS, RAILS = np.array([0, 2, 0, 2, 4, 6]), np.array([1, 10, 1, 3, 11, 7, 9])  # the front ones come up more often
PULL = 1.4  # edges per beat, per beat


def setup(cube):
    g, rng = Place(cube), cube.rng
    way = np.abs(np.stack((g.x, g.y, g.z), 1)).argmin(axis=1)
    along = cube.xyz01[np.arange(cube.n), way]
    cell = g.edge * BINS + np.clip((along * BINS).astype(int), 0, BINS - 1)
    pane = np.repeat(rng.random((12, BINS // 4)), 4, axis=1)  # sheets of glass with black cracks between them
    pane = np.where(pane < 0.40, 0.5 + pane, 0.0)
    pane[:, ::4] = 0
    return {"hero": Hero("bass"), "score": Score(), "at": g, "xyz": np.array(cube.xyz, np.float32), "cell": cell,
            "pane": pane.ravel()[cell].astype(np.float32), "front": np.where(g.z > 0.55, 1.0, 0.45).astype(np.float32),
            "salt": np.zeros(cube.n, np.float32), "trail": np.zeros(12 * BINS), "rng": rng,
            "e": np.zeros(GRAINS, int), "u": np.zeros(GRAINS), "v": np.zeros(GRAINS), "life": np.zeros(GRAINS),
            "next": 0, "road": 0.3, "lamp": 0.0, "spin": 0.0, "fans": [], "side": 1, "slam": 0.0}


def road(q):
    """Where a lorry is on the front square, in metres."""
    q, r = q % 4, 1.15
    k, a = int(q), (q % 1 * 2 - 1) * r
    return ((a, -r), (r, a), (-a, r), (-r, -a))[k]


def fling(st, count, edges, low, high):
    rng, k = st["rng"], (st["next"] + np.arange(count)) % GRAINS
    st["next"] = (st["next"] + count) % GRAINS
    e = edges[rng.integers(0, len(edges), count)]
    up = np.isin(e, POSTS)
    speed = rng.uniform(low, high, count)
    st["e"][k], st["life"][k] = e, rng.uniform(1.2, 3.0, count)
    st["u"][k] = np.where(up, 0.02, rng.random(count))
    st["v"][k] = np.where(up, speed, speed * rng.choice([-0.8, 0.8], count))


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["fans"].clear()
        st["life"][:] = st["trail"][:] = st["salt"][:] = 0
    alive = min(1.0, 3 * f.energy)
    hold = float(np.clip((s.togo - 0.5) / 4, 0, 1)) if s.togo < 90 else 1.0  # the foot comes off before a drop
    drive = s.drive * hold
    full = float(np.clip(s.storm / 0.55, 0.45, 1))  # an intro throws less than a chorus or a heavy verse
    st["slam"] = 1.0 if s.drop else st["slam"] * np.exp(-beats / 6)
    st["road"] += beats * (0.05 + 0.13 * drive + 0.10 * s.storm * hold + 0.15 * st["slam"])
    st["lamp"] += beats * 2 * np.pi / (6 if drive < 0.5 else 4)
    st["spin"] += beats * (0.25 + 1.0 * drive)

    cabs = [road(st["road"])]
    if s.drops >= 2 and s.drive > 0.5:
        cabs.append(road(2.0 - st["road"]))
    views = []
    for cx, cy in cabs:
        dx, dy = g.x * 1.35 - cx, g.y * 1.35 - cy
        views.append((np.hypot(dx, dy), np.arctan2(dy, dx), np.maximum(np.abs(dx), np.abs(dy)), np.arctan2(-cy, -cx)))

    # What gets thrown: a fan on the kick, a rattle up the posts on the snare
    if drive > 0.35:
        if ear.kick or s.drop:
            st["side"] = -st["side"]
            both = (1, -1) if st["slam"] > 0.3 or s.scene % 2 else (st["side"],)
            for w in both:
                st["fans"].append([0.0, w * 0.42, len(st["fans"]) % len(cabs)])
            fling(st, 5, RAILS, 0.5, 1.2)
        if ear.snap or s.drop:
            fling(st, 44 if s.drop else int(15 * full), POSTS, 0.8, 1.75)
    elif ear.beat or h.note:
        fling(st, 3, np.array([0, 2, 1]), 0.5, 1.1)
    st["fans"] = [w for w in st["fans"] if w[0] < 1.7][-5:]

    # Grains fly, fall, bounce and skitter
    e, u, v, life = st["e"], st["u"], st["v"], st["life"]
    up = np.isin(e, POSTS)
    v -= up * PULL * beats
    v *= np.where(up, 1.0, np.exp(-0.7 * beats))
    u += v * beats
    low, high = u < 0, u > 1
    v[low], v[high] = np.abs(v[low]) * 0.5, -np.abs(v[high]) * 0.4
    np.clip(u, 0, 0.999, out=u)
    life -= beats
    live = life > 0
    where = e[live] * BINS + (u[live] * BINS).astype(int)
    new = np.bincount(where, np.minimum(1.0, life[live]), minlength=12 * BINS)
    st["trail"] = np.maximum(st["trail"] * np.exp(-beats / 0.12), np.minimum(new, 1.0))
    grit = st["trail"][st["cell"]].astype(np.float32)

    spray = np.zeros(f.cube.n, np.float32)
    for w in st["fans"]:
        w[0] += beats
        gap, angle, _, home = views[w[2] % len(views)]
        edge = 0.3 + 2.6 * w[0]
        off = np.abs((angle - home - w[1] + np.pi) % (2 * np.pi) - np.pi)
        lit = (off < 0.16 + 0.12 * full) & (gap < edge) & (gap > edge - 0.95) & (g.z > -0.5)
        np.maximum(spray, lit * (g.grain > 0.4) * min(1.0, (1.7 - w[0]) * 1.5), out=spray)

    # The road: blue glass, black wherever the grit has been
    salt = st["salt"]
    salt *= np.exp(-beats / 2.5)
    np.maximum(salt, np.minimum(1.0, 1.3 * np.maximum(grit, spray)), out=salt)
    glint = 0.55 + 0.45 * np.sin(5 * g.x + 3 * g.y - 0.5 * st["lamp"])
    ice = st["pane"] * (1 - salt) * st["front"] * alive * (0.35 + 0.65 * hold) * (0.75 + 0.35 * ear.rumble)
    shine = ice * np.square(np.square(glint)) * 0.8

    # The plate: a steel disc through the whole frame, as thick as the bass
    plate = np.zeros(f.cube.n, np.float32)
    if drive > 0.02:
        p = turned(st["xyz"], yaw=st["spin"], pitch=0.55)
        disc = np.flatnonzero(np.abs(p[:, 1]) < 0.2)
        q = p[disc]
        blade = np.sin(4 * np.arctan2(q[:, 2], q[:, 0]) + 2 * st["spin"]) > -0.1
        plate[disc] = inside(slab(q, 0.04 + 0.13 * h.level)) * blade * drive * full * (0.3 + 0.7 * h.level)
    under = 1 - 0.8 * plate
    steel = plate * 0.75 * st["front"]

    # The amber lamp sweeps round from the roof
    lamp = np.zeros(f.cube.n, np.float32)
    for i, (gap, angle, square, _) in enumerate(views):
        off = np.abs((angle - (st["lamp"] if i == 0 else -st["lamp"]) + np.pi) % (2 * np.pi) - np.pi)
        np.maximum(lamp, inside(off - 0.19, 0.03) * st["front"], out=lamp)
    lamp *= alive * (0.75 + 0.25 * ear.thump)

    # Grit lies on top of everything but the cab, which has a hard black outline
    white = np.maximum(spray * (0.6 + 0.4 * full), grit * (0.45 + 0.5 * full)) * s.light
    cab, clear = np.zeros(f.cube.n, np.float32), np.ones(f.cube.n, np.float32)
    for gap, angle, square, _ in views:
        near = g.z > 0.6
        clear[near & (square < 0.42)] = 0
        cab[near & (square < 0.33)] = 1.0
        cab[near & (square < 0.12)] = 0.15
    cab *= alive * (0.8 + 0.2 * ear.thump) * max(s.hero_light, 0.3)
    over = (1 - white) * clear * s.light
    behind = under * (1 - 0.85 * lamp) * over
    layers = np.stack((ice * behind, shine * behind, steel * (1 - 0.85 * lamp) * over, lamp * over, white * clear, cab))
    paint = np.stack((c["ice"], c["glass"], 0.55 * c["grit"] + 0.45 * c["lamp"], c["lamp"], c["grit"], c["cab"]))
    rgb += (layers.T.astype(np.float32) @ paint.astype(np.float32))
