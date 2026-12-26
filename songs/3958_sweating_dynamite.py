"""Old dynamite sweating in a shed. Brick-red sticks of uneven length lie tied in the top left corner of the
front. Straw-pale beads push out of the paper, fatten, and slip a little down the frame on every kick. On the
right front post one bead stretches for a bar, lets go and is caught in a teal glove, again and again.

When the weight comes back (and now and then after a long steady stretch) the hand is late. A hard white ring
bursts from the floor under the glove and flattens everything. What's left is eight smoking corners, the front
ones popping on the beat, with splinters of red paper flung along the front edges. The second blast has two
rings, one from each side, that cross. Then the shed is quiet again and the sweating goes on.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "8568136_Sweat_(Original Mix)", "artist": "", "bpm": 108, "seconds": 328}
SWATCHES = {"brick": "#c22a12", "straw": "#ffe384", "glove": "#0fb59c", "white": "#fff4e2",
            "ember": "#ff5208", "smoke": "#5a69a8"}
BEADS = 5
EDGE = 0.72                 # the front frame is outside this, in units of half a cube
FUSE = 64                   # beats of steady kicks until the hand is late
FRONT = (3, 5, 7, 1)        # the front corners in the order they pop, each with the back one across from it


def path(s, side):
    """Where a bead is after going s edges from the bundle: down the left post, or along the top and down."""
    s = np.clip(s, 0, 1.95)
    first, then = np.minimum(s, 1), np.maximum(s - 1, 0)
    down = np.stack((-0.88 + 1.76 * then, 0.88 - 1.76 * first), 1)
    over = np.stack((-0.88 + 1.76 * first, 0.88 - 1.76 * then), 1)
    return np.where(side[:, None], over, down), np.where(side, s >= 1, s < 1)


def setup(cube):
    g = Place(cube)
    front = np.flatnonzero(g.z > EDGE)
    x, y = g.x[front], g.y[front]
    # The bundle: three sticks down the post and three along the beam, none the same length
    post, beam = x < -EDGE, y > EDGE
    down, over = np.clip((x + 1) / 0.28 * 3, 0, 2.99), np.clip((1 - y) / 0.28 * 3, 0, 2.99)
    long_down = np.array([1.25, 0.80, 1.02])[down.astype(int)]
    long_over = np.array([0.98, 1.30, 0.72])[over.astype(int)]
    far_down, far_over = 1 - y, x + 1
    stick = (post & (far_down < long_down)) | (beam & (far_over < long_over))
    far = np.where(post, far_down, far_over)
    twine = stick & ((np.abs(far - 0.42) < 0.035) | (np.abs(far - 0.60) < 0.035))
    paper = stick & ~(np.abs(far - 0.51) < 0.16)
    end = stick & (far > np.where(post, long_down, long_over) - 0.08)
    glove = ((y < -EDGE) & (x > 0.36) | (x > EDGE) & (y < -0.50))
    at = np.stack((g.x, g.y, g.z), 1)
    signs = np.sign(cube.corner_xyz)
    corner = np.array([np.sqrt(np.square(at - 0.9 * c).sum(1)) for c in signs], np.float32)
    routes = [cube.route(a, b) for a, b in ((3, 7), (7, 5), (5, 1), (1, 3), (7, 3), (5, 7), (1, 5), (3, 1))]
    height = np.where(g.y < 0, g.y + 1, 1.1 * g.arm).astype(np.float32)
    wave = (7.5 * height + 1.9 * corner.argmin(0)).astype(np.float32)
    swirl = (4 * g.x + 3 * g.z).astype(np.float32)
    paper, twine, end, glove = (v.astype(np.float32) for v in (paper, twine, end, glove))
    return {"height": height, "wave": wave, "swirl": swirl, "hero": Hero("bass"), "score": Score(), "at": g, "front": front, "x": x, "y": y,
            "paper": paper, "twine": twine, "end": end, "glove": glove,
            "corner": corner, "near": corner.argmin(0), "gap": corner.min(0), "routes": routes,
            "s": 0.25 + 0.4 * cube.rng.random(BEADS), "side": np.arange(BEADS) % 2 == 1,
            "size": 0.3 + 0.7 * cube.rng.random(BEADS), "push": 0.0, "next": 0,
            "drip": 0.0, "caught": 9.0, "blast": 999.0, "blasts": 0, "steady": 0, "pop": np.zeros(8),
            "chips": [], "beat": 0, "curl": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    if f.discontinuity:
        st.update(blast=999.0, steady=0, drip=0.0, caught=9.0, blasts=0)
        st["chips"].clear()
    way = 0 if f.freeze else 1
    alive = min(1.0, 4 * f.energy)
    kick = ear.beat and s.drive > 0.4
    hit = ear.beat or ear.kick
    st["blast"] = min(999.0, st["blast"] + beats)
    st["caught"] += beats
    st["steady"] += int(kick)
    if ear.beat:
        st["beat"] += 1
    # The hand is late: at a drop, or on a bar line after a long steady stretch
    late = kick and st["steady"] >= FUSE and st["steady"] % 4 == 0 and st["blast"] > 40
    if s.drop or late or (ear.drop and st["blast"] > 40 and s.opened > 16):
        st["blast"], st["steady"], st["beat"] = 0.0, 0, 0
        st["blasts"] += 1
        st["drip"] = 0.0
        st["chips"].clear()
        st["pop"][:] = 1.0
    age = st["blast"]
    after = float(np.clip((33 - age) / 2, 0, 1))  # eight bars of wreckage, then the shed again
    shed = 1 - after
    front, x, y = st["front"], st["x"], st["y"]
    part = np.zeros((len(front), 3), np.float32)

    # --- the shed -----------------------------------------------------------------------
    st["push"] = 1.0 if hit else st["push"] * np.exp(-beats / 0.22)
    st["s"] += way * beats * (0.02 + 0.20 * st["push"]) * (0.5 + 0.5 * st["size"])
    if hit:
        st["size"] = np.minimum(1.0, st["size"] + 0.10)
    gone = st["s"] > np.where(st["side"], 1.05, 1.45)
    if gone.any():
        k = np.flatnonzero(gone)
        st["s"][k] = 0.12 + 0.5 * f.cube.rng.random(len(k))
        st["size"][k] = 0.15
    if shed > 0.01:
        act = min(2, s.opened // 32)
        breath = 0.42 + 0.12 * act + 0.45 * ear.thump
        part += c["brick"] * (st["paper"] * breath * shed)[:, None]
        part += c["straw"] * ((st["twine"] * 0.35 + st["end"] * 0.5 * ear.thump) * shed)[:, None]
        many = 3 + act
        where, upright = path(st["s"][:many], st["side"][:many])
        for i in range(min(many, BEADS)):
            fat = 0.09 + 0.05 * st["size"][i]
            # only its place along the frame counts, so it goes round the whole truss
            along, other = (y, x) if upright[i] else (x, y)
            a, b = (1, 0) if upright[i] else (0, 1)
            k = np.flatnonzero((np.abs(along - where[i, a]) < fat) & (np.abs(other - where[i, b]) < 0.2))
            part[k] = part[k] * (1 - shed) + c["straw"] * ((0.5 + 0.4 * st["push"]) * shed)
    rgb[front] += part * alive

    # --- what's left after the blast: eight smoking corners --------------------------------
    st["pop"] *= np.exp(-beats / 0.45)
    if ear.beat and after > 0.5 and age > 0.5:
        a = FRONT[st["beat"] % 4]
        st["pop"][a] = st["pop"][a ^ 7] = 1.0
        if st["beat"] % 2 == 0 or age > 16:
            st["chips"] = st["chips"][-5:] + [[0.0, st["beat"] % 8]]
    if after > 0.01:
        near, gap, pop = st["near"], st["gap"], st["pop"][st["near"]]
        st["curl"] += way * beats * 0.35
        core = np.clip((0.26 + 0.42 * pop - gap) * 9, 0, 1)
        rgb += c["ember"] * (core * (0.50 + 1.0 * pop) * after)[:, None]
        rgb += c["white"] * (np.clip((0.22 - gap) * 9, 0, 1) * pop**2 * 0.6 * after)[:, None]
        # smoke climbs the posts in broken puffs, and thins as it goes
        height, turn = st["height"], 6.283 * st["curl"]
        puff = np.sin(st["wave"] - turn) + 0.5 * np.sin(st["swirl"] + 0.4 * turn)
        smoke = np.clip((puff - 0.45) * 3, 0, 1) * np.clip(1.15 - height, 0, 1) * (gap > 0.2)
        rgb += c["smoke"] * (smoke * 0.95 * after * alive)[:, None]
        for chip in st["chips"]:
            chip[0] += way * beats
            idx, along = st["routes"][chip[1]]
            head = 1.25 * (1 - np.exp(-1.3 * chip[0]))
            bar = np.clip((0.15 - np.abs(along - head)) * 40, 0, 1) * np.exp(-chip[0] / 1.6)
            rgb[idx] += c["brick"] * (bar * 2.2 * after)[:, None]
        st["chips"] = [q for q in st["chips"] if q[0] < 4]
        # later in the wreckage, a smaller ring goes out from the floor every bar
        if age > 4:
            small = age % 4
            d = st["corner"][5 if int(age / 4) % 2 else 1]
            ring = np.clip((0.11 - np.abs(d - 1.3 * small)) * 22, 0, 1) * np.clip(1 - small / 2.2, 0, 1)
            rgb += c["straw"] * (ring * after * alive)[:, None]
    # Each blast is a hard front: nothing behind it yet but its own heat
    if age < 3:
        r = 1.7 * age + 0.1
        d = st["corner"][5] if st["blasts"] % 2 else np.minimum(st["corner"][5], st["corner"][1])
        rgb *= np.clip(0.25 + (r - d) * 3, 0.0, 1)[:, None]
        hot = np.clip((r - d) / 0.7, 0, 1) * (d < r) * np.clip(1 - (r - d) / 0.9, 0, 1)
        rgb += c["ember"] * (hot * 1.0)[:, None]
        rgb += c["white"] * (np.clip((0.17 - np.abs(d - r)) * 25, 0, 1) * 1.3)[:, None]
    rgb *= s.light

    # --- the one bead everybody watches ----------------------------------------------------
    if shed > 0.01:
        st["drip"] = min(1.0, st["drip"] + way * beats / 4)
        if ear.beat and st["beat"] % 4 == 0 and st["drip"] > 0.6:
            st["drip"], st["caught"] = 0.0, 0.0
        q = st["drip"]
        part = np.zeros((len(front), 3), np.float32)
        post = x > EDGE
        stretch = min(1.0, q / 0.82)
        tip = 0.66 - 0.75 * stretch**2.2
        if q > 0.82:
            tip = -0.09 - 0.60 * ((q - 0.82) / 0.18) ** 2
        fat = 0.09 + 0.07 * stretch + 0.04 * h.level
        off = np.hypot((x - 0.87) * 0.8, (y - tip) / 1.35)
        bead = np.clip((fat + 0.03 - off) * 18, 0, 1)
        thread = post * (y > tip) * (y < 0.74) * (np.abs(x - 0.87) < 0.05) * (0.5 if q < 0.82 else 0.0)
        root = post * np.clip((y - 0.66) * 12, 0, 1) * 0.35
        part += c["straw"] * np.maximum(root, thread)[:, None]
        part += (c["straw"] * 0.6 + c["white"] * 0.6) * bead[:, None]
        grip = np.exp(-st["caught"] / 0.5)
        part += c["glove"] * (st["glove"] * (0.28 + 0.95 * grip) * (1 - bead))[:, None]
        part += c["white"] * (st["glove"] * grip**2 * (np.hypot(x - 0.87, y + 0.87) < 0.22) * 0.8)[:, None]
        # quieter than the glove: it's brightest when nothing else is going on
        rgb[front] *= (1 - 0.8 * np.clip(bead, 0, 1) * shed)[:, None]
        rgb[front] += part * (shed * alive * s.hero_light)
