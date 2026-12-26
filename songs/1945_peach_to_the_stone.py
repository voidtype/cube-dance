"""A peach cut to the stone, and what grows from it.

Two velvety halves, blush and apricot, sit either side of a thin dark seam on the front of the cube and twist
against each other in tight little hip flicks, one a beat, while the back of the fruit flicks the other way. Each
syllable is a cream gloss that slides over whichever half is singing. The drop pops the halves apart on a wet
crimson pit that swells with the kick; then the cut turns, the fruit falls into slices, and the juice runs down.
For the long ending the fruit shrinks away, the pit cracks, and one pale shoot climbs very slowly up a front post to
the roof, a leaf for every note. When the band comes in under it, big round flowers open and fold in turn all over the front.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "LoveStoned / I Think She Knows (Interlude)", "artist": "Justin Timberlake", "bpm": 121.23, "seconds": 444}
SWATCHES = {"blush": "#ff2f6e", "apricot": "#ff8a1c", "pit": "#e8001f", "cream": "#fff0c8",
            "shoot": "#b8ff8a", "leaf": "#2fb84a", "petal": "#ffb0cc"}
TURN = 2 * np.pi
FLOWERS = [(-1.2, 1.2, 1.2), (0, 1.2, 1.2), (1.2, 1.2, 1.2), (1.2, 0, 1.2), (1.2, -1.2, 1.2), (-1.2, -1.2, 1.2), (-1.2, 0, 1.2),
           (1.2, 1.2, -0.9), (-1.2, 1.2, -0.9)]


def close(xyz, p):
    """The lights a flower can reach, and how far out on it they are."""
    far = np.linalg.norm(xyz - np.array(p), axis=1).astype(np.float32)
    idx = np.flatnonzero(far < 1.0)
    return idx, far[idx]


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    front = z > 0.7
    rail = (np.abs(x) > 0.7) & (np.abs(y) > 0.7) & (np.abs(z) < 0.7)
    # How far a plant has to climb: out from the middle of the floor, up a front post, over the roof, down the back
    v = np.where(y < -0.7, np.abs(x) / 2, 0.5 + (1 + y) / 2)
    v = np.where(y > 0.7, 1.5 + (1 - np.abs(x)) / 2, v)
    v = np.where(rail, np.where(y > 0, 1.5 + (1 - z) / 2, 9.0), v)
    back = ~front & ~rail
    v = np.where(back, np.where(y > 0.7, 2.5 + (1 - np.abs(x)) / 2, np.where(y < -0.7, 9.0, 2.5 + (1 - y) / 2)), v)
    chunk = np.arange(cube.n) // 7
    return {
        "hero": Hero("voice", 280, 1300), "score": Score(), "x": x, "y": y, "z": z,
        "angle": (np.arctan2(y, x) / TURN).astype(np.float32),
        "front": front, "face": np.where(front, 1.0, np.where(rail, 0.35, 0.22)).astype(np.float32), "spin": np.where(front, 1.0, -1.0).astype(np.float32),
        "v": v.astype(np.float32), "right": x > 0, "fuzz": (0.6 + 0.4 * cube.rng.random(cube.n // 7 + 1)[chunk]).astype(np.float32),
        # Where the flowers sit: the front corners, the middle of the front, and the roof behind
        "flowers": [close(cube.xyz, p) for p in FLOWERS], "petals": np.zeros(len(FLOWERS)),
        "thin": np.isin(at.run % 3, (0,)) | at.corner,
        "flick": 0.0, "hip": 0.0, "sway": 1.0, "open": 0.0, "roll": 0.0, "cut": 0.0, "to": 0.0,
        "gloss": [], "grown": -1.0, "bloom": 0.0, "leaves": [], "sap": [], "shut": 0.0,
    }


def after_the_song(f, s, was):
    """Beats into the long ending, or None. It starts when there's no chorus left. Without a deck, a long calm will do."""
    song = f.track if f.track and f.track.phrase else None
    if song:
        here = song.phrase.time
        choruses = [p for p in song.phrases if p.kind == "chorus"]
        if not choruses or choruses[-1].time >= here:
            return None
        gone = (song.elapsed or here) - choruses[-1].end
        return max(0.0, gone) / (s.span * (song.rate or 1.0))
    return max(0.0, was) + f.dt / s.span if s.drops > 0 and (was >= 0 or s.calm > 40) else None


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    x, y, face = st["x"], st["y"], st["face"]
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["gloss"].clear(), st["leaves"].clear(), st["sap"].clear()
        st["grown"] = -1.0

    def ease(name, to, length):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / length))

    into = after_the_song(f, s, st["grown"])
    ending = into is not None
    st["grown"] = into if ending else -1.0
    ripe = float(np.clip(1 - st["grown"] / 24, 0, 1))  # what's left of the fruit

    if ripe > 0:
        fruit(f, rgb, st, c, s, ear, beats, ease, alive * ripe, ripe)
    if ending:
        plant(f, rgb, st, c, s, ear, beats, ease, alive)


def fruit(f, rgb, st, c, s, ear, beats, ease, alive, ripe):
    x, y, face, h = st["x"], st["y"], st["face"], st["hero"]
    storm = s.drops > 0 and s.storm > 0.6
    order = (0, 1, 2, 3) if s.drops < 2 else (2, 0, 3, 1)
    scene = order[s.scene % 4] if storm else -1
    if ear.beat:
        st["sway"] *= -1
        st["cut"] += 0.125
    if ear.snap:
        st["flick"] = 1.0
    st["flick"] *= np.exp(-beats / 0.25)
    ease("hip", st["sway"], 0.13)
    ease("roll", st["cut"], 0.12)
    ease("open", float(storm), 0.12)
    near = np.clip(1 - s.togo / 6, 0, 1) if s.togo < 90 else 0.0  # the fruit draws in before it pops
    ease("shut", near, 0.4)
    hip, thump, gap = st["hip"], ear.thump, st["open"]

    lean = 0.085 * hip * st["spin"]
    turn = lean + (st["roll"] * st["spin"] if scene in (1, 2) else 0.0)
    place = (st["angle"] + turn + 0.25) % 1.0  # 0 at the foot of the seam, 0.5 at the top of it
    right = place < 0.5
    off = np.abs(place % 0.5 - 0.25)  # from the middle of its own half
    push = np.where(right, 1 - hip, 1 + hip) / 2  # the half with its weight on it is the brighter
    span = (0.155 + 0.04 * s.drive + 0.02 * push) * (1 - 0.75 * st["shut"]) * (0.4 + 0.6 * ripe) - 0.02 * st["flick"]
    if scene == 0:
        span = 0.115 + 0.03 * push
    elif scene == 1:
        span = 0.17 - 0.05 * thump
    skin = np.clip((span - off) * 60, 0, 1) * st["fuzz"]
    weight = (0.15 + 0.80 * push ** 1.5) * (1 - 0.25 * (1 - s.drive))
    if scene == 2:  # eight slices that fan open on the kick
        wedge = np.abs((place * 8) % 1.0 - 0.5)
        skin = np.clip((0.17 + 0.18 * thump - wedge) * 14, 0, 1) * st["fuzz"]
        right = (place * 8).astype(int) % 2 == 0
        weight = 0.55 + 0.45 * thump
        rgb += c["pit"] * ((wedge > 0.40) * face * alive * 0.8)[:, None]
    elif scene == 3:  # the halves hang from the roof and the juice runs out of them
        skin = skin * (y > 0.35 - 0.5 * thump)
        weight = 0.85
        st["to"] += beats * 0.5
        run = (y * 1.2 + st["to"] + 0.37 * st["right"] + 0.21 * (st["z"] > 0)) % 1.0
        rgb += c["pit"] * ((run < 0.42) * (np.abs(x) > 0.7) * (y < 0.4) * np.maximum(face, 0.45) * alive)[:, None]
        rgb += c["pit"] * ((y < -0.7) * (np.abs(x) < 0.35 + 0.7 * thump) * np.maximum(face, 0.4) * alive * (0.6 + 0.6 * thump))[:, None]
    glow = skin * face * weight * alive
    if storm:  # off the stone it's all brighter, and the back joins in
        glow = np.minimum(1.0, glow * 1.25 + 0.30 * skin * np.sqrt(face) * alive)
    rgb += c["blush"] * (glow * ~right)[:, None] + c["apricot"] * (glow * right)[:, None]

    if scene in (0, 1):  # the stone
        burst = np.exp(-s.since / 1.5)
        if scene == 0:
            wide = 0.45 + 0.28 * thump + 0.35 * burst
            stone = np.clip((wide - np.minimum(np.abs(x), np.abs(st["z"]) + 0.15)) * 12, 0, 1) * (np.abs(y) > 0.7)
        else:
            stone = np.clip((off - span - 0.012) * 60, 0, 1)
        wet = np.abs((x * 0.8 + 0.11 * s.ear.beats + 0.25 * hip) % 0.8 - 0.4) < 0.05
        rgb += c["pit"] * (stone * np.maximum(face, 0.7) * alive * (0.95 + 0.45 * thump))[:, None]
        rgb += c["cream"] * (stone * wet * face * alive * 0.8)[:, None]
    rgb *= s.light * (1 - 0.3 * h.shine)

    # The singer: a gloss over one half, then the other, high notes near the top
    if h.note:
        side = 1 - st["gloss"][-1][1] if st["gloss"] else 1
        st["gloss"] = st["gloss"][-2:] + [[0.0, side, float(h.pitch)]]
    for one in st["gloss"]:
        one[0] += beats if one is not st["gloss"][-1] or not h.on else 0.25 * beats
        fade = np.exp(-one[0] / 0.45)
        if fade > 0.04:
            high = -0.7 + 1.5 * one[2] + 0.35 * one[0]
            spot = np.abs(y - high) < 0.26 + 0.12 * h.level
            shine = spot * st["front"] * (st["right"] == bool(one[1])) * (np.abs(x) > 0.55)
            rgb *= (1 - 0.8 * fade * shine)[:, None]
            rgb += c["cream"] * (shine * fade * alive * s.hero_light)[:, None]


def plant(f, rgb, st, c, s, ear, beats, ease, alive):
    v, h, grown, x, y = st["v"], st["hero"], st["grown"], st["x"], st["y"]
    ease("bloom", float(s.drive > 0.5), 3.0)
    bloom, thump = st["bloom"], ear.thump
    here = np.clip(grown / 20, 0, 1)
    # The pit on the floor, and the crack in it
    wide = 0.62 - 0.25 * min(1.0, grown / 200)
    crack = 0.02 + 0.13 * np.clip((grown - 12) / 24, 0, 1)
    stone = (np.abs(x) < wide) * (np.abs(x) > crack) * (y < -0.7) * st["front"]
    rgb += c["pit"] * (stone * here * alive * (0.45 + 0.6 * max(thump * s.drive, 0.4 * h.level)))[:, None]
    # One shoot, up the right. The other side follows a long way behind.
    reach = 0.12 + 0.0125 * max(0.0, grown - 16) * (1 + 0.8 * bloom)
    ends = np.where(st["right"], reach, reach - 0.75)
    behind = np.minimum(ends, 2.05 + 1.5 * bloom) - v
    vine = np.clip(behind * 30, 0, 1)
    young = np.clip(1 - behind / 0.5, 0, 1) * vine
    breath = 0.75 + 0.25 * np.sin(TURN * (v * 1.5 - grown / 8))
    rgb += c["leaf"] * (vine * st["thin"] * breath * alive * (0.5 - 0.36 * bloom))[:, None]
    rgb += c["leaf"] * (vine * breath * alive * 0.24 * (1 - bloom))[:, None]
    rgb += c["shoot"] * (young ** 2 * (behind > 0) * alive * (0.8 - 0.7 * bloom))[:, None]
    tip = np.abs(behind - 0.02) < 0.03
    rgb += c["cream"] * (tip * alive * here)[:, None]
    # A pair of leaves for every note
    if h.note or ear.snap and bloom < 0.5:
        top = min(reach, 2.0)
        st["leaves"] = st["leaves"][-7:] + [[0.0, float(f.cube.rng.uniform(max(0.1, top - 1.3), top)), bool(f.cube.rng.random() < 0.6)]]
    for one in st["leaves"]:
        one[0] += beats
        size = 0.10 * min(1.0, one[0] / 0.4)
        fade = np.exp(-one[0] / 2.2)
        if fade > 0.05:
            leaf = (np.abs(v - one[1]) < size) * (st["right"] == one[2]) * (vine > 0.5)
            rgb += c["shoot"] * (leaf * fade * alive * 0.85 * (1 - bloom))[:, None]
    if bloom > 0.02:  # the band's in: big round flowers open in turn, and sap climbs to them
        if ear.beat and ear.beats % 2 == 0:
            st["sap"] = st["sap"][-2:] + [0.0]
        for i in range(len(st["sap"])):
            st["sap"][i] += beats * 0.7
            push = np.clip((0.13 - np.abs(v - st["sap"][i])) * 20, 0, 1) * vine
            rgb += c["apricot"] * (push * bloom * alive * 0.45)[:, None]
        turn = ear.beats // 4
        for i, (idx, far) in enumerate(st["flowers"]):
            wide = (i + turn) % 2 == 0  # one lot opens as the other folds up
            st["petals"][i] += ((0.66 if wide else 0.20) - st["petals"][i]) * (1 - np.exp(-beats / 0.35))
            r = st["petals"][i] * bloom * (1 + 0.25 * thump)
            whole = np.clip((r - far) * 16, 0, 1) * (vine[idx] > 0)
            heart = far < 0.30 * r
            rim = far > 0.74 * r
            lit = whole * alive * (0.72 + 0.22 * thump)
            tone = c["petal"] if i % 3 else c["cream"]
            rgb[idx] = (rgb[idx] * (1 - whole)[:, None] + tone * (lit * ~heart * ~rim)[:, None]
                        + c["blush"] * (lit * rim)[:, None] + c["apricot"] * (1.4 * lit * heart)[:, None])
    rgb *= s.light
