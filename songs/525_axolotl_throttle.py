"""An axolotl on a motorbike. Frilly pink gills fan out from the two top corners of its face and flare each
time the bass twists the throttle, with a silly wide smile along the floor between two stubby legs and the
road streaming away under it. Every so often a leg flies off, bounces, and skids down the road. A bar later
a fresh one in a new colour grows out of the stump, wet end first, revving harder. In the drop it also
spins the whole bike round to grin at another side, and once it loses all four legs at the same time."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Axolotl Throttle", "artist": "Opiuo", "bpm": 112, "seconds": 297}
SWATCHES = {"gill": "#ff1470", "hot": "#ff7a30", "skin": "#ff6a9a", "lime": "#8cff00", "violet": "#7a20ff",
            "tang": "#ff6000", "grin": "#fff0d8", "road": "#38c8ff", "pond": "#0060c0"}
COATS = ("skin", "lime", "violet", "tang")
HIP = 0.60


def body(at, r):
    """Where every light is on the animal, when it faces side r."""
    x, z = at.x, at.z
    for _ in range(r):
        x, z = z, -x
    up, n = at.up, len(x)
    front, side, top, low = z > 0.72, np.abs(x) > 0.72, up > 0.87, up < 0.13
    far = np.full(n, 9.0, np.float32)
    far = np.where(top & side, np.minimum(far, (1 - z) / 2), far)
    far = np.where(top & front, np.minimum(far, (1 - np.abs(x)) / 2), far)
    far = np.where(front & side, np.minimum(far, (1 - up) * 1.25), far)  # three stalks from each corner
    smile = np.where(front & low, np.abs(x), 9.0)
    smile = np.where(front & side & (up >= 0.13) & (up < 0.25), 0.98 + 1.8 * (up - 0.13), smile)
    post = front & side | (z < -0.72) & side
    leg = np.where(post, (x > 0) + 2 * (z > 0), -1)
    foot = np.where(z > 0, 0.27, 0.0)
    down = np.where(post & (up < HIP) & (up > foot), (HIP - up) / (HIP - foot), 9.0)
    road = np.where(low & side & ~front, (1 - z) / 2, 9.0)  # 0 at the front, 1 at the back
    behind = np.where(low & (z < -0.72) & ~side, 1 + (1 - np.abs(x)) / 2, 9.0)
    trail = np.minimum(road, behind)
    # Only the lights each part can ever touch
    part = {}
    for name, value, most in (("far", far, 1.1), ("smile", smile, 2.0), ("trail", trail, 1.6)):
        i = np.flatnonzero(value < most)
        part[name] = (i, value[i].astype(np.float32), (x > 0)[i])
    part["legs"] = [(i, down[i].astype(np.float32)) for i in (np.flatnonzero((leg == k) & (down < 2)) for k in range(4))]
    lid = np.flatnonzero(up > 0.85)
    part["lid"] = (lid, up[lid].astype(np.float32), (4 * x + 6 * up)[lid].astype(np.float32))
    return part


def setup(cube):
    at = Place(cube)
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": at, "sides": [body(at, r) for r in range(4)],
            "rev": 0.0, "twist": 0.0, "road": 0.0, "frill": 0.0, "face": 0, "coat": np.zeros(4, int),
            "off": np.full(4, 99.0), "next": 0, "wide": 0.5, "thump": 0.0, "pond": 0.0, "bubble": 0.0, "poles": np.flatnonzero(at.post), "fresh": 0.0}


def lose(st, leg):
    if st["off"][leg] > 7:
        st["off"][leg] = 0.0


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["off"][:] = 99.0
    alive = min(1.0, 0.2 + 3 * f.energy)
    calm = s.drive < 0.45
    raging = s.storm > 0.45
    scene = s.scene % 4
    st["thump"] = 1.0 if ear.beat else st["thump"] * np.exp(-beats / 0.35)
    st["fresh"] *= np.exp(-beats / 6)

    # --- the throttle
    if h.note:
        st["twist"] = 1.0
    st["twist"] *= np.exp(-beats / 0.40)
    kick_off = np.exp(-s.since / 2.5) if s.drops else 0.0  # the drop is full throttle
    want = min(1.0, kick_off + 0.60 * h.level * h.on + 0.55 * st["twist"]) * (0.45 if calm else 1.0)
    st["rev"] += (want - st["rev"]) * (1 - np.exp(-beats / (0.07 if want > st["rev"] else 0.28)))
    rev = st["rev"]
    st["road"] += beats * ((0.05 if calm else 0.35) + 1.1 * rev * s.drive + 0.4 * st["fresh"])
    st["frill"] += beats * (0.15 + 1.3 * rev)

    # --- legs come off on the bar
    every = 8 if raging else 16
    if s.drop:
        st["off"][:], st["pond"] = 99.0, 0.0
        lose(st, 3)  # the near front one
        st["next"] = 0
    elif ear.beat and not calm and s.opened > 24 and ear.beats % every == 0 and s.since > 4:
        if raging and scene == 3:
            for leg in range(4):
                lose(st, leg)
        else:
            lose(st, (3, 0, 2, 1)[st["next"] % 4])
            st["next"] += 1
    was = st["off"].copy()
    st["off"] = np.minimum(99.0, st["off"] + beats)
    for leg in np.flatnonzero((was < 4) & (st["off"] >= 4)):
        st["coat"][leg] = (st["coat"][leg] + 1) % len(COATS)
        st["fresh"] = 1.0
    # the bike swings round
    if ear.beat and raging and scene in (1, 3) and ear.beats % 4 == 0:
        st["face"] = (st["face"] + 1) % 4
    elif not raging or s.drop:
        st["face"] = 0
    b = st["sides"][st["face"]]
    huge = raging and scene == 2

    # --- the road, in dashes, and the pond it dreams of in a breakdown
    road, along, right = b["trail"]
    dash = ((along * 3.2 - st["road"]) % 1.0 < 0.30)
    rgb[road] += c["road"] * (dash * (0.30 + 0.35 * rev) * s.drive * alive * (0.4 if s.opened < 8 else 1.0))[:, None]
    st["pond"] += (calm - st["pond"]) * (1 - np.exp(-beats / (3.0 if calm else 0.5)))
    if st["pond"] > 0.02:
        st["bubble"] += beats
        i = st["poles"]
        rise = (at.up[i] - st["bubble"] * (0.05 + 0.05 * at.lane[i]) + at.quarter[i] * 0.27) % 1.0
        rgb[i] += c["road"] * ((rise < 0.05) * 0.55 * st["pond"] * alive)[:, None]
        i, high, wave = b["lid"]
        line = np.abs(high - 0.93 - 0.04 * np.sin(wave + st["bubble"] * 0.7)) < 0.03
        rgb[i] += c["pond"] * (line * 0.55 * st["pond"] * alive)[:, None]

    # --- four legs, on it or not
    many = 4 if s.drops or calm else int(np.clip(s.opened // 8, 1, 4))
    for leg in range(many):
        (mine, down), gone = b["legs"][leg], float(st["off"][leg])
        coat = c[COATS[st["coat"][leg]]]
        glow = (0.42 if calm else 0.62 + 0.30 * st["thump"]) * alive
        if gone >= 4:
            grow = min(1.0, (gone - 4) / 2.0)
            long = grow + 0.10 * np.sin(5 * gone) * np.exp(-(gone - 4) / 1.5)
            part = down < long
            wet = (np.abs(down - long) < 0.10) * max(0.0, 1.6 - 0.45 * (gone - 4)) * (gone < 7.5)
            rgb[mine] += coat * (part * glow * (1 + 0.5 * (gone < 8)))[:, None] + c["grin"] * np.minimum(wet, 1)[:, None]
            continue
        # the stump, throbbing
        rgb[mine] += c["gill"] * ((down < 0.12) * (0.35 + 0.6 * st["thump"]))[:, None]
        loose = coat * 0.8 + 0.2
        fade = float(np.clip(1.3 - 0.3 * gone, 0, 1))
        if gone < 0.5:  # it lets go and drops
            here = np.abs(down - 0.35 - 1.2 * (2 * gone) ** 2) < 0.38
            rgb[mine] += loose * (here * fade)[:, None]
        else:  # and skids off along the road, over and over
            run = (0.05 if leg >= 2 else 0.90) + 0.62 * (gone - 0.5) ** 0.8
            here = (right == (leg % 2 == 1)) * (np.abs(along - run) < 0.06 + 0.10 * abs(np.cos(4.5 * gone)))
            rgb[road] += loose * (here * fade)[:, None]

    # --- the smile. It gets wider when something snaps
    st["wide"] += ((0.62 if calm else 0.92 + 0.30 * max(ear.crack, raging * 0.6)) - st["wide"]) * (1 - np.exp(-beats / 0.15))
    i, bend, _ = b["smile"]
    grin = (bend < st["wide"]) * (0.30 if huge else 0.50 + 0.35 * ear.crack)
    rgb[i] += c["grin"] * (grin * (0.6 if calm else 1.0) * alive)[:, None]
    rgb *= (1 - 0.35 * rev) * s.light

    # --- the gills, last and brightest
    long = 0.13 + (0.86 if huge else 0.44) * rev + 0.05 * st["fresh"]
    i, far, _ = b["far"]
    comb = (far * 9 - st["frill"]) % 1.0 < 0.62
    fan = (far < long) * np.where(comb | (far < 0.10), 1.0, 0.10)
    tip = (far < long) * (far > long - 0.07)
    warm = float(np.clip(h.pitch, 0, 1)) * rev
    tone = c["gill"] + (c["hot"] - c["gill"]) * warm
    rgb[i] *= np.where(far < long, 0.15, 1.0)[:, None]
    rgb[i] += tone * (fan * (0.45 + 0.65 * rev) * alive * s.hero_light)[:, None]
    rgb[i] += c["grin"] * (tip * (0.15 + 0.75 * rev) * alive * s.hero_light)[:, None]
