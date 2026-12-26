"""Filing the number off. Eight figures glow dull brass along one front rail. The growl of the bass is
a coarse steel file rasping back and forth over them, corners first, throwing hot filings that run
down the posts and die on the floor. Every kick stamps figures back in, two at a time, on all four
sides of the front, so the beat and the file fight over the number. Then acid: it runs down from the
top hissing sick green, and the number swims up again twice the size, burning through post after post.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Shadient - Erode", "artist": "", "bpm": 150.0, "seconds": 214}
SWATCHES = {"brass": "#c98a1e", "struck": "#ffe0a0", "file": "#6f9cff", "filing": "#ff5a08",
            "acid": "#3dff14", "fume": "#d8ff4a"}
# Two rows of five marks for each figure: what shows of 7 0 4 1 8 2 6 3 on a two-row rail
FIGURES = np.array([[[1, 1, 1, 1, 1], [0, 0, 0, 1, 1]], [[1, 1, 0, 1, 1], [1, 1, 0, 1, 1]],
                    [[1, 0, 0, 1, 1], [1, 1, 1, 1, 1]], [[0, 0, 1, 1, 0], [0, 0, 1, 1, 0]],
                    [[1, 1, 1, 1, 1], [1, 0, 1, 0, 1]], [[1, 1, 1, 0, 0], [0, 0, 1, 1, 1]],
                    [[1, 1, 0, 0, 0], [1, 1, 1, 1, 1]], [[1, 0, 1, 0, 1], [1, 1, 1, 1, 1]]], np.float32)
SPARKS = 22


def setup(cube):
    p = Place(cube)
    pos = np.stack((p.x, p.y, p.z), 1)
    axis = np.abs(pos).argmin(axis=1)
    u = np.clip((pos[np.arange(p.n), axis] + 1) / 2, 0, 0.9999)
    front = p.z > 0.7
    # the row across the rail, as seen from in front: outer or inner
    row = np.where(axis == 1, np.abs(p.x) > 0.9, np.abs(p.y) > 0.9).astype(int)
    part = u * 8 % 1.0
    ink = FIGURES[(u * 8).astype(int), row, np.minimum((part * 6).astype(int), 4)] * (part < 5 / 6)
    # 0 top rail, 1 right post, 2 bottom rail, 3 left post, all at the front; 4 is everything else
    side = np.where(axis == 1, np.where(p.x > 0, 1, 3), np.where(p.y > 0, 0, 2))
    side = np.where(front & (axis != 2), side, 4)
    post = np.where(axis == 1, np.where(p.z > 0, np.where(p.x > 0, 1, 0), np.where(p.x > 0, 2, 3)), 9)
    rng = cube.rng
    return {"score": Score(), "hero": Hero("bass", 45, 300), "u": u, "row": row, "ink": ink, "side": side,
            "cell": (u * 8).astype(int), "rim": 0.45 + 1.1 * np.abs(part - 0.5) * 2, "front": np.flatnonzero(front),
            "fx": p.x[front].astype(np.float32), "fy": p.y[front].astype(np.float32), "isfront": front,
            "x": p.x, "y": p.y, "z": p.z, "axis": axis, "post": post, "grain": p.grain, "rng": rng,
            "corner": p.corner & front, "left": np.ones(p.n), "flash": np.zeros(8), "stamp": 0, "stroke": 0.0,
            "wide": 0.0, "acid": 0.0, "run": 0.0, "hiss": 0.0, "burn": 0, "burning": 0.0, "snare": 0.0,
            "sx": np.zeros(SPARKS), "sy": np.full(SPARKS, -9.0), "sv": np.zeros(SPARKS), "life": np.zeros(SPARKS),
            "next": 0, "owed": 0.0, "splash": 9.0, "sat": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["left"][:] = 1.0
        st["life"][:] = st["flash"][:] = 0
        st.update(wide=0.0, acid=0.0, run=0.0, burning=0.0, splash=9.0)
    ease = lambda n: 1 - np.exp(-beats / n)
    alive = 0.3 + 0.7 * min(1.0, 3 * f.energy)
    busy = max(s.drive, s.storm)
    st["wide"] += (busy - st["wide"]) * ease(1.0)
    wide = st["wide"]
    u, side, left = st["u"], st["side"], st["left"]
    shown = np.array([1.0, wide, wide, wide, 0.0])[side]

    # --- stamping: every kick strikes two figures back into the steel -------------------
    flash = st["flash"]
    flash *= np.exp(-beats / 0.55)
    if ear.kick or ear.beat and busy > 0.5:
        k = st["stamp"] = (st["stamp"] + 3) % 8
        flash[[k, 7 - k]] = 1.0
        left[(st["cell"] == k) | (st["cell"] == 7 - k)] = 1.0
    if ear.snap:
        st["snare"] = 1.0
        st["splash"], st["sat"] = 0.0, st["rng"].uniform(-0.8, 0.8)
    st["snare"] *= np.exp(-beats / 0.6)
    st["splash"] += beats

    # --- the file: two of them once the beat is on, sawing against each other -------------
    growl = h.level if h.on or busy > 0.3 else 0.4 * h.level
    st["stroke"] += beats * np.pi * (0.22 + (0.5 + 0.7 * busy) * growl)
    at = 0.5 + 0.44 * np.sin(st["stroke"])
    way = np.cos(st["stroke"])
    pair = (ear.beats // 16) % 2 if busy > 0.4 else 0
    on = (side == pair) | ((side == pair + 2) & (wide > 0.4))
    there = np.where(side == pair, at, 1 - at)
    off = np.abs(u - there)
    reach = 0.13 + 0.07 * growl
    under = on & (off < reach)
    left[under] -= beats * 1.7 * (0.15 + growl) * st["rim"][under]
    np.clip(left, 0, 1, out=left)

    brass = st["ink"] * (left > 0.12) * left * shown
    acid = st["acid"]
    metal = (0.42 + 0.25 * ear.rumble) * alive * (1 - 0.7 * acid)
    rgb += c["brass"] * (brass * metal * 1.2)[:, None]
    hit = flash[st["cell"]] * st["ink"] * shown
    rgb += c["struck"] * (hit * (0.95 - 0.3 * acid) * (0.4 + 0.6 * busy))[:, None]
    # the blow also rings through the rails that run back from the front
    ring = (side == 4) & (st["axis"] == 2)
    rgb += c["brass"] * (ring * flash[7 - st["cell"]] * busy * 0.9)[:, None]
    rgb += c["file"] * (st["corner"] * st["snare"] * busy * 0.85)[:, None]

    # --- acid, on the drop and after ----------------------------------------------------
    goal = (0.35 + 0.65 * busy) if s.drops else 0.0
    st["acid"] += (goal - acid) * ease(0.3 if s.since < 4 else 2.0)
    if s.drop:
        st["run"], st["acid"] = 0.0, 1.0
        left[:] = 0.0
    if s.drops:
        st["run"] += beats * 0.55
    if acid > 0.02:
        st["hiss"] += beats * (0.8 + 1.6 * ear.air)
        x, y, z = st["x"], st["y"], st["z"]
        deep = 1 - y + 0.35 * np.sin(7 * x + 3 * z) + 0.7 * (z < 0.7)  # it runs down in fingers
        wet = np.clip((st["run"] * 1.5 - deep) * 6, 0, 1)
        fizz = np.clip(1.5 * np.sin(6.283 * (st["grain"] + st["hiss"] * (0.5 + st["grain"]))) - 0.7, 0, 1)
        front = st["isfront"]
        rgb += c["acid"] * (wet * fizz * acid * np.where(front, 0.7, 0.35) * (0.5 + 0.5 * h.level))[:, None]
        lip = np.clip(1 - np.abs(st["run"] * 1.5 - deep) / 0.16, 0, 1) * (st["run"] < 2.5)
        rgb += c["fume"] * (lip * acid)[:, None]
        # the number again, four figures to a side, swimming
        swim = u + 0.045 * np.sin(5 * u + 1.7 * st["hiss"]) + 0.05 * growl * way
        swim = (swim + 0.25 * (s.scene % 2) * (ear.beats % 4)) % 1.0
        part = swim * 4 % 1.0
        big = FIGURES[(swim * 4).astype(int) * 2 + s.scene % 2, st["row"], np.minimum((part * 6).astype(int), 4)] * (part < 5 / 6)
        if ear.beat and ear.beats % 2 == 0 or s.drop:
            st["burn"] = (st["burn"] + 1) % 4
            st["burning"] = 1.0
        st["burning"] *= np.exp(-beats / 1.6)
        # the posts take turns, the front pair twice as often as the back
        post, hot = st["post"], (0, 1, 1, 0)[st["burn"]]
        flare = (post == hot) + 0.8 * (post == (3, 2)[hot]) * (st["burn"] % 2)
        rails = np.where(post == 9, front * 0.42, front * 0.30)
        glow = big * wet * acid * (rails * (0.7 + 0.6 * ear.thump) + flare * (0.25 + 0.75 * st["burning"]))
        rgb += (c["acid"] * 0.85 + c["fume"] * 0.25) * glow[:, None]
        rgb += c["fume"] * (big * wet * flare * st["burning"] ** 2 * 0.6 * acid)[:, None]

    # --- the file itself and what flies off it ---------------------------------------------
    teeth = (u * 34 - 1.5 * st["stroke"]) % 1.0 < 0.55
    bite = under * alive * (0.35 + 0.75 * growl)
    rgb *= (1 - 0.9 * under)[:, None]
    rgb += c["file"] * (bite * teeth)[:, None]
    ahead = np.where(side == pair, (u - there) * np.sign(way), (there - u) * np.sign(way))
    lead = on * np.clip(1 - np.abs(ahead - reach) / 0.035, 0, 1)
    rgb += c["filing"] * (lead * alive * (0.2 + 1.1 * growl))[:, None]

    life, sx, sy, sv = st["life"], st["sx"], st["sy"], st["sv"]
    st["owed"] += beats * growl * (2.0 + 8.0 * busy) + (4.0 * busy if ear.snap else 0.0)
    while st["owed"] >= 1:
        st["owed"] -= 1
        i = st["next"] = (st["next"] + 1) % SPARKS
        life[i], sv[i] = 1.0, 0.0
        if pair == 0 and i % 2:  # straight off the top rail to the floor
            sx[i], sy[i] = 2 * at - 1, 0.9
        else:
            sx[i], sy[i] = (1 if i % 4 < 2 else -1) * 0.92, 2 * at - 1 if pair else 0.9
    sv += beats * 1.5
    sy -= beats * sv
    down = sy < -0.9
    sy[down] = -0.9
    life *= np.exp(-beats / np.where(down, 0.9, 4.0))
    live = np.flatnonzero(life > 0.05)
    if len(live):
        dx = np.abs(np.subtract.outer(st["fx"], sx[live].astype(np.float32)))
        dy = np.abs(np.subtract.outer(st["fy"], sy[live].astype(np.float32)))
        spot = (dx < 0.13) * np.clip(1.6 - dy / 0.13, 0, 1) * life[live].astype(np.float32)
        rgb[st["front"]] += c["filing"] * (spot.max(axis=1) * 1.0)[:, None]
    # a drop of something bursts on the snare and spreads along the rail it hit
    if s.drops and st["splash"] < 1.5 and busy > 0.4:
        ringed = np.abs(np.abs(st["fx"] - st["sat"]) - 0.9 * st["splash"]) < 0.10
        rgb[st["front"]] += c["fume"] * (ringed * (np.abs(st["fy"]) > 0.7) * (1 - st["splash"] / 1.5) * 0.8)[:, None]
    rgb *= s.light
