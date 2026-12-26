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
            "acid": "#1eff0a", "fume": "#a6ff00"}
# Two rows of five marks for each figure: what shows of 7 0 4 1 8 2 6 3 on a two-row rail
FIGURES = np.array([[[1, 1, 1, 1, 1], [0, 0, 0, 1, 1]], [[1, 1, 0, 1, 1], [1, 1, 0, 1, 1]],
                    [[1, 0, 0, 1, 1], [1, 1, 1, 1, 1]], [[0, 0, 1, 1, 0], [0, 0, 1, 1, 0]],
                    [[1, 1, 1, 1, 1], [1, 0, 1, 0, 1]], [[1, 1, 1, 0, 0], [0, 0, 1, 1, 1]],
                    [[1, 1, 0, 0, 0], [1, 1, 1, 1, 1]], [[1, 0, 1, 0, 1], [1, 1, 1, 1, 1]]], np.float32)
SPARKS = 16
LOUD = 0.12  # softer than this and only one rail is worked on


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
    u, ink = u.astype(np.float32), ink.astype(np.float32)
    return {"score": Score(), "hero": Hero("bass", 45, 300), "loud": 0.0, "u": u, "row": row, "ink": ink, "side": side,
            "cell": (u * 8).astype(int), "rim": (0.45 + 1.1 * np.abs(part - 0.5) * 2).astype(np.float32), "front": np.flatnonzero(front),
            "fx": p.x[front].astype(np.float32), "fy": p.y[front].astype(np.float32), "isfront": front,
            "deep": (1 - p.y + 0.35 * np.sin(7 * p.x + 3 * p.z) + 0.7 * (p.z < 0.7)).astype(np.float32),  # fingers
            "axis": axis, "post": post, "grain": p.grain, "rng": rng,
            "corner": p.corner & front, "left": np.ones(p.n, np.float32), "flash": np.zeros(8), "stamp": 0, "stroke": 0.0,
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
    ease = lambda n: float(1 - np.exp(-beats / n))
    alive = 0.3 + 0.7 * min(1.0, 3 * f.energy)
    busy = max(s.drive, s.storm)
    # One rail while the song is hushed. Two at a time once it has weight.
    wave = f.audio.wave
    if wave is not None and len(wave) > 32:
        loud = float(np.sqrt(np.square(np.asarray(wave).mean(axis=1)).mean()))
        st["loud"] += (loud - st["loud"]) * ease(3.0)
    else:
        st["loud"] = 0.3
    size = min(1.0, max(0.0, (st["loud"] - LOUD) / 0.05)) if s.since > 16 else 1.0
    busy = busy * (0.3 + 0.7 * size)
    st["wide"] += (busy * size - st["wide"]) * ease(1.0)
    wide = st["wide"]
    u, side, left = st["u"], st["side"], st["left"]
    pair = (ear.beats // 16) % 2 if wide > 0.4 else 0
    other = 0.55 * wide
    shown = np.array([other, wide, other, wide, 0.0] if pair else [1.0, other, wide, other, 0.0], np.float32)[side]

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
    growl = float(h.level) if h.on or busy > 0.3 else 0.4 * float(h.level)
    st["stroke"] += beats * np.pi * (0.22 + (0.5 + 0.7 * busy) * growl)
    at = float(0.5 + 0.44 * np.sin(st["stroke"]))
    way = float(np.cos(st["stroke"]))
    on = (side == pair) | ((side == pair + 2) & (wide > 0.4))
    there = np.where(side == pair, at, 1 - at)
    off = np.abs(u - there)
    reach = (0.13 + 0.07 * growl) * (1 - 0.45 * st["acid"])
    under = on & (off < reach)
    left[under] -= beats * 1.2 * (0.15 + growl) * st["rim"][under]
    np.clip(left, 0, 1, out=left)

    brass = st["ink"] * (left > 0.12) * left * shown
    acid = st["acid"]
    metal = (0.60 + 0.35 * ear.rumble) * alive * (1 - 0.92 * acid)
    # light by colour, mixed once at the end: brass, struck, file, acid, fume
    gold = brass * metal * 1.2
    hit = flash[st["cell"]] * st["ink"] * shown
    hit = hit * ((1.0 - 0.35 * acid) * (0.4 + 0.6 * busy))
    struck, fume = hit * (1 - acid), hit * acid
    # the blow also rings through the rails that run back from the front
    ring = (side == 4) & (st["axis"] == 2)
    ring = ring * flash[7 - st["cell"]] * busy * 0.9
    gold += ring * (1 - acid)
    crack = st["corner"] * (float(st["snare"]) * busy * 0.9)
    steel, green = crack * (1 - acid), (ring + crack) * acid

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
        deep = st["deep"]
        wet = np.clip((st["run"] * 1.5 - deep) * 6, 0, 1)
        fizz = np.clip(1.5 * np.sin(6.283 * (st["grain"] + st["hiss"] * (0.5 + st["grain"]))) - 0.7, 0, 1)
        front = st["isfront"]
        green += wet * fizz * np.where(front, 0.85, 0.30) * (acid * (0.5 + 0.5 * float(h.level)))
        lip = np.clip(1 - np.abs(st["run"] * 1.5 - deep) / 0.16, 0, 1) * (st["run"] < 2.5)
        fume += lip * acid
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
        rails = np.where(post == 9, front * 0.45, front * 0.12)
        glow = big * wet * acid * (rails * (0.7 + 0.6 * ear.thump) + flare * (0.25 + 0.75 * st["burning"]))
        green += 0.9 * glow
        fume += 0.15 * glow + big * wet * flare * (float(st["burning"]) ** 2 * 0.5 * acid)

    # --- the file itself and what flies off it ---------------------------------------------
    teeth = (u * 34 - 1.5 * st["stroke"]) % 1.0 < 0.55
    bite = under * alive * (0.35 + 0.75 * growl)
    keep = 1 - 0.9 * under
    light = np.stack((gold * keep, struck * keep, steel * keep + bite * teeth, green * keep, fume * keep), 1)
    rgb += light.astype(np.float32) @ np.stack([c[k] for k in ("brass", "struck", "file", "acid", "fume")])
    ahead = np.where(side == pair, (u - there) * np.sign(way), (there - u) * np.sign(way))
    lead = on * np.clip(1 - np.abs(ahead - reach) / 0.035, 0, 1)
    rgb += c["filing"] * (lead * alive * (0.2 + 1.1 * growl))[:, None]

    life, sx, sy, sv = st["life"], st["sx"], st["sy"], st["sv"]
    st["owed"] += beats * growl * (2.0 + 6.0 * busy) + (4.0 * busy if ear.snap else 0.0)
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
