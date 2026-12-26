"""An engine turning over in the dark with nobody near it.

Two camshafts lie along the bottom, back and front: egg-shaped lumps of gunmetal that roll over one after
another. A toothed belt creeps round each side of the frame. Each lump shoves a brass rod up its post, and the
rod is too long, so it bends over the top corner and on along the rail before it drops back. The intro idles on
two rods; when the drums weigh in all four fire in turn, and the snare claps the valve cover shut on the front. On the drop the belt slips a few teeth: the bass throws the rods up in the wrong order,
and every knock leaves a dirty amber bruise at the foot of the rods it hit, always two at a time. Later they jam into crossed pairs,
or the engine dims and one huge egg turns through the whole cube. Second time round it runs upside down.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Ubane", "artist": "Ivy Lab", "bpm": 176, "seconds": 213}
SWATCHES = {"gunmetal": "#5a7492", "brass": "#e0a23c", "hot": "#ffe0a0", "amber": "#ff5a08"}
KNOBS = {"throw": Knob(1.0, 0.3, 1.4), "belt": Knob(0.7, 0, 1.2)}
PADS = {"knock": Pad("fire", "amber"), "stall": Pad("hold", "gunmetal")}
TAU = 2 * np.pi
POSTS = ((-1, 1), (1, 1), (1, -1), (-1, -1))  # x and z of each rod's post, going round
RIGHT = np.array([0, 1, 2, 3]) / 4            # when each lump comes over, as a share of a turn
WRONG = (2, 0, 3, 1, 0, 2, 1, 3)
LEAN = (0.9, -0.55, 0.35, -1.1)               # how skew the cut end of each rod is


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    rods = []
    for flip in (1, -1):  # the right way up, and upside down
        row = []
        for k, (px, pz) in enumerate(POSTS):
            nx, nz = POSTS[(k + 1) % 4]
            dx, dz = (nx - px) / 2, (nz - pz) / 2
            along = (x - px) * dx + (z - pz) * dz        # 0 at this post, 2 at the next
            off = np.abs((x - px) * dz) + np.abs((z - pz) * dx)
            h = y * flip
            post = (np.abs(x - px) < 0.36) & (np.abs(z - pz) < 0.36)
            rail = (h > 0.68) & (off < 0.36) & (along > 0.3) & ~post
            idx = np.flatnonzero(post | rail)
            way = np.where(post, h + 1 + LEAN[k] * (along - 0.15) * (h < 0.9), 2 + along)
            row.append((idx, way[idx].astype(np.float32), np.clip((-0.30 - h[idx]) * 6, 0, 1).astype(np.float32)))
        rods.append(row)
    side = np.flatnonzero(np.abs(x) > 0.93)  # the outer rows of the two side squares carry the belt
    sy, sz = y[side], z[side]
    lap = np.where(np.abs(sz) >= np.abs(sy), np.where(sz > 0, 1 + sy, 5 - sy), np.where(sy > 0, 3 - sz, 7 + sz))
    shafts = [np.flatnonzero((y < -0.66) & (z * e > 0.70) & (np.abs(x) < 0.99)) for e in (-1, 1)]
    cover = np.flatnonzero((y > 0.66) & (z > 0.68))
    return {"cover": (cover, np.abs(x[cover])), "hero": Hero("bass", 45, 260), "score": Score(), "rods": rods, "side": side, "lap": lap.astype(np.float32),
            "shafts": [(i, x[i], (y[i] < -0.84).astype(np.float32)) for i in shafts], "x": x, "y": y, "z": z,
            "turn": 0.0, "belt": 0.0, "slip": 0.0, "lift": np.zeros(4), "speed": np.zeros(4), "heat": np.zeros(4),
            "hits": 0, "egg": 0.0, "since": 9.0, "loud": 0.0, "peak": 0.32, "busy": 0.0, "clap": 0.0}


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats, alive = s.ear, f.dt / s.span, min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["lift"][:] = st["speed"][:] = st["heat"][:] = 0
        st["slip"] = 0.0
    way = 0 if f.freeze or f.pad["stall"].held else -1 if f.reverse else 1
    storm, raging, over = s.storm, s.storm > 0.5, s.drops > 0 and s.drops % 2 == 0
    scene = s.scene % 4 if raging else -1
    # how hard the engine is working, by ear: half-time drums are loud long before the chorus
    wave = f.audio.wave
    now = float(np.sqrt(np.square(wave).mean())) if wave is not None and len(wave) else 0.12 * f.energy
    st["loud"] += (now - st["loud"]) * (1 - float(np.exp(-beats / 4)))
    st["peak"] = max(st["peak"] * float(np.exp(-f.dt / 300)), st["loud"])
    st["busy"] = float(np.clip((st["loud"] / st["peak"] - 0.5) * 2.4, 0, 1))
    busy = max(storm, st["busy"])
    st["clap"] = 1.0 if ear.snap and busy > 0.4 else st["clap"] * float(np.exp(-beats / 0.35))
    st["since"] += beats

    # --- the crank: one turn is four beats, half that when the drums leave
    pace = 0.25 * (0.4 + 0.6 * max(s.drive, busy))
    st["turn"] += way * beats * pace
    if s.drop:
        st["slip"] = 5.0  # teeth to jump
    jump = st["slip"] * (1 - np.exp(-beats / 0.9))
    st["slip"] -= jump
    st["belt"] += way * beats * pace * 6 * (1 + (scene == 1)) - jump
    theta = (st["turn"] - RIGHT) * TAU
    cam = np.maximum(np.cos(theta), 0) ** 1.6

    # --- how far up each rod is: thrown by the lumps, or by the bass once the timing has gone
    rods = 4 if s.drops or busy > 0.5 else 2
    awake = np.arange(4) < rods
    calm = s.calm > 8 and busy < 0.35
    lift, speed, heat = st["lift"], st["speed"], st["heat"]
    heat *= np.exp(-beats / 1.2)
    knock = busy > 0.4 and (h.note or ear.kick and st["since"] > 0.9) or s.drop or f.pad["knock"].pressed
    if knock and st["since"] > (0.7 if raging else 0.95) or s.drop:
        st["since"] = 0.0
        st["hits"] += 1
        k = WRONG[st["hits"] % 8]
        if not raging:
            k = st["hits"] % 4  # still in time, going round
        who = [0, 1, 2, 3] if s.drop else [k] if not raging else [k, (k + 2) % 4] if scene in (1, 3) else [k, 3 - k]
        speed[who] = np.array([6.8, 3.6, 5.6, 4.4])[who] if s.drop else 6.4 + 1.8 * h.level
        heat[who] = 1.0
    rest = cam * (0.75 + 0.25 * s.drive) * (1 - 0.75 * busy) * awake
    if calm:
        rest = rest * np.array([1.0, 0.0, 0.55, 0.0])  # only two still tick over
    speed += (-(7.5 + 6 * busy) * (lift - rest) - 3.0 * speed) * min(beats, 0.2)
    lift += speed * min(beats, 0.2)
    np.clip(lift, 0, 1.25, out=lift)

    # --- one giant egg turning through the frame, now and then
    big = storm * (scene == 2)
    shown = 1 - 0.6 * big
    if big > 0.02:
        st["egg"] += way * beats * (0.10 + 0.05 * h.level)
        a = st["egg"] * TAU
        ca, sa = float(np.cos(a)), float(np.sin(a))
        p, q = st["y"] * ca + st["z"] * sa, st["z"] * ca - st["y"] * sa
        r = np.sqrt(np.square(p - 0.15) + np.square(q) * (1.55 - 0.45 * p) + 0.10 * st["x"] ** 2)
        shell = np.clip((0.085 + 0.05 * ear.thump - np.abs(r - 1.12)) * 18, 0, 1)
        rgb += (c["gunmetal"] * 0.7 + c["amber"] * (0.7 * h.level)) * (shell * big)[:, None]

    # --- the belt, in teeth
    side, lap = st["side"], st["lap"]
    tooth = np.clip((0.15 + 0.05 * storm - np.abs((lap * 3 - st["belt"]) % 1.0 - 0.5)) * 9, 0, 1)
    slip = min(1.0, max(0.0, st["slip"]))  # the teeth glow while they skid
    rgb[side] += (c["gunmetal"] * (1 - slip) + c["amber"] * 1.5 * slip) * (tooth * alive * f.knob["belt"] * shown * (0.42 + 0.3 * busy + 0.4 * slip))[:, None]

    # --- the shafts: each lump fattens on the upper row as it comes over, on the lower as it goes under
    for j, (idx, x, low) in enumerate(st["shafts"]):
        glow = np.zeros(len(idx), np.float32)
        for k in range(4):
            top = 0.5 + 0.5 * np.cos(theta[k if not j else (k + 2) % 4])
            wide = 0.07 + 0.17 * (0.6 + 0.4 * busy) * (top * (1 - low) + (1 - top) * low)
            glow = np.maximum(glow, np.clip((wide - np.abs(x - (k - 1.5) * 0.46)) * 25, 0, 1) * (0.55 + 0.45 * top))
        rgb[idx] += c["gunmetal"] * (glow * alive * (0.55 + 0.4 * j) * shown)[:, None]

    # --- the snare claps the valve cover shut: bars slam in along the front top rail from both ends
    if st["clap"] > 0.04:
        idx, ax = st["cover"]
        rgb[idx] += c["gunmetal"] * (np.clip((ax - 1 + (0.25 + 0.75 * st["clap"])) * 12, 0, 1) * min(1.0, 1.6 * st["clap"]) * (0.5 + 0.8 * storm))[:, None]

    rgb *= s.light

    # --- the rods and the knock
    power = alive * s.hero_light * (0.55 if calm else 1.0) * (1 - 0.55 * big) * (1 - 0.3 * busy * (1 - storm))
    for k, (idx, way_, foot) in enumerate(st["rods"][1 if over and raging else 0]):
        if not awake[k]:
            continue
        low = 0.10 - 0.45 * busy + 2.4 * float(lift[k]) * f.knob["throw"]
        bar = np.clip((way_ - low) * 14, 0, 1) * np.clip((low + 0.95 - way_) * 14, 0, 1)
        tip = bar * np.clip((way_ - low - 0.72) * 14, 0, 1)
        level = 0.42 + 0.5 * min(1.0, 1.4 * lift[k])
        rgb[idx] += (c["brass"] * (bar * level)[:, None] + c["hot"] * (tip * 0.5 * level)[:, None]) * power
        if heat[k] > 0.03:
            rgb[idx] += c["amber"] * ((foot + 0.5 * bar) * heat[k] * power * 1.1)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
