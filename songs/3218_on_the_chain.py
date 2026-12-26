"""A front door on its chain, and the woman behind it.

The front of the cube is a black door, open by a hand. Through the gap comes one tall slice of apricot
hall light, brighter when she speaks, with gold links pulled tight across it. A shadow keeps leaning into
the gap, first with a flower, then with a grin, and each time the slice gets narrower. The drop slams the
door, leaves the chain swinging, then flings it wide. She strides out over him: two fuchsia legs as tall
as the cube, one planted on every beat with a crack of the heel, a hem that swings from the hip, and her
mouth on the top rail doing the talking. Down on the floor a little violet dot runs from her heels.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Don't Call Me Baby - Original Mix - Edit", "artist": "Madison Avenue", "bpm": 124.51, "seconds": 228}
SWATCHES = {"hall": "#ff8038", "gold": "#ffc21a", "fuchsia": "#ff0a86", "lips": "#ffd0dc", "him": "#6a22ff", "gloss": "#8fa0ff",
            "flower": "#ff3a5c"}
KNOBS = {"heels": Knob(1.0, 0.3, 1.4), "sway": Knob(1.0, 0, 1.6)}

# Corners of the floor as (x, z), once round from the front left. She faces side k, between k and k + 1.
FLOOR = np.array([(-1.3, 1.3), (1.3, 1.3), (1.3, -1.3), (-1.3, -1.3)], np.float32)


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    away = np.hypot(x + 1.3, z - 1.3)
    post = [np.flatnonzero((np.abs(x - a) < 0.36) & (np.abs(z - b) < 0.36)) for a, b in FLOOR]
    floor, top = np.flatnonzero(y < -0.94), np.flatnonzero(y > 0.94)
    # Along each side of the top square: 0 in the middle, 1 at its ends, 9 where it isn't that side
    mouth = [np.where(z > 0.94, np.abs(x) / 1.3, 9), np.where(x > 0.94, np.abs(z) / 1.3, 9),
             np.where(z < -0.94, np.abs(x) / 1.3, 9), np.where(x < -0.94, np.abs(z) / 1.3, 9)]
    return {"hero": Hero("voice", 280, 1300), "score": Score(fade=False), "at": Place(cube), "x": x, "y": y, "z": z,
            "angle": np.arctan2(np.maximum(1.3 - z, 0), np.maximum(x + 1.3, 0.02)), "away": away, "post": post,
            "floor": floor, "top": top, "mouth": [m[top] for m in mouth], "front": np.flatnonzero(z > 0.94),
            "gap": 0.30, "out": False, "step": 0, "tau": 9.0, "say": 0.0, "wide": 0.3, "sway": 0.0, "him": 2.0,
            "him_to": 2.0, "side": 0, "jingle": 0.0, "spin": 0.0, "show": 0.0, "lean": 0.0, "hushed": 0.0}


def add(rgb, where, tone, light):
    rgb[where] += (tone * light[:, None]).astype(np.float32)


def render(f, rgb):
    st, c = f.state, f.colour
    x, y, z = st["x"], st["y"], st["z"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, t = s.ear, f.dt / s.span, s.since
    alive = min(1.0, 3 * f.energy)
    late = s.drops > 1 or f.track is not None and (f.track.progress or 0) > 0.5
    st["tau"] += beats
    st["say"] += (h.level * (1 if h.on else 0.35) - st["say"]) * (1 - np.exp(-f.dt / 0.05))
    say = float(st["say"])
    if s.drop:
        st["out"], st["step"], st["tau"], st["side"] = True, 0, 0.0, 0
        st["jingle"] = 1.0
    chorus = bool(f.track is not None and f.track.phrase and f.track.phrase.kind == "chorus")
    st["hushed"] = st["hushed"] + beats if s.storm < 0.62 and not chorus else 0.0
    if s.drop:
        pass
    elif st["out"] and t > 24 and st["hushed"] > 4:
        st["out"], st["jingle"] = False, 1.0
    elif not st["out"] and s.drops and (s.storm > 0.85 or chorus and s.storm > 0.5) and t > 24:
        st["out"] = True
    out = st["out"]
    st["show"] += ((out and t > 1.6) - st["show"]) * (1 - np.exp(-beats / 0.4))
    st["jingle"] *= np.exp(-beats / 5)
    scene = s.scene % 4 if out else -1

    # --- the door ---
    phrase = max(0, ear.beats) / 16  # he tries again every four bars
    tries = int(phrase) % 6
    if out:
        aim = 0.0 if t < 1.0 else 1.62
        slow = 0.10 if t < 1.0 else 0.38
    else:
        aim, slow = 0.34 - 0.045 * tries, 0.5
    st["gap"] += (aim - st["gap"]) * (1 - np.exp(-beats / slow))
    if f.discontinuity:
        st["gap"] = aim
    gap = float(st["gap"])
    angle, away = st["angle"], st["away"]
    if gap > 0.02:
        near_jamb = 0.32 + 2.6 * gap if gap < 0.6 else 9.0
        slice_ = np.clip((gap - angle) * 25, 0, 1) * (1.3 - x < near_jamb)
        if out:
            slice_ = slice_ * np.clip((angle - gap + 0.42) * 25, 0, 1)  # the light swings round with the door
            level = 0.85 * float(np.exp(-max(0.0, t - 2.2) / 1.2))
        else:
            level = (0.42 + 0.60 * say + 0.10 * ear.thump) * (0.6 + 0.4 * h.held)
        if level > 0.02:
            hall = slice_ * level * alive
            # his shadow in the gap, and what he has brought
            if not out:
                st["lean"] += (np.clip(1.4 * np.sin(np.pi * (phrase % 1.0)), 0, 1) - st["lean"]) * (1 - np.exp(-beats / 0.6))
                tall = -1.3 + 1.75 * st["lean"]
                hall *= 1 - 0.97 * ((y < tall) & (y > -0.94) & (x > 0.9))
                jamb = st["post"][1]
                v = y[jamb] - tall
                if tries % 2 == 0:  # a flower, held up
                    gift = np.clip((0.13 - np.abs(v - 0.02)) * 30, 0, 1)
                    add(rgb, jamb, c["flower"], gift * st["lean"] * 0.9 * alive)
                else:  # a grin, two rows of teeth
                    gift = (np.abs(np.abs(v + 0.12) - 0.07) < 0.035) * 1.0
                    add(rgb, jamb, c["gloss"], gift * st["lean"] * 0.8 * alive)
            rgb += c["hall"] * hall[:, None]
    # the leaf's own edge, where it cuts the frame
    if out and t > 1.0 or not out:
        turn = gap
        if out and late and t > 1.0:  # the second time it comes right off its hinge
            turn = gap + 0.25 * np.sin(np.pi * (t - 1.0) / 2) * np.exp(-t / 12)
        leaf = np.clip((0.09 - np.abs(angle - turn) * away) * 30, 0, 1) * (away > 0.5)
        rgb += c["gloss"] * (leaf * (0.45 if not out else 0.7 * float(np.exp(-t / 10))) * alive)[:, None]
    # the slam: the whole door frame rings once
    if t < 2.5:
        idx = st["front"]
        bang = float(np.exp(-t / 0.55))
        rim = np.clip(1.3 - np.maximum(np.abs(x[idx]), np.abs(y[idx])), 0, 1)
        add(rgb, idx, c["hall"] * 0.5 + c["gold"] * 0.5, (rim < 0.22) * 1.1 * bang)

    # --- the chain ---
    if not out:  # tight across the top of the gap, twitching with the hats
        idx = st["top"]
        run = 1.3 - x[idx]
        link = ((run * 4.2 + 0.15 * st["jingle"] * np.sin(6.283 * f.audio.beat)) % 1.0 < 0.6) * (z[idx] > 0.94) * (run < 1.75)
        glint = np.exp(-np.square((run - 1.9 * ((s.ear.beats % 2 + f.audio.beat) / 2)) / 0.14))
        add(rgb, idx, c["gold"], link * (0.42 + 0.7 * glint + 0.3 * ear.air) * alive)
    elif t < 14:  # broken, it hangs from the jamb and swings
        idx = st["post"][1]
        drop = 1.3 - y[idx]
        swing = 0.36 * np.sin(np.pi * t) * np.exp(-t / 6)
        side = np.abs((x[idx] - 1.15) - swing * drop * 0.6) < 0.13
        add(rgb, idx, c["gold"], ((drop * 4.2) % 1.0 < 0.6) * (drop < 1.5) * side * float(np.clip((14 - t) / 6, 0, 1)) * 0.9 * alive)

    rgb *= s.light
    show = float(st["show"])
    if show < 0.03:
        return

    # --- she strides out ---
    if ear.beat:
        st["step"] += 1
        st["tau"] = 0.0
        st["him_to"] += 1.0 if st["step"] % 4 else 2.0  # he bolts for the next corner
        if st["step"] % 16 == 0 and scene in (1, 3):
            st["side"] = (st["side"] + 1) % 4
    k, step, tau = st["side"], st["step"], st["tau"]
    if scene == 2:  # she walks round him, a corner a beat
        planted, lifted = step % 4, (step + 1) % 4
        k = planted
    else:
        planted, lifted = (k + step % 2) % 4, (k + 1 - step % 2) % 4
    crack = float(np.exp(-tau / 0.28))
    power = show * alive * s.light
    st["sway"] += ((1 if step % 2 else -1) - st["sway"]) * (1 - np.exp(-beats / 0.3))
    sway = float(st["sway"]) * f.knob["sway"]
    a, b = FLOOR[k], FLOOR[(k + 1) % 4]
    way = (b - a) / 2.6
    along = x * way[0] + z * way[1]  # -1.3 at one leg, 1.3 at the other
    hem = 0.52 + 0.20 * sway * along / 1.3

    for leg, down in ((planted, 1.0), (lifted, 0.0)):
        idx = st["post"][leg]
        v = y[idx]
        foot = -1.4 if down else -1.4 + 1.15 * float(np.sin(np.pi * min(1.0, 0.15 + 0.8 * tau)))
        shape = (v > foot) * (v < hem[idx] - 0.10)
        slim = np.where(v < foot + 0.65, 0.55, 1.0)  # the ankle is thinner than the thigh
        add(rgb, idx, c["fuchsia"], shape * slim * (0.85 if down else 0.45) * power)
        if down:  # the heel
            add(rgb, idx, c["lips"], (v < -0.92) * crack * 1.1 * f.knob["heels"] * power)
    # the crack of it runs out along the floor
    idx = st["floor"]
    run = np.abs(x[idx] - FLOOR[planted][0]) + np.abs(z[idx] - FLOOR[planted][1])
    ring = np.clip((0.13 - np.abs(run - 0.3 - 1.9 * tau)) * 20, 0, 1) * float(np.exp(-tau / 0.4))
    add(rgb, idx, c["fuchsia"] * 0.4 + c["lips"] * 0.6, ring * 0.8 * f.knob["heels"] * power)

    # the hem, a band that swings from the hip, all the way round
    band = np.clip((0.10 - np.abs(y - hem)) * 30, 0, 1)
    if scene == 1 or scene == 3 and late:  # she spins, and the skirt flies out in pleats
        st["spin"] += beats * 0.25
        pleat = (st_around(f) * 8 + 0.6 * (y - hem) - st["spin"] * 8) % 1.0 < 0.5
        band = np.clip((0.26 - np.abs(y - hem - 0.05)) * 30, 0, 1) * pleat
    rgb += c["fuchsia"] * (band * 0.9 * power)[:, None]
    if late:  # and she's kept the chain, as a belt
        belt = np.clip((0.05 - np.abs(y - hem - 0.24)) * 40, 0, 1)
        rgb += c["gold"] * (belt * 0.95 * power)[:, None]

    # him, on the floor, never quite fast enough
    st["him"] += (st["him_to"] - st["him"]) * (1 - np.exp(-beats / 0.25))
    u = st["him"] % 4
    here = FLOOR[int(u)] + (FLOOR[(int(u) + 1) % 4] - FLOOR[int(u)]) * (u % 1.0)
    dot = np.clip((0.24 - np.maximum(np.abs(x[idx] - here[0]), np.abs(z[idx] - here[1])) + 0.12) * 20, 0, 1)
    rgb[idx] *= (1 - 0.9 * dot * power)[:, None].astype(np.float32)
    add(rgb, idx, c["him"], dot * 1.0 * power)

    # --- her mouth: the top rail she faces, opening from the middle with every word ---
    if h.note:
        st["wide"] = 0.35 + 0.35 * h.pitch
    st["wide"] += (0.25 + 0.60 * say - st["wide"]) * (1 - np.exp(-f.dt / 0.12))
    m = st["mouth"][k if scene != 2 else 0]
    lips = np.clip((st["wide"] - m) * 25, 0, 1)
    core = np.clip((0.55 * st["wide"] - m) * 12, 0, 1)[:, None]
    idx = st["top"]
    tone = c["fuchsia"] * (1 - core) + c["lips"] * core
    rgb[idx] += (tone * (lips * (0.15 + 1.0 * say) * power * s.hero_light)[:, None]).astype(np.float32)


def st_around(f):
    return f.state["at"].around
