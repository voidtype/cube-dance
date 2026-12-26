"""A holiday slide show with some slides missing.

A clunk, and a faded square stands on the front of the frame, slightly crooked: apricot sky over an
aqua sea. A clunk, and two people sit on a wall. A clunk: a striped umbrella, a sail, or just the blank
hot white of the lamp. Behind it the round tray steps on by one slot each time. Kicks knock the
picture in its gate, the voice makes the lamp burn brighter, and before a drop the shutter closes.

At the drop the missing slide falls into place, the picture spreads off the front on to every edge, and
it's moving: a swell that heaves on the kick with sun jumping on it, breakers that roll out at the
crowd and climb the posts, the sun itself hopping round the frame over its broken reflection, and the
whole tray flicking past on every side at once. The second drop starts with the sun.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "I Remember - J Majik & Wickaman Remix", "artist": "deadmau5, Kaskade, J Majik, Wickaman",
        "bpm": 177, "seconds": 374}
SWATCHES = {"aqua": "#00b8c4", "apricot": "#ff7a30", "lamp": "#fff3dc"}
SEA, WALL, BLANK, UMBRELLA, SAIL = range(5)
TRAY = (SEA, WALL, BLANK, UMBRELLA, SEA, SAIL, BLANK, WALL, UMBRELLA, SAIL)


def setup(cube):
    x, y, z = np.asarray(cube.xyz, np.float32).T
    side = np.abs(x) > np.abs(z)
    return {"hero": Hero("voice"), "score": Score(), "x": x, "y": y, "z": z,
            "over": np.where(side & (z < 0.9), z, x), "face": np.where(z > 0.9, 0, np.where(z < -0.9, 2, 1 + 2 * (x < 0))),
            "around": (np.arctan2(z, x) / (2 * np.pi) % 1.0).astype(np.float32),
            "sheet": (z > 0.9).astype(np.float32), "back": np.where(z > 0.9, 0.0, 1.0).astype(np.float32),
            "far": (np.hypot(x, y) * 0.35 + (1.35 - z)).astype(np.float32),
            "grain": cube.rng.random(cube.n).astype(np.float32) * 2 * np.pi,
            "slide": 0, "since": 9.0, "count": 0.0, "knock": 0.0, "glint": 0.0, "swell": 0.0, "roll": 0.0,
            "world": 0.0, "clock": 0.0, "hop": 0, "sun": np.array([0.6, 1.15])}


def picture(kind, u, v):
    """One slide, as how much aqua, apricot and lamp white there is at each light."""
    if kind == SEA:
        sun = np.hypot(u - 0.55, v - 1.0) < 0.42
        sea = v < -0.05
        line = np.abs(v + 0.05) < 0.07
        return sea * 0.8, (~sea & ~sun) * 0.55, sun * 1.0 + line * 0.5
    if kind == WALL:
        wall = v < -0.98
        people = (np.hypot(u + 0.42, (v + 0.95) * 0.6) < 0.24) | (np.hypot(u - 0.28, (v + 0.95) * 0.6) < 0.24)
        return wall * ~people * 0.8, (~wall & ~people & (v < 0.75)) * 0.7, (v > 1.0) * 0.25
    if kind == UMBRELLA:
        stripe = np.sin(9 * np.arctan2(u, 1.9 - v) * 1.6 + 0.4)
        return (stripe < -0.15) * 0.8, (stripe > 0.15) * 0.8, 0.0
    if kind == SAIL:
        sail = (u > -0.25 + 0.42 * (v - 1.2)) & (v > -0.6)
        return (v < -0.6) * 0.85, 0.0, sail * 0.75
    return 0.0, 0.10, np.ones_like(u) * 0.9


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    x, y, z = st["x"], st["y"], st["z"]
    if f.discontinuity:
        st.update(world=0.0, since=9.0, clock=0.0, knock=0.0, glint=0.0)
    playing = s.drive > 0.45
    if s.drop:
        st.update(world=1.0, clock=0.0, since=0.0, swell=1.0)
    st["clock"] += beats
    moving = bool(s.drops) and playing or s.since < 16
    st["world"] += (moving - st["world"]) * (1 - np.exp(-beats / (0.3 if moving else 3.0)))
    world = st["world"]
    scene = (int(st["clock"] // 32) + 2 * max(0, s.drops - 1)) % 4
    st["knock"] = 1.0 if ear.kick else st["knock"] * np.exp(-beats / 0.40)
    st["glint"] = 1.0 if ear.snap else st["glint"] * np.exp(-beats / 0.45)
    st["swell"] += (st["knock"] - st["swell"]) * (1 - np.exp(-beats / 0.25))
    st["roll"] += beats * (0.24 + 0.12 * ear.rumble)
    st["count"] += beats
    st["since"] += beats
    gap = 2 if moving and scene == 3 else 4 if playing else 8
    if st["count"] >= gap and (ear.beat or ear.kick or st["count"] > gap + 1):
        st["count"], st["since"] = 0.0, 0.0
        st["slide"] += 1
    build = float(np.clip((s.togo - 0.5) / 10, 0, 1))
    burst = float(np.exp(-s.since / 2.0)) if s.since < 16 else 0.0
    aqua = np.zeros(f.cube.n, np.float32)
    apricot, white = aqua.copy(), aqua.copy()

    if world < 0.98:
        # --- the slide in its gate: it drops in, sits crooked, and is knocked by the kick
        n = st["slide"]
        lean = (0.10, -0.07, 0.05, -0.12)[n % 4] + 0.03 * st["knock"]
        fall = 2.8 * max(0.0, 1 - st["since"] / 0.35) ** 2
        co, si = np.cos(lean), np.sin(lean)
        u, v = co * x + si * y, co * y - si * x - fall + 0.06 * st["knock"]
        a, b, w = picture(TRAY[n % len(TRAY)], u, v)
        shutter = 1.45 * build
        gate = np.clip((1.24 - np.abs(u)) * 30, 0, 1) * np.clip((np.minimum(1.24, shutter) - np.abs(v)) * 30, 0, 1)
        gate *= st["sheet"] * (1 - world) * (0.55 + 0.25 * h.level + 0.30 * st["knock"] * playing) * (0.35 + 0.65 * build)
        aqua += gate * a
        apricot += gate * b
        white += gate * w
        # the round tray behind it, one slot on with every clunk
        step = n - 1 + min(1.0, st["since"] / 0.5)
        spot = st["around"] * 20 + step
        slot = (np.abs(spot % 1.0 - 0.5) < 0.24) * (np.floor(spot) % 5 != 0)
        tray = slot * st["back"] * (1 - world) * (0.10 + 0.5 * st["glint"] * playing) * build
        apricot += tray
        white += tray * 0.3

    if world > 0.02:
        # --- the picture spreads off the front on to every edge
        reach = np.clip((s.since * 2.6 + 0.9 - st["far"]) * 4, 0, 1) if s.since < 16 else 1.0
        on = world * reach * (0.2 + 0.8 * build)
        if s.since < 1.2:  # the missing slide falls into place
            white += st["sheet"] * (np.abs(y - 1.35 + 2.4 * s.since) < 0.34) * (1.2 - s.since)
        if scene == 0:  # a swell, with sun jumping on it
            top = -0.25 + 0.55 * st["swell"] + 0.45 * burst + (0.22 + 0.18 * ear.rumble) * np.sin(2.3 * x + 1.1 * z + 3.0 * st["roll"])
            under = top - y
            sea = np.clip(under * 25, 0, 1)
            foam = np.clip(1.4 - np.abs(under - 0.07) * 14, 0, 1)
            ripple = np.sin(7 * x + 5 * z + 6 * st["roll"]) * np.sin(9 * y + 3 * x - 5 * st["roll"])
            jump = (np.sin(st["grain"] + 4 * st["roll"]) > 0.72) * st["glint"] * np.clip(1.2 - under, 0, 1)
            aqua += on * sea * (0.10 + 0.4 * burst + 0.85 * (ripple > 0.12))
            white += on * (foam * 0.9 + sea * jump)
            sun = np.hypot(x - 0.5, y - 1.15) < 0.42 + 0.22 * h.level
            apricot += on * (1 - sea) * sun
        elif scene == 1:  # breakers roll out at the crowd and climb the posts
            wave = ((z + y) / 1.9 + 0.10 * np.sin(3 * x + 2 * st["roll"]) - 1.6 * st["roll"] - 0.10 * st["swell"]) % 1.0
            body = np.clip((wave - 0.42) * 20, 0, 1)
            crest = np.clip((wave - 0.82 + 0.10 * st["glint"]) * 25, 0, 1)
            aqua += on * body * (1 - crest) * (0.25 + 0.65 * wave)
            white += on * crest * (0.75 + 0.25 * st["knock"])
            apricot += on * (wave < 0.10) * (0.5 + 0.5 * h.level)
        elif scene == 2:  # the sun hops round the frame over its own broken reflection
            if ear.snap or ear.kick and st["glint"] < 0.2:
                st["hop"] += 1
            way = np.array([(0.0, 1.15), (1.15, 1.15), (1.15, 0.2), (0.3, 1.15), (-1.15, 1.15), (-1.15, 0.2)][st["hop"] % 6])
            st["sun"] += (way - st["sun"]) * (1 - np.exp(-beats / 0.12))
            sx, sy = st["sun"]
            size = 0.62 + 0.20 * st["knock"] + 0.18 * h.level + 0.5 * burst
            d = np.hypot(x - sx, y - sy)
            sun = np.clip((size - d) * 20, 0, 1)
            core = np.clip((0.55 * size - d) * 20, 0, 1)
            broken = np.sin(16 * y + 9 * st["roll"] + 2 * np.sin(4 * x)) > -0.1
            path = (np.abs(x - sx * 0.8) < 0.45 + 0.35 * st["glint"] - 0.25 * y) & (y < -0.1) & broken
            sea = (y < -0.1) & (np.sin(13 * y - 5 * st["roll"] + 3 * x + 2 * z) > 0.35)
            apricot += on * np.maximum(sun, path * 0.9)
            white += on * (core * 0.6 + 0.3 * path * st["glint"])
            aqua += on * sea * ~path * (1 - sun) * (0.55 + 0.35 * ear.rumble)
        else:  # the whole tray at once, a slide on every side
            drop_in = 2.8 * max(0.0, 1 - st["since"] / 0.3) ** 2
            u, v = st["over"], y - drop_in
            for side in range(4):
                here = st["face"] == side
                a, b, w = picture(TRAY[(st["slide"] + 3 * side) % len(TRAY)], u[here], v[here])
                k = on[here] if np.ndim(on) else on
                k = k * (0.75 + 0.35 * st["knock"]) * (0.45 if side else 1.0) * (v[here] < 1.36)
                aqua[here] += k * a
                apricot[here] += k * b
                white[here] += k * w * 0.8
    rgb += np.stack((aqua, apricot, white), 1) @ np.stack((c["aqua"], c["apricot"], c["lamp"]))
    rgb *= s.light * min(1.0, 0.5 + 2 * f.energy)
