"""A smash and grab. A steel shutter rolls down over the front of the cube, slat by slat. A tow chain
hooks its bottom edge and tightens link by link in sodium orange, out along the floor and up both posts.
When the drums pull, every kick yanks the whole sheet off its rails and it springs back, buckled.
The drop rips it out: the sheet flies away through the cube and what's left is four bent, twitching stubs
of white alarm light in the front corners, reaching for each other with the bass, while the chain drags
past on the floor. Every bar the next shutter goes a different way: backwards, torn down
the middle, or up and over. From the second drop the stubs alarm in red and white halves.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "CODE 10-31", "artist": "Karma Fields", "bpm": 190.0, "seconds": 242}
SWATCHES = {"steel": "#8fa3b5", "lip": "#dbe8f2", "sodium": "#ff7a08", "alarm": "#f2f6ff", "siren": "#ff1420"}
SLATS = 9        # from the top of the cube to the floor
LINKS = 12       # on each side of the hook


def hard(d, soft=0.04):
    """1 where d is below zero, with a hard side."""
    return np.clip(0.5 - d / soft, 0, 1)


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    front = z > 0.7
    ax, ay = 1 - np.abs(x), 1 - np.abs(y)
    # The chain: out from the hook along the floor rail, then up the outside of each post
    floor = front & (y < -0.92)
    side = front & (np.abs(x) > 0.92) & ~floor
    chain = np.where(floor, np.abs(x), np.where(side, 1 + (y + 0.7) / 1.7 * 2, 9.0)) / 3 * LINKS
    # Stubs: how far from the nearest front corner, and how deep into the truss
    reach = np.maximum(np.maximum(ax, ay), 0.75 * (1 - z))
    deep = np.minimum(ax, ay)
    return {"hero": Hero("bass", 45, 260), "score": Score(), "x": x, "y": y, "z": z, "front": front.astype(np.float32),
            "chain": chain.astype(np.float32), "reach": reach, "deep": deep, "cut": np.where(z > -0.1, 1.0, 0.0).astype(np.float32),
            "which": ((x > 0) * 2 + (y > 0)).astype(int), "floor": ((y < -0.7) & (np.abs(x) > 0.7)).astype(np.float32),
            "shut": 0.0, "links": 0.0, "tug": 0.0, "pull": 0.0, "way": 1.0, "buckle": 0.0, "drag": 0.0, "rip": 9.0, "ripped": 0,
            "twitch": np.zeros(4), "bend": np.zeros(4), "grow": 0.4, "beat": 0}


def render(f, rgb):
    st, c, rng = f.state, f.colour, f.cube.rng
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, x, y, z = s.ear, st["x"], st["y"], st["z"]
    beats = f.dt / s.span
    if f.discontinuity:
        st.update(shut=0.0, links=0.0, tug=0.0, rip=9.0, ripped=0, beat=0)
    alive = min(1.0, 3 * f.energy)
    # Full power counts as the robbery being on, whatever the section is called
    wreck = max(s.storm, s.drive if s.drops else 0.0)
    wreck = float(np.clip((wreck - 0.35) / 0.3, 0, 1))
    if s.drop:
        st.update(rip=0.0, ripped=0, beat=0, shut=1.0, links=float(LINKS))
    if ear.beat:
        st["beat"] += 1
        st["shut"] = min(1.0, st["shut"] + 1 / SLATS)
        if st["shut"] >= 1:
            st["links"] = min(LINKS, st["links"] + 1)
        if wreck > 0.5 and st["beat"] % 4 == 0:
            st["rip"] = 0.0
            st["ripped"] += 1
    if wreck < 0.1 and s.calm > 4 and st["ripped"]:  # a new shop, a new shutter
        st.update(ripped=0, shut=0.0, links=0.0)
    st["rip"] += beats
    if ear.kick:
        st["tug"] = 1.0
        st["way"] = -st["way"]
    st["tug"] *= np.exp(-beats / 0.9)
    st["pull"] += (st["tug"] - st["pull"]) * (1 - np.exp(-beats / 0.12))
    st["buckle"] += (h.level - st["buckle"]) * (1 - np.exp(-beats / 0.25))
    st["drag"] += beats * (0.25 + 1.6 * wreck + 0.8 * s.drive)

    # --- the shutter on its rails -------------------------------------------------
    on = (1 - wreck) * alive
    if on > 0.01:
        yank = st["pull"] * s.drive
        dent = (0.10 * st["buckle"] + 0.16 * yank) * (1 + st["way"] * x)      # one end lifts more than the other
        v = (1 - y + dent) / 2 * SLATS
        slat = hard(np.abs(v % 1 - 0.42) - 0.30, 0.10)
        lip = hard(np.abs(v % 1 - 0.68) - 0.10, 0.08)
        down = v < st["shut"] * SLATS + 0.02
        at = 1 - 1.1 * yank                                                     # the sheet leaves the front and springs back
        sheet = hard(np.abs(z - at) - 0.30 - 0.12 * yank, 0.08)
        still = st["front"] * (0.30 - 0.14 * yank)
        glow = np.maximum(sheet * (0.42 + 0.35 * s.drive * st["tug"]), still) * down * on
        rgb += c["steel"] * (slat * glow)[:, None]
        rgb += c["lip"] * (lip * glow * (0.5 + 0.7 * st["buckle"]))[:, None]
        # the chain, one link a beat, drawn tight by the bass
        k = st["chain"] - 0.35 * yank
        link = hard(np.abs(k % 1 - 0.5) - 0.36, 0.10) * (st["chain"] < st["links"])
        newest = np.exp(-np.maximum(st["links"] - st["chain"], 0) / 1.2)
        tight = 0.35 + 0.5 * st["buckle"] + 0.4 * yank
        rgb *= (1 - 0.8 * link * min(1.0, on * 2))[:, None]
        rgb += c["sodium"] * (link * on * np.minimum(1.0, tight + 0.5 * newest * (st["links"] < LINKS)))[:, None]

    # --- ripped out -------------------------------------------------------------------
    if wreck > 0.01:
        go = st["rip"]
        far = 2.6 * min(1.0, go / 3.0) ** 1.5                                    # a jerk, then it's gone in three beats
        turn = 0.35 * go * st["way"]
        kind = (0 if st["ripped"] == 0 else st["ripped"] + s.scene + s.drops) % 3
        if kind == 0:
            sheet = np.abs(z - (1.0 - far) - 0.25 * turn * x) - 0.24
            v = y * SLATS / 2
        elif kind == 1:
            sheet = np.abs(np.abs(x) - 0.15 - far * 0.55 - 0.12 * y) - 0.20
            v = y * SLATS / 2
        else:
            sheet = np.abs(y + 1.0 - far + 0.22 * turn * x) - 0.24
            v = (z + x) * SLATS / 2
        slat = 0.35 + 0.65 * hard(np.abs(v % 1 - 0.5) - 0.32, 0.10)
        fly = hard(sheet, 0.06) * slat * (go < 3.4)
        rgb += c["steel"] * (fly * wreck * 0.95)[:, None]
        # the chain goes after it, along the floor and away down both sides
        k = (np.abs(x) - z) * 3 + st["drag"]
        link = hard(np.abs(k % 1 - 0.5) - 0.28, 0.10) * (y < -0.7)
        side = hard(np.abs((y * 3 - st["drag"]) % 2 - 0.5) - 0.32, 0.10) * (z < -0.7)
        rgb += c["sodium"] * (np.maximum(link, 0.55 * side) * wreck * (0.45 + 0.45 * st["buckle"]))[:, None]
        rgb += c["sodium"] * (0.10 * st["front"] * wreck)[:, None]                # street light on what's left

    rgb *= s.light

    # --- the hero: four bent stubs of alarm light -------------------------------------
    if ear.snap or s.drop:
        st["twitch"] = rng.uniform(-1, 1, 4)
        st["bend"] = rng.choice([-0.13, 0.13], 4)
    st["twitch"] *= np.exp(-beats / 1.2)
    st["grow"] += (0.34 + 0.28 * h.level * s.drive - st["grow"]) * (1 - np.exp(-beats / 0.18))
    if wreck > 0.01:
        w = st["which"]
        long = st["grow"] + 0.16 * st["twitch"][w] + 0.10 * max(0.0, 1 - s.since / 8)
        curl = 0.13 + st["bend"][w] * np.sin(4 * st["reach"] + 2 * st["twitch"][w])
        stub = hard(st["reach"] - long, 0.05) * hard(np.abs(st["deep"] - curl) - 0.13, 0.05) * st["cut"]
        torn = np.exp(-np.square((st["reach"] - long) / 0.07)) * st["cut"]         # the bare end spits
        power = wreck * s.hero_light * alive
        rgb *= (1 - 0.85 * stub * wreck)[:, None]
        tone = np.broadcast_to(c["alarm"], (4, 3)).copy()
        if s.drops >= 2:                                                            # red and white change ends every bar
            red = (0, 3) if ear.beats // 4 % 2 else (1, 2)
            tone[list(red)] = c["siren"]
        rgb += tone[w] * (stub * power * (0.55 + 0.40 * st["buckle"]))[:, None]
        rgb += c["sodium"] * (torn * power * 0.8 * (0.4 + 0.6 * ear.crack))[:, None]
