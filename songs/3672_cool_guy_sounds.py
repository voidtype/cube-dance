"""He never looks back at the explosion. A tall black figure strolls from the back of the cube to the front, one
lazy step a bar. He's only ever a gap in the light, with the edges of his coat lined in cool teal: narrow and far
off at first, then as wide as the front face, and each step lights one front post teal from the boot up. When it's
quiet there's just him, and a tiny red light blinking on the floor, faster as the drop comes.

The drop goes off at his back: a ball of tangerine and soot swells out past the rear posts, each kick sends a hard
shell of fire out through the front, and each clap throws burning bits of car over the roof to land on the top
front edge. The bass is the hero: it licks flames up whichever post he isn't standing on and lights his coat. He
carries on at exactly the same pace. Every eight bars it changes: one blast, two blasts from the rear corners,
him lit up solid teal with the fire dying round him, then car parts raining down the front posts."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Cool Guy Sounds", "artist": "Lenny Kiser", "bpm": 125.0, "seconds": 436}
SWATCHES = {"tangerine": "#ff6a0a", "soot": "#6e1500", "spark": "#ffd873", "teal": "#12d6c4", "blink": "#ff0a1e"}


def setup(cube):
    x, y, z = np.array(cube.xyz, np.float32).T
    rng = cube.rng
    g = Place(cube)
    lump = np.zeros(cube.n, np.float32)               # soot, in big soft lumps
    for _ in range(7):
        a, b, d = rng.uniform(-3.2, 3.2, 3)
        lump += np.sin(a * x + b * y + d * z + rng.uniform(0, 6.3))
    front = z > 0.95
    side = np.abs(x) > 0.95
    # Metres along the way a bit of car flies: over the roof from the back, then in along the top front edge
    roof = np.where(front & ~side, 2.6 + 1.3 - np.abs(x), z + 1.3)
    blast = lambda *at: np.sqrt(np.square(x - at[0]) + np.square(y - at[1]) + np.square(z - at[2])).astype(np.float32)
    left, right = blast(-1.3, -0.5, -1.4), blast(1.3, -0.5, -1.4)
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": g, "x": x, "y": y, "z": z, "lump": lump / 7,
            "one": blast(0.0, -0.5, -1.5), "two": np.minimum(left, right) * 1.12,
            "rail": ~side, "post": front & side, "floor": y < -0.95, "top": y > 0.95, "left": x < 0,
            "roof": roof.astype(np.float32), "far": (0.72 + 0.28 * (z + 1.3) / 2.6).astype(np.float32),
            "tooth": (0.10 * np.sin(23 * z + 5 * x) + 0.08 * np.sin(41 * x - 9 * z)).astype(np.float32),
            "near": np.where(front, 1.0, 0.6).astype(np.float32),
            "bars": 0, "step": 1.0, "beat": 0, "wait": 0.0, "wide": 0.3, "tall": 0.6, "sway": 0.0, "clock": 0.0,
            "loud": 0.0, "power": 0.0, "on": False, "shells": [], "bits": [], "claps": 0, "boom": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, float(f.dt / s.span)
    thump, level = float(ear.thump), float(h.level)
    if f.discontinuity:
        st["shells"].clear(), st["bits"].clear()
        st.update(on=False, power=0.0, boom=0.0)
    alive = float(min(1.0, 4 * f.energy))
    x, y, near = st["x"], st["y"], st["near"]
    st["clock"] += beats

    # The fire burns whenever the drums are at full weight, chorus or not
    strength = 1.0
    if f.audio.wave is not None and len(f.audio.wave):
        now = float(np.sqrt(np.square(np.asarray(f.audio.wave).mean(axis=1)).mean()))
        st["loud"] += (now - st["loud"]) * float(1 - np.exp(-beats / 0.7))
        strength = st["loud"] / max(0.9 * h.loudest, 0.25 * float(np.exp(-s.opened / 300)))
    st["on"] = s.drive > (0.4 if st["on"] else 0.6) and strength > (0.45 if st["on"] else 0.62) or s.since < 8
    want = float(st["on"]) * (0.5 + 0.5 * float(np.clip((strength - 0.6) / 0.25, 0, 1)))
    if s.since < 8:
        want = 1.0
    st["power"] += (want - st["power"]) * float(1 - np.exp(-beats / (0.1 if want > st["power"] else 1.0)))
    power = st["power"] * float(s.light)
    scene = s.scene % 4 if s.drops else (s.opened // 32) % 2

    # --- his stroll: one step a bar, whatever goes off behind him ---------------------------------------------
    st["wait"] += beats
    if ear.beat or st["wait"] > 1.6:
        st["wait"] = 0.0
        st["beat"] += 1
        if st["beat"] % 4 == 0:
            st["bars"] += 1
            st["step"] = 0.0
    st["step"] += beats
    close = (st["bars"] % 8) / 7.0
    slow = float(1 - np.exp(-beats / 0.45))
    st["wide"] += (0.24 + 0.80 * close - st["wide"]) * slow
    st["tall"] += (0.55 + 2.2 * close - st["tall"]) * slow
    foot = 1 if st["bars"] % 2 else -1
    st["sway"] += (0.13 * foot - st["sway"]) * slow
    gap = np.abs(x - st["sway"]) - st["wide"] * st["far"]
    him = (gap < 0) & st["rail"] & (st["floor"] | (st["tall"] > 1.5))     # his head only reaches the top close up
    coat = np.clip(1.5 - np.abs(gap) / 0.085, 0, 1) * st["rail"]
    stand = st["post"] & (x * foot > 0)                                      # the post he has his weight on

    # --- the explosion -------------------------------------------------------------------------------------------
    if s.drop:
        st["boom"] = 1.0
        st["shells"] = [[0.0, 1.6], [-0.5, 1.2]]
    elif ear.beat and st["on"]:
        st["shells"] = st["shells"][-3:] + [[0.0, 1.0]]
    st["boom"] *= float(np.exp(-beats / 3.0))
    if power > 0.01:
        far = st["two"] if scene == 1 else st["one"]
        size = (1.15 if scene == 2 else 1.75) + 0.40 * thump + 1.7 * st["boom"]
        soot = np.sin(5.5 * st["lump"] + 1.1 * st["clock"] - 2.2 * far)
        body = np.clip((size - far) * 9, 0, 1) * np.clip(0.35 + 1.6 * soot, 0, 1)
        heat = np.clip(1.15 - far / size, 0, 1)
        rgb += c["soot"] * (body * power * alive * 0.75)[:, None]
        rgb += c["tangerine"] * (body * (0.25 + heat) * power * alive * (0.55 + 0.45 * thump))[:, None]
        for shell in st["shells"]:
            shell[0] += beats
            if shell[0] <= 0:
                continue
            skin = np.clip((0.17 * shell[1] - np.abs(far - 0.5 - 2.7 * shell[0])) * 16, 0, 1)
            fade = min(1.0, max(0.0, 1.7 - shell[0])) * min(1.3, shell[1])
            rgb += (c["tangerine"] + c["spark"] * 0.25) * (skin * fade * power * alive)[:, None]
        # The bass licks up the post he isn't on
        lick = -1.35 + (0.35 + 2.1 * level) * (0.6 if scene == 2 else 1.0) + st["tooth"]
        flame = np.clip((lick - y) * 10, 0, 1) * (st["post"] & ~stand)
        hot = np.clip(1 - (lick - y) / 0.35, 0, 1)
        rgb += (c["tangerine"] * (flame * 0.9 * power * alive)[:, None]
                + c["spark"] * (flame * hot * 0.7 * power * alive)[:, None])
    st["shells"] = [v for v in st["shells"] if v[0] < 1.7]

    # --- him, a gap in all of it ------------------------------------------------------------------------------------
    rgb *= (1 - 0.98 * him)[:, None]
    rgb *= (1 - 0.95 * stand)[:, None]
    cool = alive * float(s.hero_light)
    glint = float(np.exp(-st["step"] / 1.2))
    rgb += c["teal"] * (coat * near * cool * (0.55 + 0.30 * level + 0.35 * glint))[:, None]
    leg = np.clip((st["tall"] + 0.10 * thump - (y + 1.35)) * 12, 0, 1) * stand
    rgb += c["teal"] * (leg * cool * (0.38 + 0.30 * level + 0.40 * glint))[:, None]
    if scene == 2 and power > 0.01:
        rgb += c["teal"] * (him * near * power * alive * (0.35 + 0.6 * level))[:, None]
    # He stops to straighten a cuff: a white glint halfway up the post
    if st["bars"] % 8 == 5:
        cuff = np.clip(1.6 - np.abs(y + 0.15) / 0.07, 0, 1) * stand
        rgb += c["spark"] * (cuff * glint * cool)[:, None]

    # --- bits of car ---------------------------------------------------------------------------------------------------
    if ear.snap and st["on"]:
        st["claps"] += 1
        way = 1 if st["claps"] % 2 else -1
        st["bits"] = st["bits"][-5:] + [[0.0, way, scene == 3]]
        if scene in (1, 3) or s.drops > 2:
            st["bits"].append([-0.25, -way, scene == 3])
    for bit in st["bits"]:
        bit[0] += beats
        on = (x * bit[1] > 0)
        if bit[2]:                       # raining down the front posts
            lump = np.abs(y - (1.45 - 2.4 * max(0.0, bit[0]) ** 1.6)) < 0.17
            lump = lump & st["post"] & on
        else:
            lump = (np.abs(st["roof"] - 3.0 * bit[0]) < 0.19) & st["top"] & on
        rgb[lump] = (c["spark"] * 0.85 + c["tangerine"] * 0.15) * (power * alive)
    st["bits"] = [b for b in st["bits"] if b[0] < 1.35]

    # --- the tiny red light -----------------------------------------------------------------------------------------------
    calm = (1 - st["power"]) * alive
    if calm > 0.02:
        rate = 2.0 if s.togo < 8 else 1.0 if s.togo < 24 else 0.5
        blink = float((st["clock"] * rate) % 1.0 < 0.35)
        spot = np.clip(1.6 - np.abs(x) / 0.10, 0, 1) * (st["floor"] & st["rail"])
        rgb += c["blink"] * (spot * blink * calm * near)[:, None]
        rgb += c["blink"] * ((st["floor"] & ~st["rail"] & ~stand) * blink * calm * 0.22 * near)[:, None]
