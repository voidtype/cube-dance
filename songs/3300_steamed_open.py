"""Steaming open somebody else's letter. A sealed pink envelope lies across the roof with its flap hanging down the
front. From a spout in one bottom front corner, curls of warm pearl steam climb the post and creep along the floor,
and every word that's sung is a puff that goes both ways round the front and meets itself in the far top corner. The
flap goes limp, lifts a finger's width and sticks again; drops of damp gather along its edge, let go and run.

When the beat comes in the gum gives. The flap flies up, and a sheet of raspberry light slides out and falls, swaying
the way paper does, while lines of handwriting run down the posts in the heat and the ink pools on the floor with the
bass. Kicks pat the envelope on the roof, snares stamp a postmark on one front corner after another. Every eight
bars the letter moves another way: falling, unfolding from the middle, slid across from side to side, two pages at
once. The longer it's been read, the hotter the ink gets.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "8568137_Sweat_(Bixel Boys Remix)", "artist": "", "bpm": 123.0, "seconds": 418}
SWATCHES = {"envelope": "#ff5f9e", "raspberry": "#e0003c", "ink": "#ff1f6a", "hot": "#ff4a12", "pearl": "#ffe4d2",
            "stamp": "#fff3d8"}


def setup(cube):
    at = Place(cube)
    x, y, z = at.x.astype(np.float32), at.y.astype(np.float32), at.z.astype(np.float32)
    deep = (1 - z) / 2  # 0 at the crowd's side
    # How far steam has gone from each of the two front bottom corners, in edges
    paths = [(np.abs(x - side) / 2 + (y + 1) / 2 + 1.5 * deep).astype(np.float32) for side in (-1, 1)]
    upright = at.post | (at.corner & (np.abs(y) > 0.7))
    return {"hero": Hero("voice", 250, 1400), "score": Score(), "x": x, "y": y, "z": z,
            "shade": (1 - 0.62 * np.clip(deep * 1.1, 0, 1)).astype(np.float32), "near": (z > -0.6).astype(np.float32), "front": (z > 0.75).astype(np.float32),
            "paths": paths, "wisp": (0.20 * np.sin(9 * x + 5 * z + 3 * y) + 0.16 * at.lane).astype(np.float32),
            "lane": (at.lane * 991).astype(int), "upright": upright.astype(np.float32),
            "dice": cube.rng.random(997).astype(np.float32), "roof": (y > 0.86).astype(np.float32),
            "marks": [(at.gaps[:, i] < 0.30).astype(np.float32) for i in (1, 7, 5, 3)],
            "puffs": [], "steam": 0.0, "flap": 0.25, "loud": 0.0, "top": 1e-3, "usual": 0.0, "heard": 0.0, "waited": 0.0, "count": 0, "part": 0.0, "since": 9.0,
            "stamp": 0.0, "which": 0, "pat": 0.0, "run": 0.0, "pool": 0.0, "open": 0.0, "burst": 9.0, "read": 0.0,
            "drip": 0.0, "shut": True}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["puffs"].clear()
        st.update(loud=0.0, usual=0.0, heard=0.0, waited=0.0, open=0.0, burst=9.0, read=0.0, shut=True)

    def ease(name, to, up, down=None):  # times in beats
        st[name] += (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up)))

    wave = f.audio.wave
    now = 0.2 * f.energy
    if wave is not None and len(wave) >= 32:  # the weight: what's left when the treble is averaged away
        total = np.cumsum(np.asarray(wave, np.float64).mean(axis=1))
        n = len(total) // 16
        now = float(np.sqrt(np.square((total[n:] - total[:-n]) / n).mean()))
    ease("loud", now, 0.8, 1.2)
    ease("usual", st["loud"], 16.0)
    st["heard"] += beats * (f.energy > 0.1)
    st["top"] = max(st["loud"], st["top"] * np.exp(-beats / 600), 1e-3)
    power = float(min(1.0, st["loud"] / (0.8 * st["top"])))
    alive = float(min(1.0, 3 * f.energy))
    busy = float(max(s.drive, s.storm)) * (0.35 + 0.65 * power)
    st["waited"] = st["waited"] + beats if busy > 0.45 else 0.0
    x, y, shade = st["x"], st["y"], st["shade"]

    # --- the beat ----------------------------------------------------------------
    st["since"] += beats
    st["burst"] += beats
    st["part"] = min(1.0, st["part"] + beats)
    st["pat"] *= np.exp(-beats / 0.35)
    st["stamp"] *= np.exp(-beats / 0.40)
    if ear.beat or ear.kick and st["since"] > 0.6:
        st["since"] = st["part"] = 0.0
        st["count"] += 1
        st["pat"] = 1.0
    if ear.snap:
        st["stamp"] = 1.0
        st["which"] += 1
    if s.drop or st["shut"] and ear.beat and (
            st["heard"] > 24 and busy > 0.5 and st["loud"] > 1.45 * st["usual"] or st["waited"] > (16 if st["read"] else 64)):  # the gum gives
        st["burst"], st["shut"], st["count"] = 0.0, False, 0
    if busy < 0.45 and st["burst"] > 8 and not st["shut"]:
        st["shut"], st["waited"] = True, 0.0
    ease("open", float(not st["shut"]), 0.15, 1.5)
    opened = float(st["open"])
    st["read"] += beats * (busy > 0.6) * (opened > 0.5)
    heat = min(1.0, st["read"] / 280)
    ink = c["raspberry"] + (c["hot"] - c["raspberry"]) * (0.65 * heat)
    pen = c["ink"] + (c["hot"] - c["ink"]) * (0.5 * heat)

    # --- the envelope -----------------------------------------------------------
    sealed = 1 - opened
    limp = float(0.10 * np.sin(0.8 * f.t / s.span) * h.held + 0.16 * h.level)
    edge = 0.30 + limp + 1.2 * opened
    flap = np.clip((y - edge) * 25, 0, 1) * st["front"]
    lying = st["roof"] * float(sealed * (0.05 + 0.4 * busy * st["pat"]) + busy * opened * st["pat"]) * (0.25 + 0.75 * st["front"])
    rgb += c["envelope"] * (np.maximum(flap * 0.55 * sealed, lying) * shade * alive)[:, None]
    if sealed > 0.03:
        lip = np.clip(1.5 - np.abs(y - edge) / 0.05, 0, 1) * st["front"]
        rgb += c["pearl"] * (lip * sealed * alive * 0.9)[:, None]
        # damp: every strip has its own drop, that lets go and runs
        st["drip"] += beats / 6
        fall = (st["drip"] + st["dice"][st["lane"]]) % 1.0
        spot = edge - 0.06 - np.clip(fall - 0.35, 0, 1) ** 2 * 4.2
        drop = np.clip(1.5 - np.abs(y - spot) / 0.07, 0, 1) * st["upright"]
        rgb += c["ink"] * (drop * sealed * alive * shade)[:, None]

    # --- the letter ----------------------------------------------------------------
    if opened > 0.03:
        scene = s.scene % 4
        bar = (st["count"] % 4 + st["part"]) / 4
        two = (st["count"] % 2 + st["part"]) / 2
        if scene == 1:  # unfolds from the middle
            page = np.abs(np.abs(y) - 1.25 * two) - 0.20
        elif scene == 2:  # slid across the table, there and back
            there = 2 * bar if bar < 0.5 else 2 - 2 * bar
            page = np.abs(x + 0.25 * y - 1.25 + 2.5 * there) - 0.26
        else:
            sway = 0.42 * np.sin(2 * np.pi * bar)
            page = np.abs(y + sway * x - 1.35 + 2.7 * bar) - 0.24
            if scene == 3:  # and a second page after it, swaying the other way
                late = (bar + 0.5) % 1
                page = np.minimum(page, np.abs(y - sway * x - 1.35 + 2.7 * late) - 0.18)
        paper = np.clip(0.5 - page * 14, 0, 1)
        fold = np.clip(1.5 - np.abs(page) / 0.045, 0, 1)
        strong = float(opened * busy * alive)
        rgb += ink * (paper * strong * (0.75 + 0.25 * st["pat"]) * shade)[:, None]
        rgb += c["envelope"] * (fold * strong * shade * 0.7)[:, None]
        # Handwriting: words of different lengths, a line at a time, down every post
        st["run"] += beats * (0.16 + 0.42 * (st["part"] < 0.45))
        place = (y + 1.4 + st["run"]) / 0.17
        line = np.floor(place)
        word = (st["dice"][(line.astype(int) * 31 + st["lane"] * 57) % 997] > 0.58) * ((place - line) < 0.84)
        words = word * st["upright"] * st["near"] * (1 - paper) * (0.45 + 0.55 * ear.voice) * strong * shade
        rgb += pen * words[:, None]
        # The ink pools
        ease("pool", ear.rumble * busy, 0.08, 0.4)
        pool = np.clip((-1.02 + 0.30 * st["pool"] + 0.05 * np.sin(5 * x + 3 * f.t / s.span) - y) * 14, 0, 1)
        rgb += ink * (pool * st["near"] * strong * shade * 0.75)[:, None]
        rgb += c["stamp"] * (st["marks"][st["which"] % 4] * st["stamp"] * strong * 0.95)[:, None]
        if st["burst"] < 3:  # the flap flies up, and light falls out
            front = 1.1 - 2.4 * st["burst"] / 1.6
            fresh = np.clip((y - front) * 9, 0, 1) * (1 - st["burst"] / 3)
            rgb += c["envelope"] * (fresh * shade * alive)[:, None]

    rgb *= float((1 - 0.25 * h.shine) * s.light)

    # --- the voice is the steam -------------------------------------------------------------
    way = st["paths"][s.scene // 2 % 2]
    st["steam"] += beats * (0.22 + 0.20 * h.level)
    gone = way + st["wisp"]
    curl = np.sin(2 * np.pi * (gone * 2.1 - st["steam"]) + 2.0 * np.sin(5 * way - 1.4 * st["steam"]))
    thick = np.clip(curl * 6 - 3.6, 0, 1) * (way < 2.3) * np.clip(1.25 - way / (1.5 + 0.9 * h.held), 0, 1)
    rgb += c["pearl"] * (thick * alive * s.hero_light * float((0.20 + 0.45 * h.level) * (1 - opened)))[:, None]
    if h.note:
        st["puffs"] = (st["puffs"][-1:] if not st["puffs"] or st["puffs"][-1][0] > 0.6 else st["puffs"][:-1][-1:]) + [[0.0, 0.07 + 0.07 * float(h.pitch)]]
    for puff in st["puffs"]:
        puff[0] += beats
        size = puff[1] + 0.05 * puff[0]
        if puff[0] > 2.4:
            continue
        glow = np.clip(1.5 - np.abs(way - 0.95 * puff[0]) / size, 0, 1) * st["front"] * max(0.0, 1 - puff[0] / 2.4)
        rgb += c["pearl"] * (glow * alive * s.hero_light * (0.95 - 0.25 * opened))[:, None]
    spout = np.clip(1.4 - way / 0.12, 0, 1)
    rgb += c["pearl"] * (spout * alive * s.hero_light * (0.25 + 0.75 * h.level))[:, None]
    np.clip(rgb, 0, 1.2, out=rgb)
