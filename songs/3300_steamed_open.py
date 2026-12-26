"""Steaming open somebody else's letter. The front is dark but for the pink edge of a sealed flap along the top rail and
one thin wisp of pearl steam climbing the left-hand post. Every word that's sung is a puff up that post, and the flap
goes limp, lifts a finger's width and sticks again. Just before it gives, even that goes nearly out.

When the bass lands the gum gives. The flap flies up, and raspberry light floods down the front: whole pages of it
falling in big blocks, while lines of handwriting run down the posts in the heat and the ink pools on the floor with the
bass. Kicks pat the envelope on the roof, snares stamp a pink postmark on one front corner after another. Every eight
bars the letter moves another way: falling, unfolding from the middle, slid across from side to side, two pages at
once. The longer it's been read, the hotter the ink gets. The bass going seals it, and the bass coming back opens it.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "8568137_Sweat_(Bixel Boys Remix)", "artist": "", "bpm": 123.0, "seconds": 418}
SWATCHES = {"envelope": "#ff5f9e", "raspberry": "#e0003c", "ink": "#ff1f6a", "hot": "#ff4a12", "pearl": "#ffe4d2",
            "stamp": "#ff8ab8"}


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
            "puffs": [], "steam": 0.0, "flap": 0.25, "loud": 0.0, "top": 1e-3, "count": 0, "part": 0.0, "since": 9.0,
            "stamp": 0.0, "which": 0, "pat": 0.0, "run": 0.0, "pool": 0.0, "open": 0.0, "burst": 9.0, "read": 0.0,
            "shut": True,
            "lo": 0.0, "mass": 0.0, "most": 0.45, "low": 0.0, "all": 0.0, "lately": 0.0, "hush": 0.0,
            "wick": ((x < -0.9) & (z > 0.9)).astype(np.float32)}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["puffs"].clear()
        st.update(loud=0.0, open=0.0, lo=0.0, mass=0.0, low=0.0, all=0.0, lately=0.0, hush=0.0, burst=9.0, read=0.0, shut=True)

    def ease(name, to, up, down=None):  # times in beats
        st[name] += (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up)))

    wave = f.audio.wave
    now = 0.2 * f.energy
    if wave is not None and len(wave) >= 32:  # the weight: what's left when the treble is averaged away
        total = np.cumsum(np.asarray(wave, np.float64).mean(axis=1))
        n = len(total) // 16
        now = float(np.sqrt(np.square((total[n:] - total[:-n]) / n).mean()))
    loud = float(np.sqrt(np.square(np.asarray(wave)).mean())) if wave is not None and len(wave) else now
    ease("loud", now, 0.8, 1.2)
    # The same, quick to rise, against the heaviest heard: 1 is the bass at full weight
    st["lo"] += (now - st["lo"]) * (1 - np.exp(-dt / (0.05 if now > st["lo"] else 0.25)))
    st["mass"] += (st["lo"] - st["mass"]) * (1 - np.exp(-dt))
    st["most"] = max(0.45, st["mass"], st["most"] * np.exp(-dt / 300))
    weight = st["lo"] / st["most"]
    st["low"] = st["low"] + beats if weight < 0.3 else 0.0
    # The song holding its breath: much quieter than it has been lately
    ease("all", loud, 0.6)
    ease("lately", loud, 8.0)
    ease("hush", float(np.clip((0.75 - st["all"] / max(st["lately"], 1e-3)) / 0.2, 0, 1)), 0.5, 1.0)
    st["top"] = max(st["loud"], st["top"] * np.exp(-beats / 600), 1e-3)
    power = float(min(1.0, st["loud"] / (0.8 * st["top"])))
    alive = float(min(1.0, 3 * f.energy))
    busy = float(max(s.drive, s.storm)) * (0.35 + 0.65 * power)
    busy = max(busy, min(1.0, weight), 1.0 if st["burst"] < 8 else 0.0) if not st["shut"] else busy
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
    if st["shut"] and weight > 0.55:  # the bass lands and the gum gives, every time
        st["burst"], st["shut"], st["count"], st["since"], st["part"] = 0.0, False, 0, 0.0, 0.0
        busy = 1.0
    if st["low"] > 1.5 and not st["shut"]:
        st["shut"] = True
    ease("open", float(not st["shut"]), 0.08, 0.5)
    opened = float(st["open"])
    st["read"] += beats * (busy > 0.6) * (opened > 0.5)
    heat = min(1.0, st["read"] / 280)
    ink = c["raspberry"] + (c["hot"] - c["raspberry"]) * (0.65 * heat)
    pen = c["ink"] + (c["hot"] - c["ink"]) * (0.5 * heat)

    # --- the envelope -----------------------------------------------------------
    sealed = 1 - opened
    limp = float(0.5 + 0.5 * np.sin(0.8 * f.t / s.span)) * float(h.held) + float(h.level)
    dark = alive * sealed * float(1 - 0.85 * st["hush"])
    rail = st["front"] * (y > 0.92)
    # Its lower edge always, and the upper one as it lifts
    flap = rail * np.where(y > 0.97, 0.10 + 0.30 * min(1.0, limp), 0.62)
    lying = st["roof"] * float(busy * opened * st["pat"]) * (0.25 + 0.75 * st["front"])
    rgb += c["envelope"] * (np.maximum(flap * dark, lying * 0.8 * alive) * shade)[:, None]

    # --- the letter ----------------------------------------------------------------
    if opened > 0.03:
        scene = s.scene % 4
        bar = (st["count"] % 4 + st["part"]) / 4
        two = (st["count"] % 2 + st["part"]) / 2
        if scene == 1:  # unfolds from the middle
            page = np.abs(np.abs(y) - 1.25 * two) - 0.32
        elif scene == 2:  # slid across the table, there and back
            there = 2 * bar if bar < 0.5 else 2 - 2 * bar
            page = np.abs(x + 0.25 * y - 1.25 + 2.5 * there) - 0.42
        else:
            sway = 0.42 * np.sin(2 * np.pi * bar)
            page = np.abs(y + sway * x - 1.35 + 2.7 * bar) - 0.40
            if scene == 3:  # and a second page after it, swaying the other way
                late = (bar + 0.5) % 1
                page = np.minimum(page, np.abs(y - sway * x - 1.35 + 2.7 * late) - 0.30)
        paper = np.clip(0.5 - page * 14, 0, 1)
        fold = np.clip(1.5 - np.abs(page) / 0.045, 0, 1)
        strong = float(opened * busy * alive)
        rgb += 1.15 * ink * (paper * strong * (0.85 + 0.15 * st["pat"]) * shade)[:, None]
        rgb += c["envelope"] * (fold * strong * shade * 0.4)[:, None]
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
        if st["burst"] < 7:  # the flap flies up, and the light floods down the front behind it
            edge = 1.1 - 2.4 * st["burst"] / 0.8
            flood = np.clip((y - edge) * 9, 0, 1) * st["front"] * min(1.0, (7 - st["burst"]) / 4) * float(opened * alive)
            block = 0.62 + 0.38 * (((y + x) / 0.7 + 1.0 * st["count"]) % 2 < 1.2)  # big pages, a step further each beat
            rgb *= (1 - flood)[:, None]
            rgb += ink * (flood * block)[:, None]
            tip = np.clip(1.5 - np.abs(y - edge) / 0.12, 0, 1) * st["front"]
            rgb += c["envelope"] * (tip * alive * 0.8)[:, None]

    rgb *= float((1 - 0.25 * h.shine) * s.light)

    # --- the voice is the steam -------------------------------------------------------------
    # One wisp, up the left-hand front post. Once the letter's open only the sung words show, in pink
    way = st["paths"][0]
    steam = c["pearl"] + (c["envelope"] - c["pearl"]) * opened
    puffed = s.hero_light * alive * (1 - 0.85 * st["hush"] * sealed)
    st["steam"] += beats * (0.22 + 0.20 * h.level)
    gone = way + 0.5 * st["wisp"]
    if sealed > 0.03:
        curl = np.sin(2 * np.pi * (gone * 2.1 - st["steam"]) + 2.0 * np.sin(5 * way - 1.4 * st["steam"]))
        thick = np.clip(curl * 6 - 3.6, 0, 1) * st["wick"] * np.clip(1.15 - way, 0, 1)
        rgb += c["pearl"] * (thick * float(puffed * (0.35 + 0.45 * h.level) * sealed))[:, None]
    if h.note:
        st["puffs"] = (st["puffs"][-1:] if not st["puffs"] or st["puffs"][-1][0] > 0.6 else st["puffs"][:-1][-1:]) + [[0.0, 0.07 + 0.07 * float(h.pitch)]]
    where = st["wick"] * sealed + st["front"] * opened
    for puff in st["puffs"]:
        puff[0] += beats
        size = puff[1] + 0.05 * puff[0]
        if puff[0] > 2.4:
            continue
        glow = np.clip(1.5 - np.abs(way - 0.95 * puff[0]) / size, 0, 1) * where * max(0.0, 1 - puff[0] / 2.4)
        rgb += steam * (glow * float(puffed * (0.85 - 0.25 * opened)))[:, None]
    if opened > 0.03:  # inks pile up towards white, so hold them to raspberry
        np.minimum(rgb[:, 1], rgb[:, 0] * (0.24 + 0.7 * sealed), out=rgb[:, 1])
        np.minimum(rgb[:, 2], rgb[:, 0] * (0.40 + 0.6 * sealed), out=rgb[:, 2])
    np.clip(rgb, 0, 1.2, out=rgb)
