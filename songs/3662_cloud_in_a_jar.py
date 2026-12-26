"""Making a cloud in a jar. The frame is cold empty glass with thin air inside, drawn as loose grey bands.
Every kick knocks a steel plunger one notch further in, so the bands crowd together and heat up from grey to
copper, and on the last notch the valve lets go. The jar is squeezed from the top, then from the side, then
from both ends at once. Each stab is a finger rubbed on the glass, a cold arc on the front pane.

Before the drop all the air is one thin hot line on the floor. The drop is the stopper: steel rings bang out
through the roof, the copper goes cold and a fat pearl cloud is simply there, heaving with the kick, each stab
lighting one opal lobe of it from inside. Then he pumps again, it thins to nothing, and bangs back. The next
drop makes the cloud hang from the lid and pour down the glass instead.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Cloud Generator", "artist": "Kink", "bpm": 125, "seconds": 430}
SWATCHES = {"steel": "#e4efff", "air": "#66727f", "copper": "#ff5a14", "pearl": "#ffeadb", "shade": "#5f6fa8",
            "glass": "#58b4ff", "rose": "#ff9fb4", "mint": "#a4ffd9"}
TAU = 2 * np.pi


def setup(cube):
    g = Place(cube)
    rng = cube.rng
    ways = rng.normal(size=(6, 3))
    ways *= (np.array([2.0, 2.4, 3.0, 3.9, 4.8, 6.0]) / np.linalg.norm(ways, axis=1))[:, None]
    p = np.stack((g.x, g.y, g.z), 1)
    front = np.clip((g.z - 0.72) * 6, 0, 1)
    pane = np.arctan2(g.y, g.x) / TAU % 1.0  # once round the front pane
    return {"hero": Hero("stab"), "score": Score(), "at": g, "p": p.astype(np.float32),
            "waves": (p @ ways.T).astype(np.float32), "front": front, "pane": pane,
            "floor": np.sqrt(g.x**2 + (g.y + 1) ** 2 + (g.z - 1) ** 2),
            "roll": 0.0, "thump": 0.0, "snap": 0.0, "wall": 1.0, "bang": 9.0, "cloud": 0.0, "count": 0,
            "arcs": [], "lobes": [], "hop": 0.0, "puff": 9.0,
            "lane": g.lane.astype(np.float32),
            "duty": np.where(g.z > 0, 0.38, 0.12).astype(np.float32),  # the crowd is at the front
            "bias": np.where(g.z > 0, 0.30, -0.15).astype(np.float32), "rim": front * (g.y > 0.72), "pump": g.post & (g.z > 0) & (g.x > 0)}


def paint(rgb, colour, mask):
    rgb += np.multiply.outer(np.asarray(mask, np.float32), colour)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    g, h = st["at"], st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["arcs"].clear(), st["lobes"].clear()
        st.update(cloud=0.0, bang=9.0, puff=9.0, count=0, wall=1.0)
    alive = float(min(1.0, 3 * f.energy))
    drive = float(s.drive)

    # --- the pump: one notch a kick ---------------------------------------------------
    st["thump"] = float(st["thump"] * np.exp(-beats / 0.32))
    st["snap"] = float(st["snap"] * np.exp(-beats / 0.25))
    if ear.snap:
        st["snap"] = 1.0
    if s.drop:
        st["count"], st["bang"], st["cloud"], st["thump"] = 0, 0.0, 1.0, 1.0
    elif ear.beat:
        st["count"] += 1
        st["thump"] = 1.0 if drive > 0.4 else 0.35
        if st["count"] % 32 == 0 and s.storm > 0.6 and drive > 0.4:
            st["bang"] = 0.0  # the stopper goes again
        elif st["count"] % 16 == 0 and s.storm <= 0.6:
            st["puff"] = 0.0  # only the valve
    st["bang"] += beats
    st["puff"] += beats
    n, thump = st["count"], st["thump"]
    stormy = s.storm > 0.6
    pumping = not stormy or n % 32 >= 24
    want = 0.0 if pumping else 1.0
    st["cloud"] += (want - st["cloud"]) * (1 - np.exp(-beats / (0.25 if want else 2.2)))
    cloud = st["cloud"] = float(st["cloud"])
    notch = (n % 32 - 23) / 8 if stormy else (n % 16 + 1) / 16
    if not pumping:
        notch = 0.0
    if s.togo < 12:
        notch = max(notch, 1 - s.togo / 14)
    gap = 1 - 0.9 * np.clip(notch, 0, 1)
    st["wall"] += (gap - st["wall"]) * (1 - np.exp(-beats / (0.07 if gap < st["wall"] else 0.4)))
    half = st["wall"] = float(st["wall"])
    squeeze = float(np.clip((1 - half) / 0.9, 0, 1))

    st["roll"] += beats * (0.10 + 0.12 * drive)
    roll = st["roll"] = float(st["roll"])

    steel, glass = np.zeros((2, g.n), np.float32)

    # --- the air, bands that crowd together and heat up ---------------------------------
    air = 1 - cloud
    if air > 0.02:
        way = 0 if s.togo < 16 or stormy else (n // 32) % 4
        along = g.x if way in (1, 3) else g.y
        lo, hi = (-1.03, -1.03 + 2.06 * half) if way < 2 else (-1.03 * half, 1.03 * half)
        u = (along - float(lo)) / float(hi - lo)
        held = (u > 0) & (u < 1)
        band = (u * 6 + 0.55 * st["lane"] + 0.25 * np.sin(st["waves"][:, 0] + roll * 3)) % 1.0
        bands = held * np.clip((st["duty"] + 0.35 * squeeze - np.abs(band - 0.5) * 2) * 8, 0, 1)
        hot = c["air"] * 0.55 + (c["copper"] - c["air"] * 0.55) * min(1.0, squeeze * 1.5)
        paint(rgb, hot, bands * (air * alive * (0.50 + 0.35 * squeeze + 0.25 * thump * drive)))
        # the plunger, steel, ringing as it's struck
        wide = 0.05 + 0.05 * thump
        lo, hi = float(lo), float(hi)
        ring = np.abs(along - hi) < wide
        if way >= 2:
            ring |= np.abs(along - lo) < wide
        steel += ring * (air * alive * (0.55 + 0.6 * thump))
        # the pump handle on a front post, the other front post answers the snare
        if drive > 0.3 and s.togo > 4:
            stroke = 0.75 - 1.1 * thump
            steel += (st["pump"] & (np.abs(g.y - stroke) < 0.16)) * (air * drive)
            glass += (~held * st["rim"]) * (st["snap"] * air * drive * 0.7)
    if st["puff"] < 1.5:  # the valve: a cold breath up the glass
        lip = -1 + 1.8 * st["puff"]
        glass += (np.abs(g.y - lip) < 0.14) * ((1 - st["puff"] / 1.5) * alive * 0.8)

    # --- the cloud ----------------------------------------------------------------------
    if cloud > 0.02:
        w = st["waves"]
        lump = (np.sin(w[:, 0] + 2.1 * roll) + np.sin(w[:, 1] - 1.7 * roll) + 0.8 * np.sin(w[:, 2] + 2.6 * roll)
                + 0.9 * np.sin(w[:, 4] - 3.1 * roll)) / 2.0
        hang = s.drops % 2 == 0 and s.drops > 0
        y = -g.y if hang else g.y
        depth = 0.42 + 0.34 * lump + 0.22 * thump - y  # how far below its top
        if hang:  # poured from the lid in long curls
            depth = 0.25 + 0.55 * np.sin(w[:, 1] * 1.4 + 1.5 * roll) + 0.3 * lump + 0.2 * thump - y
        grown = np.clip((st["bang"] * 5.0 - st["floor"]) * 3, 0, 1)
        thick = np.clip((lump + st["bias"] - 0.9 * (1 - cloud)) * 5, 0, 1) * np.clip(depth * 7, 0, 1) * grown
        crest = np.exp(-np.square((depth - 0.10) / 0.11)) * grown
        lightness = np.clip(0.15 + 0.75 * lump + 0.6 * crest, 0, 1)[:, None]
        body = c["shade"] * 0.6 + (c["pearl"] - c["shade"] * 0.6) * lightness
        rgb += body * (np.maximum(thick * (0.66 + 0.24 * thump), crest * 0.8) * min(1.0, cloud * 1.3) * alive)[:, None]
        # the snare is a flicker deep inside, low on the front
        glass += thick * st["front"] * (np.abs(g.x) < 0.75) * (st["snap"] * cloud * 0.6)
    if st["bang"] < 2.2:  # the stopper, and the ring it drags behind it
        b = st["bang"]
        for lag, power in ((0.0, 1.0), (0.35, 0.7), (0.7, 0.45)):
            up = -1.1 + 2.6 * (b - lag)
            steel += (np.abs(g.y - up) < 0.10) * ((b > lag) * power * alive)

    paint(rgb, c["steel"], steel)
    paint(rgb, c["glass"], glass)
    rgb *= s.light

    # --- the stabs: a finger on the glass, or a lobe lit from inside -----------------------
    if h.note:
        st["hop"] = (st["hop"] + 0.382) % 1.0
        a = TAU * st["hop"]
        big = max(abs(np.cos(a)), abs(np.sin(a)))
        spot = np.array([np.cos(a) / big, np.sin(a) / big, 0.95], np.float32)
        st["arcs"] = st["arcs"][-2:] + [[st["hop"], 0.0]]
        st["lobes"] = st["lobes"][-2:] + [[np.sqrt(np.square(st["p"] - spot).sum(1)), 0.0, len(st["lobes"]) % 2, s.ear.beats % 2]]
    for arc in st["arcs"]:
        arc[1] += beats
        if air > 0.05 and arc[1] < 2:
            off = np.abs((st["pane"] - arc[0] + 0.5) % 1 - 0.5)
            shape = (off < 0.045 + 0.05 * min(1.0, arc[1] * 2)) * st["front"]
            paint(rgb, c["glass"], shape * float(np.exp(-arc[1] / 0.5) * air * s.hero_light * alive * 1.1))
    for lobe in st["lobes"]:
        lobe[1] += beats
        if cloud > 0.05 and lobe[1] < 2.5:
            shape = np.clip((float(0.55 + 0.12 * lobe[1]) - lobe[0]) * 6, 0, 1)
            tint = c["rose"] if lobe[3] else c["mint"]
            glow = (shape * float(np.exp(-lobe[1] / 0.7) * cloud * s.hero_light * alive))[:, None]
            rgb *= 1 - 0.6 * glow
            rgb += tint * glow
