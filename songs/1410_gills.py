"""The breathing side of a shark. Five slanted slits are cut down a flank of gunmetal blue: on every gasp and
snare they open in turn from front to back and show wet crimson, and the kick claps them shut with a cold
flash along their lips. In the break they hang half closed. At the drop the shark rolls, a white belly swings
through the cube and the slits rip wide, as long as the posts; then it thrashes, swims round and feeds."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Breathe - Mefjus & Camo & Krooked Remix", "artist": "The Prodigy/Mefjus/Camo & Krooked", "bpm": 175, "seconds": 224}
SWATCHES = {"hide": "#2f6f9e", "lip": "#a8dcff", "flesh": "#ff0a1e", "deep": "#8c0018", "belly": "#f2f0e4"}


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    front, right, back = (z >= np.abs(x)), (x > np.abs(z)), (-z >= np.abs(x))
    # Along each side from -1 to 1. The far flank is a mirror of the near one, so the head is always on the left
    along = np.where(front, x, np.where(right, -z, np.where(back, x, -z)))
    side = np.where(front, 1.0, np.where(back, 0.0, np.where(z > 0.1, 0.5, 0.0)))
    return {"hero": Hero("voice", 330, 1300), "score": Score(), "along": along.astype(np.float32),
            "side": side.astype(np.float32), "front": front, "x": x.astype(np.float32), "y": y.astype(np.float32),
            "z": z.astype(np.float32), "grain": at.grain,
            "gasp": 9.0, "shut": 9.0, "gills": np.zeros(5), "slant": 0.45, "flip": 1.0, "roll": 0.0, "roll_to": 0.0,
            "swim": 0.0, "wave": 0.0, "clap": 0.0, "wide": 0.10, "busy": 0.0, "n": 0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span * (0 if f.freeze else 1)
    way = -1 if f.reverse else 1
    y, alive = st["y"], min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(gasp=9.0, shut=9.0, roll=0.0, roll_to=0.0, clap=0.0, wide=0.10)
        st["gills"][:] = 0

    def ease(name, to, slow):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / slow))

    storm = s.storm if s.drops else 0.0
    scene = (s.scene + s.drops - 1) % 4 if s.drops else 0
    ease("busy", s.drive, 1.0)
    beating = s.drive > 0.4

    # --- breath: a snare or a gasp opens them front to back, a kick claps them shut ---
    st["gasp"] += beats
    st["shut"] += beats
    st["clap"] *= np.exp(-beats / 0.35)
    if ear.kick and beating:
        st["shut"], st["clap"] = 0.0, 1.0
        st["n"] += 1
    if ear.snap and beating or h.note and st["gasp"] > (0.9 if beating else 1.8):
        st["gasp"], st["shut"] = 0.0, 9.0
        if ear.snap:
            st["flip"] = -st["flip"]
    turn = np.arange(5) * (0.10 if beating else 0.35)
    rest = 0.42 + 0.14 * np.sin(st["wave"] * 0.8 - np.arange(5) * 0.7) if not beating else 0.30 + 0.2 * storm
    aim = np.where(st["gasp"] > turn, np.maximum(np.exp(-np.maximum(st["gasp"] - turn - 0.6, 0) / 0.9), rest), rest)
    if st["shut"] < 0.32:
        aim = np.full(5, 0.10 + 0.25 * storm)
    if storm > 0.4 and scene == 3:  # feeding: odd and even gills take turns
        odd = np.arange(5) % 2
        aim = np.where(odd == st["n"] % 2, 1.0, 0.25)
    st["gills"] += (aim - st["gills"]) * (1 - np.exp(-beats / (0.10 if beating else 0.5)))
    if s.togo < 8:  # it holds its breath before the drop
        st["gills"] *= np.exp(-beats / 1.5)

    # --- the body: how it hangs, thrashes, swims and rolls ---
    if s.drop:
        st["roll_to"] += way * 2 * np.pi
    elif storm > 0.4 and ear.beat and int(s.since + 0.5) % 16 == 0 and s.since > 8:
        st["roll_to"] += way * 2 * np.pi
    ease("roll", st["roll_to"], 1.3)
    if abs(st["roll"] - st["roll_to"]) < 0.01 and abs(st["roll"]) > 6:
        st["roll"] = st["roll_to"] = 0.0
    lean = 0.45
    if storm > 0.4:
        lean = (0.12, 0.6 * st["flip"], 0.5, 0.0)[scene]
    ease("slant", lean, 0.35 if beating else 2.0)
    ease("wide", 0.125 + 0.03 * storm, 0.25 if storm > 0.5 else 2.0)
    st["wave"] += way * beats * (0.35 + 0.5 * s.drive)
    st["swim"] = (st["swim"] + way * beats * 0.25) if storm > 0.4 and scene == 2 else st["swim"] * np.exp(-beats / 1.0)

    # --- cut the slits, half a side apart ---
    q = st["along"] + st["slant"] * y + st["swim"]
    k = np.round(q * 2)
    gap = np.abs(q - k / 2)
    gill = (k.astype(int) + 2) % 5
    half = st["wide"] * st["gills"][gill] * np.where(st["front"], 1.0, 0.8) * f.size
    opened = np.clip((half - gap) * 45 + 0.5, 0, 1) * (half > 0.012)
    lips = np.clip(1.4 - np.abs(gap - half - 0.02) / 0.03, 0, 1)

    # --- hide: gunmetal, with hard bars of water light sliding over it, darker away from the crowd ---
    water = np.sin(5.5 * st["x"] + 3 * y - 2.2 * st["wave"]) + np.sin(3.7 * st["z"] - 4.6 * y + 1.7 * st["wave"])
    lit = np.clip((water - 0.95 + 0.4 * ear.rumble * st["busy"]) * 6, 0, 1)
    side = st["side"] + (1 - st["side"]) * 0.75 * storm
    hide = (0.05 + (0.45 + 0.3 * st["clap"] * st["busy"]) * lit) * side * (1 - 0.85 * storm)
    if storm > 0.4 and scene == 3:
        hide *= 0.35
    rgb += (hide * (1 - opened) * alive)[:, None] * c["hide"]
    # The belly is only the floor edge until it rolls
    r = st["roll"]
    under = y * np.cos(r) - st["z"] * np.sin(r)
    turning = np.clip(3 * min(abs(st["roll_to"] - r), 1.0), 0, 1)
    white = np.clip((-under - 0.93 + 0.60 * turning) * 12, 0, 1) * (0.28 + 0.62 * turning)
    white *= (1 - opened) * side * alive
    rgb *= (1 - np.clip(white * 1.5, 0, 1))[:, None]
    rgb += white[:, None] * c["belly"]
    # The clap runs cold along the lips
    rgb += (lips * (1 - opened) * side * alive * (0.09 + 0.9 * st["clap"] * st["busy"]))[:, None] * c["lip"]
    rgb *= s.light

    # --- inside: wet crimson, brightest down the middle, the breath makes it glow ---
    core = np.clip(1.15 - gap / np.maximum(half, 0.02), 0, 1)
    glow = 0.5 + 0.5 * max(h.level, ear.crack, 0.7 * storm)
    wet = opened * side * alive * glow * s.hero_light
    rgb += (wet * 0.75)[:, None] * c["deep"] + (wet * (0.35 + 0.9 * core))[:, None] * c["flesh"]
