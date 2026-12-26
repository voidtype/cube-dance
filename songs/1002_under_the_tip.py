"""An iceberg made of basalt, at a pink dusk. For most of the song you only get the tip: one modest teal block sitting
on the front of the top ring, swelling with the voice, and rose ripples running away from it over the water.
But every kick makes the sea sag, and for a moment it bares the top of something with straight black sides.
At the drop the waterline falls the whole way to the floor in one beat and there it is, filling the cube: a
six-sided mass, its ribs traced in cold ice, two opposite faces catching the light on each beat while it lurches
round. Then it loses its balance and rolls over, so the six faces wheel round the front like a great slow gear.
The second drop starts with it already rolling."""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "More Than You Thought", "artist": "Flume", "bpm": 150, "seconds": 247}
SWATCHES = {"dusk": "#ff3a78", "tip": "#10d8c0", "face": "#0878a8", "ice": "#d4fff4", "deep": "#142a78"}
KNOBS = {"berg": Knob(1.0, 0, 1.4), "sea": Knob(1.0, 0, 1.4)}
PADS = {"sag": Pad("hold", "dusk")}


def setup(cube):
    x, y, z = np.clip(cube.xyz.T / 1.3, -1, 1).astype(np.float32)
    g = Place(cube)
    column = g.post | g.corner
    top, low = ~column & (y > 0), ~column & (y < 0)
    front = z > 0.6
    # Metres over the water from the tip, in the middle of the front, round to the back
    out = 1.3 * np.where(np.abs(z) >= np.abs(x), np.where(z > 0, np.abs(x), 4 - np.abs(x)), 2 - z)
    return {"hero": Hero("voice", 300, 1500), "score": Score(), "xyz": cube.xyz.astype(np.float32), "up": (y + 1) / 2, "x": x, "column": column,
            "top": top, "low": low, "front": front, "out": out.astype(np.float32), "swell": np.sin(3 * g.around * 6.283).astype(np.float32),
            "cross": np.cos(2 * g.around * 6.283).astype(np.float32), "level": 0.86, "sag": 0.0, "bared": False, "since": 99.0, "times": 0,
            "n": 0, "yaw": 0.0, "goal": 0.0, "lean": 0.3, "faces": np.zeros(6), "ripple": 0.0, "sway": 0.0, "pump": 0.0, "flash": 0.0}


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(bared=False, since=99.0, times=0, level=0.86)
    alive = min(1.0, 3 * f.energy + 0.1)
    way = -1 if f.reverse else 1
    up, column = st["up"], st["column"]
    # The chorus here can lose its bass, and the berg must not sink again when it does
    chorus = bool(f.track and f.track.phrase and f.track.phrase.kind == "chorus")
    bared = s.drop or chorus or s.storm > (0.4 if st["bared"] else 0.7)
    if bared and not st["bared"] or s.drop and st["since"] > 8:
        st["since"], st["n"] = 0.0, 0
        st["times"] += 1
        st["faces"][:] = 1.0
    st["bared"] = bared
    st["since"] = min(999.0, st["since"] + beats)
    act = (int(st["since"]) // 32 + st["times"] - 1) % 3
    hit = ear.beat or ear.kick and s.drive < 0.4
    if hit:
        st["n"] += 1
    st["pump"] = 1.0 if hit else st["pump"] * np.exp(-beats / 0.5)
    st["flash"] = 1.0 if h.note or ear.snap else st["flash"] * np.exp(-beats / 0.5)

    # The sea: up by the top ring, sagging on the kick, or gone to the floor
    busy = s.drive > 0.4
    st["sag"] = 1.0 if (ear.kick or ear.beat and st["n"] % 2) and not bared else st["sag"] * np.exp(-beats / 0.8)
    if f.pad["sag"].held:
        st["sag"] = 1.0
    st["sway"] += beats / 16
    goal = -0.12 if bared else 0.90 - (0.42 + 0.12 * (s.opened // 32 % 3) if busy else 0.12) * st["sag"]
    st["level"] += (goal - st["level"]) * (1 - np.exp(-beats / (0.30 if bared else 0.14 if goal < st["level"] else 0.5)))
    heave = 0.030 * (np.sin(6.283 * st["sway"]) * st["swell"] + np.cos(6.283 * 0.7 * st["sway"]) * st["cross"])
    line = st["level"] + heave
    dry = np.clip((up - line) / 0.02 + 0.5, 0, 1)

    # The berg: a lurch on each beat, and lying on its side in the second act
    st["goal"] += way * (hit * (0.26 if bared else 0.10) + beats * 0.04)
    st["yaw"] += (st["goal"] - st["yaw"]) * (1 - np.exp(-beats / 0.22))
    lean = (0.38, np.pi / 2, 0.95)[act] if bared else 0.30
    st["lean"] += (lean - st["lean"]) * (1 - np.exp(-beats / 1.5))
    p = turned(st["xyz"], yaw=0.0, pitch=st["lean"])
    u = (np.arctan2(p[:, 2], p[:, 0]) / 6.2832 * 6 - st["yaw"] * 6 / 6.2832) % 6
    face = np.minimum(u.astype(int), 5)
    off = np.abs(u - np.round(u))  # from the nearest rib
    st["faces"] *= np.exp(-beats / (0.9 if bared else 0.6))
    if hit:
        st["faces"][[st["n"] * 2 % 6, (st["n"] * 2 + 3) % 6]] = 1.0
    shade = st["faces"][face]
    rib = np.clip(1.5 - off / (0.055 + 0.03 * st["flash"]), 0, 1)
    black = (off > 0.13)  # a hard dark line between a face and its rib
    power = alive * k["berg"]
    solid = 1.0 if bared else 0.7
    rgb += c["face"] * (dry * black * shade * solid * (0.95 if bared else 0.8 * (column | st["low"])) * power)[:, None]
    rgb += c["ice"] * (dry * black * np.clip(shade - 0.55, 0, 1) * 0.55 * bared * power)[:, None]
    # Seen through the water: only the face that was just struck, very deep
    rgb += c["deep"] * ((1 - dry) * black * shade * 0.75 * power)[:, None]

    # Dusk on the water: the line itself, and ripples out from the tip
    st["ripple"] += way * beats * (0.20 + 0.25 * st["pump"])
    wave = (st["out"] / 0.62 - st["ripple"] * 2) % 1.0
    if bared:
        glow = st["low"] * (wave < 0.30) * (0.45 + 0.4 * st["pump"]) * (1 - 0.6 * rib)
        spray = column * np.clip(1 - np.abs(up - line) / 0.10, 0, 1) * np.exp(-st["since"] / 2)
        rgb += c["dusk"] * ((glow + spray) * alive * k["sea"])[:, None]
    else:
        reach = np.clip(1.2 - st["out"] / 5.5, 0.15, 1)
        glow = st["top"] * (wave < 0.36) * reach * (0.40 + 0.40 * st["pump"] * busy)
        edge = column * np.clip(1.5 - np.abs(up - line) / 0.022, 0, 1) * (0.7 + 0.3 * st["pump"])
        rgb += c["dusk"] * ((glow + edge) * alive * k["sea"])[:, None]
    light = max(s.light, float(np.exp(-st["since"] / 4)) if bared else 0.0)
    rgb *= light

    # The voice. Before, the tip. After, the ribs that were under it all along.
    voice = s.hero_light if not bared else max(s.hero_light, light)
    if bared:
        rgb += c["ice"] * (dry * rib * (0.45 + 0.35 * h.level + 0.25 * st["flash"]) * voice * power)[:, None]
    else:
        ribs = column | st["low"]
        rgb += c["ice"] * (dry * rib * ribs * 0.6 * voice * power)[:, None]
        size = 0.24 + 0.20 * h.level
        tip = st["front"] & st["top"]
        block = tip * np.clip((size - np.abs(st["x"])) / 0.02, 0, 1)
        rgb *= (1 - block)[:, None]
        rgb += c["tip"] * (block * (0.55 + 0.45 * h.level) * voice * alive)[:, None]
        peak = tip * np.clip(1.5 - np.abs(np.abs(st["x"]) - size) / 0.035, 0, 1)
        rgb += c["ice"] * (peak * (0.3 + 0.7 * st["flash"]) * voice * alive)[:, None]
    f.light("sag", c["dusk"], 0.2 + 0.8 * st["pump"])
