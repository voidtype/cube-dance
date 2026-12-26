"""A stain that won't scrub out. Ink black creeps out of one front corner behind a ragged, acid-green rim
that swells with the bass, and a frantic bone-white patch scrubs back and forth over the front bars. What it
has just rubbed is clean and bright, then it dulls again. The snare wipes a whole side in one stroke, the kick
sends the rim out through the frame, and the stain comes back in another corner. At the drop the scrubber
turns black itself: the front is bone white and everything it touches goes black, then bile, before it heals.
From the second drop there are two of them. While the drums run on, the two states keep trading places.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Remorse", "artist": "Current Value & Coppa", "bpm": 177.0, "seconds": 263}
SWATCHES = {"bone": "#e4ecf0", "bile": "#a8ff00", "murk": "#24480a"}
KNOBS = {"scrub": Knob(1.0, 0.3, 1.6), "stain": Knob(1.0, 0.3, 1.5)}
PADS = {"guilt": Pad("hold", "bile"), "wipe": Pad("fire", "bone")}


def setup(cube):
    g = Place(cube)
    # Once round the frame as seen from the front, a corner at each whole number
    m = np.maximum(np.maximum(np.abs(g.x), np.abs(g.y)), 1e-3)
    u, v = g.x / m, g.y / m
    lap = np.where(v >= 0.9999, (u + 1) / 2, np.where(u >= 0.9999, 1 + (1 - v) / 2,
                   np.where(v <= -0.9999, 2 + (1 - u) / 2, 3 + (v + 1) / 2))) % 4
    front = g.z > 0.7
    ragged = 0.34 * (g.lane - 0.5)  # each strip lets the ink run a different way
    return {
        "hero": Hero("bass", 45, 260), "score": Score(), "at": g,
        "lap": lap.astype(np.float32), "front": front,
        "clean": np.where(front, 1.0, np.where(g.z > -0.7, 0.45, 0.2)).astype(np.float32),
        "gaps": (g.gaps[:, [3, 5, 7, 1]] * 2.6 + ragged[:, None]).astype(np.float32),
        "rubbed": np.zeros(cube.n, np.float32), "source": 0, "spread": 0.2,
        "clock": 0.0, "goal": 0.5, "at_lap": 0.5, "was": 0.5, "side": 0, "stroke": 9.0,
        "wave": 9.0, "guilt": 0.0, "kick": 0.0, "snap": 0.0, "guilty": False,
    }


def render(f, rgb):
    st, c, k, dt = f.state, f.colour, f.knob, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    alive, drive = min(1.0, 3 * f.energy), s.drive
    lap, rubbed, clean = st["lap"], st["rubbed"], st["clean"]
    if f.discontinuity:
        rubbed[:] = 0
        st.update(spread=0.2, guilt=0.0, kick=0.0, snap=0.0, stroke=9.0, wave=9.0)
    # --- whose hands are dirty: the drop's, and then every other eight bars of a long run
    later = s.drops > 0 and s.since < 900 and drive > 0.6 and s.scene % 2 == 0
    guilty = (s.storm > 0.7 and s.scene % 4 != 3 or later) and s.togo > 16 or f.pad["guilt"].held
    if s.drop or guilty != st["guilty"]:
        rubbed[:] = 0
        if guilty or s.drop:  # it starts with a black bite out of the stained corner
            rubbed[st["gaps"][:, st["source"]] < 1.2] = 1.0
    st["guilty"] = guilty
    st["guilt"] += (guilty - st["guilt"]) * (1 - np.exp(-beats / (0.03 if s.drop else 0.25)))
    guilt = 1.0 if s.drop else st["guilt"]

    if ear.kick or ear.beat and ear.beats % 2 == 0:
        st["kick"], st["wave"] = 1.0, 0.0
        st["goal"] += 0.62 if ear.beats % 16 < 8 else -0.62
    if (ear.snap and st["stroke"] > 0.8) or f.pad["wipe"].pressed:
        st["snap"], st["stroke"] = 1.0, 0.0
        st["side"] = (st["side"] + (1, 2, 3, 2)[ear.beats // 2 % 4]) % 4
    st["kick"] *= np.exp(-beats / 0.5)
    st["snap"] *= np.exp(-beats / 0.6)
    st["stroke"] += beats
    st["wave"] += beats
    kick, snap = st["kick"], st["snap"]

    # --- scrubbing: hard, straight strokes, one there and back a beat
    st["clock"] += beats * (0.25 + 0.75 * drive) * k["scrub"]
    st["goal"] += 0.03 * beats
    st["at_lap"] += (st["goal"] - st["at_lap"]) * (1 - np.exp(-beats / 0.25))
    tri = 4 * abs(st["clock"] % 1.0 - 0.5) - 1
    now = st["at_lap"] + (0.42 + 0.12 * guilt) * tri
    was, st["was"] = st["was"], now
    half = 0.13 + 0.05 * drive
    middle, half = (now + was) / 2, half + min(0.5, abs(now - was) / 2)
    keep = np.exp(-beats / (0.48 * guilt + (1 - guilt) * (1.0 + 5.0 * (1 - drive))))
    rubbed *= keep
    pad = np.abs((lap - middle + 2) % 4 - 2) < half
    if s.drops >= 2 and drive > 0.5:
        pad |= np.abs((lap + middle + 2) % 4 - 2) < half  # another one, scrubbing the other way
    rubbed[pad] = 1.0
    if st["stroke"] < 0.6:  # one stroke along a whole side
        rubbed[(lap - st["side"]) % 4 < min(1.0, st["stroke"] / 0.3)] = 1.0

    # --- the stain seeps, and lurches on each bass note
    st["spread"] += beats * (0.035 + 0.05 * drive) + 0.11 * h.note * drive
    if st["spread"] > 2.9:  # scrubbed out here, so it comes up somewhere else
        st["spread"], st["source"] = 0.15, (st["source"] + 1) % 4
    gap = st["gaps"][:, st["source"]]
    spread = st["spread"] * k["stain"] + 0.12 * h.level
    build = 0.12 + 0.88 * s.togo / 16 if s.togo < 16 else 1.0

    white = (1 - guilt) * alive * build
    if white > 0.01:
        dry = np.clip((gap - spread) * 14, 0, 1)
        rim = np.clip(1.3 - np.abs(gap - spread) / (0.07 + 0.24 * h.level * drive), 0, 1)
        old = 0.32 * max(0.0, 1 - 1.5 * drive) * dry
        rgb += c["bone"] * (np.maximum(old, rubbed * rubbed * (0.62 + 0.4 * snap)) * (0.25 + 0.75 * dry)
                            * clean * white)[:, None]
        rgb += c["bile"] * (rim * clean * white * (0.45 + 0.35 * h.level + 0.4 * kick * drive))[:, None]

    if guilt > 0.01:
        amp = guilt * alive
        well = np.clip((0.34 - rubbed) * 5, 0, 1) * np.where(st["front"], 1.0, 1.1 * (clean > 0.4) * np.clip(1.5 * kick - 0.25, 0, 1))
        sore = np.clip(1.2 - np.abs(rubbed - 0.42) / 0.20, 0, 1) * np.maximum(clean, 0.5) * (clean > 0.5)
        rgb += c["bone"] * (well * amp * (0.78 + 0.45 * kick))[:, None]
        rgb += c["bile"] * (sore * amp * (0.55 + 0.6 * h.level))[:, None]

    # --- the kick drives the rim out through the frame, into the depth
    if st["wave"] < 1.6 and drive > 0.3:
        ring = np.clip(1.4 - np.abs(gap - 0.2 - 2.9 * st["wave"]) / 0.17, 0, 1)
        rgb += c["bile"] * (ring * (1.15 - clean * guilt) * drive * alive * build * (1 - st["wave"] / 1.6) * 0.95)[:, None]
    rgb *= s.light

    # --- last, the scrubber: bone, or a black hole with a sore edge
    hole = pad & st["front"]
    if guilt > 0.5:
        rgb[hole] = 0.0
        lip = np.abs(np.abs((lap - middle + 2) % 4 - 2) - half - 0.02) < 0.028
        rgb += c["bile"] * (lip * st["front"] * alive * s.hero_light * 1.1)[:, None]
    else:
        rgb[hole] = np.maximum(rgb[hole], c["bone"] * (alive * s.hero_light * (0.75 + 0.35 * kick) * (0.4 + 0.6 * build)))
    f.light("guilt", c["bile"], 0.2 + 0.8 * guilt)
