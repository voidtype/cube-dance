"""A pilot's artificial horizon, flown by the song Horizons.

One crisp white line cuts all four posts, with blue sky bars above it and brown ground below it
whose rows rush out from the horizon. The voice leans it: each syllable thickens the line and tips
the wings, and a dawn glow sits on it as she holds a note. The kick bumps the nose down, the snare throws
the bank to the other side. Two amber wing marks on the front posts never move, and an amber
pointer runs round the front square to show which way is up. The build levels out to one bare thread. The
drop is a barrel roll: the ground swings right over the top, stays there, and it comes level again at a
new height. The second rolls the other way with the nose swinging too, and flies two horizons
crossed every other eight bars.
"""
import numpy as np

from cube_dance.songkit import TAU, Hero, Score

API = 1
SONG = {"title": "Horizons - Stan SB Remix", "artist": "Feint, Veela, Stan SB", "bpm": 172.01, "seconds": 311}
SWATCHES = {"sky": "#0a5cff", "earth": "#9a3e06", "line": "#fff8ee", "amber": "#ffae00", "dawn": "#ff4a62"}
HEIGHTS = (0.0, 0.35, -0.35, 0.2)


def setup(cube):
    x, y, z = np.array(cube.xyz, np.float32).T
    return {
        "hero": Hero("voice"), "score": Score(), "x": x, "y": y, "z": z,
        "wing": (z > 0.92) & (np.abs(x) > 0.92) & (np.abs(y) < 0.11),
        "front": z > 0.92, "clock": np.arctan2(x, y).astype(np.float32),
        "turns": 0.0, "turned": 0.0, "bank": 0.0, "side": 1.0, "height": 0.0, "bump": 0.0, "flash": 0.0,
        "say": 0.0, "scroll": 0.0, "drift": 0.0, "step": -1, "slam": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, x, y, z = s.ear, st["x"], st["y"], st["z"]
    beats = f.dt / s.span
    if f.discontinuity:
        st.update(turns=0.0, turned=0.0, step=-1, slam=0.0)
    drive, storm = s.drive, s.storm if s.drops else 0.0
    alive = 0.25 + 0.75 * min(1.0, 3 * f.energy)
    hold = min(1.0, max(0.0, s.togo / 8)) if s.togo < 8 else 1.0
    for name, length in (("bump", 0.45), ("flash", 0.4), ("say", 0.6), ("slam", 1.5)):
        st[name] *= np.exp(-beats / length)
    if ear.kick and drive > 0.3:
        st["bump"] = 1.0
    if ear.snap and drive > 0.3:
        st["flash"], st["side"] = 1.0, -st["side"]
    if h.note:
        st["say"] = 1.0

    # --- flying it ----------------------------------------------------------------
    if s.drop:
        st["slam"], st["step"] = 1.0, -1
    flying = s.drops > 0 and drive > 0.5 and s.since < 900
    if flying:
        # half a roll every four bars, and every two bars in the busier scenes
        every = 8 if s.scene % 2 else 16
        step = s.scene * 100 + int(s.since % 32 // every)
        if step != st["step"]:
            st["step"] = step
            st["turned"] += np.pi * (-1 if s.drops == 2 else 1)
    elif s.calm > 4:  # wings level, the right way up
        st["turned"] = np.pi * 2 * round(st["turned"] / TAU)
    st["turns"] += (st["turned"] - st["turns"]) * (1 - np.exp(-beats / (1.4 if flying else 3.0)))
    if abs(st["turns"]) > 50 * TAU:
        st["turns"] -= TAU * 50 * np.sign(st["turns"])
        st["turned"] -= TAU * 50 * np.sign(st["turned"])
    st["drift"] += beats
    lean = (0.20 + 0.16 * storm) * st["side"] * drive
    lean += (1 - 0.6 * drive) * (0.38 * (h.pitch - 0.4) * h.level + 0.16 * np.sin(TAU * st["drift"] / 32))
    st["bank"] += (lean * hold - st["bank"]) * (1 - np.exp(-beats / (0.22 if drive > 0.5 else 1.5)))
    level = HEIGHTS[(s.scene + s.drops) % 4] * (1 if s.drops else 0.6)
    st["height"] += (level * hold - st["height"]) * (1 - np.exp(-beats / 2.0))
    st["scroll"] += beats * (0.12 + 0.42 * drive)
    roll = st["turns"] + st["bank"]
    nose = 0.22 * np.sin(TAU * st["drift"] / 16) * (storm if s.drops >= 2 else 0.3 * drive)
    tall = st["height"] - 0.26 * st["bump"] * drive * hold
    d = y * np.cos(roll) - x * np.sin(roll) - z * nose - tall

    # --- sky and ground ----------------------------------------------------------------
    reach = (0.78 + 0.35 * drive + 0.40 * storm + 0.12 * ear.rumble) * hold
    up, down = d > 0.10, d < -0.10
    away = np.abs(d)
    fade = np.clip((reach - away) * 6, 0, 1)
    bars = ((away - 0.25 * st["scroll"]) / 0.46) % 1.0 < 0.34
    rows = (np.log(away + 0.08) * 1.5 - st["scroll"]) % 1.0 < 0.42 + 0.10 * ear.rumble
    rgb += c["sky"] * (up * bars * fade * alive * (0.50 + 0.45 * drive + 0.3 * st["flash"] * drive))[:, None]
    rgb += c["earth"] * (down * rows * fade * alive * (0.55 + 0.25 * drive + 0.75 * st["bump"] * drive))[:, None]
    glow = np.clip(1 - (d - 0.08) / (0.12 + 0.42 * h.level), 0, 1) * up * h.shine
    rgb += c["dawn"] * (glow * alive * hold * (0.75 - 0.35 * drive))[:, None]
    rgb *= s.light

    # --- the aircraft: two wing marks that never move, and the pointer ---------------------
    gauge = (0.45 + 0.55 * st["flash"]) * max(0.35, drive) * alive * s.light
    off = np.abs((st["clock"] - roll + np.pi) % TAU - np.pi)
    pointer = st["front"] & (off < 0.10)
    marks = pointer | st["wing"]
    rgb[marks] = c["amber"] * gauge

    # --- the horizon, last ---------------------------------------------------------------
    thick = (0.045 + 0.05 * st["say"] + 0.05 * drive + 0.05 * st["flash"] * drive) * (0.4 + 0.6 * hold) + 0.22 * st["slam"]
    line = np.clip((thick - away) / 0.02 + 0.5, 0, 1)
    if (s.drops >= 2 or s.scene >= 6) and s.scene % 2 and storm > 0.3:
        other = np.abs(y * np.cos(roll) + x * np.sin(roll) - tall)
        line = np.maximum(line, np.clip((0.8 * thick - other) / 0.02 + 0.5, 0, 1))
    glare = (0.70 + 0.3 * max(h.level, st["flash"] * drive)) * (0.3 + 0.7 * alive) * s.hero_light
    rgb *= (1 - line)[:, None]
    rgb += c["line"] * (line * glare)[:, None]
