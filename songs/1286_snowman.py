"""A snowman stands in the frame: three snowballs stacked up the front, big, middling and small, cut by the
truss into a deep base, a belt round the posts and a cap on the top rail. The tune is his carrot nose, which
shoots out left or right, longer for higher notes. In the warm verses he leans politely and sinks a step each
phrase into an amber puddle. The drop is a cold snap: he springs up from the puddle taller and ice white, every patch
of snow edged in electric blue, and his three balls spin separate ways with black air between them. The kick swells
the base up the posts, the snare frosts the corners. Later he hops in a flapping carrot scarf, rolls a snowball round the frame and sways,
and for the second drop the scarf stays on.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Snowman", "artist": "Brookes Brothers", "bpm": 174, "seconds": 310}
SWATCHES = {"snow": "#fff1dc", "ice": "#cfeeff", "snap": "#0a4bff", "frost": "#23b4ff", "carrot": "#ff5200",
            "puddle": "#ff8a1c"}
TIERS = ((-1.25, 1.52, 0.6), (0.22, 1.42, 0.36), (1.35, 0.88, 0.4))  # height, radius, half as tall as this at most


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    at = Place(cube)
    rail_z = (np.abs(z) < 0.95) & ~at.post  # rails running away from the crowd
    front = (z > 0.9).astype(np.float32)
    return {"hero": Hero("lead", 300, 1200), "score": Score(), "x": x, "y": y, "z": z,
            "u": np.where(rail_z, z, x), "face": (~rail_z).astype(np.float32), "front": front,
            "around": at.around.astype(np.float32), "corner": at.corner.astype(np.float32),
            "loop": (np.arctan2(y, x) / (2 * np.pi) % 1).astype(np.float32), "grain": at.grain,
            "tall": 1.0, "spin": np.zeros(3), "clock": 0.0, "cold": 0.0, "nose": 0.0, "side": 1.0, "reach": 0.6,
            "base": 0.0, "snare": 0.0}


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st.update(tall=1.0, cold=0.0, nose=0.0, base=0.0, snare=0.0)

    def ease(name, to, up, down=None):
        """Move towards ``to``, lengths in beats."""
        st[name] += (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up)))

    st["clock"] += beats
    clock, drive = st["clock"], s.drive
    if s.drop:
        st["cold"] = 1.0
    ease("cold", 1.0 if s.storm > 0.5 and (s.drops or drive > 0.8) else 0.0, 1.0, 4.0)
    cold = st["cold"]
    st["base"] = 1.0 if ear.kick else st["base"] * np.exp(-beats / 0.45)
    st["snare"] = 1.0 if ear.snap and not ear.kick else st["snare"] * np.exp(-beats / 0.4)
    base, snare = st["base"] * drive, st["snare"] * drive
    act = int(s.scene) % 4 if cold > 0.5 else 0

    # How tall he is. He sinks a step each phrase, and is only a puddle just before the drop.
    if s.since < 12:
        st["tall"] = 1.1 - np.exp(-1.1 * s.since) * np.cos(2.6 * s.since) * 0.85
    else:
        if cold > 0.5:
            tall = 1.08
        elif drive > 0.5:
            tall = (1.0, 0.8, 0.68, 0.56)[int(s.opened // 32) % 4]
        else:
            tall = max(0.55, 1.0 - s.calm / 90)
        if s.togo < 16:
            tall = min(tall, 0.22 + 0.4 * s.togo / 16)
        ease("tall", tall, 1.5)
    tall = max(0.2, st["tall"])

    hop = 0.55 * abs(np.sin(np.pi * clock / 2)) if act == 1 else 0.0
    sway = np.sin(np.pi * clock / 4) * (0.16 + 0.12 * drive + (0.4 if act == 3 else 0.0))
    y = (st["y"] + 1.3 - hop) / tall - 1.3
    u = (st["u"] - sway * st["face"] * (y + 1.3) / 2.6) * min(1.0, tall) ** 2
    u2 = u * u

    st["spin"] += beats * np.array([0.22, -0.34, 0.5]) * (0.35 + 0.65 * drive) * (1 + 0.6 * cold)
    white = c["snow"] * (1 - cold) + c["ice"] * cold
    sides = st["front"] + (1 - st["front"]) * 0.15 * cold * snare  # he faces the crowd
    scarfed = cold > 0.05 and (s.drops > 1 or act == 1)
    dim = (1 - 0.35 * h.shine * (1 - cold)) * (0.45 + 0.35 * drive + 0.35 * cold)
    duty = 0.9 - cold * (0.24 - 0.14 * ear.rumble) - 0.2 * drive * (1 - cold)
    snow, blue = np.zeros(len(y), np.float32), np.zeros(len(y), np.float32)
    for i, (height, r, most) in enumerate(TIERS):
        swell = (0.25 * base, 0.05 * snare, 0.0)[i]  # small enough to keep a black gap between the balls
        dy = np.abs(y - height)
        ball = np.clip((r + 0.4 * swell - np.sqrt(u2 + dy * dy)) / 0.04, 0, 1) * np.clip((most + swell - dy) / 0.04, 0, 1)
        turn = (st["around"] * 4 + st["spin"][i]) % 1.0
        patch = np.clip((duty - turn) / 0.03, 0, 1)
        lit = (0.62 + 0.38 * base, 0.55 + 0.45 * snare, 0.75)[i] * (1 + 0.25 * cold)
        if i == 1 and scarfed:
            lit *= 0.35  # so the scarf stands out
        snow += ball * patch * lit
        blue += ball * (1 - patch) * ((turn < duty + 0.08) | (turn > 0.93))
    rgb += (snow * sides * dim)[:, None] * white
    if cold > 0.01:
        rgb += (blue * cold * st["front"] * (0.75 + 0.25 * ear.rumble))[:, None] * c["snap"]

    # The snap itself: electric blue shoots up the rest of the cube behind him, and is gone in two beats
    if s.since < 2.5:
        risen = np.clip((s.since * 5.2 - 1.3 - st["y"]) * 6, 0, 1) * (1 - st["front"])
        rgb += (risen * np.exp(-s.since / 0.7))[:, None] * c["snap"]

    # What has melted lies on the floor and ripples
    wet = np.clip(1.1 - tall, 0, 1) * (1 - cold)
    if wet > 0.02:
        ripple = np.sin(9 * np.abs(st["x"]) + 5 * st["z"] - np.pi * clock) > -0.2
        pool = np.clip((-1.12 + 0.3 * wet - st["y"]) / 0.04, 0, 1) * (0.25 + 0.75 * ripple)
        rgb += (pool * min(1.0, 1.6 * wet) * 0.7)[:, None] * c["puddle"]

    # The snare is frost cracking over the corner lacing, the front first
    if snare > 0.02:
        crack = st["corner"] * (st["grain"] < 0.35 + 0.65 * snare) * snare * (0.10 + 0.90 * st["front"])
        rgb += (crack * (0.35 + 0.65 * cold))[:, None] * (c["frost"] * cold + c["puddle"] * (1 - cold))

    # He rolls a snowball round the front, and it leaves a cold track
    if act == 2:
        behind = (st["loop"] + clock / 4) % 1.0
        near = st["front"]
        rgb *= 0.2  # now the snowball is the picture
        rgb += (np.clip(1 - behind / 0.4, 0, 1) * near * 0.8)[:, None] * c["frost"]
        rgb += ((behind < 0.11) * near)[:, None] * c["ice"]

    # A scarf flies while he hops, and the second time he keeps it on
    if scarfed:
        wave = 0.1 * np.sin(4 * st["u"] + np.pi * clock)
        scarf = np.clip((0.15 + 0.06 * base - np.abs(y - 0.83 - wave)) / 0.03, 0, 1) * st["front"]
        tail = (np.abs(st["x"] - 1.3) < 0.2) * (y < 0.83) * (y > -0.2 - 0.5 * snare) * st["front"]
        cloth = np.maximum(scarf, tail * (np.sin(16 * y + np.pi * clock) > -0.3)) * cold
        rgb *= (1 - cloth)[:, None]
        rgb += (cloth * 0.9)[:, None] * c["carrot"]
    rgb *= s.light * alive

    # The nose: one note, one jab, the other way each time
    if h.note:
        st["side"], st["nose"] = -st["side"], 1.0
        st["reach"] = 0.65 + 0.75 * float(np.clip(h.pitch, 0, 1))
    ease("nose", max(0.3, h.level) if h.on else 0.12, 0.1, 0.7)
    out = u * st["side"]
    reach = 0.16 + st["reach"] * st["nose"]
    # Pointed: thick at the face, thin at the tip
    thick = 0.3 * np.clip(1.15 - np.clip(out, 0, 9) / reach, 0, 1) + 0.03
    nose = (out > -0.12) * (out < reach) * (np.abs(y - 1.3) < thick + 0.12) * (0.4 * (1 - cold) + (0.6 + 0.4 * cold) * st["front"])
    nose = nose * (0.45 + 0.55 * st["nose"]) * s.hero_light * alive
    rgb *= (1 - np.clip(nose * 1.5, 0, 1))[:, None]
    rgb += nose[:, None] * c["carrot"]
