"""The stunt fall. A lilac figure paces the front top rail, steps off, spreads its arms from post to
post and seems to hang there while blue windows streak upward past it and a red heartbeat races up
the posts to meet over its head. As the build runs out it drops. The big yellow air bag swallows it,
swells to head height, dents on every kick and sighs white through its vents on the snare, then
throws the figure back up, and each throw sends a warm peach wave over the top of the cube.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Endorphins - Sub Focus Vs. Fred V & Grafix Remix",
        "artist": "Sub Focus/Alex Clare/N Douwma/Fred V/Grafix", "bpm": 174, "seconds": 275}
SWATCHES = {"figure": "#b070ff", "window": "#2a62ff", "heart": "#ff1838", "bag": "#ffb300",
            "peach": "#ff7a48", "air": "#fff2dc"}


def setup(cube):
    at = Place(cube)
    y = ((at.y + 1) / 2).astype(np.float32)
    front = at.z > 0.7
    top = at.y > 0.78
    tall = np.flatnonzero(at.post)
    # Up a post, then in along the top to the middle of that side: 0 at the floor, 2 where they meet
    inward = 1 - np.minimum(np.abs(at.x), np.abs(at.z))
    climb = np.where(top, 1 + inward, y).astype(np.float32)
    # The bag is sewn from square panels, every other one full of light
    panel = (np.floor((at.x + 1.35) * 2.6) + np.floor((at.z + 1.35) * 2.6) + np.floor(y * 6)).astype(int) % 2
    return {"hero": Hero("voice", 260, 1300), "score": Score(), "at": at, "y": y, "climb": climb,
            "panel": panel.astype(bool), "tall": tall, "col": at.quarter[tall], "ty": y[tall],
            "lit": cube.rng.random((61, 4)) < 0.62, "low": at.y < -0.7,
            "rail": np.flatnonzero(front & top & ~at.corner), "thumb": np.flatnonzero(at.corner & front & top & (at.x > 0)),
            "hands": np.flatnonzero(front & (at.post | at.corner)), "backs": np.flatnonzero(~front & at.post),
            "vents": np.flatnonzero((at.y < -0.7) & (at.z > 0.6) & (np.abs(np.abs(at.x) - 0.45) < 0.2)),
            "scroll": 0.0, "pace": 0.0, "beats": [], "ledge": 0.0, "waves": [], "sigh": 0.0, "stand": 1.0,
            "bag": 0.0, "push": 0.0, "body": 1.0, "speed": 0.0, "sat": 0.0, "kicks": 0}


def render(f, rgb):
    m, c, h = f.state, f.colour, f.state["hero"]
    s = m["score"].follow(f, h)
    ear, beats, y = s.ear, f.dt / s.span, m["y"]
    step = min(beats, 0.2)
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        m["beats"].clear(), m["waves"].clear()
        m.update(bag=0.0, push=0.0, body=1.0, speed=0.0, sat=0.0, stand=1.0, sigh=0.0)
    landed = s.drops > 0 and s.drive > 0.45 and s.togo > 14 or s.since < 24
    falling = float(np.clip((12 - s.togo) / 11, 0, 1))
    if ear.snap:
        m["sigh"] = 1.0
    m["sigh"] *= np.exp(-beats / 0.6)

    # --- the bag is a spring, the figure a ball
    if s.drop:
        m["bag"], m["push"], m["body"], m["speed"], m["sat"] = 0.16, 1.6, 0.05, 0.0, -1.5
        m["waves"] = [0.0]
        m["beats"].clear()
    full = (0.60 if s.drops < 2 else 0.70) if landed else 0.0
    if ear.kick and landed:
        m["push"] -= 0.42
    m["push"] += step * (9.5 * (full - m["bag"]) - (2.0 if landed else 5.0) * m["push"])
    m["bag"] = float(np.clip(m["bag"] + step * m["push"], 0, 0.86))
    if landed:
        m["stand"] = 0.0
        m["speed"] -= 0.95 * step
        m["body"] = min(0.97, m["body"] + step * m["speed"])
        if m["body"] <= m["bag"]:                        # caught: sinks in, then thrown on a kick
            m["body"], m["speed"] = m["bag"] - 0.04, 0.0
            m["sat"] += beats
            if m["sat"] > 0 and (ear.kick or m["sat"] > 1.5):
                m["speed"], m["sat"], m["body"] = 0.92, 0.0, m["bag"] + 0.01
                m["push"] -= 0.35
                m["waves"] = m["waves"][-2:] + [0.0]
    else:
        # On the rail while it's quiet, hanging in the air once the beat is there
        up = 1.0 if s.drive < 0.18 and falling == 0 else 0.0
        m["stand"] += (up - m["stand"]) * (1 - np.exp(-beats / 1.5))
        hang = 0.66 + 0.09 * np.sin(m["pace"] * 1.3) + 0.06 * h.level
        goal = hang + (0.05 - hang) * falling**1.6
        m["body"] += (goal - m["body"]) * (1 - np.exp(-beats / 0.8))
        m["speed"] = 0.0
    m["pace"] += beats * 0.22

    # --- the building going past, faster the harder it plays
    past = alive * (1 - 0.72 * falling) * (0.35 if landed else 1.0)
    m["scroll"] += beats * (0.45 + 1.3 * s.drive + 2.2 * falling)
    rows = m["ty"] * 7 - m["scroll"]
    row = np.floor(rows).astype(int)
    glass = m["lit"][row % 61, m["col"]] & (rows - row < 0.62)
    if landed:
        glass &= m["ty"] > m["bag"] + 0.05
    rgb[m["tall"]] += (glass * past * (0.5 + 0.25 * s.drive))[:, None] * c["window"]
    if not landed:
        m["ledge"] = (m["ledge"] + beats * (0.12 + 0.13 * s.drive)) % 1.3
        sill = np.abs(y - m["ledge"]) < 0.045           # a whole floor's ledge
        rgb[sill] += 0.5 * past * (0.6 + 0.4 * s.drive) * c["window"]

    # --- the heart: lub-dub up the posts, meeting at the top
    if ear.beat:
        m["kicks"] += 1
    if not landed and (ear.kick if s.drive > 0.5 else ear.beat and m["kicks"] % 2 == 0):
        m["beats"] = m["beats"][-5:] + [0.1, -0.15]
    m["beats"] = [p + beats * 0.75 for p in m["beats"] if p < 2.1]
    for p in m["beats"]:
        if p > 0.1:
            dot = (np.abs(m["climb"] - p) < 0.075 + 0.02 * s.drive) & ~m["low"]
            rgb[dot] = (1 - 0.55 * falling) * (1 - 0.3 * p) * c["heart"]

    # --- the peach wave, out of the bag and over the top
    m["waves"] = [p + beats * 0.62 for p in m["waves"] if p < 1.7]
    for p in m["waves"]:
        gone = m["climb"] - m["bag"] - p
        warm = np.clip(1 + gone / 0.42, 0, 1) * (gone < 0)
        warm = np.where(m["climb"] > m["bag"], warm, 0) * np.clip(1.9 - p, 0, 1) * 0.9
        rgb += warm[:, None] * c["peach"]

    # --- the bag itself
    if m["bag"] > 0.02:
        dent = m["bag"] * (1 - 0.10 * m["sigh"])
        inside = y < dent
        cloth = np.where(m["panel"], 0.38 + 0.42 * ear.rumble, 0.06)
        cloth = np.where(y > dent - 0.06, 1.0, cloth) * inside * alive
        rgb *= (~inside)[:, None]
        rgb += cloth[:, None] * c["bag"]
        rgb[m["vents"]] = m["sigh"] * 0.95 * c["air"]
    rgb *= s.light

    # --- the figure, always the brightest
    glow = alive * max(0.25, s.hero_light) * (0.7 + 0.3 * h.level)
    if m["stand"] > 0.05:
        x = f.state["at"].x[m["rail"]]
        man = np.abs(x - 0.55 * np.sin(m["pace"])) < 0.13 + 0.07 * h.level
        rgb[m["rail"][man]] = m["stand"] * glow * c["figure"]
    if m["stand"] < 0.95:
        half = 0.065 + 0.035 * h.level
        for part, power in ((m["hands"], 1.0), (m["backs"], 0.45)):
            arm = part[np.abs(y[part] - m["body"] - 0.05) < half]
            rgb[arm] = (1 - m["stand"]) * glow * power * c["figure"]
    if landed and s.since % 32 > 28:                     # thumb up
        rgb[m["thumb"]] = glow * c["figure"]
    np.clip(rgb, 0, 1, out=rgb)
