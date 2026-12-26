"""A peacock butterfly asleep in a cold attic. Shut, its wings are two ragged soot-brown scraps on the
front posts, trembling a little with the tune, while a mouse's shadow noses along the moonlit floor.
On the beat the scraps crack open and show a slit of blue. At the drop the wings slam open across the
front: brick red, with huge staring eyes of violet-blue and cream. They shut and open bang on the kick,
with new eyes in new places every time: diagonal pairs, whole wings flapping, then eyes along the edges.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Peacock", "artist": "7 Minutes Dead", "bpm": 120.0, "seconds": 315}
SWATCHES = {"brick": "#d42408", "violet": "#3a22ff", "cream": "#ffdc96", "soot": "#7a3010", "moon": "#6f93c8"}
KNOBS = {"eyes": Knob(1.0, 0.7, 1.4)}
PADS = {"startle": Pad("fire", "violet")}
# Four corners of the front, then the middles of its four sides
EYES = np.array([(-1, -1), (-1, 1), (1, -1), (1, 1), (-1, 0), (1, 0), (0, 1), (0, -1)], float)
# Which eyes take turns: diagonal pairs, left wing and right wing, posts and rails
TURNS = [([0, 3], [1, 2]), ([0, 1], [2, 3]), ([4, 5], [6, 7]), ([1, 3], [0, 2])]


def setup(cube):
    at = Place(cube)
    half = float(np.abs(cube.xyz).max())
    spots = np.column_stack((EYES * half * 0.93, np.full(8, half * 0.93)))
    far = np.linalg.norm(np.asarray(cube.xyz)[:, None] - spots[None], axis=2) / (2 * half)
    front = at.z > 0.6
    # The folded wing: a triangle on each front post, widest at the shoulder, with a torn edge
    torn = (0.10 * np.sin(at.y * 23) + 0.07 * np.sin(at.y * 41 + 1) + 0.16 * at.lane).astype(np.float32)
    return {"hero": Hero("lead", 330, 1200), "score": Score(), "at": at, "far": np.ascontiguousarray(far.T, np.float32),
            "torn": torn, "front": front, "floor": np.flatnonzero(front & (at.y < -0.7)),
            "post": np.flatnonzero(front & (np.abs(at.x) > 0.7)), "side": np.sign(at.x).astype(np.float32),
            "wide": np.full(8, 0.02), "turn": 0, "mouse": -0.8, "goal": -0.8, "pause": 0.0, "bolt": 0.0,
            "beam": 0.0, "shake": 0.0, "glint": 0.0, "startle": 9.0, "crack": 0.0, "comb": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats, wide = s.ear, dt / s.span, st["wide"]
    if f.discontinuity:
        wide[:] = 0.02
    if s.drop or f.pad["startle"].pressed:
        st["startle"] = 0.0
        st["turn"] = 0
    st["startle"] += beats
    st["beam"] += beats
    awake = float(np.clip(1.4 * s.storm - 0.2, 0, 1)) if st["startle"] > 4 else 1.0
    loud = s.drive

    # --- wings: each kick opens one set of eyes and shuts the other
    if ear.beat:
        st["turn"] += 1
    if ear.kick:
        st["crack"] = 1.0
    st["crack"] *= np.exp(-beats / 0.45)
    if h.note:
        st["shake"], st["glint"] = 1.0, 1.0
    st["shake"] *= np.exp(-beats / 0.5)
    st["glint"] *= np.exp(-beats / 0.6)
    st["comb"] += beats * (0.15 + 0.8 * h.level)
    size = f.knob["eyes"]
    goal = np.full(8, 0.0)
    if awake > 0.35:
        sets = TURNS[(s.scene + max(0, s.drops - 1)) % 4]
        slow = 2 if s.scene % 4 == 3 else 1
        now = sets[(st["turn"] // slow) % 2]
        other = sets[(st["turn"] // slow + 1) % 2]
        goal[other] = 0.17
        goal[now] = (0.60 + 0.10 * st["crack"] + 0.05 * ear.rumble) * size
        if st["startle"] < 3:  # the slam: every corner at once
            goal[:] = 0.0
            goal[:4] = 0.52 * size
    elif loud > 0.4:  # not awake yet, but it cracks open on the kick
        a = st["turn"] // 8 % 2
        goal[[0 + a, 3 - a]] = 0.09 + 0.17 * st["crack"]
        goal[[1 - a, 2 + a]] = 0.05 + 0.08 * st["crack"]
    rate = np.where(goal > wide, 0.07, 0.16)
    wide += (goal - wide) * (1 - np.exp(-beats / rate))
    np.maximum(wide, 0.02, out=wide)
    some = np.flatnonzero(wide > 0.03)
    if len(some):
        q = (st["far"][some] * (1 / wide[some, None]).astype(np.float32)).min(axis=0)
    else:
        q = np.full(len(rgb), 9.0, np.float32)
    lit = np.flatnonzero(q < 1.06)
    q = q[lit]
    open_ = np.clip(wide.max() * 6 - 0.4, 0, 1)
    vein = (q * 4.6 - 0.25 * st["beam"]) % 1.0 < 0.74
    field = ((q > 0.50) & (q < 1.0) & vein) * (0.50 + 0.5 * st["crack"])
    ring = ((q > 0.30) & (q < 0.43)) * (0.75 + 0.25 * st["glint"]) * (0.25 + 0.75 * awake)
    iris = (q < 0.27) * (0.8 + 0.2 * ear.thump)
    red = c["brick"] * max(awake, 0.35) + c["soot"] * (1 - max(awake, 0.35))
    eyes = field[:, None] * red + ring[:, None] * c["cream"] + iris[:, None] * c["violet"]
    eyes = eyes * open_

    # --- the attic: only when the wings are shut
    shut = 1 - awake
    if shut > 0.03:
        quiet = shut * (1 - 0.6 * loud)
        # moonlight through a crack, creeping over the floor and up the far side
        sway = 0.75 * np.sin(st["beam"] * 0.05)
        beam = np.abs(g.x * 0.8 + g.y * 0.45 - sway) < 0.15 + 0.05 * ear.voice
        rgb += (beam * quiet * (0.35 + 0.45 * ear.voice))[:, None] * c["moon"]
        # the folded wings, trembling
        post = st["post"]
        y = g.y[post] + 0.05 * st["shake"] * np.sin(st["beam"] * 40) * st["side"][post]
        long_ = 0.16 + 0.26 * h.level + 0.10 * ear.voice
        scrap = np.abs(y - 0.15 * st["side"][post]) < long_ + st["torn"][post]
        rasp = (y * 3.2 + st["side"][post] * st["comb"]) % 1.0 < 0.72
        rgb[post] += (scrap * rasp * shut * (0.45 + 0.55 * st["shake"]))[:, None] * c["soot"] * 1.3
        slit = np.abs(y - 0.15 * st["side"][post]) < 0.13 * st["glint"]
        rgb[post] += (slit * shut * st["glint"])[:, None] * c["violet"]
    # --- the floor and the mouse's shadow
    floor = st["floor"]
    st["pause"] -= beats
    if st["pause"] < 0 and shut > 0.5:
        st["pause"] = 4.0
        st["goal"] = st["goal"] + 0.22 if st["goal"] < 0.65 else -0.85
    st["bolt"] = 1.0 if shut < 0.5 else 0.0
    to = 1.6 if st["bolt"] else st["goal"]
    st["mouse"] += (to - st["mouse"]) * (1 - np.exp(-beats / (0.25 if st["bolt"] else 0.5)))
    if shut > 0.03:
        gap = g.x[floor] - st["mouse"]
        shade = (gap > -0.2) & (gap < 0.17) | (gap > -0.42) & (gap < -0.2) & (g.lane[floor] > 0.5)
        rgb[floor] += (~shade * shut * (0.22 + 0.12 * ear.thump))[:, None] * c["moon"]
        eye = np.abs(gap - 0.07) < 0.025
        rgb[floor] += (eye * shut * 0.9)[:, None] * c["cream"]
    rgb[lit] = rgb[lit] * (1 - open_) + eyes
    rgb *= s.light
    # what stays lit as it holds its breath: one slit of blue on each front post
    last = (np.abs(g.y) < 0.12) & st["front"] & (np.abs(g.x) > 0.7)
    if s.light < 0.9:
        rgb[last] += c["violet"] * (1 - s.light) * s.hero_light
