"""The easy way home from the moon, engine off. One warm white dot coasts along a figure of eight
drawn on the frame: up the front, over the top, slower and slower round the back, then home down
the other side, leaving a rose ribbon. A powder-blue moon turns behind it as a hard-edged crescent.
The drop is coming round from behind: the dark side slides off and the whole eight lights peach
ahead of the dot. Then more ships follow, two fly to meet each other, and the earth rises in front.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Loving You Is Easy - S.P.Y Remix", "artist": "Camo & Krooked", "bpm": 172.0, "seconds": 323}
SWATCHES = {"ship": "#fff0d2", "rose": "#ff3f78", "peach": "#ff8a3c", "moon": "#6fb4ff"}
KNOBS = {"coast": Knob(1.0, 0.3, 2), "moon": Knob(1.0, 0, 1.5)}
WAY = [1, 3, 7, 6, 2, 3, 7, 5, 1]  # both halves of the eight share the top front edge
LAP = 8.0


def setup(cube):
    g = Place(cube)
    place = np.full((2, cube.n), np.nan, np.float32)
    for i, (a, b) in enumerate(zip(WAY, WAY[1:])):
        idx, gone = cube.route(a, b)
        spare = np.isnan(place[0, idx])
        place[0, idx[spare]] = i + gone[spare]
        place[1, idx[~spare]] = i + gone[~spare]
    on = ~np.isnan(place[0])
    place = np.where(np.isnan(place), np.where(np.isnan(place[:1]), 0, place[:1]), place)
    return {"hero": Hero("voice", 300, 1000), "score": Score(), "at": g, "place": place.astype(np.float32), "on": on,
            "corners": np.asarray(cube.corner_xyz), "xyz": np.asarray(cube.xyz, np.float32),
            "head": 0.3, "moon": 0.0, "ahead": 0.0, "rings": [], "flare": 0.0, "kicks": 0, "push": 0.0, "dash": 0.0}


def where(st, p):
    i = int(p % LAP)
    a, b = st["corners"][WAY[i]], st["corners"][WAY[i + 1]]
    return a + (b - a) * (p % 1)


def render(f, rgb):
    st, c, g, h = f.state, f.colour, f.state["at"], f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["rings"].clear()
        st.update(ahead=0.0, flare=0.0, push=0.0)
    alive = 0.25 + 0.75 * min(1.0, 3 * f.energy)
    storm, soon = float(np.clip((s.storm * s.drive - 0.4) / 0.4, 0, 1)), float(np.clip(1 - s.togo / 8, 0, 1))
    scene = s.scene % 4 if s.drops else 0
    if s.drops % 2 == 0:
        scene = (scene + 1) % 4

    # Gravity does the driving: slow at the back, quick coming home
    if ear.beat and s.drive > 0.3:
        st["push"] = 1.0
        st["kicks"] += 1
    st["push"] *= np.exp(-beats / 0.5)
    back = 0.5 - 0.5 * np.cos(TAU * np.clip((st["head"] % LAP - 1.5) / 4, 0, 1))
    st["head"] += beats * f.knob["coast"] * (0.20 + 0.28 * s.drive + 0.35 * st["push"] * storm) * (1 - 0.45 * back)
    if s.drop:
        st["head"] = np.floor(st["head"] / LAP) * LAP + 5.0  # out from behind, onto the front
        st["ahead"] = 0.0
    st["ahead"] = min(LAP, st["ahead"] + beats * 4) if storm > 0.3 else st["ahead"] * np.exp(-beats / 3)
    twin = [4.0, 2.0, 8.0, 4.0][scene] if storm > 0.3 else 4.0  # its shadow keeps it company, half a lap away
    st["dash"] += beats * (0.25 + 0.5 * storm)
    head, on = st["head"], st["on"]

    # --- the moon: a crescent with one hard side, always turning ---
    st["moon"] += beats * (TAU / 32) * (1 + 1.0 * storm)
    m = st["moon"]
    side = g.x * np.cos(m) + (0.75 * g.z + 0.25 * g.y) * np.sin(m)
    fat = (0.16 + 0.16 * ear.rumble * s.drive + 0.14 * storm) * (1 - 0.6 * soon)
    crescent = ((side > 0.98 - fat * (1.1 - 0.6 * g.y**2)) & (side < 1.4))
    second = (side < -0.98 + fat * (1.1 - 0.6 * g.y**2)) & (storm > 0.5) & (scene == 1)
    glow = (0.26 + 0.42 * ear.thump * s.drive) * (g.z > -0.6) * f.knob["moon"] * alive
    rgb += c["moon"] * ((crescent | second) * glow)[:, None]

    # --- the ribbon behind, and in the drop the road ahead ---
    apart = twin
    place = st["place"]
    long = (2.6 if apart == LAP else 0.42 * apart) * (1 - 0.6 * soon)
    ribbon, dots = np.zeros(g.n, np.float32), np.zeros(g.n, np.float32)
    for p in place:
        behind = (head - p) % apart
        ribbon = np.maximum(ribbon, (behind < long) * (1 - 0.5 * behind / long))
        gap = np.minimum(behind, apart - behind)
        dots = np.maximum(dots, np.clip(2 - gap / (0.07 + 0.04 * st["flare"]), 0, 1))
    if scene == 2 and storm > 0.3:  # one comes the other way
        for p in place:
            behind = (p + head) % LAP
            ribbon = np.maximum(ribbon, (behind < 2) * (1 - 0.3 * behind))
            dots = np.maximum(dots, np.clip(2 - np.minimum(behind, LAP - behind) / 0.09, 0, 1))
    front = 0.62 + 0.38 * (g.z > 0.5)
    rgb += c["rose"] * (ribbon * on * front * (0.42 + 0.20 * h.level + 0.18 * ear.thump * s.drive) * alive)[:, None]
    if st["ahead"] > 0.05:
        reach = np.minimum((place[0] - head) % LAP, (place[1] - head) % LAP) < st["ahead"]
        lamps = (place[0] * 3 - st["dash"]) % 1 < 0.24 + 0.26 * ear.thump
        rgb += c["peach"] * (reach * lamps * (ribbon == 0) * on * (g.z > -0.6) * (0.75 + 0.35 * ear.thump) * storm * (1 - 0.7 * soon))[:, None]

    # --- earthrise: a great ball climbing the front with every bar ---
    if scene == 3 and storm > 0.05:
        up = -1.7 + 1.5 * ((st["kicks"] % 16 + 1 - st["push"]) / 16)
        ball = np.sqrt(g.x**2 + (g.y - up) ** 2 + 0.3 * (g.z - 1) ** 2) - 1.0
        rgb += c["moon"] * ((ball < 0) * (g.z > 0) * 0.55 * storm)[:, None]
        rgb += c["ship"] * (np.clip(2 - np.abs(ball) / 0.06, 0, 1) * (g.z > 0) * 0.8 * storm)[:, None]

    # --- the snare: the sides of the front answer each other ---
    if ear.crack > 0.05 and s.drive > 0.3:
        flip = 1 if st["kicks"] % 4 < 2 else -1
        bar = (g.x * flip > 0.75) & (g.z > 0.6) & (np.abs(g.y) < 0.25 + 0.75 * (1 - ear.crack))
        rgb += c["peach"] * (bar * ear.crack * 1.0 * s.drive)[:, None]
    rgb *= (1 - 0.3 * h.shine) * s.light

    # --- the ship, and the ripple each sung note sends out from it ---
    if h.note:
        st["flare"] = 1.0
        st["rings"] = st["rings"][-1:] + [[0.0, where(st, head)]]
    st["flare"] *= np.exp(-beats / 0.9)
    for ring in st["rings"]:
        ring[0] += beats * 0.85
        if ring[0] < 2.2:
            far = np.sqrt(np.square(st["xyz"] - ring[1].astype(np.float32)).sum(axis=1))
            shell = np.clip(2 - np.abs(far - ring[0]) / 0.05, 0, 1) * (ring[0] < 1.6)
            rgb += c["rose"] * (shell * front * (1 - ring[0] / 2.2) * 0.9 * alive * s.hero_light)[:, None]
    rgb += c["ship"] * (dots * on * (0.95 + 0.6 * st["flare"]) * alive * s.hero_light)[:, None]
