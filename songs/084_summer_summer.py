"""Rio by boat. You're on the deck: the cube rides on a turquoise waterline that rocks with the swell.

Four ideas. The PAPER UMBRELLA is the hero: a tilted, scalloped cone that only shows where the
frame cuts it. It spins on top, and each note of the tune turns it a rib and lights one paper gore.
The WAKE: a kick splits off the bow corner as two foam dots that run round both sides and meet
at the stern. The AWNINGS: striped cloths that unroll down one side and roll up on the other with
the snare. The SUN: a low disc wandering round the horizon over its own broken reflection.
Intro: a bare waterline and single gores. Breakdown: engine off, sun and swell. First drop: the
umbrella bursts out of the water and flies to the top. Second: it has a twin, its reflection
upside down in the bay, and later it tips over and rolls through the cube like a wheel.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "06 - Summer Summer (feat. makoto & DJ Marky)", "artist": "", "bpm": 175, "seconds": 223}
SWATCHES = {"bay": "#00b8b0", "deep": "#003f8c", "coral": "#ff2b4e", "paper": "#ffe2a8",
            "mango": "#ff8a00", "leaf": "#2fc21c", "foam": "#b8fff0"}
KNOBS = {"swell": Knob(1.0, 0.0, 2.0), "spin": Knob(1.0, 0.0, 2.5), "stripes": Knob(1.0, 0.0, 1.3)}
PADS = {"umbrella": Pad("fire", "coral"), "awnings": Pad("hold", "mango")}
TAU = 2 * np.pi
GORES = 8


def setup(cube):
    x, y, z = np.array(cube.xyz, np.float32).T.copy()
    at = Place(cube)
    low = y < -1.0
    return {
        "hero": Hero("lead", 330, 1250), "score": Score(), "at": at,
        "xyz": np.array(cube.xyz, np.float32), "x": x, "y": y, "z": z,
        # 0 at the bow corner, 1 at the stern, the same down both sides of the hull
        "hull": np.where(low, (x + z + 2.6) / 5.2, 9.0).astype(np.float32),
        "low": low, "turn": 0.0, "goal": 0.0, "clock": 0.0, "wakes": [], "gores": np.zeros(GORES),
        "roll": np.zeros(4), "side": 0, "burst": 99.0, "flap": 0, "snaps": 0, "last": 0, "calm": 0.0,
    }


def umbrella(q, pos, yaw, pitch, roll, turn, thick, slope=0.42):
    """Which gore each light is on, and whether the paper is there. Its rim is scalloped."""
    p = turned(q["xyz"], yaw, pitch, roll, pos)
    r = np.hypot(p[:, 0], p[:, 2])
    a = (np.arctan2(p[:, 2], p[:, 0]) / TAU * GORES + turn) % GORES
    part = a % 1.0
    top = 0.62 - slope * r  # the skin, dropping away from the pin
    hang = thick * (0.35 + 1.1 * np.sin(np.pi * part))
    d = np.maximum(p[:, 1] - top - 0.13, top - hang - p[:, 1])
    lit = np.clip(0.5 - d / 0.03, 0, 1)
    rib = np.clip((np.minimum(part, 1 - part) - 0.05) / 0.03, 0, 1)
    return lit * rib, a.astype(int) % GORES


def paint(rgb, mask, colour):
    """Lay something solid over what's there."""
    on = np.flatnonzero(mask > 0.01)
    m = np.minimum(np.asarray(mask[on], np.float32), 1)[:, None]
    rgb[on] = rgb[on] * (1 - m) + m * colour


def render(f, rgb):
    q, c, k = f.state, f.colour, f.knob
    h, g = q["hero"], q["at"]
    s = q["score"].follow(f, h)
    ear, x, y, z = s.ear, q["x"], q["y"], q["z"]
    if f.discontinuity:
        q["wakes"].clear()
        q["burst"], q["gores"][:], q["roll"][:] = 99.0, 0.0, 0.0
    way = 0 if f.freeze else -1 if f.reverse else 1
    beats = f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    q["clock"] += way * beats * (0.35 + 0.65 * alive)
    t = q["clock"] = float(q["clock"])
    raging = s.storm > 0.5
    second = s.drops >= 2
    scene = int(s.scene) % 3 if raging else -1
    q["calm"] += (float(s.drive < 0.5) - q["calm"]) * (1 - np.exp(-beats / 3))
    calm = q["calm"] = float(q["calm"])

    if s.drop or f.pad["umbrella"].pressed:
        q["burst"] = 0.0
        q["roll"][:] = 0.0  # every awning snaps shut: only the umbrella lands
        q["wakes"].clear()
    q["burst"] += beats
    burst = q["burst"]

    # --- the bay: a rocking line, with broken light under it
    rock = float(0.20 * k["swell"] * np.sin(t * TAU / 16)) * x + float(0.20 * k["swell"] * np.cos(t * TAU / 24)) * z
    sea = -0.62 + float(0.10 * np.sin(t * TAU / 8)) + rock
    under = sea - y
    line = np.clip(1.5 - np.abs(under) / 0.06, 0, 1)
    rgb += (line * (0.55 + 0.40 * alive))[:, None] * c["bay"]
    glint = np.sin(5.1 * x + 2.3 * z + t * 0.8) * np.sin(4.3 * z - 3.1 * x - t * 0.55 + 7 * y)
    glint = np.clip((glint - 0.74) / 0.08, 0, 1) * (under > 0.06)
    rgb += (glint * (0.22 + 0.45 * ear.air * (1 - calm)))[:, None] * (0.6 * c["bay"] + 0.4 * c["deep"])

    # --- the sun and its path on the water, when the engine is off or in the third scene
    sun = max(calm, 1.0 if scene == 2 else 0.0) * alive
    if sun > 0.02:
        # It rests behind each post in turn and slides on to the next
        u = t / 16
        slide = float(np.clip((u % 1 - 0.7) / 0.3, 0, 1))
        a = (np.floor(u) + slide * slide * (3 - 2 * slide)) * TAU / 4 + TAU / 8
        side = x * float(-np.sin(a)) + z * float(np.cos(a))
        front = (x * float(np.cos(a)) + z * float(np.sin(a))) > 0.5
        height = 0.02 + 0.35 * min(1.0, s.calm / 48) + 0.8 * min(1.0, 4 * ear.lift) * calm
        disc = np.hypot(side, y - height) < 0.62
        paint(rgb, (disc & front & (y > sea + 0.05)) * sun, c["mango"])
        wide = 0.45 + 0.25 * np.sin(9 * y + t * 1.7)
        dash = front & (np.abs(side) < wide) & (np.sin(26 * y + t * 1.4) > 0.1) & (under > 0.05)
        paint(rgb, dash * sun * 0.85, 0.6 * c["mango"] + 0.4 * c["paper"])

    # --- the wake: two dots from the bow, meeting at the stern
    if ear.kick and (s.opened >= 8 or raging):
        q["wakes"] = q["wakes"][-3:] + [0.0]
    q["wakes"] = [w + beats / 2.0 for w in q["wakes"] if w < 1.15]
    for w in q["wakes"]:
        d = w - q["hull"]
        dot = np.clip(1.5 - np.abs(d) / 0.035, 0, 1)
        tail = np.where((d > 0) & (d < 0.22), (1 - d / 0.22) ** 2, 0) * (np.sin(q["hull"] * 190) > 0)
        rgb += (dot * 0.9 * (1 - 0.7 * calm))[:, None] * c["foam"]
        rgb += (tail * 0.5 * (1 - calm))[:, None] * c["bay"]

    # --- awnings: one side unrolls as another rolls up
    if ear.snap:
        q["snaps"] += 1
        q["flap"] ^= 1
        if q["snaps"] % 2 == 0:
            q["side"] = (q["side"] + 1) % 4
    show = f.pad["awnings"].held or scene == 1 and burst > 8 or (not raging and s.opened >= 32 and calm < 0.5)
    both = scene == 1 and second
    for i in range(4):
        want = float(show and (i == q["side"] or both and i == (q["side"] + 2) % 4))
        q["roll"][i] += (want - q["roll"][i]) * (1 - np.exp(-beats / (0.18 if want else 0.35)))
        out = float(q["roll"][i])
        if out < 0.03:
            continue
        face, along = ((x, z), (z, x), (-x, z), (-z, x))[i]
        stripe = np.floor((along + 1.3) / 0.29 + 0.8 * (1.3 - y) / 0.29 + q["flap"]).astype(int) % 2
        hem = 1.3 - 1.35 * out + 0.09 * np.sin(along * 22 + t * 3)
        cloth = (face > 1.0) & (y > hem) & (y < 1.4)
        tint = (c["mango"], c["leaf"], c["coral"], c["leaf"])[i]
        power = 0.75 * k["stripes"] * (1.0 if raging else 0.45) * (0.75 + 0.25 * ear.crack)
        paint(rgb, (cloth & (stripe == 0)) * power, tint)
        paint(rgb, (cloth & (stripe == 1)) * power * 0.8 * out, c["paper"] if i % 2 == 0 else c["deep"])
    rgb *= s.light * (1 - 0.35 * h.shine)

    # --- the umbrella, last and brightest
    if h.note:
        q["goal"] += way
        q["last"] = int(3 * h.pitch) * 2 + (q["last"] + 3) % 2
        q["last"] %= GORES
        q["gores"][q["last"]] = 1.0
    q["gores"] *= np.exp(-beats / 1.1)
    q["gores"][q["last"]] = max(q["gores"][q["last"]], h.level * h.shine)
    # It drifts by itself and a note kicks it round by a rib
    q["goal"] += way * beats * k["spin"] * (0.5 if raging else 0.12)
    q["turn"] += (q["goal"] - q["turn"]) * (1 - np.exp(-beats / 0.25))
    if abs(q["turn"]) > 4096:
        wrap = 4096 * np.sign(q["turn"])
        q["goal"], q["turn"] = q["goal"] - wrap, q["turn"] - wrap
    turn = q["turn"] = float(q["turn"])
    sway = t * TAU / 16
    pitch, roll = 0.20 * np.sin(sway), 0.20 * np.cos(sway)
    rise = 1 - (1 - min(1.0, burst / 2.0)) ** 2
    height = 1.05 - 2.55 * (1 - rise)
    thick = (0.44 if raging else 0.34) + 0.2 * (1 - rise)
    paper = (0.72 + 0.28 * float(ear.thump)) * s.storm if raging or burst < 8 else 0.0
    poses = [((0, height, 0), pitch, roll, turn, thick, 0.42)]
    if burst > 8 and raging and second and scene == 1:
        # over on its side, rolling from one end of the boat to the other
        poses = [((0, 0, 1.25 * np.sin(t * TAU / 16) - 0.1), np.pi / 2, 0.12 * np.sin(sway), 1.5 * turn, 0.42, 0.30)]
    elif raging and second and burst > 2:
        poses.append(((0, -1.05, 0), np.pi - pitch, roll, -turn, 0.30, 0.42))
    for n, (pos, pi, ro, tu, th, slope) in enumerate(poses):
        lit, gore = umbrella(q, pos, 0.0, pi, ro, tu, th, slope)
        dim = 0.7 if n else 1.0
        if paper:
            odd = gore % 2
            tint = c["coral"] if n == 0 else c["bay"]
            paint(rgb, lit * (odd == 0) * paper * dim * s.light, tint)
            paint(rgb, lit * (odd == 1) * (0.42 * paper + 0.4 * np.exp(-burst / 2)) * dim * s.light, c["mango"])
        hot = lit * np.clip(q["gores"][gore] * 1.15, 0, 1) * dim * s.hero_light * alive
        paint(rgb, hot, c["paper"] if raging else 0.55 * c["paper"] + 0.45 * c["coral"])
    # The splash it left behind falls back down the posts
    if burst < 5:
        fall = 1.3 - 2.0 * (burst / 4) ** 2
        drops = (g.lane < 0.65) & (y < min(fall, height)) & (np.sin(17 * y + 40 * g.lane + 5 * burst) > 0.55)
        rgb += (drops * np.exp(-burst / 2.5) * s.light)[:, None] * c["foam"]
    np.clip(rgb, 0, 1, out=rgb)
