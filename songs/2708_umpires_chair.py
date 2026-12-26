"""The umpire's high chair. A ladder of white rungs climbs one front post to a small hard box at the top, whose
gaze snaps left and right with every word. Below, brick red strokes slam in from the left on the kick and bottle
green ones from the right on the snare, each landing nearer the chalk in the middle. Then a puff of white on the
line, and silence. The drop is the ruling: a long white arm swings down flat across the roof, the losing half of
the court is struck off, and the winner's half beats outward from the chalk until the next ruling turns it over.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, ball, box, inside

API = 1
SONG = {"title": "1-01_arbiter_feat_pav4n", "artist": "", "bpm": 174.0, "seconds": 246}
SWATCHES = {"brick": "#e0220c", "bottle": "#00a83c", "chalk": "#fff6e4"}


def setup(cube):
    g = Place(cube)
    top = np.array([-1.3, 1.3, 1.3], np.float32)
    return {"hero": Hero("voice", 250, 1400), "score": Score(), "at": g,
            "ladder": (g.post & (g.x < -0.5) & (g.z > 0.5)) | (g.corner & (g.near == 1)),
            "perch": inside(box(cube.xyz - top, 0.36, 0.36, 0.36), 0.02),
            "chalk": (np.abs(g.x) < 0.045).astype(np.float32),
            "puff": ball(cube.xyz - np.array([0, -1.3, 1.3], np.float32), 0.0),
            "front": np.where(g.z > -0.5, 1.0, 0.55).astype(np.float32),
            "clump": cube.rng.random(cube.n // 5 + 1)[np.arange(cube.n) // 5],
            "stain": [np.zeros(cube.n, np.float32), np.zeros(cube.n, np.float32)],
            "blows": [], "count": 0, "climb": 0.0, "gaze": 1.0, "look": 1.0, "arm": 99.0, "side": 1,
            "ruled": 0, "push": 0.0, "pushed": 0.0, "bass": 0.0, "dust": 9.0, "armed": True}


def render(f, rgb):
    m, g, h, c = f.state, f.state["at"], f.state["hero"], f.colour
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["blows"].clear()
        m["stain"][0][:] = m["stain"][1][:] = 0
        m.update(count=0, climb=0.0, arm=99.0, dust=9.0, armed=True)
    alive = min(1.0, 3 * f.energy)
    ruling = float(np.clip(s.storm * 1.6 - 0.5, 0, 1)) if s.drops else 0.0
    m["bass"] += (ear.rumble - m["bass"]) * (1 - np.exp(-beats / 0.2))

    # --- the rally: each blow flies in from its own side and stops nearer the line
    for who, hit in ((0, ear.kick), (1, ear.snap)):
        if hit:
            m["count"] += 1
            land = 0.80 - 0.78 * (m["count"] % 24) / 23
            m["blows"].append([who, 0.0, land, 1 if m["count"] % 4 < 2 else -1])
    m["blows"] = [b for b in m["blows"] if b[1] < 0.9][-4:]
    for stain in m["stain"]:
        stain *= np.exp(-beats / (0.35 + 0.2 * s.drive))
    for b in m["blows"]:
        b[1] += beats
        who, age, land, lean = b
        go = min(1.0, age / 0.3)
        at = 1.5 - (1.5 - land) * go * go
        u = g.x * (1 if who else -1) - 0.32 * lean * g.y
        wide = 0.26 + 0.26 * s.drive
        hit = np.clip((u - at) * 25, 0, 1) * np.clip((at + wide - u) * 25, 0, 1)
        hit *= (g.x * (1 if who else -1) > 0.03) * m["front"] * np.exp(-max(0.0, age - 0.3) / 0.35)
        low = 1.0 if s.drive > 0.5 and s.drops else g.y < -0.3  # only on the floor before the first ruling and in a lull
        np.maximum(m["stain"][who], hit * low, out=m["stain"][who])
    keep = (1 - 0.95 * ruling) * alive
    for who, name in ((0, "brick"), (1, "bottle")):
        rgb += (m["stain"][who] * keep)[:, None] * c[name]
        # each player's end of the floor, so the court is never empty
        end = (g.x * (1 if who else -1) > 0.35) & (g.y < -0.86) & (g.z > -0.4)
        rgb += (end * 0.24 * keep)[:, None] * c[name]

    # --- the ruling: the winner's half beats outward from the chalk, the other is struck off
    if s.drop or (ruling > 0.5 and s.since < 900 and int(s.since // 16) != m["ruled"]):
        m["ruled"] = int(s.since // 16)
        m["side"] = -m["side"] if s.since > 1 else (1 if s.drops % 2 else -1)
        m["arm"] = 0.0
    m["arm"] += beats
    if ruling > 0.01:
        if ear.kick or ear.snap:
            m["push"] += 0.5
        m["pushed"] += (m["push"] - m["pushed"]) * (1 - np.exp(-beats / 0.12))
        out = g.x * m["side"]
        name = "bottle" if m["side"] > 0 else "brick"
        # square brackets growing out of the middle of the line, one step for each stroke
        far = np.maximum(np.abs(g.y) * 0.9, out)
        band = (far * 1.7 - m["pushed"]) % 1.0 < 0.40 + 0.18 * m["bass"]
        won = (out > 0.05) & band
        rgb += (won * ruling * alive * m["front"] * (0.72 + 0.28 * max(ear.thump, ear.crack)))[:, None] * c[name]
        # the loser: one thin crossed-out line, no more
        lost = (out < -0.05) & (np.abs(g.y + g.x * m["side"] * 0.9 + 0.1) < 0.07)
        rgb += (lost * 0.5 * ruling * alive)[:, None] * c["brick" if m["side"] > 0 else "bottle"]
    rgb *= s.light

    # --- the chair, its box and its gaze, above everything
    m["climb"] = min(1.0, m["climb"] + beats / 24 * (alive > 0.3))
    rungs = m["ladder"] & ((g.up * 9) % 1.0 < 0.42) & (g.up < m["climb"])
    chair = alive * s.hero_light
    white = rungs * (0.55 + 0.45 * h.level) + m["perch"] * (0.35 + 0.65 * h.shine) * (m["climb"] > 0.9)
    if h.note:
        m["gaze"] = -m["gaze"]
    m["look"] += (m["gaze"] - m["look"]) * (1 - np.exp(-beats / 0.07))
    eye = np.abs(g.x - 0.62 * m["look"]) < 0.17 + 0.12 * h.level  # what it's looking at, on the front rails
    white = white + eye * (g.z > 0.8) * (np.abs(g.y) > 0.85) * h.shine * (1 - 0.6 * ruling) * (m["climb"] > 0.9)
    white = white + m["chalk"] * (0.35 + 0.65 * ear.crack) * (g.z > 0) * s.light

    # --- the arm: a hand of light from the top of the chair, slammed down flat across the roof
    if ruling > 0.01 and m["arm"] < 90:
        swing = min(1.0, m["arm"] / 0.7)
        angle = -1.45 * (1 - swing) ** 2
        dx, dy = g.x + 1.0, g.y - 0.97
        along = dx * np.cos(angle) + dy * np.sin(angle)
        off = np.abs(dy * np.cos(angle) - dx * np.sin(angle))
        reach = 2.3 if m["arm"] < 12 else 2.3 - 1.7 * min(1.0, (m["arm"] - 12) / 4)
        arm = (off < 0.13) & (along > -0.1) & (along < reach)
        white = white + arm * ruling * (0.62 + 0.38 * np.exp(-m["arm"] / 2)) * m["front"]

    # --- a puff of chalk right on the line, just before the call
    if s.togo > 8:
        m["armed"] = True
    if s.togo < 3.0 and m["armed"]:
        m["armed"], m["dust"] = False, 0.0
    m["dust"] += beats
    if m["dust"] < 3:
        size = 0.25 + 0.6 * (1 - np.exp(-m["dust"] / 0.6))
        dust = (m["puff"] < size) & (m["clump"] > 0.25 + 0.25 * m["dust"])
        rgb += (dust * np.exp(-m["dust"] / 0.8) * 0.8)[:, None] * c["chalk"]
    white = np.clip(white, 0, 1) * chair
    rgb *= (1 - 0.9 * white)[:, None]
    rgb += white[:, None] * c["chalk"]
