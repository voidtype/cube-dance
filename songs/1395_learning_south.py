"""A small indigo bird learning which way is south. It stands on an ink pad in the bottom front corner of a cream
paper funnel and hops up the same post again and again, a hop for each clear note, leaving blue-black prints left,
right, left, with its eye on one warm star in the opposite top corner. When the drums come a whole flock's prints
leap toward that star on every kick and two pale wings snap open on the snare. At the drop somebody moves the
star: everything spins, flutters, overshoots, and streams off to wherever it has gone.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Celestial", "artist": "Pola & Bryson", "bpm": 174.0, "seconds": 278}
SWATCHES = {"indigo": "#2a24ff", "violet": "#7a3cff", "cream": "#ffe2b0", "star": "#ffd27a", "wing": "#a9d4ff"}
SKY = [7, 5, 1, 3]  # the front corners in turn: where the star can be
TAU = 2 * np.pi


def setup(cube):
    g = Place(cube)
    spots = np.asarray(cube.corner_xyz, np.float32)[SKY]
    funnel = np.abs(np.abs(g.x) - (0.12 + 0.36 * (g.y + 1))) < 0.05
    return {"hero": Hero("lead", 320, 1100), "score": Score(), "at": g, "xyz": cube.xyz.astype(np.float32),
            "foot": g.run % 2, "spots": spots, "aim": np.arctan2(spots[:, 1], spots[:, 0]),
            "angle": np.arctan2(g.y, g.x).astype(np.float32),
            "perch": (g.x < -0.7) & (g.z > 0.7), "other": (g.x > 0.7) & (g.z > 0.7),
            "pad": np.linalg.norm(cube.xyz - cube.corner_xyz[1], axis=1) < 0.42,
            "funnel": (funnel & (g.z > 0.3) & (np.abs(g.y) > 0.8)).astype(np.float32),
            "page": ((g.z > 0.7) & (np.abs(g.x) > 0.7) & ((g.up * 22) % 1.0 < 0.5)).astype(np.float32),
            "front": np.where(g.z > -0.5, 1.0, 0.6).astype(np.float32),
            "left": np.zeros(cube.n, np.float32), "hop": 0, "height": 0.0, "star": 0, "where": spots[0].copy(),
            "way": float(np.arctan2(1, 1)), "to": float(np.arctan2(1, 1)), "turn": 0.0, "leap": 0.0, "run": 0.0,
            "open": 0.0, "rings": [], "flock": 0.0, "bar": 0, "idle": 0.0}


def move_star(m, k, spin):
    """Put the star in another corner. The flock turns the short way, and once more round if it's a drop."""
    m["star"] = k % 4
    short = (m["aim"][m["star"]] - m["to"] + np.pi) % TAU - np.pi
    m["to"] += short + (TAU * (1 if short >= 0 else -1) if spin else 0)


def render(f, rgb):
    m, g, h, c = f.state, f.state["at"], f.state["hero"], f.colour
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["rings"].clear()
        m["left"][:] = 0
        m.update(hop=0, height=0.0, flock=0.0, turn=0.0, way=float(m["to"]))
    alive = min(1.0, 3 * f.energy)
    storm = float(np.clip(s.storm * 1.6 - 0.5, 0, 1)) if s.drops else 0.0
    loud = max(storm, s.drive * float(np.clip((ear.rumble - 0.1) * 3, 0, 1)) * (s.opened >= 8))
    m["flock"] += (loud - m["flock"]) * (1 - np.exp(-beats / (0.15 if s.since < 1 else 1.5)))
    flock = m["flock"]

    # --- the star: one place all through the lessons, then moved at the drop and every four bars after
    if s.drop:
        m["bar"] = 0
        move_star(m, m["star"] + 1, True)
    elif storm > 0.5 and s.since < 900 and int(s.since // 16) != m["bar"]:
        m["bar"] = int(s.since // 16)
        move_star(m, m["star"] + 1, False)
    m["where"] += (m["spots"][m["star"]] - m["where"]) * (1 - np.exp(-beats / 0.25))
    step = min(beats, 0.12)
    m["turn"] += (5.0 * (m["to"] - m["way"]) - 2.2 * m["turn"]) * step  # it overshoots and swings back
    m["way"] += m["turn"] * step

    # --- the lesson: one bird going up one post, over and over
    m["idle"] += beats
    lesson = 1 - flock
    if h.note and m["idle"] > 0.4 or m["idle"] > 2 and alive > 0.3:
        m["idle"] = 0.0
        m["hop"] = (m["hop"] + 1) % 12
        if m["hop"] == 0:
            m["height"] = 0.0
        if lesson > 0.05:
            y = m["hop"] / 11
            side = m["foot"] == m["hop"] % 2
            print_ = (np.abs(g.up - y) < 0.05) & side
            m["left"][print_ & m["perch"]] = 1
            # once there's a beat, another learner copies it on the far post, coming down
            m["left"][(np.abs(1 - g.up - y) < 0.05) & side & m["other"]] = 0.75 if s.opened > 4 else 0.35
    m["height"] += (m["hop"] / 11 - m["height"]) * (1 - np.exp(-beats / 0.12))
    m["left"] *= np.exp(-beats / 9.0)
    if lesson > 0.02:
        paper = m["page"] * (0.17 + 0.10 * ear.voice) + m["funnel"] * (0.45 + 0.4 * h.level)
        paper = paper * (m["left"] < 0.1)
        rgb += (paper * lesson * alive)[:, None] * c["cream"]
        rgb += (np.clip(m["left"] * 1.4, 0, 1) * lesson * alive)[:, None] * c["indigo"]
        rgb += (m["pad"] * (0.45 + 0.55 * ear.thump) * lesson * alive)[:, None] * c["indigo"]
        bird = m["perch"] * np.clip(1.6 - np.abs(g.up - m["height"]) / 0.055, 0, 1)
        rgb += (bird * lesson * alive)[:, None] * c["wing"]

    # --- the flock: prints, left foot, right foot, leaping toward the star on each kick
    if ear.kick:
        m["leap"] += 0.75
    m["leap"] += beats * 0.22
    m["run"] += (m["leap"] - m["run"]) * (1 - np.exp(-beats / 0.14))
    if ear.snap:
        m["open"] = 1.0
    m["open"] *= np.exp(-beats / 0.45)
    if flock > 0.01:
        ahead = np.cos(m["way"]) * g.x + np.sin(m["way"]) * g.y + 0.25 * g.z
        beside = np.cos(m["way"]) * g.y - np.sin(m["way"]) * g.x
        walk = ahead * 1.45 - m["run"] + 0.5 * (beside > 0)  # left foot, right foot, either side of its way
        cell = np.floor(walk)
        part = walk - cell
        size = 0.26 + 0.14 * ear.rumble + 0.08 * storm
        prints = (part < size) * m["front"] * (0.45 + 0.4 * ear.thump + 0.15 * storm)
        toes = (part > size - 0.08) & (part < size)  # the front of each foot is wetter
        rgb += (prints * flock * alive)[:, None] * c["indigo"]
        rgb += (toes * flock * alive * m["front"] * 0.8)[:, None] * c["violet"]
        # wings: two pale blocks either side of where it's heading, thrown open by the snare
        off = np.abs((m["angle"] - m["way"] + np.pi) % TAU - np.pi)
        spread = 0.35 + 1.5 * m["open"]
        wing = (np.abs(off - spread) < 0.13 + 0.08 * m["open"]) & (g.z > 0.3)
        lift = wing * flock * alive * (0.25 + 0.75 * m["open"])
        rgb *= (1 - 0.8 * lift)[:, None]
        rgb += lift[:, None] * c["wing"]
    rgb *= s.light

    # --- the star, last: each clear note sends a ring of its light out along the frame
    if h.note and (not m["rings"] or m["rings"][-1] > 0.9):
        m["rings"].append(0.0)
    m["rings"] = [r + beats for r in m["rings"] if r < 2.5][-2:]
    gap = m["xyz"] - m["where"]
    gap = np.sqrt(np.einsum("ij,ij->i", gap, gap))
    shine = np.clip((0.34 + 0.34 * h.level + 0.2 * storm - gap) * 9, 0, 1) * (0.6 + 0.4 * h.shine)
    for r in m["rings"]:
        np.maximum(shine, (np.abs(gap - 0.4 - 0.75 * r) < 0.07) * (1 - r / 2.6), out=shine)
    shine = shine * alive * s.hero_light
    rgb *= (1 - 0.95 * np.clip(shine, 0, 1))[:, None]
    rgb += shine[:, None] * c["star"]
