"""An inkblot test. A sheet of bone-white paper stands down the middle of the cube, and wet black blots
bloom out from its crease, left and right exactly alike: a moth, two bears, a pelvis, gone before you can
say it. Every time the doctor asks again, oxblood seeps out of the corners along the edges. The drop folds
the sheet shut with a slap and tears it open on a face, a toothy grin along the floor and two eyes in the
roof. Then only the left half blinks. The second time the halves don't agree: one of them is upside down.

Everything is worked out from how far a light is from the crease, so the mirror is never broken, except by
the face. Nothing is timed to the recording: beats, voices and stabs do it all.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "01-liquid_soul_and_victor_ruiz-crazy_people_(victor_ruiz_remix)", "artist": "", "bpm": 135, "seconds": 198}
SWATCHES = {"bone": "#fff1d2", "paper": "#d8c39a", "oxblood": "#a80a12", "wet": "#ff2a1c"}

# Balls of ink that melt into a figure: out from the crease, up, front to back, size
FIGURES = np.array([
    [[1.0, 0.75, 0.9, .50], [1.0, 0.75, -0.9, .50], [0.75, -0.95, 0.9, .28], [0.75, -0.95, -0.9, .28], [0.0, 1.0, 0.0, .30]],   # a moth
    [[0.95, -0.55, 0.95, .55], [0.95, -0.55, -0.95, .55], [0.30, 1.0, 0.95, .24], [0.30, 1.0, -0.95, .24], [1.0, 0.95, 0.0, .30]],  # two bears
    [[0.60, 1.0, 1.0, .42], [0.60, 1.0, -1.0, .42], [1.0, 0.15, 1.0, .26], [1.0, 0.15, -1.0, .26], [0.15, -1.0, 1.0, .34]],   # a pelvis
    [[0.0, -1.0, 1.0, .45], [0.0, 1.0, -1.0, .45], [1.0, 1.0, 0.45, .32], [1.0, -1.0, -0.45, .32], [1.0, 0.0, 1.0, .30]],     # nobody knows
], np.float32)
RAILS = ((1, 1), (-1, 1), (1, -1), (-1, -1))  # where the crease crosses the frame: up, front to back


def setup(cube):
    at = Place(cube)
    m = np.abs(at.x).astype(np.float32)
    return {"hero": Hero("voice", 260, 1300), "score": Score(), "at": at, "m": m,
            "q": np.stack((m, at.y, at.z, m * m + at.y**2 + at.z**2)).astype(np.float32),
            "wave": (0.10 * np.sin(5 * at.y + 2 * at.z) + 0.06 * np.sin(11 * at.z - 7 * m)).astype(np.float32),
            "mouth": (m + 1 + at.y).astype(np.float32),  # along the floor from the crease, then up the posts
            "front": np.abs(at.z) > 0.80, "left": at.x < 0,
            "drops": [], "n": 0, "wide": 0.2, "seep": 0.0, "figure": 0, "age": 9.0, "blink": 0.0, "chew": 0.0, "throb": 0.0}


def ink(q, balls):
    """How deep in the ink each light is. 1 is the wet rim."""
    total = np.zeros(q.shape[1], np.float32)
    for a, b, c, r in balls:
        if r > 0.01:  # |light - ball|^2 multiplied out, which is far quicker
            gap = np.array([-2 * a, -2 * b, -2 * c, 1], np.float32) @ q
            gap += np.float32(a * a + b * b + c * c + 0.004)
            np.maximum(gap, 0.004, out=gap)
            total += np.float32(r * r) / gap
    return total


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, m, q = s.ear, st["m"], st["q"]
    if f.discontinuity:
        st.update(drops=[], wide=0.2, seep=0.0, age=9.0)
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    st["throb"] = 1.0 if ear.beat else st["throb"] * np.exp(-beats / 0.35)
    st["age"] += beats
    st["blink"] = max(0.0, st["blink"] - beats / 0.9)
    storm, floating = s.storm > 0.5, s.drive < 0.5
    act = 3 if s.drops else min(3, s.opened // 32)

    # --- the sheet: hangs from the crease and unfolds a little in every act
    goal = 1.08 if floating else (0.16, 0.34, 0.60, 0.80)[act]
    st["wide"] += (goal - st["wide"]) * (1 - np.exp(-beats / 5))
    if (ear.beat and not storm and (not floating or st["n"] % 2 == 0)) or (h.note and floating):
        st["n"] += 1
        up, deep = RAILS[(st["n"] * 3 // 2) % 4]
        st["drops"] = st["drops"][-4:] + [[0.0, up, deep]]
    balls = []
    for d in st["drops"]:
        d[0] += beats
        run = 1 - np.exp(-d[0] / 1.6)
        balls.append((st["wide"] * run * 0.85, d[1], d[2], (0.05 + 0.24 * run * (0.5 + st["wide"])) * np.clip((6 - d[0]) / 2, 0, 1)))
    st["drops"] = [d for d in st["drops"] if d[0] < 6]

    if not storm:
        depth = ink(q, balls) + st["wave"]
        sheet = m < st["wide"]
        flat = 0.55 if st["wide"] < 0.45 else 0.55 * 0.45 / st["wide"] * (0.22 if floating else 0.6)
        rim = np.clip(1.4 - np.abs(depth - 1) * 3.0, 0, 1)
        rgb += c["paper"] * (sheet * (depth < 1) * flat * alive * (0.75 + 0.25 * st["throb"]))[:, None]
        rgb += c["bone"] * (sheet * rim * alive * (0.38 + 0.55 * st["throb"] * s.drive))[:, None]
        rgb += c["bone"] * ((np.abs(m - st["wide"]) < 0.025) * 0.9 * alive)[:, None]

    # --- a figure, for a moment: at the end of every two bars once the sheet is open
    if ear.beat and not storm and act >= 1 and ear.beats % 8 == 5 or h.note and floating and st["age"] > 3:
        st["figure"], st["age"] = (st["figure"] + 1) % 4, 0.0
    if st["age"] < 2.6 and not storm:
        shape = FIGURES[st["figure"]].copy()
        shape[:, 0] *= min(1.0, st["age"] * 2.2)
        shape[:, 3] *= min(1.0, 0.3 + st["age"]) * np.clip((2.6 - st["age"]) * 1.5, 0, 1)
        depth = ink(q, shape) + st["wave"]
        rgb *= (0.12 + 0.88 * (depth < 0.8))[:, None]
        rgb += c["bone"] * (np.clip(1.5 - np.abs(depth - 1) * 3.2, 0, 1) * alive * (0.6 if floating else 0.9))[:, None]
    # the crease itself never goes out
    rgb += c["bone"] * ((m < 0.03) * alive * (0.5 + 0.5 * st["throb"]))[:, None]

    # --- the drop
    if s.drop:
        st["blink"], st["drops"] = 0.0, []
    if storm:
        t = s.since
        second = s.drops >= 2
        open_ = 1.15 * np.clip((t - 0.55) / 0.7, 0, 1) ** 0.7 if t < 1.3 else 1.15
        st["chew"] += beats * (0.25 + 0.5 * h.level)
        scene = s.scene % 3
        if ear.snap and t > 7 and st["blink"] <= 0 and ear.beats % 4 == 3:
            st["blink"] = 1.0
        y = np.where(~st["left"] & second, -g.y, g.y) if second else g.y
        mouth = np.where(~st["left"], m + 1 - g.y, st["mouth"]) if second else st["mouth"]
        # which half shows the face, and which half is only ink
        if scene == 0:
            face = np.ones(g.n, bool)
        else:
            face = st["left"] == ((ear.beats // (4 if scene == 1 else 2)) % 2 == 0)
        face = face & (m < open_)
        jaw = 1.5 + 0.35 * h.level + 0.40 * st["throb"]
        tooth = (mouth * 2.7 + 0.12 * np.sin(st["chew"] * 2)) % 1.0 > 0.22
        grin = st["front"] & (y < 0.75) & (mouth < jaw) & tooth
        shut = np.where(st["left"], np.sin(np.pi * st["blink"]), 0.0)
        look = 0.12 * np.sin(np.pi * st["chew"])
        gap = np.abs(m - 0.52)
        eye = st["front"] & (y > 0.80) & (gap < 0.30) & (np.abs(m - 0.52 - look) > 0.075)
        rgb += c["bone"] * (face * grin * (0.55 + 0.55 * st["throb"]) * alive)[:, None]
        rgb += c["bone"] * (face * eye * (1 - shut) * alive)[:, None]
        gum = ~st["front"] & (y < -0.80) & (np.abs(g.z) < 0.25 + 0.55 * ear.rumble)
        rgb += c["oxblood"] * (face * gum * (0.5 + 0.5 * ear.rumble) * alive)[:, None]
        if scene:  # the other half goes on blotting, a new figure every two beats
            shape = FIGURES[(ear.beats // 2) % 4].copy()
            shape[:, 3] *= 0.75 + 0.35 * st["throb"]
            depth = ink(q, shape) + st["wave"]
            band = np.clip(1.5 - np.abs(depth - 1) * 2.6, 0, 1)
            rgb += (c["wet"] if second else c["oxblood"]) * (~face * band * alive * (0.6 + 0.6 * st["throb"]))[:, None]
        if t < 1.4:
            if t < 0.5:  # both ends of the sheet fly together
                front = 1.0 - (t / 0.5) ** 2
                rgb *= 0
                rgb += c["bone"] * (np.abs(m - front) < 0.16)[:, None]
            else:  # slap, then the torn edges run apart
                rgb += c["wet"] * (np.abs(m - open_ + st["wave"]) < 0.09)[:, None]
                rgb += c["bone"] * ((m < 0.12) * np.exp(-(t - 0.5) * 5))[:, None]

    # --- the doctor asks again: oxblood out of the corners
    if h.note:
        st["seep"] = min(1.0, st["seep"] + (0.30 if floating else 0.16) * (1 - st["seep"]))
    st["seep"] *= np.exp(-beats / (6 if floating else 3))
    reach = 0.8 * st["seep"] * (0.45 if storm else 1 if floating else (0.0, 0.5, 0.7, 0.8)[act])
    rgb *= s.light
    if reach > 0.06:
        soak = g.arm + 0.6 * st["wave"]
        edge = np.clip(1.5 - np.abs(soak - reach) / 0.05, 0, 1)
        body = (soak < reach) * 0.10
        bright = alive * s.hero_light
        rgb += c["oxblood"] * (body * bright)[:, None]
        rgb += c["wet"] * (edge * bright * (0.35 + 0.65 * h.level) * (0.5 if storm else 1))[:, None]
