"""A life drawing done without lifting the charcoal. One smoky white line runs round the front, pushed on by each bass
note, and swells into a body as it goes: broad at one shoulder, thin at the waist, full at the opposite hip. The body
shifts its weight from side to side. At the drop a thumb smudges it back into the paper in dusky violet, and a second,
rose line leans in against the first from the other side. Kicks push the hip out, claps lift the shoulder across from it.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Body Language - Original Mix", "artist": "M.A.N.D.Y./Booka Shade", "bpm": 130, "seconds": 435}
SWATCHES = {"chalk": "#fff1dc", "smoke": "#8c7f92", "dusk": "#6a24c8", "rose": "#ff4f7d"}


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    front = z > 0.72
    ax, ay = np.abs(x), np.abs(y)
    # One closed stroke round the front: up the left post, over the shoulders, down the right, home along the floor
    side = ax >= ay
    path = np.where(side, np.where(x < 0, (y + 1) / 2, 2 + (1 - y) / 2),
                    np.where(y > 0, 1 + (x + 1) / 2, 3 + (1 - x) / 2)) % 4
    # Charcoal catches the paper in patches: noise smoothed along every strip
    rub = np.zeros(cube.n)
    for part in cube.runs:
        k = part.stop - part.start
        w = np.convolve(cube.rng.standard_normal(k + 8), np.ones(9) / 3, "valid")[:k]
        rub[part] = w
    rub = np.clip(0.62 + 0.30 * rub, 0.12, 1)
    left = x < 0
    return {
        "hero": Hero("bass", 50, 260), "score": Score(), "at": at, "front": front.astype(np.float32),
        "path": path.astype(np.float32), "y": y.astype(np.float32), "waist": (0.45 + 0.55 * np.clip(ay * 1.6, 0, 1)).astype(np.float32), "rub": rub.astype(np.float32), "right": (~left).astype(int),
        "flank": ((1 - ax) ** 2 + (0.7 * (1 - z)) ** 2).astype(np.float32),
        "level": (ay > 0.72), "back": ((1 - z) / 2 + np.where(y > 0, 0.0, 0.5)).astype(np.float32),
        "tip": 0.0, "push": 0.0, "sway": 0.0, "hip": 0.0, "clap": 0.0, "which": 1.0, "thumb": 0.0, "press": 0.0, "smudge": 0.0,
    }


def render(f, rgb):
    m, c = f.state, f.colour
    h, g = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m.update(tip=0.0, push=0.0, sway=0.0, hip=0.0, clap=0.0, thumb=0.0, press=0.0, smudge=0.0)
    alive = min(1.0, 3 * f.energy)
    busy = s.drive * alive
    storm = s.storm * alive
    build = np.clip(s.togo / 8, 0, 1) if s.togo < 8 else 1.0

    # --- the hand
    if h.note:
        m["push"], m["press"] = 1.0, 1.0
    m["push"] *= np.exp(-beats / 0.25)
    m["press"] *= np.exp(-beats / 0.6)
    m["tip"] += beats * (0.16 + 0.10 * busy + 0.95 * m["push"])
    m["sway"] += beats / 8
    lean = np.sin(2 * np.pi * m["sway"])
    lean = np.sign(lean) * abs(lean) ** 0.6  # she rests on each hip before moving
    if ear.beat:
        m["which"], m["hip"] = -m["which"], 1.0
    m["hip"] *= np.exp(-beats / 0.45)
    m["clap"] = 1.0 if ear.snap else m["clap"] * np.exp(-beats / 0.4)
    m["smudge"] += (min(1.0, 1.2 * storm) - m["smudge"]) * (1 - np.exp(-beats / (0.15 if s.since < 4 else 2)))

    # --- the body: a hip on one side always answers the shoulder on the other
    pop = m["hip"] * busy
    clap = m["clap"] * busy
    small = 0.4 + 0.6 * build
    sides = []
    for sign in (-1, 1):  # left and right: how far hip and shoulder reach, where they sit, how hard they're hit
        w, hit = 0.5 + 0.5 * sign * lean, m["which"] == sign
        sides.append(((0.26 + 0.34 * w + 0.28 * pop * hit) * small, 0.80 - 0.22 * w, 0.58 + 0.42 * pop * hit,
                      (0.22 + 0.30 * (1 - w) + 0.24 * clap * (not hit)) * small, 0.16 * (1 - w) - 0.85, 0.48 + 0.52 * clap * (not hit)))
    r_hip, y_hip, p_hip, r_arm, y_arm, p_arm = np.array(sides, np.float32).T[:, m["right"]]
    far_h = np.sqrt(m["flank"] + 0.64 * (m["y"] + y_hip) ** 2)
    far_s = np.sqrt(m["flank"] + 0.64 * (m["y"] + y_arm) ** 2)
    body = np.maximum(np.clip((r_hip - far_h) * 14, 0, 1) * p_hip, np.clip((r_arm - far_s) * 14, 0, 1) * p_arm)
    flesh = c["smoke"] * (1 - 0.75 * m["smudge"]) + c["dusk"] * (0.95 * m["smudge"])
    rgb += flesh * (body * m["rub"] * alive)[:, None]
    # A held pose: the high points catch the light
    rgb += c["chalk"] * (body * body * m["rub"] * (0.5 * max(pop, clap)))[:, None]

    # --- the thumb: drags the drawing back along the rails and leaves it soft
    if m["smudge"] > 0.03:
        m["thumb"] += beats * (0.25 + 0.75 * m["press"])
        drag = (m["thumb"] / 2 - m["back"]) % 1.0
        smear = np.exp(-drag / 0.33) * np.clip(drag * 14, 0, 1) * m["level"] * (g.z < 0.8)
        turn = 0.6 + 0.4 * (s.scene % 2)
        rgb += c["dusk"] * (smear * m["rub"] * m["smudge"] * turn * (0.45 + 0.65 * m["press"]))[:, None]
        # the haze it leaves on the front, gone at the waist
        haze = m["front"] * np.clip(np.abs(g.y) - 0.25, 0, 0.6) * (0.35 + 0.35 * ear.rumble)
        rgb += c["dusk"] * (haze * m["rub"] * m["smudge"])[:, None]

    rgb *= s.light

    # --- the line itself, never lifted, thin at the waist and heavy where the bass presses
    length = (0.9 + 0.8 * min(1.0, busy + 0.3)) * (0.25 + 0.75 * build)
    ink = alive * s.hero_light

    def stroke(tip, way, colour, power):
        behind = (tip - m["path"]) * way % 4.0
        trail = np.clip(1.15 - behind / length, 0, 1) * m["front"]
        point = np.clip(1.6 - behind / 0.10, 0, 1) * m["front"]
        rgb[:] *= (1 - 0.6 * trail * power)[:, None]
        rgb[:] += colour * ((trail * m["rub"] * m["waist"] * (0.40 + 0.45 * m["press"]) + point * 0.8) * power * ink)[:, None]

    stroke(m["tip"], 1, c["chalk"], 1.0)
    if s.drops and m["smudge"] > 0.05:
        # The second line: comes the other way and leans on the first, closer after each drop
        gap = 2.0 if s.drops < 2 else 1.2 + 0.8 * np.cos(m["sway"] * np.pi)
        stroke(gap - m["tip"], -1, c["rose"], min(1.0, 1.3 * m["smudge"]))
