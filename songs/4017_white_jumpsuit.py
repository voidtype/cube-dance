"""The King's white jumpsuit with nobody in it. The front top corners are the stiff white collar and never flinch.
Ruby and turquoise studs run down the posts, one row for each word sung. A gold belt slings from side to side, and
two white legs kick in along the floor: one on the kick drum, one on the snare. Horns fire studs out round the frame.
The drop is the cape: a pleated white and scarlet fan that snaps open from the floor up the posts and flaps on every
beat. For the second drop he's down on one knee: the fan swings round to one side, turned inside out.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "A Little Less Conversation (Original Mix)", "artist": "Elvis Presley, JXL", "bpm": 115.0, "seconds": 211}
SWATCHES = {"suit": "#fff0dc", "ruby": "#ff0838", "turquoise": "#00c9bd", "gold": "#ffa310", "scarlet": "#ff2200"}
KNOBS = {"swing": Knob(1.0, 0.2, 1.6), "studs": Knob(1.0, 0, 1.5)}
ROWS = 7


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    ax, ay, az = np.abs(x), np.abs(y), np.abs(z)
    front = z > 0.71
    # How far from the belt, along the frame: up or down a post is 1, then 1 more to the middle of a rail
    out = np.where((ax > 0.71) & (az > 0.71), ay, np.where(ax <= 0.71, 2 - ax, 2 - az)).astype(np.float32)
    row = np.clip((1 - y) / 2 * ROWS, 0, ROWS - 0.001)
    upright = (ax > 0.71) & (az > 0.71)
    peak = np.minimum(g.gaps[:, 3], g.gaps[:, 7])
    collar = (peak < 0.17) | (front & (ax > 0.71) & (y > 0.58)) | (front & (y > 0.71) & (ax > 0.58))
    low = y < -0.71
    # How far a foot has to slide in along the floor to reach each light: along the front, or away down the side
    reach = np.where(low & front, 1 - ax, np.where(low & (ax > 0.71), (1 - z) * 0.5, 9.0)).astype(np.float32)
    return {
        "voice": Hero("voice", 180, 900), "horns": Hero("stab", 500, 1900), "score": Score(), "at": g,
        "x": x.astype(np.float32), "y": y.astype(np.float32), "z": z.astype(np.float32), "out": out,
        "row": row.astype(int), "stud": upright & (row % 1 > 0.22) & (row % 1 < 0.80), "rowf": row.astype(np.float32),
        "upright": upright, "cloth": np.where(front, 1.0, np.where(ax > 0.71, 0.55 * np.clip(z + 0.35, 0, 1), 0.0)).astype(np.float32),
        "shoe": np.where(low & (ax > 0.71), 0.0, 1.0).astype(np.float32),
        "face": np.where(front, 1.0, 0.45 * np.clip(z + 0.2, 0, 1)).astype(np.float32), "front": front,
        "lid": y > 0.71, "collar": collar.astype(np.float32), "reach": reach, "right": x > 0,
        "leg": (front & upright & (y < -0.12)).astype(np.float32),
        "bulb": ((ay > 0.71) & ~upright), "bulbs": (np.where(ax < 0.71, x, z) * 6 + 60).astype(np.float32),
        "words": np.zeros(ROWS), "word": -1, "kicks": np.zeros(2), "roll": 0.0, "speed": 0.0, "side": 1.0,
        "tail": 0.0, "shots": [], "open": 0.0, "flap": 0.0, "march": 0.0,
    }


def paint(rgb, how, colour):
    on = np.flatnonzero(how > 0.004)  # most lights are off, so skip them
    rgb[on] += how[on, None].astype(np.float32) * colour


def render(f, rgb):
    m, c, k, dt = f.state, f.colour, f.knob, f.dt
    v = m["voice"]
    s = m["score"].follow(f, v)
    ear, step = s.ear, dt / s.span
    horns = m["horns"].hear(f.audio, ear, dt, s.span)
    if f.discontinuity:
        m["shots"].clear()
        m["words"][:] = 0
        m["kicks"][:] = 0
        m.update(roll=0.0, speed=0.0, open=0.0)
    alive, drive = 1.0 if s.since < 3 else min(1.0, 3 * f.energy), s.drive
    x, y, face = m["x"], m["y"], m["face"]
    scene = ear.beats // 32 % 3
    caped = min(1.0, max(0.0, (s.since < 32) * 1.0, (s.storm - 0.7) * 5 if s.drops else 0.0))

    # --- the drums: legs and hips ---
    m["kicks"] *= np.exp(-dt / (0.34 * s.span))
    if ear.kick:
        m["kicks"][1] = 1.0
    if ear.snap:
        m["kicks"][0] = 1.0
    if ear.beat:
        m["side"] = -m["side"]
        m["flap"] = 1.0
    m["flap"] *= np.exp(-dt / (0.30 * s.span))
    goal = m["side"] * (0.10 + 0.52 * drive) * k["swing"]
    for _ in range(2):  # a loose spring, so the belt overshoots
        h = step / 2
        m["speed"] += ((goal - m["roll"]) * 90 - m["speed"] * 8) * h
        m["roll"] += m["speed"] * h
    m["roll"] = float(np.clip(m["roll"], -0.95, 0.95))
    m["tail"] += (m["roll"] - m["tail"]) * (1 - np.exp(-step / 0.25))

    left, right = m["kicks"]
    hit = np.where(m["right"], right, left).astype(np.float32)
    suit = 1 - 0.75 * caped
    paint(rgb, m["leg"] * ((0.10 + 0.05 * drive) * m["shoe"] * (m["y"] % 0.12 < 0.05) + 0.85 * hit * drive) * alive * suit, c["suit"])
    if drive > 0.05:
        slide = np.clip((hit * 0.98 - m["reach"]) * 14, 0, 1) * drive * alive
        paint(rgb, slide * (0.35 + 0.65 * hit), c["suit"])

    # --- the belt, with its fringe swinging late ---
    waist = y + 0.05 - x * m["roll"]
    belt = np.clip((0.17 - np.abs(waist)) * 30, 0, 1) * m["upright"]
    links = 0.75 + 0.35 * (np.abs(waist) < 0.05)
    rgb *= (1 - 0.95 * belt * (1 - caped))[:, None].astype(np.float32)
    hang = y + 0.05 - x * m["tail"]
    fringe = (hang < -0.19) & (hang > -0.52) & (np.sin(hang * 75) > 0.25) & m["upright"]
    paint(rgb, (belt * links * 1.05 + fringe * 0.42) * face * alive * (0.35 + 0.65 * drive) * (1 - 0.5 * caped), c["gold"])

    # --- studs down the posts ---
    m["march"] += step * (1.0 if scene == 1 else 0.0) * drive
    m["words"] *= np.exp(-dt / (1.1 * s.span))
    if v.note:
        m["word"] = (m["word"] + 1) % ROWS
        m["words"][m["word"]] = 1.0
    if scene == 1 and drive > 0.4 and not caped:  # rows on the march: up one post, down the other
        r = m["rowf"] + np.where(m["right"], m["march"], -m["march"])
        stud = (r % 1 > 0.20) & (r % 1 < 0.80) & m["upright"]
        ruby = np.floor(r) % 2 < 1
        shine = 0.30 + 0.45 * ear.thump * drive
    else:
        stud, ruby = m["stud"], m["row"] % 2 == 0
        shine = 0.10 + 0.12 * drive
    glow = stud * face * alive * shine * k["studs"] * (1 - 0.8 * caped)
    paint(rgb, glow * ruby, c["ruby"])
    paint(rgb, glow * ~ruby, c["turquoise"])

    if scene == 2 and drive > 0.4:  # the comeback sign: red bulbs stepping round the rails
        lamp = m["bulbs"] + np.floor(2 * (ear.beats + f.audio.beat)) / 3 * m["side"] ** 2
        on = m["bulb"] & (lamp % 1 < 0.36)
        paint(rgb, on * face * drive * alive * (0.55 + 0.35 * ear.crack) * (1 - caped), c["ruby"])

    # --- the cape ---
    if s.drop:
        m["open"] = 0.0
    m["open"] += (caped - m["open"]) * (1 - np.exp(-step / (0.16 if caped else 0.8)))
    if m["open"] > 0.02:
        kneel = s.drops % 2 == 0
        nx, ny = (-0.75, 0.55) if kneel else (0.0, 1.05)
        angle = np.arctan2(np.abs(x - nx), ny - y) * (2 / np.pi)  # 0 is straight down, 1 is level with the neck
        angle = np.where(m["lid"], 1.0 + 0.5 * (1 - np.abs(x)), angle)  # and along the shoulders to the neck
        wide = (2.05 if kneel else 1.55) * m["open"] * (1 - 0.30 * m["flap"] * (s.since > 1))
        pleat = angle * (3.2 if kneel else 4.6) + (1 - m["z"]) * 0.9 + 0.35 * m["flap"] * m["side"]
        fold = pleat % 1
        spread = np.clip((wide - angle) * 25, 0, 1) * m["cloth"] * alive * caped
        hem = np.clip(1 - np.abs(wide - angle) * 14, 0, 1) * m["front"] * caped * alive
        white, red = fold < 0.26, (fold > 0.40) & (fold < 0.86)
        if kneel:
            white, red = (fold > 0.36) & (fold < 0.72), fold < 0.24
        paint(rgb, spread * white * (0.55 + 0.45 * m["flap"]) + hem, c["suit"])
        paint(rgb, spread * red * (0.50 + 0.40 * ear.rumble), c["scarlet"])

    # --- horns: studs fly out from the belt and round the frame ---
    if horns.note and drive > 0.3:
        m["shots"] = m["shots"][-2:] + [0.0]
    m["shots"] = [a + step for a in m["shots"] if a < 2.2]
    for age in m["shots"]:
        behind = age * 1.25 - m["out"]
        train = (behind > 0) & (behind < 0.62) & (behind % 0.24 < 0.13)
        first = behind < 0.24
        fade = min(1.0, 2 * (2.2 - age)) * face * alive
        paint(rgb, train * first * fade, c["turquoise"])
        paint(rgb, train * ~first * fade * 0.9, c["ruby"])
    rgb *= s.light

    # --- on top: the words, and a collar that keeps its cool ---
    if v.shine > 0.02 or m["words"].max() > 0.02:
        said = m["words"][m["row"]].astype(np.float32) * m["stud"] * m["front"]
        rgb *= (1 - 0.8 * np.clip(said * 2, 0, 1))[:, None]
        said = said * (0.45 + 0.75 * v.level) * alive * s.hero_light
        paint(rgb, said * (m["row"] % 2 == 0), c["ruby"] * 0.85 + c["suit"] * 0.25)
        paint(rgb, said * (m["row"] % 2 == 1), c["turquoise"] * 0.85 + c["suit"] * 0.25)
    keep = m["collar"] > 0
    rgb[keep] *= 0.15
    paint(rgb, m["collar"] * alive * s.hero_light * 0.72, c["suit"])
