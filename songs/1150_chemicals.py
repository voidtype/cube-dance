"""The potion scene and its trick: a monster painted in red on a face can't be seen in red light. The front of the
cube is the face, plain and handsome under a red lamp, until a green filter slides over it a finger a beat and black
hollows open under the eyes, down the cheeks and along the teeth. At the drop every bass note swipes the filter across:
man, beast, man, beast. Kicks drop the jaw, snares light the eyes. The second drop has a second face behind, always the other one.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Chemicals", "artist": "MRSA", "bpm": 173, "seconds": 402}
SWATCHES = {"lamp": "#ff1205", "acid": "#2cff4a", "eye": "#eaffb0", "bruise": "#04603a"}


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    ax = np.abs(x)
    face = np.clip((z - 0.62) * 12, 0, 1)
    # What was painted on him: 1 is skin, 0 is a black hollow. All hard sided, all on the front.
    eye = np.hypot((ax - 0.90) / 0.34, (y - 0.80) / 0.42)
    socket = eye < 1
    cheek = (ax > 0.6) & (np.abs(y + 0.16 + 0.10 * np.sin(9 * y)) < 0.21)
    nose = (ax < 0.13) & (y > 0.5)
    brow = (y > 0.8) & (np.abs(ax - 0.42) < 0.07)
    teeth = (y < -0.72) & (np.sin(ax * 23) < -0.05)
    skin = 1.0 - (socket | cheek | nose | brow | teeth)
    veins = 0.72 + 0.28 * np.sin(17 * y + 5 * np.sin(6 * x))
    return {
        "hero": Hero("bass", 45, 220), "score": Score(), "at": at, "ax": ax,
        "face": face.astype(np.float32), "rear": np.clip((-z - 0.62) * 12, 0, 1).astype(np.float32),
        "beast": (skin * veins).astype(np.float32), "pupil": ((np.abs(ax - 0.9) < 0.055) * (eye < 0.7) * face).astype(np.float32),
        "smooth": (0.62 + 0.38 * np.clip(1 - 0.5 * ax * ax - 0.25 * (y - 0.2) ** 2, 0, 1)).astype(np.float32),
        # The ways the filter can travel, each from -1 to 1
        "ways": [0.86 * x - 0.14 * z, 2 * ax - 1, -y, (x + y) / 2],
        "wipe": 1.2, "green": False, "gap": 9.0, "step": 0, "slide": -1.2, "jaw": 0.0, "stare": 0.0, "hit": 0.0, "sway": 0.0,
    }


def render(f, rgb):
    m, c = f.state, f.colour
    h, g = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m.update(wipe=1.2, green=False, gap=9.0, step=0, slide=-1.2, jaw=0.0, stare=0.0, hit=0.0)
    alive = min(1.0, 3 * f.energy)
    busy = s.drive * alive
    flick = bool(s.drops and s.drive > 0.5)

    m["gap"] += beats
    m["jaw"] = 1.0 if ear.kick else m["jaw"] * np.exp(-beats / 0.45)
    m["stare"] = 1.0 if ear.snap and m["stare"] < 0.5 else m["stare"] * np.exp(-beats / 0.5)
    m["hit"] = 1.0 if s.drop else m["hit"] * np.exp(-beats / 1.5)
    if s.drop or flick and (h.note and m["gap"] > 0.7 or ear.beat and m["gap"] > 1.9):
        m["green"] = True if s.drop else not m["green"]
        m["wipe"], m["gap"] = -1.15, 0.0
    m["wipe"] = min(1.2, m["wipe"] + beats * 7.5)

    # --- how much of the face the filter has covered
    if flick:
        q = m["ways"][int(s.scene) % 4]
        edge = m["wipe"]
        new = np.clip((edge - q) * 25 + 0.5, 0, 1)
        green = new if m["green"] else 1 - new
        m["step"] = 0
    else:
        q = m["ways"][0]
        if ear.beat:
            m["step"] += 1
        way = m["step"] % 32
        goal = -1.15 + 2.3 * min(way, 32 - way) / 16  # a finger a beat, over him and off again
        m["slide"] += (goal - m["slide"]) * (1 - np.exp(-beats / 0.10))
        edge = m["slide"]
        green = np.clip((edge - q) * 25 + 0.5, 0, 1)

    # The lamp closes to a slit before the drop, then opens wide
    lamp = 0.55 + 0.45 * s.storm if s.drops else 0.55
    lamp *= 0.75 + 0.25 * ear.rumble
    if s.togo < 8:
        lamp *= 0.35 + 0.065 * s.togo
        slit = np.clip((0.18 + 0.11 * s.togo - m["ax"]) * 12, 0, 1)
    else:
        slit = 1.0

    # One side of a handsome face is always in shadow, with a hard edge, as the lamp sways
    m["sway"] += beats / 16
    side = np.sin(2 * np.pi * m["sway"])
    m["shade"] = 0.12 + 0.88 * np.clip((0.55 - g.x * (1 if side > 0 else -1) * min(1.0, 3 * abs(side))) * 14, 0, 1)

    def head(where, over, power):
        man = m["smooth"] * m["shade"] * (1 - over) * where * slit * power * 0.85
        thing = m["beast"] * over * where * slit * power
        rgb[:] += man[:, None] * c["lamp"] + thing[:, None] * c["acid"]

    head(m["face"], green, lamp * alive)
    if s.drops >= 2 and busy > 0.4:  # the other one, behind him
        head(m["rear"], 1 - green, 0.5 * busy)

    # The filter's own bright edge, a hard line sliding over the skin
    line = np.clip(1.5 - np.abs(q - edge) / 0.05, 0, 1) * (m["face"] + 0.35 * (g.z < 0.62))
    rgb += (line * alive * (0.9 if edge < 1.1 else 0))[:, None] * c["eye"]

    # Kick: the jaw drops, its light climbs the posts and runs back along the floor
    jaw = m["jaw"] * busy
    if jaw > 0.02:
        front = (g.y < -1.0 + 0.75 * jaw) & (g.z > 0.62)
        back = (g.y < -0.75) & (g.z < 0.62) & (g.z > 0.75 - 1.6 * jaw)
        tone = c["acid"] * green[:, None] + c["lamp"] * (1 - green)[:, None]
        rgb += tone * ((front * 0.9 + back * 0.65) * jaw)[:, None]
    # Snare: the eyes open, and the brow with them
    stare = m["stare"] * busy
    if stare > 0.02:
        lid = (g.y > 0.98 - 0.5 * stare) * (m["ax"] > 0.45)
        rgb += c["eye"] * (lid * (g.z > 0.35 - 0.9 * stare) * stare * 0.85)[:, None]
    # On the drop the whole room behind him turns
    if m["hit"] > 0.03:
        rgb += c["bruise"] * (m["hit"] * (g.z < 0.6) * (np.abs(g.y) > 0.7))[:, None]

    rgb *= s.light
    # Slit pupils, only ever in the green
    look = m["pupil"] * green * (0.35 + 0.65 * max(h.level, m["stare"])) * alive * s.hero_light
    rgb += c["eye"] * (look * 1.2)[:, None]
