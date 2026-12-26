"""One car window, wound all the way up. The crowd's face is the glass. He leans out over the top of it, a dull
khaki smear jabbering in the opening, and on each harpsichord pluck a clean silver line rises past him by a notch,
steady as a finger on the button, so he squeezes into what's left. In the chorus the silver clicks home, his colour
shuts off mid-word and the pane is cool and polished: sodium streetlights slide over it at a slant, later parting
from the middle, then the windows go up one after another. The snare is the door lock, the bass rattles the sill."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "No Scrubs", "artist": "TLC", "bpm": 185.82, "seconds": 214}
SWATCHES = {"silver": "#cfe6ff", "glass": "#1e5bb8", "khaki": "#8f7a1e", "lamp": "#ff9a3c", "white": "#ffffff"}


def setup(cube):
    at = Place(cube)
    return {"hero": Hero("lead", 480, 1800), "score": Score(), "at": at,
            "look": np.clip((at.z + 0.35) / 1.1, 0, 1) ** 1.3, "face": np.clip((at.z - 0.3) / 0.4, 0, 1),
            "slant": at.x - 0.55 * at.y + 0.5 * (1 - at.z),
            "post": np.abs(at.y) < 0.86, "mouth": np.sin(9 * at.x + 4 * at.z) + np.sin(23 * at.x + 1.3),
            "level": -0.7, "goal": -0.7, "shut": 0.0, "wait": 0.0, "full": 0.0, "big": False, "act": 0,
            "road": 0.0, "hit": 0.0, "lock": 0.0, "click": 0.0, "glint": 9.0, "talk": 0.0, "home": False,
            "wind": 0.0, "opened": 0}


def render(f, rgb):
    m, c, g = f.state, f.colour, f.state["at"]
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m.update(level=-0.7, goal=-0.7, shut=0.0, wait=0.0, full=0.0, big=False, home=False, glint=9.0)
    alive = min(1.0, 3 * f.energy)
    look, face, y = m["look"], m["face"], g.y
    m["hit"] = 1.0 if ear.kick else m["hit"] * np.exp(-beats / 0.8)
    m["lock"] = 1.0 if ear.snap and m["lock"] < 0.25 else m["lock"] * np.exp(-beats / 0.9)
    m["click"] *= np.exp(-beats / 1.2)
    m["glint"] = 0.0 if h.note and m["glint"] > 0.8 else m["glint"] + beats
    m["talk"] += beats * (0.5 + 2.5 * ear.voice)

    # Is this the chorus? The deck may only mark the last one, so go by how full it sounds
    m["full"] += (ear.drive - m["full"]) * (1 - np.exp(-beats / 6))
    soon = s.togo < 10
    was = m["big"]
    m["big"] = not soon and (s.since < 40 or s.opened > 40 and m["full"] > (0.72 if was else 0.90))
    if s.drop or m["big"] and not was:
        m["act"] += 1
        m["road"] = 0.12  # a lamp is already on its way in
        m["goal"], m["home"] = 1.0, False
    if was and not m["big"]:
        m["goal"], m["level"], m["wait"], m["home"] = 0.1 if soon else -0.7, 0.5, 0.0, False

    # The button: a notch for each pluck, and one every bar if nobody's playing
    if not m["big"] and not soon:
        m["wait"] += beats
        if m["goal"] >= 0.98 and m["wait"] > 8:
            m["goal"], m["home"], m["wait"] = -0.7, False, 0.0  # the next car, the next window
        elif m["goal"] < 0.98 and (h.note and m["wait"] > 0.9 or m["wait"] > 4 and ear.beat):
            m["goal"], m["wait"] = min(1.0, m["goal"] + 0.17), 0.0
    quick = 0.35 if m["goal"] > m["level"] else 1.0
    m["level"] += (m["goal"] - m["level"]) * (1 - np.exp(-beats / (0.15 if s.since < 2 else quick)))
    level = m["level"]
    if level > 0.95 and m["goal"] > 0.98 and not m["home"]:
        m["home"], m["click"] = True, 1.0
    shut = m["home"]
    hush = 0.25 + 0.5 * float(np.clip(s.togo / 10, 0, 1)) if soon else 1.0
    fresh = np.exp(-s.since / 30)

    # --- the glass, up to the line ------------------------------------------------------
    under = np.clip((level - y) * 14, 0, 1)
    pane = 0.075 if shut else 0.09 + 0.16 * (y > level - 0.5)
    rgb += c["glass"] * (under * look * pane * 1.6 * alive * hush)[:, None]
    # The bass rattles the sill, and climbs the posts a little
    sill = np.clip((-0.86 + 0.40 * m["hit"] - y) * 10, 0, 1) * (np.abs(g.x) < 0.25 + 0.8 * m["hit"]) * m["hit"] * s.drive
    rgb += (0.6 * c["glass"] + 0.45 * c["silver"]) * (sill * look * hush * 1.1)[:, None]

    # --- him: above the line, in whatever is left ------------------------------------------
    if not shut:
        gap = max(1.0 - level, 0.0)
        reach = level + gap * (0.75 + 0.25 * np.sin(5 * m["talk"] + 2.2 * m["mouth"]) * min(1.0, 0.4 + ear.voice))
        him = np.clip((y - level) * 14, 0, 1) * np.clip((reach + 0.10 - y) * 9 + (y > 0.86) * 4 * ear.voice, 0, 1)
        chew = 0.55 + 0.45 * np.sin(3.1 * m["talk"] + m["mouth"])
        rgb += c["khaki"] * (him * chew * look * (0.50 + 0.75 * ear.voice + 0.35 * m["hit"] * s.drive) * alive * hush)[:, None]

    # --- shut: streetlights on the polish ---------------------------------------------------
    elif m["big"]:
        m["road"] += beats / 8
        scene = (int(m["road"] // 8) + m["act"] - 1) % 3
        gain = 0.85 + 0.35 * fresh + 0.25 * m["hit"]
        if scene == 2:
            # The windows go up one after another: front, then the sides, then front again
            part = m["road"] * 2 % 1
            rise = -1.1 + 2.2 * min(1.0, 1.5 * part)
            side = np.where(int(m["road"] * 2) % 2 == 0, face, np.abs(g.x) > 0.7)
            lit = np.clip((rise - y) * 12, 0, 1) * np.clip(1 - (rise - y) / 1.3, 0.16, 1)
            rgb += c["silver"] * (lit * side * np.maximum(look, 0.4) * (1 - part) ** 0.4 * 0.75 * gain)[:, None]
            rgb += c["lamp"] * (np.clip(1.5 - np.abs(y - rise) / 0.10, 0, 1) * side * gain)[:, None]
        else:
            far = m["slant"] if scene == 0 else 1.25 * np.abs(g.x) - 0.35 * y + 0.5 * (1 - g.z) - 0.6
            for k, (late, wide, tone) in enumerate(((0.0, 0.46, "lamp"), (0.5, 0.26, "lamp"))):
                go = -2.0 + 4.6 * ((m["road"] * 2 + late) % 1.0)
                band = np.clip(1.5 - 1.5 * np.abs(far - go) / wide, 0, 1)
                tail = np.clip(1 - (go - far) / 1.0, 0, 1) * (far < go) * 0.45
                rgb += c[tone] * ((band + tail) * np.maximum(look, 0.30) * 1.15 * gain * alive)[:, None]

    # The clean edge of the glass
    edge = np.clip(1.6 - np.abs(y - min(level, 0.93)) / (0.075 + 0.05 * h.shine), 0, 1)
    rgb *= (1 - 0.8 * edge * face)[:, None]
    rgb += c["silver"] * (edge * look * ((0.40 if shut else 0.80) + 0.45 * h.level) * alive * (0.45 + 0.55 * hush) * s.hero_light)[:, None]
    # Clicking home rings round the whole frame. The snare is the lock buttons dropping on the posts
    if m["click"] > 0.03:
        rgb += c["white"] * ((y > 0.8) * m["click"] * 0.7 + face * m["click"] ** 3 * 0.3)[:, None]
    if m["lock"] > 0.03 and s.drive > 0.3:
        drop = 0.55 - 1.0 * (1 - m["lock"])
        button = np.clip(1.5 - np.abs(y - drop) / 0.17, 0, 1) * m["post"]
        rgb += c["white"] * (button * np.maximum(look, 0.3) * m["lock"] * 0.8 * s.drive * hush)[:, None]
    # A pluck glints along the edge of the glass
    if m["glint"] < 2:
        spot = np.clip(1.5 - np.abs(g.x + 1.1 - 1.3 * m["glint"]) / 0.22, 0, 1)
        rgb += c["white"] * (spot * edge * look * 1.0 * s.hero_light)[:, None]
    rgb *= s.light
