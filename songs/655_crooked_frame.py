"""An untitled picture. An empty brass frame hangs from one nail on a dark plum wall, its outline filling the
crowd's face of the cube, and every horn note tips it a little further and sends a gleam over the moulding. As it
tips, the brass slides off the edges and bare wall shows in slanted cuts. The drop pulls the nail: the frame swings
from one top corner like a barn door, its edge scraping sparks along the floor and up the far post. Later it hangs
from the other corner, then two frames cross each other, then it cartwheels and lands square on the snare. In a
breakdown somebody hangs it up again, crooked."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Untitled Horn", "artist": "SpectraSoul", "bpm": 172, "seconds": 319}
SWATCHES = {"brass": "#ffa21f", "old": "#b8560a", "plum": "#a0147c", "gleam": "#fff1c4"}
SIDE = 1.96  # of the frame, with the cube 2 wide


def setup(cube):
    at = Place(cube)
    hang = []
    for side in (1, -1):  # seen from the top left corner, then from the top right one
        dx, dy = at.x * side + 1, 1 - at.y
        hang.append((np.arctan2(dy, dx + 1e-4), np.hypot(dx, dy)))
    return {"hero": Hero("lead", 280, 1400), "score": Score(), "at": at, "hang": hang,
            "depth": np.clip((at.z + 0.25) / 1.05, 0, 1) ** 1.5,  # the crowd's face is the picture
            "lag": (1 - at.z) * 0.22, "behind": 0.42 * np.clip(0.2 - at.z, 0, 1),
            "tilt": 0.2, "speed": 0.0, "goal": 0.2, "way": 1, "gleam": 9.0, "swing": 0.0, "turn": 0.0,
            "to": 0.0, "hit": 0.0, "crack": 0.0, "loose": 0.0, "scrape": 9.0}


def moulding(e, fat):
    """From metres inside the frame's outer side: the brass, its inner lip and the canvas."""
    brass = np.clip((fat - e) * 25, 0, 1) * np.clip(e * 25 + 0.5, 0, 1)
    lip = np.clip(1.5 - np.abs(e - fat - 0.17) * 22, 0, 1)
    return brass, lip, np.clip(e * 25 + 0.5, 0, 1)


def render(f, rgb):
    m, c, g = f.state, f.colour, f.state["at"]
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m.update(tilt=0.12, speed=0.0, goal=0.12, gleam=9.0, loose=0.0, scrape=9.0)
    alive = min(1.0, 3 * f.energy)
    m["hit"] = 1.0 if ear.kick else m["hit"] * np.exp(-beats / 0.55)
    m["crack"] = 1.0 if ear.snap else m["crack"] * np.exp(-beats / 0.6)
    m["scrape"] = 0.0 if ear.snap else m["scrape"] + beats
    m["gleam"] = 0.0 if h.note and m["gleam"] > 0.5 else m["gleam"] + beats
    # The nail is out from the first drop on, while the drums play
    free = 1.0 if s.drops and (s.drive > 0.5 or s.since < 16) else 0.0
    m["loose"] += (free - m["loose"]) * (1 - np.exp(-beats / (0.1 if free else 1.5)))
    loose = m["loose"] > 0.5
    # The last two bars before a drop: it goes still, thin and dim
    hush = float(np.clip(s.togo / 8, 0, 1)) if s.togo < 8 else 1.0
    big = np.exp(-s.since / 24)
    fat = 0.05 + (0.06 + 0.13 * m["hit"] * s.drive + 0.10 * big) * hush
    wall = c["plum"] * (alive * hush * (0.03 + (0.05 + 0.45 * m["hit"]) * s.drive))

    if not loose:
        # Hanging. Each horn note tips it further, and at the end of its reach it's pushed back
        if h.note:
            m["goal"] += 0.075 * m["way"]
            if abs(m["goal"]) > 0.55:
                m["way"] = -np.sign(m["goal"])
                m["goal"] = 0.2 * m["way"]
        if ear.kick:
            m["speed"] += 0.10 * m["way"] * s.drive
        if ear.snap:
            m["speed"] -= 0.13 * m["way"] * s.drive
        step = min(beats, 0.2)
        m["speed"] += (3.0 * (m["goal"] - m["tilt"]) - 0.8 * m["speed"]) * step
        m["tilt"] += m["speed"] * step
        t = m["tilt"]
        co, si = np.cos(t), np.sin(t)
        u, v = g.x * co + (g.y - 1) * si, (g.y - 1) * co - g.x * si + 1
        brass, lip, inner = moulding(1.04 - np.maximum(np.abs(u), np.abs(v)), fat + 0.09)
        spark = 0.0
    else:
        m["swing"] += beats / 8 * (2 if s.scene % 8 > 3 else 1)
        scene = s.scene % 4 if s.drops < 2 else (s.scene + 2) % 4
        if scene == 3:
            # Cartwheel: a quarter turn every two beats, landing square on the snare
            if ear.beat and ear.beats % 2 == 0:
                m["to"] += np.pi / 2
            m["turn"] += (m["to"] - m["turn"]) * (1 - np.exp(-beats / 0.45))
            t = m["turn"] - 0.8 * m["lag"]
            co, si = np.cos(t), np.sin(t)
            u, v = g.x * co + g.y * si, g.y * co - g.x * si
            e = 1.05 - np.maximum(np.abs(u), np.abs(v))
            brass, lip, inner = moulding(e, fat + 0.10)
            spark = np.clip(1.4 - np.abs(e) / 0.14, 0, 1)
        else:
            brass = lip = inner = spark = 0.0
            for k in ((0,), (1,), (0, 1))[scene]:
                a, r = m["hang"][k]
                # The leading side's angle under the top rail. It hangs back at the far corner lights
                b = 0.60 - 0.56 * np.sin(2 * np.pi * (m["swing"] - 0.5 * k) - 2 * m["lag"])
                u, v = r * np.cos(a - b), r * np.sin(a - b)
                e = np.minimum(np.minimum(u, v) + 0.03, SIDE - np.maximum(u, v) + 0.25)
                one = moulding(e, fat + 0.14)
                brass, lip, inner = np.maximum(brass, one[0]), np.maximum(lip, one[1]), np.maximum(inner, one[2])
                spark = np.maximum(spark, np.clip(1.5 - np.abs(v) / 0.20, 0, 1) * (r > 0.9))

    look = m["depth"]
    if loose:  # off the nail it swings through the whole cube, the far side only on the kick
        look = np.maximum(look, m["behind"] * m["hit"])
    glow = (0.50 if loose else 0.36) + 0.22 * s.drive + 0.28 * m["hit"] * s.drive
    rgb += wall * ((1 - inner) * look)[:, None]
    rgb += c["old"] * ((0.62 * lip * (1.0 if loose else 0.5) + 0.05 * inner) * look * alive)[:, None]
    rgb += c["brass"] * (brass * look * glow * alive * (0.35 + 0.65 * hush))[:, None]
    # The snare scrapes sparks off the moving edge, and they drop to the floor
    if loose and m["crack"] > 0.03:
        grit = (g.grain + 1.7 * m["scrape"]) % 1.0 > 0.45
        rgb += c["gleam"] * (spark * grit * m["crack"] * look * 1.3)[:, None]
        falling = np.clip(1 - np.abs(g.y + 1 - 1.1 * np.exp(-2 * m["scrape"])) / 0.12, 0, 1) * (g.grain > 0.6)
        rgb += c["brass"] * (falling * m["crack"] * look)[:, None]
    elif s.drive > 0.3:  # still on the nail: the nail itself and the cut ends ring
        nail = np.hypot(g.x, g.y - 1) < 0.28 + 0.25 * m["crack"]
        rgb += c["gleam"] * (nail * m["crack"] * s.drive * look * hush)[:, None]
    rgb *= s.light
    # The horn: a hard gleam runs corner to corner over the moulding, and the brass whitens while it sounds
    if m["gleam"] < 1.6:
        run = (g.x - g.y) / 2 * (1 if loose else m["way"])
        band = np.clip(1.6 - np.abs(run - (-1.2 + 1.9 * m["gleam"])) / 0.16, 0, 1)
        rgb += c["gleam"] * (band * np.maximum(brass, 0.55 * inner) * look * s.hero_light * alive)[:, None]
    rgb += c["gleam"] * (brass * look * 0.38 * h.shine * h.level * s.hero_light * hush)[:, None]
