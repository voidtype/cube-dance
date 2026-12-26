"""Bump-starting a dead van. A boxy mustard outline sits dark on the floor rails and four dots of scuffed white
shove it from behind: every beat they win a foot and it rolls back half. The wheels creep round, the oil lamp
glimmers red, it nearly gets there, coughs, and rolls all the way back. The drop is the clutch let out: two headlamps
slam on facing the crowd, blue smoke fills the back, and every growl of the bass burns the lamps bigger and
kicks another puff up the frame. Then you see it side on, bucking nose to tail like a seesaw while the four pushers
run after it, then head on again with its wipers going, then bucking off the other way.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Less Go! - Porter Robinson Remix", "artist": "Spencer & Hill", "bpm": 128.0, "seconds": 424}
SWATCHES = {"mustard": "#ffb400", "scuff": "#fff4e2", "oil": "#ff1408", "smoke": "#2858ff"}
LONG = 1.55  # the van, where the front of the cube is 2 across


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    front = z > 0.7
    grille = (np.abs(x * 7) % 1.0 < 0.5) & front & (y < -0.75) & (np.abs(x) < 0.5)
    lamps = np.sqrt(np.square(np.abs(x) - 0.95) + np.square(y + 0.62) + np.square(z - 1)).astype(np.float32)
    return {"hero": Hero("bass", 50, 260), "score": Score(), "at": g, "x": x, "y": y, "z": z,
            "near": np.where(front, 1.0, np.where(z > -0.3, 0.45, 0.0)).astype(np.float32),
            "front": front.astype(np.float32), "back": (z < -0.3).astype(np.float32),
            "floor": (front & (y < -0.75)).astype(np.float32), "roof": (front & (y > 0.75)).astype(np.float32),
            "bars": np.where(g.run % 2 == 0, 1.0, 0.10).astype(np.float32), "grille": grille.astype(np.float32),
            "lamps": lamps, "swing": np.arctan2(x, y + 1.0).astype(np.float32), "lane": g.lane.astype(np.float32),
            "nose": -0.55, "goal": -0.55, "slip": 9.0, "won": False, "cough": 0.0, "roll": 0.0, "haze": 0.0, "puffs": [], "run": 0.0, "rev": 0.0}


def dots(x, y, spots, size=0.13):
    """Round dots on the front, brightest where they overlap."""
    out = np.zeros_like(x)
    for a, b in spots:
        out = np.maximum(out, np.clip(1.7 - np.sqrt(np.square(x - a) + np.square(y - b)) / size, 0, 1))
    return out


def render(f, rgb):
    m, c = f.state, f.colour
    h, x, y = m["hero"], m["x"], m["y"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["puffs"].clear()
        m.update(nose=-0.55, goal=-0.55, slip=9.0, won=False, run=0.0)
    alive, hot = 0.3 + 0.7 * min(1.0, 3 * f.energy), float(s.drive)
    going = s.drops > 0 and max(hot, float(s.storm)) > 0.5  # the engine's running
    m["run"] += (going - m["run"]) * (1 - float(np.exp(-beats / (0.1 if going else 1.5))))
    run = m["run"]
    m["rev"] += (h.level - m["rev"]) * (1 - float(np.exp(-beats / 0.12)))
    tick = float(f.audio.beat) if f.audio.beat is not None else 0.0
    near = m["near"]
    mustard = white = red = blue = 0.0

    if run < 0.98:
        # --- the shove: a foot forward on the beat, half of it back after
        m["slip"] += beats
        if ear.beat and hot > 0.4 and m["slip"] > 3:
            m["goal"], m["won"] = m["nose"] + 0.26, True
            if m["nose"] > 0.80:  # so close. It coughs, and rolls back to where they started
                m["slip"], m["goal"], m["cough"], m["won"] = 0.0, -0.55, 1.0, False
        pull = 0.16 if m["slip"] > 3 else 1.1
        m["nose"] += (m["goal"] - m["nose"]) * (1 - float(np.exp(-beats / pull)))
        if m["won"] and m["goal"] - m["nose"] < 0.03:
            m["goal"], m["won"] = m["nose"] - 0.12, False
        nose, tail = m["nose"], m["nose"] - LONG
        m["cough"] = 1.0 if h.note and hot < 0.5 else m["cough"] * float(np.exp(-beats / 0.5))
        body = ((x < nose) & (x > tail)) * near * m["bars"]
        push = float(np.exp(-tick / 0.35)) * hot
        shell = body * (0.26 + 0.34 * push + 0.25 * ear.rumble * hot + 0.45 * m["cough"])
        edge = np.clip(1.6 - np.abs(x - nose) / 0.07, 0, 1) * near * (0.75 + 0.25 * push)
        wheels = 0.0
        for at in (nose - 0.35, nose - 1.15):
            wheels = wheels + (np.abs(x - at) < 0.2) * ((((x - at) + 0.6 * nose) * 7) % 1.0 < 0.5) * m["floor"]
        # four of them behind it, leaning in low on the beat
        lean = 0.10 * push
        back = max(tail - 0.12, -1.0)
        crew = dots(x, y, [(back, v - lean * (1 + v)) for v in (-0.95, -0.42, 0.12, 0.66)], 0.15) * m["front"]
        # the oil lamp on the dash, just behind the nose
        dash = m["roof"] * (np.abs(x - nose + 0.22) < 0.13) + (np.abs(y - 0.05) < 0.16) * m["front"] * (x > 0.75)
        glim = 0.35 + 0.25 * (ear.beats % 2) + 0.6 * m["cough"]
        rest = 1 - run
        mustard, white = (shell + edge) * rest, (0.55 * wheels + crew * (0.6 + 0.4 * push)) * rest
        red = dash * glim * rest
        if s.calm > 2:  # worn out: a cold mist hangs behind, and the van ticks as it cools
            blue = 0.35 * rest * m["back"] * (np.sin(5 * y - 2 * m["haze"] + 6 * m["lane"]) > 0.5)

    if run > 0.02:
        side = s.scene % 2 == 1
        way = -1.0 if s.scene % 4 == 3 else 1.0
        m["roll"] += beats
        step = ear.beats % 2 + min(tick, 1.0)
        jolt = float(np.exp(-s.since / 8)) if s.since < 40 else 0.0
        if side:
            # --- bucking: the bonnet flies up as the tail bangs down, and back again
            tilt = float(np.cos(np.pi * step)) * (0.75 + 0.25 * m["rev"])
            line = 0.15 + 0.95 * tilt * x * way
            body = (y < line) * near * m["bars"] * (0.45 + 0.30 * ear.rumble + 0.25 * ear.thump)
            lid = np.clip(1.6 - np.abs(y - line) / 0.10, 0, 1) * near
            nose_lamp = ((x * way > 0.7) & (np.abs(y - line + 0.45) < 0.20 + 0.25 * m["rev"])) * near
            spin = 0.0
            for at in (-0.55, 0.55):
                spin = spin + (np.abs(x - at) < 0.22) * (((x * way - 0.9 * m["roll"]) * 6) % 1.0 < 0.5) * m["floor"]
            legs = [(way * ((0.8 * m["roll"] - 0.24 * i) % 2.4 - 1.2), 0.9 + 0.12 * (1 if (int(4 * m["roll"]) + i) % 2 else -1)) for i in range(4)]
            crew = dots(x, y, legs, 0.12) * m["front"]  # running along the roof line to keep up
            mustard = mustard + run * (body + 0.9 * lid)
            white = white + run * (nose_lamp * (0.35 + 0.65 * m["rev"]) + 0.8 * spin + crew)
            red = red + run * 0.9 * ((x * way < -0.7) & (np.abs(y + 0.62) < 0.16)) * near * (0.4 + 0.6 * ear.crack)
        else:
            # --- head on: two lamps that swell with every growl, a grille, the cab above
            size = 0.28 + 0.25 * m["rev"] + 0.14 * jolt
            disc = np.clip((size - m["lamps"]) * 14, 0, 1)
            halo = np.clip(1.6 - np.abs(m["lamps"] - size - 0.22) / 0.06, 0, 1)
            hop = 0.10 * ear.thump
            cab = ((y > -0.1 + hop) * m["bars"] * (0.40 + 0.35 * ear.thump) + 0.6 * m["roof"] * m["bars"]) * near * (1 - disc)
            mustard = mustard + run * (cab + halo * 0.9 + m["grille"] * (0.4 + 0.6 * ear.thump))
            white = white + run * disc * (0.6 + 0.4 * m["rev"])
            if s.scene % 4 == 2:  # wipers, one swing a beat, and the hazard lights
                angle = 0.95 * float(np.cos(np.pi * step))
                wipe = np.clip(1.6 - np.abs(m["swing"] - angle) / 0.09, 0, 1) * m["front"] * (y > -0.2)
                white = white + run * wipe
                red = red + run * ((np.abs(y - 0.30) < 0.14) & (np.abs(x) > 0.7)) * m["front"] * (ear.beats % 2)
        # --- blue smoke: a rolling bank at the back, and a puff up the front posts for each note
        m["haze"] += beats * (0.5 + 0.6 * m["rev"])
        z = m["haze"]
        bank = np.sin(4.5 * y - 2.2 * z + 5 * m["lane"]) + np.sin(5 * x + 1.3 * z) + 0.6 * np.sin(9 * y + 4 * x - 3.1 * z)
        blue = blue + run * m["back"] * (bank > 0.35 - 0.5 * jolt) * (0.45 + 0.4 * ear.rumble)
        if h.note and hot > 0.4:
            m["puffs"] = m["puffs"][-3:] + [0.0]
    else:
        m["haze"] += beats * 0.12
    m["puffs"] = [a + beats for a in m["puffs"] if a < 2]
    for a in m["puffs"]:
        at = -0.8 + 1.5 * a
        blue = blue + (np.abs(y - at) < 0.10 + 0.13 * a) * near * float(np.exp(-a / 0.8)) * 0.85

    held = float(np.clip(s.togo / 12, 0.2, 1.0)) if s.togo < 12 else 1.0
    dim = float(s.light * alive * held)
    lamp = float(max(s.light, 0.8 * s.hero_light) * alive)  # the red lamp is the last thing on before the drop
    for k in range(3):
        rgb[:, k] += dim * (mustard * float(c["mustard"][k]) + white * float(c["scuff"][k]) + blue * float(c["smoke"][k])) + lamp * red * float(c["oil"][k])
