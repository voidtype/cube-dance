"""A drone swarm holding formation. Evenly spaced red and white lights, a hand apart, hang in the dark as one flat
tilted sheet and slide sideways together, never bumping. Before the drop they climb and squeeze into the top
girder. Then the link breaks: every drone goes red and drops, each a little late, and they snap back
as a spearhead that dives point first through the front and out through the floor, again and again. Later squads:
red and white halves flying round the cube against each other, a wall that flips over, and on the
second drop two spearheads that pass through each other. The bass is their rotors: it swells every light."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Dronezone", "artist": "Decimal Bass", "bpm": 175.0, "seconds": 293}
SWATCHES = {"red": "#ff1408", "white": "#fff1e2", "deep": "#8c0010", "lamp": "#ffb9a0"}
GAP = 0.2   # from drone to drone, where a girder is 2 long


def setup(cube):
    g = Place(cube)
    f32 = lambda a: np.asarray(a, np.float32)
    flat = np.abs(g.x) < np.abs(g.z)
    along = f32(np.where(g.post | g.corner & (g.arm < 0), g.y, np.where(flat, g.x, g.z)))
    # one lap round the four sides, 0-8, for the squads that fly round
    ax, az = np.abs(g.x), np.abs(g.z)
    lap = np.where((g.z > 0) & (az >= ax), g.x, np.where((g.x > 0) & (ax > az), 2 - g.z,
                   np.where((g.z < 0) & (az >= ax), 4 - g.x, 6 + g.z)))
    front = np.where(g.z > 0.78, 1.0, np.where(g.z > -0.78, 0.6, 0.4))
    return {"hero": Hero("bass", 45, 320), "score": Score(), "at": g, "along": along, "lap": f32(lap % 8),
            "x": f32(g.x), "y": f32(g.y), "z": f32(g.z), "front": f32(front), "late": f32(cube.rng.random(64)),
            "slide": 0.0, "speed": 0.0, "tilt": 0.0, "clock": 0.0, "kick": 0.0, "snap": 0.0, "side": 1, "dive": 0.0,
            "swell": 0.0, "lap_at": 0.0, "count": 0, "fallen": 0.0}


def hard(d, soft=0.05):
    """1 inside, 0 outside, with a hard side."""
    return np.clip(0.5 - d / soft, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats, x, y, z = s.ear, f.dt / s.span, st["x"], st["y"], st["z"]
    alive = min(1.0, 3 * f.energy)
    drive, storm, big = s.drive, s.storm, max(s.storm, 0.8 * s.drive)
    if f.discontinuity:
        st["kick"] = st["snap"] = st["fallen"] = 0.0
    st["clock"] += beats
    st["kick"] = 1.0 if ear.kick else st["kick"] * np.exp(-beats / 0.40)
    st["snap"] = 1.0 if ear.snap else st["snap"] * np.exp(-beats / 0.35)
    if ear.snap:
        st["side"] = -st["side"]
    if ear.beat:
        st["count"] += 1
    st["swell"] += (h.level * (0.5 + 0.5 * h.pitch) - st["swell"]) * (1 - np.exp(-beats / 0.12))

    # --- they all slide as one: this way for four bars, then that way
    way = 1 if int(st["clock"] // 16) % 2 == 0 else -1
    st["speed"] += (way * (0.10 + 0.22 * big) - st["speed"]) * (1 - np.exp(-beats / 0.8))
    st["slide"] += st["speed"] * beats
    since = s.since
    falling = since < 2.0 and s.drops > 0
    place = st["along"] - st["slide"]
    if falling:   # the link breaks: each one falls a hand's width, a little late, then snaps back up
        late = st["late"][(np.floor(place / GAP).astype(int)) % 64]
        drop = np.clip((since - 0.7 * late) / 0.5, 0, 1) ** 2 * GAP * 1.5 * (since < 1.6)
        place = place + drop * np.where(g.post, 1.0, 0.4)
    n = place / GAP
    cell = np.floor(n)
    off = np.abs(n - cell - 0.5)
    white = (cell % 2) == 0

    # --- the formation: which part of the air they hold
    scene = (s.scene + (s.drops > 1)) % 4 if drive > 0.5 else -1
    level = 0.0
    if falling:
        shape = np.ones_like(y)
    elif scene == -1 or storm < 0.3 and s.drops == 0 and drive < 0.5:
        # a flat sheet, tilting like a hand held out of a car
        st["tilt"] = 1.0 * np.sin(0.098 * st["clock"])
        sheet = y * np.cos(st["tilt"]) + x * np.sin(st["tilt"]) + 0.25 * z * np.sin(0.06 * st["clock"])
        shape = hard(np.abs(sheet - 0.35 * np.sin(0.13 * st["clock"])) - 0.42)
        level = 0.17
    elif scene in (0, 3):   # the spearhead: a deep V, point first, through the floor every bar
        st["dive"] = (st["dive"] + beats * (0.6 + 0.2 * storm)) % 3.0   # a new one enters as the last one leaves
        v = (y - 1.1 * np.abs(x) + 0.3 * (1 - z) + st["dive"]) % 3.0
        shape = hard(np.abs(v - 0.85) - 0.80)
        if scene == 3 or s.drops > 1:   # and one going up through it
            u = (-y - 1.1 * np.abs(x) + 0.3 * (1 - z) + st["dive"] + 1.5) % 3.0
            shape = np.maximum(shape, hard(np.abs(u - 0.5) - 0.42))
        level = 0.10 + 0.14 * storm
    elif scene == 1:   # two squads round the cube, white high and red low, against each other
        st["lap_at"] += beats * (0.75 + 0.5 * storm)
        a = (st["lap"] - st["lap_at"]) % 4
        b = (st["lap"] + st["lap_at"]) % 4
        shape = np.where(y > 0, a < 1.7, b < 1.7).astype(np.float32)
        white = y > 0
        level = 0.10 + 0.14 * storm
    else:   # a wall that flips over on every other beat, half a turn each time
        t = st["clock"] / 2
        turn = np.pi * (np.floor(t) + np.clip((t % 1) * 2.2, 0, 1) ** 2) / 2 + 0.6
        shape = hard(-(x * np.cos(turn) + y * np.sin(turn)) + 0.12)
        level = 0.10 + 0.14 * storm
    togo = s.togo
    climb = 0 < togo < 8
    if climb:   # they climb, and squeeze into the top girder
        low = 1.0 - 1.7 * (togo / 8)
        shape = shape * hard(low - y)
        level = 0.0

    # --- the lights. The rotors swell them; a kick makes the formation solid for a moment
    width = 0.17 + 0.10 * big + 0.13 * st["swell"] + 0.16 * st["kick"] * big
    dot = np.clip((width - off) / 0.05, 0, 1)
    ghost = np.clip((0.16 - off) / 0.05, 0, 1) * level
    bright = 0.42 + 0.38 * big + 0.25 * st["kick"] * drive
    lamps = (dot * shape * bright + ghost * (1 - shape)) * st["front"] * alive
    lamps = lamps * np.where(g.corner, 0.7, 1.0)
    if falling:
        rgb += c["red"] * (1.25 * lamps)[:, None]
        rgb += c["white"] * (hard(np.abs(y - 1 + 2.4 * (since % 1.0) ** 2) - 0.13) * st["front"] * alive)[:, None]
    else:
        rgb += np.where(white[:, None], c["white"] * 0.85, c["red"] * 1.1) * lamps[:, None]
        # a dark red wash between them inside the formation, so it reads as one body from far away
        rgb += c["deep"] * (shape * (0.10 + 0.50 * st["swell"] * big) * st["front"] * alive)[:, None]

    # --- the snare: strobes on two front corners, left and right by turns, with one behind
    if drive > 0.3 and not climb:
        lamp = g.corner * (x * y * st["side"] > 0) * (0.25 + 0.75 * (z > 0))
        rgb += c["lamp"] * (lamp * st["snap"] * drive * alive)[:, None]
    rgb *= max(s.light, 0.55 * s.hero_light if climb else 0.0)
