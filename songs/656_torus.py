"""A fat doughnut of teal light, always rolling through itself like a smoke ring, tumbles slowly through the
front of the frame and is only seen where the bars cut it: two spots, then four, then a whole square. The
bass fattens it, a kick swells it and a snare knocks it round. Before a drop it starves to a wire hoop. On
the drop a second doughnut, orange, threads its hole, and the two roll on locked like chain links, white
where they touch. Later the pair wheels round the front face, and then an endless teal and orange chain is
hauled across it, a link at a time. Each note of the lead sends a bright bead round the rings.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, turned

API = 1
SONG = {"title": "Torus", "artist": "Sub Focus", "bpm": 110.0, "seconds": 350}
SWATCHES = {"teal": "#00cdb0", "deep": "#00515e", "orange": "#ff6500", "rust": "#7a1c00", "cream": "#fff2d8"}
TAU = 2 * np.pi


def setup(cube):
    xyz = np.asarray(cube.xyz, np.float32)
    both = xyz.copy()
    both[:, 2] = np.abs(both[:, 2])  # the back copies the front
    return {"hero": Hero("lead", 300, 1000), "score": Score(), "xyz": xyz, "both": both, "flow": 0.0, "tumble": 0.0,
            "roll": 0.0, "goal": 0.0, "haul": 0.0, "pull": 0.0, "swell": 0.0, "knock": 0.0, "starve": 0.0,
            "thick": 0.36, "beads": [], "side": 0, "wide": 0.0}


def ring(q, upright, r, thick, st):
    """One doughnut. Gives the lights inside it and how bright each is, with its beads."""
    a, h, b = (q[:, 0], q[:, 2], q[:, 1]) if upright else (q[:, 0], q[:, 1], q[:, 2])
    out = np.hypot(a, b) - r
    deep = np.hypot(out, h)
    k = np.flatnonzero(deep < thick)
    turn = np.arctan2(h[k], out[k]) / TAU  # round the tube
    bars = ((turn * 3 + st["flow"]) % 1.0) < 0.55
    rim = deep[k] > thick - 0.07
    level = np.where(rim, 0.95, np.where(bars, 0.80, 0.26))
    bead = np.zeros(len(k), np.float32)
    if st["beads"] and len(k):
        long = np.arctan2(b[k], a[k]) / TAU  # round the hole
        for age, start in st["beads"]:
            gap = np.abs((long - start - age * 0.5 + 0.5) % 1.0 - 0.5)
            bead = np.maximum(bead, (gap < 0.055) * np.exp(-age / 0.9))
    return k, level, bead


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    if f.discontinuity:
        st["beads"], st["starve"], st["swell"] = [], 0.0, 0.0
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    busy = s.drive

    def ease(name, to, up, down=None):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up)))

    # What's heard: the kick swells it, the snare knocks it round, the bass keeps it fat and rolling
    st["swell"] = 1.0 if ear.kick else st["swell"] * np.exp(-beats / 0.35)
    if ear.snap and st["knock"] < 0.35:
        st["knock"] = 1.0
        st["goal"] += 0.55 + 0.25 * s.storm
    st["knock"] *= np.exp(-beats / 0.4)
    linked = s.drops > 0 and s.storm > 0.3 and busy > 0.4
    st["flow"] = (st["flow"] - beats * (0.25 + 0.75 * ear.rumble * busy)) % 1.0
    st["tumble"] += beats * (0.16 + 0.10 * busy)
    st["goal"] += beats * (0.22 + 0.25 * s.storm)
    st["roll"] += (st["goal"] - st["roll"]) * (1 - np.exp(-beats / 0.16))
    if ear.beat:
        st["pull"] += 0.75  # half a link a beat
    st["haul"] += (st["pull"] - st["haul"]) * (1 - np.exp(-beats / 0.22))
    hungry = float(np.clip((8 - s.togo) / 6, 0, 1)) if s.togo < 8 and s.since > 4 else 0.0
    ease("starve", hungry, 0.4, 0.05)
    ease("wide", 1.0 if busy > 0.4 and s.opened >= 16 else 0.0, 1.5)
    if h.note:
        st["side"] += 1
        st["beads"] = st["beads"][-3:] + [[0.0, (st["side"] * 0.38) % 1.0]]
    st["beads"] = [[age + beats, start] for age, start in st["beads"] if age < 2.5]

    fat = 0.09 * st["swell"] * busy + 0.06 * ear.rumble
    power = (0.52 + 0.20 * ear.rumble + 0.28 * st["swell"] * busy) * alive
    if linked:
        scene = (s.scene + s.drops - 1) % 3
        thick = 0.52 + fat
        glow = (0.88 + 0.25 * ear.rumble + 0.25 * st["swell"]) * alive
        if scene == 2:  # the chain, hauled across
            p = turned(st["both"], roll=0.22 * np.sin(st["tumble"] * 0.6), at=(0.0, 0.0, 0.85))
            one, two = p.copy(), p
            way = -1 if s.drops % 2 else 1
            one[:, 0] = (p[:, 0] + way * st["haul"] + 1.5) % 3.0 - 1.5
            two[:, 0] = (p[:, 0] + way * st["haul"]) % 3.0 - 1.5
        else:
            if scene == 0:  # rolling along together about their long side
                p = turned(st["both"], pitch=st["roll"], at=(0.0, 0.0, 0.8))
            else:  # the pair wheels round the front face
                p = turned(st["both"], pitch=0.35 * st["roll"], roll=-st["roll"], at=(0.0, 0.0, 0.8))
            one, two = p + np.array([0.6, 0, 0], np.float32), p - np.array([0.6, 0, 0], np.float32)
        ka, la, ba = ring(one, True, 1.1, thick, st)
        kb, lb, bb = ring(two, False, 1.1, thick, st)
        rgb[ka] += (c["deep"] * 0.35 + c["teal"] * la[:, None]) * glow
        inside = np.zeros(len(rgb), bool)
        inside[ka] = True
        touch = kb[inside[kb]]
        rgb[kb] = (c["rust"] * 0.35 + c["orange"] * lb[:, None]) * glow
        rgb[touch] = c["cream"] * (0.45 + 0.55 * max(st["knock"], st["swell"])) * alive
        rgb *= s.light
        rgb[ka] += c["cream"] * (ba * 0.9 * alive * s.hero_light)[:, None]
        rgb[kb] += c["cream"] * (bb * 0.9 * alive * s.hero_light)[:, None]
        return

    # One doughnut alone. With the beat it's big and doubled front and back, without it it's a drifting ring
    where = st["both"] if st["wide"] > 0.5 else st["xyz"]
    calm = 1 - busy
    nod = 0.75 * np.sin(st["tumble"]) + 0.25 * np.sin(st["roll"]) * busy
    p = turned(where, yaw=0.9 * np.sin(st["tumble"] * 0.7 + 1), pitch=nod, roll=0.4 * st["roll"],
               at=(0.35 * calm * np.sin(st["tumble"] * 0.5), 0.0, 1.0))
    thick = (0.34 + 0.13 * st["wide"] + fat) * (1 - 0.72 * st["starve"])
    k, level, bead = ring(p, True, 1.42 + 0.06 * st["swell"] * busy, thick, st)
    power *= 1 - 0.45 * st["starve"]
    shade = level[:, None] * c["teal"] + 0.45 * c["deep"]
    if s.drops:  # it remembers the other one: its bars smoulder orange
        shade = np.where((level < 0.5)[:, None], c["orange"] * 0.42, shade)
    rgb[k] += shade * (power * (1 - 0.25 * h.shine))
    rgb *= s.light
    rgb[k] += c["cream"] * (bead * alive * s.hero_light)[:, None]
