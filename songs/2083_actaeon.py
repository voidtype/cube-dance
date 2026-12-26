"""A hunter blunders on a goddess bathing. A silver pool lies still across the floor with one pale upright shape in
it, the right front post, and a russet dot stops dead in the reeds on the left. She only has to look: her eye opens
along the roof towards him. At the drop antlers branch out of his corner, forking wider on every chord with bone
tines, and he bounds off round the front as a stag, through his own torches, which flare as he passes. In the second
drop antlers grow from both corners and lock on the roof, and in the last his own white hounds are after him."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Saw You for the First Time", "artist": "Laurence Guy", "bpm": 121.0, "seconds": 404}
SWATCHES = {"silver": "#a9c4e8", "pale": "#e4ecff", "russet": "#ff2606", "bone": "#ffe2a8", "torch": "#ff8a12",
            "reed": "#1f7a4a", "night": "#122a66"}


def setup(cube):
    g = Place(cube)
    front = g.z > 0.72
    x, y, d = (g.x + 1) / 2, (g.y + 1) / 2, (1 - g.z) / 2
    # a lap of the front frame: up the left post, over the roof, down the right, back along the floor (0-4)
    ang = np.arctan2(g.x, g.y)
    lap = np.where(g.x < -0.72, y, np.where(g.y > 0.72, 1 + x, np.where(g.x > 0.72, 3 - y, 4 - x)))
    # how far the antlers must grow to get here from the hunter's corner, along the frame
    left = np.where(g.x < -0.72, y, np.where(g.y > 0.72, 1 + x, np.where(g.y < -0.72, 0.35 + x, 1.35 + y)))
    right = np.where(g.x > 0.72, y, np.where(g.y > 0.72, 2 - x, np.where(g.y < -0.72, 1.35 - x, 1.35 + y)))
    torches = np.array([0.5, 1.33, 1.67, 2.5, 3.3, 3.7])
    gap = np.abs((lap[:, None] - torches[None] + 2) % 4 - 2)
    return {"hero": Hero("stab", 320, 1600), "score": Score(), "at": g, "front": front, "lap": lap.astype(np.float32),
            "left": (left + 0.9 * d).astype(np.float32), "right": (right + 0.9 * d).astype(np.float32),
            "deep": d.astype(np.float32), "x": x.astype(np.float32), "y": y.astype(np.float32), "ang": ang,
            "floor": g.y < -0.72, "torch": gap.min(axis=1).astype(np.float32), "which": gap.argmin(axis=1), "places": torches, "flare": np.zeros(6),
            "clock": 0.0, "grow": 0.0, "stag": 0.0, "goal": 0.0, "ring": [], "look": 0.0, "wild": 0.0, "way": 1,
            "tine": 0, "leap": 9.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["ring"].clear()
        st["grow"] = 0.0
    alive = min(1.0, 3 * f.energy)
    st["clock"] += beats
    ease = lambda x, to, slow: x + (to - x) * (1 - np.exp(-beats / slow))
    st["wild"] = ease(st["wild"], float(np.clip((s.storm - 0.45) / 0.3, 0, 1)), 0.3)
    if s.drop:
        st["wild"] = 1.0
    wild, calm = st["wild"], 1 - st["wild"]
    build = float(np.clip(1 - s.togo / 16, 0, 1)) if s.togo < 90 else 0.0
    front, deep, x, y, lap = st["front"], st["deep"], st["x"], st["y"], st["lap"]
    scene = s.scene % 4

    # the pool: a still silver floor. Low notes send one flat ring out across it.
    if ear.kick and s.drive > 0.3 or h.note and s.drive < 0.4:
        st["ring"] = st["ring"][-3:] + [0.0]
    st["ring"] = [a + beats for a in st["ring"] if a < 3]
    from_her = np.hypot(x - 1, deep)
    still = front * (0.30 * (1 - wild))
    pool = still * (1 + 0.6 * np.sin(5 * from_her * TAU - st["clock"] * 0.8) * (0.4 + ear.rumble))
    for a in st["ring"]:
        pool = pool + 0.65 * np.clip(1 - np.abs(from_her - 0.55 * a) / 0.09, 0, 1) * (1 - a / 3)
    rgb += c["silver"] * (st["floor"] * np.maximum(pool, 0) * alive * (1 - 0.35 * wild) * (1 - 0.6 * build))[:, None]

    # the goddess: one pale post, standing in it. Her light rises and falls with the chords.
    if calm > 0.02:
        her = front & (x > 0.86) & (y > 0.1)
        rise = np.clip((0.42 + 0.5 * h.level + 0.1 * s.drive - y) * 14, 0, 1)
        rgb += c["pale"] * (her * rise * (0.5 + 0.5 * h.level) * calm * alive * (1 - 0.5 * build))[:, None]
        back = (deep > 0.86) & (x > 0.86) & ~st["floor"]
        rgb += c["night"] * (back * 0.6 * calm * alive)[:, None]
        # reeds on the left, thin and green, leaning with the hats, and the hunter in them
        sway = 0.05 * np.sin(st["clock"] * TAU / 8 + 9 * deep) + 0.12 * ear.air * s.drive
        tall = 0.25 + 0.55 * g.lane + sway + 0.12 * ear.thump * s.drive
        reeds = (x < 0.14) & ~st["floor"] & (y < tall)
        rgb += c["reed"] * (reeds * (np.sin(38 * y + 20 * g.lane) > -0.1) * calm * alive * (0.75 - 0.35 * deep) * (1 - 0.7 * build))[:, None]
        creep = 0.18 + 0.5 * min(1.0, s.opened / 96) if s.drops == 0 else 0.6
        dot = np.clip((0.10 + 0.03 * ear.thump - np.abs(y - creep)) * 24, 0, 1) * (x < 0.14) * front
        rgb *= (1 - 0.9 * dot * calm)[:, None]
        rgb += c["russet"] * (dot * calm * alive * 1.2)[:, None]
        # his torches are already burning low along the roof while the drums play
        rgb += c["torch"] * (np.clip((0.09 + 0.07 * ear.thump - np.where(y > 0.86, st["torch"], 9)) * 20, 0, 1) * front * s.drive * calm * alive * (1 - build))[:, None]
        # she looks: a pale line runs along the roof from her to him as the drop comes near
        st["look"] = ease(st["look"], build, 1.0)
        eye = front & (y > 0.86) & (x > 1 - 1.05 * st["look"]) & (np.abs(x - (1 - st["look"])) < 0.12)
        rgb += c["pale"] * (eye * st["look"] * calm * alive)[:, None]

    # antlers: they fork wider on every chord, then draw back a little
    if s.drop:
        st["grow"], st["way"], st["goal"], st["stag"] = 1.5, (-1 if s.drops % 2 == 0 else 1), 0.0, 0.0
    if h.note and wild > 0.3:
        st["grow"] = min(2.9, st["grow"] + 0.5)
        st["tine"] += 1
    if ear.beat and st["grow"] > 2.75 and ear.beats % 8 == 0:
        st["grow"] = 0.9                               # shed, and grown again
    st["grow"] = max(0.6, st["grow"] - 0.05 * beats) if wild > 0.05 else 0.0
    if wild > 0.02:
        ways = [st["left"], st["right"]] if s.drops % 2 == 0 else [st["left"]] if scene % 2 == 0 else [st["right"]]
        for path in ways:
            here = np.clip((st["grow"] - path) * 14, 0, 1)
            beam = np.abs(path * 4 % 1.0 - 0.5) > 0.17                    # bone, notched where a tine leaves it
            prong = (path * 4 + st["tine"]) % 3 < 1                       # one tine in three is lit up by this chord
            thin = np.where(front, 1.0, 0.5 * (g.lane > 0.6))
            rgb += c["bone"] * (here * beam * thin * wild * alive * (0.42 + 0.35 * ear.thump + 0.45 * prong * h.level))[:, None]
            tip = np.clip(1 - np.abs(st["grow"] - path - 0.05) / 0.09, 0, 1)
            rgb += c["pale"] * (tip * wild * alive * (0.5 + 0.5 * h.level) * thin)[:, None]

    # the stag: one bound a beat round the front, and every torch he passes flares
    if ear.beat and wild > 0.3:
        st["goal"] += (0.5 if scene != 3 else 1.0) * st["way"]
        st["leap"] = 0.0
    st["leap"] += beats
    st["stag"] += (st["goal"] - st["stag"]) * (1 - np.exp(-beats / 0.22))
    at = st["stag"] % 4
    st["flare"] *= np.exp(-beats / 1.1)
    close = np.abs((st["places"] - at + 2) % 4 - 2) < 0.22
    st["flare"][close] = 1.0
    if wild > 0.02:
        lick = 0.07 + 0.17 * st["flare"] + 0.03 * ear.crack
        jag = 0.9 + 0.2 * np.sin(40 * g.lane + 3 * st["clock"])
        mine = st["which"]
        fire = np.clip((lick[mine] * jag - st["torch"]) * 18, 0, 1) * (0.35 + 0.75 * st["flare"][mine]) * np.where(front, 1.0, 0.4 * (deep > 0.86))
        rgb *= (1 - 0.8 * np.clip(fire, 0, 1) * wild)[:, None]
        rgb += c["torch"] * (fire * wild * alive)[:, None]
    rgb *= s.light
    if wild > 0.02:
        off = ((lap - at + 2) % 4 - 2) * st["way"]               # ahead of him is positive
        size = 0.17 + 0.07 * np.exp(-st["leap"] / 0.3)
        stag = np.clip((size - np.abs(off)) * 22, 0, 1) * (deep < 0.2)
        streak = np.clip(1 + off / 0.75, 0, 1) * (off < 0) * (deep < 0.2)
        rgb *= (1 - np.maximum(stag, 0.7 * streak) * wild)[:, None]
        rgb += c["russet"] * ((stag * 1.25 + 0.55 * streak) * wild * alive)[:, None]
        if s.drops >= 3 or s.drops and scene >= 2:               # three white hounds, close behind
            for k in range(3):
                run = np.abs(off + 0.72 + 0.27 * k + 0.05 * np.sin(st["clock"] * TAU + 2 * k))
                hound = np.clip((0.08 - run) * 26, 0, 1) * (deep < 0.2)
                rgb *= (1 - hound * wild)[:, None]
                rgb += c["pale"] * (hound * wild * alive * 1.1)[:, None]
