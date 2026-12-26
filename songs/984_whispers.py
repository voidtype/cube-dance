"""The rock whispers back. Hair-thin rust lines start at the far corner of the face and feel their way over cold
slate towards the near one, both ways round, stopping dead whenever the sound does. When the weight comes the lines
join into one seam that opens and breathes out copper light: the bass prises it wider, the kick shunts the rock
either side. Later it turns, then the rock splits into strata that open one after another, then the light runs down
the cracks like something poured. Before a chorus the rock closes to a hair, and at the end the lines draw back.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Whispers (Part II)", "artist": "Culprate", "bpm": 140, "seconds": 334}
SWATCHES = {"rust": "#d63a08", "copper": "#ff7a2a", "hot": "#ffd0a0", "slate": "#2c5a78", "verdigris": "#25c79a"}
KNOBS = {"breath": Knob(1.0, 0.3, 1.5)}
PADS = {"open": Pad("hold", "copper"), "strike": Pad("fire", "verdigris")}


def setup(cube):
    g = Place(cube)
    rng = cube.rng
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    # How far a crack has to go from the bottom left of the front face, along the frame. 2 edges is the far corner of the face.
    from_start = ((x + 1) + (y + 1) + 1.0 * (1 - z)) / 2
    lanes = len(cube.runs)
    keep = rng.random(lanes) < 0.48                                    # the strips a crack chose
    late = rng.random(lanes) * 0.35
    jag = 0.05 * np.sin(from_start * 23) + 0.03 * np.sin(from_start * 57)
    return {
        "hero": Hero("voice", 250, 1400), "score": Score(), "xyz": cube.xyz.astype(np.float32) / 1.3, "x": x, "y": y, "z": z,
        "deep": np.where(z > 0, 1.0, 0.5).astype(np.float32),
        "far": (from_start + late[g.run]).astype(np.float32), "crack": keep[g.run].astype(np.float32), "jag": jag.astype(np.float32),
        "chip": np.clip(1.4 * rng.random(cube.n) - 0.2, 0, 1).astype(np.float32),
        "grow": 0.0, "wide": 0.03, "shift": 0.0, "shove": 1.0, "crackle": 0.0, "turn": 0.0, "busy": 0.0, "pour": 0.0,
        "began": 0, "since": 99.0, "rest": 99.0, "soft": 0.0, "full": 0.3, "moving": 0.0, "bed": 0,
    }


def add(rgb, mask, colour):
    rgb += mask[:, None].astype(np.float32) * colour


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st.update(grow=0.0, busy=0.0, soft=0.0, rest=99.0, since=99.0, began=ear.beats)

    # --- how heavy it is
    wave = f.audio.wave
    loud = float(np.sqrt(np.mean(np.square(np.asarray(wave).mean(axis=1))))) if wave is not None and len(wave) >= 32 else 0.35 * s.drive
    st["soft"] += (loud - st["soft"]) * (1 - np.exp(-dt / (0.25 if loud > st["soft"] else 0.6)))
    st["full"] = max(st["soft"], st["full"] * np.exp(-dt / 400), 0.3)
    heavy = float(np.clip((st["soft"] / st["full"] - 0.52) / 0.16, 0, 1))
    st["since"] = min(99.0, st["since"] + beats)
    if s.drop or heavy > 0.7 and st["rest"] > 12 and ear.beat:
        st.update(since=0.0, began=ear.beats, rest=0.0, wide=0.6, bed=st["bed"] + 1)
    elif heavy < 0.3:
        st["rest"] += beats
    st["busy"] += (max(heavy, st["since"] < 8) - st["busy"]) * (1 - np.exp(-dt / (0.1 if heavy > st["busy"] else 0.8)))
    busy, alive = st["busy"], min(1.0, 4 * f.energy)
    act = ((ear.beats - st["began"]) // 32 + st["bed"] - 1) % 4
    # The deck says a chorus is close: the rock shuts to a hair, then bursts
    shut = float(np.clip((9 - s.togo) / 6, 0, 1)) if s.togo < 9 else 0.0

    # --- the hits
    if ear.beat:
        st["shove"] = -st["shove"]
    if ear.snap:
        st["crackle"] = 1.0
    st["crackle"] *= np.exp(-dt / (0.5 * s.span))
    st["shift"] += (0.16 * st["shove"] * busy - st["shift"]) * (1 - np.exp(-dt / (0.10 * s.span)))
    want = 0.05 + (0.13 + 0.30 * ear.rumble + 0.12 * h.level) * f.knob["breath"] * (1 - shut)
    want = max(want, 0.55 if f.pad["open"].held or st["since"] < 3 else 0.0)
    st["wide"] += (want - st["wide"]) * (1 - np.exp(-dt / (0.04 if want > st["wide"] else 0.28 * s.span)))

    # --- whispers: lines that feel their way, only while something is sounding
    heard = float(np.clip((max(h.level, 0.8 * ear.voice, 0.7 * ear.air) - 0.3) / 0.25, 0, 1)) * (alive > 0.1)
    st["moving"] += (heard - st["moving"]) * (1 - np.exp(-dt / 0.06))
    st["grow"] += beats / 26 * st["moving"] * (1 + 1.5 * h.level)
    if st["grow"] > 3.9:
        st["grow"] = 0.0
    tip, far = st["grow"] % 3.9, st["far"]
    whisper = 1 - busy
    if whisper > 0.02:
        fade = float(np.clip((3.9 - tip) / 0.4, 0, 1)) * whisper
        lit = (far < tip) * st["crack"]
        behind = tip - far
        add(rgb, lit * st["deep"], c["rust"] * (0.42 + 0.35 * h.level) * fade)
        head = (behind > 0) * np.clip(1 - behind / (0.22 + 0.3 * h.level), 0, 1)
        add(rgb, head * st["deep"], c["hot"] * (0.45 + 0.55 * st["moving"]) * fade)
        # the slate answers: a cold sheet crosses back the other way, a bar to an edge
        back = 3.0 - (f.t / s.span / 8 % 1.0) * 3.6
        add(rgb, (np.abs(far - st["jag"] - back) < 0.28) * (1 - st["crack"]) * st["deep"], c["slate"] * (0.45 + 0.5 * ear.voice) * whisper * (0.3 + 0.7 * alive))

    # --- the seam
    if busy > 0.02:
        turn = {0: 0.0, 1: st["turn"], 2: 0.0, 3: 0.35 * st["shove"]}[act]
        st["turn"] = st["turn"] + beats * np.pi / 16 if act == 1 else 0.0
        p = turned(st["xyz"], roll=-np.pi / 4 + turn, yaw=0.25)
        d = p[:, 1] + st["jag"] + st["shift"] * np.sign(p[:, 0]) * 0.6
        wide = st["wide"]
        if act == 2:                                  # strata: five seams, the beat opens them in turn
            layer = np.floor((d + 1.75) / 0.7)
            d = (d + 1.75) % 0.7 - 0.35
            mine = np.abs((layer - ear.beats + 2) % 5 - 2)
            wide = wide * np.choose(np.minimum(mine, 2).astype(int), [0.62, 0.30, 0.10])
        gap = np.abs(d)
        body = np.clip((wide - gap) / 0.03, 0, 1)
        core = np.clip(1 - gap / (0.55 * wide + 0.02), 0, 1)
        # the rock: slabs of slate at the lips, knocked by the kick, chipped by the snare
        lip = np.clip(1 - np.abs(gap - wide - 0.2) / 0.13, 0, 1)
        add(rgb, lip * st["deep"], c["slate"] * (0.5 + 0.5 * ear.thump) * busy * (1 - shut))
        add(rgb, ((st["chip"] + gap * 0.3) < 0.62 * st["crackle"]) * (gap > wide) * st["deep"], c["verdigris"] * 0.85 * st["crackle"] * busy * (1 - shut))
        if act == 3:                                  # poured: beads of light run down the cracks from the near corner
            st["pour"] = (st["pour"] + beats / 2) % 1.0
            run = (far * 1.1 + st["pour"]) % 1.0
            add(rgb, np.clip(1 - run / (0.25 + 0.35 * ear.rumble), 0, 1) * st["deep"], c["copper"] * 0.95 * busy * (1 - shut))
        shade = busy * (1 - 0.75 * body)
        rgb *= (1 - busy + shade)[:, None]
        rgb *= s.light
        lit = busy * max(s.hero_light, 0.5) * (0.4 + 0.6 * alive)
        add(rgb, body * (0.6 + 0.4 * st["deep"]), c["copper"] * (0.72 + 0.28 * ear.rumble) * lit)
        add(rgb, core * (0.5 + 0.5 * st["deep"]), c["hot"] * (0.12 + 0.42 * h.level) * lit)
        if st["since"] < 6:                           # it bursts: a front of copper runs out from the seam to the ends
            reach = st["since"] * 0.75
            add(rgb, np.clip(1 - np.abs(reach - gap) / 0.3, 0, 1) * st["deep"], c["copper"] * float(0.9 * (1 - st["since"] / 6)))
    if f.pad["strike"].pressed:
        st["crackle"] = 1.0
    np.clip(rgb, 0, 1, out=rgb)
