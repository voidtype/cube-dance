"""The rock whispers back. Hair-thin rust lines start at the far corner of the face and feel their way over cold
slate towards the near one, both ways round, stopping dead whenever the sound does. When the weight comes they join
into one seam: a narrow slanted slice right through the cube, raw orange-red with a verdigris edge. It starts as a
hairline and tears open over two beats. Above it the rock is black, and below it embers run down out of the crack. The
bass prises it wider and the kick shunts the two halves of the rock past each other. Each drop moves it differently:
the seam lies the other way, then splits into two that open in turn, then empties itself down one front post.
Before a chorus the rock closes to a hair, and at the end the lines draw back.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Whispers (Part II)", "artist": "Culprate", "bpm": 140, "seconds": 334}
SWATCHES = {"rust": "#d63a08", "raw": "#ff3606", "ember": "#b81c02", "hot": "#ffd0a0", "slate": "#2c5a78", "verdigris": "#25c79a"}
KNOBS = {"breath": Knob(1.0, 0.3, 1.5)}
PADS = {"open": Pad("hold", "raw"), "strike": Pad("fire", "verdigris")}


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
        "hero": Hero("voice", 250, 1400), "score": Score(), "x": x, "y": y, "z": z,
        "deep": np.where(z > 0, 1.0, 0.5).astype(np.float32),
        "far": (from_start + late[g.run]).astype(np.float32), "crack": keep[g.run].astype(np.float32), "jag": jag.astype(np.float32),
        "chip": np.clip(1.4 * rng.random(cube.n) - 0.2, 0, 1).astype(np.float32),
        "grow": 0.0, "wide": 0.03, "shift": 0.0, "shove": 1.0, "crackle": 0.0, "lean": 1.0, "busy": 0.0, "pour": 0.0, "act": 3, "lift": 0.0,
        "post": [((x * way > 0.7) & (z > 0.7)).astype(np.float32) for way in (-1, 1)],
        "sill": ((y < -0.7) & (z > 0.7)).astype(np.float32), "lane": g.lane.astype(np.float32),
        "began": 0, "since": 99.0, "rest": 99.0, "first": 3, "soft": 0.0, "full": 0.3, "moving": 0.0,
    }


def add(rgb, mask, colour):
    rgb += mask[:, None].astype(np.float32) * colour


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st.update(grow=0.0, busy=0.0, soft=0.0, rest=99.0, since=99.0, began=ear.beats, first=3, act=3)

    # --- how heavy it is
    wave = f.audio.wave
    loud = float(np.sqrt(np.mean(np.square(np.asarray(wave).mean(axis=1))))) if wave is not None and len(wave) >= 32 else 0.35 * s.drive
    st["soft"] += (loud - st["soft"]) * (1 - np.exp(-dt / (0.25 if loud > st["soft"] else 0.6)))
    st["full"] = max(st["soft"], st["full"] * np.exp(-dt / 400), 0.3)
    heavy = float(np.clip((st["soft"] / st["full"] - 0.52) / 0.16, 0, 1))
    st["since"] = min(99.0, st["since"] + beats)
    if s.drop or heavy > 0.7 and st["rest"] > 12 and ear.beat:
        st.update(since=0.0, began=ear.beats, rest=0.0, wide=0.02, first=(st["act"] + 1) % 4)   # never the same move twice
    elif heavy < 0.3:
        st["rest"] += beats
    st["busy"] += (max(heavy, st["since"] < 8) - st["busy"]) * (1 - np.exp(-dt / (0.1 if heavy > st["busy"] else 0.8)))
    busy, alive = st["busy"], min(1.0, 4 * f.energy)
    act = st["act"] = ((ear.beats - st["began"]) // 32 + st["first"]) % 4
    # The deck says a chorus is close: the rock shuts to a hair, then bursts
    shut = float(np.clip((9 - s.togo) / 6, 0, 1)) if s.togo < 9 else 0.0

    # --- the hits
    if ear.beat:
        st["shove"] = -st["shove"]
    if ear.snap:
        st["crackle"] = 1.0
    st["crackle"] *= np.exp(-dt / (0.5 * s.span))
    st["shift"] += (0.16 * st["shove"] * busy - st["shift"]) * (1 - np.exp(-dt / (0.10 * s.span)))
    want = 0.03 + (0.09 + 0.10 * ear.rumble + 0.05 * h.level) * f.knob["breath"] * (1 - shut)
    if st["since"] < 6:                               # a hairline first, torn open over two beats
        want = 0.02 + 0.32 * min(1.0, st["since"] / 2) ** 1.5 if st["since"] < 3 else 0.30
    if f.pad["open"].held:
        want = 0.45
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

    # --- the seam: a slanted slice through the whole cube
    if busy > 0.02:
        x, y, wide = st["x"], st["y"], st["wide"]
        st["lean"] += ((-1 if act == 1 else 1) - st["lean"]) * (1 - np.exp(-beats / 0.4))
        turns = f.t / s.span / 16
        st["lift"] += (0.10 * np.sin(2 * np.pi * turns) - st["lift"]) * (1 - np.exp(-beats))
        d = 0.90 * y + 0.43 * st["lean"] * x + 0.08 * st["z"] - st["lift"] + 0.6 * st["jag"]
        d = d + 0.6 * st["shift"] * np.sign(x)              # the halves of the rock slip past each other
        above, below = d, d
        half = wide
        if act == 2:                                  # split: two seams, the beat opens one and then the other
            pick = d > 0
            half = np.where(pick == (st["shove"] > 0), 1.15 * wide, 0.4 * wide + 0.02)
            d = np.abs(d) - 0.42
            below = above + 0.42
        gap = np.abs(d)
        body = gap < half
        edge = (gap >= half) & (gap < half + 0.05 + 0.2 * wide)
        open_ = busy * (1 - shut)
        fresh = max(0.0, 1 - st["since"] / 8)
        # embers run down out of the crack, short and dark between. The rock above stays black
        st["pour"] = (st["pour"] + beats * (0.55 + 0.5 * ear.rumble + 0.6 * fresh)) % 60
        depth = -below - wide
        run = (depth * 1.6 - st["pour"] + st["lane"] * 3) % 1.0
        reach = 0.75 + 0.5 * ear.rumble + 1.0 * fresh
        drops = (depth > 0.22) & (depth < reach) & (run < 0.26 + 0.2 * fresh)
        layer = np.zeros_like(rgb)
        add(layer, drops * st["deep"], c["ember"] * (0.55 + 0.35 * ear.thump) * open_)
        add(layer, drops * (run > 0.18) * st["deep"], c["raw"] * 0.4 * open_)
        # the snare knocks green chips off the lips
        add(layer, (st["chip"] < 0.8 * st["crackle"]) * (gap > half) * (gap < half + 0.26) * st["deep"], c["verdigris"] * 0.9 * st["crackle"] * open_)
        if act == 3:                                  # poured: it empties itself down one front post and over the sill
            way = (ear.beats - st["began"]) // 8 % 2
            post, side = st["post"][way], 1 if way else -1
            fall = ((1 - y) * 1.3 - st["pour"] * 2.2) % 1.0
            layer *= (1 - post)[:, None]
            add(layer, post * (y < 0.8) * (1 - y < 0.3 + st["since"]) * (fall < 0.62), c["raw"] * open_)
            spill = 1.7 * (0.35 + 0.65 * ear.rumble) * min(1.0, st["since"] / 3)
            add(layer, st["sill"] * (1 - post) * (1 - x * side < spill), c["raw"] * 0.85 * open_)
        rgb *= 1 - busy
        rgb += layer
        rgb *= s.light
        lit = busy * max(s.hero_light, 0.5) * (0.4 + 0.6 * alive)
        rgb[(body | edge) & (busy > 0.3)] = 0
        glow = 0.55 + 0.45 * st["deep"]
        add(rgb, body * glow, c["raw"] * (0.85 + 0.15 * ear.rumble) * lit)
        add(rgb, (gap < 0.35 * half) * glow, c["hot"] * (0.18 * h.level + 0.3 * fresh) * lit)
        add(rgb, edge * glow, c["verdigris"] * (0.55 + 0.35 * h.level) * lit * (1 - 0.7 * shut))
    if f.pad["strike"].pressed:
        st["crackle"] = 1.0
    np.clip(rgb, 0, 1, out=rgb)
