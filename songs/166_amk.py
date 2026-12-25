"""A modular synth in a dark barn. Tiny red patch lights blink on slow clocks of their own, and one
control voltage climbs for minutes: an amber ladder that fills one post, then the next, then the next.
A thin green filter sweep leans through the frame, and every note plugs into a jack as a hard bone block
with its cable colour cooling behind it.

The drop is that voltage let go. The four full posts drain through the floor and what they were charging
starts to run: a green wave wrapped round the cube, driven so hard that it clips flat along the top and
bottom rails and snaps up and down the posts between. Every eight bars someone repatches it: pulse-width
bars that each kick opens, two waves in opposite phase, two oscillators ring-modulated into blocks. The
voltage goes on climbing underneath, so each patch comes back tighter than it was. At the end the wave
shrinks to a flat line, the ladder runs down and the jacks are left blinking.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score, inside, skin, slab, turned

API = 1
SONG = {"title": "01 - AMK", "artist": "", "bpm": 141.84, "seconds": 291}
SWATCHES = {"volt": "#ff8a12", "lamp": "#ff1a0a", "scope": "#12ff6a", "cable": "#9a38ff", "bone": "#fff0d8"}
KNOBS = {"drive": Knob(1.0, 0.4, 1.6), "sweep": Knob(1.0, 0.2, 2.5)}
PADS = {"discharge": Pad("fire", "volt"), "invert": Pad("hold", "scope")}
CLIMB = 224.0  # beats for the voltage to fill all four posts
RUNGS = 14


def setup(cube):
    at, rng = Place(cube), cube.rng
    for name in ("x", "y", "z", "up", "around"):
        setattr(at, name, getattr(at, name).astype(np.float32))
    # Two jacks on every edge. Each light belongs to its nearest one.
    jacks = []
    for a in range(8):
        for d in (4, 2, 1):
            if not a & d:
                p, q = cube.corner_xyz[a], cube.corner_xyz[a ^ d]
                jacks += [p + (q - p) * 0.3, p + (q - p) * 0.7]
    jacks = np.array(jacks)
    gap = np.linalg.norm(cube.xyz[:, None] - jacks[None], axis=2)
    near = gap.argmin(axis=1)
    # A sequence walks from low jacks to high ones, so pitch chooses the shelf
    shelves = [rng.permutation(np.flatnonzero(np.abs(jacks[:, 1] - h) < 0.65)) for h in (-1.3, 0.0, 1.3)]
    return {"hero": Hero("lead", 300, 900), "score": Score(), "at": at, "gap": gap.min(axis=1), "near": near,
            "clock": 1 / rng.choice([3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 12.0], len(jacks)), "phase": rng.random(len(jacks)),
            "shelves": shelves, "turn": at.quarter,
            "beats": 0.0, "volts": 0.0, "wave": 0.0, "lfo": 0.0, "plugs": [], "count": 0, "drain": 9.0,
            "kick": 0.0, "tight": 0.0, "charge": 1.0, "patched": False}


def trace(at, cycles, phase, gain, size, thick):
    """A wave wrapped round the cube, clipped at the rails. Steep parts are drawn as solid strokes."""
    angle = TAU * (cycles * at.around - phase)
    raw = gain * np.sin(angle)
    steep = np.abs(gain * np.cos(angle)) * (np.abs(raw) < 1.1) * cycles
    return np.clip(1.5 - np.abs(at.y - size * np.clip(raw, -1, 1)) / (thick + 0.075 * steep), 0, 1)


def render(f, rgb):
    st, c, a = f.state, f.colour, f.audio
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, xyz = s.ear, f.cube.xyz
    beats = f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 0.25 + 4 * f.energy)
    if f.discontinuity:
        st["plugs"].clear()
        st.update(volts=0.0, drain=9.0, tight=0.0)
    if s.drop or f.pad["discharge"].pressed:
        # The first one empties everything. Later ones only have what has climbed since.
        st["charge"] = 1.0 if s.drops < 2 or f.pad["discharge"].pressed else st["volts"]
        st["drain"] = 0.0
    st["beats"] += way * beats
    st["drain"] += beats
    st["kick"] = 1.0 if ear.beat else st["kick"] * np.exp(-beats / 0.4)
    kick, storm, y = st["kick"], s.storm, at.y
    # Mixed in halfway, the patch is already running. With no deck, give the ladder 24 bars first.
    song = f.track if f.track and f.track.phrase else None
    st["patched"] = s.drops > 0 or bool(song and song.phrase.kind == "chorus") or not song and s.opened > 96 or (
        st["patched"] and not f.discontinuity)
    running = storm if st["patched"] else 0.0

    # The voltage: up while there's music, let go by the drop, and leaking away after it's over
    if st["drain"] < 3:
        st["volts"] = 0.0
    elif st["patched"] and storm < 0.62:
        st["volts"] = max(0.0, st["volts"] - beats / 60)
    elif f.energy > 0.06:
        st["volts"] = min(1.0, st["volts"] + beats / CLIMB)
    st["tight"] = min(1.0, st["tight"] + beats / 260 * running)

    # Patch lights
    on = (st["beats"] * st["clock"] + st["phase"]) % 1.0 < 0.45
    lamp = (st["gap"] < 0.07) * (0.12 + 0.88 * on[st["near"]])
    rgb += c["lamp"] * (lamp * (0.9 - 0.6 * running) * alive)[:, None]

    # The ladder, one post after another, with a hot rung on top that ticks on the beat
    full = 4 * st["volts"]
    level = np.clip(full - st["turn"], 0, 1)
    rung = np.floor(at.up * RUNGS) / RUNGS
    bar = (at.up * RUNGS % 1.0 < 0.62) * at.post
    lit = bar * (rung < level - 1 / RUNGS)
    head = bar * (np.abs(rung - np.floor(level * RUNGS - 1e-6) / RUNGS) < 0.01) * (st["turn"] == min(3, int(full)))
    under = 1 - 0.85 * running
    rgb += c["volt"] * (lit * (0.6 + 0.35 * kick * s.drive) * under)[:, None]
    rgb += c["bone"] * (head * (0.55 + 0.6 * kick) * alive * (1 - 0.5 * running))[:, None]

    # Slow filter sweep: a leaning sheet, seen only where the frame cuts it
    st["lfo"] += way * beats / 32 * f.knob["sweep"]
    if running < 0.6:
        yaw = 0.9 + st["lfo"] * 0.7
        p = turned(xyz, yaw, 0.75 + 0.3 * np.sin(st["lfo"] * 2.1), 0, (0, 1.35 * np.sin(TAU * st["lfo"]), 0))
        rgb += c["scope"] * (skin(slab(p, 0.0), 0.11 + 0.10 * ear.voice) * 0.95 * alive * (1 - running / 0.6))[:, None]

    # The patch itself
    if running > 0.02:
        grow = 1 - st["charge"] * (1 - np.clip(st["drain"] / 2, 0, 1))
        gain = 1.2 + (1.6 + 1.2 * ear.rumble) * f.knob["drive"] * running
        size = np.clip(running * 1.5 - 0.25, 0.04, 1) * 0.97 * grow
        st["wave"] += way * beats * (0.125 + 0.06 * st["tight"])
        scene, tight = (s.scene + 2 * max(0, s.drops - 1)) % 4, int(st["tight"] * 2.99)
        flip = -1 if f.pad["invert"].held else 1
        power = min(1.0, 2.2 * running) * (0.8 + 0.4 * kick)
        if scene == 0 or scene == 2:
            n = 1 + tight + (scene == 2)
            one = trace(at, n, st["wave"], flip * gain, size, 0.17 + 0.10 * kick)
            rgb += c["scope"] * (one * power)[:, None]
            rgb += c["bone"] * (np.clip(one * 3 - 2, 0, 1) * kick * 0.45 * power)[:, None]
            if scene == 2:
                two = trace(at, n, -st["wave"] * 0.5, -gain, size * 0.62, 0.13)
                rgb += c["cable"] * (two * (1 - one) * power * 1.2)[:, None]
        elif scene == 1:  # pulse width: each kick opens the bars and they squeeze shut
            p = turned(xyz, 0.6 + 0.25 * st["lfo"] * TAU, 0.6, 0)
            saw = np.abs((p[:, 1] * (0.55 + 0.25 * tight) - st["wave"] * 2) % 1.0 - 0.5)
            width = 0.06 + 0.15 * kick
            pulse = np.clip((width - saw) * 30, 0, 1)
            lip = np.clip(1 - np.abs(saw - width) * 40, 0, 1)
            rgb += c["volt"] * (pulse * power)[:, None] + c["bone"] * (lip * 0.5 * power)[:, None]
        else:  # ring modulation: light only where both oscillators are up
            p, q = turned(xyz, 0.5, 0.9, st["wave"] * 0.6), turned(xyz, -0.7, -0.8, -st["wave"] * 0.45)
            k = 0.45 + 0.18 * tight
            up1 = np.sin(TAU * (k * p[:, 1] - st["wave"])) > 0.0
            up2 = np.sin(TAU * (k * 1.33 * q[:, 1] + st["wave"] * 0.7)) > 0.0
            both = up1 & up2
            rgb += (c["cable"] * 0.9 + (c["lamp"] - c["cable"] * 0.9) * kick) * (both * power)[:, None]
            edge = np.abs(np.sin(TAU * (k * p[:, 1] - st["wave"]))) < 0.16
            rgb += c["scope"] * (edge * up2 * power * 0.9)[:, None]

    # The discharge: four full posts empty through the floor
    if st["drain"] < 3:
        fall = 1 - (st["drain"] / 2.4) ** 1.6
        rgb *= 1 - st["charge"] * max(0.0, 0.9 - st["drain"] / 2.4)
        height = np.clip(4 * st["charge"] - st["turn"], 0, 1)
        charged = at.post & (height > 0.02)
        column = charged * inside(at.up - fall * height, 0.01)
        top = np.clip(1 - np.abs(at.up - fall * height) / 0.07, 0, 1) * charged
        rgb += c["volt"] * column[:, None] + c["bone"] * top[:, None]
        rgb += c["volt"] * ((y < -0.93) * ~at.post * st["charge"] * np.clip(st["drain"] - 1.4, 0, 1) * np.clip(3 - st["drain"], 0, 1))[:, None]

    rgb *= (1 - 0.35 * h.shine) * s.light

    # The hero: notes plug in, with the last few cooling to the colour of their cable
    if h.note:
        shelf = st["shelves"][int(np.clip(h.pitch * 3, 0, 2))]
        st["count"] += 1
        st["plugs"] = st["plugs"][-3:] + [[0.0, int(shelf[st["count"] % len(shelf)])]]
    for plug in st["plugs"]:
        newest = plug is st["plugs"][-1]
        plug[0] += 0.0 if newest and h.on else beats
        hot, warm = np.exp(-plug[0] / 0.3), np.exp(-plug[0] / 1.6)
        if warm > 0.03:
            block = (st["near"] == plug[1]) * (st["gap"] < 0.24 * f.size)
            tone = c["bone"] * (1.3 * hot) + c["cable"] * (0.9 * warm * (1 - hot))
            rgb += tone * (block * alive * s.hero_light)[:, None]
    f.light("discharge", c["volt"], 0.2 + 0.8 * st["volts"])
