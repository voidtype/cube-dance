"""A modular synth in a dark barn. Tiny red patch lights blink on slow clocks of their own, and one
control voltage climbs for minutes: an amber ladder that fills one post, then the next, then the next.
A thin green filter sweep leans through the frame, and every note plugs into a jack as a hard bone block
with its cable colour cooling behind it.

Once it is past halfway the charged posts start to run, hot rungs marching up them, and just before
the drop they are unplugged one at a time until nothing is left.

The drop is that voltage let go: one hard square wave bent exactly round the cube, high rail, post, low
rail, post, flipping over on each beat while the posts drain through the floor. What they were charging
then starts to run, and every eight bars someone repatches it: a green wave driven until it clips flat along the
rails, pulse-width bars that each kick opens, two waves in opposite phase, two oscillators ring-modulated
into blocks, sample and hold that throws the posts to new levels, a filter ball cut by a sheet, a square
arch that steps round the frame. The voltage climbs underneath, so patches come back tighter. When the
chorus ends the scope is left with one beam writing a slow wave round the cube, the charge stands in the posts
as solid violet and sinks away post by post, dark gaps falling through it, and the jacks are left blinking.

Hold "invert" and every patch turns upside down or inside out, with the amber and green cables swapped over.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score, ball, inside, skin, slab, turned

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
            # Which of the four sides each rail light is on, and the rails along the top and bottom
            "side": np.floor((at.around + 0.125) * 4).astype(int) % 4,
            "high": ~at.post & (at.y > 0.8), "low": ~at.post & (at.y < -0.8),
            "held": rng.permuted(np.tile([-0.85, -0.3, 0.3, 0.85], (64, 1)), axis=1).astype(np.float32),
            "step": 0, "beam": 0.0, "fallen": False, "lull": 0.0, "hit": 9.0,
            "beats": 0.0, "volts": 0.0, "wave": 0.0, "lfo": 0.0, "plugs": [], "count": 0, "drain": 9.0,
            "kick": 0.0, "tight": 0.0, "patched": False}


def trace(at, cycles, phase, gain, size, thick):
    """A wave wrapped round the cube, clipped at the rails. Steep parts are drawn as solid strokes."""
    angle = TAU * (cycles * at.around - phase)
    raw = gain * np.sin(angle)
    steep = np.abs(gain * np.cos(angle)) * (np.abs(raw) < 1.1)
    return np.clip(1.5 - np.abs(at.y - size * np.clip(raw, -1, 1)) / (thick + 0.075 * steep), 0, 1)


def render(f, rgb):
    st, held = f.state, f.pad["invert"].held
    c = {name: f.colour[name] for name in SWATCHES}
    if held:  # the cables are swapped over, in every section
        c.update(volt=c["scope"], scope=c["volt"], cable=c["lamp"], lamp=c["cable"])
    flip = -1 if held else 1
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, xyz = s.ear, f.cube.xyz
    beats = f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 0.25 + 4 * f.energy)
    if f.discontinuity:
        st["plugs"].clear()
        st.update(volts=0.0, drain=9.0, tight=0.0, fallen=False, lull=0.0, hit=9.0)
    if s.drop or f.pad["discharge"].pressed:
        st["drain"] = 0.0
    st["beats"] += way * beats
    st["drain"] += beats
    st["kick"] = 1.0 if ear.beat else st["kick"] * np.exp(-beats / 0.4)
    st["step"] += int(ear.beat)
    kick, storm, y = st["kick"], s.storm, at.y
    # Mixed in halfway, the patch is already running. With no deck, give the ladder 24 bars first.
    song = f.track if f.track and f.track.phrase else None
    st["patched"] = s.drops > 0 or bool(song and song.phrase.kind == "chorus") or not song and s.opened > 96 or (
        st["patched"] and not f.discontinuity)
    running = storm if st["patched"] else 0.0
    # The chorus is over but the beat isn't: power down. With no deck, a long lull has to do.
    st["fallen"] = st["patched"] and st["drain"] > 20 and (
        song.phrase.kind != "chorus" if song else st["lull"] > 16 or st["fallen"] and storm < 0.8)
    fallen = st["fallen"]
    # Inside the chorus the patch only sags when the beat drops out, and it's slammed back in after
    st["hit"] += beats
    if ear.drive < 0.4:
        st["lull"] += beats
    elif ear.beat and ear.drive > 0.5:
        if st["patched"] and not fallen and st["lull"] > 3 and st["drain"] > 12:
            st["hit"] = 0.0
        st["lull"] = 0.0
    if st["patched"] and not fallen:
        running = min(running, 0.15) if st["lull"] > 3 and st["drain"] > 12 else max(running, 0.85)

    # The voltage: up while there's music, let go by the drop, and leaking away after it's over
    if st["drain"] < 3:
        st["volts"] = 0.0
    elif fallen:
        st["volts"] = max(0.0, st["volts"] - beats / 170)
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
    bar = ((at.up * RUNGS % 1.0 < 0.62) != held) * at.post  # inverted, the gaps light instead
    lit = bar * (rung < level - 1 / RUNGS)
    head = bar * (np.abs(rung - np.floor(level * RUNGS - 1e-6) / RUNGS) < 0.01) * (st["turn"] == min(3, int(full)))
    under = 1 - 0.95 * min(1.0, running * 1.1) * (not fallen)
    # Past halfway it is overcharged: most rungs sink to an ember and hot ones march through them
    press = float(np.clip((st["volts"] - 0.5) * 8, 0, 1))
    march = (np.floor(at.up * RUNGS) - (-1 if fallen else 1) * np.floor(st["beats"] * 2) + st["turn"] * 2) % 5 == 0
    glow = (1 - press) * (0.6 + 0.35 * kick * s.drive) + press * np.where(march, 1.1, 0.2)
    if not st["patched"] and s.togo < 4:  # unplugged one post at a time
        plugged = st["turn"] < int(s.togo)
        lit, head = lit * plugged, head * plugged
    if fallen:  # what's left stands solid in the posts and sinks, with dark gaps falling through it
        gap = (at.up * flip * 2 + st["beats"] / 4 + st["turn"] * 0.25) % 1.0 < 0.2
        rgb += c["cable"] * (at.post * (at.up < level) * ~gap * (0.75 + 0.25 * kick) * alive)[:, None]
    else:
        rgb += c["volt"] * (lit * glow * under)[:, None]
    rgb += c["bone"] * (head * (0.55 + 0.6 * kick) * alive * (1 - 0.5 * running))[:, None]

    # Slow filter sweep: a leaning sheet, seen only where the frame cuts it
    st["lfo"] += way * beats / 32 * f.knob["sweep"]
    if running < 0.6 and s.togo > 4 and not fallen:
        yaw = 0.9 + st["lfo"] * 0.7
        p = turned(xyz, yaw, flip * (0.75 + 0.3 * np.sin(st["lfo"] * 2.1)), 0, (0, flip * 1.35 * np.sin(TAU * st["lfo"]), 0))
        rgb += c["scope"] * (skin(slab(p, 0.0), 0.11 + 0.10 * ear.voice) * 0.95 * alive * (1 - running / 0.6))[:, None]

    # The patch itself
    st["beam"] += way * beats / 6
    if running > 0.02 and fallen:  # one beam left, writing a slow wave with a hot spot in front
        behind = (st["beam"] - at.around) % 1.0
        tail = np.select([behind < 0.05, behind < 0.22, behind < 0.48], [1.0, 0.85, 0.4], 0.0)
        wave = trace(at, 2, st["beam"] / 8, flip * 1.7, 0.97, 0.17) * tail * alive * min(1.0, 5 * running)
        rgb += np.where((behind < 0.05)[:, None], c["bone"], c["scope"]) * wave[:, None]
    elif running > 0.02 and st["drain"] >= 4:
        gain = 1.2 + (1.6 + 1.2 * ear.rumble) * f.knob["drive"] * running
        size = np.clip(running * 1.5 - 0.25, 0.04, 1) * 0.97
        st["wave"] += way * beats * (0.125 + 0.06 * st["tight"])
        scene, tight = (s.scene + 4 * max(0, s.drops - 1)) % 8, int(st["tight"] * 2.99)
        power = min(1.0, 2.2 * running) * (0.8 + 0.4 * kick)
        if scene == 0 or scene == 2:
            n = min(3, 1 + tight + (scene == 2))
            one = trace(at, n, st["wave"], flip * gain, size, 0.17 + 0.10 * kick)
            rgb += c["scope"] * (one * power)[:, None]
            rgb += c["bone"] * (np.clip(one * 3 - 2, 0, 1) * kick * 0.45 * power)[:, None]
            if scene == 0 and s.scene >= 8:  # by now the scope is coming apart: a red ghost lags behind
                ghost = trace(at, n, st["wave"] - 0.09, flip * gain, size, 0.17)
                rgb += c["lamp"] * (ghost * (1 - one) * power)[:, None]
            if scene == 2:
                two = trace(at, n, -st["wave"] * 0.5, -flip * gain, size * 0.62, 0.13)
                rgb += c["cable"] * (two * (1 - one) * power * 1.2)[:, None]
        elif scene == 1:  # pulse width: each kick opens the bars and they squeeze shut
            p = turned(xyz, 0.6 + 0.25 * st["lfo"] * TAU, 0.6, 0)
            saw = np.abs((p[:, 1] * (0.55 + 0.25 * tight) - st["wave"] * 2 + 0.5 * held) % 1.0 - 0.5)
            width = 0.09 + 0.14 * kick
            pulse = np.clip((width - saw) * 30, 0, 1)
            lip = np.clip(1 - np.abs(saw - width) * 40, 0, 1)
            rgb += c["volt"] * (pulse * power)[:, None] + c["bone"] * (lip * 0.5 * power)[:, None]
        elif scene == 4:  # sample and hold: each beat throws the posts to new levels
            now, was = st["held"][st["step"] % 64][st["turn"]], st["held"][(st["step"] - 1) % 64][st["turn"]]
            now, was = flip * now, flip * was
            lo, hi = np.minimum(now, was) - 0.12, np.maximum(now, was) + 0.12
            throw = at.post & (y > lo) & (y < hi)
            cap = at.post & (np.abs(y - now) < 0.13)
            rgb += c["scope"] * (throw * (0.25 + 0.75 * kick) * power)[:, None] + c["bone"] * (cap * power)[:, None]
            # Clock pulses run along the rails, the low ones the other way
            for rail, go, tone in ((st["high"], flip, c["cable"]), (st["low"], -flip, c["volt"])):
                pulse = (at.around * 2 - go * st["wave"] * 2) % 1.0 < 0.2 + 0.08 * kick
                rgb += tone * (rail * pulse * power * 1.2)[:, None]
        elif scene == 5:  # the filter: a ball that the kick opens, cut by a turning sheet
            spin = TAU * st["wave"] * 0.5
            where = (1.15 * np.cos(spin), 0.9 * np.sin(spin * 0.5), 1.15 * np.sin(spin))
            globe = inside(ball(xyz - flip * np.array(where, np.float32), 1.25 + 0.4 * kick))
            sheet = inside(slab(turned(xyz, -spin * 0.7, flip * 0.8), 0.30))
            rgb += c["cable"] * (globe * (1 - sheet) * power * 1.1)[:, None]
            rgb += c["volt"] * (sheet * (1 - globe) * power * 0.8)[:, None]
            rgb += c["bone"] * (sheet * globe * power)[:, None]
        elif scene == 6:  # one square cycle: a green arch over half the frame, a red trough under the rest
            turn = (st["side"] - flip * st["step"]) % 4
            foot = (st["turn"] - flip * st["step"]) % 4  # 1 and 3 are the posts where the wave switches
            over, below = (st["low"], st["high"]) if held else (st["high"], st["low"])
            rgb += c["scope"] * ((over & (turn < 2)) * power)[:, None]
            rgb += c["lamp"] * ((below & (turn >= 2)) * power)[:, None]
            rgb += c["bone"] * ((at.post & (foot == 1)) * power * (0.4 + 0.6 * kick))[:, None]
            rgb += c["cable"] * ((at.post & (foot == 3)) * power)[:, None]
            # and the posts in the middle of each half hang from the arch or stand in the trough
            rgb += c["scope"] * ((at.post & (foot == 0) & (flip * y > 0.35)) * power)[:, None]
            rgb += c["lamp"] * ((at.post & (foot == 2) & (flip * y < -0.35)) * power)[:, None]
        else:  # ring modulation: light only where both oscillators are up
            p, q = turned(xyz, 0.5, 0.9, st["wave"] * 0.6), turned(xyz, -0.7, -0.8, -st["wave"] * 0.45)
            k = 0.45 + 0.18 * tight
            up1 = np.sin(TAU * (k * p[:, 1] - st["wave"])) > 0.0
            up2 = np.sin(TAU * (k * 1.33 * q[:, 1] + st["wave"] * 0.7)) > 0.0
            up1 = up1 != held
            both = up1 & up2
            rgb += (c["cable"] * 0.9 + (c["lamp"] - c["cable"] * 0.9) * kick) * (both * power)[:, None]
            edge = np.abs(np.sin(TAU * (k * p[:, 1] - st["wave"]))) < 0.16
            rgb += c["scope"] * (edge * up2 * power * 0.9)[:, None]

    # The discharge: a square wave round the frame that flips on each beat while the posts empty.
    # Later ones start upside down, in the other cable, and the posts blow upward.
    # A beat that comes back inside the chorus gets the short version of that.
    slam = st["drain"] >= 4 and st["hit"] < 2
    drain = 2 * st["hit"] if slam else st["drain"]
    if drain < 4:
        n, part = int(drain / (1 + slam)), drain / (1 + slam) % 1.0
        again = bool(slam or s.drops > 1 and s.drops % 2 == 0) != held
        up = (st["side"] + n + again) % 2 == 0
        rails = (st["high"] & up) | (st["low"] & ~up)
        rgb *= 0.1
        rgb += (c["cable"] * 1.3 if again else c["scope"]) * (rails * (1.0 - 0.6 * part))[:, None]
        fall = 1 - (drain / 3.6) ** 1.5
        far = 1 - at.up if again else at.up
        column = at.post & (far < fall)
        spill = at.post & (np.abs(far - fall) < 0.07)
        hot = np.exp(-drain / 0.7)
        rgb += (c["volt"] + (c["bone"] * 1.1 - c["volt"]) * hot) * column[:, None] + c["bone"] * spill[:, None]

    rgb *= (1 - 0.35 * h.shine) * s.light

    # The hero: notes plug in, with the last few cooling to the colour of their cable
    if h.note:
        shelf = st["shelves"][int(np.clip(h.pitch * 3, 0, 2))]
        st["count"] += 1
        st["plugs"] = st["plugs"][-3:] + [[0.0, int(shelf[st["count"] % len(shelf)]), 0.0]]
    for plug in st["plugs"]:
        newest = plug is st["plugs"][-1]
        plug[0] += 0.0 if newest and h.on else beats
        hot, warm = np.exp(-plug[0] / 0.3), np.exp(-plug[0] / 1.6)
        if warm > 0.03:
            block = (st["near"] == plug[1]) * (st["gap"] < 0.24 * f.size)
            tone = c["bone"] * (1.3 * hot) + c["cable"] * (0.9 * warm * (1 - hot))
            rgb += tone * (block * alive * s.hero_light)[:, None]
        # and the signal runs out along the frame both ways from the jack
        if plug[2] < 0.9:
            out = (st["near"] == plug[1]) & (np.abs(st["gap"] - 0.24 - plug[2] * 0.7) < 0.06)
            rgb += c["cable"] * (out * 1.3 * alive * s.hero_light)[:, None]
        plug[2] += beats
    f.light("discharge", c["volt"], 0.2 + 0.8 * st["volts"])
