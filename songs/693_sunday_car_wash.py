"""A Sunday car wash, and the cube is the car. Fat spinning brushes, striped cobalt and hot pink like barber poles,
lurch across the front one beat at a time, stop, back up and scrub it again. Every snare slaps on a gob of white foam
that sticks and slides. When the weight lands the blower opens: a hard line of air splits the front from the middle
and shoves every fleck round the sides to the back, leaving the frame wet and gleaming for the brushes to start over.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Sunday Crunk (Mefjus Remix)", "artist": "Ivy Lab", "bpm": 172, "seconds": 228}
SWATCHES = {"cobalt": "#0a34ff", "pink": "#ff1064", "foam": "#e6f4ff"}
# Where a brush stands on each beat of two bars: forward, forward, back a bit, forward again
LURCH = np.array([-1.0, -0.35, -0.7, 0.05, -0.25, 0.6, 0.3, 1.0])


def setup(cube):
    at, rng = Place(cube), cube.rng
    cell = lambda v, size: np.floor((v + 1.4) / size).astype(int)
    x, y, z = cube.xyz.T.astype(np.float32)
    clump = (cell(x, 0.11) * 900 + cell(y, 0.11) * 30 + cell(z, 0.11)) % 27000
    # The way the air goes: out from the middle of the front, round the posts, along the sides, to the back
    front = z > 0.98
    air = np.where(front, np.abs(x) / 1.3, 1 + (1.3 - z) / 2.6).astype(np.float32)
    return {"hero": Hero("bass", 45, 300), "score": Score(fade=False), "at": at, "x": x, "y": y, "z": z,
            "fleck": rng.random(27000).astype(np.float32)[clump], "air": air,
            "near": np.where(z > 0, 1.0, 0.45).astype(np.float32), "zz": np.abs(z) - 1.15,
            "foam": np.zeros(cube.n, np.float32), "a": -1.0, "b": 1.0, "c": -1.0, "tilt": 0.0,
            "spin": 0.0, "step": 0, "blow": 9.0, "slow": 0.0, "fast": 0.0, "hold": 0.0, "most": 1e-3, "low": 0.0, "power": 1.0,
            "press": 0.0, "gob": 0, "scene": 0, "was": 0}


def brush(across, out, along, r, spin, twist):
    """A roller: which lights it touches, and which stripe of its spiral each of them is under."""
    on = np.flatnonzero(across * across + out * out < r * r)
    stripe = (np.arctan2(out[on], across[on]) / TAU * 2 + along[on] * twist + spin) % 1.0
    return on, stripe < 0.42, (stripe > 0.5) & (stripe < 0.92)


def render(f, rgb):
    st, c = f.state, f.colour
    h, x, y = st["hero"], st["x"], st["y"]
    s = st["score"].follow(f, h)
    ear, dt, beats = s.ear, f.dt, f.dt / s.span
    if f.discontinuity:
        st["foam"][:] = 0
        st.update(blow=9.0, low=0.0, step=0, slow=0.0, scene=0)
    alive = min(1.0, 3 * f.energy)

    # How hard the machine is running, against the hardest it has run so far
    wave = f.audio.wave
    loud = float(np.sqrt(np.mean(np.square(wave)))) if wave is not None and len(wave) else f.audio.level * 0.3
    st["slow"] += (loud - st["slow"]) * (1 - np.exp(-dt / 0.7))
    st["fast"] += (loud - st["fast"]) * (1 - np.exp(-dt / 0.16))
    st["most"] = max(st["most"] * np.exp(-dt / 300), st["slow"], 1e-3)
    goal = float(np.clip((st["slow"] / st["most"] - 0.70) / 0.16, 0, 1)) * (s.drive > 0.3)
    st["hold"] = max(0.0, st["hold"] - beats)
    goal = 1.0 if st["hold"] > 0 else goal
    st["power"] += (goal - st["power"]) * (1 - np.exp(-dt / 0.35))
    power = st["power"]
    st["low"] = st["low"] + beats if power < 0.5 else st["low"]
    act = min(3, s.opened // 32)
    full = power * (0.55 + 0.15 * act)

    # The blower opens when the weight comes back, and again after every sixteen bars of work
    lands = s.drop or st["low"] > 10 and st["fast"] > 0.92 * st["most"] and (ear.beat or ear.kick)
    if ear.beat:
        st["step"] += 1
    if lands or ear.beat and st["step"] % 64 == 0 and power > 0.5:
        st["blow"], st["low"] = 0.0, 0.0
        st["scene"] += 1
        if lands:
            st["step"], st["hold"], st["power"] = 0, 8.0, 1.0
            power = 1.0
            full = 0.55 + 0.15 * act
    elif ear.beat and st["step"] % 32 == 0:
        st["scene"] += 1
    st["blow"] += beats
    scene = st["scene"] % 4 if act > 1 else min(act, 1)

    # --- the lurching: each beat throws a brush to its next stand
    step = st["step"]
    quick = 1 - np.exp(-beats / 0.16)
    st["a"] += (LURCH[step % 8] * (1 if step // 8 % 2 == 0 else -1) - st["a"]) * quick
    st["b"] += (-st["a"] - st["b"]) * quick
    st["c"] += (LURCH[(step + 3) % 8] * (1 if (step + 3) // 8 % 2 == 0 else -1) - st["c"]) * quick
    st["tilt"] += ((step * 0.25) * np.pi / 2 - st["tilt"]) * quick
    st["press"] = 1.0 if ear.kick else st["press"] * np.exp(-beats / 0.5)
    st["spin"] += beats * (0.25 + 0.9 * h.level * (0.3 + 0.7 * full))
    r = 0.40 + 0.16 * st["press"] * full + 0.20 * full
    pink, blue, touch = (np.zeros(len(x), np.float32) for _ in range(3))

    def roll(across, along, spin, twist=0.55, out=None):
        on, p, b = brush(across, st["zz"] if out is None else out, along, r, spin, twist)
        pink[on[p]] = blue[on[b]] = touch[on] = 1.0

    mirror = np.where(st["z"] > 0, x, -x)  # the back brushes go the other way
    if scene in (0, 1, 2) or full < 0.2:
        roll(mirror - 1.15 * st["a"], y, st["spin"])
    if scene in (0, 2) and full > 0.2 and act > 0:
        roll(mirror - 1.15 * st["b"], y, -st["spin"])
    if scene in (1, 2) and full > 0.2:
        roll(y - 1.15 * st["c"], x, st["spin"])
    if scene == 3 and full > 0.2:  # the mop: one long roller turning in front, a notch a beat
        co, si = np.cos(st["tilt"]), np.sin(st["tilt"])
        roll(x * co + y * si, y * co - x * si, st["spin"], 0.8, st["zz"] * 0.4)
        roll(mirror - 1.15 * st["a"], y, -st["spin"])

    # --- foam: slapped on by the snare, wiped by the brushes, sliding down
    foam = st["foam"]
    foam *= np.exp(-beats / (6.0 if full > 0.3 else 3.0))
    if ear.snap:
        st["gob"] += 1
        side = 1 if st["gob"] % 2 else -1
        high = 1.1 if st["gob"] // 2 % 2 else -1.0
        gap = np.abs(x) - 0.95 if full > 0.6 else x - side * 0.95  # one side, or both once it's busy
        far = np.hypot(np.hypot(gap, y - high), 0.55 * (1.3 - st["z"]))
        np.maximum(foam, np.clip((0.80 + 0.7 * full - far) * 3, 0, 1) * (0.35 + 0.65 * full), out=foam)
    foam *= 1 - 0.35 * touch * min(1.0, 8 * beats)

    # --- the blower
    blow = st["blow"]
    line = np.zeros(len(x), np.float32)
    wet = 0.0
    if blow < 4:
        front = 0.10 + 0.75 * blow
        ahead = st["air"] - front
        line = np.clip(1.4 - np.abs(ahead) / 0.045, 0, 1)
        bank = (ahead > 0) & (ahead < 0.55)  # everything it has scraped up, packed solid
        foam[ahead < 0] = 0.0
        np.maximum(foam, bank * 0.8, out=foam)
        wet = np.clip(-ahead * 6, 0, 1) * (1 - blow / 4)
    white = (st["fleck"] < foam * 0.95) * np.clip(0.35 + foam, 0, 1) * (0.55 + 0.45 * ear.crack)

    # --- all together
    shade = st["near"] * alive * (0.42 + 0.58 * full) * (0.75 + 0.35 * st["press"] * full)
    pink *= shade
    blue *= shade * 1.15
    blue += wet * (0.50 + 0.3 * st["press"]) * st["near"]  # clean metal, still wet
    white = np.maximum(white * st["near"] * alive, line * 1.1)
    keep = 1 - 0.8 * np.clip(white, 0, 1)
    rgb += np.stack((pink * keep, blue * keep, white), 1).astype(np.float32) @ np.stack((c["pink"], c["cobalt"], c["foam"]))
