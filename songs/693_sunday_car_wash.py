"""A Sunday car wash, and the cube is the car. Two fat brushes, one cobalt and one hot pink, lurch across the front a beat
at a time, stop, back up and scrub it again, with bare black paint between them. The bristles whirr brighter with the
bass, and every snare slaps on a gob of white foam that's gone within the beat. The blower clears the front to dark
before each new pass. When the weight lands it splits the front from the middle: a hard white wall shoves out to both
posts and round the sides, and leaves wet gleaming metal behind for the brushes to start over.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Sunday Crunk (Mefjus Remix)", "artist": "Ivy Lab", "bpm": 172, "seconds": 228}
SWATCHES = {"cobalt": "#0a34ff", "pink": "#ff1064", "foam": "#e6f4ff"}
# Where a brush stands on each beat of two bars: forward, forward, back a bit, forward again
LURCH = np.array([-1.0, -0.35, -0.7, 0.05, -0.25, 0.6, 0.3, 1.0])
WIDE = 0.48  # metres from a brush's axle to its bristle tips, about a third of a rail across


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T.astype(np.float32)
    front, back = z > 0.98, z < -0.98
    # The way the air goes: out from the middle of the front, round the posts, along the sides
    air = np.where(front, np.abs(x) / 1.3, 1 + (1.3 - z) / 2.6).astype(np.float32)
    # Clean bristles at the front. Behind it only the brush's plain shadow, and nothing at all on the sides
    return {"hero": Hero("bass", 45, 300), "score": Score(fade=False), "x": x, "y": y, "air": air, "front": front,
            "face": front | back, "near": np.where(front, 1.0, 0.48).astype(np.float32),
            "gobs": [np.hypot(np.hypot(x - a * 1.15, y - b * 1.15), 3 * (1.3 - z)).astype(np.float32) for a, b in ((-1, 1), (1, -1), (1, 1), (-1, -1))],
            "a": -1.0, "b": 1.0, "spin": 0.0, "step": 0, "blow": 99.0, "big": False, "gob": 0, "foam": 0.0, "press": 0.0,
            "slow": 0.0, "most": 1e-3, "power": 1.0, "low": 0.0, "ref": 0.0, "deep": 1e-3, "calm": 0.0, "gap": 0.0, "since": 99.0, "heard": 0.0, "scene": 0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, x, y = st["hero"], st["x"], st["y"]
    s = st["score"].follow(f, h)
    ear, dt, beats = s.ear, f.dt, f.dt / s.span
    if f.discontinuity:
        st.update(blow=99.0, step=0, slow=0.0, ref=0.0, low=0.0, calm=0.0, since=99.0, heard=0.0, foam=0.0, scene=0)
    alive = min(1.0, 3 * f.energy)

    # --- how hard the machine is running, and the moment the bass lands
    wave = f.audio.wave
    if wave is not None and len(wave) >= 64:
        w = np.asarray(wave).mean(axis=1)
        loud = float(np.sqrt(np.square(w).mean()))
        bass = float(np.sqrt(np.square(np.abs(np.fft.rfft(w * np.hanning(len(w))))[1:6]).sum())) / len(w) * 2
    else:
        loud, bass = f.audio.level * 0.3, ear.rumble * 0.3
    st["heard"] += beats
    st["since"] += beats
    st["slow"] += (loud - st["slow"]) * (1 - np.exp(-dt / 0.7))
    st["most"] = max(st["most"] * np.exp(-dt / 300), st["slow"], 1e-3)
    st["low"] += (bass - st["low"]) * (1 - np.exp(-dt / 0.10))
    st["ref"] += (bass - st["ref"]) * (1 - np.exp(-dt / (0.6 if st["heard"] < 8 else 2.2)))
    st["deep"] = max(st["deep"] * np.exp(-dt / 300), st["ref"])
    st["gap"] = 3.0 if st["low"] < 0.25 * st["ref"] else max(0.0, st["gap"] - beats)  # the bass was just cut dead
    goal = float(np.clip((st["slow"] / st["most"] - 0.70) / 0.16, 0, 1)) * (s.drive > 0.3)
    st["calm"] = st["calm"] + beats if st["slow"] < 0.78 * st["most"] else max(0.0, st["calm"] - beats)
    if st["calm"] > 8:
        goal = min(goal, 0.2)  # it idles until the weight is really back
    if st["since"] < 8:
        goal = 1.0
    st["power"] += (goal - st["power"]) * (1 - np.exp(-dt / 0.35))
    lands = st["heard"] > 24 and st["since"] > 36 and st["low"] > 1.75 * st["ref"] and st["low"] > 1.15 * st["deep"] and (st["calm"] > 4 or st["gap"] > 0)
    if ear.beat:
        st["step"] += 1
    if lands:
        st.update(blow=0.0, big=True, step=0, since=0.0, calm=0.0, power=1.0)
        st["scene"] += 1
    elif ear.beat and st["step"] % 32 == 0:
        st.update(blow=0.0, big=False)
        st["scene"] += 1
    st["blow"] += beats
    full, blow, scene = st["power"], st["blow"], st["scene"] % 3
    st["press"] = 1.0 if ear.kick else st["press"] * np.exp(-beats / 0.45)
    if ear.snap:
        st["gob"], st["foam"] = st["gob"] + 1, 1.0
    st["foam"] *= np.exp(-beats / 0.32) * (st["foam"] > 0.2)

    # --- the lurching: each beat throws a brush to its next stand
    step, quick = st["step"], 1 - np.exp(-beats / 0.14)
    stand = lambda n: LURCH[n % 8] * (1 if n // 8 % 2 == 0 else -1)
    st["a"] += (stand(step) - st["a"]) * quick
    st["b"] += (stand(step + (3 if scene != 1 else 8)) - st["b"]) * quick
    st["spin"] += beats * (0.4 + 1.2 * h.level * full)
    r = WIDE * (0.72 + 0.28 * full + 0.22 * st["press"] * full)

    def brush(across, along, spin):
        """A fat roller, solid to its edge, with one bright band of bristles winding round it."""
        body = np.clip((r - np.abs(across)) * 30, 0, 1) * st["face"]
        band = 0.62 + 0.38 * ((across / WIDE * 0.5 + along * 0.55 + spin) % 1.0 < 0.5) * st["front"]
        return body * band

    blue = brush(x - 1.13 * st["a"], y, st["spin"])
    if full > 0.12 or st["heard"] > 24:
        side = y if scene != 1 else x  # one across and one up and down, or a pair that meet in the middle
        pink = brush(side - 1.13 * st["b"], x if scene != 1 else y, -st["spin"])
    else:
        pink = np.zeros_like(blue)
    blue *= 1 - np.minimum(pink * 2, 1) * (step % 2)  # where they cross they take turns on top
    pink *= 1 - np.minimum(blue * 2, 1)
    shade = st["near"] * alive * (0.40 + 0.60 * full) * (0.80 + 0.35 * st["press"] * full)
    # Each pass starts on a clean dark front, and the brushes come back in once the air has gone by
    back_in = float(np.clip((blow - (6.0 if st["big"] else 0.8)) / (1.5 if st["big"] else 0.3), 0, 1))
    pink *= shade * back_in
    blue *= shade * back_in * 1.2

    # --- foam: a gob on the snare in a corner of the front, across from the last one
    white = np.clip((0.55 + 0.35 * full - st["gobs"][st["gob"] % 4]) * 12, 0, 1) * (st["foam"] * (0.45 + 0.55 * full) * alive * back_in)

    # --- the blower
    if blow < 12 and st["big"]:
        edge = 0.12 + 0.95 * min(blow, 1.0) + 0.3 * max(0.0, blow - 1.0)  # at the posts on the next beat, then down the sides
        ahead = st["air"] - edge
        wall = ((ahead < 0) & (ahead > -0.38)) * (1.0 if blow < 1.6 else max(0.0, 1 - (blow - 1.6) / 2.4))
        behind = (ahead <= -0.38) & st["face"] | (ahead <= 0) & st["front"]
        ripple = 0.55 + 0.45 * (np.abs(x) * 1.6 + np.abs(y) * 0.8 - 0.75 * blow) % 1.0  # the last water running outwards
        wet = behind * ripple * st["near"] * (float(np.clip((9 - blow) / 3, 0, 1)) * (0.85 + 0.3 * st["press"]))
        white = np.maximum(white, wall * 1.1)
        blue = np.maximum(blue, wet)
        white = np.maximum(white, st["front"] * (ripple > 0.9) * 0.8 * max(0.0, 1 - blow / 8) * (ahead <= 0))
        pink = pink * (1 - wet)
    elif blow < 1:
        white = np.maximum(white, st["front"] * (np.abs(st["air"] - 0.05 - 1.15 * blow) < 0.07) * full)
    keep = 1 - 0.9 * np.clip(white, 0, 1)
    rgb += np.stack((pink * keep, blue * keep, white), 1).astype(np.float32) @ np.stack((c["pink"], c["cobalt"], c["foam"]))
