"""A periscope made from a cereal box. One turquoise ray comes in along the top of the front, hits a
bit of mirror, drops down a wobbly cardboard tube, hits the other mirror and sets off along the floor,
mostly missing. Every wobble of the bass nudges the tube, so the end of the ray slides about, up the
wrong post and back. Snares flip the box round. On the drop both mirrors line up by pure luck, the ray
closes into a thick square, and an enormous blue eye opens behind it, looks about and blinks.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Coki - DIY (Dubstep Mix)", "artist": "", "bpm": 140.11, "seconds": 157}
SWATCHES = {"card": "#a8501a", "ray": "#10e6cf", "mirror": "#eaf6ff", "iris": "#1450ff",
            "rim": "#58b4ff", "white": "#ffe9dc"}
LOUD = 0.10  # softer than this and the ray is thin


def setup(cube):
    p = Place(cube)
    x, y, z = p.x, p.y, p.z
    front = z > 0.7
    rail = np.abs(y) >= np.abs(x)

    def path(x):  # along the top, down the tube, along the floor, up the wrong post: 0 to 4
        return np.where(rail, np.where(y > 0, (1 - x) / 2, 2 + (x + 1) / 2),
                        np.where(x < 0, 1 + (1 - y) / 2, 3 + (y + 1) / 2)).astype(np.float32)

    xyz = np.asarray(cube.xyz, np.float32)
    x, y, z = (v.astype(np.float32) for v in (x, y, z))
    fx, fy = x[front], y[front]
    outer = np.where(rail, np.abs(y), np.abs(x)) > 0.9
    return {"score": Score(), "hero": Hero("bass", 45, 260), "front": np.flatnonzero(front),
            "ways": (path(x)[front], path(-x)[front]), "outer": outer[front], "fx": fx, "fy": fy,
            "aim": xyz / np.linalg.norm(xyz, axis=1, keepdims=True), "x": x, "y": y, "z": z,
            "post": p.post | (p.corner & (np.abs(x) > 0.7)), "isfront": front,
            "floor": np.flatnonzero(~front & (y < -0.7)), "fibre": cube.rng.random(48).astype(np.float32),
            "flip": 0, "wob": 0.0, "speed": 0.0, "phase": 0.0, "mirror": 0.0, "pulses": [], "eye": 0.0,
            "lid": 0.0, "look": np.zeros(2), "gaze": np.zeros(2), "blink": 9.0, "wide": 0.0, "snaps": 0, "loud": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["pulses"].clear()
        st.update(eye=0.0, lid=0.0, blink=9.0, mirror=0.0, wob=0.0, speed=0.0, wide=0.0)
    ease = lambda n: float(1 - np.exp(-beats / n))
    alive = 0.35 + 0.65 * min(1.0, 3 * f.energy)
    busy = max(s.drive, s.storm)
    # A thin ray while the song is hushed
    wave = f.audio.wave
    if wave is not None and len(wave) > 32:
        loud = float(np.sqrt(np.square(np.asarray(wave).mean(axis=1)).mean()))
        st["loud"] += (loud - st["loud"]) * ease(3.0)
    else:
        st["loud"] = 0.3
    busy *= min(1.0, max(0.0, (st["loud"] - LOUD) / 0.05)) if s.since > 16 else 1.0
    st["wide"] += (busy - st["wide"]) * ease(0.5)
    wide = st["wide"]
    front, fx, fy = st["front"], st["fx"], st["fy"]

    # --- the wobble: the bass shoves the tube, and it rocks back like loose cardboard -------
    st["phase"] += beats * np.pi * (0.20 + 0.9 * h.level * (0.5 + h.pitch))
    if h.note:
        st["speed"] += 2.4 * (1 if st["wob"] < 0 else -1)
    b = min(beats, 0.1)
    st["speed"] += b * (-9.0 * st["wob"] - 1.6 * st["speed"])
    st["wob"] = float(np.clip(st["wob"] + b * st["speed"], -1, 1))
    wob = float(np.clip(st["wob"] * 0.6 + 0.7 * h.level * np.sin(st["phase"]), -1, 1))

    # Is the eye here? It opens on the drop, then takes turns with the box
    lucky = s.since < 5
    looking = s.drops and busy > 0.4 and s.scene % 2 == 0 and s.since > 1.5
    st["eye"] += (bool(looking) - st["eye"]) * ease(0.5)
    eye = st["eye"]
    if ear.snap:
        st["snaps"] += 1
        st["mirror"] = 1.0
        if busy > 0.4 and not lucky and st["snaps"] % 2 == 0:
            st["flip"] ^= 1
        if st["snaps"] % 4 == 0:
            st["blink"] = 0.0
    st["mirror"] *= np.exp(-beats / 0.6)
    st["blink"] += beats

    # --- the box ------------------------------------------------------------------------------
    box = 1 - 0.95 * eye
    if box > 0.03:
        x, y, z = st["x"], st["y"], st["z"]
        flute = (y * 6.5 + 1.1 * wob * np.sign(x) * (1 + 0.6 * y)) % 1.0 < 0.5  # corrugated
        near = -1 if st["flip"] == 0 else 1
        tube = np.where(x * near > 0, 1.0, 0.45 * wide) * np.where(st["isfront"], 1.0, 0.55 * wide)
        rgb += c["card"] * (st["post"] * flute * tube * box * alive * (0.38 + 0.4 * ear.thump * busy + 0.2 * h.level))[:, None]

    # --- the ray --------------------------------------------------------------------------------
    way = st["ways"][st["flip"]]
    hidden = (1 - 0.92 * eye) if not lucky else 1.0
    reach = 2.0 + 0.45 * wide + (0.55 + 0.75 * wide) * (0.5 + 0.5 * wob)
    if lucky:
        reach = min(4.1, 1.0 + 5 * s.since)
    thick = st["outer"] | (wide > 0.5)
    beam = (way < reach) * thick
    bent = 0.55 + 0.45 * np.sin(6.283 * (way * 3 - 1.2 * st["phase"])) if not lucky else 1.0
    line = beam * (0.42 + 0.35 * h.level * bent + 0.3 * lucky)
    if ear.kick and busy > 0.3 or ear.beat and busy > 0.4:
        st["pulses"] = st["pulses"][-2:] + [0.0]
    st["pulses"] = [a + 3.2 * beats for a in st["pulses"] if a < 4.4]
    hot = np.zeros(len(front), np.float32)
    for a in st["pulses"]:  # each kick sends a lump of light down the path
        hot = np.maximum(hot, np.clip((a - way) * 14, 0, 1) * np.clip(1 - (a - way) / 0.6, 0, 1))
    hot *= way < reach + 0.05
    spot = np.clip(1.5 - np.abs(way - reach) / 0.10, 0, 1) * (reach < 4)
    out = c["ray"] * ((line + 0.8 * hot) * hidden * alive)[:, None]
    out += c["mirror"] * ((0.35 * hot + 0.95 * spot * (0.4 + 0.6 * h.level)) * hidden * alive)[:, None]
    # two bits of mirror, one at each bend
    for bend in (1.0, 2.0):
        glass = np.clip(1.5 - np.abs(way - bend) / 0.10, 0, 1)
        out += c["mirror"] * (glass * (0.22 + 0.9 * st["mirror"]) * hidden * alive)[:, None]
    # what misses spills back across the floor
    floor = st["floor"]
    spill = np.abs((1 - st["z"][floor]) / 2 - (0.5 + 0.5 * wob)) < 0.16
    rgb[floor] += c["ray"] * (spill * wide * 0.7 * box)[:, None]

    # --- the eye ----------------------------------------------------------------------------------
    if eye > 0.02:
        look, gaze = st["look"], st["gaze"]
        if ear.beat and ear.beats % 2 == 0:
            side = 1 if ear.beats % 4 else -1
            look[:] = (0.31 * side, (0.0, 0.22, -0.22, 0.0)[ear.beats // 4 % 4])
        gaze += (look + [0.13 * wob, 0] - gaze) * ease(0.18)
        yaw, pitch = gaze
        ahead = np.array([np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)], np.float32)
        right = np.array([np.cos(yaw), 0, -np.sin(yaw)], np.float32)
        above = np.cross(ahead, right)
        aim = st["aim"]
        off = np.degrees(np.arccos(np.clip(aim @ ahead, -1, 1)))
        spoke = np.arctan2(aim @ above, aim @ right) / 6.2832 % 1.0
        fibre = st["fibre"][(spoke * 48).astype(int) % 48]
        pupil = 25 + 8 * ear.thump + 3 * float(h.level)  # it opens on the kick
        blue = (off > pupil) * (off < 66)
        ring = np.clip(1 - np.abs(off - pupil - 2.5) / 3.0, 0, 1) + 0.7 * np.clip(1 - np.abs(off - 65) / 2.5, 0, 1)
        white = (off >= 69) * (off < 86)
        # lids: it opens from the bottom up, and blinks from both ends
        open_ = np.clip((s.since - 1.5) / 1.5, 0, 1) if s.since < 4 else 1.0
        shut = np.clip(1 - np.abs(st["blink"] - 0.35) / 0.35, 0, 1)
        up = st["y"]
        seen = (up < -1.1 + 2.3 * open_) & (np.abs(up) < 1.15 - 1.15 * shut)
        k = seen * eye
        rgb += c["iris"] * (blue * k * (0.45 + 0.75 * fibre) * (0.8 + 0.4 * h.level))[:, None]
        rgb += c["rim"] * ((ring + 0.22 * fibre) * blue * k * (0.75 + 0.35 * ear.thump))[:, None]
        rgb += c["white"] * (white * k * 0.42)[:, None]
        lash = np.clip(1.5 - np.abs(np.abs(up) - 1.15 + 1.15 * shut) / 0.06, 0, 1) * (shut > 0.05) * st["isfront"]
        rgb += c["ray"] * (lash * eye)[:, None]
    rgb *= s.light
    rgb[front] += out * s.hero_light
