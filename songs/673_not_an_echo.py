"""A lonely probe, one white speck low in the front left corner, calling into space. Each note of the riff
sends a thin turquoise ripple across the frame, and all that ever comes back is its own faint echo.

At the big drop something answers: a fat pink ripple out of the opposite corner, and it wasn't an echo. From
then on they talk, four beats each, the kick rolling a deep violet swell the other way. Where a call and an answer
cross, the frame burns white. Later the two drift from corner to corner, then sit still and hum until bands of
interference stand between them. The last time round they have found each other, and call from the same corner.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Better Off Alone (1999 Original Hit Radio Mix Remastered)", "artist": "Alice Deejay",
        "bpm": 136.98, "seconds": 215}
SWATCHES = {"call": "#00e0d0", "answer": "#ff2f92", "swell": "#4a18c8", "star": "#e8f4ff"}
KNOBS = {"reach": Knob(1.0, 0.5, 1.8), "stars": Knob(0.6, 0, 1)}
PADS = {"call": Pad("fire", "call"), "answer": Pad("fire", "answer")}
LOW_LEFT, HIGH_RIGHT, LOW_RIGHT, HIGH_LEFT = (-1, -1, 1), (1, 1, 1), (1, -1, 1), (-1, 1, 1)  # all on the front
ROUND = (LOW_LEFT, HIGH_LEFT, HIGH_RIGHT, LOW_RIGHT)
MOST = 10  # ripples in the air


def setup(cube):
    at = Place(cube)
    xyz = cube.xyz.astype(np.float32)
    corners = np.asarray(cube.corner_xyz)
    far = {}
    for p in ROUND:
        spot = corners[int(np.argmin(np.square(corners - np.array(p) * 1.3).sum(axis=1)))]
        far[p] = np.sqrt(np.square(xyz - spot.astype(np.float32)).sum(axis=1)).astype(np.float32)
    front = np.where(at.z > 0.6, 1.0, 0.6).astype(np.float32)
    return {"hero": Hero("lead", 350, 1400), "score": Score(), "far": far, "front": front,
            "grain": at.grain.astype(np.float32), "air": [], "bar": 0.0, "night": 0, "blink": 0.0,
            "flare": [0.0, 0.0], "loud": 0.0, "peak": 0.25, "hum": 0.0, "heard": 0.0, "wait": 9.0, "met": 0}


def ripple(st, who, spot, width, power, echo=False):
    """who: 0 the probe, 1 the other one, 2 the kick's swell."""
    st["air"].append([who, spot, 0.0, width, power, echo])
    del st["air"][:-MOST]


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["air"].clear()
        st["heard"], st["met"] = 0.0, 0
    way = 0 if f.freeze else 1
    wave = f.audio.wave
    now = float(np.sqrt(np.square(wave).mean())) if wave is not None and len(wave) else 0.25 * f.energy
    st["loud"] += (now - st["loud"]) * (1 - float(np.exp(-beats / 3)))
    st["peak"] = max(st["peak"] * float(np.exp(-f.dt / 300)), st["loud"])
    busy = float(np.clip((st["loud"] / st["peak"] - 0.5) * 3, 0, 1)) * min(1.0, 0.3 + s.drive)
    busy = max(busy, s.storm)
    st["bar"] += beats
    st["wait"] += beats
    st["heard"] += beats * (f.energy > 0.1)

    if s.drop and st["heard"] > 24 or not st["met"] and st["heard"] > 200:
        st["met"] += 1                    # somebody answered. A chorus right at the start is still only the probe
    met = st["met"] > 0
    together = st["met"] >= 2 and s.storm > 0.5
    scene = s.scene % 4 if met and s.storm > 0.5 else 0
    if scene == 1:    # drifting round the front, always opposite each other
        k = int(st["bar"] // 8) % 4
        here, there = ROUND[k], ROUND[(k + 2) % 4]
    elif together and scene == 0:
        here = there = HIGH_LEFT if int(st["bar"] // 16) % 2 else LOW_LEFT
    else:
        here, there = LOW_LEFT, HIGH_RIGHT
    turn = int(st["bar"] // 4) % 2 if met and busy > 0.4 else 0  # whose turn it is to talk

    # --- who calls
    if s.drop:
        st["bar"] = 4.0 if met else 0.0  # the answer comes first
        st["air"].clear()
        for lag, wide in ((2.3, 2.3), (-0.6, 0.8), (-2.0, 0.6)):
            ripple(st, 1 if met else 0, there if met else here, wide, 1.0)
            st["air"][-1][2] = lag
        st["flare"][1 if met else 0] = 1.0
        st["wait"] = 0.0
    elif (h.note or f.pad["call"].pressed) and st["wait"] > 0.2:
        st["wait"] = 0.0
        ripple(st, turn, there if turn else here, 0.26 + 0.16 * busy, 0.75 + 0.25 * h.level)
        st["flare"][turn] = 1.0
        if together:  # one voice, two colours
            ripple(st, 1 - turn, here if turn else there, 0.2, 0.8)
            st["air"][-1][2] = -0.55
    if f.pad["answer"].pressed:
        ripple(st, 1, there, 0.8, 1.0)
        st["flare"][1] = 1.0
    if ear.kick and busy > 0.4 and s.since > 1:
        ripple(st, 2, here if turn else there, 0.85, 0.7 * busy)
    if ear.snap and busy > 0.4:
        st["blink"], st["night"] = 1.0, st["night"] + 1
    st["blink"] *= float(np.exp(-beats / 0.45))

    # --- ripples on their way, faster when the drums are in
    pace = (1.3 + 1.5 * busy) * f.knob["reach"]
    layers = [None, None, None]
    keep, born = [], []
    for one in st["air"]:
        who, spot, r, width, power, echo = one
        one[2] = r2 = r + way * beats * pace
        if r <= 3.68 < r2 and not echo and who == 0 and not met:  # it reached the far corner. Only itself comes back
            born.append([0, HIGH_RIGHT, 0.0, 0.2, 0.42 * power, True])
        if r2 - width > 4.7:
            continue
        keep.append(one)
        if r2 <= 0:
            continue
        back = (r2 - st["far"][spot]) * (1 / width)       # 0 at the front of the ripple, 1 at its tail
        lit = np.clip(np.minimum(back * (width * 25), (1 - back) * 3), 0, 1)
        lit *= power * max(0.6, 1 - 0.08 * r2)
        layers[who] = lit if layers[who] is None else np.maximum(layers[who], lit)
    st["air"] = (keep + born)[-MOST:]

    # --- the hum: they hold one note and bands stand between them, where near to one means far from the other
    hum = s.storm * (scene == 2)
    if hum > 0.02:
        st["hum"] += way * beats * 0.25
        gap = (st["far"][here] - st["far"][there]) * 0.75
        wave_ = np.abs((gap + st["hum"]) % 1.0 - 0.5)
        band = np.clip((0.13 + 0.09 * ear.thump - wave_) * 14, 0, 1) * hum * 0.55
        side = np.clip(0.5 + gap * 1.5, 0, 1)
        rgb += (band * side)[:, None] * c["answer"] + (band * (1 - side))[:, None] * c["call"]

    # --- the kick's swell, and stars on the snare
    if layers[2] is not None:
        rgb += (layers[2] * (1.15 - 0.4 * hum))[:, None] * c["swell"]
    if st["blink"] > 0.03:
        sky = (st["grain"] + st["night"] * 0.381966) % 1.0 < 0.07 * f.knob["stars"] / 0.6
        rgb[sky] += c["star"] * (0.8 * st["blink"] * busy)
    rgb *= s.light

    # --- the two voices, white where they cross
    a, b = layers[0], layers[1]
    shine = s.hero_light
    if a is not None:
        rgb += (a * shine)[:, None] * c["call"]
    if b is not None:
        rgb += (b * shine)[:, None] * c["answer"]
    if a is not None and b is not None:
        rgb += (np.minimum(a, b) * 1.2 * shine)[:, None] * c["star"]
    rgb *= st["front"][:, None]

    # --- the specks they come from. The probe's is always there
    for k, spot in enumerate((here, there)):
        st["flare"][k] *= float(np.exp(-beats / 0.5))
        size = 0.20 + 0.28 * st["flare"][k]
        there_ = min(1.0, 3 * f.energy) if k == 0 else float(met)
        dot = np.clip((size - st["far"][spot]) * 20, 0, 1) * there_ * (0.55 + 0.45 * st["flare"][k])
        rgb += dot[:, None] * (c["star"] if k == 0 else c["answer"] * 0.6 + c["star"] * 0.4) * max(shine, 0.25)
    np.clip(rgb, 0, 1, out=rgb)
