"""Tanoura dancers in a Cairo street.

One tilted disc of skirt turns round a dancer you never see; the cube shows only where the cloth cuts the
frame. It opens as nothing but a saffron hem, a thin slanted line that rolls round the posts, then fills
with turquoise cloth and wobbles wider as it gathers speed. The horn and the voice own the hem: each note
flares it and tosses the skirt up.
Drop: a second skirt, saffron with a turquoise hem, unhooks from the first, lifts off overhead and spins the
other way while the drummers' sparks fly up the posts from the rims. Then the two cut through each other,
white where they cross, and then the dancer tips the first one on its side and it rolls like a wheel.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Haraka \"حركة\"", "artist": "moktar/Saad El Soghayar", "bpm": 160.0, "seconds": 301}
SWATCHES = {"turquoise": "#00d8c4", "saffron": "#ff9300", "lamp": "#fff0c8"}

TAU = 2 * np.pi
# Height and tilt of the first and the second skirt in each scene of a drop
SCENES = ((-0.70, 0.27, 0.80, 0.24), (0.0, 0.80, 0.0, 0.80), (0.0, 1.45, 0.95, 0.22))


def setup(cube):
    at = Place(cube)
    posts = [np.flatnonzero((at.x * sx > 0.8) & (at.z * sz > 0.8)) for sx, sz in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    return {"hero": Hero("voice", 380, 1300), "score": Score(), "xyz": np.array(cube.xyz, np.float32), "posts": posts,
            "y": cube.xyz[:, 1], "rng": np.random.default_rng(368),
            "pose": np.array([0.0, 0.25, 0.0, 0.25]), "roll": 0.0, "spin": 0.0, "nod": 0.0, "toss": 0.0,
            "flare": 0.0, "speed": 0.2, "cloth": 0.0, "apart": 0.0,
            "sparks": np.zeros((0, 4))}  # post, height, speed, age


def skirt(st, height, tilt, roll, spin, flare):
    """The lights a skirt touches, how bright its cloth is there, and its hem."""
    axes = turned(np.eye(3, dtype=np.float32), yaw=roll, pitch=tilt)  # only the lights near the cloth need all three
    off = st["xyz"] @ axes[:, 1] - np.float32(height * axes[1, 1])
    low = -0.24 - 0.10 * flare - 0.10 * (1 - st["cloth"])
    leds = np.flatnonzero((off > low) & (off < 0.30))
    d = (st["xyz"][leds] - np.array([0, height, 0], np.float32)) @ axes
    round_ = np.arctan2(d[:, 2], d[:, 0]) / TAU
    fold = (round_ * 6 + spin * 6) % 1.0
    cloth = np.where(fold < 0.62, np.float32(1), np.float32(0.22)) * (d[:, 1] > -0.06)
    hem = (d[:, 1] < -0.12).astype(np.float32)
    return leds, cloth, hem


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["sparks"] = np.zeros((0, 4))
        st["cloth"] = st["apart"] = 0.0

    def ease(name, to, slow):
        st[name] = st[name] + (to - st[name]) * (1 - np.exp(-beats / slow))

    storm = s.storm if s.drops else 0.0
    # --- how the dancer moves ----------------------------------------------------
    warm = min(1.0, s.opened / 64) * s.drive
    ease("speed", 0.25 + 0.35 * warm + 0.40 * storm, 4.0)
    ease("cloth", 1.0 if storm > 0.3 else np.clip((s.opened - 12) / 40, 0, 1) * (0.35 + 0.65 * s.drive), 2.0)
    way = 0 if f.freeze else -1 if f.reverse else 1
    st["roll"] += way * beats * 0.17 * st["speed"] * TAU
    st["spin"] += way * beats * 0.13 * st["speed"]
    st["nod"] += beats * TAU / 6
    if h.note:
        st["toss"], st["flare"] = 1.0, 1.0
    ease("toss", 0.0, 0.7)
    st["flare"] = max(st["flare"] * np.exp(-beats / 0.8), 0.7 * h.level)

    two = storm > 0.3
    if s.drop:
        st["apart"] = 0.0
        st["pose"][2:] = st["pose"][:2]  # still hooked together as it lands
    if two:
        st["apart"] = min(1.0, st["apart"] + beats)
        goal = np.array(SCENES[(s.scene + max(s.drops, 1) - 1) % 3])
        st["pose"] += (goal - st["pose"]) * (1 - np.exp(-beats / 1.1))
    else:
        goal = np.array([0.0, 0.16 + 0.42 * warm, 0.0, 0.16 + 0.42 * warm])
        st["pose"] += (goal - st["pose"]) * (1 - np.exp(-beats / 4))
    y1, t1, y2, t2 = st["pose"]
    wobble = (0.05 + 0.09 * st["speed"]) * np.sin(st["nod"])
    toss = 0.16 * st["toss"]

    # --- the skirts --------------------------------------------------------------
    beat = 0.5 + 0.5 * ear.thump
    leds, cloth, hem = skirt(st, y1 + toss, t1 + wobble, st["roll"], st["spin"], st["flare"])
    rgb[leds] += (cloth * st["cloth"] * beat * 0.85 * s.light)[:, None] * c["turquoise"]
    hem_light = (0.42 + 0.58 * st["flare"]) * s.hero_light
    hems = [(leds, hem, c["saffron"])]
    if two:
        over, cloth2, hem2 = skirt(st, y2 + toss, t2 - wobble, 1.1 - st["roll"], -st["spin"], st["flare"])
        first = np.zeros(len(rgb), np.float32)
        first[leds] = np.maximum(cloth, hem)
        both = first[over] * np.maximum(cloth2, hem2) * st["apart"]
        rgb[over] += (cloth2 * beat * 0.85 * s.light)[:, None] * c["saffron"]
        rgb[over] += (0.9 * both * beat * s.light)[:, None] * c["lamp"]
        hems.append((over, hem2, c["turquoise"]))

    # --- the drummers' sparks, up the posts from the rim ---------------------------
    if two and (ear.snap or s.drop) and len(st["sparks"]) < 20:
        n = 8 if s.drop else 4
        new = np.zeros((n, 4))
        new[:, 0] = np.arange(n) % 4
        new[:, 1] = np.clip(y1 + st["rng"].uniform(-0.4, 0.4, n), -1.2, 0.6)
        new[:, 2] = st["rng"].uniform(1.3, 2.3, n)
        st["sparks"] = np.vstack((st["sparks"], new))
    k = st["sparks"]
    if len(k):
        k[:, 1] += k[:, 2] * beats
        k[:, 2] -= 1.5 * beats
        k[:, 3] += beats
        st["sparks"] = k = k[(k[:, 3] < 2.5) & (k[:, 1] > -1.4)]
        for post, height, _, age in k:
            on = st["posts"][int(post)]
            spot = np.clip(1.6 - np.abs(st["y"][on] - height) / 0.05, 0, 1) * (1 - age / 2.5)
            rgb[on] += (spot * s.light)[:, None] * c["lamp"]

    # --- the hems, last: the tune ---------------------------------------------------
    for on, hem, tint in hems:
        m = on[hem > 0]
        rgb[m] = hem_light * (tint + 0.12 * st["flare"] * (c["lamp"] - tint))
