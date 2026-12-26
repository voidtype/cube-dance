"""Milk about to turn. The cube fills with smooth cream from the floor up; then the skin splits into fat spots,
the spots join into labyrinth stripes, and the gaps go blueberry and rust. It never stops churning, the kick
swells it and the snare flips the colours in the gaps. The voice stirs it smooth again, one ribbon of cream
wound round the frame, with a clean white ripple for every syllable. Before the drop the milk drains away.
The drop curdles the lot at once: thick worms of cream wriggle off all eight corners, out along every edge.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Kurdilly Boof (ft Syreneiscreamy)", "artist": "OPIUO", "bpm": 100, "seconds": 359}
SWATCHES = {"cream": "#ffe2a8", "blueberry": "#3b1ee6", "rust": "#e03a08", "white": "#ffffff"}
KNOBS = {"cream": Knob(1.0, 0.3, 1.2), "stir": Knob(1.0, 0.0, 1.5)}
PADS = {"curdle": Pad("fire", "cream"), "stir": Pad("hold", "blueberry")}
WAVES = 14


def setup(cube):
    at, rng = Place(cube), cube.rng
    where = np.stack((at.x, at.y, at.z), 1)
    # Waves of one length in every direction add up to the spots and stripes of a skin that's turning
    way = rng.normal(size=(WAVES, 3))
    way *= (7.0 * rng.uniform(0.88, 1.12, WAVES) / np.linalg.norm(way, axis=1))[:, None]
    lean = where @ way.T
    size = np.abs(where)
    axis = size.argmin(axis=1)
    # Across the width of the truss, -1 to 1, so a worm has room to wriggle
    side = np.where(axis == 1, size[:, 0], size[:, 1])
    mid = (side.max() + side[~at.corner].min()) / 2
    return {"hero": Hero("voice"), "score": Score(), "at": at,
            "cos": np.cos(lean).astype(np.float32), "sin": np.sin(lean).astype(np.float32),
            "phase": rng.uniform(0, 2 * np.pi, WAVES), "pace": rng.uniform(0.5, 1.2, WAVES) * rng.choice((-1, 1), WAVES),
            "side": np.clip((side - mid) / max(side.max() - mid, 1e-3), -1, 1),
            "arm": np.where(at.corner, np.minimum(at.arm, 0.3), at.arm),
            "late": np.array([0, 2, 1, 3, 1, 3, 0, 2])[at.near] / 4.0,
            "wind": 2 * at.around + 0.55 * at.y, "front": np.where(at.z > 0.7, 1.0, 0.65),
            "mouth": np.sqrt(at.x ** 2 + (at.y + 1) ** 2 + (at.z - 1) ** 2),
            "level": 0.0, "pulse": 0.0, "flip": 0, "splash": 9.0, "spot": 1, "stir": 0.0, "turn": 0.0,
            "curd": 999.0, "curds": 0, "rest": False, "crawl": 0.0, "says": [], "gap": 9.0}


def put(rgb, much, tone):
    """Lay a colour over what's there, so shapes keep hard sides."""
    much = np.clip(much, 0, 1).astype(np.float32)[:, None]
    rgb *= 1 - much
    rgb += much * tone


def worms(st, t):
    """How much of a worm is on each light, t beats after the lot curdled."""
    arm, late = st["arm"], st["late"]
    if t < 4:            # all of them at once, out from the corners until they meet
        head, tail = 1.1 * min(1.0, t / 1.5) ** 0.7, 0.0
        body = arm < head
    else:                # then each corner sends out another every four beats
        gone = (t / 4 + late) % 1
        head, tail = 1.7 * gone, 1.7 * gone - 0.75
        body = (arm < head) & (arm > tail)
    wriggle = np.sin(arm * 7.5 - st["crawl"] * np.pi + 2 * np.pi * late)
    return body & (np.abs(st["side"] - 0.75 * wriggle) < 0.80)


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(level=0.0, curd=999.0, curds=0, rest=False, says=[], stir=0.0, splash=9.0)
    alive = min(1.0, 5 * f.energy)
    st["pulse"] = 1.0 if ear.beat else st["pulse"] * np.exp(-step / 0.40)
    kick = st["pulse"] * s.drive

    # It curdles on the drop, and again whenever the band comes back after a rest
    st["rest"] = st["rest"] or s.calm > 8
    back = st["rest"] and s.drive > 0.85 and ear.beat and s.togo > 40
    st["curd"] = min(999.0, st["curd"] + step)
    if s.drop or back or f.pad["curdle"].pressed:
        st["curd"], st["rest"], st["curds"] = 0.0, False, st["curds"] + 1
        st["level"] = 1.0
    # The milk comes up as the song starts, and drains away before a drop
    want = 1.0 if s.togo > 16 else 0.12 + 0.6 * max(0.0, s.togo - 6) / 10
    st["level"] += np.clip(want - st["level"], -step / 5, step / (10 if s.drive > 0.5 else 24)) * (f.energy > 0.03)

    # Stirring: the voice winds everything into one ribbon
    stirred = f.pad["stir"].held or h.held > 0.42 or s.drive < 0.4 and h.shine > 0.3
    st["stir"] += (min(1.0, stirred * k["stir"]) - st["stir"]) * (1 - np.exp(-step / 1.2))
    st["turn"] += step * (0.10 + 0.10 * s.drive + 0.12 * h.level)
    st["phase"] += st["pace"] * step * (0.22 + 0.55 * ear.rumble * s.drive + 0.5 * kick)
    st["crawl"] += step * (0.7 + 0.6 * ear.rumble)
    skin = st["cos"] @ np.cos(st["phase"]).astype(np.float32) - st["sin"] @ np.sin(st["phase"]).astype(np.float32)
    skin *= np.sqrt(2 / WAVES)                       # about -2 to 2
    ribbon = 1.7 * np.cos(2 * np.pi * (st["wind"] - st["turn"]))
    skin = skin + (ribbon - skin) * st["stir"]

    # From smooth, to spots, to a labyrinth
    age = ear.beats // 32
    maze = s.drive > 0.5 and (age % 2 == 1 or st["curds"] > 0)
    line = (0.42 if maze else 0.72) - 0.34 * kick
    fill = at.up < 1.04 * st["level"] + 0.03 * np.sin(5 * at.x + 3 * at.z + 2 * np.pi * st["turn"])
    # Worms for eight bars after it curdles, then every other eight
    t = st["curd"]
    crawling = s.drive > 0.4 and t < 900 and (t // 32) % 2 == 0
    if ear.snap:
        st["splash"], st["flip"], st["spot"] = 0.0, st["flip"] ^ 1, -st["spot"]
    st["splash"] += step
    one, two = ("blueberry", "rust") if st["flip"] else ("rust", "blueberry")
    gap = alive * st["front"] * (0.30 + 0.35 * s.drive * ear.rumble + 0.30 * kick)
    put(rgb, (fill & (skin < -0.85)) * gap, c[one])
    if maze or crawling:
        put(rgb, (fill & (np.abs(skin + 0.30) < 0.17)) * gap, c[two])
    cream = alive * k["cream"] * st["front"]
    if crawling:
        body = worms(st, t)
        put(rgb, body * cream, c["cream"])
    else:
        put(rgb, (fill & (skin > line)) * (cream * (0.72 + 0.28 * kick)), c["cream"])
    # The surface of the milk, while it's rising or running out
    if st["level"] < 0.97:
        put(rgb, (np.abs(at.up - 1.04 * st["level"]) < 0.035) * alive, c["cream"])
    # Each snare drops a curd on one of the front posts, and it bursts
    if st["splash"] < 0.9 and s.drive > 0.3:
        far = np.hypot(at.x - st["spot"], at.y - 0.1) + 0.6 * (1 - at.z)
        size = 0.25 + 0.75 * st["splash"]
        put(rgb, (np.abs(far - size) < 0.16) * (alive * s.drive * (1 - st["splash"])), c["white"])
    rgb *= (1 - 0.35 * h.shine) * s.light

    # --- The voice: a clean ripple up from the middle of the floor for every syllable
    st["gap"] += step
    if h.note and st["gap"] > 0.45:
        st["gap"] = 0.0
        st["says"] = st["says"][-3:] + [0.0]
    st["says"] = [v + step for v in st["says"] if v < 2.4]
    for v in st["says"]:
        ring = np.abs(st["mouth"] - 1.25 * v) < 0.10
        put(rgb, ring * (alive * s.hero_light * (1 - v / 2.6)), c["white"])
    np.clip(rgb, 0, 1, out=rgb)
