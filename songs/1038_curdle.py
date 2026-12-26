"""Milk about to turn. Smooth cream rises in the dark and slops from post to post; then the skin gathers into a few
fat spots, then the spots join into broad stripes, one thing at a time, each with a thin blueberry or rust rim that
the snare turns over. When the band rests the voice stirs it smooth: one slow ribbon wound round the frame, with a
clean white ripple for each syllable. Before the drop the milk drains away. The drop curdles the lot at once: thick
bright worms of cream burst out of all eight corners, then crawl the frame nose to tail, lurching on every kick.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Kurdilly Boof (ft Syreneiscreamy)", "artist": "OPIUO", "bpm": 100, "seconds": 359}
SWATCHES = {"cream": "#ffe2a8", "blueberry": "#3b1ee6", "rust": "#e03a08", "white": "#ffffff"}
KNOBS = {"cream": Knob(1.0, 0.3, 1.2), "stir": Knob(1.0, 0.0, 1.5)}
PADS = {"curdle": Pad("fire", "cream"), "stir": Pad("hold", "blueberry")}


def setup(cube):
    at = Place(cube)
    where = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    size = np.abs(where)
    axis = size.argmin(axis=1)
    along = (where[np.arange(cube.n), axis] + 1) / 2
    front = at.z > 0.7
    # Round the front square one way, so the worms there follow each other nose to tail
    flat_top, flat_low = front & (axis == 0) & (at.y > 0), front & (axis == 0) & (at.y < 0)
    left = front & (axis == 1) & (at.x < 0)
    along = np.where(flat_low | left, 1 - along, along)
    # Across the width of the truss, -1 to 1, so a worm's two ends can wriggle
    side = np.where(axis == 1, size[:, 0], size[:, 1])
    mid = (side.max() + side[~at.corner].min()) / 2
    return {"hero": Hero("voice"), "score": Score(), "at": at, "where": where, "face": front,
            "along": along.astype(np.float32), "late": np.where(front, (at.edge % 3) * 0.21, (at.edge * 5 % 12) / 6.0),
            "every": np.where(front, 1.0, 2.0),
            "side": np.clip((side - mid) / max(side.max() - mid, 1e-3), -1, 1),
            "wind": at.around + 0.35 * at.y, "near": np.where(front, 1.0, 0.6),
            "mouth": np.sqrt(at.x ** 2 + (at.y + 1) ** 2 + (at.z - 1) ** 2),
            "level": 0.0, "pulse": 0.0, "flip": 0, "turn": 0.0, "form": "", "tilt": 0.0, "lean": 1,
            "curd": 999.0, "curds": 0, "rest": False, "crawl": 0.0, "churn": 0.0, "says": [], "gap": 9.0}


def put(rgb, much, tone):
    """Lay a colour over what's there, so shapes keep hard sides."""
    much = np.clip(much, 0, 1).astype(np.float32)[:, None]
    rgb *= 1 - much
    rgb += much * tone


# Each form gives how deep inside the cream every light is: above 0 is cream, just below 0 is its rim.
def milk(st):
    at = st["at"]
    return np.where(st["face"] | at.post | at.corner, st["level"] - at.up + st["tilt"] * at.x, -9.0)


def spots(st, kick):
    """Three fat ones on the front, one on each side, one behind."""
    a = st["churn"]
    homes = ((np.sin(a), 0.9, 1), (0.9, np.cos(0.8 * a + 1), 1), (-0.9, np.sin(0.7 * a), 1), (np.sin(1.2 * a + 2), -0.9, 1),
             (0.95, np.sin(a + 3), -0.6), (-0.95, np.cos(a), -0.6))
    far = np.min([np.square(st["where"] - np.array(q, np.float32)).sum(1) for q in homes], axis=0)
    return 0.38 + 0.14 * kick - np.sqrt(far)


def stripes(st, kick):
    x, y, z = st["where"].T
    a = st["churn"]
    return 0.22 * (np.cos(3.0 * (0.8 * x * st["lean"] + y + 0.5 * z) + 0.7 * np.sin(2.2 * x + a) - 1.6 * a) - 0.42 + 0.35 * kick)


def burst(st, t):
    """The lot curdles: out of all eight corners at once, thick, down every edge."""
    head = 0.70 * min(1.0, (t + 0.12) / 0.7) ** 0.6 * (1 - 0.35 * np.clip((t - 1.5) / 2, 0, 1))
    return head + 0.05 * st["side"] * np.sin(st["crawl"] * 9) - st["at"].arm


def worms(st, kick):
    """Fat ones, each getting on for half a rail, crawling round the front, and fewer on the other edges."""
    long = 0.40 + 0.07 * kick
    q = st["along"] + 0.05 * st["side"] * np.sin(st["along"] * 9 - st["crawl"] * 8)
    gone = (st["crawl"] - q + st["late"]) % st["every"]
    return long / 2 - np.abs(gone - long / 2)


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(level=0.0, curd=999.0, curds=0, rest=False, says=[], form="")
    alive = min(1.0, 5 * f.energy)
    st["pulse"] = 1.0 if ear.beat else st["pulse"] * np.exp(-step / 0.40)
    kick = st["pulse"] * s.drive

    # It curdles on the drop, and again whenever the band comes back after a rest
    st["rest"] = st["rest"] or s.calm > 8
    back = st["rest"] and s.drive > 0.85 and ear.beat and s.togo > 40
    st["curd"] = min(999.0, st["curd"] + step)
    if s.drop or (back and st["curds"]) or f.pad["curdle"].pressed:
        st["curd"], st["rest"], st["curds"] = 0.0, False, st["curds"] + 1
    elif back:
        st["rest"] = False
    t, turned = st["curd"], st["curds"] > 0

    # One form at a time
    if s.togo < 16:
        form = "milk"
    elif t < 32:
        form = "worms"
    elif f.pad["stir"].held or s.drive < 0.4 and ear.beats > 8:
        form = "ribbon"
    elif turned:
        form = ("worms", "stripes", "worms", "spots")[int(t // 32) % 4]
    else:
        form = ("milk", "spots", "stripes")[ear.beats // 32 % 3]
    if form != st["form"]:
        st["level"] = 0.42 if s.togo < 16 else 0.0
        st["form"] = form

    # The milk comes up slowly, and drains away before a drop. It slops from post to post on the beat.
    want = 0.42 if s.togo > 16 else 0.42 * max(0.0, s.togo - 4) / 12
    st["level"] += np.clip(want - st["level"], -step / 8, step / 48) * (f.energy > 0.03)
    if ear.kick:
        st["lean"] = -st["lean"] if form == "milk" else st["lean"]
    st["tilt"] += (0.20 * st["lean"] * s.drive * (s.togo > 16) - st["tilt"]) * (1 - np.exp(-step / 0.5))
    if ear.snap:
        st["flip"] ^= 1
    stir = k["stir"]
    st["churn"] += step * stir * (0.10 + 0.30 * kick + 0.12 * ear.rumble * s.drive)
    st["crawl"] += step * stir * (0.10 + 0.55 * kick)
    st["turn"] += step * (0.05 + 0.08 * h.level)

    if form == "milk":
        deep = milk(st)
    elif form == "spots":
        deep = spots(st, kick)
    elif form == "stripes":
        deep = stripes(st, kick)
    elif form == "worms":
        deep = burst(st, t % 16) if t % 16 < 3 else worms(st, kick)
    else:   # the voice winds everything into one ribbon
        deep = 0.10 + 0.04 * h.level - np.abs((st["wind"] - st["turn"]) % 1 - 0.5)

    # Quiet until it curdles, then as bright as milk gets
    full = 1.0 if turned and form != "ribbon" else 0.30 + 0.10 * s.drive
    bright = alive * k["cream"] * st["near"] * full * (0.74 + 0.26 * kick if form != "worms" else 1.0)
    rim = 0.055 if form == "worms" and t < 3 else 0.04 if form == "ribbon" else 0.07
    put(rgb, ((deep > -rim) & (deep <= 0)) * np.minimum(1.0, 1.3 * bright), c["blueberry" if st["flip"] else "rust"] if t > 3 else c["blueberry"])
    tone = c["cream"] + (c["white"] - c["cream"]) * (0.8 * h.level * h.on)   # the voice bleaches it
    put(rgb, deep > 0, 0 * tone)
    rgb += (tone[None] * ((deep > 0) * bright)[:, None])
    rgb *= s.light

    # --- The voice: while it stirs, a clean ripple up from the middle of the floor for every syllable
    st["gap"] += step
    if h.note and st["gap"] > 0.45 and form == "ribbon":
        st["gap"] = 0.0
        st["says"] = st["says"][-2:] + [0.0]
    st["says"] = [v + step for v in st["says"] if v < 2.4]
    for v in st["says"]:
        ring = (np.abs(st["mouth"] - 1.25 * v) < 0.11) & st["face"]
        put(rgb, ring * (alive * s.hero_light * (0.75 - v / 3.4)), c["white"])
    np.clip(rgb, 0, 1, out=rgb)
