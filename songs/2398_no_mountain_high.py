"""Morning in a ship's cabin after a rough night.

Round porthole suns slide over dim walnut walls, up one side as she rolls to port and back as she rolls to
starboard. A teal sea tips the other way outside and slops up whichever post is low. The kick swells the discs,
the snare flashes their brass rims and throws grey spray on the glass, and there's less spray and more sun with
every verse. The low voice warms one disc and the high voice the next. When the song lifts, the portholes pinch
almost shut, then the deck hatch bangs open: the roof turns gold from the middle out and square slabs of
sunlight fall down the front posts, a pair a beat, and spill along the floor. She's still rolling, so one side
always lands first.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Ain't No Mountain High Enough - Mono", "artist": "Marvin Gaye, Tammi Terrell", "bpm": 129.45, "seconds": 148}
SWATCHES = {"walnut": "#3a1a08", "sun": "#ffd23c", "amber": "#ff9a1e", "brass": "#fff1b8", "sea": "#0a8f8a",
            "spray": "#8fa3b0"}
DISCS = 3


def setup(cube):
    at = Place(cube)
    wall = np.flatnonzero(np.abs(at.z) > 0.70)  # the front and back walls, where the portholes are
    return {"hero": Hero("voice", 180, 1200), "score": Score(fade=False), "at": at,
            "front": np.clip((at.z - 0.3) / 0.4, 0, 1).astype(np.float32),
            "wall": wall, "wx": at.x[wall].astype(np.float32), "wy": at.y[wall].astype(np.float32),
            "deep": np.where(at.z > 0.7, 1.0, np.where(at.z < -0.7, 0.4, 0.0)).astype(np.float32),
            "floor": at.y < -0.84, "roof": at.y > 0.84, "upright": at.post | at.corner,
            "phase": 0.0, "thump": 0.0, "rim": 0.0, "wet": 0.0, "sunny": 0.0, "warm": np.zeros(DISCS),
            "hatch": 0.0, "is_open": False, "count": 0, "since": 99.0, "fall": 0.0, "fast": 0.0, "slow": 0.0,
            "seed": 0.0, "pinch": 0.0}


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(is_open=False, hatch=0.0, count=0, since=99.0, fast=f.energy, slow=f.energy, pinch=0.0)

    def ease(name, to, up, down=None):  # in beats
        st[name] += (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up)))

    # --- when to open the hatch: when the song lifts, or after ten bars below deck
    ease("fast", f.energy, 3.0)
    ease("slow", f.energy, 40.0)
    st["since"] += beats
    lifted = st["fast"] > 1.10 * st["slow"] + 0.01 and s.opened > 24 and st["count"] >= 16
    if ear.beat:
        st["count"] += 1
        long_enough = st["count"] >= (32 if st["is_open"] else 40)
        if not st["is_open"] and (lifted or long_enough or s.drop) and s.drive > 0.4:
            st.update(is_open=True, count=0, since=0.0, fall=0.0)
        elif st["is_open"] and long_enough:
            st.update(is_open=False, count=0)
    if s.drop and not st["is_open"]:
        st.update(is_open=True, count=0, since=0.0, fall=0.0)
    closing = not st["is_open"] and st["count"] >= 36
    ease("pinch", float(closing), 0.8, 0.12)
    ease("hatch", float(st["is_open"]), 0.12, 1.5)
    hatch = st["hatch"]
    st["sunny"] = min(1.0, st["sunny"] + beats / 160 * s.drive)

    # --- the roll: eight beats over and back, and everything on board follows it
    st["phase"] += beats / 8 * (1 + 0.25 * s.drive)
    roll = np.sin(2 * np.pi * st["phase"])
    st["thump"] = 1.0 if ear.beat else st["thump"] * np.exp(-beats / 0.45)
    st["rim"] = 1.0 if ear.snap else st["rim"] * np.exp(-beats / 0.4)
    kick = st["thump"] * s.drive

    rgb += c["walnut"] * (0.40 * alive * (0.6 + 0.4 * g.up) * (1 - 0.7 * st["pinch"]) * (1 - 0.6 * hatch))[:, None]
    # The sea tips against the roll
    top = -0.98 - 0.42 * roll * g.x + 0.20 * ear.rumble + 0.06 * np.sin(5 * g.x + 3 * g.z + 2.6 * f.t)
    under = np.clip((top - g.y) / 0.05, 0, 1)
    foam = np.clip(1 - np.abs(top - g.y) / 0.07, 0, 1)
    rgb += c["sea"] * (under * (0.30 + 0.35 * kick) * alive * st["deep"] * (1 - 0.7 * st["pinch"]))[:, None]
    rgb += c["spray"] * (foam * (0.35 + 0.5 * kick) * alive * st["front"])[:, None]

    # --- portholes: beams that run right through the cabin, so each disc shows at the front and again at the back
    if h.on:
        low = h.pitch < 0.5
        goal = np.array([1.0 if low else 0.25, 0.25 if low else 1.0, 0.6]) * h.level
    else:
        goal = np.zeros(DISCS)
    st["warm"] += (goal - st["warm"]) * (1 - np.exp(-beats / 0.35))
    size = (0.32 + 0.08 * kick + 0.04 * st["sunny"]) * (1 - 0.72 * st["pinch"])
    bright = (0.55 + 0.15 * st["sunny"]) * (1 - hatch) * (1 - 0.6 * st["pinch"]) * alive
    wx, wy, deep = st["wx"], st["wy"], st["deep"][st["wall"]]
    panes = np.zeros((len(wx), 3), np.float32)
    for k in range(DISCS if hatch < 0.95 else 0):
        turn = np.pi / 2 + 2 * np.pi * k / DISCS + 0.95 * roll
        a, b = np.cos(turn), np.sin(turn)
        far = 0.88 / max(abs(a), abs(b))
        gap = np.sqrt(np.square(wx - np.float32(far * a)) + np.square(wy - np.float32(far * b))) - np.float32(size)
        disc = np.clip(0.5 - gap / 0.05, 0, 1) * deep
        rim = np.clip(1.4 - np.abs(gap + 0.05) / 0.05, 0, 1) * deep
        tone = c["amber"] + (c["sun"] - c["amber"]) * (0.4 + 0.6 * (k == 1))
        panes += tone * (disc * bright * (0.6 + 0.6 * st["warm"][k] + 0.25 * kick))[:, None]
        panes += c["brass"] * (rim * alive * (0.20 + 0.80 * st["rim"] * s.drive) * (1 - hatch))[:, None]
    rgb[st["wall"]] += panes

    # --- spray on the glass: thrown by each snare, running down, less of it every verse
    if ear.snap:
        st["wet"], st["seed"] = 1.0, (st["seed"] + 0.381966) % 1.0
    st["wet"] *= np.exp(-beats / 0.9)
    if st["wet"] > 0.03:
        drops = (g.grain + st["seed"]) % 1.0 < 0.20 * (1 - 0.7 * st["sunny"])
        rgb += c["spray"] * (drops * st["wet"] * alive * 0.8 * st["front"] * (1 - 0.8 * hatch))[:, None]

    # --- the hatch and what falls through it
    if hatch > 0.02:
        opened = np.clip((1.6 * st["since"] - np.maximum(np.abs(g.x), np.abs(g.z)) + 0.25) / 0.1, 0, 1)
        light = hatch * alive
        rgb += c["sun"] * (st["roof"] * opened * light * (0.45 + 0.35 * kick) * np.where(g.z > 0.3, 1, 0.12))[:, None]
        st["fall"] += beats
        depth = (1 - g.y) / 2 + 0.16 * roll * g.x  # the low side gets it first
        behind = st["fall"] * 1.0 - depth
        slabs = (behind > 0) * ((behind % 1.0) < 0.52) * st["upright"]
        rgb += c["amber"] * (slabs * light * (0.12 + 0.88 * st["front"]) * 0.85)[:, None]
        lead = (behind > 0) * ((behind % 1.0) < 0.12) * st["upright"] * st["front"]
        rgb += c["brass"] * (lead * light * 0.7)[:, None]
        spill = (behind.max() > 0) * np.clip((1 - np.abs(g.x)) * -1 / 0.08 + 14 * (1 - st["thump"]) + 1, 0, 1)
        rgb += c["sun"] * (st["floor"] * st["front"] * spill * st["thump"] * light * 0.9)[:, None]
    rgb *= s.light
