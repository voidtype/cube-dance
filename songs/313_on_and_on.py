"""An endless escalator. Slanted steps fold out of the floor, climb, and tuck themselves flat under
the ceiling, on and on. Each sung note lights a step bubblegum pink and it stays lit as it rides up.
Kicks bite like the steel comb at the foot of the stairs. In a breakdown the escalator stops, and the
voice walks up the standing steps one at a time. The drop starts a second one in silver, unrolling
from the ceiling and coming down through the first, white where two steps pass through each other.
Then it turns a quarter, does up like a zip, and winds into a spiral stair.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "on & on", "artist": "piri/Tommy Villiers/piri & tommy", "bpm": 174, "seconds": 213}
SWATCHES = {"gum": "#ff3d9e", "silver": "#a9c4ee", "flash": "#fff2f8", "under": "#8a0f5c"}
STEPS = 3  # on show at once
SCENES = (("cross", "turned", "zip", "spiral"), ("zip", "spiral", "cross", "turned"), ("spiral", "cross", "zip", "turned"))


def setup(cube):
    at = Place(cube)
    east, south = at.x * 0.5 + 0.5, at.z * 0.5 + 0.5
    lean = 0.75

    def slope(side):
        return ((at.up + lean * side) / (1 + lean)).astype(np.float32)

    floor = at.up < 0.07
    along = np.where(np.abs(at.x) > np.abs(at.z), at.z, at.x)
    return {
        "hero": Hero("voice", 260, 1200), "score": Score(), "at": at,
        "slopes": {"cross": (slope(south), slope(1 - south)), "turned": (slope(east), slope(1 - east))},
        "comb": (floor & ((along * 6.5) % 1 < 0.42)).astype(np.float32),
        "left": at.x < 0, "level": at.up.astype(np.float32),
        "wind": (at.up * 2 + at.around * 4).astype(np.float32),
        "up": 0.0, "down": 0.0, "clock": 0.0, "walk": 0, "speed": 0.0,
        "glow": np.zeros(16, np.float32), "back": np.zeros(16, np.float32),
    }


def belt(c, travel, thick, glow, base):
    """Steps riding along c, folding open as they leave one end and shut again at the other."""
    q = c * STEPS - travel
    n = np.floor(q)
    fold = np.clip(np.minimum(c, 1 - c) * 7, 0.12, 1)
    step = np.abs(q - n - 0.5) < 0.5 * thick * fold
    return step * np.maximum(base, glow[n.astype(int) % 16])


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["glow"][:] = st["back"][:] = 0
        st.update(up=0.0, down=0.0, clock=0.0, walk=0)
    st["clock"] += beats
    if ear.beat:
        st["clock"] += 0.5 * (round(st["clock"]) - st["clock"])
    if s.drop:
        st["clock"] = 0.0
        st["back"][:] = st["glow"][:] = 1.0
        st["speed"] = 2.4  # both stairs lurch into motion
    raging = s.storm > 0.45
    still = np.clip((s.calm - 2) / 5, 0, 1)
    pace = (0.5 if raging else 0.3) * (1 - 0.97 * still)
    st["speed"] += (pace - st["speed"]) * (1 - np.exp(-beats / 1.5))
    way = 0 if f.freeze else -1 if f.reverse else 1
    st["up"] = (st["up"] + way * beats * st["speed"]) % 480
    st["down"] = (st["down"] + way * beats * st["speed"]) % 480
    st["glow"] *= np.exp(-beats / (3.0 if raging else 6.0))
    st["back"] *= np.exp(-beats / 2.5)
    if h.note:
        foot = int(np.floor(0.14 * STEPS - st["up"]))
        if still > 0.5 or raging:  # the voice climbs the steps itself
            st["walk"] = (st["walk"] + 1) % STEPS
            foot += st["walk"]
        st["glow"][foot % 16] = 1.0
    if ear.snap and raging:
        st["back"][int(np.floor(0.86 * STEPS + st["down"])) % 16] = 1.0

    name = SCENES[(max(1, s.drops) - 1) % 3][int(s.scene) % 4] if raging else "cross"
    up_light = down_light = both = 0.0
    if name in ("cross", "turned"):
        climb, fall = st["slopes"][name]
        base = 0.34 if raging else 0.05 * (s.opened > 0) + 0.07 * still
        up_light = belt(climb, st["up"], 0.22 if raging else 0.29, st["glow"], base)
        if raging:
            down_light = belt(fall, -st["down"], 0.17, st["back"], 0.40)
            if s.since < 4:  # it unrolls from the ceiling
                front = 1 - s.since / 1.6
                down_light = np.maximum(down_light * (fall > front), np.abs(fall - front - 0.05) < 0.05)
            both = np.minimum(up_light, down_light) > 0.05
    elif name == "zip":
        # Teeth from both sides, locked together under the slider and dark above it
        turn = st["clock"] / 16 % 2
        slider = 0.08 + 0.86 * (turn if turn < 1 else 2 - turn)
        teeth = (st["level"] * 7 + 0.5 * st["left"]) % 1 < 0.36
        shut = teeth & (st["level"] < slider)
        lift = 0.45 + 0.55 * np.clip(1 - (slider - st["level"]) * 4, 0, 1)
        up_light = shut * st["left"] * np.maximum(lift, 0.75 * h.level)
        down_light = shut * ~st["left"] * np.maximum(lift, 0.8 * ear.crack)
        both = np.abs(st["level"] - slider) < 0.035
    else:
        # A stair wound round the cube, and its silver banister winding the other way
        q = st["wind"] - st["up"] * 1.5
        n = np.floor(q).astype(int)
        glow = st["glow"].reshape(4, 4).max(axis=0)
        up_light = (q - n < 0.24) * np.maximum(0.38, glow[n % 4])
        rail = (g.up * 1.0 - g.around * 2 + st["down"] * 0.75) % 1
        down_light = (rail < 0.09) * (0.5 + 0.5 * ear.crack)
        both = np.minimum(up_light, down_light) > 0.05

    bite = ear.thump * (0.8 if s.drive > 0.4 else 0.25)
    rgb += (st["comb"] * bite)[:, None] * c["under"]
    if np.ndim(down_light):
        rgb += np.asarray(down_light, np.float32)[:, None] * c["silver"]
    rgb *= s.light
    # The pink steps are the voice, so they stay in front and go dark last
    pink = np.asarray(up_light, np.float32)
    rgb *= (1 - 0.8 * (pink > 0.05))[:, None]
    rgb += (pink * s.hero_light)[:, None] * c["gum"]
    if np.ndim(both):
        rgb[both] = c["flash"] * (0.95 * s.hero_light)
    # Freshly sung steps burn a little hotter than their colour
    hot = np.clip(pink - 0.8, 0, 0.2) * 1.6 * h.level * s.hero_light
    rgb += hot[:, None]
