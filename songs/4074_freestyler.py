"""A remote control that works on people.

A breakdancer spins on his back: two fat cobalt tracksuit legs with three white stripes step round
the front of the cube, six counts to a turn, kicking wider on the drum. Before the music starts he is
paused, and the two front posts are the pause sign, in scarlet. Every other bar somebody presses it
again: he stops dead, the sign lights, and then he plays on, sometimes backwards. The tune is a
mint cursor skipping along the display at the top and bottom of the front.
The first drop is fast forward: a second dancer in orange whirls the other way behind him and the
windows of an orange metro train tear past above and below. The second flips him onto his head, legs
whirling flat round the cube, train in reverse. A long chorus swaps from one to the other.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Freestyler", "artist": "Bomfunk MC's", "bpm": 163.84, "seconds": 305}
SWATCHES = {"cobalt": "#1440ff", "white": "#f2f4ff", "metro": "#ff5a00", "pause": "#ff0820", "mint": "#5cffb0"}
KNOBS = {"legs": Knob(1.0, 0.5, 1.5), "train": Knob(1.0, 0, 1.4)}
PADS = {"pause": Pad("hold", "pause"), "rewind": Pad("fire", "cobalt")}


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    rail = (np.abs(y) > 0.8) & ~at.post
    # once round the flat square, 0 to 4, one for each side, the front first
    side_on = np.abs(z) >= np.abs(x)
    lap = np.where(side_on, np.where(z > 0, (x + 1) / 2, 2 + (1 - x) / 2),
                   np.where(x > 0, 1 + (1 - z) / 2, 3 + (z + 1) / 2))
    front = z > 0.8
    return {
        "hero": Hero("lead", 300, 1250), "score": Score(), "x": x, "y": y,
        "wheel": (np.arctan2(y, x) / (2 * np.pi)).astype(np.float32),
        "flat": at.around.astype(np.float32), "lap": lap.astype(np.float32),
        "top": rail & (y > 0), "floor": rail & (y < 0), "front": front,
        "depth": np.where(z > 0.8, 1.0, 0.5 + 0.2 * (z > -0.8)).astype(np.float32),
        "near": np.flatnonzero(z >= 0.8), "far": np.flatnonzero(z < 0.8),
        "sign": np.flatnonzero(front & (np.abs(x) > 0.8) & (np.abs(y) < 0.86)),
        "middle": np.abs(np.where(side_on, x, z)).astype(np.float32),
        "line": np.flatnonzero(front & (np.abs(y) > 0.8)),
        "foot": np.hypot(x, y) > 1.24,
        "turn": 0.09, "goal": 0.09, "way": 1, "count": 0, "stop": 0.0, "red": 0.0, "kick": 0.0,
        "clap": 0.0, "ride": 0.0, "notes": [], "wide": 0.05,
    }


def legs(place, turn, wide, way):
    """Two legs from one hip: how much cloth, how much white stripe, and the blur behind them."""
    d = 2 * (place - turn % 1.0) + 0.5
    d = (d - np.floor(d) - 0.5) * 0.5  # turns from the nearer leg
    off = np.abs(d)
    cloth = np.clip((wide - off) / 0.006 + 0.5, 0, 1)
    near = np.minimum(off, np.abs(off - 0.56 * wide))
    stripe = np.clip((0.0065 - near) / 0.004 + 0.5, 0, 1)
    behind = -way * d
    behind += 0.5 * (behind < 0)
    blur = np.square(np.clip(1 - behind / 0.11, 0, 1))
    return cloth, stripe, blur


def dress(cloth, stripe, blur, colour, white, glow, foot):
    pale = np.maximum(stripe, 0.75 * cloth * foot)[:, None]
    return colour * ((cloth + glow * blur * (1 - cloth))[:, None] * (1 - pale)) + white * pale


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    if f.discontinuity:
        st["notes"], st["stop"], st["red"], st["count"] = [], 0.0, 0.0, 0
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    drive, storm = s.drive, s.storm
    going = s.opened >= 4 or s.drops > 0 or drive > 0.6 and ear.beats > 3

    # --- the remote: play, pause, rewind, fast forward ---------------------------------------
    if s.drop:
        st["count"], st["stop"], st["way"], st["red"] = 0, 0.0, 1 if s.drops % 2 else -1, 0.0
    fast = storm > 0.6 and s.since < 900
    close = 1.0 - float(np.clip((s.togo - 1) / 7, 0, 1)) if s.togo < 8 and s.since > 8 else 0.0
    st["stop"] = max(0.0, st["stop"] - beats)
    if ear.beat:
        st["count"] += 1
        if st["count"] % 8 == 7 and going and drive > 0.4 and s.since > 4:
            st["stop"], st["red"] = 1.0, 1.0
            if st["count"] % 16 == 15:
                st["way"] = -st["way"]
    if f.pad["rewind"].pressed:
        st["way"] = -st["way"]
    held = f.pad["pause"].held
    stopped = st["stop"] > 0 or held or not going
    if ear.beat and not stopped:
        st["goal"] += st["way"] * (1 / 3 if fast else 1 / 6) * (1 - 0.7 * close)
        st["kick"] = 1.0
    if ear.snap:
        st["clap"] = 1.0
    if not stopped:  # he never quite stops between steps, and floats when the drums go
        st["goal"] += st["way"] * beats * (0.05 if drive > 0.4 else 0.07)
        st["turn"] += (st["goal"] - st["turn"]) * (1 - np.exp(-beats / 0.28))
    else:
        st["goal"] = st["turn"]
    st["kick"] *= np.exp(-beats / 0.4)
    st["clap"] *= np.exp(-beats / 0.45)
    st["red"] = max(st["red"] * np.exp(-beats / 0.7), 1.0 if held else 0.0)
    st["ride"] = (st["ride"] + st["way"] * beats * (0.0 if stopped else 0.5 if fast else 0.25)) % 4
    st["wide"] += ((0.076 if fast else 0.058) * (1 - 0.45 * close) - st["wide"]) * (1 - np.exp(-beats / 0.3))
    wide = (st["wide"] + 0.024 * st["kick"]) * f.knob["legs"]

    # --- the dancer ---------------------------------------------------------------------------
    headspin = fast and (s.scene // 2 + s.drops) % 2 == 0
    level = alive * ((0.8 + 0.2 * st["kick"]) if going else 0.3) * (0.72 + 0.28 * storm) * (1 - 0.6 * close)
    if headspin:
        cloth, stripe, blur = legs(st["flat"], st["turn"] / 2, wide * 1.35, st["way"])
        # flat blades with a tilt that rocks, and a narrow pair below: the arms holding him up
        tilt = 0.28 * np.sin(2 * np.pi * (st["flat"] - st["turn"] / 2))
        high = np.clip((st["y"] - 0.05 - tilt) * 14, 0, 1)
        arm, cuff, haze = legs(st["flat"], -st["turn"] / 2 + 0.25, wide, -st["way"])
        low = np.clip((-0.25 - st["y"] + tilt) * 14, 0, 1)
        rgb += dress(cloth * high, stripe * high, blur * high, c["cobalt"], c["white"], 0.22, False) * level
        rgb += dress(arm * low, cuff * low, haze * low, c["metro"], c["white"], 0.15, False) * (0.85 * level)
        body = np.maximum(cloth * high, arm * low)
    else:
        # the first dancer has the front. The second, in the loud parts, has the back and the sides
        body = np.zeros(f.cube.n, np.float32)
        pair = fast or drive > 0.5 and s.opened >= 32
        for part in ("near", "far"):
            i, other = st[part], pair and part == "far"
            turn, way = (0.25 - st["turn"], -st["way"]) if other else (st["turn"], st["way"])
            cloth, stripe, blur = legs(st["wheel"][i], turn, wide, way)
            lit = dress(cloth, stripe, blur, c["metro" if other else "cobalt"], c["white"], 0.24, st["foot"][i])
            shade = np.maximum(st["depth"][i], 0.8) if fast else st["depth"][i]
            rgb[i] += lit * (shade * level)[:, None]
            body[i] = cloth

    # --- the metro: bass on the platform, windows going by -------------------------------------
    clear = 1 - 0.9 * body
    if going:
        reach = np.clip((0.12 + 0.75 * ear.rumble - st["middle"]) * 12, 0, 1) * st["floor"]
        rgb += c["metro"] * (reach * clear * alive * 0.75 * (1 - storm) * (1 - 0.7 * close) * f.knob["train"])[:, None]
    train = max(storm * fast, 0.75 * drive * (s.opened >= 16 or s.drops > 0)) * (1 - close)
    if train > 0.02 and going:
        up = (st["lap"] - st["ride"]) * 2 % 1.0
        down = (st["lap"] + st["ride"]) * 2 % 1.0
        window = np.where(st["top"], up, down)
        pane = np.clip((0.18 - np.abs(window - 0.5)) * 25, 0, 1) * (st["top"] | st["floor"] & fast)
        rgb += c["metro"] * (pane * clear * train * alive * (0.45 + 0.45 * st["clap"]) * f.knob["train"])[:, None]
    # the clap runs in from the ends of the posts, white
    if st["clap"] > 0.03 and going:
        ends = np.clip((np.abs(st["y"]) - 1 + 0.45 * st["clap"]) * 14, 0, 1)[st["sign"]]
        rgb[st["sign"]] += c["white"] * (ends * st["clap"] * clear[st["sign"]] * alive * drive * 0.7 * (1 - close))[:, None]

    # --- the pause sign ------------------------------------------------------------------------
    red = max(st["red"], 0.75 + 0.2 * np.sin(np.pi * f.t) if not going else 0.0, 0.3 * close)
    if red > 0.02:
        rgb *= (1 - 0.65 * min(1.0, st["red"]))
        rgb[st["sign"]] *= 1 - min(1.0, 1.3 * red)
        rgb[st["sign"]] += c["pause"] * (red * max(alive, 0.25 if f.energy > 0.01 else 0.0))
    rgb *= s.light

    # --- the tune: a cursor on the display -------------------------------------------------------
    if h.note:
        st["notes"] = st["notes"][-2:] + [[0.0, -0.8 + 1.6 * float(np.clip(h.pitch, 0, 1))]]
    for one in st["notes"]:
        one[0] += 0.0 if h.on and one is st["notes"][-1] else beats
        glow = np.exp(-one[0] / 0.6)
        if glow > 0.04:
            cell = np.clip((0.17 - np.abs(st["x"][st["line"]] - one[1])) * 30, 0, 1)
            rgb[st["line"]] *= (1 - 0.9 * cell * glow)[:, None]
            rgb[st["line"]] += c["mint"] * (cell * glow * alive * s.hero_light * (1 - 0.6 * close))[:, None]
    f.light("pause", c["pause"], 0.3 + 0.7 * min(1.0, red))
