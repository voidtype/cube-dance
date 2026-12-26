"""Hot-wiring a car at the kerb, with everybody in the back laughing.

Two wires come up the front posts and along the top edge, one with a cherry sleeve and one with a cream one, their bare
copper ends hanging apart in the middle. Each snare brushes them together: a spit of blue, a weak amber turn of the
starter along the bottom edge, dead again. The drop twists them tight into one striped flex that runs with the singing.
Then the front is a car: two round headlamps low on the front posts, butter yellow dials with cherry needles above them,
the engine turning over along the floor with the bass. Kicks bounce it on its springs, both sides, side to side, or one
wheel right up in the air, and on the quieter verses street lamps slide past. When the beat goes, it stalls.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Ignition - Remix", "artist": "R. Kelly", "bpm": 132.92, "seconds": 187}
SWATCHES = {"cherry": "#e0001c", "cream": "#ffdca0", "copper": "#ff6a1e", "spark": "#3c78ff", "amber": "#ff8a00",
            "butter": "#ffc83a", "lamp": "#fff4d8", "giggle": "#ff5aa0"}
KNOBS = {"springs": Knob(1.0, 0.0, 1.5), "lamps": Knob(1.0, 0.3, 1.2)}
PADS = {"spark": Pad("fire", "spark"), "stall": Pad("hold", "cherry")}


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    front = np.flatnonzero(z > 0.68)
    fx, fy = x[front], y[front]
    wire = np.where(fy > 0.68, np.abs(fx), 0.85 + np.maximum(0, 0.85 - fy))    # from the middle of the top, outwards
    wire = np.where((fy < -0.68) & (np.abs(fx) < 0.68), 9.0, wire)             # not along the floor
    posts = [np.flatnonzero((fx * d > 0.68) & (np.abs(fy) < 0.98)) for d in (-1, 1)]
    floor = np.flatnonzero((y < -0.68) & (z > -0.68))
    heads = np.flatnonzero((z < -0.68) & (y > 0.68))
    return {"hero": Hero("voice", 200, 1200), "score": Score(), "front": front, "fx": fx, "fy": fy,
            "wire": wire.astype(np.float32), "left": fx < 0, "flex": np.flatnonzero(wire < 1.02),
            "half": [np.flatnonzero(fx * d > 0.4) for d in (-1, 1)], "posts": posts, "grain": at.grain[front],
            "floor": floor, "rail": np.where(z[floor] > 0.68, x[floor], z[floor]), "face": np.flatnonzero((y < -0.68) & (z > 0.68)),
            "lean": x * 0.9 + y * 0.35 + 0.45 * (1 - z), "deep": 0.5 + 0.25 * (z + 1), "x": x, "y": y,
            "tails": [np.flatnonzero((z < -0.68) & (x * d > 0.68)) for d in (-1, 1)],
            "heads": heads, "seat": np.abs((x[heads] + 0.8) % 0.4 - 0.2) < 0.10, "which": ((x[heads] + 0.8) // 0.4).astype(int),
            "run": 0.0, "touch": 9.0, "kick": 9.0, "kicks": 0, "steady": 0.0, "crank": 0.0, "flow": 0.0,
            "gauge": 0.0, "laugh": 0.0}


def _hop(since, high):
    """Up, down, and a smaller one after it."""
    u = since / 0.95
    if u < 1:
        return high * 4 * u * (1 - u)
    u = (since - 0.95) / 0.6
    return high * 0.28 * 4 * u * (1 - u) if u < 1 else 0.0


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats, alive = s.ear, f.dt / s.span, min(1.0, 3 * f.energy)
    way = 0 if f.freeze else -1 if f.reverse else 1
    if f.discontinuity:
        st.update(run=0.0, steady=0.0, touch=9.0, kick=9.0)
    st["steady"] = st["steady"] + beats if s.drive > 0.6 else max(0.0, st["steady"] - 2 * beats)
    going = (s.drops > 0 or st["steady"] > 24) and s.calm < 8 and not f.pad["stall"].held
    st["run"] = 1.0 if s.drop else st["run"] + ((1.0 if going else 0.0) - st["run"]) * min(1.0, beats / 1.5)
    run = st["run"] if st["run"] > 0.02 else 0.0
    st["touch"] += beats
    st["kick"] += beats
    if ear.snap and st["touch"] > 0.9 or f.pad["spark"].pressed or s.drop:
        st["touch"] = 0.0
    if ear.kick and st["kick"] > 0.4:
        st["kick"] = 0.0
        st["kicks"] += 1
    st["laugh"] = 1.0 if h.note else st["laugh"] * np.exp(-beats / 0.7)
    st["flow"] += way * beats * (0.25 + 0.75 * h.level)
    st["crank"] += way * beats / 4
    st["gauge"] += (ear.rumble - st["gauge"]) * min(1.0, beats * 5)
    since = s.since if s.drops else st["steady"]
    part = int(max(0.0, since) // 32) % 4
    storm = s.storm > 0.7
    move = ("both", "sides", "hazard", "wheel")[part] if storm else ("cruise", "sides", "cruise", "wheel")[part]
    front, wire, left = st["front"], st["wire"], st["left"]
    glow = alive * s.light
    touch = np.exp(-st["touch"] / 0.35)

    # --- the car
    if run > 0:
        power = run * glow
        springs = f.knob["springs"]
        odd = st["kicks"] % 2
        if move == "both" or move == "hazard":
            up = [_hop(st["kick"], 0.62)] * 2
        elif move == "sides":
            up = [_hop(st["kick"], 1.05 if odd == k else 0.15) for k in (0, 1)]
        elif move == "wheel":                          # up on three wheels, then let it drop
            lap = since % 8
            high = 1.3 * min(1.0, lap / 2.5) ** 0.7 if lap < 6 else 1.3 * max(0.0, 1 - (lap - 6) / 0.5) ** 2 + _hop(lap - 6.5, 0.4) * (lap > 6.5)
            side = int(since // 8) % 2
            up = [high + 0.05 * ear.thump if side == k else _hop(st["kick"], 0.28) for k in (0, 1)]
        else:
            up = [_hop(st["kick"], 0.34)] * 2
        for k, d in ((0, -1), (1, 1)):
            rise = up[k] * springs
            here = st["posts"][k]
            fx, fy = st["fx"][here], st["fy"][here]
            # the dial: marks up to the level, and a needle on top
            level = -0.10 + 0.95 * st["gauge"] + rise * 0.5
            marks = ((fy - rise * 0.5) * 3.6 % 1.0 < 0.60) & (fy < level) & (fy > -0.4 + rise)
            needle = np.clip((0.085 - np.abs(fy - level - 0.10)) * 30, 0, 1)
            rgb[front[here]] += (c["butter"] * (marks * power * 0.75)[:, None] + c["cherry"] * (needle * power)[:, None])
            # the headlamp, riding on its spring
            near = st["half"][k]
            far = np.hypot(st["fx"][near] - d * 0.86, st["fy"][near] + 0.72 - rise)
            lamp = np.clip(((0.21 if move == "cruise" else 0.26) + 0.05 * ear.thump - far) * 22, 0, 1)
            if move == "hazard":
                blink = 1.0 if since % 2 < 1 else 0.25
                tint = c["amber"] * blink + c["lamp"] * 0.2
            else:
                tint = c["lamp"] * ((0.80 if move == "cruise" else 0.9) + 0.1 * ear.thump)
            near = front[near]
            rgb[near] = np.maximum(rgb[near], tint * (lamp * power * min(1.0, f.knob["lamps"]))[:, None])
            here = st["tails"][k]
            tail = np.clip((0.13 - np.abs(st["y"][here] + 0.72 - rise * 0.6)) * 22, 0, 1)
            rgb[here] += c["cherry"] * (tail * power * 0.7)[:, None]
        # the engine: two pistons on each floor edge, a quarter turn apart
        turn, here = st["crank"] * TAU, st["floor"]
        size = 0.08 + 0.14 * ear.rumble
        for k, home in ((0, -0.36), (1, 0.36)):
            slug = np.clip((size - np.abs(st["rail"] - home - 0.26 * np.sin(turn + k * TAU / 2))) * 22, 0, 1)
            rgb[here] += c["amber"] * (slug * power * (0.55 + 0.45 * ear.rumble))[:, None]
        if move == "cruise":                           # a street lamp slides by
            lamp = (since % 4) / 4 * 4.2 - 1.5
            gap = np.abs(st["lean"] - lamp)
            here = np.flatnonzero(gap < 0.20)
            rgb[here] += c["copper"] * (np.clip((0.20 - gap[here]) * 18, 0, 1) * st["deep"][here] * power * 0.8)[:, None]
        if move == "hazard":                           # indicators run outwards along the top
            u = since % 2
            on = np.clip((u * 1.3 - wire) * 14, 0, 1) * (wire < 1.05) * (u < 1)
            rgb[front] += c["amber"] * (on * power * 0.5)[:, None]
        # everybody in the back
        here = st["heads"]
        merry = st["seat"] * np.where((st["which"] + st["kicks"]) % 2 == 0, 1.0, 0.35)
        rgb[here] += c["giggle"] * (merry * power * (0.35 + 0.65 * st["laugh"]))[:, None]

    # --- the starter, weakly, after each spark
    if run < 0.9:
        turned = st["touch"]
        if turned < 1.7:
            reach = -1.0 + 0.75 * (1 + int(turned / 0.85)) + 0.35 * (turned / 0.85 % 1)
            weak = (1 - turned / 1.9) * (1 - 0.6 * (turned / 0.85 % 1))
            here = st["face"]
            on = np.clip((reach - st["x"][here]) * 16, 0, 1)
            rgb[here] += c["amber"] * (on * weak * (1 - run) * glow)[:, None]

    # --- the two wires, last because they're what it's about
    power = alive * s.hero_light
    if run < 0.98:
        tint = np.where(left[:, None], c["cherry"], c["cream"] * 0.9)
        gap = 0.10 + 0.42 * (1 - touch) + 0.05 * np.sin(st["crank"] * TAU / 2) * np.where(left, 1, -1)
        sleeve = np.clip((wire - gap - 0.26) * 22, 0, 1) * np.clip((2.05 - wire) * 14, 0, 1)
        bare = np.clip((wire - gap) * 22, 0, 1) * np.clip((gap + 0.24 - wire) * 22, 0, 1)
        rgb[front] += ((tint * (sleeve * (0.55 + 0.35 * h.level))[:, None]
                        + c["copper"] * (bare * (0.8 + 0.2 * touch))[:, None]) * (power * (1 - run)))
    if run > 0:                                        # twisted tight
        flex, here = st["flex"], front[st["flex"]]
        twist = (wire[flex] * 2.2 + st["flow"] * 0.5) % 1.0
        both = np.where(twist[:, None] < 0.5, c["cherry"], c["cream"] * 0.9)
        both = both * (twist % 0.5 < 0.34)[:, None]     # a dark gap between the turns
        rgb[here] = np.maximum(rgb[here], both * (power * run * (0.42 + 0.58 * h.level)))
    if st["touch"] < 1.6:                              # the spit of blue
        r = st["touch"] * 1.5
        spit = (np.abs(wire - r) < 0.20) * (st["grain"] < 0.55) * max(0.0, 1 - st["touch"] / 1.6)
        core = np.clip((0.10 + 0.32 * touch - wire) * 22, 0, 1) * touch
        flash = np.maximum(spit, core) * power
        rgb[front] *= (1 - 0.8 * np.minimum(1, flash))[:, None]
        rgb[front] += c["spark"] * flash[:, None] + c["lamp"] * (0.35 * core * power)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
