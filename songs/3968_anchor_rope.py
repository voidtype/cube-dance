"""Something has hold of the anchor. A ship is only a rail of tallow-yellow lamps along the top, bottle-black water laps
at the bottom, and one tarred rope runs down a front post between them. On the kick the rope pays out a yard, stops, and
goes tight as a bar, and cold green drops jump off it. The lamps lean towards it, and each clear note flares one of them.

The drop is the pull. The whole rail of lamps is dragged down the posts, a notch a beat, one side first, until it meets
the waterline, where a pale ring as wide as the floor opens, looks round and slowly blinks. The pulling is done by two arms that
shoot up the front posts and along the top until they touch, squeezing on the kick and slipping round on the snare. In every other
round the sea turns instead: the lamps ride a steep plate that wheels round the cube with the arms rising into it.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "05 Kraken", "artist": "", "bpm": 97.0, "seconds": 211}
SWATCHES = {"tallow": "#ffc64e", "flare": "#fff0c0", "tar": "#c2581a", "bottle": "#00583f",
            "cold": "#1cf08e", "eye": "#d6ffe2"}


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T.astype(np.float32)
    sx, sz = np.where(x > 0, 1, -1), np.where(z > 0, 1, -1)
    standing = np.abs(y) < 0.95
    along = np.where(np.abs(x) < np.abs(z), x, z)
    across_front = np.abs(x) < np.abs(z)
    # An arm's way: up a post, then in along the top until it meets the one from the other side
    reach = np.where(y < 0.95, y + 1.33, 2.28 + np.maximum(0, 1.35 - np.abs(along)))
    turn = np.where(standing, np.arctan2(z - 1.15 * sz, x - 1.15 * sx),
                    np.arctan2(y - 1.15, np.where(across_front, z - 1.15 * sz, x - 1.15 * sx)))
    return {"hero": Hero("lead", 260, 1200), "score": Score(fade=False), "x": x, "y": y, "z": z, "along": along,
            "standing": standing, "coil": (turn * sx + 5.0 * reach).astype(np.float32), "reach": reach.astype(np.float32),
            "arms": y > -0.93, "front": z > 0.85,
            "rope": (x > 0.9) & (z > 0.9), "twist": (np.arctan2(z - 1.15, x - 1.15) + 9.0 * y).astype(np.float32),
            "swell": np.sin(at.around * TAU * 3).astype(np.float32), "swell2": np.cos(at.around * TAU * 3).astype(np.float32),
            "rails": np.flatnonzero((z > 0.85) & (np.abs(y) > 0.93)), "face": np.flatnonzero(z > 0.85),
            "low": np.flatnonzero(y < 0.2), "lines": np.flatnonzero(standing & (z > 0.85)), "base": np.flatnonzero(y < -0.93),
            "heard": 0.0, "now": 0.0, "slow": 0.0, "peak": 1e-3,  "big": False, "slack": 9.0, "clock": 0.0, "h": 1.15, "tilt": 0.0, "way": 0.0,
            "arm": 0.0, "slip": 0.0, "slipto": 0.0, "pay": 0.0, "payto": 0.0, "kick": 0.0, "snap": 0.0, "water": -1.1,
            "drops": [], "flare": [], "open": 0.0, "look": 0.0, "steady": 0.0, "roll": 0.0, "power": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, x, y, z = st["hero"], st["x"], st["y"], st["z"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st.update(big=False, slack=9.0, clock=0.0, drops=[], flare=[], arm=0.0, h=1.15, steady=0.0)

    def ease(name, to, slow):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / slow))

    # --- is it pulling? ---
    # Measured against the loudest it has been: this song's quiet half still has a beat under it
    wave = f.audio.wave
    loud = float(np.sqrt(np.square(wave).mean())) if wave is not None and len(wave) else 0.3 * f.audio.level
    if f.discontinuity:
        st.update(now=loud, slow=loud, peak=1e-3, heard=0.0)
    st["heard"] += beats * (alive > 0.3)
    st["now"] += (loud - st["now"]) * (1 - np.exp(-beats / 0.9))
    st["slow"] += (loud - st["slow"]) * (1 - np.exp(-beats / 4.0))
    st["peak"] = max(st["slow"], st["peak"] * np.exp(-beats / 900), 1e-3)
    full = st["now"] / st["peak"]
    st["steady"] = st["steady"] + beats if full > 0.80 else 0.0
    st["slack"] = st["slack"] + beats if st["slow"] < 0.72 * st["peak"] else 0.0
    jump = st["now"] > 1.35 * st["slow"] and s.opened >= 4 and st["heard"] > 10 and full > 0.8
    if st["big"] and st["slack"] > 2 and s.since > 8:
        st["big"] = False
    if s.drop or not st["big"] and ear.beat and (jump or st["steady"] > 1 and s.opened >= 12):
        st["big"], st["clock"], st["kick"] = True, 0.0, 1.0
    big = st["big"]
    st["clock"] = st["clock"] + beats if big else 0.0
    ease("power", float(big), 0.1 if big else 1.5)
    power = st["power"]
    lap, when = int(st["clock"] // 32), st["clock"] % 32
    wheel = big and lap % 2 == 1
    st["kick"] = 1.0 if ear.beat else st["kick"] * np.exp(-beats / 0.40)
    st["snap"] = 1.0 if ear.snap else st["snap"] * np.exp(-beats / 0.30)
    kick, snap = st["kick"], st["snap"]
    if ear.snap:
        st["slipto"] += 1.4
    st["slip"] += (st["slipto"] - st["slip"]) * (1 - np.exp(-beats / 0.12)) + 0.35 * beats * power
    if ear.beat:  # a yard of rope, then tight
        st["payto"] += 2.6
        st["drops"] = st["drops"][-4:] + [0.0]
    ease("pay", st["payto"], 0.13)
    st["roll"] += beats * 0.5
    sea = np.sin(st["roll"]) * st["swell"] + np.cos(st["roll"]) * st["swell2"]

    # --- where the ship is ---
    side = 1 if lap % 4 < 2 else -1  # which side goes under first
    if not big:
        goal, lean, arm, eye = 1.15, 0.05 + 0.10 * kick, 0.0, 0.0
    elif wheel:
        goal, lean, arm, eye = 0.05, 0.85, 1.2 + 1.0 * min(1.0, when / 12), float(when > 26)
        if when > 28:
            goal, lean = 1.15, 0.1
    else:
        step = min(1.0, np.floor(when + 1) / 8)
        goal = 1.15 - 2.15 * step if when < 20 else 1.15
        lean = 0.75 * np.sin(np.pi * min(1.0, step + 0.12)) if when < 20 else 0.1
        arm = 1.1 * min(1.0, when / 4) + 3.0 * np.clip((when - 7) / 10, 0, 1)
        arm *= np.clip((32 - when) / 3, 0.3, 1)
        arm = max(arm, 4.0 - 0.45 * when)  # they shoot up, meet over the ship, and haul it down
        eye = float(7 <= when < 20) * (1.0 if not 12 <= when < 13 else 0.05)
    ease("h", goal, 0.18 if big else 1.0)
    ease("tilt", lean, 0.2)
    ease("arm", arm, 0.12 if when < 1 else 0.35)
    ease("open", eye, 0.18)
    st["way"] = st["way"] + beats * TAU / 8 if wheel else (0.0 if side > 0 else np.pi)
    deck = st["h"] - st["tilt"] * (x * np.cos(st["way"]) + z * np.sin(st["way"])) / 1.3

    # --- the water ---
    ease("water", -0.72 + 0.16 * kick if big else -1.02 + 0.06 * s.drive, 0.2)
    k = st["low"]
    level = st["water"] + (0.10 + 0.06 * power) * sea[k]
    swells = np.cos(st["along"][k] * 6.0 + 2.2 * st["roll"]) > 0.1  # swells, not a sheet
    under = np.clip((level - y[k]) * 16, 0, 1) * swells
    foam = np.clip(1.5 - np.abs(y[k] - level) / (0.05 + 0.05 * snap), 0, 1)
    rgb[k] += (c["bottle"] * (under * (0.45 + 0.35 * kick) * (0.6 + 0.4 * power) * alive)[:, None]
               + c["cold"] * (foam * (0.18 + 0.5 * snap) * alive * (0.4 + 0.6 * power))[:, None])

    # --- the ship: lamps on a plate, and the strained lines it leaves above it ---
    gap = np.abs(y - deck)
    bay = np.cos((st["along"] - 0.22 * kick * (1 - power)) * TAU / 0.66)
    lamp = np.clip((0.20 - gap) * 14, 0, 1) * np.where(st["standing"], 1.0, np.clip(bay * 4 + 0.8, 0, 1))
    glow = 0.28 + 0.44 * power + (0.16 + 0.12 * power) * kick * s.drive
    rgb += c["tallow"] * (lamp * glow * alive * np.where(st["front"], 1.0, 0.25 + 0.45 * power))[:, None]
    if power > 0.05:
        k = st["lines"]
        line = (y[k] > deck[k] + 0.20) & (np.cos(y[k] * 16 + 5 * st["slip"]) > 0.0)
        rgb[k] += c["tar"] * (line * (0.35 + 0.45 * kick) * power * alive)[:, None]

    # --- the rope, tight on the kick ---
    strand = np.cos(st["twist"] - st["pay"]) > 0.25 - 1.0 * kick * s.drive
    rope = st["rope"] & strand & (y < deck + 0.2)
    rgb += c["tar"] * (rope * (0.55 + 0.45 * kick) * alive * (1 - 0.6 * power))[:, None]
    for i, age in enumerate(st["drops"]):
        st["drops"][i] = age + beats
        if age < 1.6:  # green drops jump off it and run away along the front
            k = st["rails"]
            bead = np.clip(1.6 - np.abs(x[k] - (1.1 - 1.7 * age)) / 0.09, 0, 1)
            rgb[k] += c["cold"] * (bead * (1 - age / 1.6) * alive * (0.5 + 0.5 * s.drive))[:, None]

    # --- the eye, as wide as the floor ---
    if st["open"] > 0.03:
        ease("look", 0.85 * np.sin(st["clock"] * TAU / 8), 0.3)
        k = st["base"]
        lid = np.clip((0.21 * st["open"] - np.abs(y[k] + 1.15)) * 20, 0, 1) * alive
        pupil = st["front"][k] & (np.abs(x[k] - st["look"]) < 0.24)
        rgb[k] = rgb[k] * (1 - lid)[:, None] + c["eye"] * (lid * np.where(pupil, 0.0, 0.85))[:, None]

    # --- the arms ---
    if st["arm"] > 0.05:
        left = st["arm"] - np.where(st["front"], 0.0, 2.0) - st["reach"]
        k = np.flatnonzero((left > 0) & st["arms"])
        wave = np.cos(st["coil"][k] - st["slip"])
        flesh = np.clip((wave - 0.40 + 0.62 * kick) * 9, 0, 1) * np.clip(left[k] * 12, 0, 1)
        sucker = (wave > 0.55) & (st["reach"][k] % 0.30 < 0.10)
        skin = flesh * ~sucker * (0.42 + 0.48 * kick) * np.where(st["front"][k], 1.0, 0.6)
        rgb[k] = (rgb[k] * (1 - flesh)[:, None] + c["cold"] * (skin * alive)[:, None]
                  + c["eye"] * (flesh * sucker * (0.55 + 0.45 * snap) * alive)[:, None])

    # --- each clear note flares a lamp ---
    if h.note:
        st["flare"] = st["flare"][-2:] + [[0.0, -1.0 + 2.0 * h.pitch]]
    k = st["face"]
    near = np.clip((0.3 - gap[k]) * 12, 0, 1)
    for one in st["flare"]:
        one[0] += beats
        if one[0] < 2:
            blaze = np.clip(1.5 - np.abs(x[k] - one[1]) / 0.20, 0, 1) * near * np.exp(-one[0] / 0.5)
            rgb[k] += c["flare"] * (blaze * alive)[:, None]
