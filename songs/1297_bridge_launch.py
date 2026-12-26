"""A field bridge pushed out over nothing. The front left post is the bank. Olive criss-cross bays
roll out from it along the front, one hard shove a bar, with the nose dipping over a black gap and
hazard stripes waiting on the far post. Kicks hammer the bank, snares drive white pins into the
corners. The drop is the nose slamming onto the far side: then heavy white axles thunder across,
the steel round each one bending from olive to amber. Later the axles meet head-on, one chord each
way, climb the frame step by step, and make alternate bays buckle. After a breakdown the next
bridge comes from the other bank. Each note of the lead bolts one bright panel on, a step further."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Step By Step - IMANU / Signal Remix", "artist": "DROELOE/IMANU", "bpm": 169.88, "seconds": 252}
SWATCHES = {"olive": "#7d9410", "stress": "#ff7a00", "axle": "#f2f5ff", "signal": "#ffc400"}
KNOBS = {"weight": Knob(1.0, 0.5, 1.5), "steel": Knob(1.0, 0.3, 1.5)}
PADS = {"shove": Pad("fire", "olive"), "axle": Pad("fire", "axle")}


def setup(cube):
    g = Place(cube)

    def span_from(x):
        """Along the road: 0 to 2 across the front from the bank, the sides before and after it."""
        side = np.abs(x) > np.abs(g.z)
        road = np.where(g.z > 0, 1 + x, np.where(x > 0, 5 - x, -3 - x))
        return np.where(side, np.where(x > 0, 3 - g.z, g.z - 1), road).astype(np.float32)

    front = g.z > 0.8
    return {
        "hero": Hero("lead", 330, 1300), "score": Score(), "at": g,
        "road": (span_from(g.x), span_from(-g.x)),
        "face": np.where(front, 1.0, np.where(g.z < -0.8, 0.35, 0.5)).astype(np.float32),
        "ends": [np.flatnonzero(front & (g.x < -0.8)), np.flatnonzero(front & (g.x > 0.8))],
        "pins": np.flatnonzero(g.corner & (g.z > 0)), "front": np.flatnonzero(front),
        "bank": 0, "nose": 0.45, "goal": 0.45, "dip": 0.0, "roll": 0.0, "kick": 0.0, "snap": 0.0, "stripe": 0.0,
        "fire": 0.0, "was": False, "land": 9.0, "step": 0, "height": 0.0, "odd": 0, "panels": [], "n": 0, "push": 0.0,
    }


def render(f, rgb):
    v, c, dt = f.state, f.colour, f.dt
    h, g = v["hero"], v["at"]
    s = v["score"].follow(f, h)
    ear, face = s.ear, v["face"]
    if f.discontinuity:
        v["panels"], v["land"], v["fire"], v["was"] = [], 9.0, 0.0, False
        v["nose"] = v["goal"] = 0.45
    beats, alive = dt / s.span, min(1.0, 3 * f.energy)
    raging = s.storm > (0.3 if v["was"] else 0.45)
    if v["was"] and not raging:   # the next bridge starts from the other bank
        v["bank"] ^= 1
        v["nose"] = v["goal"] = 0.45
    v["was"] = raging
    v["fire"] += (raging - v["fire"]) * (1 - np.exp(-beats / (0.1 if raging else 1.0)))
    fire, cool = v["fire"], 1 - v["fire"]
    road = v["road"][v["bank"]]
    bank, far = v["ends"][v["bank"]], v["ends"][1 - v["bank"]]
    build = ear.lift * (not raging)
    shoved = False
    if ear.beat:
        v["step"] += 1
        v["stripe"] += 0.5
        if v["step"] % 4 == 0:
            v["push"], shoved = 1.0, True
    if f.pad["shove"].pressed:
        v["push"], shoved = 1.0, True
    if ear.kick:
        v["kick"], v["odd"] = 1.0, v["odd"] ^ 1
    if ear.snap and v["snap"] < 0.35:
        v["snap"] = 1.0
    v["kick"] *= np.exp(-beats / 0.6)
    v["snap"] *= np.exp(-beats / 0.5)
    v["push"] *= np.exp(-beats / 0.7)
    kick, snap = v["kick"], v["snap"]
    v["land"] += beats
    if s.drop or f.pad["axle"].pressed:
        v["land"], v["roll"], v["panels"] = 0.0, 0.0, []

    # The nose creeps out, a shove at a time, and never quite gets there before the drop
    if not raging:
        if shoved:
            v["goal"] += (1.75 - v["goal"]) * 0.12
        v["goal"] = min(1.8, v["goal"] + beats * 0.012 * (s.drive < 0.4))
    else:
        v["goal"] = 6.0
    v["nose"] += (v["goal"] - v["nose"]) * (1 - np.exp(-beats / 0.35))
    sag = 0.10 + 0.16 * v["push"] + 0.06 * np.sin(np.pi * v["dip"] / 4)
    v["dip"] += beats

    # --- the steel: criss-crossed bays that travel with the nose -----------------------------------
    order = (0, 1, 2, 3) if s.drops < 2 else (2, 1, 3, 0)
    scene = order[s.scene % 4] if raging else -1
    at = road - (v["nose"] if not raging else 0.25 * v["roll"]) - sag * g.y * cool
    thick = (0.085 + 0.035 * cool + 0.035 * ear.rumble + 0.03 * kick * s.drive) * (1 - 0.45 * build)
    one = np.abs((1.5 * at + 0.75 * g.y) % 1.0 - 0.5)
    two = np.abs((1.5 * at - 0.75 * g.y) % 1.0 - 0.5)
    brace = np.clip((thick - np.minimum(one, two)) * 30, 0, 1)
    if cool > 0.02:
        out = np.clip(-at * 16, 0, 1)
        lip = np.clip(-at * 16, 0, 1) * np.clip((at + 0.16 + 0.12 * v["push"]) * 16, 0, 1)
        power = cool * alive * face * (0.55 + 0.45 * max(kick * s.drive, v["push"])) * (1 - 0.5 * build) * f.knob["steel"]
        rgb += c["olive"] * (brace * out * power)[:, None]
        rgb += c["stress"] * (lip * face * cool * alive * (0.45 + 0.55 * v["push"]))[:, None]
        # kicks hammer the bank from the ground up
        hit = np.clip((-1 + 2.1 * kick - g.y[bank]) * 12, 0, 1) * kick
        rgb[bank] += c["olive"] * (hit * 1.2 * s.drive * cool * (1 - 0.6 * build))[:, None]
        # hazard stripes on the side it's trying to reach
        bars = ((g.y[far] * 2.5 - v["stripe"]) % 1.0 < 0.42) * (0.3 + 0.5 * snap * s.drive + 0.3 * build)
        rgb[far] += c["stress"] * (bars * cool * alive * (1 - 0.4 * build))[:, None]
        pins = v["pins"]
        rgb[pins] += c["axle"] * (snap * s.drive * cool * 0.8 * (1 - 0.6 * build))
    # --- traffic ----------------------------------------------------------------------------------------
    if fire > 0.02:
        v["roll"] += beats * (0.55 + 0.75 * kick)
        roll, size = v["roll"], f.knob["weight"]
        wide = (0.17 + 0.07 * kick) * size
        if scene == 2:   # step by step up the frame, down with a crash on the bar
            want = -1 + 2 * (v["step"] % 4) / 3
            v["height"] += (want - v["height"]) * (1 - np.exp(-beats / 0.12))
            gap = np.abs(g.y - v["height"])
            load = np.clip((wide + 0.03 - gap) * 18, 0, 1)
            gap = np.minimum(gap, np.abs(g.y + v["height"]) + 0.12)
        elif scene == 3:   # alternate bays buckle
            bay = np.floor(road * 1.5 + 0.25) % 2 == v["odd"]
            load = np.clip((0.33 - np.abs((road * 1.5 + 0.25) % 1.0 - 0.5)) * 14, 0, 1) * bay * (0.2 + 0.8 * kick)
            gap = np.where(bay, 0.15, 0.8)
        else:
            way = np.where(g.y > 0, -1.0, 1.0) if scene == 1 else 1.0
            gap = np.abs((way * road - roll + 1) % 2.0 - 1)
            load = np.clip((wide - gap) * 18, 0, 1)
        near = np.clip(1.25 - 1.7 * gap, 0, 1)   # how much the steel here is bearing
        power = fire * face * (0.7 + 0.3 * s.storm)
        steel = brace * power * f.knob["steel"] * (0.35 + 0.65 * near)
        rgb += (c["olive"] + (c["stress"] - c["olive"]) * near[:, None]) * (steel * (1 - load))[:, None]
        rgb += c["axle"] * (load * power)[:, None]
        # the snare throws the panels up: a flat amber deck across the middle of the posts
        deck = np.clip((0.34 * snap - np.abs(g.y)) * 18, 0, 1) * snap
        rgb += c["stress"] * (deck * power * (1 - load))[:, None]
    # The nose lands: the far post slams white and the shock runs back along the bridge
    land = v["land"]
    if land < 2.5:
        fade = np.clip((2.5 - land) / 1.5, 0, 1)
        shock = np.clip((0.3 - np.abs(np.abs(road - 2) - 1.5 * land)) * 14, 0, 1)
        rgb *= 1 - 0.7 * fade
        rgb += c["axle"] * (shock * fade * np.maximum(face, 0.7))[:, None]
        rgb += c["stress"] * (brace * (np.abs(road - 2) < 1.5 * land) * fade * face)[:, None]
        rgb[far] += c["axle"] * np.clip(1.6 - land, 0, 1)
    rgb *= s.light

    # --- the hero: each note bolts on a panel, a step further along the front -----------------------------
    if h.note and alive > 0.3:
        v["n"] += 1
        k = v["n"] % 8
        x = (-1 + k * 0.5 if k < 5 else 3 - k * 0.5) * (-1 if v["bank"] else 1)
        v["panels"] = v["panels"][-3:] + [[0.0, x, 1 if v["n"] % 2 else -1, h.pitch]]
    idx = v["front"]
    x, y = g.x[idx], g.y[idx]
    for i, p in enumerate(v["panels"]):
        if not (h.on and i == len(v["panels"]) - 1):
            p[0] += beats
        glow = np.exp(-p[0] / 0.8) * alive * s.hero_light
        if glow < 0.05:
            continue
        tall = 0.45 + 0.35 * p[3]   # high notes make taller panels on the posts
        cell = (np.abs(x - p[1]) < 0.21) & (np.abs(y - p[2]) < tall)
        rgb[idx] *= (1 - 0.95 * glow * cell)[:, None]
        rgb[idx] += (c["signal"] + (1 - c["signal"]) * 0.35 * (p[0] < 0.15)) * (glow * cell)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
