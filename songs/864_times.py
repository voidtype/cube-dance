"""The three Fates at work. The first twists a silver thread up one post, the second measures it out
along the floor in even gold ticks, the third waits in a top corner with red shears. In the
breakdown the thread hangs slack round the whole frame and each sung note runs along it as a swelling.
Then the shears, two flat blades hinged in the middle of the cube, close. The drop snips: the ends whip
back round the frame from the cut and leave it dark, and a brighter gold thread is already running, its
lengths paid out by the bass and cut on every snare. After the second drop two threads run opposite
ways and the shears lie on their side, so they cut the posts instead.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Times - Document One Remix", "artist": "Baskerville, Document One", "bpm": 174, "seconds": 275}
SWATCHES = {"silver": "#a9c4ff", "gold": "#ffae1e", "blood": "#ff0f1e", "white": "#fff6e4", "dusk": "#28348f"}
KNOBS = {"thread": Knob(1.0, 0, 1.5), "shears": Knob(1.0, 0, 1.5)}
PADS = {"snip": Pad("fire", "blood")}
LOOP = (0, 2, 6, 4, 5, 7, 3, 1)  # once through every corner and all four posts
FLOOR = (0, 4, 5, 1)


def setup(cube):
    p = cube.xyz.astype(np.float32)
    axis = np.abs(p).argmin(axis=1)
    off = p - np.sign(p) * 1.15
    two = np.array([[1, 2], [2, 0], [0, 1]])[axis]
    each = np.arange(cube.n)
    wound = np.arctan2(off[each, two[:, 1]], off[each, two[:, 0]]) / TAU
    along = np.full(cube.n, -9.0, np.float32)
    for i, a in enumerate(LOOP):
        idx, gone = cube.route(a, LOOP[(i + 1) % 8])
        along[idx] = i + gone
    floor = np.full(cube.n, -9.0, np.float32)
    for i, a in enumerate(FLOOR):
        idx, gone = cube.route(a, FLOOR[(i + 1) % 4])
        floor[idx] = i + gone
    corner = cube.corner_xyz[3]
    blade = np.linalg.norm(p - corner, axis=1) / 2.6
    top = (p[:, 1] > 0.9) & ((p[:, 0] < -0.9) | (p[:, 2] > 0.9))
    return {"lead": Hero("lead", 300, 1100), "bass": Hero("bass"), "score": Score(), "at": Place(cube), "p": p,
            "wound": wound.astype(np.float32), "along": along, "on": along > -1, "floor": floor, "ground": floor > -1,
            "blade": blade, "top": top, "spin": 0.0, "run": 0.0, "pay": 0.3, "tick": 0, "shut": 0.0, "swells": [],
            "snip": 9.0, "drawn": 0.0}


def shears(p, open_, way):
    """Two flat blades crossed in the middle of the cube. Gives metres to the nearer blade."""
    a, b = ((p[:, 0], p[:, 1]), (p[:, 1], p[:, 2]), (p[:, 1], p[:, 0]), (p[:, 2], p[:, 1]))[way]
    c, d = np.cos(open_), np.sin(open_)
    return np.minimum(np.abs(a * c - b * d), np.abs(a * c + b * d))


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    lead, bass, g, U = st["lead"], st["bass"], st["at"], st["along"]
    s = st["score"].follow(f, lead)
    bass.hear(f.audio, s.ear, f.dt, s.span)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["swells"], st["snip"], st["drawn"] = [], 9.0, 0.0
    storm = s.storm if s.drops else 0.0
    quiet = 1 - storm
    second = s.drops > 1 and s.drops % 2 == 0
    st["spin"] += beats * (0.25 + 0.5 * storm)
    st["run"] += beats * (0.30 + 0.30 * bass.level * storm) * (-1 if f.reverse else 1)
    st["snip"] += beats
    if s.drop or f.pad["snip"].pressed:
        st["snip"] = 0.0
    if ear.beat:
        st["tick"] += 1
    st["shut"] = 1.0 if ear.snap else st["shut"] * np.exp(-beats / 0.55)
    act = s.opened // 32 if not s.drops else 3
    rope = ((st["wound"] + U * 5 - st["spin"]) % 1.0 < 0.42) & st["on"]

    # --- the three, at their places
    if quiet > 0.02:
        # the spinner: the thread climbs her post behind a white spindle, then she starts again
        st["drawn"] = (st["drawn"] + beats / 16) % 1.15
        up = np.where((U >= 4) & (U < 5), U - 4, 9.0)
        mine = rope & (up < st["drawn"])
        rgb += c["silver"] * (mine * (0.55 + 0.45 * ear.thump) * quiet)[:, None]
        rgb += c["white"] * ((np.abs(up - st["drawn"]) < 0.07) * quiet)[:, None]
        # the measurer: eight even ticks to a side, one more on each beat
        if act >= 1 or s.drive < 0.4:
            place = st["floor"] * 8
            mark = st["ground"] & (place % 1.0 < 0.42)
            cell, now = np.floor(place), st["tick"] % 32
            lit = 0.20 * (cell < now) + 1.0 * (cell == now) * (0.4 + 0.6 * ear.thump)
            rgb += c["gold"] * (mark * lit * quiet)[:, None]
        # the one who waits: two short blades hinged in a top corner
        if act >= 2 or s.drive < 0.4:
            reach = 0.17 + 0.16 * st["shut"] + 0.35 * ear.lift
            rgb += c["blood"] * ((st["top"] & (st["blade"] < reach)) * (0.35 + 0.5 * st["shut"]) * quiet)[:, None]

    # --- the new thread
    since = st["snip"]
    if storm > 0.02:
        goal = 0.16 + 0.62 * bass.level
        st["pay"] += (goal - st["pay"]) * (1 - np.exp(-f.dt / 0.06))
        length = (U * 0.5 - st["run"]) % 1.0
        gold = rope & (length < st["pay"])
        tip = st["on"] & (np.abs(length - st["pay"]) < 0.035)
        both = second or s.scene % 4 == 3
        if s.scene % 4 == 1:  # measured: only even pieces of it are let through
            gold = gold & ((U * 4 - 0.5 * st["tick"]) % 1.0 < 0.5)
        show = storm * np.clip((since - 0.7) * 2, 0, 1) * k["thread"]
        rgb += c["gold"] * (gold * show * (0.55 + 0.45 * bass.level))[:, None]
        rgb += c["white"] * (tip * show * 0.9)[:, None]
        if both:
            back = (-U * 0.5 - st["run"] * 0.8) % 1.0
            twist = ((st["wound"] - U * 5 + st["spin"]) % 1.0 < 0.42) & st["on"]
            rgb += c["silver"] * ((twist & (back < 0.7 * st["pay"])) * show * 0.8)[:, None]

    # --- the shears: they shut on every snare, and once for all before a drop
    way = ((3, 1, 3, 1) if second else (0, 2, 0, 2))[s.scene % 4]
    waiting = s.calm > 8 and s.togo < 16 and s.since > 4
    if waiting or storm > 0.3 and since > 0.5:
        open_ = 0.04 + 0.62 * (np.clip(s.togo / 16, 0, 1) if waiting else 1 - st["shut"])
        d = shears(st["p"], open_, way)
        if not waiting:
            rgb *= (d > 0.27)[:, None]  # the thread is cut where they pass
        edge = d < 0.13
        power = (0.35 + 0.65 * (1 - s.togo / 16)) * s.hero_light if waiting else storm * (0.35 + 0.65 * st["shut"])
        blades = c["blood"] * (edge * power * k["shears"])[:, None]
    else:
        blades = 0.0

    # --- slack in the breakdown: one thread round everything, and the voice runs along it
    if lead.note and s.drive < 0.6:
        st["swells"] = st["swells"][-3:] + [[(0.5 + 7 * lead.pitch) % 8, 0.0]]
    rgb *= s.light
    hang = (1 - s.drive) * quiet
    if hang > 0.05 or st["swells"]:
        glow = np.zeros(f.cube.n, np.float32)
        for one in st["swells"]:
            one[1] += beats
            far = np.abs((U - one[0] + 4) % 8 - 4)
            glow += (np.abs(far - one[1] * 0.45) < 0.17) * np.exp(-one[1] / 2.4)
        st["swells"] = [one for one in st["swells"] if one[1] < 7]
        thin = rope * (0.20 + 0.25 * lead.level) * hang
        rgb += c["dusk"] * (thin * 2.2 * s.hero_light)[:, None]
        rgb += c["silver"] * (np.minimum(glow, 1) * st["on"] * hang * s.hero_light)[:, None]

    # --- the snip: the ends whip back from the cut
    if since < 2.2:
        far = np.abs((U - 1.5 + 4) % 8 - 4)
        end = 4.3 * (since / 1.7) ** 0.7
        rgb += c["silver"] * (rope & (far > end))[:, None]
        rgb += c["white"] * (st["on"] & (far > end - 0.05) & (far < end + 0.22))[:, None]
        rgb += c["blood"] * ((shears(st["p"], 0.02, 0) < 0.16) * np.exp(-since / 0.5))[:, None]
    rgb += blades
    np.clip(rgb, 0, 1, out=rgb)
    f.light("snip", c["blood"], 0.2 + 0.8 * st["shut"])
