"""A robot angel stands in one corner post of the cube. That post is its spine, and two steel wings
hinge on it: every feather is a flat blade, lit only where it cuts the frame, mirrored left and right.

Four ideas. The SPINE: a single lit edge, all there is at the start, hit by the kick. The FEATHERS:
eight mirrored blades that fan down from folded to fully spread, and beat with the snare. The BLADE is
the hero: each growl of the bass draws one white feather out of the wing, serrated while it growls.
The HALO: a cold violet ring, only ever seen where it cuts the frame.
Intro: the spine draws itself, then single feathers are tried, one pair a beat. Breakdown: the wings
fold, the halo hangs tilted and loose feathers fall. Before a drop the spine shrinks to one point.
First drop: both wings slam open as slatted white steel, then flap, scissor, give way to a toothed halo
run through by a sword (white where the two solids meet), and turn as a three-bladed propeller.
Second drop: a fallen twin rises in red from the opposite post and the pairs cross blades. Third: the
cube is split, one white wing against one red, then a red halo on the sword, then two propellers.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, donut, slab, turned

API = 1
SONG = {"title": "Angel Blade", "artist": "Sleepnet", "bpm": 171.89, "seconds": 209}
SWATCHES = {"steel": "#d4ebff", "violet": "#6a24ff", "ice": "#3f7dff", "wound": "#ff1238"}
N = 8                                   # feathers in a wing
TOP, SWEEP = np.radians(87), np.radians(108)
SHOULDER = -0.55                        # metres, where the wings hinge on the spine


def wing(cube, sx, sz):
    """Each side of a post: which lights, how far out and how far above the shoulder."""
    x, y, z = cube.xyz.T
    out = np.hypot(x - sx * 1.3, z - sz * 1.3)
    side = (x * sx - z * sz) > 0
    ok = (out > 0.42) & (out < 3.0)      # the far post stays dark
    return [(i, out[i].astype(np.float32), (y[i] - SHOULDER).astype(np.float32))
            for i in (np.flatnonzero(ok & side), np.flatnonzero(ok & ~side))]


def setup(cube):
    x, y, z = cube.xyz.T
    spines = [np.flatnonzero(np.hypot(x - v * 1.3, z - v * 1.3) < 0.42) for v in (1, -1)]
    posts = [np.flatnonzero(np.hypot(x - a * 1.3, z - b * 1.3) < 0.42) for a, b in ((-1, 1), (1, -1), (-1, -1))]
    return {"hero": Hero("bass", 60, 260), "score": Score(), "y": y.astype(np.float32),
            "wings": [wing(cube, 1, 1), wing(cube, -1, -1)], "spines": spines, "posts": posts,
            "xyz": cube.xyz.astype(np.float32), "around": np.arctan2(z, x).astype(np.float32),
            "open": 0.0, "flap": 0.0, "kick": 0.0, "turn": 0.0, "tilt": 0.0, "saw": 0.0, "fall": 0.0,
            "try": np.zeros(N), "blades": [], "count": 0, "halo": 0.0, "beat": 0, "scissor": 0.0, "growl": 0.0}


def slats(part, lead, trail, step=SWEEP / (N - 1)):
    """A wing as steel slats, seen only between two angles: hard sides and black gaps."""
    _, out, up = part
    a = np.arctan2(up, out)
    grain = 28 * np.maximum(out, 0.5)
    gap = 0.25 * step - np.abs((a / step) % 1.0 - 0.5) * step
    return np.clip(np.minimum(np.minimum(a - lead, trail - a), gap) * grain + 0.5, 0, 1)


def cut(part, angle, half):
    """How much each light is in each blade: (blades, lights), with hard sides."""
    _, out, up = part
    a = np.asarray(angle, np.float32)[:, None]
    off = np.abs(up * np.cos(a) - out * np.sin(a))
    return np.clip((half * (0.45 + 0.4 * out) - off) * 28 + 0.5, 0, 1)   # feathers widen to the tip


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, alive = s.ear, dt / s.span, min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["blades"].clear()
        st["try"][:] = 0
    way = 0 if f.freeze else -1 if f.reverse else 1
    storm, calm = s.storm, 1 - s.drive
    raging = storm > 0.45
    order = {1: (0, 1, 2, 3), 2: (1, 0, 3, 2)}.get(s.drops, (2, 3, 0, 1))
    scene = order[s.scene % 4] if raging else -1
    twin = s.drops >= 2 and raging
    hush = 1.0 if raging else float(np.clip((s.togo - 1) / 7, 0, 1))   # 1, then 0 as a drop comes near

    if ear.beat:
        st["kick"] = 1.0
        st["beat"] += 1
        if not raging and s.drive > 0.4:       # the intro tries one feather a beat, further each act
            many = min(N, 3 + 2 * (s.opened // 32))
            st["try"][[0, 4, 2, 6, 1, 5, 3, 7][st["beat"] % 8] * many // N] = 1.0
    if ear.snap:
        st["flap"] = 1.0
    st["kick"] *= np.exp(-beats / 0.45)
    st["flap"] *= np.exp(-beats / 0.5)
    st["try"] *= np.exp(-beats / (0.8 + 0.8 * min(1.0, s.opened / 96)))

    # How far the wings are open: folded in a breakdown, bursting at the drop, beating in the storm
    goal = 0.0
    if raging:
        goal = {0: 1.0, 1: 0.27, 2: 0.2, 3: 1.0}[scene] * (1 - 0.45 * st["flap"] * (s.since > 2))
    elif s.drive > 0.4:
        goal = 1.0
    elif s.calm > 8:
        st["sway"] = st.get("sway", 0.0) + beats * 0.196
        goal = 0.30 + 0.16 * np.sin(st["sway"])
    if s.drop:
        st["open"] = 0.0
        st["blades"].clear()
    pace = 0.35 if raging and s.since < 2 else 0.14 if raging else 3.0
    st["open"] += (goal - st["open"]) * (1 - np.exp(-beats / pace))
    st["turn"] += way * beats / 4
    flip = 1.0 if st["beat"] // 2 % 2 else 0.0
    st["scissor"] += (flip - st["scissor"]) * (1 - np.exp(-beats / 0.22))

    def fan(side, w=0):
        if scene == 3:                          # a propeller: three broad blades, the twin's turn the other way
            way_round = -1 if w else 1
            return TOP - np.radians(150) * ((np.arange(3) / 3 + way_round * st["turn"] * 0.5) % 1.0)
        k = np.arange(N) / (N - 1)
        shift = 0.0
        if scene == 1:                          # one wing up while the other is down
            shift = 0.58 * (st["scissor"] if side else 1 - st["scissor"])
        return TOP - SWEEP * (shift + st["open"] * k)

    # --- the wings
    pairs = [(0, c["violet"], c["ice"])] + ([(1, c["wound"], c["wound"])] if twin else [])
    for w, root, tip in pairs:
        for side, part in enumerate(st["wings"][w]):
            idx, out = part[0], part[1]
            if scene == 2:                      # the wings are gone: only the halo and the sword
                break
            if raging:
                # the twin's feathers sit in the gaps between the angel's, or strike from the other side
                angles = fan(side if scene == 1 else side ^ w, w) - (scene != 3) * w * SWEEP * 0.5 * min(st["open"], 1.0) / (N - 1)
                lit = cut(part, angles, 0.24 if scene == 3 else 0.085 if twin else 0.125).max(axis=0) * storm * (0.75 + 0.45 * st["flap"])
                lit *= 0.9
            elif s.drive > 0.4:                 # one or two glints, never the whole wing
                lit = (cut(part, fan(side), 0.14) * np.minimum(1, 1.5 * st["try"])[:, None]).max(axis=0) * hush
            else:
                lit = cut(part, fan(side)[::2], 0.09).max(axis=0) * 0.7 * calm * (s.calm > 4)
            mix = np.clip(out / 2.6, 0, 1)[:, None]
            if w:                               # red covers blue, so crossed blades stay two colours
                rgb[idx] *= (1 - np.minimum(1, 1.5 * lit))[:, None]
            rgb[idx] += (root * (1 - mix) + tip * mix) * (lit * alive)[:, None]
            if not raging and s.drive > 0.4:    # late in a build the fresh feather is struck white at its tip
                rgb[idx] += c["steel"] * (np.clip(2 * lit - 1, 0, 1) * (out > 1.5) * min(1.0, s.opened / 96) * alive)[:, None]

    # --- the spine: draws itself out from the shoulder, and the kick runs its whole length
    for w in range(2 if twin else 1):
        i = st["spines"][w]
        away = np.abs(st["y"][i] - SHOULDER)
        rest = 0.15 + 0.65 * min(1.0, s.opened / 48)
        reach = rest + (1.8 - rest) * st["kick"] * (s.drive > 0.4)
        reach = 0.10 + (reach - 0.10) * hush
        line = np.clip((reach - away) * 14, 0, 1) * (0.35 + 0.75 * st["kick"] * s.drive)
        rgb[i] += (c["wound"] if w else c["ice"] * 0.5 + c["steel"] * 0.5) * (line * alive)[:, None]

    # --- the halo
    st["halo"] += (max(calm * (s.calm > 3), 1.0 * (scene == 2)) - st["halo"]) * (1 - np.exp(-beats / (0.5 if raging else 4)))
    if st["halo"] > 0.02:
        st["tilt"] += way * beats * (0.10 if scene == 2 else 0.05)
        st["saw"] += way * beats * (0.9 if scene == 2 else 0.05)
        lean = 0.62 if scene == 2 else 0.30
        p = turned(st["xyz"], st["tilt"] * 6.283 / 2, lean, 0, (0, 0.15 if scene == 2 else 0.95 - 0.25 * lean, 0))
        ring = np.clip((-donut(p, 1.56, 0.23 if scene == 2 else 0.17)) * 28 + 0.5, 0, 1)
        if scene == 2:                          # teeth
            ring *= 0.12 + 0.88 * (np.sin(18 * st["around"] - 6.283 * st["saw"]) > 0)
        ring *= st["halo"] * alive
        glow = (0.75 + 0.5 * st["kick"] * storm) * ring
        rgb += (c["wound"] if twin else c["violet"]) * glow[:, None]
        if scene == 2:                          # the sword: a sheet that rocks a step on each snare
            q = turned(st["xyz"], 0.785, 0, 0.75 + 0.5 * (st["scissor"] - 0.5) + st["tilt"] * 1.5, (0, -0.1, 0))
            steel = np.clip(-slab(q, 0.17) * 28 + 0.5, 0, 1) * alive * storm
            both = np.minimum(1, steel * ring * 1.5)
            rgb += c["ice"] * (steel * (1 - both) * (0.65 + 0.5 * st["flap"]))[:, None]
            rgb += c["steel"] * (1.2 * both)[:, None]

    # --- loose feathers, falling and swaying down the three empty posts
    if calm > 0.3 and not raging:
        st["fall"] += way * beats / 16
        for j, i in enumerate(st["posts"]):
            u = (st["fall"] * (1 + 0.23 * j) + 0.37 * j) % 1.0
            at = 1.35 - 2.8 * u + 0.10 * np.sin(u * 25)
            shard = np.clip((0.15 - np.abs(st["y"][i] - at)) * 20, 0, 1)
            rgb[i] += c["steel"] * (shard * 0.9 * calm * alive * min(1.0, s.calm / 4))[:, None]

    rgb *= (1 - 0.45 * h.shine * s.drive) * s.light

    # --- the drop: the wings slam open as white slats, and what trails them closes into darkness
    if s.since < 3:
        rgb *= 0.05 + 0.95 * np.clip((s.since - 1.5) / 1.0, 0, 1)
        far = np.radians(152)
        front = far * (1 - np.exp(-(s.since + 0.08) / 0.10))
        back = far * np.clip((s.since - 0.9) / 1.6, 0, 1) ** 1.5
        for w in range(2 if s.drops >= 2 else 1):
            for side, part in enumerate(st["wings"][w]):
                if s.drops >= 3 and side != 0:          # the third: half the cube white, half red
                    continue
                if w:                                   # the twin comes up from the ground
                    lit = slats(part, TOP - far + back, TOP - far + (front if s.drops >= 3 else 0.52 * front) + 0.02)
                    if s.drops == 2:
                        rgb[part[0]] *= (1 - lit)[:, None]
                else:
                    lit = slats(part, TOP - (0.52 * front if s.drops == 2 else front), TOP + 0.02 - back)
                rgb[part[0]] += (c["wound"] if w else c["steel"]) * (1.3 * lit)[:, None]
            edge = np.clip((1.9 * (1 - (s.since - 0.9) / 1.6) - np.abs(st["y"][st["spines"][w]] - SHOULDER)) * 14, 0, 1)
            rgb[st["spines"][w]] += (c["wound"] if w else c["steel"]) * edge[:, None]

    # --- the hero: each growl draws one blade. An open sound cuts high, a dark one low
    st["growl"] += way * beats * (2 + 5 * h.pitch)
    if h.note:
        st["count"] += 1
        spot = (0.62 * (1 - h.pitch) + 0.38 * (st["count"] * 0.382 % 1.0)) * 0.95
        st["blades"] = st["blades"][-2:] + [[0.0, TOP - SWEEP * (0.08 + 0.9 * spot), st["count"] % 2 if twin else 0]]
    strong = (0.25 + 0.75 * storm) if s.drops else 0.75 * s.drive * (s.togo > 1)
    for one in st["blades"]:
        newest = one is st["blades"][-1]
        one[0] += beats * (0.25 if newest and h.on else 1.0)
        glow = np.exp(-one[0] / 0.40)
        if glow < 0.03:
            continue
        reach = 0.5 + 9 * (one[0] + 0.08)        # it slides out of the spine
        for part in st["wings"][one[2]]:
            idx, out, up = part
            lit = cut(part, [one[1]], 0.20 * f.size)[0] * (out < reach)
            if newest and raging:                # a black gap around it, so the blade has its own outline
                rgb[idx] *= (1 - min(1.0, 1.4 * glow) * cut(part, [one[1]], 0.36 * f.size)[0] * (out < reach))[:, None]
            teeth = 0.45 + 0.55 * (np.sin((out + up) * 26 - 6.283 * st["growl"]) > -0.2) if newest else 1.0
            rgb[idx] += c["steel"] * (lit * teeth * glow * (0.6 + 0.6 * h.level) * strong * alive * s.hero_light)[:, None]
