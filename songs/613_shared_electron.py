"""Two atoms, mint and coral, on opposite posts of the cube. Each has six places for an electron and one is
always empty. A single white dot is all there is to go round: on every note it's passed politely over the
corner between them, and whoever has it glows while the other waits in the dark. At the drop they stop giving
it back. The dot whips a figure of eight round both, with the post between them as the waist, leaving a tail
that is mint on one side and coral on the other, while their shells swell on the kick until they touch.
"""
import numpy as np

from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "2U", "artist": "Bad Computer", "bpm": 128.0, "seconds": 209}
SWATCHES = {"mint": "#19ff9c", "coral": "#ff3b30", "dot": "#ffffff"}
# Atom A sits on post 4-6 and B on post 1-3. A figure of eight round both needs a shared post: 7-5 or 2-0.
EIGHTS = ((4, 6, 7, 5, 1, 3, 7, 5), (6, 4, 0, 2, 3, 1, 0, 2))
MEET = (7, 0, 5, 2)  # the corners halfway between the two


def setup(cube):
    p = cube.xyz.astype(np.float32)
    a, b = np.array([1.3, 0, -1.3], np.float32), np.array([-1.3, 0, 1.3], np.float32)
    near = np.linalg.norm(p - a, axis=1), np.linalg.norm(p - b, axis=1)
    mine = (near[0] < near[1]), (near[1] < near[0])
    side = np.clip(0.5 + 6 * (near[0] - near[1]) / 2.6, 0, 1).astype(np.float32)  # 0 at A, 1 at B
    eights = [[cube.route(w[i], w[(i + 1) % 8]) for i in range(8)] for w in EIGHTS]
    hops = []
    for m in MEET:  # half an edge from A's empty place to the corner, half an edge on to B's
        one, two = m ^ 4 if (m ^ 4) in (4, 6) else m ^ 1, m ^ 4 if (m ^ 4) in (1, 3) else m ^ 1
        hops.append((cube.route(one, m), cube.route(m, two)))
    # An electron place is on each edge that starts at an end of the atom's post
    rails = []
    for ends in ((4, 6), (1, 3)):
        rails.append([(e ^ d, np.setdiff1d(cube.route(e, e ^ d)[0], cube.corner[e])) for e in ends for d in (4, 1)])
    on_post = [np.flatnonzero((np.abs(p[:, 0] - c[0]) < 0.4) & (np.abs(p[:, 2] - c[2]) < 0.4)) for c in (a, b)]
    return {"hero": Hero("voice", 330, 1000), "score": Score(), "near": near, "mine": mine, "side": side,
            "eights": eights, "hops": hops, "rails": rails, "post": on_post, "y": p[:, 1],
            "has": 0.0, "goal": 0, "hop": 0, "wait": 0.0, "run": 0.0, "whip": 0.0, "shells": [],
            "full": 0.0, "burst": 0.0, "touch": 0.0, "breath": 0.0, "pop": np.zeros(2)}


def render(f, rgb):
    v, c, h = f.state, f.colour, f.state["hero"]
    s = v["score"].follow(f, h)
    ear, b = s.ear, f.dt / s.span
    if f.discontinuity:
        v["shells"].clear()
        v.update(full=0.0, burst=0.0, wait=0.0)
    alive = min(1.0, 4 * f.energy)
    two = c["mint"], c["coral"]
    if s.drop:
        v["burst"], v["full"], v["run"] = 1.0, 1.0, 3.0 if s.drops < 2 else 5.5
        v["shells"] = [[0.0, 1.6]]
    goal = s.storm * (s.drive > 0.4 or s.since < 16)
    v["full"] += (goal - v["full"]) * (1 - np.exp(-b / (0.5 if goal > v["full"] else 1.5)))
    v["burst"] *= np.exp(-b / 1.5)
    v["touch"] *= np.exp(-b / 0.35)
    v["pop"] *= np.exp(-b / 0.6)
    v["wait"] += b
    v["breath"] = (v["breath"] + b / 8) % 1.0
    sharing = float(np.clip(2 * v["full"] - 0.6, 0, 1))
    beat = 1.0 if ear.beat else 0.0

    # --- passing it: on a note, or after two bars if nobody sings ---------------------------------
    calm = s.drive < 0.4
    if (h.note and v["wait"] > 0.9) or v["wait"] > (8 if calm else 2) and ear.beat:
        v["goal"], v["wait"] = 1 - v["goal"], 0.0
        v["hop"] += 1
    step = b / 0.7
    before = v["has"]
    v["has"] += float(np.clip(v["goal"] - v["has"], -step, step))
    if before != v["has"] and v["has"] in (0.0, 1.0):
        v["pop"][int(v["has"])] = 1.0
    own = np.array([1 - v["has"], v["has"]])
    meet = v["hop"] // 8 % 4  # after eight hops they use another corner

    # --- the two atoms ------------------------------------------------------------------------------
    y, sway = v["y"], 0.10 * np.sin(2 * np.pi * v["breath"])
    for k in (0, 1):
        idx, tint = v["post"][k], two[k]
        glow = alive * (0.22 + 0.55 * own[k] + 0.6 * v["pop"][k])
        glow = glow + (alive * (0.75 + 0.35 * ear.thump) - glow) * sharing
        # The nucleus: a stack of protons, packed tighter by the kick
        gap = 0.21 + 0.03 * (1 - ear.thump) * s.drive + 0.05 * v["burst"]
        at = y[idx] / gap
        ball = (np.abs(at - np.round(at)) < 0.33) & (np.abs(np.round(at)) <= 1)
        rgb[idx] += tint * (ball * glow)[:, None]
        # Its electrons, one place short
        low = 1.80 + 0.12 * h.level * own[k] + sway * (1 - 2 * k)
        taken = own[k] > 0.5
        for far, rail in v["rails"][k]:
            if far == MEET[meet] and not sharing:
                continue
            e = np.abs(v["near"][k][rail] - low) < 0.085
            rgb[rail] += tint * (e * (1 - sharing) * alive * (0.95 if taken else 0.30))[:, None]
        e = np.abs(np.abs(y[idx]) - 0.85 - 0.4 * sway) < 0.05
        rgb[idx] += tint * (e * (1 - sharing) * alive * (0.95 if taken else 0.30))[:, None]

    # --- shells: out from both on the kick, and they meet in the middle ---------------------------------
    if beat and (sharing > 0.5 and (ear.beats % 2 == 0) or s.drive > 0.5 and ear.beats % 4 == 0):
        v["shells"] = v["shells"][-1:] + [[0.0, 0.9 if sharing > 0.5 else 0.45]]
    for one in v["shells"]:
        was = one[0]
        one[0] += b * 1.75
        r = 0.35 + one[0]
        if was + 0.35 < 2.6 <= r:
            v["touch"] = one[1]
        width = 0.07 + 0.10 * v["burst"]
        for k in (0, 1):
            skin = (np.abs(v["near"][k] - r) < width) & v["mine"][k]
            rgb += two[k] * (skin * one[1] * min(1.0, max(0.0, 3.4 - one[0])))[:, None]
    v["shells"] = [one for one in v["shells"] if one[0] < 2.5]
    if v["touch"] > 0.03:  # the bond: the middle of both waists, where the shells touch
        bond = (np.abs(v["near"][0] - v["near"][1]) < 0.16) & (np.abs(y) < 0.75)
        rgb += c["dot"] * (bond * v["touch"])[:, None]
    rgb *= s.light

    # --- the dot ------------------------------------------------------------------------------------------
    show = alive * s.hero_light
    if sharing < 1:
        out, back = v["hops"][meet]
        t = v["has"]
        t = t * t * (3 - 2 * t)
        place, size = 0.5 + t, 0.05 + 0.035 * h.level + 0.03 * max(v["pop"])
        trail = 0.55 * abs(v["goal"] - v["has"]) ** 0.5
        way = 1 if v["goal"] else -1
        for leg, (idx, along) in enumerate((out, back)):
            behind = (place - along - leg) * way
            core = np.abs(behind) < size
            tail = np.clip(1 - behind / max(trail, 0.01), 0, 1) * (behind > 0) * 0.6
            rgb[idx] = np.maximum(rgb[idx] * (1 - core[:, None]), c["dot"] * (np.maximum(core, tail) * show * (1 - sharing))[:, None])
    v["whip"] = 1.0 if h.note else v["whip"] * np.exp(-b / 0.5)
    v["run"] = (v["run"] + b * (1.15 + 1.6 * v["whip"])) % 8.0
    if sharing > 0:
        part = (s.scene + (s.drops > 1)) % 3
        # One dot, then one round each waist, then a pair chasing on the same eight
        dots = ([(0, 0.0)], [(0, 0.0), (1, 4.0)], [(1, 0.0), (1, 4.0)])[part]
        length = (2.6 if part == 0 else 1.5) * (0.65 + 0.35 * h.shine) + 1.5 * v["burst"]
        for which, off in dots:
            head = (v["run"] + off) % 8.0
            for i, (idx, along) in enumerate(v["eights"][which]):
                behind = (head - i - along) % 8.0
                if behind.min() > length and behind.max() < 7.9:
                    continue
                tail = np.clip(1 - behind / length, 0, 1)
                core = (behind < 0.16) | (behind > 7.93)
                mix = v["side"][idx][:, None]
                hue = two[0] * (1 - mix) + two[1] * mix + c["dot"] * (2 * mix * (1 - mix))
                rgb[idx] = np.maximum(rgb[idx], hue * ((tail > 0) * (0.18 + 0.95 * tail ** 1.5) * show * sharing)[:, None])
                rgb[idx] = np.maximum(rgb[idx], c["dot"] * (core * show * sharing * 1.3)[:, None])
