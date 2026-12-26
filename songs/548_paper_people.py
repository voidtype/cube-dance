"""A paper chain of people. One white figure, folded flat, stands on a front post: head, body, two legs. It opens
out sideways, hand to hand, until four of them hold hands all the way round the cube with dawn pink behind them.
On the drop they all jump, one a moment after the next, so a wave runs through the joined hands and the ground
glows where they land. Later small paper dancers circle at their heads and feet, pairs take turns, and the
paper itself folds and unfolds in peach and lilac.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Together", "artist": "Logistics", "bpm": 174, "seconds": 356}
SWATCHES = {"paper": "#fff1ea", "dawn": "#ff3f7d", "peach": "#ff8a4a", "lilac": "#9a5cff", "blush": "#ff9ab0"}


def setup(cube):
    g = Place(cube)
    front, back = g.z > 0.68, g.z < -0.68
    tall = np.abs(g.y) < 0.74
    pole = (np.abs(g.x) > 0.68) & (np.abs(g.z) > 0.68)  # a post with its two corners
    side = ~pole & ~front & ~back
    u = np.where(side, -g.z, g.x).astype(np.float32)  # from the front to the back on the sides
    who = (g.x > 0).astype(int) + 2 * (g.z < 0)
    # which two people hold hands along each rail
    one = np.where(side, (g.x > 0) * 1, np.where(back, 2, 0))
    two = np.where(side, (g.x > 0) * 1 + 2, np.where(back, 3, 1))
    ring = np.arctan2(g.z, g.x) / (2 * np.pi)
    weight = np.where(front, 1.0, np.where(back, 0.30, 0.5)).astype(np.float32)
    y, r = g.y.astype(np.float32), np.flatnonzero(~pole)  # the rails, and the four people
    people = [np.flatnonzero(pole & (who == i)) for i in range(4)]
    crown = np.flatnonzero(y > 0.68)
    share = (u[r] + 1) / 2
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "r": r, "y": y[r], "u": np.abs(u[r]), "share": share,
            "front": front[r], "back": back[r], "side": side[r], "one": one[r], "two": two[r],
            "leg": np.where(back[r], 2, np.where(side[r], 1, 0)), "pleat": 0.55 + 0.45 * (np.floor(share * 12) % 2 == 0),
            "top": y[r] > 0, "low": y[r] < 0, "outer": np.abs(y[r]) > 0.86, "ring": ring[r].astype(np.float32),
            "weight": weight[r], "people": [(i, y[i], np.abs(g.x[i]) > 0.86, weight[i]) for i in people],
            "crown": crown, "near": np.hypot(g.x + 1, g.z - 1).astype(np.float32)[crown],  # from the first figure
            "crown_leg": np.where(back, 2, np.where(side, 1, 0))[crown], "crown_share": ((u + 1) / 2)[crown],
            "unfold": 0.0, "clock": 0.0, "kick": 0.0, "snap": 0.0, "bass": 0.0, "waves": [], "land": np.zeros(4),
            "last": np.zeros(4), "power": 0.0, "dawn": 0.0, "turn": 0.0}


def add(rgb, amount, tone):
    lit = np.flatnonzero(amount)  # most lights are off
    rgb[lit] += amount[lit, None].astype(np.float32) * tone


def render(f, out_rgb):
    st, c, a = f.state, f.colour, f.audio
    h, y, u, w = st["hero"], st["y"], st["u"], st["weight"]
    rgb = np.zeros((len(st["r"]), 3), np.float32)  # the rails
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["waves"].clear()
        st.update(unfold=0.0, clock=0.0, dawn=0.0)
    alive = min(1.0, 3 * f.energy)
    phase = float(getattr(a, "beat", 0.0))
    st["clock"] += beats
    st["kick"] = 1.0 if ear.beat or ear.kick else st["kick"] * np.exp(-beats / 0.4)
    st["snap"] = 1.0 if ear.snap else st["snap"] * np.exp(-beats / 0.4)
    st["bass"] += (ear.rumble - st["bass"]) * (1 - np.exp(-beats / 0.2))
    dancing = s.drops > 0 and s.drive > 0.45
    st["power"] += (dancing - st["power"]) * (1 - np.exp(-beats / (0.1 if dancing else 2.0)))
    power = st["power"]
    n = max(0, ear.beats - s._began)
    scene = (s.scene + (s.drops > 1)) % 4 if dancing else -1

    # --- how far the paper has been opened: front, then the sides, then the back
    if dancing:
        st["unfold"] = 4.0
    elif s.drops and s.calm > 4:  # a breakdown folds it up, and slowly lets it out again
        goal = 0.35 + min(1.4, s.calm / 40)
        st["unfold"] += (goal - st["unfold"]) * (1 - np.exp(-beats / 3))
    else:
        st["unfold"] = min(4.0, st["unfold"] + beats / (30 if s.drive < 0.5 or s.opened < 8 else 20))
    out = st["unfold"]
    there = np.array([1.0, out >= 0.98, out >= 1.95, out >= 2.0], np.float32)

    # --- how high each of the four is off the ground
    late = np.array([0.0, 0.22, 0.36, 0.55])
    if dancing:
        go = n + phase - late
        arc = np.abs(np.sin(np.pi * go))
        if scene in (0, 3):
            up = 0.55 * arc
        elif scene == 1:  # turn and turn about
            up = 0.50 * arc * (np.floor(go).astype(int) % 2 == np.array([0, 1, 1, 0]))
        else:  # a long wave, up for two beats, then crouched
            up = 0.55 * np.clip(np.sin(np.pi * (n + phase) / 2 - 2 * late), -0.3, 1)
        touch = np.floor(go) > st["last"]
        st["last"] = np.floor(go)
    else:
        up = 0.05 * (0.5 + 0.5 * np.sin(np.pi * st["clock"] / 2 - 4 * late)) + 0.10 * st["kick"] * s.drive * (ear.beats % 2 == np.array([0, 1, 1, 0]))
        touch = np.zeros(4, bool)
        st["last"] = np.full(4, -1.0)
    st["land"] = np.where(touch, 1.0, st["land"] * np.exp(-beats / 0.35))

    # --- dawn, from behind
    morning = min(1.0, s.calm / 48) if not dancing else 0.0
    st["dawn"] += (morning - st["dawn"]) * (1 - np.exp(-beats / 4))
    rise = np.clip((2.2 * st["dawn"] - 0.9 - y) * 3, 0, 1) if not dancing else 1.0
    pink = st["back"] * rise * (0.16 + 0.22 * st["dawn"] + (0.10 + 0.30 * st["bass"]) * power)
    add(rgb, pink * alive, c["dawn"])

    # --- the four big figures
    lum = 0.70 + 0.30 * st["kick"] if dancing else 0.55 + 0.25 * st["kick"] * s.drive + 0.20 * h.level
    shirts = ((c["paper"], c["blush"], c["dawn"], c["dawn"]) if s.drops < 2 or not dancing
              else (c["peach"], c["lilac"], c["dawn"], c["blush"]))
    step = n % 2 == 0
    for i, (idx, high_up, outside, bright) in enumerate(st["people"]):
        if not there[i]:
            continue
        v = high_up - up[i]
        far = i > 1  # those at the back are only shapes against the dawn
        foot = outside == (step ^ (i % 2 == 1)) if dancing else outside
        white = (v > 0.76) & (v < 1.12) | (v <= -0.16) & (v > -1.08) & foot & (not far)
        shirt = (v > -0.10) & (v < 0.62)
        for part, tone in ((white, c["dawn"] if far else c["paper"]),
                           (shirt, shirts[(i + n // 8) % 4 if dancing and s.drops > 1 else i])):
            on = np.flatnonzero(part)
            out_rgb[idx[on]] += (bright[on] * np.float32(lum * alive))[:, None] * tone

    # --- their arms, along the top: low on the inner chord, thrown up to the outer
    share = st["share"]
    lift = up[st["one"]] * (1 - share) + up[st["two"]] * share
    high = np.clip(lift * 4, 0, 1)
    leg = st["leg"]
    drawn = share < out - leg if not dancing else True
    pleat = st["pleat"] if not dancing else 1.0  # still creased
    arms = st["top"] * drawn * np.where(st["outer"], high, 1 - high) * pleat
    add(rgb, arms * w * alive * (0.45 + 0.25 * h.level + 0.30 * st["kick"] * power), c["paper"])
    clasp = st["top"] & drawn & (u < 0.10 + 0.10 * st["snap"])
    add(rgb, clasp * w * alive * (0.35 + 0.65 * st["snap"]) * (out > 0.5), c["dawn"])
    if not dancing and out < 3.5:  # the edge of the fold
        edge = st["top"] & (np.abs(share - (out - leg)) < 0.04)
        add(rgb, edge * alive * 0.9, c["paper"])

    # --- the ground: a glow where each one lands
    if dancing:
        from_one, from_two = share, 1 - share
        spread = 0.18 + 0.75 * (1 - st["land"])
        for d, k in ((from_one, "one"), (from_two, "two")):
            glow = st["land"][st[k]]
            add(rgb, st["low"] * (d < spread[st[k]] * 0.55) * glow * w * alive * 0.9, c["dawn"] if s.drops < 2 else c["peach"])
    else:
        shade = st["low"] & (share < out - leg) & st["outer"]
        add(rgb, shade * w * alive * (0.20 + 0.35 * st["snap"] * s.drive), c["dawn"])

    # --- small dancers round their heads and feet
    if scene == 1 or scene == 2 and s.drops > 1:
        st["turn"] += beats / 32
        cell = np.where(y > 0, st["ring"] - st["turn"], st["ring"] + st["turn"]) * 24 % 1.0
        body = np.where(st["outer"], (cell > 0.30) & (cell < 0.62), (cell > 0.12) & (cell < 0.80))
        rail = np.where(y > 0, True, st["front"])
        rgb *= 0.35
        add(rgb, (body & rail) * w * alive * (0.55 + 0.45 * st["snap"]), c["peach"])

    # --- the paper folds and unfolds
    if scene == 3:
        wide = 0.5 - 0.5 * np.cos(np.pi * (n % 4 + phase) / 2)
        pleats = (u * 4 + 0.5) % 1.0 < 0.25 + 0.6 * wide
        tone = c["lilac"] if n // 4 % 2 else c["peach"]
        rgb *= 0.4
        add(rgb, pleats * w * alive * (0.35 + 0.35 * st["bass"] + 0.25 * st["snap"]), tone)

    out_rgb[st["r"]] += rgb
    if s.light < 0.999:
        out_rgb *= s.light

    # --- the voice runs through the joined hands, both ways from the first figure
    if h.note and (not st["waves"] or st["waves"][-1] > 0.35):
        st["waves"] = st["waves"][-3:] + [0.0]
    for i, gone in enumerate(st["waves"]):
        st["waves"][i] = gone = gone + beats * (1.5 if dancing else 0.8)
        crest = np.clip(1.6 - np.abs(st["near"] - gone) * 9, 0, 1) * (dancing or st["crown_share"] < out - st["crown_leg"])
        lit = np.flatnonzero(crest)
        out_rgb[st["crown"][lit]] += (crest[lit] * (1 - gone / 4.2) * alive * s.hero_light)[:, None].astype(np.float32) * c["paper"]
    st["waves"] = [x for x in st["waves"] if x < 3.9]
