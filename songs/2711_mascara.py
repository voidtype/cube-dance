"""Mascara after a goodbye. Black lashes fringe one top edge against powder pink, with a pink cheek (post) at
each end. Every sung note pushes a sooty streak further down a cheek: it forks where the braces are and
shoves a hot rim of pink ahead of it, until the cheek is black and the eye blinks and starts again.
The drop is the back of a hand: one hard sideways smear drags everything off the frame in uneven streaks
and leaves one clean pink edge, chin up. From there the hand swipes back and forth, a pink line lifts its
chin from the floor to the top each bar, and the lashes come back on two sides, fluttering, tears running.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "10951237_Cry for You_(Weaver Remix)", "artist": "", "bpm": 169.0, "seconds": 357}
SWATCHES = {"powder": "#FF8FB4", "lips": "#FF1457", "clean": "#FFC4D6", "soot": "#2A1030", "mauve": "#8A3A78"}

# Eyes: the axis its edge runs along, the axis it faces and which way, and the posts at its ends
EYES = [(0, 2, 1, (1, 3)), (2, 0, 1, (3, 2)), (0, 2, -1, (2, 0)), (2, 0, -1, (0, 1))]


def setup(cube):
    g, p = Place(cube), cube.xyz.astype(np.float32)
    post = (p[:, 0] > 0) * 2 + (p[:, 2] > 0)
    upright = (np.abs(p[:, 0]) > 0.9) & (np.abs(p[:, 2]) > 0.9)
    # Round each post: 0 faces out from the cube's middle, and the streak leans a little off it
    out = np.arctan2(p[:, 2] - np.sign(p[:, 2]) * 1.15, p[:, 0] - np.sign(p[:, 0]) * 1.15)
    lean = np.arctan2(np.sign(p[:, 2]), np.sign(p[:, 0]))
    a = np.abs((out - lean + np.pi) % (2 * np.pi) - np.pi)
    y = p[:, 1]
    streak = np.where(y > 0.45, a < 0.75, np.where(y > -0.35, (a > 0.35) & (a < 1.6), (a < 0.35) | (a > 0.9)))
    eyes = []
    for along, face, sign, ends in EYES:
        rail = np.flatnonzero((p[:, face] * sign > 0.9) & (y > 0.9))
        s, v = p[rail, along], (1.33 - y[rail]) / 0.36
        curl = s * (1 + 0.10 * v) * 3.6                   # lashes fan out towards the ends
        cheeks = [np.flatnonzero(upright & (post == e) & (y <= 0.9)) for e in ends]
        eyes.append((rail, np.abs((curl + 0.5) % 1 - 0.5) * 2, v, cheeks, ends))
    return {"hero": Hero("voice", 300, 1050), "score": Score(), "at": g, "p": p, "y": y, "streak": streak,
            "eyes": eyes, "lane": g.lane.astype(np.float32), "blank": g.lane < 0.25,
            "tip": np.full(4, 1.0), "to": np.full(4, 1.0), "turn": 0, "lid": 1.0, "hot": 0.0, "hands": [],
            "flutter": 0.0, "side": 0, "tears": [], "chin": 9.0, "pump": 0.0, "act": -2, "soften": 0.0, "clean": 0.0}


def eye(d, c, rgb, k, amount, length):
    """One eye: pink behind black lashes, and its two cheeks with the streaks that have run so far."""
    rail, tooth, v, cheeks, ends = d["eyes"][k]
    lash = tooth < 0.62 * np.clip(1.15 - v / length, 0, 1)
    open_ = v < d["lid"] * 1.1
    rgb[rail] = np.maximum(rgb[rail], c["powder"] * (~lash * open_ * 0.85 * amount)[:, None])
    for idx, e in zip(cheeks, ends):
        y, tip = d["y"][idx], d["tip"][e]
        run = d["streak"][idx] & (y > tip)
        fall = np.clip((y + 1.4) / 1.6, 0.30, 1)          # the cheek is lit from above
        rgb[idx] = np.maximum(rgb[idx], c["powder"] * (~run * fall * (0.55 * amount * d["lid"]))[:, None] + c["soot"] * (run * 0.3 * amount)[:, None])
        if -1.3 < tip < 0.97:
            rim = np.abs(y - tip + 0.06) < 0.09
            rgb[idx[rim]] = (c["lips"] + (c["clean"] - c["lips"]) * 0.6 * d["hot"]) * ((0.70 + 0.30 * d["hot"]) * amount)


def render(f, rgb):
    d, c, dt = f.state, f.colour, f.dt
    h, s = d["hero"], d["score"].follow(f, d["hero"])
    ear, beats, p, y = s.ear, dt / s.span, d["p"], d["y"]
    if f.discontinuity:
        d["hands"].clear(), d["tears"].clear()
        d["tip"][:] = d["to"][:] = 1.0
    alive = min(1.0, 4 * f.energy)
    # a loud intro is still the intro: wait for a real drop, or a long time in full swing
    raging = s.storm > 0.5 and (s.drops > 0 or s.opened > 128)
    scene = s.scene % 4 if raging else -1
    since = ear.beats - s._began
    n = since if raging else ear.beats
    d["hot"] = 1.0 if h.note else d["hot"] * np.exp(-beats / 0.7)
    d["pump"] = 1.0 if ear.beat else d["pump"] * np.exp(-beats / 0.5)
    d["flutter"] = 1.0 if ear.snap else d["flutter"] * np.exp(-beats / 0.45)

    # --- what the hand does -----------------------------------------------------------
    def swipe(axis, sign, tilt):
        d["hands"] = d["hands"][-1:] + [[axis, sign, tilt, 0.0]]

    if s.drop:
        d["hands"].clear(), d["tears"].clear()
        swipe(0, 1 if s.drops % 2 else -1, 0.35)
        d["clean"] = 0.0
    elif raging and ear.beat and s.since > 3:
        if scene in (0, 3) and n % 4 == 0:
            d["side"] += 1
            swipe(0 if scene == 0 or d["side"] % 2 else 2, 1 if d["side"] % 2 else -1, 0.35 if d["side"] % 2 else -0.35)
        if scene == 1 and n % 4 == 0:
            d["chin"] = 0.0
    d["chin"] = min(9.0, d["chin"] + beats)

    # --- streaks crawl a little further with each sung note -------------------------------
    which = [0] if not raging else [0, 1]
    watching = not raging or scene == 2
    if h.note and watching and alive > 0.3:
        ends = [e for k in which for e in EYES[k][3]]
        going = [e for e in ends if d["to"][e] > -1.35]
        if going:
            e = going[d["turn"] % len(going)] if raging else going[0]
            d["to"][e] -= 0.55 if raging else 0.32
            d["turn"] += 1
        else:
            d["act"] = 1                                # cried out: blink and begin again
    d["tip"] += (d["to"] - d["tip"]) * (1 - np.exp(-beats / (0.35 if raging else 0.9)))
    if d["act"] == 1:
        d["lid"] = max(0.0, d["lid"] - beats / 0.35)
        if d["lid"] == 0:
            d["tip"][:] = d["to"][:] = 1.0
            d["act"] = 0
    else:
        d["lid"] = min(1.0, d["lid"] + beats / 0.5)

    # --- the eyes -------------------------------------------------------------------
    d["soften"] += (watching - d["soften"]) * (1 - np.exp(-beats / (0.12 if not watching else 0.8)))
    if s.drop:
        d["soften"] = 0.0
        d["tip"][:] = d["to"][:] = 1.0
    if d["soften"] > 0.02:
        long_ = 0.75 + 0.35 * d["flutter"] * s.drive + 0.15 * h.level
        for k in which:
            eye(d, c, rgb, k, d["soften"] * alive * (0.85 + 0.15 * d["pump"] * s.drive), long_)

    # --- one clean edge, chin up --------------------------------------------------------
    if raging and scene != 2:
        d["clean"] = min(1.0, d["clean"] + beats / 1.2)
        rail, _, _, cheeks, _ = d["eyes"][0 if s.drops % 2 else 1]
        along = EYES[0 if s.drops % 2 else 1][0]
        if scene == 1:                               # a level line lifts from the floor, and holds
            q = min(1.0, d["chin"] / 1.5)
            rise = -1.3 + 2.6 * (1 - (1 - q) ** 3)
            line = np.abs(y - rise) < 0.055 + 0.10 * (q < 1)
            rgb[line] = c["clean"] * alive * 0.95
            wake = (y < rise) & (y > rise - 0.9 * (1 - q)) & ~d["blank"]
            rgb[wake] = c["lips"] * 0.75 * alive
            if q >= 1:
                rgb[(y > 1.2)] = c["clean"] * alive * (0.45 + 0.55 * d["pump"])
        else:
            reach = -1.4 + 2.8 * d["clean"]
            on = rail[p[rail, along] * (1 if s.drops % 2 else -1) < reach]
            rgb[on] = (c["powder"] + (c["clean"] - c["powder"]) * d["pump"]) * alive * (0.62 + 0.38 * d["pump"])
        # tears off its two ends on the snare
        if ear.snap and s.since > 3:
            d["tears"] = d["tears"][-5:] + [[d["turn"] % 2, 0.95]]
            d["turn"] += 1
        for t in d["tears"]:
            t[1] -= beats * 1.9
        d["tears"] = [t for t in d["tears"] if t[1] > -1.5]
        for end, at in d["tears"]:
            idx = cheeks[end]
            far = y[idx] - at
            rgb[idx] += c["lips"] * (np.clip(1 - far / 0.7, 0, 1) * (far > 0) * 0.8 * alive)[:, None]
            rgb[idx[np.abs(far) < 0.07]] = c["clean"] * alive

    # --- the back of the hand: a hard front, and everything it drags --------------------------
    for hand in d["hands"]:
        axis, sign, tilt, t = hand
        hand[3] = t = t + beats
        q = min(1.0, t / 1.4)
        front = -1.9 + 3.9 * (1 - (1 - q) ** 2)
        place = p[:, axis] * sign + tilt * y
        # each strip lets go of its paint at its own time
        tail = -1.9 + 3.9 * np.clip((t - 0.25) / (1.3 + 2.4 * d["lane"]), 0, 1) ** 1.3
        behind = place < front
        rgb *= np.where(behind & (place > front - 0.8), 0.0, 1.0)[:, None] if q < 1 else 1.0
        paint = behind & (place > tail) & ~d["blank"] & ~(np.abs(y) < 0.9)
        shade = d["lane"][:, None]
        rgb += (c["lips"] * (1 - shade) + c["mauve"] * shade) * (paint * alive * np.clip(1.15 - 0.2 * t, 0, 1) * 0.9)[:, None]
        if q < 1:
            blade = np.abs(place - front + 0.09) < 0.09
            rgb[blade] = c["clean"] * alive
    d["hands"] = [q for q in d["hands"] if q[3] < 4.2]
    rgb *= s.light
