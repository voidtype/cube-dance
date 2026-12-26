"""One small figure in sodium yellow paces a single high ledge, a step for every syllable, and
each verse shoves the place where he turns round nearer to the corner. Broken glass covers the
floor: it glints on the snares and burns yellow right under him. In the hook he goes over. He
hangs down the corner post by his fingertips, slipping a little with every word, feet kicking in
turn, and the grit he knocks loose drops and shatters across the glass. Behind him a few windows
light for the synth, an elevated train goes by now and then, and the end is a police car.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "The Message", "artist": "Grandmaster Flash & the Furious Five", "bpm": 100.8, "seconds": 194}
SWATCHES = {"sodium": "#ff9a12", "hot": "#ffe2a0", "glass": "#a8e6ff", "brick": "#7a1c08",
            "window": "#ff2f7c", "train": "#d8ffe0", "red": "#ff1010", "blue": "#1030ff"}


def setup(cube):
    z, y, x = cube.xyz.T  # his ledge runs from the back of the cube to the front, along x here
    rng = cube.rng
    ledge = np.flatnonzero((y > 0.95) & (z > 0.95))
    post = np.flatnonzero((x > 0.95) & (z > 0.95))
    floor = np.flatnonzero(y < -0.95)
    # shards: short hard pieces of the floor strips, each with its own number
    shard = np.full(cube.n, -1)
    count = 0
    for part in cube.runs:
        at = part.start
        while at < part.stop:
            size = int(rng.integers(5, 15))
            if rng.random() < 0.42:
                shard[at:min(part.stop, at + size)] = count
                count += 1
            at += size + int(rng.integers(2, 7))
    floor = floor[shard[floor] >= 0]
    # windows: hard blocks on the two posts behind him
    panes = []
    for cx, cz in ((-1, -1), (1, -1)):
        for level in np.linspace(-0.75, 0.75, 6):
            panes.append(np.flatnonzero((x * cx > 0.95) & (z * cz > 0.95) & (np.abs(y - level) < 0.10)))
    # the train line: the back and the left of the top square, as one length in metres
    back = np.flatnonzero((y > 0.95) & (z < -0.95))
    side = np.flatnonzero((y > 0.95) & (x < -0.95) & (z >= -0.95))
    line = np.concatenate((back, side))
    along = np.concatenate((1.35 - x[back], 2.7 + z[side] + 1.35))
    return {"voice": Hero("voice", 300, 1300), "synth": Hero("lead", 500, 1500), "score": Score(fade=False),
            "at": Place(cube), "ledge": ledge, "lx": x[ledge], "low": y[ledge] < 1.15,
            "post": post, "py": y[post], "left": x[post] < 1.15,
            "floor": floor, "shard": shard[floor], "fx": x[floor], "fz": z[floor],
            "gap": np.hypot(x[floor] - 1.2, z[floor] - 1.2), "glint": np.zeros(count), "luck": rng.random(count),
            "panes": panes, "lit": np.zeros(len(panes)), "pane": 0, "line": line, "along": along,
            "pos": -0.6, "goal": -0.6, "way": 1, "foot": 0, "stride": 0.0, "shove": 0.0, "hang": 0.0, "slip": 0.0,
            "slide": 0.0, "kick": 0, "swing": 0.0, "grit": 99.0, "crash": 99.0, "train": 99.0, "count": 0,
            "hooks": 0, "was": False, "flare": 0.0, "siren": 0.0}


def render(f, rgb):
    s, c, dt = f.state, f.colour, f.dt
    v = s["voice"]
    m = s["score"].follow(f, v)
    ear, span = m.ear, m.span
    s["synth"].hear(f.audio, ear, dt, span)
    beats = dt / span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        s.update(hang=0.0, slip=0.0, slide=0.0, shove=0.0, grit=99.0, crash=99.0, train=99.0, was=False, siren=0.0)
        s["glint"][:] = 0

    def ease(name, to, time):
        s[name] += (to - s[name]) * (1 - np.exp(-beats / time))

    kind = f.track.phrase.kind if f.track and f.track.phrase else None
    hook = kind in ("bridge", "chorus") if kind else m.scene % 4 == 3
    end = kind == "outro"
    if hook and not s["was"]:
        s["hooks"] += 1
        s["slip"] = 0.0
    if s["was"] and not hook:  # he hauls himself up and starts again from the far end
        s["shove"], s["goal"], s["way"] = 0.0, 0.9, -1
    s["was"] = hook
    if ear.beat:
        s["count"] += 1
        s["kick"] ^= 1

    # --- the walker's legs ----------------------------------------------------------
    s["shove"] = min(1.0, s["shove"] + beats / 48)
    brink = 0.15 + 0.95 * s["shove"]
    if v.note:
        s["flare"] = 1.0
        if hook:
            s["slip"] = min(0.42, s["slip"] + 0.012)
        elif not end:
            s["foot"] ^= 1
            s["stride"] = 1.0
            s["goal"] += 0.13 * s["way"]
            if s["goal"] > brink:
                s["goal"], s["way"] = brink, -1
            elif s["goal"] < brink - 1.25:
                s["goal"], s["way"] = brink - 1.25, 1
    s["flare"] *= np.exp(-beats / 0.35)
    ease("stride", 0.0, 0.5)
    ease("hang", float(hook), 0.45)
    ease("slide", s["slip"], 0.12)
    ease("pos", 1.3 if hook else s["goal"], 0.22)
    ease("swing", 1.0 if s["kick"] else -1.0, 0.16)
    ease("siren", float(end), 1.5)
    hang, pos = s["hang"], s["pos"]

    # --- broken glass -----------------------------------------------------------------
    glint = s["glint"]
    glint *= np.exp(-beats / 0.55)
    if ear.snap:
        few = f.cube.rng.random(len(glint)) < 0.22
        glint[few] = 1.0
    if hook and ear.beat and s["count"] % 4 == 0:
        s["grit"] = 0.0
    before = s["grit"]
    s["grit"] += beats
    if before < 1.0 <= s["grit"]:
        s["crash"] = 0.0
    s["crash"] += beats
    shine = 0.07 + 1.0 * glint[s["shard"]]
    ring = np.clip(1 - np.abs(s["gap"] - 1.9 * s["crash"]) / 0.22, 0, 1) * np.clip(1.6 - s["crash"], 0, 1)
    rgb[s["floor"]] += c["glass"] * ((shine + 1.1 * ring) * alive)[:, None]
    under = np.clip(1.6 - np.hypot(s["fx"] - pos, 0.6 * (s["fz"] - 1.2)) / 0.55, 0, 1)
    rgb[s["floor"]] += c["sodium"] * (under * (0.65 + 0.5 * s["flare"]) * alive)[:, None]

    # --- the street behind him: windows for the synth, now and then a train -------------------
    lit = s["lit"]
    lit *= np.exp(-beats / 0.9)
    if s["synth"].note:
        n = len(lit) // 2
        s["pane"] ^= 1
        lit[s["pane"] * n + min(n - 1, int(np.clip(s["synth"].pitch, 0, 0.99) * n))] = 1.0
    for i, idx in enumerate(s["panes"]):
        rgb[idx] += c["window"] * (1.1 * lit[i] * alive)
    if ear.beat and s["count"] % 32 == 16:
        s["train"] = 0.0
    s["train"] += beats
    if s["train"] < 10:
        car = s["train"] * 0.95 - s["along"]
        glass = (car > 0) & (car < 3.2) & (car % 0.40 < 0.23)
        rgb[s["line"]] += c["train"] * (0.5 * glass * alive)[:, None]

    # --- the ledge, crumbling away in front of him -----------------------------------------
    lx = s["lx"]
    rgb[s["ledge"]] += c["brick"] * ((0.16 + 0.44 * s["low"]) * (lx < brink + 0.25) * (1 - 0.6 * hang) * alive)[:, None]

    # --- the police car ----------------------------------------------------------------------
    if s["siren"] > 0.02:
        side = s["kick"]
        rgb[s["floor"]] += np.where((s["fx"] > 0)[:, None] == bool(side), c["red"] if side else c["blue"], 0) * (s["siren"] * alive)
        wall = s["panes"][:6] if side else s["panes"][6:]
        for idx in wall:
            rgb[idx] += (c["red"] if side else c["blue"]) * (0.9 * s["siren"] * alive)

    # --- him ---------------------------------------------------------------------------------
    glow = (0.80 + 0.35 * s["flare"]) * alive
    if hang < 0.97:
        body = np.abs(lx - pos) < 0.20
        step = (0.16 + 0.20 * s["stride"]) * (1 if s["foot"] else -1)
        feet = s["low"] & ((np.abs(lx - pos - step) < 0.075) | (np.abs(lx - pos + step) < 0.075))
        up = 1 - hang
        rgb[s["ledge"]] = np.maximum(rgb[s["ledge"]], c["sodium"] * (body * glow * up)[:, None])
        rgb[s["ledge"]] = np.maximum(rgb[s["ledge"]], c["hot"] * (feet * glow * up)[:, None])
    if hang > 0.03:
        py, left = s["py"], s["left"]
        top = 1.36 - s["slide"]
        drop = hang * 0.75
        one_hand = s["hooks"] % 2 == 0  # the second time, only one hand holds on
        hands = (py < top) & (py > top - 0.13) & (left if one_hand else True)
        arms = (py <= top - 0.13) & (py > top - drop) & left if one_hand else (py <= top - 0.13) & (py > top - drop) & ((py * 9) % 1 < 0.55)
        trunk = (py <= top - drop) & (py > top - drop - 0.42)
        hip = top - drop - 0.42
        reach = np.where(left, 0.34 + 0.24 * s["swing"], 0.34 - 0.24 * s["swing"])
        leg = (py <= hip - 0.03) & (py > hip - reach)
        shoe = leg & (py < hip - reach + 0.11)
        rgb[s["post"]] += c["sodium"] * (((0.38 * arms) + trunk + 0.55 * leg) * glow * hang)[:, None]
        rgb[s["post"]] += c["hot"] * ((hands * (0.9 + 0.5 * s["flare"]) + 0.8 * shoe) * hang * alive)[:, None]
        if s["grit"] < 1:
            fall = hip - 0.6 + (-1.3 - hip + 0.6) * s["grit"] ** 2
            rgb[s["post"]] += c["hot"] * ((np.abs(py - fall) < 0.045) * alive)[:, None]
