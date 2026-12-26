"""One long figure in sodium yellow paces a high ledge, a step for every syllable, and each verse finds him on a different
edge, shoved nearer to the corner line by line. Broken glass covers the floor: it glints on the snares and burns yellow
right under him. Behind him the synth lights whole columns of magenta windows, and an elevated train tears across the
top of the front, right through him. In the hook he goes over: he hangs down a front corner post by his fingertips, the
post lit from top to bottom, feet kicking in turn, while every piece of glass in the street flares white. The end is a
police car, the left half of the cube red and the right half blue, taking turns. Each kick knocks a run of bricks loose
along the top of the front, away from the corner he falls from, and in the hook the lit glass jumps over with the beat."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "The Message", "artist": "Grandmaster Flash & the Furious Five", "bpm": 100.8, "seconds": 194}
SWATCHES = {"sodium": "#ff9a12", "hot": "#ffe2a0", "glass": "#c4eeff", "brick": "#a02408",
            "window": "#ff2478", "train": "#e4ffe8", "red": "#ff1010", "blue": "#1030ff"}
# Once turned, x looks at the crowd, z is their left. Each ledge: (runs along x, the way to its corner, the other side)
LEDGES = ((False, 1, 1), (True, 1, -1), (False, -1, 1), (True, 1, 1))  # front, right, front the other way, left


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    rng = cube.rng
    floor = np.flatnonzero(y < -0.94)
    # shards: short hard pieces of the floor strips, each with its own number
    shard = np.full(cube.n, -1)
    count = 0
    for part in cube.runs:
        at = part.start
        while at < part.stop:
            size = int(rng.integers(7, 19))
            if rng.random() < 0.62:
                shard[at:min(part.stop, at + size)] = count
                count += 1
            at += size + int(rng.integers(2, 6))
    floor = floor[shard[floor] >= 0]
    ledges = []
    for along_x, way, side in LEDGES:
        run, other = (x, z) if along_x else (z, x)
        idx = np.flatnonzero((y > 0.94) & (other * side > 0.94))
        end = 1 if (way if not along_x else side) > 0 else -1  # which front post he hangs from
        post = np.flatnonzero((x > 0.94) & (z * end > 0.94))
        ledges.append({"idx": idx, "u": run[idx] * way, "low": y[idx] < 1.15, "post": post, "py": y[post],
                       "left": z[post] * end < 1.15, "fu": run[floor] * way, "fo": other[floor] * side,
                       "gap": np.hypot(x[floor] - 1.2, z[floor] - 1.2 * end), "end": end})
    # window columns: six hard blocks up each post
    columns = {}
    for name, cx, cz in (("left", 1, 1), ("right", 1, -1), ("back left", -1, 1), ("back right", -1, -1)):
        on = (x * cx > 0.94) & (z * cz > 0.94) & (((y + 1.3) / 0.40) % 1 < 0.62)
        columns[name] = np.flatnonzero(on)
    rim = np.flatnonzero((y > 0.94) & (x > 0.94) & (np.abs(z) < 0.94))
    # the train line: up the right side, across the front, away down the left, in metres
    top = y > 0.94
    parts = [(np.flatnonzero(top & (z < -0.94) & (x < 0.94)), x, 1.3, 1), (np.flatnonzero(top & (x > 0.94)), z, 3.9, 1),
             (np.flatnonzero(top & (z > 0.94) & (x < 0.94)), x, 6.5, -1)]
    return {"voice": Hero("voice", 300, 1300), "synth": Hero("lead", 500, 1500), "score": Score(fade=False),
            "ledges": ledges, "floor": floor, "shard": shard[floor], "face": x[floor] > 0.9,
            "glint": np.zeros(count), "columns": columns, "lit": dict.fromkeys(columns, 0.0), "pane": 0,
            "rim": rim, "rim_z": z[rim], "brick": (z[rim] / 0.31) % 1 < 0.74, "knocks": [],
            "line": np.concatenate([p[0] for p in parts]), "along": np.concatenate([p[2] + p[3] * p[1][p[0]] for p in parts]),
            "halves": (np.flatnonzero((z > 0.94) & ((x > 0.94) | (y < -0.94))), np.flatnonzero((z < -0.94) & ((x > 0.94) | (y < -0.94)))),
            "pos": -0.6, "goal": -0.6, "way": 1, "foot": 0, "stride": 0.0, "shove": 0.0, "hang": 0.0, "slip": 0.0,
            "slide": 0.0, "kick": 0, "swing": 0.0, "grit": 99.0, "crash": 99.0, "train": 99.0, "count": 0,
            "which": 0, "verse": None, "was": False, "flare": 0.0, "siren": 0.0, "white": 0.0}


def render(f, rgb):
    s, c, dt = f.state, f.colour, f.dt
    v = s["voice"]
    m = s["score"].follow(f, v)
    ear, span = m.ear, m.span
    s["synth"].hear(f.audio, ear, dt, span)
    beats = dt / span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        s.update(hang=0.0, slip=0.0, slide=0.0, shove=0.0, grit=99.0, crash=99.0, train=99.0, was=False, siren=0.0, white=0.0, verse=None)
        s["glint"][:] = 0
        s["knocks"] = []

    def ease(name, to, time):
        s[name] += (to - s[name]) * (1 - np.exp(-beats / time))

    phrase = f.track.phrase if f.track else None
    kind = phrase.kind if phrase else None
    hook = kind in ("bridge", "chorus") if kind else m.scene % 4 == 3
    end = kind == "outro"
    verse = phrase.name if phrase else m.scene // 4
    if hook and not s["was"]:
        s["slip"], s["white"] = 0.0, 1.0
        s["verse"] = -1 if s["verse"] is None or isinstance(verse, int) else ""  # he starts again somewhere else
    if not hook and not end and verse != s["verse"]:  # another verse, another edge
        if s["verse"] is not None and type(s["verse"]) is type(verse) and not str(s["verse"]).startswith("Intro"):
            s["which"] = (s["which"] + 1) % len(LEDGES)
            s.update(pos=-0.9, goal=-0.7, way=1)
        s["shove"], s["verse"] = 0.0, verse
    s["was"] = hook
    if ear.beat:
        s["count"] += 1
        s["kick"] ^= 1
    ledge = s["ledges"][s["which"]]

    # --- the walker's legs ----------------------------------------------------------
    s["shove"] = min(1.0, s["shove"] + beats / 40)
    brink = 0.05 + 0.85 * s["shove"]
    if v.note:
        s["flare"] = 1.0
        if hook:
            s["slip"] = min(0.30, s["slip"] + 0.010)
        elif not end:
            s["foot"] ^= 1
            s["stride"] = 1.0
            s["goal"] += 0.17 * s["way"]
            if s["goal"] > brink:
                s["goal"], s["way"] = brink, -1
            elif s["goal"] < brink - 1.3:
                s["goal"], s["way"] = brink - 1.3, 1
    s["flare"] *= np.exp(-beats / 0.35)
    ease("stride", 0.0, 0.5)
    ease("hang", float(hook), 0.30)
    ease("slide", s["slip"], 0.12)
    ease("pos", 1.3 if hook else s["goal"], 0.22)
    ease("swing", 1.0 if s["kick"] else -1.0, 0.16)
    ease("siren", float(end), 1.5)
    ease("white", 0.0, 6.0)
    hang, pos, calm = s["hang"], s["pos"], 1 - s["siren"]

    # --- broken glass: in the hook every piece of it flares --------------------------------
    glint = s["glint"]
    glint *= np.exp(-beats / 0.7)
    if ear.snap:
        few = f.cube.rng.random(len(glint)) < 0.35
        glint[few] = 1.0
    if hook and ear.beat and s["count"] % 4 == 0:
        s["grit"] = 0.0
    before = s["grit"]
    s["grit"] += beats
    if before < 1.0 <= s["grit"]:
        s["crash"] = 0.0
    s["crash"] += beats
    shine = 0.09 + 0.10 * ear.thump * m.drive * s["face"] + 0.55 * glint[s["shard"]]
    ring = np.clip(1 - np.abs(ledge["gap"] - 1.9 * s["crash"]) / 0.30, 0, 1) * np.clip(1.6 - s["crash"], 0, 1)
    blaze = hang * (0.76 + 0.24 * max(s["white"], 0.7 * ear.crack))
    jump = 0.42 + 0.58 * (s["shard"] % 2 == s["count"] % 2)  # the pieces take turns, a beat each
    shine = np.maximum(shine, blaze * jump) + 0.8 * ring
    rgb[s["floor"]] += c["glass"] * (shine * alive * calm)[:, None]
    under = np.clip(1.7 - np.hypot(ledge["fu"] - pos, 0.6 * (ledge["fo"] - 1.2)) / 0.60, 0, 1) * (1 - 0.8 * hang)
    rgb[s["floor"]] += c["sodium"] * (under * (0.60 + 0.4 * s["flare"]) * alive * calm)[:, None]

    # --- windows: a whole column of them for each note of the synth --------------------------
    # The front post he'd hang from stays dark, so the other front one gets every second note
    mine, other = ("left", "right") if ledge["end"] > 0 else ("right", "left")
    if s["synth"].note:
        s["pane"] = (s["pane"] + 1) % 4
        s["lit"][(other, "back " + mine, other, "back " + other)[s["pane"]]] = 1.0
    for name, idx in s["columns"].items():
        s["lit"][name] *= float(np.exp(-beats / 1.1))
        side_on = LEDGES[s["which"]][0] and not hook and name == mine  # he's round the side: the front stays lit up
        if name == other or side_on:
            s["lit"][name] = max(s["lit"][name], 0.42)
        if s["lit"][name] > 0.02 and not (name == mine and hang > 0.05):
            rgb[idx] += c["window"] * float(0.85 * s["lit"][name] * alive * calm)

    # --- the kick: a run of bricks knocked loose along the top of the front, away from his corner ---
    if ear.kick:
        s["knocks"] = s["knocks"][-1:] + [0.0]
    far = 1.0 - ledge["end"] * s["rim_z"]
    loose = np.full(len(far), 0.20 if hang > 0.5 else 0.10, np.float32)
    for a in s["knocks"]:
        behind = 0.35 + 2.6 * a - far
        loose = np.maximum(loose, (behind > 0) * np.clip(1.15 - behind / 0.95, 0, 1) * min(1.0, 2.2 - 1.6 * a))
    s["knocks"] = [a + beats for a in s["knocks"] if a < 1.3]
    tint = c["brick"] + (c["sodium"] - c["brick"]) * np.clip(loose - 0.35, 0, 0.6)[:, None]
    rgb[s["rim"]] += tint * (loose * s["brick"] * alive * calm)[:, None]

    # --- the ledge, crumbling away in front of him, and him on it -------------------------------
    u, idx = ledge["u"], ledge["idx"]
    glow = (0.85 + 0.30 * s["flare"]) * alive * calm
    rgb[idx] += c["brick"] * ((0.22 + 0.34 * ledge["low"]) * (u < brink + 0.45) * (1 - 0.5 * hang) * alive * calm)[:, None]
    if hang < 0.97:
        body = np.abs(u - pos) < 0.42
        step = (0.22 + 0.22 * s["stride"]) * (1 if s["foot"] else -1)
        feet = ledge["low"] & ((np.abs(u - pos - step) < 0.10) | (np.abs(u - pos + step) < 0.10))
        rgb[idx] = np.maximum(rgb[idx], c["sodium"] * (body * glow * (1 - hang))[:, None])
        rgb[idx] = np.maximum(rgb[idx], c["hot"] * (feet * glow * (1 - hang))[:, None])

    # --- the train, a full bright pass across the front ------------------------------------------
    if ear.beat and s["count"] % 32 == 16 and not end:
        s["train"] = 0.0
    s["train"] += beats
    if s["train"] < 9:
        car = s["train"] * 1.35 - s["along"]
        glass = (car > 0) & (car < 3.8) & (car % 0.95 < 0.80)
        on = s["line"][glass]
        rgb[on] = c["train"] * float((0.80 + 0.20 * ear.thump) * alive * calm)

    # --- hanging: the post is lit top to bottom, fingertips and shoes white hot ---------------------
    if hang > 0.03:
        post, py, left = ledge["post"], ledge["py"], ledge["left"]
        reach = -1.35 + 2.75 * (1 - hang)  # he comes down it as he goes over
        top = 1.36 - s["slide"]
        hands = (py < top) & (py > top - 0.24)
        trunk = (py <= top - 0.30) & (py > -0.20 - s["slide"])
        hip = -0.26 - s["slide"]
        leg = (py <= hip) & (py > -1.4)
        knee = np.where(left, 0.55 + 0.30 * s["swing"], 0.55 - 0.30 * s["swing"])
        shoe = (np.abs(py - hip + knee) < 0.12) & leg
        lit = (0.62 * (py < 1.4) + 0.38 * trunk + 0.20 * leg) * (py > reach) * glow
        rgb[post] = np.maximum(rgb[post], c["sodium"] * lit[:, None])
        rgb[post] = np.maximum(rgb[post], c["hot"] * ((hands | shoe) * (0.9 + 0.3 * s["flare"]) * hang * alive * calm)[:, None])
        if s["grit"] < 1:
            fall = hip - 0.6 + (-1.3 - hip + 0.6) * s["grit"] ** 2
            rgb[post] += c["hot"] * ((np.abs(py - fall) < 0.06) * alive)[:, None]

    # --- the police car: red on the left, blue on the right, turn about ------------------------------
    if s["siren"] > 0.02:
        side = s["kick"]
        rgb[s["halves"][side]] = (c["blue"] if side else c["red"]) * float(s["siren"] * alive)
        rgb[s["halves"][1 - side]] *= 0.25
    np.clip(rgb, 0, 1, out=rgb)
