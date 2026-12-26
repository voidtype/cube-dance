"""Money going through the wash. The front face is a heavy steel drum that heaves half a turn for each bass note, and
flat banknotes tumble round in it, turning over and over through black water. They go in a grubby olive and come up a
shade paler every lap, until they're spotless mint. All that time a thin red line creeps out of one corner and nobody
looks. The drop is the dye pack: the drum jams dead, crimson bursts out of every note at once and slops down the posts.
It washes to pink after that and never to green. The second time it pours off the roof, the third the drum tears
loose and flings it.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Corruption And Greed", "artist": "Kercha", "bpm": 140, "seconds": 248}
SWATCHES = {"olive": "#5c5a08", "mint": "#48ffa8", "crimson": "#f00014", "pink": "#ff5c7a", "steel": "#8ea8c0",
            "water": "#0a2a50"}
NOTES = 7


def _ring(x, y):
    """How far round the front each light is, 0 to 1, clockwise from the bottom left corner."""
    side = np.argmax(np.stack((-x, y, x, -y)), axis=0)  # left, top, right, bottom
    along = np.choose(side, (y, x, -y, -x))
    return (side + (np.clip(along, -1, 1) + 1) / 2) / 4 % 1.0


def setup(cube):
    at = Place(cube)
    front = np.flatnonzero(at.z > 0.74)
    back = np.flatnonzero(at.z < -0.74)
    x, y = at.x[front], at.y[front]
    runs = len(cube.runs)
    run = at.run[front]
    # The dye keeps to one strip of each beam: the one furthest forward and out
    out = at.z[front] + 0.6 * np.maximum(np.abs(x), np.abs(y))
    mean = np.bincount(run, out, runs) / np.maximum(np.bincount(run, minlength=runs), 1)
    q = _ring(x, y)
    side = (q * 4).astype(int) % 4
    corner = at.corner[front]
    thin = np.zeros(len(front), bool)
    for i in range(4):
        here = np.unique(run[(side == i) & ~corner])
        if len(here):
            thin |= run == here[np.argmax(mean[here])]
    return {"hero": Hero("bass", 38, 170), "score": Score(), "front": front, "back": back, "q": q.astype(np.float32),
            "bq": _ring(at.x[back], at.y[back]).astype(np.float32), "thin": thin | corner & (at.lane[front] < 0.35),
            "x": x, "up": (y + 1) / 2, "run": run, "post": np.abs(y) < 0.74, "low": y < -0.74, "high": y > 0.74,
            "lane": at.lane[front], "head": np.full(runs, -1.0), "long": np.zeros(runs), "pace": 0.6 + 0.8 * cube.rng.random(runs),
            "turn": 0.0, "goal": 0.0, "speed": 0.0, "gap": 9.0, "flip": 0.0, "laps": 0.0, "soiled": False,
            "burst": np.full(NOTES, 9.0), "next": 0, "jam": 0.0, "creep": 0.0, "pool": 0.0, "knock": 0.0, "slosh": 0.0,
            "chorus": True, "entered": 99.0, "since": 999.0, "rest": 0.0, "drops": 0,
            "wobble": cube.rng.random(NOTES)}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats, alive = f.dt / s.span, min(1.0, 3 * f.energy)
    burst, head, q, up = st["burst"], st["head"], st["q"], st["up"]
    if f.discontinuity:
        burst[:], head[:] = 9.0, -1.0
        st["pool"], st["since"], st["rest"], st["drops"] = 0.0, 999.0, 0.0, 0
    # The pack goes off on the chorus's very first sound, even if the drums take another beat to be sure of
    song = f.track if f.track and f.track.phrase else None
    chorus = bool(song and song.phrase.kind == "chorus")
    st["entered"] = 0.0 if chorus and not st["chorus"] and not f.discontinuity else st["entered"] + beats
    st["chorus"] = chorus
    st["since"] = min(999.0, st["since"] + beats)
    st["rest"] = st["rest"] + beats if s.drive < 0.5 else max(0.0, st["rest"] - 4 * beats)
    early = chorus and st["entered"] < 1.5 and st["rest"] > 8 and f.audio.level > 0.25
    bang = (s.drop or early) and st["since"] > 8
    if bang:
        st["since"], st["drops"] = 0.0, st["drops"] + 1
    dyed = st["since"] < 32 or s.storm > 0.6
    act = (st["drops"] - 1) % 3 if st["drops"] else 0
    loose = dyed and (act == 2 or s.scene % 4 == 3)  # the drum has torn itself free
    jam = dyed and not loose
    st["gap"] += beats
    st["knock"] *= np.exp(-beats / 0.35)
    burst += beats
    if bang:
        burst[:] = 0.0
        st["goal"], st["speed"], st["soiled"], st["laps"] = st["turn"], 0.0, True, 0.0
        head[:] = 0.95
        st["long"][:] = 0.1
        st["pool"], st["knock"] = 0.0, 1.0

    # --- the drum -----------------------------------------------------------------
    push = h.note and st["gap"] > (0.45 if jam else 0.9) and alive > 0.2
    if push:
        st["gap"], st["knock"] = 0.0, 1.0
        if jam:  # it heaves and can't move, and another note goes
            k = st["next"] = (st["next"] + 3) % NOTES
            burst[k] = 0.0
            redo = f.cube.rng.random(len(head)) < 0.35
            head[redo & (head < 0.35)] = 1.0
        else:
            st["goal"] += 0.5
            st["laps"] += 0.5
    if jam:
        st["speed"] = 0.0
    else:
        st["goal"] += 0.045 * beats * alive  # it never quite stops
        if loose:
            st["goal"] = max(st["goal"], st["turn"] + 0.22)
        pull = (st["goal"] - st["turn"]) * 5.0 - st["speed"] * 3.6
        st["speed"] += pull * min(beats, 0.2)
        st["turn"] += st["speed"] * beats
    if st["turn"] > 64:
        st["turn"], st["goal"] = st["turn"] - 64, st["goal"] - 64
    rattle = 0.010 * st["knock"] * np.sin(40 * st["gap"]) if jam else 0.0
    turn = st["turn"] + rattle
    st["flip"] += beats * (0.10 + 0.5 * abs(st["speed"])) * (not jam)
    st["slosh"] += beats * 0.25

    F = st["front"]
    out = np.zeros((len(F), 3), np.float32)
    # Three steel paddles, and their far ends at the back
    paddle = np.abs((q - turn) * 3 % 1.0 - 0.5) > 0.5 - 3 * 0.011
    steel = (0.45 + 0.55 * st["knock"]) * alive
    out[paddle] += (c["steel"] * steel).astype(np.float32)
    behind = np.abs((st["bq"] + turn) * 3 % 1.0 - 0.5) > 0.5 - 3 * 0.016  # seen from the front it goes the same way
    rgb[st["back"][behind]] += (c["steel"] * (0.5 * steel * s.light)).astype(np.float32)

    # Black water, with a line where it meets the posts that tips as the drum heaves
    level = 0.30 + 0.05 * np.sin(6.28 * st["slosh"]) + st["x"] * (0.03 + 0.16 * np.clip(st["speed"], -1, 1))
    under = up < level
    rim = st["post"] & (np.abs(up - level) < 0.016)
    if not dyed:
        out[rim] += ((c["steel"] * 0.5 + c["water"]) * 0.7 * alive).astype(np.float32)

    # --- the notes --------------------------------------------------------------------
    many = NOTES if st["drops"] else min(NOTES, 3 + s.opened // 16)
    clean = min(1.0, st["laps"] / 13)
    if st["soiled"]:
        money = c["crimson"] + (c["pink"] - c["crimson"]) * clean  # as good as it gets
    else:
        money = c["olive"] + (c["mint"] - c["olive"]) * clean ** 1.3
    seat = np.zeros(NOTES)
    for k in range(many):
        # each one rides up with the drum, slips back near the top, and turns over as it goes
        at = (turn + k / NOTES) % 1.0
        at = (at + 0.045 * np.sin(6.28 * (at * 2 + st["wobble"][k]))) % 1.0
        seat[k] = at
        d = np.abs((q - at + 0.5) % 1.0 - 0.5)
        face = 0.35 + 0.65 * abs(np.cos(3.14 * (st["flip"] + st["wobble"][k])))
        half = 0.050 * face if not jam else 0.045
        paper = (d < half) & ((d > 0.010) | (face < 0.6))  # the dark oval in the middle
        shine = (0.62 + 0.38 * st["knock"]) * alive * (0.8 + 0.4 * (face > 0.9))
        i = np.flatnonzero(paper)
        wet = np.where(under[i], 0.55, 1.0) if not dyed else 1.0
        out[i] = np.multiply.outer(shine * wet * np.ones(len(i)), money).astype(np.float32)

    # --- the thin red line -----------------------------------------------------------------
    if not dyed:
        goal = 0.06 + 0.64 * min(1.0, s.opened / 110) if not st["drops"] else 0.70
        st["creep"] += (goal - st["creep"]) * (1 - np.exp(-beats / 6))
        line = st["thin"] & (q < st["creep"])
        tip = st["thin"] & (np.abs(q - st["creep"]) < 0.012)
        out[line] = (c["crimson"] * (0.55 * alive)).astype(np.float32)
        out[tip] = (c["crimson"] * alive).astype(np.float32)

    # --- the dye -------------------------------------------------------------------------------
    if dyed:
        for k in np.flatnonzero(burst[:many] < 2.5):
            t = burst[k]
            d = np.abs((q - seat[k] + 0.5) % 1.0 - 0.5)
            reach = 0.085 * (1 - np.exp(-t / 0.22)) + 0.012
            ragged = reach * (0.75 + 0.5 * st["lane"])
            i = np.flatnonzero(d < ragged)
            fade = np.exp(-t / 1.1)
            core = np.clip(1 - d[i] / 0.03, 0, 1) * np.exp(-t / 0.25)
            out[i] = np.maximum(out[i], np.multiply.outer(np.full(len(i), 1.1 * fade), c["crimson"]).astype(np.float32))
            out[i] += np.multiply.outer(core, c["pink"]).astype(np.float32)
        # It slops down the posts in runs, and lies along the ground
        fast = (0.10 + 0.22 * s.ear.rumble) * (1.7 if act == 1 else 1.0)
        head -= beats * fast * st["pace"]
        st["long"] += (0.55 - st["long"]) * (1 - np.exp(-beats / 3))
        if act == 1:
            head[head < -0.5] = 1.05
        y0 = head[st["run"]]
        tail = up - y0
        i = np.flatnonzero(st["post"] & (tail > 0) & (tail < st["long"][st["run"]]))
        blob = tail[i] < 0.05
        slop = 0.40 + 0.35 * s.ear.thump
        out[i] = np.maximum(out[i], np.multiply.outer(np.where(blob, 1.0, slop * (1 - 0.6 * tail[i])), c["crimson"]).astype(np.float32))
        st["pool"] += (0.95 - st["pool"]) * (1 - np.exp(-beats / 14))
        i = np.flatnonzero(st["low"] & (np.abs(st["x"]) > 1 - st["pool"]))
        out[i] = np.maximum(out[i], (c["crimson"] * (0.32 + 0.30 * s.ear.thump)).astype(np.float32))
        if act == 1:  # the second time the whole roof edge is running with it
            wave = (st["x"] * 2.5 + 3 * st["lane"] + st["slosh"] * 2) % 1.0 < 0.55
            i = np.flatnonzero(st["high"] & wave)
            out[i] = np.maximum(out[i], (c["crimson"] * (0.45 + 0.55 * st["knock"])).astype(np.float32))
    elif st["soiled"]:  # what won't rinse off
        i = np.flatnonzero(st["low"] & (st["lane"] < 0.5) & (np.abs(st["x"]) > 0.35))
        out[i] = np.maximum(out[i], (c["crimson"] * (0.30 * alive)).astype(np.float32))

    rgb[F] += out * float(1.0 if st["since"] < 4 else 0.5 * s.light + 0.5 * s.hero_light)
    np.clip(rgb, 0, 1, out=rgb)
