"""One grain dropped into a jar that was waiting for it. The liquid is clear: only a hair of aqua glass shows on each
edge, and one white speck sinks down a front post, timed to touch the floor as the drop lands.

Hero, before the drop: every note nearly sets it off. Two bristles of pink and steel start in a corner and melt back.
Drop: the speck lands and needles race out from it along every edge to the far corner, then stand there stiff, some
pink, some steel, all different lengths. Now every note drives two needles together on one edge, and they clash white.
The speck climbs out unchanged. Eight bars later the crystals dissolve, it falls again down another post, and what
grows is different: first a thicket, then spikes from roof and floor, then a lattice that all points one way."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "DROELOE & IMANU - CATALYST", "artist": "", "bpm": 165.98, "seconds": 206}
SWATCHES = {"aqua": "#3fe0d0", "pink": "#ff2f8e", "steel": "#6fa4ff", "speck": "#ffffff"}
SIDES = ((1, 1), (-1, 1), (1, -1), (-1, -1))


def setup(cube):
    p = (cube.xyz / 1.35).astype(np.float32)
    run = np.zeros(cube.n, int)
    axis = np.zeros(len(cube.runs), int)
    corner = np.zeros(len(cube.runs), bool)
    for i, r in enumerate(cube.runs):
        run[r] = i
        axis[i] = int(np.argmax(np.ptp(cube.xyz[r], axis=0)))
        corner[i] = cube.corners[r.start]
    # Every eighth strip or so is the glass
    glass = np.zeros(len(cube.runs), bool)
    glass[np.flatnonzero(~corner)[::4]] = True
    st = {"hero": Hero("lead", 300, 1100), "score": Score(), "p": p, "run": run, "axis": axis, "corner": corner,
          "along": p[np.arange(cube.n), axis[run]], "glass": np.flatnonzero(glass[run]),
          "post": [np.flatnonzero((np.abs(p[:, 0] - x) < 0.3) & (np.abs(p[:, 2] - z) < 0.3)) for x, z in SIDES],
          # Along the edges from a corner, the way round is the sum of the three distances
          "way": [np.abs(p - np.array([x, -1, z], np.float32)).sum(axis=1) / 2 for x, z in SIDES],
          "path_axis": [int(np.argmax(np.ptp(cube.xyz[i], axis=0))) for i in cube.paths],
          "rng": np.random.default_rng(1333)}
    st.update(fresh())
    grow(st, 0)
    return st


def fresh():
    return {"y": 1.0, "side": 0, "front": 0.0, "solid": 0.0, "live": False, "count": 0, "age": 99.0, "land": 0,
            "clash": [], "bristle": [], "spot": 0, "loud": 0.0, "usual": 0.0, "heavy": 0.0, "long_on": 0.0}


def grow(st, kind):
    """Choose which strips become needles, from which end, how long and what colour."""
    rng, n = st["rng"], len(st["axis"])
    share, up = (0.42, 0.30, 0.36)[kind], st["axis"] == 1
    pick = rng.random(n) < share
    end = np.where(rng.random(n) < 0.5, 1.0, -1.0)
    long_ = 0.25 + 0.65 * rng.random(n)
    pink = rng.random(n) < 0.5
    if kind == 1:  # roof and floor, nothing much sideways
        pick = np.where(up, rng.random(n) < 0.85, rng.random(n) < 0.10)
        long_ = np.where(up, 0.20 + 0.50 * rng.random(n), 0.2)
        pink = end > 0
    elif kind == 2:  # all one way
        end = np.where(up, 1.0, -1.0)
        long_ = np.where(up, 0.25, 0.45 + 0.5 * rng.random(n))
        pink = st["axis"] == 0
    run = st["run"]
    st["on"] = np.flatnonzero((pick & ~st["corner"])[run] | (st["corner"] & (rng.random(n) < 0.35))[run])
    on = st["on"]
    st["from"] = ((1 - end[run] * st["along"]) / 2)[on].astype(np.float32)
    st["from"][st["corner"][run[on]]] = 0.0
    st["long"] = long_[run][on].astype(np.float32)
    st["pink"] = pink[run][on][:, None]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(fresh())
    alive = min(1.0, 3 * f.energy)

    # --- when it lands ---
    st["age"] += beats
    st["count"] += ear.beat
    # Some of the heaviest parts here aren't marked as a chorus. They come in at more than twice the level so far
    wave = f.audio.wave
    if wave is not None and len(wave) > 32 and f.dt > 0:
        now = float(np.sqrt(np.square(np.asarray(wave)).mean()))
        st["loud"] += (now - st["loud"]) * (1 - np.exp(-beats / 1.0))
        if st["long_on"] < 4:
            st["usual"] = max(st["usual"], st["loud"])
        st["usual"] += (st["loud"] - st["usual"]) * (1 - np.exp(-beats / 40))
    st["heavy"] = st["heavy"] + beats if st["loud"] > 2.1 * st["usual"] and s.drive > 0.7 else 0.0
    st["long_on"] = min(999.0, st["long_on"] + beats)
    marked = f.track and f.track.phrase and f.track.phrase.kind == "chorus" and s.drive > 0.6 and st["long_on"] > 8
    big = s.drop or not st["live"] and st["age"] > 16 and (st["heavy"] > 0.8 and ear.beat or marked and ear.beat)
    if big or st["live"] and st["count"] >= 32 and s.drive > 0.5:
        st["land"] += 0 if not st["live"] and st["land"] == 0 else 1
        kind = st["land"] % 3
        grow(st, kind)
        st.update(live=True, count=0, age=0.0, front=0.0, y=-1.0, solid=1.0)
    if st["live"] and s.calm > 6:
        st["live"] = False  # it melts, and the jar is clear again
        st["y"] = 1.0
    live, age = st["live"], st["age"]

    # --- the speck ---
    if live:
        left = 32 - st["count"]
        if left <= 4 and s.drive > 0.5:  # the next fall
            if st["y"] > 0.99:
                st["side"] = (st["side"] + 1) % 4
                st["y"] = 0.98
            st["y"] = max(-1.0, st["y"] - beats * 0.48)
        elif age > 1:
            st["y"] = min(1.0, st["y"] + beats / 10)
    elif s.togo < 90:
        st["y"] -= (st["y"] + 1) * min(1.0, beats / max(s.togo, 0.25))
    else:
        st["y"] += (-0.45 - st["y"]) * (1 - np.exp(-beats / 60))
    melt = live and st["count"] >= 29
    st["solid"] += ((0.0 if melt or not live else 1.0) - st["solid"]) * (1 - np.exp(-beats / (0.9 if melt else 2.5)))

    # --- the glass, held just short of changing ---
    held = 0.17 + 0.10 * ear.voice + 0.12 * h.shine
    if live:
        held *= 0.5
    rgb[st["glass"]] += c["aqua"] * float(alive * held)

    # --- the needles ---
    st["front"] += beats * 1.25  # three edges in about a second
    if st["solid"] > 0.02:
        on, solid = st["on"], float(st["solid"])
        behind = st["front"] - st["way"][st["side"]][on]
        long_ = st["long"] * solid
        body = (st["from"] < long_) & (behind > 0)
        tip = body & (st["from"] > long_ - 0.07)
        race = np.clip(1 - np.abs(behind - 0.35) / 0.35, 0, 1) if age < 6 else 0.0
        power = body * (0.44 + 0.34 * ear.thump * s.drive) + tip * 0.6 + (behind > 0) * race * 0.9
        power = power * np.float32(alive * (1 - 0.35 * h.shine))
        rgb[on] += np.where(st["pink"], c["pink"], c["steel"]) * power.astype(np.float32)[:, None]
        if age < 4:  # the white points of the race, on every strip
            head = np.flatnonzero(np.abs(st["front"] - st["way"][st["side"]]) < 0.07)
            rgb[head] += c["speck"] * 0.9

    # --- notes ---
    if h.note:
        st["spot"] += 1
        if live:
            e = int(st["rng"].choice(12))
            st["clash"] = st["clash"][-3:] + [[0.0, e]]
        else:
            st["bristle"] = st["bristle"][-2:] + [[0.0, int(st["rng"].integers(8))]]
    rgb *= float(s.light)
    for one in st["clash"]:
        one[0] += beats
        idx = f.cube.paths[one[1]]
        q = st["p"][idx, st["path_axis"][one[1]]]
        go = min(1.0, one[0] / 0.4) ** 0.8
        fade = float(np.exp(-max(0.0, one[0] - 0.4) / 0.55))
        lit = np.abs(q) > 1 - go
        rgb[idx] *= 0.3
        rgb[idx] += np.where((q > 0)[:, None], c["pink"], c["steel"]) * (lit * np.float32(0.95 * fade))[:, None]
        if go >= 1:
            wide = 0.08 + 0.10 * min(1.0, one[0] - 0.4)
            rgb[idx] += c["speck"] * ((np.abs(q) < wide) * np.float32(1.1 * fade))[:, None]
    st["clash"] = [x for x in st["clash"] if x[0] < 2.6]
    for one in st["bristle"]:
        one[0] += beats
        reach = 0.62 * np.sin(np.pi * min(1.0, one[0] / 1.6)) ** 0.7  # out, and back
        gap = np.abs(st["p"] - (f.cube.corner_xyz[one[1]] / 1.3).astype(np.float32)).sum(axis=1)
        ragged = 0.35 + 0.65 * ((st["run"] * 7) % 5) / 4
        idx = np.flatnonzero(gap < reach * ragged + 0.02)
        rgb[idx] += np.where((st["run"][idx] % 2 == 0)[:, None], c["pink"], c["steel"]) * float(0.85 * alive * s.light)
    st["bristle"] = [x for x in st["bristle"] if x[0] < 1.6]

    # --- the speck stays white and on top of everything ---
    idx = st["post"][st["side"]]
    y = st["p"][idx, 1]
    near = np.abs(y - st["y"]) < 0.07
    trail = np.clip(1 - np.abs(y - st["y"] - (-0.16 if live and age < 28 else 0.16)) / 0.16, 0, 1) * 0.25
    rgb[idx] *= np.where(np.abs(y - st["y"]) < 0.25, 0.1, 1.0).astype(np.float32)[:, None]
    rgb[idx] += c["speck"] * ((near * 1.2 + trail) * np.float32(alive * s.hero_light))[:, None]
