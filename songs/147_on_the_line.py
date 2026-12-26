"""A party line on an old telephone exchange. The eight corners are sockets, the edges are where
curly handset cords run, and a white-hot plug pulls each cord across and lights the socket it hits.

Talk really travels: what the singer and the drums just did runs down the cords as hard packets,
cream for the voice and the caller's own colour for the drums. The intro is one lamp ringing in the
dark and one line. A breakdown is a rotary dial of ten holes on one face: each sung note picks a
hole, winds the dial and lets it run back. When the beat lands every line goes busy at once: four
callers find four sockets over three edges each, which uses all twelve edges and no edge twice.
After that the operator works: a bundle of trunk lines, one cord patched on and on, crossed lines
where two calls run head-on and spark, and callers and answers. The second time, calls run both ways.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
CROWD_TURN = 2  # its best side faces the crowd
SONG = {"title": "On The Line (Random Movement Remix)", "artist": "Bachelors of Science", "bpm": 172, "seconds": 268}
SWATCHES = {"red": "#ff1c10", "mustard": "#ff9a00", "jade": "#00d880", "blue": "#1838ff", "lamp": "#fff0cc"}
KNOBS = {"voice": Knob(1.0, 0, 1.5), "cord": Knob(0.45, 0, 1)}
PADS = {"all lines": Pad("fire", "red"), "dial": Pad("hold", "jade")}
WIRES = ("red", "jade", "mustard", "blue")
STEP = 24  # moments remembered per beat


def busy_board(rng):
    """Four paths of three edges which use every edge once and end in all eight sockets."""
    while True:
        free = {(c, c ^ b) for c in range(8) for b in (1, 2, 4)}
        ends, paths = set(), []
        for _ in range(4):
            starts = [c for c in range(8) if c not in ends]
            path = [int(rng.choice(starts))]
            for _ in range(3):
                ways = [c for c in (path[-1] ^ b for b in (1, 2, 4)) if (path[-1], c) in free and c not in path]
                if not ways:
                    break
                path.append(int(rng.choice(ways)))
                free -= {(path[-2], path[-1]), (path[-1], path[-2])}
            if len(path) < 4 or path[-1] in ends:
                break
            ends |= {path[0], path[-1]}
            paths.append(path)
        if len(paths) == 4:
            return paths


def setup(cube):
    at = Place(cube)
    routes = {}
    for a in range(8):
        for b in (1, 2, 4):
            idx, far = cube.route(a, a ^ b)
            axis = (4, 2, 1).index(b)
            u, v = np.delete(cube.xyz[idx], axis, axis=1).T
            mid = np.delete(cube.corner_xyz[a], axis) * 0.89
            turn = np.arctan2(v - mid[1], u - mid[0]) / (2 * np.pi)
            routes[a, a ^ b] = idx, far.astype(np.float32), turn.astype(np.float32)
    dials = []
    for side, p, q in ((at.z, at.x, at.y), (at.x, -at.z, at.y)):
        for sign in (1, -1):
            idx = np.flatnonzero(side * sign > 0.76)
            dials.append((idx, (np.arctan2(p[idx] * sign, q[idx]) / (2 * np.pi) % 1.0).astype(np.float32)))
    return {"hero": Hero("voice", 300, 1000), "score": Score(), "routes": routes, "dials": dials,
            "boards": [busy_board(cube.rng) for _ in range(6)], "calls": [], "clock": 0.0, "wrote": 0,
            "voice": np.zeros(512, np.float32), "drums": np.zeros(512, np.float32), "lamps": np.zeros(8),
            "tint": np.ones((8, 3), np.float32), "patch": 0, "was": None, "all": 99.0, "times": 0, "quiet": 99.0,
            "wind": 0.0, "hole": 0, "dialling": 0.0, "low": 0.0, "high": 0.0, "loud": False, "rng": cube.rng, "end": 5, "beats": 0, "note": 0.0,
            "said": {"voice": [False, 9.0], "drums": [False, 9.0]}, "speaking": 1.0}


def ring_up(st, path, tone, pace=1.0, both=False, wait=0.0):
    st["calls"].append({"path": path, "tone": tone, "pace": pace, "both": both, "head": -wait, "tail": 0.0, "bye": False})


def hang_up(st):
    for call in st["calls"]:
        call["bye"] = True


def ring_board(st):
    for k, path in enumerate(st["boards"][st["patch"] % 6]):
        ring_up(st, path, WIRES[k], 2.2 if st["times"] > 1 else 1.5, st["times"] > 1)
    st["patch"] += 1


def packet(said, heard, beats, least, most, again):
    """One packet starts with the sound that made it, and the next waits its turn. So the wires
    carry a few long, clear pieces of talk, not a flicker of scraps."""
    said[1] += beats
    if heard and not said[0] and said[1] > again:
        said[:] = True, 0.0
    elif said[0] and said[1] > (most if heard else least):
        said[0] = False
    return float(said[0])


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, lamp, rng = s.ear, c["lamp"], st["rng"]
    beats = dt / s.span
    if f.discontinuity:
        st["calls"].clear()
        st["voice"][:] = st["drums"][:] = st["lamps"][:] = 0
        st.update(was=None, all=99.0, times=0, quiet=99.0, dialling=0.0, beats=0, loud=False)
    st["clock"] += beats
    st["all"] += beats
    st["note"] = 1.0 if h.note else st["note"] * np.exp(-beats / 0.5)

    # --- remember what was said, so it can run down the wires
    talk = packet(st["said"]["voice"], h.on and st["note"] > 0.6, beats, 0.35, 0.75, 1.15)
    beat = packet(st["said"]["drums"], max(ear.thump, ear.crack) > 0.45, beats, 0.45, 0.45, 0.9)
    new = min(512, int(st["clock"] * STEP) - st["wrote"])
    if new > 0:
        st["wrote"] += new
        for name, value in (("voice", talk), ("drums", beat)):
            st[name][:] = np.roll(st[name], new)
            st[name][:new] = value

    # --- where the song is
    # The weight is back when the bass outweighs the rest. A share, so the gain doesn't matter.
    wave = f.audio.wave
    if wave is None or len(wave) < 64:
        st["low"] = st["high"] = 0.0
        st["loud"] = s.drive > 0.6 and f.energy > 0.3
    else:
        mono = np.asarray(wave).mean(axis=1)
        spec = np.square(np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 1024)) / len(mono))
        for name, part in (("low", spec[8:28]), ("high", spec[60:])):
            st[name] += (float(np.sqrt(part.sum())) - st[name]) * (1 - np.exp(-beats / (3 if st["loud"] else 1)))
        st["loud"] = st["low"] > (0.4 if st["loud"] else 1.0) * st["high"] and st["low"] > 0.004
    loud = st["loud"]
    # The bass often leads in by a bar or two. Then the line goes dead, and the board lights on the one.
    togo = f.track.next_phrase_in if f.track and f.track.phrase else None
    pickup = loud and st["quiet"] > 12 and togo is not None and 0.3 < togo / s.span < 9
    landed = loud and st["quiet"] > 12 and ear.beat and not pickup
    dead = pickup and togo / s.span < 5
    if dead:
        hang_up(st)
    st["quiet"] = 0.0 if landed or loud and st["quiet"] <= 12 else st["quiet"] if pickup else st["quiet"] + beats
    if ear.beat:
        st["beats"] += 1
    if (s.drop or landed or f.pad["all lines"].pressed) and st["all"] > 12:
        st["all"], st["was"] = 0.0, "all"
        st["times"] += 1
        st["calls"].clear()
        ring_board(st)
    dial = f.pad["dial"].held or (not loud or pickup) and st["times"] > 0 and st["all"] > 12
    if st["all"] > 16 and not (dead and not dial):
        order = ("board", "trunk", "operator", "crossed", "answer") if st["times"] < 2 else \
            ("board", "crossed", "trunk", "answer", "operator")
        scene = "dial" if dial else order[int(st["all"] // 32) % 5] if loud else "first"
        fresh = scene != st["was"]
        up = any(not x["bye"] for x in st["calls"])
        if fresh:
            if scene != "board" or st["was"] != "all":  # the drop's four calls stay up until beat 32
                hang_up(st)
                up = False
            st["was"] = scene
        turn = ear.beat and st["beats"] % (8 if scene in ("trunk", "crossed") else 4 if scene == "answer" else 2) == 0
        if scene == "board" and (not up or st["all"] > 32 and (fresh or ear.beat and st["beats"] % 16 == 0)):
            hang_up(st)
            ring_board(st)
        elif scene == "first" and (fresh or ear.beat and st["beats"] % 16 == 0):
            hang_up(st)
            a = st["end"]
            st["end"] = b = a ^ (1, 2, 4)[st["patch"] % 3]
            ring_up(st, [a, b], WIRES[st["patch"] % 4], 0.5)
            if st["beats"] > 60:  # a second party has joined, at the far end of the cube
                ring_up(st, [7 - a, 7 - b], WIRES[(st["patch"] + 1) % 4], 0.5, wait=4)
            st["patch"] += 1
        elif scene == "trunk" and (fresh or turn):
            hang_up(st)
            st["patch"] += 1
            bit = (2, 4, 1)[st["patch"] % 3]
            for k, a in enumerate([a for a in range(8) if not a & bit]):
                path = [a, a ^ bit] if (k + st["patch"]) % 2 else [a ^ bit, a]
                ring_up(st, path, WIRES[k], 1.0, wait=0.5 * k)
        elif scene == "operator" and (fresh or turn):
            old = [x for x in st["calls"] if not x["bye"]]
            if len(old) > 3:
                old[0]["bye"] = True
            a = st["end"]
            bits = [b for b in (1, 2, 4) if not old or a ^ b != old[-1]["path"][0]]
            st["end"] = b = a ^ int(rng.choice(bits))
            ring_up(st, [a, b], WIRES[st["patch"] // 8 % 4], 1.2)
            st["patch"] += 1
        elif scene == "crossed" and (fresh or turn):
            hang_up(st)
            st["patch"] += 1
            path = st["boards"][st["patch"] % 6][st["patch"] % 4]
            k = st["patch"] % 4
            ring_up(st, path, WIRES[k], 1.5)
            ring_up(st, path[::-1], WIRES[(k + 1) % 4], 1.5)
        elif scene == "answer" and (fresh or turn):
            hang_up(st)
            a = int(rng.integers(8))
            for x, k in ((a, 0), (7 - a, 1)):  # the far corner answers
                ring_up(st, [x, x ^ (1, 2, 4)[st["patch"] % 3]], WIRES[(st["patch"] + k) % 4], 1.0, wait=k)
            st["patch"] += 1

    # --- cords, with drum talk in the caller's colour and the voice kept for last
    world, voices = np.zeros_like(rgb), np.zeros(len(rgb), np.float32)
    plugs = np.zeros(len(rgb), np.float32)
    kept = []
    # The second time the cords themselves are fat and bright, pulled almost tight as the drop lands
    fat = 0.36 + 0.18 * np.exp(-st["all"] / 12)
    for call in st["calls"]:
        thick, floor = (fat, min(1.0, 2.1 * f.knob["cord"])) if call["both"] else (0.34, f.knob["cord"])
        path, size = call["path"], len(call["path"]) - 1
        was = call["head"]
        call["head"] = min(size, was + beats * call["pace"])
        if call["bye"]:
            call["tail"] += beats * 1.5
        if call["tail"] < size:
            kept.append(call)
        for j, corner in enumerate(path):
            if j and was < j - 0.04 <= call["head"] or not j and was <= 0 < call["head"]:
                st["lamps"][corner], st["tint"][corner] = 1.0, c[call["tone"]]
        for j in range(size):
            if call["head"] < j or call["tail"] > j + 1:
                continue
            idx, far, turn = st["routes"][path[j], path[j + 1]]
            far = far + j
            there = (far <= call["head"]) & (far >= call["tail"])
            coil = (far * 7 - turn - 0.25 * st["clock"]) % 1.0 < thick
            ago = np.minimum((far * STEP * 1.5).astype(int), 511)
            drums, voice = st["drums"][ago], st["voice"][ago]
            if call["both"]:
                back = np.minimum(((size - far) * STEP * 1.5).astype(int), 511)
                voice = np.where(far > size / 2, st["voice"][back], voice)  # both ends talk, and meet halfway
            light = there * np.maximum(floor * coil, 0.95 * drums * (coil | (voice > 0)))
            world[idx] = np.maximum(world[idx], light[:, None] * c[call["tone"]])
            voices[idx] = np.maximum(voices[idx], there * voice)
            if call["head"] < size:
                plugs[idx] = np.maximum(plugs[idx], np.abs(far - call["head"] + 0.06) < 0.07)
    st["calls"] = kept
    # two calls head-on in one wire: a spark where they meet
    if st["was"] == "crossed":
        for x, y in zip(kept[::2], kept[1::2]):
            if x["path"] == y["path"][::-1]:
                size = len(x["path"]) - 1
                spot = size / 2 + (size / 2 - 0.1) * np.sin(st["clock"] * np.pi / 4)
                j = min(size - 1, int(spot))
                if x["head"] > spot and y["head"] > size - spot and x["tail"] < spot:
                    idx, far, _ = st["routes"][x["path"][j], x["path"][j + 1]]
                    plugs[idx] = np.maximum(plugs[idx], np.abs(far + j - spot) < 0.05 + 0.10 * ear.thump)

    # --- socket lamps. One rings by itself, twice and a rest, when nobody has picked up
    st["lamps"] *= np.exp(-beats / 1.2)
    if ear.beat and st["was"] == "first" and st["beats"] % 8 in (0, 2):
        st["lamps"][st["end"]], st["tint"][st["end"]] = 1.0, c["red"]
    for k in np.flatnonzero(st["lamps"] > 0.03):
        world[f.cube.corner[k]] = np.maximum(world[f.cube.corner[k]], st["lamps"][k] * st["tint"][k])

    # --- the rotary dial
    st["dialling"] += (dial - st["dialling"]) * (1 - np.exp(-beats / 1.5))
    if st["dialling"] > 0.02:
        if h.note and st["wind"] < 0.12:
            st["hole"] = 1 + (int(h.pitch * 9) + 3 * st["patch"]) % 9
            st["patch"] += 1
            st["wind"] = st["hole"] / 10
        st["wind"] = max(0.0, st["wind"] - beats * 0.16)
        idx, round_ = st["dials"][(st["times"] + int(st["quiet"] // 32)) % 4]
        place = (round_ - st["wind"]) * 10 % 10
        hole = np.abs(place % 1 - 0.5) < 0.27
        mine = hole & (place.astype(int) == st["hole"] % 10)
        world[idx] = np.maximum(world[idx], (st["dialling"] * 0.6 * hole)[:, None] * c["jade"])
        stop = np.abs((round_ - 0.36 + 0.5) % 1 - 0.5) < 0.012  # the finger stop never moves
        world[idx] = np.maximum(world[idx], (st["dialling"] * stop)[:, None] * c["red"])
        voices[idx] = np.maximum(voices[idx], st["dialling"] * mine * (0.45 + 0.55 * max(h.shine, st["note"])))

    # the colours step back for a whole line of singing, not for every syllable
    st["speaking"] += (1 - 0.4 * h.held - st["speaking"]) * (1 - np.exp(-beats / 2))
    rgb += world * st["speaking"]
    rgb *= s.light
    top = np.maximum(voices * f.knob["voice"], plugs) * s.hero_light
    rgb *= (1 - np.minimum(top, 1))[:, None]
    rgb += top[:, None] * lamp
    np.clip(rgb, 0, 1, out=rgb)
