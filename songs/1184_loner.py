"""The gas that won't react. One pale lilac dot drifts along the edges, always at the same slow pace and the same
brightness, whatever the song does. It is the only thing here that never changes, and the only thing that is violet.

Hero: with each note and each drum two long grubby orange atoms lunge down two edges at one corner, miss the loner, clip
together with each other and drop to the floor. Three or four pairs are at it while the drums play. What falls stays:
the rust glows along the floor in clumps and piles up through the song. In a breakdown nobody comes and the dot is alone.
Drop: a current goes through the room. A whole front post strikes from corner to corner in one hard violet line and holds
for as long as the chorus does, the loner pacing up and down inside it, while the pile of rust flares with every kick
and the couples are only smoke. From the second drop the current runs on through three joined edges round the front."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Independent (Skeptical Remix)", "artist": "Halogenix", "bpm": 172, "seconds": 254}
SWATCHES = {"lilac": "#d3a6ff", "violet": "#6a0cff", "rust": "#e0560c", "smoke": "#8a3c14", "arc": "#c4a8ff"}
PACE = 0.22  # edges a beat, for ever
FRONT = (5, 7, 3, 1)  # the corners the crowd looks at: right foot, right top, left top, left foot
# What the current runs through at each drop, corner by corner
LINES = ((5, 7), (1, 3, 7, 5), (3, 1, 5, 7), (1, 3, 7, 5))


def fresh():
    # On the front right post, going up
    return {"at": 5, "to": 7, "next": 3, "along": 0.3, "couples": [], "puffs": [], "strike": 9.0, "wait": 9.0, "turn": 0,
            "live": 0.0, "line": None, "pos": 0.0, "way": 1, "pulse": 9.0, "size": 0, "landed": 0.0}


def setup(cube):
    rng = np.random.default_rng(1184)
    st = {"hero": Hero("lead", 350, 1100), "bass": Hero("bass", 45, 220), "score": Score(), "rng": rng,
          "xyz": cube.xyz.astype(np.float32), "pile": 0.05}
    st.update(fresh())
    # All the ways along an edge, ready before the show starts
    for a in range(8):
        for d in (1, 2, 4):
            cube.route(a, a ^ d)
    # The floor in clumps the length of a hand. Each lights once the pile has reached its number
    x, y, z = st["xyz"].T
    floor = np.flatnonzero(y < -0.94)
    clump = (np.floor((x[floor] + 1.4) / 0.13) * 40 + np.floor((z[floor] + 1.4) / 0.13)).astype(int)
    luck = rng.random(clump.max() + 1).astype(np.float32)
    st.update(floor=floor, luck=np.where(z[floor] > 0.9, 0.62 * luck[clump], 0.15 + 0.85 * luck[clump]).astype(np.float32),
              coal=(0.75 + 0.25 * rng.random(clump.max() + 1)[clump]).astype(np.float32))
    return st


def onward(rng, came, at):
    """The next corner: never straight back, and never away from the front."""
    ways = [at ^ d for d in (2, 4) if at ^ d != came]
    return ways[int(rng.integers(len(ways)))]


def which_drop(f, heard):
    """How many drops the song has had. The deck knows even if we joined halfway."""
    song = f.track
    if not song or not song.phrases or song.elapsed is None:
        return heard
    kinds = [""] + [p.kind for p in song.phrases]
    return sum(p.kind == "chorus" != was and p.time <= song.elapsed + 0.3 for was, p in zip(kinds, song.phrases))


def render(f, rgb):
    st, c = f.state, f.colour
    h, b = st["hero"], st["bass"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    b.hear(f.audio, ear, f.dt, s.span)
    song = f.track if f.track and f.track.phrase else None
    if f.discontinuity:
        st.update(fresh())
        st["pile"] = 0.05 + 0.8 * float((f.track.progress if f.track else 0) or 0)
    alive = min(1.0, 3 * f.energy)
    route = f.cube.route

    # --- is the current on? For the whole chorus, or as long as it storms if there's no deck to ask ---
    if s.drop:
        st["size"] = max(1, which_drop(f, s.drops))
        st["line"] = LINES[min(st["size"], 4) - 1]
        st.update(pos=0.12, way=1, strike=0.0, live=1.0, pulse=0.0)
        st["couples"].clear()
    on = st["line"] is not None and (s.since < 8 or (song.phrase.kind == "chorus" if song else s.storm > 0.4))
    st["live"] += (float(on) - st["live"]) * (1 - np.exp(-beats / 0.8))
    live = st["live"]
    line = st["line"]
    st["strike"] += beats
    st["pulse"] += beats
    st["wait"] += beats

    # --- the loner: up and down his line while there's a current, or on along the front's edges ---
    if line is not None and live > 0.3:
        st["pos"] += beats * PACE * st["way"]
        last = len(line) - 1
        if not 0.07 < st["pos"] < last - 0.07:
            st["pos"], st["way"] = float(np.clip(st["pos"], 0.07, last - 0.07)), 1 if st["pos"] < 1e-3 + 0.07 else -1
        k = min(last - 1, int(st["pos"]))
        a, d = (line[k], line[k + 1]) if st["way"] > 0 else (line[k + 1], line[k])
        st.update(at=a, to=d, along=(st["pos"] - k) if st["way"] > 0 else 1 - (st["pos"] - k))
        st["next"] = onward(st["rng"], a, d)
    else:
        st["line"] = None if live < 0.3 else line
        st["along"] += beats * PACE
        if st["along"] >= 1:
            st.update(at=st["to"], to=st["next"], along=st["along"] - 1)
            st["next"] = onward(st["rng"], st["at"], st["to"])

    # --- couples: only for as long as there's no current, and nobody comes in the last beats before one ---
    hush = s.togo < 5 and live < 0.3
    if live < 0.4 and not hush and (h.note or (ear.snap or ear.kick or ear.beat) and s.drive > 0.5) and st["wait"] > (0.75 if s.drive > 0.5 else 2.0):
        st["wait"] = 0.0
        st["turn"] += 1
        mine = {st["at"], st["to"]}
        spots = [k for k in FRONT if k != (st["at"] if st["along"] < 0.5 else st["to"])]
        meet = spots[st["turn"] % 3]
        ways = [meet ^ d for d in (1, 2, 4) if {meet, meet ^ d} != mine]
        first = st["turn"] % len(ways)
        st["couples"] = st["couples"][-5:] + [{"age": 0.0, "meet": meet, "from": [ways[first], ways[first - 1]], "down": False}]
    if live > 0.5 and (ear.snap or h.note) and (not st["puffs"] or st["puffs"][-1][0] > 0.7):
        feet = [k for k in (0, 1, 4, 5) if k not in (line or ()) and k ^ 2 not in (line or ())] or [0, 4]
        st["puffs"] = st["puffs"][-5:] + [[0.0, feet[int(st["rng"].integers(len(feet)))], float(0.3 + 0.2 * st["rng"].random())]]
    loner = {st["at"], st["to"]}
    for one in st["couples"]:
        one["age"] += beats
        age, meet = one["age"], one["meet"]
        if age < 0.9:  # the lunge, quicker as it goes: each atom is half an edge long
            head = 1.02 * (age / 0.9) ** 1.6
            for start in one["from"]:
                idx, q = route(start, meet)
                tail = (q < head) & (q > head - 0.52)
                atom = tail & (q > head - 0.14)
                rgb[idx] = np.maximum(rgb[idx], c["rust"] * ((tail * 0.62 + atom * 0.38) * np.float32(alive))[:, None])
            continue
        clip = float(np.exp(-(age - 0.9) / 0.3))
        if meet & 2:  # clipped together at the top: down the post they go, unless the loner is on it
            idx, q = route(meet, meet ^ 2)
            fall = min(1.0, 0.42 * max(0.0, age - 1.1) ** 2)
            pair = (np.abs(q - fall - 0.13) < 0.115) | (np.abs(q - fall + 0.13) < 0.115)
            if fall < 1.0 and {meet, meet ^ 2} != loner:
                rgb[idx] = np.maximum(rgb[idx], c["rust"] * (pair * np.float32(alive * (0.85 + 0.15 * clip)))[:, None])
        else:
            fall = 1.0 if age > 1.4 else 0.0
        if clip > 0.05:
            rgb[f.cube.corner[meet]] = np.maximum(rgb[f.cube.corner[meet]], c["rust"] * float(clip * alive))
        if fall >= 1.0 and not one["down"]:
            one["down"] = True
            st["pile"] = min(1.0, st["pile"] + 0.0032)
            st["landed"] = 1.0
    st["couples"] = [one for one in st["couples"] if one["age"] < 3.2]

    # --- what has fallen: it only ever piles up, and a current makes it flare with each kick ---
    st["landed"] *= float(np.exp(-beats / 0.6))
    ember = 0.24 + 0.10 * st["landed"] + 0.10 * ear.thump * s.drive + live * (0.12 + 0.50 * ear.thump)
    down = st["luck"] < st["pile"]
    where = st["floor"][down]
    rgb[where] = np.maximum(rgb[where], c["rust"] * (st["coal"][down] * float(ember * (0.35 + 0.65 * alive) * (0.4 if hush else 1.0)))[:, None])

    # --- smoke, up the posts the line isn't on ---
    for puff in st["puffs"]:
        puff[0] += beats
        age, foot, size = puff
        idx, q = route(foot, foot ^ 2)
        head = 1.15 * (1 - np.exp(-age / 1.7))
        wide = size * (0.45 + 0.35 * age)
        curl = 0.5 + 0.5 * np.sin(14 * q - 5 * age + 3 * st["xyz"][idx, 0])
        body = np.clip(1.6 - 1.6 * np.abs(q - head) / wide, 0, 1) * (0.45 + 0.55 * curl)
        rgb[idx] += c["smoke"] * (body * np.float32(1.4 * live * np.exp(-age / 2.2)))[:, None]
    st["puffs"] = [x for x in st["puffs"] if x[0] < 5]
    if not live > 0.5:
        rgb *= float(s.light)

    # --- the current: every edge of the line, end to end, for as long as it's on ---
    if line is not None and live > 0.02:
        if ear.kick:
            st["pulse"] = 0.0
        flash = float(np.exp(-st["strike"] / 0.7))
        hum = 0.86 + 0.14 * b.level
        last = len(line) - 1
        surge = 3.2 * st["pulse"] * last / 2 - 0.2  # each kick sends a surge down it
        for k, (a, d) in enumerate(zip(line, line[1:])):
            idx, q = route(a, d)
            hot = np.clip(1.5 - np.abs(q + k - surge) / 0.14, 0, 1) * 0.65 + flash
            rgb[idx] = c["violet"] * float(hum * live) + c["arc"] * (np.clip(hot, 0, 1) * np.float32(live))[:, None]
        for k in line:
            rgb[f.cube.corner[k]] += c["arc"] * float(0.45 * ear.thump * live)

    # --- the same dot as ever, with a little dark around it ---
    edge, q = route(st["at"], st["to"])
    gap = np.abs(q - st["along"])
    rgb[edge[gap < (0.13 if live > 0.3 else 0.10)]] *= 0.04
    rgb[edge] += c["lilac"] * ((gap < 0.075) * np.float32(alive * (0.4 + 0.6 * s.hero_light)))[:, None]
    np.clip(rgb, 0, 1, out=rgb)
