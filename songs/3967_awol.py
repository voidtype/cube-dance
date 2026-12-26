"""Morning inspection, one man short. Twelve brass dots stand to attention along the top front edge and a hard
white torch goes down the row, stopping at each. The seventh is a dent of dark, so the torch goes back, and back
again, while something green wobbles about on the floor having a lovely time.

When the full drums land the others notice. The torch snaps to one front corner and everything else goes black for
a beat, then all twelve dots pour down both front posts together while slime bursts over the top of both. After that
they tumble round in slippery hops, one hop a kick. The squelching bass is the hero: every note throws the green slime up one side of
the cube and lets the other side sink. Each snare flings the torch somewhere new, always too late. Every eight
bars they try another trick: tumbling, ranks sliding down the posts, a conga line, then two torches crossing.
After a breakdown inspection has more gaps in it, and in the second party the brass turns green man by man."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "AWOL - 11A - Energy 6", "artist": "Opiuo", "bpm": 110.0, "seconds": 305}
SWATCHES = {"brass": "#ffae2e", "torch": "#f4f7ff", "slime": "#2bff4a", "deep": "#00702c", "acid": "#d6ff1f"}

R = 1.3                       # half a side, in metres
LAP = 8 * R                   # once round the front face
ROW = np.linspace(-1.12, 1.12, 12)
SIDE = np.where(ROW < 0, -1.0, 1.0)
RANK = np.array([5, 4, 3, 2, 1, 0, 0, 1, 2, 3, 4, 5], float)
PATROL = (0, 1, 2, 3, 4, 5, 6, 5, 6, 5, 6, 7, 8, 9, 10, 11)  # back, and back again
SWING = (-0.62, 0.50, -0.22, 0.66, -0.45, 0.24)
GONE = (6, 2, 9, 4)           # who is missing, first to last


def weight(audio):
    """The low end alone, as loud as it really is."""
    if audio.wave is None or len(audio.wave) < 32:
        return audio.bass * 0.3
    total = np.cumsum(np.mean(audio.wave, axis=1, dtype=np.float64))
    n = len(total) // 16
    return float(np.sqrt(np.square((total[n:] - total[:-n]) / n).mean()))


def setup(cube):
    xyz = np.array(cube.xyz, np.float32)
    x, y, front = xyz[:, 0], xyz[:, 1], xyz[:, 2] > 0
    # Metres along the front face to every light. 0 is the middle of the top, and it runs both ways.
    # The back copies the front, dimmer.
    way = np.where(x < 0, -1.0, 1.0)
    path = np.where(np.abs(x) >= np.abs(y), way * (2 * R - y), np.where(y > 0, x, way * (4 * R - np.abs(x))))
    path = path.astype(np.float32)
    rim = np.flatnonzero(np.abs(xyz[:, 2]) > 1.0)
    g = Place(cube)
    rim = rim[np.argsort(path[rim], kind="stable")]  # in order along the face, so each light knows its nearest dot
    rise = np.argsort(g.up, kind="stable")           # from the floor up, so the slime only looks as high as it reaches
    corner = np.hypot(np.abs(x) - R, y - R)
    a, b = 4.1 * g.x[rise], 6.3 * g.z[rise]
    aim = np.arctan2(x, y + 2.9)
    edge = np.abs(xyz[:, 0]) > 1.0
    return {"hero": Hero("bass", 50, 300), "score": Score(), "at": g, "x": x, "rim": rim, "along": path[rim],
            "near": np.where(front, 1.0, 0.45).astype(np.float32),
            "rise": rise, "high": g.up[rise].astype(np.float32), "face": np.flatnonzero(front & (np.abs(y) > 1.0) | front & edge),
            "side": (0.5 + 0.5 * np.clip(g.x * np.where(front, 1.1, -1.1), -1, 1))[rise].astype(np.float32),
            "waves": np.stack([np.sin(a), np.cos(a), np.sin(b), np.cos(b)]).astype(np.float32), "post": (edge & front)[rise],
            "floor": np.flatnonzero((np.abs(g.y + 0.9) < 0.43)), "nook": [np.flatnonzero(front & (corner < 0.75) & (x * i > 0)) for i in (-1, 1)],
            "aim": aim.astype(np.float32),
            "a": ROW.copy(), "to": ROW.copy(), "party": 0.0, "on": False, "step": 0, "wait": 0.0, "torch": -1.1,
            "theta": 0.0, "snaps": 0, "march": 0.0, "lead": 0.0, "slosh": np.zeros(2), "want": np.zeros(2),
            "turn": 0, "clock": 0.0,
            "peak": 1e-3, "rest": 99.0, "age": 999.0, "hits": 0, "began": 0, "parties": 0, "tumble": 0.0, "corner": 1}


def dots(s, spots, r):
    """The nearest dot to every light round the front and back faces, and how much of it shows there. Hard edges."""
    spots = (spots + LAP / 2) % LAP - LAP / 2
    order = np.argsort(spots)
    line = np.concatenate([[spots[order[-1]] - LAP], spots[order], [spots[order[0]] + LAP]])
    cuts = np.searchsorted(s["along"], (line[1:] + line[:-1]) / 2)
    count = np.diff(np.concatenate([[0], cuts, [len(s["along"])]]))
    gap = np.abs(s["along"] - np.repeat(line, count).astype(np.float32))
    who = np.repeat(np.concatenate([[order[-1]], order, [order[0]]]), count)
    return who, gap, np.clip(4 - gap * np.float32(4 / r), 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, dt, beats = s.ear, f.dt, f.dt / s.span
    if f.discontinuity:
        st.update(party=0.0, on=False, rest=99.0, age=999.0, a=ROW.copy(), to=ROW.copy(), parties=0)
    alive = min(1.0, 3 * f.energy)
    st["clock"] += beats
    st["wait"] += beats
    if ear.beat or st["wait"] > 1.6:
        st["step"] += 1
        st["wait"] = 0.0

    # The party starts on the first full-weight kick after a rest, never on a light beat, and then it's on for at
    # least 32 beats. One big hit alone isn't the drums: with no more like it in four beats, back in line.
    low, st["age"] = weight(f.audio), st["age"] + beats
    st["peak"] = max(low, st["peak"] * np.exp(-beats / 1500), 1e-3)
    full = low > 0.6 * max(st["peak"], 0.5 * np.exp(-s.opened / 300))
    rested, st["rest"] = st["rest"], 0.0 if full else st["rest"] + beats
    st["hits"] += full and rested > 0.4
    if full and not st["on"] and rested > 3:
        st["on"], st["age"], st["hits"], st["began"], st["tumble"] = True, 0.0, 1, ear.beats, 0.0
        st["parties"] += 1
        st["corner"] = st["parties"] % 2
        st["want"][:] = 0
    elif st["on"] and (st["age"] > 32 and st["rest"] > 3 or 4 < st["age"] < 5 and st["hits"] < 3):
        st["on"] = False
    age = st["age"] if st["on"] else 999.0
    surge = float(np.exp(-max(0.0, age - 2.5) / 2)) if age >= 1 else 0.0  # the slime over the top of both posts
    st["party"] += (st["on"] - st["party"]) * (1 - np.exp(-beats / (0.12 if st["on"] else 1.2)))
    party, calm = st["party"], 1 - st["party"]
    trick = (ear.beats - st["began"]) // 32 % 4
    stir = max(party, 0.3 * s.drive)      # how much slime there is

    # --- the slime: each bass note throws it up one side, front left with back right -------------------------
    if h.note:
        st["turn"] ^= 1
        st["want"][st["turn"]] = 1.0
    st["want"] *= np.exp(-beats / 0.8)
    st["slosh"] += (st["want"] - st["slosh"]) * (1 - np.exp(-beats / 0.09))
    left, right = st["slosh"]
    power = 0.55 + 0.45 * h.level
    most = max(stir * (0.12 + 0.58 * max(left, right) * power + 0.12), 1.06 * surge)
    reach = np.searchsorted(st["high"], most)
    if reach:
        idx, side = st["rise"][:reach], st["side"][:reach]
        a, b = 5 * st["clock"], 3.7 * st["clock"]
        sa, ca, sb, cb = st["waves"][:, :reach]
        wobble = 0.07 * (sa * np.cos(a) + ca * np.sin(a)) + 0.05 * (sb * np.cos(b) - cb * np.sin(b))
        level = stir * (0.12 + (left + (right - left) * side) * 0.58 * power + wobble)
        if surge > 0.02:
            level = np.maximum(level, st["post"][:reach] * (1.06 * surge))
        depth = level - st["high"][:reach]
        body = np.clip(depth * 14, 0, 1)
        lip = np.clip(1.5 - np.abs(depth) / 0.03, 0, 1) * (level > 0.03)
        # Thick bands sinking through it, not a speckle, so the brass still reads
        body *= 0.6 + 0.4 * (np.sin(9 * depth + 2 * st["clock"]) > 0)
        glow = st["near"][idx] * (alive * stir)
        shade = c["deep"] + (c["slime"] - c["deep"]) * min(1.0, 0.25 + 0.75 * h.level + surge)
        rgb[idx] += shade * (body * glow * (0.45 + 0.4 * h.level + 0.35 * surge))[:, None]
        rgb[idx] += (c["slime"] + (c["acid"] - c["slime"]) * h.pitch) * (lip * glow)[:, None]
    # On its own, it's one glimmer wobbling along the floor
    if calm > 0.02:
        for k in (0.0, 2.4):
            there = 0.95 * np.sin(0.42 * st["clock"] + k) + 0.18 * np.sin(2.9 * st["clock"] + k)
            idx = st["floor"]
            blob = np.clip(1.5 - np.hypot((g.x[idx] - there) / (0.24 + 0.16 * h.level), (g.y[idx] + 0.9) / 0.4) * 1.4, 0, 1)
            blob = blob * (st["near"][idx] if k == 0 else 1.2 - st["near"][idx])
            rgb[idx] += c["slime"] * (blob * calm * alive * (0.45 + 0.5 * h.level))[:, None]

    # --- the torch ---------------------------------------------------------------------------------------------
    if ear.snap:
        st["snaps"] += 1
    stop = ROW[PATROL[st["step"] % 16]]
    st["torch"] += (stop - st["torch"]) * (1 - np.exp(-beats / 0.10))
    aim = SWING[st["snaps"] % 6]
    st["theta"] += (aim - st["theta"]) * (1 - np.exp(-beats / 0.07))
    if calm > 0.02:
        idx = st["face"][np.abs(st["x"][st["face"]] - st["torch"]) < 0.174]
        ray = np.clip(1.6 - np.abs(st["x"][idx] - st["torch"]) / 0.13 * 1.2, 0, 1)
        rgb[idx] += c["torch"] * (ray * calm * alive * np.where(g.y[idx] > 0, 0.55, 0.8))[:, None]
    if party > 0.02:
        gap = np.abs(st["aim"] - st["theta"])
        if trick == 3:
            np.minimum(gap, np.abs(st["aim"] + st["theta"]), out=gap)
        idx = np.flatnonzero(gap < 0.085)
        ray = np.clip((0.085 - gap[idx]) * 40, 0, 1)
        rgb[idx] += c["torch"] * (ray * st["near"][idx] * party * alive * (0.30 + 0.75 * ear.crack))[:, None]
    rgb *= s.light

    # --- the men -------------------------------------------------------------------------------------------------
    hop = beats * (0.25 + 2.3 * ear.thump)
    st["march"] += hop * 0.42
    st["lead"] += hop * 1.5
    if party < 0.5:
        st["to"] = ROW.copy()
    elif age < 1:                    # rooted to the spot in the dark, for one beat
        st["to"] = ROW.copy()
    elif age < 4:                    # and down both posts together, faster and faster
        st["tumble"] = 3.2 * ((age - 1) / 3) ** 1.3
        st["to"] = SIDE * (0.1 + 0.8 * st["tumble"] + RANK * min(0.84, 0.2 + 0.08 * st["tumble"]))
    elif trick == 1:
        st["to"] = SIDE * (R + (RANK * 0.43 + st["march"]) % 2.58)
    elif trick == 2:
        st["to"] = st["lead"] + np.arange(12) * 0.44
    else:
        st["tumble"] += hop          # out of the row one behind another, further apart as they go
        st["to"] = SIDE * (0.1 + 0.8 * st["tumble"] + RANK * min(0.84, 0.2 + 0.08 * st["tumble"]))
    off = (st["to"] - st["a"] + LAP / 2) % LAP - LAP / 2
    st["a"] = (st["a"] + off * (1 - np.exp(-beats / (0.12 if party > 0.5 else 0.7)))) % LAP
    here = np.ones(12)
    here[list(GONE[:1 + min(3, st["parties"])])] = party   # nobody stands in a gap till the party
    spots = st["a"]
    size = 0.068 + 0.02 * ear.thump + party * (0.05 + 0.05 * ear.thump)
    rim = st["rim"]
    who, gap, men = dots(st, spots, size)
    dyed = np.arange(12) < ((ear.beats - st["began"]) // 8 if st["parties"] >= 2 else 0)
    men = men * here[who]
    green = dyed[who]
    near = st["near"][rim]
    if party > 0.05:   # a dark gap round each man so he stands clear of the slime, and the slippery smear he leaves
        rgb[rim] *= (1 - 0.9 * party * (gap < size + 0.09))[:, None]
        way = np.ones(12) if trick == 2 else SIDE
        smear = dots(st, st["a"] - way * 0.3, size)[2]
        rgb[rim] += c["deep"] * (smear * near * party * alive * s.hero_light)[:, None]
    # Whoever the torch is on snaps to attention
    seen = np.clip(1.6 - np.abs(st["x"][rim] - st["torch"]) / 0.12, 0, 1) * calm
    rgb[rim] *= (1 - 0.9 * men)[:, None]
    light = near * alive * s.hero_light * (0.6 + 0.4 * max(ear.thump, party))
    rgb[rim] += np.where(green[:, None], c["acid"], c["brass"]) * (men * light)[:, None]
    rgb[rim] += c["torch"] * (men * ~green * seen * light)[:, None]

    if age < 1:   # caught: the torch snaps to one front corner and there's nothing else
        rgb[:] = 0
        rgb[st["nook"][st["corner"]]] = c["torch"] * alive
